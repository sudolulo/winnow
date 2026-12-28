"""Packaged container runner and local health check.

One process owns the container lifetime, selected by ``CRON_SCHEDULE``:

* unset: run once and exit with the run's status;
* set but empty: manual mode, stay alive and run nothing (use ``docker exec``);
* a cron expression: run immediately, then schedule each next slot from the
  completion time of the previous run (missed slots are skipped, no catch-up).
  Slots are local wall-clock times in ``TZ``; without it the image uses UTC.

In scheduled mode, local embedding models are unloaded after each run by
default (``UNLOAD_MODELS_AFTER_RUN=true``) so idle containers release GPU VRAM
and RAM; set ``UNLOAD_MODELS_AFTER_RUN=false`` to keep models resident.
SIGTERM/SIGINT request a cooperative stop: no new
remote dispatch starts, an already-dispatched request and its local
bookkeeping complete, and the process exits 143/130.

The private status file is liveness evidence for ``winnow-health`` only. It is
not a run lease: overlapping manual and scheduled runs are not prevented, and
nothing here journals or recovers remote work.
"""

import errno
import json
import logging
import math
import os
import signal
import stat
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, tzinfo
from zoneinfo import ZoneInfo

from . import metrics
from .outcomes import STAGED, UPLOADED, RunOutcome

logger = logging.getLogger(__name__)

SCHEMA = 1
HEARTBEAT_INTERVAL = 10.0
STALE_AFTER = 120.0
STATUS_DIR_ENV = "WINNOW_STATUS_DIR"
STATUS_FILE = "status.json"
_PREFIX = "winnow-"
_MAX_WAIT = 60.0  # bounded stop-aware wait chunk; a stop wakes it immediately
_MAX_STATUS_BYTES = 65536
_LOCALTIME = "/etc/localtime"

MODES = ("once", "manual", "scheduled")
PHASES = ("starting", "running", "idle", "manual", "stopping", "failed")
_HEALTHY_PHASES = {
    "once": {"starting", "running"},
    "manual": {"manual"},
    "scheduled": {"starting", "running", "idle"},
}

_USAGE = """winnow-runner - container lifecycle for winnow

Usage: winnow-runner            (configured through environment variables)
       winnow-health            (local status check; exit 0 healthy, 1 unhealthy)

CRON_SCHEDULE unset runs once and exits with the run status; empty stays alive
without running (manual mode); a cron expression runs at startup and then on
schedule. SIGTERM exits 143 and SIGINT exits 130 after the current request and
its local bookkeeping finish; no new remote request starts after a stop.
"""


class StatusError(RuntimeError):
    """The status location is unsafe or unusable."""


class StopEvent(threading.Event):
    """Cooperative stop token remembering the first requesting signal."""

    signum: int | None = None

    def request(self, signum: int = signal.SIGTERM) -> None:
        if self.signum is None:
            self.signum = int(signum)
        self.set()

    def is_set(self) -> bool:
        # A signal handler records ``signum`` synchronously and wakes waiters
        # from a helper thread; dispatch checks see the stop immediately.
        return self.signum is not None or super().is_set()


def _stop_status(stop: threading.Event) -> int:
    signum = getattr(stop, "signum", None) or signal.SIGTERM
    return 128 + int(signum)


def _request_stop(stop: threading.Event, signum: int) -> None:
    if isinstance(stop, StopEvent):
        stop.request(signum)
    else:
        stop.set()


def _should_unload_after_run(environ: Mapping[str, str]) -> bool:
    raw = environ.get("UNLOAD_MODELS_AFTER_RUN")
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() not in ("false", "0", "no", "n", "off")


def resolve_mode(environ: Mapping[str, str]) -> tuple[str, str | None]:
    """Legacy container semantics: unset once, exactly empty manual, else a schedule."""
    if "CRON_SCHEDULE" not in environ:
        return "once", None
    expression = environ["CRON_SCHEDULE"]
    if expression == "":
        return "manual", None
    return "scheduled", expression


def _default_exit_status(outcome: RunOutcome) -> int:
    from .frigate_api import _get_frigate_url

    return outcome.exit_code(upload_required=bool(_get_frigate_url()))


def _failed_outcome(reason: str) -> RunOutcome:
    outcome = RunOutcome()
    outcome.run_error(reason)
    return outcome


def _schedule_timezone(environ: Mapping[str, str]) -> tzinfo:
    """Zone for CRON_SCHEDULE: TZ if set, else the system zone, else UTC (the image default)."""
    name = environ.get("TZ")
    if name is not None:
        name = name.removeprefix(":")
        if not name:
            return UTC
        try:
            return ZoneInfo(name)
        except (KeyError, ValueError, OSError):
            print(f"Warning: TZ={name!r} is not a known time zone name; CRON_SCHEDULE uses UTC.", flush=True)
            return UTC
    try:
        with open(_LOCALTIME, "rb") as handle:
            return ZoneInfo.from_file(handle)
    except (ValueError, OSError):
        return UTC


def run_container(
    *,
    environ: Mapping[str, str],
    run: Callable[[threading.Event], RunOutcome],
    clock: Callable[[], float],
    wait: Callable[[float], object],
    status,
    stop: threading.Event,
    exit_status: Callable[[RunOutcome], int] | None = None,
) -> int:
    """Run the selected lifetime; return the process exit status.

    ``wait`` must return early once ``stop`` is set (production passes
    ``stop.wait``). A run's ordinary exception is recorded as a failed outcome;
    in scheduled mode the runner keeps going. ``KeyboardInterrupt`` from a run
    is treated as SIGINT; ``SystemExit`` propagates.
    """
    exit_status = exit_status or _default_exit_status
    mode, expression = resolve_mode(environ)
    last: RunOutcome | None = None
    last_at: float | None = None

    def write(phase: str, next_slot: float | None = None) -> None:
        status.write(
            mode=mode, phase=phase, heartbeat=clock(), last_outcome=last, last_run_at=last_at, next_slot=next_slot,
        )

    def stopped() -> int:
        write("stopping")
        print("▶ Stop requested; exiting.", flush=True)
        return _stop_status(stop)

    cron = None
    if mode == "scheduled":
        from croniter import croniter

        if not croniter.is_valid(expression):
            print("Error: CRON_SCHEDULE is not a valid cron expression.", flush=True)
            write("failed")
            return 1
        cron = croniter
        timezone = _schedule_timezone(environ)

    write("starting")
    if mode == "manual":
        print("▶ CRON_SCHEDULE is empty — manual mode. Use 'docker exec -it winnow winnow' to run.", flush=True)
        write("manual")
        while not stop.is_set():
            wait(_MAX_WAIT)
        return stopped()

    if mode == "scheduled":
        print(f"▶ CRON_SCHEDULE set to: {expression}", flush=True)
    print("▶ Running on startup...", flush=True)
    while True:
        if stop.is_set():
            return stopped()
        write("running")
        try:
            outcome = run(stop)
        except KeyboardInterrupt:
            _request_stop(stop, signal.SIGINT)
            outcome = _failed_outcome("cancelled")
        except Exception as exc:
            logger.error("winnow run failed: %s", type(exc).__name__)
            logger.debug("Run failure detail", exc_info=True)
            print(f"winnow run failed: {type(exc).__name__}", flush=True)
            outcome = _failed_outcome("run_failed")
        last, last_at = outcome, clock()
        if stop.is_set():
            return stopped()
        code = exit_status(outcome)
        if code == 0:
            metrics.run_succeeded(last_at)
        if mode == "once":
            return code
        if code:
            print(f"winnow run finished with exit status {code}; continuing on schedule.", flush=True)
        else:
            print("winnow run complete", flush=True)
        try:
            next_run = cron(expression, datetime.fromtimestamp(last_at, timezone)).get_next(datetime)
            next_slot = next_run.timestamp()
        except Exception as exc:
            print(f"Error: CRON_SCHEDULE has no next run time ({type(exc).__name__}).", flush=True)
            write("failed")
            return 1
        if _should_unload_after_run(environ):
            from .embeddings import unload_embedding_model

            unload_embedding_model()
        write("idle", next_slot)
        print(f"Next run: {next_run:%Y-%m-%d %H:%M:%S %Z}", flush=True)
        while not stop.is_set() and clock() < next_slot:
            wait(min(_MAX_WAIT, max(0.0, next_slot - clock())))


# ---- private status -----------------------------------------------------------


def process_start_token(pid: int) -> str | None:
    """Linux process start time (clock ticks since boot); None if unavailable."""
    try:
        with open(f"/proc/{int(pid)}/stat", "rb") as handle:
            data = handle.read().decode("ascii", "replace")
        fields = data[data.rindex(")") + 2:].split()
        token = fields[19]
    except (OSError, ValueError, IndexError):
        return None
    return token if token.isdigit() else None


def _summarize(outcome: RunOutcome | None) -> dict | None:
    if outcome is None:
        return None
    assets = outcome.assets()
    return {
        "failed": outcome.has_errors,
        "cancelled": "cancelled" in outcome.errors,
        "errors": len(outcome.error_entries()),
        "uploaded": len({(o.person_id, o.asset_id) for o in assets if o.status == UPLOADED}),
        "staged": len({(o.person_id, o.asset_id) for o in assets if o.status == STAGED}),
    }


def _private_dir_ok(st: os.stat_result) -> bool:
    return stat.S_ISDIR(st.st_mode) and st.st_uid == os.geteuid() and not st.st_mode & 0o077


def _check_explicit_dir(directory: str) -> None:
    try:
        st = os.lstat(directory)
    except OSError:
        raise StatusError("status directory unavailable") from None
    if stat.S_ISLNK(st.st_mode) or not _private_dir_ok(st):
        raise StatusError("status directory must be a private directory owned by this user, not a symlink")


class StatusWriter:
    """Atomic private status file bound to this process's PID and start token."""

    def __init__(self, directory: str | None = None, *, base: str = "/tmp"):
        self.errors: list[str] = []
        self._lock = threading.Lock()
        self._record: dict | None = None
        self._heartbeat: threading.Thread | None = None
        self._heartbeat_done = threading.Event()
        self._closed = False
        self.pid = os.getpid()
        self.start_token = process_start_token(self.pid)
        if self.start_token is None:
            raise StatusError("process identity unavailable")
        if directory:
            _check_explicit_dir(directory)
            self.directory = os.path.abspath(directory)
            self._owned = False
        else:
            self.directory = tempfile.mkdtemp(prefix=_PREFIX, dir=base)
            self._owned = True

    def _error(self, reason: str) -> None:
        if reason not in self.errors:
            self.errors.append(reason)

    def _open_dir(self) -> int:
        fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            if not _private_dir_ok(os.fstat(fd)):
                raise OSError("status directory is no longer private")
        except BaseException:
            os.close(fd)
            raise
        return fd

    def _store(self, record: dict) -> None:
        data = json.dumps(record, sort_keys=True).encode()
        temporary = f".{STATUS_FILE}.{self.pid}.tmp"
        try:
            dir_fd = self._open_dir()
            try:
                try:
                    os.unlink(temporary, dir_fd=dir_fd)
                except FileNotFoundError:
                    pass
                fd = os.open(
                    temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600,
                    dir_fd=dir_fd,
                )
                try:
                    os.fchmod(fd, 0o600)
                    view = memoryview(data)
                    while view:
                        view = view[os.write(fd, view):]
                finally:
                    os.close(fd)
                try:
                    os.replace(temporary, STATUS_FILE, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
                except BaseException:
                    try:
                        os.unlink(temporary, dir_fd=dir_fd)
                    except OSError:
                        pass
                    raise
            finally:
                os.close(dir_fd)
        except OSError as exc:
            logger.error(
                "Status write failed: %s (%s)", type(exc).__name__, errno.errorcode.get(exc.errno, "no errno"),
            )
            self._error("status_write_failed")

    def write(
        self,
        *,
        mode: str,
        phase: str,
        heartbeat: float,
        last_outcome: RunOutcome | None,
        last_run_at: float | None,
        next_slot: float | None,
    ) -> None:
        record = {
            "schema": SCHEMA,
            "mode": mode,
            "pid": self.pid,
            "start_token": self.start_token,
            "phase": phase,
            "heartbeat": float(heartbeat),
            "last_outcome": _summarize(last_outcome),
            "last_run_at": None if last_run_at is None else float(last_run_at),
            "next_slot": None if next_slot is None else float(next_slot),
        }
        with self._lock:
            if self._closed:
                return
            self._record = record
            self._store(record)

    def beat(self, heartbeat: float) -> None:
        """Refresh only the heartbeat of the last record."""
        with self._lock:
            if self._closed or self._record is None:
                return
            self._record = dict(self._record, heartbeat=float(heartbeat))
            self._store(self._record)

    def start_heartbeat(
        self,
        *,
        clock: Callable[[], float],
        interval: float = HEARTBEAT_INTERVAL,
        wait: Callable[[float], bool] | None = None,
    ) -> None:
        """Refresh the heartbeat every ``interval`` seconds, including during a run."""
        wait = wait or self._heartbeat_done.wait

        def loop() -> None:
            while not self._heartbeat_done.is_set():
                if wait(interval) or self._heartbeat_done.is_set():
                    return
                self.beat(clock())

        self._heartbeat = threading.Thread(target=loop, name="winnow-heartbeat", daemon=True)
        self._heartbeat.start()

    def close(self) -> None:
        """Stop and join the heartbeat helper, then remove the status file."""
        self._heartbeat_done.set()
        if self._heartbeat is not None:
            self._heartbeat.join()
        with self._lock:
            self._closed = True
            try:
                dir_fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
                try:
                    for name in (STATUS_FILE, f".{STATUS_FILE}.{self.pid}.tmp"):
                        try:
                            os.unlink(name, dir_fd=dir_fd)
                        except FileNotFoundError:
                            pass
                finally:
                    os.close(dir_fd)
                if self._owned:
                    os.rmdir(self.directory)
            except FileNotFoundError:
                pass
            except OSError as exc:
                logger.warning("Status cleanup failed: %s", type(exc).__name__)
                self._error("status_cleanup_failed")


class _NoStatus:
    """Used only when the default private status directory cannot be created."""

    errors = ["status_unavailable"]

    def write(self, **kwargs) -> None:
        pass

    def start_heartbeat(self, **kwargs) -> None:
        pass

    def close(self) -> None:
        pass


# ---- health ---------------------------------------------------------------------


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _valid_record(record) -> bool:
    if not isinstance(record, dict) or record.get("schema") != SCHEMA:
        return False
    pid = record.get("pid")
    return (
        record.get("mode") in MODES
        and record.get("phase") in PHASES
        and isinstance(pid, int) and not isinstance(pid, bool) and pid > 0
        and isinstance(record.get("start_token"), str) and record["start_token"].isdigit()
        and _number(record.get("heartbeat"))
        and (record.get("last_outcome") is None or isinstance(record["last_outcome"], dict))
        and all(record.get(k) is None or _number(record[k]) for k in ("last_run_at", "next_slot"))
    )


def _read_record(directory: str) -> dict | None:
    """Read a status record with no-follow, ownership and mode checks; None if unsafe."""
    try:
        dir_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        return None
    try:
        if not _private_dir_ok(os.fstat(dir_fd)):
            return None
        try:
            fd = os.open(STATUS_FILE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=dir_fd)
        except OSError:
            return None
        try:
            st = os.fstat(fd)
            if (
                not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o077
                or st.st_size > _MAX_STATUS_BYTES
            ):
                return None
            data = os.read(fd, _MAX_STATUS_BYTES + 1)
        finally:
            os.close(fd)
    except OSError:
        return None
    finally:
        os.close(dir_fd)
    try:
        record = json.loads(data)
    except ValueError:
        return None
    return record if _valid_record(record) else None


def _candidate_dirs(base: str) -> list[str]:
    try:
        names = sorted(os.listdir(base))
    except OSError:
        return []
    found = []
    for name in names:
        if not name.startswith(_PREFIX):
            continue
        path = os.path.join(base, name)
        try:
            st = os.lstat(path)
        except OSError:
            continue
        if not stat.S_ISLNK(st.st_mode) and _private_dir_ok(st):
            found.append(path)
    return found


def read_health(
    *,
    environ: Mapping[str, str],
    now: float,
    base: str = "/tmp",
    stale_after: float = STALE_AFTER,
    identity: Callable[[int], str | None] = process_start_token,
) -> tuple[bool, str]:
    """Fail-closed local health from status files only; never contacts a service."""
    mode, _ = resolve_mode(environ)
    explicit = environ.get(STATUS_DIR_ENV)
    if explicit:
        try:
            _check_explicit_dir(explicit)
        except StatusError:
            return False, "unsafe status directory"
        directories = [explicit]
    else:
        directories = _candidate_dirs(base)
    live = []
    for directory in directories:
        record = _read_record(directory)
        if record is not None and identity(record["pid"]) == record["start_token"]:
            live.append(record)
    if not live:
        return False, "no status for a live winnow runner"
    if len(live) > 1:
        return False, "ambiguous: multiple live runner status files"
    record = live[0]
    if record["mode"] != mode:
        return False, f"status mode {record['mode']} does not match configured {mode} mode"
    if record["phase"] not in _HEALTHY_PHASES[mode]:
        return False, f"runner phase is {record['phase']}"
    age = now - record["heartbeat"]
    if age > stale_after or age < -stale_after:
        return False, f"stale heartbeat ({age:.0f}s)"
    message = f"{mode} runner {record['phase']}"
    summary = record.get("last_outcome")
    if summary is None:
        message += "; no run completed yet"
    elif summary.get("failed"):
        message += "; last run failed or needs attention"
    else:
        message += "; last run succeeded"
    return True, message


def health_main() -> int:
    """Packaged health check: exit 0 healthy, 1 unhealthy. Local files only."""
    if any(arg in ("-h", "--help") for arg in sys.argv[1:]):
        print(_USAGE)
        return 0
    healthy, message = read_health(environ=os.environ, now=time.time())
    print(("healthy: " if healthy else "unhealthy: ") + message, flush=True)
    return 0 if healthy else 1


# ---- process entry ------------------------------------------------------------------


def _check_models() -> None:
    from .config import redact_url
    from .embeddings import _get_immich_ml_model, _get_immich_ml_url, get_embedding_backend

    if get_embedding_backend() == "immich-ml":
        url = _get_immich_ml_url()
        model = _get_immich_ml_model()
        print(f"  Using remote Immich ML embeddings ({redact_url(url) or 'unset'}, model={model})", flush=True)
        return
    insightface_home = os.environ.get("INSIGHTFACE_HOME", "/models/.insightface")
    if not os.path.exists(os.path.join(insightface_home, "models", "buffalo_l")):
        print("  InsightFace Buffalo_L not found — will download on first run", flush=True)


def install_signal_handlers(stop: StopEvent, *, interactive: bool = False) -> None:
    """SIGTERM/SIGINT request a cooperative stop; nothing is interrupted.

    ``interactive`` (run once on a terminal) leaves SIGINT at Python's default
    so Ctrl-C at a prompt aborts at once (exit 130) instead of waiting for input.

    The handler only records the signal number and writes one byte to a
    self-pipe (async-signal-safe). A watcher thread started here, outside
    signal context, reads the pipe and sets the event, so the handler never
    takes a lock or starts a thread. ``StopEvent.is_set`` already honours
    the recorded signal, so polling callers see the stop immediately.
    """
    read_fd, write_fd = os.pipe()
    os.set_blocking(write_fd, False)

    def watch() -> None:
        try:
            os.read(read_fd, 1)
        finally:
            stop.set()

    threading.Thread(target=watch, name="winnow-stop", daemon=True).start()

    def handler(signum, frame):
        if stop.signum is None:
            stop.signum = int(signum)
        try:
            os.write(write_fd, b"x")
        except OSError:
            pass  # pipe full: a wake-up byte is already pending

    signal.signal(signal.SIGTERM, handler)
    if not interactive:
        signal.signal(signal.SIGINT, handler)


def _make_status(environ: Mapping[str, str]):
    explicit = environ.get(STATUS_DIR_ENV)
    if explicit:
        return StatusWriter(directory=explicit)  # unsafe explicit configuration is fatal
    try:
        return StatusWriter()
    except (StatusError, OSError) as exc:
        print(f"Warning: runner status unavailable ({type(exc).__name__}); health will report unhealthy.",
              flush=True)
        return _NoStatus()


def main() -> int:
    """Container entry point (``winnow-runner``)."""
    if any(arg in ("-h", "--help") for arg in sys.argv[1:]):
        print(_USAGE)
        return 0
    # Mode comes from the container environment, before any .env loading,
    # exactly as the legacy shell entrypoint decided it.
    environ = dict(os.environ)
    # Imported once: models kept loaded after a run are reused by later runs.
    from . import cli
    from .config import ConfigError, _getenv_bool, check_boolean_settings, parse_embedding_backend

    cli.load_environment()
    # Unlike the mode, this setting may come from .env.
    if "UNLOAD_MODELS_AFTER_RUN" in os.environ:
        environ["UNLOAD_MODELS_AFTER_RUN"] = os.environ["UNLOAD_MODELS_AFTER_RUN"]
    if os.environ.get("TRACE_CROP_SIZE", "").strip() and resolve_mode(environ)[0] != "manual":
        # Read-only debug command: it never performed a run under the legacy
        # entrypoint either, so it stays a one-shot CLI invocation. Manual
        # mode (CRON_SCHEDULE="") idled without tracing and still does.
        return cli.main()
    try:
        check_boolean_settings()
        parse_embedding_backend(os.getenv("EMBEDDING_BACKEND"))
        port = metrics.http_port()
    except ConfigError as exc:
        print(f"Configuration Error: {exc}", flush=True)
        return 1
    stop = StopEvent()
    install_signal_handlers(
        stop, interactive=resolve_mode(environ)[0] == "once" and sys.stdin.isatty()
    )
    try:
        status = _make_status(environ)
    except StatusError as exc:
        print(f"Error: {exc}", flush=True)
        return 1
    status.start_heartbeat(clock=time.time)
    server = None
    try:
        if port is not None:
            try:
                server = metrics.MetricsServer(port, lambda: read_health(environ=environ, now=time.time()))
            except OSError as exc:
                print(f"Error: cannot listen on {metrics.PORT_ENV}={port} ({type(exc).__name__}).", flush=True)
                return 1
        from .log_config import setup_logging

        def run(token: threading.Event) -> RunOutcome:
            _check_models()
            cli.load_environment()
            setup_logging(verbose=_getenv_bool("VERBOSE", False), file_output=not _getenv_bool("DRY_RUN", False))
            return cli.run_once(stop=token)

        return run_container(
            environ=environ, run=run, clock=time.time, wait=stop.wait, status=status, stop=stop,
        )
    finally:
        if server is not None:
            server.close()
        status.close()


if __name__ == "__main__":
    raise SystemExit(main())
