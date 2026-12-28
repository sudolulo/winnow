"""Packaged runner lifecycle, private status and health; fake clocks, no sleeps."""

import errno
import json
import os
import queue
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from winnow.outcomes import RunOutcome

ROOT = Path(__file__).resolve().parents[1]
T0 = 1767225600.0  # 2026-01-01T00:00:00Z
HEALTHY_PHASES = {"starting", "running", "idle", "manual"}


class FakeClock:
    def __init__(self, now=T0):
        self.now = now

    def __call__(self):
        return self.now


class FakeStatus:
    def __init__(self):
        self.records = []

    def write(self, *, mode, phase, heartbeat, last_outcome, last_run_at, next_slot):
        self.records.append(dict(
            mode=mode, phase=phase, heartbeat=heartbeat, last_outcome=last_outcome,
            last_run_at=last_run_at, next_slot=next_slot,
        ))

    def phases(self):
        return [r["phase"] for r in self.records]


def _ok():
    return RunOutcome()


def _failed():
    outcome = RunOutcome()
    outcome.run_error("run_failed")
    return outcome


def _container(environ, run, *, clock=None, wait=None, stop=None, status=None):
    from winnow import runner

    clock = clock or FakeClock()
    stop = stop or runner.StopEvent()
    status = status or FakeStatus()
    waits = []

    def default_wait(seconds):
        waits.append(seconds)
        clock.now += seconds

    code = runner.run_container(
        environ=environ, run=run, clock=clock, wait=wait or default_wait, status=status, stop=stop,
        exit_status=lambda outcome: outcome.exit_code(upload_required=True),
    )
    return code, status, waits


# ---- modes and schedule ------------------------------------------------------


def test_unset_schedule_runs_once_and_returns_outcome_status():
    calls = []

    def run(stop):
        calls.append(stop)
        return _failed()

    code, status, waits = _container({}, run)
    assert len(calls) == 1
    assert code == 1
    assert waits == []
    assert status.records[0]["mode"] == "once"
    assert "running" in status.phases()


def test_unset_schedule_clean_run_exits_zero():
    code, _, _ = _container({}, lambda stop: _ok())
    assert code == 0


def test_empty_schedule_stays_alive_without_running_until_stop():
    from winnow import runner

    stop = runner.StopEvent()
    waits = []

    def wait(seconds):
        waits.append(seconds)
        if len(waits) == 3:
            stop.request(15)

    code, status, _ = _container(
        {"CRON_SCHEDULE": ""}, lambda s: pytest.fail("manual mode must not run"), wait=wait, stop=stop,
    )
    assert len(waits) == 3
    assert code == 143
    assert status.records[0]["mode"] == "manual"
    assert "manual" in status.phases()
    assert "running" not in status.phases()


def test_cron_runs_at_startup_then_schedules_from_completion_without_catch_up():
    from winnow import runner

    clock = FakeClock()
    stop = runner.StopEvent()
    starts = []

    def run(token):
        starts.append(clock.now)
        clock.now += 12 * 60  # longer than two */5 slots
        if len(starts) == 2:
            stop.request(15)
        return _ok()

    code, status, waits = _container({"CRON_SCHEDULE": "*/5 * * * *"}, run, clock=clock, stop=stop)
    # Startup run at T0, finishes 00:12; missed 00:05 and 00:10 are skipped.
    assert starts == [T0, T0 + 15 * 60]
    idle = [r for r in status.records if r["phase"] == "idle"]
    assert idle[0]["next_slot"] == T0 + 15 * 60
    assert idle[0]["last_run_at"] == T0 + 12 * 60
    assert sum(waits) == pytest.approx(3 * 60)
    assert code == 143


def _first_slot(environ, now):
    """Next slot (UTC ISO time) after a startup run that completes at ``now``."""
    from datetime import UTC, datetime

    from winnow import runner

    stop = runner.StopEvent()
    clock = FakeClock(datetime.fromisoformat(now).timestamp())
    _, status, _ = _container(environ, lambda s: _ok(), clock=clock, stop=stop, wait=lambda s: stop.request(15))
    slot = next(r["next_slot"] for r in status.records if r["phase"] == "idle")
    return datetime.fromtimestamp(slot, UTC).strftime("%Y-%m-%dT%H:%M")


@pytest.mark.parametrize("now,expected,shown", [
    ("2026-01-15T12:00Z", "2026-01-16T08:00", "2026-01-16 03:00:00 EST"),
    ("2026-03-07T12:00Z", "2026-03-08T07:00", "2026-03-08 03:00:00 EDT"),  # spring forward
    ("2026-10-31T12:00Z", "2026-11-01T08:00", "2026-11-01 03:00:00 EST"),  # fall back
])
def test_cron_uses_local_time_across_dst(capsys, now, expected, shown):
    assert _first_slot({"CRON_SCHEDULE": "0 3 * * *", "TZ": "America/New_York"}, now) == expected
    assert f"Next run: {shown}" in capsys.readouterr().out


def test_cron_without_timezone_data_or_with_unknown_tz_is_utc(monkeypatch, tmp_path, capsys):
    from winnow import runner

    monkeypatch.setattr(runner, "_LOCALTIME", str(tmp_path / "missing"))
    assert _first_slot({"CRON_SCHEDULE": "0 3 * * *"}, "2026-07-15T12:00Z") == "2026-07-16T03:00"
    assert "Warning" not in capsys.readouterr().out
    assert _first_slot({"CRON_SCHEDULE": "0 3 * * *", "TZ": "Mars/Base"}, "2026-07-15T12:00Z") == "2026-07-16T03:00"
    assert "Warning: TZ='Mars/Base'" in capsys.readouterr().out


@pytest.mark.parametrize("value", ["not a cron", "   ", "61 * * * *"])
def test_invalid_cron_fails_before_any_healthy_phase(value):
    # Whitespace is not empty: like the legacy shell test it selects scheduled mode.
    code, status, waits = _container(
        {"CRON_SCHEDULE": value}, lambda s: pytest.fail("must not run"),
    )
    assert code == 1
    assert waits == []
    assert not HEALTHY_PHASES & set(status.phases())


def test_cron_without_next_time_fails_cleanly(monkeypatch):
    from croniter import croniter

    def no_next(self, *args, **kwargs):
        raise ValueError("no next")

    monkeypatch.setattr(croniter, "get_next", no_next)
    code, status, waits = _container({"CRON_SCHEDULE": "*/5 * * * *"}, lambda s: _ok())
    assert code == 1
    assert waits == []
    assert status.phases()[-1] == "failed"


def test_scheduled_failure_then_success_in_same_runner():
    from winnow import runner

    clock = FakeClock()
    stop = runner.StopEvent()
    results = iter([RuntimeError("boom"), _failed(), _ok()])
    seen = []

    def run(token):
        seen.append(token)
        clock.now += 1
        result = next(results)
        if len(seen) == 3:
            stop.request(15)
        if isinstance(result, Exception):
            raise result
        return result

    code, status, _ = _container({"CRON_SCHEDULE": "0 * * * *"}, run, clock=clock, stop=stop)
    assert len(seen) == 3
    assert all(token is stop for token in seen)
    summaries = [r["last_outcome"] for r in status.records if r["phase"] == "idle"]
    assert summaries[0].errors == ["run_failed"]
    assert summaries[1].errors == ["run_failed"]
    assert code == 143


def test_stop_during_once_callback_returns_signal_status():
    from winnow import runner

    stop = runner.StopEvent()

    def run(token):
        token.request(2)
        outcome = RunOutcome()
        outcome.run_error("cancelled")
        return outcome

    code, status, _ = _container({}, run, stop=stop)
    assert code == 130
    assert status.phases()[-1] == "stopping"


def test_stop_during_scheduled_callback_dispatches_no_next_run():
    from winnow import runner

    stop = runner.StopEvent()
    calls = []

    def run(token):
        calls.append(1)
        token.request(15)
        return _ok()

    code, _, waits = _container({"CRON_SCHEDULE": "*/5 * * * *"}, run, stop=stop)
    assert calls == [1]
    assert waits == []
    assert code == 143


def test_keyboard_interrupt_from_run_stops_with_130_and_no_next_run():
    calls = []

    def run(token):
        calls.append(1)
        raise KeyboardInterrupt

    code, _, _ = _container({"CRON_SCHEDULE": "*/5 * * * *"}, run)
    assert calls == [1]
    assert code == 130


def test_system_exit_from_run_propagates():
    def run(token):
        raise SystemExit(7)

    with pytest.raises(SystemExit):
        _container({"CRON_SCHEDULE": "*/5 * * * *"}, run)


# ---- private status and health ----------------------------------------------


@pytest.fixture
def base(tmp_path):
    directory = tmp_path / "tmp"
    directory.mkdir()
    return directory


def _writer(base, **kwargs):
    from winnow import runner

    return runner.StatusWriter(base=str(base), **kwargs)


def _write(writer, *, mode="scheduled", phase="idle", heartbeat=T0, outcome=None):
    writer.write(mode=mode, phase=phase, heartbeat=heartbeat, last_outcome=outcome,
                 last_run_at=None if outcome is None else heartbeat, next_slot=None)


def _health(base, *, environ=None, now=T0, **kwargs):
    from winnow import runner

    environ = {"CRON_SCHEDULE": "0 * * * *"} if environ is None else environ
    return runner.read_health(environ=environ, now=now, base=str(base), **kwargs)


def test_status_directory_and_file_are_private_and_atomic(base):
    writer = _writer(base)
    _write(writer)
    directory = Path(writer.directory)
    assert directory.parent == base and directory.name.startswith("winnow-")
    assert directory.stat().st_mode & 0o777 == 0o700
    path = directory / "status.json"
    assert path.stat().st_mode & 0o777 == 0o600
    record = json.loads(path.read_text())
    assert record["schema"] == 1
    assert record["pid"] == os.getpid()
    assert record["start_token"]
    assert record["mode"] == "scheduled" and record["phase"] == "idle"
    assert sorted(os.listdir(directory)) == ["status.json"]  # no temp leftovers
    writer.close()
    assert not directory.exists()


def test_missing_status_is_unhealthy(base):
    healthy, message = _health(base)
    assert not healthy
    assert "no status" in message


@pytest.mark.parametrize(("mode", "phase", "environ"), [
    ("scheduled", "idle", {"CRON_SCHEDULE": "0 * * * *"}),
    ("manual", "manual", {"CRON_SCHEDULE": ""}),
    ("once", "running", {}),
])
def test_live_phases_are_healthy(base, mode, phase, environ):
    writer = _writer(base)
    _write(writer, mode=mode, phase=phase)
    healthy, message = _health(base, environ=environ)
    assert healthy, message
    writer.close()


@pytest.mark.parametrize(("mode", "phase", "environ"), [
    ("manual", "manual", {"CRON_SCHEDULE": "0 * * * *"}),
    ("scheduled", "failed", {"CRON_SCHEDULE": "0 * * * *"}),
])
def test_mode_mismatch_or_unhealthy_phase_fails(base, mode, phase, environ):
    writer = _writer(base)
    _write(writer, mode=mode, phase=phase)
    healthy, _ = _health(base, environ=environ)
    assert not healthy
    writer.close()


def test_stale_heartbeat_threshold(base):
    writer = _writer(base)
    _write(writer, heartbeat=T0)
    assert _health(base, now=T0 + 120)[0]
    assert not _health(base, now=T0 + 120.5)[0]
    assert not _health(base, now=T0 - 121)[0]  # implausible future heartbeat
    writer.close()


def test_failed_last_run_is_reported_separately_from_liveness(base):
    writer = _writer(base)
    _write(writer, outcome=_failed())
    healthy, message = _health(base)
    assert healthy
    assert "last run failed" in message
    record = json.loads((Path(writer.directory) / "status.json").read_text())
    assert record["last_outcome"] == {"failed": True, "cancelled": False, "errors": 1, "uploaded": 0, "staged": 0}
    writer.close()


def test_predictable_symlink_sentinel_is_never_followed(base, tmp_path):
    sentinel = tmp_path / "sentinel"
    sentinel.mkdir(mode=0o700)
    (base / "winnow-planted").symlink_to(sentinel, target_is_directory=True)
    writer = _writer(base)
    _write(writer)
    assert list(sentinel.iterdir()) == []
    # Planted copy of a valid status behind a symlinked directory is ignored.
    victim = tmp_path / "copy"
    victim.mkdir(mode=0o700)
    data = (Path(writer.directory) / "status.json").read_bytes()
    writer.close()
    (victim / "status.json").write_bytes(data)
    os.chmod(victim / "status.json", 0o600)
    (base / "winnow-link").symlink_to(victim, target_is_directory=True)
    assert not _health(base)[0]


def test_symlinked_status_file_is_rejected(base, tmp_path):
    writer = _writer(base)
    _write(writer)
    path = Path(writer.directory) / "status.json"
    real = tmp_path / "real.json"
    real.write_bytes(path.read_bytes())
    os.chmod(real, 0o600)
    path.unlink()
    path.symlink_to(real)
    assert not _health(base)[0]
    path.unlink()
    writer.close()


@pytest.mark.parametrize("target", ["dir", "file"])
def test_wrong_mode_is_rejected(base, target):
    writer = _writer(base)
    _write(writer)
    path = Path(writer.directory) if target == "dir" else Path(writer.directory) / "status.json"
    os.chmod(path, 0o755 if target == "dir" else 0o644)
    assert not _health(base)[0]
    os.chmod(path, 0o700 if target == "dir" else 0o600)
    writer.close()


def test_wrong_owner_is_rejected(base, monkeypatch):
    from winnow import runner

    writer = _writer(base)
    _write(writer)
    other = os.geteuid() + 1
    monkeypatch.setattr(runner.os, "geteuid", lambda: other)
    assert not _health(base)[0]
    monkeypatch.undo()
    writer.close()


@pytest.mark.parametrize("content", [
    "not json", '{"schema": 2}',
])
def test_malformed_or_mismatched_status_is_unhealthy(base, content):
    writer = _writer(base)
    _write(writer)
    path = Path(writer.directory) / "status.json"
    path.write_text(content)
    assert not _health(base)[0]
    writer.close()


def test_dead_pid_and_pid_reuse_are_unhealthy(base):
    writer = _writer(base)
    _write(writer)
    assert _health(base)[0]
    assert not _health(base, identity=lambda pid: None)[0]  # process gone
    assert not _health(base, identity=lambda pid: "999999")[0]  # PID reused by another process
    writer.close()


def test_multiple_live_candidates_are_ambiguous(base):
    first, second = _writer(base), _writer(base)
    _write(first)
    _write(second)
    healthy, message = _health(base)
    assert not healthy
    assert "ambiguous" in message
    first.close()
    second.close()


def test_leftover_from_dead_process_does_not_mask_live_status(base):
    leftover, live = _writer(base), _writer(base)
    _write(leftover)
    _write(live)
    record = json.loads((Path(leftover.directory) / "status.json").read_text())
    record["start_token"] = "dead"
    (Path(leftover.directory) / "status.json").write_text(json.dumps(record))
    healthy, message = _health(base)
    assert healthy, message
    leftover.close()
    live.close()


def test_explicit_runtime_directory_must_be_private(base, monkeypatch):
    from winnow import runner

    loose = base / "loose"
    loose.mkdir()
    os.chmod(loose, 0o755)
    with pytest.raises(runner.StatusError):
        runner.StatusWriter(directory=str(loose))
    link = base / "link"
    private = base / "private"
    private.mkdir(mode=0o700)
    link.symlink_to(private, target_is_directory=True)
    with pytest.raises(runner.StatusError):
        runner.StatusWriter(directory=str(link))
    writer = runner.StatusWriter(directory=str(private))
    _write(writer)
    healthy, _ = runner.read_health(
        environ={"CRON_SCHEDULE": "0 * * * *", "WINNOW_STATUS_DIR": str(private)}, now=T0,
        base=str(base / "nowhere"),
    )
    assert healthy
    writer.close()
    assert private.exists()  # an operator-provided directory is never removed
    assert not (private / "status.json").exists()


def test_status_write_failure_is_visible_and_not_fatal(base, monkeypatch, caplog):
    from winnow import runner

    writer = _writer(base)

    def fail(*args, **kwargs):
        raise OSError(errno.ENOSPC, "disk full")

    monkeypatch.setattr(runner.os, "replace", fail)
    _write(writer)
    assert writer.errors == ["status_write_failed"]
    assert "ENOSPC" in caplog.text
    monkeypatch.undo()
    assert not _health(base)[0]
    writer.close()


def test_cleanup_failure_is_visible_and_joins_heartbeat(base, monkeypatch):
    from winnow import runner

    writer = _writer(base)
    _write(writer)
    ticks = queue.Queue()
    writer.start_heartbeat(clock=FakeClock(), interval=10.0, wait=lambda t: ticks.get())
    thread = writer._heartbeat
    ticks.put(True)

    def fail(*args, **kwargs):
        raise OSError("busy")

    monkeypatch.setattr(runner.os, "rmdir", fail)
    writer.close()
    assert not thread.is_alive()
    assert "status_cleanup_failed" in writer.errors
    monkeypatch.undo()
    os.rmdir(writer.directory)


def test_heartbeat_updates_every_interval_while_callback_runs(base):
    from winnow import runner

    writer = _writer(base)
    clock = FakeClock()
    intervals, ticks, ready = [], queue.Queue(), queue.Queue()

    def wait(seconds):
        intervals.append(seconds)
        ready.put(None)
        return ticks.get(timeout=10)

    beats = []

    def run(stop):
        ready.get(timeout=10)  # heartbeat thread is waiting
        for step in (1, 2):
            clock.now = T0 + 10 * step
            ticks.put(False)
            ready.get(timeout=10)  # beat written, waiting again
            record = json.loads((Path(writer.directory) / "status.json").read_text())
            beats.append((record["phase"], record["heartbeat"]))
            assert _health(base, environ={}, now=clock.now)[0]
        ticks.put(True)
        return RunOutcome()

    writer.start_heartbeat(clock=clock, interval=runner.HEARTBEAT_INTERVAL, wait=wait)
    code = runner.run_container(
        environ={}, run=run, clock=clock, wait=lambda s: None, status=writer, stop=runner.StopEvent(),
        exit_status=lambda outcome: 0,
    )
    thread = writer._heartbeat
    writer.close()
    assert code == 0
    assert beats == [("running", T0 + 10), ("running", T0 + 20)]
    assert set(intervals) == {10.0}
    assert not thread.is_alive()


def test_health_is_local_only_in_a_fresh_process(tmp_path):
    script = (
        "import sys\n"
        "from winnow.runner import health_main\n"
        "code = health_main()\n"
        "bad = sorted(m for m in ('winnow.cli', 'winnow.embeddings', 'winnow.http', 'requests', 'insightface')"
        " if m in sys.modules)\n"
        "print('LOADED', bad)\n"
        "sys.exit(code)\n"
    )
    status_dir = tmp_path / "status"
    status_dir.mkdir(mode=0o700)
    env = {k: v for k, v in os.environ.items() if k not in ("CRON_SCHEDULE",)}
    env.update(PYTHONPATH=str(ROOT), WINNOW_STATUS_DIR=str(status_dir), CRON_SCHEDULE="0 * * * *")
    result = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=60, check=False,
    )
    assert result.returncode == 1
    assert "LOADED []" in result.stdout


@pytest.fixture
def runner_main(monkeypatch, tmp_path):
    from winnow import cli, log_config, runner

    status_dir = tmp_path / "status"
    status_dir.mkdir(mode=0o700)
    state = SimpleNamespace(tokens=[], status_dir=status_dir)
    monkeypatch.setattr(
        runner, "install_signal_handlers",
        lambda stop, interactive=False: state.tokens.append(("handlers", stop)),
    )
    monkeypatch.setattr(cli, "load_environment", lambda: None)
    monkeypatch.setattr(log_config, "setup_logging", lambda **kwargs: None)
    monkeypatch.setattr(runner, "_check_models", lambda: None)
    monkeypatch.setattr(runner.sys, "argv", ["winnow-runner"])
    monkeypatch.delenv("CRON_SCHEDULE", raising=False)
    monkeypatch.delenv("TRACE_CROP_SIZE", raising=False)
    monkeypatch.setenv("WINNOW_STATUS_DIR", str(status_dir))
    return state


def test_main_runs_once_with_the_signal_stop_token(runner_main, monkeypatch):
    from winnow import cli, runner

    def run_once(*, stop):
        runner_main.tokens.append(("run", stop))
        assert (runner_main.status_dir / "status.json").exists()
        return RunOutcome()

    monkeypatch.setattr(cli, "run_once", run_once)
    assert runner.main() == 0
    (_, handled), (_, used) = runner_main.tokens
    assert handled is used and isinstance(used, runner.StopEvent)
    assert not (runner_main.status_dir / "status.json").exists()


def test_main_trace_mode_stays_a_one_shot_cli_command(runner_main, monkeypatch):
    from winnow import cli, runner

    monkeypatch.setenv("TRACE_CROP_SIZE", "112")
    monkeypatch.setenv("CRON_SCHEDULE", "0 * * * *")
    monkeypatch.setattr(cli, "run_once", lambda **k: pytest.fail("trace mode must not run"))
    monkeypatch.setattr(cli, "main", lambda: 0)
    assert runner.main() == 0
    assert runner_main.tokens == []


def test_main_manual_mode_with_trace_still_idles(runner_main, monkeypatch):
    """Legacy manual mode slept without running anything, even with TRACE_CROP_SIZE."""
    from winnow import cli, runner

    monkeypatch.setenv("TRACE_CROP_SIZE", "112")
    monkeypatch.setenv("CRON_SCHEDULE", "")
    monkeypatch.setattr(cli, "main", lambda: pytest.fail("manual mode must not trace"))
    seen = []
    monkeypatch.setattr(runner, "run_container", lambda **kw: seen.append(kw["environ"]["CRON_SCHEDULE"]) or 0)
    assert runner.main() == 0
    assert seen == [""]


def test_signal_handler_creates_no_thread(monkeypatch):
    """Thread.start inside a handler can self-deadlock on threading's limbo lock."""
    import signal as signal_module

    from winnow import runner

    installed = {}
    monkeypatch.setattr(runner.signal, "signal", lambda signum, fn: installed.setdefault(signum, fn))
    stop = runner.StopEvent()
    runner.install_signal_handlers(stop)
    started = []
    monkeypatch.setattr(runner.threading.Thread, "start", lambda self: started.append(self.name))
    installed[signal_module.SIGTERM](signal_module.SIGTERM, None)
    assert started == []
    assert stop.is_set() and stop.signum == signal_module.SIGTERM
    assert stop.wait(5), "waiters are woken without a handler-created thread"


def test_interactive_terminal_keeps_default_ctrl_c(monkeypatch):
    """At a Rich prompt, Ctrl-C must abort (exit 130), not wait for Enter."""
    import signal as signal_module

    from winnow import runner

    installed = {}
    monkeypatch.setattr(runner.signal, "signal", lambda signum, fn: installed.setdefault(signum, fn))
    stop = runner.StopEvent()
    runner.install_signal_handlers(stop, interactive=True)
    assert signal_module.SIGINT not in installed
    assert signal_module.SIGTERM in installed
    installed[signal_module.SIGTERM](signal_module.SIGTERM, None)  # release the watcher thread
    assert stop.wait(5)


@pytest.mark.parametrize("mode_env,tty,expected", [
    ({}, True, True),
    ({}, False, False),
    ({"CRON_SCHEDULE": "0 3 * * *"}, True, False),
])
def test_main_interactive_only_for_run_once_on_a_terminal(runner_main, monkeypatch, mode_env, tty, expected):
    from winnow import runner

    monkeypatch.delenv("CRON_SCHEDULE", raising=False)
    for key, value in mode_env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(runner.sys.stdin, "isatty", lambda: tty, raising=False)
    seen = []
    monkeypatch.setattr(runner, "install_signal_handlers", lambda stop, interactive=False: seen.append(interactive))
    monkeypatch.setattr(runner, "run_container", lambda **kw: 0)
    assert runner.main() == 0
    assert seen == [expected]


def test_main_rejects_unsafe_explicit_status_dir_before_running(runner_main, monkeypatch):
    from winnow import cli, runner

    os.chmod(runner_main.status_dir, 0o755)
    monkeypatch.setattr(cli, "run_once", lambda **k: pytest.fail("ran without safe status"))
    assert runner.main() == 1


# ---- signal wiring in a real child process (pipe-synchronized, no sleeps) -------

_CHILD = r'''
import os, signal, sys, time
import requests
from winnow import runner
from winnow.http import RunCancelled, request_same_origin, stop_scope
from winnow.outcomes import RunOutcome

class Response:
    status_code = 200
    headers = {}
    def close(self):
        pass

def get(url, **kwargs):
    # In-flight request: blocks until the parent releases the response.
    print("DISPATCH " + url.rsplit("/", 1)[1], flush=True)
    sys.stdin.readline()
    return Response()

requests.get = get
stop = runner.StopEvent()
runner.install_signal_handlers(stop)
for signum in (signal.SIGTERM, signal.SIGINT):
    production = signal.getsignal(signum)
    def announce(n, frame, production=production):
        production(n, frame)
        # Unbuffered: a print here could re-enter an interrupted stdout write.
        os.write(1, b"SIGNAL %d\n" % n)
    signal.signal(signum, announce)

def run(token):
    outcome = RunOutcome()
    with stop_scope(token):
        try:
            for i in (1, 2):
                request_same_origin("GET", "http://svc.test/base/%d" % i, origin="http://svc.test/base")
                outcome.record("p", str(i), "uploaded", "http_accepted")
                print("BOOKKEEPING %d" % i, flush=True)
        except RunCancelled:
            outcome.run_error("cancelled")
            print("CANCELLED", flush=True)
    print("RUN DONE", flush=True)
    return outcome

status = runner.StatusWriter(base=sys.argv[1])
print("STATUS " + status.directory, flush=True)
status.start_heartbeat(clock=time.time)
try:
    code = runner.run_container(environ=dict(e.split("=", 1) for e in sys.argv[2:]), run=run, clock=time.time,
                                wait=stop.wait, status=status, stop=stop, exit_status=lambda o: 0)
finally:
    status.close()
sys.exit(code)
'''


def _spawn(tmp_path, *environ):
    env = {k: v for k, v in os.environ.items() if k != "CRON_SCHEDULE"}
    env["PYTHONPATH"] = str(ROOT)
    return subprocess.Popen(
        [sys.executable, "-c", _CHILD, str(tmp_path), *environ], env=env, text=True,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=1,
    )


def _read_until(process, prefix, seen):
    for line in process.stdout:
        seen.append(line.rstrip("\n"))
        if line.startswith(prefix):
            return line.rstrip("\n")
    raise AssertionError(f"child ended before {prefix!r}: {seen}")


def _finish(process, seen):
    # The bounded timeout is only a deadlock guard; synchronization is via pipes.
    out, err = process.communicate(timeout=30)
    seen.extend(out.splitlines())
    return err


@pytest.mark.parametrize(("signum", "expected"), [(15, 143), (2, 130)])
def test_signal_during_in_flight_dispatch_completes_bookkeeping_then_exits(tmp_path, signum, expected):
    import signal

    process = _spawn(tmp_path)
    seen = []
    status_dir = _read_until(process, "STATUS ", seen).split(" ", 1)[1]
    _read_until(process, "DISPATCH 1", seen)
    process.send_signal(signum)
    _read_until(process, f"SIGNAL {int(signal.Signals(signum))}", seen)
    process.stdin.write("release\n")  # the in-flight response now returns
    process.stdin.flush()
    err = _finish(process, seen)
    assert process.returncode == expected, err
    assert "BOOKKEEPING 1" in seen  # observed response fully accounted
    assert "CANCELLED" in seen
    assert not any(line.startswith("DISPATCH 2") for line in seen)  # no next dispatch
    assert seen.index("BOOKKEEPING 1") < seen.index("CANCELLED")
    assert not Path(status_dir).exists()  # status cleaned up, heartbeat joined


@pytest.mark.parametrize(("signum", "expected"), [(15, 143), (2, 130)])
def test_signal_while_scheduled_idle_exits_without_next_run(tmp_path, signum, expected):
    process = _spawn(tmp_path, "CRON_SCHEDULE=0 0 1 1 *")
    seen = []
    for _ in (1, 2):
        _read_until(process, "DISPATCH ", seen)
        process.stdin.write("release\n")
        process.stdin.flush()
    _read_until(process, "Next run:", seen)
    process.send_signal(signum)
    err = _finish(process, seen)
    assert process.returncode == expected, err
    assert sum(line == "RUN DONE" for line in seen) == 1
    assert "CANCELLED" not in seen



def test_main_rejects_a_boolean_typo_before_running(runner_main, monkeypatch, capsys):
    from winnow import cli, runner

    monkeypatch.setenv("DRY_RUN", "ture")
    monkeypatch.setenv("CRON_SCHEDULE", "0 3 * * *")
    monkeypatch.setattr(cli, "run_once", lambda **k: pytest.fail("ran with an unclear DRY_RUN"))
    monkeypatch.setattr(runner, "run_container", lambda **k: pytest.fail("scheduled with an unclear DRY_RUN"))
    assert runner.main() == 1
    assert "DRY_RUN='ture'" in capsys.readouterr().out



def test_scheduled_run_unloads_models_before_idle_by_default(monkeypatch):
    from winnow import embeddings, runner

    unloaded = []
    monkeypatch.setattr(embeddings, "unload_embedding_model", lambda: unloaded.append(True) or True)
    stop = runner.StopEvent()

    def run(_stop):
        return _ok()

    def stop_on_first_wait(_seconds):
        stop.request()

    code, _, _ = _container({"CRON_SCHEDULE": "0 3 * * 0"}, run, wait=stop_on_first_wait, stop=stop)
    assert code == 143
    assert unloaded == [True]


def test_scheduled_run_keeps_models_when_unload_disabled(monkeypatch):
    from winnow import embeddings, runner

    unloaded = []
    monkeypatch.setattr(embeddings, "unload_embedding_model", lambda: unloaded.append(True) or True)
    stop = runner.StopEvent()

    def stop_on_first_wait(_seconds):
        stop.request()

    code, _, _ = _container(
        {"CRON_SCHEDULE": "0 3 * * 0", "UNLOAD_MODELS_AFTER_RUN": "false"},
        lambda _stop: _ok(),
        wait=stop_on_first_wait,
        stop=stop,
    )
    assert code == 143
    assert unloaded == []


def test_main_rejects_invalid_embedding_backend(runner_main, monkeypatch, capsys):
    from winnow import cli, runner

    monkeypatch.setenv("EMBEDDING_BACKEND", "invalid-backend")
    monkeypatch.setattr(cli, "run_once", lambda **k: pytest.fail("ran with invalid EMBEDDING_BACKEND"))
    monkeypatch.setattr(runner, "run_container", lambda **k: pytest.fail("scheduled with invalid EMBEDDING_BACKEND"))
    assert runner.main() == 1
    assert "EMBEDDING_BACKEND" in capsys.readouterr().out


def test_models_are_unloaded_after_a_crashed_run_and_before_reporting_idle(monkeypatch):
    from winnow import embeddings, runner

    status, stop, seen = FakeStatus(), runner.StopEvent(), []
    monkeypatch.setattr(embeddings, "unload_embedding_model", lambda: seen.append(status.phases()[-1]))

    def crash(_stop):
        raise RuntimeError("boom")

    _container({"CRON_SCHEDULE": "0 3 * * 0"}, crash, wait=lambda _s: stop.request(), stop=stop, status=status)
    assert seen == ["running"]
    assert status.phases()[-2:] == ["idle", "stopping"]


@pytest.mark.parametrize("exported, dotenv, unloads", [
    (None, "false", 0),
    ("true", "false", 1),  # an exported value wins over .env
])
def test_main_honours_unload_setting_from_dotenv(runner_main, monkeypatch, exported, dotenv, unloads):
    from winnow import cli, embeddings, runner

    unloaded = []
    monkeypatch.setenv("CRON_SCHEDULE", "0 3 * * 0")
    if exported is not None:
        monkeypatch.setenv("UNLOAD_MODELS_AFTER_RUN", exported)

    def load_environment():
        if "UNLOAD_MODELS_AFTER_RUN" not in os.environ:
            monkeypatch.setenv("UNLOAD_MODELS_AFTER_RUN", dotenv)

    monkeypatch.setattr(cli, "load_environment", load_environment)
    monkeypatch.setattr(cli, "run_once", lambda **k: _ok())
    monkeypatch.setattr(embeddings, "unload_embedding_model", lambda: unloaded.append(True))
    monkeypatch.setattr(runner.StopEvent, "wait", lambda self, _seconds=None: self.request())
    assert runner.main() == 143
    assert len(unloaded) == unloads
