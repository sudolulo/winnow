"""Optional read-only HTTP endpoint of the container runner: /health and /metrics.

Counts live in the runner process only: they start at zero with it, and a manual
``docker exec ... winnow`` run is a different process that is not counted. No
response contains names, asset IDs, URLs or settings.
"""

import json
import os
import socketserver
import threading
from collections.abc import Callable, Iterable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .config import ConfigError

PORT_ENV = "WINNOW_HTTP_PORT"

_lock = threading.Lock()
_processed = 0
_queued = 0
_last_success = 0.0


def jobs_queued(count: int) -> None:
    """Set the number of person jobs waiting or in progress."""
    global _queued
    with _lock:
        _queued = count


def _finish(count: int) -> None:
    global _processed, _queued
    with _lock:
        _processed += count
        _queued = max(0, _queued - count)


def track_jobs(jobs: Iterable[dict]) -> Iterator[dict]:
    """Yield each job, counting it as processed once the caller moves past it.

    A job interrupted by an exception or a stop is not counted.
    """
    for job in jobs:
        yield job
        _finish(1)


def finish_queued_jobs() -> None:
    """Count what is still queued as processed, for runs with nothing to upload."""
    _finish(_queued)


def run_succeeded(at: float) -> None:
    global _last_success
    with _lock:
        _last_success = at


def render() -> str:
    """Current values in the Prometheus text exposition format."""
    with _lock:
        values = (
            ("winnow_jobs_processed_total", "counter",
             "Person jobs carried through to the end, with or without failures.", _processed),
            ("winnow_queue_depth", "gauge", "Person jobs waiting or in progress in the current run.", _queued),
            ("winnow_last_success_timestamp_seconds", "gauge",
             "Unix time the last run without failures finished; 0 if none since the runner started.",
             _last_success),
        )
    return "".join(
        f"# HELP {name} {text}\n# TYPE {name} {kind}\n{name} {value}\n" for name, kind, text, value in values
    )


def http_port() -> int | None:
    """Port from WINNOW_HTTP_PORT; None (endpoint off) when unset or blank."""
    raw = os.getenv(PORT_ENV, "").strip()
    if not raw:
        return None
    if not raw.isascii() or not raw.isdigit() or not 1 <= int(raw) <= 65535:
        raise ConfigError(f"{PORT_ENV}={raw!r} is not a port number from 1 to 65535.")
    return int(raw)


class _Handler(BaseHTTPRequestHandler):
    timeout = 5  # a silent client cannot hold its thread
    server: "MetricsServer"

    def do_GET(self) -> None:
        path = self.path.partition("?")[0]
        if path == "/health":
            healthy, message = self.server.health()
            body = json.dumps({"status": "healthy" if healthy else "unhealthy", "message": message}) + "\n"
            self._reply(200 if healthy else 503, "application/json", body)
        elif path == "/metrics":
            self._reply(200, "text/plain; version=0.0.4; charset=utf-8", render())
        else:
            self._reply(404, "text/plain; charset=utf-8", "not found\n")

    do_HEAD = do_GET

    def _reply(self, status: int, content_type: str, text: str) -> None:
        body = text.encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def version_string(self) -> str:
        return "winnow"

    def log_message(self, format, *args) -> None:
        pass  # probes every few seconds would drown the run log


class MetricsServer(ThreadingHTTPServer):
    """Serves in daemon threads; ``health`` returns (healthy, message)."""

    def __init__(self, port: int, health: Callable[[], tuple[bool, str]], *, host: str = "0.0.0.0"):
        self.health = health
        super().__init__((host, port), _Handler)
        self._thread = threading.Thread(target=self.serve_forever, name="winnow-http", daemon=True)
        self._thread.start()

    def server_bind(self) -> None:
        # HTTPServer.server_bind also does a reverse DNS lookup, which can hang startup.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = "winnow", self.socket.getsockname()[1]

    def handle_error(self, request, client_address) -> None:
        pass  # a client that disconnects is not a winnow failure

    def close(self) -> None:
        self.shutdown()
        self._thread.join()
        self.server_close()
