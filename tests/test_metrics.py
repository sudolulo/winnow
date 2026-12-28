"""Runner HTTP pages over a real loopback socket, and what the metrics count."""

import http.client
import re
import socket

import pytest

from winnow import metrics
from winnow.outcomes import RunOutcome


@pytest.fixture(autouse=True)
def fresh_metrics(monkeypatch):
    for name in ("_processed", "_queued", "_last_success"):
        monkeypatch.setattr(metrics, name, 0)


def values():
    return {
        name: float(value)
        for name, value in re.findall(r"^winnow_(\w+) (\S+)$", metrics.render(), re.M)
    }


@pytest.fixture
def server():
    state = {"health": (True, "scheduled runner idle")}
    server = metrics.MetricsServer(0, lambda: state["health"], host="127.0.0.1")
    server.state = state
    yield server
    server.close()


def request(server, path, method="GET"):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        connection.request(method, path)
        response = connection.getresponse()
        return response.status, response.getheader("Content-Type"), response.read().decode()
    finally:
        connection.close()


def test_health_page_follows_the_runner_health(server):
    status, content_type, body = request(server, "/health")
    assert (status, content_type) == (200, "application/json")
    assert '"status": "healthy"' in body

    server.state["health"] = (False, "stale heartbeat (300s)")
    status, _, body = request(server, "/health")
    assert status == 503
    assert "stale heartbeat" in body


def test_metrics_page_is_prometheus_text(server):
    metrics.run_succeeded(1767225600.5)
    status, content_type, body = request(server, "/metrics")
    assert status == 200
    assert content_type.startswith("text/plain; version=0.0.4")
    assert "# TYPE winnow_jobs_processed_total counter\nwinnow_jobs_processed_total 0\n" in body
    assert "# TYPE winnow_queue_depth gauge\nwinnow_queue_depth 0\n" in body
    assert "\nwinnow_last_success_timestamp_seconds 1767225600.5\n" in body


def test_pages_are_read_only_and_nothing_else_is_served(server):
    assert request(server, "/")[0] == 404
    assert request(server, "/metrics", "POST")[0] == 501
    assert request(server, "/metrics", "HEAD")[::2] == (200, "")


@pytest.mark.parametrize("raw,expected", [(None, None), (" ", None), ("9108", 9108)])
def test_port_setting(monkeypatch, raw, expected):
    if raw is not None:
        monkeypatch.setenv("WINNOW_HTTP_PORT", raw)
    assert metrics.http_port() == expected


@pytest.mark.parametrize("raw", ["0", "65536", "http"])
def test_invalid_port_is_a_configuration_error(monkeypatch, raw):
    from winnow.config import ConfigError

    monkeypatch.setenv("WINNOW_HTTP_PORT", raw)
    with pytest.raises(ConfigError, match="WINNOW_HTTP_PORT"):
        metrics.http_port()


def test_interrupted_job_is_not_counted_as_processed():
    metrics.jobs_queued(3)
    with pytest.raises(RuntimeError):
        for job in metrics.track_jobs([{"n": 1}, {"n": 2}, {"n": 3}]):
            if job["n"] == 2:
                raise RuntimeError
    assert values()["jobs_processed_total"] == 1
    assert values()["queue_depth"] == 2


def test_staging_only_upload_phase_counts_every_job(monkeypatch):
    from winnow import executor

    monkeypatch.setattr(executor, "_get_frigate_url", lambda: "")
    metrics.jobs_queued(2)
    executor.upload_to_frigate([{"person": {"id": "a", "name": "A"}}, {"person": {"id": "b", "name": "B"}}])
    assert values()["jobs_processed_total"] == 2
    assert values()["queue_depth"] == 0


@pytest.mark.parametrize("error", [None, RuntimeError("boom"), KeyboardInterrupt()])
def test_run_sets_the_queue_and_always_leaves_it_empty(monkeypatch, error):
    from winnow import cli

    seen = []

    def execute(jobs):
        seen.append(values()["queue_depth"])
        if error is not None:
            raise error
        return RunOutcome()

    def run(outcome):
        cli._run_validated(outcome, auto_mode=True, dry_run=False)

    person = {"id": "a", "name": "A"}
    monkeypatch.setattr(cli, "_run", run)
    monkeypatch.setattr(cli, "get_person_summary", dict)
    monkeypatch.setattr(cli, "get_immich_version", lambda: None)
    monkeypatch.setattr(cli, "get_people", lambda: [person])
    monkeypatch.setattr(cli, "auto_configure", lambda *a, **k: [{"person": person, "assets": [], "limit": 0}] * 2)
    monkeypatch.setattr(cli, "execute_jobs", execute)
    monkeypatch.setattr(cli, "upload_to_frigate", lambda jobs: RunOutcome())
    if isinstance(error, KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            cli.run_once()
    else:
        cli.run_once()
    assert seen == [2]
    assert values()["queue_depth"] == 0


def test_only_a_run_without_failures_is_a_success():
    from winnow import runner

    class Status:
        def write(self, **kwargs):
            pass

    def once(outcome, now):
        runner.run_container(
            environ={}, run=lambda stop: outcome, clock=lambda: now, wait=lambda s: None, status=Status(),
            stop=runner.StopEvent(), exit_status=lambda o: o.exit_code(upload_required=True),
        )

    failed = RunOutcome()
    failed.run_error("run_failed")
    once(RunOutcome(), 1000.0)
    once(failed, 2000.0)
    assert values()["last_success_timestamp_seconds"] == 1000.0


@pytest.fixture
def runner_main(monkeypatch, tmp_path):
    from winnow import cli, log_config, runner

    tmp_path.chmod(0o700)
    monkeypatch.setenv("WINNOW_STATUS_DIR", str(tmp_path))
    monkeypatch.setattr(runner, "install_signal_handlers", lambda *a, **k: None)
    monkeypatch.setattr(runner, "_check_models", lambda: None)
    monkeypatch.setattr(log_config, "setup_logging", lambda **k: None)
    monkeypatch.setattr(runner.sys, "argv", ["winnow-runner"])
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    monkeypatch.setenv("WINNOW_HTTP_PORT", str(port))
    return runner, cli, port


def test_runner_serves_its_own_health_during_a_run_and_then_closes(runner_main, monkeypatch):
    runner, cli, port = runner_main
    seen = []

    def run_once(*, stop):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        connection.request("GET", "/health")
        response = connection.getresponse()
        seen.append((response.status, response.read().decode()))
        connection.close()
        return RunOutcome()

    monkeypatch.setattr(cli, "run_once", run_once)
    assert runner.main() == 0
    assert seen[0][0] == 200 and "once runner running" in seen[0][1]
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(("127.0.0.1", port), timeout=5)


def test_runner_exits_when_the_port_is_taken(runner_main, monkeypatch, capsys):
    runner, cli, port = runner_main
    monkeypatch.setattr(cli, "run_once", lambda **k: pytest.fail("must not run"))
    with socket.socket() as taken:
        taken.bind(("0.0.0.0", port))
        taken.listen()
        assert runner.main() == 1
    assert "WINNOW_HTTP_PORT" in capsys.readouterr().out
