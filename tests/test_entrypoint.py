"""Container entrypoint hands the whole lifetime to the packaged runner."""

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _run_entrypoint(tmp_path, *, status: int, schedule: str | None):
    fake_runner = tmp_path / "winnow-runner"
    # Report the CRON_SCHEDULE the runner sees (unset vs empty must survive) and
    # its PID, so the test can tell exec replaced the shell.
    fake_runner.write_text(
        '#!/bin/bash\necho "RUNNER schedule=${CRON_SCHEDULE+set}:${CRON_SCHEDULE-} pid=$$"\n'
        f"exit {status}\n"
    )
    fake_runner.chmod(0o755)
    script = (ROOT / "entrypoint.sh").read_text()
    script = script.replace("/app/.venv/bin/winnow-runner", str(fake_runner))
    entry = tmp_path / "entrypoint.sh"
    entry.write_text(script)
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    if schedule is not None:
        env["CRON_SCHEDULE"] = schedule
    process = subprocess.Popen(
        ["bash", str(entry)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    stdout, stderr = process.communicate(timeout=30)
    return process, stdout


@pytest.mark.parametrize(("schedule", "seen"), [
    (None, "schedule=:"), ("", "schedule=set:"), ("0 3 * * *", "schedule=set:0 3 * * *"),
])
@pytest.mark.parametrize("status", [0, 1, 2])
def test_entrypoint_execs_runner_and_propagates_status(tmp_path, schedule, seen, status):
    process, stdout = _run_entrypoint(tmp_path, status=status, schedule=schedule)
    assert process.returncode == status
    assert f"RUNNER {seen} pid={process.pid}" in stdout
    assert stdout.count("RUNNER") == 1  # no separate startup run or second process


def test_entrypoint_has_no_separate_startup_or_manual_sleep():
    script = (ROOT / "entrypoint.sh").read_text()
    assert "sleep" not in script
    assert "scheduler.py" not in script
    assert "/app/.venv/bin/winnow\n" not in script and "/app/.venv/bin/winnow " not in script
