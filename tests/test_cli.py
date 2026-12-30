"""Offline CLI read-result boundaries; no configuration or model setup."""
from types import SimpleNamespace

import pytest

from winnow import cli
from winnow.immich_api import ApiReadError, AssetReadError


@pytest.fixture
def offline_cli(monkeypatch):
    config = SimpleNamespace(
        interactive_setup=lambda: None, validate=lambda: None,
        IMMICH_URL="http://immich.test", OUTPUT_DIR="unused", MERGE_DUPLICATE_PEOPLE=False,
    )
    monkeypatch.setattr(cli, "Config", config)
    monkeypatch.setattr(cli, "setup_logging", lambda **kwargs: None)
    monkeypatch.setattr(cli, "get_person_summary", lambda: {})
    monkeypatch.setattr(cli, "get_immich_version", lambda: None)
    monkeypatch.setattr(cli, "auto_configure", lambda people, **k: pytest.fail("unexpected job selection"))
    monkeypatch.setattr(
        cli, "interactive_configure", lambda people, **k: pytest.fail("unexpected job selection"),
    )
    monkeypatch.setattr(cli.sys, "argv", ["winnow"])
    monkeypatch.delenv("DRY_RUN", raising=False)
    monkeypatch.delenv("RESET_PERSON", raising=False)
    monkeypatch.delenv("TRACE_CROP_SIZE", raising=False)
    return config


def test_people_read_failure_returns_nonzero(monkeypatch, offline_cli):
    def fail():
        raise ApiReadError("people unavailable")
    monkeypatch.setattr(cli, "get_people", fail)
    assert cli.main() == 1


def test_valid_empty_people_returns_success(monkeypatch, offline_cli):
    monkeypatch.setattr(cli, "get_people", lambda: [])
    assert cli.main() == 0


def test_empty_post_merge_refetch_is_not_stale_fallback(monkeypatch, offline_cli):
    offline_cli.MERGE_DUPLICATE_PEOPLE = True
    monkeypatch.setattr(cli, "merge_people", lambda *args: True)
    calls = []
    monkeypatch.setattr(cli, "get_people", lambda: calls.append(1) or [])
    people = [{"id": "a", "name": "Alice", "assetCount": 4},
              {"id": "b", "name": "Alice", "assetCount": 2}]
    assert cli._handle_duplicate_people(people) == []
    assert calls == [1]


@pytest.mark.parametrize("fails", [False, True])
def test_post_merge_main_status_without_downstream_work(monkeypatch, offline_cli, fails):
    offline_cli.MERGE_DUPLICATE_PEOPLE = True
    initial = [{"id": "a", "name": "Alice", "assetCount": 4},
               {"id": "b", "name": "Alice", "assetCount": 2}]
    calls = []
    def read():
        calls.append(1)
        if len(calls) == 1:
            return initial
        if fails:
            raise ApiReadError("refetch unavailable")
        return []
    monkeypatch.setattr(cli, "get_people", read)
    monkeypatch.setattr(cli, "merge_people", lambda *args: True)
    monkeypatch.setattr(cli, "execute_jobs", lambda *a: pytest.fail("unexpected execution"))
    monkeypatch.setattr(cli, "upload_to_frigate", lambda *a: pytest.fail("unexpected upload"))
    assert cli.main() == (1 if fails else 0)
    assert len(calls) == 2


@pytest.mark.parametrize("interactive", [False, True])
def test_asset_read_failure_main_never_executes_partial_batch(monkeypatch, offline_cli, interactive):
    from winnow import jobs

    offline_cli.MIN_FACE_COUNT = 0
    offline_cli.YEARS_FILTER = 10
    monkeypatch.setattr(jobs, "Config", offline_cli)
    monkeypatch.setattr(jobs, "get_frigate_face_counts", lambda: None)
    monkeypatch.setattr(jobs, "get_person_summary", lambda: {})
    monkeypatch.setattr(jobs.IntPrompt, "ask", lambda *a, **k: 1)
    monkeypatch.setattr(jobs, "_build_job", lambda *a, **k: pytest.fail("partial assets selected"))
    def fail(person, **kwargs):
        raise AssetReadError("later page failed", [{"id": "diagnostic-only"}], 1000)
    monkeypatch.setattr(jobs, "fetch_all_assets", fail)
    monkeypatch.setattr(cli, "auto_configure", jobs.auto_configure)
    monkeypatch.setattr(cli, "interactive_configure", jobs.interactive_configure)
    monkeypatch.setattr(cli.sys, "stdin", SimpleNamespace(isatty=lambda: interactive))
    monkeypatch.delenv("AUTO_MODE", raising=False)
    monkeypatch.setattr(cli, "get_people", lambda: [{"id": "person", "name": "Alice"}])
    monkeypatch.setattr(cli, "execute_jobs", lambda *a: pytest.fail("partial batch executed"))
    monkeypatch.setattr(cli, "upload_to_frigate", lambda *a: pytest.fail("partial batch uploaded"))
    assert cli.main() == 1


def test_post_merge_refetch_failure_propagates(monkeypatch, offline_cli):
    offline_cli.MERGE_DUPLICATE_PEOPLE = True
    monkeypatch.setattr(cli, "merge_people", lambda *args: True)
    def fail():
        raise ApiReadError("refetch unavailable")
    monkeypatch.setattr(cli, "get_people", fail)
    with pytest.raises(ApiReadError):
        cli._handle_duplicate_people([
            {"id": "a", "name": "Alice", "assetCount": 4},
            {"id": "b", "name": "Alice", "assetCount": 2},
        ])


# --- Outcome reporting and partial/all-failed status -------------------------

def _diag(asset_id, person_id="p1", reason="target_unavailable"):
    from winnow.selection_errors import TargetEnrichmentError

    return TargetEnrichmentError(asset_id, person_id, reason)


def _run(events=(), person_errors=(), run_errors=()):
    from winnow.outcomes import RunOutcome

    run = RunOutcome()
    for person_id, asset_id, status, reason in events:
        run.record(person_id, asset_id, status, reason, name="Alice")
    for person_id, reason in person_errors:
        run.person_error(person_id, reason, name="Alice")
    for reason in run_errors:
        run.run_error(reason)
    return run


@pytest.fixture
def work_cli(monkeypatch, offline_cli):
    """Auto-mode main with fake jobs; fake executors return RunOutcome values."""
    state = SimpleNamespace(jobs=[], execute=_run(), upload=_run(), frigate="http://frigate.test", calls=[])
    monkeypatch.setattr(cli.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    monkeypatch.delenv("DRY_RUN", raising=False)
    monkeypatch.setattr(cli, "get_people", lambda: [{"id": "p1", "name": "Alice"}])
    monkeypatch.setattr(cli, "auto_configure", lambda people, **kwargs: state.jobs)
    monkeypatch.setattr(cli, "_show_preview", lambda jobs: None)
    monkeypatch.setattr(cli, "_get_frigate_url", lambda: state.frigate, raising=False)

    def execute(jobs):
        state.calls.append("execute")
        return state.execute

    def upload(jobs):
        state.calls.append("upload")
        return state.upload

    monkeypatch.setattr(cli, "execute_jobs", execute)
    monkeypatch.setattr(cli, "upload_to_frigate", upload)
    return state


def _job(diagnostics=()):
    return {"person": {"id": "p1", "name": "Alice"}, "assets": [{"id": "a"}], "limit": 1,
            "selection_diagnostics": list(diagnostics)}


_STAGED_A = ("p1", "a", "staged", "crop_published")
_UPLOADED_A = ("p1", "a", "uploaded", "http_accepted")


def test_clean_upload_run_keeps_success(work_cli):
    work_cli.jobs = [_job()]
    work_cli.execute = _run([_STAGED_A])
    work_cli.upload = _run([_UPLOADED_A])
    assert cli.main() == 0
    assert work_cli.calls == ["execute", "upload"]


def test_run_once_merges_both_phases_without_double_counting(work_cli):
    work_cli.jobs = [_job()]
    work_cli.execute = _run([_STAGED_A])
    work_cli.upload = _run([_STAGED_A, _UPLOADED_A, _UPLOADED_A])
    outcome = cli.run_once()
    (person,) = outcome.people
    assert [(o.asset_id, o.status) for o in person.assets] == [("a", "staged"), ("a", "uploaded")]
    assert outcome.exit_code(upload_required=True) == 0


def test_required_upload_failure_despite_staged_files_exits_1(work_cli, capsys):
    work_cli.jobs = [_job()]
    work_cli.execute = _run([_STAGED_A])
    work_cli.upload = _run([("p1", "a", "retryable_failure", "upload_failed")])
    assert cli.main() == 1
    assert "upload_failed" in capsys.readouterr().out


def test_staging_only_success_plus_target_failure_exits_2(work_cli, capsys):
    work_cli.frigate = None
    work_cli.jobs = [_job([_diag("bad-asset", reason="target_malformed")])]
    work_cli.execute = _run([_STAGED_A])
    assert cli.main() == 2
    out = capsys.readouterr().out
    assert "bad-asset" in out and "target_malformed" in out


def test_staging_only_failure_without_success_exits_1(work_cli):
    work_cli.frigate = None
    work_cli.jobs = [_job([_diag("bad-asset")])]
    assert cli.main() == 1


def test_uploaded_then_bookkeeping_failure_exits_2(work_cli, capsys):
    work_cli.jobs = [_job()]
    work_cli.execute = _run([_STAGED_A])
    work_cli.upload = _run([_UPLOADED_A], person_errors=[("p1", "bookkeeping_failed")])
    assert cli.main() == 2
    assert "bookkeeping_failed" in capsys.readouterr().out


def test_partial_selection_plus_upload_exits_2(work_cli):
    work_cli.jobs = [_job([_diag("bad")])]
    work_cli.execute = _run([_STAGED_A])
    work_cli.upload = _run([_UPLOADED_A])
    assert cli.main() == 2


def test_final_consumer_failure_for_every_asset_exits_1(work_cli, capsys):
    work_cli.jobs = [_job()]
    work_cli.execute = _run([("p1", "a", "retryable_failure", "target_ambiguous")])
    assert cli.main() == 1
    assert "target_ambiguous" in capsys.readouterr().out


def test_selection_and_final_consumer_same_failure_reported_once(work_cli, capsys):
    work_cli.jobs = [_job([_diag("bad", reason="target_malformed")])]
    work_cli.execute = _run([("p1", "bad", "retryable_failure", "target_malformed"), _STAGED_A])
    work_cli.upload = _run([_UPLOADED_A])
    assert cli.main() == 2
    assert capsys.readouterr().out.count("target_malformed") == 1


def test_person_tagged_on_several_faces_is_a_skip_not_a_failure(work_cli, capsys):
    work_cli.jobs = [_job([_diag("bad", reason="target_ambiguous")])]
    work_cli.execute = _run([_STAGED_A])
    work_cli.upload = _run([_UPLOADED_A])
    assert cli.main() == 0
    assert "target_ambiguous x1" in capsys.readouterr().out


@pytest.mark.parametrize("enabled, code", [(False, 1), (None, 0), (True, 0)])
def test_run_stops_early_only_when_frigate_face_recognition_is_off(work_cli, monkeypatch, enabled, code):
    work_cli.jobs = []
    monkeypatch.setattr(cli, "get_face_settings", lambda: (enabled, 0.9))
    if enabled is False:
        monkeypatch.setattr(cli, "get_people", lambda: pytest.fail("Immich read after an unusable Frigate"))
    assert cli.main() == code


def test_aggregate_selection_failure_reports_and_exits_1(work_cli, monkeypatch, capsys):
    from winnow.selection_errors import SelectionReadError

    def fail(people, **kwargs):
        raise SelectionReadError([_diag("x1"), _diag("x2", "p2", "target_malformed")])

    monkeypatch.setattr(cli, "auto_configure", fail)
    monkeypatch.setattr(cli, "execute_jobs", lambda *a, **k: pytest.fail("no jobs to execute"))
    assert cli.main() == 1
    out = capsys.readouterr().out
    assert "x1" in out and "x2" in out and "target_malformed" in out


def test_reported_asset_id_is_bounded(work_cli, capsys):
    work_cli.frigate = None
    long_id = "z" * 500
    work_cli.jobs = [_job([_diag(long_id)])]
    work_cli.execute = _run([_STAGED_A])
    assert cli.main() == 2
    assert long_id not in capsys.readouterr().out


_EXIT_CASES = {
    "eligible_noop": dict(jobs=False, expected=0),
    "one_accepted_one_failed": dict(
        execute=[_STAGED_A, ("p1", "b", "staged", "crop_published")],
        upload=[_UPLOADED_A, ("p1", "b", "retryable_failure", "upload_failed")], expected=2),
    "all_failed": dict(
        execute=[_STAGED_A],
        upload=[("p1", "a", "permanent_rejection", "frigate_rejected")], expected=1),
    "at_cap_skips_clean": dict(
        execute=[_STAGED_A], upload=[("p1", "a", "skipped", "at_cap")], expected=0, shown="at_cap"),
    "run_error_alone": dict(upload_run=["upload_aborted"], expected=1),
}


@pytest.mark.parametrize("case", sorted(_EXIT_CASES))
def test_exit_status_distinguishes_noop_partial_failure(work_cli, capsys, case):
    spec = _EXIT_CASES[case]
    work_cli.frigate = spec.get("frigate", "http://frigate.test")
    work_cli.jobs = [_job()] if spec.get("jobs", True) else []
    work_cli.execute = _run(spec.get("execute", ()), spec.get("execute_person", ()))
    work_cli.upload = _run(spec.get("upload", ()), spec.get("upload_person", ()), spec.get("upload_run", ()))
    assert cli.main() == spec["expected"]
    if "shown" in spec:
        assert spec["shown"] in capsys.readouterr().out


@pytest.mark.parametrize("failure", ["read", "config", "job_building"])
def test_exit_status_failures_before_work_exit_1(work_cli, monkeypatch, capsys, failure):
    if failure == "read":
        def read():
            raise ApiReadError("people unavailable")
        monkeypatch.setattr(cli, "get_people", read)
    elif failure == "config":
        def invalid():
            raise ValueError("Missing Immich URL or API Key.")
        work_cli_config = cli.Config
        work_cli_config.validate = invalid
    else:
        def build(people, **kwargs):
            raise RuntimeError("selector exploded with http://user:secret@host")
        monkeypatch.setattr(cli, "auto_configure", build)
    monkeypatch.setattr(cli, "execute_jobs", lambda *a, **k: pytest.fail("no execution"))
    assert cli.main() == 1
    assert "secret" not in capsys.readouterr().out


def test_staging_only_without_frigate_url_is_staged_never_uploaded(work_cli, monkeypatch):
    from winnow import executor

    work_cli.frigate = None
    work_cli.jobs = [dict(_job(), asset_map={"0.jpg": "a"})]
    work_cli.execute = _run([_STAGED_A])
    monkeypatch.setattr(executor, "_get_frigate_url", lambda: None)
    monkeypatch.setattr(cli, "upload_to_frigate", executor.upload_to_frigate)
    outcome = cli.run_once()
    statuses = [o.status for p in outcome.people for o in p.assets]
    assert "uploaded" not in statuses
    assert statuses == ["staged", "skipped"]
    assert outcome.exit_code(upload_required=False) == 0
    assert cli.main() == 0


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
def test_base_exceptions_propagate_from_run_once(work_cli, monkeypatch, error):
    work_cli.jobs = [_job()]

    def execute(jobs):
        raise error

    monkeypatch.setattr(cli, "execute_jobs", execute)
    with pytest.raises(error):
        cli.run_once()
    if error is SystemExit:
        with pytest.raises(SystemExit):
            cli.main()
    else:
        assert cli.main() == 130


def test_noninteractive_invalid_config_never_prompts(monkeypatch, offline_cli):
    monkeypatch.setattr(cli.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    offline_cli.interactive_setup = lambda: pytest.fail("prompted without a terminal")

    def invalid():
        raise ValueError("Missing Immich URL or API Key.")

    offline_cli.validate = invalid
    monkeypatch.setattr(cli, "get_people", lambda: pytest.fail("read with invalid config"))
    assert cli.main() == 1


def test_interactive_terminal_still_offers_setup(monkeypatch, offline_cli):
    monkeypatch.setattr(cli.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.delenv("AUTO_MODE", raising=False)
    monkeypatch.delenv("DRY_RUN", raising=False)
    called = []
    offline_cli.interactive_setup = lambda: called.append(1)
    monkeypatch.setattr(cli, "get_people", lambda: [])
    assert cli.main() == 0
    assert called == [1]


@pytest.mark.parametrize("mode", ["trace", "trace_invalid", "trace_read_failure", "help"])
def test_trace_and_help_need_no_secret_setup(monkeypatch, offline_cli, capsys, mode):
    from winnow import embeddings

    offline_cli.interactive_setup = lambda: pytest.fail("secret setup")
    offline_cli.validate = lambda: pytest.fail("secret validation")
    monkeypatch.setattr(cli, "get_people", lambda: pytest.fail("service read"))
    monkeypatch.setattr(embeddings, "get_insightface_app", lambda: pytest.fail("model load"))
    logging_calls = []
    monkeypatch.setattr(cli, "setup_logging", lambda **kwargs: logging_calls.append(kwargs))

    def find(size):
        if mode == "trace_read_failure":
            raise RuntimeError("tracker unreadable")
        return []

    monkeypatch.setattr(cli, "find_by_crop_dimension", find)
    if mode == "help":
        monkeypatch.setattr(cli.sys, "argv", ["winnow", "--help"])
        assert cli.main() == 0
        assert "DRY_RUN" in capsys.readouterr().out
        assert logging_calls == []
    else:
        monkeypatch.setenv("TRACE_CROP_SIZE", "abc" if mode == "trace_invalid" else "112")
        assert cli.main() == (0 if mode == "trace" else 1)
        assert [call.get("file_output") for call in logging_calls] == [False]


def test_console_only_logging_creates_no_file(tmp_path, monkeypatch):
    import logging

    from winnow import log_config

    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "output"))
    root = logging.getLogger()
    saved_handlers, saved_level = root.handlers[:], root.level
    try:
        log_config.setup_logging(file_output=False)
        assert not any(isinstance(h, logging.FileHandler) for h in root.handlers)
    finally:
        for handler in root.handlers[:]:
            root.removeHandler(handler)
        for handler in saved_handlers:
            root.addHandler(handler)
        root.setLevel(saved_level)
    assert not (tmp_path / "output").exists()


def test_unwritable_log_location_falls_back_to_console(tmp_path, monkeypatch):
    """A root-owned working directory must not stop a run (OUTPUT_DIR unset in the image)."""
    import logging

    from winnow import log_config

    monkeypatch.delenv("OUTPUT_DIR", raising=False)
    monkeypatch.chdir(tmp_path)

    def refuse(*args, **kwargs):
        raise PermissionError(13, "Permission denied", "./winnow.log")

    file_handler_type = logging.FileHandler
    monkeypatch.setattr(log_config.logging, "FileHandler", refuse)
    root = logging.getLogger()
    saved_handlers, saved_level = root.handlers[:], root.level
    try:
        log_config.setup_logging()
        assert not any(isinstance(h, file_handler_type) for h in root.handlers)
        assert any(type(h).__name__ == "RichHandler" for h in root.handlers)
    finally:
        for handler in root.handlers[:]:
            root.removeHandler(handler)
        for handler in saved_handlers:
            root.addHandler(handler)
        root.setLevel(saved_level)


def test_unwritable_cwd_log_falls_back_to_default_output_dir(tmp_path, monkeypatch):
    """Image upgrade: /app is root-owned but /app/frigate_train (default OUTPUT_DIR) is writable."""
    import logging
    from pathlib import Path

    from winnow import log_config

    monkeypatch.delenv("OUTPUT_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    real_handler = logging.FileHandler

    def cwd_refused(path, *args, **kwargs):
        if Path(path).resolve().parent == tmp_path.resolve():
            raise PermissionError(13, "Permission denied", path)
        return real_handler(path, *args, **kwargs)

    monkeypatch.setattr(log_config.logging, "FileHandler", cwd_refused)
    root = logging.getLogger()
    saved_handlers, saved_level = root.handlers[:], root.level
    try:
        log_config.setup_logging()
        files = [h for h in root.handlers if isinstance(h, real_handler)]
        assert [Path(h.baseFilename) for h in files] == [
            (tmp_path / "frigate_train" / "winnow.log").resolve()
        ]
    finally:
        for handler in root.handlers[:]:
            if isinstance(handler, real_handler):
                handler.close()
            root.removeHandler(handler)
        for handler in saved_handlers:
            root.addHandler(handler)
        root.setLevel(saved_level)


def test_writable_cwd_keeps_legacy_log_location(tmp_path, monkeypatch):
    import logging
    from pathlib import Path

    from winnow import log_config

    monkeypatch.delenv("OUTPUT_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    root = logging.getLogger()
    saved_handlers, saved_level = root.handlers[:], root.level
    try:
        log_config.setup_logging()
        files = [h for h in root.handlers if isinstance(h, logging.FileHandler)]
        assert [Path(h.baseFilename) for h in files] == [(tmp_path / "winnow.log").resolve()]
        assert not (tmp_path / "frigate_train").exists()
    finally:
        for handler in root.handlers[:]:
            if isinstance(handler, logging.FileHandler):
                handler.close()
            root.removeHandler(handler)
        for handler in saved_handlers:
            root.addHandler(handler)
        root.setLevel(saved_level)


@pytest.mark.parametrize("args,env,status", [
    (["--help"], {}, 0),
    ([], {"TRACE_CROP_SIZE": "abc"}, 1),
])
def test_module_entrypoint_propagates_status(tmp_path, args, env, status):
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    child_env = {
        "PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "PYTHONPATH": str(repo),
        "PYTHON_DOTENV_DISABLED": "1", "DATA_DIR": str(tmp_path / "data"),
        "OUTPUT_DIR": str(tmp_path / "output"), "INSIGHTFACE_HOME": str(tmp_path / "models"), **env,
    }
    result = subprocess.run(
        [sys.executable, "-m", "winnow", *args], cwd=tmp_path, env=child_env,
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120, check=False,
    )
    assert result.returncode == status, result.stderr[-2000:]
    assert not (tmp_path / "output").exists() and not (tmp_path / "data").exists()


def test_failed_post_merge_refetch_is_truthful(monkeypatch, offline_cli, capsys):
    offline_cli.MERGE_DUPLICATE_PEOPLE = True
    calls = []

    def read():
        calls.append(1)
        if len(calls) == 1:
            return [{"id": "a", "name": "Alice", "assetCount": 4}, {"id": "b", "name": "Alice", "assetCount": 2}]
        raise ApiReadError("refetch unavailable")

    monkeypatch.setattr(cli, "get_people", read)
    monkeypatch.setattr(cli, "merge_people", lambda *args: True)
    outcome = cli.run_once()
    assert outcome.errors == ["people_refetch_failed"]
    assert outcome.exit_code(upload_required=True) == 1
    out = capsys.readouterr().out
    assert "merged" in out.lower() and "re-fetch failed" in out.lower()


@pytest.mark.parametrize("counts, merges", [({"a": 2, "b": 9}, [("b", ["a"])]), ({"a": 2, "b": None}, [])])
def test_merge_survivor_uses_fetched_counts_and_is_never_guessed(monkeypatch, offline_cli, counts, merges):
    offline_cli.MERGE_DUPLICATE_PEOPLE = True
    calls = []
    monkeypatch.setattr(cli, "fetch_person_asset_count", counts.get)
    monkeypatch.setattr(cli, "merge_people", lambda *args: calls.append(args) or True)
    monkeypatch.setattr(cli, "get_people", lambda: [])
    outcome = cli.RunOutcome()
    cli._handle_duplicate_people([{"id": "a", "name": "Alice"}, {"id": "b", "name": "Alice"}], outcome=outcome)
    assert calls == merges
    assert outcome.errors == ([] if merges else ["merge_failed"])


@pytest.mark.parametrize("invalid", [True, -1])
def test_invalid_inline_count_excludes_group_even_after_other_merge(monkeypatch, offline_cli, invalid):
    offline_cli.MERGE_DUPLICATE_PEOPLE = True
    people = [{"id": "a1", "name": "Alice", "assetCount": invalid},
              {"id": "a2", "name": "Alice", "assetCount": 3},
              {"id": "b1", "name": "Bob", "assetCount": 0},
              {"id": "b2", "name": "Bob", "assetCount": 1}]
    merges = []
    monkeypatch.setattr(cli, "merge_people", lambda *args: merges.append(args) or True)
    monkeypatch.setattr(cli, "get_people", lambda: [people[0], people[1], people[3]])
    outcome = cli.RunOutcome()
    selected = cli._handle_duplicate_people(people, outcome=outcome)
    assert merges == [("b2", ["b1"])]
    assert selected == [people[3]]
    assert outcome.errors == ["merge_failed"]


def test_invalid_inline_count_never_selects_a_guess_in_dry_run(offline_cli):
    people = [{"id": "a", "name": "Alice", "assetCount": "9"},
              {"id": "b", "name": "Alice", "assetCount": "10"}]
    assert cli._handle_duplicate_people(people, dry_run=True) == []


def test_failed_merge_is_an_error_not_clean(monkeypatch, offline_cli):
    offline_cli.MERGE_DUPLICATE_PEOPLE = True
    monkeypatch.setattr(cli, "get_people", lambda: [
        {"id": "a", "name": "Alice", "assetCount": 4}, {"id": "b", "name": "Alice", "assetCount": 2}])
    monkeypatch.setattr(cli, "merge_people", lambda *args: False)
    monkeypatch.setattr(cli, "auto_configure", lambda people, **kwargs: [])
    monkeypatch.setattr(cli.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    outcome = cli.run_once()
    assert outcome.errors == ["merge_failed"]
    assert outcome.exit_code(upload_required=True) == 1


@pytest.mark.parametrize("value,expected", [("*", ("all",)), ("Alice", ("one", "Alice"))])
def test_ordinary_run_keeps_legacy_reset(monkeypatch, offline_cli, value, expected):
    monkeypatch.delenv("DRY_RUN", raising=False)
    monkeypatch.setenv("RESET_PERSON", value)
    calls = []
    monkeypatch.setattr(cli, "get_person_summary", lambda: {} if calls else {"Alice": {"uploaded": 1, "rejected": 0}})
    monkeypatch.setattr(cli, "reset_all_people", lambda: calls.append(("all",)))
    monkeypatch.setattr(cli, "reset_person", lambda name: calls.append(("one", name)))
    monkeypatch.setattr(cli, "get_people", lambda: [])
    assert cli.main() == 0
    assert calls == [expected]


# --- Dry run ------------------------------------------------------------------

def _tree(root):
    snapshot = {}
    for path in sorted(root.rglob("*")):
        stat = path.lstat()
        content = path.read_bytes() if path.is_file() and not path.is_symlink() else None
        snapshot[str(path.relative_to(root))] = (stat.st_mode, stat.st_mtime_ns, content)
    return snapshot


@pytest.fixture
def dry_run_env(tmp_path, monkeypatch):
    """Real Config/tracker/jobs/selection on isolated trees; every mutation is a sentinel."""
    from winnow import diversity, embeddings, jobs, reconcile
    from winnow import upload_tracker as ut
    from winnow.config import _Config

    data, output, models = tmp_path / "data", tmp_path / "output", tmp_path / "models"
    for env, path in (("DATA_DIR", data), ("OUTPUT_DIR", output), ("INSIGHTFACE_HOME", models)):
        monkeypatch.setenv(env, str(path))
    for key, value in (("DRY_RUN", "true"), ("RESET_PERSON", "*"), ("MERGE_DUPLICATE_PEOPLE", "true"),
                       ("MIN_FACE_COUNT", "0"), ("AUTO_MODE", "true"), ("ENABLE_CACHE", "true"),
                       ("IMMICH_URL", "http://immich.test"), ("API_KEY", "test-key")):
        monkeypatch.setenv(key, value)
    for key in ("STRATEGY", "LIMIT", "TRACE_CROP_SIZE", "ONLY_PEOPLE", "SKIP_PEOPLE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(cli.sys, "argv", ["winnow"])
    monkeypatch.setattr(cli.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    _Config.reset()
    ut._cache.clear()
    ut.mark_uploaded("old", person_name="Alice")
    (output / "Alice").mkdir(parents=True)
    (output / "Alice" / "0.jpg").write_bytes(b"existing crop")
    (models / "models" / "buffalo_l").mkdir(parents=True)
    (models / "models" / "buffalo_l" / "w.onnx").write_bytes(b"weights")
    (data / ".immich_config.json").write_text('{"IMMICH_URL": "http://immich.test"}')
    (data / "cache").mkdir()
    (data / "cache" / "entry").write_bytes(b"cached")

    mutations = []
    logging_calls = []
    cache_during_run = []
    monkeypatch.setattr(cli, "setup_logging", lambda **kwargs: logging_calls.append(kwargs))
    monkeypatch.setattr(cli, "get_immich_version", lambda: None)
    monkeypatch.setattr(cli, "get_people", lambda: [
        {"id": "a1", "name": "Alice", "assetCount": 9}, {"id": "a2", "name": "Alice", "assetCount": 1},
        {"id": "b1", "name": "Bob", "assetCount": 3}])
    monkeypatch.setattr(cli, "merge_people", lambda *a: mutations.append("merge"))
    monkeypatch.setattr(cli, "reset_all_people", lambda: mutations.append("reset_all"))
    monkeypatch.setattr(cli, "reset_person", lambda name: mutations.append("reset"))
    monkeypatch.setattr(cli, "execute_jobs", lambda *a, **k: mutations.append("execute"))
    monkeypatch.setattr(cli, "upload_to_frigate", lambda *a, **k: mutations.append("upload"))
    def counts():
        cache_during_run.append(cli.Config.ENABLE_CACHE)
        return {"Alice": 3, "Bob": 0}

    monkeypatch.setattr(jobs, "get_frigate_face_counts", counts)
    monkeypatch.setattr(jobs, "discover_immich_capabilities", lambda: SimpleNamespace(structured_search=False))
    monkeypatch.setattr(jobs, "fetch_all_assets", lambda person, **k: (
        [{"id": f"{person['id']}-{i}", "fileCreatedAt": f"2025-01-0{i + 1}T00:00:00Z"} for i in range(3)], 3))
    monkeypatch.setattr(reconcile, "enrich_asset_with_face_data", lambda asset, person: asset)
    monkeypatch.setattr(jobs, "is_embedding_available", lambda **k: True)
    monkeypatch.setattr(diversity, "is_embedding_available", lambda **k: True)
    monkeypatch.setattr(embeddings, "get_insightface_app", lambda: mutations.append("model_init"))
    monkeypatch.setattr(embeddings, "_insightface_loaded", False)
    monkeypatch.setattr(embeddings, "_insightface_app", None)
    yield SimpleNamespace(root=tmp_path, mutations=mutations, jobs=jobs, embeddings=embeddings,
                          logging_calls=logging_calls, cache_during_run=cache_during_run)
    _Config.reset()
    ut._cache.clear()


@pytest.mark.parametrize("reset", ["*", "Alice"])
def test_dry_run_never_resets_merges_or_uploads(dry_run_env, capsys, monkeypatch, reset):
    monkeypatch.setenv("RESET_PERSON", reset)
    before = _tree(dry_run_env.root)
    assert cli.main() == 0
    assert dry_run_env.mutations == []
    assert _tree(dry_run_env.root) == before
    assert [call.get("file_output") for call in dry_run_env.logging_calls] == [False]
    assert dry_run_env.cache_during_run == [False]
    assert cli.Config.ENABLE_CACHE is True, "ordinary cache default restored after the dry run"
    out = capsys.readouterr().out
    assert "no images will be downloaded" not in out.lower()
    assert "dry run" in out.lower()
    assert "smart preview" in out.lower()
    assert "Queued 3 images for Alice" in out and "Queued 3 images for Bob" in out
    # Nonmutating largest-only duplicate handling remains, with the skipped ID shown.
    assert "a2"[:8] in out


def test_dotenv_only_dry_run_is_honoured_before_any_mutation(dry_run_env, monkeypatch):
    """DRY_RUN supplied only through .env must be loaded before mode decisions."""
    from winnow import config

    monkeypatch.delenv("DRY_RUN", raising=False)
    monkeypatch.setattr(config, "load_dotenv", lambda *a, **k: monkeypatch.setenv("DRY_RUN", "true"))
    before = _tree(dry_run_env.root)
    assert cli.main() == 0
    assert dry_run_env.mutations == []
    assert _tree(dry_run_env.root) == before
    assert [call.get("file_output") for call in dry_run_env.logging_calls] == [False]


def test_dry_run_reuses_already_loaded_model_without_initializing(dry_run_env, monkeypatch):
    seen = []
    loaded = object()
    monkeypatch.setattr(dry_run_env.embeddings, "_insightface_loaded", True)
    monkeypatch.setattr(dry_run_env.embeddings, "_insightface_app", loaded)
    def select(assets, *args, selection_mode="smart", **kwargs):
        seen.append(selection_mode)
        return assets[:1]

    monkeypatch.setattr(dry_run_env.jobs, "select_diverse_assets", select)
    monkeypatch.setattr(dry_run_env.jobs, "load_embedding_model", lambda: True)
    assert cli.main() == 0
    assert dry_run_env.mutations == []
    assert seen and set(seen) == {"smart"}


def test_dry_run_with_selection_failure_exits_1_without_mutation(dry_run_env, monkeypatch):
    from winnow import reconcile
    from winnow.selection_errors import TargetEnrichmentError

    def enrich(asset, person):
        raise TargetEnrichmentError(asset["id"], person["id"], "target_unavailable")

    monkeypatch.setattr(reconcile, "enrich_asset_with_face_data", enrich)
    before = _tree(dry_run_env.root)
    assert cli.main() == 1
    assert dry_run_env.mutations == []
    assert _tree(dry_run_env.root) == before


@pytest.mark.parametrize("people", [[], [{"id": "p1", "name": ""}]])
@pytest.mark.parametrize("tracked", [False, True])
def test_losing_every_known_name_is_an_error_not_a_clean_run(monkeypatch, offline_cli, people, tracked):
    summary = {"Alice": {"uploaded": 1, "rejected": 0, "frigate_count": 1}} if tracked else {}
    monkeypatch.setattr(cli, "get_person_summary", lambda: summary)
    monkeypatch.setattr(cli, "get_people", lambda: people)
    monkeypatch.setattr(cli, "auto_configure", lambda *a, **k: [])
    assert cli.run_once().errors == (["no_named_people"] if tracked else [])


# --- Configuration errors, people filters and untrusted names -----------------

@pytest.mark.parametrize("name", ["DRY_RUN", "VERBOSE", "RETRY_REJECTED", "FORCE_CPU", "MERGE_DUPLICATE_PEOPLE"])
def test_boolean_typo_stops_before_any_service_call(monkeypatch, offline_cli, capsys, name):
    monkeypatch.setenv(name, "ture")
    monkeypatch.setattr(cli, "get_face_settings", lambda: pytest.fail("Frigate read"))
    monkeypatch.setattr(cli, "get_people", lambda: pytest.fail("Immich read"))
    assert cli.main() == 1
    out = capsys.readouterr().out
    assert "Configuration Error" in out and name in out


@pytest.mark.parametrize("interactive", [False, True])
@pytest.mark.parametrize("variable,value", [("SKIP_PEOPLE", "alice"), ("ONLY_PEOPLE", "BOB")])
def test_excluded_people_are_never_merged(monkeypatch, offline_cli, interactive, variable, value):
    offline_cli.MERGE_DUPLICATE_PEOPLE = True
    monkeypatch.setenv(variable, value)
    people = [{"id": "a1", "name": "Alice", "assetCount": 4}, {"id": "a2", "name": "Alice ", "assetCount": 2},
              {"id": "b1", "name": "Bob", "assetCount": 4}, {"id": "b2", "name": "Bob", "assetCount": 2}]
    merges, configured = [], []

    def merge(survivor, absorbed):
        merges.append((survivor, absorbed))
        return True

    monkeypatch.setattr(cli, "get_face_settings", lambda: (None, 0.9))
    monkeypatch.setattr(cli, "merge_people", merge)
    monkeypatch.setattr(cli, "get_people", lambda: [p for p in people if not merges or p["id"] != "b2"])
    monkeypatch.setattr(cli.sys, "stdin", SimpleNamespace(isatty=lambda: interactive))
    monkeypatch.setattr(cli, "interactive_configure" if interactive else "auto_configure",
                        lambda selected, **k: configured.extend(p["id"] for p in selected) or [])
    assert cli.main() == 0
    assert merges == [("b1", ["b2"])]
    assert configured == ["b1"]


ODD_NAME = "[/b] Bob"


@pytest.mark.parametrize("merge", [None, True, False, "uncounted"])
def test_duplicate_names_are_not_markup(monkeypatch, offline_cli, capsys, merge):
    offline_cli.MERGE_DUPLICATE_PEOPLE = merge is not None
    count = None if merge == "uncounted" else 3
    monkeypatch.setattr(cli, "fetch_person_asset_count", lambda pid: count)
    monkeypatch.setattr(cli, "merge_people", lambda *a: merge)
    monkeypatch.setattr(cli, "get_people", lambda: [])
    cli._handle_duplicate_people([{"id": "[/a]", "name": ODD_NAME}, {"id": "[/c]", "name": ODD_NAME}])
    assert ODD_NAME in capsys.readouterr().out


@pytest.mark.parametrize("url", ["https://dummy:private@immich.test", "https://immich.test/?private#fragment"])
def test_server_and_trace_hide_unsafe_immich_urls(monkeypatch, offline_cli, capsys, url):
    offline_cli.IMMICH_URL = url
    monkeypatch.setenv("IMMICH_URL", url)
    monkeypatch.setattr(cli, "get_people", lambda: [])
    monkeypatch.setattr(cli, "find_by_crop_dimension", lambda size: [
        {"person": "Alice", "width": 112, "height": 112, "asset_id": "asset-1"}])
    assert cli.main() == 0
    assert cli._handle_trace_crop("112") == 0
    out = capsys.readouterr().out
    assert "asset-1" in out
    assert not any(value in out for value in ("dummy", "private", "fragment"))


def test_trace_keeps_an_ordinary_immich_photo_link(monkeypatch, offline_cli, capsys):
    monkeypatch.setenv("IMMICH_URL", "https://immich.test:2283/base/")
    monkeypatch.setattr(cli, "find_by_crop_dimension", lambda size: [
        {"person": "Alice", "width": 112, "height": 112, "asset_id": "asset-1"}])
    assert cli._handle_trace_crop("112") == 0
    assert "https://immich.test:2283/base/photos/asset-1" in capsys.readouterr().out


def test_tracked_names_are_not_markup(monkeypatch, offline_cli, capsys):
    monkeypatch.setattr(cli, "get_person_summary", lambda: {ODD_NAME: {"uploaded": 1, "rejected": 0}})
    monkeypatch.setattr(cli, "reset_person", lambda name: None)
    monkeypatch.setattr(cli, "get_people", lambda: [])
    monkeypatch.setenv("RESET_PERSON", ODD_NAME)
    assert cli.run_once().errors == ["no_named_people"]
    assert capsys.readouterr().out.count(ODD_NAME) == 2

    monkeypatch.setattr(cli, "find_by_crop_dimension", lambda size: [{
        "person": ODD_NAME, "width": 112, "height": 112, "asset_id": "a", "frigate_filename": "[/x].webp"}])
    assert cli._handle_trace_crop("112") == 0
    out = capsys.readouterr().out
    assert ODD_NAME in out and "[/x].webp" in out


def test_console_log_messages_are_not_markup(monkeypatch, capsys):
    import logging

    from winnow import log_config

    root = logging.getLogger()
    saved_handlers, saved_level = root.handlers[:], root.level
    root.handlers = []
    try:
        log_config.setup_logging(file_output=False)
        logging.getLogger("winnow.test").warning("%s and [red]Al[/red]", ODD_NAME)
    finally:
        root.handlers = saved_handlers
        root.setLevel(saved_level)
    assert f"{ODD_NAME} and [red]Al[/red]" in capsys.readouterr().out
