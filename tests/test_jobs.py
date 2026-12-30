"""Tests for job strategy resolution and env var handling."""

import pytest


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Ensure LIMIT and STRATEGY are unset before each test."""
    monkeypatch.delenv("LIMIT", raising=False)
    monkeypatch.delenv("STRATEGY", raising=False)


@pytest.mark.parametrize("counts,dry_run", [({"Alice": 4, "Bob": 0}, False), ({}, False), (None, False),
                                               ({"Alice": 4}, True)])
def test_count_refresh_order_and_dry_run(monkeypatch, counts, dry_run):
    """Catch per-person writes, changed observations, reordering, and dry-run writes."""
    from types import SimpleNamespace

    from winnow import jobs

    events = []
    monkeypatch.setattr(jobs, "Config", SimpleNamespace(
        MIN_FACE_COUNT=0, YEARS_FILTER=0, MAX_AUTO_IMAGES=0, QUALITY_REPLACEMENT=False,
    ))
    monkeypatch.setattr(jobs, "get_frigate_face_counts", lambda: events.append("lookup") or counts)
    monkeypatch.setattr(jobs, "update_frigate_counts", lambda value: events.append(("persist", value)))
    monkeypatch.setattr(jobs, "get_person_summary", lambda: events.append("summary") or {})
    monkeypatch.setattr(
        jobs, "discover_immich_capabilities",
        lambda: events.append("capabilities") or SimpleNamespace(structured_search=False),
    )
    monkeypatch.setattr(jobs, "fetch_all_assets", lambda *a, **k: (events.append("assets") or ([], 0)))
    monkeypatch.setattr(jobs, "filter_recent_assets", lambda assets, **kwargs: assets)
    jobs.auto_configure([{"id": "p", "name": "Alice"}], dry_run=dry_run)
    expected = ["lookup"]
    if counts is not None and not dry_run:
        expected.append(("persist", counts))
    expected.extend(["summary", "capabilities", "assets"])
    assert events == expected


@pytest.mark.parametrize("interactive", [False, True])
def test_asset_read_failure_never_selects_partial_work(monkeypatch, interactive):
    from types import SimpleNamespace

    from winnow import jobs
    from winnow.immich_api import AssetReadError, ImmichCapabilities

    monkeypatch.setattr(jobs, "discover_immich_capabilities", lambda: ImmichCapabilities(None), raising=False)
    monkeypatch.setattr(jobs, "Config", SimpleNamespace(MIN_FACE_COUNT=0, YEARS_FILTER=10, IMMICH_URL="http://immich.test"))
    monkeypatch.setattr(jobs, "get_frigate_face_counts", lambda: None)
    monkeypatch.setattr(jobs, "get_person_summary", lambda: {})
    monkeypatch.setattr(jobs.IntPrompt, "ask", lambda *a, **k: 1)
    monkeypatch.setattr(jobs, "_build_job", lambda *a, **k: pytest.fail("partial data selected"))
    monkeypatch.setattr(jobs, "is_embedding_available", lambda: pytest.fail("model initialization"))
    def fail(person, **kwargs):
        raise AssetReadError("later page failed", [{"id": "diagnostic-only"}], 1000)
    monkeypatch.setattr(jobs, "fetch_all_assets", fail)
    people = [{"id": "person", "name": "Alice"}]
    with pytest.raises(AssetReadError) as error:
        (jobs.interactive_configure if interactive else jobs.auto_configure)(people)
    assert error.value.partial_assets == [{"id": "diagnostic-only"}]


@pytest.mark.parametrize("interactive,years", [(False, 2), (True, 7), (False, 0), (True, 0)])
def test_jobs_share_one_selected_cutoff(monkeypatch, interactive, years):
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace

    from winnow import jobs
    from winnow.immich_api import ImmichCapabilities

    monkeypatch.setattr(jobs, "discover_immich_capabilities", lambda: ImmichCapabilities(None), raising=False)
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    clocks = []
    class Clock:
        @staticmethod
        def now(tz):
            clocks.append(tz)
            return now
    monkeypatch.setattr(jobs, "datetime", Clock)
    monkeypatch.setattr(jobs, "Config", SimpleNamespace(YEARS_FILTER=2 if interactive else years, MIN_FACE_COUNT=1, IMMICH_URL="http://immich.test"))
    monkeypatch.setattr(jobs.IntPrompt, "ask", lambda prompt, **k: 1 if prompt == "Enter Number" else years)
    monkeypatch.setattr(jobs.Confirm, "ask", lambda *a, **k: False)
    monkeypatch.setattr(jobs, "get_frigate_face_counts", lambda: None)
    monkeypatch.setattr(jobs, "get_person_summary", lambda: {})
    monkeypatch.setattr(jobs, "filter_already_uploaded", lambda *a, **k: [])
    seen = []
    def fetch(person, *, cutoff, **kwargs):
        seen.append(cutoff)
        return [], 0
    def filter_assets(assets, *, cutoff):
        assert cutoff is seen[0]
        return []
    monkeypatch.setattr(jobs, "fetch_all_assets", fetch)
    monkeypatch.setattr(jobs, "filter_recent_assets", filter_assets)
    (jobs.interactive_configure if interactive else jobs.auto_configure)([{"id": "p", "name": "Alice"}])
    assert seen == [now - timedelta(days=365 * years) if years else None]
    assert len(clocks) == (1 if years else 0)


@pytest.fixture
def tagged_count_scenario(monkeypatch):
    """Run real job/API codecs; only transport and downstream side effects are fake."""
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from winnow import immich_api, jobs

    now = datetime(2026, 1, 1, tzinfo=timezone.utc)

    class Clock:
        @staticmethod
        def now(tz):
            return now

    monkeypatch.setattr(jobs, "datetime", Clock)
    config = SimpleNamespace(
        MIN_FACE_COUNT=3, YEARS_FILTER=2, MAX_AUTO_IMAGES=100, QUALITY_REPLACEMENT=False,
        IMMICH_URL="http://immich.test",
    )
    monkeypatch.setattr(jobs, "Config", config)
    monkeypatch.setattr(jobs, "get_frigate_face_counts", lambda: None)
    monkeypatch.setattr(jobs, "get_person_summary", lambda: {})
    monkeypatch.setattr(jobs, "is_embedding_available", lambda: False)
    monkeypatch.setattr(jobs, "load_embedding_model", lambda: pytest.fail("model initialization"))
    monkeypatch.setattr(jobs, "_perform_selection", lambda assets, *a, **k: assets)
    monkeypatch.setattr(jobs, "filter_already_uploaded", lambda ids, **k: ids)
    for key in ("ONLY_PEOPLE", "SKIP_PEOPLE", "RETRY_REJECTED", "AUTO_MODE"):
        monkeypatch.delenv(key, raising=False)
    recent = {"id": "recent", "fileCreatedAt": "2025-12-01T00:00:00Z"}
    old = [{"id": f"old-{i}", "fileCreatedAt": "2000-01-01T00:00:00Z"} for i in range(2)]
    calls = []
    state = SimpleNamespace(structured=True, tagged=[*old, recent], count_failure=False)

    def request(method, url, **kwargs):
        calls.append((method, url, kwargs))
        if method == "GET":
            assert url.endswith("/api/server/version")
            body = dict(major=3, minor=4, patch=2 if state.structured else 1,
                        prerelease=None, featureLevel=2)
        else:
            assert method == "POST" and url.endswith("/api/search/metadata")
            payload = kwargs["json"]
            if "filter" in payload:
                # Return the response to the exact existing candidate query, not a
                # mocked job count: old tagged assets cannot satisfy takenAt.gt.
                assert payload == {
                    "size": 1000, "withExif": True,
                    "filter": {"personIds": {"any": ["p"]}, "type": {"eq": "IMAGE"},
                               "visibility": {"eq": "timeline"}, "trashedAt": {"eq": None},
                               "takenAt": {"gt": "2024-01-02T00:00:00+00:00"}},
                }
                body = {"assets": {"items": [recent], "nextCursor": None}}
            else:
                assert payload == {"personIds": ["p"], "size": 1000, "page": 1}
                if state.count_failure:
                    return SimpleNamespace(ok=False, json=lambda: pytest.fail("decode failed HTTP"))
                body = {"assets": {"items": state.tagged}}
        return SimpleNamespace(ok=True, json=lambda: body)

    monkeypatch.setattr(immich_api, "request_same_origin", request)
    return SimpleNamespace(
        jobs=jobs, config=config, state=state, calls=calls, recent=recent,
        people=[{"id": "p", "name": "Alice"}],
    )


@pytest.mark.parametrize("structured", [False, True])
@pytest.mark.parametrize("tagged_count", [2, 3])
def test_min_face_count_uses_tagged_observation_not_recent_candidates(
    tagged_count_scenario, structured, tagged_count,
):
    scenario = tagged_count_scenario
    scenario.state.structured = structured
    scenario.state.tagged = scenario.state.tagged[-tagged_count:]
    result = scenario.jobs.auto_configure(scenario.people)
    assert [job["assets"] for job in result] == ([[scenario.recent]] if tagged_count == 3 else [])
    posts = [kwargs["json"] for method, _, kwargs in scenario.calls if method == "POST"]
    assert len(posts) == (2 if structured else 1)
    assert sum(method == "GET" for method, _, _ in scenario.calls) == 1
    if structured:
        assert "filter" in posts[0]
        assert "filter" not in posts[1]  # separate legacy observation, never a new structured contract


@pytest.mark.parametrize("threshold", [0, 1])
@pytest.mark.parametrize("structured", [False, True])
def test_min_face_count_disabled_or_already_reached_needs_no_count_read(
    tagged_count_scenario, threshold, structured,
):
    scenario = tagged_count_scenario
    scenario.state.structured = structured
    scenario.config.MIN_FACE_COUNT = threshold
    result = scenario.jobs.auto_configure(scenario.people)
    assert [job["assets"] for job in result] == [[scenario.recent]]
    assert [method for method, _, _ in scenario.calls] == ["GET", "POST"]


def test_tagged_count_read_failure_is_typed_before_selection(tagged_count_scenario, monkeypatch):
    from winnow.immich_api import AssetReadError

    scenario = tagged_count_scenario
    scenario.state.count_failure = True
    monkeypatch.setattr(scenario.jobs, "is_embedding_available", lambda: pytest.fail("model probe"))
    monkeypatch.setattr(scenario.jobs, "_build_job", lambda *a, **k: pytest.fail("candidate selected"))
    with pytest.raises(AssetReadError):
        scenario.jobs.auto_configure(scenario.people)
    assert [method for method, _, _ in scenario.calls] == ["GET", "POST", "POST"]


def test_tagged_count_failure_main_returns_nonzero_without_processing(tagged_count_scenario, monkeypatch):
    from types import SimpleNamespace

    from winnow import cli

    scenario = tagged_count_scenario
    scenario.state.count_failure = True
    monkeypatch.setattr(cli, "Config", SimpleNamespace(
        interactive_setup=lambda: None, validate=lambda: None,
        IMMICH_URL="http://immich.test", OUTPUT_DIR="unused", MERGE_DUPLICATE_PEOPLE=False,
    ))
    monkeypatch.setattr(cli, "setup_logging", lambda **k: None)
    monkeypatch.setattr(cli, "get_immich_version", lambda: None)
    monkeypatch.setattr(cli, "get_person_summary", lambda: {})
    monkeypatch.setattr(cli, "get_people", lambda: scenario.people)
    monkeypatch.setattr(cli, "auto_configure", scenario.jobs.auto_configure)
    monkeypatch.setattr(cli.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    for key in ("RESET_PERSON", "TRACE_CROP_SIZE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(scenario.jobs, "is_embedding_available", lambda: pytest.fail("model probe"))
    monkeypatch.setattr(cli, "execute_jobs", lambda *a, **k: pytest.fail("processing"))
    monkeypatch.setattr(cli, "upload_to_frigate", lambda *a, **k: pytest.fail("upload"))
    assert cli.main() == 1
    assert [method for method, _, _ in scenario.calls] == ["GET", "POST", "POST"]


def test_resolve_strategy_default_auto():
    from winnow.jobs import _resolve_strategy
    limit, mode = _resolve_strategy("auto", has_embedding=True)
    assert limit == "auto"
    assert mode == "smart"


def test_resolve_strategy_standard():
    from winnow.jobs import _resolve_strategy
    limit, mode = _resolve_strategy("standard", has_embedding=True)
    assert limit == 30
    assert mode == "smart"


def test_resolve_strategy_broad():
    from winnow.jobs import _resolve_strategy
    limit, mode = _resolve_strategy("broad", has_embedding=True)
    assert limit == 100
    assert mode == "smart"


def test_resolve_strategy_custom_limit_env(monkeypatch):
    monkeypatch.setenv("LIMIT", "50")
    from winnow.jobs import _resolve_strategy
    limit, mode = _resolve_strategy("auto", has_embedding=True)
    assert limit == 50
    assert mode == "smart"


def test_resolve_strategy_limit_overrides_strategy(monkeypatch):
    monkeypatch.setenv("LIMIT", "25")
    from winnow.jobs import _resolve_strategy
    limit, mode = _resolve_strategy("broad", has_embedding=True)
    assert limit == 25


def test_resolve_strategy_no_embedding_falls_back_to_time():
    from winnow.jobs import _resolve_strategy
    limit, mode = _resolve_strategy("auto", has_embedding=False)
    assert mode == "time"
    assert isinstance(limit, int)


def test_resolve_strategy_no_embedding_respects_limit(monkeypatch):
    monkeypatch.setenv("LIMIT", "60")
    from winnow.jobs import _resolve_strategy
    limit, mode = _resolve_strategy("auto", has_embedding=False)
    assert limit == 60
    assert mode == "time"


def test_resolve_strategy_unknown_falls_back_to_auto():
    from winnow.jobs import _resolve_strategy
    limit, mode = _resolve_strategy("unknown-strategy", has_embedding=True)
    assert limit == "auto"
    assert mode == "smart"


# --- Target-enrichment diagnostics through both job builders -----------------

def _target_error(asset_id, person_id="p1", reason="target_unavailable"):
    from winnow.selection_errors import TargetEnrichmentError

    return TargetEnrichmentError(asset_id, person_id, reason)


@pytest.fixture
def selection_scenario(monkeypatch):
    """Both builders with fake reads; the selector is a per-person fake."""
    from types import SimpleNamespace

    from winnow import jobs
    from winnow.selection_errors import SelectionReadError

    monkeypatch.setattr(jobs, "Config", SimpleNamespace(
        MIN_FACE_COUNT=0, YEARS_FILTER=0, MAX_AUTO_IMAGES=5, QUALITY_REPLACEMENT=False,
        IMMICH_URL="http://immich.test",
    ))
    monkeypatch.setattr(jobs, "get_frigate_face_counts", lambda: None)
    monkeypatch.setattr(jobs, "get_person_summary", lambda: {})
    monkeypatch.setattr(jobs, "discover_immich_capabilities", lambda: SimpleNamespace(structured_search=False))
    monkeypatch.setattr(
        jobs, "fetch_all_assets",
        lambda person, **k: ([{"id": f"{person['id']}-good"}, {"id": f"{person['id']}-bad"}], 2),
    )
    monkeypatch.setattr(jobs, "filter_recent_assets", lambda assets, **k: assets)
    monkeypatch.setattr(jobs, "filter_already_uploaded", lambda ids, **k: ids)
    monkeypatch.setattr(jobs, "_get_frigate_url", lambda: None)
    monkeypatch.setattr(jobs, "is_embedding_available", lambda: False)
    monkeypatch.setattr(jobs, "load_embedding_model", lambda: None)
    for key in ("ONLY_PEOPLE", "SKIP_PEOPLE", "RETRY_REJECTED"):
        monkeypatch.delenv(key, raising=False)
    state = SimpleNamespace(all_failed=set(), lists=[])

    def select(assets, limit, name, selection_mode="smart", person_id=None, progress_callback=None,
               fetch_fn=None, *, diagnostics=None):
        assert isinstance(diagnostics, list), "builder must pass a caller-owned diagnostics list"
        state.lists.append(diagnostics)
        if person_id in state.all_failed:
            errors = [_target_error(a["id"], person_id) for a in assets]
            diagnostics.extend(errors)
            raise SelectionReadError(list(errors))
        diagnostics.append(_target_error(f"{person_id}-bad", person_id, "target_malformed"))
        return [a for a in assets if a["id"].endswith("-good")]

    monkeypatch.setattr(jobs, "select_diverse_assets", select)

    def run_interactive(people):
        picks = iter(range(1, len(people) + 1))
        more = iter([True] * (len(people) - 1) + [False])
        monkeypatch.setattr(
            jobs.IntPrompt, "ask", lambda prompt, **k: next(picks) if prompt == "Enter Number" else 0,
        )
        monkeypatch.setattr(
            jobs.Confirm, "ask", lambda prompt, **k: next(more) if "Add another" in prompt else False,
        )
        monkeypatch.setattr(jobs.Prompt, "ask", lambda *a, **k: "1")
        return jobs.interactive_configure(people)

    def run(interactive, people):
        return run_interactive(people) if interactive else jobs.auto_configure(people)

    return SimpleNamespace(jobs=jobs, state=state, run=run)


def _diag_triples(diagnostics):
    return sorted((d.asset_id, d.person_id, d.reason) for d in diagnostics)


@pytest.mark.parametrize("mode", ["smart", "time"])
def test_build_job_keeps_partial_selection_diagnostics(selection_scenario, mode):
    jobs = selection_scenario.jobs
    person = {"id": "p1", "name": "Alice"}
    job = jobs._build_job(person, [{"id": "p1-good"}, {"id": "p1-bad"}], 5, mode)
    assert job["assets"] == [{"id": "p1-good"}]
    assert job["limit"] == 1
    assert job["config"] == {"name": "Alice", "quality_replacement": False}
    assert _diag_triples(job["selection_diagnostics"]) == [("p1-bad", "p1", "target_malformed")]
    assert job["selection_diagnostics"] is selection_scenario.state.lists[0]


def test_build_job_all_failed_raises_not_none(selection_scenario):
    from winnow.selection_errors import SelectionReadError

    selection_scenario.state.all_failed = {"p1"}
    with pytest.raises(SelectionReadError) as caught:
        selection_scenario.jobs._build_job({"id": "p1", "name": "Alice"}, [{"id": "p1-a"}], 5, "time")
    assert _diag_triples(caught.value.diagnostics) == [("p1-a", "p1", "target_unavailable")]


@pytest.mark.parametrize("interactive", [False, True])
def test_one_valid_one_failed_asset_job_retains_diagnostic(selection_scenario, interactive):
    result = selection_scenario.run(interactive, [{"id": "p1", "name": "Alice"}])
    assert [job["assets"] for job in result] == [[{"id": "p1-good"}]]
    assert _diag_triples(result[0]["selection_diagnostics"]) == [("p1-bad", "p1", "target_malformed")]


@pytest.mark.parametrize("interactive", [False, True])
def test_failed_person_diagnostics_survive_on_successful_job(selection_scenario, interactive):
    selection_scenario.state.all_failed = {"p1"}
    people = [{"id": "p1", "name": "Alice"}, {"id": "p2", "name": "Bob"}]
    result = selection_scenario.run(interactive, people)
    assert [job["person"]["id"] for job in result] == ["p2"]
    assert _diag_triples(result[0]["selection_diagnostics"]) == [
        ("p1-bad", "p1", "target_unavailable"),
        ("p1-good", "p1", "target_unavailable"),
        ("p2-bad", "p2", "target_malformed"),
    ]


@pytest.mark.parametrize("interactive", [False, True])
def test_all_people_failed_raises_aggregate(selection_scenario, interactive):
    from winnow.selection_errors import SelectionReadError

    selection_scenario.state.all_failed = {"p1", "p2"}
    people = [{"id": "p1", "name": "Alice"}, {"id": "p2", "name": "Bob"}]
    with pytest.raises(SelectionReadError) as caught:
        selection_scenario.run(interactive, people)
    assert _diag_triples(caught.value.diagnostics) == [
        ("p1-bad", "p1", "target_unavailable"), ("p1-good", "p1", "target_unavailable"),
        ("p2-bad", "p2", "target_unavailable"), ("p2-good", "p2", "target_unavailable"),
    ]


@pytest.mark.parametrize("interactive", [False, True])
@pytest.mark.parametrize("loaded", [False, True])
def test_dry_run_selection_never_initializes_model(selection_scenario, monkeypatch, interactive, loaded):
    """Dry run reuses only an already-loaded model; otherwise previews the non-embedding path."""
    from winnow import embeddings

    jobs = selection_scenario.jobs
    monkeypatch.setattr(jobs, "is_embedding_available", lambda **k: True)
    monkeypatch.setattr(embeddings, "_insightface_loaded", loaded)
    monkeypatch.setattr(embeddings, "_insightface_app", object() if loaded else None)
    monkeypatch.setattr(embeddings, "get_insightface_app", lambda: pytest.fail("model initialization"))
    modes = []
    monkeypatch.setattr(jobs, "load_embedding_model", lambda: modes.append("load") or True)
    monkeypatch.setattr(
        jobs, "select_diverse_assets",
        lambda assets, limit, name, selection_mode="smart", **k: modes.append(selection_mode) or assets[:1],
    )
    people = [{"id": "p1", "name": "Alice"}]
    if interactive:
        monkeypatch.setattr(jobs.IntPrompt, "ask", lambda prompt, **k: 1 if prompt == "Enter Number" else 0)
        monkeypatch.setattr(jobs.Confirm, "ask", lambda *a, **k: False)
        monkeypatch.setattr(jobs.Prompt, "ask", lambda *a, **k: "1")
        result = jobs.interactive_configure(people, dry_run=True)
    else:
        result = jobs.auto_configure(people, dry_run=True)
    assert len(result) == 1
    assert modes == (["load", "smart"] if loaded else ["time"])


@pytest.mark.parametrize("interactive", [False, True])
@pytest.mark.parametrize("outcome", ["selected", "failed", "too_few", "deduplicated"])
def test_person_names_are_not_markup(selection_scenario, monkeypatch, capsys, interactive, outcome):
    from winnow.selection_errors import SelectionReadError

    name, jobs = "[/b] Bob", selection_scenario.jobs
    people = [{"id": "p1", "name": name}]
    if outcome == "failed":
        selection_scenario.state.all_failed = {"p1"}
        with pytest.raises(SelectionReadError):
            selection_scenario.run(interactive, people)
    else:
        if outcome == "too_few":
            jobs.Config.MIN_FACE_COUNT = 9
        if outcome == "deduplicated":
            monkeypatch.setattr(jobs, "filter_already_uploaded", lambda ids, **k: [])
        jobs._show_preview(selection_scenario.run(interactive, people))
    assert name in capsys.readouterr().out


@pytest.mark.parametrize("replace", [False, True])
def test_person_name_at_cap_is_not_markup(selection_scenario, monkeypatch, capsys, replace):
    name, jobs = "[/b] Bob", selection_scenario.jobs
    jobs.Config.MAX_AUTO_IMAGES = 0
    jobs.Config.QUALITY_REPLACEMENT = replace
    monkeypatch.setattr(jobs, "select_diverse_assets", lambda *a, **k: [])
    assert jobs.auto_configure([{"id": "p1", "name": name}]) == []
    assert name in capsys.readouterr().out


# --- Per-person upload budget --------------------------------------------------


@pytest.mark.parametrize("strategy,tracked,replace,expected", [
    ("auto", 0, False, ["auto"]),  # a first run may stop early by itself
    ("auto", 3, False, [2]),  # later runs only fill what is left of MAX_AUTO_IMAGES=5
    ("standard", 0, False, [5]),
    ("standard", 3, True, [2]),
    ("auto", 5, False, []),
    ("standard", 5, True, [30]),  # at the cap any photo may be an improvement
    ("skip", 0, False, []),
])
def test_selection_budget_is_the_room_left_under_the_cap(
    selection_scenario, monkeypatch, strategy, tracked, replace, expected,
):
    jobs = selection_scenario.jobs
    monkeypatch.setenv("STRATEGY", strategy)
    monkeypatch.setattr(jobs, "is_embedding_available", lambda: True)
    monkeypatch.setattr(jobs.Config, "QUALITY_REPLACEMENT", replace)
    monkeypatch.setattr(jobs, "get_person_summary", lambda: {
        # Only mapped files use the budget, not Frigate's own count.
        "Alice": {"frigate_files": {f"{i}.webp": str(i) for i in range(tracked)}, "frigate_count": 50},
    })
    limits = []
    monkeypatch.setattr(jobs, "_build_job", lambda person, assets, limit, *a, **k: limits.append(limit))
    jobs.auto_configure([{"id": "p1", "name": "Alice"}])
    assert limits == expected


@pytest.mark.parametrize("has_embedding,expected", [(True, ("auto", "smart")), (False, (30, "time"))])
@pytest.mark.parametrize("limit", ["0", "-4"])
def test_limit_that_is_not_positive_is_ignored(monkeypatch, limit, has_embedding, expected):
    from winnow.jobs import _resolve_strategy

    monkeypatch.setenv("LIMIT", limit)
    assert _resolve_strategy("auto", has_embedding) == expected
