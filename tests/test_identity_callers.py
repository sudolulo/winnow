"""Caller regressions for person-scoped eligibility, without remote services."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def identity_context(monkeypatch, tmp_path):
    from winnow import upload_tracker as tracker
    from winnow.config import _Config

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("FRIGATE_URL", "http://frigate.test")
    monkeypatch.setenv("IMMICH_URL", "http://immich.test")
    _Config.reset()
    yield tracker
    while tracker._lock_depth:
        tracker._release_lock()
    for value in (tracker._cache, tracker._disk_bytes, tracker._deferred, tracker._dirty, tracker._batch_writes):
        value.clear()
    _Config.reset()


@pytest.mark.parametrize("interactive", [False, True])
@pytest.mark.parametrize("paired", [False, True])
def test_job_filter_receives_person_context_and_preserves_eligibility(
    identity_context,
    monkeypatch,
    tmp_path,
    interactive,
    paired,
):
    from winnow import jobs
    from winnow.identity import instance_key
    from winnow.immich_api import ImmichCapabilities

    tracker = identity_context
    instance = instance_key("http://immich.test", "http://frigate.test")
    if not paired:
        monkeypatch.delenv("FRIGATE_URL")
    config = SimpleNamespace(
        IMMICH_URL="http://immich.test", YEARS_FILTER=0, MIN_FACE_COUNT=0, MAX_AUTO_IMAGES=10, QUALITY_REPLACEMENT=False
    )
    monkeypatch.setattr(jobs, "Config", config)
    monkeypatch.setattr(jobs, "discover_immich_capabilities", lambda: ImmichCapabilities(None))
    monkeypatch.setattr(jobs, "get_frigate_face_counts", lambda: None)
    monkeypatch.setattr(jobs, "get_person_summary", lambda: {})
    monkeypatch.setattr(jobs, "is_embedding_available", lambda: False)
    monkeypatch.setattr(jobs, "_get_strategy_choice", lambda *a: (10, "time"))
    monkeypatch.setattr(jobs, "_perform_selection", lambda assets, *a, **k: assets)
    monkeypatch.setattr(jobs.IntPrompt, "ask", lambda *a, **k: 0)
    monkeypatch.setattr(jobs.Confirm, "ask", lambda *a, **k: False)
    assets = [{"id": "shared"}, {"id": "legacy"}, {"id": "flat"}, {"id": "free"}]
    monkeypatch.setattr(jobs, "fetch_all_assets", lambda *a, **k: (assets, len(assets)))
    monkeypatch.setattr(jobs, "filter_recent_assets", lambda assets, **k: assets)
    # Name-only historical marks remain conservative; new marks must not leak.
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / tracker.UPLOAD_TRACKER_FILE).write_text(json.dumps({"uploaded_asset_ids": ["flat"]}))
    tracker.mark_uploaded("legacy", "Alice")
    tracker.mark_uploaded("shared", "Alice", instance=instance, person_id="p1")
    calls = []
    real_filter = tracker.filter_already_uploaded

    def recording_filter(ids, *args, **kwargs):
        calls.append(kwargs.copy())
        return real_filter(ids, *args, **kwargs)

    monkeypatch.setattr(jobs, "filter_already_uploaded", recording_filter)
    people = [{"id": "p1", "name": "Alice"}, {"id": "p2", "name": "Bob"}]
    if interactive:
        result = [jobs._configure_person(person, people) for person in people]
    else:
        result = jobs.auto_configure(people)
    assert [call.get("person_name") for call in calls] == ["Alice", "Bob"]
    assert [call.get("person_id") for call in calls] == (["p1", "p2"] if paired else [None, None])
    assert [call.get("instance") for call in calls] == ([instance, instance] if paired else [None, None])
    # The shared scoped Alice mark must not suppress Bob; Alice's old named mark remains excluded.
    selected = {job["person"]["name"]: [a["id"] for a in job["assets"]] for job in result if job}
    assert "legacy" not in selected["Alice"]
    assert all("flat" not in ids for ids in selected.values())
    assert "shared" in selected["Bob"]
    if paired:
        assert "shared" not in selected["Alice"]


@pytest.mark.parametrize("reason", ["confidence", "preview"])
@pytest.mark.parametrize("paired", [False, True])
def test_execution_rejections_carry_context(identity_context, tmp_path, monkeypatch, reason, paired):
    from winnow import executor
    from winnow.identity import instance_key
    from winnow.media import MediaError

    if not paired:
        monkeypatch.delenv("FRIGATE_URL")
    # Replace the reference, not attributes on the shared lazy singleton:
    # monkeypatch teardown after reset() would otherwise restore a partial config.
    monkeypatch.setattr(executor, "Config", SimpleNamespace(
        IMMICH_URL="http://immich.test",
        OUTPUT_DIR=str(tmp_path / "out"),
        ENABLE_FACE_ALIGNMENT=False,
        USE_FULL_RESOLUTION=False,
        MIN_CONFIDENCE=0.5,
    ))
    monkeypatch.setattr(executor, "enrich_asset_with_face_data", lambda asset, person: asset)
    calls = []
    monkeypatch.setattr(executor, "mark_rejected", lambda *a, **k: calls.append((a, k)))
    monkeypatch.setattr(executor, "get_headers", lambda: {})

    def invalid(*args, **kwargs):
        raise MediaError("unidentifiable")

    monkeypatch.setattr(executor, "download_image", invalid)
    asset = {"id": "a", "face_confidence": 0.1 if reason == "confidence" else 0.9}
    executor.execute_jobs([{"person": {"id": "p1", "name": "Alice"}, "assets": [asset], "limit": 1}])
    assert len(calls) == 1 and calls[0][0] == ("a",)
    kw = calls[0][1]
    assert kw["person_name"] == "Alice"
    assert kw.get("person_id") == ("p1" if paired else None)
    assert kw.get("instance") == (instance_key("http://immich.test", "http://frigate.test") if paired else None)


@pytest.mark.parametrize("status", [200, 422, 503])
def test_upload_mark_context_and_remote_trace(identity_context, tmp_path, monkeypatch, status):
    from winnow import executor
    from winnow.identity import instance_key

    root = tmp_path / "out"
    (root / "Alice").mkdir(parents=True)
    (root / "Alice" / "0.jpg").write_bytes(b"crop")
    # A missing attribute on lazy Config reloads every value, including OUTPUT_DIR.
    # Keep this caller's settings independent of singleton reset/restore ordering.
    monkeypatch.setattr(executor, "Config", SimpleNamespace(
        OUTPUT_DIR=str(root),
        IMMICH_URL="http://immich.test",
        ENABLE_FRIGATE_SCORES=False,
        MAX_AUTO_IMAGES=5,
    ))
    monkeypatch.setattr(executor, "get_frigate_version", lambda: None)
    monkeypatch.setattr(executor, "get_all_frigate_person_files", lambda: {"Alice": []})
    monkeypatch.setattr(executor, "get_tracked_frigate_filenames", lambda name: set())
    monkeypatch.setattr(executor, "get_tracked_frigate_file_count", lambda name: 0)
    monkeypatch.setattr(executor, "has_frigate_scores", lambda name: False)
    monkeypatch.setattr(executor, "get_frigate_person_files", lambda name: [])
    monkeypatch.setattr(executor, "find_new_files", lambda name, before: ["new.webp"] if status == 200 else [])
    monkeypatch.setattr(executor, "get_superseded_files", lambda name: [])
    for name in ("begin_batch", "flush_batch", "checkpoint_batch", "clear_superseded_files"):
        monkeypatch.setattr(executor, name, lambda *a, **k: None)
    events = []

    def request(method, url, **kwargs):
        events.append(("post", method, url, kwargs["files"]["file"][1].read()))
        return Mock(status_code=status, text="bad face")

    monkeypatch.setattr(executor, "request_same_origin", request)
    monkeypatch.setattr(executor, "mark_uploaded", lambda *a, **k: events.append(("uploaded", a, k)))
    monkeypatch.setattr(executor, "mark_rejected", lambda *a, **k: events.append(("rejected", a, k)))
    monkeypatch.setattr(executor, "record_frigate_file", lambda *a, **k: events.append(("map", a)))
    job = {"person": {"id": "p1", "name": "Alice"}, "asset_map": {"0.jpg": "a"}}
    executor.upload_to_frigate([job])
    posts = [event for event in events if event[0] == "post"]
    assert len(posts) == (2 if status == 503 else 1)
    assert all(event[1:] == ("POST", "http://frigate.test/api/faces/Alice/register", b"crop") for event in posts)
    marks = [event for event in events if event[0] in ("uploaded", "rejected")]
    if status == 503:
        assert not marks
        assert not [event for event in events if event[0] == "map"]
        return
    assert len(marks) == 1
    kind, args, kwargs = marks[0]
    assert kind == ("uploaded" if status == 200 else "rejected") and args == ("a",)
    assert kwargs["person_name"] == "Alice"
    assert kwargs.get("person_id") == "p1"
    assert kwargs.get("instance") == instance_key("http://immich.test", "http://frigate.test")
    assert [event[0] for event in events] == (
        ["post", "uploaded", "map"] if status == 200 else ["post", "rejected"]
    )
    if status == 200:
        assert events[-1][1] == ("Alice", "new.webp", "a")
