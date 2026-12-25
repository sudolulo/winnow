"""Compatibility traces for scoped eligibility; all transports are mocked."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def context(monkeypatch, tmp_path):
    from winnow import upload_tracker as tracker
    from winnow.config import _Config

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("IMMICH_URL", "http://immich.test")
    monkeypatch.setenv("FRIGATE_URL", "http://frigate.test")
    _Config.reset()
    yield tracker
    while tracker._lock_depth:
        tracker._release_lock()
    for value in (tracker._cache, tracker._disk_bytes, tracker._deferred, tracker._dirty, tracker._batch_writes):
        value.clear()
    _Config.reset()


def configure_upload(monkeypatch, tmp_path):
    from winnow import executor

    monkeypatch.setattr(executor, "Config", SimpleNamespace(
        IMMICH_URL="http://immich.test", OUTPUT_DIR=str(tmp_path / "out"),
        ENABLE_FRIGATE_SCORES=False, MAX_AUTO_IMAGES=5, QUALITY_REPLACEMENT=False,
        FRIGATE_SCORE_CEILING=None,
    ))
    monkeypatch.setattr(executor, "get_frigate_version", lambda: None)
    monkeypatch.setattr(executor, "get_all_frigate_person_files", lambda: {"Alice": [], "Bob": []})
    monkeypatch.setattr(executor, "get_frigate_person_files", lambda name: [])
    monkeypatch.setattr(executor, "find_new_files", lambda name, before: ["new.webp"])
    return executor


def test_real_selection_then_upload_keeps_shared_asset_independent(context, monkeypatch, tmp_path):
    from winnow import jobs
    from winnow.identity import instance_key
    from winnow.immich_api import ImmichCapabilities

    executor = configure_upload(monkeypatch, tmp_path)
    monkeypatch.setattr(jobs, "Config", SimpleNamespace(IMMICH_URL="http://immich.test", YEARS_FILTER=0,
        MIN_FACE_COUNT=0, MAX_AUTO_IMAGES=5, QUALITY_REPLACEMENT=False))
    monkeypatch.setattr(jobs, "discover_immich_capabilities", lambda: ImmichCapabilities(None))
    monkeypatch.setattr(jobs, "get_frigate_face_counts", lambda: None)
    monkeypatch.setattr(jobs, "is_embedding_available", lambda: False)
    monkeypatch.setattr(jobs, "fetch_all_assets", lambda *a, **k: ([{"id": "shared"}], 1))
    monkeypatch.setattr(jobs, "filter_recent_assets", lambda assets, **k: assets)
    monkeypatch.setattr(jobs, "_perform_selection", lambda assets, *a, **k: assets)
    monkeypatch.setenv("STRATEGY", "time")
    posts = []
    monkeypatch.setattr(executor, "request_same_origin", lambda method, url, **kw:
        (posts.append((method, url, kw["files"]["file"][1].read())) or Mock(status_code=200)))
    people = [{"id": "p1", "name": "Alice"}, {"id": "p2", "name": "Bob"}]
    instance = instance_key("http://immich.test", "http://frigate.test")
    for person in people:
        selected = jobs.auto_configure([person])
        assert [a["id"] for a in selected[0]["assets"]] == ["shared"]
        folder = tmp_path / "out" / person["name"]
        folder.mkdir(parents=True)
        (folder / "0.jpg").write_bytes(b"crop")
        selected[0]["asset_map"] = {"0.jpg": "shared"}
        executor.upload_to_frigate(selected)
        assert context.filter_already_uploaded(["shared"], person_name=person["name"],
            instance=instance, person_id=person["id"]) == []
    assert posts == [("POST", f"http://frigate.test/api/faces/{name}/register", b"crop") for name in ("Alice", "Bob")]
    assert jobs.auto_configure(people) == []


def test_replacement_trace_with_scoped_mark(context, monkeypatch, tmp_path):
    executor = configure_upload(monkeypatch, tmp_path)
    from winnow.identity import instance_key

    instance = instance_key("http://immich.test", "http://frigate.test")
    context.mark_uploaded("old", "Alice", score=1.0, instance=instance, person_id="p1")
    context.record_frigate_file("Alice", "old.jpg", "old")
    folder = tmp_path / "out" / "Alice"
    folder.mkdir(parents=True)
    (folder / "0.jpg").write_bytes(b"crop")
    monkeypatch.setattr(executor.Config, "MAX_AUTO_IMAGES", 1)
    monkeypatch.setattr(executor, "get_all_frigate_person_files", lambda: {"Alice": ["old.jpg"]})
    monkeypatch.setattr(executor, "get_frigate_person_files", lambda name: ["old.jpg"])
    events = []
    monkeypatch.setattr(executor, "delete_frigate_person_files", lambda name, files:
        (events.append(("delete", name, files)) or True))
    monkeypatch.setattr(executor, "request_same_origin", lambda method, url, **kw:
        (events.append(("post", method, url, kw["files"]["file"][1].read())) or Mock(status_code=200)))
    monkeypatch.setattr(executor, "find_new_files", lambda *args: events.append(("list", *args)) or ["new.webp"])
    executor.upload_to_frigate([{"person": {"id": "p1", "name": "Alice"}, "asset_map": {"0.jpg": "new"},
        "score_map": {"0.jpg": 10.0}, "config": {"quality_replacement": True}}])
    assert events == [
        ("post", "POST", "http://frigate.test/api/faces/Alice/register", b"crop"),
        ("list", "Alice", {"old.jpg"}), ("delete", "Alice", ["old.jpg"])]
    assert context.filter_already_uploaded(["old", "new"], person_name="Alice", instance=instance, person_id="p1") == []
    assert context.get_tracked_frigate_filenames("Alice") == {"new.webp"}


def test_explicit_reset_deletes_only_existing_name_mapping(context, monkeypatch):
    from winnow.identity import instance_key

    instance = instance_key("http://immich.test", "http://frigate.test")
    context.mark_uploaded("a", "Alice", instance=instance, person_id="p1")
    context.mark_rejected("r", "Alice", instance=instance, person_id="p1")
    context.mark_uploaded("b", "Bob", instance=instance, person_id="p2")
    context.record_frigate_file("Alice", "legacy.jpg", "legacy")
    events = []
    monkeypatch.setattr(context, "delete_frigate_person_files", lambda name, files:
        (events.append((name, files)) or True))
    context.reset_person("Alice")
    assert events == [("Alice", ["legacy.jpg"])]
    assert context.filter_already_uploaded(
        ["a", "r"], person_name="Alice", instance=instance, person_id="p1",
    ) == ["a", "r"]
    assert context.filter_already_uploaded(["b"], person_name="Bob", instance=instance, person_id="p2") == []


def test_staging_without_frigate_does_not_mark_upload(context, monkeypatch, tmp_path):
    executor = configure_upload(monkeypatch, tmp_path)
    monkeypatch.delenv("FRIGATE_URL")
    folder = tmp_path / "out" / "Alice"
    folder.mkdir(parents=True)
    (folder / "0.jpg").write_bytes(b"crop")
    requests = []
    monkeypatch.setattr(executor, "request_same_origin", lambda *a, **k: requests.append((a, k)))
    executor.upload_to_frigate([{"person": {"id": "p1", "name": "Alice"}, "asset_map": {"0.jpg": "a"}}])
    assert requests == []
    assert context.load_uploaded_ids() == set()
    assert not (tmp_path / "data" / context.UPLOAD_TRACKER_FILE).exists()
