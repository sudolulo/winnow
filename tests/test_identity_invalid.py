"""Identity must be validated before work; a failed replacement deletes nothing."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def upload_setup(monkeypatch, tmp_path):
    from winnow import executor

    monkeypatch.setattr(executor, "Config", SimpleNamespace(
        IMMICH_URL="http://immich.test", OUTPUT_DIR=str(tmp_path / "out"),
        ENABLE_FRIGATE_SCORES=False, MAX_AUTO_IMAGES=1,
        QUALITY_REPLACEMENT=True, FRIGATE_SCORE_CEILING=None,
    ))
    monkeypatch.setattr(executor, "_get_frigate_url", lambda: "http://frigate.test")
    events = []
    monkeypatch.setattr(executor, "get_frigate_version", lambda: None)
    monkeypatch.setattr(executor, "get_all_frigate_person_files", lambda: {"Alice": ["old.jpg"]})
    monkeypatch.setattr(executor, "get_tracked_frigate_filenames", lambda name: {"old.jpg"})
    monkeypatch.setattr(executor, "get_tracked_frigate_file_count", lambda name: 1)
    monkeypatch.setattr(executor, "get_lowest_quality_mapped_file", lambda *a, **k: ("old.jpg", "old", 1.0))
    monkeypatch.setattr(executor, "has_frigate_scores", lambda name: False)
    monkeypatch.setattr(executor, "get_frigate_person_files", lambda name: ["old.jpg"])
    monkeypatch.setattr(executor, "find_new_files", lambda name, before: [])
    monkeypatch.setattr(executor, "get_superseded_files", lambda name: [])
    monkeypatch.setattr(executor, "delete_frigate_person_files", lambda name, files:
                        events.append(("delete", name, files)) or True)
    for name in ("begin_batch", "flush_batch", "remove_frigate_file", "remove_frigate_files_batch",
                 "mark_uploaded", "mark_rejected", "record_frigate_file", "clear_superseded_files"):
        monkeypatch.setattr(executor, name, lambda *a, _name=name, **k: events.append((_name, a, k)))
    monkeypatch.setattr(executor, "request_same_origin", lambda method, url, **kw:
                        events.append(("post", kw["files"]["file"][0], kw["files"]["file"][1].read()))
                        or Mock(status_code=200, text=""))
    folder = tmp_path / "out" / "Alice"
    folder.mkdir(parents=True)
    (folder / "0.jpg").write_bytes(b"crop-0")
    return executor, events, folder


@pytest.mark.parametrize("person", [
    {"name": "Alice"}, {"name": "Alice", "id": ""},
    {"name": "Alice", "id": 123}, {"name": "Alice", "id": True},
], ids=["missing", "empty", "integer", "boolean"])
def test_invalid_identity_rejected_before_at_cap_upload(upload_setup, person):
    executor, events, _ = upload_setup
    job = {"person": person, "asset_map": {"0.jpg": "new"},
           "score_map": {"0.jpg": 10.0}, "config": {"quality_replacement": True}}
    # Reported as a bounded setup failure in the returned outcome (Task 8), not raised.
    run = executor.upload_to_frigate([job])
    assert [reason for p in run.people for reason in p.errors] == ["setup_failed"]
    assert run.exit_code(upload_required=True) == 1
    assert events == [], "invalid identity must not delete, register, or mutate tracker"


def test_failed_replacement_deletes_nothing(upload_setup, monkeypatch):
    executor, events, folder = upload_setup
    (folder / "1.jpg").write_bytes(b"crop-1")
    monkeypatch.setattr(executor, "request_same_origin", lambda method, url, **kw:
                        events.append(("post", kw["files"]["file"][0], kw["files"]["file"][1].read()))
                        or Mock(status_code=503, text="unavailable"))
    job = {"person": {"name": "Alice", "id": "p1"},
           "asset_map": {"0.jpg": "first", "1.jpg": "second"},
           "score_map": {"0.jpg": 10.0, "1.jpg": 9.0},
           "config": {"quality_replacement": True}}
    executor.upload_to_frigate([job])
    assert [e for e in events if e[0] in ("delete", "post")] == [
        ("post", "0.jpg", b"crop-0"), ("post", "0.jpg", b"crop-0"),
        ("post", "1.jpg", b"crop-1"), ("post", "1.jpg", b"crop-1"),
    ]
    assert not [e for e in events if e[0] in ("mark_uploaded", "mark_rejected")]


@pytest.mark.parametrize("person", [
    {"name": "Alice"}, {"name": "Alice", "id": ""},
    {"name": "Alice", "id": 123}, {"name": "Alice", "id": True},
], ids=["missing", "empty", "integer", "boolean"])
def test_invalid_identity_rejected_before_execution_work(monkeypatch, tmp_path, person):
    from winnow import executor

    monkeypatch.setattr(executor, "Config", SimpleNamespace(
        IMMICH_URL="http://immich.test", OUTPUT_DIR=str(tmp_path / "out"),
        USE_FULL_RESOLUTION=False, ENABLE_FACE_ALIGNMENT=False,
    ))
    monkeypatch.setattr(executor, "_get_frigate_url", lambda: "http://frigate.test")
    work = []
    monkeypatch.setattr(executor, "_open_person_dir", lambda *a, **k: work.append("staging"))
    monkeypatch.setattr(executor, "enrich_asset_with_face_data", lambda *a: work.append("enrich"))
    job = {"person": person, "assets": [{"id": "a"}], "limit": 1}
    run = executor.execute_jobs([job])
    assert [reason for p in run.people for reason in p.errors] == ["setup_failed"]
    assert run.exit_code(upload_required=True) == 1
    assert work == []
    assert "asset_map" not in job and "score_map" not in job
