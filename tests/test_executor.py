import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from winnow import executor


@pytest.fixture(autouse=True)
def immich_url(monkeypatch):
    # Pin both remote endpoints so upload tests do not depend on the shell or .env;
    # _get_frigate_url reads os.environ directly, bypassing the Config singleton.
    monkeypatch.setattr(executor.Config, "IMMICH_URL", "http://immich.test")
    monkeypatch.setenv("FRIGATE_URL", "http://frigate.test")


@pytest.mark.parametrize("name", ["", "..", "a/../outside", "/tmp"])
def test_person_dir_rejects_root_aliases_and_escapes(tmp_path, monkeypatch, name):
    root = tmp_path / "output"
    root.mkdir()
    sentinel = root / "sentinel"
    sentinel.write_text("keep")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "sentinel").write_text("keep")
    request = Mock()
    monkeypatch.setattr(executor.requests, "post", request)
    monkeypatch.setattr(executor.Config, "OUTPUT_DIR", str(root))
    monkeypatch.setattr(executor.Config, "ENABLE_FACE_ALIGNMENT", False)
    executor.execute_jobs([{"person": {"name": name, "id": "person"}, "assets": [], "limit": 0}])
    assert sentinel.read_text() == "keep"
    assert (outside / "sentinel").read_text() == "keep"
    request.assert_not_called()
    with pytest.raises(ValueError):
        executor._safe_person_dir(str(root), name)


def test_symlink_leaf_and_ancestor_rejected(tmp_path):
    root = tmp_path / "output"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "sentinel").write_text("keep")
    (root / "link").symlink_to(outside, target_is_directory=True)
    alias = tmp_path / "alias"
    alias.symlink_to(root, target_is_directory=True)
    for base, name in [(root, "link"), (alias, "person")]:
        with pytest.raises(ValueError):
            executor._safe_person_dir(str(base), name)
    assert (outside / "sentinel").read_text() == "keep"


@pytest.mark.parametrize("swap", ["person", "output", "file"])
def test_staging_parent_substitution_during_processing_cannot_write_outside(tmp_path, monkeypatch, swap):
    root = tmp_path / "output"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "0.jpg"
    sentinel.write_text("keep")
    monkeypatch.setattr(executor.Config, "OUTPUT_DIR", str(root))
    monkeypatch.setattr(executor.Config, "ENABLE_FACE_ALIGNMENT", False)
    monkeypatch.setattr(executor.Config, "USE_FULL_RESOLUTION", True)
    monkeypatch.setattr(executor, "enrich_asset_with_face_data", lambda asset, person: asset)
    monkeypatch.setattr(executor, "fetch_full_image", lambda asset_id: SimpleNamespace(close=lambda: None))

    def process(img, asset, person, directory, count, **kwargs):
        if swap == "person":
            (root / "Alice").rename(root / "old")
            (root / "Alice").symlink_to(outside, target_is_directory=True)
        elif swap == "output":
            (outside / "Alice").mkdir()
            (outside / "Alice" / "0.jpg").symlink_to(sentinel)
            root.rename(tmp_path / "old-output")
            root.symlink_to(outside, target_is_directory=True)
        else:
            (root / "Alice" / "0.jpg").symlink_to(sentinel)
        with open(os.path.join(directory, "0.jpg"), "w") as f:
            f.write("crop")
        return (1, 1)

    monkeypatch.setattr(executor, "process_face_mode", process)
    monkeypatch.setattr(executor, "blur_score_from_image", lambda img: 1)
    executor.execute_jobs([{"person": {"name": "Alice", "id": "p"}, "assets": [{"id": "a"}], "limit": 1}])
    assert sentinel.read_text() == "keep"


def test_legal_unicode_person_staging(tmp_path, monkeypatch):
    root = tmp_path / "output"
    root.mkdir()
    monkeypatch.setattr(executor.Config, "OUTPUT_DIR", str(root))
    monkeypatch.setattr(executor.Config, "ENABLE_FACE_ALIGNMENT", False)
    executor.execute_jobs([{"person": {"name": "Zoë 李", "id": "person"}, "assets": [], "limit": 0}])
    assert os.path.isdir(root / "Zoë 李")


def test_substitution_at_cleanup_preserves_outside(tmp_path, monkeypatch):
    root = tmp_path / "output"
    root.mkdir()
    (root / "Alice").mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "sentinel"
    sentinel.write_text("keep")
    real_remove = executor.shutil.rmtree

    injected = []

    def substitute(path, *args, **kwargs):
        if os.path.basename(os.fspath(path)) == "Alice":
            injected.append(path)
            (root / "Alice").rename(root / "old")
            (root / "Alice").symlink_to(outside, target_is_directory=True)
        return real_remove(path, *args, **kwargs)

    substitute.avoids_symlink_attacks = real_remove.avoids_symlink_attacks
    monkeypatch.setattr(executor.shutil, "rmtree", substitute)
    monkeypatch.setattr(executor.Config, "OUTPUT_DIR", str(root))
    monkeypatch.setattr(executor.Config, "ENABLE_FACE_ALIGNMENT", False)
    executor.execute_jobs([{"person": {"name": "Alice", "id": "person"}, "assets": [], "limit": 0}])
    assert injected, "cleanup substitution hook did not run"
    assert sentinel.read_text() == "keep"


def test_real_crop_keeps_visible_unicode_layout(tmp_path, monkeypatch):
    root = tmp_path / "output"
    monkeypatch.setattr(executor.Config, "OUTPUT_DIR", str(root))
    monkeypatch.setattr(executor.Config, "ENABLE_FACE_ALIGNMENT", False)
    monkeypatch.setattr(executor.Config, "USE_FULL_RESOLUTION", True)
    monkeypatch.setattr(executor, "enrich_asset_with_face_data", lambda asset, person: asset)
    monkeypatch.setattr(executor, "fetch_full_image", lambda asset_id: Image.new("RGB", (400, 400), "red"))
    monkeypatch.setattr(executor, "blur_score_from_image", lambda img: 1)
    job = {"person": {"name": "Zoë 李", "id": "p"}, "assets": [{
        "id": "a", "people": [{"id": "p", "faces": [{"boundingBoxX1": 50, "boundingBoxY1": 50,
        "boundingBoxX2": 350, "boundingBoxY2": 350, "imageWidth": 400, "imageHeight": 400}]}],
    }], "limit": 1}
    executor.execute_jobs([job])
    assert job["asset_map"] == {"0.jpg": "a"}
    with Image.open(root / "Zoë 李" / "0.jpg") as crop:
        assert crop.format == "JPEG"
        assert crop.size == job["dims_map"]["0.jpg"]
    assert list((root / "Zoë 李").iterdir()) == [root / "Zoë 李" / "0.jpg"]


@pytest.fixture
def upload_fixture(tmp_path, monkeypatch):
    root = tmp_path / "output"
    person = root / "Alice"
    person.mkdir(parents=True)
    (person / "0.jpg").write_bytes(b"crop")
    monkeypatch.setattr(executor.Config, "OUTPUT_DIR", str(root))
    monkeypatch.setattr(executor.Config, "ENABLE_FRIGATE_SCORES", True)
    monkeypatch.setattr(executor.Config, "MAX_AUTO_IMAGES", 5)
    monkeypatch.setattr(executor, "get_frigate_version", lambda: None)
    monkeypatch.setattr(executor, "get_all_frigate_person_files", lambda: {"Alice": ["old.jpg"]})
    monkeypatch.setattr(executor, "get_frigate_person_files", lambda name: ["old.jpg"])
    monkeypatch.setattr(executor, "find_new_files", lambda name, before: ["new.webp"])
    monkeypatch.setattr(executor, "get_superseded_files", lambda name: [])
    monkeypatch.setattr(executor, "recognize_face", lambda *a, **k: ("unknown", 0.5))
    monkeypatch.setattr(executor, "get_tracked_frigate_filenames", lambda name: set())
    monkeypatch.setattr(executor, "get_tracked_frigate_file_count", lambda name: 1)
    monkeypatch.setattr(executor, "has_frigate_scores", lambda name: False)
    for name in ("begin_batch", "flush_batch", "checkpoint_batch", "mark_uploaded", "mark_rejected",
                 "record_frigate_file", "clear_superseded_files"):
        monkeypatch.setattr(executor, name, lambda *args, **kwargs: None)
    sent = []

    def post(url, *, files, timeout, allow_redirects):
        sent.append(files["file"][1].read())
        return Mock(status_code=200)

    monkeypatch.setattr(executor.requests, "post", post)
    job = {"person": {"name": "Alice", "id": "person"}, "asset_map": {"0.jpg": "a"}}
    return root, job, sent


@pytest.mark.parametrize("swap", ["person", "file"])
def test_upload_uses_open_crop_after_substitution(upload_fixture, monkeypatch, tmp_path, swap):
    root, job, sent = upload_fixture
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "0.jpg").write_bytes(b"private")

    def recognize(path, *, filename=None):
        assert filename == "0.jpg"
        if swap == "person":
            (root / "Alice").rename(root / "old")
            (root / "Alice").symlink_to(outside, target_is_directory=True)
        else:
            (root / "Alice" / "0.jpg").unlink()
            (root / "Alice" / "0.jpg").symlink_to(outside / "0.jpg")
        with open(path, "rb") as stream:
            assert stream.read() == b"crop"
        return "unknown", 0.5

    monkeypatch.setattr(executor, "recognize_face", recognize)
    executor.upload_to_frigate([job])
    assert sent == [b"crop"]


@pytest.mark.parametrize("filename", ["../outside.jpg", "/tmp/outside.jpg", "0.jpg"])
def test_upload_rejects_unsafe_files_before_remote_mutation(upload_fixture, monkeypatch, tmp_path, filename):
    root, job, sent = upload_fixture
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"private")
    (root / "Alice" / "0.jpg").unlink()
    (root / "Alice" / "0.jpg").symlink_to(outside)
    job["asset_map"] = {filename: "a"}
    job["score_map"] = {filename: 100.0}
    job["config"] = {"quality_replacement": True}
    monkeypatch.setattr(executor.Config, "MAX_AUTO_IMAGES", 1)
    monkeypatch.setattr(executor, "has_frigate_scores", lambda name: True)
    monkeypatch.setattr(executor, "get_most_redundant_mapped_file", lambda *a, **k: ("old.jpg", "old", 0.9))
    mutations = []

    def recognize(*args, **kwargs):
        mutations.append("recognize")
        return "Alice", 0.1

    monkeypatch.setattr(executor, "recognize_face", recognize)
    monkeypatch.setattr(executor, "delete_frigate_person_files", lambda *args: mutations.append(args))
    executor.upload_to_frigate([job])
    assert mutations == []
    assert sent == []
    assert outside.read_bytes() == b"private"


def test_hardlinked_crop_rejected_at_replacement_cap(upload_fixture, monkeypatch, tmp_path):
    root, job, sent = upload_fixture
    outside = tmp_path / "private.jpg"
    outside.write_bytes(b"private")
    leaf = root / "Alice" / "0.jpg"
    leaf.unlink()
    os.link(outside, leaf)
    job.update(config={"quality_replacement": True}, score_map={"0.jpg": 100.0})
    monkeypatch.setattr(executor.Config, "MAX_AUTO_IMAGES", 1)
    monkeypatch.setattr(executor, "has_frigate_scores", lambda name: True)
    monkeypatch.setattr(executor, "get_most_redundant_mapped_file", lambda *a, **k: ("old.jpg", "old", 0.9))
    calls = []

    def recognize(*args, **kwargs):
        calls.append("recognize")
        return "Alice", 0.1

    def delete(*args):
        calls.append("delete")
        return False

    monkeypatch.setattr(executor, "recognize_face", recognize)
    monkeypatch.setattr(executor, "delete_frigate_person_files", delete)
    executor.upload_to_frigate([job])
    assert calls == []
    assert sent == []
    assert outside.read_bytes() == b"private"


def test_upload_retry_keeps_original_inode(upload_fixture, monkeypatch, tmp_path):
    root, job, sent = upload_fixture
    outside = tmp_path / "private.jpg"
    outside.write_bytes(b"private")
    monkeypatch.setattr(executor, "find_new_files", lambda name, before: ["new.webp"] if len(sent) > 1 else [])

    def post(url, *, files, timeout, allow_redirects):
        sent.append(files["file"][1].read())
        if len(sent) == 1:
            leaf = root / "Alice" / "0.jpg"
            leaf.unlink()
            leaf.symlink_to(outside)
            return Mock(status_code=503)
        return Mock(status_code=200)

    monkeypatch.setattr(executor.requests, "post", post)
    executor.upload_to_frigate([job])
    assert sent == [b"crop", b"crop"]
    assert outside.read_bytes() == b"private"


@pytest.mark.parametrize("failure", ["copy", "close", "replacement"])
def test_failed_publication_cleanup_is_inode_bound(tmp_path, monkeypatch, failure):
    root = tmp_path / "output"
    outside = tmp_path / "private.jpg"
    outside.write_bytes(b"private")
    monkeypatch.setattr(executor.Config, "OUTPUT_DIR", str(root))
    monkeypatch.setattr(executor.Config, "ENABLE_FACE_ALIGNMENT", False)
    monkeypatch.setattr(executor.Config, "USE_FULL_RESOLUTION", True)
    monkeypatch.setattr(executor, "enrich_asset_with_face_data", lambda asset, person: asset)
    monkeypatch.setattr(executor, "fetch_full_image", lambda asset_id: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(executor, "blur_score_from_image", lambda img: 1)

    def process(img, asset, person, directory, count, **kwargs):
        with open(os.path.join(directory, f"{count}.jpg"), "wb") as stream:
            stream.write(asset["id"].encode())
        return (1, 1)

    monkeypatch.setattr(executor, "process_face_mode", process)
    real_copy = executor.shutil.copyfileobj
    real_fdopen = executor.os.fdopen
    injected = []

    def copy(source, target):
        real_copy(source, target)
        if not injected and failure != "close":
            injected.append(True)
            if failure == "replacement":
                leaf = root / "Alice" / "0.jpg"
                leaf.unlink()
                leaf.symlink_to(outside)
            raise OSError("injected copy failure")

    class FailingClose:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self.stream

        def __exit__(self, *args):
            self.stream.close()
            if not injected:
                injected.append(True)
                raise OSError("injected close failure")

    monkeypatch.setattr(executor.shutil, "copyfileobj", copy)
    if failure == "close":
        monkeypatch.setattr(executor.os, "fdopen", lambda *a, **k: FailingClose(real_fdopen(*a, **k)))
    job = {"person": {"name": "Alice", "id": "person"}, "assets": [{"id": "first"}, {"id": "second"}], "limit": 2}
    executor.execute_jobs([job])
    assert injected
    assert outside.read_bytes() == b"private"
    leaf = root / "Alice" / "0.jpg"
    if failure == "replacement":
        assert leaf.is_symlink(), "cleanup must not unlink a replacement inode"
        assert job["asset_map"] == {}
    else:
        assert job["asset_map"] == {"0.jpg": "second"}
        assert leaf.read_bytes() == b"second"



# --- Final-consumer target failures and returned RunOutcome ------------------

def _assets(run):
    return [(p.person_id, o.asset_id, o.status, o.reason) for p in run.people for o in p.assets]


def _person_errors(run):
    return [(p.person_id, reason) for p in run.people for reason in p.errors]


@pytest.fixture
def staging_fixture(tmp_path, monkeypatch):
    root = tmp_path / "output"
    monkeypatch.setattr(executor.Config, "OUTPUT_DIR", str(root))
    monkeypatch.setattr(executor.Config, "ENABLE_FACE_ALIGNMENT", False)
    monkeypatch.setattr(executor.Config, "USE_FULL_RESOLUTION", True)
    monkeypatch.setattr(executor, "fetch_full_image", lambda asset_id: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(executor, "blur_score_from_image", lambda img: 1)
    rejected = []
    monkeypatch.setattr(executor, "mark_rejected", lambda *a, **k: rejected.append((a, k)))

    def process(img, asset, person, directory, count, **kwargs):
        with open(os.path.join(directory, f"{count}.jpg"), "wb") as stream:
            stream.write(asset["id"].encode())
        return (1, 1)

    monkeypatch.setattr(executor, "process_face_mode", process)
    return SimpleNamespace(root=root, rejected=rejected)


def test_final_consumer_target_failure_is_diagnostic_not_rejection(staging_fixture, monkeypatch):
    from winnow.selection_errors import TargetEnrichmentError

    def enrich(asset, person):
        if asset["id"] == "bad":
            raise TargetEnrichmentError("bad", person["id"], "target_ambiguous")
        return asset

    monkeypatch.setattr(executor, "enrich_asset_with_face_data", enrich)
    earlier = TargetEnrichmentError("bad", "p", "target_ambiguous")
    job = {"person": {"name": "Alice", "id": "p"}, "assets": [{"id": "bad"}, {"id": "good"}], "limit": 2,
           "selection_diagnostics": [earlier]}
    run = executor.execute_jobs([job])
    assert staging_fixture.rejected == []
    assert job["asset_map"] == {"0.jpg": "good"}
    # The selection-phase carrier is not mutated; the executor reports through its outcome.
    assert job["selection_diagnostics"] == [earlier]
    assert _assets(run) == [
        ("p", "bad", "skipped", "target_ambiguous"),
        ("p", "good", "staged", "crop_published"),
    ]
    assert _person_errors(run) == []


def test_final_consumer_target_failure_is_retryable_outcome(staging_fixture, monkeypatch):
    from winnow.selection_errors import TargetEnrichmentError

    def enrich(asset, person):
        raise TargetEnrichmentError(asset["id"], person["id"], "target_unavailable")

    monkeypatch.setattr(executor, "enrich_asset_with_face_data", enrich)
    job = {"person": {"name": "Alice", "id": "p"}, "assets": [{"id": "x"}], "limit": 1}
    run = executor.execute_jobs([job])
    assert _assets(run) == [("p", "x", "retryable_failure", "target_unavailable")]
    assert job["asset_map"] == {}
    assert staging_fixture.rejected == []
    assert run.exit_code(upload_required=True) == 1


def test_staging_setup_failure_is_reported_and_next_person_continues(staging_fixture, monkeypatch):
    monkeypatch.setattr(executor, "enrich_asset_with_face_data", lambda asset, person: asset)
    real_open = executor._open_person_dir

    def open_dir(output_dir, name, **kwargs):
        if name == "Bob":
            raise OSError("injected")
        return real_open(output_dir, name, **kwargs)

    monkeypatch.setattr(executor, "_open_person_dir", open_dir)
    jobs = [{"person": {"name": "Alice", "id": "p1"}, "assets": [{"id": "a"}], "limit": 1},
            {"person": {"name": "Bob", "id": "p2"}, "assets": [{"id": "b"}], "limit": 1}]
    run = executor.execute_jobs(jobs)
    assert _assets(run) == [("p1", "a", "staged", "crop_published")]
    assert _person_errors(run) == [("p2", "setup_failed")]


def test_staging_exception_is_bounded_staging_failed(staging_fixture, monkeypatch):
    monkeypatch.setattr(executor, "enrich_asset_with_face_data", lambda asset, person: asset)

    def process(*args, **kwargs):
        raise RuntimeError("http://user:secret@immich.test/boom")

    monkeypatch.setattr(executor, "process_face_mode", process)
    run = executor.execute_jobs([{"person": {"name": "Alice", "id": "p"}, "assets": [{"id": "a"}], "limit": 1}])
    assert _assets(run) == [("p", "a", "failure", "staging_failed")]
    assert "secret" not in repr(run)


def test_unexpected_staging_error_keeps_earlier_people_and_is_reported(staging_fixture, monkeypatch):
    monkeypatch.setattr(executor, "enrich_asset_with_face_data", lambda asset, person: asset)
    jobs = [{"person": {"name": "Alice", "id": "p1"}, "assets": [{"id": "a"}], "limit": 1},
            {"person": {"name": "Bob", "id": "p2"}, "limit": 1}]  # malformed: no assets
    run = executor.execute_jobs(jobs)
    assert _assets(run) == [("p1", "a", "staged", "crop_published")]
    assert run.errors == ["execution_aborted"]


def test_confidence_equal_to_the_minimum_is_accepted(staging_fixture, monkeypatch):
    monkeypatch.setattr(executor.Config, "MIN_CONFIDENCE", 0.7)
    monkeypatch.setattr(executor, "enrich_asset_with_face_data", lambda asset, person: asset)
    assets = [{"id": "below", "face_confidence": 0.69}, {"id": "equal", "face_confidence": 0.7}]
    run = executor.execute_jobs([{"person": {"name": "Alice", "id": "p"}, "assets": assets, "limit": 2}])
    assert _assets(run) == [
        ("p", "below", "skipped", "low_confidence"), ("p", "equal", "staged", "crop_published"),
    ]
    assert [args for args, _ in staging_fixture.rejected] == [("below",)]


def test_download_failure_is_retryable_not_clean(staging_fixture, monkeypatch):
    monkeypatch.setattr(executor, "enrich_asset_with_face_data", lambda asset, person: asset)
    monkeypatch.setattr(executor, "fetch_full_image", lambda asset_id: None)
    run = executor.execute_jobs([{"person": {"name": "Alice", "id": "p"}, "assets": [{"id": "a"}], "limit": 1}])
    assert _assets(run) == [("p", "a", "retryable_failure", "download_failed")]
    assert staging_fixture.rejected == []


def test_staging_cleanup_failure_keeps_staged_outcome(staging_fixture, monkeypatch):
    monkeypatch.setattr(executor, "enrich_asset_with_face_data", lambda asset, person: asset)
    real_open, real_close = executor._open_person_dir, os.close
    opened = []

    def open_dir(*args, **kwargs):
        fd = real_open(*args, **kwargs)
        opened.append(fd)
        return fd

    def close(fd):
        real_close(fd)
        if opened and fd == opened[0]:
            opened.clear()
            raise OSError("close failed")

    monkeypatch.setattr(executor, "_open_person_dir", open_dir)
    monkeypatch.setattr(executor.os, "close", close)
    run = executor.execute_jobs([{"person": {"name": "Alice", "id": "p"}, "assets": [{"id": "a"}], "limit": 1}])
    assert _assets(run) == [("p", "a", "staged", "crop_published")]
    assert _person_errors(run) == [("p", "cleanup_failed")]


def test_preflight_setup_failure_reports_every_person(staging_fixture, monkeypatch):
    monkeypatch.setattr(executor, "_get_frigate_url", lambda: "http://frigate.test")
    monkeypatch.setattr(executor, "enrich_asset_with_face_data", lambda *a: pytest.fail("work after preflight"))
    jobs = [{"person": {"name": "Alice", "id": ""}, "assets": [{"id": "a"}], "limit": 1, "asset_map": {}},
            {"person": {"name": "Bob", "id": "p2"}, "assets": [{"id": "b"}], "limit": 1, "asset_map": {}}]
    for run in (executor.execute_jobs(jobs), executor.upload_to_frigate(jobs)):
        assert _assets(run) == []
        assert _person_errors(run) == [("", "setup_failed"), ("p2", "setup_failed")]
        assert run.exit_code(upload_required=True) == 1


def test_execute_base_exceptions_propagate(staging_fixture, monkeypatch):
    def enrich(asset, person):
        raise KeyboardInterrupt

    monkeypatch.setattr(executor, "enrich_asset_with_face_data", enrich)
    with pytest.raises(KeyboardInterrupt):
        executor.execute_jobs([{"person": {"name": "Alice", "id": "p"}, "assets": [{"id": "a"}], "limit": 1}])


def test_console_skip_lines_escape_and_bound_asset_ids(staging_fixture, monkeypatch):
    import io

    from rich.console import Console

    from winnow.selection_errors import TargetEnrichmentError

    stream = io.StringIO()
    monkeypatch.setattr(executor, "console", Console(file=stream, width=400, force_terminal=False))
    hostile = "[red]" + "z" * 300

    def enrich(asset, person):
        raise TargetEnrichmentError(asset["id"], person["id"], "target_unavailable")

    monkeypatch.setattr(executor, "enrich_asset_with_face_data", enrich)
    executor.execute_jobs([{"person": {"name": "Alice", "id": "p"}, "assets": [{"id": hostile}], "limit": 1}])
    out = stream.getvalue()
    assert "[red]" in out
    assert "z" * 300 not in out


@pytest.fixture
def traced_upload(upload_fixture, monkeypatch):
    """Upload with every remote/tracker seam traced in call order."""
    root, job, sent = upload_fixture
    trace = []
    monkeypatch.setattr(executor, "recognize_face", lambda *a, **k: trace.append("recognize") or ("unknown", 0.5))
    monkeypatch.setattr(executor, "begin_batch", lambda f: trace.append(("begin", os.path.basename(f))))
    monkeypatch.setattr(executor, "flush_batch", lambda f: trace.append(("flush", os.path.basename(f))))
    monkeypatch.setattr(executor, "mark_uploaded", lambda asset_id, **k: trace.append(("mark", asset_id)))
    monkeypatch.setattr(executor, "mark_rejected", lambda asset_id, **k: trace.append(("reject", asset_id)))
    monkeypatch.setattr(
        executor, "record_frigate_file", lambda name, file, asset_id, supersedes=None: trace.append(("map", asset_id)),
    )
    statuses = []
    answered = []
    # Frigate has a new file exactly when it accepted the last upload.
    monkeypatch.setattr(
        executor, "find_new_files", lambda name, before: ["new.webp"] if answered[-1] == 200 else [],
    )

    def post(url, *, files, timeout, allow_redirects):
        status, text = statuses.pop(0) if statuses else 200, ""
        if isinstance(status, tuple):
            status, text = status
        trace.append(("post", url, status))
        answered.append(status)
        return Mock(status_code=status, text=text)

    monkeypatch.setattr(executor.requests, "post", post)
    return SimpleNamespace(root=root, job=job, trace=trace, statuses=statuses)


def _replacement_setup(traced, monkeypatch):
    trace = traced.trace
    traced.job.update(config={"quality_replacement": True}, score_map={"0.jpg": 100.0})
    monkeypatch.setattr(executor.Config, "MAX_AUTO_IMAGES", 1)
    monkeypatch.setattr(executor, "has_frigate_scores", lambda name: True)
    monkeypatch.setattr(executor, "recognize_face", lambda *a, **k: trace.append("recognize") or ("Alice", 0.1))
    monkeypatch.setattr(executor, "get_most_redundant_mapped_file", lambda *a, **k: ("old.jpg", "old", 0.9))
    monkeypatch.setattr(
        executor, "delete_frigate_person_files", lambda name, files: trace.append(("delete", files)) or True,
    )
    monkeypatch.setattr(executor, "remove_frigate_file", lambda name, f: trace.append(("unmap", f)))
    traced.statuses.extend([503, 200])


_REGISTER = "http://frigate.test/api/faces/Alice/register"
_BEGIN = [("begin", "frigate_uploaded_ids.json"), ("begin", "frigate_rejected_ids.json")]
_FLUSH = [("flush", "frigate_uploaded_ids.json"), ("flush", "frigate_rejected_ids.json")]
_REPLACEMENT_TRACE = [
    *_BEGIN,
    "recognize", ("post", _REGISTER, 503), ("post", _REGISTER, 200), ("mark", "a"), ("map", "a"),
    ("delete", ["old.jpg"]), ("unmap", "old.jpg"),
    *_FLUSH,
]


def test_replacement_deletes_the_old_file_last(traced_upload, monkeypatch):
    _replacement_setup(traced_upload, monkeypatch)
    run = executor.upload_to_frigate([traced_upload.job])
    assert traced_upload.trace == _REPLACEMENT_TRACE
    assert _assets(run) == [("person", "a", "uploaded", "http_accepted")]
    assert _person_errors(run) == []
    assert run.exit_code(upload_required=True) == 0


def _two_candidate_rejection_setup(traced, monkeypatch):
    """At cap: first candidate permanently rejected and its rejection mark fails."""
    trace = traced.trace
    (traced.root / "Alice" / "1.jpg").write_bytes(b"crop")
    traced.job.update(
        config={"quality_replacement": True},
        asset_map={"0.jpg": "a", "1.jpg": "b"}, score_map={"0.jpg": 100.0, "1.jpg": 100.0},
    )
    monkeypatch.setattr(executor.Config, "MAX_AUTO_IMAGES", 1)
    monkeypatch.setattr(executor, "has_frigate_scores", lambda name: True)
    monkeypatch.setattr(executor, "recognize_face", lambda *a, **k: trace.append("recognize") or ("Alice", 0.1))
    monkeypatch.setattr(executor, "get_most_redundant_mapped_file", lambda *a, **k: ("old.jpg", "old", 0.9))
    monkeypatch.setattr(
        executor, "delete_frigate_person_files", lambda name, files: trace.append(("delete", files)) or True,
    )
    monkeypatch.setattr(executor, "remove_frigate_file", lambda name, f: trace.append(("unmap", f)))

    def reject(asset_id, **kwargs):
        trace.append(("reject", asset_id))
        raise OSError("tracker unwritable")

    monkeypatch.setattr(executor, "mark_rejected", reject)
    traced.statuses.extend([(400, "no face detected"), 200])


@pytest.mark.parametrize(
    "scenario", ["retry", "replacement", "rejection_bookkeeping", "failed_delete", "register_exhaustion"],
)
def test_remote_trace_and_outcome(traced_upload, monkeypatch, scenario):
    trace = traced_upload.trace
    if scenario == "retry":
        traced_upload.statuses.extend([503, 200])
        expected = [*_BEGIN, "recognize", ("post", _REGISTER, 503), ("post", _REGISTER, 200), ("mark", "a"),
                    ("map", "a"), *_FLUSH]
        outcome = [("person", "a", "uploaded", "http_accepted")]
        status = 0
    elif scenario == "replacement":
        _replacement_setup(traced_upload, monkeypatch)
        expected = _REPLACEMENT_TRACE
        outcome = [("person", "a", "uploaded", "http_accepted")]
        status = 0
    elif scenario == "failed_delete":
        _replacement_setup(traced_upload, monkeypatch)
        monkeypatch.setattr(
            executor, "delete_frigate_person_files", lambda name, files: trace.append(("delete", files)) and False,
        )
        expected = [e for e in _REPLACEMENT_TRACE if e[0] != "unmap"]
        outcome = [("person", "a", "uploaded", "http_accepted"), ("person", "a", "failure", "delete_failed")]
        status = 2
    elif scenario == "register_exhaustion":
        _replacement_setup(traced_upload, monkeypatch)
        traced_upload.statuses[:] = [503, 503]
        expected = [*_BEGIN, "recognize", ("post", _REGISTER, 503), ("post", _REGISTER, 503), *_FLUSH]
        outcome = [("person", "a", "retryable_failure", "upload_failed")]
        status = 1
    else:
        _two_candidate_rejection_setup(traced_upload, monkeypatch)
        expected = [
            *_BEGIN,
            "recognize", "recognize",
            ("post", _REGISTER, 400), ("reject", "a"),
            ("post", _REGISTER, 200), ("mark", "b"), ("map", "b"), ("delete", ["old.jpg"]), ("unmap", "old.jpg"),
            *_FLUSH,
        ]
        outcome = [
            ("person", "a", "permanent_rejection", "frigate_rejected"),
            ("person", "a", "failure", "bookkeeping_failed"),
            ("person", "b", "uploaded", "http_accepted"),
        ]
        status = 2
    run = executor.upload_to_frigate([traced_upload.job])
    assert trace == expected
    assert _assets(run) == outcome
    assert run.exit_code(upload_required=True) == status


@pytest.mark.parametrize("match, uploaded", [
    (("Bob", 0.85), False), (("Bob", 0.75), True), (("unknown", 0.95), True), (("alice", 0.95), True),
])
def test_confident_match_to_someone_else_is_not_uploaded(traced_upload, monkeypatch, match, uploaded):
    monkeypatch.setattr(executor, "recognize_face", lambda *a, **k: match)
    monkeypatch.setattr(executor, "get_face_settings", lambda: (True, 0.8))
    monkeypatch.setattr(executor, "get_most_redundant_mapped_file", lambda *a, **k: None)
    run = executor.upload_to_frigate([traced_upload.job])
    # Never a rejection, so a later run can accept the photo.
    assert not [t for t in traced_upload.trace if t[0] == "reject"]
    assert _assets(run) == [
        ("person", "a", "uploaded", "http_accepted") if uploaded
        else ("person", "a", "skipped", "matches_other_person")
    ]


@pytest.mark.parametrize("not_ready, score", [(2, 0.4), (99, None)])
def test_waits_a_bounded_time_for_frigate_to_rebuild_its_model(traced_upload, monkeypatch, not_ready, score):
    calls, waits, marked = [], [], []

    def recognize(*args, **kwargs):
        calls.append(1)
        if len(calls) <= not_ready:
            raise executor.FrigateModelNotReady
        return "Alice", 0.4

    monkeypatch.setattr(executor, "recognize_face", recognize)
    monkeypatch.setattr(executor, "wait_or_stop", waits.append)
    monkeypatch.setattr(executor, "get_most_redundant_mapped_file", lambda *a, **k: None)
    monkeypatch.setattr(executor, "mark_uploaded", lambda asset_id, **k: marked.append(k["frigate_score"]))
    run = executor.upload_to_frigate([traced_upload.job])
    assert waits == list(executor._MODEL_POLL_DELAYS[:not_ready])
    # Never uploaded without an answer about whose face it is.
    assert marked == ([score] if score else [])
    assert _assets(run)[0][2:] == (
        ("uploaded", "http_accepted") if score else ("retryable_failure", "identity_unverified"))


def test_required_upload_failure_reports_upload_failed(traced_upload):
    traced_upload.statuses.extend([503, 503])
    run = executor.upload_to_frigate([traced_upload.job])
    assert [t for t in traced_upload.trace if t[0] == "post"] == [("post", _REGISTER, 503)] * 2
    assert _assets(run) == [("person", "a", "retryable_failure", "upload_failed")]
    assert run.exit_code(upload_required=True) == 1


def test_accepted_upload_then_failed_flush_keeps_event_without_replay(traced_upload, monkeypatch):
    trace = traced_upload.trace

    def flush(f):
        trace.append(("flush", os.path.basename(f)))
        if f == executor.UPLOAD_TRACKER_FILE:
            raise OSError("disk full")

    monkeypatch.setattr(executor, "flush_batch", flush)
    run = executor.upload_to_frigate([traced_upload.job])
    assert [t for t in trace if t[0] == "post"] == [("post", _REGISTER, 200)]
    assert _assets(run) == [("person", "a", "uploaded", "http_accepted")]
    assert _person_errors(run) == [("person", "bookkeeping_failed")]
    assert "disk full" not in repr(run)
    assert run.exit_code(upload_required=True) == 2


def test_failed_tracker_mark_after_acceptance_is_bookkeeping_not_retry(traced_upload, monkeypatch):
    trace = traced_upload.trace

    def mark(asset_id, **kwargs):
        trace.append(("mark", asset_id))
        raise OSError("tracker")

    monkeypatch.setattr(executor, "mark_uploaded", mark)
    run = executor.upload_to_frigate([traced_upload.job])
    assert [t for t in trace if t[0] == "post"] == [("post", _REGISTER, 200)]
    assert _assets(run) == [
        ("person", "a", "uploaded", "http_accepted"), ("person", "a", "failure", "bookkeeping_failed"),
    ]


def test_failed_mapping_is_reported_after_acceptance(traced_upload, monkeypatch):
    def record(*args, **kwargs):
        raise OSError("tracker")

    monkeypatch.setattr(executor, "record_frigate_file", record)
    run = executor.upload_to_frigate([traced_upload.job])
    assert _assets(run) == [
        ("person", "a", "uploaded", "http_accepted"), ("person", "a", "failure", "bookkeeping_failed"),
    ]
    assert run.exit_code(upload_required=True) == 2


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
def test_upload_base_exceptions_propagate_after_flush(traced_upload, monkeypatch, error):
    def record(*args, **kwargs):
        raise error

    monkeypatch.setattr(executor, "record_frigate_file", record)
    with pytest.raises(error):
        executor.upload_to_frigate([traced_upload.job])
    assert traced_upload.trace[-2:] == _FLUSH


def _add_bob(traced):
    (traced.root / "Bob").mkdir()
    (traced.root / "Bob" / "0.jpg").write_bytes(b"crop")
    return {"person": {"name": "Bob", "id": "p2"}, "asset_map": {"0.jpg": "b"}}


def test_first_person_acceptance_then_second_person_setup_failure(traced_upload, monkeypatch):
    bob = _add_bob(traced_upload)
    real_count = executor.get_tracked_frigate_file_count

    def count(name):
        if name == "Bob":
            raise OSError("tracker unreadable")
        return real_count(name)

    monkeypatch.setattr(executor, "get_tracked_frigate_file_count", count)
    run = executor.upload_to_frigate([traced_upload.job, bob])
    assert _assets(run) == [("person", "a", "uploaded", "http_accepted")]
    assert _person_errors(run) == [("p2", "setup_failed")]
    assert [t for t in traced_upload.trace if t[0] == "post"] == [("post", _REGISTER, 200)]
    assert run.exit_code(upload_required=True) == 2


@pytest.mark.parametrize("which", ["upload", "reject"])
def test_begin_batch_failure_keeps_earlier_acceptance_and_releases_lock(traced_upload, monkeypatch, which):
    bob = _add_bob(traced_upload)
    trace = traced_upload.trace
    failing = executor.UPLOAD_TRACKER_FILE if which == "upload" else executor.REJECT_TRACKER_FILE
    calls = {"n": 0}

    def begin(f):
        trace.append(("begin", os.path.basename(f)))
        if f == failing:
            calls["n"] += 1
            if calls["n"] == 2:  # Bob's batch
                raise OSError("lock unavailable")

    monkeypatch.setattr(executor, "begin_batch", begin)
    run = executor.upload_to_frigate([traced_upload.job, bob])
    assert _assets(run) == [("person", "a", "uploaded", "http_accepted")]
    assert _person_errors(run) == [("p2", "setup_failed")]
    assert run.exit_code(upload_required=True) == 2
    bob_trace = trace[trace.index(_FLUSH[1]) + 1:]
    if which == "upload":
        assert bob_trace == [("begin", "frigate_uploaded_ids.json")]
    else:
        # Never leave the first tracker lock half-acquired.
        assert bob_trace == [*_BEGIN, ("flush", "frigate_uploaded_ids.json")]
    assert not [t for t in bob_trace if t[0] == "post"]


def test_listing_failure_is_person_error_not_crash(traced_upload, monkeypatch):
    def fail():
        raise RuntimeError("frigate unreachable at http://secret@x")

    monkeypatch.setattr(executor, "get_all_frigate_person_files", fail)
    run = executor.upload_to_frigate([traced_upload.job])
    assert _person_errors(run) == [("person", "setup_failed")]
    assert run.exit_code(upload_required=True) == 1
    assert "secret" not in repr(run)


def test_at_cap_skip_is_clean_with_reason(traced_upload, monkeypatch):
    traced_upload.job.update(config={"quality_replacement": False})
    monkeypatch.setattr(executor.Config, "MAX_AUTO_IMAGES", 1)
    run = executor.upload_to_frigate([traced_upload.job])
    assert _assets(run) == [("person", "a", "skipped", "at_cap")]
    assert run.exit_code(upload_required=True) == 0


def test_staging_only_upload_is_explicit_skip_never_uploaded(monkeypatch):
    monkeypatch.setattr(executor, "_get_frigate_url", lambda: None)
    job = {"person": {"name": "Alice", "id": "p"}, "asset_map": {"0.jpg": "a"}}
    run = executor.upload_to_frigate([job])
    assert _assets(run) == [("p", "a", "skipped", "frigate_unconfigured")]
    assert run.exit_code(upload_required=False) == 0


def test_two_person_acceptance_then_batch_failure_reaches_cli_exit_2(traced_upload, monkeypatch):
    from winnow import cli
    from winnow.outcomes import RunOutcome

    bob = _add_bob(traced_upload)
    calls = {"n": 0}

    def begin(f):
        calls["n"] += 1
        if calls["n"] == 3:  # Bob's first tracker batch
            raise OSError("lock unavailable")

    monkeypatch.setattr(executor, "begin_batch", begin)
    monkeypatch.setattr(cli, "Config", SimpleNamespace(
        interactive_setup=lambda: None, validate=lambda: None,
        IMMICH_URL="http://immich.test", OUTPUT_DIR="unused", MERGE_DUPLICATE_PEOPLE=False,
    ))
    monkeypatch.setattr(cli, "setup_logging", lambda **kwargs: None)
    monkeypatch.setattr(cli, "get_person_summary", lambda: {})
    monkeypatch.setattr(cli, "get_immich_version", lambda: None)
    monkeypatch.setattr(cli, "get_people", lambda: [{"id": "person", "name": "Alice"}, {"id": "p2", "name": "Bob"}])
    monkeypatch.setattr(cli, "auto_configure", lambda people, **k: [
        dict(traced_upload.job, limit=1, assets=[]), dict(bob, limit=1, assets=[])])
    monkeypatch.setattr(cli, "_show_preview", lambda jobs: None)
    monkeypatch.setattr(cli, "execute_jobs", lambda jobs: RunOutcome())
    monkeypatch.setattr(cli, "_get_frigate_url", lambda: "http://frigate.test")
    monkeypatch.setattr(cli.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setattr(cli.sys, "argv", ["winnow"])
    for key in ("DRY_RUN", "RESET_PERSON", "TRACE_CROP_SIZE"):
        monkeypatch.delenv(key, raising=False)
    assert cli.main() == 2
    assert [t for t in traced_upload.trace if t[0] == "post"] == [("post", _REGISTER, 200)]


# --- Cooperative stop: no dispatch after stop, observed responses fully accounted ---


def _stop_after_post(traced, monkeypatch, stop):
    original = executor.requests.post

    def post(*args, **kwargs):
        response = original(*args, **kwargs)
        stop.set()  # stop arrives while this request is in flight
        return response

    monkeypatch.setattr(executor.requests, "post", post)


def test_stop_during_register_suppresses_retry_but_flushes(traced_upload, monkeypatch):
    import threading

    from winnow.http import RunCancelled, stop_scope

    stop = threading.Event()
    traced_upload.statuses.extend([503, 200])
    _stop_after_post(traced_upload, monkeypatch, stop)
    with stop_scope(stop), pytest.raises(RunCancelled) as cancelled:
        executor.upload_to_frigate([traced_upload.job])
    assert traced_upload.trace == [*_BEGIN, "recognize", ("post", _REGISTER, 503), *_FLUSH]
    assert _assets(cancelled.value.outcome) == []


def test_stop_after_acceptance_completes_bookkeeping_then_stops(traced_upload, monkeypatch):
    import threading

    from winnow.http import RunCancelled, stop_scope

    (traced_upload.root / "Alice" / "1.jpg").write_bytes(b"crop")
    traced_upload.job["asset_map"] = {"0.jpg": "a", "1.jpg": "b"}
    stop = threading.Event()
    _stop_after_post(traced_upload, monkeypatch, stop)
    with stop_scope(stop), pytest.raises(RunCancelled) as cancelled:
        executor.upload_to_frigate([traced_upload.job])
    # Both crops are scored first. The accepted upload is marked, mapped and
    # flushed; no next register is dispatched after the stop.
    assert traced_upload.trace == [
        *_BEGIN, "recognize", "recognize", ("post", _REGISTER, 200), ("mark", "a"), ("map", "a"), *_FLUSH,
    ]
    assert _assets(cancelled.value.outcome) == [("person", "a", "uploaded", "http_accepted")]


def test_stop_during_replacement_delete_keeps_unmap_and_skips_the_next_photo(traced_upload, monkeypatch):
    import threading

    from winnow.http import RunCancelled, stop_scope

    stop = threading.Event()
    _replacement_setup(traced_upload, monkeypatch)
    trace = traced_upload.trace
    monkeypatch.setattr(
        executor, "delete_frigate_person_files",
        lambda name, files: trace.append(("delete", files)) or stop.set() or True,
    )
    (traced_upload.root / "Alice" / "1.jpg").write_bytes(b"crop")
    traced_upload.job["asset_map"] = {"0.jpg": "a", "1.jpg": "b"}
    with stop_scope(stop), pytest.raises(RunCancelled):
        executor.upload_to_frigate([traced_upload.job])
    assert trace == [*_BEGIN, "recognize", *_REPLACEMENT_TRACE[2:]]


def test_stop_during_recognition_skips_register(traced_upload, monkeypatch):
    import threading

    from winnow.http import RunCancelled, stop_scope

    stop = threading.Event()
    trace = traced_upload.trace
    monkeypatch.setattr(executor, "recognize_face", lambda *a, **k: trace.append("recognize") or stop.set())
    with stop_scope(stop), pytest.raises(RunCancelled):
        executor.upload_to_frigate([traced_upload.job])
    assert trace == [*_BEGIN, "recognize", *_FLUSH]


def test_stop_between_people_starts_no_next_person(traced_upload, monkeypatch):
    import threading

    from winnow.http import RunCancelled, stop_scope

    bob = _add_bob(traced_upload)
    stop = threading.Event()
    _stop_after_post(traced_upload, monkeypatch, stop)
    with stop_scope(stop), pytest.raises(RunCancelled) as cancelled:
        executor.upload_to_frigate([traced_upload.job, bob])
    assert [t for t in traced_upload.trace if t[0] == "post"] == [("post", _REGISTER, 200)]
    assert traced_upload.trace.count("recognize") == 1
    assert _assets(cancelled.value.outcome) == [("person", "a", "uploaded", "http_accepted")]


def test_stop_during_staging_finishes_current_asset_and_starts_no_next(staging_fixture, monkeypatch):
    import threading

    from winnow.http import RunCancelled, stop_scope

    stop = threading.Event()
    fetched = []

    def fetch(asset_id):
        fetched.append(asset_id)
        stop.set()
        return SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(executor, "enrich_asset_with_face_data", lambda asset, person: asset)
    monkeypatch.setattr(executor, "fetch_full_image", fetch)
    job = {"person": {"name": "Alice", "id": "p"}, "assets": [{"id": "a"}, {"id": "b"}], "limit": 2}
    with stop_scope(stop), pytest.raises(RunCancelled) as cancelled:
        executor.execute_jobs([job])
    assert fetched == ["a"]
    assert _assets(cancelled.value.outcome) == [("p", "a", "staged", "crop_published")]
    assert (staging_fixture.root / "Alice" / "0.jpg").exists()


def test_without_stop_scope_cancellation_is_absent(traced_upload):
    from winnow.http import current_stop

    assert current_stop() is None
    traced_upload.statuses.extend([503, 200])
    run = executor.upload_to_frigate([traced_upload.job])
    assert [t for t in traced_upload.trace if t[0] == "post"] == [("post", _REGISTER, 503), ("post", _REGISTER, 200)]
    assert _assets(run) == [("person", "a", "uploaded", "http_accepted")]


@pytest.mark.parametrize("status, message, permanent", [
    (400, "No face was detected.", True),
    (400, "Face recognition is not enabled.", False),
    (500, "Could not process request. Try restarting Frigate.", False),
])
def test_only_a_missing_face_permanently_rejects_the_photo(traced_upload, status, message, permanent):
    traced_upload.statuses.extend([(status, message)] * 2)  # the second only answers a retried 500
    run = executor.upload_to_frigate([traced_upload.job])
    assert (("reject", "a") in traced_upload.trace) is permanent
    ((_, _, result, _),) = _assets(run)
    assert result == ("permanent_rejection" if permanent else "retryable_failure")


def test_execute_jobs_skips_local_alignment_model_when_using_immich_ml(staging_fixture, monkeypatch):
    from winnow import embeddings

    monkeypatch.setenv("EMBEDDING_BACKEND", "immich-ml")
    monkeypatch.setenv("IMMICH_ML_URL", "http://immich-ml.test:3003")
    monkeypatch.setattr(embeddings, "get_insightface_app", lambda: pytest.fail("must not load local InsightFace"))
    monkeypatch.setattr(executor, "enrich_asset_with_face_data", lambda asset, person: asset)
    monkeypatch.setattr(executor, "fetch_full_image", lambda asset_id: SimpleNamespace(close=lambda: None))
    job = {"person": {"name": "Alice", "id": "p"}, "assets": [{"id": "a"}], "limit": 1}
    executor.execute_jobs([job])
    assert (staging_fixture.root / "Alice" / "0.jpg").exists()
