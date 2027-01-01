"""Tests for upload tracker — mark, filter, reset, and summary logic."""

import builtins
import fcntl
import json
import os

import pytest


@pytest.fixture(autouse=True)
def isolated_cache(monkeypatch, tmp_path):
    """Point tracker at a temp directory so tests don't touch real cache files."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    from winnow.config import _Config
    _Config.reset()
    from winnow import upload_tracker as ut
    yield tmp_path
    while ut._lock_depth:
        ut._release_lock()
    ut._cache.clear()
    ut._disk_bytes.clear()
    ut._deferred.clear()
    ut._dirty.clear()
    ut._batch_writes.clear()
    _Config.reset()


def test_batched_counts_save_once_and_preserve_fields(isolated_cache, monkeypatch):
    from winnow import upload_tracker as ut

    path = isolated_cache / ut.UPLOAD_TRACKER_FILE
    original = {"opaque": {"keep": True}, "eligibility_schema_version": 1,
                "by_identity": {"instance": {"id": {"person_name": "Alice", "asset_ids": ["a"]}}},
                "by_person": {"Alice": {"asset_ids": ["a"], "extra": 4}, "Bob": ["b"]}}
    path.write_text(json.dumps(original))
    saves = []
    real_save = ut._save
    def save(*args):
        saves.append(args[0])
        return real_save(*args)
    monkeypatch.setattr(ut, "_save", save)
    counts = {"Alice": 4, "Bob": 2, "Carol": 0}
    ut.update_frigate_counts(counts)
    assert len(saves) == 1
    result = json.loads(path.read_text())
    assert result["opaque"] == original["opaque"]
    assert result["by_identity"] == original["by_identity"]
    assert result["by_person"]["Alice"]["extra"] == 4
    assert result["by_person"]["Bob"]["asset_ids"] == ["b"]
    assert {n: result["by_person"][n]["frigate_count"] for n in counts} == counts
    ut.update_frigate_counts(counts)
    assert len(saves) == 1


def test_count_updates_lock_replacement_and_reread_competing_write(isolated_cache, monkeypatch):
    from winnow import upload_tracker as ut

    path = isolated_cache / ut.UPLOAD_TRACKER_FILE
    real_replace = os.replace
    probes = []

    def checked_replace(src, dst):
        read_fd, write_fd = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(read_fd)
            try:
                fd = os.open(ut._lock_path(), os.O_RDWR)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    os.write(write_fd, b"blocked")
                else:
                    os.write(write_fd, b"acquired")
                finally:
                    os.close(fd)
            finally:
                os.close(write_fd)
                os._exit(0)
        os.close(write_fd)
        try:
            result = os.read(read_fd, 32)
        finally:
            os.close(read_fd)
            _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0
        assert result == b"blocked"
        probes.append(dst)
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", checked_replace)
    ut.update_frigate_counts({"Alice": 1})
    # Simulate another cooperating process committing after the first call releases its lock.
    fd = os.open(ut._lock_path(), os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        external = json.loads(path.read_text())
        external["by_person"]["External"] = {"frigate_count": 7, "extra": "keep"}
        path.write_text(json.dumps(external))
    finally:
        os.close(fd)
    ut.update_frigate_counts({"Alice": 2})
    assert len(probes) == 2
    result = json.loads(path.read_text())
    assert result["by_person"]["Alice"]["frigate_count"] == 2
    assert result["by_person"]["External"] == {"frigate_count": 7, "extra": "keep"}


def test_count_mixed_update_preserves_sparse_entry_order_and_noop_bytes(isolated_cache):
    from winnow import upload_tracker as ut

    path = isolated_cache / ut.UPLOAD_TRACKER_FILE
    sparse = {"frigate_count": 3, "opaque": {"keep": [2, 1]}}
    path.write_text(json.dumps({"by_person": {
        "Sparse": sparse, "Changed": ["z", "a", "z"], "Tail": {"other": True},
    }}))
    counts = {"NewZ": 9, "Sparse": 3, "Changed": 4, "NewA": 1}
    ut.update_frigate_counts(counts)
    result = json.loads(path.read_text())
    people = result["by_person"]
    assert list(people) == ["Sparse", "Changed", "Tail", "NewZ", "NewA"]
    assert people["Sparse"] == sparse
    assert people["Changed"]["asset_ids"] == ["z", "a", "z"]
    assert people["Changed"]["frigate_count"] == 4
    assert people["NewZ"]["frigate_count"] == 9
    assert people["NewA"]["frigate_count"] == 1
    before = path.read_bytes()
    ut.update_frigate_counts(counts)
    assert path.read_bytes() == before


def test_empty_count_map_skips_lock_and_corrupt_file_read(isolated_cache, monkeypatch):
    from winnow import upload_tracker as ut

    path = isolated_cache / ut.UPLOAD_TRACKER_FILE
    raw = b'{broken'
    path.write_bytes(raw)
    def unexpected(*args, **kwargs):
        pytest.fail("empty count map must not acquire lock or read tracker")
    monkeypatch.setattr(ut, "_acquire_lock", unexpected)
    monkeypatch.setattr(ut, "_load", unexpected)
    ut.update_frigate_counts({})
    assert path.read_bytes() == raw


def test_noop_count_wrapper_does_not_advance_batch_counter(isolated_cache):
    from winnow import upload_tracker as ut

    path = isolated_cache / ut.UPLOAD_TRACKER_FILE
    path.write_text('{"by_person":{"Alice":{"frigate_count":3}}}')
    key = str(path)
    ut.begin_batch(ut.UPLOAD_TRACKER_FILE)
    try:
        ut.update_frigate_count("Bob", 1)
        assert ut._batch_writes[key] == 1
        ut.update_frigate_count("Alice", 3)
        ut.update_frigate_count("Bob", 1)
        assert ut._batch_writes[key] == 1
    finally:
        ut.flush_batch(ut.UPLOAD_TRACKER_FILE)


def test_count_read_and_immediate_write_failures_propagate(isolated_cache, monkeypatch):
    from winnow import upload_tracker as ut

    path = isolated_cache / ut.UPLOAD_TRACKER_FILE
    path.write_bytes(b'{broken')
    with pytest.raises(ut.TrackerReadError):
        ut.update_frigate_counts({"Alice": 4})
    assert path.read_bytes() == b'{broken'
    path.write_text('{}')
    with monkeypatch.context() as m:
        m.setattr(os, "replace", lambda *args: (_ for _ in ()).throw(OSError("injected")))
        with pytest.raises(ut.TrackerWriteError):
            ut.update_frigate_counts({"Alice": 4})
    assert path.read_text() == '{}'


@pytest.mark.parametrize("early", [False, True])
def test_count_batch_failure_retains_dirty_counts_for_explicit_recovery(isolated_cache, monkeypatch, early):
    from winnow import upload_tracker as ut

    path = isolated_cache / ut.UPLOAD_TRACKER_FILE
    path.write_text('{}')
    ut.begin_batch(ut.UPLOAD_TRACKER_FILE)
    if early:
        monkeypatch.setattr(ut, "_BATCH_FLUSH_EVERY", 1)
    with monkeypatch.context() as m:
        m.setattr(os, "replace", lambda *args: (_ for _ in ()).throw(OSError("injected")))
        if early:
            with pytest.raises(ut.TrackerWriteError):
                ut.update_frigate_counts({"Alice": 4, "Bob": 2})
        else:
            ut.update_frigate_counts({"Alice": 4, "Bob": 2})
            with pytest.raises(ut.TrackerWriteError):
                ut.flush_batch(ut.UPLOAD_TRACKER_FILE)
    assert path.read_text() == '{}'
    assert str(path) in ut._dirty & ut._deferred
    assert ut._cache[str(path)]["by_person"]["Alice"]["frigate_count"] == 4
    ut.flush_batch(ut.UPLOAD_TRACKER_FILE)
    ut._cache.clear()
    assert {n: v["frigate_count"] for n, v in json.loads(path.read_text())["by_person"].items()} == {
        "Alice": 4, "Bob": 2,
    }


@pytest.mark.parametrize("raw", [b'{broken', b'[]', b'{"by_person": []}', b'{"by_person": {"Alice": 7}}'])
def test_invalid_tracker_preserves_exact_bytes(isolated_cache, raw):
    from winnow import upload_tracker as ut

    path = isolated_cache / ut.UPLOAD_TRACKER_FILE
    path.write_bytes(raw)
    with pytest.raises(Exception) as exc:
        ut.mark_uploaded("new", "Alice")
    assert type(exc.value).__name__ == "TrackerReadError"
    assert path.read_bytes() == raw


def test_unreadable_tracker_preserves_bytes(isolated_cache, monkeypatch):
    from winnow import upload_tracker as ut

    path = isolated_cache / ut.UPLOAD_TRACKER_FILE
    raw = b'{"by_person": {}}'
    path.write_bytes(raw)
    original = builtins.open

    def denied(file, *args, **kwargs):
        if str(file) == str(path):
            raise PermissionError("injected")
        return original(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", denied)
    with pytest.raises(Exception) as exc:
        ut.mark_uploaded("new", "Alice")
    assert type(exc.value).__name__ == "TrackerReadError"
    assert path.read_bytes() == raw


@pytest.mark.parametrize("fault", ["replace", "dir_fsync"])
def test_failed_flush_retains_marks_across_reacquisition(isolated_cache, monkeypatch, fault):
    from winnow import upload_tracker as ut

    path = isolated_cache / ut.UPLOAD_TRACKER_FILE
    raw = b'{"by_person": {"Old": ["old"]}}'
    path.write_bytes(raw)
    ut.begin_batch(ut.UPLOAD_TRACKER_FILE)
    ut.mark_uploaded("new", "Alice")
    real_replace, real_fsync = os.replace, os.fsync
    calls = 0

    def fail_replace(*args):
        raise OSError("replace injected")

    def fail_fsync(fd):
        nonlocal calls
        calls += 1
        if calls == (1 if fault == "file_fsync" else 2):
            raise OSError("fsync injected")
        return real_fsync(fd)

    with monkeypatch.context() as m:
        if fault == "replace":
            m.setattr(os, "replace", fail_replace)
        else:
            m.setattr(os, "fsync", fail_fsync)
        with pytest.raises(Exception) as exc:
            ut.flush_batch(ut.UPLOAD_TRACKER_FILE)
        assert type(exc.value).__name__ == "TrackerWriteError"
    assert ut._lock_depth == 0
    if fault != "dir_fsync":
        assert path.read_bytes() == raw
    else:
        assert "new" in path.read_text()
    ut.begin_batch(ut.UPLOAD_TRACKER_FILE)
    ut.flush_batch(ut.UPLOAD_TRACKER_FILE)
    ut._cache.clear()  # simulate a fresh process after durable recovery
    assert ut.load_uploaded_ids() == {"old", "new"}
    assert os.replace is real_replace


def test_direct_flush_retry_holds_lock_during_replacement(isolated_cache, monkeypatch):
    from winnow import upload_tracker as ut

    ut.begin_batch(ut.UPLOAD_TRACKER_FILE)
    ut.mark_uploaded("pending", "Alice")
    with monkeypatch.context() as m:
        def fail_replace(*args):
            raise OSError("injected")

        m.setattr(os, "replace", fail_replace)
        with pytest.raises(ut.TrackerWriteError):
            ut.flush_batch(ut.UPLOAD_TRACKER_FILE)
    assert ut._lock_depth == 0

    real_replace = os.replace
    replacements = []

    def checked_replace(src, dst):
        fd = os.open(ut._lock_path(), os.O_RDWR)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd)
        replacements.append(dst)
        return real_replace(src, dst)

    with monkeypatch.context() as m:
        m.setattr(os, "replace", checked_replace)
        ut.flush_batch(ut.UPLOAD_TRACKER_FILE)  # no intervening begin_batch
    assert len(replacements) == 1
    assert ut._lock_depth == 0
    ut._cache.clear()
    assert ut.load_uploaded_ids() == {"pending"}


@pytest.mark.parametrize("filename,flat_key,mark,load", [
    ("UPLOAD_TRACKER_FILE", "uploaded_asset_ids", "mark_uploaded", "load_uploaded_ids"),
    ("REJECT_TRACKER_FILE", "rejected_asset_ids", "mark_rejected", "load_rejected_ids"),
])
def test_legacy_shapes_and_unknown_fields_survive_mark_and_reload(
    isolated_cache, filename, flat_key, mark, load,
):
    from winnow import upload_tracker as ut

    path = isolated_cache / getattr(ut, filename)
    root_extra = {"nested": [1, {"keep": True}]}
    person_extra = {"opaque": ["keep", 42]}
    original = {
        flat_key: ["flat-id"],
        "unknown_root": root_extra,
        "by_person": {
            "Alice": ["old-list-id"],
            "Bob": {"asset_ids": ["bob-id"], "unknown_person": person_extra},
        },
    }
    path.write_text(json.dumps(original))
    getattr(ut, mark)("new-list-id", "Alice")
    getattr(ut, mark)("new-bob-id", "Bob")
    ut._cache.clear()
    assert getattr(ut, load)() == {
        "flat-id", "old-list-id", "bob-id", "new-list-id", "new-bob-id",
    }
    persisted = json.loads(path.read_text())
    assert persisted[flat_key] == ["flat-id"]
    assert persisted["unknown_root"] == root_extra
    assert persisted["by_person"]["Bob"]["unknown_person"] == person_extra
    assert set(persisted["by_person"]["Alice"]["asset_ids"]) == {"old-list-id", "new-list-id"}


def test_begin_batch_failed_recovery_does_not_discard_state(isolated_cache, monkeypatch):
    from winnow import upload_tracker as ut

    ut.begin_batch(ut.UPLOAD_TRACKER_FILE)
    ut.mark_uploaded("new", "Alice")
    with monkeypatch.context() as m:
        m.setattr(os, "replace", lambda *args: (_ for _ in ()).throw(OSError("injected")))
        with pytest.raises(Exception):
            ut.flush_batch(ut.UPLOAD_TRACKER_FILE)
        with pytest.raises(Exception):
            ut.begin_batch(ut.UPLOAD_TRACKER_FILE)
    assert ut._lock_depth == 0
    ut.begin_batch(ut.UPLOAD_TRACKER_FILE)
    ut.flush_batch(ut.UPLOAD_TRACKER_FILE)
    ut._cache.clear()
    assert ut.load_uploaded_ids() == {"new"}


def test_dirty_recovery_refuses_concurrent_commit(isolated_cache, monkeypatch):
    from winnow import upload_tracker as ut

    path = isolated_cache / ut.UPLOAD_TRACKER_FILE
    ut.mark_uploaded("old", "Alice")
    ut.begin_batch(ut.UPLOAD_TRACKER_FILE)
    ut.mark_uploaded("pending", "Alice")
    with monkeypatch.context() as m:
        m.setattr(os, "replace", lambda *args: (_ for _ in ()).throw(OSError("injected")))
        with pytest.raises(ut.TrackerWriteError):
            ut.flush_batch(ut.UPLOAD_TRACKER_FILE)
    baseline = path.read_bytes()
    concurrent = b'{"by_person":{"Bob":["concurrent"]}}'
    path.write_bytes(concurrent)  # another cooperating writer after lock release
    for retry in (ut.begin_batch, ut.flush_batch):
        with pytest.raises(ut.TrackerWriteError, match="changed"):
            retry(ut.UPLOAD_TRACKER_FILE)
        assert path.read_bytes() == concurrent
        assert ut._lock_depth == 0
        assert "pending" in ut._cache[str(path)]["by_person"]["Alice"]["asset_ids"]
        assert str(path) in ut._dirty & ut._deferred
    path.write_bytes(baseline)  # explicit conflict resolution, not automatic merging
    ut.begin_batch(ut.UPLOAD_TRACKER_FILE)
    ut.flush_batch(ut.UPLOAD_TRACKER_FILE)
    ut._cache.clear()
    assert ut.load_uploaded_ids() == {"old", "pending"}


@pytest.mark.parametrize("field,value", [
    ("scores", {"a": True}), ("frigate_scores", {"a": float("nan")}),
    ("crop_dims", {"a": [1]}), ("superseded", "old.webp"),
])
def test_invalid_nested_values_preserve_bytes(isolated_cache, field, value):
    from winnow import upload_tracker as ut

    path = isolated_cache / ut.UPLOAD_TRACKER_FILE
    raw = json.dumps({"by_person": {"Alice": {field: value}}}).encode()
    path.write_bytes(raw)
    with pytest.raises(ut.TrackerReadError):
        ut.mark_uploaded("new", "Alice")
    assert path.read_bytes() == raw


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("fault", ["replace", "dir_fsync"])
def test_immediate_and_periodic_write_faults(isolated_cache, monkeypatch, batched, fault):
    from winnow import upload_tracker as ut

    path = isolated_cache / ut.UPLOAD_TRACKER_FILE
    ut.mark_uploaded("old", "Alice")
    before = path.read_bytes()
    if batched:
        ut.begin_batch(ut.UPLOAD_TRACKER_FILE)
        monkeypatch.setattr(ut, "_BATCH_FLUSH_EVERY", 1)
    real_fsync = os.fsync
    calls = 0

    def fsync(fd):
        nonlocal calls
        calls += 1
        if calls == (1 if fault == "file_fsync" else 2):
            raise OSError("injected")
        real_fsync(fd)

    with monkeypatch.context() as m:
        if fault == "replace":
            m.setattr(os, "replace", lambda *args: (_ for _ in ()).throw(OSError("injected")))
        else:
            m.setattr(os, "fsync", fsync)
        with pytest.raises(ut.TrackerWriteError):
            ut.mark_uploaded("new", "Alice")
    if fault != "dir_fsync":
        assert path.read_bytes() == before
    if batched:
        assert str(path) in ut._dirty & ut._deferred
        ut.flush_batch(ut.UPLOAD_TRACKER_FILE)
    else:
        ut.mark_uploaded("new", "Alice")  # explicit idempotent retry
    assert ut._lock_depth == 0
    ut._cache.clear()
    assert ut.load_uploaded_ids() == {"old", "new"}
    assert not list(isolated_cache.glob(".*.tmp"))


def test_mark_uploaded_excludes_from_filter():
    from winnow.upload_tracker import filter_already_uploaded, mark_uploaded
    mark_uploaded("a1", person_name="Alice")
    result = filter_already_uploaded(["a1", "b2"])
    assert result == ["b2"]


def test_mark_rejected_excludes_from_filter():
    from winnow.upload_tracker import filter_already_uploaded, mark_rejected
    mark_rejected("x9", person_name="Bob")
    result = filter_already_uploaded(["x9", "y8"])
    assert result == ["y8"]


def test_retry_rejected_includes_rejected():
    from winnow.upload_tracker import filter_already_uploaded, mark_rejected
    mark_rejected("x9", person_name="Bob")
    result = filter_already_uploaded(["x9", "y8"], retry_rejected=True)
    assert "x9" in result


def test_reset_person_clears_records():
    from winnow.upload_tracker import filter_already_uploaded, mark_uploaded, reset_person
    mark_uploaded("a1", person_name="Alice")
    mark_uploaded("a2", person_name="Alice")
    mark_uploaded("b1", person_name="Bob")
    reset_person("Alice")
    assert filter_already_uploaded(["a1", "a2"]) == ["a1", "a2"]
    assert filter_already_uploaded(["b1"]) == []


def test_get_person_summary():
    from winnow.upload_tracker import get_person_summary, mark_rejected, mark_uploaded
    mark_uploaded("a1", person_name="Alice")
    mark_uploaded("a2", person_name="Alice")
    mark_rejected("a3", person_name="Alice")
    mark_uploaded("b1", person_name="Bob")
    summary = get_person_summary()
    assert summary["Alice"]["uploaded"] == 2
    assert summary["Alice"]["rejected"] == 1
    assert summary["Bob"]["uploaded"] == 1
    assert summary["Bob"]["rejected"] == 0


def test_duplicate_marks_are_idempotent():
    from winnow.upload_tracker import filter_already_uploaded, mark_uploaded
    mark_uploaded("dup", person_name="Alice")
    mark_uploaded("dup", person_name="Alice")
    assert filter_already_uploaded(["dup", "new"]) == ["new"]


# ── frigate_files mapping ─────────────────────────────────────────────────────

def test_record_and_remove_frigate_file():
    from winnow.upload_tracker import get_person_summary, record_frigate_file, remove_frigate_file
    record_frigate_file("Alice", "Alice-1000.webp", "asset-a1")
    assert "Alice-1000.webp" in get_person_summary()["Alice"]["frigate_files"]
    remove_frigate_file("Alice", "Alice-1000.webp")
    assert "Alice-1000.webp" not in get_person_summary()["Alice"]["frigate_files"]


def test_score_is_kept_while_another_file_of_the_same_photo_remains():
    from winnow import upload_tracker as ut

    ut.mark_uploaded("asset", person_name="Alice", frigate_score=0.6)
    ut.record_frigate_file("Alice", "first.webp", "asset")
    ut.record_frigate_file("Alice", "second.webp", "asset")
    ut.remove_frigate_file("Alice", "first.webp")
    assert ut.get_most_redundant_mapped_file("Alice") == ("second.webp", "asset", 0.6)
    ut.remove_frigate_file("Alice", "second.webp")
    ut.record_frigate_file("Alice", "third.webp", "asset")
    assert ut.get_most_redundant_mapped_file("Alice") is None


def test_remove_nonexistent_frigate_file_is_safe():
    from winnow.upload_tracker import remove_frigate_file
    # Should not raise even if the file was never recorded
    remove_frigate_file("Alice", "Alice-ghost.webp")


def test_remove_frigate_file_does_not_unmark_asset():
    """Deleting a Frigate file should not re-expose the source asset for upload."""
    from winnow.upload_tracker import (
        filter_already_uploaded,
        mark_uploaded,
        record_frigate_file,
        remove_frigate_file,
    )
    mark_uploaded("asset-a1", person_name="Alice")
    record_frigate_file("Alice", "Alice-1000.webp", "asset-a1")
    remove_frigate_file("Alice", "Alice-1000.webp")
    # Asset must still be excluded — it was deliberately replaced, not lost
    assert filter_already_uploaded(["asset-a1"]) == []


def test_get_tracked_frigate_file_count_counts_only_mapped():
    """Only files explicitly recorded via record_frigate_file count toward the cap."""
    from winnow.upload_tracker import get_tracked_frigate_file_count, mark_uploaded, record_frigate_file
    mark_uploaded("asset-a", person_name="Alice")
    mark_uploaded("asset-b", person_name="Alice")
    record_frigate_file("Alice", "Alice-1000.webp", "asset-a")
    # asset-b is uploaded but not yet mapped — does not count
    assert get_tracked_frigate_file_count("Alice") == 1
    record_frigate_file("Alice", "Alice-1001.webp", "asset-b")
    assert get_tracked_frigate_file_count("Alice") == 2


def test_get_lowest_quality_mapped_file_returns_lowest():
    from winnow.upload_tracker import (
        get_lowest_quality_mapped_file,
        mark_uploaded,
        record_frigate_file,
    )
    mark_uploaded("asset-hi", person_name="Alice", score=0.95)
    mark_uploaded("asset-lo", person_name="Alice", score=0.71)
    record_frigate_file("Alice", "Alice-1000.webp", "asset-hi")
    record_frigate_file("Alice", "Alice-1001.webp", "asset-lo")
    result = get_lowest_quality_mapped_file("Alice")
    assert result is not None
    frigate_filename, asset_id, score = result
    assert frigate_filename == "Alice-1001.webp"
    assert asset_id == "asset-lo"
    assert score == pytest.approx(0.71, abs=0.001)


def test_get_lowest_quality_mapped_file_skips_unscored():
    """Files mapped without a score should not be returned as candidates."""
    from winnow.upload_tracker import (
        get_lowest_quality_mapped_file,
        mark_uploaded,
        record_frigate_file,
    )
    mark_uploaded("asset-scored", person_name="Alice", score=0.85)
    mark_uploaded("asset-noscr", person_name="Alice")
    record_frigate_file("Alice", "Alice-1000.webp", "asset-scored")
    record_frigate_file("Alice", "Alice-1001.webp", "asset-noscr")
    result = get_lowest_quality_mapped_file("Alice")
    assert result is not None
    assert result[1] == "asset-scored"  # only scored file is a candidate


# ── get_tracked_frigate_filenames ─────────────────────────────────────────────

def test_get_tracked_frigate_filenames_returns_mapped():
    from winnow.upload_tracker import get_tracked_frigate_filenames, record_frigate_file
    record_frigate_file("Alice", "Alice-1000.webp", "asset-a")
    record_frigate_file("Alice", "Alice-1001.webp", "asset-b")
    assert get_tracked_frigate_filenames("Alice") == {"Alice-1000.webp", "Alice-1001.webp"}


def test_get_tracked_frigate_filenames_excludes_removed():
    from winnow.upload_tracker import (
        get_tracked_frigate_filenames,
        record_frigate_file,
        remove_frigate_file,
    )
    record_frigate_file("Alice", "Alice-1000.webp", "asset-a")
    record_frigate_file("Alice", "Alice-1001.webp", "asset-b")
    remove_frigate_file("Alice", "Alice-1000.webp")
    assert get_tracked_frigate_filenames("Alice") == {"Alice-1001.webp"}


def test_get_tracked_frigate_filenames_isolated_by_person():
    from winnow.upload_tracker import get_tracked_frigate_filenames, record_frigate_file
    record_frigate_file("Alice", "Alice-1000.webp", "asset-a")
    record_frigate_file("Bob", "Bob-2000.webp", "asset-b")
    assert get_tracked_frigate_filenames("Alice") == {"Alice-1000.webp"}
    assert get_tracked_frigate_filenames("Bob") == {"Bob-2000.webp"}


# ── get_lowest_quality_mapped_file with exclude ───────────────────────────────

def test_get_lowest_quality_exclude_skips_specified_file():
    from winnow.upload_tracker import (
        get_lowest_quality_mapped_file,
        mark_uploaded,
        record_frigate_file,
    )
    mark_uploaded("asset-lo", person_name="Alice", score=0.10)
    mark_uploaded("asset-hi", person_name="Alice", score=0.90)
    record_frigate_file("Alice", "Alice-lo.webp", "asset-lo")
    record_frigate_file("Alice", "Alice-hi.webp", "asset-hi")
    result = get_lowest_quality_mapped_file("Alice", exclude={"Alice-lo.webp"})
    assert result is not None
    assert result[1] == "asset-hi"  # lo was excluded; hi is returned


# ── get_most_redundant_mapped_file ────────────────────────────────────────────

def test_get_most_redundant_none_when_no_frigate_scores():
    from winnow.upload_tracker import get_most_redundant_mapped_file, mark_uploaded, record_frigate_file
    mark_uploaded("asset-a", person_name="Alice", score=0.80)
    record_frigate_file("Alice", "Alice-a.webp", "asset-a")
    # blur score only, no frigate_score → no candidates
    assert get_most_redundant_mapped_file("Alice") is None


def test_get_most_redundant_returns_highest_frigate_score():
    from winnow.upload_tracker import get_most_redundant_mapped_file, mark_uploaded, record_frigate_file
    mark_uploaded("asset-novel", person_name="Alice", score=0.50, frigate_score=0.31)
    mark_uploaded("asset-redundant", person_name="Alice", score=0.90, frigate_score=0.88)
    record_frigate_file("Alice", "Alice-novel.webp", "asset-novel")
    record_frigate_file("Alice", "Alice-redundant.webp", "asset-redundant")
    result = get_most_redundant_mapped_file("Alice")
    assert result is not None
    frigate_filename, asset_id, score = result
    assert frigate_filename == "Alice-redundant.webp"
    assert asset_id == "asset-redundant"
    assert score == pytest.approx(0.88, abs=0.001)


def test_get_most_redundant_exclude_skips_file():
    from winnow.upload_tracker import get_most_redundant_mapped_file, mark_uploaded, record_frigate_file
    mark_uploaded("asset-hi", person_name="Alice", score=0.9, frigate_score=0.85)
    mark_uploaded("asset-lo", person_name="Alice", score=0.5, frigate_score=0.40)
    record_frigate_file("Alice", "Alice-hi.webp", "asset-hi")
    record_frigate_file("Alice", "Alice-lo.webp", "asset-lo")
    result = get_most_redundant_mapped_file("Alice", exclude={"Alice-hi.webp"})
    assert result is not None
    assert result[1] == "asset-lo"  # hi excluded; lo is next highest


# ── cross-process locking ──────────────────────────────────────────────────────

def test_tracker_lock_blocks_concurrent_exclusive_access():
    """While upload_tracker holds the tracker lock, a second (non-blocking) attempt
    to exclusively lock the same file must fail — proving the lock is real and
    guards a second winnow process from racing a read-modify-write."""
    from winnow import upload_tracker as ut

    ut._acquire_lock()
    try:
        lock_path = ut._lock_path()
        assert lock_path.exists()
        fd = os.open(lock_path, os.O_RDWR)
        try:
            with pytest.raises(OSError):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd)
    finally:
        ut._release_lock()

    # Released — a second exclusive, non-blocking lock now succeeds immediately.
    fd = os.open(ut._lock_path(), os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def test_tracker_lock_reentrant_within_process():
    """Nested acquisitions (e.g. begin_batch() for both tracker files, or a tracker
    call made while a batch is open) must not deadlock the process that holds them."""
    from winnow import upload_tracker as ut

    assert ut._lock_depth == 0
    ut._acquire_lock()
    ut._acquire_lock()
    assert ut._lock_depth == 2
    ut._release_lock()
    assert ut._lock_depth == 1
    ut._release_lock()
    assert ut._lock_depth == 0


def test_begin_flush_batch_releases_lock_for_next_caller():
    """begin_batch()/flush_batch() (including a nested mark_uploaded call inside the
    batch) must fully release the lock so it doesn't stay held for the rest of the run."""
    from winnow import upload_tracker as ut
    from winnow.upload_tracker import (
        REJECT_TRACKER_FILE,
        UPLOAD_TRACKER_FILE,
        begin_batch,
        flush_batch,
        mark_uploaded,
    )

    begin_batch(UPLOAD_TRACKER_FILE)
    begin_batch(REJECT_TRACKER_FILE)
    mark_uploaded("a1", person_name="Alice")
    flush_batch(UPLOAD_TRACKER_FILE)
    flush_batch(REJECT_TRACKER_FILE)

    assert ut._lock_depth == 0
    fd = os.open(ut._lock_path(), os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


# ── batched writes: incremental flush bounds crash loss ───────────────────────

def test_batch_defers_writes_below_flush_threshold(isolated_cache):
    """Below the flush threshold, writes stay in memory — batching still avoids
    a disk write per mark."""
    from winnow.upload_tracker import UPLOAD_TRACKER_FILE, begin_batch, flush_batch, mark_uploaded

    tracker_path = isolated_cache / UPLOAD_TRACKER_FILE
    begin_batch(UPLOAD_TRACKER_FILE)
    try:
        mark_uploaded("asset-0", person_name="Alice")
        assert not tracker_path.exists()
    finally:
        flush_batch(UPLOAD_TRACKER_FILE)
    assert tracker_path.exists()


def test_batch_flushes_incrementally_bounding_crash_loss(isolated_cache):
    """A crash mid-batch (SIGKILL/OOM/host crash) must lose at most a bounded number
    of marks, not the whole per-person batch — verified by reading the file straight
    off disk before flush_batch() is ever called."""
    from winnow.upload_tracker import _BATCH_FLUSH_EVERY, UPLOAD_TRACKER_FILE, begin_batch, flush_batch, mark_uploaded

    tracker_path = isolated_cache / UPLOAD_TRACKER_FILE
    begin_batch(UPLOAD_TRACKER_FILE)
    try:
        for i in range(_BATCH_FLUSH_EVERY):
            mark_uploaded(f"asset-{i}", person_name="Alice")
        # Threshold reached: disk already reflects all marks so far, even though
        # flush_batch() has not run yet — simulates surviving a crash here.
        on_disk = json.loads(tracker_path.read_text())
        ids = on_disk["by_person"]["Alice"]["asset_ids"]
        assert len(ids) == _BATCH_FLUSH_EVERY

        # One more mark past the threshold stays deferred again until the next
        # periodic flush or flush_batch().
        mark_uploaded("asset-extra", person_name="Alice")
        on_disk = json.loads(tracker_path.read_text())
        assert len(on_disk["by_person"]["Alice"]["asset_ids"]) == _BATCH_FLUSH_EVERY
    finally:
        flush_batch(UPLOAD_TRACKER_FILE)

    on_disk = json.loads(tracker_path.read_text())
    assert len(on_disk["by_person"]["Alice"]["asset_ids"]) == _BATCH_FLUSH_EVERY + 1


@pytest.mark.parametrize("mark_name,filename,flat", [
    ("mark_uploaded", "UPLOAD_TRACKER_FILE", "uploaded_asset_ids"),
    ("mark_rejected", "REJECT_TRACKER_FILE", "rejected_asset_ids"),
])
def test_new_shared_asset_marks_are_person_scoped(isolated_cache, mark_name, filename, flat):
    """Catch global/new name-keyed writes leaking exclusions across stable IDs."""
    from winnow import upload_tracker as ut

    mark = getattr(ut, mark_name)
    mark("A", "Alice", instance="i1", person_id="p1")

    def filtered(name, pid, instance="i1", retry=False):
        return ut.filter_already_uploaded(
            ["A", "B", "B"], retry, person_name=name, instance=instance, person_id=pid,
        )

    assert filtered("Alice", "p1") == ["B", "B"]
    assert filtered("Bob", "p2") == ["A", "B", "B"]
    assert filtered("Alice", "p3") == ["A", "B", "B"]
    assert filtered("Alicia", "p1") == ["B", "B"]
    assert filtered("Alice", "p1", "i2") == ["A", "B", "B"]
    expected_retry = ["A", "B", "B"] if mark_name == "mark_rejected" else ["B", "B"]
    assert filtered("Alice", "p1", retry=True) == expected_retry
    mark("A", "Bob", instance="i1", person_id="p2")
    ut._cache.clear()
    assert filtered("Bob", "p2") == ["B", "B"]
    data = json.loads((isolated_cache / getattr(ut, filename)).read_text())
    assert data.get(flat, []) == []
    assert all("A" not in ut._get_ids(e) for e in data.get("by_person", {}).values())
    assert ut.filter_already_uploaded(["A"]) == []


@pytest.mark.parametrize("version,scopes", [
    (2, {}), (1, []),
    (1, {"i": {"p": {"person_name": "Alice", "asset_ids": [1]}}}),
])
def test_eligibility_schema_validation_preserves_bytes(isolated_cache, version, scopes):
    """Catch accepting unsupported/malformed scope data and rewriting its bytes."""
    from winnow import upload_tracker as ut

    data = {"by_identity": scopes}
    if version is not None:
        data["eligibility_schema_version"] = version
    raw = json.dumps(data).encode()
    path = isolated_cache / ut.UPLOAD_TRACKER_FILE
    path.write_bytes(raw)
    with pytest.raises(ut.TrackerReadError):
        ut.load_uploaded_ids()
    with pytest.raises(ut.TrackerReadError):
        ut.mark_uploaded("A", "Alice", instance="i", person_id="p")
    assert path.read_bytes() == raw


@pytest.mark.parametrize("kwargs", [
    {"instance": "i"}, {"person_id": "p"},
    {"instance": "", "person_id": "p"}, {"instance": 1, "person_id": "p"},
])
def test_partial_identity_never_saves(isolated_cache, kwargs):
    """Catch a partial explicit pair silently falling back to a global mark."""
    from winnow import upload_tracker as ut

    for operation in (ut.mark_uploaded, ut.mark_rejected):
        with pytest.raises(ValueError):
            operation("A", "Alice", **kwargs)
    with pytest.raises(ValueError):
        ut.filter_already_uploaded(["A"], **kwargs)
    assert not list(isolated_cache.glob("*.json"))


def test_mapping_and_count_conversion_preserves_history(isolated_cache):
    """Catch sorting historical list values during metadata-only conversion."""
    from winnow import upload_tracker as ut

    path = isolated_cache / ut.UPLOAD_TRACKER_FILE
    path.write_text(json.dumps({"by_person": {
        "Alice": ["z", "a", "z"], "Bob": ["z", "a", "z"],
    }}))
    ut.record_frigate_file("Alice", "a.jpg", "a")
    ut.update_frigate_count("Bob", 4)
    ut._cache.clear()
    data = ut._load(ut.UPLOAD_TRACKER_FILE)
    assert data["by_person"]["Alice"]["asset_ids"] == ["z", "a", "z"]
    assert data["by_person"]["Alice"]["frigate_files"] == {"a.jpg": "a"}
    assert data["by_person"]["Bob"]["asset_ids"] == ["z", "a", "z"]
    assert data["by_person"]["Bob"]["frigate_count"] == 4


@pytest.mark.parametrize("filename,flat,mark", [
    ("UPLOAD_TRACKER_FILE", "uploaded_asset_ids", "mark_uploaded"),
    ("REJECT_TRACKER_FILE", "rejected_asset_ids", "mark_rejected"),
])
def test_scoped_write_preserves_legacy_history(isolated_cache, caplog, filename, flat, mark):
    from winnow import upload_tracker as ut

    path = isolated_cache / getattr(ut, filename)
    original = {flat: ["flat"], "extra": {"keep": 1}, "by_person": {
        "Alice": ["z", "a", "z"],
        "Bob": {"asset_ids": ["bob"], "frigate_files": {"b.jpg": "bob"}, "extra": 2},
    }}
    path.write_text(json.dumps(original))
    kwargs = {"instance": "i", "person_id": "p"}
    assert ut.filter_already_uploaded(
        ["flat", "z", "bob", "new", "new"], person_name="Alice", **kwargs,
    ) == ["bob", "new", "new"]
    assert "histor" in caplog.text.lower()
    getattr(ut, mark)("new", "Alice", **kwargs)
    ut._cache.clear()
    data = json.loads(path.read_text())
    assert data[flat] == original[flat] and data["extra"] == original["extra"]
    assert data["by_person"]["Bob"] == original["by_person"]["Bob"]
    alice = data["by_person"]["Alice"]
    assert (alice if isinstance(alice, list) else alice["asset_ids"]) == ["z", "a", "z"]
    assert data["by_identity"]["i"]["p"]["asset_ids"] == ["new"]
    assert ut.filter_already_uploaded(["flat", "z", "new"], person_name="Alice", **kwargs) == []
    assert ut.filter_already_uploaded(
        ["flat", "z", "new"], person_name="Other", instance="i", person_id="other",
    ) == ["z", "new"]


def test_retry_rename_and_scoped_reset(isolated_cache, monkeypatch):
    from winnow import upload_tracker as ut

    monkeypatch.setattr(ut, "_get_frigate_url", lambda: "")
    ut.mark_uploaded("up", "Alice", instance="i", person_id="p1")
    ut.mark_rejected("bad", "Alice", instance="i", person_id="p1")
    ut.mark_rejected("other", "Bob", instance="i", person_id="p2")
    before = {p.name: p.read_bytes() for p in isolated_cache.glob("*.json")}
    kw = dict(person_name="Alicia", instance="i", person_id="p1")
    assert ut.filter_already_uploaded(["up", "bad"], True, **kw) == ["bad"]
    assert ut.filter_already_uploaded(["up", "bad"], **kw) == []
    assert {p.name: p.read_bytes() for p in isolated_cache.glob("*.json")} == before
    assert ut.filter_already_uploaded(["up"], person_name="Alice", instance="i", person_id="p2") == ["up"]
    assert ut.filter_already_uploaded(["up"], person_name="Alice") == []
    assert ut.load_uploaded_ids() == {"up"} and ut.load_rejected_ids() == {"bad", "other"}
    summary = ut.get_person_summary()
    assert summary["Alice"]["uploaded"] == 1 and summary["Alice"]["rejected"] == 1
    assert summary["Alice"]["frigate_files"] == {}
    ut.reset_person("Alice")
    ut._cache.clear()
    assert ut.load_uploaded_ids() == set() and ut.load_rejected_ids() == {"other"}
    ut.reset_person("Bob")
    assert ut.load_rejected_ids() == set()


@pytest.mark.parametrize("filename,mark", [
    ("UPLOAD_TRACKER_FILE", "mark_uploaded"),
    ("REJECT_TRACKER_FILE", "mark_rejected"),
])
@pytest.mark.parametrize("fault", ["replace", "dir_fsync"])
def test_scoped_flush_failure_retains_marks(isolated_cache, monkeypatch, fault, filename, mark):
    from winnow import upload_tracker as ut

    filename = getattr(ut, filename)
    path = isolated_cache / filename
    raw = b'{"by_person":{"Old":["z","a","z"]},"extra":1}'
    path.write_bytes(raw)
    ut.begin_batch(filename)
    getattr(ut, mark)("new", "Alice", instance="i", person_id="p")
    real_fsync = os.fsync
    calls = 0

    def fsync(fd):
        nonlocal calls
        calls += 1
        if calls == (1 if fault == "file_fsync" else 2):
            raise OSError("injected")
        return real_fsync(fd)

    with monkeypatch.context() as m:
        if fault == "replace":
            m.setattr(os, "replace", lambda *args: (_ for _ in ()).throw(OSError("injected")))
        else:
            m.setattr(os, "fsync", fsync)
        with pytest.raises(ut.TrackerWriteError):
            ut.flush_batch(filename)
    assert ut._lock_depth == 0
    if fault != "dir_fsync":
        assert path.read_bytes() == raw
    ut.flush_batch(filename)
    ut._cache.clear()
    data = ut._load(filename)
    assert data["by_person"]["Old"] == ["z", "a", "z"] and data["extra"] == 1
    assert data["by_identity"]["i"]["p"]["asset_ids"] == ["new"]


def test_scoped_rejected_periodic_failure_retains_mark(isolated_cache, monkeypatch):
    from winnow import upload_tracker as ut

    filename = ut.REJECT_TRACKER_FILE
    path = isolated_cache / filename
    ut.mark_rejected("old", "Alice", instance="i", person_id="p")
    before = path.read_bytes()
    ut.begin_batch(filename)
    monkeypatch.setattr(ut, "_BATCH_FLUSH_EVERY", 1)
    with monkeypatch.context() as m:
        m.setattr(os, "replace", lambda *args: (_ for _ in ()).throw(OSError("injected")))
        with pytest.raises(ut.TrackerWriteError):
            ut.mark_rejected("new", "Alice", instance="i", person_id="p")
    assert path.read_bytes() == before
    assert str(path) in ut._dirty & ut._deferred
    ut.flush_batch(filename)
    assert ut._lock_depth == 0
    ut._cache.clear()
    assert ut.load_rejected_ids() == {"old", "new"}
    assert not list(isolated_cache.glob(".*.tmp"))


def test_scoped_rejected_failed_flush_refuses_competing_change(isolated_cache, monkeypatch):
    from winnow import upload_tracker as ut

    filename = ut.REJECT_TRACKER_FILE
    path = isolated_cache / filename
    ut.mark_rejected("old", "Alice", instance="i", person_id="p")
    ut.begin_batch(filename)
    ut.mark_rejected("pending", "Alice", instance="i", person_id="p")
    with monkeypatch.context() as m:
        m.setattr(os, "replace", lambda *args: (_ for _ in ()).throw(OSError("injected")))
        with pytest.raises(ut.TrackerWriteError):
            ut.flush_batch(filename)
    baseline = path.read_bytes()
    concurrent = (
        b'{"eligibility_schema_version":1,"by_identity":'
        b'{"i":{"q":{"person_name":"Bob","asset_ids":["other"]}}}}'
    )
    path.write_bytes(concurrent)
    for retry in (ut.begin_batch, ut.flush_batch):
        with pytest.raises(ut.TrackerWriteError, match="changed"):
            retry(filename)
        assert path.read_bytes() == concurrent
        assert ut._lock_depth == 0
        assert "pending" in ut._cache[str(path)]["by_identity"]["i"]["p"]["asset_ids"]
        assert str(path) in ut._dirty & ut._deferred
    path.write_bytes(baseline)
    ut.flush_batch(filename)
    ut._cache.clear()
    assert ut.load_rejected_ids() == {"old", "pending"}


@pytest.mark.parametrize("filename,mark", [
    ("UPLOAD_TRACKER_FILE", "mark_uploaded"),
    ("REJECT_TRACKER_FILE", "mark_rejected"),
])
def test_scoped_mark_preserves_unknown_identity_fields(isolated_cache, filename, mark):
    from winnow import upload_tracker as ut

    path = isolated_cache / getattr(ut, filename)
    original = {
        "eligibility_schema_version": 1,
        "unknown_root": {"nested": [1, {"keep": True}]},
        "by_identity": {
            "i": {
                "p": {"person_name": "Alice", "asset_ids": ["old"], "unknown": {"x": [1, 2]}},
                "q": {"person_name": "Bob", "asset_ids": ["other"], "unknown": [3]},
            },
            "j": {"r": {"person_name": "Carol", "asset_ids": ["third"], "unknown": False}},
        },
    }
    path.write_text(json.dumps(original))
    getattr(ut, mark)("new", "Alicia", instance="i", person_id="p")
    ut._cache.clear()
    persisted = ut._load(getattr(ut, filename))
    assert persisted["unknown_root"] == original["unknown_root"]
    assert persisted["by_identity"]["i"]["q"] == original["by_identity"]["i"]["q"]
    assert persisted["by_identity"]["j"] == original["by_identity"]["j"]
    updated = persisted["by_identity"]["i"]["p"]
    assert updated["unknown"] == original["by_identity"]["i"]["p"]["unknown"]
    assert updated["person_name"] == "Alicia"
    assert set(updated["asset_ids"]) == {"old", "new"}


def test_find_by_crop_dimension_matches_either_side_and_links_the_frigate_file(isolated_cache):
    from winnow import upload_tracker as ut

    ut.mark_uploaded("wide", "Alice", score=150.0, crop_dims=(112, 90), frigate_score=0.7)
    ut.record_frigate_file("Alice", "first.webp", "wide")
    ut.record_frigate_file("Alice", "second.webp", "wide")
    ut.mark_uploaded("tall", "Bob", crop_dims=(80, 112))  # never scored or mapped
    ut.mark_uploaded("other", "Bob", crop_dims=(111, 113))
    ut.mark_uploaded("unsized", "Bob")

    assert ut.find_by_crop_dimension(112) == [
        {"person": "Alice", "asset_id": "wide", "width": 112, "height": 90,
         "blur_score": 150.0, "frigate_score": 0.7, "frigate_filename": "first.webp"},
        {"person": "Bob", "asset_id": "tall", "width": 80, "height": 112,
         "blur_score": None, "frigate_score": None, "frigate_filename": None},
    ]
    assert ut.find_by_crop_dimension(500) == []


@pytest.mark.parametrize("data", [
    {"uploaded_asset_ids": "abc"},
    {"by_person": {"Alice": {"asset_ids": "abc"}}},
    {"by_person": {"Alice": {"frigate_files": ["a.webp"]}}},
    {"by_person": {"Alice": {"frigate_files": {"a.webp": 1}}}},
    {"by_person": {"Alice": {"frigate_count": -1}}},
    {"eligibility_schema_version": 1, "by_identity": {"i": []}},
    {"eligibility_schema_version": 1, "by_identity": {"i": {"": {"person_name": "Alice", "asset_ids": []}}}},
])
def test_damaged_tracker_fields_stop_the_write_and_keep_the_file(isolated_cache, data):
    from winnow import upload_tracker as ut

    path = isolated_cache / ut.UPLOAD_TRACKER_FILE
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    with pytest.raises(ut.TrackerReadError):
        ut.mark_uploaded("new", "Alice")
    assert path.read_bytes() == raw
    assert ut._lock_depth == 0


def test_dangling_tracker_link_is_an_error_not_an_empty_history(isolated_cache):
    """An unmounted volume behind a symlink must not make every photo look new."""
    from winnow import upload_tracker as ut

    path = isolated_cache / ut.UPLOAD_TRACKER_FILE
    path.symlink_to(isolated_cache / "unmounted" / "tracker.json")
    with pytest.raises(ut.TrackerReadError, match="dangling"):
        ut.load_uploaded_ids()
    with pytest.raises(ut.TrackerReadError, match="dangling"):
        ut.mark_uploaded("new", "Alice")
    assert path.is_symlink()


def test_tracker_replaced_by_a_dangling_link_mid_batch_keeps_pending_marks(isolated_cache):
    from winnow import upload_tracker as ut

    path = isolated_cache / ut.UPLOAD_TRACKER_FILE
    path.write_text('{"by_person": {"Alice": ["old"]}}')
    ut.begin_batch(ut.UPLOAD_TRACKER_FILE)
    ut.mark_uploaded("pending", "Alice")
    path.unlink()
    path.symlink_to(isolated_cache / "unmounted" / "tracker.json")
    with pytest.raises(ut.TrackerReadError, match="dangling"):
        ut.flush_batch(ut.UPLOAD_TRACKER_FILE)
    assert path.is_symlink()
    assert "pending" in ut._cache[str(path)]["by_person"]["Alice"]["asset_ids"]
    assert str(path) in ut._dirty


@pytest.mark.parametrize("filename,flat_key,load", [
    ("UPLOAD_TRACKER_FILE", "uploaded_asset_ids", "load_uploaded_ids"),
    ("REJECT_TRACKER_FILE", "rejected_asset_ids", "load_rejected_ids"),
])
def test_reset_person_frees_only_their_photos_from_the_legacy_list(isolated_cache, filename, flat_key, load):
    from winnow import upload_tracker as ut

    path = isolated_cache / getattr(ut, filename)
    path.write_text(json.dumps({
        flat_key: ["a1", "b1", "unattributed"], "by_person": {"Alice": ["a1"], "Bob": ["b1"]},
    }))
    ut.reset_person("Alice")
    ut._cache.clear()
    assert getattr(ut, load)() == {"b1", "unattributed"}
    data = json.loads(path.read_text())
    assert data[flat_key] == ["b1", "unattributed"]
    assert data["by_person"] == {"Bob": ["b1"]}
