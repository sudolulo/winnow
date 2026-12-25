"""Persistent tracker for Immich asset IDs already uploaded/rejected by Frigate.

Two separate JSON files in DATA_DIR:
  frigate_uploaded_ids.json  — successfully uploaded assets
  frigate_rejected_ids.json  — assets Frigate rejected (e.g. no face detected)

Both are excluded from future candidate pools. To reset:
  - All:           delete both files
  - One person:    call reset_person("Name") or set RESET_PERSON=Name
  - Rejects only:  delete frigate_rejected_ids.json, or set RETRY_REJECTED=true

by_person schema (frigate_uploaded_ids.json):
  {
    "asset_ids":      ["immich-id-1", ...],                    # all assets we attempted to upload
    "scores":         {"immich-id-1": 450.3},                  # Laplacian blur variance at upload time
    "frigate_scores": {"immich-id-1": 0.87},                   # Frigate recognition confidence (0-1) pre-upload
    "frigate_files":  {"PersonName-123.webp": "immich-id-1"},  # Frigate filename → asset ID
    "crop_dims":      {"immich-id-1": [640, 480]},             # crop pixel dimensions at upload time
    "superseded":     ["PersonName-122.webp"],                 # replaced files whose delete is not yet confirmed
    "frigate_count":  42                                       # last known Frigate training image count
  }

frigate_scores stores pre-upload recognize scores (0-1 sigmoid-mapped cosine
similarity). High score = the existing training set already covers this face
condition well. Low score = a gap — novel/diverse for the training set.

frigate_files only contains files winnow uploaded — files added manually through
Frigate's UI are never mapped here and are never touched by quality replacement.
"""

import fcntl
import json
import logging
import math
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .frigate_api import _get_frigate_url, delete_frigate_person_files
from .http import check_stop

logger = logging.getLogger(__name__)


class TrackerReadError(RuntimeError):
    """Existing tracker cannot safely be read."""


class TrackerWriteError(RuntimeError):
    """Tracker write failed; after replacement durability may be uncertain."""

UPLOAD_TRACKER_FILE = "frigate_uploaded_ids.json"
REJECT_TRACKER_FILE = "frigate_rejected_ids.json"
LOCK_FILE = ".tracker.lock"

# Number of deferred _save calls a batch accumulates before it is flushed to disk
# early. Bounds how many marks a crash mid-batch (SIGKILL/OOM/host crash) can lose —
# without this, begin_batch()/flush_batch() defer every write for an entire
# per-person upload loop, so a crash could lose every mark from that person's batch
# even though the files are already live in Frigate.
_BATCH_FLUSH_EVERY = 10

# Write-through in-memory cache keyed by the resolved file path.
# Reduces per-call JSON reads from O(calls) to O(1) after the first load.
# Keyed by full path so tests with isolated tmp dirs never share entries.
_cache: dict[str, dict] = {}
# Last observed/replaced bytes, for fail-closed recovery after releasing a failed batch.
_disk_bytes: dict[str, bytes | None] = {}
_deferred: set[str] = set()  # paths whose disk writes are batched until flush_batch()
_dirty: set[str] = set()    # deferred paths that received at least one _save during the batch
_batch_writes: dict[str, int] = {}  # deferred _save calls since the last disk write, per path

# Cross-process lock guarding the load-mutate-save cycle below. Two winnow
# invocations against the same DATA_DIR (e.g. a scheduled run overlapping a
# manual `docker exec`, which the docs explicitly instruct) can otherwise race
# a read-modify-write and silently lose whichever one saves first. Reentrant
# within a single process (depth-counted) so begin_batch()/flush_batch() pairs
# and nested tracker calls made while a batch is open don't self-deadlock.
_lock_fd: int | None = None
_lock_depth = 0


def _tracker_path(filename: str) -> Path:
    try:
        from .config import Config
        return Path(Config.DATA_DIR) / filename
    except (ImportError, AttributeError):
        return Path(filename)


def _lock_path() -> Path:
    return _tracker_path(LOCK_FILE)


def _acquire_lock() -> None:
    """Acquire the cross-process tracker lock. Reentrant within this process."""
    global _lock_fd, _lock_depth
    if _lock_depth == 0:
        path = _lock_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_RDWR)
        fcntl.flock(fd, fcntl.LOCK_EX)  # blocks until any other process's lock is released
        _lock_fd = fd
        try:
            for key in _dirty:
                _check_disk_unchanged(Path(key))
        except Exception:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
            _lock_fd = None
            raise
        # Cache entries not part of an in-progress deferred batch may be stale —
        # another process could have written to disk since we last read them.
        # Drop them so the critical section that follows re-reads from disk.
        for key in list(_cache):
            if key not in _deferred and key not in _dirty:
                del _cache[key]
    _lock_depth += 1


def _release_lock() -> None:
    global _lock_fd, _lock_depth
    if _lock_depth <= 0:
        return
    _lock_depth -= 1
    if _lock_depth == 0 and _lock_fd is not None:
        fcntl.flock(_lock_fd, fcntl.LOCK_UN)
        os.close(_lock_fd)
        _lock_fd = None


@contextmanager
def _locked():
    """Context manager wrapping a single load-mutate-save cycle in the tracker lock."""
    _acquire_lock()
    try:
        yield
    finally:
        _release_lock()


def _validate_tracker(data: object) -> None:
    if not isinstance(data, dict):
        raise ValueError("root must be an object")
    for key in ("uploaded_asset_ids", "rejected_asset_ids"):
        if key in data and (not isinstance(data[key], list) or
                            not all(isinstance(item, str) for item in data[key])):
            raise ValueError(f"{key} must be a list of strings")
    if "eligibility_schema_version" in data or "by_identity" in data:
        if type(data.get("eligibility_schema_version")) is not int or data["eligibility_schema_version"] != 1:
            raise ValueError("unsupported eligibility schema version")
        scopes = data.get("by_identity")
        if not isinstance(scopes, dict):
            raise ValueError("by_identity must be an object")
        for instance, persons in scopes.items():
            if not isinstance(instance, str) or not instance or not isinstance(persons, dict):
                raise ValueError("invalid identity instance")
            for person_id, entry in persons.items():
                if not isinstance(person_id, str) or not person_id or not isinstance(entry, dict):
                    raise ValueError("invalid identity person")
                name, ids = entry.get("person_name"), entry.get("asset_ids")
                if (
                    not isinstance(name, str) or not name or not isinstance(ids, list)
                    or not all(isinstance(i, str) for i in ids)
                ):
                    raise ValueError("invalid identity entry")
    people = data.get("by_person", {})
    if not isinstance(people, dict):
        raise ValueError("by_person must be an object")
    for entry in people.values():
        if isinstance(entry, list):
            ids = entry
        elif isinstance(entry, dict):
            ids = entry.get("asset_ids", [])
            for key in ("scores", "frigate_scores", "frigate_files", "crop_dims"):
                if key in entry and not isinstance(entry[key], dict):
                    raise ValueError(f"{key} must be an object")
            for key in ("scores", "frigate_scores"):
                if any(type(v) not in (int, float) or not math.isfinite(v)
                       for v in entry.get(key, {}).values()):
                    raise ValueError(f"{key} values must be finite numbers")
            if any(not isinstance(v, str) for v in entry.get("frigate_files", {}).values()):
                raise ValueError("frigate_files values must be strings")
            superseded = entry.get("superseded", [])
            if not isinstance(superseded, list) or not all(isinstance(f, str) for f in superseded):
                raise ValueError("superseded must be a list of strings")
            if any(not isinstance(v, list) or len(v) != 2 or
                   any(type(n) is not int or n <= 0 for n in v)
                   for v in entry.get("crop_dims", {}).values()):
                raise ValueError("crop_dims values must be pairs of positive integers")
            if "frigate_count" in entry and (type(entry["frigate_count"]) is not int or
                                              entry["frigate_count"] < 0):
                raise ValueError("frigate_count must be a nonnegative integer")
        else:
            raise ValueError("person entry must be a list or object")
        if not isinstance(ids, list) or not all(isinstance(item, str) for item in ids):
            raise ValueError("asset_ids must be a list of strings")


def _load(filename: str) -> dict:
    path = _tracker_path(filename)
    key = str(path)
    if key in _cache:
        return _cache[key]
    try:
        with open(path, "rb") as f:
            raw = f.read()
        data = json.loads(raw)
        _validate_tracker(data)
    except FileNotFoundError:
        if os.path.lexists(path):
            raise TrackerReadError(f"Cannot read tracker {path}: dangling path") from None
        data = {}
        raw = None
    except (OSError, UnicodeError, ValueError, OverflowError) as e:
        raise TrackerReadError(f"Cannot read tracker {path}: {e}") from e
    _cache[key] = data
    _disk_bytes[key] = raw
    return data


def _check_disk_unchanged(path: Path) -> None:
    try:
        current = path.read_bytes()
    except FileNotFoundError:
        if os.path.lexists(path):
            raise TrackerReadError(f"Cannot read tracker {path}: dangling path") from None
        current = None
    except OSError as e:
        raise TrackerReadError(f"Cannot read tracker {path}: {e}") from e
    if current != _disk_bytes.get(str(path)):
        raise TrackerWriteError(
            f"Tracker {path} changed while dirty state was retained; "
            "preserve both versions and resolve the conflict before retrying"
        )


def _write_to_disk(path: Path, data: dict) -> None:
    # Requires a local filesystem with atomic replacement and directory fsync.
    if str(path) in _dirty:
        _check_disk_unchanged(path)
    tmp = None
    replaced = False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        tmp = Path(name)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            payload = json.dumps(data, indent=2)
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        replaced = True
        _disk_bytes[str(path)] = payload.encode("utf-8")
        dir_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except Exception as e:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                logger.warning("Could not remove temporary tracker file %s", tmp)
        detail = "replacement occurred; durability uncertain" if replaced else "replacement not completed"
        raise TrackerWriteError(f"Cannot write tracker {path}: {detail}: {e}") from e


def _save(filename: str, data: dict) -> None:
    path = _tracker_path(filename)
    key = str(path)
    if key in _deferred:
        _cache[key] = data  # accumulate in cache; disk write deferred until flush_batch()
        _dirty.add(key)
        # Flush early every _BATCH_FLUSH_EVERY marks so a crash mid-batch (SIGKILL/OOM/
        # host crash) loses at most a bounded number of marks instead of the whole batch.
        # Safe without re-acquiring the lock: begin_batch() already holds it for the
        # duration of the batch.
        _batch_writes[key] = _batch_writes.get(key, 0) + 1
        if _batch_writes[key] >= _BATCH_FLUSH_EVERY:
            _write_to_disk(path, data)
            _dirty.discard(key)
            _batch_writes[key] = 0
        return
    _write_to_disk(path, data)
    _cache[key] = data  # update cache only after successful write


def begin_batch(filename: str) -> None:
    """Defer tracker disk writes for filename. All _save calls accumulate in the
    in-memory cache until flush_batch() is called (with periodic early flushes —
    see _BATCH_FLUSH_EVERY). Use around per-person upload loops to reduce N writes
    towards 1.

    Acquires the cross-process tracker lock, held until the matching flush_batch()
    releases it, so a concurrent winnow invocation against the same DATA_DIR can't
    interleave a read-modify-write with this batch.

    If a previous batch for this file was interrupted before flush_batch() was called
    (e.g. an exception escaped the upload loop), the leftover cache state is flushed
    to disk here before starting fresh so that partial progress is not silently lost.
    """
    _acquire_lock()
    path = _tracker_path(filename)
    key = str(path)
    try:
        if key in _dirty:
            _write_to_disk(path, _cache[key])
            _dirty.discard(key)
        _deferred.add(key)
        _batch_writes[key] = 0
    except Exception:
        _release_lock()
        raise


def checkpoint_batch(filename: str) -> None:
    """Write an open batch's pending state to disk now, keeping the batch and its lock.

    Used after each accepted upload, so a crash cannot lose track of a file that
    is already in Frigate. On failure the state stays pending for the next write.
    """
    path = _tracker_path(filename)
    key = str(path)
    if key in _dirty:
        _write_to_disk(path, _cache[key])
        _dirty.discard(key)
        _batch_writes[key] = 0


def flush_batch(filename: str) -> None:
    """Write the accumulated cache state for filename to disk and release the tracker lock
    acquired by the matching begin_batch().

    The lock release always runs, even if the disk write raises, so a write failure
    (e.g. a full disk) can't leave the tracker lock held for the rest of the process.
    """
    path = _tracker_path(filename)
    key = str(path)
    if _lock_depth == 0:
        _acquire_lock()
    try:
        if key in _dirty:
            _write_to_disk(path, _cache[key])
        _deferred.discard(key)
        _dirty.discard(key)
        _batch_writes.pop(key, None)
    finally:
        _release_lock()


def _flat_key(filename: str) -> str:
    return "uploaded_asset_ids" if filename == UPLOAD_TRACKER_FILE else "rejected_asset_ids"


def _get_ids(entry: list | dict) -> list[str]:
    """Extract asset_ids from either the old list format or the new dict format."""
    if isinstance(entry, list):
        return entry
    return entry.get("asset_ids", [])


def _migrate_entry(entry: list | dict) -> dict:
    """Ensure by_person entry is in the current dict format."""
    if isinstance(entry, list):
        return {"asset_ids": list(entry), "scores": {}, "frigate_scores": {}, "frigate_files": {}, "crop_dims": {}}
    # Copy top-level and all nested dicts so callers' mutations never reach the cache.
    result = dict(entry)
    result["asset_ids"] = list(result.get("asset_ids", []))
    result["scores"] = dict(result.get("scores", {}))
    result["frigate_scores"] = dict(result.get("frigate_scores", {}))
    result["frigate_files"] = dict(result.get("frigate_files", {}))
    result["crop_dims"] = dict(result.get("crop_dims", {}))
    return result


def _mark(
    filename: str,
    asset_id: str,
    person_name: str | None,
    score: float | None = None,
    crop_dims: tuple[int, int] | None = None,
    frigate_score: float | None = None,
    *, instance: str | None = None, person_id: str | None = None,
) -> None:
    _validate_identity(instance, person_id)
    if not person_name:
        logger.warning("_mark called with empty person_name for asset %s — asset not recorded", asset_id)
        return
    with _locked():
        data = _load(filename)
        new_data = dict(data)
        if instance is not None:
            scopes = dict(data.get("by_identity", {}))
            persons = dict(scopes.get(instance, {}))
            scoped = dict(persons.get(person_id, {}))
            scoped["person_name"] = person_name
            scoped["asset_ids"] = sorted(set(scoped.get("asset_ids", [])) | {asset_id})
            persons[person_id] = scoped
            scopes[instance] = persons
            new_data["eligibility_schema_version"] = 1
            new_data["by_identity"] = scopes
        if instance is not None and filename == REJECT_TRACKER_FILE:
            _save(filename, new_data)
            return
        by_person = dict(data.get("by_person", {}))
        entry = _migrate_entry(by_person.get(person_name, {}))
        if instance is None:
            if isinstance(by_person.get(person_name), list):
                if asset_id not in entry["asset_ids"]:
                    entry["asset_ids"].append(asset_id)
            else:
                ids = set(entry["asset_ids"])
                ids.add(asset_id)
                entry["asset_ids"] = sorted(ids)
        if score is not None:
            entry["scores"][asset_id] = round(score, 4)
        if crop_dims is not None:
            entry["crop_dims"][asset_id] = [crop_dims[0], crop_dims[1]]
        if frigate_score is not None:
            entry["frigate_scores"][asset_id] = round(frigate_score, 4)
        by_person[person_name] = entry
        new_data["by_person"] = by_person
        _save(filename, new_data)
    logger.debug("Marked %s in %s (%s)", asset_id, filename, person_name)


def _validate_identity(instance: str | None, person_id: str | None) -> None:
    if instance is None and person_id is None:
        return
    if not isinstance(instance, str) or not instance or not isinstance(person_id, str) or not person_id:
        raise ValueError("instance and person_id must be nonempty strings together")


def _scoped_entries(data: dict):
    for persons in data.get("by_identity", {}).values():
        yield from persons.values()


# ── Public API ────────────────────────────────────────────────────────────────

def load_uploaded_ids() -> set[str]:
    """Return all asset IDs recorded as uploaded. Derives from by_person (primary)
    plus any legacy flat list still present in old tracker files."""
    data = _load(UPLOAD_TRACKER_FILE)
    ids = {aid for e in data.get("by_person", {}).values() for aid in _get_ids(e)}
    ids.update(data.get("uploaded_asset_ids", []))  # backward compat with pre-0.6.1 files
    for entry in _scoped_entries(data):
        ids.update(entry["asset_ids"])
    return ids


def load_rejected_ids() -> set[str]:
    """Return all asset IDs recorded as rejected. Derives from by_person (primary)
    plus any legacy flat list still present in old tracker files."""
    data = _load(REJECT_TRACKER_FILE)
    ids = {aid for e in data.get("by_person", {}).values() for aid in _get_ids(e)}
    ids.update(data.get("rejected_asset_ids", []))  # backward compat with pre-0.6.1 files
    for entry in _scoped_entries(data):
        ids.update(entry["asset_ids"])
    return ids


def mark_uploaded(
    asset_id: str,
    person_name: str | None = None,
    score: float | None = None,
    crop_dims: tuple[int, int] | None = None,
    frigate_score: float | None = None,
    *, instance: str | None = None, person_id: str | None = None,
) -> None:
    _mark(UPLOAD_TRACKER_FILE, asset_id, person_name, score=score, crop_dims=crop_dims,
          frigate_score=frigate_score, instance=instance, person_id=person_id)


def mark_rejected(asset_id: str, person_name: str | None = None, *,
                  instance: str | None = None, person_id: str | None = None) -> None:
    _mark(REJECT_TRACKER_FILE, asset_id, person_name, instance=instance, person_id=person_id)




def record_frigate_file(
    person_name: str, frigate_filename: str, asset_id: str, *, supersedes: str | None = None,
) -> None:
    """Record a Frigate filename → asset_id mapping.

    ``supersedes`` names the mapped file this one replaces. It is saved together
    with the mapping, so an interrupted or failed delete can be finished later.
    """
    with _locked():
        src = _load(UPLOAD_TRACKER_FILE)
        by_person = dict(src.get("by_person", {}))
        entry = _migrate_entry(by_person.get(person_name, {}))
        entry["frigate_files"][frigate_filename] = asset_id
        if supersedes is not None:
            entry["superseded"] = [*entry.get("superseded", []), supersedes]
        by_person[person_name] = entry
        data = dict(src)
        data["by_person"] = by_person
        _save(UPLOAD_TRACKER_FILE, data)
    logger.debug("Mapped Frigate file %s for %s", frigate_filename, person_name)


def get_superseded_files(person_name: str) -> list[str]:
    """Mapped files already replaced by a newer upload but not yet confirmed deleted."""
    entry = _migrate_entry(_load(UPLOAD_TRACKER_FILE).get("by_person", {}).get(person_name, {}))
    return [f for f in entry.get("superseded", []) if f in entry["frigate_files"]]


def clear_superseded_files(person_name: str) -> None:
    """Keep the person's replaced files after all; they stay mapped."""
    with _locked():
        src = _load(UPLOAD_TRACKER_FILE)
        by_person = dict(src.get("by_person", {}))
        entry = _migrate_entry(by_person.get(person_name, {}))
        if entry.pop("superseded", None) is None:
            return
        by_person[person_name] = entry
        _save(UPLOAD_TRACKER_FILE, {**src, "by_person": by_person})


def remove_frigate_file(person_name: str, frigate_filename: str) -> None:
    """Remove a Frigate filename from the mapping after it has been deleted.

    Does NOT unmark the source asset_id — the deletion was deliberate and
    we don't want to re-upload the inferior image on the next run.
    """
    remove_frigate_files_batch(person_name, [frigate_filename])


def remove_frigate_files_batch(person_name: str, frigate_filenames: list[str]) -> None:
    """Remove multiple Frigate filenames in a single load/save."""
    with _locked():
        src = _load(UPLOAD_TRACKER_FILE)
        raw = src.get("by_person", {}).get(person_name)
        if raw is None:
            return
        entry = _migrate_entry(raw)
        for fn in frigate_filenames:
            asset_id = entry["frigate_files"].pop(fn, None)
            if asset_id is not None and asset_id not in entry["frigate_files"].values():
                entry["frigate_scores"].pop(asset_id, None)
        if "superseded" in entry:
            entry["superseded"] = [f for f in entry["superseded"] if f not in frigate_filenames]
            if not entry["superseded"]:
                del entry["superseded"]
        by_person = dict(src.get("by_person", {}))  # copy so assignment does not mutate the cache
        by_person[person_name] = entry
        data = dict(src)
        data["by_person"] = by_person
        _save(UPLOAD_TRACKER_FILE, data)
    logger.debug(f"Removed {len(frigate_filenames)} Frigate file mapping(s) for {person_name}")


def get_tracked_frigate_file_count(person_name: str) -> int:
    """Return the number of Frigate training files winnow has mapped for this person.

    Used as the cap baseline so that manually-added Frigate files do not
    consume slots from winnow's managed quota.
    """
    data = _load(UPLOAD_TRACKER_FILE)
    entry = _migrate_entry(data.get("by_person", {}).get(person_name, {}))
    return len(entry["frigate_files"])


def get_tracked_frigate_filenames(person_name: str) -> set[str]:
    """Return the set of Frigate filenames currently mapped in the tracker for a person.

    Used as a pre-upload baseline when the Frigate GET API is unreachable at
    upload start, so reconciliation can still identify newly uploaded files.
    """
    data = _load(UPLOAD_TRACKER_FILE)
    entry = _migrate_entry(data.get("by_person", {}).get(person_name, {}))
    return set(entry["frigate_files"].keys())


def has_frigate_scores(person_name: str) -> bool:
    """Return True if any mapped file for this person has a stored Frigate recognition score."""
    data = _load(UPLOAD_TRACKER_FILE)
    raw = data.get("by_person", {}).get(person_name)
    if not raw or isinstance(raw, list):
        return False
    frigate_files = raw.get("frigate_files", {})
    frigate_scores = raw.get("frigate_scores", {})
    return any(asset_id in frigate_scores for asset_id in frigate_files.values())


def _pick_mapped_file(
    person_name: str, score_key: str, *, highest: bool, exclude: set[str] | None = None
) -> tuple[str, str, float] | None:
    data = _load(UPLOAD_TRACKER_FILE)
    entry = _migrate_entry(data.get("by_person", {}).get(person_name, {}))
    scores = entry.get(score_key, {})
    seen_assets: set[str] = set()
    candidates = []
    for ff, asset_id in entry.get("frigate_files", {}).items():
        if (exclude is None or ff not in exclude) and asset_id in scores and asset_id not in seen_assets:
            seen_assets.add(asset_id)
            candidates.append((ff, asset_id, scores[asset_id]))
    if not candidates:
        return None
    return max(candidates, key=lambda x: x[2]) if highest else min(candidates, key=lambda x: x[2])


def get_lowest_quality_mapped_file(
    person_name: str, exclude: set[str] | None = None
) -> tuple[str, str, float] | None:
    """Return (frigate_filename, asset_id, score) for the mapped file with the lowest
    blur score, or None if no mapped files with known scores exist.

    Used for quality replacement when no Frigate scores are available.
    Pass `exclude` to skip files that failed to delete this run.
    """
    return _pick_mapped_file(person_name, "scores", highest=False, exclude=exclude)


def get_most_redundant_mapped_file(
    person_name: str, exclude: set[str] | None = None
) -> tuple[str, str, float] | None:
    """Return (frigate_filename, asset_id, score) for the mapped file with the highest
    Frigate recognition score, or None if no mapped files with Frigate scores exist.

    High Frigate score = the training set already covers this face condition well
    = the most redundant file and therefore the best replacement target.
    Pass `exclude` to skip files that failed to delete this run.
    """
    return _pick_mapped_file(person_name, "frigate_scores", highest=True, exclude=exclude)


def find_by_crop_dimension(size: int) -> list[dict]:
    """Return all tracked crops whose width or height matches `size` pixels.

    Returns a list of dicts: {person, asset_id, width, height, blur_score, frigate_filename}.
    frigate_filename is None when the Frigate mapping was lost to a reconciliation race.
    """
    data = _load(UPLOAD_TRACKER_FILE)
    results = []
    for person_name, raw_entry in data.get("by_person", {}).items():
        entry = _migrate_entry(raw_entry)
        scores = entry.get("scores", {})
        frigate_files = entry.get("frigate_files", {})
        asset_to_frigate: dict[str, str] = {}
        for fn, aid in frigate_files.items():
            asset_to_frigate.setdefault(aid, fn)  # first-seen wins; plain inversion silently drops duplicates
        frigate_scores = entry.get("frigate_scores", {})
        for asset_id, dims in entry.get("crop_dims", {}).items():
            if not isinstance(dims, (list, tuple)) or len(dims) < 2:
                continue
            w, h = dims[0], dims[1]
            if w == size or h == size:
                results.append({
                    "person": person_name,
                    "asset_id": asset_id,
                    "width": w,
                    "height": h,
                    "blur_score": scores.get(asset_id),
                    "frigate_score": frigate_scores.get(asset_id),
                    "frigate_filename": asset_to_frigate.get(asset_id),
                })
    return results


def update_frigate_count(person_name: str, count: int) -> None:
    """Record Frigate's authoritative training image count for a person.

    Compatible wrapper around update_frigate_counts().
    """
    update_frigate_counts({person_name: count})


def update_frigate_counts(counts: dict[str, int]) -> None:
    """Record observed Frigate training image counts for many people at once.

    One locked read/update/save cycle; the tracker is saved only when at least one
    stored legacy frigate_count value changes. Unrelated top-level, by_identity and
    per-person fields are preserved, and the cached tracker is never mutated in
    place (copy-on-write), so a failed save leaves the previous state intact unless
    an open batch retains it as dirty. No network calls are made under the lock.
    Read and immediate write failures propagate from this call; within an open
    deferred batch below its early-write threshold the write happens at flush_batch().
    """
    if not counts:
        return
    with _locked():
        data = _load(UPLOAD_TRACKER_FILE)
        current = data.get("by_person", {})
        by_person = None
        for person_name, count in counts.items():
            raw = current.get(person_name)
            if (isinstance(raw, dict) and "frigate_count" in raw
                    and type(raw["frigate_count"]) is type(count) and raw["frigate_count"] == count):
                continue
            if by_person is None:
                by_person = dict(current)
            entry = _migrate_entry(by_person.get(person_name, {}))
            entry["frigate_count"] = count
            by_person[person_name] = entry
        if by_person is None:
            return
        new_data = dict(data)
        new_data["by_person"] = by_person
        _save(UPLOAD_TRACKER_FILE, new_data)


def reset_all_people() -> None:
    """Reset all tracking data in two writes (O(P) Frigate API calls, O(1) disk writes).

    Preferred over calling reset_person() in a loop when RESET_PERSON=* — that
    approach is O(P²) because each call rebuilds the flat list from all remaining entries.
    """
    with _locked():
        upload_data = _load(UPLOAD_TRACKER_FILE)
        frigate_url = _get_frigate_url()
        if not frigate_url:
            logger.info("FRIGATE_URL not set — skipping Frigate file deletion")
        for person_name, raw_entry in upload_data.get("by_person", {}).items():
            entry = _migrate_entry(raw_entry)
            frigate_filenames = list(entry.get("frigate_files", {}).keys())
            if not frigate_filenames:
                continue
            if frigate_url:
                # After a stop no next person's delete starts and the trackers are
                # not wiped, so undeleted people keep their mappings; already
                # deleted files are pruned from mappings by a later run.
                check_stop()
                if delete_frigate_person_files(person_name, frigate_filenames):
                    logger.info(f"Deleted {len(frigate_filenames)} Frigate file(s) for {person_name}")
                else:
                    logger.warning(
                        f"Could not delete Frigate files for {person_name} — tracker reset proceeding anyway"
                    )
        _save(UPLOAD_TRACKER_FILE, {})
        _save(REJECT_TRACKER_FILE, {})
    logger.info("Reset all tracking data")


def reset_person(person_name: str) -> None:
    """Remove all uploaded and rejected records for a given person.

    Also deletes winnow-managed Frigate training files so the next run starts
    clean rather than uploading on top of orphaned files. Manually-added Frigate
    files (not in frigate_files) are never touched. Proceeds with tracker reset
    even if Frigate is unreachable.
    """
    with _locked():
        upload_data = _load(UPLOAD_TRACKER_FILE)
        entry = _migrate_entry(upload_data.get("by_person", {}).get(person_name, {}))
        frigate_filenames = list(entry.get("frigate_files", {}).keys())
        if frigate_filenames:
            if not _get_frigate_url():
                logger.info(f"FRIGATE_URL not set — skipping Frigate file deletion for {person_name}")
            elif delete_frigate_person_files(person_name, frigate_filenames):
                logger.info(f"Deleted {len(frigate_filenames)} Frigate file(s) for {person_name}")
            else:
                logger.warning(f"Could not delete Frigate files for {person_name} — tracker reset proceeding anyway")

        changed = False
        for filename in (UPLOAD_TRACKER_FILE, REJECT_TRACKER_FILE):
            src = upload_data if filename == UPLOAD_TRACKER_FILE else _load(REJECT_TRACKER_FILE)
            by_person = dict(src.get("by_person", {}))  # copy so pop() does not mutate the cache
            tracker_entry = by_person.pop(person_name, None)
            scopes = {instance: {pid: entry for pid, entry in persons.items()
                                  if entry["person_name"] != person_name}
                      for instance, persons in src.get("by_identity", {}).items()}
            scoped_changed = scopes != src.get("by_identity", {})
            if tracker_entry is not None or scoped_changed:
                data = dict(src)
                if tracker_entry is not None:
                    data["by_person"] = by_person
                if scoped_changed:
                    data["by_identity"] = scopes
                flat_key = _flat_key(filename)
                person_ids = set(_get_ids(tracker_entry)) if tracker_entry is not None else set()
                if person_ids and flat_key in data and not isinstance(data[flat_key], list):
                    logger.warning(
                        "reset_person: %s has unexpected type for %s (%s) — skipping flat-list cleanup;"
                        " all persons' legacy IDs in this field are unaffected but unreadable",
                        filename, flat_key, type(data[flat_key]).__name__,
                    )
                elif person_ids and flat_key in data:
                    data[flat_key] = sorted(set(data[flat_key]) - person_ids)
                _save(filename, data)
                changed = True
    if changed:
        logger.info(f"Reset tracking data for {person_name}")
    else:
        logger.debug(f"reset_person: no tracking data found for {person_name}")


def get_person_summary() -> dict[str, dict]:
    """Return {person_name: {uploaded, rejected, frigate_count, scores, frigate_files}} for display/capacity."""
    upload_root = _load(UPLOAD_TRACKER_FILE)
    reject_root = _load(REJECT_TRACKER_FILE)
    uploaded_data = upload_root.get("by_person", {})
    rejected_data = reject_root.get("by_person", {})
    uploaded_scoped = list(_scoped_entries(upload_root))
    rejected_scoped = list(_scoped_entries(reject_root))
    names = set(uploaded_data) | set(rejected_data) | {e["person_name"] for e in uploaded_scoped + rejected_scoped}
    result = {}
    for name in sorted(names):
        u_entry = _migrate_entry(uploaded_data.get(name, {}))
        r_entry = _migrate_entry(rejected_data.get(name, {}))
        result[name] = {
            "uploaded": len(set(u_entry["asset_ids"]) | {
                aid for e in uploaded_scoped if e["person_name"] == name for aid in e["asset_ids"]
            }),
            "rejected": len(set(r_entry["asset_ids"]) | {
                aid for e in rejected_scoped if e["person_name"] == name for aid in e["asset_ids"]
            }),
            "frigate_count": u_entry.get("frigate_count"),
            "scores": u_entry["scores"],
            "frigate_files": u_entry["frigate_files"],
        }
    return result


def filter_already_uploaded(
    asset_ids: list[str],
    retry_rejected: bool = False,
    *, person_name: str | None = None, instance: str | None = None, person_id: str | None = None,
) -> list[str]:
    """Return eligible IDs, conservatively retaining applicable historical exclusions."""
    _validate_identity(instance, person_id)
    if person_name is None and instance is None:
        exclude = load_uploaded_ids()
        if not retry_rejected:
            exclude |= load_rejected_ids()
    else:
        exclude = set()
        historical = set()
        filenames = [UPLOAD_TRACKER_FILE] + ([] if retry_rejected else [REJECT_TRACKER_FILE])
        for filename in filenames:
            data = _load(filename)
            historical.update(data.get(_flat_key(filename), []))
            historical.update(_get_ids(data.get("by_person", {}).get(person_name, {})))
            if instance is not None:
                entry = data.get("by_identity", {}).get(instance, {}).get(person_id)
                if entry is not None:
                    exclude.update(entry["asset_ids"])
            else:
                for entry in _scoped_entries(data):
                    if entry["person_name"] == person_name:
                        exclude.update(entry["asset_ids"])
        if historical.intersection(asset_ids):
            logger.warning("Historical named or identity-unknown flat exclusions apply; identity cannot be inferred")
        exclude.update(historical)
    new_ids = [aid for aid in asset_ids if aid not in exclude]
    skipped = len(asset_ids) - len(new_ids)
    if skipped:
        logger.info(f"Skipping {skipped} assets already uploaded or rejected by Frigate")
    return new_ids
