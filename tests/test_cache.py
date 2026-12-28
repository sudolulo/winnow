"""Versioned embedding-cache identity and conservative bypass.

Complete identities here use an explicitly synthetic revision: this is
key-separation contract evidence only, not runtime cache eligibility.
"""

import numpy as np
import pytest
from PIL import Image

from winnow import cache, embeddings
from winnow.cache import embedding_identity
from winnow.config import Config
from winnow.identity import instance_key

BASE = {
    "instance": instance_key("http://immich.test", "http://frigate.test"),
    "person_id": "p1",
    "asset_id": "photo",
    "face_id": "face-p1",
    "bbox": (10.0, 20.0, 90.0, 100.0),
    "dimensions": (400, 200),
    "representation": "preview-jpeg",
    "revision": "synthetic-rev-1",
    "margin": 0.25,
    "model_fingerprint": "abc123",
    "preprocessing_version": "crop-v1",
}

VARIANTS = {
    "frigate_instance": {"instance": instance_key("http://immich.test", "http://frigate-b.test")},
    "immich_base_path": {"instance": instance_key("http://immich.test/sub", "http://frigate.test")},
    "second_person_same_photo": {"person_id": "p2", "face_id": "face-p2"},
    "asset": {"asset_id": "photo-2"},
    "face_id": {"face_id": "face-other"},
    "face_id_absent": {"face_id": None},
    "bbox": {"bbox": (10.0, 20.0, 90.0, 101.0)},
    "dimensions_axes": {"dimensions": (200, 400)},
    "representation": {"representation": "original"},
    "revision": {"revision": "synthetic-rev-2"},
    "margin": {"margin": 0.15},
    "model_fingerprint": {"model_fingerprint": "def456"},
    "preprocessing_version": {"preprocessing_version": "crop-v2"},
}


@pytest.fixture
def pure(monkeypatch):
    # The helper takes its fingerprint as input; it must not read model files.
    monkeypatch.setattr(cache, "_insightface_model_fingerprint", lambda: pytest.fail("fingerprint read"))


def test_cache_identity_separates_person_geometry_transform_and_instance(pure):
    base = embedding_identity(**BASE)
    assert isinstance(base, str) and base
    assert embedding_identity(**dict(BASE)) == base
    # Reuse of the existing instance-key normalization, not a second encoding.
    equivalent = instance_key("http://IMMICH.test:80/", "http://frigate.test/")
    assert embedding_identity(**{**BASE, "instance": equivalent}) == base

    keys = {name: embedding_identity(**{**BASE, **change}) for name, change in VARIANTS.items()}
    assert all(isinstance(key, str) for key in keys.values())
    assert base not in keys.values()
    assert len(set(keys.values())) == len(keys)


def test_cache_identity_encoding_is_unambiguous(pure):
    first = embedding_identity(**{**BASE, "person_id": "a:b", "asset_id": "c"})
    second = embedding_identity(**{**BASE, "person_id": "a", "asset_id": "b:c"})
    assert first is not None and second is not None
    assert first != second


@pytest.mark.parametrize("change", [{"revision": None}, {"instance": ""}])
def test_incomplete_cache_identity_is_none(pure, change):
    assert embedding_identity(**{**BASE, **change}) is None


@pytest.fixture
def cache_env(tmp_path, monkeypatch):
    monkeypatch.setenv("INSIGHTFACE_HOME", str(tmp_path / "models"))
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(Config, "ENABLE_CACHE", True)
    monkeypatch.setattr(Config, "DATA_DIR", str(cache_dir))
    monkeypatch.setattr(cache, "_cache", None)
    monkeypatch.setattr(cache, "_cache_dir", None)
    # Stale asset-only entry written through the existing legacy key path.
    cache.EmbeddingCache(str(cache_dir)).put("photo", np.full(4, 9.0), "insightface")
    monkeypatch.setattr(cache, "_cache", None)
    monkeypatch.setattr(cache, "_cache_dir", None)
    snapshot = {path.name: path.read_bytes() for path in cache_dir.iterdir()}
    assert len(snapshot) == 1

    calls = []

    def compute(img_pil, target_box=None):
        calls.append(img_pil.size)
        return np.arange(4.0) + len(calls)

    monkeypatch.setattr(embeddings, "get_face_embedding", compute)
    return cache_dir, snapshot, calls


def _assert_old_file_untouched(cache_dir, snapshot):
    for name, data in snapshot.items():
        assert (cache_dir / name).read_bytes() == data


def test_unknown_revision_bypasses_disk_and_old_asset_only_cache(cache_env, monkeypatch):
    cache_dir, snapshot, calls = cache_env

    def forbidden(*args, **kwargs):
        pytest.fail("disk cache used without a safe identity")

    monkeypatch.setattr(embeddings, "get_cache", forbidden)
    monkeypatch.setattr(cache, "get_cache", forbidden)
    for method in ("__init__", "get", "put"):
        monkeypatch.setattr(cache.EmbeddingCache, method, forbidden)
    image = Image.new("RGB", (8, 8))

    results = [
        embeddings.get_embedding(image, "photo"),
        embeddings.get_embedding(image, "photo"),
        embeddings.get_embedding(image, "photo", cache_identity=None),
        embeddings.get_embedding(image, "photo", cache_identity=embedding_identity(**{**BASE, "revision": None})),
    ]

    assert len(calls) == 4
    for index, result in enumerate(results, 1):
        np.testing.assert_array_equal(result, np.arange(4.0) + index)
    assert sorted(path.name for path in cache_dir.iterdir()) == sorted(snapshot)
    _assert_old_file_untouched(cache_dir, snapshot)


def test_safe_identity_hits_only_its_own_versioned_entry(cache_env, monkeypatch):
    cache_dir, snapshot, calls = cache_env
    image = Image.new("RGB", (8, 8))
    p1 = embedding_identity(**BASE)
    p2 = embedding_identity(**{**BASE, **VARIANTS["second_person_same_photo"]})

    first = embeddings.get_embedding(image, "photo", cache_identity=p1)
    # A fresh cache instance proves the hit comes from disk, not memory.
    monkeypatch.setattr(cache, "_cache", None)
    monkeypatch.setattr(cache, "_cache_dir", None)
    again = embeddings.get_embedding(image, "photo", cache_identity=p1)
    other = embeddings.get_embedding(image, "photo", cache_identity=p2)

    assert len(calls) == 2
    np.testing.assert_array_equal(first, np.arange(4.0) + 1)
    np.testing.assert_array_equal(again, first)
    np.testing.assert_array_equal(other, np.arange(4.0) + 2)
    _assert_old_file_untouched(cache_dir, snapshot)


def test_disabled_cache_ignores_safe_identity(cache_env, monkeypatch):
    cache_dir, snapshot, calls = cache_env
    monkeypatch.setattr(Config, "ENABLE_CACHE", False)
    image = Image.new("RGB", (8, 8))
    identity = embedding_identity(**BASE)

    embeddings.get_embedding(image, "photo", cache_identity=identity)
    embeddings.get_embedding(image, "photo", cache_identity=identity)

    assert len(calls) == 2
    assert sorted(path.name for path in cache_dir.iterdir()) == sorted(snapshot)


def test_damaged_entry_is_recomputed_and_repaired_but_a_failure_is_never_cached(cache_env, monkeypatch):
    cache_dir, _, calls = cache_env
    image = Image.new("RGB", (8, 8))
    identity = embedding_identity(**BASE)
    compute = embeddings.get_face_embedding

    monkeypatch.setattr(embeddings, "get_face_embedding", lambda *args: None)  # e.g. Immich ML timed out
    assert embeddings.get_embedding(image, "photo", cache_identity=identity) is None
    monkeypatch.setattr(embeddings, "get_face_embedding", compute)
    embeddings.get_embedding(image, "photo", cache_identity=identity)
    assert len(calls) == 1

    (entry,) = cache_dir.glob("e1-*.npy")
    entry.write_bytes(entry.read_bytes()[:-8])  # another process was killed while writing
    repaired = embeddings.get_embedding(image, "photo", cache_identity=identity)
    assert len(calls) == 2
    np.testing.assert_array_equal(embeddings.get_embedding(image, "photo", cache_identity=identity), repaired)
    assert len(calls) == 2
