"""Disk-based embedding cache.

Embeddings are cached only under a complete, versioned identity produced by
``embedding_identity`` (see ``EmbeddingCache.get_identity``/``put_identity``).
Legacy asset-only entries keyed by (asset_id, model_version) are never read or
written by ``get_embedding`` any more; existing files are left untouched.
Uses numpy binary format for fast I/O.
"""

import hashlib
import json
import logging
import math
import os
import re
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

MODEL_VERSIONS = {
    "immich": "immich_buffalo_l_v1",
}


# Versioned namespace for identity-keyed entries. Filenames carry this prefix so
# they can never collide with legacy 16-hex asset-only filenames.
_IDENTITY_VERSION = "e1"
# Output format of ``winnow.identity.instance_key``; this helper reuses that
# existing encoding as an opaque input and never re-derives it.
_INSTANCE_KEY_RE = re.compile(r"v1:[0-9a-f]{64}")


def _nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value)


def _finite_number(value) -> bool:
    return (
        isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(value)
    )


def embedding_identity(
    *,
    instance: str,
    person_id: str,
    asset_id: str,
    face_id: str | None,
    bbox: tuple[float, float, float, float],
    dimensions: tuple[int, int],
    representation: str,
    revision: str | None,
    margin: float,
    model_fingerprint: str,
    preprocessing_version: str,
) -> str | None:
    """Return a versioned cache identity, or None when no safe identity exists.

    Pure: performs no I/O and does not read the model fingerprint (it is an
    input). ``instance`` must be the output of ``winnow.identity.instance_key``.
    An absent ``revision`` (no source-backed representation/revision contract),
    an empty/invalid instance or any malformed input yields None, meaning the
    caller must compute uncached. Every input is included in a canonical JSON
    encoding, so field values cannot be confused across delimiters.
    """
    if not (isinstance(instance, str) and _INSTANCE_KEY_RE.fullmatch(instance)):
        return None
    if not (_nonempty_str(person_id) and _nonempty_str(asset_id)):
        return None
    if face_id is not None and not _nonempty_str(face_id):
        return None
    if not (_nonempty_str(representation) and _nonempty_str(revision)):
        return None
    if not (_nonempty_str(model_fingerprint) and _nonempty_str(preprocessing_version)):
        return None
    if not (isinstance(bbox, (tuple, list)) and len(bbox) == 4 and all(_finite_number(v) for v in bbox)):
        return None
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if x2 <= x1 or y2 <= y1:
        return None
    if not (
        isinstance(dimensions, (tuple, list)) and len(dimensions) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in dimensions)
    ):
        return None
    if not (_finite_number(margin) and margin >= 0):
        return None

    payload = [
        _IDENTITY_VERSION,
        instance,
        person_id,
        asset_id,
        face_id,
        [x1, y1, x2, y2],
        [int(dimensions[0]), int(dimensions[1])],
        representation,
        revision,
        float(margin),
        model_fingerprint,
        preprocessing_version,
    ]
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return f"{_IDENTITY_VERSION}:" + hashlib.sha256(encoded).hexdigest()


def _insightface_model_fingerprint() -> str:
    """Derive a version string from buffalo_l .onnx file sizes and mtimes.

    Changes automatically when model files are replaced or updated, preventing
    stale embeddings from a previous model being served from cache.
    Falls back to a static string before the model is downloaded (first run).
    """
    insightface_home = os.environ.get("INSIGHTFACE_HOME", os.path.expanduser("~/.insightface"))
    model_dir = Path(insightface_home) / "models" / "buffalo_l"
    if not model_dir.exists():
        return "buffalo_l_v1"
    onnx_files = sorted(model_dir.glob("*.onnx"))
    if not onnx_files:
        return "buffalo_l_v1"
    fingerprint = "|".join(
        f"{f.name}:{f.stat().st_size}:{int(f.stat().st_mtime)}"
        for f in onnx_files
    )
    return hashlib.sha256(fingerprint.encode()).hexdigest()[:12]


class EmbeddingCache:
    """Simple disk-based embedding cache.

    Embeddings are stored as .npy files in a flat directory,
    keyed by a hash of (asset_id, model_version). The InsightFace version
    is derived from buffalo_l model file metadata so the cache auto-invalidates
    when model files are replaced or updated.
    """

    def __init__(self, cache_dir: str = ".if_cache") -> None:
        self.cache_dir = cache_dir
        self._ensured = False
        immich_ml_model = (os.getenv("IMMICH_ML_MODEL") or "buffalo_l").strip() or "buffalo_l"
        self._model_versions = {
            **MODEL_VERSIONS,
            "insightface": _insightface_model_fingerprint(),
            "immich-ml": f"immich_ml_{immich_ml_model}_v1",
        }

    def _ensure_dir(self) -> None:
        if not self._ensured:
            os.makedirs(self.cache_dir, exist_ok=True)
            self._ensured = True

    def _key(self, asset_id: str, model: str) -> str:
        version = self._model_versions.get(model, model)
        raw = f"{asset_id}:{version}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def _path(self, asset_id: str, model: str) -> str:
        return os.path.join(self.cache_dir, f"{self._key(asset_id, model)}.npy")

    def _identity_path(self, identity: str) -> str:
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        return os.path.join(self.cache_dir, f"{_IDENTITY_VERSION}-{digest}.npy")

    def get_identity(self, identity: str) -> np.ndarray | None:
        """Retrieve an embedding cached under a complete versioned identity."""
        return self._load(self._identity_path(identity))

    def put_identity(self, identity: str, embedding: np.ndarray) -> None:
        """Store an embedding under a complete versioned identity."""
        self._store(self._identity_path(identity), embedding, "identity entry")

    @staticmethod
    def _load(path: str) -> np.ndarray | None:
        if os.path.exists(path):
            try:
                return np.load(path)
            except Exception:
                return None
        return None

    def _store(self, final: str, embedding: np.ndarray, label: str) -> None:
        self._ensure_dir()
        tmp = final.removesuffix(".npy") + ".tmp.npy"
        try:
            np.save(tmp, embedding)
            os.replace(tmp, final)
        except Exception as e:
            logger.warning("Cache write failed for %s: %s", label, type(e).__name__)
            try:
                os.remove(tmp)
            except OSError:
                pass

    def get(self, asset_id: str, model: str = "insightface") -> np.ndarray | None:
        """Retrieve cached embedding, or None if not cached."""
        path = self._path(asset_id, model)
        if os.path.exists(path):
            try:
                return np.load(path)
            except Exception:
                return None
        return None

    def put(self, asset_id: str, embedding: np.ndarray, model: str = "insightface") -> None:
        """Store an embedding in the cache."""
        self._ensure_dir()
        final = self._path(asset_id, model)
        # Insert .tmp before .npy so np.save doesn't auto-append another .npy extension
        # (np.save appends .npy to paths that don't already end in .npy).
        tmp = final.removesuffix(".npy") + ".tmp.npy"
        try:
            np.save(tmp, embedding)
            os.replace(tmp, final)
        except Exception as e:
            logger.warning("Cache write failed for %s: %s", asset_id, e)
            try:
                os.remove(tmp)
            except OSError:
                pass

    def clear(self) -> None:
        """Delete all cached embeddings."""
        if not os.path.isdir(self.cache_dir):
            return
        count = 0
        for f in os.listdir(self.cache_dir):
            if f.endswith(".npy"):
                try:
                    os.remove(os.path.join(self.cache_dir, f))
                    count += 1
                except OSError:
                    pass
        logger.info("Cleared %s cached embeddings.", count)


# Singleton instance
_cache: EmbeddingCache | None = None
_cache_dir: str | None = None


def get_cache(cache_dir: str = ".if_cache") -> EmbeddingCache:
    """Get or create the singleton cache instance.

    Re-creates the instance when ``cache_dir`` changes so that test
    isolation (which resets Config.DATA_DIR via _Config.reset()) always
    writes to the correct directory rather than a stale one.
    """
    global _cache, _cache_dir
    if _cache is None or _cache_dir != cache_dir:
        _cache = EmbeddingCache(cache_dir)
        _cache_dir = cache_dir
    return _cache
