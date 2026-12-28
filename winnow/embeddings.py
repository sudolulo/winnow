"""
Embedding interface for face diversity selection.

- Faces: local InsightFace (ArcFace/Buffalo_L, detection+recognition only)
  or remote Immich ML (POST /predict), reusing the model Immich already runs
- Caching: Disk-based cache avoids recomputation on reruns
"""

import ctypes
import gc
import importlib
import io
import json
import logging
import os
import threading
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image

from .cache import get_cache
from .config import _getenv_bool, _getenv_positive_int, clean_url, parse_embedding_backend, redact_url
from .http import request_same_origin

logger = logging.getLogger(__name__)

# Winnow only uses 5-point landmarks/boxes (detection) and ArcFace vectors (recognition).
# Skipping 2d106det, 1k3d68, and genderage cuts local ONNX memory/VRAM by ~40%.
_INSIGHTFACE_MODULES = ["detection", "recognition"]


@contextmanager
def _suppress_output():
    """Suppress stdout/stderr at the file-descriptor level, silencing C extension noise."""
    devnull_fd = None
    saved_out = None
    saved_err = None
    try:
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        saved_out = os.dup(1)
        saved_err = os.dup(2)
        os.dup2(devnull_fd, 1)
        os.dup2(devnull_fd, 2)
        yield
    finally:
        # Each block is a separate sequential statement. A BaseException (e.g.
        # KeyboardInterrupt) raised inside block N would propagate past blocks N+1
        # and N+2, leaving saved_err or devnull_fd unclosed. In CPython, KI is
        # delivered between bytecodes, not mid-syscall; os.dup2 is a single C call
        # and completes atomically, so this race is not realistically triggerable.
        if saved_out is not None:
            try:
                os.dup2(saved_out, 1)
            except OSError as e:
                logger.debug("_suppress_output: failed to restore stdout fd: %s", e)
            finally:
                try:
                    os.close(saved_out)
                except OSError:
                    pass
        if saved_err is not None:
            try:
                os.dup2(saved_err, 2)
            except OSError as e:
                logger.debug("_suppress_output: failed to restore stderr fd: %s", e)
            finally:
                try:
                    os.close(saved_err)
                except OSError:
                    pass
        if devnull_fd is not None:
            try:
                os.close(devnull_fd)
            except OSError:
                pass


# Lazy-loaded singleton
_insightface_app = None
_insightface_loaded = False

# Remote Immich ML state
_immich_ml_ready = False
_immich_ml_session: requests.Session | None = None
_immich_ml_session_lock = threading.Lock()

# time.monotonic() of the last failed load/probe, or None. Callers load once per person,
# so this wait keeps an offline host from repeating the download or probe for each of them.
_load_failed_at = None
_LOAD_RETRY_SECONDS = 600


@dataclass(slots=True)
class _RemoteFace:
    bbox: tuple[float, float, float, float]
    embedding: np.ndarray


def _is_force_cpu() -> bool:
    """Check if CPU mode is forced via environment variable."""
    return _getenv_bool("FORCE_CPU", False)


def _get_immich_ml_url() -> str:
    return clean_url(os.getenv("IMMICH_ML_URL"))


def _get_immich_ml_model() -> str:
    return (os.getenv("IMMICH_ML_MODEL") or "buffalo_l").strip() or "buffalo_l"


def _get_immich_ml_timeout() -> int:
    return _getenv_positive_int("IMMICH_ML_TIMEOUT", 30)


def get_embedding_backend() -> str:
    """Resolve the active embedding backend: 'immich-ml' or 'local'."""
    configured = parse_embedding_backend(os.getenv("EMBEDDING_BACKEND"))
    if configured == "immich-ml":
        return "immich-ml"
    if configured == "local":
        return "local"
    return "immich-ml" if _get_immich_ml_url() else "local"


def using_local_embeddings() -> bool:
    """True when embeddings run locally with InsightFace rather than remote Immich ML."""
    return get_embedding_backend() == "local"


def _get_immich_ml_session() -> requests.Session:
    global _immich_ml_session
    with _immich_ml_session_lock:
        if _immich_ml_session is None:
            _immich_ml_session = requests.Session()
        return _immich_ml_session


def _preload_cuda_libs() -> None:
    """Preload CUDA/cuDNN DLLs so onnxruntime-gpu registers CUDAExecutionProvider.

    Starting with onnxruntime-gpu 1.19+, CUDA/cuDNN libraries are no longer
    bundled inside the ORT package — they come from the nvidia-* pip packages.
    preload_dlls() locates them automatically via site-packages discovery.
    """
    try:
        import onnxruntime
        if hasattr(onnxruntime, "preload_dlls"):
            onnxruntime.preload_dlls(cuda=True, cudnn=True)
            logger.debug("Preloaded CUDA/cuDNN DLLs for onnxruntime-gpu")
        else:
            logger.debug("onnxruntime.preload_dlls() not available (ORT < 1.21)")
    except Exception as e:
        logger.warning("Failed to preload CUDA/cuDNN DLLs: %s", e)


def _amd_gpu_available() -> bool:
    """Whether the ROCm runtime sees a GPU.

    onnxruntime-rocm aborts the whole process when there is none, so ask first.
    """
    try:
        count = ctypes.c_int(0)
        return ctypes.CDLL("libamdhip64.so.6").hipGetDeviceCount(ctypes.byref(count)) == 0 and count.value > 0
    except (OSError, AttributeError) as e:
        logger.debug("ROCm runtime unavailable: %s", e)
        return False


# =============================================================================
# InsightFace (Local Faces)
# =============================================================================


def _runs_on_cpu(app) -> bool:
    return all(m.session.get_providers() == ["CPUExecutionProvider"] for m in app.models.values())


def _load_on_cpu():
    """Load the model on the CPU and remember it, or return None."""
    global _insightface_app, _insightface_loaded
    insightface_home = os.environ.get("INSIGHTFACE_HOME", os.path.expanduser("~/.insightface"))
    try:
        from insightface.app import FaceAnalysis

        t0 = time.time()
        with _suppress_output():
            app = FaceAnalysis(
                name="buffalo_l",
                root=insightface_home,
                allowed_modules=_INSIGHTFACE_MODULES,
                providers=["CPUExecutionProvider"],
            )
            app.prepare(ctx_id=-1, det_size=(640, 640))
    except Exception as e:
        logger.error("InsightFace CPU fallback failed: %s", e)
        return None
    logger.info("InsightFace Buffalo_L: ready on CPU (fallback, %.1fs)", time.time() - t0)
    _insightface_app = app
    _insightface_loaded = True
    return app


def get_insightface_app():
    """Singleton for InsightFace app with automatic GPU/CPU fallback.

    A loaded model or a missing package is remembered. Any other failure (such as
    a failed download) is tried again after ``_LOAD_RETRY_SECONDS``.
    """
    global _insightface_app, _insightface_loaded, _load_failed_at
    if _insightface_loaded:
        return _insightface_app
    if _load_failed_at is not None and time.monotonic() - _load_failed_at < _LOAD_RETRY_SECONDS:
        return None

    ctx_id = -1
    insightface_home = os.environ.get("INSIGHTFACE_HOME", os.path.expanduser("~/.insightface"))
    try:
        import onnxruntime as ort
        from insightface.app import FaceAnalysis

        # Preload CUDA/cuDNN DLLs before any ORT InferenceSession is created.
        # Silently no-ops on ROCm/Intel builds where preload_dlls() is absent.
        _preload_cuda_libs()

        # Disk cache check — lets the user know whether a download is coming
        buffalo_path = Path(insightface_home) / "models" / "buffalo_l"
        if buffalo_path.exists() and any(buffalo_path.iterdir()):
            logger.info("InsightFace Buffalo_L: found in model cache")
        else:
            logger.info("InsightFace Buffalo_L: not cached — downloading now (~300 MB)")

        # TensorRT and MIGraphX are compiled in, but their libraries are not in the images
        unused = {"TensorrtExecutionProvider", "MIGraphXExecutionProvider"}
        providers = [p for p in ort.get_available_providers() if p not in unused]
        if _is_force_cpu():
            providers = ["CPUExecutionProvider"]
        elif "ROCMExecutionProvider" in providers and not _amd_gpu_available():
            providers.remove("ROCMExecutionProvider")
        logger.debug("ONNX providers available: %s", providers)

        gpu_providers = {
            "CUDAExecutionProvider",
            "ROCMExecutionProvider",
            "MPSExecutionProvider",
            "CoreMLExecutionProvider",
            "OpenVINOExecutionProvider",
        }
        has_gpu_provider = bool(gpu_providers & set(providers))
        ctx_id = -1 if _is_force_cpu() else (0 if has_gpu_provider else -1)

        # For OpenVINO EP, inject device_type from env var (default CPU; set GPU for Intel Arc/iGPU)
        has_openvino = "OpenVINOExecutionProvider" in providers
        if has_openvino:
            openvino_device = os.getenv("OPENVINO_DEVICE", "CPU")
            providers = [
                ("OpenVINOExecutionProvider", {"device_type": openvino_device})
                if p == "OpenVINOExecutionProvider" else p
                for p in providers
            ]
            logger.debug("OpenVINO EP: device_type=%s", openvino_device)

        if not has_gpu_provider and not _is_force_cpu():
            logger.warning(
                "No GPU execution provider found — running InsightFace on CPU. "
                "Ensure the container has GPU access and the correct variant image is used "
                "(gpu for NVIDIA, rocm for AMD, intel for Intel Arc/iGPU)."
            )

        if ctx_id < 0:
            device_str = "CPU"
        elif has_openvino:
            device_str = f"OpenVINO ({os.getenv('OPENVINO_DEVICE', 'CPU')})"
        else:
            device_str = "GPU"
        logger.info("InsightFace Buffalo_L: loading into memory on %s...", device_str)

        t0 = time.time()
        with _suppress_output():
            app = FaceAnalysis(
                name="buffalo_l",
                root=insightface_home,
                allowed_modules=_INSIGHTFACE_MODULES,
                providers=providers,
            )
            app.prepare(ctx_id=ctx_id, det_size=(640, 640))

        # onnxruntime falls back to the CPU without raising when a GPU library or device is missing
        if ctx_id == 0 and _runs_on_cpu(app):
            logger.warning(
                "The GPU could not be used, so InsightFace is running on the CPU. "
                "Check that the container has access to the GPU."
            )
            device_str = "CPU"
        logger.info("InsightFace Buffalo_L: ready on %s (%.1fs)", device_str, time.time() - t0)
        _insightface_app = app
        _insightface_loaded = True
        return _insightface_app

    except ImportError:
        logger.error("InsightFace not installed!")
        _insightface_loaded = True
        return None
    except Exception as e:
        logger.error("Failed to load InsightFace: %s", e)
        if ctx_id == 0:
            logger.warning("InsightFace GPU load failed — retrying on CPU...")
            if (app := _load_on_cpu()) is not None:
                return app
        _load_failed_at = time.monotonic()
        return None


# =============================================================================
# Immich ML (Remote Faces)
# =============================================================================


def _ping_immich_ml() -> bool:
    """Verify Immich ML reachability via GET /ping."""
    global _immich_ml_ready, _load_failed_at
    if _immich_ml_ready:
        return True
    if _load_failed_at is not None and time.monotonic() - _load_failed_at < _LOAD_RETRY_SECONDS:
        return False

    url = _get_immich_ml_url()
    if not url:
        logger.error("EMBEDDING_BACKEND=immich-ml requires IMMICH_ML_URL to be set")
        _load_failed_at = time.monotonic()
        return False

    model = _get_immich_ml_model()
    timeout = min(_get_immich_ml_timeout(), 10)
    try:
        response = request_same_origin(
            "GET",
            f"{url}/ping",
            origin=url,
            session=_get_immich_ml_session(),
            timeout=timeout,
        )
        try:
            response.raise_for_status()
        finally:
            response.close()
    except Exception as e:
        logger.error("Failed to connect to Immich ML at %s: %s", redact_url(url), e)
        _load_failed_at = time.monotonic()
        return False

    logger.info("Immich ML: connected at %s (model=%s)", redact_url(url), model)
    _immich_ml_ready = True
    _load_failed_at = None
    return True


def _parse_immich_ml_faces(payload: object) -> list[_RemoteFace]:
    if not isinstance(payload, dict):
        return []
    raw_faces = payload.get("facial-recognition")
    if not isinstance(raw_faces, list):
        return []

    parsed: list[_RemoteFace] = []
    for item in raw_faces:
        if not isinstance(item, dict):
            continue
        box = item.get("boundingBox")
        raw_emb = item.get("embedding")
        if not isinstance(box, dict) or raw_emb is None:
            continue
        try:
            coords = (float(box["x1"]), float(box["y1"]), float(box["x2"]), float(box["y2"]))
            if isinstance(raw_emb, str):
                raw_emb = json.loads(raw_emb)
            vec = np.asarray(raw_emb, dtype=np.float32)
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if vec.ndim != 1 or vec.size == 0 or not np.all(np.isfinite(vec)):
            continue
        parsed.append(_RemoteFace(bbox=coords, embedding=vec))
    return parsed


def _get_immich_ml_face_embedding(
    img_pil: Image.Image,
    target_box: tuple[float, float, float, float] | None = None,
) -> np.ndarray | None:
    """Request face detection + recognition embeddings from Immich ML /predict."""
    if _load_failed_at is not None and not _immich_ml_ready:
        return None
    url = _get_immich_ml_url()
    if not url:
        return None

    model = _get_immich_ml_model()
    timeout = _get_immich_ml_timeout()
    entries = {
        "facial-recognition": {
            "detection": {"modelName": model, "options": {"minScore": 0.5}},
            "recognition": {"modelName": model},
        }
    }

    try:
        buf = io.BytesIO()
        img_pil.convert("RGB").save(buf, format="JPEG", quality=95)
        response = request_same_origin(
            "POST",
            f"{url}/predict",
            origin=url,
            session=_get_immich_ml_session(),
            data={"entries": json.dumps(entries)},
            files={"image": ("face.jpg", buf.getvalue(), "image/jpeg")},
            timeout=timeout,
        )
        try:
            response.raise_for_status()
            payload = response.json()
        finally:
            response.close()
    except Exception as e:
        logger.error("Error getting face embedding from Immich ML: %s", e)
        return None

    faces = _parse_immich_ml_faces(payload)
    target = find_target_face(faces, target_box or (0, 0, img_pil.width, img_pil.height))
    return target.embedding if target is not None else None


# Detectors draw boxes differently: a box half as wide and high around the same face
# still has an IoU of 0.25, while an equal-sized neighbour must cover a third of the
# target box to reach 0.2. IoU also rejects a small background face inside the box.
_MIN_TARGET_IOU = 0.2


def find_target_face(faces, target_box: tuple[float, float, float, float]):
    """Return the detected face that best overlaps ``target_box``, or None if none really does."""

    def iou(face) -> float:
        ax1, ay1, ax2, ay2 = face.bbox[:4]
        bx1, by1, bx2, by2 = target_box
        overlap = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
        union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - overlap
        return overlap / union if union > 0 else 0.0

    best = max(faces, key=iou, default=None)
    return best if best is not None and iou(best) >= _MIN_TARGET_IOU else None


def get_face_embedding(
    img_pil: Image.Image,
    target_box: tuple[float, float, float, float] | None = None,
) -> np.ndarray | None:
    """Get the embedding of the face at ``target_box`` (default: the whole image).

    Returns None when no detected face overlaps the box, never another face's embedding.
    """
    if get_embedding_backend() == "immich-ml":
        return _get_immich_ml_face_embedding(img_pil, target_box)

    # After a failed load only an explicit load retries, not every photo.
    app = None if _load_failed_at is not None and not _insightface_loaded else get_insightface_app()
    if not app:
        return None

    try:
        # InsightFace expects BGR cv2 image; normalise mode first so RGBA/grayscale don't
        # raise a channel-count error inside cvtColor.
        img_bgr = cv2.cvtColor(np.asarray(img_pil.convert("RGB")), cv2.COLOR_RGB2BGR)

        # Suppress scikit-image FutureWarning from InsightFace's face_align.py
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*estimate.*is deprecated", category=FutureWarning)
            try:
                faces = app.get(img_bgr)
            except Exception as e:
                # The model can load and then find the GPU's memory taken by other programs.
                if not type(e).__module__.startswith("onnxruntime") or _runs_on_cpu(app):
                    raise
                logger.warning("Face recognition failed on the GPU, switching to the CPU: %s", e)
                app = _load_on_cpu()
                if app is None:
                    return None
                faces = app.get(img_bgr)

        target = find_target_face(faces, target_box or (0, 0, img_pil.width, img_pil.height))
        return target.embedding if target is not None else None
    except Exception as e:
        logger.error("Error getting face embedding: %s", e)
        return None


# =============================================================================
# Embedding Interface with Caching
# =============================================================================


def get_embedding(
    img_pil: Image.Image,
    asset_id: str | None = None,
    *,
    cache_identity: str | None = None,
    target_box: tuple[float, float, float, float] | None = None,
) -> np.ndarray | None:
    """Get embedding for the face at ``target_box`` in an image (default: the whole image).

    The disk cache is used only when caching is enabled **and** a safe
    ``cache_identity`` (from ``cache.embedding_identity``) is supplied; it then
    reads/writes only that identity's versioned entry. Without an identity the
    embedding is computed uncached and no cache object is constructed, so old
    asset-only entries are never read, written or deleted. ``asset_id`` is kept
    for call compatibility/diagnostics and is never a cache key.
    """
    from .config import Config

    use_cache = bool(Config.ENABLE_CACHE) and isinstance(cache_identity, str) and bool(cache_identity)
    cache = get_cache(Config.DATA_DIR) if use_cache else None

    if cache is not None:
        cached = cache.get_identity(cache_identity)
        if cached is not None:
            return cached

    emb = get_face_embedding(img_pil, target_box)

    if emb is not None and cache is not None:
        cache.put_identity(cache_identity, emb)

    return emb


def _is_module_available(module_name: str) -> bool:
    """Check if a Python module is importable without importing it fully."""
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def is_embedding_available(*, load: bool = False) -> bool:
    """Check if face embeddings are available via the configured backend.

    By default this performs a lightweight check only (no model load or network call).
    Pass ``load=True`` to actually load InsightFace or probe Immich ML.
    """
    if get_embedding_backend() == "immich-ml":
        if not _get_immich_ml_url():
            return False
        if load:
            return _ping_immich_ml()
        return True
    if load:
        return get_insightface_app() is not None
    return _is_module_available("insightface") and _is_module_available("onnxruntime")


def is_embedding_loaded() -> bool:
    """True only when the active backend is already resident/ready; never loads or probes."""
    if get_embedding_backend() == "immich-ml":
        return _immich_ml_ready
    return _insightface_loaded and _insightface_app is not None


def load_embedding_model() -> bool:
    """Explicitly initialize the active embedding backend. Returns True on success."""
    if get_embedding_backend() == "immich-ml":
        return _ping_immich_ml()
    return get_insightface_app() is not None


def unload_embedding_model() -> bool:
    """Release resident local models and remote HTTP sessions to free RAM/VRAM while idle."""
    global _insightface_app, _insightface_loaded, _load_failed_at, _immich_ml_ready, _immich_ml_session
    released = False

    if _insightface_app is not None or _insightface_loaded:
        released = _insightface_app is not None
        _insightface_app = None
        _insightface_loaded = False

    if _immich_ml_ready:
        _immich_ml_ready = False

    with _immich_ml_session_lock:
        if _immich_ml_session is not None:
            try:
                _immich_ml_session.close()
            except Exception:
                pass
            _immich_ml_session = None

    _load_failed_at = None

    if released:
        gc.collect()
        logger.info("Unloaded InsightFace model to free memory while idle")
    return released
