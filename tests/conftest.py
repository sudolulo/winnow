"""Tests never contact services; invocation supplies isolated import-time paths."""

import os
import sys
import types

import pytest
import requests

# winnow.config.load_environment() calls load_dotenv(), which would read a real
# developer .env into os.environ on first Config access. python-dotenv checks
# PYTHON_DOTENV_DISABLED at call time, so setting it here (before any test module
# imports winnow) makes every load_dotenv() a no-op for the whole session.
os.environ["PYTHON_DOTENV_DISABLED"] = "1"

# Environment variables winnow reads. A developer shell exporting any of these
# would otherwise change Config values or mode decisions mid-suite; each test
# that needs one sets it explicitly via monkeypatch.
_WINNOW_ENV_KEYS = (
    "IMMICH_URL", "API_KEY", "FRIGATE_URL", "DRY_RUN", "AUTO_MODE", "VERBOSE",
    "OUTPUT_DIR", "DATA_DIR", "CACHE_DIR", "INSIGHTFACE_HOME", "RESET_PERSON",
    "STRATEGY", "LIMIT", "TRACE_CROP_SIZE", "ONLY_PEOPLE", "SKIP_PEOPLE",
    "YEARS_FILTER", "MIN_FACE_WIDTH", "MIN_FACE_COUNT", "MERGE_DUPLICATE_PEOPLE",
    "BLUR_THRESHOLD", "MIN_CONFIDENCE", "MAX_AUTO_IMAGES", "QUALITY_REPLACEMENT",
    "FRIGATE_SCORE_CEILING", "ENABLE_FRIGATE_SCORES", "FACE_MARGIN",
    "USE_FULL_RESOLUTION", "ENABLE_FACE_ALIGNMENT", "ENABLE_CACHE",
    "MAX_MEDIA_BYTES", "MAX_IMAGE_PIXELS", "MAX_IMAGE_DIMENSION",
    "CRON_SCHEDULE", "FORCE_CPU", "OPENVINO_DEVICE", "RETRY_REJECTED", "WINNOW_STATUS_DIR",
    "EMBEDDING_BACKEND", "IMMICH_ML_URL", "IMMICH_ML_MODEL", "IMMICH_ML_TIMEOUT",
    "UNLOAD_MODELS_AFTER_RUN",
    "WINNOW_HTTP_PORT",
)


@pytest.fixture(autouse=True)
def isolated_winnow_env(monkeypatch):
    """Start every test from a clean winnow environment, regardless of the shell."""
    for key in _WINNOW_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def no_live_requests(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Unmocked HTTP request in offline test")

    monkeypatch.setattr(requests.sessions.Session, "request", forbidden)


@pytest.fixture(autouse=True)
def no_real_insightface(monkeypatch):
    """Block model initialization and downloads without importing InsightFace."""
    def forbidden(*args, **kwargs):
        raise AssertionError("Unmocked InsightFace constructor in offline test")

    package = types.ModuleType("insightface")
    package.__path__ = []
    app = types.ModuleType("insightface.app")
    app.FaceAnalysis = forbidden
    package.app = app
    monkeypatch.setitem(sys.modules, "insightface", package)
    monkeypatch.setitem(sys.modules, "insightface.app", app)
