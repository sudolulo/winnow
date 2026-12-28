"""Embedding boundary and model loading, without real models."""

import io
import json
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import requests
from PIL import Image

from winnow import embeddings
from winnow.http import RunCancelled, stop_scope


def test_embedding_detector_receives_bgr(monkeypatch):
    seen = []
    embedding = np.array([0.25, 0.75])

    class Detector:
        def get(self, image):
            seen.append(image.copy())
            return [types.SimpleNamespace(bbox=[0, 0, 2, 1], embedding=embedding)]

    monkeypatch.setattr(embeddings, "get_insightface_app", lambda: Detector())
    image = Image.new("RGB", (2, 1))
    image.putdata([(240, 10, 20), (30, 40, 220)])
    np.testing.assert_array_equal(embeddings.get_face_embedding(image), embedding)
    assert seen[0].tolist() == [[[20, 10, 240], [220, 40, 30]]]


@pytest.mark.parametrize("boxes,expected", [
    ([(20, 20, 80, 80), (85, 20, 145, 80)], 0),
    ([(35, 35, 65, 65)], 0),  # a much tighter box around the same face
    ([(68, 20, 128, 80)], None),  # only the neighbour, slightly inside the target box
    ([(45, 45, 55, 55)], None),  # only a small background face inside the target box
])
def test_embedding_uses_only_a_face_overlapping_the_target_box(monkeypatch, boxes, expected):
    faces = [types.SimpleNamespace(bbox=box, embedding=i) for i, box in enumerate(boxes)]
    monkeypatch.setattr(
        embeddings, "get_insightface_app", lambda: types.SimpleNamespace(get=lambda _image: faces),
    )
    image = Image.new("RGB", (150, 100))
    assert embeddings.get_face_embedding(image, (20, 20, 80, 80)) == expected


@pytest.fixture
def loader(monkeypatch):
    """Fake InsightFace whose model loads are recorded and fail while ``error`` is set."""
    state = types.SimpleNamespace(error=None, prepare_error=None, loads=[], now=1000.0, providers=[], active=None)

    class FaceAnalysis:
        def __init__(self, **kwargs):
            if state.error:
                state.loads.append(None)
                raise state.error
            state.requested = kwargs["providers"]
            state.allowed_modules = kwargs.get("allowed_modules")
            session = types.SimpleNamespace(get_providers=lambda used=state.requested: state.active or used)
            self.models = {"recognition": types.SimpleNamespace(session=session)}

        def prepare(self, ctx_id, det_size):
            state.loads.append(ctx_id)
            if state.prepare_error:
                raise state.prepare_error

        def get(self, _image):
            return []

    ort = types.ModuleType("onnxruntime")
    ort.get_available_providers = lambda: [*state.providers, "CPUExecutionProvider"]
    app = types.ModuleType("insightface.app")
    app.FaceAnalysis = FaceAnalysis
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setitem(sys.modules, "insightface", types.ModuleType("insightface"))
    monkeypatch.setitem(sys.modules, "insightface.app", app)
    monkeypatch.setattr(embeddings, "_insightface_app", None)
    monkeypatch.setattr(embeddings, "_insightface_loaded", False)
    monkeypatch.setattr(embeddings, "_load_failed_at", None, raising=False)
    monkeypatch.setattr(embeddings.time, "monotonic", lambda: state.now)
    monkeypatch.delenv("FORCE_CPU", raising=False)
    monkeypatch.delenv("EMBEDDING_BACKEND", raising=False)
    monkeypatch.delenv("IMMICH_ML_URL", raising=False)
    monkeypatch.setattr(embeddings, "_immich_ml_ready", False)
    return state


@pytest.mark.parametrize("failure", ["error", "prepare_error"])
def test_failed_load_is_retried_by_a_later_run_but_not_per_photo(loader, failure):
    setattr(loader, failure, OSError("download failed"))
    assert not embeddings.load_embedding_model()
    assert not embeddings.is_embedding_loaded()
    setattr(loader, failure, None)

    loader.now += embeddings._LOAD_RETRY_SECONDS - 1
    assert not embeddings.load_embedding_model()  # next person moments later
    loader.now += 1
    image = Image.new("RGB", (8, 8))
    assert embeddings.get_face_embedding(image) is None
    assert len(loader.loads) == 1

    assert embeddings.load_embedding_model()
    assert embeddings.is_embedding_loaded()
    assert embeddings.load_embedding_model()
    assert len(loader.loads) == 2


def test_missing_package_is_not_retried(loader, monkeypatch):
    installed = sys.modules["insightface.app"]
    monkeypatch.setitem(sys.modules, "insightface.app", None)
    assert not embeddings.load_embedding_model()
    monkeypatch.setitem(sys.modules, "insightface.app", installed)
    loader.now += 1e6
    assert not embeddings.load_embedding_model()
    assert loader.loads == []


def test_rocm_provider_selects_the_gpu(loader, caplog, monkeypatch):
    monkeypatch.setattr(embeddings, "_amd_gpu_available", lambda: True)
    loader.providers = ["MIGraphXExecutionProvider", "ROCMExecutionProvider"]
    with caplog.at_level("INFO"):
        assert embeddings.load_embedding_model()
    assert loader.loads == [0]
    assert loader.requested == ["ROCMExecutionProvider", "CPUExecutionProvider"]
    assert "ready on GPU" in caplog.text


@pytest.mark.parametrize("gpu,force_cpu", [(False, "false"), (True, "true")])
def test_rocm_is_not_requested_without_a_gpu_or_with_force_cpu(loader, monkeypatch, gpu, force_cpu):
    monkeypatch.setattr(embeddings, "_amd_gpu_available", lambda: gpu)
    monkeypatch.setenv("FORCE_CPU", force_cpu)
    loader.providers = ["ROCMExecutionProvider"]
    assert embeddings.load_embedding_model()
    assert loader.loads == [-1]
    assert loader.requested == ["CPUExecutionProvider"]


def test_gpu_failure_during_inference_switches_to_the_cpu(loader, monkeypatch):
    loader.providers = ["CUDAExecutionProvider"]
    assert embeddings.load_embedding_model()
    out_of_memory = type("Fail", (Exception,), {"__module__": "onnxruntime.capi.onnxruntime_pybind11_state"})

    def get(self, _image):
        if self.models["recognition"].session.get_providers() != ["CPUExecutionProvider"]:
            raise out_of_memory("Failed to allocate memory")
        return [types.SimpleNamespace(bbox=[0, 0, 8, 8], embedding="found")]

    monkeypatch.setattr(sys.modules["insightface.app"].FaceAnalysis, "get", get)
    image = Image.new("RGB", (8, 8))
    assert embeddings.get_face_embedding(image) == "found"
    assert embeddings.get_face_embedding(image) == "found"
    assert loader.loads == [0, -1]  # switched once, not per photo


def test_silent_fallback_to_the_cpu_is_reported(loader, caplog):
    loader.providers = ["CUDAExecutionProvider"]
    loader.active = ["CPUExecutionProvider"]
    with caplog.at_level("INFO"):
        assert embeddings.load_embedding_model()
    assert "The GPU could not be used" in caplog.text
    assert "ready on CPU" in caplog.text


def test_local_loader_restricts_insightface_to_detection_and_recognition(loader):
    assert embeddings.load_embedding_model()
    assert loader.allowed_modules == ["detection", "recognition"]


def test_unload_embedding_model_clears_resident_app(loader):
    assert embeddings.load_embedding_model()
    assert embeddings.is_embedding_loaded()
    assert embeddings.unload_embedding_model() is True
    assert not embeddings.is_embedding_loaded()
    assert embeddings.unload_embedding_model() is False


def test_embedding_backend_resolution(monkeypatch):
    from winnow.config import ConfigError

    monkeypatch.delenv("EMBEDDING_BACKEND", raising=False)
    monkeypatch.delenv("IMMICH_ML_URL", raising=False)
    assert embeddings.get_embedding_backend() == "local"
    assert embeddings.using_local_embeddings() is True

    monkeypatch.setenv("IMMICH_ML_URL", "http://immich-ml:3003/")
    assert embeddings.get_embedding_backend() == "immich-ml"
    assert embeddings.using_local_embeddings() is False

    monkeypatch.setenv("EMBEDDING_BACKEND", "local")
    assert embeddings.get_embedding_backend() == "local"

    monkeypatch.setenv("EMBEDDING_BACKEND", "immich-ml")
    monkeypatch.delenv("IMMICH_ML_URL", raising=False)
    assert embeddings.get_embedding_backend() == "immich-ml"
    assert embeddings.is_embedding_available() is False

    monkeypatch.setenv("EMBEDDING_BACKEND", "bogus")
    with pytest.raises(ConfigError):
        embeddings.get_embedding_backend()


@pytest.mark.parametrize("as_json_string", [False, True])
def test_immich_ml_predict_parses_embeddings_and_matches_target_box(monkeypatch, as_json_string):
    monkeypatch.setenv("EMBEDDING_BACKEND", "immich-ml")
    monkeypatch.setenv("IMMICH_ML_URL", "http://immich-ml.test:3003")
    monkeypatch.setenv("IMMICH_ML_MODEL", "buffalo_l")
    monkeypatch.setattr(embeddings, "_immich_ml_ready", False)
    monkeypatch.setattr(embeddings, "_load_failed_at", None)
    monkeypatch.setattr(embeddings, "get_insightface_app", lambda: pytest.fail("must not load local InsightFace"))

    calls = []

    class FakeResponse:
        def __init__(self, status_code=200, payload=None):
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self):
            return self._payload

        def close(self):
            pass

    vec_target = [0.25, 0.75, -0.5]
    vec_other = [0.9, 0.1, 0.0]

    def fake_request(method, url, *, origin, **kwargs):
        calls.append((method, url, origin, kwargs))
        if url.endswith("/ping"):
            return FakeResponse(200, {"res": "pong"})
        assert url.endswith("/predict")
        entries = json.loads(kwargs["data"]["entries"])
        assert entries["facial-recognition"]["detection"]["modelName"] == "buffalo_l"
        assert entries["facial-recognition"]["recognition"]["modelName"] == "buffalo_l"
        return FakeResponse(
            200,
            {
                "facial-recognition": [
                    {
                        "boundingBox": {"x1": 85, "y1": 20, "x2": 145, "y2": 80},
                        "embedding": json.dumps(vec_other) if as_json_string else vec_other,
                        "score": 0.91,
                    },
                    {
                        "boundingBox": {"x1": 20, "y1": 20, "x2": 80, "y2": 80},
                        "embedding": json.dumps(vec_target) if as_json_string else vec_target,
                        "score": 0.95,
                    },
                ]
            },
        )

    monkeypatch.setattr(embeddings, "request_same_origin", fake_request)
    assert embeddings.is_embedding_available() is True
    assert embeddings.is_embedding_loaded() is False
    assert embeddings.load_embedding_model() is True
    assert embeddings.is_embedding_loaded() is True

    image = Image.new("RGB", (150, 100))
    got = embeddings.get_face_embedding(image, (20, 20, 80, 80))
    assert got is not None
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, np.array(vec_target, dtype=np.float32))
    assert calls[0][1] == "http://immich-ml.test:3003/ping"
    assert calls[1][1] == "http://immich-ml.test:3003/predict"
    embeddings.unload_embedding_model()
    assert embeddings.is_embedding_loaded() is False


def test_immich_ml_missing_url_fails_closed_without_local_load(monkeypatch):
    monkeypatch.setenv("EMBEDDING_BACKEND", "immich-ml")
    monkeypatch.delenv("IMMICH_ML_URL", raising=False)
    monkeypatch.setattr(embeddings, "_immich_ml_ready", False)
    monkeypatch.setattr(embeddings, "_load_failed_at", None)
    monkeypatch.setattr(embeddings, "get_insightface_app", lambda: pytest.fail("must not load local InsightFace"))

    assert embeddings.is_embedding_available() is False
    assert embeddings.load_embedding_model() is False
    assert embeddings.get_face_embedding(Image.new("RGB", (32, 32))) is None


# ---- Immich ML failure handling, through the real HTTP policy layer -------------

ML_URL = "http://immich-ml.test:3003"
BOX = {"x1": 0, "y1": 0, "x2": 32, "y2": 32}


def _reply(body=b"", status=200):
    response = requests.Response()
    response.status_code = status
    response.raw = io.BytesIO()
    response._content = body if isinstance(body, bytes) else json.dumps(body).encode()
    return response


def _faces(*faces):
    return _reply({"facial-recognition": [{"boundingBox": box, "embedding": emb} for box, emb in faces]})


@pytest.fixture
def ml(monkeypatch):
    """Immich ML answering from ``ping``/``predict``; an exception there is raised by the session."""
    state = types.SimpleNamespace(ping=_reply(b"pong"), predict=_faces((BOX, [1.0, 0.0])), calls=[], closed=0, now=0.0)

    class Session:
        def _answer(self, url, timeout):
            name = url.rsplit("/", 1)[1]
            state.calls.append((name, timeout))
            answer = getattr(state, name)
            if isinstance(answer, Exception):
                raise answer
            return answer

        def get(self, url, *, timeout, **_kwargs):
            return self._answer(url, timeout)

        def post(self, url, *, timeout, **_kwargs):
            return self._answer(url, timeout)

        def close(self):
            state.closed += 1

    monkeypatch.setenv("IMMICH_ML_URL", ML_URL)
    monkeypatch.setattr(embeddings.requests, "Session", Session)
    monkeypatch.setattr(embeddings, "_immich_ml_session", None)
    monkeypatch.setattr(embeddings, "_immich_ml_ready", False)
    monkeypatch.setattr(embeddings, "_load_failed_at", None)
    monkeypatch.setattr(embeddings.time, "monotonic", lambda: state.now)
    monkeypatch.setattr(embeddings, "get_insightface_app", lambda: pytest.fail("must not load local InsightFace"))
    return state


def _embed():
    return embeddings.get_face_embedding(Image.new("RGB", (32, 32)))


@pytest.mark.parametrize("failure", [
    requests.ReadTimeout("slow"),
    requests.ConnectionError("down"),
    _reply(b"overloaded", 503),
    _reply(b"<html>not json</html>"),
    _reply(["unexpected"]),
    _reply({"facial-recognition": None}),
    _faces(),
], ids=["timeout", "connection", "http-503", "not-json", "wrong-root", "null-faces", "no-faces"])
def test_immich_ml_bad_answer_loses_one_photo_not_the_backend(ml, failure):
    assert embeddings.load_embedding_model()
    good, ml.predict = ml.predict, failure
    assert _embed() is None
    ml.predict = good
    np.testing.assert_array_equal(_embed(), [1.0, 0.0])
    assert [name for name, _ in ml.calls] == ["ping", "predict", "predict"]


@pytest.mark.parametrize("box, embedding", [
    (BOX, [10**400]),  # json accepts integers too large for a float
    (BOX, "[1.0"),
    (BOX, [[1.0, 0.0]]),
    (BOX, []),
    (BOX, [float("nan"), 1.0]),
    ({**BOX, "x2": 10**400}, [0.0, 1.0]),
    ({**BOX, "x2": float("nan")}, [0.0, 1.0]),
    ({"x1": 0}, [0.0, 1.0]),
    (None, [0.0, 1.0]),
])
def test_immich_ml_malformed_face_does_not_hide_a_valid_one(ml, box, embedding):
    ml.predict = _faces((box, embedding), (BOX, [1.0, 0.0]))
    np.testing.assert_array_equal(_embed(), [1.0, 0.0])


def test_immich_ml_timeout_setting_applies_to_photos_but_is_capped_for_the_probe(ml, monkeypatch):
    monkeypatch.setenv("IMMICH_ML_TIMEOUT", "45")
    assert embeddings.load_embedding_model()
    _embed()
    assert ml.calls == [("ping", 10), ("predict", 45)]


def test_unreachable_immich_ml_is_probed_again_only_after_the_wait(ml):
    good, ml.ping = ml.ping, requests.ConnectTimeout("offline")
    assert not embeddings.load_embedding_model()
    ml.ping = good
    ml.now = embeddings._LOAD_RETRY_SECONDS - 1
    assert not embeddings.load_embedding_model()  # next person moments later
    assert _embed() is None
    assert len(ml.calls) == 1

    ml.now += 1
    assert embeddings.load_embedding_model()
    assert _embed() is not None


def test_unload_closes_the_immich_ml_session_and_lets_the_next_run_probe_at_once(ml):
    good, ml.ping = ml.ping, requests.ConnectTimeout("offline")
    assert not embeddings.load_embedding_model()
    embeddings.unload_embedding_model()
    embeddings.unload_embedding_model()
    assert ml.closed == 1

    ml.ping = good
    assert embeddings.load_embedding_model()
    assert _embed() is not None


def test_immich_ml_stop_request_is_not_recorded_as_a_failure(ml):
    stop = threading.Event()
    stop.set()
    with stop_scope(stop):
        with pytest.raises(RunCancelled):
            embeddings.load_embedding_model()
        with pytest.raises(RunCancelled):
            _embed()
    assert ml.calls == []
    assert embeddings.load_embedding_model()


def test_immich_ml_url_credentials_are_never_logged(ml, monkeypatch, caplog, capsys):
    from winnow import runner

    monkeypatch.setenv("IMMICH_ML_URL", "http://bob:s3cret@immich-ml.test:3003")
    with caplog.at_level("DEBUG"):
        assert not embeddings.load_embedding_model()  # the HTTP policy refuses credentials in URLs
    runner._check_models()
    output = caplog.text + capsys.readouterr().out
    assert output.count("immich-ml.test:3003") == 2
    assert "s3cret" not in output


def test_concurrent_callers_share_one_immich_ml_session(ml, monkeypatch):
    both_constructing = threading.Barrier(2)
    created = []

    def construct():
        created.append(object())
        try:
            both_constructing.wait(timeout=0.2)  # passes only if two constructors overlap
        except threading.BrokenBarrierError:
            pass
        return created[-1]

    monkeypatch.setattr(embeddings.requests, "Session", construct)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = (f.result(timeout=30) for f in [pool.submit(embeddings._get_immich_ml_session)
                                                       for _ in range(2)])
    assert first is second
    assert len(created) == 1
