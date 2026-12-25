"""Embedding boundary and model loading, without real models."""

import sys
import types

import numpy as np
import pytest
from PIL import Image

from winnow import embeddings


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
