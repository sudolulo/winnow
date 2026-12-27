"""Tests for Frigate API helpers (no network required)."""

import os

import pytest
import requests


class _FakeResponse:
    def __init__(self, json_body, status_code=200):
        self._json_body = json_body
        self.status_code = status_code
        self.ok = 200 <= status_code < 300

    def raise_for_status(self):
        if not self.ok:
            raise Exception(f"HTTP {self.status_code}")

    def json(self):
        return self._json_body


@pytest.mark.parametrize("override", [False, True])
def test_recognize_multipart_filename(tmp_path, monkeypatch, override):
    from winnow import frigate_api

    crop = tmp_path / "crop.jpg"
    crop.write_bytes(b"crop")
    sent = []

    def post(url, *, files, timeout, allow_redirects):
        filename, stream, content_type = files["file"]
        sent.append((filename, stream.read(), content_type))
        return _FakeResponse({"success": True, "face_name": "Alice", "score": 0.5})

    monkeypatch.setattr(frigate_api.requests, "post", post)
    with crop.open("rb") as held:
        path = f"/proc/self/fd/{held.fileno()}" if override else os.fspath(crop)
        kwargs = {"filename": "crop.jpg"} if override else {}
        assert frigate_api.recognize_face(path, **kwargs) == ("Alice", 0.5)
    assert sent == [("crop.jpg", b"crop", "image/jpeg")]


@pytest.fixture(autouse=True)
def frigate_url(monkeypatch):
    monkeypatch.setenv("FRIGATE_URL", "http://frigate.test")
    yield


def test_get_all_frigate_person_files_happy_path(monkeypatch):
    from winnow import frigate_api
    body = {"Alice": ["a-1.webp", "a-2.webp"], "train": ["pending.webp"]}
    monkeypatch.setattr(frigate_api.requests, "get", lambda *a, **k: _FakeResponse(body))
    result = frigate_api.get_all_frigate_person_files()
    assert result == {"Alice": ["a-1.webp", "a-2.webp"]}


def test_get_all_frigate_person_files_rejects_non_dict_body(monkeypatch):
    """A non-dict /api/faces response must not crash data.items() — it should degrade to None."""
    from winnow import frigate_api
    monkeypatch.setattr(frigate_api.requests, "get", lambda *a, **k: _FakeResponse(["not", "a", "dict"]))
    assert frigate_api.get_all_frigate_person_files() is None


def test_get_frigate_person_files_rejects_non_dict_body(monkeypatch):
    from winnow import frigate_api
    monkeypatch.setattr(frigate_api.requests, "get", lambda *a, **k: _FakeResponse(["not", "a", "dict"]))
    assert frigate_api.get_frigate_person_files("Alice") is None


def test_get_frigate_face_counts_rejects_non_dict_body(monkeypatch):
    from winnow import frigate_api
    monkeypatch.setattr(frigate_api.requests, "get", lambda *a, **k: _FakeResponse("oops"))
    assert frigate_api.get_frigate_face_counts() is None


def test_get_all_frigate_person_files_rejects_scalar_body(monkeypatch):
    from winnow import frigate_api
    monkeypatch.setattr(frigate_api.requests, "get", lambda *a, **k: _FakeResponse(42))
    assert frigate_api.get_all_frigate_person_files() is None


@pytest.mark.parametrize("answer, deleted", [
    (200, True),
    (404, True),  # already gone: the caller must drop its mapping and free the slot
    (500, False),
    (requests.ConnectionError(), False),
])
def test_delete_reports_whether_the_files_are_gone(monkeypatch, answer, deleted):
    from winnow import frigate_api

    def post(url, **kwargs):
        if isinstance(answer, Exception):
            raise answer
        return _FakeResponse({}, answer)

    monkeypatch.setattr(frigate_api.requests, "post", post)
    assert frigate_api.delete_frigate_person_files("Alice", ["a.webp"]) is deleted
