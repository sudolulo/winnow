"""Frigate v0.18.4 contract: https://github.com/blakeblackshear/frigate/blob/v0.18.4/frigate/api/classification.py"""

import pytest
import requests

from winnow import frigate_api


class Response:
    status_code = 200
    ok = True

    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body

    def raise_for_status(self):
        pass


@pytest.mark.parametrize("body", [{"Alice": 3}, {"Alice": ["good.webp", 2]}, {"Alice": None}])
def test_malformed_listing_is_unavailable(monkeypatch, body):
    monkeypatch.setenv("FRIGATE_URL", "http://frigate.test")
    monkeypatch.setattr(frigate_api, "request_same_origin", lambda *a, **k: Response(body))
    assert frigate_api.get_all_frigate_person_files() is None
    assert frigate_api.get_frigate_person_files("Alice") is None


@pytest.mark.parametrize(
    "body",
    [
        {"success": True, "score": float("nan")},
        {"success": True, "score": True},
        {"success": True, "score": -0.01},
        {"success": True, "score": 1.01},
        {"success": True, "score": 0.5, "face_name": []},
    ],
)
def test_recognize_rejects_invalid_score_or_name(monkeypatch, tmp_path, body):
    monkeypatch.setenv("FRIGATE_URL", "http://frigate.test")
    monkeypatch.setattr(frigate_api, "request_same_origin", lambda *a, **k: Response(body))
    crop = tmp_path / "crop.jpg"
    crop.write_bytes(b"x")
    assert frigate_api.recognize_face(str(crop)) is None


@pytest.mark.parametrize("score", [0, 1])
def test_recognize_accepts_boundary_scores(monkeypatch, tmp_path, score):
    monkeypatch.setenv("FRIGATE_URL", "http://frigate.test")
    monkeypatch.setattr(
        frigate_api, "request_same_origin",
        lambda *a, **k: Response({"success": True, "face_name": "Alice", "score": score}),
    )
    crop = tmp_path / "crop.jpg"
    crop.write_bytes(b"x")
    assert frigate_api.recognize_face(str(crop)) == ("Alice", float(score))


def test_listing_http_error_log_does_not_expose_response_secrets(monkeypatch, caplog):
    monkeypatch.setenv("FRIGATE_URL", "http://frigate.test")
    response = requests.Response()
    response.status_code = 500
    response.url = "http://frigate.test/api/faces?token=querysentinel"
    response._content = b"bodysentinel"
    response.headers["X-Secret"] = "headersentinel"
    monkeypatch.setattr(frigate_api, "request_same_origin", lambda *a, **k: response)
    assert frigate_api.get_all_frigate_person_files() is None
    assert "Could not query Frigate" in caplog.text
    assert all(secret not in caplog.text for secret in ("querysentinel", "bodysentinel", "headersentinel"))


def test_delete_posts_exact_ids(monkeypatch):
    monkeypatch.setenv("FRIGATE_URL", "http://frigate.test")
    calls = []
    def request(*args, **kwargs):
        calls.append((args, kwargs))
        return Response({"success": True})
    monkeypatch.setattr(frigate_api, "request_same_origin", request)
    assert frigate_api.delete_frigate_person_files("A B", ["a.webp", "b.webp"])
    assert len(calls) == 1
    assert calls[0][0] == ("POST", "http://frigate.test/api/faces/A%20B/delete")
    assert calls[0][1]["json"] == {"ids": ["a.webp", "b.webp"]}


def _frigate(monkeypatch, listing):
    monkeypatch.setenv("FRIGATE_URL", "http://frigate.test")
    monkeypatch.setattr(
        frigate_api, "request_same_origin",
        lambda method, url, **k: Response(listing if method == "GET" else {"success": True}),
    )


@pytest.mark.parametrize("name, folder", [("Ann ", "Ann"), ("A/B", "AB"), ("J.R.", "J.R")])
def test_files_are_found_under_the_folder_name_frigate_cleans(monkeypatch, name, folder):
    # Folders made by older Frigate versions keep the raw name, so both are read.
    _frigate(monkeypatch, {folder: ["new.webp"], name: ["old.webp"], "train": []})
    assert sorted(frigate_api.get_frigate_person_files(name)) == ["new.webp", "old.webp"]


@pytest.mark.parametrize("still_listed, deleted", [(["old.webp"], False), ([], True)])
def test_delete_is_confirmed_when_frigate_cleans_the_name(monkeypatch, still_listed, deleted):
    # Frigate answers 200 even when the file is in the raw-named folder it cannot reach.
    _frigate(monkeypatch, {"Ann ": still_listed})
    assert frigate_api.delete_frigate_person_files("Ann ", ["old.webp"]) is deleted


def test_recognize_distinguishes_a_model_that_is_still_building(monkeypatch, tmp_path):
    monkeypatch.setenv("FRIGATE_URL", "http://frigate.test")
    crop = tmp_path / "crop.jpg"
    crop.write_bytes(b"x")
    body = {"success": False, "message": "No face was recognized."}
    monkeypatch.setattr(frigate_api, "request_same_origin", lambda *a, **k: Response(body))
    with pytest.raises(frigate_api.FrigateModelNotReady):
        frigate_api.recognize_face(str(crop))
    body["message"] = "No face was detected."
    assert frigate_api.recognize_face(str(crop)) is None


@pytest.mark.parametrize("body, expected", [
    ({"face_recognition": {"enabled": True, "recognition_threshold": 0.8}}, (True, 0.8)),
    ({"face_recognition": {"enabled": False}}, (False, 0.9)),
    ({}, (None, 0.9)),
    ({"face_recognition": {"enabled": "yes", "recognition_threshold": 5}}, (None, 0.9)),
])
def test_face_settings_read_only_valid_values(monkeypatch, body, expected):
    monkeypatch.setenv("FRIGATE_URL", "http://frigate.test")
    monkeypatch.setattr(frigate_api, "request_same_origin", lambda *a, **k: Response(body))
    assert frigate_api.get_face_settings() == expected


def test_faces_assigned_in_frigate_during_a_run_are_not_claimed(monkeypatch):
    from winnow import reconcile

    recorded = []
    files = ["Ann_1766600000.5.webp", "Ann-1766600001.5.webp"]
    monkeypatch.setattr(reconcile, "get_frigate_person_files", lambda name: files)
    monkeypatch.setattr(reconcile, "record_frigate_files_batch", lambda name, m: recorded.append(m))
    reconcile.reconcile_frigate_mappings("Ann", set(), [("0.jpg", "a")])
    assert recorded == [{"Ann_1766600000.5.webp": "a"}]
