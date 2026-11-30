"""Consumer contracts for bounded image acquisition; no live HTTP or models."""

from io import BytesIO
from pathlib import Path

import pytest
import requests
from PIL import Image

from winnow import diversity, executor, immich_api, media, reconcile


@pytest.fixture(autouse=True)
def immich_url(monkeypatch):
    monkeypatch.setattr(executor.Config, "IMMICH_URL", "http://immich.test")


class StreamResponse:
    def __init__(self, body, status=200):
        self.body = body
        self.status_code = status
        self.headers = {}
        self.closed = False

    @property
    def content(self):
        raise AssertionError("consumers must not buffer response.content")

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError("synthetic")

    def iter_content(self, chunk_size):
        yield self.body

    def close(self):
        self.closed = True


def png_bytes():
    output = BytesIO()
    with Image.new("RGB", (8, 8), "red") as image:
        image.save(output, format="PNG")
    return output.getvalue()


def install_stream(monkeypatch, responses):
    calls = []

    def request(method, url, **kwargs):
        calls.append((method, url, kwargs))
        assert kwargs.get("stream") is True
        return responses[len(calls) - 1]

    monkeypatch.setattr(media, "request_same_origin", request)
    return calls


def test_full_image_original_success_does_not_fetch_preview(monkeypatch):
    response = StreamResponse(png_bytes())
    calls = install_stream(monkeypatch, [response])
    image = immich_api.fetch_full_image("asset")
    assert image is not None
    try:
        assert image.size == (8, 8)
        assert len(calls) == 1
        assert calls[0][1].endswith("/asset/original")
        assert response.closed
    finally:
        image.close()


def test_full_image_both_representations_fail_without_further_fallback(monkeypatch):
    responses = [StreamResponse(b"bad original"), StreamResponse(b"bad preview")]
    calls = install_stream(monkeypatch, responses)
    assert immich_api.fetch_full_image("asset") is None
    assert len(calls) == 2
    assert calls[0][1].endswith("/asset/original")
    assert "/asset/thumbnail?size=preview" in calls[1][1]
    assert all(response.closed for response in responses)


@pytest.mark.parametrize("original", [b"not an image", b"x" * 256])
def test_full_image_original_failure_uses_one_bounded_preview(monkeypatch, original):
    preview = png_bytes()
    monkeypatch.setattr(media.Config, "MAX_MEDIA_BYTES", len(preview) + 1)
    responses = [StreamResponse(original), StreamResponse(preview)]
    calls = install_stream(monkeypatch, responses)
    image = immich_api.fetch_full_image("asset")
    assert image is not None
    try:
        assert image.size == (8, 8)
        assert len(calls) == 2
        assert calls[0][1].endswith("/asset/original")
        assert "/asset/thumbnail?size=preview" in calls[1][1]
        assert all(response.closed for response in responses)
    finally:
        image.close()


def test_thumbnail_uses_streaming_bounded_loader(monkeypatch):
    response = StreamResponse(png_bytes())
    calls = install_stream(monkeypatch, [response])
    image = diversity._fetch_thumbnail("asset")
    assert image is not None
    try:
        assert image.size == (8, 8)
        assert len(calls) == 1
        assert "/asset/thumbnail?size=preview" in calls[0][1]
        assert response.closed
    finally:
        image.close()


@pytest.mark.parametrize("mode,limit", [("smart", 10), ("smart", 2), ("time", 2)])
def test_selection_excludes_video_but_preserves_image_and_unknown(monkeypatch, mode, limit):
    assets = [
        {"id": "image", "type": "IMAGE", "fileCreatedAt": "1"},
        {"id": "video", "type": "VIDEO", "fileCreatedAt": "2"},
        {"id": "unknown", "fileCreatedAt": "3"},
    ]
    fetched = []
    monkeypatch.setattr(diversity, "is_embedding_available", lambda: True)
    monkeypatch.setattr(diversity, "assess_quality", lambda *a, **k: type("Quality", (), {
        "passed": True, "blur_score": 1.0,
    })())
    monkeypatch.setattr(diversity, "get_embedding", lambda *a, **k: None)
    targeted = []

    def face(asset_id, person_id=None):
        targeted.append(asset_id)
        return immich_api.FaceData((8, 8, 56, 56), None, 64, 64, face_id=f"face-{asset_id}")

    monkeypatch.setattr(reconcile, "fetch_face_data", face)

    def fetch(asset_id):
        fetched.append(asset_id)
        return Image.new("RGB", (64, 64))

    selected = diversity.select_diverse_assets(
        assets, limit, "Alice", selection_mode=mode, person_id="p1", fetch_fn=fetch,
    )
    assert {asset["id"] for asset in selected} == {"image", "unknown"}
    assert "video" not in fetched
    assert "video" not in targeted


@pytest.mark.parametrize("reason,expected_rejection", [
    ("unidentifiable", True), ("byte_limit", False), ("pixel_limit", False),
    ("dimension_limit", False), ("bomb", False), ("network", False),
    ("http", False), ("multiframe", False), ("decode", False),
])
def test_preview_failure_only_unidentifiable_is_permanent(tmp_path, monkeypatch, reason, expected_rejection):
    monkeypatch.setattr(executor.Config, "OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.setattr(executor.Config, "ENABLE_FACE_ALIGNMENT", False)
    monkeypatch.setattr(executor.Config, "USE_FULL_RESOLUTION", False)
    monkeypatch.setattr(executor, "enrich_asset_with_face_data", lambda asset, person: asset)
    rejected = []
    monkeypatch.setattr(executor, "mark_rejected", lambda asset_id, **kw: rejected.append(asset_id))

    dispatched = []

    def fetch(url, **kwargs):
        dispatched.append(url)
        if "/a/" in url:
            raise media.MediaError(reason)
        return Image.new("RGB", (8, 8))

    def save(image, asset, person, directory, count, **kwargs):
        assert asset["id"] == "good"
        (Path(directory) / f"{count}.jpg").write_bytes(b"crop")
        return (8, 8)

    monkeypatch.setattr(executor, "download_image", fetch)
    monkeypatch.setattr(executor, "process_face_mode", save)
    monkeypatch.setattr(executor, "blur_score_from_image", lambda image: 1.0)
    job = {"person": {"name": "Alice", "id": "person"}, "assets": [{"id": "a"}, {"id": "good"}], "limit": 2}
    executor.execute_jobs([job])
    assert len(dispatched) == 2
    assert "/a/thumbnail" in dispatched[0] and "/good/thumbnail" in dispatched[1]
    assert job["asset_map"] == {"0.jpg": "good"}
    assert (tmp_path / "output" / "Alice" / "0.jpg").read_bytes() == b"crop"
    assert rejected == (["a"] if expected_rejection else [])


def test_full_resolution_failed_original_and_preview_are_nonpermanent(tmp_path, monkeypatch):
    monkeypatch.setattr(executor.Config, "OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.setattr(executor.Config, "ENABLE_FACE_ALIGNMENT", False)
    monkeypatch.setattr(executor.Config, "USE_FULL_RESOLUTION", True)
    monkeypatch.setattr(executor, "enrich_asset_with_face_data", lambda asset, person: asset)
    responses = [StreamResponse(b"bad"), StreamResponse(b"bad")]
    calls = install_stream(monkeypatch, responses)
    rejected = []
    monkeypatch.setattr(executor, "mark_rejected", lambda asset_id, **kw: rejected.append(asset_id))
    job = {"person": {"name": "Alice", "id": "person"}, "assets": [{"id": "a"}], "limit": 1}
    executor.execute_jobs([job])
    assert len(calls) == 2
    assert all(response.closed for response in responses)
    assert job["asset_map"] == {}
    assert rejected == []


@pytest.mark.parametrize("failure", ["invalid", "http", "network", "multiframe", "decode", "resource"])
def test_streamed_preview_failure_policy_and_following_success(tmp_path, monkeypatch, failure):
    monkeypatch.setattr(executor.Config, "OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.setattr(executor.Config, "ENABLE_FACE_ALIGNMENT", False)
    monkeypatch.setattr(executor.Config, "USE_FULL_RESOLUTION", False)
    monkeypatch.setattr(executor, "enrich_asset_with_face_data", lambda asset, person: asset)
    body = png_bytes()
    if failure == "multiframe":
        output = BytesIO()
        with Image.new("RGB", (8, 8), "red") as first, Image.new("RGB", (8, 8), "blue") as second:
            first.save(output, format="GIF", save_all=True, append_images=[second])
        body = output.getvalue()
    if failure == "invalid":
        body = b"not an image"
    bad = StreamResponse(body, status=500 if failure == "http" else 200)
    if failure == "network":
        def interrupted(chunk_size):
            raise requests.ConnectionError("synthetic")
            yield b""  # pragma: no cover
        bad.iter_content = interrupted
    good = StreamResponse(png_bytes())
    calls = install_stream(monkeypatch, [bad, good])
    if failure in ("decode", "resource"):
        original = media._decode_image
        seen = []

        def decode(spool):
            seen.append(True)
            if len(seen) == 1:
                raise media.MediaError(failure)
            return original(spool)

        monkeypatch.setattr(media, "_decode_image", decode)
    rejected = []
    monkeypatch.setattr(executor, "mark_rejected", lambda asset_id, **kw: rejected.append(asset_id))

    def save(image, asset, person, directory, count, **kwargs):
        assert asset["id"] == "good"
        (Path(directory) / f"{count}.jpg").write_bytes(b"crop")
        return (8, 8)

    monkeypatch.setattr(executor, "process_face_mode", save)
    monkeypatch.setattr(executor, "blur_score_from_image", lambda image: 1.0)
    job = {"person": {"name": "Alice", "id": "person"}, "assets": [{"id": "bad"}, {"id": "good"}], "limit": 2}
    executor.execute_jobs([job])
    assert len(calls) == 2
    assert all(response.closed for response in (bad, good))
    assert job["asset_map"] == {"0.jpg": "good"}
    assert (tmp_path / "output" / "Alice" / "0.jpg").read_bytes() == b"crop"
    assert rejected == (["bad"] if failure == "invalid" else [])


@pytest.mark.parametrize("full", [True, False])
def test_executor_skips_known_video_before_media_dispatch(tmp_path, monkeypatch, full):
    monkeypatch.setattr(executor.Config, "OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.setattr(executor.Config, "ENABLE_FACE_ALIGNMENT", False)
    monkeypatch.setattr(executor.Config, "USE_FULL_RESOLUTION", full)
    monkeypatch.setattr(executor, "enrich_asset_with_face_data", lambda asset, person: asset)
    calls = []
    monkeypatch.setattr(executor, "fetch_full_image", lambda asset_id: calls.append(asset_id))
    responses = [StreamResponse(png_bytes()), StreamResponse(png_bytes())]
    stream_calls = install_stream(monkeypatch, responses)
    monkeypatch.setattr(executor, "process_face_mode", lambda *a, **k: None)
    monkeypatch.setattr(executor, "mark_rejected", lambda *a, **k: pytest.fail("video marked rejected"))
    assets = [{"id": "video", "type": "VIDEO"}, {"id": "image", "type": "IMAGE"}, {"id": "unknown"}]
    executor.execute_jobs([{"person": {"name": "Alice", "id": "person"}, "assets": assets, "limit": 3}])
    if full:
        assert calls == ["image", "unknown"]
    else:
        assert len(stream_calls) == 2
        assert all("/video/" not in url for _, url, _ in stream_calls)
        assert all(response.closed for response in responses)
