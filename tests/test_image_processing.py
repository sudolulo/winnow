"""Channel boundaries use InsightFace's BGR convention without loading models."""

import sys
import types

import numpy as np
import pytest
from PIL import Image

from winnow import image_processing as processing


def test_alignment_bgr_input_and_rgb_output(monkeypatch):
    seen = []
    module = types.ModuleType("insightface.utils.face_align")

    def norm_crop(image, landmarks):
        seen.append((image.copy(), landmarks.copy()))
        return np.tile(image, (112, 56, 1))

    module.norm_crop = norm_crop
    monkeypatch.setitem(sys.modules, "insightface", types.ModuleType("insightface"))
    monkeypatch.setitem(sys.modules, "insightface.utils", types.ModuleType("insightface.utils"))
    monkeypatch.setitem(sys.modules, "insightface.utils.face_align", module)
    image = Image.new("RGB", (2, 1))
    image.putdata([(240, 10, 20), (30, 40, 220)])
    landmarks = [[0, 0]] * 5
    result = processing.align_face(image, landmarks)
    assert seen[0][0].tolist() == [[[20, 10, 240], [220, 40, 30]]]
    assert seen[0][1].tolist() == landmarks
    assert result.size == (112, 112)
    assert result.getpixel((0, 0)) == (240, 10, 20)
    assert result.getpixel((1, 0)) == (30, 40, 220)
    assert result.getpixel((111, 111)) == (30, 40, 220)


def test_redetection_bgr_and_saved_rgb(monkeypatch, tmp_path):
    pixels = []
    saved = []
    face = types.SimpleNamespace(bbox=[0, 0, 8, 8], kps=np.zeros((5, 2)))

    class Detector:
        def get(self, image):
            pixels.append(image.copy())
            return [face]

    def align(image, landmarks):
        return image.copy()

    monkeypatch.setattr(processing.Config, "ENABLE_FACE_ALIGNMENT", True)
    monkeypatch.setattr(processing, "align_face", align)
    monkeypatch.setattr(processing, "_save_jpeg", lambda image, path: saved.append(image.copy()))
    image = Image.new("RGB", (8, 8), (240, 10, 20))
    asset = {"id": "a", "people": [{"id": "p", "faces": [{
        "boundingBoxX1": 1, "boundingBoxY1": 1, "boundingBoxX2": 7, "boundingBoxY2": 7,
    }]}]}
    assert processing.process_face_mode(image, asset, {"id": "p"}, str(tmp_path), 1, 1, Detector()) == (8, 8)
    assert pixels[0][0, 0].tolist() == [20, 10, 240]
    assert saved[0].getpixel((0, 0)) == (240, 10, 20)


def test_fallback_margin_crop_unchanged(monkeypatch, tmp_path):
    saved = []
    monkeypatch.setattr(processing.Config, "ENABLE_FACE_ALIGNMENT", False)
    monkeypatch.setattr(processing.Config, "FACE_MARGIN", 0.15)
    monkeypatch.setattr(processing, "_save_jpeg", lambda image, path: saved.append(image.copy()))
    image = Image.new("RGB", (100, 100), (240, 10, 20))
    asset = {"people": [{"id": "p", "faces": [{
        "boundingBoxX1": 20, "boundingBoxY1": 20, "boundingBoxX2": 80, "boundingBoxY2": 80,
    }]}]}
    assert processing.process_face_mode(image, asset, {"id": "p"}, str(tmp_path), 1, 1) == (78, 78)
    assert saved[0].getpixel((0, 0)) == (240, 10, 20)


# The target box is (100, 100)-(160, 160) in the photo, so (30, 30)-(90, 90) in the searched region.
@pytest.mark.parametrize("boxes,expected", [
    ([(30, 30, 90, 90), (85, 30, 120, 90)], 0),
    ([(45, 45, 75, 75)], 0),  # a much tighter box around the same face
    ([(78, 30, 120, 90)], None),  # target missed, only the neighbour found
    ([(55, 55, 65, 65)], None),  # target missed, only a small background face found
    ([], None),
])
def test_alignment_never_uses_another_face(monkeypatch, tmp_path, boxes, expected):
    aligned = []
    faces = [types.SimpleNamespace(bbox=box, kps=np.full((5, 2), i)) for i, box in enumerate(boxes)]
    monkeypatch.setattr(processing.Config, "ENABLE_FACE_ALIGNMENT", True)
    monkeypatch.setattr(
        processing, "align_face", lambda image, kps: aligned.append(kps[0][0]) or Image.new("RGB", (112, 112)),
    )
    asset = {"id": "a", "people": [{"id": "p", "faces": [{
        "boundingBoxX1": 100, "boundingBoxY1": 100, "boundingBoxX2": 160, "boundingBoxY2": 160,
    }]}]}
    result = processing.process_face_mode(
        Image.new("RGB", (300, 300)), asset, {"id": "p"}, str(tmp_path), 1, 1,
        types.SimpleNamespace(get=lambda _image: faces),
    )
    if expected is None:
        assert result == "no target face"
        assert aligned == [] and list(tmp_path.iterdir()) == []
    else:
        assert result == (112, 112)
        assert aligned == [expected]


def _face_asset(box, meta=(100, 50)):
    return {"id": "a", "people": [None, {"id": "other", "faces": [{}]}, {"id": "p", "faces": [{
        "boundingBoxX1": box[0], "boundingBoxY1": box[1], "boundingBoxX2": box[2], "boundingBoxY2": box[3],
        "imageWidth": meta[0], "imageHeight": meta[1],
    }]}]}


@pytest.mark.parametrize("detector", ["off", "crashes"])
def test_crop_is_scaled_from_the_detection_image_to_the_photo(monkeypatch, tmp_path, detector):
    """Immich's box is in its smaller detection image; unscaled, the crop shows something else."""
    def crash(_image):
        raise RuntimeError("detector")

    monkeypatch.setattr(processing.Config, "ENABLE_FACE_ALIGNMENT", detector == "crashes")
    monkeypatch.setattr(processing.Config, "FACE_MARGIN", 0.0)
    # The axes scale differently (4x and 6x), so mixing them up shows too.
    photo = Image.new("RGB", (400, 300), (0, 0, 255))
    photo.paste((255, 0, 0), (200, 120, 320, 240))
    size = processing.process_face_mode(
        photo, _face_asset((50, 20, 80, 40)), {"id": "p"}, str(tmp_path), 3, 90, types.SimpleNamespace(get=crash),
    )
    assert size == (120, 120)
    assert [f.name for f in tmp_path.iterdir()] == ["3.jpg"]
    with Image.open(tmp_path / "3.jpg") as crop:
        assert crop.size == (120, 120)
        for corner in ((2, 2), (117, 2), (2, 117), (117, 117)):
            red, _, blue = crop.getpixel(corner)
            assert red > 200 and blue < 60


@pytest.mark.parametrize("photo_size, min_width, saved", [
    ((400, 200), 90, True),  # 30px in the detection image, 120px in the photo
    ((100, 50), 90, False),
    ((400, 200), 121, False),
])
def test_minimum_face_width_is_judged_in_photo_pixels(monkeypatch, tmp_path, photo_size, min_width, saved):
    monkeypatch.setattr(processing.Config, "ENABLE_FACE_ALIGNMENT", False)
    result = processing.process_face_mode(
        Image.new("RGB", photo_size), _face_asset((50, 10, 80, 40)), {"id": "p"}, str(tmp_path), 0, min_width,
    )
    assert isinstance(result, tuple) is saved
    assert saved or "face too small" in result
    assert len(list(tmp_path.iterdir())) == saved


def test_failed_save_leaves_no_partial_crop(monkeypatch, tmp_path):
    def half_written(_self, path, **kwargs):
        with open(path, "wb") as f:
            f.write(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(processing.Config, "ENABLE_FACE_ALIGNMENT", False)
    monkeypatch.setattr(Image.Image, "save", half_written)
    with pytest.raises(OSError, match="disk full"):
        processing.process_face_mode(
            Image.new("RGB", (100, 50)), _face_asset((10, 10, 40, 40)), {"id": "p"}, str(tmp_path), 0, 1,
        )
    assert list(tmp_path.iterdir()) == []


def _norm_crop_fails(image, landmarks):
    raise ValueError("degenerate landmarks")


@pytest.mark.parametrize("kps,detector_error", [
    (None, RuntimeError("onnxruntime failed")),
    (None, None),
    (np.zeros((4, 2)), None),
    (np.zeros((5, 2)), None),  # usable shape, but norm_crop fails
])
def test_failed_alignment_still_saves_the_bounding_box_crop(monkeypatch, tmp_path, kps, detector_error):
    module = types.ModuleType("insightface.utils.face_align")
    module.norm_crop = _norm_crop_fails
    monkeypatch.setitem(sys.modules, "insightface.utils", types.ModuleType("insightface.utils"))
    monkeypatch.setitem(sys.modules, "insightface.utils.face_align", module)
    monkeypatch.setattr(processing.Config, "ENABLE_FACE_ALIGNMENT", True)
    monkeypatch.setattr(processing.Config, "FACE_MARGIN", 0.1)

    def detect(_image):
        if detector_error:
            raise detector_error
        return [types.SimpleNamespace(bbox=(30, 30, 90, 90), kps=kps)]

    asset = {"id": "a", "people": [{"id": "p", "faces": [{
        "boundingBoxX1": 100, "boundingBoxY1": 100, "boundingBoxX2": 160, "boundingBoxY2": 160,
    }]}]}
    result = processing.process_face_mode(
        Image.new("RGB", (300, 300)), asset, {"id": "p"}, str(tmp_path), 1, 1,
        types.SimpleNamespace(get=detect),
    )
    assert result == (72, 72)
    assert [path.name for path in tmp_path.iterdir()] == ["1.jpg"]
    with Image.open(tmp_path / "1.jpg") as saved:
        assert saved.size == (72, 72)


def test_immich_landmarks_are_scaled_to_the_photo_before_alignment(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(processing.Config, "ENABLE_FACE_ALIGNMENT", True)
    monkeypatch.setattr(
        processing, "align_face", lambda image, points: seen.append(points) or Image.new("RGB", (112, 112)),
    )
    asset = {"id": "a", "people": [{"id": "p", "faces": [{
        "boundingBoxX1": 10, "boundingBoxY1": 10, "boundingBoxX2": 40, "boundingBoxY2": 40,
        "imageWidth": 100, "imageHeight": 50, "landmarks": [[10, 20]] * 5,
    }]}]}
    result = processing.process_face_mode(Image.new("RGB", (200, 200)), asset, {"id": "p"}, str(tmp_path), 1, 1)
    assert result == (112, 112)
    assert seen == [[[20, 80]] * 5]
