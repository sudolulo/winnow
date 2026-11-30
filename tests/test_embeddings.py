"""Characterize the existing RGB-to-BGR embedding boundary without models."""

import types

import numpy as np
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
