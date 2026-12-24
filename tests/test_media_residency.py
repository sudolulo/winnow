"""Selection owns returned thumbnails and crops, including on failure.

Only returned PIL objects are counted: decoder/transpose internal copies and
model/array allocations are outside this residency contract. The synchronous
executor makes completed Future results deterministic without threads or sleeps.
"""

import weakref
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from winnow import diversity


class Residency:
    def __init__(self):
        self.images = []
        self.crops = []
        self.live = set()
        self.peak = 0
        self.at_dispatch = []
        self.workers = []

    def track(self, image, kind):
        token = object()
        self.live.add(token)
        if kind == "image":
            self.peak = max(self.peak, sum(not item[1][0] for item in self.images) + 1)
        closed = [False]
        (self.images if kind == "image" else self.crops).append((weakref.ref(image), closed))
        image_ref = weakref.ref(image)

        def close():
            closed[0] = True
            self.live.discard(token)
            target = image_ref()
            if target is not None:
                Image.Image.close(target)

        image.close = close
        return image

    def assert_closed(self):
        assert self.images
        assert all(closed[0] for _, closed in self.images + self.crops)
        assert not self.live


def install_executor(monkeypatch, residency):
    class CompletedExecutor:
        def __init__(self, max_workers):
            residency.workers.append(max_workers)

        def __enter__(self):
            # A new batch must not retain even closed representations in futures,
            # local variables, or dictionaries from the previous batch.
            residency.at_dispatch.append(sum(
                ref() is not None for ref, _ in residency.images + residency.crops
            ))
            return self

        def __exit__(self, *args):
            return False

        def submit(self, fn, *args):
            future = Future()
            try:
                future.set_result(fn(*args))
            except Exception as exc:
                future.set_exception(exc)
            return future

    monkeypatch.setattr(diversity, "ThreadPoolExecutor", CompletedExecutor)


def install_processing(
    monkeypatch, residency, *, fail_embedding=False, retain_embedding_argument=True,
):
    monkeypatch.setattr(diversity, "assess_quality", lambda *a, **kw: SimpleNamespace(
        passed=True, blur_score=1.0,
    ))

    def crop(image, asset, **kwargs):
        return residency.track(image.crop((0, 0, 32, 32)), "crop")

    monkeypatch.setattr(diversity, "_crop_face_from_thumbnail", crop)

    def embedding(image, asset_id, *, cache_identity=None, target_box=None):
        if fail_embedding:
            if not retain_embedding_argument:
                del image
            raise RuntimeError("synthetic embedding failure")
        return np.array([1.0, 0.0])

    monkeypatch.setattr(diversity, "get_embedding", embedding)


def test_returned_images_and_crops_are_bounded_across_duplicate_batches(monkeypatch):
    residency = Residency()
    install_executor(monkeypatch, residency)
    install_processing(monkeypatch, residency)
    assets = [{"id": asset_id} for asset_id in ("same", "same", "b", "c", "d")]

    def fetch(asset_id):
        return residency.track(Image.new("RGB", (40, 40)), "image")

    selected = diversity._select_by_embedding(assets, 10, fetch_fn=fetch)
    residency.assert_closed()
    assert residency.crops
    assert residency.peak <= 2
    assert max(residency.workers) <= 2
    assert len(residency.at_dispatch) >= 3
    assert all(not retained for retained in residency.at_dispatch)
    # A repeated source ID must not become an extra output asset.
    ids = [asset["id"] for asset in selected]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("retain_embedding_argument", [False, True])
def test_embedding_failure_closes_unprocessed_future_results_and_crop(
    monkeypatch, retain_embedding_argument,
):
    residency = Residency()
    install_executor(monkeypatch, residency)
    install_processing(
        monkeypatch, residency, fail_embedding=True,
        retain_embedding_argument=retain_embedding_argument,
    )

    def fetch(asset_id):
        return residency.track(Image.new("RGB", (40, 40)), "image")

    with pytest.raises(RuntimeError, match="synthetic embedding failure") as error:
        diversity._select_by_embedding([{"id": "a"}, {"id": "b"}], 1, fetch_fn=fetch)
    assert len(residency.images) == 2
    assert len(residency.crops) == 1
    residency.assert_closed()
    # Keep the propagated traceback alive without forced GC. Selection must
    # release its own references, not erase an embedding callback's diagnostic
    # locals. Neither processed nor unprocessed thumbnails belong to that frame.
    assert all(ref() is None for ref, _ in residency.images)
    frames = []
    traceback = error.value.__traceback__
    while traceback is not None:
        frames.append(traceback.tb_frame)
        traceback = traceback.tb_next
    batch_frames = [frame for frame in frames if frame.f_code.co_name == "process_batch"]
    assert len(batch_frames) == 1
    batch_locals = batch_frames[0].f_locals
    assert batch_locals["pending"] == []
    assert all(batch_locals[name] is None for name in ("future", "img", "face_crop", "embed_img"))
    embedding_frames = [frame for frame in frames if frame.f_code.co_name == "embedding"]
    assert len(embedding_frames) == 1
    if retain_embedding_argument:
        # The original callback frame and argument remain available for diagnosis;
        # the crop's pixels are already closed, as checked above.
        assert residency.crops[0][0]() is embedding_frames[0].f_locals["image"]
        assert residency.crops[0][0]() is not None
    else:
        # With no external frame holding the argument, every returned object
        # must disappear immediately, including crops and completed Future data.
        assert all(ref() is None for ref, _ in residency.crops)


def test_fetch_failure_does_not_leak_other_completed_results(monkeypatch):
    residency = Residency()
    install_executor(monkeypatch, residency)
    install_processing(monkeypatch, residency)

    def fetch(asset_id):
        if asset_id == "bad":
            raise RuntimeError("synthetic fetch failure")
        return residency.track(Image.new("RGB", (40, 40)), "image")

    diversity._select_by_embedding([{"id": "a"}, {"id": "bad"}, {"id": "b"}], 4, fetch_fn=fetch)
    residency.assert_closed()
    assert residency.peak <= 2
    assert all(not retained for retained in residency.at_dispatch)
