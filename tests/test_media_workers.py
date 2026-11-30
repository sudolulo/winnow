"""Exercise the thumbnail bound with real executor threads.

The dispatch checkpoint is the executor context exit, not a timed absence of a
third worker.  The live count covers returned thumbnails, not PIL internals,
crops, arrays, or model allocations.
"""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
from PIL import Image

from winnow import diversity

# Test-only deadlock guard; this does not change any production timeout.
_GUARD = 10


def test_real_workers_and_returned_thumbnail_residency_are_bounded(monkeypatch):
    lock = threading.Lock()
    release = threading.Event()
    two_fetches = threading.Event()
    dispatch_finished = threading.Event()
    batches = []
    active = 0
    peak_active = 0
    live = 0
    peak_live = 0
    closed = 0
    outcome = []
    errors = []

    class RecordingExecutor(ThreadPoolExecutor):
        def __init__(self, max_workers):
            super().__init__(max_workers=max_workers)
            self.record = {"workers": max_workers, "submitted": []}
            with lock:
                batches.append(self.record)

        def submit(self, fn, *args):
            # Submissions run under a copied context: (context.run, checked fetch, fetch, asset_id).
            with lock:
                self.record["submitted"].append(args[-1])
            return super().submit(fn, *args)

        def __exit__(self, *args):
            # All submissions for this context have happened before shutdown.
            dispatch_finished.set()
            return super().__exit__(*args)

    def fetch(asset_id):
        nonlocal active, peak_active, live, peak_live, closed
        with lock:
            active += 1
            peak_active = max(peak_active, active)
            if active >= 2:
                two_fetches.set()
        try:
            if not release.wait(_GUARD):
                raise RuntimeError("test fetch release timed out")
            image = Image.new("RGB", (40, 40))
            original_close = image.close
            is_closed = False
            with lock:
                live += 1
                peak_live = max(peak_live, live)

            def close():
                nonlocal live, closed, is_closed
                with lock:
                    if not is_closed:
                        is_closed = True
                        live -= 1
                        closed += 1
                original_close()

            image.close = close
            return image
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(diversity, "ThreadPoolExecutor", RecordingExecutor)
    monkeypatch.setattr(diversity, "assess_quality", lambda *a, **kw: SimpleNamespace(
        passed=True, blur_score=1.0,
    ))
    # An unavailable target crop is now a per-asset failure (never a whole-photo
    # embedding), so the worker-bound fixture supplies a real target crop.
    monkeypatch.setattr(
        diversity, "_crop_face_from_thumbnail", lambda image, *a, **kw: image.crop((0, 0, 32, 32)),
    )
    monkeypatch.setattr(diversity, "get_embedding", lambda *a, **kw: np.array([1.0, 0.0]))
    assets = [{"id": str(i)} for i in range(5)]

    def select():
        try:
            outcome.append(diversity._select_by_embedding(assets, 10, fetch_fn=fetch))
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=select, daemon=True)
    thread.start()
    try:
        assert two_fetches.wait(_GUARD), "two fetches did not rendezvous"
        assert dispatch_finished.wait(_GUARD), "first batch did not finish dispatching"
        with lock:
            # The first executor is blocked in shutdown while both fetches wait.
            # Inspect submissions, rather than waiting for a third not to start.
            assert len(batches) == 1
            assert batches[0]["workers"] == 2
            assert batches[0]["submitted"] == ["0", "1"]
    finally:
        release.set()
        thread.join(_GUARD)

    assert not thread.is_alive(), "selection thread did not terminate"
    assert not errors, errors
    assert len(outcome) == 1
    with lock:
        assert [batch["submitted"] for batch in batches] == [["0", "1"], ["2", "3"], ["4"]]
        assert all(batch["workers"] <= 2 for batch in batches)
        assert peak_active == 2
        assert peak_live <= 2
        assert live == 0
        assert closed == len(assets)
