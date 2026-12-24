"""Cooperative stop at the shared dispatch boundary and explicit loop checks.

A stop never interrupts an in-flight request: the response already returned is
handled, then no further dispatch (retry, redirect hop, reset, reconciliation
read, queued thumbnail worker) starts. Cancellation is a dedicated
BaseException so ordinary ``except Exception`` handlers cannot turn it into an
empty success, a retry or an ordinary failure.
"""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import requests
from PIL import Image

from winnow import http
from winnow.http import RunCancelled, current_stop, request_same_origin, stop_scope


class Response:
    def __init__(self, status=200, location=None, body=None):
        self.status_code = status
        self.headers = {} if location is None else {"Location": location}
        self.closed = False
        self.ok = 200 <= status < 300
        self.text = ""
        self._body = body

    def json(self):
        return self._body

    def raise_for_status(self):
        if not self.ok:
            raise requests.HTTPError("status")

    def close(self):
        self.closed = True


# ---- shared HTTP boundary -------------------------------------------------------


def test_cancellation_is_not_an_ordinary_or_requests_exception():
    assert issubclass(RunCancelled, BaseException)
    assert not issubclass(RunCancelled, Exception)


def test_set_stop_refuses_dispatch(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *a, **k: pytest.fail("dispatched after stop"))
    stop = threading.Event()
    stop.set()
    with stop_scope(stop), pytest.raises(RunCancelled):
        request_same_origin("GET", "https://example.test/base/a", origin="https://example.test/base")


def test_in_flight_response_is_returned_then_next_dispatch_refused(monkeypatch):
    stop = threading.Event()
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        stop.set()
        return Response(200)

    monkeypatch.setattr(requests, "get", get)
    with stop_scope(stop):
        response = request_same_origin("GET", "https://example.test/base/a", origin="https://example.test/base")
        assert response.status_code == 200
        with pytest.raises(RunCancelled):
            request_same_origin("GET", "https://example.test/base/b", origin="https://example.test/base")
    assert calls == ["https://example.test/base/a"]


def test_stop_checked_before_each_redirect_hop(monkeypatch):
    stop = threading.Event()
    responses = []

    def get(url, **kwargs):
        stop.set()
        responses.append(Response(302, "/base/next"))
        return responses[-1]

    monkeypatch.setattr(requests, "get", get)
    with stop_scope(stop), pytest.raises(RunCancelled):
        request_same_origin("GET", "https://example.test/base/a", origin="https://example.test/base")
    assert len(responses) == 1 and responses[0].closed


def test_scope_is_restored_and_absent_by_default():
    assert current_stop() is None
    outer, inner = threading.Event(), threading.Event()
    with stop_scope(outer):
        assert current_stop() is outer
        with stop_scope(inner):
            assert current_stop() is inner
        assert current_stop() is outer
    assert current_stop() is None


def test_scope_is_not_implicitly_visible_in_a_plain_worker_thread():
    """Documents why selection workers need an explicit copied context."""
    stop = threading.Event()
    with stop_scope(stop), ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(current_stop).result() is None


# ---- adapters propagate cancellation, never a fallback value -------------------


@pytest.fixture
def stopped():
    stop = threading.Event()
    stop.set()
    with stop_scope(stop):
        yield stop


def test_frigate_adapters_propagate_cancellation(stopped, monkeypatch, tmp_path):
    from winnow import frigate_api

    monkeypatch.setenv("FRIGATE_URL", "http://frigate.test")
    crop = tmp_path / "crop.jpg"
    crop.write_bytes(b"crop")
    for call in (
        lambda: frigate_api.recognize_face(str(crop)),
        lambda: frigate_api.delete_frigate_person_files("Alice", ["x.webp"]),
        lambda: frigate_api.get_frigate_person_files("Alice"),
        lambda: frigate_api.get_frigate_face_counts(),
        lambda: frigate_api.get_frigate_version(),
    ):
        with pytest.raises(RunCancelled):
            call()


@pytest.fixture(autouse=True)
def isolated_immich_endpoint(monkeypatch):
    """immich_api reads the Config singleton, which loads lazily from os.environ;
    pin an endpoint so pagination/face tests never depend on the developer shell."""
    from winnow.config import _Config

    monkeypatch.setenv("IMMICH_URL", "http://immich.test")
    _Config.reset()
    yield
    _Config.reset()


def test_immich_pagination_stops_before_next_page(monkeypatch):
    from winnow import immich_api

    stop = threading.Event()
    calls = []

    def get(url, **kwargs):
        calls.append(kwargs.get("params"))
        stop.set()
        return Response(200, body={"people": [{"id": str(i)} for i in range(500)], "hasNextPage": True})

    monkeypatch.setattr(requests, "get", get)
    with stop_scope(stop), pytest.raises(RunCancelled):
        immich_api.get_people()
    assert calls == [{"page": 1, "size": 500}]


def test_immich_face_and_image_reads_propagate_cancellation(stopped):
    from winnow import immich_api

    with pytest.raises(RunCancelled):
        immich_api.fetch_face_data("asset", "person")
    with pytest.raises(RunCancelled):
        immich_api.fetch_full_image("asset")


# ---- reconciliation reads and reset-all ----------------------------------------


def test_reconciliation_poll_wait_and_read_stop(monkeypatch):
    from winnow import reconcile

    stop = threading.Event()
    reads = []

    def files(name):
        reads.append(name)
        stop.set()
        return []

    monkeypatch.setattr(reconcile, "get_frigate_person_files", files)
    monkeypatch.setattr(http.time, "sleep", lambda s: pytest.fail("uninterruptible poll sleep"))
    monkeypatch.setattr(reconcile, "record_frigate_files_batch", lambda *a: pytest.fail("mapping recorded"))
    with stop_scope(stop), pytest.raises(RunCancelled):
        reconcile.reconcile_frigate_mappings("Alice", set(), [("0.jpg", "a")])
    assert reads == ["Alice"]


def test_reconciliation_without_stop_keeps_legacy_sleep(monkeypatch):
    from winnow import reconcile

    sleeps = []
    answers = iter([[], ["new.webp"]])
    monkeypatch.setattr(reconcile, "get_frigate_person_files", lambda name: next(answers))
    monkeypatch.setattr(http.time, "sleep", sleeps.append)
    recorded = []
    monkeypatch.setattr(reconcile, "record_frigate_files_batch", lambda name, m: recorded.append(m))
    reconcile.reconcile_frigate_mappings("Alice", set(), [("0.jpg", "a")])
    assert sleeps == [1]
    assert recorded == [{"new.webp": "a"}]


def test_reset_all_stops_before_next_person_and_keeps_tracker(monkeypatch, tmp_path):
    from winnow import upload_tracker as ut
    from winnow.config import _Config

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("FRIGATE_URL", "http://frigate.test")
    _Config.reset()
    ut._cache.clear()
    try:
        ut.mark_uploaded("a", person_name="Alice")
        ut.record_frigate_files_batch("Alice", {"alice.webp": "a"})
        ut.mark_uploaded("b", person_name="Bob")
        ut.record_frigate_files_batch("Bob", {"bob.webp": "b"})
        stop = threading.Event()
        deletes = []

        def delete(name, files):
            deletes.append(name)
            stop.set()
            return True

        monkeypatch.setattr(ut, "delete_frigate_person_files", delete)
        with stop_scope(stop), pytest.raises(RunCancelled):
            ut.reset_all_people()
        assert deletes == ["Alice"]
        assert ut._lock_depth == 0
        ut._cache.clear()
        # Tracker is not wiped: Bob's remote files were never deleted, so his
        # mapping must survive; Alice's stale mapping is pruned by a later run.
        assert ut.load_uploaded_ids() == {"a", "b"}
    finally:
        while ut._lock_depth:
            ut._release_lock()
        ut._cache.clear()
        _Config.reset()


# ---- selection workers -----------------------------------------------------------


def _selection_processing(monkeypatch, embedded):
    from winnow import diversity

    monkeypatch.setattr(diversity, "assess_quality", lambda *a, **kw: SimpleNamespace(passed=True, blur_score=1.0))
    monkeypatch.setattr(diversity, "_crop_face_from_thumbnail", lambda image, asset, **kw: image.crop((0, 0, 8, 8)))

    def embedding(image, asset_id, *, cache_identity=None, target_box=None):
        embedded.append(asset_id)
        import numpy as np

        return np.array([1.0, 0.0])

    monkeypatch.setattr(diversity, "get_embedding", embedding)


def test_queued_selection_workers_never_dispatch_after_stop(monkeypatch):
    from winnow import diversity

    monkeypatch.setattr(diversity, "_EMBEDDING_BATCH_SIZE", 4)
    embedded = []
    _selection_processing(monkeypatch, embedded)
    stop = threading.Event()
    both_started = threading.Barrier(2, timeout=10)
    fetched, seen_tokens, images = [], [], []

    def fetch(asset_id):
        fetched.append(asset_id)
        seen_tokens.append(current_stop())
        both_started.wait()  # two workers in flight, two submissions queued
        stop.set()
        image = Image.new("RGB", (16, 16))
        images.append(image)
        return image

    assets = [{"id": str(i)} for i in range(6)]
    with stop_scope(stop), pytest.raises(RunCancelled):
        diversity._select_by_embedding(assets, 10, fetch_fn=fetch)
    assert sorted(fetched) == ["0", "1"]  # queued 2 and 3, and batch 4-5, never fetched
    assert seen_tokens == [stop, stop]  # each worker ran with the run's stop token
    assert embedded == []  # no model work after the stop
    assert len(images) == 2


def test_each_worker_submission_gets_a_fresh_context(monkeypatch):
    from winnow import diversity

    embedded = []
    _selection_processing(monkeypatch, embedded)
    copies = []
    real_copy = diversity.contextvars.copy_context

    def copy():
        context = real_copy()
        copies.append(context)
        return context

    monkeypatch.setattr(diversity.contextvars, "copy_context", copy)
    stop = threading.Event()
    seen = []

    def fetch(asset_id):
        seen.append(current_stop())
        return Image.new("RGB", (16, 16))

    with stop_scope(stop):
        diversity._select_by_embedding([{"id": str(i)} for i in range(4)], 10, fetch_fn=fetch)
    assert len(copies) == 4 and len({id(c) for c in copies}) == 4
    assert seen == [stop] * 4
    assert sorted(embedded) == ["0", "1", "2", "3"]


def test_worker_cancellation_is_not_an_ordinary_fetch_failure(monkeypatch):
    from winnow import diversity

    embedded = []
    _selection_processing(monkeypatch, embedded)
    stop = threading.Event()

    def fetch(asset_id):
        stop.set()
        raise RunCancelled()

    with stop_scope(stop), pytest.raises(RunCancelled):
        diversity._select_by_embedding([{"id": "a"}, {"id": "b"}], 10, fetch_fn=fetch)
    assert embedded == []


# ---- jobs and run_once ------------------------------------------------------------


def test_job_building_stops_between_people(monkeypatch):
    from winnow import jobs

    monkeypatch.setattr(jobs, "Config", SimpleNamespace(
        MIN_FACE_COUNT=0, YEARS_FILTER=0, MAX_AUTO_IMAGES=0, QUALITY_REPLACEMENT=False,
    ))
    monkeypatch.setattr(jobs, "get_frigate_face_counts", lambda: None)
    monkeypatch.setattr(jobs, "get_person_summary", lambda: {})
    monkeypatch.setattr(jobs, "discover_immich_capabilities", lambda: SimpleNamespace(structured_search=False))
    stop = threading.Event()
    fetched = []

    def fetch(person, **kwargs):
        fetched.append(person["id"])
        stop.set()
        return [], 0

    monkeypatch.setattr(jobs, "fetch_all_assets", fetch)
    monkeypatch.setattr(jobs, "filter_recent_assets", lambda assets, **kwargs: assets)
    people = [{"id": "p1", "name": "Alice"}, {"id": "p2", "name": "Bob"}]
    with stop_scope(stop), pytest.raises(RunCancelled):
        jobs.auto_configure(people)
    assert fetched == ["p1"]


@pytest.fixture
def cli_run(monkeypatch):
    from winnow import cli
    from winnow.outcomes import RunOutcome

    state = SimpleNamespace(calls=[])
    monkeypatch.setattr(cli, "Config", SimpleNamespace(
        interactive_setup=lambda: None, validate=lambda: None,
        IMMICH_URL="http://immich.test", OUTPUT_DIR="unused", MERGE_DUPLICATE_PEOPLE=False,
    ))
    monkeypatch.setattr(cli, "load_environment", lambda: None)
    monkeypatch.setattr(cli, "get_person_summary", lambda: {})
    monkeypatch.setattr(cli, "get_immich_version", lambda: None)
    monkeypatch.setattr(cli, "get_people", lambda: state.calls.append("people") or [{"id": "p1", "name": "Alice"}])
    monkeypatch.setattr(cli, "auto_configure", lambda people, **k: state.calls.append("select") or [
        {"person": {"id": "p1", "name": "Alice"}, "assets": [{"id": "a"}], "limit": 1}])
    monkeypatch.setattr(cli, "_show_preview", lambda jobs: None)
    monkeypatch.setattr(cli.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    for key in ("DRY_RUN", "RESET_PERSON", "TRACE_CROP_SIZE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(cli, "upload_to_frigate", lambda jobs: state.calls.append("upload") or RunOutcome())
    return state


def test_run_once_with_stop_reports_partial_outcome_and_cancellation(cli_run, monkeypatch):
    from winnow import cli
    from winnow.outcomes import RunOutcome

    stop = threading.Event()

    def execute(jobs):
        cli_run.calls.append("execute")
        partial = RunOutcome()
        partial.record("p1", "a", "staged", "crop_published", name="Alice")
        stop.set()
        raise RunCancelled(partial)

    monkeypatch.setattr(cli, "execute_jobs", execute)
    outcome = cli.run_once(stop=stop)
    assert cli_run.calls == ["people", "select", "execute"]
    assert "cancelled" in outcome.errors
    assert [(o.asset_id, o.status) for o in outcome.assets()] == [("a", "staged")]
    assert current_stop() is None


def test_run_once_with_preset_stop_dispatches_nothing(cli_run, monkeypatch):
    from winnow import cli

    monkeypatch.setattr(cli, "execute_jobs", lambda jobs: pytest.fail("executed after stop"))
    stop = threading.Event()
    stop.set()
    outcome = cli.run_once(stop=stop)
    assert cli_run.calls == []
    assert outcome.errors == ["cancelled"]


def test_run_once_stop_checked_before_execution_after_selection(cli_run, monkeypatch):
    from winnow import cli

    stop = threading.Event()
    monkeypatch.setattr(cli, "auto_configure", lambda people, **k: cli_run.calls.append("select") or stop.set() or [
        {"person": {"id": "p1", "name": "Alice"}, "assets": [{"id": "a"}], "limit": 1}])
    monkeypatch.setattr(cli, "execute_jobs", lambda jobs: pytest.fail("executed after stop"))
    outcome = cli.run_once(stop=stop)
    assert cli_run.calls == ["people", "select"]
    assert "cancelled" in outcome.errors
