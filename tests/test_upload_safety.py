"""Uploading must never lose, duplicate or mislabel training images.

Runs the upload with the real tracker against an in-memory Frigate that behaves
like v0.18.4: it saves the file before answering, clears its model after every
change and answers "unknown" at or below unknown_score.
"""

import json
import threading
from types import SimpleNamespace
from urllib.parse import unquote

import pytest
import requests

from winnow import executor, http
from winnow import upload_tracker as ut


class Response:
    def __init__(self, status, body):
        self.status_code, self.body, self.text = status, body, json.dumps(body)
        self.ok = status < 400

    def json(self):
        return self.body

    def raise_for_status(self):
        if not self.ok:
            raise requests.HTTPError(str(self.status_code))


class Frigate:
    def __init__(self):
        self.faces: dict[str, list[str]] = {}
        self.log = []
        self.register = []  # scripted: status, "lost" (saved, answer lost), "timeout", a callable
        self.match = ("Alice", 0.4)
        self.listing_down = False
        self.delete_works = True
        self.clock = 1000

    def save(self, name):
        self.clock += 1
        self.faces.setdefault(name, []).append(f"{name}_{self.clock}.5.webp")

    def get(self, url, **kwargs):
        if url.endswith("/api/config"):
            return Response(200, {"face_recognition": {
                "enabled": True, "unknown_score": 0.8, "recognition_threshold": 0.9}})
        if url.endswith("/api/faces"):
            if self.listing_down:
                raise requests.ConnectionError
            return Response(200, {**{k: list(v) for k, v in self.faces.items()}, "train": ["pending.webp"]})
        return Response(200, "0.18.4")

    def post(self, url, *, files=None, json=None, **kwargs):
        action = url.rsplit("/", 1)[1]
        if action == "recognize":
            self.log.append("recognize")
            if self.match == "not ready":
                return Response(400, {"success": False, "message": "No face was recognized."})
            if self.match == "no face":
                return Response(400, {"success": False, "message": "No face was detected."})
            return Response(200, {"success": True, "face_name": self.match[0], "score": self.match[1]})
        name = unquote(url.split("/")[-2])
        if action == "delete":
            self.log.append(("delete", json["ids"]))
            if not self.delete_works:
                return Response(500, {})
            self.faces[name] = [f for f in self.faces[name] if f not in json["ids"]]
            return Response(200, {"success": True})
        self.log.append(("register", name))
        step = self.register.pop(0) if self.register else 200
        if callable(step):
            return step()
        if step == "timeout":
            raise requests.ReadTimeout
        if step in (200, "lost"):
            self.save(name)
        if step == "lost":
            raise requests.ConnectionError
        return Response(step, {"success": step == 200, "message": ""})

    def registered(self):
        return [e[1] for e in self.log if e[0] == "register"]


@pytest.fixture
def world(tmp_path, monkeypatch):
    from winnow.config import _Config

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("IMMICH_URL", "http://immich.test")
    monkeypatch.setenv("FRIGATE_URL", "http://frigate.test")
    monkeypatch.setenv("MAX_AUTO_IMAGES", "2")
    _Config.reset()
    assert executor.Config.MAX_AUTO_IMAGES == 2  # loads the lazy Config, so that tests can patch it
    monkeypatch.setattr(http.time, "sleep", lambda seconds: None)
    frigate = Frigate()
    monkeypatch.setattr(requests, "get", frigate.get)
    monkeypatch.setattr(requests, "post", frigate.post)

    def job(*assets, name="Alice", replace=True):
        folder = tmp_path / "out" / name
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(len(assets)):
            (folder / f"{i}.jpg").write_bytes(b"crop")
        files = {f"{i}.jpg": a for i, a in enumerate(assets)}
        return {"person": {"name": name, "id": f"id-{name}"}, "asset_map": files,
                "score_map": dict.fromkeys(files, 100.0), "config": {"quality_replacement": replace}}

    def run(*jobs):
        outcome = executor.upload_to_frigate(list(jobs))
        return [(o.asset_id, o.status, o.reason) for o in outcome.assets()]

    def seed(*assets, name="Alice", frigate_score=None):
        """Files winnow uploaded in an earlier run, blurrier than any candidate."""
        for i, asset in enumerate(assets):
            ut.mark_uploaded(asset, name, score=1.0 + i, frigate_score=frigate_score)
            ut.record_frigate_file(name, f"{asset}.webp", asset)
            frigate.faces.setdefault(name, []).append(f"{asset}.webp")

    def saved(name="Alice"):
        """The mapping a restart would read, straight from disk."""
        data = json.loads((tmp_path / "data" / ut.UPLOAD_TRACKER_FILE).read_text())
        return data["by_person"][name]["frigate_files"]

    yield SimpleNamespace(frigate=frigate, job=job, run=run, seed=seed, saved=saved, set=monkeypatch.setattr)
    while ut._lock_depth:
        ut._release_lock()
    for state in (ut._cache, ut._disk_bytes, ut._deferred, ut._dirty, ut._batch_writes):
        state.clear()
    _Config.reset()


# --- 1. Replacement ---------------------------------------------------------------


def test_replacement_registers_and_maps_the_new_file_before_deleting_the_old(world):
    world.seed("old", "older")
    seen = []
    delete = world.frigate.post

    def post(url, **kwargs):
        if url.endswith("/delete"):
            seen.append(sorted(world.saved().values()))
        return delete(url, **kwargs)

    world.set(requests, "post", post)
    assert world.run(world.job("new")) == [("new", "uploaded", "http_accepted")]
    assert seen == [["new", "old", "older"]]
    assert sorted(world.saved().values()) == ["new", "older"]
    assert set(world.frigate.faces["Alice"]) == set(world.saved())


def test_failed_replacements_keep_every_old_file_and_mapping(world):
    world.seed("old", "older")
    world.frigate.register = [500, 500, 400]
    assert world.run(world.job("a", "b")) == [
        ("a", "retryable_failure", "upload_failed"), ("b", "retryable_failure", "upload_failed"),
    ]
    assert world.frigate.faces["Alice"] == ["old.webp", "older.webp"]
    assert sorted(world.saved().values()) == ["old", "older"]


def test_unconfirmed_replacement_keeps_the_old_file_and_stops_replacing(world):
    world.seed("old", "older")

    def someone_else_uploads_too():
        world.frigate.save("Alice")
        world.frigate.save("Alice")
        return Response(200, {"success": True})

    world.frigate.register = [someone_else_uploads_too]
    assert world.run(world.job("a", "b")) == [
        ("a", "uploaded", "http_accepted"), ("b", "skipped", "replacement_paused"),
    ]
    assert not [e for e in world.frigate.log if e[0] == "delete"]
    assert sorted(world.saved().values()) == ["old", "older"]


def test_failed_delete_never_grows_past_one_over_and_is_finished_next_run(world):
    world.seed("old", "older")
    world.frigate.delete_works = False
    assert world.run(world.job("a", "b")) == [
        ("a", "uploaded", "http_accepted"), ("a", "failure", "delete_failed"),
        ("b", "skipped", "replacement_paused"),
    ]
    assert world.run(world.job("b")) == [("b", "skipped", "replacement_paused")]
    assert len(world.frigate.faces["Alice"]) == 3

    world.frigate.delete_works = True
    world.run(world.job("b"))
    assert "old.webp" not in world.frigate.faces["Alice"]
    assert len(world.frigate.faces["Alice"]) == len(world.saved()) == 2


def test_unfinished_delete_is_dropped_when_the_person_is_no_longer_over_the_cap(world):
    # Someone deleted the replacement in Frigate; the old image is needed again.
    world.seed("old", "older")
    ut.record_frigate_file("Alice", "gone.webp", "gone", supersedes="old.webp")
    world.run(world.job("a", replace=False))
    assert world.frigate.faces["Alice"] == ["old.webp", "older.webp"]
    assert ut.get_superseded_files("Alice") == []


# --- 2. Mapping -------------------------------------------------------------------


def test_each_upload_is_mapped_on_disk_before_the_next_is_sent(world):
    seen = []

    def killed():
        seen.append(sorted(world.saved().values()))
        raise KeyboardInterrupt

    world.frigate.register = [200, killed]
    with pytest.raises(KeyboardInterrupt):
        world.run(world.job("a", "b"))
    assert seen == [["a"]]
    assert ut.get_tracked_frigate_file_count("Alice") == 1


def test_stop_during_an_upload_still_maps_it_and_sends_nothing_more(world):
    stop = threading.Event()

    def stopped_meanwhile():
        world.frigate.save("Alice")
        stop.set()
        return Response(200, {"success": True})

    world.seed("old", "older")
    world.frigate.register = [stopped_meanwhile]
    with http.stop_scope(stop), pytest.raises(http.RunCancelled):
        world.run(world.job("a", "b"))
    assert sorted(world.saved().values()) == ["a", "old", "older"]
    assert len(world.frigate.registered()) == 1
    # The delete did not start; the next run finishes it.
    world.run(world.job("b", replace=False))
    assert sorted(world.saved().values()) == ["a", "older"]


def test_faces_added_by_hand_are_never_mapped(world):
    def assigned_in_frigate_meanwhile():
        world.frigate.faces["Alice"].append("Alice-1001.5.webp")
        world.frigate.save("Alice")
        return Response(200, {"success": True})

    world.seed("old")
    world.frigate.register = [assigned_in_frigate_meanwhile]
    world.run(world.job("a"))
    assert sorted(world.saved()) == ["Alice_1001.5.webp", "old.webp"]


def test_face_added_during_scoring_is_not_mistaken_for_the_upload(world):
    world.seed("old")
    post = requests.post

    def recognize(url, **kwargs):
        if url.endswith("/recognize"):
            world.frigate.save("Alice")
        return post(url, **kwargs)

    world.set(requests, "post", recognize)
    world.run(world.job("a"))
    assert world.saved() == {"old.webp": "old", "Alice_1002.5.webp": "a"}


def test_nothing_is_uploaded_while_the_faces_cannot_be_listed(world):
    world.frigate.listing_down = True
    assert world.run(world.job("a")) == [("a", "retryable_failure", "frigate_unavailable")]
    assert world.frigate.registered() == []


def test_photos_of_one_batch_do_not_compete_with_each_other(world):
    # Mapping during the batch must not change which photos are chosen: only
    # images from earlier runs are compared or replaced.
    world.set(executor.Config, "MAX_AUTO_IMAGES", 4)
    world.seed("old")
    scores = iter([0.81, 0.95, 0.9])
    world.set(executor, "recognize_face", lambda *a, **k: ("Alice", next(scores)))
    assert [r[1] for r in world.run(world.job("a", "b", "c"))] == ["uploaded"] * 3


# --- 3. Retries -------------------------------------------------------------------


@pytest.mark.parametrize("answers, sent, result", [
    (["lost"], 1, ("a", "uploaded", "http_accepted")),
    (["timeout", 200], 2, ("a", "uploaded", "http_accepted")),
    ([503, 200], 2, ("a", "uploaded", "http_accepted")),
    ([429, 200], 2, ("a", "uploaded", "http_accepted")),
    ([400], 1, ("a", "retryable_failure", "upload_failed")),
    ([403], 1, ("a", "retryable_failure", "upload_failed")),
    ([500, "lost"], 2, ("a", "uploaded", "http_accepted")),
])
def test_upload_is_only_sent_again_when_frigate_did_not_keep_it(world, answers, sent, result):
    world.frigate.register = list(answers)
    assert world.run(world.job("a")) == [result]
    assert len(world.frigate.registered()) == sent
    kept = world.frigate.faces.get("Alice", [])
    assert len(kept) == (result[1] == "uploaded")
    if kept:
        assert world.saved() == {kept[0]: "a"}


@pytest.mark.parametrize("evidence", ["two files", "listing down"])
def test_not_sent_again_when_frigates_copy_cannot_be_told(world, evidence):
    def answer():
        if evidence == "two files":
            world.frigate.save("Alice")
            world.frigate.save("Alice")
        else:
            world.frigate.listing_down = True
        raise requests.ReadTimeout

    world.frigate.register = [answer]
    assert world.run(world.job("a")) == [("a", "retryable_failure", "upload_failed")]
    assert len(world.frigate.registered()) == 1
    assert ut.get_tracked_frigate_filenames("Alice") == set()


# --- 4 and 5. Identity ------------------------------------------------------------


def test_first_run_checks_identity_against_faces_added_by_hand(world):
    world.frigate.faces = {"Bob": ["manual.webp"]}
    world.frigate.match = ("Bob", 0.95)
    assert world.run(world.job("a")) == [("a", "skipped", "matches_other_person")]
    assert world.frigate.registered() == []
    assert ut.load_rejected_ids() == set()


def test_full_cap_without_stored_scores_checks_identity_but_replaces_by_blur(world):
    world.seed("old", "older")
    world.frigate.match = ("Bob", 0.95)
    assert world.run(world.job("a")) == [("a", "skipped", "matches_other_person")]
    assert sorted(world.saved().values()) == ["old", "older"]

    # 0.99 would lose as a novelty score; blur decides, and no score is stored.
    world.frigate.match = ("Alice", 0.99)
    assert world.run(world.job("a")) == [("a", "uploaded", "http_accepted")]
    assert not ut.has_frigate_scores("Alice")


def test_first_run_match_to_the_same_person_does_not_drive_novelty(world):
    world.set(executor.Config, "FRIGATE_SCORE_CEILING", 0.5)
    world.frigate.faces = {"Alice": ["manual.webp"]}
    world.frigate.match = ("Alice", 0.95)
    assert world.run(world.job("a")) == [("a", "uploaded", "http_accepted")]
    assert not ut.has_frigate_scores("Alice")


def test_people_uploaded_earlier_in_the_run_count_as_enrolled(world):
    world.frigate.match = ("Alice", 0.95)
    assert world.run(world.job("a"), world.job("b", name="Bob")) == [
        ("a", "uploaded", "http_accepted"), ("b", "skipped", "matches_other_person"),
    ]
    assert world.frigate.log == [("register", "Alice"), "recognize"]


@pytest.mark.parametrize("match, uploaded", [
    (("Bob", 0.85), False), (("Bob", 0.8), False), (("Bob", 0.7), True), (("unknown", 0.7), True),
])
def test_match_to_someone_else_counts_from_unknown_score(world, match, uploaded):
    world.frigate.faces = {"Bob": ["manual.webp"]}
    world.frigate.match = match
    assert (world.run(world.job("a"))[0][1] == "uploaded") is uploaded


def test_no_answer_skips_the_photo_as_retryable(world):
    world.frigate.faces = {"Bob": ["manual.webp"]}
    world.frigate.match = "not ready"
    assert world.run(world.job("a")) == [("a", "retryable_failure", "identity_unverified")]
    assert world.frigate.registered() == []
    assert ut.load_rejected_ids() == ut.load_uploaded_ids() == set()


@pytest.mark.parametrize("library, scoring", [
    ({}, True), ({"Alice": [], "Bob": []}, True), ({"Bob": ["manual.webp"]}, False),
])
def test_uploads_without_scores_when_library_is_empty_or_scoring_is_off(world, library, scoring):
    world.set(executor.Config, "ENABLE_FRIGATE_SCORES", scoring)
    world.frigate.faces = library
    world.frigate.match = "not ready"
    assert world.run(world.job("a")) == [("a", "uploaded", "http_accepted")]
    assert "recognize" not in world.frigate.log


def test_photo_without_a_face_is_still_rejected_rather_than_retried_forever(world):
    world.frigate.faces = {"Bob": ["manual.webp"]}
    world.frigate.match = "no face"
    assert world.run(world.job("a")) == [("a", "permanent_rejection", "frigate_rejected")]
    assert ut.load_rejected_ids() == {"a"}
    assert world.frigate.registered() == []


# --- 6. Which photos are worth uploading ------------------------------------------


@pytest.mark.parametrize("match, blur, stored, reason", [
    (("Alice", 0.6), 100.0, 0.5, "not_better_than_replaced"),
    (("Alice", 0.5), 100.0, 0.5, "not_better_than_replaced"),  # a tie is not an improvement
    (("unknown", 0.3), 100.0, 0.5, "no_replacement_score"),
    (("Alice", 0.4), 0.5, None, "not_better_than_replaced"),  # blur decides without stored scores
    (("Alice", 0.4), None, None, "no_replacement_score"),
])
def test_photo_not_shown_to_be_better_never_replaces_one_at_the_cap(world, match, blur, stored, reason):
    world.seed("old", "older", frigate_score=stored)
    world.frigate.match = match
    job = world.job("a")
    job["score_map"] = {"0.jpg": blur}
    assert world.run(job) == [("a", "skipped", reason)]
    assert world.frigate.log == ["recognize"]
    assert sorted(world.saved().values()) == ["old", "older"]


def test_replacement_by_novelty_removes_the_most_redundant_photo(world):
    world.seed("novel", frigate_score=0.3)
    world.seed("redundant", frigate_score=0.7)
    world.frigate.match = ("Alice", 0.5)
    assert world.run(world.job("a")) == [("a", "uploaded", "http_accepted")]
    assert sorted(world.saved().values()) == ["a", "novel"]
    assert "redundant.webp" not in world.frigate.faces["Alice"]


@pytest.mark.parametrize("ceiling, score, uploaded", [
    (None, 0.61, False), (None, 0.6, True),  # unset: the most redundant tracked photo is the bar
    (0.8, 0.81, False), (0.8, 0.8, True),
    (0.0, 0.99, True),  # 0 turns the gate off
])
def test_covered_photo_is_skipped_below_the_cap(world, ceiling, score, uploaded):
    world.set(executor.Config, "FRIGATE_SCORE_CEILING", ceiling)
    world.seed("old", frigate_score=0.6)
    world.frigate.match = ("Alice", score)
    expected = ("a", "uploaded", "http_accepted") if uploaded else ("a", "skipped", "already_covered")
    assert world.run(world.job("a")) == [expected]
    assert len(world.frigate.registered()) == uploaded
    assert ut.load_rejected_ids() == set()


def test_nothing_is_sent_when_the_faces_cannot_be_listed_right_before_uploading(world):
    world.seed("old")
    post = requests.post

    def recognize(url, **kwargs):
        world.frigate.listing_down = True
        return post(url, **kwargs)

    world.set(requests, "post", recognize)
    assert world.run(world.job("a")) == [("a", "retryable_failure", "frigate_unavailable")]
    assert world.frigate.registered() == []
    assert ut.load_uploaded_ids() == {"old"}
    assert ut.load_rejected_ids() == set()


# --- 7. Resets --------------------------------------------------------------------


@pytest.mark.parametrize("everyone", [False, True])
def test_reset_deletes_only_files_winnow_uploaded(world, everyone):
    world.frigate.faces = {"Alice": ["manual.webp"], "Bob": ["manual.webp"], "Carol": ["manual.webp"]}
    world.seed("a")
    world.seed("b", name="Bob")
    ut.mark_rejected("bad", "Alice")
    if everyone:
        ut.reset_all_people()
    else:
        ut.reset_person("Alice")
    bob = ["manual.webp"] if everyone else ["manual.webp", "b.webp"]
    assert world.frigate.faces == {"Alice": ["manual.webp"], "Bob": bob, "Carol": ["manual.webp"]}
    ut._cache.clear()
    assert ut.load_uploaded_ids() == (set() if everyone else {"b"})
    assert ut.load_rejected_ids() == set()


@pytest.mark.parametrize("reset", [ut.reset_all_people, lambda: ut.reset_person("Alice")])
def test_reset_goes_ahead_when_frigate_refuses_the_delete(world, caplog, reset):
    world.seed("a")
    world.frigate.delete_works = False
    reset()
    assert "Could not delete Frigate files for Alice" in caplog.text
    ut._cache.clear()
    assert ut.load_uploaded_ids() == set()
    assert ut.get_tracked_frigate_filenames("Alice") == set()
