"""Exact-target enrichment before every selection branch.

All transports, thumbnails, quality checks and embeddings are local fakes. The
face-data seam is ``reconcile.fetch_face_data`` (consumed by
``enrich_asset_with_face_data``); thumbnails use the existing injected
``fetch_fn(asset_id)`` adapter.
"""

import copy
import logging
import zlib
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from winnow import diversity, reconcile
from winnow.immich_api import FaceData
from winnow.selection_errors import SelectionReadError, TargetEnrichmentError

TARGET = "p1"
THUMB_SIZE = (200, 200)

# (selection_mode, limit, model_available, asset_count)
BRANCHES = {
    "under_limit_smart": ("smart", 10, True, 5),
    "under_limit_time": ("time", 10, True, 5),
    "time": ("time", 2, True, 5),
    "no_model": ("smart", 2, False, 5),
    "smart": ("smart", 2, True, 5),
}


def make_assets(count):
    """Time-ordered assets carrying stale, unrelated people metadata."""
    return [
        {
            "id": f"a{i:05d}",
            "type": "IMAGE",
            "fileCreatedAt": f"2020-01-01T{i:05d}",
            "people": [
                None,
                {"id": "p2", "faces": [{
                    "boundingBoxX1": 0, "boundingBoxY1": 0,
                    "boundingBoxX2": 200, "boundingBoxY2": 200,
                    "imageWidth": 200, "imageHeight": 200,
                }]},
            ],
        }
        for i in range(count)
    ]


class Harness:
    """Records face-data, thumbnail and embedding calls in one ordered trace."""

    def __init__(self, failures=None, faces=None, thumbnail=None, embed_none=False):
        self.events = []
        self.failures = failures or {}
        self.faces = faces or {}
        self.thumbnail = thumbnail
        self.embed_none = embed_none

    def fetch_face_data(self, asset_id, person_id=None):
        self.events.append(("face", asset_id, person_id))
        if asset_id in self.failures:
            reason = self.failures[asset_id]
            if reason is None:
                return None
            raise TargetEnrichmentError(asset_id, person_id, reason)
        if (asset_id, person_id) in self.faces:
            return self.faces[(asset_id, person_id)]
        return FaceData((40, 40, 120, 120), None, 200, 200, face_id=f"face-{asset_id}")

    def fetch_thumbnail(self, asset_id):
        self.events.append(("thumb", asset_id))
        if self.thumbnail is not None:
            return self.thumbnail.copy()
        return Image.new("RGB", THUMB_SIZE, (128, 128, 128))

    def get_embedding(self, img_pil, asset_id=None, *, cache_identity=None, target_box=None):
        w, h = img_pil.size
        self.events.append((
            "embed", asset_id, img_pil.size, cache_identity,
            img_pil.getpixel((0, 0)), img_pil.getpixel((w - 1, h - 1)),
        ))
        if self.embed_none:
            return None
        rng = np.random.default_rng(zlib.crc32(asset_id.encode()))
        return rng.normal(size=16)

    def of(self, kind):
        return [event for event in self.events if event[0] == kind]


def install(monkeypatch, harness, *, model=True):
    monkeypatch.setattr(reconcile, "fetch_face_data", harness.fetch_face_data)
    # Guard against a direct adapter import bypassing the shared seam above.
    monkeypatch.setattr(diversity, "fetch_face_data", harness.fetch_face_data, raising=False)
    monkeypatch.setattr(diversity, "is_embedding_available", lambda *a, **k: model)
    monkeypatch.setattr(diversity, "assess_quality", lambda *a, **k: SimpleNamespace(
        passed=True, blur_score=1.0, reason=None,
    ))
    monkeypatch.setattr(diversity, "get_embedding", harness.get_embedding)


def select(assets, mode, limit, harness, person_id=TARGET, **kwargs):
    return diversity.select_diverse_assets(
        assets, limit, "Alice", selection_mode=mode, person_id=person_id,
        fetch_fn=harness.fetch_thumbnail, **kwargs,
    )


@pytest.mark.parametrize("branch", list(BRANCHES))
def test_every_branch_enriches_exact_target_before_selection(monkeypatch, branch):
    mode, limit, model, count = BRANCHES[branch]
    assets = make_assets(count)
    ids = [a["id"] for a in assets]
    failed = {ids[0]: None, ids[1]: "target_ambiguous"}
    harness = Harness(failures=failed)
    install(monkeypatch, harness, model=model)
    diagnostics = []

    result = select(assets, mode, limit, harness, diagnostics=diagnostics)

    faces = harness.of("face")
    assert sorted(event[1] for event in faces) == ids
    assert {event[2] for event in faces} == {TARGET}
    thumb_positions = [i for i, event in enumerate(harness.events) if event[0] == "thumb"]
    if thumb_positions:
        last_face = max(i for i, event in enumerate(harness.events) if event[0] == "face")
        assert last_face < thumb_positions[0], "selection media fetched before target enrichment"
    assert not {event[1] for event in harness.of("thumb")} & set(failed)
    assert not {event[1] for event in harness.of("embed")} & set(failed)

    result_ids = [a["id"] for a in result]
    assert not set(result_ids) & set(failed)
    if branch.startswith("under_limit"):
        assert result_ids == ids[2:]
    elif branch in ("time", "no_model"):
        # Time spread runs over the validated survivors only.
        assert result_ids == [ids[2], ids[4]]
    else:
        assert len(result_ids) == limit
        assert {event[3] for event in harness.of("embed")} == {None}

    for asset in result:
        assert [p["id"] for p in asset["people"]] == [TARGET]
        face = asset["people"][0]["faces"][0]
        assert face["id"] == f"face-{asset['id']}"
        assert (face["boundingBoxX1"], face["boundingBoxY1"]) == (40, 40)
        assert asset["face_confidence"] is None

    assert all(isinstance(d, TargetEnrichmentError) for d in diagnostics)
    assert sorted((d.asset_id, d.person_id, d.reason) for d in diagnostics) == [
        (ids[0], TARGET, "target_unavailable"),
        (ids[1], TARGET, "target_ambiguous"),
    ]


@pytest.mark.parametrize("branch", list(BRANCHES))
def test_all_failed_candidates_raise_selection_read_error(monkeypatch, branch):
    mode, limit, model, count = BRANCHES[branch]
    assets = make_assets(count)
    ids = [a["id"] for a in assets]
    failures = {asset_id: (None if i % 2 else "target_malformed") for i, asset_id in enumerate(ids)}
    harness = Harness(failures=failures)
    install(monkeypatch, harness, model=model)

    with pytest.raises(SelectionReadError) as caught:
        select(assets, mode, limit, harness)

    assert sorted(d.asset_id for d in caught.value.diagnostics) == ids
    assert all(isinstance(d, TargetEnrichmentError) for d in caught.value.diagnostics)
    assert {d.reason for d in caught.value.diagnostics} == {"target_malformed", "target_unavailable"}
    assert not harness.of("thumb")
    assert not harness.of("embed")


@pytest.mark.parametrize("mode,limit", [("time", 2), ("smart", 10)])
def test_missing_person_id_is_target_failure_not_any_face(monkeypatch, mode, limit):
    assets = make_assets(3)
    harness = Harness()
    install(monkeypatch, harness)

    with pytest.raises(SelectionReadError) as caught:
        select(assets, mode, limit, harness, person_id=None)

    assert len(caught.value.diagnostics) == 3
    assert not [event for event in harness.of("face") if event[2] is None]
    assert not harness.of("embed")


def test_partial_failures_are_logged_without_caller_collector(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG, logger="winnow")
    assets = make_assets(3)
    ids = [a["id"] for a in assets]
    harness = Harness(failures={ids[1]: None})
    install(monkeypatch, harness)

    result = select(assets, "time", 10, harness)

    assert [a["id"] for a in result] == [ids[0], ids[2]]
    assert ids[1] in caplog.text
    assert "target_unavailable" in caplog.text


def test_crop_unavailable_never_embeds_whole_photo(monkeypatch):
    assets = make_assets(3)
    ids = [a["id"] for a in assets]
    # Valid, positive-area target whose thumbnail crop is too small to embed.
    tiny = FaceData((10, 10, 14, 14), None, 200, 200, face_id="face-tiny")
    harness = Harness(faces={(ids[0], TARGET): tiny})
    install(monkeypatch, harness)
    diagnostics = []

    result = select(assets, "smart", 1, harness, diagnostics=diagnostics)

    assert ids[0] not in [a["id"] for a in result]
    assert ids[0] not in [event[1] for event in harness.of("embed")]
    assert THUMB_SIZE not in [event[2] for event in harness.of("embed")]
    assert [(d.asset_id, d.reason) for d in diagnostics] == [(ids[0], "target_crop_unavailable")]


def test_no_embedding_fallback_excludes_target_failures(monkeypatch):
    assets = make_assets(5)
    ids = [a["id"] for a in assets]
    tiny = FaceData((10, 10, 14, 14), None, 200, 200, face_id="face-tiny")
    harness = Harness(failures={ids[0]: None}, faces={(ids[4], TARGET): tiny}, embed_none=True)
    install(monkeypatch, harness)
    diagnostics = []

    result = select(assets, "smart", 2, harness, diagnostics=diagnostics)

    assert [a["id"] for a in result] == [ids[1], ids[3]]
    assert THUMB_SIZE not in [event[2] for event in harness.of("embed")]
    assert sorted((d.asset_id, d.reason) for d in diagnostics) == [
        (ids[0], "target_unavailable"), (ids[4], "target_crop_unavailable"),
    ]


@pytest.mark.parametrize("branch", [*BRANCHES, "smart_failure"])
def test_every_branch_applies_the_quality_checks(monkeypatch, branch):
    mode, limit, model, count = BRANCHES.get(branch, BRANCHES["smart"])
    assets = make_assets(count)
    ids = [a["id"] for a in assets]
    # Only an unscaled 80px box passes here; the rejected photos have a 10px one.
    small = FaceData((40, 40, 50, 50), None, 200, 200, face_id="face-small")
    harness = Harness(faces={(ids[i], TARGET): small for i in (0, 2, 4)})
    install(monkeypatch, harness, model=model)
    monkeypatch.setattr(diversity, "assess_quality", lambda _img, *, face_bbox, **k: SimpleNamespace(
        passed=face_bbox[2] - face_bbox[0] > 50, blur_score=1.0, reason="small",
    ))
    if branch == "smart_failure":
        def fail(*args, **kwargs):
            raise ValueError("selection bug")

        monkeypatch.setattr(diversity, "_dedup_embeddings", fail)

    result = select(assets, mode, limit, harness)

    assert sorted(a["id"] for a in result) == [ids[1], ids[3]]


def test_fallback_after_a_selection_error_excludes_unusable_crops(monkeypatch):
    assets = make_assets(5)
    ids = [a["id"] for a in assets]
    tiny = FaceData((10, 10, 14, 14), None, 200, 200, face_id="face-tiny")
    harness = Harness(faces={(ids[0], TARGET): tiny})
    install(monkeypatch, harness)

    def fail(*args, **kwargs):
        raise ValueError("selection bug")

    monkeypatch.setattr(diversity, "_dedup_embeddings", fail)
    diagnostics = []

    result = select(assets, "smart", 2, harness, diagnostics=diagnostics)

    assert [a["id"] for a in result] == [ids[1], ids[4]]
    assert [(d.asset_id, d.reason) for d in diagnostics] == [(ids[0], "target_crop_unavailable")]


def test_unfetchable_preview_stays_eligible_without_embeddings(monkeypatch):
    """As in the smart fallback, only a failed check excludes a photo, not a failed download."""
    assets = make_assets(2)
    harness = Harness()
    install(monkeypatch, harness)
    monkeypatch.setattr(harness, "fetch_thumbnail", lambda _asset_id: None)
    assert select(assets, "time", 5, harness) == assets


def test_embedding_is_told_where_the_target_is_in_the_crop(monkeypatch):
    # An 80px box at (10, 40): the 20px margin is cut off at the photo's left edge.
    edge = FaceData((10, 40, 90, 120), None, 200, 200, face_id="face-edge")
    harness = Harness(faces={("a00000", TARGET): edge})
    install(monkeypatch, harness)
    boxes = {}

    def embed(_img, asset_id, *, target_box, **kwargs):
        boxes[asset_id] = target_box

    monkeypatch.setattr(diversity, "get_embedding", embed)
    select(make_assets(2), "smart", 1, harness)
    assert boxes == {"a00000": (10, 20, 90, 100), "a00001": (20, 20, 100, 100)}


def test_pool_cap_bounds_target_fetches_deterministically(monkeypatch):
    assets = make_assets(diversity._POOL_CAP + 5)
    traces = []
    for _ in range(2):
        harness = Harness()
        install(monkeypatch, harness)
        result = select(copy.deepcopy(assets), "time", 2, harness)
        assert len(result) == 2
        traces.append([event[1] for event in harness.of("face")])

    assert len(traces[0]) == diversity._POOL_CAP
    assert len(set(traces[0])) == diversity._POOL_CAP
    assert traces[0] == traces[1]


def _patterned_thumbnail():
    """Non-square asymmetric gradient: pixel (x, y) is (x % 256, y, 0)."""
    width, height = 320, 200
    xs = np.arange(width) % 256
    ys = np.arange(height)
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :, 0] = xs[None, :]
    arr[:, :, 1] = ys[:, None]
    return Image.fromarray(arr, "RGB")


@pytest.mark.parametrize("person_id,meta_box,expected", [
    # Detector space 640x400 scales by 0.5 to the 320x200 thumbnail; the
    # existing selector crop margin is 25% of the scaled face size.
    ("p1", (80, 80, 240, 200), ((120, 90), (20, 25, 0), (139, 114, 0))),
    ("p2", (400, 160, 560, 320), ((120, 120), (180, 60, 0), (299 % 256, 179, 0))),
])
def test_two_people_in_one_photo_embed_their_own_target_pixels(monkeypatch, person_id, meta_box, expected):
    """CONDITIONAL coordinate correspondence only.

    The fixture assumes detector and preview media share one generation; this
    is not runtime provenance, generation or accuracy proof.
    """
    faces = {
        ("shared", "p1"): FaceData((80, 80, 240, 200), None, 640, 400, face_id="face-p1"),
        ("shared", "p2"): FaceData((400, 160, 560, 320), None, 640, 400, face_id="face-p2"),
        ("other", person_id): FaceData((40, 40, 200, 200), None, 640, 400, face_id="face-other"),
    }
    assert faces[("shared", person_id)].bbox == meta_box
    harness = Harness(faces=faces, thumbnail=_patterned_thumbnail())
    install(monkeypatch, harness)
    # Stale metadata naming the other person's box must not be reused.
    other = "p2" if person_id == "p1" else "p1"
    stale = {"id": person_id, "faces": [dict(zip(
        ("boundingBoxX1", "boundingBoxY1", "boundingBoxX2", "boundingBoxY2"),
        faces[("shared", other)].bbox,
    ), imageWidth=640, imageHeight=400)]}
    assets = [
        {"id": "shared", "fileCreatedAt": "1", "people": [stale]},
        {"id": "other", "fileCreatedAt": "2"},
    ]
    diagnostics = []

    select(assets, "smart", 1, harness, person_id=person_id, diagnostics=diagnostics)

    assert diagnostics == []
    assert {event[2] for event in harness.of("face")} == {person_id}
    shared = [event for event in harness.of("embed") if event[1] == "shared"]
    assert len(shared) == 1
    size, first_pixel, last_pixel = expected
    assert shared[0][2] == size
    assert shared[0][4] == first_pixel
    assert shared[0][5] == last_pixel
    assert shared[0][3] is None
    assert (320, 200) not in [event[2] for event in harness.of("embed")]


def test_selection_errors_copy_and_keep_bounded_message():
    import pickle

    err = TargetEnrichmentError("asset-1", "person-1", "target_unavailable")
    for clone in (copy.copy(err), pickle.loads(pickle.dumps(err))):
        assert (clone.asset_id, clone.person_id, clone.reason) == ("asset-1", "person-1", "target_unavailable")
        assert str(clone) == str(err)
    agg = pickle.loads(pickle.dumps(SelectionReadError([err])))
    assert [d.reason for d in agg.diagnostics] == ["target_unavailable"]
    assert str(agg) == "No usable candidates after target enrichment failures"


def test_unexpected_lookup_error_loses_one_photo_and_leaks_nothing(monkeypatch, caplog):
    assets = make_assets(3)
    ids = [a["id"] for a in assets]
    harness = Harness()
    install(monkeypatch, harness)
    enrich = reconcile.enrich_asset_with_face_data

    def flaky(asset, person):
        if asset["id"] == ids[1]:
            raise RuntimeError("http://user:hunter2@immich.test")
        return enrich(asset, person)

    monkeypatch.setattr(reconcile, "enrich_asset_with_face_data", flaky)
    diagnostics = []
    with caplog.at_level(logging.DEBUG):
        result = select(assets, "time", 5, harness, diagnostics=diagnostics)
    assert [a["id"] for a in result] == [ids[0], ids[2]]
    assert [(d.asset_id, d.person_id, d.reason) for d in diagnostics] == [(ids[1], TARGET, "target_unavailable")]
    assert "hunter2" not in caplog.text


def test_crashing_quality_check_drops_only_that_photo(monkeypatch):
    assets = make_assets(3)
    harness = Harness()
    install(monkeypatch, harness)
    assess = diversity._assess_candidate

    def flaky(img, asset, person_id):
        if asset["id"] == assets[1]["id"]:
            raise ValueError("bad pixels")
        return assess(img, asset, person_id)

    monkeypatch.setattr(diversity, "_assess_candidate", flaky)
    result = select(assets, "time", 5, harness)
    assert [a["id"] for a in result] == [assets[0]["id"], assets[2]["id"]]
