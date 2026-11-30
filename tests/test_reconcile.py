"""Target enrichment tests; transports are replaced with local fakes."""

import pytest

from winnow import reconcile
from winnow.immich_api import FaceData
from winnow.selection_errors import TargetEnrichmentError


def test_enrich_replaces_stale_people_with_exact_target_metadata(monkeypatch):
    calls = []
    def fetch(asset_id, person_id=None):
        calls.append((asset_id, person_id))
        return FaceData((10, 20, 90, 100), None, 400, 200, face_id="face-p2")
    monkeypatch.setattr(reconcile, "fetch_face_data", fetch)
    asset = {"id": "photo", "people": [{"id": "p1", "faces": [{"id": "stale"}]}]}
    result = reconcile.enrich_asset_with_face_data(asset, {"id": "p2"})
    assert calls == [("photo", "p2")]
    assert result["people"] == [{"id": "p2", "faces": [{
        "id": "face-p2", "boundingBoxX1": 10, "boundingBoxY1": 20,
        "boundingBoxX2": 90, "boundingBoxY2": 100,
        "imageWidth": 400, "imageHeight": 200, "confidence": None,
    }]}]
    assert result["face_confidence"] is None


def test_enrich_none_is_unavailable_not_stale_metadata(monkeypatch):
    monkeypatch.setattr(reconcile, "fetch_face_data", lambda *a, **k: None)
    asset = {"id": "photo", "people": [{"id": "p1"}]}
    with pytest.raises(TargetEnrichmentError) as caught:
        reconcile.enrich_asset_with_face_data(asset, {"id": "p2"})
    assert (caught.value.asset_id, caught.value.person_id, caught.value.reason) == (
        "photo", "p2", "target_unavailable",
    )


def test_enrich_propagates_target_failure(monkeypatch):
    error = TargetEnrichmentError("photo", "p2", "target_ambiguous")
    def fetch(*args, **kwargs):
        raise error
    monkeypatch.setattr(reconcile, "fetch_face_data", fetch)
    with pytest.raises(TargetEnrichmentError) as caught:
        reconcile.enrich_asset_with_face_data({"id": "photo"}, {"id": "p2"})
    assert caught.value is error


def test_enrich_requires_person_id_without_using_legacy_fetch(monkeypatch):
    monkeypatch.setattr(reconcile, "fetch_face_data", lambda *a, **k: pytest.fail("unexpected fetch"))
    with pytest.raises(TargetEnrichmentError) as caught:
        reconcile.enrich_asset_with_face_data({"id": "photo"}, {})
    assert caught.value.reason == "target_unavailable"
