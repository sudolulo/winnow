"""Upload reconciliation and target enrichment with local transport fakes."""

import pytest

from winnow import reconcile
from winnow.immich_api import FaceData
from winnow.selection_errors import TargetEnrichmentError


@pytest.mark.parametrize(("last_listing", "expected"), [
    (None, None),
    (["old.webp", "Alice-123.5.webp"], []),
    (["old.webp", "Alice-123.5.webp", "Alice_124.5.webp"], ["Alice_124.5.webp"]),
])
def test_only_last_listing_can_confirm_missing_upload_or_recover_it(monkeypatch, last_listing, expected):
    # A failed read is not evidence that the upload was lost, and files added
    # by hand do not prove that the registration succeeded.
    answers = iter([["old.webp"], None, ["old.webp", "Alice-123.5.webp"], last_listing])
    events: list[tuple[str, str | int]] = []

    def list_files(name: str) -> list[str] | None:
        events.append(("list", name))
        return next(answers)

    def wait(seconds: int) -> None:
        events.append(("wait", seconds))

    monkeypatch.setattr(reconcile, "get_frigate_person_files", list_files)
    monkeypatch.setattr(reconcile, "wait_or_stop", wait)
    assert reconcile.find_new_files("Alice", {"old.webp"}) == expected
    assert events == [
        ("list", "Alice"), ("wait", 1), ("list", "Alice"),
        ("wait", 2), ("list", "Alice"), ("wait", 4), ("list", "Alice"),
    ]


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
