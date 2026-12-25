"""Finding uploaded files in Frigate, and asset enrichment."""

import re

from .frigate_api import get_frigate_person_files
from .http import stop_scope, wait_or_stop
from .immich_api import fetch_face_data
from .selection_errors import TargetEnrichmentError

# Delays (seconds) before listing a folder again when an upload is not visible yet.
# Frigate writes the file before it answers, so these mostly cover a request whose
# answer was lost, or Frigate restarting.
_LISTING_DELAYS = (1, 2, 4)

# Registering writes "{name}_{timestamp}.webp"; assigning a face in Frigate's UI
# writes "{name}-{timestamp}.webp", so those are never ours.
_ASSIGNED_IN_FRIGATE = re.compile(r"-\d+(\.\d+)?\.webp$")


def find_new_files(person_name: str, before: set[str]) -> list[str] | None:
    """Files registered for a person since ``before`` was listed.

    Frigate does not return the filename of an upload, so the caller compares
    listings: exactly one new file is the upload just sent, more than one cannot
    be told apart. Waits a bounded time for the first new file to appear.
    Returns None when the folder could not be listed at the last attempt.

    The first listing runs even after a stop: it accounts for an upload that was
    already sent, which would otherwise stay in Frigate unmapped and outside the
    cap. Waiting and listing again do stop.
    """
    with stop_scope(None):
        fresh = get_frigate_person_files(person_name)
    for delay in (*_LISTING_DELAYS, None):
        if fresh is not None:
            new = sorted(f for f in set(fresh) - before if not _ASSIGNED_IN_FRIGATE.search(f))
            if new:
                return new
        if delay is not None:
            wait_or_stop(delay)
            fresh = get_frigate_person_files(person_name)
    return None if fresh is None else []


def enrich_asset_with_face_data(asset: dict, person: dict) -> dict:
    """Enrich an asset dict with face bounding box data from the Immich faces API.

    The search/metadata endpoint does not include face bounding box data,
    so we fetch it from GET /api/faces?id={asset_id} and inject it into
    the asset's "people" field so process_face_mode can find it.

    Returns the enriched asset dict (modifies in place and returns it).
    """
    asset_id = asset["id"]
    person_id = person.get("id")
    if person_id is None:
        raise TargetEnrichmentError(asset_id, "", "target_unavailable")
    if not isinstance(person_id, str) or not person_id.strip():
        raise TargetEnrichmentError(asset_id, "", "target_malformed")

    face_data = fetch_face_data(asset_id, person_id=person_id)
    if face_data is None:
        raise TargetEnrichmentError(asset_id, person_id, "target_unavailable")

    face_info = {
        "boundingBoxX1": face_data.bbox[0],
        "boundingBoxY1": face_data.bbox[1],
        "boundingBoxX2": face_data.bbox[2],
        "boundingBoxY2": face_data.bbox[3],
        "imageWidth": face_data.image_width,
        "imageHeight": face_data.image_height,
        "confidence": face_data.confidence,
    }
    if face_data.face_id is not None:
        face_info["id"] = face_data.face_id

    # Inject into asset so process_face_mode can find it via asset["people"]
    asset["people"] = [{"id": person_id, "faces": [face_info]}]
    asset["face_confidence"] = face_data.confidence
    return asset
