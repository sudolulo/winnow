"""Frigate upload post-processing: reconciliation and asset enrichment."""

import logging
import re

from .frigate_api import get_frigate_person_files
from .http import wait_or_stop
from .immich_api import fetch_face_data
from .selection_errors import TargetEnrichmentError
from .upload_tracker import record_frigate_files_batch

logger = logging.getLogger(__name__)

# Exponential back-off delays (seconds) when polling Frigate after uploads.
# Frigate processes the upload queue asynchronously, so files aren't
# immediately visible in GET /api/faces — we wait progressively longer
# rather than hammering the API.
_RECONCILE_POLL_DELAYS = (1, 2, 4, 8)

# Registering writes "{name}_{timestamp}.webp"; assigning a face in Frigate's UI
# writes "{name}-{timestamp}.webp", so those are never ours.
_ASSIGNED_IN_FRIGATE = re.compile(r"-\d+(\.\d+)?\.webp$")


def reconcile_frigate_mappings(
    person_name: str,
    known_files_before: set[str],
    uploaded: list[tuple[str, str | None]],
) -> None:
    """Map Frigate filenames to asset IDs after a batch of uploads.

    Polls until all expected new files appear in the Frigate API, then maps
    them to asset IDs by filename timestamp order (Frigate processes the
    upload queue in FIFO order, so earlier uploads get earlier timestamps).

    KNOWN LIMITATION — race condition with external uploads:
    If another client uploads a face file for this person concurrently, the
    count of new files will exceed `len(uploaded)` and we bail out entirely
    (the "> target" branch). That's safe — we never record a wrong mapping —
    but those uploads become permanently unmapped (they won't be eligible for
    quality replacement). The right fix is a Frigate API that returns the
    filename in the upload response, removing the need for any post-upload
    diffing. Until then, the external-upload guard keeps mappings correct at
    the cost of occasionally missing them when another client is active.
    """
    target = len(uploaded)
    new_files: set[str] = set()

    # Check before the first sleep so a fast Frigate response returns immediately.
    for delay in (None, *_RECONCILE_POLL_DELAYS):
        if delay is not None:
            # Legacy sleep without a stop scope; a stop wakes it and raises
            # RunCancelled so no further reconciliation read starts.
            wait_or_stop(delay)
        fresh = get_frigate_person_files(person_name)
        if fresh is None:
            logger.warning(
                "%s: Frigate API unreachable during mapping reconciliation"
                " — quality replacement won't target these files",
                person_name,
            )
            return
        new_files = {f for f in set(fresh) - known_files_before if not _ASSIGNED_IN_FRIGATE.search(f)}
        if len(new_files) >= target:
            break

    if len(new_files) == target:
        def _ts(fname: str) -> float:
            try:
                return float(fname.rsplit("_", 1)[-1].rsplit(".", 1)[0])
            except (ValueError, IndexError):
                return float("inf")

        logger.debug(
            "%s: mapping %s file(s) by filename timestamp — assumes Frigate processes"
            " uploads in FIFO order; mapping may be wrong if that ever changes",
            person_name,
            target,
        )
        mappings = {
            frigate_file: asset_id
            for (_, asset_id), frigate_file in zip(uploaded, sorted(new_files, key=lambda f: (_ts(f), f)))
            if asset_id
        }
        record_frigate_files_batch(person_name, mappings)
    elif len(new_files) > target:
        logger.warning(
            "%s: %s new Frigate files for %s uploads"
            " (external upload detected) — skipping file mapping;"
            " these files are permanently unmapped",
            person_name,
            len(new_files),
            target,
        )
    else:
        logger.warning(
            "%s: only %s of %s expected Frigate files"
            " appeared after reconciliation — mapping skipped;"
            " these files are permanently unmapped",
            person_name,
            len(new_files),
            target,
        )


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
