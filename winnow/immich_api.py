"""Immich API client for fetching people, assets, and face data."""

import logging
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import requests
from PIL import Image

from .config import Config, get_headers
from .http import request_same_origin
from .media import MediaError, download_image
from .selection_errors import TargetEnrichmentError

logger = logging.getLogger(__name__)

MAX_PAGES = 1000  # Safety limit for pagination
PREVIEW_PATH = "thumbnail?size=preview&edited=true"


class ApiReadError(RuntimeError):
    """A required Immich read failed or returned an invalid response."""


class AssetReadError(ApiReadError):
    """Asset pagination failed; partial data is diagnostic only."""

    def __init__(self, message: str, partial_assets: list[dict], total_raw: int):
        super().__init__(message)
        self.partial_assets = partial_assets
        self.total_raw = total_raw
_MAX_ASSETS_PER_PERSON = 5000  # Stop fetching after this many — diversity pool is capped at 3000 anyway


# Oldest release whose structured search contract was checked (the flat fields are deprecated).
_STRUCTURED_SEARCH_SINCE = (3, 4, 2)
# POST /people/merge replaced the deprecated POST /people/{id}/merge.
_ORDERED_MERGE_SINCE = (3, 2, 1)


@dataclass(frozen=True)
class ImmichCapabilities:
    version: tuple[int, int, int] | None
    structured_search: bool = False
    ordered_merge: bool = False


def get_immich_capabilities(version: dict | None) -> ImmichCapabilities:
    """Validate the complete raw version DTO before enabling version-gated features."""
    if not isinstance(version, dict):
        return ImmichCapabilities(None)
    for key in ("major", "minor", "patch", "featureLevel", "prerelease"):
        if key not in version:
            return ImmichCapabilities(None)
        value = version[key]
        if key == "prerelease" and value is None:
            continue
        if type(value) is not int or value < 0:
            return ImmichCapabilities(None)
    tag = (version["major"], version["minor"], version["patch"])
    stable = version["prerelease"] is None
    return ImmichCapabilities(
        tag,
        structured_search=stable and tag >= _STRUCTURED_SEARCH_SINCE,
        ordered_merge=stable and tag >= _ORDERED_MERGE_SINCE,
    )


def discover_immich_capabilities() -> ImmichCapabilities:
    """Read the public version endpoint once; failures retain legacy behavior."""
    try:
        response = request_same_origin(
            "GET", f"{Config.IMMICH_URL}/api/server/version", origin=Config.IMMICH_URL, timeout=5,
        )
        if response.ok:
            return get_immich_capabilities(response.json())
    except Exception:
        pass
    return ImmichCapabilities(None)


@dataclass
class FaceData:
    """Pre-computed face data from Immich."""

    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    confidence: float | None
    image_width: int
    image_height: int
    face_id: str | None = None


def get_immich_version() -> tuple[int, int, int] | None:
    """Fetch Immich server version from GET /api/server/version.

    Returns (major, minor, patch) or None if unreachable or unparseable.
    """
    try:
        resp = request_same_origin("GET",
            f"{Config.IMMICH_URL}/api/server/version", origin=Config.IMMICH_URL,
            headers=get_headers(),
            timeout=5,
        )
        if resp.ok:
            data = resp.json()
            major, minor, patch = data.get("major"), data.get("minor"), data.get("patch")
            if major is None or minor is None or patch is None:
                logger.debug("Unexpected Immich version schema")
                return None
            return (int(major), int(minor), int(patch))
        return None
    except Exception:
        return None


def get_people() -> list[dict]:
    """Fetch all people from Immich using bounded pagination."""
    people = []
    seen_ids = set()
    try:
        for page in range(1, MAX_PAGES + 1):
            resp = request_same_origin("GET", f"{Config.IMMICH_URL}/api/people", origin=Config.IMMICH_URL,
                params={"page": page, "size": 500}, headers=get_headers(), timeout=10)
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, dict) or not isinstance(data.get("people"), list):
                raise ValueError("invalid people response")
            if any(
                not isinstance(p, dict) or not isinstance(p.get("id"), str) or not p["id"]
                for p in data["people"]
            ):
                raise ValueError("invalid person record")
            more = data.get("hasNextPage")
            if "hasNextPage" in data and not isinstance(more, bool):
                raise ValueError("invalid continuation")
            for person in data["people"]:
                ident = person.get("id")
                if ident is not None and ident in seen_ids:
                    raise ValueError("repeated person id")
                if ident is not None:
                    seen_ids.add(ident)
                if not person.get("isHidden"):
                    people.append(person)
            more = data.get("hasNextPage")
            if more is False or (more is None and len(data["people"]) < 500):
                return people
            if not data["people"]:
                raise ValueError("pagination made no progress")
        raise ValueError("people pagination limit exceeded")
    except Exception as e:
        logger.error("Failed to fetch people from Immich: %s", type(e).__name__)
        raise ApiReadError("Failed to fetch people") from None


def fetch_person_asset_count(person_id: str) -> int | None:
    """Return Immich's asset count for a person, or None when it cannot be read.

    /api/people no longer includes counts. Needs the person.statistics permission.
    """
    try:
        resp = request_same_origin("GET",
            f"{Config.IMMICH_URL}/api/people/{person_id}/statistics", origin=Config.IMMICH_URL,
            headers=get_headers(), timeout=10,
        )
        resp.raise_for_status()
        count = resp.json()["assets"]
        if type(count) is not int or count < 0:
            raise ValueError("invalid asset count")
        return count
    except (requests.RequestException, KeyError, TypeError, ValueError) as e:
        logger.warning("Could not read the asset count of person %s: %s", person_id, type(e).__name__)
        return None


def merge_people(survivor_id: str, merge_ids: list[str]) -> bool:
    """Merge duplicate people into survivor via Immich's merge endpoint.

    The survivor absorbs all faces and assets from the people in merge_ids,
    which are then removed from Immich. Immich answers 200 with a result per
    person, so this returns True only when every merge_id was merged.
    """
    if discover_immich_capabilities().ordered_merge:
        path, ids = "merge", [survivor_id, *merge_ids]  # the first id is the target
    else:
        path, ids = f"{survivor_id}/merge", merge_ids
    try:
        resp = request_same_origin("POST",
            f"{Config.IMMICH_URL}/api/people/{path}", origin=Config.IMMICH_URL,
            headers={**get_headers(), "Content-Type": "application/json"},
            json={"ids": ids},
            timeout=30,
        )
        resp.raise_for_status()
        merged = {result["id"] for result in resp.json() if result["success"] is True}
    except (requests.RequestException, KeyError, TypeError, ValueError) as e:
        logger.error("Failed to merge people into %s: %s", survivor_id, type(e).__name__)
        return False
    if missing := set(merge_ids) - merged:
        logger.error("Immich did not merge %s of %s people into %s", len(missing), len(merge_ids), survivor_id)
        return False
    return True


def fetch_all_assets(
    person: dict, *, cutoff: datetime | None = None, capabilities: ImmichCapabilities | None = None,
) -> tuple[list[dict], int]:
    """Fetch all assets for a person with pagination.

    Returns (assets, total_raw) where assets is the list of valid dict items
    and total_raw is the raw item count across pages that had at least one valid
    dict. All-garbage pages (every item non-dict) stop pagination and are not
    counted. total_raw describes observed items, not a server-wide total.
    Failed/malformed/interrupted reads and traversal-limit exhaustion raise
    AssetReadError; attached partial data is diagnostic only, never runnable work.
    """
    name = person.get("name", "Unknown")
    person_id = person.get("id")
    if not person_id:
        raise AssetReadError(f"Person dict missing id for {name}", [], 0)
    capabilities = discover_immich_capabilities() if capabilities is None else capabilities
    if capabilities.structured_search:
        return _fetch_structured_assets(person_id, name, cutoff)
    return _fetch_legacy_assets(person_id, name)


def fetch_tagged_asset_count(person: dict) -> int:
    """Observe bounded legacy raw count without changing candidate filters."""
    person_id = person.get("id")
    if not person_id:
        raise AssetReadError("Person dict missing id", [], 0)
    return _fetch_legacy_assets(person_id, person.get("name", "Unknown"))[1]


def _fetch_legacy_assets(person_id: str, name: str) -> tuple[list[dict], int]:
    url = f"{Config.IMMICH_URL}/api/search/metadata"
    page_size = 1000

    logger.debug("Fetching assets for %s...", name)

    assets: list[dict] = []
    total_raw = 0  # raw item count across pages that yielded at least one valid dict
    for page in range(1, MAX_PAGES + 1):
        try:
            resp = request_same_origin("POST",
                url, origin=Config.IMMICH_URL,
                json={"personIds": [person_id], "size": page_size, "page": page},
                headers=get_headers(),
                timeout=30,
            )

            if not resp.ok:
                raise AssetReadError(f"Asset request failed for {name} page {page}", assets, total_raw)

            body = resp.json()
            if not isinstance(body, dict):
                raise AssetReadError(f"Invalid asset response for {name} page {page}", assets, total_raw)
            page_assets = body.get("assets")
            # Immich ≥2.x returns {"assets": {"items": [...]}};
            # earlier versions returned {"assets": [...]} directly.
            if isinstance(page_assets, dict):
                page_assets = page_assets.get("items")
            if not isinstance(page_assets, list):
                raise AssetReadError("Invalid asset page container", assets, total_raw)

            page_count = len(page_assets)  # raw count for termination check before filtering

            # Single pass: partition valid assets from unexpected non-dict items
            valid_assets, skipped_count = [], 0
            for item in page_assets:
                if isinstance(item, dict):
                    valid_assets.append(item)
                else:
                    skipped_count += 1
            if skipped_count:
                logger.warning("%s: skipping %s non-dict item(s) in page %s", name, skipped_count, page)

            if not valid_assets:
                if page_count > 0:
                    logger.warning(
                        "%s: page %s returned %s item(s) but none were valid dicts — stopping pagination",
                        name, page, page_count,
                    )
                break

            # Count page_count (not just valid items) so that non-dict items from a
            # transient schema issue on a mixed page don't cause MIN_FACE_COUNT to
            # skip a real person. Pages where every item is a non-dict are excluded —
            # they indicate a structural problem and break above without contributing.
            total_raw += page_count
            assets.extend(valid_assets)
            logger.debug("Fetched page %s, total: %s", page, len(assets))

            if page_count < page_size or len(assets) >= _MAX_ASSETS_PER_PERSON:
                break

        except (requests.RequestException, ValueError) as e:
            logger.error("Exception fetching assets for %s (page %s): %s", name, page, type(e).__name__)
            raise AssetReadError(f"Asset pagination failed for {name} page {page}", assets, total_raw) from None
    else:
        raise AssetReadError("Asset pagination limit exceeded", assets, total_raw)

    return assets, total_raw


def _fetch_structured_assets(person_id: str, name: str, cutoff: datetime | None) -> tuple[list[dict], int]:
    filters = {
        "personIds": {"any": [person_id]}, "type": {"eq": "IMAGE"},
        "visibility": {"eq": "timeline"}, "trashedAt": {"eq": None},
    }
    if cutoff is not None:
        if cutoff.tzinfo is None or cutoff.utcoffset() is None:
            raise ValueError("cutoff must be timezone-aware")
        filters["takenAt"] = {"gt": cutoff.astimezone(timezone.utc).isoformat()}
    payload = {"size": 1000, "withExif": True, "filter": filters}
    assets: list[dict] = []
    total_raw = 0
    seen: set[str] = set()
    cursor = None
    for page in range(1, MAX_PAGES + 1):
        request_body = dict(payload)
        if cursor is not None:
            request_body["cursor"] = cursor
        try:
            response = request_same_origin(
                "POST", f"{Config.IMMICH_URL}/api/search/metadata", origin=Config.IMMICH_URL,
                json=request_body, headers=get_headers(), timeout=30,
            )
            if not response.ok:
                raise ValueError("HTTP failure")
            body = response.json()
            container = body.get("assets") if isinstance(body, dict) else None
            if not isinstance(container, dict) or not isinstance(container.get("items"), list):
                raise ValueError("invalid asset container")
            if "nextCursor" not in container:
                raise ValueError("missing cursor")
            next_cursor = container["nextCursor"]
            if next_cursor is not None and (
                not isinstance(next_cursor, str) or not next_cursor or next_cursor in seen
            ):
                raise ValueError("invalid cursor")
            items = container["items"]
            valid = [item for item in items if isinstance(item, dict)]
            if items and not valid:
                raise ValueError("invalid asset page")
            if valid:
                total_raw += len(items)
                assets.extend(valid[:_MAX_ASSETS_PER_PERSON - len(assets)])
            if len(assets) >= _MAX_ASSETS_PER_PERSON or next_cursor is None:
                return assets, total_raw
            seen.add(next_cursor)
            cursor = next_cursor
        except (requests.RequestException, ValueError, TypeError, AttributeError):
            raise AssetReadError(f"Asset pagination failed for {name} page {page}", assets, total_raw) from None
    raise AssetReadError("Asset pagination limit exceeded", assets, total_raw)


def _valid_target_geometry(bbox: tuple, width: object, height: object) -> bool:
    """Finite, non-bool, positive-area box and positive integer dimensions."""
    try:
        if not all(type(v) in (int, float) and math.isfinite(v) for v in bbox):
            return False
    except OverflowError:
        # Oversized JSON integers cannot be represented as floats.
        return False
    return (
        bbox[2] > bbox[0] and bbox[3] > bbox[1]
        and type(width) is int and width > 0
        and type(height) is int and height > 0
    )


def fetch_face_data(asset_id: str, person_id: str | None = None) -> FaceData | None:
    """Fetch pre-computed face data (bbox, confidence) from Immich.

    Queries GET /api/faces?id={asset_id} to retrieve face detection results
    that Immich already computed using InsightFace Buffalo_L.

    Args:
        asset_id: The asset to get face data for
        person_id: Optional person ID to match the specific face

    Returns:
        FaceData with bbox and confidence, or None if unavailable
    """
    try:
        resp = request_same_origin("GET",
            f"{Config.IMMICH_URL}/api/faces", origin=Config.IMMICH_URL,
            params={"id": asset_id},
            headers=get_headers(),
            timeout=10,
        )

        if not resp.ok:
            logger.debug("Face data endpoint returned %s for %s", resp.status_code, asset_id)
            return None

        faces = resp.json()
        if not isinstance(faces, list):
            if person_id is not None:
                raise TargetEnrichmentError(asset_id, person_id, "target_malformed")
            return None

        if person_id is not None:
            matches = [
                f for f in faces
                if isinstance(f, dict) and isinstance(f.get("person"), dict)
                and f["person"].get("id") == person_id
            ]
            if len(matches) > 1:
                raise TargetEnrichmentError(asset_id, person_id, "target_ambiguous")
            if not matches:
                raise TargetEnrichmentError(asset_id, person_id, "target_unavailable")
            face = matches[0]
        else:
            face = faces[0] if faces and isinstance(faces[0], dict) else None
        if face is None:
            return None

        bbox_keys = ("boundingBoxX1", "boundingBoxY1", "boundingBoxX2", "boundingBoxY2")
        if person_id is not None and not all(k in face for k in bbox_keys):
            # An exact target must never gain fabricated geometry from defaults.
            raise TargetEnrichmentError(asset_id, person_id, "target_malformed")
        bbox = tuple(face.get(k, 0) for k in bbox_keys)

        width, height = face.get("imageWidth", 0), face.get("imageHeight", 0)
        if person_id is not None and not _valid_target_geometry(bbox, width, height):
            raise TargetEnrichmentError(asset_id, person_id, "target_malformed")

        score = face.get("score")
        return FaceData(
            bbox=bbox,
            confidence=score if score is not None else face.get("confidence"),
            image_width=width,
            image_height=height,
            face_id=face.get("id"),
        )

    except requests.RequestException as e:
        logger.debug("Failed to fetch face data for %s: %s", asset_id, type(e).__name__)
        return None
    except (AttributeError, KeyError, TypeError, ValueError) as e:
        logger.debug("Failed to parse face data for %s: %s", asset_id, type(e).__name__)
        return None


def fetch_full_image(asset_id: str, timeout: int = 60) -> Image.Image | None:
    """Fetch the full-resolution image from Immich, falling back to smaller renditions.

    The /original endpoint may return HEIC or RAW files that PIL cannot open.
    Immich's converted full-size image is tried next, then the preview.
    edited=true matches /api/faces, whose boxes describe the edited image.
    """
    for path, request_timeout in (
        ("original?edited=true", timeout),
        ("thumbnail?size=fullsize&edited=true", timeout),
        (PREVIEW_PATH, 30),
    ):
        try:
            return download_image(
                f"{Config.IMMICH_URL}/api/assets/{asset_id}/{path}",
                origin=Config.IMMICH_URL, headers=get_headers(), timeout=request_timeout,
            )
        except MediaError as exc:
            logger.debug("Image representation failed for %s: %s", asset_id, exc.reason)
    return None


_UNSET = object()


def filter_recent_assets(
    assets: list[dict], years: int | None = None, *, cutoff: datetime | None | object = _UNSET,
) -> list[dict]:
    """Filter strictly after cutoff; explicit None means unbounded."""
    if cutoff is _UNSET:
        if years is None:
            years = Config.YEARS_FILTER
        cutoff = datetime.now(timezone.utc) - timedelta(days=365 * years) if years else None
    if cutoff is None:
        return list(assets)

    logger.debug("Filtering assets older than %s years (%s)", years, cutoff)

    recent, skipped, bad_timestamp = [], 0, 0
    for asset in assets:
        created_at_str = asset.get("fileCreatedAt")
        if not isinstance(created_at_str, str) or not created_at_str:
            bad_timestamp += 1
            continue

        try:
            # Handle ISO8601 with 'Z' suffix
            created_at = datetime.fromisoformat(created_at_str.replace("Z", "+00:00"))
            if created_at.tzinfo is None or created_at.utcoffset() is None:
                bad_timestamp += 1
                continue
            if created_at > cutoff:
                recent.append(asset)
            else:
                skipped += 1
        except (ValueError, TypeError):
            bad_timestamp += 1
            continue

    if bad_timestamp:
        logger.warning(
            "filter_recent_assets: %s asset(s) had missing or unparseable fileCreatedAt"
            " and were excluded from the pool.", bad_timestamp
        )
    logger.debug("Retained %s assets (filtered %s old assets).", len(recent), skipped)
    return recent

