"""Frigate API helpers for querying face training state."""

import logging
import math
import os

import requests  # noqa: F401 — shared transport seam patched by offline tests.
from pathvalidate import sanitize_filename

from .http import request_same_origin

logger = logging.getLogger(__name__)


class FrigateModelNotReady(Exception):
    """Frigate has no face model yet; it rebuilds one after every added or deleted face."""


class FrigateNoFace(Exception):
    """Frigate finds no face in the photo; registering it would be refused for the same reason."""


def _get_frigate_url() -> str:
    """Return normalized FRIGATE_URL with whitespace and trailing slash stripped, or '' if unset."""
    return os.environ.get("FRIGATE_URL", "").strip().rstrip("/")


def get_frigate_version() -> str | None:
    """Fetch Frigate's version string from GET /api/version.

    Returns the version string (e.g. "0.16.0-beta4") or None if FRIGATE_URL
    is unset, the endpoint is unreachable, or the response is not parseable.
    """
    frigate_url = _get_frigate_url()
    if not frigate_url:
        return None
    try:
        resp = request_same_origin("GET", f"{frigate_url}/api/version", origin=frigate_url, timeout=5)
        if resp.ok:
            return resp.text.strip().strip('"')
        return None
    except Exception:
        return None


def get_face_settings() -> tuple[bool | None, float]:
    """Return (face recognition enabled, unknown_score) from Frigate's config.

    Frigate names a match only above unknown_score, below which it answers
    "unknown". Enabled is None and the score 0.0 when they cannot be read, so
    that every match Frigate names counts. The full config can hold sensitive
    settings, so only these two values are used and nothing is logged from it.
    """
    frigate_url = _get_frigate_url()
    if not frigate_url:
        return None, 0.0
    try:
        resp = request_same_origin("GET", f"{frigate_url}/api/config", origin=frigate_url, timeout=10)
        face = resp.json()["face_recognition"] if resp.ok else {}
        enabled, threshold = face.get("enabled"), face.get("unknown_score")
    except Exception as e:
        logger.debug("Could not read Frigate face settings: %s", type(e).__name__)
        return None, 0.0
    valid = isinstance(threshold, (int, float)) and not isinstance(threshold, bool) and 0 < threshold <= 1
    return (
        enabled if isinstance(enabled, bool) else None,
        float(threshold) if valid else 0.0,
    )


def is_same_person(face_name: str | None, person_name: str) -> bool:
    """Whether a name returned by Frigate (its cleaned folder name) is this person."""
    return (face_name or "").casefold() in (person_name.casefold(), sanitize_filename(person_name).casefold())


def _get_faces_data() -> dict | None:
    """Fetch raw GET /api/faces response. Returns None if unavailable or malformed."""
    frigate_url = _get_frigate_url()
    if not frigate_url:
        return None
    try:
        resp = request_same_origin("GET", f"{frigate_url}/api/faces", origin=frigate_url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            logger.warning("Unexpected response shape from Frigate /api/faces: %s", type(data).__name__)
            return None
        return data
    except Exception as e:
        logger.warning("Could not query Frigate faces API: %s", type(e).__name__)
        return None


def get_all_frigate_person_files() -> dict[str, list[str]] | None:
    """Return {person_name: [filename, ...]} for every person in Frigate.

    Single call used to build per-person snapshots before the upload loop,
    avoiding one GET /api/faces per person.  Returns None if unavailable.
    """
    data = _get_faces_data()
    if data is None:
        return None
    # Response: {person_name: [file, ...], "train": [...], ...}
    # "train" is a flat pending list, not a person — skip it.
    # TODO(frigate-api): "train" is the only known special key as of Frigate v0.16.
    # Log unexpected non-list values so future Frigate schema additions are visible.
    result = {}
    for name, files in data.items():
        if name == "train":
            continue
        if not isinstance(name, str) or not isinstance(files, list) or any(not isinstance(f, str) for f in files):
            logger.debug("Frigate API: malformed face listing")
            return None
        result[name] = files
    return result


def get_frigate_face_counts() -> dict[str, int] | None:
    """Return {person_name: training_image_count} from Frigate's train directory.

    Returns None if FRIGATE_URL is not set or the API is unreachable, so callers
    can distinguish "API unavailable" from "person has 0 images."
    """
    all_files = get_all_frigate_person_files()
    if all_files is None:
        return None
    return {name: len(files) for name, files in all_files.items()}


def person_files(listing: dict[str, list[str]], person_name: str) -> list[str]:
    """Files for a person in a Frigate listing.

    Frigate cleans the name (trailing spaces, reserved characters) before using
    it as a folder; older versions kept it as sent, so both folders are read.
    """
    folders = dict.fromkeys((person_name, sanitize_filename(person_name)))
    return [f for folder in folders for f in listing.get(folder, [])]


def get_frigate_person_files(person_name: str) -> list[str] | None:
    """Return the list of training filenames for a person in Frigate.

    Returns None if the API is unreachable. Returns an empty list if the
    person exists but has no training images yet.
    """
    data = get_all_frigate_person_files()
    if data is None:
        return None
    return person_files(data, person_name)


def recognize_face(file_path: str, *, filename: str | None = None) -> tuple[str | None, float] | None:
    """Submit an image to Frigate's recognize endpoint.

    filename overrides multipart metadata without changing the path read; by
    default it remains the basename of file_path.

    Returns (face_name, score) where face_name is the best-matching person
    (may be "unknown" if below Frigate's confidence threshold) and score is
    the sigmoid-mapped cosine similarity (0-1) against that person's mean
    embedding.

    Returns None if FRIGATE_URL is unset, the API is unreachable, or face
    recognition is not enabled in Frigate. Raises FrigateNoFace if Frigate finds
    no face in the photo, and FrigateModelNotReady while Frigate has no face model to compare against;
    each call also advances Frigate's rebuild, so callers can retry.

    LIMITATION — mean embedding comparison: the score reflects similarity to
    the arithmetic mean of all training embeddings, not to individual ones.
    A bimodal training set (e.g. frontals + profiles) has a mean that sits
    between both clusters, making candidates from either cluster look more
    novel than they are. Winnow could add redundant frontals while the score
    suggests novelty, because the mean is pulled toward profiles.
    TODO(frigate-api): if Frigate exposes per-file embeddings via the API,
    replace mean-comparison with nearest-neighbour distance across individual
    training embeddings for accurate coverage detection.
    """
    frigate_url = _get_frigate_url()
    if not frigate_url:
        return None
    try:
        with open(file_path, "rb") as f:
            resp = request_same_origin("POST",
                f"{frigate_url}/api/faces/recognize", origin=frigate_url,
                files={"file": (os.path.basename(file_path) if filename is None else filename, f, "image/jpeg")},
                timeout=15,
            )
        data = resp.json()
        if isinstance(data, dict) and data.get("message") == "No face was recognized.":
            raise FrigateModelNotReady
        if isinstance(data, dict) and data.get("message") == "No face was detected.":
            raise FrigateNoFace
        if not resp.ok:
            return None
        if isinstance(data, dict) and data.get("success") and "score" in data:
            name = data.get("face_name")
            score = data["score"]
            if (
                (name is None or isinstance(name, str))
                and isinstance(score, (int, float))
                and not isinstance(score, bool)
                and math.isfinite(score)
                and 0 <= score <= 1
            ):
                return (name, round(float(score), 4))
        return None
    except (FrigateModelNotReady, FrigateNoFace):
        raise
    except Exception as e:
        logger.debug("Frigate recognize failed for %s: %s", file_path, type(e).__name__)
        return None


def delete_frigate_person_files(person_name: str, filenames: list[str]) -> bool:
    """Delete specific training files for a person from Frigate.

    Uses POST /api/faces/{name}/delete with body {"ids": [filename, ...]}.
    Returns True on success, False if unreachable or the request fails.
    """
    frigate_url = _get_frigate_url()
    if not frigate_url:
        return False
    if not filenames:
        return True
    from urllib.parse import quote
    encoded_name = quote(person_name, safe="")
    try:
        resp = request_same_origin("POST",
            f"{frigate_url}/api/faces/{encoded_name}/delete", origin=frigate_url,
            json={"ids": filenames},
            timeout=10,
        )
        if resp.ok:
            if sanitize_filename(person_name) != person_name:
                # Frigate reports success even if the files are in a raw-named
                # folder that its cleaned path cannot reach.
                remaining = get_frigate_person_files(person_name)
                if remaining is None or set(remaining) & set(filenames):
                    logger.warning("Frigate did not confirm deleting files for %s", person_name)
                    return False
            logger.debug("Deleted %s Frigate file(s) for %s", len(filenames), person_name)
            return True
        if resp.status_code == 404:
            # File already absent — stale tracker entry. Return True so the caller
            # removes it from the tracker and frees the slot cleanly.
            logger.warning("Frigate file(s) not found for %s (stale tracker entry?): %s", person_name, filenames)
            return True
        logger.warning("Frigate delete returned %s for %s", resp.status_code, person_name)
        return False
    except Exception as e:
        logger.warning("Failed to delete Frigate files for %s: %s", person_name, type(e).__name__)
        return False
