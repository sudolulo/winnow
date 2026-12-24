"""Execution phase: image processing and Frigate upload."""

import logging
import operator
import os
import shutil
import stat
import tempfile
from contextlib import ExitStack
from urllib.parse import quote

import requests
from rich import print as rprint
from rich.markup import escape
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn

from .config import Config, get_headers
from .frigate_api import (
    FrigateModelNotReady,
    _get_frigate_url,
    delete_frigate_person_files,
    get_all_frigate_person_files,
    get_face_settings,
    get_frigate_person_files,
    get_frigate_version,
    is_same_person,
    recognize_face,
)
from .frigate_api import (
    person_files as listed_person_files,
)
from .http import RunCancelled, check_stop, request_same_origin, wait_or_stop
from .identity import instance_key
from .image_processing import process_face_mode
from .immich_api import PREVIEW_PATH, fetch_full_image
from .log_config import console
from .media import MediaError, download_image
from .outcomes import (
    FAILURE,
    PERMANENT_REJECTION,
    RETRYABLE_FAILURE,
    SKIPPED,
    STAGED,
    UPLOADED,
    RunOutcome,
    display_id,
)
from .quality import blur_score_from_image
from .reconcile import enrich_asset_with_face_data, reconcile_frigate_mappings
from .selection_errors import TargetEnrichmentError, target_failure_status
from .upload_tracker import (
    REJECT_TRACKER_FILE,
    UPLOAD_TRACKER_FILE,
    begin_batch,
    flush_batch,
    get_lowest_quality_mapped_file,
    get_most_redundant_mapped_file,
    get_tracked_frigate_file_count,
    get_tracked_frigate_filenames,
    has_frigate_scores,
    mark_rejected,
    mark_uploaded,
    remove_frigate_file,
    remove_frigate_files_batch,
)

logger = logging.getLogger(__name__)


def _safe_person_dir(output_dir: str, person_name: str) -> str:
    """Return a strict single-component child, rejecting symlink components."""
    if not person_name or person_name in (".", "..") or os.sep in person_name or "\x00" in person_name:
        raise ValueError(f"Unsafe person name {person_name!r}")
    base = os.path.abspath(output_dir)
    current = os.path.sep
    for component in base.split(os.sep):
        if component:
            current = os.path.join(current, component)
            if os.path.islink(current):
                raise ValueError("Symlink in output directory")
    candidate = os.path.join(base, person_name)
    if os.path.islink(candidate):
        raise ValueError("Symlink person directory")
    return candidate


def _open_output_dir(output_dir: str, *, create: bool = False) -> int:
    """Walk from / without following symlinks; caller owns the returned fd."""
    fd = os.open(os.path.sep, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for component in os.path.abspath(output_dir).split(os.sep):
            if not component:
                continue
            if create:
                try:
                    os.mkdir(component, dir_fd=fd)
                except FileExistsError:
                    pass
            next_fd = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = next_fd
        return fd
    except BaseException:
        os.close(fd)
        raise


def _open_person_dir(output_dir: str, name: str, *, prepare: bool = False) -> int:
    """Anchor cleanup and subsequent IO to no-follow descriptors, not checked paths.

    Requires POSIX dirfd operations and symlink-resistant rmtree. Processing uses
    private scratch space, since the crop writer accepts paths and creates a .tmp
    sibling. Publishing uses exclusive creation in this anchored directory.
    """
    _safe_person_dir(output_dir, name)
    fd = _open_output_dir(output_dir, create=prepare)
    try:
        _safe_person_dir(output_dir, name)
        if prepare:
            if not shutil.rmtree.avoids_symlink_attacks:
                raise OSError("Symlink-resistant staging cleanup unavailable")
            try:
                shutil.rmtree(name, dir_fd=fd)
            except FileNotFoundError:
                pass
            os.mkdir(name, mode=0o700, dir_fd=fd)
        return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
    finally:
        os.close(fd)


def _open_crop(person_fd: int, filename: str) -> int:
    """Open only a singly-linked regular crop, never a symlink or device."""
    if not filename or filename in (".", "..") or os.sep in filename or "\x00" in filename:
        raise ValueError("Unsafe crop filename")
    fd = os.open(filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=person_fd)
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1:
            raise ValueError("Crop is not a singly-linked regular file")
        return fd
    except BaseException:
        os.close(fd)
        raise


def _preflight_identity(jobs: list[dict], frigate_url: str | None) -> None:
    """Reject invalid paired eligibility before local work or remote dispatch."""
    if not frigate_url:
        return
    instance_key(Config.IMMICH_URL, frigate_url)
    for job in jobs:
        person_id = job.get("person", {}).get("id")
        if not isinstance(person_id, str) or not person_id:
            raise ValueError("Paired eligibility requires a nonempty person ID")


def _job_person(job: dict) -> tuple:
    person = job.get("person")
    if not isinstance(person, dict):
        return None, ""
    return person.get("id"), person.get("name") or ""


def _record_setup_failure(jobs: list[dict], outcome: RunOutcome) -> None:
    for job in jobs:
        person_id, name = _job_person(job)
        outcome.person_error(person_id, "setup_failed", name=name)


def execute_jobs(jobs: list[dict]) -> RunOutcome:
    """Download and process images for all jobs; return the observed outcome.

    Builds an asset_map per job (filename → Immich asset ID) so that
    upload_to_frigate() can mark assets as uploaded after success.

    The returned outcome records ``staged`` after a crop is published and
    registered in the job map, bounded skips, and bounded failures. Ordinary
    exceptions never discard earlier progress; KeyboardInterrupt/SystemExit
    propagate. A cooperative stop (``RunCancelled``) propagates carrying the
    partial outcome; it is checked before each person and asset.
    """
    outcome = RunOutcome()
    if not jobs:
        return outcome
    try:
        _execute_jobs(jobs, outcome)
    except RunCancelled as cancelled:
        cancelled.attach(outcome)
        raise
    except Exception as exc:
        logger.error("Execution stopped early: %s", type(exc).__name__)
        outcome.run_error("execution_aborted")
    return outcome


def _execute_jobs(jobs: list[dict], outcome: RunOutcome) -> None:
    try:
        _preflight_identity(jobs, _get_frigate_url())
    except Exception:
        logger.error("Execution setup failed; no jobs processed")
        _record_setup_failure(jobs, outcome)
        return
    console.rule("[bold blue]Execution Phase")

    use_full_res = Config.USE_FULL_RESOLUTION

    # Load InsightFace app for landmark-based crop alignment.
    # The model is already resident from the diversity/embedding phase, so this
    # is just a singleton lookup — no load cost.
    insightface_app = None
    if Config.ENABLE_FACE_ALIGNMENT:
        try:
            from .embeddings import get_insightface_app

            insightface_app = get_insightface_app()
        except Exception as e:
            logger.debug("InsightFace unavailable for crop alignment: %s", e)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        grand_total = sum(j["limit"] for j in jobs)
        overall_task = progress.add_task("[green]Overall Progress", total=grand_total)

        for job in jobs:
            check_stop()
            person, assets = job["person"], job["assets"]
            name = person["name"]
            try:
                frigate_url = _get_frigate_url()
                identity = (
                    {"instance": instance_key(Config.IMMICH_URL, frigate_url), "person_id": person["id"]}
                    if frigate_url else {}
                )
            except Exception:
                logger.error("Execution setup failed for %s", name)
                outcome.person_error(person.get("id"), "setup_failed", name=name)
                continue
            person_id = person.get("id")

            job_task = progress.add_task(f"Processing {name}...", total=len(assets))
            person_fd = None
            job["asset_map"] = {}
            job["score_map"] = {}
            job["dims_map"] = {}
            try:
                try:
                    person_fd = _open_person_dir(Config.OUTPUT_DIR, name, prepare=True)
                except (ValueError, OSError) as e:
                    logger.error("Failed to prepare output dir for %s: %s", name, e)
                    outcome.person_error(person_id, "setup_failed", name=name)
                    continue
                except Exception:
                    logger.error("Failed to prepare output dir for %s", name)
                    outcome.person_error(person_id, "setup_failed", name=name)
                    continue

                # Track filename → asset_id, filename → confidence score, filename → crop dims
                asset_map: dict[str, str] = {}
                score_map: dict[str, float | None] = {}
                dims_map: dict[str, tuple[int, int]] = {}

                count = 0
                for asset in assets:
                    # Before this asset's reads and model work; the previous
                    # asset's local publication has already completed.
                    check_stop()
                    img = None
                    try:
                        if asset.get("type") == "VIDEO":
                            outcome.record(person_id, asset.get("id"), SKIPPED, "video", name=name)
                            progress.advance(job_task)
                            progress.advance(overall_task)
                            continue
                        # Enrich the asset with face bounding box data from the Immich
                        # faces API (not included in search/metadata results).
                        # A target failure is a visible skip or retryable failure:
                        # never a permanent rejection or a run abort.
                        try:
                            asset = enrich_asset_with_face_data(asset, person)
                        except TargetEnrichmentError as target_error:
                            outcome.record(
                                person_id, asset.get("id"), target_failure_status(target_error.reason),
                                target_error.reason, name=name,
                            )
                            progress.console.print(
                                f"[yellow]Skipped {display_id(asset.get('id'))}"
                                f" (target data: {target_error.reason})[/yellow]"
                            )
                            progress.advance(job_task)
                            progress.advance(overall_task)
                            continue
                        # Skip download if detection confidence already disqualifies
                        # the asset — avoids fetching a large image we'll discard.
                        conf = asset.get("face_confidence")
                        if conf is not None and conf < Config.MIN_CONFIDENCE:
                            progress.console.print(
                                f"[yellow]Skipped {display_id(asset['id'])}"
                                f" (detection confidence {conf:.2f} < {Config.MIN_CONFIDENCE})[/yellow]"
                            )
                            mark_rejected(asset["id"], person_name=name, **identity)
                            outcome.record(person_id, asset["id"], SKIPPED, "low_confidence", name=name)
                            progress.advance(job_task)
                            progress.advance(overall_task)
                            continue

                        # Use full-resolution for final output when configured
                        download_skip = None
                        if use_full_res:
                            img = fetch_full_image(asset["id"])
                            if img is None:
                                # Full-res download failed — could be a transient network
                                # error, so don't mark rejected; it will be retried next run.
                                pass
                        else:
                            try:
                                img = download_image(
                                    f"{Config.IMMICH_URL}/api/assets/{asset['id']}/{PREVIEW_PATH}",
                                    origin=Config.IMMICH_URL, headers=get_headers(), timeout=30,
                                )
                            except MediaError as exc:
                                if exc.reason == "unidentifiable":
                                    logger.warning("Invalid image data for asset %s — marking rejected", asset["id"])
                                    mark_rejected(asset["id"], person_name=name, **identity)
                                    download_skip = "invalid_image"
                                img = None

                        if img is None:
                            progress.console.print(f"[red]Failed download {display_id(asset['id'])}[/red]")
                            if download_skip is not None:
                                outcome.record(person_id, asset["id"], SKIPPED, download_skip, name=name)
                            else:
                                outcome.record(person_id, asset["id"], RETRYABLE_FAILURE, "download_failed", name=name)
                        else:
                            with tempfile.TemporaryDirectory(prefix="winnow-crop-") as scratch:
                                saved = process_face_mode(
                                    img, asset, person, scratch, count, insightface_app=insightface_app
                                )
                                if isinstance(saved, tuple):
                                    filename = f"{count}.jpg"
                                    # Exclusive creation cannot follow an injected leaf symlink.
                                    crop_fd = os.open(
                                        filename, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                                        0o600, dir_fd=person_fd,
                                    )
                                    created = None
                                    try:
                                        created = os.fstat(crop_fd)
                                        # Keep the inode held through close/flush failure and
                                        # cleanup, preventing inode reuse before comparison.
                                        with os.fdopen(crop_fd, "wb", closefd=False) as target:
                                            with open(os.path.join(scratch, filename), "rb") as source:
                                                shutil.copyfileobj(source, target)
                                    except BaseException:
                                        try:
                                            current = os.stat(filename, dir_fd=person_fd, follow_symlinks=False)
                                            if created is not None and (current.st_dev, current.st_ino) == (
                                                created.st_dev, created.st_ino
                                            ):
                                                os.unlink(filename, dir_fd=person_fd)
                                        except OSError as cleanup_error:
                                            logger.warning("Failed crop cleanup for %s: %s", filename, cleanup_error)
                                        raise
                                    finally:
                                        os.close(crop_fd)
                            if isinstance(saved, tuple):
                                filename = f"{count}.jpg"
                                asset_map[filename] = asset["id"]
                                score_map[filename] = asset.get("quality_score")
                                dims_map[filename] = saved
                                # Time-spread path: compute blur score from the downloaded
                                # image. Capped at 1440px via blur_score_from_image() so the
                                # scale matches the preview thumbnails the embedding path uses
                                # — Laplacian variance grows with resolution, making full-res
                                # and thumbnail scores incomparable if left uncapped.
                                if score_map[filename] is None:
                                    score_map[filename] = blur_score_from_image(img)

                                count += 1
                                outcome.record(person_id, asset["id"], STAGED, "crop_published", name=name)
                            else:
                                reason = saved if isinstance(saved, str) else "no usable face data"
                                progress.console.print(
                                    f"[yellow]Skipped {display_id(asset['id'])} ({escape(reason)})[/yellow]"
                                )
                                outcome.record(person_id, asset["id"], SKIPPED, "no_usable_face", name=name)
                    except Exception as e:
                        logger.error("Failed to process asset %s: %s", asset.get("id", "<unknown>"), type(e).__name__)
                        outcome.record(person_id, asset.get("id"), FAILURE, "staging_failed", name=name)
                    finally:
                        if img is not None:
                            img.close()

                    progress.advance(job_task)
                    progress.advance(overall_task)

                # Store maps on the job so upload_to_frigate can use them
                job["asset_map"] = asset_map
                job["score_map"] = score_map
                job["dims_map"] = dims_map

                # Log how many images were actually saved vs selected
                if count < len(assets):
                    logger.info("%s: saved %s/%s selected images", name, count, len(assets))
            finally:
                if person_fd is not None:
                    try:
                        os.close(person_fd)
                    except Exception:
                        outcome.person_error(person_id, "cleanup_failed", name=name)
                progress.remove_task(job_task)


# Frigate rebuilds its face model in the background after each change, re-embedding
# every library image. About 750 images took over 30 s, so allow two minutes.
_MODEL_POLL_DELAYS = (1, 2, 4, 8, 15, 30, 30, 30)


def _score_crops(crops: dict[str, str]) -> dict[str, tuple[str | None, float]]:
    """Recognize every crop before any upload, since each upload discards Frigate's model.

    Waits once, for a bounded time, if the model is still being rebuilt. If it
    never becomes ready the remaining crops stay unscored.
    """
    scores = {}
    delays = iter(_MODEL_POLL_DELAYS)
    for fname, path in crops.items():
        while True:
            check_stop()
            try:
                result = recognize_face(path, filename=fname)
            except FrigateModelNotReady:
                delay = next(delays, None)
                if delay is None:
                    logger.warning("Frigate's face model did not become ready; continuing without its scores")
                    return scores
                wait_or_stop(delay)
                continue
            if result is not None:
                scores[fname] = result
            break
    return scores


def upload_to_frigate(jobs: list[dict]) -> RunOutcome:
    """Upload processed face crops to Frigate via API with detailed logging.

    After each successful upload, records the Immich asset ID in the
    upload tracker so it is skipped on future runs.

    The returned outcome records ``uploaded`` immediately after an observed
    successful registration response, before any fallible local bookkeeping.
    That is observed HTTP acceptance, not durable remote ownership. Ordinary
    exceptions never discard earlier acceptances; KeyboardInterrupt/SystemExit
    propagate. Remote dispatch, retry and replacement order are unchanged.
    After a cooperative stop no further request (retry, recognition, delete,
    register or reconciliation read) starts; an observed response's local
    bookkeeping and the tracker flush still complete, then ``RunCancelled``
    propagates carrying the partial outcome.
    """
    outcome = RunOutcome()
    if not jobs:
        rprint("[dim]No jobs to upload.[/dim]")
        return outcome
    try:
        _upload_to_frigate(jobs, outcome)
    except RunCancelled as cancelled:
        cancelled.attach(outcome)
        raise
    except Exception as exc:
        logger.error("Upload stopped early: %s", type(exc).__name__)
        outcome.run_error("upload_aborted")
    return outcome


def _upload_to_frigate(jobs: list[dict], outcome: RunOutcome) -> None:
    frigate_url = _get_frigate_url()
    if not frigate_url:
        rprint("[yellow]⚠️  FRIGATE_URL not set, skipping upload.[/yellow]")
        # Intentional staging-only mode: staged crops are the output, never uploaded.
        for job in jobs:
            person_id, name = _job_person(job)
            for asset_id in (job.get("asset_map") or {}).values():
                outcome.record(person_id, asset_id, SKIPPED, "frigate_unconfigured", name=name)
        return

    try:
        _preflight_identity(jobs, frigate_url)
    except Exception:
        logger.error("Upload setup failed; nothing uploaded")
        _record_setup_failure(jobs, outcome)
        return
    _frigate_version = get_frigate_version()
    if _frigate_version is not None:
        try:
            parts = [int(x) for x in _frigate_version.lstrip("v").split("-")[0].split(".") if x.isdigit()]
            if len(parts) >= 2 and (parts[0], parts[1]) < (0, 16):
                rprint(
                    f"  [yellow]⚠  Frigate {_frigate_version} detected — "
                    "face training API requires v0.16+. Uploads may fail.[/yellow]"
                )
        except Exception:
            pass

    rprint("\n[bold cyan]📤 Uploading to Frigate[/bold cyan]")
    rprint(f"  Target: [dim]{frigate_url}[/dim]")

    # Build a mapping of output filenames → Immich asset IDs
    # from the asset_map stored on each job during execute_jobs()
    filename_to_asset_id: dict[str, dict[str, str]] = {}
    total_files = 0
    for job in jobs:
        name = job["person"]["name"]
        asset_map = job.get("asset_map", {})
        filename_to_asset_id[name] = asset_map
        total_files += len(asset_map)

    if total_files == 0:
        rprint("  [yellow]No images found to upload.[/yellow]")
        return

    rprint(f"  People: [bold]{len(jobs)}[/bold], Total images: [bold]{total_files}[/bold]")

    uploaded, failed = 0, 0
    max_retries = 2
    recognition_threshold = get_face_settings()[1]

    # Fetch all Frigate training files once — avoids one GET /api/faces per person.
    # Falls back to per-person calls inside the loop if this fetch fails.
    all_frigate_files = get_all_frigate_person_files()

    with ExitStack() as staging, Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        upload_task = progress.add_task("[green]Uploading to Frigate", total=total_files)

        previous_person_id = None
        for job in jobs:
            check_stop()
            try:
                staging.close()
            except Exception:
                outcome.person_error(previous_person_id, "cleanup_failed")
            name = job["person"]["name"]
            person_id = job["person"]["id"]
            previous_person_id = person_id
            identity = {"instance": instance_key(Config.IMMICH_URL, frigate_url), "person_id": person_id}
            # URL-encode the name for the API (handles spaces, special chars)
            encoded_name = quote(name, safe="")
            if " " in name:
                progress.console.print(f"  ℹ️  URL-encoded name for Frigate API: '{name}' → '{encoded_name}'")

            try:
                person_fd = _open_person_dir(Config.OUTPUT_DIR, name)
                staging.callback(os.close, person_fd)
            except (ValueError, OSError) as e:
                logger.error(str(e))
                outcome.person_error(person_id, "setup_failed", name=name)
                continue
            asset_map = filename_to_asset_id.get(name, {})
            score_map = job.get("score_map", {})
            dims_map = job.get("dims_map", {})
            person_files = sorted(asset_map.keys())

            if not person_files:
                progress.console.print(f"  [dim]⏭️  {name}: no images found[/dim]")
                continue

            progress.console.print(f"  📁 {name}: uploading {len(person_files)} image(s)...")
            person_uploaded = 0
            person_failed = 0

            # Snapshot live Frigate files for post-upload reconciliation diff only.
            # effective_count is sourced from the tracker (mapped files) so that
            # manually-added Frigate files don't consume winnow's managed quota.
            # Replacement targets also come exclusively from the tracker, so manually
            # added files are never selected for deletion — only winnow-uploaded ones.
            # LIMITATION — manual files are invisible to diversity decisions: winnow
            # can observe their effect on the Frigate score (indirectly, via recognize)
            # but cannot measure their embedding distribution directly. If a user has
            # 20 manually-added frontals and winnow has room for 20 more, winnow may
            # add more frontals because it can't see that frontals are already covered.
            # TODO(frigate-api): if Frigate exposes per-file embeddings, compute
            # diversity against the full training set (tracked + manual) rather than
            # relying solely on the Frigate score as a proxy signal.
            try:
                _snapshot = (
                    listed_person_files(all_frigate_files, name) if all_frigate_files is not None
                    else get_frigate_person_files(name)
                )
                if _snapshot is None:
                    # Frigate GET is down. The tracker only knows files winnow mapped
                    # previously — it is blind to manually-added Frigate files. Using
                    # the tracker as the baseline would make those unmapped files look
                    # like new uploads in reconcile, triggering the >target guard and
                    # silently dropping all mappings. Skip reconciliation entirely when
                    # we can't get a reliable live snapshot.
                    logger.warning(
                        "%s: Frigate API unreachable at upload start"
                        " — file mapping will be skipped for this batch", name
                    )
                    known_frigate_files_at_start: set[str] = set()
                    _skip_reconcile = True
                else:
                    known_frigate_files_at_start: set[str] = set(_snapshot)
                    _skip_reconcile = False
                    # Remove tracker mappings for files that no longer exist in Frigate
                    # (manually deleted, or cleaned up outside winnow). This corrects the
                    # effective_count so those slots are available for new uploads.
                    stale = get_tracked_frigate_filenames(name) - known_frigate_files_at_start
                    if stale:
                        remove_frigate_files_batch(name, list(stale))
                        progress.console.print(
                            f"  [dim]{name}: cleared {len(stale)} stale mapping(s)"
                            " (file(s) no longer in Frigate)[/dim]"
                        )
                effective_count = get_tracked_frigate_file_count(name)
                quality_replacement = job.get("config", {}).get("quality_replacement", False)
                if Config.ENABLE_FRIGATE_SCORES and effective_count == 0:
                    progress.console.print(
                        f"  [dim]{name}: first run — Frigate diversity scoring will apply from the next run[/dim]"
                    )
                # Snapshot whether Frigate has a model before the upload loop starts.
                # effective_count is incremented inside the loop on each successful upload,
                # so using the live value would incorrectly trigger recognize_face calls
                # mid-batch on the first run (after the first upload sets it to 1).
                has_frigate_model = effective_count > 0
                actually_uploaded: list[tuple[str, str | None]] = []
                failed_deletes: set[str] = set()
                min_quality_score_for_slot: float | None = None
                person_has_fscores: bool = has_frigate_scores(name)
            except Exception:
                # Earlier people's accepted uploads stay recorded; this person
                # is not attempted (no remote mutation has happened for it yet).
                logger.error("Upload setup failed for %s", name)
                outcome.person_error(person_id, "setup_failed", name=name)
                progress.advance(upload_task, len(person_files))
                continue

            # Tracker lock acquisition precedes any remote mutation for this person.
            # A failure skips the person (earlier acceptances stay recorded) and never
            # leaves the first tracker lock half-acquired.
            try:
                begin_batch(UPLOAD_TRACKER_FILE)
            except Exception:
                logger.error("Tracker batch unavailable for %s; not uploading", name)
                outcome.person_error(person_id, "setup_failed", name=name)
                progress.advance(upload_task, len(person_files))
                continue
            try:
                begin_batch(REJECT_TRACKER_FILE)
            except Exception:
                logger.error("Tracker batch unavailable for %s; not uploading", name)
                outcome.person_error(person_id, "setup_failed", name=name)
                try:
                    flush_batch(UPLOAD_TRACKER_FILE)
                except Exception:
                    outcome.person_error(person_id, "bookkeeping_failed", name=name)
                progress.advance(upload_task, len(person_files))
                continue
            try:
                crop_handles = staging.enter_context(ExitStack())
                # Hold every crop open so scoring, upload and retries read the same
                # inode, never a replaced staging file. /proc exposes the held inode
                # to recognize_face, which takes a path; fail closed without it.
                crops: dict[str, str] = {}
                for fname in person_files:
                    try:
                        crop_fd = _open_crop(person_fd, fname)
                        crop_handles.callback(os.close, crop_fd)
                        fpath = f"/proc/self/fd/{crop_fd}"
                        if not os.path.isfile(fpath):
                            raise OSError("Descriptor-backed crop paths unavailable")
                        crops[fname] = fpath
                    except (ValueError, OSError) as e:
                        logger.error("Unsafe staged crop %s for %s: %s", fname, name, e)
                        outcome.record(person_id, asset_map.get(fname), FAILURE, "staging_failed", name=name)
                        progress.advance(upload_task)

                recognized: dict[str, tuple[str | None, float]] = {}
                if (
                    Config.ENABLE_FRIGATE_SCORES and has_frigate_model
                    and (effective_count < Config.MAX_AUTO_IMAGES or person_has_fscores)
                ):
                    recognized = _score_crops(crops)

                for fname, fpath in crops.items():
                    check_stop()  # inside the batch: the finally below still flushes
                    # A confident match to someone else means the photo or its Immich
                    # tag is probably wrong. Not a rejection: a later run may accept it.
                    match_name, match_score = recognized.get(fname, (None, 0.0))
                    same_person = is_same_person(match_name, name)
                    if (
                        match_name and not same_person and match_name != "unknown"
                        and match_score >= recognition_threshold
                    ):
                        progress.console.print(
                            f"    [yellow]⏭  {fname}: Frigate recognizes {escape(match_name)}"
                            f" ({match_score:.2f}), not uploading as {escape(name)}"
                            f" — check asset {display_id(asset_map.get(fname))}[/yellow]"
                        )
                        outcome.record(person_id, asset_map.get(fname), SKIPPED, "matches_other_person")
                        progress.advance(upload_task)
                        continue

                    # If a previous replacement delete succeeded but that upload failed,
                    # require the next candidate to beat the deleted file's score so the
                    # freed slot isn't filled with something worse than what we removed.
                    if min_quality_score_for_slot is not None:
                        file_score = score_map.get(fname)
                        if file_score is not None and file_score < min_quality_score_for_slot:
                            progress.console.print(
                                f"    [dim]⏭  {fname}: score {file_score:.3f} < freed slot floor"
                                f" {min_quality_score_for_slot:.3f}, skipping[/dim]"
                            )
                            outcome.record(person_id, asset_map.get(fname), SKIPPED, "below_freed_slot_floor")
                            progress.advance(upload_task)
                            continue

                    at_cap = effective_count >= Config.MAX_AUTO_IMAGES

                    # Measured before this batch, so it does not reflect crops added
                    # since; the diversity selection already spreads those. A match to
                    # anyone else (or "unknown") never drives a skip or replacement.
                    pre_fscore = match_score if same_person else None

                    # Below-cap novelty gate: skip candidates already covered by the Frigate model,
                    # including conditions learned from manually-added images winnow can't track.
                    # pre_fscore is None when effective_count == 0 (no Frigate model yet),
                    # so this block never fires on the first run without an extra guard.
                    if not at_cap and pre_fscore is not None:
                        _ceiling = Config.FRIGATE_SCORE_CEILING
                        if _ceiling is None:
                            # Dynamic default: bar = most-redundant tracked file's Frigate score.
                            # Falls back to uploading freely when no tracked scores exist yet.
                            _bar = get_most_redundant_mapped_file(name)
                            _skip = _bar is not None and pre_fscore > _bar[2]
                            _bar_str = f"most redundant tracked {_bar[2]:.2f}" if _bar else ""
                        elif _ceiling == 0.0:
                            _skip = False  # explicitly disabled
                            _bar_str = ""
                        else:
                            _skip = pre_fscore > _ceiling
                            _bar_str = f"ceiling {_ceiling:.2f}"
                        if _skip:
                            progress.console.print(
                                f"    [dim]⏭  {fname}: Frigate score {pre_fscore:.2f}"
                                f" > {_bar_str}, already covered[/dim]"
                            )
                            outcome.record(person_id, asset_map.get(fname), SKIPPED, "already_covered")
                            progress.advance(upload_task)
                            continue

                    if at_cap:
                        if not quality_replacement:
                            progress.console.print(f"    [dim]⏭  {fname}: at cap, quality replacement disabled[/dim]")
                            outcome.record(person_id, asset_map.get(fname), SKIPPED, "at_cap")
                            progress.advance(upload_task)
                            continue

                        using_fscore = person_has_fscores and Config.ENABLE_FRIGATE_SCORES
                        if using_fscore:
                            candidate_score = pre_fscore
                            get_target = get_most_redundant_mapped_file
                            score_label, better_note = "frigate", " (more novel)"
                            no_score_msg = "Frigate recognize unavailable, skipping replacement"
                            is_better_than = operator.lt
                        else:
                            candidate_score = score_map.get(fname)
                            get_target = get_lowest_quality_mapped_file
                            score_label, better_note = "blur", ""
                            no_score_msg = "no quality score, skipping replacement"
                            is_better_than = operator.gt

                        if candidate_score is None:
                            progress.console.print(f"    [dim]⏭  {fname}: {no_score_msg}[/dim]")
                            outcome.record(person_id, asset_map.get(fname), SKIPPED, "no_replacement_score")
                            progress.advance(upload_task)
                            continue

                        target = get_target(name, exclude=failed_deletes)
                        not_better = target is None or not is_better_than(candidate_score, target[2])
                        if not_better:
                            target_str = f"{target[2]:.3f}" if target is not None else "N/A"
                            cmp_op = "<" if using_fscore else ">"
                            progress.console.print(
                                f"    [dim]⏭  {fname}: {score_label} {candidate_score:.3f}"
                                f" not {cmp_op} {target_str}, skipping[/dim]"
                            )
                            outcome.record(person_id, asset_map.get(fname), SKIPPED, "not_better_than_replaced")
                            progress.advance(upload_task)
                            continue

                        target_frigate_file, _target_asset_id, target_score = target
                        cmp_op = "<" if using_fscore else ">"
                        progress.console.print(
                            f"    🔄 {fname}: {score_label} {candidate_score:.3f} {cmp_op} {target_score:.3f},"
                            f" replacing {target_frigate_file}{better_note}"
                        )
                        if delete_frigate_person_files(name, [target_frigate_file]):
                            remove_frigate_file(name, target_frigate_file)
                            person_has_fscores = has_frigate_scores(name)
                            effective_count -= 1
                            min_quality_score_for_slot = None if using_fscore else target_score
                        else:
                            logger.warning(
                                "Failed to delete %s for %s, skipping replacement",
                                target_frigate_file, name,
                            )
                            failed_deletes.add(target_frigate_file)
                            outcome.record(person_id, asset_map.get(fname), FAILURE, "delete_failed")
                            progress.advance(upload_task)
                            continue

                    rejection_observed = False
                    for attempt in range(1, max_retries + 1):
                        try:
                            with open(fpath, "rb") as f:
                                resp = request_same_origin("POST",
                                    f"{frigate_url}/api/faces/{encoded_name}/register", origin=frigate_url,
                                    files={"file": (fname, f, "image/jpeg")},
                                    timeout=30,
                                )
                            if resp.status_code == 200:
                                # Observed acceptance: record before any fallible local bookkeeping.
                                accepted_id = asset_map.get(fname)
                                if accepted_id is not None:
                                    outcome.record(person_id, accepted_id, UPLOADED, "http_accepted", name=name)
                                uploaded += 1
                                person_uploaded += 1
                                effective_count += 1
                                min_quality_score_for_slot = None  # for/else rollback mirrors this pair
                                asset_id = asset_map.get(fname)
                                if asset_id:
                                    try:
                                        mark_uploaded(
                                            asset_id,
                                            person_name=name,
                                            score=score_map.get(fname),
                                            crop_dims=dims_map.get(fname),
                                            frigate_score=pre_fscore,
                                            **identity,
                                        )
                                    except Exception as tracker_exc:
                                        # Upload to Frigate succeeded — don't retry on tracker
                                        # failure or we'd upload a duplicate to Frigate.
                                        logger.error(
                                            "Tracker write failed for %s — upload succeeded"
                                            " but asset may be re-selected next run: %s",
                                            fname, tracker_exc,
                                        )
                                        outcome.record(person_id, asset_id, FAILURE, "bookkeeping_failed")
                                    else:
                                        if pre_fscore is not None:
                                            person_has_fscores = True
                                    # Always record for reconcile so the Frigate filename→asset_id
                                    # mapping is created even when the tracker write fails.
                                    # Trade-off: if mark_uploaded failed, asset_id is absent from
                                    # asset_ids and scores. Consequences: (1) re-selected next run
                                    # → Frigate duplicate; (2) excluded from quality-replacement
                                    # candidates (_pick_mapped_file requires a scores entry);
                                    # (3) counted toward MAX_AUTO_IMAGES cap (via frigate_files).
                                    # The alternative — not appending — leaves the file permanently
                                    # unmapped (reconcile never creates the frigate_files entry),
                                    # making (2) and (3) permanent. Frigate duplicate is lesser.
                                    actually_uploaded.append((fname, asset_id))

                                break
                            else:
                                if attempt < max_retries:
                                    logger.warning(
                                        f"Upload attempt {attempt}/{max_retries} for {fname}:"
                                        f" HTTP {resp.status_code}, retrying..."
                                    )
                                    continue
                                failed += 1
                                person_failed += 1
                                progress.console.print(
                                    f"    [red]✗ {fname}: HTTP {resp.status_code} (after {max_retries} attempts)[/red]"
                                )
                                full_body = resp.text
                                # Only a verdict on the photo itself is permanent. "Face recognition is
                                # not enabled" (400) and "Could not process request. Try restarting
                                # Frigate" (500) describe Frigate, so those photos are retried.
                                _is_permanent = (
                                    (resp.status_code == 400 and "no face" in full_body.lower())
                                    or resp.status_code == 422
                                )
                                if _is_permanent:
                                    outcome.record(
                                        person_id, asset_map.get(fname), PERMANENT_REJECTION, "frigate_rejected",
                                    )
                                    asset_id = asset_map.get(fname)
                                    if asset_id:
                                        # A failure here reaches the legacy handler below
                                        # unchanged; the flag keeps the observed rejection
                                        # and reports the local error separately.
                                        rejection_observed = True
                                        mark_rejected(asset_id, person_name=name, **identity)
                                else:
                                    outcome.record(person_id, asset_map.get(fname), RETRYABLE_FAILURE, "upload_failed")
                        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
                            if attempt < max_retries:
                                logger.warning(
                                    f"Upload attempt {attempt}/{max_retries} for {fname}:"
                                    f" {type(exc).__name__}, retrying..."
                                )
                                continue
                            failed += 1
                            person_failed += 1
                            label = (
                                "Connection refused"
                                if isinstance(exc, requests.exceptions.ConnectionError)
                                else "Request timed out (30s)"
                            )
                            progress.console.print(
                                f"    [red]✗ {fname}: {label} (after {max_retries} attempts)[/red]"
                            )
                            outcome.record(person_id, asset_map.get(fname), RETRYABLE_FAILURE, "upload_failed")
                        except Exception as e:
                            if attempt < max_retries:
                                logger.warning(
                                    f"Upload attempt {attempt}/{max_retries} for {fname}:"
                                    f" {type(e).__name__}, retrying..."
                                )
                                continue
                            failed += 1
                            person_failed += 1
                            progress.console.print(
                                f"    [red]✗ {fname}: {type(e).__name__} (after {max_retries} attempts)[/red]"
                            )
                            if rejection_observed:
                                outcome.record(person_id, asset_map.get(fname), FAILURE, "bookkeeping_failed")
                            else:
                                outcome.record(
                                    person_id, asset_map.get(fname), RETRYABLE_FAILURE, "upload_failed",
                                )
                    else:
                        # All retries exhausted without a successful upload.
                        # Restore the slot freed by the preceding delete so the next
                        # candidate still sees at_cap=True and must beat the replacement gate.
                        # Also clear the quality floor — the deleted file's score no longer
                        # represents any live Frigate file, and leaving it blocks the next
                        # candidate from filling the restored slot.
                        if at_cap:
                            effective_count += 1
                            min_quality_score_for_slot = None

                    progress.advance(upload_task)

                if min_quality_score_for_slot is not None:
                    logger.warning(
                        f"{name}: freed replacement slot (floor {min_quality_score_for_slot:.3f})"
                        " was not filled this run — will be available next run"
                    )

            finally:
                try:
                    flush_batch(UPLOAD_TRACKER_FILE)
                except Exception as _flush_exc:
                    logger.warning(
                        "flush_batch failed during cleanup"
                        " — batch will be recovered on next begin_batch: %s",
                        _flush_exc,
                    )
                    outcome.person_error(person_id, "bookkeeping_failed", name=name)
                try:
                    flush_batch(REJECT_TRACKER_FILE)
                except Exception as _flush_exc:
                    logger.warning(
                        "flush_batch failed during cleanup"
                        " — batch will be recovered on next begin_batch: %s",
                        _flush_exc,
                    )
                    outcome.person_error(person_id, "bookkeeping_failed", name=name)

            # Batch-map Frigate filenames to asset IDs now that all uploads are done.
            # After a stop the reconciliation reads are not started (the uploads
            # stay unmapped, as after any interrupted run).
            check_stop()
            if actually_uploaded and not _skip_reconcile:
                try:
                    reconcile_frigate_mappings(name, known_frigate_files_at_start, actually_uploaded)
                except Exception:
                    logger.error("Frigate mapping reconciliation failed for %s", name)
                    outcome.person_error(person_id, "reconcile_failed", name=name)

            # Per-person summary
            if person_failed == 0:
                progress.console.print(
                    f"  ✅ {name}: {person_uploaded}/{person_uploaded} uploaded"
                )
            else:
                progress.console.print(
                    f"  ⚠️  {name}: {person_uploaded} succeeded, {person_failed} failed"
                )

        # Release the last person's staging handles inside the boundary so a
        # close failure is reported without losing earlier outcomes.
        try:
            staging.close()
        except Exception:
            outcome.person_error(previous_person_id, "cleanup_failed")

    # Grand summary
    rprint("\n  [bold]Frigate Upload Summary:[/bold]")
    rprint(f"    ✅ Succeeded: [green]{uploaded}[/green]")
    if failed:
        rprint(f"    ❌ Failed:    [red]{failed}[/red]")
    else:
        rprint("    ❌ Failed:    0")

    if failed > 0:
        rprint("  [yellow]Check logs above for per-file error details.[/yellow]")

    if failed == total_files and total_files > 0:
        rprint("  [bold red]All uploads failed. Verify FRIGATE_URL is reachable and API is enabled.[/bold red]")
