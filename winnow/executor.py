"""Execution phase: image processing and Frigate upload."""

import logging
import operator
import os
import shutil
import stat
import tempfile
from contextlib import ExitStack
from urllib.parse import quote

import requests  # noqa: F401 — shared transport seam patched by offline tests.
from rich import print as rprint
from rich.markup import escape
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn

from . import metrics
from .config import Config, get_headers
from .frigate_api import (
    FrigateModelNotReady,
    FrigateNoFace,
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
from .reconcile import enrich_asset_with_face_data, find_new_files
from .selection_errors import TargetEnrichmentError, target_failure_status
from .upload_tracker import (
    REJECT_TRACKER_FILE,
    UPLOAD_TRACKER_FILE,
    begin_batch,
    checkpoint_batch,
    clear_superseded_files,
    flush_batch,
    get_lowest_quality_mapped_file,
    get_most_redundant_mapped_file,
    get_superseded_files,
    get_tracked_frigate_file_count,
    get_tracked_frigate_filenames,
    has_frigate_scores,
    mark_rejected,
    mark_uploaded,
    record_frigate_file,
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
        from .embeddings import get_insightface_app, using_local_embeddings

        if using_local_embeddings():
            try:
                insightface_app = get_insightface_app()
            except Exception as e:
                logger.debug("InsightFace unavailable for crop alignment: %s", e)
        else:
            logger.info(
                "Skipping local InsightFace crop alignment (EMBEDDING_BACKEND=immich-ml); "
                "using bounding-box crops with margin."
            )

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

            job_task = progress.add_task(f"Processing {escape(name)}...", total=len(assets))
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


def _score_crops(crops: dict[str, str]) -> dict[str, tuple[str | None, float] | None]:
    """Recognize every crop before any upload, since each upload discards Frigate's model.

    Waits once, for a bounded time, if the model is still being rebuilt. If it
    never becomes ready the remaining crops stay unscored and are absent from the
    result. None means Frigate finds no face in that crop.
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
                    logger.warning("Frigate's face model did not become ready; the remaining photos are not scored")
                    return scores
                wait_or_stop(delay)
                continue
            except FrigateNoFace:
                scores[fname] = None
                break
            if result is not None:
                scores[fname] = result
            break
    return scores


_ACCEPTED, _REJECTED, _FAILED = "accepted", "rejected", "failed"
_REGISTER_ATTEMPTS = 2


def _register_crop(
    frigate_url: str, name: str, fname: str, fpath: str, before: set[str],
) -> tuple[str, str | None]:
    """Upload one crop, never sending it twice while the first copy may be in Frigate.

    A timeout, disconnect or 5xx does not say whether Frigate kept the photo, so
    the person's folder is compared with ``before`` first. It is sent again only
    when that shows nothing new. A 4xx other than 429 is final.

    Returns (_ACCEPTED, the new file if a listing had to prove it, else None),
    (_REJECTED, problem) for a verdict on the photo, or (_FAILED, problem).
    """
    problem = ""
    for attempt in range(1, _REGISTER_ATTEMPTS + 1):
        try:
            with open(fpath, "rb") as f:
                resp = request_same_origin("POST",
                    f"{frigate_url}/api/faces/{quote(name, safe='')}/register", origin=frigate_url,
                    files={"file": (fname, f, "image/jpeg")},
                    timeout=30,
                )
        except Exception as exc:
            problem = type(exc).__name__
        else:
            status = resp.status_code
            if status == 200:
                return _ACCEPTED, None
            problem = f"HTTP {status}"
            if 400 <= status < 500 and status != 429:
                # Only a verdict on the photo itself is permanent. "Face recognition
                # is not enabled" (400) describes Frigate, so that photo is retried.
                permanent = status == 422 or (status == 400 and "no face" in resp.text.lower())
                return (_REJECTED if permanent else _FAILED), problem
        logger.warning("Upload attempt %s/%s for %s: %s, checking whether Frigate kept it",
                       attempt, _REGISTER_ATTEMPTS, fname, problem)
        new = find_new_files(name, before)
        if new is None or len(new) > 1:
            return _FAILED, f"{problem}; could not tell whether Frigate kept it, so not sent again"
        if new:
            return _ACCEPTED, new[0]
    return _FAILED, f"{problem} (after {_REGISTER_ATTEMPTS} attempts)"


def upload_to_frigate(jobs: list[dict]) -> RunOutcome:
    """Upload processed face crops to Frigate via API with detailed logging.

    After each accepted upload, records the Immich asset ID in the upload
    tracker so it is skipped on future runs, maps the new Frigate file to it, and
    saves both before the next upload. A replaced file is deleted only after that.

    The returned outcome records ``uploaded`` immediately after an observed
    successful registration (a response, or the new file in the person's folder
    when the response was lost), before any fallible local bookkeeping.
    That is observed HTTP acceptance, not durable remote ownership. Ordinary
    exceptions never discard earlier acceptances; KeyboardInterrupt/SystemExit
    propagate. After a cooperative stop no further request (retry, recognition,
    delete or register) starts, except one listing to map an upload that was
    already sent; its local bookkeeping and the tracker flush still complete,
    then ``RunCancelled`` propagates carrying the partial outcome.
    """
    outcome = RunOutcome()
    if not jobs:
        rprint("[dim]No jobs to upload.[/dim]")
        return outcome
    try:
        _upload_to_frigate(jobs, outcome)
        metrics.finish_queued_jobs()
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
                    f"  [yellow]⚠  Frigate {escape(_frigate_version)} detected — "
                    "face training API requires v0.16+. Uploads may fail.[/yellow]"
                )
        except Exception:
            pass

    rprint("\n[bold cyan]📤 Uploading to Frigate[/bold cyan]")
    rprint(f"  Target: [dim]{escape(frigate_url)}[/dim]")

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
    unknown_score = get_face_settings()[1]

    with ExitStack() as staging, Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        upload_task = progress.add_task("[green]Uploading to Frigate", total=total_files)

        previous_person_id = None
        for job in metrics.track_jobs(jobs):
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
                progress.console.print(f"  ℹ️  URL-encoded name for Frigate API: '{escape(name)}' → '{encoded_name}'")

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
                progress.console.print(f"  [dim]⏭️  {escape(name)}: no images found[/dim]")
                continue

            progress.console.print(f"  📁 {escape(name)}: uploading {len(person_files)} image(s)...")
            person_uploaded = 0
            person_failed = 0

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
                # Listed for each person: people uploaded earlier in this run count too.
                listing = get_all_frigate_person_files()
                if listing is None:
                    # Without a listing winnow cannot tell whose faces are enrolled, nor
                    # map an upload, which would then stay outside the cap.
                    progress.console.print(
                        f"  [yellow]⏭  {escape(name)}: Frigate's faces could not be listed[/yellow]"
                    )
                    for fname in person_files:
                        outcome.record(
                            person_id, asset_map.get(fname), RETRYABLE_FAILURE, "frigate_unavailable", name=name,
                        )
                    progress.advance(upload_task, len(person_files))
                    continue
                # Remove tracker mappings for files that no longer exist in Frigate
                # (manually deleted, or cleaned up outside winnow). This corrects the
                # effective_count so those slots are available for new uploads.
                stale = get_tracked_frigate_filenames(name) - set(listed_person_files(listing, name))
                if stale:
                    remove_frigate_files_batch(name, list(stale))
                    progress.console.print(
                        f"  [dim]{escape(name)}: cleared {len(stale)} stale mapping(s)"
                        " (file(s) no longer in Frigate)[/dim]"
                    )
                effective_count = get_tracked_frigate_file_count(name)
                quality_replacement = job.get("config", {}).get("quality_replacement", False)
                if Config.ENABLE_FRIGATE_SCORES and effective_count == 0:
                    progress.console.print(
                        f"  [dim]{escape(name)}: first run — Frigate diversity scoring will apply"
                        " from the next run[/dim]"
                    )
                person_has_fscores: bool = has_frigate_scores(name)
                may_upload = effective_count < Config.MAX_AUTO_IMAGES or quality_replacement
                # Whose photo is this? Asked whenever Frigate knows any face at all,
                # including ones added by hand, and before anything is uploaded.
                check_identity = Config.ENABLE_FRIGATE_SCORES and may_upload and any(listing.values())
                # Whether the same answer also drives novelty and replacement: only once
                # winnow has its own images there, and at the cap only against stored scores.
                scores_drive_selection = effective_count > 0 and (
                    effective_count < Config.MAX_AUTO_IMAGES or person_has_fscores
                )
                # Files added by this batch are not compared with or replaced by its later photos.
                batch_files: set[str] = set()
                # Set when a replacement could not be completed, so that repeating it
                # cannot take the person further over the cap.
                replacements_paused = False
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

                recognized = _score_crops(crops) if check_identity else {}

                # Finish replacements whose delete failed or was interrupted. After
                # scoring, because deleting discards Frigate's model.
                try:
                    superseded = get_superseded_files(name)[:max(0, effective_count - Config.MAX_AUTO_IMAGES)]
                    if superseded:
                        if delete_frigate_person_files(name, superseded):
                            remove_frigate_files_batch(name, superseded)
                            effective_count -= len(superseded)
                        else:
                            replacements_paused = True
                            outcome.person_error(person_id, "delete_failed", name=name)
                    if not replacements_paused:
                        clear_superseded_files(name)
                except Exception:
                    logger.error("Could not finish an earlier replacement for %s", name)
                    replacements_paused = True
                    outcome.person_error(person_id, "bookkeeping_failed", name=name)

                for fname, fpath in crops.items():
                    check_stop()  # inside the batch: the finally below still flushes
                    asset_id = asset_map.get(fname)
                    if check_identity and fname not in recognized:
                        progress.console.print(
                            f"    [yellow]⏭  {fname}: Frigate gave no answer about who this is,"
                            f" will try again next run[/yellow]"
                        )
                        outcome.record(person_id, asset_id, RETRYABLE_FAILURE, "identity_unverified")
                        progress.advance(upload_task)
                        continue
                    if check_identity and recognized[fname] is None:
                        # The same verdict registering it would get.
                        progress.console.print(f"    [red]✗ {fname}: Frigate finds no face in it[/red]")
                        failed += 1
                        person_failed += 1
                        outcome.record(person_id, asset_id, PERMANENT_REJECTION, "frigate_rejected")
                        try:
                            mark_rejected(asset_id, person_name=name, **identity)
                        except Exception:
                            outcome.record(person_id, asset_id, FAILURE, "bookkeeping_failed")
                        progress.advance(upload_task)
                        continue

                    # A match to someone else means the photo or its Immich tag is
                    # probably wrong. Not a rejection: a later run may accept it.
                    match_name, match_score = recognized.get(fname) or (None, 0.0)
                    same_person = is_same_person(match_name, name)
                    if (
                        match_name and not same_person and match_name != "unknown"
                        and match_score >= unknown_score
                    ):
                        progress.console.print(
                            f"    [yellow]⏭  {fname}: Frigate recognizes {escape(match_name)}"
                            f" ({match_score:.2f}), not uploading as {escape(name)}"
                            f" — check asset {display_id(asset_map.get(fname))}[/yellow]"
                        )
                        outcome.record(person_id, asset_map.get(fname), SKIPPED, "matches_other_person")
                        progress.advance(upload_task)
                        continue

                    at_cap = effective_count >= Config.MAX_AUTO_IMAGES

                    # Measured before this batch, so it does not reflect crops added
                    # since; the diversity selection already spreads those. A match to
                    # anyone else (or "unknown") never drives a skip or replacement.
                    pre_fscore = match_score if same_person and scores_drive_selection else None

                    # Below-cap novelty gate: skip candidates already covered by the Frigate model,
                    # including conditions learned from manually-added images winnow can't track.
                    # pre_fscore is None until winnow has mapped images for this person, so
                    # this block never fires on the first run.
                    if not at_cap and pre_fscore is not None:
                        _ceiling = Config.FRIGATE_SCORE_CEILING
                        if _ceiling is None:
                            # Dynamic default: bar = most-redundant tracked file's Frigate score.
                            # Falls back to uploading freely when no tracked scores exist yet.
                            _bar = get_most_redundant_mapped_file(name, exclude=batch_files)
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

                    target_frigate_file = None
                    if at_cap:
                        if not quality_replacement:
                            progress.console.print(f"    [dim]⏭  {fname}: at cap, quality replacement disabled[/dim]")
                            outcome.record(person_id, asset_map.get(fname), SKIPPED, "at_cap")
                            progress.advance(upload_task)
                            continue
                        if replacements_paused:
                            progress.console.print(
                                f"    [dim]⏭  {fname}: an earlier replacement is unfinished, skipping[/dim]"
                            )
                            outcome.record(person_id, asset_map.get(fname), SKIPPED, "replacement_paused")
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

                        target = get_target(name, exclude=batch_files)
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
                            f" replacing {escape(target_frigate_file)}{better_note}"
                        )

                    # Listed right before sending, so that a face someone adds during
                    # scoring is never mistaken for this upload.
                    before = get_frigate_person_files(name)
                    if before is None:
                        failed += 1
                        person_failed += 1
                        progress.console.print(f"    [red]✗ {fname}: Frigate's faces could not be listed[/red]")
                        outcome.record(person_id, asset_id, RETRYABLE_FAILURE, "frigate_unavailable")
                        progress.advance(upload_task)
                        continue
                    before = set(before)
                    verdict, detail = _register_crop(frigate_url, name, fname, fpath, before)
                    if verdict != _ACCEPTED:
                        failed += 1
                        person_failed += 1
                        progress.console.print(f"    [red]✗ {fname}: {detail}[/red]")
                        if verdict == _REJECTED:
                            outcome.record(person_id, asset_id, PERMANENT_REJECTION, "frigate_rejected")
                            try:
                                mark_rejected(asset_id, person_name=name, **identity)
                            except Exception:
                                outcome.record(person_id, asset_id, FAILURE, "bookkeeping_failed")
                        else:
                            outcome.record(person_id, asset_id, RETRYABLE_FAILURE, "upload_failed")
                        progress.advance(upload_task)
                        continue

                    # Accepted: record before any fallible local bookkeeping.
                    outcome.record(person_id, asset_id, UPLOADED, "http_accepted", name=name)
                    uploaded += 1
                    person_uploaded += 1
                    effective_count += 1
                    try:
                        mark_uploaded(
                            asset_id,
                            person_name=name,
                            score=score_map.get(fname),
                            crop_dims=dims_map.get(fname),
                            frigate_score=pre_fscore,
                            **identity,
                        )
                        checkpoint_batch(UPLOAD_TRACKER_FILE)
                    except Exception as tracker_exc:
                        # Never sent again now: it is in Frigate. The file is still mapped
                        # below, so it counts toward the cap even if it is selected again.
                        logger.error("Tracker write failed for %s after its upload succeeded: %s", fname, tracker_exc)
                        outcome.record(person_id, asset_id, FAILURE, "bookkeeping_failed")
                    if pre_fscore is not None:
                        person_has_fscores = True

                    # Map the new file now, so an interruption cannot leave it unknown.
                    mapped = False
                    new_files = [detail] if detail else find_new_files(name, before)
                    if new_files is not None and len(new_files) == 1:
                        batch_files.add(new_files[0])
                        try:
                            record_frigate_file(name, new_files[0], asset_id, supersedes=target_frigate_file)
                            checkpoint_batch(UPLOAD_TRACKER_FILE)
                            mapped = True
                        except Exception as tracker_exc:
                            logger.error("Could not save the Frigate file of %s: %s", fname, tracker_exc)
                            outcome.record(person_id, asset_id, FAILURE, "bookkeeping_failed")
                    else:
                        logger.warning(
                            "%s: %s new Frigate files after uploading %s, expected 1; it stays unmapped,"
                            " so winnow will not count, replace or delete it",
                            name, "unknown number of" if new_files is None else len(new_files), fname,
                        )

                    if target_frigate_file is not None:
                        # Only now that the new image is safely in place. Until the delete
                        # is confirmed the old file stays mapped and the person is one over.
                        replacements_paused = True
                        if not mapped:
                            logger.warning("%s: keeping %s, its replacement is not confirmed",
                                           name, target_frigate_file)
                        elif not delete_frigate_person_files(name, [target_frigate_file]):
                            logger.warning("%s: could not delete replaced file %s, will try again next run",
                                           name, target_frigate_file)
                            outcome.record(person_id, asset_id, FAILURE, "delete_failed")
                        else:
                            effective_count -= 1
                            try:
                                remove_frigate_file(name, target_frigate_file)
                                checkpoint_batch(UPLOAD_TRACKER_FILE)
                                replacements_paused = False
                            except Exception as tracker_exc:
                                logger.error("Could not unmap deleted file %s: %s", target_frigate_file, tracker_exc)
                                outcome.record(person_id, asset_id, FAILURE, "bookkeeping_failed")

                    progress.advance(upload_task)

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

            check_stop()

            # Per-person summary
            if person_failed == 0:
                progress.console.print(
                    f"  ✅ {escape(name)}: {person_uploaded}/{person_uploaded} uploaded"
                )
            else:
                progress.console.print(
                    f"  ⚠️  {escape(name)}: {person_uploaded} succeeded, {person_failed} failed"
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
