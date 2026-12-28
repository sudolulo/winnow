"""Interactive CLI for winnow."""

import logging
import os
import sys
import threading

from rich import print as rprint
from rich.markup import escape
from rich.prompt import Confirm

from . import __version__, metrics
from .config import Config, ConfigError, _getenv_bool, check_boolean_settings, clean_url, load_environment
from .executor import execute_jobs, upload_to_frigate
from .frigate_api import _get_frigate_url, get_face_settings
from .http import RunCancelled, check_stop, stop_scope
from .immich_api import ApiReadError, fetch_person_asset_count, get_immich_version, get_people, merge_people
from .jobs import _show_preview, auto_configure, filter_people, interactive_configure
from .log_config import console, setup_logging
from .outcomes import SKIPPED, STAGED, UPLOADED, RunOutcome, display_id
from .selection_errors import SelectionReadError, target_failure_status
from .upload_tracker import find_by_crop_dimension, get_person_summary, reset_all_people, reset_person

logger = logging.getLogger(__name__)


class PostMergeReadError(ApiReadError):
    """The people re-fetch failed after duplicate merges were applied in Immich."""


_USAGE = """winnow - Immich -> Frigate training data curator

Usage: winnow            (configured entirely through environment variables)
       winnow --help

Common variables: IMMICH_URL, API_KEY, FRIGATE_URL, OUTPUT_DIR, DATA_DIR,
STRATEGY, LIMIT, ONLY_PEOPLE, SKIP_PEOPLE, AUTO_MODE, DRY_RUN, RESET_PERSON,
MERGE_DUPLICATE_PEOPLE, TRACE_CROP_SIZE. See README.md for the full list.

Exit status: 0 clean or nothing to do (skips included); 2 some work succeeded
but failures need attention; 1 failures with no useful work, or a
configuration/read error. "uploaded" means Frigate accepted the HTTP request,
not that winnow durably owns the remote file.
"""


def _handle_trace_crop(size_str: str) -> int:
    """Print tracker records whose crop dimension matches the given pixel size."""
    try:
        size = int(size_str)
    except ValueError:
        rprint(f"[bold red]TRACE_CROP_SIZE must be an integer, got: {escape(repr(size_str))}[/bold red]")
        return 1

    immich_url = clean_url(os.environ.get("IMMICH_URL"))
    try:
        matches = find_by_crop_dimension(size)
    except Exception as exc:
        logger.error("Tracker read failed: %s", type(exc).__name__)
        rprint("[bold red]Could not read the upload tracker; nothing to trace.[/bold red]")
        return 1
    if not matches:
        rprint(f"[yellow]No crops with dimension {size}px found in tracker.[/yellow]")
        rprint("[dim]Note: crop dimensions are only recorded for uploads made after this feature was added.[/dim]")
        return 0

    rprint(f"\n[bold]Crops matching dimension {size}px:[/bold] ({len(matches)} found)\n")
    for m in matches:
        rprint(f"  [bold cyan]{escape(m['person'])}[/bold cyan]")
        rprint(f"    Dimensions:   {m['width']}×{m['height']}px")
        rprint(f"    Asset ID:     {display_id(m['asset_id'])}")
        if immich_url:
            rprint(f"    Immich URL:   {escape(immich_url)}/photos/{display_id(m['asset_id'])}")
        blur = m.get("blur_score")
        rprint(f"    Blur score:   {blur:.1f}" if blur is not None else "    Blur score:   unknown")
        fscore = m.get("frigate_score")
        rprint(f"    Frigate score: {fscore:.2f}" if fscore is not None else "    Frigate score: unknown")
        if m.get("frigate_filename"):
            rprint(f"    Frigate file: {escape(m['frigate_filename'])}")
        else:
            rprint("    Frigate file: [dim]unmapped (reconciliation race)[/dim]")
        rprint()
    return 0


def _handle_duplicate_people(
    people: list[dict], *, dry_run: bool = False, outcome: RunOutcome | None = None,
) -> list[dict]:
    """Warn about or merge Immich people that share the same name.

    Duplicates arise when Immich creates separate person records for the same
    individual (e.g. unmerged face clusters). Without handling, winnow would
    run multiple jobs for the same Frigate folder and overwrite its own output,
    leaving far fewer training images than expected.

    With MERGE_DUPLICATE_PEOPLE=false (default): prints a warning, skips the
    smaller duplicates so only the person with the most assets is processed,
    and returns a deduplicated people list.
    With MERGE_DUPLICATE_PEOPLE=true: merges each duplicate group inside
    Immich via its API (permanently combines the face records), then
    re-fetches the people list so the rest of the run sees the merged state.
    A dry run never merges: it uses the nonmutating largest-only selection.
    A failed merge is recorded on ``outcome``; a failed re-fetch after any
    applied merge raises ``PostMergeReadError``.
    """
    from collections import defaultdict

    by_name: dict[str, list[dict]] = defaultdict(list)
    for p in people:
        name = (p.get("name") or "").strip()
        if name and p.get("id"):
            by_name[name].append(p)

    duplicates = {name: ps for name, ps in by_name.items() if len(ps) > 1}
    if not duplicates:
        return people

    # Immich's people list has no counts, and "largest" decides which record survives.
    uncounted = set()
    for name, ps in duplicates.items():
        for p in ps:
            if p.get("assetCount") is None:
                count = fetch_person_asset_count(p["id"])
                if count is None:
                    uncounted.add(name)
                p["assetCount"] = count or 0

    def _smaller_duplicate_ids(groups: dict) -> set[str]:
        """IDs of all but the largest person in each duplicate group."""
        return {
            pid
            for ps in groups.values()
            for p in sorted(ps, key=lambda x: x.get("assetCount", 0), reverse=True)[1:]
            if (pid := p.get("id"))
        }

    skip_ids = _smaller_duplicate_ids(duplicates)

    def _excl(lst: list[dict]) -> list[dict]:
        return [p for p in lst if p.get("id") not in skip_ids]

    if not Config.MERGE_DUPLICATE_PEOPLE or dry_run:
        rprint("\n[bold yellow]⚠  Duplicate person names detected in Immich:[/bold yellow]")
        for name, ps in sorted(duplicates.items()):
            ordered = sorted(ps, key=lambda x: x.get("assetCount", 0), reverse=True)
            entries = ", ".join(
                f"[dim]{escape((p.get('id') or '?')[:8])}…[/dim] ({p.get('assetCount', 0)} assets)"
                for p in ordered
            )
            rprint(f"  [yellow]{escape(name)}[/yellow] → {len(ps)} people: {entries}")
            skipped = ordered[1:]
            rprint(
                f"  [dim]  Processing largest only "
                f"({ordered[0].get('assetCount', 0)} assets). "
                f"Skipping {len(skipped)} smaller duplicate(s) to avoid overwriting output.[/dim]"
            )
        if Config.MERGE_DUPLICATE_PEOPLE:
            rprint("  [yellow]Dry run: no people were merged in Immich (MERGE_DUPLICATE_PEOPLE ignored).[/yellow]\n")
        else:
            rprint(
                "  [dim]Set MERGE_DUPLICATE_PEOPLE=true to permanently merge duplicates "
                "inside Immich (keeps the person with the most assets).[/dim]\n"
            )
        # Return deduplicated list — keep only the largest per name so that
        # downstream job creation never runs two jobs for the same Frigate folder.
        return _excl(people)

    # Auto-merge: survivor = largest asset count, rest merge into it inside Immich
    merged = 0
    for name, ps in sorted(duplicates.items()):
        if name in uncounted:
            # A merge cannot be undone, so never guess which record should survive.
            rprint(f"  [red]✗ Not merging {escape(repr(name))}: its asset counts could not be read from Immich[/red]")
            if outcome is not None:
                outcome.run_error("merge_failed")
            continue
        ordered = sorted(ps, key=lambda x: x.get("assetCount", 0), reverse=True)
        survivor = ordered[0]
        survivor_id = survivor.get("id")
        merge_ids = [pid for p in ordered[1:] if (pid := p.get("id")) is not None]
        rprint(
            f"  [cyan]Merging {escape(repr(name))} inside Immich:[/cyan] keeping "
            f"[dim]{escape(survivor_id[:8])}…[/dim] ({survivor.get('assetCount', 0)} assets), "
            f"absorbing {len(merge_ids)} smaller duplicate(s)..."
        )
        if merge_people(survivor_id, merge_ids):
            rprint(f"  [green]✓ Merged {escape(repr(name))}[/green]")
            merged += 1
        else:
            rprint(f"  [red]✗ Failed to merge {escape(repr(name))}[/red]")
            if outcome is not None:
                outcome.run_error("merge_failed")

    if merged:
        rprint("  [dim]Re-fetching people after merge...[/dim]")
        try:
            fresh = get_people()
        except ApiReadError as error:
            rprint(
                f"  [bold red]Merged {merged} duplicate group(s) inside Immich, but the people"
                " re-fetch failed; nothing else was processed. Rerun to continue.[/bold red]"
            )
            raise PostMergeReadError("people re-fetch failed after merge") from error
        # Filter out the smaller duplicate from any group whose merge failed — those
        # IDs still exist in Immich and would produce two jobs for the same folder.
        # IDs from groups that merged successfully are already gone from Immich, so
        # this filter is a no-op for them.
        return _excl(fresh)

    # All merges failed — fall back to local deduplication (keep largest per name) so
    # downstream job creation never runs two jobs for the same Frigate folder.
    rprint(
        "  [yellow]All merges failed — applying local deduplication"
        " to avoid overwriting output.[/yellow]"
    )
    return _excl(people)


def _record_selection_diagnostics(outcome: RunOutcome, diagnostics, names: dict) -> None:
    """Selection-phase target failures are skips or retryable failures, never rejections."""
    for d in diagnostics:
        outcome.record(
            d.person_id, d.asset_id, target_failure_status(d.reason), d.reason, name=names.get(d.person_id, ""),
        )


def _report_outcome(outcome: RunOutcome) -> None:
    """Print a bounded summary: counts, skip reasons and every retained failure."""
    assets = outcome.assets()
    uploaded = {(o.person_id, o.asset_id) for o in assets if o.status == UPLOADED}
    staged = {(o.person_id, o.asset_id) for o in assets if o.status == STAGED}
    skips: dict[str, int] = {}
    for o in assets:
        if o.status == SKIPPED:
            skips[o.reason] = skips.get(o.reason, 0) + 1
    if uploaded or staged or skips:
        rprint(
            f"\n[bold]Outcome:[/bold] {len(uploaded)} uploaded (Frigate HTTP acceptance observed),"
            f" {len(staged)} staged locally"
        )
        if skips:
            rprint("  Skipped: " + ", ".join(f"{reason} x{count}" for reason, count in sorted(skips.items())))

    lines = []
    for person_id, asset_id, reason in outcome.error_entries():
        if person_id is None:
            lines.append(f"  run: {reason}")
        elif asset_id is None:
            lines.append(f"  person {display_id(person_id)}: {reason}")
        else:
            lines.append(f"  asset {display_id(asset_id)} (person {display_id(person_id)}): {reason}")
    if lines:
        rprint(
            f"\n[bold yellow]{len(lines)} failure(s) need attention"
            " (target-data and upload failures are retryable, not rejected):[/bold yellow]"
        )
        for line in lines:
            rprint(line)


_UNSUPPORTED_VARS = [
    "ENABLE_FRIGATE_SCORES",
    "FRIGATE_SCORE_CEILING",
    "MIN_FACE_WIDTH",
    "FACE_MARGIN",
    "ENABLE_FACE_ALIGNMENT",
    "USE_FULL_RESOLUTION",
    "MIN_CONFIDENCE",
    "BLUR_THRESHOLD",
]


def run_once(*, stop: threading.Event | None = None) -> RunOutcome:
    """One complete run; returns the observed outcome.

    Ordinary exceptions become bounded run errors (never a clean empty run);
    KeyboardInterrupt and SystemExit propagate. ``stop`` is a cooperative
    token scoped to this run: once set, no further remote request or next
    person/asset/model step starts, the partial outcome is kept and a
    ``cancelled`` run error is recorded. An in-flight request is not
    interrupted.
    """
    outcome = RunOutcome()
    load_environment()
    try:
        with stop_scope(stop):
            check_stop()
            _run(outcome)
    except RunCancelled as cancelled:
        outcome.merge(cancelled.outcome)
        outcome.run_error("cancelled")
        rprint("[bold yellow]Stop requested; no further remote requests were started.[/bold yellow]")
    except ConfigError as error:
        rprint(f"[bold red]Configuration Error:[/bold red] {escape(str(error))}")
        outcome.run_error("config_invalid")
    except PostMergeReadError:
        outcome.run_error("people_refetch_failed")
    except ApiReadError:
        rprint("[bold red]Required Immich read failed; no partial read will be processed.[/bold red]")
        outcome.run_error("immich_read_failed")
    except Exception as exc:
        logger.error("Run failed: %s", type(exc).__name__)
        logger.debug("Run failure detail", exc_info=True)
        rprint("[bold red]Run failed before completion; see logs for the error type.[/bold red]")
        outcome.run_error("run_failed")
    finally:
        metrics.jobs_queued(0)  # a stopped or failed run leaves nothing queued
    _report_outcome(outcome)
    return outcome


def _run(outcome: RunOutcome) -> None:
    check_boolean_settings()
    console.print(f"""
    [bold blue]winnow[/bold blue] [dim]v{__version__}[/dim]
    [dim]Immich -> Frigate Training Data Curator[/dim]
        """)

    _FALSY = {"", "false", "0", "no", "n", "off"}
    set_unsupported = [v for v in _UNSUPPORTED_VARS if os.environ.get(v, "").strip().lower() not in _FALSY]
    if set_unsupported:
        console.print(
            f"[bold yellow]⚠  Advanced tuning vars set: "
            f"{', '.join(set_unsupported)}[/bold yellow]"
        )
        console.print(
            "[dim]  These defaults are calibrated for Frigate's ArcFace requirements. "
            "Image quality issues caused by non-default values will not be investigated.[/dim]\n"
        )

    # Auto mode when no TTY (Docker, cron, pipes) — the primary use case.
    # A TTY means local interactive use; AUTO_MODE=true overrides that for scripting.
    auto_mode = not sys.stdin.isatty() or _getenv_bool("AUTO_MODE", False)
    # Evaluated before any reset, merge, count refresh, staging or upload.
    dry_run = _getenv_bool("DRY_RUN", False)

    # Prompting (and saving the prompted URL) needs an interactive, mutating run.
    if not auto_mode and not dry_run:
        Config.interactive_setup()

    try:
        Config.validate()
    except ValueError as e:
        rprint(f"[bold red]Configuration Error:[/bold red] {escape(str(e))}")
        outcome.run_error("config_invalid")
        return

    rprint(f"Server: [dim]{escape(str(Config.IMMICH_URL))}[/dim]")
    rprint(f"Output: [dim]{escape(str(Config.OUTPUT_DIR))}[/dim]")

    if dry_run:
        rprint(
            "[bold yellow]DRY RUN — no tracker resets, Immich merges, count updates, staging"
            " or uploads. Selection previews still read Immich and may download bounded"
            " preview images (and compute embeddings only with an already-loaded model).[/bold yellow]"
        )

    if get_face_settings()[0] is False:
        rprint("[bold red]Face recognition is turned off in Frigate, so it cannot accept faces.[/bold red]")
        if not dry_run:
            outcome.run_error("frigate_face_recognition_off")
            return

    if not dry_run:
        _run_validated(outcome, auto_mode=auto_mode, dry_run=False)
        return
    # Dry run: no embedding-cache writes for the whole run; ordinary defaults restored.
    previous_cache = Config.ENABLE_CACHE
    Config.ENABLE_CACHE = False
    try:
        _run_validated(outcome, auto_mode=auto_mode, dry_run=True)
    finally:
        Config.ENABLE_CACHE = previous_cache


def _run_validated(outcome: RunOutcome, *, auto_mode: bool, dry_run: bool) -> None:
    # Handle RESET_PERSON before anything else.
    # RESET_PERSON=* resets every tracked person; any other value resets
    # that specific person by name.
    reset_person_name = os.environ.get("RESET_PERSON", "").strip()
    if reset_person_name and dry_run:
        rprint(f"[yellow]Dry run: RESET_PERSON={escape(reset_person_name)} ignored; no tracking data reset.[/yellow]")
    elif reset_person_name:
        if reset_person_name == "*":
            names = list(get_person_summary().keys())
            if "*" in names:
                rprint(
                    "[yellow]Note: a person literally named '*' exists in the tracker "
                    "and will be reset along with everyone else.[/yellow]"
                )
            if names:
                reset_all_people()
                rprint(f"[bold yellow]Reset tracking data for all {len(names)} people.[/bold yellow]")
            else:
                rprint("[dim]No tracking data to reset.[/dim]")
        else:
            reset_person(reset_person_name)
            rprint(f"[bold yellow]Reset tracking data for: {escape(reset_person_name)}[/bold yellow]")

    # Show per-person tracker summary if data exists
    summary = get_person_summary()
    if summary:
        rprint("\n[dim]Tracker summary:[/dim]")
        for person_name, counts in summary.items():
            frigate_part = (
                f", {counts['frigate_count']} in Frigate"
                if counts.get("frigate_count") is not None
                else ""
            )
            rprint(
                f"  [dim]{escape(person_name)}: {counts['uploaded']} uploaded,"
                f" {counts['rejected']} rejected{frigate_part}[/dim]"
            )

    _immich_version = get_immich_version()
    if _immich_version is not None and _immich_version < (1, 106, 0):
        rprint(
            f"  [yellow]⚠  Immich {'.'.join(str(x) for x in _immich_version)} detected — "
            "winnow requires v1.106+. Some features may not work.[/yellow]"
        )

    people = get_people()
    if summary and not any((p.get("name") or "").strip() for p in people):
        # Immich drops names when its face data is rebuilt; that must not look like a clean run.
        rprint(
            "[bold red]Immich has no named people, but winnow has handled named people before. "
            "Its face data may have been reset; name the people again in Immich.[/bold red]"
        )
        outcome.run_error("no_named_people")
        return
    if not people:
        rprint("[dim]No people returned by Immich.[/dim]")
        return

    # Merges are permanent, so excluded people must never reach them. The merge
    # path re-reads everyone from Immich, so its result is filtered again.
    people = filter_people(people)
    if not people:
        rprint("[yellow]No people match ONLY_PEOPLE and SKIP_PEOPLE.[/yellow]")
        return
    people = filter_people(_handle_duplicate_people(people, dry_run=dry_run, outcome=outcome))
    if not people:
        rprint("[dim]No people remain after duplicate handling.[/dim]")
        return
    names = {p.get("id"): p.get("name") or "" for p in people}

    try:
        if auto_mode:
            jobs = auto_configure(people, dry_run=dry_run)
        else:
            rprint("[bold cyan]Interactive mode — set AUTO_MODE=true to skip prompts[/bold cyan]")
            jobs = interactive_configure(people, dry_run=dry_run)
    except SelectionReadError as error:
        _record_selection_diagnostics(outcome, error.diagnostics, names)
        rprint("[bold red]No usable images after target enrichment failures.[/bold red]")
        return

    for job in jobs:
        _record_selection_diagnostics(outcome, job.get("selection_diagnostics", ()), names)
    check_stop()

    if not jobs:
        rprint("[yellow]No jobs configured.[/yellow]")
        return

    _show_preview(jobs)
    if dry_run:
        rprint("\n[bold yellow]Dry run complete — skipping staging and upload.[/bold yellow]")
        return
    if auto_mode or Confirm.ask(f"Ready to process {sum(j['limit'] for j in jobs)} images?"):
        check_stop()
        metrics.jobs_queued(len(jobs))
        outcome.merge(execute_jobs(jobs))
        check_stop()
        outcome.merge(upload_to_frigate(jobs))
        if outcome.has_errors:
            rprint("\n[bold yellow]Finished with failures — see below.[/bold yellow]")
        else:
            rprint("\n[bold green]Done! Happy Training.[/bold green]")


def main() -> int:
    """Entry point for the winnow CLI; returns the process exit status."""
    if any(arg in ("-h", "--help") for arg in sys.argv[1:]):
        print(_USAGE)
        return 0
    try:
        # .env must be loaded before any mode decision below or in run_once().
        load_environment()
        verbose = _getenv_bool("VERBOSE", False)
        # Trace mode reads only the local tracker: no secret setup or service calls.
        trace_size = os.environ.get("TRACE_CROP_SIZE", "").strip()
        # Read-only modes never create or append a log file.
        setup_logging(verbose=verbose, file_output=not (trace_size or _getenv_bool("DRY_RUN", False)))
        if trace_size:
            return _handle_trace_crop(trace_size)

        outcome = run_once()
        # Staging is the intended output only when no Frigate URL is configured;
        # otherwise a staged crop alone is not completion.
        return outcome.exit_code(upload_required=bool(_get_frigate_url()))
    except ConfigError as error:
        rprint(f"[bold red]Configuration Error:[/bold red] {escape(str(error))}")
        return 1
    except KeyboardInterrupt:
        rprint("\n[bold red]Aborted by user.[/bold red]")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
