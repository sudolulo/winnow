"""Configuration phase: strategy selection and job building."""

import logging
import os
from datetime import datetime, timedelta, timezone

from rich import print as rprint
from rich.markup import escape
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.table import Table

from .config import Config, _getenv_bool, _getenv_int, _getenv_optional_int
from .diversity import select_diverse_assets
from .embeddings import is_embedding_available, is_embedding_loaded, load_embedding_model, using_local_embeddings
from .frigate_api import _get_frigate_url, get_frigate_face_counts
from .http import check_stop
from .identity import instance_key
from .immich_api import (
    discover_immich_capabilities,
    fetch_all_assets,
    fetch_tagged_asset_count,
    filter_recent_assets,
)
from .log_config import console
from .selection_errors import SelectionReadError, TargetEnrichmentError
from .upload_tracker import filter_already_uploaded, get_person_summary, update_frigate_counts

logger = logging.getLogger(__name__)

# Strategy presets: (limit, mode_name)
STRATEGY_PRESETS = {
    "1": ("auto", "Adaptive Diversity"),
    "2": (30, "Standard (30)"),
    "3": (100, "Broad (100)"),
}


def _get_strategy_choice(has_embedding: bool) -> tuple[int | str, str]:
    """Prompt user for training strategy and return (limit, selection_mode)."""
    if has_embedding:
        rprint("  [bold]1.[/bold] Adaptive Diversity [green][Recommended][/green]")
        rprint("     [dim]• Dynamically selects images until redundancy starts[/dim]")
        rprint("  [bold]2.[/bold] Standard (30 images)")
        rprint("  [bold]3.[/bold] Broad (100 images)")
        rprint("  [bold]4.[/bold] Custom Count")
        rprint("  [bold]5.[/bold] Skip")

        choice = Prompt.ask("Choice", choices=["1", "2", "3", "4", "5"], default="1")

        if choice == "5":
            return 0, "skip"
        if choice == "4":
            limit = IntPrompt.ask("Enter number of images", default=30)
            mode = "smart" if Confirm.ask("Use Smart Diversity?", default=True) else "time"
            return limit, mode
        if choice in STRATEGY_PRESETS:
            return STRATEGY_PRESETS[choice][0], "smart"
        return 30, "smart"

    # Fallback when embedding model not available
    rprint("  [yellow]Note: InsightFace not available. Using Time Spread.[/yellow]")
    rprint("  [bold]1.[/bold] Standard (30 images) [green][Recommended][/green]")
    rprint("  [bold]2.[/bold] Broad (100 images)")
    rprint("  [bold]3.[/bold] Custom Count")
    rprint("  [bold]4.[/bold] Skip")

    choice = Prompt.ask("Choice", choices=["1", "2", "3", "4"], default="1")
    if choice == "4":
        return 0, "skip"
    if choice == "3":
        return IntPrompt.ask("Enter number of images", default=30), "time"
    return {"1": 30, "2": 100}.get(choice, 30), "time"


def _resolve_strategy(strategy: str, has_embedding: bool) -> tuple[int | str, str]:
    """Resolve env var strategy to (limit, selection_mode) without prompts."""
    if strategy == "skip":
        return 0, "skip"
    if not has_embedding:
        limit = _getenv_int("LIMIT", 30)
        if limit <= 0:
            logger.warning("LIMIT=%s is invalid — ignoring and using default 30", limit)
            limit = 30
        return limit, "time"

    custom_limit = _getenv_optional_int("LIMIT")
    if custom_limit is not None:
        if custom_limit > 0:
            return custom_limit, "smart"
        logger.warning("LIMIT=%s is invalid — ignoring and using auto strategy", custom_limit)

    strategy_map = {
        "adaptive": ("auto", "smart"),
        "auto": ("auto", "smart"),  # legacy alias for adaptive
        "standard": (30, "smart"),
        "broad": (100, "smart"),
    }
    result = strategy_map.get(strategy)
    if result is None:
        logger.warning("Unrecognised STRATEGY=%r — falling back to auto", strategy)
        return ("auto", "smart")
    return result


def _embedding_for_selection(dry_run: bool) -> bool:
    """Whether smart selection may run; a dry run never initializes the model.

    A dry run reuses only an already-resident model. Otherwise it previews the
    existing non-embedding (time-spread) fallback and says so.
    """
    if not dry_run:
        return is_embedding_available()
    if is_embedding_loaded():
        return True
    if is_embedding_available():
        rprint(
            "  [yellow]Dry run: smart preview unavailable because the face model is not"
            " already loaded; previewing time-spread selection instead (no model download"
            " or initialization).[/yellow]"
        )
    return False


def _perform_selection(
    assets: list,
    limit: int | str,
    name: str,
    selection_mode: str,
    person_id: str | None = None,
    *,
    diagnostics: list[TargetEnrichmentError] | None = None,
) -> list:
    """Run diversity selection with progress display.

    Per-asset target failures are appended to the caller-owned ``diagnostics``.
    """
    if selection_mode == "smart":
        backend_label = "InsightFace" if using_local_embeddings() else "Immich ML (remote)"
        rprint(f"\n[cyan]Using {backend_label} (face embeddings) for diversity analysis...[/cyan]")

        check_stop()  # no model load after a stop
        load_embedding_model()

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(f"[cyan]Computing embeddings for {len(assets)} images...", total=None)
            selected = select_diverse_assets(
                assets,
                limit,
                name,
                selection_mode=selection_mode,
                person_id=person_id,
                progress_callback=lambda c, t: progress.update(task, completed=c, total=t),
                diagnostics=diagnostics,
            )

        label = f"Auto-diversity selected {len(selected)}" if limit == "auto" else f"Selected {len(selected)}"
        rprint(f"  [green]{label} diverse images.[/green]")
        return selected

    rprint(f"\n[cyan]Using time-spread selection for {limit} images...[/cyan]")
    with console.status(f"[bold]Selecting {limit} images evenly distributed over time...[/bold]"):
        selected = select_diverse_assets(
            assets, limit, name, selection_mode="time", person_id=person_id, diagnostics=diagnostics,
        )
    rprint(f"  [green]Selected {len(selected)} images using time spread.[/green]")
    return selected


def _build_job(
    person: dict,
    assets: list,
    limit: int | str,
    selection_mode: str,
    quality_replacement: bool = False,
) -> dict | None:
    """Select from pre-filtered assets and build a job dict. No terminal I/O.

    The job keeps its per-asset target failures in ``selection_diagnostics``.
    Raises ``SelectionReadError`` when target failures leave nothing selected.
    """
    if not assets:
        return None
    name = person["name"]
    diagnostics: list[TargetEnrichmentError] = []
    selected = _perform_selection(
        assets, limit, name, selection_mode, person_id=person["id"], diagnostics=diagnostics,
    )
    if not selected:
        if diagnostics:
            raise SelectionReadError(diagnostics)
        return None
    return {
        "person": person,
        "assets": selected,
        "limit": len(selected),
        "config": {"name": name, "quality_replacement": quality_replacement},
        "selection_diagnostics": diagnostics,
    }


def _retain_failed_diagnostics(jobs: list[dict], failed: list[TargetEnrichmentError]) -> list[dict]:
    """Keep all-failed people's diagnostics visible: attach to a surviving job or raise."""
    if failed:
        if not jobs:
            raise SelectionReadError(failed)
        jobs[0]["selection_diagnostics"][:0] = failed
    return jobs


def _report_selection_failure(name: str, error: SelectionReadError) -> None:
    rprint(
        f"  [red]No usable images for {escape(name)}: {len(error.diagnostics)} target"
        " enrichment failure(s) (retryable, not rejected).[/red]"
    )


def _configure_person(person: dict, people: list[dict], *, dry_run: bool = False) -> dict | None:
    """Configure training for a single person. Returns job dict or None."""
    name = person["name"]
    console.print(f"\nSelected: [bold green]{escape(name)}[/bold green]")

    years = IntPrompt.ask("Filter images older than (years)", default=Config.YEARS_FILTER)

    cutoff = datetime.now(timezone.utc) - timedelta(days=365 * years) if years else None
    console.print(f"Scanning for {escape(name)}...")
    with console.status("[bold green]Fetching assets...[/bold green]"):
        all_assets, total_raw = fetch_all_assets(person, cutoff=cutoff)
        recent_assets = filter_recent_assets(all_assets, cutoff=cutoff)

    rprint(f"  Found [bold]{total_raw}[/bold] total, [bold]{len(recent_assets)}[/bold] in range ({years} years).")

    # Ask before strategy so the post-dedup count can inform the choice
    retry_env = _getenv_bool("RETRY_REJECTED", False)
    retry_rejected = Confirm.ask("Include previously rejected images?", default=retry_env)

    before_dedup = len(recent_assets)
    frigate_url = _get_frigate_url()
    identity = (
        {"instance": instance_key(Config.IMMICH_URL, frigate_url), "person_id": person["id"]}
        if frigate_url else {}
    )
    new_asset_ids = set(filter_already_uploaded(
        [a["id"] for a in recent_assets], retry_rejected=retry_rejected, person_name=name, **identity
    ))
    recent_assets = [a for a in recent_assets if a["id"] in new_asset_ids]
    skipped = before_dedup - len(recent_assets)
    if skipped:
        rprint(f"  [dim]Skipped {skipped} assets already uploaded to Frigate.[/dim]")

    if not recent_assets:
        rprint("  [dim]Skipping (0 new images after dedup).[/dim]")
        return None

    has_embedding = _embedding_for_selection(dry_run)
    rprint(f"\n[bold cyan]Select Training Strategy for {escape(name)}:[/bold cyan]")
    limit, selection_mode = _get_strategy_choice(has_embedding)
    if selection_mode == "skip":
        return None

    job = _build_job(person, recent_assets, limit, selection_mode, quality_replacement=Config.QUALITY_REPLACEMENT)
    if job is None:
        rprint("  [dim]Skipping (0 images selected).[/dim]")
        return None

    rprint(f"  [green]Queued {job['limit']} images for {escape(name)}.[/green]")
    return job


def _valid_people(people: list[dict]) -> list[dict]:
    return sorted(
        [p for p in people if (p.get("name") or "").strip() and p.get("id")],
        key=lambda x: x["name"],
    )


def filter_people(people: list[dict]) -> list[dict]:
    """Apply ONLY_PEOPLE and SKIP_PEOPLE (comma-separated names, case-insensitive)."""
    def names(variable: str) -> set[str]:
        return {s.strip().casefold() for s in os.environ.get(variable, "").split(",") if s.strip()}

    only, skip = names("ONLY_PEOPLE"), names("SKIP_PEOPLE")
    return [
        p for p in people
        if (not only or (p.get("name") or "").strip().casefold() in only)
        and (p.get("name") or "").strip().casefold() not in skip
    ]


def interactive_configure(people: list[dict], *, dry_run: bool = False) -> list[dict]:
    """Interactive phase: select person(s), mode, and configure training strategy.

    Supports multi-person batch mode — after configuring one person,
    prompts to add another. ``dry_run`` never initializes the face model.
    """
    valid_people = _valid_people(people)

    if not valid_people:
        rprint("[red]No people found with names in Immich.[/red]")
        return []

    jobs = []
    failed: list[TargetEnrichmentError] = []

    while True:
        # Select person
        console.print("\n[bold cyan]Select Person to Train:[/bold cyan]")
        queued_ids = {j["person"]["id"] for j in jobs}
        for idx, p in enumerate(valid_people, 1):
            marker = " [dim](queued)[/dim]" if p.get("id") in queued_ids else ""
            console.print(f"  [bold]{idx}.[/bold] {escape(p['name'])}{marker}")

        p_choice = IntPrompt.ask("Enter Number", choices=[str(i) for i in range(1, len(valid_people) + 1)])
        person = valid_people[p_choice - 1]
        check_stop()

        try:
            job = _configure_person(person, valid_people, dry_run=dry_run)
        except SelectionReadError as error:
            _report_selection_failure(person["name"], error)
            failed.extend(error.diagnostics)
            job = None
        if job:
            jobs.append(job)

        # Multi-person: ask to add another
        if not Confirm.ask("\nAdd another person?", default=False):
            break

    return _retain_failed_diagnostics(jobs, failed)


def auto_configure(people: list[dict], *, dry_run: bool = False) -> list[dict]:
    """Non-interactive: configure jobs for all named people automatically.

    dry_run=True suppresses persisting the observed Frigate counts and never
    initializes the face model (an already-loaded model is reused). The CLI
    separately guards resets, merges, staging and uploads.
    """
    valid_people = _valid_people(people)

    if not valid_people:
        rprint("[red]No people found with names in Immich.[/red]")
        return []

    strategy = os.environ.get("STRATEGY", "auto")
    min_face_count = Config.MIN_FACE_COUNT

    frigate_counts = get_frigate_face_counts()
    # Persist the observed counts in one tracker transaction so the last known
    # value survives Frigate downtime. None (lookup unavailable) skips persistence.
    if frigate_counts is not None and not dry_run:
        update_frigate_counts(frigate_counts)
    upload_summary = get_person_summary()
    jobs = []
    failed: list[TargetEnrichmentError] = []
    for person in valid_people:
        check_stop()  # between people: no next person's reads or selection
        name = person["name"]

        years = Config.YEARS_FILTER
        cutoff = datetime.now(timezone.utc) - timedelta(days=365 * years) if years else None
        capabilities = discover_immich_capabilities()
        all_assets, total_raw = fetch_all_assets(person, cutoff=cutoff, capabilities=capabilities)
        recent_assets = filter_recent_assets(all_assets, cutoff=cutoff)
        eligibility_count = total_raw
        if capabilities.structured_search and 0 < min_face_count > total_raw:
            eligibility_count = fetch_tagged_asset_count(person)

        rprint(f"  {escape(name)}: {total_raw} total, {len(recent_assets)} recent")

        # MIN_FACE_COUNT guard: skip people with too few Immich assets.
        # Uses total_raw so that non-dict items from a transient Immich schema
        # issue on a mixed page don't shrink the count below the threshold.
        # Done here (after fetch) rather than upfront because Immich v2.7.5+
        # dropped assetCount from the /api/people response.
        if min_face_count > 0 and eligibility_count < min_face_count:
            rprint(
                f"  [dim]Skipping {escape(name)} ({eligibility_count} assets"
                f" < MIN_FACE_COUNT={min_face_count}).[/dim]"
            )
            continue

        # Enforce MAX_AUTO_IMAGES against the tracked file count only.
        # Manually-added Frigate files are invisible to this cap so users can
        # curate their own files without shrinking winnow's managed quota.
        person_summary = upload_summary.get(name, {})
        already_uploaded = len(person_summary.get("frigate_files", {}))
        capacity = Config.MAX_AUTO_IMAGES - already_uploaded
        if capacity <= 0:
            if not Config.QUALITY_REPLACEMENT:
                rprint(
                    f"  [dim]Skipping {escape(name)} (at cap:"
                    f" {already_uploaded}/{Config.MAX_AUTO_IMAGES}, quality replacement disabled).[/dim]"
                )
                continue
            rprint(
                f"  [cyan]{escape(name)}: at cap ({already_uploaded}/{Config.MAX_AUTO_IMAGES}),"
                f" checking for quality improvements...[/cyan]"
            )
            quality_replacement_only = True
        else:
            quality_replacement_only = False

        quality_replacement = quality_replacement_only or Config.QUALITY_REPLACEMENT

        has_embedding = _embedding_for_selection(dry_run)
        limit, selection_mode = _resolve_strategy(strategy, has_embedding)

        # Cap selection to remaining capacity (no cap when replacement-only — executor
        # decides per-image whether to swap; any candidate could be an improvement).
        if not quality_replacement_only:
            if limit == "auto":
                if already_uploaded > 0:
                    # Switch from open-ended auto to a fixed budget at remaining capacity
                    # so the diversity selector stops at the right count instead of
                    # selecting more than MAX_AUTO_IMAGES and overflowing the cap.
                    # First runs keep limit="auto" so FPS adaptive early-stop can fire.
                    limit = capacity
            else:
                limit = min(limit, capacity)

        if selection_mode == "skip":
            continue

        retry_rejected = _getenv_bool("RETRY_REJECTED", False)
        before_dedup = len(recent_assets)
        frigate_url = _get_frigate_url()
        identity = (
            {"instance": instance_key(Config.IMMICH_URL, frigate_url), "person_id": person["id"]}
            if frigate_url else {}
        )
        new_asset_ids = set(filter_already_uploaded(
            [a["id"] for a in recent_assets], retry_rejected=retry_rejected, person_name=name, **identity
        ))
        recent_assets = [a for a in recent_assets if a["id"] in new_asset_ids]
        skipped = before_dedup - len(recent_assets)
        if skipped:
            rprint(f"  [dim]Skipped {skipped} assets already uploaded to Frigate.[/dim]")

        if not recent_assets:
            rprint(f"  [dim]Skipping {escape(name)} (0 new images after dedup).[/dim]")
            continue

        try:
            job = _build_job(person, recent_assets, limit, selection_mode, quality_replacement=quality_replacement)
        except SelectionReadError as error:
            _report_selection_failure(name, error)
            failed.extend(error.diagnostics)
            continue
        if job is None:
            rprint(f"  [dim]Skipping {escape(name)} (0 images selected).[/dim]")
            continue

        rprint(f"  [green]Queued {job['limit']} images for {escape(name)}.[/green]")
        jobs.append(job)

    return _retain_failed_diagnostics(jobs, failed)


def _show_preview(jobs: list[dict]) -> None:
    """Show a summary table of all queued jobs before execution."""
    table = Table(title="📋 Training Job Preview", show_header=True, header_style="bold cyan")
    table.add_column("Person", style="bold")
    table.add_column("Images", justify="right")
    table.add_column("Date Range", style="dim")

    for job in jobs:
        name = job["person"]["name"]
        count = str(job["limit"])

        dates = sorted(a.get("fileCreatedAt", "")[:10] for a in job["assets"] if a.get("fileCreatedAt"))
        date_range = f"{dates[0]} → {dates[-1]}" if len(dates) >= 2 else (dates[0] if dates else "—")

        table.add_row(escape(name), count, escape(date_range))

    console.print()
    console.print(table)
    console.print()
