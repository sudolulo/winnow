"""Observable run outcomes and their exit-status reduction.

``uploaded`` records an observed legacy HTTP acceptance from Frigate, not
durable remote ownership: later local bookkeeping may still fail, and the
remote file may be replaced or removed outside winnow. Reasons are bounded
lowercase tokens so exception text, URLs and secrets can never be reported.
"""

import re
from dataclasses import dataclass, field

from rich.markup import escape

STAGED = "staged"
UPLOADED = "uploaded"
SKIPPED = "skipped"
RETRYABLE_FAILURE = "retryable_failure"
PERMANENT_REJECTION = "permanent_rejection"
FAILURE = "failure"

STATUSES = frozenset({STAGED, UPLOADED, SKIPPED, RETRYABLE_FAILURE, PERMANENT_REJECTION, FAILURE})
ERROR_STATUSES = frozenset({RETRYABLE_FAILURE, PERMANENT_REJECTION, FAILURE})

_REASON = re.compile(r"[a-z][a-z0-9_]{0,63}")
_DISPLAY_CHARS = 64


def _check_reason(reason: str) -> str:
    if not isinstance(reason, str) or not _REASON.fullmatch(reason):
        raise ValueError("Outcome reasons must be bounded lowercase tokens")
    return reason


def _id(value) -> str:
    return "" if value is None else str(value)


def display_id(value) -> str:
    """Bounded, markup-escaped identifier for console output."""
    if value is None or value == "":
        return "-"
    text = str(value)
    if len(text) > _DISPLAY_CHARS:
        text = text[:_DISPLAY_CHARS] + "..."
    return escape(text)


@dataclass(frozen=True)
class AssetOutcome:
    asset_id: str
    person_id: str
    status: str
    reason: str

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError("Unknown outcome status")
        _check_reason(self.reason)


@dataclass
class PersonOutcome:
    person_id: str
    name: str
    assets: list[AssetOutcome] = field(default_factory=list)
    # Person-level failures with no single asset (setup, cleanup, flush, reconcile).
    errors: list[str] = field(default_factory=list)


@dataclass
class RunOutcome:
    people: list[PersonOutcome] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def person(self, person_id, name: str = "") -> PersonOutcome:
        key = _id(person_id)
        for person in self.people:
            if person.person_id == key:
                if name and not person.name:
                    person.name = name
                return person
        person = PersonOutcome(key, name or "")
        self.people.append(person)
        return person

    def record(self, person_id, asset_id, status: str, reason: str, *, name: str = "") -> None:
        """Add one asset outcome; identical outcomes collapse, errors are never replaced."""
        outcome = AssetOutcome(_id(asset_id), _id(person_id), status, reason)
        person = self.person(person_id, name)
        if outcome not in person.assets:
            person.assets.append(outcome)

    def person_error(self, person_id, reason: str, *, name: str = "") -> None:
        _check_reason(reason)
        person = self.person(person_id, name)
        if reason not in person.errors:
            person.errors.append(reason)

    def run_error(self, reason: str) -> None:
        _check_reason(reason)
        if reason not in self.errors:
            self.errors.append(reason)

    def merge(self, other: "RunOutcome | None") -> None:
        """Accumulate ``other`` into this outcome by stable person ID; ``other`` is unchanged."""
        if other is None:
            return
        for person in other.people:
            self.person(person.person_id, person.name)
            for outcome in person.assets:
                self.record(outcome.person_id, outcome.asset_id, outcome.status, outcome.reason)
            for reason in person.errors:
                self.person_error(person.person_id, reason)
        for reason in other.errors:
            self.run_error(reason)

    def assets(self) -> list[AssetOutcome]:
        return [outcome for person in self.people for outcome in person.assets]

    def error_entries(self) -> list[tuple[str | None, str | None, str]]:
        """(person_id, asset_id, reason) for every retained error, in order."""
        entries: list[tuple[str | None, str | None, str]] = [(None, None, r) for r in self.errors]
        for person in self.people:
            entries.extend((person.person_id, None, reason) for reason in person.errors)
            entries.extend(
                (person.person_id, o.asset_id, o.reason) for o in person.assets if o.status in ERROR_STATUSES
            )
        return entries

    @property
    def has_errors(self) -> bool:
        return bool(self.error_entries())

    def useful(self, *, upload_required: bool) -> bool:
        """Observed acceptance; staged counts only when staging is the intended output."""
        useful = {UPLOADED} if upload_required else {UPLOADED, STAGED}
        return any(o.status in useful for o in self.assets())

    def exit_code(self, *, upload_required: bool) -> int:
        """0 no errors (incl. no-op/skips); 2 errors plus useful work; 1 errors without it.

        ``upload_required`` is true when a Frigate URL is configured; staging
        alone is useful only in intentional staging-only (no Frigate) mode.
        """
        if not self.has_errors:
            return 0
        return 2 if self.useful(upload_required=upload_required) else 1
