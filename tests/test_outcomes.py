"""Pure outcome reduction: dedup, retained errors, exit status."""

import pytest

from winnow.outcomes import (
    FAILURE,
    PERMANENT_REJECTION,
    RETRYABLE_FAILURE,
    SKIPPED,
    STAGED,
    UPLOADED,
    AssetOutcome,
    RunOutcome,
    display_id,
)


def test_staged_and_uploaded_deduplicate_per_person_and_asset():
    run = RunOutcome()
    for _ in range(2):
        run.record("p1", "a", STAGED, "crop_published", name="Alice")
        run.record("p1", "a", UPLOADED, "http_accepted")
    run.record("p2", "a", UPLOADED, "http_accepted", name="Bob")
    alice, bob = run.people
    assert (alice.person_id, alice.name, bob.name) == ("p1", "Alice", "Bob")
    assert [(o.asset_id, o.status) for o in alice.assets] == [("a", STAGED), ("a", UPLOADED)]
    assert [(o.asset_id, o.status) for o in bob.assets] == [("a", UPLOADED)]


def test_errors_are_retained_not_overwritten_by_later_success():
    run = RunOutcome()
    run.record("p1", "a", UPLOADED, "http_accepted")
    run.record("p1", "a", FAILURE, "bookkeeping_failed")
    run.record("p1", "a", UPLOADED, "http_accepted")
    statuses = [(o.status, o.reason) for o in run.people[0].assets]
    assert statuses == [(UPLOADED, "http_accepted"), (FAILURE, "bookkeeping_failed")]
    assert run.exit_code(upload_required=True) == 2


def test_merge_combines_without_double_counting():
    staged = RunOutcome()
    staged.record("p1", "a", STAGED, "crop_published", name="Alice")
    uploaded = RunOutcome()
    uploaded.record("p1", "a", UPLOADED, "http_accepted")
    uploaded.record("p1", "a", UPLOADED, "http_accepted")
    uploaded.person_error("p1", "reconcile_failed")
    uploaded.run_error("run_failed")
    merged = RunOutcome()
    for other in (staged, uploaded, uploaded):
        merged.merge(other)
    (person,) = merged.people
    assert person.name == "Alice"
    assert [o.status for o in person.assets] == [STAGED, UPLOADED]
    assert person.errors == ["reconcile_failed"]
    assert merged.errors == ["run_failed"]
    # The supplied outcome is not mutated by merging.
    assert [o.status for o in uploaded.people[0].assets] == [UPLOADED]
    assert staged.errors == []


def test_same_asset_for_distinct_people_stays_distinct_even_with_same_name():
    run = RunOutcome()
    run.record("p1", "a", UPLOADED, "http_accepted", name="Alice")
    other = RunOutcome()
    other.record("p2", "a", RETRYABLE_FAILURE, "upload_failed", name="Alice")
    run.merge(other)
    assert [(p.person_id, p.name, [o.status for o in p.assets]) for p in run.people] == [
        ("p1", "Alice", [UPLOADED]), ("p2", "Alice", [RETRYABLE_FAILURE]),
    ]
    assert run.exit_code(upload_required=True) == 2


@pytest.mark.parametrize("events,upload_required,expected", [
    ([], True, 0),
    ([("a", SKIPPED, "at_cap")], True, 0),
    ([("a", UPLOADED, "http_accepted")], True, 0),
    ([("a", UPLOADED, "http_accepted"), ("b", RETRYABLE_FAILURE, "upload_failed")], True, 2),
    ([("a", RETRYABLE_FAILURE, "upload_failed"), ("b", PERMANENT_REJECTION, "frigate_rejected")], True, 1),
    ([("a", SKIPPED, "at_cap"), ("b", RETRYABLE_FAILURE, "upload_failed")], True, 1),
    ([("a", STAGED, "crop_published"), ("b", RETRYABLE_FAILURE, "target_unavailable")], False, 2),
    ([("a", STAGED, "crop_published"), ("b", RETRYABLE_FAILURE, "upload_failed")], True, 1),
    ([("a", STAGED, "crop_published")], False, 0),
    ([("a", PERMANENT_REJECTION, "frigate_rejected")], True, 1),
    ([("a", UPLOADED, "http_accepted"), ("a", FAILURE, "bookkeeping_failed")], True, 2),
])
def test_exit_code_reduction(events, upload_required, expected):
    run = RunOutcome()
    for asset_id, status, reason in events:
        run.record("p1", asset_id, status, reason)
    assert run.exit_code(upload_required=upload_required) == expected


def test_run_and_person_errors_alone_exit_1_and_with_upload_exit_2():
    run = RunOutcome()
    run.run_error("immich_read_failed")
    assert run.exit_code(upload_required=True) == 1
    person = RunOutcome()
    person.person_error("p1", "setup_failed")
    assert person.exit_code(upload_required=True) == 1
    person.record("p2", "b", UPLOADED, "http_accepted")
    assert person.exit_code(upload_required=True) == 2


@pytest.mark.parametrize("reason", ["Connection refused to http://user:secret@host", "", "x" * 65, "Bad"])
def test_reasons_are_bounded_tokens_never_exception_text(reason):
    with pytest.raises(ValueError):
        AssetOutcome("a", "p", FAILURE, reason)
    with pytest.raises(ValueError):
        RunOutcome().run_error(reason)


def test_unknown_status_rejected():
    with pytest.raises(ValueError):
        AssetOutcome("a", "p", "recovered", "x")


def test_display_id_is_bounded_and_escaped():
    assert display_id(None) == "-"
    shown = display_id("[bold]" + "z" * 500)
    assert "z" * 100 not in shown
    assert "\\[bold]" in shown
