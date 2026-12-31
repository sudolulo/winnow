"""Tests for Immich API utility functions (no network required)."""

from datetime import datetime, timedelta, timezone

import pytest


@pytest.mark.parametrize("mutation, reason", [
    ({"boundingBoxX2": 10}, "target_malformed"),
    ({"boundingBoxX1": float("nan")}, "target_malformed"),
    ({"imageWidth": True}, "target_malformed"),
    ({"imageHeight": 0}, "target_malformed"),
    ({"boundingBoxY1": None}, "target_malformed"),
])
def test_exact_target_rejects_invalid_geometry(monkeypatch, mutation, reason):
    """A malformed target must never become an unrelated or whole-photo crop."""
    from types import SimpleNamespace

    from winnow import immich_api
    from winnow.selection_errors import TargetEnrichmentError

    face = {
        "id": "face-target", "person": {"id": "p2"},
        "boundingBoxX1": 10, "boundingBoxY1": 20,
        "boundingBoxX2": 90, "boundingBoxY2": 100,
        "imageWidth": 400, "imageHeight": 200,
    }
    face.update(mutation)
    response = SimpleNamespace(ok=True, json=lambda: [None, {"person": None}, face])
    monkeypatch.setattr(immich_api, "request_same_origin", lambda *a, **k: response)
    with pytest.raises(TargetEnrichmentError) as caught:
        immich_api.fetch_face_data("photo", "p2")
    assert (caught.value.asset_id, caught.value.person_id, caught.value.reason) == ("photo", "p2", reason)


def test_exact_target_duplicate_is_ambiguous(monkeypatch):
    from types import SimpleNamespace

    from winnow import immich_api
    from winnow.selection_errors import TargetEnrichmentError

    face = {
        "person": {"id": "p2"}, "boundingBoxX1": 10, "boundingBoxY1": 20,
        "boundingBoxX2": 90, "boundingBoxY2": 100, "imageWidth": 400, "imageHeight": 200,
    }
    monkeypatch.setattr(immich_api, "request_same_origin", lambda *a, **k: SimpleNamespace(
        ok=True, json=lambda: [face, dict(face)],
    ))
    with pytest.raises(TargetEnrichmentError) as caught:
        immich_api.fetch_face_data("photo", "p2")
    assert caught.value.reason == "target_ambiguous"


def _exact_face(person_id="p2", **overrides):
    face = {
        "id": f"face-{person_id}", "person": {"id": person_id},
        "boundingBoxX1": 10, "boundingBoxY1": 20,
        "boundingBoxX2": 90, "boundingBoxY2": 100,
        "imageWidth": 400, "imageHeight": 200,
    }
    face.update(overrides)
    return face


def _serve_faces(monkeypatch, body, calls=None):
    """Inject a fake transport into the real adapter; no network is used."""
    from types import SimpleNamespace

    from winnow import immich_api

    def request(method, url, **kwargs):
        if calls is not None:
            calls.append((method, url, kwargs.get("params")))
        return SimpleNamespace(ok=True, status_code=200, json=lambda: body)
    monkeypatch.setattr(immich_api, "request_same_origin", request)


@pytest.mark.parametrize("case", [
    "missing:boundingBoxX1", "missing:boundingBoxY1",
    "missing:boundingBoxX2", "missing:boundingBoxY2",
    "huge:boundingBoxX2", "huge:boundingBoxY2",
])
def test_exact_target_missing_or_overflowing_coordinate_is_malformed(monkeypatch, case):
    """A missing coordinate must not default to 0, and an int too large for a
    float must not escape as OverflowError: both are typed target_malformed."""
    from winnow import immich_api
    from winnow.selection_errors import TargetEnrichmentError

    kind, key = case.split(":")
    face = _exact_face()
    if kind == "missing":
        del face[key]
    else:
        face[key] = 10**400
    _serve_faces(monkeypatch, [None, {"person": None}, _exact_face("p1"), face])
    with pytest.raises(TargetEnrichmentError) as caught:
        immich_api.fetch_face_data("photo", "p2")
    assert (caught.value.asset_id, caught.value.person_id, caught.value.reason) == (
        "photo", "p2", "target_malformed",
    )
    # The adapter's generic ValueError/TypeError parse handler must not be able
    # to swallow the typed diagnostic into a silent None.
    assert isinstance(caught.value, RuntimeError)
    assert not isinstance(caught.value, (ValueError, TypeError, ArithmeticError))


@pytest.mark.parametrize("score, expected", [("absent", None), (0.87, 0.87)])
def test_exact_target_selected_among_unrelated_faces_preserves_source(monkeypatch, score, expected):
    """Only the exact target is validated and returned; unrelated null,
    personless and other-person faces (even malformed ones) do not interfere."""
    from winnow import immich_api

    target = _exact_face("p2", id="source-face-7")
    if score != "absent":
        target["score"] = score
    unrelated = _exact_face("p1", score=0.99, boundingBoxX1=10**400)
    del unrelated["boundingBoxY1"]
    calls = []
    _serve_faces(monkeypatch, [None, {"person": None}, "bad", unrelated, target], calls)
    result = immich_api.fetch_face_data("photo", "p2")
    assert result == immich_api.FaceData(
        bbox=(10, 20, 90, 100), confidence=expected,
        image_width=400, image_height=200, face_id="source-face-7",
    )
    assert len(calls) == 1 and calls[0][0] == "GET"
    assert calls[0][1].endswith("/api/faces") and calls[0][2] == {"id": "photo"}


@pytest.mark.parametrize("body, reason", [
    ([None, {"person": None}, _exact_face("p1")], "target_unavailable"),
    ([], "target_unavailable"),
    ({"faces": [_exact_face("p2")]}, "target_malformed"),
    (None, "target_malformed"),
])
def test_exact_target_missing_or_unexpected_container_is_typed(monkeypatch, body, reason):
    from winnow import immich_api
    from winnow.selection_errors import TargetEnrichmentError

    _serve_faces(monkeypatch, body)
    with pytest.raises(TargetEnrichmentError) as caught:
        immich_api.fetch_face_data("photo", "p2")
    assert (caught.value.asset_id, caught.value.person_id, caught.value.reason) == ("photo", "p2", reason)


@pytest.mark.parametrize("failure", ["http", "network"])
@pytest.mark.parametrize("person_id", [None, "p2"])
def test_face_data_http_or_network_failure_returns_none(monkeypatch, failure, person_id):
    from types import SimpleNamespace

    import requests

    from winnow import immich_api

    def request(*args, **kwargs):
        if failure == "network":
            raise requests.ConnectionError("unavailable")
        return SimpleNamespace(ok=False, status_code=503, json=lambda: pytest.fail("decoded failed response"))
    monkeypatch.setattr(immich_api, "request_same_origin", request)
    assert immich_api.fetch_face_data("photo", person_id) is None


def test_legacy_no_person_returns_first_face_unchanged(monkeypatch):
    """Without a person id the adapter keeps the legacy first-face contract,
    including the confidence fallback, and ignores later faces."""
    from winnow import immich_api

    first = _exact_face("p1", confidence=0.5)
    _serve_faces(monkeypatch, [first, _exact_face("p2", score=0.9)])
    assert immich_api.fetch_face_data("photo") == immich_api.FaceData(
        bbox=(10, 20, 90, 100), confidence=0.5,
        image_width=400, image_height=200, face_id="face-p1",
    )
    _serve_faces(monkeypatch, [None, _exact_face("p2")])
    assert immich_api.fetch_face_data("photo") is None


def test_get_people_http_error_log_does_not_expose_response_secrets(monkeypatch, caplog):
    import requests

    from winnow import immich_api

    response = requests.Response()
    response.status_code = 500
    response.url = "http://immich.test/api/people?token=querysentinel"
    response._content = b"bodysentinel"
    response.headers["X-Secret"] = "headersentinel"
    monkeypatch.setattr(immich_api, "request_same_origin", lambda *a, **k: response)
    with pytest.raises(immich_api.ApiReadError) as error:
        immich_api.get_people()
    import traceback
    formatted = "".join(traceback.format_exception(error.value))
    assert "querysentinel" not in formatted
    assert "Failed to fetch people from Immich" in caplog.text
    assert all(secret not in caplog.text for secret in ("querysentinel", "bodysentinel", "headersentinel"))


def test_get_people_paginates_bounded_pages_and_filters_hidden(monkeypatch):
    from types import SimpleNamespace

    from winnow import immich_api

    calls = []
    pages = [
        {"people": [{"id": str(i), "isHidden": i == 499} for i in range(500)], "hasNextPage": True},
        {"people": [{"id": "last", "isHidden": False}], "hasNextPage": False},
    ]
    def request(method, url, **kwargs):
        calls.append(kwargs.get("params"))
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: pages[len(calls)-1])
    monkeypatch.setattr(immich_api, "request_same_origin", request)
    result = immich_api.get_people()
    assert len(result) == 500
    assert all(not p.get("isHidden") for p in result)
    assert calls == [{"page": 1, "size": 500}, {"page": 2, "size": 500}]


def test_malformed_version_body_is_not_logged(monkeypatch, caplog):
    import logging
    from types import SimpleNamespace

    from winnow import immich_api

    caplog.set_level(logging.DEBUG, logger="winnow.immich_api")
    response = SimpleNamespace(ok=True, json=lambda: {"major": 3, "secret": "bodysentinel"})
    monkeypatch.setattr(immich_api, "request_same_origin", lambda *a, **k: response)
    assert immich_api.get_immich_version() is None
    assert "bodysentinel" not in caplog.text
    assert "Unexpected Immich version schema" in caplog.text


@pytest.mark.parametrize("body", [
    {"people": [None], "hasNextPage": False},
    {"people": [{"name": "missing id"}], "hasNextPage": False},
    {"people": [], "hasNextPage": "yes"},
    {"people": [{"id": "one"}], "hasNextPage": None},
    {"people": [{"id": str(i)} for i in range(500)], "hasNextPage": None},
])
def test_people_malformed_entries_or_continuation_fail(monkeypatch, body):
    from types import SimpleNamespace

    from winnow import immich_api

    response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: body)
    monkeypatch.setattr(immich_api, "request_same_origin", lambda *a, **k: response)
    with pytest.raises(immich_api.ApiReadError):
        immich_api.get_people()


def test_legacy_full_people_page_advances_to_empty_end(monkeypatch):
    from types import SimpleNamespace

    from winnow import immich_api

    calls = []
    def request(*args, **kwargs):
        calls.append(kwargs["params"]["page"])
        body = {"people": [{"id": str(i)} for i in range(500)] if len(calls) == 1 else []}
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: body)
    monkeypatch.setattr(immich_api, "request_same_origin", request)
    assert len(immich_api.get_people()) == 500
    assert calls == [1, 2]


def test_repeated_hidden_people_page_fails_on_second_request(monkeypatch):
    from types import SimpleNamespace

    from winnow import immich_api

    calls = []
    body = {"people": [{"id": str(i), "isHidden": True} for i in range(500)]}
    def request(*args, **kwargs):
        calls.append(1)
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: body)
    monkeypatch.setattr(immich_api, "request_same_origin", request)
    with pytest.raises(immich_api.ApiReadError):
        immich_api.get_people()
    assert len(calls) == 2


def test_people_later_page_http_failure_is_not_partial_success(monkeypatch):
    from types import SimpleNamespace

    import requests

    from winnow import immich_api

    calls = []
    def request(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise requests.HTTPError("unavailable")
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"people": [{"id": "first"}], "hasNextPage": True},
        )
    monkeypatch.setattr(immich_api, "request_same_origin", request)
    with pytest.raises(immich_api.ApiReadError):
        immich_api.get_people()
    assert len(calls) == 2


def test_people_repeated_page_and_ceiling_fail(monkeypatch):
    from types import SimpleNamespace

    from winnow import immich_api

    monkeypatch.setattr(immich_api, "MAX_PAGES", 2)
    response = SimpleNamespace(
        raise_for_status=lambda: None,
        json=lambda: {"people": [{"id": "same"}], "hasNextPage": True},
    )
    monkeypatch.setattr(immich_api, "request_same_origin", lambda *a, **k: response)
    with pytest.raises(immich_api.ApiReadError):
        immich_api.get_people()
    calls = []
    response.json = lambda: {"people": [{"id": str(len(calls))}], "hasNextPage": True}
    monkeypatch.setattr(immich_api, "request_same_origin", lambda *a, **k: calls.append(1) or response)
    with pytest.raises(immich_api.ApiReadError):
        immich_api.get_people()
    assert len(calls) == 2


@pytest.mark.parametrize("body", [
    {}, {"assets": None}, {"assets": "invalid"}, {"assets": {}},
    {"assets": {"items": None}}, {"assets": {"items": "invalid"}},
])
def test_malformed_asset_container_is_read_failure(monkeypatch, body, legacy_discovery):
    from types import SimpleNamespace

    from winnow import immich_api

    response = SimpleNamespace(ok=True, json=lambda: body)
    monkeypatch.setattr(immich_api, "request_same_origin", lambda *a, **k: response)
    with pytest.raises(immich_api.AssetReadError):
        immich_api.fetch_all_assets({"id": "person", "name": "Alice"})


def test_legacy_asset_cap_stops_without_an_extra_request(monkeypatch, legacy_discovery):
    from types import SimpleNamespace

    from winnow import immich_api

    calls = []
    def request(*args, **kwargs):
        page = kwargs["json"]["page"]
        calls.append(page)
        body = {"assets": [{"id": f"{page}-{i}"} for i in range(1000)]}
        return SimpleNamespace(ok=True, json=lambda: body)
    monkeypatch.setattr(immich_api, "request_same_origin", request)
    assets, total_raw = immich_api.fetch_all_assets({"id": "person"})
    assert len(assets) == total_raw == 5000
    assert calls == [1, 2, 3, 4, 5]


def test_asset_page_ceiling_is_not_partial_success(monkeypatch, legacy_discovery):
    from types import SimpleNamespace

    from winnow import immich_api

    monkeypatch.setattr(immich_api, "MAX_PAGES", 1)
    response = SimpleNamespace(ok=True, json=lambda: {"assets": [{"id": str(i)} for i in range(1000)]})
    monkeypatch.setattr(immich_api, "request_same_origin", lambda *a, **k: response)
    with pytest.raises(immich_api.AssetReadError) as error:
        immich_api.fetch_all_assets({"id": "person"})
    assert error.value.total_raw == 1000


def test_asset_parse_exception_traceback_is_sanitized(monkeypatch, legacy_discovery):
    import traceback
    from types import SimpleNamespace

    from winnow import immich_api

    def invalid_json():
        raise ValueError("private-response-sentinel")
    response = SimpleNamespace(ok=True, json=invalid_json)
    monkeypatch.setattr(immich_api, "request_same_origin", lambda *a, **k: response)
    with pytest.raises(immich_api.AssetReadError) as error:
        immich_api.fetch_all_assets({"id": "person"})
    assert "private-response-sentinel" not in "".join(traceback.format_exception(error.value))


def test_later_asset_failure_retains_diagnostics_not_success(monkeypatch, legacy_discovery):
    from types import SimpleNamespace

    import requests

    from winnow import immich_api

    first = [{"id": str(i)} for i in range(999)] + [None]
    calls = []
    def request(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise requests.ConnectionError("unavailable")
        return SimpleNamespace(ok=True, json=lambda: {"assets": {"items": first}})
    monkeypatch.setattr(immich_api, "request_same_origin", request)
    with pytest.raises(immich_api.AssetReadError) as error:
        immich_api.fetch_all_assets({"id": "person", "name": "Alice"})
    assert len(error.value.partial_assets) == 999
    assert error.value.total_raw == 1000
    assert len(calls) == 2


@pytest.mark.parametrize("nested", [False, True])
def test_legacy_asset_empty_and_garbage_page_semantics(monkeypatch, nested, legacy_discovery):
    from types import SimpleNamespace

    from winnow import immich_api

    for items in ([], [None, "bad"]):
        body = {"assets": {"items": items} if nested else items}
        response = SimpleNamespace(ok=True, json=lambda: body)
        monkeypatch.setattr(immich_api, "request_same_origin", lambda *a, **k: response)
        assert immich_api.fetch_all_assets({"id": "person"}) == ([], 0)


@pytest.fixture
def legacy_discovery(monkeypatch):
    """Legacy codec tests do not consume a discovery request as a page."""
    from winnow import immich_api
    monkeypatch.setattr(immich_api, "discover_immich_capabilities", lambda: immich_api.ImmichCapabilities(None))


@pytest.mark.parametrize("version, supported", [
    (None, False), ({}, False),
    ({"major": 3, "minor": 4, "patch": 2, "prerelease": None, "featureLevel": 2}, True),
    ({"major": 3, "minor": 4, "patch": 1, "prerelease": None, "featureLevel": 2}, False),
    ({"major": 4, "minor": 0, "patch": 1, "prerelease": None, "featureLevel": 5}, True),
    ({"major": 4, "minor": 0, "patch": 1, "prerelease": 0, "featureLevel": 5}, False),
])
def test_structured_search_needs_a_stable_supported_release(version, supported):
    from winnow import immich_api
    assert immich_api.get_immich_capabilities(version).structured_search is supported


@pytest.mark.parametrize("field, bad", [("major", True), ("patch", "2"), ("featureLevel", "missing")])
def test_capability_rejects_invalid_complete_dto(field, bad):
    from winnow import immich_api
    version = dict(major=3, minor=4, patch=2, prerelease=None, featureLevel=2)
    version[field] = bad
    if bad == "missing":
        del version[field]
    assert immich_api.get_immich_capabilities(version).version is None


@pytest.mark.parametrize("nested", [True, False])
def test_unknown_version_uses_legacy_contract(monkeypatch, nested):
    from types import SimpleNamespace

    from winnow import immich_api
    calls = []
    def request(method, url, **kw):
        calls.append((method, kw))
        body = {} if method == "GET" else {"assets": {"items": [{"id": "a"}, None]} if nested else [{"id": "a"}, None]}
        return SimpleNamespace(ok=True, json=lambda: body)
    monkeypatch.setattr(immich_api, "request_same_origin", request)
    assert immich_api.fetch_all_assets({"id": "p"}) == ([{"id": "a"}], 2)
    assert calls[0][0] == "GET"
    assert calls[0][1].get("headers", {}) == {}
    assert calls[0][1]["timeout"] == 5
    assert calls[1][1]["json"] == {"personIds": ["p"], "size": 1000, "page": 1}


@pytest.mark.parametrize("failure", ["transport", "http", "json"])
def test_discovery_failure_falls_back_to_legacy(monkeypatch, failure):
    from types import SimpleNamespace

    import requests

    from winnow import immich_api
    calls = []
    def request(method, url, **kwargs):
        calls.append((method, kwargs))
        if method == "GET":
            if failure == "transport":
                raise requests.ConnectionError("private")
            def decode():
                raise ValueError("private")
            return SimpleNamespace(ok=failure != "http", json=decode)
        return SimpleNamespace(ok=True, json=lambda: {"assets": []})
    monkeypatch.setattr(immich_api, "request_same_origin", request)
    assert immich_api.fetch_all_assets({"id": "p"}) == ([], 0)
    assert [method for method, _ in calls] == ["GET", "POST"]
    assert calls[1][1]["json"] == {"personIds": ["p"], "size": 1000, "page": 1}


@pytest.mark.parametrize("cutoff", [None, datetime(2025, 1, 1, tzinfo=timezone.utc)])
def test_structured_search_exact_payload_and_cursor_sequence(monkeypatch, cutoff):
    import json
    from pathlib import Path
    from types import SimpleNamespace

    from winnow import immich_api
    fixture = json.loads((Path(__file__).parent / "fixtures/contracts/structured-search.json").read_text())
    calls = []
    def request(method, url, **kw):
        calls.append((method, url, kw))
        if method == "GET":
            body = fixture["version"]
        else:
            import copy
            body = copy.deepcopy(fixture["page"])
            body["assets"]["nextCursor"] = "eyJvZmZzZXQiOjJ9" if len(calls) == 2 else None
        return SimpleNamespace(ok=True, json=lambda: body)
    monkeypatch.setattr(immich_api, "request_same_origin", request)
    assets, total = immich_api.fetch_all_assets({"id": "p"}, cutoff=cutoff)
    expected = {"size": 1000, "withExif": True, "filter": {"personIds": {"any": ["p"]},
                "type": {"eq": "IMAGE"}, "visibility": {"eq": "timeline"}, "trashedAt": {"eq": None}}}
    if cutoff:
        expected["filter"]["takenAt"] = {"gt": cutoff.isoformat()}
    assert calls[1][2]["json"] == expected
    assert calls[2][2]["json"] == {**expected, "cursor": "eyJvZmZzZXQiOjJ9"}
    assert calls[1][0] == "POST" and calls[1][1].endswith("/api/search/metadata")
    assert len(calls) == 3 and len(assets) == total == 2


@pytest.mark.parametrize("bad", ["repeat", "missing", "http", "ceiling", 42])
def test_structured_search_rejects_bad_cursor_and_incomplete_page(monkeypatch, bad, caplog):
    from types import SimpleNamespace

    from winnow import immich_api
    monkeypatch.setattr(
        immich_api, "discover_immich_capabilities", lambda: immich_api.ImmichCapabilities((3, 4, 2), True),
    )
    # Only "ceiling" may end at the page limit; the others must stop at the bad page.
    monkeypatch.setattr(immich_api, "MAX_PAGES", 2 if bad == "ceiling" else 5)
    calls = []
    def request(*a, **kw):
        calls.append(kw)
        if len(calls) == 1:
            body = {"assets": {"items": [{"id": "a"}], "nextCursor": "first"}}
        else:
            body = {"assets": {"items": [{"id": "b"}], "nextCursor": "first" if bad == "repeat" else bad}}
            if bad == "missing":
                del body["assets"]["nextCursor"]
            if bad == "garbage":
                body["assets"]["items"] = [None]
        def decode():
            if len(calls) == 2 and bad == "json":
                raise ValueError("placeholder")
            return body
        return SimpleNamespace(ok=not (len(calls) == 2 and bad == "http"), json=decode)
    monkeypatch.setattr(immich_api, "request_same_origin", request)
    with pytest.raises(immich_api.AssetReadError) as error:
        immich_api.fetch_all_assets({"id": "p"})
    assert len(calls) == 2
    assert error.value.partial_assets[0] == {"id": "a"}
    assert "placeholder" not in caplog.text


def test_structured_cap_stops_with_nonnull_cursor(monkeypatch):
    from types import SimpleNamespace

    from winnow import immich_api
    monkeypatch.setattr(
        immich_api, "discover_immich_capabilities", lambda: immich_api.ImmichCapabilities((3, 4, 2), True),
    )
    calls = []
    def request(*a, **kw):
        calls.append(kw)
        body = {"assets": {"items": [{"id": str(i)} for i in range(1001)], "nextCursor": str(len(calls))}}
        return SimpleNamespace(ok=True, json=lambda: body)
    monkeypatch.setattr(immich_api, "request_same_origin", request)
    assets, total = immich_api.fetch_all_assets({"id": "p"})
    assert len(assets) == 5000 and total == 5005 and len(calls) == 5


def test_explicit_cutoff_strict_utc_and_bad_dates(caplog):
    from winnow.immich_api import filter_recent_assets
    cutoff = datetime(2025, 1, 1, tzinfo=timezone.utc)
    stamps = ["2025-01-01T01:00:00+01:00", "2025-01-01T00:00:01Z", "2025-01-02", "bad", None]
    assets = [{"fileCreatedAt": stamp} for stamp in stamps]
    assert filter_recent_assets(assets, cutoff=cutoff) == [assets[1]]
    assert "3 asset(s)" in caplog.text
    assert filter_recent_assets(assets, cutoff=None) == assets


@pytest.mark.parametrize("nested,items,expected", [
    (False, [{"id": "a"}, None, "bad"], 3),
    (True, [{"id": "a"}, None, "bad"], 3),
    (True, [None, "bad"], 0),
    (False, [], 0),
])
def test_tagged_asset_count_preserves_legacy_observed_raw_semantics(monkeypatch, nested, items, expected):
    from types import SimpleNamespace

    from winnow import immich_api

    monkeypatch.setattr(immich_api, "discover_immich_capabilities", lambda: pytest.fail("count discovery"))
    calls = []

    def request(method, url, **kwargs):
        calls.append((method, kwargs["json"]))
        body = {"assets": {"items": items} if nested else items}
        return SimpleNamespace(ok=True, json=lambda: body)

    monkeypatch.setattr(immich_api, "request_same_origin", request)
    assert immich_api.fetch_tagged_asset_count({"id": "p"}) == expected
    assert calls == [("POST", {"personIds": ["p"], "size": 1000, "page": 1})]


@pytest.mark.parametrize("ceiling", [False, True])
def test_tagged_asset_count_keeps_legacy_cap_and_page_ceiling(monkeypatch, ceiling):
    from types import SimpleNamespace

    from winnow import immich_api

    monkeypatch.setattr(immich_api, "discover_immich_capabilities", lambda: pytest.fail("count discovery"))
    if ceiling:
        monkeypatch.setattr(immich_api, "MAX_PAGES", 2)
    calls = []

    def request(method, url, **kwargs):
        page = kwargs["json"]["page"]
        calls.append(page)
        assert method == "POST"
        assert kwargs["json"] == {"personIds": ["p"], "size": 1000, "page": page}
        # 999 valid + 1 malformed item: the valid-asset cap is reached on
        # page 6, while the legacy raw observation is 6000, not 5000.
        body = {"assets": [{"id": f"{page}-{i}"} for i in range(999)] + [None]}
        return SimpleNamespace(ok=True, json=lambda: body)

    monkeypatch.setattr(immich_api, "request_same_origin", request)
    if ceiling:
        with pytest.raises(immich_api.AssetReadError) as error:
            immich_api.fetch_tagged_asset_count({"id": "p"})
        assert error.value.total_raw == 2000
        assert len(error.value.partial_assets) == 1998
        assert calls == [1, 2]
    else:
        assert immich_api.fetch_tagged_asset_count({"id": "p"}) == 6000
        assert calls == [1, 2, 3, 4, 5, 6]


@pytest.mark.parametrize("failure", ["http", "malformed", "later"])
def test_tagged_asset_count_read_failure_never_returns_partial_count(monkeypatch, failure):
    from types import SimpleNamespace

    from winnow import immich_api

    monkeypatch.setattr(immich_api, "discover_immich_capabilities", lambda: pytest.fail("count discovery"))
    calls = []

    def request(*args, **kwargs):
        calls.append(kwargs["json"]["page"])
        if failure == "later" and len(calls) == 1:
            body = {"assets": [{"id": str(i)} for i in range(1000)]}
            return SimpleNamespace(ok=True, json=lambda: body)
        return SimpleNamespace(ok=failure == "malformed", json=lambda: {"assets": None})

    monkeypatch.setattr(immich_api, "request_same_origin", request)
    with pytest.raises(immich_api.AssetReadError) as error:
        immich_api.fetch_tagged_asset_count({"id": "p"})
    assert error.value.total_raw == (1000 if failure == "later" else 0)
    assert calls == ([1, 2] if failure == "later" else [1])


@pytest.mark.parametrize("structured", [False, True])
def test_explicit_candidate_capability_reuses_discovery_without_changing_tuple(monkeypatch, structured):
    from types import SimpleNamespace

    from winnow import immich_api

    monkeypatch.setattr(immich_api, "discover_immich_capabilities", lambda: pytest.fail("repeat discovery"))
    calls = []

    def request(method, url, **kwargs):
        calls.append(kwargs["json"])
        body = {"assets": {"items": [{"id": "a"}], "nextCursor": None}} if structured else {"assets": [{"id": "a"}]}
        return SimpleNamespace(ok=True, json=lambda: body)

    monkeypatch.setattr(immich_api, "request_same_origin", request)
    capabilities = immich_api.ImmichCapabilities((3, 4, 2) if structured else None, structured)
    assert immich_api.fetch_all_assets({"id": "p"}, capabilities=capabilities) == ([{"id": "a"}], 1)
    assert len(calls) == 1
    assert ("filter" in calls[0]) is structured


def _asset(days_ago: int) -> dict:
    ts = (datetime.now(timezone.utc) - timedelta(days=days_ago)).isoformat()
    return {"id": f"id-{days_ago}d", "fileCreatedAt": ts}


def test_filter_recent_keeps_window_and_skips_undated():
    from winnow.immich_api import filter_recent_assets
    just_inside, just_outside = _asset(365 * 10 - 1), _asset(365 * 10 + 1)
    assets = [just_inside, just_outside, {"id": "no-date"}, {"id": "bad", "fileCreatedAt": "not-a-date"}]
    assert filter_recent_assets(assets, years=10) == [just_inside]


@pytest.mark.parametrize("version, path, ids", [
    ((4, 0, 1), "/api/people/merge", ["keep", "a", "b"]),
    ((2, 0, 0), "/api/people/keep/merge", ["a", "b"]),
])
@pytest.mark.parametrize("all_merged", [True, False])
def test_merge_people_contract_and_per_person_results(monkeypatch, version, path, ids, all_merged):
    from types import SimpleNamespace

    from winnow import immich_api
    monkeypatch.setattr(immich_api, "discover_immich_capabilities",
                        lambda: immich_api.ImmichCapabilities(version, ordered_merge=version >= (3, 2, 1)))
    calls = []

    def request(method, url, **kwargs):
        calls.append((method, url, kwargs["json"]))
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: [
            {"id": "a", "success": True}, {"id": "b", "success": all_merged}])

    monkeypatch.setattr(immich_api, "request_same_origin", request)
    assert immich_api.merge_people("keep", ["a", "b"]) is all_merged
    ((method, url, body),) = calls
    assert method == "POST" and url.endswith(path) and body == {"ids": ids}


def _answer(monkeypatch, body=None, *, error=None):
    from types import SimpleNamespace

    from winnow import immich_api

    def raise_for_status():
        if error is not None:
            raise error

    monkeypatch.setattr(immich_api, "discover_immich_capabilities",
                        lambda: immich_api.ImmichCapabilities((4, 0, 1), ordered_merge=True))
    monkeypatch.setattr(immich_api, "request_same_origin", lambda *a, **k: SimpleNamespace(
        raise_for_status=raise_for_status, json=lambda: body))
    return immich_api


@pytest.mark.parametrize("body", [
    [], None, {"success": True}, [{"id": "a"}], [{"id": "a", "success": "true"}], [{"id": "other", "success": True}],
])
def test_merge_is_never_reported_done_on_an_unclear_answer(monkeypatch, body):
    assert _answer(monkeypatch, body).merge_people("keep", ["a"]) is False


def test_refused_merge_or_count_is_a_failure_not_an_exception(monkeypatch):
    import requests

    api = _answer(monkeypatch, [{"id": "a", "success": True}], error=requests.HTTPError("403"))
    assert api.merge_people("keep", ["a"]) is False
    api = _answer(monkeypatch, {"assets": 7}, error=requests.HTTPError("403"))
    assert api.fetch_person_asset_count("p") is None


@pytest.mark.parametrize("body, count", [
    ({"assets": 7}, 7), ({"assets": 0}, 0),
    ({"assets": -1}, None), ({"assets": True}, None), ({"assets": "7"}, None), ({}, None), (None, None),
])
def test_unreadable_asset_count_is_unknown_never_a_number(monkeypatch, body, count):
    """The count decides which person survives a merge that cannot be undone."""
    result = _answer(monkeypatch, body).fetch_person_asset_count("p")
    assert result == count and type(result) is type(count)
