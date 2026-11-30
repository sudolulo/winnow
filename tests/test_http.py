"""Offline tests for the same-origin request policy."""

import pytest
import requests


class Response:
    def __init__(self, status=200, location=None):
        self.status_code = status
        self.headers = {} if location is None else {"Location": location}
        self.closed = False

    def close(self):
        self.closed = True


def test_caller_owned_session_obeys_redirect_policy_and_is_not_closed(monkeypatch):
    from winnow.http import HttpPolicyError, request_same_origin

    class Session:
        def __init__(self):
            self.calls = []
            self.responses = []

        def get(self, url, **kwargs):
            self.calls.append((url, kwargs))
            response = Response(302, "/base/next" if len(self.calls) == 1 else "https://evil.test/base/a")
            self.responses.append(response)
            return response

        def close(self):
            pytest.fail("caller-owned session must not be closed")

    session = Session()
    monkeypatch.setattr(requests, "get", lambda *a, **k: pytest.fail("module dispatch used"))
    with pytest.raises(HttpPolicyError):
        request_same_origin(
            "GET", "https://example.test/base/start", origin="https://example.test/base",
            session=session, headers={"X-Key": "secret"}, stream=True,
        )
    assert [call[0] for call in session.calls] == [
        "https://example.test/base/start", "https://example.test/base/next",
    ]
    assert all(call[1]["headers"] == {"X-Key": "secret"} and call[1]["stream"] for call in session.calls)
    assert all(response.closed for response in session.responses)


def test_model_constructor_guard_uses_fake_seam():
    from insightface.app import FaceAnalysis

    with pytest.raises(AssertionError, match="Unmocked InsightFace"):
        FaceAnalysis()


def test_get_follows_relative_same_origin_with_auth(monkeypatch):
    from winnow.http import request_same_origin

    seen = []
    first = Response(302, "next")

    def get(url, **kwargs):
        seen.append((url, kwargs))
        return first if len(seen) == 1 else Response()

    monkeypatch.setattr(requests, "get", get)
    request_same_origin(
        "GET",
        "https://example.test/base/start",
        origin="https://example.test:443/base",
        headers={"X-Key": "secret"},
        timeout=5,
    )
    assert [x[0] for x in seen] == ["https://example.test/base/start", "https://example.test/base/next"]
    assert all(x[1]["headers"] == {"X-Key": "secret"} and x[1]["allow_redirects"] is False for x in seen)
    assert first.closed


@pytest.mark.parametrize(
    "location",
    [
        "https://evil.test/base/a?secret=hidden",
        "http://example.test/base/a",
        "https://example.test:444/base/a",
        "/base2/a",
        "/base/%2e%2e/escape",
        "/base/a%2fb",
        "/base/a%5cb",
        "/base/a%252fb",
        "https://user:«redacted»@example.test/base/a",
        "http://[broken",
    ],
)
def test_refuses_bad_redirect_before_dispatch(monkeypatch, location):
    from winnow.http import HttpPolicyError, request_same_origin

    seen = []
    response = Response(302, location)

    def get(url, **kwargs):
        seen.append(url)
        return response

    monkeypatch.setattr(requests, "get", get)
    with pytest.raises(HttpPolicyError) as error:
        request_same_origin(
            "GET",
            "https://example.test/base/a?token=secret",
            origin="https://example.test/base",
            headers={"Authorization": "«redacted»"},
        )
    assert len(seen) == 1
    assert response.closed
    assert "secret" not in str(error.value) and "password" not in str(error.value)


@pytest.mark.parametrize("path", ["a%2fb", "a%5cb", "a%252fb", "a%255cb"])
def test_initial_encoded_separators_rejected_before_dispatch(monkeypatch, path):
    from winnow.http import HttpPolicyError, request_same_origin

    calls = []
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: calls.append((args, kwargs)))
    with pytest.raises(HttpPolicyError):
        request_same_origin("GET", f"https://example.test/base/{path}", origin="https://example.test/base")
    assert calls == []


def test_params_prepared_once_and_query_redirect_replaces_them(monkeypatch):
    from winnow.http import request_same_origin

    prepared_urls = []
    def get(url, **kwargs):
        prepared = requests.Request("GET", url, params=kwargs.get("params")).prepare()
        prepared_urls.append(prepared.url)
        response = Response(302, "?new=2") if len(prepared_urls) == 1 else Response()
        response.request = prepared
        return response

    monkeypatch.setattr(requests, "get", get)
    request_same_origin(
        "GET", "https://example.test/base/a?existing=0",
        origin="https://example.test/base", params={"old": "1"},
    )
    assert prepared_urls == [
        "https://example.test/base/a?existing=0&old=1",
        "https://example.test/base/a?new=2",
    ]


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_post_redirect_never_replays_body(monkeypatch, status):
    from winnow.http import HttpPolicyError, request_same_origin

    seen = []

    response = Response(status, "/base/other")

    def post(url, **kwargs):
        seen.append((url, kwargs))
        return response

    monkeypatch.setattr(requests, "post", post)
    with pytest.raises(HttpPolicyError):
        request_same_origin(
            "POST",
            "https://example.test/base/a",
            origin="https://example.test/base",
            data=b"body",
        )
    assert len(seen) == 1 and seen[0][1]["data"] == b"body"
    assert response.closed


@pytest.mark.parametrize("location,expected", [("#part", None), ("?new=2", "https://example.test/base/a?new=2")])
def test_redirect_uses_prepared_query_and_fragment_free_loop(monkeypatch, location, expected):
    from winnow.http import HttpPolicyError, request_same_origin

    calls = []
    first = Response(302, location)
    def get(url, **kwargs):
        calls.append((url, kwargs.copy()))
        return first if len(calls) == 1 else Response()
    monkeypatch.setattr(requests, "get", get)
    if expected is None:
        with pytest.raises(HttpPolicyError):
            request_same_origin(
                "GET", "https://example.test/base/a#original",
                origin="https://example.test/base", params={"old": "1"},
            )
        assert len(calls) == 1
    else:
        request_same_origin(
            "GET", "https://example.test/base/a",
            origin="https://example.test/base", params={"old": "1"},
        )
        assert calls[1][0] == expected
        assert "params" not in calls[1][1]
    assert first.closed


@pytest.mark.parametrize("error_type", [requests.ConnectionError, requests.Timeout, requests.RequestException])
def test_transport_exception_does_not_expose_secrets(monkeypatch, error_type):
    from winnow.http import request_same_origin
    def get(*args, **kwargs):
        raise error_type("url?token=secret bodysecret headersecret")
    monkeypatch.setattr(requests, "get", get)
    with pytest.raises(requests.RequestException) as error:
        request_same_origin("GET", "https://example.test/base/a?token=secret", origin="https://example.test/base")
    assert type(error.value) is error_type
    assert "secret" not in str(error.value)


def test_explicit_port_zero_is_rejected_before_dispatch(monkeypatch):
    from winnow.http import HttpPolicyError, request_same_origin

    def forbidden(*args, **kwargs):
        pytest.fail("port zero must not dispatch")

    monkeypatch.setattr(requests, "get", forbidden)
    with pytest.raises(HttpPolicyError):
        request_same_origin("GET", "https://example.test:0/base/a", origin="https://example.test/base")


def test_loop_and_hop_limit(monkeypatch):
    from winnow.http import HttpPolicyError, request_same_origin

    seen = []
    responses = []

    def get(url, **kwargs):
        seen.append(url)
        response = Response(302, f"/base/{len(seen)}")
        responses.append(response)
        return response

    monkeypatch.setattr(requests, "get", get)
    with pytest.raises(HttpPolicyError):
        request_same_origin("GET", "https://example.test/base/0", origin="https://example.test/base")
    assert len(seen) == 4
    assert all(response.closed for response in responses)
    seen.clear()
    responses.clear()

    def loop(url, **kwargs):
        seen.append(url)
        response = Response(302, "/base/0")
        responses.append(response)
        return response

    monkeypatch.setattr(requests, "get", loop)
    with pytest.raises(HttpPolicyError):
        request_same_origin("GET", "https://example.test/base/0", origin="https://example.test/base")
    assert len(seen) == 1
    assert all(response.closed for response in responses)
