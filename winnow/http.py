"""Requests restricted to a configured origin and base path.

Also the shared cooperative-stop boundary: a run establishes a scoped stop
token and every dispatch checks it immediately before sending. An in-flight
request is never interrupted.
"""

import contextvars
import re
import threading
import time
from contextlib import contextmanager
from urllib.parse import unquote, urldefrag, urljoin, urlsplit

import requests


class HttpPolicyError(requests.RequestException):
    """A request or redirect violated the transport policy."""


class RunCancelled(BaseException):
    """A requested stop prevented the next dispatch or operation.

    A BaseException (like KeyboardInterrupt) so ordinary ``except Exception``
    handlers cannot turn it into an empty result, a retry or a failure.
    ``outcome`` carries a partial ``RunOutcome`` observed before the stop.
    """

    def __init__(self, outcome=None):
        super().__init__("run cancelled by stop request")
        self.outcome = outcome

    def attach(self, outcome) -> None:
        """Accumulate a partial outcome observed by a layer the stop passed through."""
        if outcome is None:
            return
        if self.outcome is None:
            from .outcomes import RunOutcome

            self.outcome = RunOutcome()
        self.outcome.merge(outcome)


_STOP: contextvars.ContextVar[threading.Event | None] = contextvars.ContextVar("winnow_stop", default=None)


def current_stop() -> threading.Event | None:
    return _STOP.get()


@contextmanager
def stop_scope(stop: threading.Event | None):
    """Make ``stop`` the current run's token; the previous scope is restored."""
    token = _STOP.set(stop)
    try:
        yield stop
    finally:
        _STOP.reset(token)


def check_stop() -> None:
    """Raise RunCancelled when the current scope's stop was requested."""
    stop = _STOP.get()
    if stop is not None and stop.is_set():
        raise RunCancelled()


def wait_or_stop(seconds: float) -> None:
    """Legacy ``time.sleep`` without a scope; otherwise a wait a stop wakes."""
    stop = _STOP.get()
    if stop is None:
        time.sleep(seconds)
        return
    if stop.wait(seconds):
        raise RunCancelled()


def _validated(url):
    try:
        if not isinstance(url, str) or not url or any(ord(c) <= 32 or ord(c) == 127 for c in url):
            raise ValueError
        parts = urlsplit(url)
        if (
            parts.scheme.lower() not in ("http", "https")
            or not parts.hostname
            or parts.username is not None
            or parts.password is not None
        ):
            raise ValueError
        port = parts.port
        if port is None:
            port = 443 if parts.scheme.lower() == "https" else 80
        if not 1 <= port <= 65535 or "\\" in parts.path or re.search(r"%(?![0-9a-fA-F]{2})", parts.path):
            raise ValueError
        path = parts.path or "/"
        # Reject ambiguous encoded separators, dot segments and nested encoding.
        decoded = unquote(path)
        if (
            "\\" in decoded
            or "%" in decoded
            or any(p in (".", "..") for p in decoded.split("/"))
            or decoded.count("/") != path.count("/")
        ):
            raise ValueError
        return (parts.scheme.lower(), parts.hostname.lower(), port), decoded
    except (ValueError, TypeError):
        raise HttpPolicyError("Invalid URL under HTTP policy") from None


def request_same_origin(method, url, *, origin, max_redirects=3, session=None, **kwargs):
    """Perform one request, following only bounded same-origin GET redirects."""
    base_origin, base = _validated(origin)
    base = base.rstrip("/")
    method = method.upper()
    seen = set()
    kwargs = dict(kwargs)
    kwargs["allow_redirects"] = False
    for hop in range(max_redirects + 1):
        target_origin, path = _validated(url)
        if target_origin != base_origin or (base and path != base and not path.startswith(base + "/")):
            raise HttpPolicyError("URL outside configured HTTP origin or base path")
        # Validate the raw URL first: requests preparation can normalize escapes.
        try:
            prepared_url = requests.Request(method, url, params=kwargs.get("params")).prepare().url
        except requests.RequestException:
            raise HttpPolicyError("Invalid URL under HTTP policy") from None
        prepared_url = urldefrag(prepared_url).url
        prepared_origin, prepared_path = _validated(prepared_url)
        if prepared_origin != base_origin or (
            base and prepared_path != base and not prepared_path.startswith(base + "/")
        ):
            raise HttpPolicyError("URL outside configured HTTP origin or base path")
        if prepared_url in seen:
            raise HttpPolicyError("HTTP redirect loop")
        seen.add(prepared_url)
        # Cooperative stop: checked immediately before every dispatch, including
        # each caller retry and redirect hop. A returned response is never discarded.
        check_stop()
        try:
            response = getattr(requests if session is None else session, method.lower())(url, **kwargs)
        except requests.Timeout:
            raise requests.Timeout("HTTP request timed out") from None
        except requests.ConnectionError:
            raise requests.ConnectionError("HTTP connection failed") from None
        except requests.RequestException:
            raise requests.RequestException("HTTP request failed") from None
        if not 300 <= response.status_code < 400:
            return response
        try:
            if method != "GET" or hop == max_redirects:
                raise HttpPolicyError("HTTP redirect refused")
            location = response.headers.get("Location")
            if not isinstance(location, str) or not location or any(ord(c) <= 32 or ord(c) == 127 for c in location):
                raise HttpPolicyError("Invalid HTTP redirect location")
            try:
                raw_path = urlsplit(location).path
                decoded_path = unquote(raw_path)
                if ("\\" in decoded_path or "%" in decoded_path
                        or decoded_path.count("/") != raw_path.count("/")
                        or any(part in (".", "..") for part in decoded_path.split("/"))):
                    raise ValueError
                url = urljoin(prepared_url, location)
            except ValueError:
                raise HttpPolicyError("Invalid HTTP redirect location") from None
            # params were already included in the initial prepared request.
            kwargs.pop("params", None)
        finally:
            response.close()
    raise HttpPolicyError("HTTP redirect refused")
