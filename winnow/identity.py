"""Pure identity for an ordered pair of service endpoints."""

import hashlib
import json
from urllib.parse import urlsplit


def _canonical_url(url: str) -> str:
    try:
        if (
            not isinstance(url, str) or "?" in url or "#" in url
            or any(ord(char) <= 32 or ord(char) == 127 for char in url)
        ):
            raise ValueError
        parts = urlsplit(url)
        scheme = parts.scheme.lower()
        host = parts.hostname
        if scheme not in ("http", "https") or not host or parts.username is not None or parts.password is not None:
            raise ValueError
        authority = parts.netloc
        if authority.startswith("["):
            suffix = authority[authority.index("]") + 1:]
            if suffix and (not suffix.startswith(":") or not suffix[1:].isdigit()):
                raise ValueError
        elif ":" in authority and not authority.rsplit(":", 1)[1].isdigit():
            raise ValueError
        port = parts.port
        if port is not None and not 1 <= port <= 65535:
            raise ValueError
        if port is None:
            port = 80 if scheme == "http" else 443
        if authority.startswith("["):
            literal = authority[1:authority.index("]")]
            address, marker, zone = literal.partition("%")
            host = f"[{address.lower()}{marker}{zone}]"
        else:
            host = host.lower()
        path = parts.path.rstrip("/") or "/"
        return f"{scheme}://{host}:{port}{path}"
    except (ValueError, TypeError):
        raise ValueError("Invalid service URL") from None


def instance_key(immich_url: str, frigate_url: str) -> str:
    """Return a versioned digest of the canonical ordered endpoint pair."""
    pair = [_canonical_url(immich_url), _canonical_url(frigate_url)]
    payload = json.dumps(pair, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return "v1:" + hashlib.sha256(payload).hexdigest()
