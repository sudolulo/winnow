"""Bounded acquisition of a single image representation.

The returned fully loaded RGB image belongs to the caller, who must close it.
The supplied HTTP session remains owned by its caller.
"""

import io
import tempfile
import warnings
from collections.abc import Mapping

import requests
from PIL import Image, ImageOps, UnidentifiedImageError

from winnow.config import Config
from winnow.http import request_same_origin


class MediaError(Exception):
    """Safe, stable classification of a media acquisition failure."""

    def __init__(self, reason: str, retryable: bool = False, *, status_code: int | None = None):
        super().__init__(reason)
        self.reason = reason
        self.retryable = retryable
        self.status_code = status_code


class _SpoolIOError(Exception):
    """An underlying spool operation failed, rather than image parsing."""


class _SpoolReader:
    """Mark spool failures before Pillow can interpret OSError as bad content."""

    def __init__(self, spool):
        self._spool = spool
        self._faulted = False

    def check(self):
        if self._faulted:
            raise _SpoolIOError() from None

    def close(self):
        # Pillow may close its view; the downloader owns the actual spool.
        pass

    def read(self, *args):
        try:
            return self._spool.read(*args)
        except OSError:
            self._faulted = True
            raise _SpoolIOError() from None

    def readline(self, *args):
        try:
            return self._spool.readline(*args)
        except OSError:
            self._faulted = True
            raise _SpoolIOError() from None

    def seek(self, *args):
        try:
            return self._spool.seek(*args)
        except OSError:
            self._faulted = True
            raise _SpoolIOError() from None

    def tell(self):
        try:
            return self._spool.tell()
        except OSError:
            self._faulted = True
            raise _SpoolIOError() from None

    def fileno(self):
        # Pillow's libtiff decoder otherwise bypasses our marked spool reads.
        # Its fallback reads the bounded spool into an additional memory copy.
        raise io.UnsupportedOperation("file descriptor unavailable")


def download_image(
    url: str,
    *,
    origin: str,
    timeout: int,
    session: requests.Session | None = None,
    headers: Mapping[str, str] | None = None,
    params: Mapping[str, str] | None = None,
) -> Image.Image:
    """Stream a bounded image, inspect its header, then return a detached RGB image."""
    try:
        response = request_same_origin(
            "GET", url, origin=origin, session=session, headers=headers,
            params=params, timeout=timeout, stream=True,
        )
    except requests.RequestException:
        raise MediaError("network", retryable=True) from None

    try:
        try:
            response.raise_for_status()
        except requests.HTTPError:
            status = response.status_code
            raise MediaError("http", retryable=status == 429 or status >= 500, status_code=status) from None

        length = response.headers.get("Content-Length")
        try:
            declared = int(length) if length is not None else None
        except (TypeError, ValueError):
            declared = None
        if declared is not None and declared > Config.MAX_MEDIA_BYTES:
            raise MediaError("byte_limit")

        try:
            spool = tempfile.TemporaryFile()
        except OSError:
            raise MediaError("resource", retryable=True) from None
        with spool:
            count = 0
            try:
                for chunk in response.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    count += len(chunk)
                    if count > Config.MAX_MEDIA_BYTES:
                        raise MediaError("byte_limit")
                    try:
                        spool.write(chunk)
                    except OSError:
                        raise MediaError("resource", retryable=True) from None
            except requests.RequestException:
                raise MediaError("network", retryable=True) from None
            try:
                spool.seek(0)
            except OSError:
                raise MediaError("resource", retryable=True) from None
            return _decode_image(spool)
    finally:
        response.close()


def _decode_image(spool) -> Image.Image:
    reader = _SpoolReader(spool)
    result = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            try:
                source = Image.open(reader)
            except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
                raise MediaError("unidentifiable") from None
            with source:
                reader.check()
                width, height = source.size
                if width > Config.MAX_IMAGE_DIMENSION or height > Config.MAX_IMAGE_DIMENSION:
                    raise MediaError("dimension_limit")
                if width * height > Config.MAX_IMAGE_PIXELS:
                    raise MediaError("pixel_limit")
                try:
                    frames = getattr(source, "n_frames", 1)
                    reader.check()
                    if frames != 1:
                        raise MediaError("multiframe")
                    source.load()
                    reader.check()
                    transposed = ImageOps.exif_transpose(source)
                    try:
                        reader.check()
                        result = transposed.convert("RGB")
                        reader.check()
                        result.load()
                        reader.check()
                    finally:
                        if transposed is not source:
                            transposed.close()
                except (OSError, SyntaxError, ValueError):
                    raise MediaError("decode") from None
            reader.check()
            return result
    except BaseException as error:
        if result is not None:
            result.close()
        if reader._faulted or isinstance(error, _SpoolIOError):
            raise MediaError("resource", retryable=True) from None
        if isinstance(error, (Image.DecompressionBombWarning, Image.DecompressionBombError)):
            raise MediaError("bomb") from None
        raise
