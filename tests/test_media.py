"""Bounded media regressions; all transport is fake and images are tiny."""

import io
import struct

import pytest
from PIL import Image


def png_bytes():
    with Image.new("RGB", (4, 3), "red") as image, io.BytesIO() as out:
        image.save(out, format="PNG")
        return out.getvalue()


class Response:
    status_code = 200

    def __init__(self, body, length=None):
        self.body = body
        self.headers = {} if length is None else {"Content-Length": length}
        self.closed = False
        self.iterated = False

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        self.iterated = True
        for start in range(0, len(self.body), 7):
            yield self.body[start:start + 7]

    def close(self):
        self.closed = True


class Session:
    """Catch accidentally closing caller-owned transport or dropping context."""

    def __init__(self, response):
        self.response = response
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.response

    def close(self):
        pytest.fail("download_image closed the caller-owned session")


@pytest.fixture
def media(monkeypatch):
    from winnow import media
    from winnow.config import Config

    monkeypatch.setattr(Config, "MAX_MEDIA_BYTES", 1000, raising=False)
    monkeypatch.setattr(Config, "MAX_IMAGE_PIXELS", 12, raising=False)
    monkeypatch.setattr(Config, "MAX_IMAGE_DIMENSION", 4, raising=False)
    return media


def download(media, response):
    session = Session(response)
    image = media.download_image(
        "http://immich.test/api/assets/example/original", origin="http://immich.test",
        timeout=10, session=session, headers={"x-api-key": "placeholder"},
        params={"size": "preview"},
    )
    assert session.calls[0][1]["stream"] is True
    assert session.calls[0][1]["headers"] == {"x-api-key": "placeholder"}
    assert session.calls[0][1]["params"] == {"size": "preview"}
    return image


def test_stream_limits_exact_and_over(media, monkeypatch):
    """Removing actual-byte accounting must fail even with absent/lying length."""
    from winnow.config import Config

    body = png_bytes()
    monkeypatch.setattr(Config, "MAX_MEDIA_BYTES", len(body))
    response = Response(body, str(len(body)))
    with download(media, response) as image:
        assert image.size == (4, 3)
        assert image.mode == "RGB"
        assert image.getpixel((0, 0)) == (255, 0, 0)
    assert response.closed
    for length in (None, "1", "bad", "-1"):
        response = Response(body + b"extra", length)
        with pytest.raises(media.MediaError) as error:
            download(media, response)
        assert error.value.reason == "byte_limit"
        assert response.closed
    response = Response(body, str(len(body) + 1))
    with pytest.raises(media.MediaError) as error:
        download(media, response)
    assert error.value.reason == "byte_limit"
    assert not response.iterated
    assert response.closed


@pytest.mark.parametrize("setting,value,reason", [
    ("MAX_IMAGE_DIMENSION", 3, "dimension_limit"),
    ("MAX_IMAGE_PIXELS", 11, "pixel_limit"),
])
def test_decode_header_limits_before_load(media, monkeypatch, setting, value, reason):
    """Moving limits after load must fail without allocating a large image."""
    from PIL import PngImagePlugin

    from winnow.config import Config

    body = png_bytes()
    monkeypatch.setattr(Config, setting, value)

    def forbidden(*args, **kwargs):
        pytest.fail("pixel decoding happened before header-limit rejection")

    monkeypatch.setattr(PngImagePlugin.PngImageFile, "load", forbidden)
    response = Response(body)
    with pytest.raises(media.MediaError) as error:
        download(media, response)
    assert error.value.reason == reason
    assert response.closed


def test_multiframe_is_not_permanent_invalid_content(media):
    out = io.BytesIO()
    with Image.new("RGB", (2, 2), "red") as first, Image.new("RGB", (2, 2), "blue") as second:
        first.save(out, format="GIF", save_all=True, append_images=[second])
    response = Response(out.getvalue())
    with pytest.raises(media.MediaError) as error:
        download(media, response)
    assert error.value.reason == "multiframe"
    assert response.closed


def test_pillow_bomb_warning_is_classified_and_response_closed(media, monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 8)
    response = Response(png_bytes())
    with pytest.raises(media.MediaError) as error:
        download(media, response)
    assert error.value.reason == "bomb"
    assert response.closed


def test_stream_transport_failure_is_safe_and_closes_response(media):
    import requests

    class BrokenResponse(Response):
        def iter_content(self, chunk_size):
            yield b"partial"
            raise requests.ConnectionError("sensitive transport detail")

    response = BrokenResponse(b"")
    with pytest.raises(media.MediaError) as error:
        download(media, response)
    assert error.value.reason == "network"
    assert error.value.retryable
    assert "sensitive" not in str(error.value)
    assert response.closed


def test_frame_inspection_failure_is_decode_error_and_closes_resources(media, monkeypatch):
    """A malformed frame table must not leak a raw Pillow exception."""
    from PIL import GifImagePlugin

    out = io.BytesIO()
    with Image.new("RGB", (2, 2), "red") as image:
        image.save(out, format="GIF")
    spool = io.BytesIO()
    monkeypatch.setattr(media.tempfile, "TemporaryFile", lambda: spool)

    def broken_frames(self):
        raise OSError("truncated frame table")

    monkeypatch.setattr(GifImagePlugin.GifImageFile, "n_frames", property(broken_frames))
    response = Response(out.getvalue())
    with pytest.raises(media.MediaError) as error:
        download(media, response)
    assert error.value.reason == "decode"
    assert not error.value.retryable
    assert response.closed and spool.closed


@pytest.mark.parametrize("stage", ["create", "write", "seek"])
def test_spool_oserror_is_retryable_resource_failure(media, monkeypatch, stage):
    """Disk exhaustion is not invalid content; close every acquired resource."""
    class FailingSpool(io.BytesIO):
        def write(self, data):
            if stage == "write":
                raise OSError("private disk detail")
            return super().write(data)

        def seek(self, *args):
            if stage == "seek":
                raise OSError("private disk detail")
            return super().seek(*args)

    spool = FailingSpool()

    def create():
        if stage == "create":
            raise OSError("private disk detail")
        return spool

    monkeypatch.setattr(media.tempfile, "TemporaryFile", create)
    response = Response(png_bytes())
    with pytest.raises(media.MediaError) as error:
        download(media, response)
    assert error.value.reason == "resource"
    assert error.value.retryable
    assert "private" not in str(error.value)
    assert response.closed
    if stage != "create":
        assert spool.closed
    else:
        spool.close()


@pytest.mark.parametrize("phase,operation", [
    ("open", "read"),
    ("open", "seek"),
    ("load", "read"),
    ("load", "seek"),
])
def test_spool_io_failure_inside_pillow_is_retryable(media, monkeypatch, phase, operation):
    """Real Pillow parsing/loading must distinguish disk faults from bad image data."""
    from PIL import BmpImagePlugin

    class FailingSpool(io.BytesIO):
        armed = False
        faults = 0

        def read(self, *args):
            if self.armed and operation == "read":
                self.faults += 1
                raise OSError("private spool read detail")
            return super().read(*args)

        def seek(self, *args):
            if self.armed and operation == "seek":
                self.faults += 1
                raise OSError("private spool seek detail")
            return super().seek(*args)

    spool = FailingSpool()
    monkeypatch.setattr(media.tempfile, "TemporaryFile", lambda: spool)
    original_open = Image.open
    original_load = BmpImagePlugin.BmpImageFile.load

    def open_image(*args, **kwargs):
        if phase == "open":
            spool.armed = True
        return original_open(*args, **kwargs)

    def load_image(self, *args, **kwargs):
        if phase == "load":
            spool.armed = True
        return original_load(self, *args, **kwargs)

    monkeypatch.setattr(Image, "open", open_image)
    monkeypatch.setattr(BmpImagePlugin.BmpImageFile, "load", load_image)
    out = io.BytesIO()
    with Image.new("RGB", (4, 3), "red") as image:
        image.save(out, format="BMP")
    response = Response(out.getvalue())
    with pytest.raises(media.MediaError) as error:
        download(media, response)
    assert spool.faults, f"no {operation} fault reached during Pillow {phase}"
    assert error.value.reason == "resource"
    assert error.value.retryable
    assert "private" not in str(error.value)
    assert response.closed and spool.closed


@pytest.mark.parametrize("phase", [None, "open", "load"])
def test_xpm_readline_uses_resource_boundary(media, monkeypatch, phase):
    """Delegating readline unwrapped must not turn spool faults into bad content."""
    from PIL import XpmImagePlugin

    # Pillow has an XPM reader, but no writer: construct a complete tiny image.
    body = (b'/* XPM */\nstatic char *tiny[] = {\n"2 2 1 1",\n'
            b'"a c #ff0000",\n"aa",\n"aa"\n};\n')

    class FailingSpool(io.BytesIO):
        armed = False
        faults = 0

        def readline(self, *args):
            if self.armed:
                self.faults += 1
                raise OSError("private XPM spool detail")
            return super().readline(*args)

    spool = FailingSpool()
    monkeypatch.setattr(media.tempfile, "TemporaryFile", lambda: spool)
    original_open = XpmImagePlugin.XpmImageFile._open
    original_load = XpmImagePlugin.XpmImageFile.load

    def open_image(self, *args, **kwargs):
        spool.armed = phase == "open"
        return original_open(self, *args, **kwargs)

    def load_image(self, *args, **kwargs):
        spool.armed = phase == "load"
        return original_load(self, *args, **kwargs)

    monkeypatch.setattr(XpmImagePlugin.XpmImageFile, "_open", open_image)
    monkeypatch.setattr(XpmImagePlugin.XpmImageFile, "load", load_image)
    response = Response(body)
    if phase is None:
        with download(media, response) as image:
            assert image.size == (2, 2)
            assert image.mode == "RGB"
            assert [image.getpixel((x, y)) for y in range(2) for x in range(2)] == [
                (255, 0, 0)
            ] * 4
    else:
        with pytest.raises(media.MediaError) as error:
            download(media, response)
        assert spool.faults, f"no readline fault reached during XPM {phase}"
        assert error.value.reason == "resource"
        assert error.value.retryable
        assert "private" not in str(error.value)
    assert response.closed and spool.closed


@pytest.mark.parametrize("operation", [None, "read", "seek"])
def test_libtiff_uses_wrapped_spool_io(media, monkeypatch, operation):
    """Exposing fileno/getvalue must not bypass marked reads in real libtiff."""
    from PIL import TiffImagePlugin

    out = io.BytesIO()
    with Image.new("RGB", (2, 2), "red") as image:
        image.save(out, format="TIFF", compression="tiff_lzw")

    # A BytesIO spool would hide the real descriptor bypass seen in production.
    # Keep the descriptor-backed spool, but count/fault Python I/O only while the
    # real compressed-TIFF loader runs (after all header/frame inspection).
    temporary_file = media.tempfile.TemporaryFile

    class TrackedSpool:
        def __init__(self):
            self.file = temporary_file()
            self.armed = False
            self.reads = 0
            self.seeks = 0
            self.faults = 0

        def read(self, *args):
            if self.armed:
                self.reads += 1
                if operation == "read":
                    self.faults += 1
                    raise OSError("private TIFF spool detail")
            return self.file.read(*args)

        def seek(self, *args):
            if self.armed:
                self.seeks += 1
                if operation == "seek":
                    self.faults += 1
                    raise OSError("private TIFF spool detail")
            return self.file.seek(*args)

        def __getattr__(self, name):
            return getattr(self.file, name)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.file.close()

    spool = TrackedSpool()
    monkeypatch.setattr(media.tempfile, "TemporaryFile", lambda: spool)
    original_load = TiffImagePlugin.TiffImageFile._load_libtiff
    libtiff_calls = []

    def load_libtiff(self, *args, **kwargs):
        libtiff_calls.append(True)
        spool.armed = True
        try:
            return original_load(self, *args, **kwargs)
        finally:
            spool.armed = False

    monkeypatch.setattr(TiffImagePlugin.TiffImageFile, "_load_libtiff", load_libtiff)
    response = Response(out.getvalue())
    if operation is None:
        with download(media, response) as image:
            assert image.size == (2, 2)
            assert image.mode == "RGB"
            assert [image.getpixel((x, y)) for y in range(2) for x in range(2)] == [
                (255, 0, 0)
            ] * 4
        assert spool.reads, "libtiff bypassed the Python read boundary"
        assert spool.seeks, "libtiff bypassed the Python seek boundary"
    else:
        with pytest.raises(media.MediaError) as error:
            download(media, response)
        assert spool.faults, f"no {operation} fault reached inside libtiff"
        assert error.value.reason == "resource"
        assert error.value.retryable
        assert "private" not in str(error.value)
    assert libtiff_calls, "fixture did not exercise compressed TIFF loading"
    assert response.closed and spool.closed


def test_ftex_plugin_close_does_not_close_owned_spool(media, monkeypatch):
    """FTEX replaces its input stream during _open; the downloader owns the spool."""
    import struct

    from PIL import FtexImagePlugin

    pixels = bytes((255, 0, 0)) * 4
    # One uncompressed format, at offset 32, with one 2x2 RGB mipmap.
    body = (b"FTEX" + struct.pack("<5I", 1, 2, 2, 1, 1)
            + struct.pack("<2I", 1, 32) + struct.pack("<I", len(pixels)) + pixels)
    spool = io.BytesIO()
    monkeypatch.setattr(media.tempfile, "TemporaryFile", lambda: spool)
    original_open = FtexImagePlugin.FtexImageFile._open
    reached = []

    def open_ftex(self):
        original_open(self)
        reached.append(True)
        assert not spool.closed, "Pillow closed the downloader-owned spool"

    monkeypatch.setattr(FtexImagePlugin.FtexImageFile, "_open", open_ftex)
    response = Response(body)
    with download(media, response) as image:
        assert image.size == (2, 2)
        assert image.mode == "RGB"
        assert [image.getpixel((x, y)) for y in range(2) for x in range(2)] == [(255, 0, 0)] * 4
    assert reached and response.closed and spool.closed


@pytest.mark.parametrize("operation", ["tell", "seek"])
def test_jpeg2000_caught_probe_fault_is_resource_failure(media, monkeypatch, operation):
    """Use the real plugin probe, without depending on an installed JPEG2000 codec.

    Synthetic header parsing and image loading isolate the plugin's descriptor
    fallback and length lookup (broadly caught in Pillow <=13.0, propagated from
    _get_fp_length in Pillow 13.1+); either way it must become a retryable
    resource failure.
    """
    from types import SimpleNamespace

    from PIL import Jpeg2KImagePlugin

    class FailingSpool(io.BytesIO):
        armed = False
        faults = 0

        def tell(self):
            if self.armed and operation == "tell":
                self.faults += 1
                raise OSError("private JPEG2000 spool detail")
            return super().tell()

        def seek(self, *args):
            if self.armed and operation == "seek":
                self.faults += 1
                raise OSError("private JPEG2000 spool detail")
            return super().seek(*args)

    spool = FailingSpool()
    monkeypatch.setattr(media.tempfile, "TemporaryFile", lambda: spool)
    monkeypatch.setattr(Jpeg2KImagePlugin, "_parse_codestream", lambda fp: ((2, 2), "RGB"))
    def open_image(fp):
        def arm_probe():
            spool.armed = True

        probe = SimpleNamespace(fp=fp, _parse_comment=arm_probe, size=(2, 2))
        if hasattr(Jpeg2KImagePlugin.Jpeg2KImageFile, "_get_fp_length"):
            probe._get_fp_length = lambda: Jpeg2KImagePlugin.Jpeg2KImageFile._get_fp_length(probe)
        try:
            Jpeg2KImagePlugin.Jpeg2KImageFile._open(probe)
        finally:
            spool.armed = False
        return Image.new("RGB", (2, 2), "red")

    monkeypatch.setattr(Image, "open", open_image)
    response = Response(b"\xff\x4f\xff\x51")
    with pytest.raises(media.MediaError) as error:
        download(media, response)
    assert spool.faults, f"no {operation} fault reached inside JPEG2000 probe"
    assert error.value.reason == "resource"
    assert error.value.retryable
    assert "private" not in str(error.value)
    assert response.closed and spool.closed


def test_spool_reader_hides_descriptor_and_buffer(media):
    spool = io.BytesIO(b"data")
    reader = media._SpoolReader(spool)
    with pytest.raises(io.UnsupportedOperation):
        reader.fileno()
    assert not hasattr(reader, "getvalue")
    assert not spool.closed
    spool.close()


def test_exif_orientation_normalizes_geometry_and_pixels(media):
    """Ignoring orientation or applying the wrong rotation scrambles these pixels."""
    out = io.BytesIO()
    with Image.new("RGB", (2, 3)) as image:
        image.putdata([(255, 0, 0), (0, 255, 0), (0, 0, 255),
                       (255, 255, 0), (255, 0, 255), (0, 255, 255)])
        exif = image.getexif()
        exif[274] = 6
        image.save(out, format="PNG", exif=exif)
    response = Response(out.getvalue())
    with download(media, response) as result:
        assert result.size == (3, 2)
        assert [result.getpixel((x, y)) for y in range(result.height) for x in range(result.width)] == [
            (255, 0, 255), (0, 0, 255), (255, 0, 0),
            (0, 255, 255), (255, 255, 0), (0, 255, 0),
        ]
    assert response.closed


def test_truncated_pixel_data_is_decode_error_and_closes_resources(media, monkeypatch):
    out = io.BytesIO()
    with Image.new("RGB", (4, 3), "red") as image:
        image.save(out, format="BMP")
    spool = io.BytesIO()
    monkeypatch.setattr(media.tempfile, "TemporaryFile", lambda: spool)
    response = Response(out.getvalue()[:-8])
    with pytest.raises(media.MediaError) as error:
        download(media, response)
    assert error.value.reason == "decode"
    assert not error.value.retryable
    assert response.closed and spool.closed


def test_pillow_bomb_error_closes_spool_and_response(media, monkeypatch):
    """Exercise Pillow's hard error, separately from its warning threshold."""
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 5)
    spool = io.BytesIO()
    monkeypatch.setattr(media.tempfile, "TemporaryFile", lambda: spool)
    response = Response(png_bytes())
    with pytest.raises(media.MediaError) as error:
        download(media, response)
    assert error.value.reason == "bomb"
    assert response.closed and spool.closed


def test_pillow_content_oserror_during_open_remains_unidentifiable(media, monkeypatch):
    from PIL import BmpImagePlugin

    def malformed_header(self):
        raise OSError("malformed BMP header")

    monkeypatch.setattr(BmpImagePlugin.BmpImageFile, "_open", malformed_header)
    spool = io.BytesIO()
    monkeypatch.setattr(media.tempfile, "TemporaryFile", lambda: spool)
    out = io.BytesIO()
    with Image.new("RGB", (4, 3), "red") as image:
        image.save(out, format="BMP")
    response = Response(out.getvalue())
    with pytest.raises(media.MediaError) as error:
        download(media, response)
    assert error.value.reason == "unidentifiable"
    assert not error.value.retryable
    assert response.closed and spool.closed


def test_unidentifiable_successful_content_has_distinct_reason(media):
    """Keep legacy invalid-content classification distinct from resource failures."""
    response = Response(b"not an image")
    with pytest.raises(media.MediaError) as error:
        download(media, response)
    assert error.value.reason == "unidentifiable"
    assert response.closed


@pytest.mark.parametrize("error", [TypeError("tag"), AttributeError("tag"), struct.error("tag")])
def test_broken_metadata_is_a_decode_failure(media, monkeypatch, error):
    """Pillow raises plain Python errors for some damaged EXIF tags."""
    def broken(*args, **kwargs):
        raise error

    monkeypatch.setattr(media.ImageOps, "exif_transpose", broken)
    with pytest.raises(media.MediaError) as caught:
        media._decode_image(io.BytesIO(png_bytes()))
    assert caught.value.reason == "decode"


def test_rotated_photo_is_returned_upright(media):
    exif = Image.Exif()
    exif[274] = 6  # shown after a clockwise quarter turn
    with Image.new("RGB", (4, 3), "red") as image, io.BytesIO() as out:
        image.putpixel((0, 0), (0, 0, 255))
        image.save(out, format="PNG", exif=exif)
        body = out.getvalue()
    with media._decode_image(io.BytesIO(body)) as result:
        assert result.size == (3, 4)
        assert result.getpixel((2, 0)) == (0, 0, 255)
