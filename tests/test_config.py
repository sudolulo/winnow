"""Smoke tests for configuration loading."""

import pytest


def test_config_loads_defaults(monkeypatch):
    """Config reads env vars and falls back to documented defaults."""
    monkeypatch.setenv("IMMICH_URL", "http://test:2283")
    monkeypatch.setenv("API_KEY", "test-key")

    from winnow.config import _Config

    _Config.reset()
    cfg = _Config()

    assert cfg.IMMICH_URL == "http://test:2283"
    assert cfg.API_KEY == "test-key"
    assert cfg.OUTPUT_DIR == "./frigate_train"
    assert cfg.YEARS_FILTER == 10
    assert cfg.MIN_FACE_WIDTH == 90
    assert cfg.MIN_FACE_COUNT == 3
    assert cfg.BLUR_THRESHOLD == 120.0
    assert cfg.MIN_CONFIDENCE == 0.7
    assert cfg.MAX_AUTO_IMAGES == 5
    assert cfg.QUALITY_REPLACEMENT is True
    assert cfg.FACE_MARGIN == 0.15
    assert cfg.USE_FULL_RESOLUTION is True
    assert cfg.ENABLE_FACE_ALIGNMENT is True
    assert cfg.ENABLE_CACHE is True

    _Config.reset()


def test_config_env_overrides(monkeypatch):
    """All quality settings are overridable via environment variables."""
    monkeypatch.setenv("IMMICH_URL", "http://test:2283")
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setenv("YEARS_FILTER", "5")
    monkeypatch.setenv("MIN_FACE_WIDTH", "80")
    monkeypatch.setenv("BLUR_THRESHOLD", "50.0")
    monkeypatch.setenv("MIN_CONFIDENCE", "0.9")
    monkeypatch.setenv("MAX_AUTO_IMAGES", "40")
    monkeypatch.setenv("QUALITY_REPLACEMENT", "false")
    monkeypatch.setenv("FACE_MARGIN", "0.2")
    monkeypatch.setenv("USE_FULL_RESOLUTION", "false")
    monkeypatch.setenv("ENABLE_FACE_ALIGNMENT", "false")
    monkeypatch.setenv("ENABLE_CACHE", "true")

    from winnow.config import _Config

    _Config.reset()
    cfg = _Config()

    assert cfg.YEARS_FILTER == 5
    assert cfg.MIN_FACE_WIDTH == 80
    assert cfg.BLUR_THRESHOLD == 50.0
    assert cfg.MIN_CONFIDENCE == 0.9
    assert cfg.MAX_AUTO_IMAGES == 40
    assert cfg.QUALITY_REPLACEMENT is False
    assert cfg.FACE_MARGIN == 0.2
    assert cfg.USE_FULL_RESOLUTION is False
    assert cfg.ENABLE_FACE_ALIGNMENT is False
    assert cfg.ENABLE_CACHE is True

    _Config.reset()


@pytest.mark.parametrize("name,default", [
    ("MAX_MEDIA_BYTES", 67108864),
    ("MAX_IMAGE_PIXELS", 40000000),
    ("MAX_IMAGE_DIMENSION", 16384),
])
def test_media_limit_defaults_and_validation(monkeypatch, name, default):
    from winnow.config import _Config

    for key in ("MAX_MEDIA_BYTES", "MAX_IMAGE_PIXELS", "MAX_IMAGE_DIMENSION"):
        monkeypatch.delenv(key, raising=False)
    _Config.reset()
    assert getattr(_Config(), name) == default
    for raw in ("0", "-1", "1.5", "invalid", ""):
        _Config.reset()
        monkeypatch.setenv(name, raw)
        with pytest.raises(ValueError, match=name):
            getattr(_Config(), name)
    _Config.reset()
    monkeypatch.setenv(name, "17")
    assert getattr(_Config(), name) == 17
    _Config.reset()


def test_get_headers_returns_api_key(monkeypatch):
    """get_headers() returns the correct auth header dict."""
    monkeypatch.setenv("IMMICH_URL", "http://test:2283")
    monkeypatch.setenv("API_KEY", "my-secret-key")

    from winnow.config import _Config, get_headers

    _Config.reset()
    headers = get_headers()

    assert headers["x-api-key"] == "my-secret-key"
    assert headers["Accept"] == "application/json"

    _Config.reset()


@pytest.mark.parametrize("raw,expected", [
    *[(v, True) for v in ("true", "1", "yes", "y", "on", " ON ", "True")],
    *[(v, False) for v in ("false", "0", "no", "n", "off", " Off ")],
])
def test_boolean_spellings(monkeypatch, raw, expected):
    from winnow.config import _getenv_bool

    monkeypatch.setenv("DRY_RUN", raw)
    assert _getenv_bool("DRY_RUN", not expected) is expected


def test_blank_boolean_is_unset_and_a_typo_is_an_error(monkeypatch):
    from winnow.config import ConfigError, _getenv_bool

    monkeypatch.setenv("DRY_RUN", " ")
    assert _getenv_bool("DRY_RUN", False) is False
    monkeypatch.setenv("DRY_RUN", "ture")
    with pytest.raises(ConfigError, match="DRY_RUN='ture'"):
        _getenv_bool("DRY_RUN", False)


@pytest.mark.parametrize("source", ["env", "file", "prompt"])
def test_immich_url_is_trimmed(monkeypatch, tmp_path, source):
    import json

    from winnow import config

    raw = "  http://test:2283// "
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("API_KEY", "test-key")
    if source == "env":
        monkeypatch.setenv("IMMICH_URL", raw)
    elif source == "file":
        monkeypatch.setenv("IMMICH_URL", "  ")
        (tmp_path / ".immich_config.json").write_text(json.dumps({"IMMICH_URL": raw}))
    monkeypatch.setattr(config.Prompt, "ask", lambda *a, **k: raw)
    config._Config.reset()
    cfg = config._Config()
    if source == "prompt":
        cfg.interactive_setup()
    assert cfg.IMMICH_URL == "http://test:2283"
    config._Config.reset()


def test_unusable_numbers_fall_back_to_the_defaults(monkeypatch, tmp_path, caplog):
    from winnow.config import _Config

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MAX_AUTO_IMAGES", "five")
    monkeypatch.setenv("MIN_CONFIDENCE", "70%")
    monkeypatch.setenv("FRIGATE_SCORE_CEILING", "high")
    monkeypatch.setenv("MIN_FACE_WIDTH", " ")
    monkeypatch.setenv("YEARS_FILTER", "-1")  # would put the cutoff in the future and drop every photo
    _Config.reset()
    cfg = _Config()
    assert (cfg.MAX_AUTO_IMAGES, cfg.MIN_CONFIDENCE, cfg.FRIGATE_SCORE_CEILING) == (5, 0.7, None)
    assert (cfg.MIN_FACE_WIDTH, cfg.YEARS_FILTER) == (90, 10)
    for name in ("MAX_AUTO_IMAGES", "MIN_CONFIDENCE", "FRIGATE_SCORE_CEILING", "YEARS_FILTER"):
        assert name in caplog.text
    assert "MIN_FACE_WIDTH" not in caplog.text  # blank means unset
    _Config.reset()
