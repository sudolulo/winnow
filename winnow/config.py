"""Configuration management for winnow."""

import json
import logging
import os
import re
from pathlib import Path
from typing import ClassVar

from dotenv import load_dotenv
from rich.prompt import Prompt

_LEGACY_CONFIG_FILE = Path(".immich_config.json")  # pre-v0.6: lived in process CWD, not on a volume


# Every on/off setting, checked together before a run starts. MERGE_DUPLICATE_PEOPLE
# and DRY_RUN decide whether a run makes permanent changes, so a typo is never guessed.
_BOOLEAN_SETTINGS = (
    "AUTO_MODE", "DRY_RUN", "ENABLE_CACHE", "ENABLE_FACE_ALIGNMENT", "ENABLE_FRIGATE_SCORES", "FORCE_CPU",
    "MERGE_DUPLICATE_PEOPLE", "QUALITY_REPLACEMENT", "RETRY_REJECTED", "UNLOAD_MODELS_AFTER_RUN",
    "USE_FULL_RESOLUTION", "VERBOSE",
)

_EMBEDDING_BACKENDS = ("auto", "local", "immich-ml")


class ConfigError(ValueError):
    """An environment variable has a value winnow cannot interpret."""


def _getenv_num(name: str, default, cast):
    raw = os.getenv(name)
    if raw is None:
        return default
    raw = raw.strip()
    if not raw:
        return default
    try:
        return cast(raw)
    except ValueError:
        logging.warning("%s=%r is not a valid %s — using default %s", name, raw, cast.__name__, default)
        return default


def _getenv_int(name: str, default: int) -> int:
    return _getenv_num(name, default, int)


def _getenv_positive_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be a positive integer") from None
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _getenv_float(name: str, default: float) -> float:
    return _getenv_num(name, default, float)


def _getenv_optional_float(name: str) -> float | None:
    """Return float value of env var, or None if unset/empty. Warns and returns None on invalid."""
    return _getenv_num(name, None, float)


def _getenv_optional_int(name: str) -> int | None:
    """Return int value of env var, or None if unset/empty. Warns and returns None on invalid."""
    return _getenv_num(name, None, int)


def load_environment() -> None:
    """Load a .env file into the process environment (existing variables win).

    Called before any mode decision (DRY_RUN, AUTO_MODE, VERBOSE) so .env-only
    settings behave the same as exported ones.
    """
    load_dotenv()


def _getenv_bool(name: str, default: bool) -> bool:
    """Return a true/false setting; unset or blank means ``default``, anything unclear is an error."""
    raw = os.getenv(name)
    if raw is None:
        return default
    raw = raw.strip()
    if not raw:
        return default
    value = raw.lower()
    if value in ("true", "1", "yes", "y", "on"):
        return True
    if value in ("false", "0", "no", "n", "off"):
        return False
    raise ConfigError(f"{name}={raw!r} is not a true/false value. Use true or false (also 1/0, yes/no, y/n, on/off).")


def check_boolean_settings() -> None:
    """Raise ConfigError if any on/off setting has an unclear value."""
    for name in _BOOLEAN_SETTINGS:
        _getenv_bool(name, False)


def parse_embedding_backend(raw: str | None) -> str:
    """Validate EMBEDDING_BACKEND (auto | local | immich-ml)."""
    value = (raw or "").strip().lower() or "auto"
    if value not in _EMBEDDING_BACKENDS:
        allowed = ", ".join(_EMBEDDING_BACKENDS)
        raise ConfigError(f"EMBEDDING_BACKEND={raw!r} is not valid. Use one of: {allowed}.")
    return value


def clean_url(raw: str | None) -> str:
    """Return a base URL without surrounding whitespace or trailing slashes ('' if unset)."""
    return (raw or "").strip().rstrip("/")


def redact_url(url: str) -> str:
    """Return ``url`` for display, with any user name and password hidden."""
    return re.sub(r"^(\w+://)?.*@", r"\1***@", url)


class _Config:
    """Singleton configuration with lazy loading via __getattr__.

    Class-level attributes are annotations only (no defaults), so attribute
    access on an un-loaded instance falls through to __getattr__, which
    triggers _load() exactly once.
    """

    _instance: ClassVar["_Config | None"] = None

    # Annotations only — no class-level defaults so __getattr__ fires on first access
    IMMICH_URL: str | None
    API_KEY: str | None
    OUTPUT_DIR: str
    YEARS_FILTER: int

    # Quality filtering
    MIN_FACE_WIDTH: int
    BLUR_THRESHOLD: float
    MIN_CONFIDENCE: float
    MAX_AUTO_IMAGES: int
    QUALITY_REPLACEMENT: bool
    FRIGATE_SCORE_CEILING: float | None
    ENABLE_FRIGATE_SCORES: bool

    # People filtering
    MIN_FACE_COUNT: int
    MERGE_DUPLICATE_PEOPLE: bool

    # Output quality
    FACE_MARGIN: float
    USE_FULL_RESOLUTION: bool
    ENABLE_FACE_ALIGNMENT: bool

    ENABLE_CACHE: bool
    DATA_DIR: str
    MAX_MEDIA_BYTES: int
    MAX_IMAGE_PIXELS: int
    MAX_IMAGE_DIMENSION: int

    # Embedding backend and model residency
    EMBEDDING_BACKEND: str
    IMMICH_ML_URL: str
    IMMICH_ML_MODEL: str
    IMMICH_ML_TIMEOUT: int
    UNLOAD_MODELS_AFTER_RUN: bool

    def __new__(cls) -> "_Config":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            # Do NOT call _load() here — keep __new__ I/O-free so that import
            # time does not trigger env/file reads.
        return cls._instance

    def __getattr__(self, name: str):
        """Called only when the attribute is not found on the instance.

        On first access to any config attribute, load all values from env/file
        and return the requested one.  Re-registers self as _instance so that
        a subsequent reset() correctly finds and clears this object's attrs.
        """
        if name.startswith("_"):
            raise AttributeError(name)
        self._load()
        # Re-register self as the singleton so reset() can clear our __dict__.
        # This handles the case where __getattr__ is called on the module-level
        # Config object after a reset() set _instance to None.
        _Config._instance = self
        # _load() sets the attribute as an instance attr; retrieve it directly
        # to avoid infinite recursion through __getattr__.
        try:
            return self.__dict__[name]
        except KeyError:
            raise AttributeError(f"_Config has no attribute {name!r}")

    def _load(self) -> None:
        """Load configuration from environment and config file."""
        load_environment()
        # Load from environment (highest priority)
        max_media_bytes = _getenv_positive_int("MAX_MEDIA_BYTES", 67108864)
        max_image_pixels = _getenv_positive_int("MAX_IMAGE_PIXELS", 40000000)
        max_image_dimension = _getenv_positive_int("MAX_IMAGE_DIMENSION", 16384)
        self.MAX_MEDIA_BYTES = max_media_bytes
        self.MAX_IMAGE_PIXELS = max_image_pixels
        self.MAX_IMAGE_DIMENSION = max_image_dimension
        self.IMMICH_URL = clean_url(os.getenv("IMMICH_URL"))
        self.API_KEY = os.getenv("API_KEY")
        self.OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./frigate_train")
        self.YEARS_FILTER = _getenv_int("YEARS_FILTER", 10)
        if self.YEARS_FILTER < 0:
            logging.warning("YEARS_FILTER=%s is negative — using default 10", self.YEARS_FILTER)
            self.YEARS_FILTER = 10
        self.MIN_FACE_WIDTH = _getenv_int("MIN_FACE_WIDTH", 90)
        self.MIN_FACE_COUNT = _getenv_int("MIN_FACE_COUNT", 3)
        self.MERGE_DUPLICATE_PEOPLE = _getenv_bool("MERGE_DUPLICATE_PEOPLE", False)
        self.BLUR_THRESHOLD = _getenv_float("BLUR_THRESHOLD", 120.0)
        self.MIN_CONFIDENCE = _getenv_float("MIN_CONFIDENCE", 0.7)
        self.MAX_AUTO_IMAGES = _getenv_int("MAX_AUTO_IMAGES", 5)
        self.QUALITY_REPLACEMENT = _getenv_bool("QUALITY_REPLACEMENT", True)
        self.FRIGATE_SCORE_CEILING = _getenv_optional_float("FRIGATE_SCORE_CEILING")
        self.ENABLE_FRIGATE_SCORES = _getenv_bool("ENABLE_FRIGATE_SCORES", True)
        self.FACE_MARGIN = _getenv_float("FACE_MARGIN", 0.15)
        self.USE_FULL_RESOLUTION = _getenv_bool("USE_FULL_RESOLUTION", True)
        self.ENABLE_FACE_ALIGNMENT = _getenv_bool("ENABLE_FACE_ALIGNMENT", True)
        self.ENABLE_CACHE = _getenv_bool("ENABLE_CACHE", True)
        self.EMBEDDING_BACKEND = parse_embedding_backend(os.getenv("EMBEDDING_BACKEND"))
        self.IMMICH_ML_URL = clean_url(os.getenv("IMMICH_ML_URL"))
        self.IMMICH_ML_MODEL = (os.getenv("IMMICH_ML_MODEL") or "buffalo_l").strip() or "buffalo_l"
        self.IMMICH_ML_TIMEOUT = _getenv_positive_int("IMMICH_ML_TIMEOUT", 30)
        self.UNLOAD_MODELS_AFTER_RUN = _getenv_bool("UNLOAD_MODELS_AFTER_RUN", True)
        _data_dir = os.getenv("DATA_DIR")
        _cache_dir_legacy = os.getenv("CACHE_DIR")
        if _data_dir:
            self.DATA_DIR = _data_dir
        elif _cache_dir_legacy:
            logging.warning(
                "CACHE_DIR is deprecated — rename it to DATA_DIR in your .env or compose.yml"
            )
            self.DATA_DIR = _cache_dir_legacy
        else:
            self.DATA_DIR = "data"

        # Fall back to config file when the env var is absent or blank — a blank
        # IMMICH_URL= placeholder in .env should not override the config file.
        # Prefer DATA_DIR/.immich_config.json (volume-safe in Docker) and fall back
        # to the legacy CWD path so existing installations continue to work.
        _data_cfg = Path(self.DATA_DIR) / ".immich_config.json"
        _data_cfg_exists = _data_cfg.exists()
        if _data_cfg_exists and _LEGACY_CONFIG_FILE.exists():
            logging.warning(
                "Two config files found: %s and %s — using %s. Remove the legacy file to silence this.",
                _data_cfg,
                _LEGACY_CONFIG_FILE,
                _data_cfg,
            )
        config_file = _data_cfg if _data_cfg_exists else _LEGACY_CONFIG_FILE
        # _data_cfg_exists already confirmed the primary path — avoid re-stat.
        # The short-circuit means the legacy path is stat'd at most once here.
        if _data_cfg_exists or config_file.exists():
            try:
                data = json.loads(config_file.read_text())
                if not isinstance(data, dict):
                    raise ValueError("not a JSON object")
                if not self.IMMICH_URL:
                    self.IMMICH_URL = clean_url(data.get("IMMICH_URL"))
                if not os.getenv("OUTPUT_DIR"):
                    self.OUTPUT_DIR = data.get("OUTPUT_DIR", self.OUTPUT_DIR)
            except (ValueError, OSError) as e:
                logging.warning("Failed to load config file: %s", e)

    @classmethod
    def reset(cls) -> None:
        """Reset the singleton — mainly useful for testing or delayed env setup."""
        if cls._instance is not None:
            cls._instance.__dict__.clear()
        cls._instance = None

    def save(self) -> None:
        """Persist non-sensitive configuration to file.

        API_KEY is intentionally excluded — store it in .env or as an
        environment variable instead of a plain-text config file.
        Writes to DATA_DIR/.immich_config.json so the file survives container
        restarts when DATA_DIR is a mounted volume.
        """
        config_file = Path(self.DATA_DIR) / ".immich_config.json"
        try:
            Path(self.DATA_DIR).mkdir(parents=True, exist_ok=True)
            config_file.write_text(
                json.dumps(
                    {
                        "IMMICH_URL": self.IMMICH_URL,
                        "OUTPUT_DIR": self.OUTPUT_DIR,
                    },
                    indent=2,
                )
            )
            logging.info("Configuration saved to %s", config_file)
        except OSError as e:
            logging.error("Failed to save config: %s", e)

    def interactive_setup(self) -> None:
        """Prompt user for missing configuration."""
        from rich.console import Console

        console = Console()

        if not self.IMMICH_URL:
            console.print("[yellow]Immich URL not found.[/yellow]")
            self.IMMICH_URL = clean_url(Prompt.ask("Enter Immich URL (e.g. http://192.168.1.5:2283)"))
            self.save()

        if not self.API_KEY:
            console.print("[yellow]Immich API Key not found.[/yellow]")
            console.print("[dim]Tip: set API_KEY in your .env file to avoid re-entering it.[/dim]")
            self.API_KEY = Prompt.ask("Enter Immich API Key", password=True)

    def validate(self) -> None:
        """Raise ValueError if required config is missing."""
        if not self.IMMICH_URL or not self.API_KEY:
            raise ValueError("Missing Immich URL or API Key.")


# Module-level singleton — lazy: no I/O until first attribute access.
Config = _Config()


def get_headers() -> dict[str, str]:
    """Return HTTP headers for Immich API requests."""
    return {"x-api-key": Config.API_KEY or "", "Accept": "application/json"}
