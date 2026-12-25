"""Logging configuration for winnow."""

import logging
import os
import warnings

from rich.console import Console
from rich.logging import RichHandler

# Shared console instance - must be the same as used by Progress bars
console = Console()

# Must match Config.OUTPUT_DIR's default.
DEFAULT_OUTPUT_DIR = "./frigate_train"

NOISY_LOGGERS = (
    "urllib3",
    "PIL",
    "insightface",
    "onnxruntime",
    "matplotlib",
)


def setup_logging(verbose: bool = False, *, file_output: bool = True) -> logging.Logger:
    """Configure logging with Rich console and, unless disabled, file output.

    ``file_output=False`` (dry run, trace) creates no directory or log file.
    """
    level = logging.DEBUG if verbose else logging.INFO

    # Configure root logger; close existing handlers before replacing them
    root = logging.getLogger()
    root.setLevel(level)
    for h in root.handlers[:]:
        h.close()
        root.removeHandler(h)

    # Rich console handler - uses shared console to avoid breaking progress bars
    # Messages contain person names and other external text, so they are never markup.
    root.addHandler(RichHandler(rich_tracebacks=True, markup=False, console=console))

    # File handler; the root level above still applies, so DEBUG needs VERBOSE.
    # OUTPUT_DIR wins when set; otherwise the working directory as before, then
    # the default OUTPUT_DIR (the image's /app is read-only but /app/frigate_train
    # is writable).
    if file_output:
        output_dir = os.environ.get("OUTPUT_DIR")
        candidates = [output_dir] if output_dir else [".", DEFAULT_OUTPUT_DIR]
        file_handler = None
        error: OSError | None = None
        for log_dir in candidates:
            try:
                os.makedirs(log_dir, exist_ok=True)
                file_handler = logging.FileHandler(os.path.join(log_dir, "winnow.log"))
                break
            except OSError as exc:
                error = exc
        if file_handler is None:
            # An unwritable log location must not stop the run.
            root.warning(
                "Log file unavailable (%s); logging to the console only. "
                "Set OUTPUT_DIR to a writable directory to keep winnow.log.",
                type(error).__name__,
            )
        else:
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
            root.addHandler(file_handler)

    # Silence noisy libraries
    for lib in NOISY_LOGGERS:
        logging.getLogger(lib).setLevel(logging.WARNING)

    # Suppress Python warnings from ML libraries
    warnings.filterwarnings("ignore", category=UserWarning, module="onnxruntime")

    return root

