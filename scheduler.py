#!/usr/bin/env python3
"""Compatibility shim for ``python scheduler.py``.

The packaged runner (``winnow-runner``) now owns startup, manual and scheduled
lifetimes, status and signal handling; this file keeps the old invocation
working without a separate lifecycle. Note: with CRON_SCHEDULE unset the
runner runs once and exits instead of failing as the old scheduler did.
"""

from winnow.runner import main

if __name__ == "__main__":
    raise SystemExit(main())
