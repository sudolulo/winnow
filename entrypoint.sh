#!/bin/bash
set -e
export PYTHONUNBUFFERED=1

# CRON_SCHEDULE controls container lifetime (decided by the runner):
#   unset          — run once and exit with the run status
#   empty string   — stay alive, run nothing (use: docker exec -it winnow winnow)
#   cron expression — run immediately, then on schedule from each completion
#
# One process owns startup, manual and scheduled lifetimes (local models unload
# after scheduled runs by default; set UNLOAD_MODELS_AFTER_RUN=false to keep
# them resident), a failed scheduled run does not stop later slots, and SIGTERM
# / SIGINT reach the runner directly (exit 143 / 130 after a cooperative stop).
exec /app/.venv/bin/winnow-runner
