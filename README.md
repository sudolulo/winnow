# winnow

[![Tests](https://git.arch.fyi/flan/winnow/actions/workflows/test.yml/badge.svg?branch=main)](https://git.arch.fyi/flan/winnow/actions)

> **Note:** winnow's approach to training Frigate face recognition is not an officially documented workflow — results may vary.

> **Early Development — Use With Caution**
> winnow is in an unfinished state and maturing. Features that modify your Frigate training data — quality replacement, stale mapping cleanup — can remove images from your dataset and are not yet battle-tested at scale. Review the logs after each run and keep backups of your Frigate face training directory until you are confident in the results.

**Docs:** [Setup](https://github.com/sudolulo/winnow/wiki/Setup) · [Troubleshooting](https://github.com/sudolulo/winnow/wiki/Troubleshooting) · [FAQ](https://github.com/sudolulo/winnow/wiki/FAQ)

The wiki is partly out of date (for example, the `MAX_AUTO_IMAGES` default and the tracker format). Where it differs from this README, follow the README.

`winnow` pulls photos from your [Immich](https://immich.app) library, selects the most diverse and highest-quality subset using AI embeddings, and delivers them as training data for [Frigate](https://frigate.video)'s face recognition.

The best Frigate training data is images you curate manually — photos taken specifically for recognition, in controlled conditions, uploaded directly through Frigate's UI. Winnow is meant to supplement people in your library, not replace manual training. In some cases one has people they would like to recognize that do not occur in detections often enough to train a diverse dataset. This is meant to fill that gap.

> **winnow only touches files it uploaded.** Faces added to Frigate manually through its UI are never deleted, replaced, or modified — not by quality replacement, not by `RESET_PERSON`, not by stale cleanup. Your manually curated images are always the primary dataset; winnow only adds to it.

---

## How It Works

```
Immich library
      │
      ▼
1. Fetch all assets tagged with this person
      │
      ▼
2. Filter by recency (YEARS_FILTER) and skip already-uploaded
   and rejected assets (persistent tracker in DATA_DIR)
      │
      ▼
3. Quality filter — download preview thumbnails and reject:
   • Blurry images (Laplacian variance)
   • Grayscale / infrared (channel similarity)
   • Over- or underexposed
   • Low detection confidence
   • Faces below the minimum pixel size in the original image
      │
      ▼
4. Compute embeddings from the same preview thumbnails
   • Local InsightFace (ArcFace / Buffalo_L, detection + recognition modules)
     → 512-dim vector, or remote Immich ML (IMMICH_ML_URL)
      │
      ▼
5. Clean-up before selection
   • Outlier removal — with five or more faces, drops those that do not
     resemble the person's other photos, usually someone Immich mislabelled
   • Near-duplicate removal — a greedy cosine-distance pass drops burst shots
     and near-identical photos, keeping the highest-quality image of each group
      │
      ▼
6. Diversity selection
   • K-Medoids clustering → one representative per natural group
   • Farthest Point Sampling → fill remaining slots with maximally spread picks
   • Hard example weighting — low-confidence detections get a distance boost
     so unusual angles and harder looks are preferred over easy frontals
     (inactive on Immich versions that return no face confidence, such as v4.0.1)
   • Adaptive mode: stops when the next candidate is too similar to those already
     selected (distance threshold = 20 % of median pairwise distance)
      │
      ▼
7. Download full-resolution originals from Immich (falling back to its
   full-size rendition, then the preview)
      │
      ▼
8. Crop and process — EXIF-corrected, landmark-aligned 112×112 crop (ArcFace format);
   with the Immich ML backend, an unaligned bounding-box crop with FACE_MARGIN
      │
      ▼
9. Deliver — upload crops to Frigate's face registration API
   ↳ if Frigate already has any face enrolled, of anyone, every crop is
     scored by Frigate before the first upload; a crop Frigate confidently
     recognizes as someone else is skipped and reported
   ↳ below MAX_AUTO_IMAGES — upload, unless the novelty gate
     (FRIGATE_SCORE_CEILING) determines the candidate is already
     covered by the current training set
   ↳ at cap + QUALITY_REPLACEMENT=true — with Frigate scoring active,
     swap the most redundant tracked image (highest pre-upload recognize
     score) if the candidate is more novel (lower score); falling back to
     blur-score comparison when no Frigate scores are available; manually
     added files are never touched
   ↳ at cap + QUALITY_REPLACEMENT=false — skip this person
```

Uploaded and rejected asset IDs are persisted across runs in two JSON files (`frigate_uploaded_ids.json` and `frigate_rejected_ids.json` in `DATA_DIR`). New eligibility marks are scoped to the configured Immich/Frigate endpoint pair and stable Immich person ID, so one person's new mark does not exclude another person sharing that photo. Historical name-keyed exclusions remain conservative for that exact name, and old identity-unknown flat IDs remain exclusions for everyone. `RETRY_REJECTED=true` bypasses rejected eligibility, never uploaded eligibility.

Use one `DATA_DIR` per service pair; reuse across pairs or mixed old/new writers is unsupported. Existing history, unknown fields, scores and filename mappings are retained without automatic identity or ownership promotion. Scoped eligibility is not proof of remote file ownership. When Frigate is absent, existing name-based staging behavior remains. Paired execution requires a nonempty stable person ID and validates the job list before processing or upload.

**Downgrade warning:** older code ignores new scoped sections and may reselect newly marked photos. Source rollback is not state rollback or a safe unattended downgrade; retain tracker backups and do not mix writer versions. No automatic export, reset, remote adoption or filename-mapping migration is performed.

---

## Running in Docker

### Image Tags

| Tag | Arch | Acceleration |
| :-- | :-- | :-- |
| `:latest`, `:cpu` | amd64 + arm64 | **Default** · CPU only · ~2 GB smaller · no GPU required (pairs well with `IMMICH_ML_URL`) |
| `:gpu` | amd64 | NVIDIA CUDA 12.9.2 · requires [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) |
| `:rocm` | amd64 | AMD ROCm 6.4 · pass `/dev/kfd` + `/dev/dri` · not yet tested on a real GPU |
| `:intel` | amd64 | Intel Arc / iGPU via OpenVINO · pass `/dev/dri`, set `OPENVINO_DEVICE=GPU` · not yet tested on a real GPU |

The same images, with the same tags, are published to `ghcr.io/sudolulo/winnow` and `git.arch.fyi/flan/winnow`. The examples use the first.

### Quick Start

**CPU (default — `:latest` / `:cpu`):**
```yaml
services:
  winnow:
    image: ghcr.io/sudolulo/winnow:latest
    environment:
      - IMMICH_URL=http://192.168.1.10:2283
      - API_KEY=your-immich-api-key
      - FRIGATE_URL=http://192.168.1.10:5000
      - CRON_SCHEDULE=0 3 * * 0
      # Optional: reuse Immich ML for face embeddings (0 local model RAM/VRAM)
      # - IMMICH_ML_URL=http://immich_machine_learning:3003
    volumes:
      - /path/to/models:/models    # INSIGHTFACE_HOME — persists Buffalo_L model (~300 MB)
      - /path/to/data:/app/data
      - /path/to/output:/app/frigate_train
    mem_limit: 2g
    stop_grace_period: 60s         # let an in-flight upload finish on docker stop
```

**NVIDIA (`:gpu`):** use `image: ghcr.io/sudolulo/winnow:gpu` and add:
```yaml
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
```

**AMD (`:rocm`):** use `image: ghcr.io/sudolulo/winnow:rocm` and add:
```yaml
    devices:
      - /dev/kfd
      - /dev/dri
    group_add:
      - "44"     # host GID of video:  getent group video | cut -d: -f3
      - "993"    # host GID of render: getent group render | cut -d: -f3
```

**Intel (`:intel`):** use `image: ghcr.io/sudolulo/winnow:intel` and add:
```yaml
    devices:
      - /dev/dri
    group_add:
      - "993"    # host GID of render: getent group render | cut -d: -f3
```
Add `OPENVINO_DEVICE=GPU` to the `environment:` list; without it, inference runs on the CPU.

`group_add` needs your host's numeric group IDs, because group names are looked up inside the image. Replace the example numbers with the output of the commands shown.

See [compose.yml](compose.yml) for the full annotated example. Before the first start:

- **Folders:** the container runs as UID/GID 568, so the mounted folders must be writable by it: `sudo chown -R 568:568 /path/to/models /path/to/data /path/to/output`.
- **Variables:** only variables listed under `environment:` in `compose.yml` reach the container. A `.env` file only fills in the `${...}` values there.
- **Frigate:** winnow sends no login to Frigate, so `FRIGATE_URL` must point to its unauthenticated port 5000, reachable only on a trusted network. See [SECURITY.md](SECURITY.md#deployment).

### Building the image yourself

Supported architecture/backend combinations:

| Architecture | `VARIANT` |
| :-- | :-- |
| amd64 | `cpu` (default), `gpu` (NVIDIA), `rocm`, `intel` |
| arm64 | `cpu` (default, only supported variant) |

`VARIANT` defaults to `cpu`, so plain `docker build .` builds the CPU image on both `amd64` and `arm64`. To build an accelerated image on `amd64`, pass `--build-arg VARIANT=gpu` (or `rocm` / `intel`):

```sh
docker build --build-arg VARIANT=gpu -t winnow:gpu .
```

An ARM64 build with `VARIANT` explicitly set to `gpu`, `rocm`, or `intel` stops at the first build step with `--build-arg VARIANT=cpu` guidance instead of silently producing a CPU image under an accelerator name. Unknown architectures or variants also fail the build.

The image installs winnow as a real wheel (built with the exact, hash-pinned build backend in `build-constraints.txt`) into the locked virtual environment, so the package is imported from `/app/.venv` site-packages; `PYTHONPATH=/app` is no longer set and the source tree is not copied into the image. `/app/scripts/smoke_artifact.py` checks the installed artifact offline (package origin and version, library imports, `--help` of all console scripts) without services, models or network:

```sh
docker build -t winnow:cpu .
docker run --rm --network none --entrypoint /app/.venv/bin/python winnow:cpu /app/scripts/smoke_artifact.py
```

The container runs as UID/GID `568`. Its writable app paths (`/app/data`, `/app/frigate_train`, `/app/.if_cache` for legacy `CACHE_DIR`, `/models` and `/models/.insightface`) and home directory are owned by that user; `/app` and the virtual environment are root-owned and read-only to it. Point `DATA_DIR`/`OUTPUT_DIR` at those paths or at mounted volumes writable by UID 568. Accelerator variants are built but not hardware-tested by this smoke.

### Scheduling

`CRON_SCHEDULE` controls container lifetime:

| `CRON_SCHEDULE` value | Behaviour |
| :-- | :-- |
| *(unset)* | Run once on startup, then exit. Also set `restart: "no"`; with `unless-stopped`, Docker restarts the container and winnow runs again endlessly |
| *(empty string)* | Stay alive, run nothing — trigger manually with `docker exec -it winnow winnow` |
| Cron expression | Run on startup, then repeat on schedule (`compose.yml` uses `0 3 * * 0`, Sundays at 3 AM) |

Schedules use the time zone in `TZ`, for example `TZ=America/New_York`, and follow its daylight saving changes. Without `TZ` the container uses UTC.

In scheduled mode the process stays resident between runs; local embedding models are unloaded after each run by default (`UNLOAD_MODELS_AFTER_RUN=true`) to release RAM/VRAM while idle. The first non-dry run that needs local embeddings after a fresh install downloads InsightFace Buffalo_L (~300 MB) unless using `IMMICH_ML_URL`; subsequent runs use the cached model from the mounted volume.

#### Runner, health and shutdown

The container entrypoint `exec`s one packaged process, `winnow-runner`, which owns all three lifetimes (`python scheduler.py` still works as a shim for it). The startup run, manual idling and scheduled runs share that process; set `UNLOAD_MODELS_AFTER_RUN=false` to keep local models loaded between scheduled runs. In scheduled mode the next slot is computed from when the previous run *finished*; slots missed during a long run are skipped, not caught up. A failed run is logged with its exit status and later slots still run. An invalid cron expression or true/false setting exits `1` before the runner ever reports healthy. Manual mode no longer uses `sleep infinity`: the runner idles until it is stopped. `TRACE_CROP_SIZE` remains a one-shot debug command in run-once and scheduled modes; in manual mode it is ignored as before.

The runner keeps a private status file in an app-owned `/tmp/winnow-*` directory (mode `0700`, file `0600`, written atomically) or in `WINNOW_STATUS_DIR` if you set one; that directory must already exist, be owned by the container user and not be group/world accessible or a symlink, otherwise the runner exits `1`. The Docker `HEALTHCHECK` runs `winnow-health`, which reads only that file and `/proc/<pid>/stat` (for process identity): it never contacts Immich or Frigate and never loads a model. It reports healthy only when exactly one status file belongs to a live runner (PID plus process start time, so a reused PID does not count), the mode matches `CRON_SCHEDULE`, the phase is appropriate for that mode and the heartbeat (refreshed every 10 s, also during a run) is at most 120 s old. Missing, stale, symlinked, wrongly owned or permissioned, malformed or ambiguous status is unhealthy. Health is liveness only: a failed last run stays healthy, and `winnow-health` prints that the last run failed. Use the logs and run exit statuses for run success.

Set `WINNOW_HTTP_PORT` (for example `9108`) to also serve two read-only pages from the runner. They are off by default, need no login and contain no names, IDs, URLs or settings; still, publish the port only on a trusted network.

| Path | Response |
| :--- | :--- |
| `/health` | The `winnow-health` check as JSON: `200` when healthy, `503` when not |
| `/metrics` | Prometheus text format, see below |

| Metric | Type | Meaning |
| :--- | :--- | :--- |
| `winnow_jobs_processed_total` | counter | Person jobs (one person's selected photos in one run) carried through to the end, with or without failures. A job cut short by a stop or a crash is not counted |
| `winnow_queue_depth` | gauge | Person jobs waiting or in progress. `0` while photos are still being selected and between runs |
| `winnow_last_success_timestamp_seconds` | gauge | Unix time the last run with exit status `0` finished, including runs that found nothing new and dry runs; `0` if there was none since the runner started |

Values start again at zero when the container restarts. Runs started with `docker exec ... winnow` are separate processes and are not counted. An invalid port, or one already in use, stops the runner with exit status `1`.

SIGTERM (`docker stop`) and SIGINT request a cooperative stop. No new Immich or Frigate request starts afterwards: not a retry, a redirect, the next asset or person, a replacement delete, a reset delete or a queued thumbnail download. The one exception is a single listing of the person's Frigate folder, so that an upload already sent can be matched to its file. A request that is already in flight is **not** cancelled. Its response and that asset's local bookkeeping (tracker mark and batch flush) complete, then the runner exits `143` (SIGTERM) or `130` (SIGINT). The run's summary records `cancelled`. Docker's default stop timeout is 10 s while an upload may take up to 30 s, so the bundled `compose.yml` sets `stop_grace_period: 60s`; keep it longer than your slowest request if you run the image another way. If the stop arrives before a replaced image is deleted, the person stays one image over the cap and the next run finishes the delete. An interrupted `RESET_PERSON=*` keeps the tracker for people whose files were not yet deleted.

Not provided: there is no run lease (a manual `docker exec ... winnow` can overlap a scheduled run), no journal and no crash recovery, and an in-flight remote write is not undone or confirmed. The status file is not proof of ownership of any remote file. A runner killed with SIGKILL or out of memory leaves its `/tmp/winnow-*` directory behind; health ignores it, and it disappears when the container is recreated.

---

## Environment Variables

True/false settings accept `true`/`false`, `1`/`0`, `yes`/`no`, `y`/`n` and `on`/`off` in any case. Blank means the default; any other value stops winnow with a configuration error.

### Connection

| Variable | Default | Description |
| :--- | :--- | :--- |
| `IMMICH_URL` | *(required)* | Full URL to your Immich instance |
| `API_KEY` | *(required)* | Immich API key. Minimum permissions: `person.read`, `face.read`, `asset.read`, `asset.view`, `asset.download`; add `person.statistics` to compare duplicate people and `person.merge` for `MERGE_DUPLICATE_PEOPLE` |
| `FRIGATE_URL` | *(unset)* | Frigate URL, using its unauthenticated port 5000 — required for face upload; omit to skip |

### Mode & Strategy

| Variable | Default | Description |
| :--- | :--- | :--- |
| `STRATEGY` | `adaptive` | `adaptive` (legacy alias: `auto`) — embedding-based diversity selection, stops when candidates become redundant; `standard` — up to 30 images; `broad` — up to 100 images; `skip` — skip all people. Unattended runs are also capped by `MAX_AUTO_IMAGES` (default 5), so raise that to get more |
| `LIMIT` | *(unset)* | Image count — overrides `STRATEGY`, and is capped by `MAX_AUTO_IMAGES` in the same way |
| `AUTO_MODE` | *(auto)* | Skip interactive prompts and process all people unattended — auto-detected when no TTY is present (Docker, cron); set `true` to force in a terminal |
| `VERBOSE` | `false` | Write DEBUG messages to the console and `winnow.log`; otherwise both start at INFO |

### People Filtering

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ONLY_PEOPLE` | *(unset)* | Comma-separated whitelist — process, and merge, only these people |
| `SKIP_PEOPLE` | *(unset)* | Comma-separated list — never process or merge these people |
| `MIN_FACE_COUNT` | `3` | Skip people with fewer than N tagged assets in Immich |
| `MERGE_DUPLICATE_PEOPLE` | `false` | Permanently merge Immich people who have the same name before processing. When `false`, only the record with the most assets is processed and the others are skipped with a warning |
| `YEARS_FILTER` | `10` | Include images strictly newer than N years; `0` disables the date filter |

Structured search is used on stable Immich v3.4.2 and later (checked against the v3.4.2 and v4.0.1 sources). Older, prerelease or undetectable versions use the legacy search contract. Both paths retain client-side filtering using the selected cutoff.

> **Duplicate people detection** — winnow warns at startup if the same name appears on multiple Immich person records (a common side-effect of Immich's face clustering creating separate pools for the same individual). By default (`false`) it logs the duplicates, keeps only the person with the most assets, and skips the rest — no data is changed. Set `MERGE_DUPLICATE_PEOPLE=true` to permanently merge each duplicate group inside Immich (the person with the most assets absorbs the others; if the counts cannot be read, that group is not merged and the run reports an error). **This modifies Immich and cannot be undone.** Only enable it once you've verified the duplicates are actually the same person.

### Image Quality

| Variable | Default | Description |
| :--- | :--- | :--- |
| `MAX_AUTO_IMAGES` | `5` | Maximum winnow-managed images per person in Frigate. Applies to every `STRATEGY` and to `LIMIT`. Images you add in Frigate yourself are not counted |
| `QUALITY_REPLACEMENT` | `true` | When at cap, swap a weaker tracked image for a better candidate. With Frigate scoring active, targets the most redundant image (highest pre-upload recognize score); otherwise uses blur score. Never touches manually added Frigate files. Set `false` to skip people at cap |

#### Advanced Tuning *(calibrated — do not adjust)*

These defaults are tuned for Frigate's ArcFace requirements. winnow will warn on launch if any are set, except the three `MAX_*` limits and values that mean off (such as `false` or `0`). Image quality issues caused by non-default values will not be investigated.

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ENABLE_FRIGATE_SCORES` | `true` | Call Frigate's recognize endpoint pre-upload to store diversity scores used for quality replacement. Adds ~200 ms per upload. Disabling also disables the below-cap novelty gate and the wrong-person check |
| `FRIGATE_SCORE_CEILING` | *(unset)* | Below-cap novelty gate. Unset: dynamic — skips candidates whose Frigate score exceeds the most-redundant tracked file's score, auto-calibrates each run. `0`: disable entirely. Positive value (e.g. `0.85`): fixed hard ceiling |
| `MIN_FACE_WIDTH` | `90` | Minimum face crop width in pixels |
| `FACE_MARGIN` | `0.15` | Padding around bounding box crop (fraction of face size) |
| `ENABLE_FACE_ALIGNMENT` | `true` | Align to ArcFace 112×112 format using facial landmarks. Needs the local embedding backend; with `immich-ml`, crops are not aligned |
| `USE_FULL_RESOLUTION` | `true` | Download full-resolution originals rather than previews. If an original cannot be used, winnow tries Immich's full-size rendition, then the preview |
| `MAX_MEDIA_BYTES` | `67108864` | Positive per-response streamed byte limit (64 MiB); an oversized original falls back to Immich's smaller renditions |
| `MAX_IMAGE_PIXELS` | `40000000` | Positive image pixel limit checked before pixel decoding |
| `MAX_IMAGE_DIMENSION` | `16384` | Positive maximum image width or height checked before pixel decoding |
| `MIN_CONFIDENCE` | `0.7` | Minimum Immich face detection confidence. No effect on Immich v3.4.2 to v4.0.1, which do not return a face confidence |
| `BLUR_THRESHOLD` | `120.0` | Laplacian variance threshold — lower accepts more blur |

### GPU & Models

| Variable | Default | Description |
| :--- | :--- | :--- |
| `EMBEDDING_BACKEND` | `auto` | Face embedding backend: `auto` (uses `immich-ml` when `IMMICH_ML_URL` is set, otherwise `local`), `local`, or `immich-ml` |
| `IMMICH_ML_URL` | *(unset)* | Base URL of an existing Immich Machine Learning container (e.g. `http://immich_machine_learning:3003`). Reuses Immich's `buffalo_l` model with zero local GPU VRAM or ONNX model RAM; use the `:cpu` image without GPU passthrough. Crops are then not landmark-aligned (see `ENABLE_FACE_ALIGNMENT`). If the server cannot be reached, photos are picked spread over time instead |
| `IMMICH_ML_MODEL` | `buffalo_l` | Facial-recognition model name sent to Immich ML `/predict` |
| `IMMICH_ML_TIMEOUT` | `30` | Timeout in seconds for Immich ML `/predict` requests |
| `UNLOAD_MODELS_AFTER_RUN` | `true` | Unload local InsightFace models after each scheduled run so idle containers release RAM and GPU VRAM |
| `FORCE_CPU` | `false` | Disable GPU — fall back to CPU for all inference |
| `OPENVINO_DEVICE` | `CPU` | Intel variant only: set `GPU` to use Arc or iGPU; default runs on CPU |
| `ENABLE_CACHE` | `true` | Currently has no effect: the embedding cache is bypassed and embeddings are recomputed each run (see the cache note under [Exit status and dry run](#exit-status-and-dry-run)) |
| `DATA_DIR` | `data` | Path for embedding cache and upload tracker JSON files |
| `INSIGHTFACE_HOME` | `~/.insightface` (`/models/.insightface` in Docker) | InsightFace model cache path (Buffalo_L) |

### Output

| Variable | Default | Description |
| :--- | :--- | :--- |
| `OUTPUT_DIR` | `./frigate_train` | Directory where face crops are staged before upload and, when set, where `winnow.log` is written. In Docker, mount a volume at `/app/frigate_train` (the default). When unset, `winnow.log` goes to the working directory as before; if that is not writable (the image's `/app` is read-only), it goes to `./frigate_train/winnow.log` instead, and if neither is writable winnow logs to the console only and says so. **`OUTPUT_DIR/<person>` is deleted and recreated each time that person is processed**, so keep nothing of your own there. |

### Tracker Overrides *(one-shot — remove after use)*

| Variable | Default | Description |
| :--- | :--- | :--- |
| `DRY_RUN` | `false` | Read-only preview: never resets, merges, persists counts, stages crops, uploads or writes a log file. It still reads Immich and may download bounded preview images; see [Exit status and dry run](#exit-status-and-dry-run) |
| `RETRY_REJECTED` | `false` | Re-attempt all previously rejected assets (low-confidence skips, Frigate rejections, and other permanent exclusions) |
| `RESET_PERSON` | *(unset)* | Set to a person's name to clear their upload history and delete their winnow-managed Frigate training files so the next run starts fresh. Set to `*` to reset all tracked people at once. Manually added Frigate files are never touched |
| `TRACE_CROP_SIZE` | *(unset)* | Debug: print all tracked crops whose width or height matches this pixel value, then exit |

### Scheduling

| Variable | Default | Description |
| :--- | :--- | :--- |
| `CRON_SCHEDULE` | *(unset)* | Unset = run once and exit; empty = stay alive; cron expression = scheduled |
| `TZ` | *(UTC in the container)* | Time zone name for `CRON_SCHEDULE`, such as `Europe/London`. An unknown name logs a warning and uses UTC |
| `WINNOW_STATUS_DIR` | *(unset)* | Optional existing private directory (owned by the container user, mode `0700`, not a symlink) for the runner status file; default is a fresh private `/tmp/winnow-*` directory |
| `WINNOW_HTTP_PORT` | *(unset)* | Port for the runner's read-only `/health` and `/metrics` pages; unset or blank turns them off |

---

## Local Install

```bash
git clone https://github.com/sudolulo/winnow.git
cd winnow
uv sync --extra cpu        # or: gpu (NVIDIA), rocm (AMD), intel (Arc / iGPU)
uv run --extra cpu winnow  # use the same extra
```

Choose the extra that matches your hardware; without one, inference runs on the CPU. Because InsightFace also pulls in the CPU ONNX Runtime (which shares files with the accelerated builds), reinstall the accelerated package last for `gpu`, `rocm` or `intel`:

- `gpu`: `uv sync --extra gpu --reinstall-package onnxruntime-gpu`
- `intel`: `uv sync --extra intel --reinstall-package onnxruntime-openvino`
- `rocm`: `uv sync --extra rocm --reinstall-package onnxruntime-rocm` and then `python scripts/docker/fix-rocm-onnxruntime.py <venv>/lib/python3.13/site-packages/onnxruntime/capi` (see `Dockerfile` for details)

Requires Python 3.13+ and [uv](https://astral.sh/uv). An NVIDIA, AMD, or Intel GPU is recommended — CPU mode works but embedding computation is slower.

When run with a terminal attached, winnow starts an interactive session: select which people to process and choose a strategy (adaptive, standard, broad, or a custom count) per person. Without a TTY — Docker, cron, or `AUTO_MODE=true` — it processes all people unattended using the configured defaults.

---

## Requirements

- **Immich** v1.106 or later. The API calls are checked against the v3.4.2 and v4.0.1 sources.
- **Frigate** v0.16 or later with face recognition enabled. The API calls are checked against the v0.18.4 source.
- **Python** 3.13 for a local install (the Docker images include it).
- **GPU** recommended: NVIDIA (CUDA), AMD (ROCm) or Intel (Arc / iGPU via OpenVINO).

Older versions in these ranges are expected to work but are not tested individually.

People must be named in Immich. If Immich has no named people but winnow has handled some before, for example after Immich rebuilt its face data, the run fails and asks you to name them again.

---

## Behaviour Details

### Photo selection

- Only the named person's own face box is used. If it is missing, the photo is reported as a failure and retried on the next run. If Immich assigns several faces in one photo to the same person, the photo is skipped (`target_ambiguous`) without failing the run; correct the faces in Immich to use it.
- A crop that Frigate matches to a different person at or above its `unknown_score` is skipped (`matches_other_person`) and not rejected, so a later run can accept it. This needs `ENABLE_FRIGATE_SCORES` and at least one face, of anyone, already in Frigate. If Frigate gives no answer, the crop is not uploaded and is retried on the next run (`identity_unverified`).
- If no detected face overlaps the named person's box, the photo is skipped (`no_usable_face`) instead of using a neighbour's face. With the `immich-ml` backend this check runs only during selection, not again when cropping.
- If face recognition is turned off in Frigate, the run fails before reading Immich (`frigate_face_recognition_off`).
- Videos and multi-frame images are skipped.
- If an original is too large or cannot be decoded, winnow uses the full-size rendition Immich generated, then the preview.
- `MIN_FACE_COUNT` counts tagged photos before the date filter.
- Embeddings are recomputed on every run. The on-disk cache is currently bypassed, and old cache files are left alone.

### Network requests

Redirects are followed only for reads, at most three times, and only within the configured server address. Logs leave out response bodies and raw error text.

### Exit status and dry run

Every run ends with a summary of what was staged, uploaded, skipped, rejected or failed, and one of these exit statuses:

| Status | Meaning |
| :--- | :--- |
| `0` | No failures: includes a valid empty library, nothing eligible, and neutral skips (at cap, already covered, not better than a replacement target, low confidence, no usable face, video). |
| `2` | Failures plus useful work: at least one upload accepted by Frigate (when `FRIGATE_URL` is set), or at least one crop staged when Frigate is intentionally not configured. |
| `1` | Failures without useful work, or a configuration, Immich read, merge or job-building error. Staged crops alone do not count when an upload was required. |
| `130` | Interrupted with Ctrl-C (or SIGINT to `winnow-runner`). |
| `143` | `winnow-runner` stopped by SIGTERM (for example `docker stop`). |

`uploaded` means Frigate accepted the image. If winnow then fails to record it, the run reports both and does not upload it again in that run. In scheduled mode a failed run is logged and the schedule continues.

`DRY_RUN=true` changes nothing in Immich, Frigate or the tracker, and writes no crops or log file. It ignores `RESET_PERSON` and never merges people. It still reads Immich and may download previews. It does not load the face model, so the preview usually picks photos spread over time instead of by embedding.

### Known limitations

- Do not run two instances at once. Nothing prevents a manual run from overlapping a scheduled one.
- Frigate does not return the filename of an upload, so winnow works it out from the folder listing. If something else adds faces for the same person at the same moment, those uploads stay unmapped and cannot be replaced later.
- After a timeout or server error, winnow checks for about 7 seconds whether Frigate kept the image before sending it again. If Frigate saves it later than that, a duplicate is possible.
- `RESET_PERSON` clears the tracker even if Frigate fails to delete the files. Remove those files in Frigate's UI.

---

## Getting Help

- **[GitHub Discussions](https://github.com/sudolulo/winnow/discussions)** — questions, setup help, and general discussion
- **[Wiki](https://github.com/sudolulo/winnow/wiki)** — setup guide, troubleshooting, and FAQ
- **[Issues](https://github.com/sudolulo/winnow/issues)** — bugs and feature requests only

---

## Attribution

Based on [if_curator](https://github.com/ds-sebastian/if_curator) by Sebastian, licensed MIT.

## Support

If winnow is useful to you, consider supporting development via
[GitHub Sponsors](https://github.com/sponsors/sudolulo) or [Ko-fi](https://ko-fi.com/sudolulo).
