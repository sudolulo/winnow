# ── Base images ───────────────────────────────────────────────────────────────
#   amd64 + gpu:   NVIDIA CUDA 12.9.2 + cuDNN on Ubuntu 24.04 (highest Ubuntu NVIDIA publishes)
#   amd64 + rocm:  Ubuntu 24.04 (AMD GPU via ROCm — pass /dev/kfd and /dev/dri)
#                  Note: ROCm 6.4, which onnxruntime-rocm links against, has no 26.04 packages
#   amd64 + intel: Ubuntu 22.04 (Intel Arc / iGPU via OpenVINO — pass /dev/dri)
#                  Note: intel stays on 22.04 — Intel's GPU repo only publishes for jammy
#   amd64 + cpu:   Ubuntu 26.04 (CPU-only, ~2 GB smaller image)
#   arm64:         Ubuntu 24.04, VARIANT=cpu only (no CUDA/ROCm/OpenVINO wheels on ARM).
#                  The arm64 gpu/rocm/intel aliases exist only so the platform guard
#                  below can reject them with guidance. VARIANT defaults to cpu, so
#                  plain `docker build .` works on both amd64 and arm64.

ARG VARIANT=cpu

FROM --platform=$BUILDPLATFORM nvidia/cuda:12.9.2-cudnn-runtime-ubuntu24.04 AS base-amd64-gpu
FROM ubuntu:24.04 AS base-amd64-rocm
FROM ubuntu:22.04 AS base-amd64-intel
FROM ubuntu:26.04 AS base-amd64-cpu
FROM ubuntu:24.04 AS base-arm64-gpu
FROM ubuntu:24.04 AS base-arm64-rocm
FROM ubuntu:24.04 AS base-arm64-intel
FROM ubuntu:24.04 AS base-arm64-cpu

# ── Platform guard ────────────────────────────────────────────────────────────
#   Common ancestor of the build and runtime stages. Rejects unsupported
#   architecture/variant combinations before any package or driver step and
#   never rewrites the requested variant. Supported: amd64 cpu|gpu|rocm|intel,
#   arm64 cpu. (BuildKit may still resolve FROM/COPY references before this RUN.)

FROM base-${TARGETARCH}-${VARIANT} AS platform

ARG TARGETARCH
ARG VARIANT=cpu
COPY scripts/docker/check-platform.sh /usr/local/lib/winnow/check-platform.sh
RUN sh /usr/local/lib/winnow/check-platform.sh "$TARGETARCH" "$VARIANT"

# ── Build stage ───────────────────────────────────────────────────────────────

FROM platform AS build

ARG VARIANT=cpu
ENV DEBIAN_FRONTEND=noninteractive
# Compile bytecode at install time (uv sync and the wheel install below): the
# runtime venv is root-owned and read-only to the app user, so Python could
# never cache it at import time.
ENV UV_COMPILE_BYTECODE=1

# All base images get Python 3.13 from the deadsnakes PPA (26.04 ships 3.14 natively;
# 3.13 is used to keep dependencies tested and aligned). GNUPGHOME is isolated
# so gpg never contacts an agent socket under QEMU.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl gnupg software-properties-common \
    && GNUPGHOME=$(mktemp -d) add-apt-repository ppa:deadsnakes/ppa -y \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
    python3.13 python3.13-venv python3.13-dev \
    libgl1 libglib2.0-0 libxext6 g++ \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.13 /usr/bin/python3

COPY --from=ghcr.io/astral-sh/uv:0.13.17 /uv /usr/local/bin/uv

WORKDIR /app

# Locked third-party dependencies only (--no-install-project): winnow itself is
# installed below from its built wheel, never editable from source.
# gpu, rocm, intel: insightface also pulls in the CPU onnxruntime, which shares
# files with the accelerated builds, so the locked, hash-checked accelerated build
# is reinstalled last (same lock, no new resolution) to make its files win. rocm
# also needs the CPU module removed; see fix-rocm-onnxruntime.py.
COPY scripts/docker/fix-rocm-onnxruntime.py /usr/local/lib/winnow/fix-rocm-onnxruntime.py
COPY pyproject.toml uv.lock ./
RUN if [ "$VARIANT" = "cpu" ]; then \
        uv sync --frozen --no-dev --no-install-project --extra cpu; \
    elif [ "$VARIANT" = "rocm" ]; then \
        uv sync --frozen --no-dev --no-install-project --extra rocm && \
        uv sync --frozen --no-dev --no-install-project --extra rocm --reinstall-package onnxruntime-rocm && \
        python3 /usr/local/lib/winnow/fix-rocm-onnxruntime.py \
            /app/.venv/lib/python3.13/site-packages/onnxruntime/capi; \
    elif [ "$VARIANT" = "intel" ]; then \
        uv sync --frozen --no-dev --no-install-project --extra intel && \
        uv sync --frozen --no-dev --no-install-project --extra intel --reinstall-package onnxruntime-openvino; \
    elif [ "$VARIANT" = "gpu" ]; then \
        uv sync --frozen --no-dev --no-install-project --extra gpu && \
        uv sync --frozen --no-dev --no-install-project --extra gpu --reinstall-package onnxruntime-gpu; \
    else \
        echo "Unknown VARIANT: '$VARIANT'. Must be one of: cpu, rocm, intel, gpu" >&2; \
        exit 1; \
    fi && \
    uv cache clean

# Build backend: pyproject.toml declares an unpinned `hatchling`, so provision
# the exact hash-pinned backend from build-constraints.txt (hash-checking mode
# also rejects any unlisted transitive requirement) and build without isolation
# against it. No resolver picks the latest hatchling.
COPY build-constraints.txt ./
RUN uv venv /opt/winnow-build-backend --python /usr/bin/python3.13 && \
    uv pip install --python /opt/winnow-build-backend/bin/python --require-hashes -r build-constraints.txt && \
    uv cache clean

# Build the winnow wheel from a source tree outside /app and install it,
# non-editable and without dependency resolution, into the frozen venv.
COPY pyproject.toml LICENSE NOTICE NOTICES /src/winnow/
COPY winnow/ /src/winnow/winnow/
RUN uv build --wheel --no-build-isolation --offline \
        --python /opt/winnow-build-backend/bin/python --out-dir /dist /src/winnow && \
    uv pip install --python /app/.venv/bin/python --no-deps --offline /dist/winnow-*.whl && \
    uv pip check --python /app/.venv/bin/python

COPY entrypoint.sh scheduler.py ./
RUN chmod +x /app/entrypoint.sh

# ── Runtime stage ─────────────────────────────────────────────────────────────
#   Starts fresh from the (guarded) base image — excludes build tools (g++,
#   python3.13-dev, gnupg, software-properties-common), the build backend and
#   the source tree. winnow is imported from the venv's site-packages only.

FROM platform AS runtime

ARG VARIANT=cpu
ARG VERSION=dev
LABEL org.opencontainers.image.title="winnow" \
      org.opencontainers.image.description="Selects diverse, high-quality photos from Immich as training data for Frigate face recognition." \
      org.opencontainers.image.source="https://github.com/sudolulo/winnow" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later" \
      org.opencontainers.image.version="${VERSION}"
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl gnupg software-properties-common tini \
    && GNUPGHOME=$(mktemp -d) add-apt-repository ppa:deadsnakes/ppa -y \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
    python3.13 python3.13-venv \
    libgl1 libglib2.0-0 libxext6 tzdata \
    && apt-get purge -y --auto-remove curl gnupg software-properties-common \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.13 /usr/bin/python3

# Installed environment and launch scripts, root-owned and read-only to the
# app user (no recursive chown of the venv).
COPY --from=build /app/.venv /app/.venv
COPY --from=build /app/entrypoint.sh /app/scheduler.py /app/
COPY --from=build /usr/local/bin/uv /usr/local/bin/uv
COPY scripts/smoke_artifact.py /app/scripts/smoke_artifact.py

# NVIDIA: register the pip-installed nvidia lib/ dirs with ldconfig so
# onnxruntime-gpu finds libcudart, libcudnn, libcufft, etc. Fails the build if a
# required directory is missing or ldconfig fails. Other variants skip it.
COPY scripts/docker/register-nvidia-libs.sh /usr/local/lib/winnow/register-nvidia-libs.sh
RUN if [ "$VARIANT" = "gpu" ]; then \
        sh /usr/local/lib/winnow/register-nvidia-libs.sh \
            "$(/app/.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"; \
    fi
# Intel: install GPU compute runtime so OpenVINO EP can target Intel Arc / iGPU.
# onnxruntime-openvino bundles OpenVINO itself; only the userspace GPU driver
# (OpenCL ICD + Level Zero) is needed from the OS.
# These packages aren't in Ubuntu 22.04 main, so this block adds Intel's
# official GPU repo first, then installs. libze-intel-gpu1 was renamed to
# level-zero in Intel's repo.
RUN if [ "$VARIANT" = "intel" ]; then \
        apt-get update \
        && apt-get install -y --no-install-recommends curl gnupg \
        && curl -fsSL https://repositories.intel.com/graphics/intel-graphics.key \
           | gpg --dearmor > /usr/share/keyrings/intel-graphics.gpg \
        && echo "deb [arch=amd64 signed-by=/usr/share/keyrings/intel-graphics.gpg] \
https://repositories.intel.com/graphics/ubuntu jammy flex" \
           > /etc/apt/sources.list.d/intel-graphics.list \
        && apt-get update \
        && apt-get install -y --no-install-recommends \
               intel-opencl-icd intel-level-zero-gpu level-zero \
        && apt-get remove -y --autoremove curl gnupg \
        && rm -rf /var/lib/apt/lists/*; \
    fi

# AMD: onnxruntime-rocm bundles no ROCm libraries, and without them it silently
# runs on the CPU. Stay on ROCm 6.4: 7.x has different library versions. The pin
# prefers AMD's packages over Ubuntu's own builds of the same names. rocm-smi-lib
# pulls in Ubuntu's python3, which takes over the /usr/bin/python3 link the venv uses.
RUN if [ "$VARIANT" = "rocm" ]; then \
        apt-get update \
        && apt-get install -y --no-install-recommends curl gnupg \
        && curl -fsSL https://repo.radeon.com/rocm/rocm.gpg.key \
           | gpg --dearmor > /usr/share/keyrings/rocm.gpg \
        && echo "deb [arch=amd64 signed-by=/usr/share/keyrings/rocm.gpg] \
https://repo.radeon.com/rocm/apt/6.4.4 noble main" \
           > /etc/apt/sources.list.d/rocm.list \
        && printf 'Package: *\nPin: release o=repo.radeon.com\nPin-Priority: 600\n' \
           > /etc/apt/preferences.d/rocm \
        && apt-get update \
        && apt-get install -y --no-install-recommends \
               hip-runtime-amd hipblas hipfft miopen-hip rocm-smi-lib roctracer \
        && ln -sf /usr/bin/python3.13 /usr/bin/python3 \
        && echo /opt/rocm/lib > /etc/ld.so.conf.d/rocm.conf && ldconfig \
        && apt-get remove -y --autoremove curl gnupg \
        && rm -rf /var/lib/apt/lists/*; \
    fi

# Refuse to ship an image whose inference stack cannot load (e.g. an
# onnxruntime-gpu built for a CUDA major the image lacks), which would otherwise
# run with no embeddings. Import-only: no GPU, model or network needed.
COPY scripts/docker/check-inference-stack.py /usr/local/lib/winnow/check-inference-stack.py
RUN /app/.venv/bin/python /usr/local/lib/winnow/check-inference-stack.py "$VARIANT"

# App user 568:568 owns only the writable paths: data, staged output, the legacy
# CACHE_DIR location and the model cache (also the defaults for named volumes).
RUN groupadd -g 568 apps && useradd -u 568 -g apps -m -s /bin/bash appuser \
    && install -d -o 568 -g 568 /app/data /app/frigate_train /app/.if_cache /models /models/.insightface

WORKDIR /app
USER appuser
ENV INSIGHTFACE_HOME=/models/.insightface
# So `docker exec -it winnow winnow` finds the console script.
ENV PATH="/app/.venv/bin:${PATH}"

# Local-only check of the runner's private status file (process identity,
# fresh heartbeat, mode-appropriate phase); no service contact or model load.
HEALTHCHECK --interval=60s --timeout=5s --start-period=120s --retries=3 \
    CMD ["/app/.venv/bin/winnow-health"]
ENTRYPOINT ["tini", "--", "/app/entrypoint.sh"]
