#!/bin/sh
# Validate the image's target architecture / backend variant before any package
# or driver step runs. Usage: check-platform.sh <TARGETARCH> <VARIANT>
#
# Supported: amd64 with cpu, gpu (NVIDIA, the default), rocm or intel; arm64
# with cpu only. Unsupported requests fail here; the build never silently
# switches to a different backend.
set -eu

arch="${1-}"
variant="${2-}"

case "$arch/$variant" in
    amd64/cpu | amd64/gpu | amd64/rocm | amd64/intel | arm64/cpu)
        exit 0
        ;;
    arm64/gpu | arm64/rocm | arm64/intel)
        {
            echo "ERROR: VARIANT=$variant is not supported on ARM64 (linux/arm64)."
            echo "ARM64 images are CPU-only: there are no CUDA, ROCm or OpenVINO onnxruntime wheels for it."
            if [ "$variant" = "gpu" ]; then
                echo "VARIANT defaults to gpu (NVIDIA, amd64 only), so ARM64 builds must set it explicitly."
            fi
            echo "Rebuild with --build-arg VARIANT=cpu, for example:"
            echo "  docker buildx build --platform linux/arm64 --build-arg VARIANT=cpu -t winnow:cpu ."
        } >&2
        exit 1
        ;;
    *)
        {
            echo "ERROR: unsupported platform/variant combination: TARGETARCH='$arch' VARIANT='$variant'."
            echo "Supported: amd64 with VARIANT=cpu, gpu (default), rocm or intel; arm64 with VARIANT=cpu."
        } >&2
        exit 1
        ;;
esac
