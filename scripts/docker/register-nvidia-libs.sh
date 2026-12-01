#!/bin/sh
# Register the pip-installed NVIDIA library directories with the dynamic linker
# so onnxruntime-gpu's CUDA provider finds libcudart, libcudnn, libcufft, etc.
# Usage: register-nvidia-libs.sh <site-packages> [ld.so.conf.d file]
#
# Fails (instead of silently continuing) when a library directory required by
# the gpu extra is missing, the conf file cannot be written or ldconfig fails.
set -eu

site="${1:?usage: register-nvidia-libs.sh <site-packages> [conf-file]}"
conf="${2:-/etc/ld.so.conf.d/nvidia-pip.conf}"

# Directories provided by the gpu extra in pyproject.toml. Verified against the
# locked x86_64 wheels (nvidia-cuda-runtime-cu12 12.9.79, nvidia-cudnn-cu12
# 9.10.2.21, nvidia-cufft-cu12 11.4.1.4, nvidia-curand-cu12 10.3.10.19): each
# ships its shared libraries under nvidia/<name>/lib.
for name in cuda_runtime cudnn cufft curand; do
    if [ ! -d "$site/nvidia/$name/lib" ]; then
        echo "ERROR: required NVIDIA library directory missing: $site/nvidia/$name/lib" >&2
        echo "The gpu dependency install is incomplete; refusing to build an image without it." >&2
        exit 1
    fi
done

dirs=$(find "$site/nvidia" -mindepth 2 -maxdepth 2 -type d -name lib | sort)
printf '%s\n' "$dirs" > "$conf"
ldconfig
