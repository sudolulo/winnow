"""Fail the image build when the installed inference stack cannot load.

Usage: python check-inference-stack.py <variant>

Imports InsightFace's face-analysis entry point and onnxruntime exactly as the
app does, so a wheel built against a runtime the image lacks (for example an
onnxruntime-gpu that needs libcudart.so.13 on a CUDA 12 image) stops the build
instead of shipping an image that silently falls back to time-spread selection.
Each accelerated variant must have its execution provider compiled in: the CPU
onnxruntime that insightface depends on shares files with the accelerated builds
and can silently replace them. For the gpu and rocm variants the CUDA 12 or ROCm 6
user-space libraries the provider links against must load through the dynamic
linker. No GPU, model or network is required.
"""

import ctypes
import sys

REQUIRED_PROVIDER = {
    "gpu": "CUDAExecutionProvider",
    "rocm": "ROCMExecutionProvider",
    "intel": "OpenVINOExecutionProvider",
}
REQUIRED_LIBRARIES = {
    "gpu": ["libcudart.so.12", "libcudnn.so.9", "libcufft.so.11", "libcurand.so.10"],
    "rocm": [
        "libamdhip64.so.6", "libhipblas.so.2", "libhipfft.so.0", "libMIOpen.so.1",
        "librocm_smi64.so.7", "libroctracer64.so.4",
    ],
}


def main(argv):
    if len(argv) != 2:
        print("usage: check-inference-stack.py <variant>", file=sys.stderr)
        return 2
    variant = argv[1]
    try:
        import onnxruntime
        from insightface.app import FaceAnalysis  # noqa: F401
    except ImportError as exc:
        print(f"ERROR: inference stack failed to import for variant {variant!r}: {exc}", file=sys.stderr)
        return 1
    providers = onnxruntime.get_available_providers()
    required = REQUIRED_PROVIDER.get(variant)
    if required and required not in providers:
        print(f"ERROR: {required} missing for variant {variant!r}; available: {providers}", file=sys.stderr)
        return 1
    for library in REQUIRED_LIBRARIES.get(variant, []):
        try:
            ctypes.CDLL(library)
        except OSError as exc:
            print(f"ERROR: {library} cannot be loaded for variant {variant!r}: {exc}", file=sys.stderr)
            return 1
    print(f"inference stack OK for {variant}: onnxruntime {onnxruntime.__version__}, providers {providers}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
