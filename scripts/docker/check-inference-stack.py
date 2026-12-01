"""Fail the image build when the installed inference stack cannot load.

Usage: python check-inference-stack.py <variant>

Imports InsightFace's face-analysis entry point and onnxruntime exactly as the
app does, so a wheel built against a runtime the image lacks (for example an
onnxruntime-gpu that needs libcudart.so.13 on a CUDA 12 image) stops the build
instead of shipping an image that silently falls back to time-spread selection.
For the gpu variant the CUDA execution provider must also be compiled in. No GPU,
model or network is needed.
"""

import sys

REQUIRED_PROVIDER = {"gpu": "CUDAExecutionProvider"}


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
    print(f"inference stack OK for {variant}: onnxruntime {onnxruntime.__version__}, providers {providers}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
