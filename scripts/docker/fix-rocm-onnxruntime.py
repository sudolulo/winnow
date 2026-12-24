"""Build-time fix that makes Python load the ROCm onnxruntime module (rocm image only).

Usage: fix-rocm-onnxruntime.py <onnxruntime/capi directory>

insightface also installs the CPU onnxruntime. Its extension module has a more
specific file name (``.cpython-313-...so``), so Python prefers it to the ROCm
build's ``onnxruntime_pybind11_state.so`` and the image silently runs on the CPU.
The ROCm module is also marked as needing an executable stack, which glibc 2.41
and later refuse to load; that flag is cleared.
"""

import struct
import sys
from pathlib import Path

MODULE = "onnxruntime_pybind11_state"
PT_GNU_STACK = 0x6474E551
PF_X = 1


def clear_executable_stack(library: Path) -> None:
    """Clear the executable flag on a 64-bit little-endian ELF file's GNU_STACK header."""
    with library.open("r+b") as elf:
        header = elf.read(64)
        if len(header) < 64 or header[:6] != b"\x7fELF\x02\x01":
            raise ValueError(f"{library} is not a 64-bit little-endian ELF file")
        (offset,) = struct.unpack_from("<Q", header, 32)
        entry_size, count = struct.unpack_from("<HH", header, 54)
        for index in range(count):
            position = offset + index * entry_size
            elf.seek(position)
            kind, flags = struct.unpack("<II", elf.read(8))
            if kind == PT_GNU_STACK:
                elf.seek(position + 4)
                elf.write(struct.pack("<I", flags & ~PF_X))
                return
    raise ValueError(f"{library} has no GNU_STACK header")


def main() -> int:
    capi = Path(sys.argv[1])
    rocm_module = capi / f"{MODULE}.so"
    if not rocm_module.is_file():
        print(f"ERROR: {rocm_module} not found; has onnxruntime-rocm changed its layout?", file=sys.stderr)
        return 1
    for cpu_module in capi.glob(f"{MODULE}.cpython-*.so"):
        cpu_module.unlink()
    clear_executable_stack(rocm_module)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
