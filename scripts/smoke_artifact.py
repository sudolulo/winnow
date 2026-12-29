#!/usr/bin/env python3
"""Installed-artifact smoke test for winnow (no services, models or network).

Run with the interpreter of the environment the wheel was installed into, from
outside the source checkout and with PYTHONPATH unset, e.g. in the image:

    /app/.venv/bin/python /app/scripts/smoke_artifact.py

Steps (all by default; ``--steps`` selects a subset for tests):

origin   winnow is a real, non-editable install imported from this
         environment's site-packages, and its metadata version equals
         ``winnow.__version__``.
imports  Pillow, cv2, numpy, onnxruntime and InsightFace import without
         constructing FaceAnalysis; CPU builds must offer CPUExecutionProvider.
help     ``winnow``, ``winnow-runner`` and ``winnow-health`` ``--help`` all
         exit 0 in an empty sandbox without API key, services, network or
         model files. A missing console script is a failure, never a skip.

During the ``imports`` and ``help`` steps, network access and FaceAnalysis
construction are refused by in-process guards (also injected into each help
command), so an accidental download or model load fails the smoke instead of
happening. (``origin`` runs first and only checks installed package metadata.)
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import shlex
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

HELP_COMMANDS = ("winnow", "winnow-runner", "winnow-health")
STEPS = ("origin", "imports", "help")
ORT_DISTRIBUTIONS = {
    "onnxruntime-gpu": "gpu",
    "onnxruntime-rocm": "rocm",
    "onnxruntime-openvino": "intel",
}

GUARD_SOURCE = r'''
import importlib.abc as _abc
import importlib.machinery as _machinery
import socket as _socket
import sys as _sys


class SmokeGuardError(RuntimeError):
    pass


def _deny_network(*args, **kwargs):
    raise SmokeGuardError("network access attempted during smoke")


_socket.getaddrinfo = _deny_network
_socket.create_connection = _deny_network
_inet = (_socket.AF_INET, _socket.AF_INET6)
_connect, _connect_ex = _socket.socket.connect, _socket.socket.connect_ex


def _guarded_connect(self, address):
    if self.family in _inet:
        _deny_network()
    return _connect(self, address)


def _guarded_connect_ex(self, address):
    if self.family in _inet:
        _deny_network()
    return _connect_ex(self, address)


_socket.socket.connect = _guarded_connect
_socket.socket.connect_ex = _guarded_connect_ex


def _refuse_face_analysis(module):
    def _refuse(*args, **kwargs):
        raise SmokeGuardError("FaceAnalysis constructed during smoke")

    module.FaceAnalysis.__init__ = _refuse


class _FaceAnalysisSentinel(_abc.MetaPathFinder):
    target = "insightface.app.face_analysis"

    def find_spec(self, name, path, target=None):
        if name != self.target:
            return None
        spec = _machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return spec
        original = spec.loader.exec_module

        def exec_module(module):
            original(module)
            _refuse_face_analysis(module)

        spec.loader.exec_module = exec_module
        return spec


if _FaceAnalysisSentinel.target in _sys.modules:
    _refuse_face_analysis(_sys.modules[_FaceAnalysisSentinel.target])
else:
    _sys.meta_path.insert(0, _FaceAnalysisSentinel())
'''


class SmokeError(RuntimeError):
    """A smoke check failed."""


def install_guards() -> None:
    """Refuse network connections and FaceAnalysis construction in this process."""
    exec(compile(GUARD_SOURCE, "<smoke-guard>", "exec"), {"__name__": "smoke_guard"})


def _site_dirs() -> list[Path]:
    paths = sysconfig.get_paths()
    return sorted({Path(paths[key]).resolve() for key in ("purelib", "platlib")})


def _within(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def check_origin() -> None:
    if os.environ.get("PYTHONPATH"):
        raise SmokeError(
            f"PYTHONPATH must be unset for the installed-artifact smoke (got {os.environ['PYTHONPATH']!r})"
        )
    import winnow

    module_file = Path(winnow.__file__).resolve()
    sites = _site_dirs()
    if not any(_within(module_file, site) for site in sites):
        raise SmokeError(
            f"winnow imported from {module_file}, not this environment's site-packages "
            f"({', '.join(map(str, sites))}); a checkout or editable install is shadowing the wheel"
        )
    dist = importlib.metadata.distribution("winnow")
    direct_url = dist.read_text("direct_url.json")
    if direct_url and json.loads(direct_url).get("dir_info", {}).get("editable"):
        raise SmokeError("winnow is an editable install, not the built wheel")
    installed = Path(dist.locate_file("winnow/__init__.py")).resolve()
    if installed != module_file:
        raise SmokeError(f"imported {module_file} but the installed distribution provides {installed}")
    for entry in sys.path:
        if not entry:
            entry = os.getcwd()
        candidate = Path(entry).resolve()
        if any(_within(candidate, site) for site in sites):
            continue
        if (candidate / "winnow" / "__init__.py").exists() or (candidate / "winnow.py").exists():
            raise SmokeError(f"sys.path entry {candidate} contains a winnow source tree that could shadow the wheel")
    version = dist.version
    if version != winnow.__version__ or version == "unknown":
        raise SmokeError(f"metadata version {version!r} != winnow.__version__ {winnow.__version__!r}")
    print(f"origin ok: {module_file} (version {version})")


def detect_variant() -> str:
    installed = set()
    for name in ("onnxruntime", *ORT_DISTRIBUTIONS):
        try:
            importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            continue
        installed.add(name)
    for name, variant in ORT_DISTRIBUTIONS.items():
        if name in installed:
            return variant
    if "onnxruntime" in installed:
        return "cpu"
    raise SmokeError("no onnxruntime distribution is installed")


def check_imports(variant: str | None) -> None:
    install_guards()
    for module in ("PIL", "cv2", "numpy", "onnxruntime", "insightface", "insightface.app"):
        importlib.import_module(module)
    import onnxruntime

    variant = variant or detect_variant()
    providers = onnxruntime.get_available_providers()
    if variant == "cpu" and "CPUExecutionProvider" not in providers:
        raise SmokeError(f"CPU build lacks CPUExecutionProvider (providers: {providers})")
    print(f"imports ok: variant {variant}; onnxruntime {onnxruntime.__version__} providers {providers}")
    if variant != "cpu":
        print("note: accelerator providers are listed only; hardware execution is not verified by this smoke")


def _script_interpreter(script: Path) -> Path | None:
    with script.open("rb") as handle:
        head = handle.read(4096).decode("utf-8", "replace").splitlines()
    if not head or not head[0].startswith("#!"):
        return None
    words = shlex.split(head[0][2:])
    if words and words[0] in ("/bin/sh", "/bin/bash") and len(head) > 1:
        # Long-path trampoline written by installers: '''exec' "<python>" "$0" "$@"
        words = [w for w in shlex.split(head[1].replace("'''exec'", "")) if w not in ("$0", "$@")]
    return Path(words[0]) if words else None


def _sandbox_files(root: Path, created: set[Path]) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p not in created)


def check_help(bin_dir: Path) -> None:
    missing = [name for name in HELP_COMMANDS if not (bin_dir / name).is_file()]
    if missing:
        raise SmokeError(f"console script(s) missing from {bin_dir}: {', '.join(missing)}")
    python_dir = Path(sys.executable).absolute().parent
    for name in HELP_COMMANDS:
        script = bin_dir / name
        interpreter = _script_interpreter(script)
        if interpreter is None or interpreter.absolute().parent != python_dir:
            raise SmokeError(f"{name}: interpreter {interpreter} is not this environment's ({python_dir})")
        with tempfile.TemporaryDirectory(prefix="winnow-smoke-") as tmp:
            root = Path(tmp)
            dirs = {key: root / key for key in ("home", "data", "models", "cache", "cwd")}
            for path in dirs.values():
                path.mkdir()
            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": str(dirs["home"]),
                "DATA_DIR": str(dirs["data"]),
                "INSIGHTFACE_HOME": str(dirs["models"]),
                "XDG_CACHE_HOME": str(dirs["cache"]),
                "PYTHON_DOTENV_DISABLED": "1",
                "PYTHONNOUSERSITE": "1",
                "LANG": "C.UTF-8",
            }
            code = (
                GUARD_SOURCE
                + "\nimport runpy, sys\n"
                + f"sys.argv = [{str(script)!r}, '--help']\n"
                + f"runpy.run_path({str(script)!r}, run_name='__main__')\n"
            )
            try:
                result = subprocess.run(
                    [sys.executable, "-c", code], cwd=dirs["cwd"], env=env,
                    capture_output=True, text=True, timeout=120,
                )
            except subprocess.TimeoutExpired as exc:
                raise SmokeError(f"{name} --help timed out") from exc
            if result.returncode != 0:
                raise SmokeError(f"{name} --help exited {result.returncode}: {result.stderr.strip()[-2000:]}")
            if "Usage" not in result.stdout:
                raise SmokeError(f"{name} --help printed no usage text")
            leftovers = _sandbox_files(root, set(dirs.values()))
            if leftovers:
                raise SmokeError(f"{name} --help created files: {leftovers}")
        print(f"help ok: {name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", default=",".join(STEPS), help="comma-separated subset of: " + ", ".join(STEPS))
    parser.add_argument("--bin-dir", type=Path, default=Path(sys.executable).absolute().parent,
                        help="directory holding the console scripts (default: this interpreter's)")
    parser.add_argument("--variant", choices=("cpu", "gpu", "rocm", "intel"),
                        help="expected backend variant (default: detected from the installed onnxruntime)")
    args = parser.parse_args(argv)
    steps = [s for s in args.steps.split(",") if s]
    unknown = sorted(set(steps) - set(STEPS))
    if unknown or not steps:
        parser.error(f"unknown or empty --steps: {unknown}")
    try:
        if "origin" in steps:
            check_origin()
        if "imports" in steps:
            check_imports(args.variant)
        if "help" in steps:
            check_help(args.bin_dir)
    except SmokeError as exc:
        print(f"SMOKE FAILED: {exc}", file=sys.stderr)
        return 1
    print("smoke ok: " + ", ".join(steps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
