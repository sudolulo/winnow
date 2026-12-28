"""Container build helper scripts and GPU dependency regressions.

Tests execute the real helper scripts the Dockerfile runs (platform guard,
NVIDIA linker registration, inference-stack check, installed-artifact smoke)
against fake inputs. Building and smoking the real wheel and image is the
quality workflow's job. Nothing here contacts a network or constructs a model.
"""

import os
import re
import struct
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "Dockerfile"
CHECK_PLATFORM = ROOT / "scripts" / "docker" / "check-platform.sh"
REGISTER_NVIDIA = ROOT / "scripts" / "docker" / "register-nvidia-libs.sh"
SMOKE = ROOT / "scripts" / "smoke_artifact.py"

SUPPORTED = [("amd64", "cpu"), ("amd64", "gpu"), ("amd64", "rocm"), ("amd64", "intel"), ("arm64", "cpu")]
ARM_ACCELERATORS = ["gpu", "rocm", "intel"]
REQUIRED_NVIDIA = ["cuda_runtime", "cudnn", "cufft", "curand"]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())


def _clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(extra)
    return env


# ---- platform/backend matrix ---------------------------------------------------------------


def _check_platform(arch, variant):
    return subprocess.run(
        ["sh", str(CHECK_PLATFORM), arch, variant], capture_output=True, text=True, timeout=30,
        env=_clean_env(),
    )


@pytest.mark.parametrize(("arch", "variant"), SUPPORTED)
def test_platform_guard_accepts_supported_matrix(arch, variant):
    result = _check_platform(arch, variant)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


@pytest.mark.parametrize("variant", ARM_ACCELERATORS)
def test_platform_guard_rejects_arm64_accelerators_with_cpu_guidance(variant):
    result = _check_platform("arm64", variant)
    assert result.returncode != 0
    assert "--build-arg VARIANT=cpu" in result.stderr
    assert f"VARIANT={variant}" in result.stderr
    assert "ARM64" in result.stderr
    # No silent downgrade: nothing claims the build continues as CPU.
    assert "falling back" not in (result.stdout + result.stderr).lower()


@pytest.mark.parametrize(("arch", "variant"), [
    ("amd64", "cuda"), ("amd64", ""), ("riscv64", "cpu"),
])
def test_platform_guard_rejects_unknown_combinations(arch, variant):
    result = _check_platform(arch, variant)
    assert result.returncode != 0
    assert "Supported" in result.stderr


def _locked(name):
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    return next(p for p in lock["package"] if p["name"] == name)


def test_gpu_onnxruntime_is_the_cuda12_build_of_the_cpu_release():
    # PyPI's onnxruntime-gpu >= 1.27 needs CUDA 13 (libcudart.so.13); the gpu
    # base image ships CUDA 12, where that wheel fails to import. The gpu build
    # also overlays it on insightface's CPU onnxruntime, so the releases match.
    gpu, cpu = _locked("onnxruntime-gpu"), _locked("onnxruntime")
    assert "/onnxruntime-cuda-12/" in gpu["source"]["registry"]
    assert gpu["version"] == cpu["version"]
    assert re.search(r"nvidia/cuda:12\.", DOCKERFILE.read_text())


def test_gpu_cudnn_still_supports_pre_turing_gpus():
    # cuDNN 9.11 dropped Maxwell/Pascal/Volta: on those GPUs every convolution
    # fails with CUDNN_BACKEND_API_FAILED although the model loads fine.
    major, minor = (int(p) for p in _locked("nvidia-cudnn-cu12")["version"].split(".")[:2])
    assert (major, minor) < (9, 11)


def _stub_stack(tmp_path, providers=None, ort_error=None, loadable=()):
    # sitecustomize stands in for the dynamic linker: only `loadable` libraries load.
    (tmp_path / "sitecustomize.py").write_text(
        "import ctypes\n"
        f"_ok = {list(loadable)!r}\n"
        "def _cdll(name, *a, **k):\n"
        "    if name not in _ok:\n"
        "        raise OSError(name + ': cannot open shared object file')\n"
        "ctypes.CDLL = _cdll\n"
    )
    ort = tmp_path / "onnxruntime"
    ort.mkdir()
    body = f"raise ImportError({ort_error!r})\n" if ort_error else ""
    body += f"__version__ = '0'\ndef get_available_providers():\n    return {providers!r}\n"
    (ort / "__init__.py").write_text(body)
    app = tmp_path / "insightface" / "app"
    app.mkdir(parents=True)
    (tmp_path / "insightface" / "__init__.py").write_text("")
    (app / "__init__.py").write_text("class FaceAnalysis: pass\n")
    return _clean_env(PYTHONPATH=str(tmp_path))


CUDA12_LIBS = ["libcudart.so.12", "libcudnn.so.9", "libcufft.so.11", "libcurand.so.10"]
CUDA_PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]
ROCM_LIBS = [
    "libamdhip64.so.6", "libhipblas.so.2", "libhipfft.so.0", "libMIOpen.so.1",
    "librocm_smi64.so.7", "libroctracer64.so.4",
]
ROCM_PROVIDERS = ["MIGraphXExecutionProvider", "ROCMExecutionProvider", "CPUExecutionProvider"]


@pytest.mark.parametrize(
    "variant,providers,ort_error,loadable,code",
    [
        ("gpu", CUDA_PROVIDERS, None, CUDA12_LIBS, 0),
        ("gpu", ["CPUExecutionProvider"], None, CUDA12_LIBS, 1),
        ("gpu", None, "libcudart.so.13: cannot open shared object file", CUDA12_LIBS, 1),
        ("gpu", CUDA_PROVIDERS, None, [n for n in CUDA12_LIBS if n != "libcudnn.so.9"], 1),
        ("cpu", ["CPUExecutionProvider"], None, [], 0),
        ("rocm", ROCM_PROVIDERS, None, ROCM_LIBS, 0),
        ("rocm", ROCM_PROVIDERS, None, [], 1),
        ("rocm", ["AzureExecutionProvider", "CPUExecutionProvider"], None, ROCM_LIBS, 1),
        ("intel", ["OpenVINOExecutionProvider", "CPUExecutionProvider"], None, [], 0),
        ("intel", ["AzureExecutionProvider", "CPUExecutionProvider"], None, [], 1),
    ],
)
def test_inference_stack_check(tmp_path, variant, providers, ort_error, loadable, code):
    script = ROOT / "scripts" / "docker" / "check-inference-stack.py"
    env = _stub_stack(tmp_path, providers, ort_error, loadable)
    result = subprocess.run([sys.executable, str(script), variant], env=env, capture_output=True, text=True)
    assert result.returncode == code, result.stderr


def test_nvidia_required_dirs_match_gpu_extra():
    # Each required lib dir comes from one nvidia-*-cu12 package of the gpu extra
    # (layout verified against the locked x86_64 wheels; see the artifact audit).
    gpu = PYPROJECT["project"]["optional-dependencies"]["gpu"]
    packages = {re.match(r"nvidia-([a-z_-]+)-cu12", dep).group(1).replace("-", "_")
                for dep in gpu if dep.startswith("nvidia-")}
    assert packages == set(REQUIRED_NVIDIA)
    script = REGISTER_NVIDIA.read_text()
    assert "for name in " + " ".join(REQUIRED_NVIDIA) + "; do" in script


def test_runtime_image_has_winnow_on_path_and_timezone_data():
    runtime = DOCKERFILE.read_text().split(" AS runtime\n", 1)[1]
    assert re.search(r'^ENV PATH="?/app/\.venv/bin:\$\{?PATH', runtime, re.M)
    assert re.search(r"apt-get install[^&]*\btzdata\b", runtime)


def test_default_compose_file_is_scheduled_not_a_restart_loop():
    from croniter import croniter

    compose = (ROOT / "compose.yml").read_text()
    assert re.search(r"^    restart: unless-stopped$", compose, re.M)
    schedules = re.findall(r"^      - CRON_SCHEDULE=(.*?)(?:\s+#.*)?$", compose, re.M)
    assert len(schedules) == 1 and croniter.is_valid(schedules[0])


# ---- NVIDIA linker registration ----------------------------------------------------------


def _fake_site(tmp_path, present):
    site = tmp_path / "site-packages"
    for name in present:
        (site / "nvidia" / name / "lib").mkdir(parents=True)
    (site / "nvidia" / "cublas" / "lib").mkdir(parents=True)
    return site


def _register(tmp_path, site, *, ldconfig_status=0):
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    log = tmp_path / "ldconfig.log"
    fake = bindir / "ldconfig"
    fake.write_text(f'#!/bin/sh\necho called >> "{log}"\nexit {ldconfig_status}\n')
    fake.chmod(0o755)
    conf = tmp_path / "nvidia-pip.conf"
    result = subprocess.run(
        ["sh", str(REGISTER_NVIDIA), str(site), str(conf)], capture_output=True, text=True, timeout=30,
        env=_clean_env(PATH=f"{bindir}:{os.environ.get('PATH', '/usr/bin:/bin')}"),
    )
    return result, conf, log


def test_nvidia_registration_writes_all_lib_dirs_and_runs_ldconfig(tmp_path):
    site = _fake_site(tmp_path, REQUIRED_NVIDIA)
    result, conf, log = _register(tmp_path, site)
    assert result.returncode == 0, result.stderr
    registered = conf.read_text().split()
    assert set(registered) == {str(site / "nvidia" / n / "lib") for n in REQUIRED_NVIDIA + ["cublas"]}
    assert log.read_text().count("called") == 1


def test_nvidia_registration_fails_when_required_library_dir_missing(tmp_path):
    missing = "cudnn"
    site = _fake_site(tmp_path, [n for n in REQUIRED_NVIDIA if n != missing])
    result, conf, log = _register(tmp_path, site)
    assert result.returncode != 0
    assert f"nvidia/{missing}/lib" in result.stderr
    assert not log.exists()


def test_nvidia_registration_propagates_ldconfig_failure(tmp_path):
    site = _fake_site(tmp_path, REQUIRED_NVIDIA)
    result, _, log = _register(tmp_path, site, ldconfig_status=3)
    assert result.returncode != 0
    assert log.exists()


# ---- installed-artifact smoke script ------------------------------------------------------


def _smoke(python, *args, env=None, cwd=None):
    return subprocess.run(
        [str(python), str(SMOKE), *args], capture_output=True, text=True, timeout=120,
        env=env if env is not None else _clean_env(), cwd=cwd,
    )


def test_smoke_rejects_pythonpath_workaround(tmp_path):
    result = _smoke(sys.executable, "--steps", "origin", env=_clean_env(PYTHONPATH=str(ROOT)), cwd=tmp_path)
    assert result.returncode != 0
    assert "PYTHONPATH" in result.stderr


def test_smoke_rejects_checkout_or_editable_import(tmp_path):
    # The development venv imports winnow through an editable hook into the checkout.
    result = _smoke(sys.executable, "--steps", "origin", cwd=tmp_path)
    assert result.returncode != 0
    assert "site-packages" in result.stderr or "editable" in result.stderr


def _fake_scripts(tmp_path, bodies):
    bindir = tmp_path / "fakebin"
    bindir.mkdir()
    for name, body in bodies.items():
        script = bindir / name
        script.write_text(f"#!{sys.executable}\n{body}\n")
        script.chmod(0o755)
    return bindir


HELP_OK = "import sys\nassert sys.argv[1:] == ['--help']\nprint('Usage: fake')\n"


def test_smoke_help_requires_all_three_console_scripts(tmp_path):
    bindir = _fake_scripts(tmp_path, {"winnow": HELP_OK, "winnow-runner": HELP_OK})
    result = _smoke(sys.executable, "--steps", "help", "--bin-dir", str(bindir), cwd=tmp_path)
    assert result.returncode != 0
    assert "winnow-health" in result.stderr


def test_smoke_help_passes_with_clean_help_commands(tmp_path):
    bindir = _fake_scripts(tmp_path, {n: HELP_OK for n in ("winnow", "winnow-runner", "winnow-health")})
    result = _smoke(sys.executable, "--steps", "help", "--bin-dir", str(bindir), cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("help ok") == 3


@pytest.mark.parametrize("body", [
    "import socket\nsocket.create_connection(('192.0.2.1', 80), timeout=1)\nprint('Usage')",
    "import os, pathlib\npathlib.Path(os.environ['INSIGHTFACE_HOME'], 'models').mkdir()\nprint('Usage')",
    "import os\nassert 'API_KEY' not in os.environ and 'PYTHONPATH' not in os.environ\nraise SystemExit(4)",
])
def test_smoke_help_fails_on_network_model_writes_or_error_exit(tmp_path, body):
    bindir = _fake_scripts(tmp_path, {"winnow": HELP_OK, "winnow-runner": body, "winnow-health": HELP_OK})
    env = _clean_env(API_KEY="placeholder-not-a-key")
    result = _smoke(sys.executable, "--steps", "help", "--bin-dir", str(bindir), env=env, cwd=tmp_path)
    assert result.returncode != 0
    assert "winnow-runner" in result.stderr


def test_smoke_guard_blocks_facenalysis_construction(tmp_path):
    fake_pkg = tmp_path / "fakeinsight" / "insightface" / "app"
    fake_pkg.mkdir(parents=True)
    (fake_pkg.parent / "__init__.py").write_text("")
    (fake_pkg / "__init__.py").write_text("from .face_analysis import FaceAnalysis\n")
    (fake_pkg / "face_analysis.py").write_text("class FaceAnalysis:\n    def __init__(self):\n        pass\n")
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('smoke', {str(SMOKE)!r})\n"
        "smoke = importlib.util.module_from_spec(spec); spec.loader.exec_module(smoke)\n"
        "smoke.install_guards()\n"
        "from insightface.app import FaceAnalysis\n"
        "FaceAnalysis()\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, cwd=tmp_path,
        env=_clean_env(PYTHONPATH=str(tmp_path / "fakeinsight")),
    )
    assert result.returncode != 0
    assert "FaceAnalysis constructed" in result.stderr


def test_rocm_fix_removes_the_cpu_module_and_clears_the_executable_stack(tmp_path):
    header = bytearray(64)
    header[:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<Q", header, 32, 64)
    struct.pack_into("<HH", header, 54, 56, 2)
    load = struct.pack("<II", 1, 5).ljust(56, b"\0")
    stack = struct.pack("<II", 0x6474E551, 7).ljust(56, b"\0")
    rocm = tmp_path / "onnxruntime_pybind11_state.so"
    rocm.write_bytes(bytes(header) + load + stack)
    cpu = tmp_path / "onnxruntime_pybind11_state.cpython-313-x86_64-linux-gnu.so"
    cpu.touch()

    script = ROOT / "scripts" / "docker" / "fix-rocm-onnxruntime.py"
    subprocess.run([sys.executable, str(script), str(tmp_path)], check=True, timeout=30)

    assert not cpu.exists()
    fixed = rocm.read_bytes()
    assert struct.unpack_from("<II", fixed, 64) == (1, 5)
    assert struct.unpack_from("<II", fixed, 120) == (0x6474E551, 6)


def test_dockerfile_and_compose_default_to_cpu():
    dockerfile = DOCKERFILE.read_text()
    variants = re.findall(r"^ARG VARIANT=(\S+)$", dockerfile, re.M)
    assert variants and all(v == "cpu" for v in variants), variants
    compose = (ROOT / "compose.yml").read_text()
    assert not re.search(r"^\s+driver:\s+nvidia\b", compose, re.M)


@pytest.mark.parametrize("arch", ["amd64", "arm64"])
def test_default_variant_builds_on_every_architecture(arch):
    dockerfile = DOCKERFILE.read_text()
    variant = re.search(r"^ARG VARIANT=(\S+)$", dockerfile, re.M).group(1)
    assert re.search(rf"^FROM \S+ AS base-{arch}-{variant}$", dockerfile, re.M)
    assert _check_platform(arch, variant).returncode == 0


def test_default_compose_requests_no_accelerator():
    compose = (ROOT / "compose.yml").read_text()
    assert re.findall(r"^    image: (\S+)$", compose, re.M) == ["ghcr.io/sudolulo/winnow:latest"]
    assert not re.search(r"^\s+(deploy|devices|group_add|runtime|gpus):", compose, re.M)
