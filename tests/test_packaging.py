"""Installed wheel artifact and container platform/backend matrix contracts.

Behavioural tests execute the real helper scripts the Dockerfile runs (platform
guard, NVIDIA linker registration, installed-artifact smoke) against fake
inputs; static tests pin how the Dockerfile wires them. Nothing here contacts a
network service, builds an image or constructs a model.
"""

import os
import re
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "Dockerfile"
CHECK_PLATFORM = ROOT / "scripts" / "docker" / "check-platform.sh"
REGISTER_NVIDIA = ROOT / "scripts" / "docker" / "register-nvidia-libs.sh"
SMOKE = ROOT / "scripts" / "smoke_artifact.py"
BUILD_CONSTRAINTS = ROOT / "build-constraints.txt"

SUPPORTED = [("amd64", "cpu"), ("amd64", "gpu"), ("amd64", "rocm"), ("amd64", "intel"), ("arm64", "cpu")]
ARM_ACCELERATORS = ["gpu", "rocm", "intel"]
BASE_ALIASES = {
    "base-amd64-gpu": "--platform=$BUILDPLATFORM nvidia/cuda:12.9.2-cudnn-runtime-ubuntu24.04",
    "base-amd64-rocm": "ubuntu:26.04",
    "base-amd64-intel": "ubuntu:22.04",
    "base-amd64-cpu": "ubuntu:26.04",
    "base-arm64-gpu": "ubuntu:24.04",
    "base-arm64-rocm": "ubuntu:24.04",
    "base-arm64-intel": "ubuntu:24.04",
    "base-arm64-cpu": "ubuntu:24.04",
}
REQUIRED_NVIDIA = ["cuda_runtime", "cudnn", "cufft", "curand"]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())
VERSION = PYPROJECT["project"]["version"]
DOCKERIGNORE = ROOT / ".dockerignore"


def _clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(extra)
    return env


# ---- Dockerfile parsing -------------------------------------------------------------------


def _instructions():
    """Dockerfile instructions with continuations joined and comments dropped."""
    out, current = [], ""
    for raw in DOCKERFILE.read_text().splitlines():
        line = raw.strip()
        if not current and (not line or line.startswith("#")):
            continue
        if current and line.startswith("#"):
            continue
        if line.endswith("\\"):
            current += line[:-1] + " "
            continue
        current += line
        out.append(current.strip())
        current = ""
    return out


def _stages():
    """Map stage name -> (FROM argument, instructions after FROM)."""
    stages, name = {}, None
    for inst in _instructions():
        match = re.match(r"FROM\s+(.+?)(?:\s+AS\s+(\S+))?$", inst, re.IGNORECASE)
        if match:
            name = match.group(2) or f"anon{len(stages)}"
            stages[name] = (match.group(1), [])
        elif name is not None:
            stages[name][1].append(inst)
    return stages


def _runs(stage):
    return [i for i in _stages()[stage][1] if i.startswith("RUN ")]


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


def test_platform_guard_explains_arm64_default_gpu():
    result = _check_platform("arm64", "gpu")
    assert "default" in result.stderr.lower()


@pytest.mark.parametrize(("arch", "variant"), [
    ("amd64", "cuda"), ("amd64", ""), ("amd64", "CPU"), ("riscv64", "cpu"), ("", "cpu"), ("arm", "cpu"),
])
def test_platform_guard_rejects_unknown_combinations(arch, variant):
    result = _check_platform(arch, variant)
    assert result.returncode != 0
    assert "Supported" in result.stderr


def test_dockerfile_keeps_amd64_gpu_default_and_exact_base_tags():
    text = DOCKERFILE.read_text()
    first_from = text.index("\nFROM ")
    assert re.search(r"^ARG VARIANT=gpu$", text[:first_from], re.MULTILINE)
    stages = _stages()
    for alias, source in BASE_ALIASES.items():
        assert stages[alias] == (source, []), alias
    # The stale CUDA 12.8 comment matches the actual 12.9.2 image now.
    assert "12.8" not in text
    assert "CUDA 12.9.2" in text


def test_platform_guard_runs_first_in_common_ancestor_of_build_and_runtime():
    stages = _stages()
    guard_from, guard_body = stages["platform"]
    assert guard_from == "base-${TARGETARCH}-${VARIANT}"
    # Only the guard stage selects a base by variant; build and runtime inherit it,
    # so neither can reach a package or driver step without the guard running.
    selected = [name for name, (src, _) in stages.items() if "${VARIANT}" in src]
    assert selected == ["platform"]
    assert stages["build"][0] == "platform"
    assert stages["runtime"][0] == "platform"
    runs = [i for i in guard_body if i.startswith("RUN ")]
    assert len(runs) == 1
    assert "check-platform" in runs[0] and '"$TARGETARCH"' in runs[0] and '"$VARIANT"' in runs[0]
    assert not any(word in " ".join(guard_body) for word in ("apt-get", "uv ", "curl"))


def test_no_arm64_publication_or_compose_relies_on_implicit_variant():
    for workflow in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
        steps = re.split(r"\n\s*- name:", workflow.read_text())
        for step in steps:
            if re.search(r"platforms:.*arm64", step):
                assert "VARIANT=cpu" in step, workflow.name
    compose = (ROOT / "compose.yml").read_text()
    assert "arm64" not in compose.replace("ARM64", "arm64") or "VARIANT=cpu" in compose
    readme = (ROOT / "README.md").read_text()
    assert "--build-arg VARIANT=cpu" in readme
    assert "--platform linux/arm64" in readme


# ---- wheel build/install wiring ------------------------------------------------------------


def test_build_backend_is_exact_and_hash_pinned():
    lines = BUILD_CONSTRAINTS.read_text().splitlines()
    requirements = [line for line in lines if line and not line.startswith((" ", "#"))]
    names = {}
    for req in requirements:
        match = re.fullmatch(r"([A-Za-z0-9._-]+)==([0-9][0-9A-Za-z.]*) \\", req)
        assert match, req
        names[match.group(1).lower()] = match.group(2)
    assert names["hatchling"] == "1.33.0"
    # Every requirement of hatchling 1.33.0 on Python >= 3.11 is pinned too.
    assert set(names) == {"hatchling", "packaging", "pathspec", "pluggy", "tomlkit", "trove-classifiers"}
    hashes = re.findall(r"--hash=sha256:([0-9a-f]+)", BUILD_CONSTRAINTS.read_text())
    assert len(hashes) == len(names) and all(len(h) == 64 for h in hashes)
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert pyproject["build-system"]["build-backend"] == "hatchling.build"


def test_dockerfile_builds_wheel_with_pinned_backend_and_installs_it_no_deps():
    build = " ;; ".join(_runs("build"))
    assert "--require-hashes -r build-constraints.txt" in build
    assert "uv build --wheel --no-build-isolation --offline" in build
    assert re.search(r"uv pip install --python /app/\.venv/bin/python --no-deps --offline \S*winnow-\S*\.whl", build)
    # Locked dependencies only; the project itself comes from the wheel, not uv sync.
    syncs = re.findall(r"uv sync [^;&|]*", build)
    assert syncs and all("--frozen" in s and "--no-install-project" in s and "--no-dev" in s for s in syncs)
    assert "uv lock" not in build
    # The former unhashed index reinstall of onnxruntime-gpu is gone.
    assert "uv pip install --python .venv/bin/python --no-deps --reinstall" not in build
    for install in re.findall(r"uv pip install [^;&|]*", build):
        assert "--require-hashes" in install or "--no-deps --offline" in install, install


def test_runtime_uses_installed_artifact_not_source_or_pythonpath():
    text = DOCKERFILE.read_text()
    assert "PYTHONPATH" not in text
    runtime = _stages()["runtime"][1]
    copies = [i for i in runtime if i.startswith("COPY ")]
    joined = "\n".join(copies)
    assert "COPY --from=build /app/.venv /app/.venv" in joined
    sources = [w for c in copies for w in c.split()[1:-1] if not w.startswith("--")]
    # Neither the checkout's package source nor the build stage's source tree ships.
    assert not any(s.rstrip("/") in ("winnow", "/app") or s.startswith(("/src", "winnow/")) for s in sources)
    assert not re.search(r"COPY --from=build /app /app", joined)
    assert "scripts/smoke_artifact.py /app/scripts/smoke_artifact.py" in joined


def test_runtime_user_568_and_no_recursive_venv_chown():
    text = DOCKERFILE.read_text()
    assert "chown -R" not in text and "chown --recursive" not in text
    runtime = _stages()["runtime"][1]
    user_lines = [i for i in runtime if i.startswith("USER ")]
    assert user_lines[-1] in ("USER appuser", "USER 568:568")
    setup = " ".join(_runs("runtime"))
    assert "groupadd -g 568 apps" in setup and "useradd -u 568 -g apps" in setup
    owned = re.search(r"install -d -o 568 -g 568 ([^;&]+)", setup)
    assert owned, setup
    writable = owned.group(1).split()
    assert {"/app/data", "/app/frigate_train", "/models", "/models/.insightface"} <= set(writable)
    assert not any(p.startswith("/app/.venv") or p == "/app" for p in writable)


def test_no_failure_masking_in_dockerfile_runs():
    for inst in _instructions():
        if inst.startswith("RUN "):
            assert "|| true" not in inst and "|| :" not in inst, inst
            assert "2>/dev/null" not in inst, inst
    gpu = [i for i in _runs("runtime") if "register-nvidia-libs" in i]
    assert len(gpu) == 1 and '"$VARIANT" = "gpu"' in gpu[0]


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
    assert BASE_ALIASES["base-amd64-gpu"].split(":")[1].startswith("12.")


def test_gpu_cudnn_still_supports_pre_turing_gpus():
    # cuDNN 9.11 dropped Maxwell/Pascal/Volta: on those GPUs every convolution
    # fails with CUDNN_BACKEND_API_FAILED although the model loads fine.
    major, minor = (int(p) for p in _locked("nvidia-cudnn-cu12")["version"].split(".")[:2])
    assert (major, minor) < (9, 11)


def test_runtime_build_fails_when_the_inference_stack_cannot_load():
    runs = _runs("runtime")
    nvidia = next(n for n, i in enumerate(runs) if "register-nvidia-libs" in i)
    checks = [n for n, i in enumerate(runs) if "check-inference-stack" in i]
    assert len(checks) == 1 and checks[0] > nvidia
    assert '"$VARIANT"' in runs[checks[0]]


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


@pytest.mark.parametrize(
    "variant,providers,ort_error,loadable,code",
    [
        ("gpu", CUDA_PROVIDERS, None, CUDA12_LIBS, 0),
        ("gpu", ["CPUExecutionProvider"], None, CUDA12_LIBS, 1),
        ("gpu", None, "libcudart.so.13: cannot open shared object file", CUDA12_LIBS, 1),
        ("gpu", CUDA_PROVIDERS, None, [n for n in CUDA12_LIBS if n != "libcudnn.so.9"], 1),
        ("cpu", ["CPUExecutionProvider"], None, [], 0),
    ],
)
def test_inference_stack_check(tmp_path, variant, providers, ort_error, loadable, code):
    script = ROOT / "scripts" / "docker" / "check-inference-stack.py"
    env = _stub_stack(tmp_path, providers, ort_error, loadable)
    result = subprocess.run([sys.executable, str(script), variant], env=env, capture_output=True, text=True)
    assert result.returncode == code, result.stderr


def test_build_stage_compiles_bytecode_into_root_owned_venv():
    # The runtime venv is root-owned and read-only to appuser, so Python cannot
    # write __pycache__ at import time: compile it during the build instead.
    build = _stages()["build"][1]
    env_lines = [i for i in build if i.startswith("ENV ")]
    first_sync = next(n for n, i in enumerate(build) if "uv sync" in i)
    compile_env = [n for n, i in enumerate(build) if i.startswith("ENV ") and "UV_COMPILE_BYTECODE=1" in i]
    assert compile_env and compile_env[0] < first_sync, env_lines


def _dockerignore_patterns():
    return [line.strip() for line in DOCKERIGNORE.read_text().splitlines() if line.strip() and not line.startswith("#")]


def test_dockerignore_excludes_local_state_and_caches():
    patterns = set(_dockerignore_patterns())
    assert {".git", ".env", ".venv", ".cache", "**/__pycache__", "data", "models"} <= patterns


def test_dockerignore_keeps_every_dockerfile_copy_source():
    import fnmatch

    patterns = [p.rstrip("/") for p in _dockerignore_patterns()]
    assert not any(p.startswith("!") for p in patterns)
    sources = []
    for inst in _instructions():
        if inst.startswith("COPY ") and "--from=" not in inst:
            sources += [w.rstrip("/") for w in inst.split()[1:-1] if not w.startswith("--")]
    assert "winnow" in sources and "uv.lock" in sources
    for source in sources:
        parts = source.split("/")
        prefixes = ["/".join(parts[: n + 1]) for n in range(len(parts))]
        for pattern in patterns:
            if pattern.startswith("**/"):
                # Matches the named component at any depth.
                assert not any(fnmatch.fnmatch(part, pattern[3:]) for part in parts), (source, pattern)
            else:
                # Root-anchored: excluding a parent directory excludes the source.
                assert not any(fnmatch.fnmatch(prefix, pattern) for prefix in prefixes), (source, pattern)


def test_nvidia_required_dirs_match_gpu_extra():
    # Each required lib dir comes from one nvidia-*-cu12 package of the gpu extra
    # (layout verified against the locked x86_64 wheels; see the artifact audit).
    gpu = PYPROJECT["project"]["optional-dependencies"]["gpu"]
    packages = {re.match(r"nvidia-([a-z_-]+)-cu12", dep).group(1).replace("-", "_")
                for dep in gpu if dep.startswith("nvidia-")}
    assert packages == set(REQUIRED_NVIDIA)
    script = REGISTER_NVIDIA.read_text()
    assert "for name in " + " ".join(REQUIRED_NVIDIA) + "; do" in script


def test_pyproject_entry_points_unchanged():
    pyproject = PYPROJECT
    assert re.fullmatch(r"\d+\.\d+\.\d+", VERSION)
    assert pyproject["project"]["scripts"] == {
        "winnow": "winnow.cli:main",
        "winnow-runner": "winnow.runner:main",
        "winnow-health": "winnow.runner:health_main",
    }
    assert pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["winnow"]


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


@pytest.mark.parametrize("missing", REQUIRED_NVIDIA)
def test_nvidia_registration_fails_when_required_library_dir_missing(tmp_path, missing):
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


# ---- real wheel (built offline with the pinned backend) ----------------------------------


@pytest.fixture(scope="module")
def built_wheel(tmp_path_factory):
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv not on PATH; wheel build evidence comes from the documented artifact smoke")
    base = tmp_path_factory.mktemp("wheel")
    backend = base / "backend"
    steps = [
        [uv, "venv", "-q", "--offline", "--python", sys.executable, str(backend)],
        [uv, "pip", "install", "-q", "--offline", "--python", str(backend / "bin" / "python"),
         "--require-hashes", "-r", str(BUILD_CONSTRAINTS)],
    ]
    for cmd in steps:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=_clean_env())
        if result.returncode != 0:
            pytest.skip(f"pinned build backend not available offline (set UV_CACHE_DIR): {result.stderr[-300:]}")
    out = base / "dist"
    result = subprocess.run(
        [uv, "build", "--wheel", "--no-build-isolation", "--offline", "--python", str(backend / "bin" / "python"),
         "--out-dir", str(out), str(ROOT)],
        capture_output=True, text=True, timeout=300, env=_clean_env(),
    )
    assert result.returncode == 0, result.stderr
    wheels = list(out.glob("winnow-*.whl"))
    assert len(wheels) == 1
    venv = base / "installed"
    for cmd in (
        [uv, "venv", "-q", "--offline", "--python", sys.executable, str(venv)],
        [uv, "pip", "install", "-q", "--offline", "--no-deps", "--python", str(venv / "bin" / "python"),
         str(wheels[0])],
    ):
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=_clean_env())
        assert result.returncode == 0, result.stderr
    return wheels[0], venv


def test_wheel_contains_package_metadata_and_entry_points(built_wheel):
    wheel, _ = built_wheel
    assert wheel.name == f"winnow-{VERSION}-py3-none-any.whl"
    with zipfile.ZipFile(wheel) as zf:
        names = set(zf.namelist())
        assert {"winnow/__init__.py", "winnow/cli.py", "winnow/runner.py"} <= names
        assert not any(n.startswith(("tests/", "scripts/", "docs/")) for n in names)
        metadata = zf.read(f"winnow-{VERSION}.dist-info/METADATA").decode()
        entry_points = zf.read(f"winnow-{VERSION}.dist-info/entry_points.txt").decode()
        generator = zf.read(f"winnow-{VERSION}.dist-info/WHEEL").decode()
    assert f"\nVersion: {VERSION}\n" in metadata
    for script in ("winnow = winnow.cli:main", "winnow-runner = winnow.runner:main",
                   "winnow-health = winnow.runner:health_main"):
        assert script in entry_points
    assert "Generator: hatchling 1.33.0" in generator


def test_installed_wheel_imports_from_site_packages_outside_checkout(built_wheel, tmp_path):
    _, venv = built_wheel
    result = _smoke(venv / "bin" / "python", "--steps", "origin", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "origin ok" in result.stdout and "site-packages" in result.stdout
    assert str(ROOT / "winnow") not in result.stdout
    assert f"version {VERSION}" in result.stdout
