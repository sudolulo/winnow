"""Static and behavioral checks for the release / image publication workflows.

Two contracts are pinned here:

* Publication gate: every publishing job (GitHub Release, image pushes and
  manifest merges) transitively needs the reusable quality gate
  (quality.yml), which runs on the one immutable commit SHA that the
  workflow's `source` job resolved and that every later checkout uses.
* Protected-ref split: release.yml runs only on pushed protected v* tags and
  builds the release images itself with copies of the docker-publish.yml
  image jobs, which differ only in `needs:` so that no release image is pushed
  unless the release job succeeds. docker-publish.yml runs only on the
  protected dev branch. Neither has a reusable or manual entry point.

The workflows are parsed with a small stdlib-only YAML-subset reader (no YAML
dependency). Gate checks are functions returning problem lists so the tests
can prove they are bypass-sensitive: each mutation test changes the parsed
workflow (drops a needs edge, redirects a checkout ref, pushes before the CPU
smoke, regenerates the lock, mutates visibility) and asserts the checker
reports it. Shell snippets run locally, the source-resolution ones against a
throwaway git repository; nothing contacts a network.
"""

from __future__ import annotations

import copy
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"
QUALITY = "./.github/workflows/quality.yml"

# Action pins that existed before this slice; they must not drift.
BASELINE_PINS = {
    "actions/checkout": "9c091bb21b7c1c1d1991bb908d89e4e9dddfe3e0",
    "docker/setup-buildx-action": "d7f5e7f509e45cec5c76c4d5afdd7de93d0b3df5",
    "docker/login-action": "650006c6eb7dba73a995cc03b0b2d7f5ca915bee",
    "docker/build-push-action": "f9f3042f7e2789586610d6e8b85c8f03e5195baf",
    "actions/upload-artifact": "043fb46d1a93c77aae656e7c1c64a875d1fc6a0a",
    "actions/download-artifact": "3e5f45b2cfb9172054b4087a40e8e0b5a5461e7c",
    "docker/setup-qemu-action": "06116385d9baf250c9f4dcb4858b16962ea869c3",
    "astral-sh/ruff-action": "0ce1b0bf8b818ef400413f810f8a11cdbda0034b",
    "astral-sh/setup-uv": "fac544c07dec837d0ccb6301d7b5580bf5edae39",
    "actions/github-script": "3a2844b7e9c422d3c10d287c895573f7108da1b3",
}

IMAGE_JOBS = ["build", "merge", "build-cpu", "build-rocm", "build-intel"]
DOCKER_NEEDS = {
    "build": ["source", "quality"],
    "merge": ["source", "quality", "build"],
    "build-cpu": ["source", "quality"],
    "build-rocm": ["source", "quality"],
    "build-intel": ["source", "quality"],
}
RELEASE_NEEDS = {
    "build": ["source", "quality", "release"],
    "merge": ["source", "quality", "release", "build"],
    "build-cpu": ["source", "quality", "release"],
    "build-rocm": ["source", "quality", "release"],
    "build-intel": ["source", "quality", "release"],
}

EXPECTED_PUBLISHERS = {
    "docker-publish.yml": set(IMAGE_JOBS),
    "release.yml": {"release", *IMAGE_JOBS},
}

REGISTRY = "ghcr.io"
IMAGE_NAME = "sudolulo/winnow"
IMAGE = f"{REGISTRY}/{IMAGE_NAME}"

needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")


# --------------------------------------------------------------------------
# Minimal YAML-subset parser (mappings, block sequences, block scalars,
# flow lists, quoted scalars, comments). Enough for GitHub workflow files.
# --------------------------------------------------------------------------

_KEY_RE = re.compile(r"""^("[^"]*"|'[^']*'|[^\s"'\[{#-][^:]*?|-[^\s:][^:]*?):(?:\s+(.*))?$""")


def _strip_comment(text: str) -> str:
    quote = None
    prev = ""
    for i, ch in enumerate(text):
        if quote:
            if ch == quote:
                quote = None
        elif ch in "\"'" and (prev.strip() == "" or prev.rstrip()[-1:] in ":-[,{"):
            quote = ch
        elif ch == "#" and (i == 0 or text[i - 1] in " \t"):
            return text[:i].rstrip()
        prev = text[: i + 1]
    return text.rstrip()


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _significant(lines: list[str], i: int) -> int | None:
    while i < len(lines):
        stripped = lines[i].strip()
        if stripped and not stripped.startswith("#"):
            return i
        i += 1
    return None


def _scalar(text: str):
    text = text.strip()
    if text.startswith("{"):
        raise ValueError(f"flow mappings are not supported by this reader: {text!r}")
    if text.startswith("["):
        inner = text[1:-1].strip()
        # Only flat lists of plain or comma-free quoted scalars are supported.
        parts = inner.split(",") if inner else []
        if (not text.endswith("]") or re.search(r"[\[\]{}]", inner)
                or any(not re.fullmatch(r"""\s*(?:"[^"]*"|'[^']*'|[^"',]*)\s*""", part) for part in parts)):
            raise ValueError(f"unsupported flow sequence: {text!r}")
        return [_scalar(part) for part in parts]
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    if text == "true":
        return True
    if text == "false":
        return False
    return text


def _block_scalar(lines: list[str], i: int, parent_indent: int):
    body: list[str] = []
    while i < len(lines) and (not lines[i].strip() or _indent(lines[i]) > parent_indent):
        body.append(lines[i])
        i += 1
    while body and not body[-1].strip():
        body.pop()
    nonblank = [_indent(line) for line in body if line.strip()]
    base = min(nonblank) if nonblank else 0
    return "\n".join(line[base:] for line in body) + ("\n" if body else ""), i


def _parse_node(lines: list[str], i: int, min_indent: int):
    j = _significant(lines, i)
    if j is None or _indent(lines[j]) < min_indent:
        return None, i
    content = _strip_comment(lines[j]).lstrip()
    if content == "-" or content.startswith("- "):
        return _parse_seq(lines, j, _indent(lines[j]))
    return _parse_map(lines, j, _indent(lines[j]))


def _parse_value(lines: list[str], j: int, ind: int, rest: str | None):
    rest = (rest or "").strip()
    if rest[:1] in ("|", ">"):
        return _block_scalar(lines, j + 1, ind)
    if rest:
        return _scalar(rest), j + 1
    k = _significant(lines, j + 1)
    if k is not None and _indent(lines[k]) == ind and _strip_comment(lines[k]).lstrip().startswith("-"):
        return _parse_seq(lines, k, ind)
    return _parse_node(lines, j + 1, ind + 1)


def _parse_map(lines: list[str], i: int, ind: int):
    result: dict = {}
    while True:
        j = _significant(lines, i)
        if j is None or _indent(lines[j]) < ind:
            return result, (j if j is not None else len(lines))
        if _indent(lines[j]) > ind:
            raise ValueError(f"unexpected indentation at line {j + 1}: {lines[j]!r}")
        content = _strip_comment(lines[j]).lstrip()
        if content.startswith("- ") or content == "-":
            return result, j
        match = _KEY_RE.match(content)
        if not match:
            raise ValueError(f"cannot parse mapping line {j + 1}: {lines[j]!r}")
        key = _scalar(match.group(1))
        result[key], i = _parse_value(lines, j, ind, match.group(2))


def _parse_seq(lines: list[str], i: int, ind: int):
    items: list = []
    while True:
        j = _significant(lines, i)
        if j is None or _indent(lines[j]) != ind:
            return items, (j if j is not None else len(lines))
        content = _strip_comment(lines[j]).lstrip()
        if not (content.startswith("- ") or content == "-"):
            return items, j
        item = content[1:].lstrip()
        if not item:
            value, i = _parse_node(lines, j + 1, ind + 1)
        elif _KEY_RE.match(item):
            offset = ind + (len(lines[j].lstrip(" ")) - len(lines[j].lstrip(" ")[1:].lstrip(" ")))
            lines[j] = " " * offset + lines[j].lstrip(" ")[1:].lstrip(" ")
            value, i = _parse_map(lines, j, offset)
        else:
            value, i = _scalar(item), j + 1
        items.append(value)


def parse_yaml(text: str):
    lines = text.splitlines()
    value, _ = _parse_node(lines, 0, 0)
    return value


def load(name: str) -> dict:
    path = WORKFLOWS / name
    assert path.is_file(), f"missing workflow {path}"
    return parse_yaml(path.read_text())


# --------------------------------------------------------------------------
# Workflow model helpers
# --------------------------------------------------------------------------

SOURCE_SHA_RE = re.compile(r"^\$\{\{\s*needs\.([A-Za-z0-9_-]+)\.outputs\.sha\s*\}\}$")


def jobs_of(wf: dict) -> dict:
    return wf.get("jobs") or {}


def needs_of(job: dict) -> list[str]:
    needs = job.get("needs") or []
    return [needs] if isinstance(needs, str) else list(needs)


def ancestors(jobs: dict, name: str) -> set[str]:
    seen: set[str] = set()
    stack = list(needs_of(jobs[name]))
    while stack:
        cur = stack.pop()
        if cur in seen or cur not in jobs:
            continue
        seen.add(cur)
        stack.extend(needs_of(jobs[cur]))
    return seen


def steps_of(job: dict) -> list[dict]:
    return [s for s in (job.get("steps") or []) if isinstance(s, dict)]


def all_steps(wf: dict):
    for name, job in jobs_of(wf).items():
        for step in steps_of(job):
            yield name, step


def checkout_steps(job: dict) -> list[dict]:
    return [s for s in steps_of(job) if str(s.get("uses", "")).startswith("actions/checkout@")]


def step_publishes(step: dict) -> bool:
    uses = str(step.get("uses", ""))
    with_ = step.get("with") or {}
    if uses.startswith("docker/build-push-action@"):
        if str(with_.get("push", "false")).lower() == "true":
            return True
        if "push=true" in str(with_.get("outputs", "")).replace(" ", ""):
            return True
    if uses.startswith("actions/github-script@") and re.search(
        r"createRelease|updateRelease|createRef|uploadReleaseAsset", str(with_.get("script", ""))
    ):
        return True
    run = str(step.get("run", ""))
    return bool(re.search(r"imagetools\s+create|docker\s+push|git\s+push|gh\s+release|\bgh\s+api\b", run))


def job_has_write_permission(job: dict) -> bool:
    perms = job.get("permissions") or {}
    if isinstance(perms, str):
        return perms == "write-all"
    return any(str(v) == "write" for v in perms.values())


def publishing_jobs(wf: dict) -> set[str]:
    found = set()
    for name, job in jobs_of(wf).items():
        # Any reusable workflow other than the quality gate is treated as a publisher.
        if (job.get("uses") and job.get("uses") != QUALITY) or job_has_write_permission(job):
            found.add(name)
        elif any(step_publishes(s) for s in steps_of(job)):
            found.add(name)
    return found


def gate_jobs(wf: dict) -> list[str]:
    return [n for n, j in jobs_of(wf).items() if j.get("uses") == QUALITY]


# A job whose `if:` uses any of these status functions can run although a job it
# needs failed or was cancelled (`!cancelled()` and `!failure()` included).
BYPASS_STATUS_RE = re.compile(r"\b(?:always|failure|cancelled)\s*\(")


def continue_on_error_set(node: dict) -> bool:
    return "continue-on-error" in node and node["continue-on-error"] is not False


def gate_problems(wf: dict, expected: set[str]) -> list[str]:
    """Every publisher must transitively need the quality gate and build the gated SHA."""
    jobs = jobs_of(wf)
    problems: list[str] = []
    missing = expected - set(jobs)
    if missing:
        problems.append(f"expected publication jobs missing: {sorted(missing)}")
    publishers = publishing_jobs(wf)
    undetected = (expected & set(jobs)) - publishers
    if undetected:
        problems.append(f"expected publication jobs not recognised as publishers: {sorted(undetected)}")
    gates = gate_jobs(wf)
    if not gates:
        return problems + ["no job calls the reusable quality workflow"]
    sources = set()
    for gate in gates:
        match = SOURCE_SHA_RE.match(str((jobs[gate].get("with") or {}).get("sha", "")))
        if not match:
            problems.append(f"{gate}: quality sha input is not a resolved source job output")
            continue
        sources.add(match.group(1))
        if match.group(1) not in ancestors(jobs, gate):
            problems.append(f"{gate}: does not need source job {match.group(1)}")
    if len(sources) != 1:
        return problems + [f"quality gates do not share one source job: {sorted(sources)}"]
    (source,) = sources
    if source in publishers:
        problems.append(f"source job {source} must not publish")
    gate_path: set[str] = set()
    for name in publishers | expected & set(jobs):
        gate_path |= {name} | ancestors(jobs, name)
    for name in sorted(gate_path):
        if BYPASS_STATUS_RE.search(str(jobs[name].get("if", ""))):
            problems.append(f"{name}: job condition can bypass a failed gate: {jobs[name]['if']!r}")
        if continue_on_error_set(jobs[name]):
            problems.append(f"{name}: continue-on-error on the gate path can bypass a failed gate")
    for name in sorted(publishers | expected & set(jobs)):
        anc = ancestors(jobs, name)
        if not any(g in anc for g in gates):
            problems.append(f"{name}: publishes without transitively needing the quality gate")
        if source not in anc:
            problems.append(f"{name}: does not need source job {source}")
        if jobs[name].get("uses"):
            sha = str((jobs[name].get("with") or {}).get("sha", ""))
            m = SOURCE_SHA_RE.match(sha)
            if not m or m.group(1) != source:
                problems.append(f"{name}: reusable publication not given the gated source sha ({sha!r})")
    for name, job in jobs.items():
        if name == source:
            continue
        for step in checkout_steps(job):
            ref = str((step.get("with") or {}).get("ref", ""))
            m = SOURCE_SHA_RE.match(ref)
            if not m or m.group(1) != source or source not in ancestors(jobs, name):
                problems.append(f"{name}: checkout ref {ref!r} is not the gated source sha")
        for step in steps_of(job):
            if str(step.get("uses", "")).startswith("docker/build-push-action@"):
                if (step.get("with") or {}).get("context") != ".":
                    problems.append(f"{name}: build-push-action must build the checked-out path context")
    return problems


QUALITY_COMMANDS = {
    "lock": r"\buv lock --check\b",
    "sync": r"\buv sync\b(?=[^\n]*--frozen)(?=[^\n]*--extra cpu)",
    "pytest": r"\bpytest\b",
    "ruff": r"\bruff check\b",
    "wheel_build": r"\buv build\b[^\n]*--wheel",
    "wheel_install": r"\buv pip install\b[^\n]*\.whl",
    "wheel_smoke": r"^(?![^\n]*docker)[^\n]*smoke_artifact\.py",
}
ORDER = [("lock", "sync"), ("sync", "pytest"), ("sync", "ruff"), ("wheel_build", "wheel_install"),
         ("wheel_install", "wheel_smoke")]


def _first_index(steps: list[dict], pattern: str) -> int | None:
    for i, step in enumerate(steps):
        if re.search(pattern, str(step.get("run", "")), re.MULTILINE):
            return i
    return None


def quality_problems(wf: dict) -> list[str]:
    problems: list[str] = []
    on = wf.get("on") or wf.get(True) or {}
    call = on.get("workflow_call") if isinstance(on, dict) else None
    inputs = (call or {}).get("inputs") or {}
    if not call or not (inputs.get("sha") or {}).get("required"):
        problems.append("quality must be a reusable workflow with a required sha input")
    jobs = jobs_of(wf)
    if not jobs:
        return problems + ["quality workflow has no jobs"]
    found: dict[str, tuple[str, int]] = {}
    image_ok = False
    for name, job in jobs.items():
        steps = steps_of(job)
        checkouts = checkout_steps(job)
        if not checkouts:
            problems.append(f"{name}: no checkout of the gated sha")
        for step in checkouts:
            if str((step.get("with") or {}).get("ref", "")).replace(" ", "") != "${{inputs.sha}}":
                problems.append(f"{name}: checkout does not use inputs.sha")
        verified = any(
            "git rev-parse HEAD" in str(s.get("run", ""))
            and any(str(v).replace(" ", "") == "${{inputs.sha}}" for v in (s.get("env") or {}).values())
            for s in steps
        )
        if not verified:
            problems.append(f"{name}: does not verify HEAD equals inputs.sha")
        if job_has_write_permission(job):
            problems.append(f"{name}: quality job has write permission")
        if continue_on_error_set(job):
            problems.append(f"{name}: quality job sets continue-on-error")
        for i, step in enumerate(steps):
            if continue_on_error_set(step):
                problems.append(f"{name}: quality step {i} sets continue-on-error")
        for i, step in enumerate(steps):
            uses = str(step.get("uses", ""))
            if step_publishes(step) or uses.startswith("docker/login-action@"):
                problems.append(f"{name}: quality step {i} logs in or pushes")
        for key, pattern in QUALITY_COMMANDS.items():
            idx = _first_index(steps, pattern)
            if idx is not None and key not in found:
                found[key] = (name, idx)
        builds = [
            i for i, s in enumerate(steps)
            if str(s.get("uses", "")).startswith("docker/build-push-action@")
            and str((s.get("with") or {}).get("push", "")).lower() == "false"
            and str((s.get("with") or {}).get("load", "")).lower() == "true"
            and re.search(r"^VARIANT=cpu$", str((s.get("with") or {}).get("build-args", "")), re.MULTILINE)
        ]
        if builds:
            b = builds[0]
            smoke = _first_index(steps[b + 1:], r"docker run\b(?=[^\n]*--network none)[^\n]*smoke_artifact\.py")
            uid = _first_index(steps[b + 1:], r"docker run\b[^\n]*\bid -u\b|docker run\b[^\n]*\bid\b[^\n]*-u")
            uid_check = any("568" in str(s.get("run", "")) for s in steps[b + 1:])
            if smoke is not None and uid is not None and uid_check:
                image_ok = True
    for key in QUALITY_COMMANDS:
        if key not in found:
            problems.append(f"quality gate lacks {key} step")
    for before, after in ORDER:
        if before in found and after in found:
            if found[before][0] != found[after][0] or found[before][1] >= found[after][1]:
                problems.append(f"quality step {before} must precede {after} in the same job")
    if not image_ok:
        problems.append("quality lacks a non-pushing local CPU image build followed by runtime and uid 568 smoke")
    return problems


def hygiene_problems(wf: dict) -> list[str]:
    problems: list[str] = []
    for name, step in all_steps(wf):
        run = str(step.get("run", ""))
        for line in run.splitlines():
            if re.search(r"\buv\s+lock\b", line) and "--check" not in line:
                problems.append(f"{name}: mutating `uv lock`: {line.strip()}")
            if re.search(r"\buv\s+sync\b", line) and "--frozen" not in line:
                problems.append(f"{name}: unfrozen `uv sync`: {line.strip()}")
            if re.search(r"\buv\s+run\b", line) and "--frozen" not in line:
                problems.append(f"{name}: unfrozen `uv run`: {line.strip()}")
            if "visibility" in line or re.search(r"\|\|\s*true\b", line):
                problems.append(f"{name}: visibility mutation or masked failure: {line.strip()}")
        uses = str(step.get("uses", ""))
        if uses and not uses.startswith("./"):
            action, _, ref = uses.partition("@")
            if not re.fullmatch(r"[0-9a-f]{40}", ref):
                problems.append(f"{name}: action not pinned to a full SHA: {uses}")
            elif action in BASELINE_PINS and BASELINE_PINS[action] != ref:
                problems.append(f"{name}: pinned SHA for {action} changed")
    return problems



# secret-scan.yml is deliberately not listed: it pins its own checkout commit and
# runs Gitleaks from a digest-pinned container (`docker://...@sha256:`), which the
# 40-hex action-pin hygiene rule above does not model.
ALL_WORKFLOWS = ["test.yml", "lint.yml", "release.yml", "docker-publish.yml", "quality.yml"]
PUBLICATION_WORKFLOWS = ["release.yml", "docker-publish.yml"]


# --------------------------------------------------------------------------
# Parser sanity
# --------------------------------------------------------------------------

def test_parser_handles_workflow_subset():
    doc = parse_yaml(
        "on:\n  push:\n    branches: [\"main\", dev]\njobs:\n  a:\n    needs: [x, y]  # c\n"
        "    steps:\n      - name: one\n        uses: o/r@abc # v1\n        with:\n          ref: ${{ inputs.sha }}\n"
        "      - run: |\n          echo 'a # b'\n          x: y\n        env:\n          K: v\n"
        "    list:\n    - p\n    - q: 1\n"
    )
    assert doc["on"]["push"]["branches"] == ["main", "dev"]
    job = doc["jobs"]["a"]
    assert job["needs"] == ["x", "y"]
    assert job["steps"][0] == {"name": "one", "uses": "o/r@abc", "with": {"ref": "${{ inputs.sha }}"}}
    assert job["steps"][1]["run"] == "echo 'a # b'\nx: y\n"
    assert job["steps"][1]["env"] == {"K": "v"}
    assert job["list"] == ["p", {"q": "1"}]


@pytest.mark.parametrize("text", [
    "a: {b: c}\n",
    "a:\n  - {b: c}\n",
    "a: [x, {b: c}]\n",
    "a: [x, [y]]\n",
    "a: [\"x, y\", z]\n",
])
def test_parser_rejects_unsupported_flow_collections(text):
    with pytest.raises(ValueError):
        parse_yaml(text)


def _normalise(value):
    """PyYAML -> reader shape: scalars become the reader's strings/bools, `on` stays a key."""
    if isinstance(value, dict):
        return {("on" if k is True else str(k)): _normalise(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalise(v) for v in value]
    if isinstance(value, bool) or value is None:
        return value
    return str(value)


@pytest.mark.parametrize("name", ALL_WORKFLOWS)
def test_reader_agrees_with_pyyaml(name):
    yaml = pytest.importorskip("yaml")
    text = (WORKFLOWS / name).read_text()
    assert _normalise(parse_yaml(text)) == _normalise(yaml.safe_load(text))


# --------------------------------------------------------------------------
# Real workflow checks: publication gate
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(EXPECTED_PUBLISHERS))
def test_every_publication_job_is_gated_on_the_published_sha(name):
    assert gate_problems(load(name), EXPECTED_PUBLISHERS[name]) == []


def test_quality_gate_runs_all_six_checks_on_the_exact_sha():
    assert quality_problems(load("quality.yml")) == []


@pytest.mark.parametrize("name", ALL_WORKFLOWS)
def test_no_lock_regeneration_visibility_mutation_or_unpinned_actions(name):
    assert hygiene_problems(load(name)) == []


def test_existing_pins_are_preserved():
    used = {}
    for name in ALL_WORKFLOWS:
        for _, step in all_steps(load(name)):
            uses = str(step.get("uses", ""))
            if "@" in uses:
                action, _, ref = uses.partition("@")
                used.setdefault(action, set()).add(ref)
    for action, sha in BASELINE_PINS.items():
        assert used.get(action) == {sha}, action


@pytest.mark.parametrize("name", ["docker-publish.yml", "release.yml", "quality.yml"])
def test_no_run_step_in_publication_workflows_interpolates_expressions(name):
    # Expressions and step outputs reach shell only through `env:`; no allow-list is
    # needed (registry and image name come from the workflow env as $REGISTRY/$IMAGE_NAME).
    offenders = [(job, step.get("name")) for job, step in all_steps(load(name)) if "${{" in str(step.get("run", ""))]
    assert offenders == []


# --------------------------------------------------------------------------
# Real workflow checks: protected-ref split and duplicated image jobs
# --------------------------------------------------------------------------

def test_release_jobs_and_gate_ordering():
    jobs = jobs_of(load("release.yml"))
    assert set(jobs) == {"source", "quality", "release", *IMAGE_JOBS}
    assert needs_of(jobs["source"]) == []
    assert jobs["quality"]["uses"] == QUALITY
    assert needs_of(jobs["release"]) == ["source", "quality"]


@pytest.mark.parametrize("job", IMAGE_JOBS)
def test_release_image_jobs_need_gate_and_release(job):
    assert needs_of(jobs_of(load("release.yml"))[job]) == RELEASE_NEEDS[job]


def test_docker_publish_jobs_and_needs():
    jobs = jobs_of(load("docker-publish.yml"))
    assert set(jobs) == {"source", "quality", *IMAGE_JOBS}
    assert jobs["quality"]["uses"] == QUALITY
    for job in IMAGE_JOBS:
        assert needs_of(jobs[job]) == DOCKER_NEEDS[job], job


@pytest.mark.parametrize("job", IMAGE_JOBS)
def test_image_job_copies_aligned_ignoring_needs(job):
    def body(name):
        return {k: v for k, v in jobs_of(load(name))[job].items() if k != "needs"}

    assert body("release.yml") == body("docker-publish.yml")


def test_source_jobs_expose_the_same_outputs():
    # The image job copies read needs.source.outputs.*; both source jobs must provide them.
    release = jobs_of(load("release.yml"))["source"]["outputs"]
    docker = jobs_of(load("docker-publish.yml"))["source"]["outputs"]
    assert set(release) == set(docker) == {"sha", "tag", "version", "build_version"}


def test_release_triggers_on_v_tags_only():
    assert load("release.yml")["on"] == {"push": {"tags": ["v*"]}}


def test_docker_publish_triggers_on_dev_branch_only():
    on = load("docker-publish.yml")["on"]
    assert set(on) == {"push"}
    assert on["push"]["branches"] == ["dev"]
    assert "tags" not in on["push"]


@pytest.mark.parametrize("name", PUBLICATION_WORKFLOWS)
def test_no_reusable_or_manual_entry_points(name):
    code = "\n".join(_strip_comment(line) for line in (WORKFLOWS / name).read_text().splitlines())
    for word in ("workflow_call", "workflow_dispatch", "inputs."):
        assert word not in code


def test_workflows_live_where_gitea_reads_them():
    # Gitea reads only the FIRST of .gitea/workflows and .github/workflows that exists;
    # a .gitea/workflows directory would silently stop every workflow in .github.
    assert not (ROOT / ".gitea" / "workflows").exists()
    assert (WORKFLOWS / "secret-scan.yml").is_file()


# --------------------------------------------------------------------------
# Real workflow checks: quality job internals
# --------------------------------------------------------------------------

# The steps of the quality `checks` job that must run, in order, before pytest so the
# real-wheel tests in tests/test_packaging.py (fixture `built_wheel`: `uv pip install
# --offline --require-hashes -r build-constraints.txt`) find the pinned backend in the
# uv cache instead of skipping.
def _quality_checks_steps() -> list[dict]:
    return steps_of(jobs_of(load("quality.yml"))["checks"])


def _step_index(steps: list[dict], pattern: str) -> int:
    for i, step in enumerate(steps):
        if re.search(pattern, str(step.get("run", "")), re.MULTILINE):
            return i
    raise AssertionError(f"no step matching {pattern!r}")


PYTEST_RE = r"/\.venv/bin/pytest\b"
PROVISION_RE = r"\buv pip install\b[^\n]*--require-hashes -r build-constraints\.txt"


def test_quality_provisions_pinned_backend_into_a_fixed_uv_cache_before_pytest():
    steps = _quality_checks_steps()
    provision = _step_index(steps, PROVISION_RE)
    pytest_idx = _step_index(steps, PYTEST_RE)
    assert provision < pytest_idx, "pinned backend must be in the uv cache before pytest"
    # The pytest step overrides HOME/XDG_CACHE_HOME, which would move uv's default
    # cache away from the one the provisioning step filled; the step must resolve
    # the cache directory before the override and hand it to pytest explicitly.
    run = str(steps[pytest_idx]["run"])
    resolved = run.find('uv_cache_dir="$(uv cache dir)"')
    assert 0 <= resolved < run.index("env -u"), run
    assert 'UV_CACHE_DIR="$uv_cache_dir"' in run[run.index("env -u"):]
    assert "-u UV_CACHE_DIR" not in run


def test_quality_pytest_fails_when_a_packaging_test_is_skipped():
    run = str(_quality_checks_steps()[_step_index(_quality_checks_steps(), PYTEST_RE)]["run"])
    assert re.search(r"/\.venv/bin/pytest\b[^\n]*(?:\\\n[^\n]*)*\s-rs\b", run), "pytest must report skips (-rs)"
    assert "set -euo pipefail" in run
    assert re.search(r"\| tee \"\$[A-Za-z_]+\"", run), "pytest output must be captured"
    assert re.search(r"grep -E[^\n]*SKIPPED[^\n]*test_packaging\\?\.py[^\n]*\n[^\n]*exit 1", run) or re.search(
        r"if grep -E[^\n]*SKIPPED[^\n]*test_packaging\\?\.py[^\n]*; then", run
    ), "a skipped tests/test_packaging.py test must fail the step"


def test_quality_pytest_runs_from_a_scratch_cwd_against_the_workspace():
    run = str(_quality_checks_steps()[_step_index(_quality_checks_steps(), PYTEST_RE)]["run"])
    assert re.search(r'^\s*cd "\$\(mktemp -d "\$RUNNER_TEMP/[^"]+"\)"$', run, re.MULTILINE), run
    cmd = run[run.index("/.venv/bin/pytest"):]
    assert '-c "$GITHUB_WORKSPACE/pyproject.toml"' in cmd
    assert '--rootdir "$GITHUB_WORKSPACE"' in cmd
    assert '"$GITHUB_WORKSPACE/tests"' in cmd
    assert "-p no:cacheprovider" in cmd
    for isolation in ('env -u OUTPUT_DIR -u CACHE_DIR', 'HOME="$scratch/home"', 'DATA_DIR="$scratch/data"',
                      'INSIGHTFACE_HOME="$scratch/models"', 'XDG_CACHE_HOME='):
        assert isolation in run


# --------------------------------------------------------------------------
# Real workflow checks: release source and tags
# --------------------------------------------------------------------------

def test_release_source_requires_commit_on_main():
    run = find_step(load("release.yml"), "source", "source")["run"]
    assert re.search(r'git merge-base --is-ancestor "\$SOURCE_SHA" refs/remotes/origin/main', run)


def test_no_workflow_creates_tags_and_release_reverifies_tag_first():
    # Tags are pushed to protected refs by a maintainer; workflows only verify them.
    for name in PUBLICATION_WORKFLOWS:
        for job, step in all_steps(load(name)):
            assert not re.search(r"\bgit\s+(tag|push)\b", str(step.get("run", ""))), (name, job)
    steps = steps_of(jobs_of(load("release.yml"))["release"])
    verify = next(i for i, s in enumerate(steps) if s.get("id") == "verify-tag")
    publish = next(i for i, s in enumerate(steps) if step_publishes(s))
    assert verify < publish, "tag must be re-verified before the GitHub release is published"


# --------------------------------------------------------------------------
# Bypass sensitivity: each mutation must be reported
# --------------------------------------------------------------------------

def _drop_gate(wf: dict, job: str) -> dict:
    wf = copy.deepcopy(wf)
    gates = set(gate_jobs(wf))
    jobs = jobs_of(wf)
    jobs[job]["needs"] = [n for n in needs_of(jobs[job]) if n not in gates and not (gates & ancestors(jobs, n))]
    if not jobs[job]["needs"]:
        jobs[job].pop("needs")
    return wf


@pytest.mark.parametrize(
    "name,job",
    [(name, job) for name, jobs in sorted(EXPECTED_PUBLISHERS.items()) for job in sorted(jobs)],
)
def test_removing_gate_edge_is_detected(name, job):
    wf = load(name)
    assert gate_problems(wf, EXPECTED_PUBLISHERS[name]) == []
    problems = gate_problems(_drop_gate(wf, job), EXPECTED_PUBLISHERS[name])
    assert any(p.startswith(f"{job}:") for p in problems), problems


@pytest.mark.parametrize("ref", ["${{ github.ref }}", "${{ inputs.tag }}", "${{ inputs.tag || github.ref }}",
                                 "${{ github.sha }}", "main", None])
@pytest.mark.parametrize("name", sorted(EXPECTED_PUBLISHERS))
def test_redirecting_publication_checkout_is_detected(name, ref):
    wf = load(name)
    step = checkout_steps(jobs_of(wf)["build-cpu"])[0]
    if ref is None:
        step["with"].pop("ref")
    else:
        step["with"]["ref"] = ref
    assert any("build-cpu: checkout ref" in p for p in gate_problems(wf, EXPECTED_PUBLISHERS[name]))


@pytest.mark.parametrize("name", sorted(EXPECTED_PUBLISHERS))
def test_redirecting_gate_source_is_detected(name):
    wf = load(name)
    gate = gate_jobs(wf)[0]
    jobs_of(wf)[gate]["with"]["sha"] = "${{ github.sha }}"
    assert gate_problems(wf, EXPECTED_PUBLISHERS[name])


def test_reusable_publisher_with_other_sha_is_detected():
    wf = load("release.yml")
    jobs_of(wf)["publish-elsewhere"] = {"needs": ["source", "quality"], "uses": "./.github/workflows/other.yml",
                                        "with": {"sha": "${{ github.sha }}"}}
    problems = gate_problems(wf, EXPECTED_PUBLISHERS["release.yml"])
    assert any(p.startswith("publish-elsewhere:") for p in problems), problems


def test_git_context_build_is_detected():
    wf = load("docker-publish.yml")
    for step in steps_of(jobs_of(wf)["build-rocm"]):
        if str(step.get("uses", "")).startswith("docker/build-push-action@"):
            step["with"].pop("context")
    assert any("path context" in p for p in gate_problems(wf, EXPECTED_PUBLISHERS["docker-publish.yml"]))


def test_new_ungated_publisher_is_detected():
    wf = load("docker-publish.yml")
    jobs_of(wf)["early-push"] = {
        "runs-on": "ubuntu-latest",
        "steps": [{"uses": "docker/build-push-action@" + BASELINE_PINS["docker/build-push-action"],
                   "with": {"context": ".", "push": True}}],
    }
    problems = gate_problems(wf, EXPECTED_PUBLISHERS["docker-publish.yml"])
    assert any(p.startswith("early-push:") for p in problems), problems


def test_omitted_publication_job_is_detected():
    wf = load("docker-publish.yml")
    jobs_of(wf).pop("build-intel")
    assert any("missing" in p for p in gate_problems(wf, EXPECTED_PUBLISHERS["docker-publish.yml"]))


def _image_build_step(wf: dict) -> tuple[str, int]:
    for name, job in jobs_of(wf).items():
        for i, step in enumerate(steps_of(job)):
            if str(step.get("uses", "")).startswith("docker/build-push-action@"):
                return name, i
    raise AssertionError("no image build in quality")


def test_quality_mutation_pushing_image_is_detected():
    wf = load("quality.yml")
    name, i = _image_build_step(wf)
    steps_of(jobs_of(wf)[name])[i]["with"]["push"] = True
    assert quality_problems(wf)


def test_quality_mutation_push_before_smoke_is_detected():
    wf = load("quality.yml")
    name, i = _image_build_step(wf)
    jobs_of(wf)[name]["steps"].insert(i + 1, {"run": "docker push winnow-quality:cpu-smoke\n"})
    assert quality_problems(wf)


def test_quality_mutation_smoke_before_build_is_detected():
    wf = load("quality.yml")
    name, i = _image_build_step(wf)
    steps = jobs_of(wf)[name]["steps"]
    build = steps.pop(i)
    steps.append(build)
    assert any("CPU image" in p for p in quality_problems(wf))


def test_quality_mutation_wrong_ref_is_detected():
    wf = load("quality.yml")
    for job in jobs_of(wf).values():
        checkout_steps(job)[0]["with"]["ref"] = "${{ github.ref }}"
    assert any("inputs.sha" in p for p in quality_problems(wf))


@pytest.mark.parametrize("key", sorted(QUALITY_COMMANDS))
def test_quality_mutation_dropping_a_check_is_detected(key):
    wf = load("quality.yml")
    for job in jobs_of(wf).values():
        job["steps"] = [s for s in steps_of(job)
                        if not re.search(QUALITY_COMMANDS[key], str(s.get("run", "")), re.MULTILINE)]
    assert any(key in p for p in quality_problems(wf))


@pytest.mark.parametrize("run", [
    "uv lock\n",
    "uv sync --extra cpu\n",
    "uv run pytest\n",
    "gh api -X PATCH /user/packages/container/winnow -f visibility=public || true\n",
])
def test_hygiene_mutations_are_detected(run):
    wf = load("release.yml")
    jobs_of(wf)["source"]["steps"].append({"run": run})
    assert hygiene_problems(wf)


@pytest.mark.parametrize("condition", ["always()", "${{ always() }}", "failure() || success()", "cancelled()",
                                       "!cancelled()", "${{ !failure() && true }}"])
@pytest.mark.parametrize("name", sorted(EXPECTED_PUBLISHERS))
def test_bypass_condition_on_publisher_or_gate_path_is_detected(name, condition):
    clean = load(name)
    jobs = jobs_of(clean)
    for job in sorted(EXPECTED_PUBLISHERS[name]):
        for target in sorted({job} | ancestors(jobs, job)):
            wf = copy.deepcopy(clean)
            jobs_of(wf)[target]["if"] = condition
            problems = gate_problems(wf, EXPECTED_PUBLISHERS[name])
            assert any(p.startswith(f"{target}:") and "bypass" in p for p in problems), (job, target, problems)


def test_harmless_job_condition_is_not_reported():
    wf = load("docker-publish.yml")
    jobs_of(wf)["build-cpu"]["if"] = "github.repository == 'sudolulo/winnow'"
    assert gate_problems(wf, EXPECTED_PUBLISHERS["docker-publish.yml"]) == []


@pytest.mark.parametrize("name", sorted(EXPECTED_PUBLISHERS))
def test_continue_on_error_on_gate_path_is_detected(name):
    clean = load(name)
    source = next(iter({SOURCE_SHA_RE.match(str(jobs_of(clean)[g]["with"]["sha"])).group(1)
                        for g in gate_jobs(clean)}))
    wf = copy.deepcopy(clean)
    jobs_of(wf)[source]["continue-on-error"] = True
    assert any(p.startswith(f"{source}:") for p in gate_problems(wf, EXPECTED_PUBLISHERS[name]))


@pytest.mark.parametrize("value", [True, "${{ matrix.experimental }}", "true"])
@pytest.mark.parametrize("level", ["job", "step"])
def test_quality_continue_on_error_is_detected(level, value):
    wf = load("quality.yml")
    for job in jobs_of(wf).values():
        target = job if level == "job" else steps_of(job)[-1]
        target["continue-on-error"] = value
        break
    assert any("continue-on-error" in p for p in quality_problems(wf))


def test_unpinned_or_repinned_action_is_detected():
    wf = load("quality.yml")
    job = next(iter(jobs_of(wf).values()))
    checkout_steps(job)[0]["uses"] = "actions/checkout@v4"
    assert hygiene_problems(wf)
    checkout_steps(job)[0]["uses"] = "actions/checkout@" + "0" * 40
    assert hygiene_problems(wf)


# --------------------------------------------------------------------------
# Behavioral: execute workflow shell steps locally
# --------------------------------------------------------------------------

def find_step(wf: dict, job: str, step_id: str) -> dict:
    for step in steps_of(jobs_of(wf)[job]):
        if step.get("id") == step_id:
            return step
    raise AssertionError(f"step {step_id} not found in job {job}")


def find_named_step(wf: dict, job: str, name: str) -> dict:
    for step in steps_of(jobs_of(wf)[job]):
        if step.get("name") == name:
            return step
    raise AssertionError(f"step {name!r} not found in job {job}")


def _parse_output(text: str) -> dict:
    """Parse a $GITHUB_OUTPUT file, including `key<<MARKER` multi-line values."""
    result, lines, i = {}, text.splitlines(), 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^([A-Za-z_]+)<<(\S+)$", line)
        if m:
            key, marker, values = m.group(1), m.group(2), []
            i += 1
            while lines[i] != marker:
                values.append(lines[i])
                i += 1
            result[key] = "\n".join(values)
        elif "=" in line:
            key, value = line.split("=", 1)
            result[key] = value
        i += 1
    return result


def run_script(script: str, *, cwd: Path, tmp: Path, env: dict | None = None) -> tuple[int, dict, str]:
    out = tmp / "github_output"
    out.write_text("")
    full_env = {
        "PATH": f"{tmp / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}",
        "GITHUB_OUTPUT": str(out),
        "REGISTRY": REGISTRY,
        "IMAGE_NAME": IMAGE_NAME,
        **(env or {}),
    }
    proc = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
                          cwd=cwd, env=full_env, capture_output=True, text=True, timeout=60)
    return proc.returncode, _parse_output(out.read_text()), proc.stdout + proc.stderr


@needs_bash
@pytest.mark.parametrize(
    ("tag", "version"),
    [("v0.6.6", "0.6.6"), ("v10.20.30", "10.20.30"), ("v1.0.0-rc.1", "1.0.0-rc.1")],
)
def test_release_tag_resolution_accepts_versions(tag, version, tmp_path):
    step = find_step(load("release.yml"), "source", "tag")
    rc, out, log = run_script(step["run"], cwd=tmp_path, tmp=tmp_path, env={"GITHUB_REF_NAME": tag})
    assert rc == 0, log
    assert out == {"TAG": tag, "VERSION": version}


@needs_bash
@pytest.mark.parametrize(
    "tag",
    ["v1.2", "vfoo", "1.2.3", "v1.2.3;id", "v1.2.3$(id)", "v1.2.3\nX=1", "v1.2.3+build", "v1.2.3-", ""],
)
def test_release_tag_resolution_rejects_unexpected_tags(tag, tmp_path):
    step = find_step(load("release.yml"), "source", "tag")
    rc, out, _ = run_script(step["run"], cwd=tmp_path, tmp=tmp_path, env={"GITHUB_REF_NAME": tag})
    assert rc != 0
    assert out == {}


@needs_bash
def test_changelog_extraction_uses_version_from_env(tmp_path):
    (tmp_path / "CHANGELOG.md").write_text(
        "# Changelog\n\n## [1.2.3] - 2026-01-01\n\n- one\n\n## [1.2.2] - 2025-01-01\n\n- old\n"
    )
    step = find_step(load("release.yml"), "release", "changelog")
    assert step["env"].get("VERSION") == "${{ needs.source.outputs.version }}"
    rc, out, log = run_script(step["run"], cwd=tmp_path, tmp=tmp_path, env={"VERSION": "1.2.3"})
    assert rc == 0, log
    assert out["NOTES"].strip() == "- one"
    # A dot in the version must not act as a regex wildcard.
    rc, out, log = run_script(step["run"], cwd=tmp_path, tmp=tmp_path, env={"VERSION": "1x2x3"})
    assert rc == 0, log
    assert out["NOTES"] == ""


def _fake_docker(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    log = tmp_path / "docker_args"
    fake = bindir / "docker"
    fake.write_text(f'#!/bin/sh\nfor a in "$@"; do printf "%s\\n" "$a"; done > "{log}"\n')
    fake.chmod(0o755)
    return log


def _step_env(step, outputs):
    env = {}
    for key, value in step["env"].items():
        m = re.fullmatch(r"\$\{\{\s*steps\.[A-Za-z0-9_-]+\.outputs\.([A-Za-z_]+)\s*\}\}", value)
        assert m, f"unexpected env value {value!r}"
        env[key] = outputs[m.group(1)]
    return env


@needs_bash
@pytest.mark.parametrize("name", PUBLICATION_WORKFLOWS)
@pytest.mark.parametrize(
    ("source_tag", "want_tags", "want_inspect"),
    [
        ("v1.2.3", [f"{IMAGE}:latest", f"{IMAGE}:v1.2.3"], f"{IMAGE}:latest"),
        ("", [f"{IMAGE}:dev"], f"{IMAGE}:dev"),
    ],
)
def test_merge_passes_tags_as_separate_arguments(name, source_tag, want_tags, want_inspect, tmp_path):
    log = _fake_docker(tmp_path)
    wf = load(name)
    tags_step = find_step(wf, "merge", "tags")
    assert tags_step["env"] == {"INPUT_TAG": "${{ needs.source.outputs.tag }}"}
    rc, outputs, out = run_script(tags_step["run"], cwd=tmp_path, tmp=tmp_path, env={"INPUT_TAG": source_tag})
    assert rc == 0, out
    assert outputs["inspect_tag"] == want_inspect

    digests = tmp_path / "digests"
    digests.mkdir()
    (digests / "aaa").write_text("")
    (digests / "bbb").write_text("")
    create = find_named_step(wf, "merge", "Create and push multi-arch manifest")
    rc, _, out = run_script(create["run"], cwd=digests, tmp=tmp_path, env=_step_env(create, outputs))
    assert rc == 0, out
    want = ["buildx", "imagetools", "create"]
    for tag in want_tags:
        want += ["-t", tag]
    want += [f"{IMAGE}@sha256:aaa", f"{IMAGE}@sha256:bbb"]
    assert log.read_text().splitlines() == want

    inspect = find_named_step(wf, "merge", "Inspect image")
    rc, _, out = run_script(inspect["run"], cwd=tmp_path, tmp=tmp_path, env=_step_env(inspect, outputs))
    assert rc == 0, out
    assert log.read_text().splitlines() == ["buildx", "imagetools", "inspect", want_inspect]


@needs_bash
def test_merge_fails_without_digests(tmp_path):
    _fake_docker(tmp_path)
    create = find_named_step(load("release.yml"), "merge", "Create and push multi-arch manifest")
    empty = tmp_path / "digests"
    empty.mkdir()
    rc, _, _ = run_script(create["run"], cwd=empty, tmp=tmp_path, env={"IMAGE_TAGS": f"{IMAGE}:latest"})
    assert rc != 0
    assert not (tmp_path / "docker_args").exists()


def _git(cwd: Path, *args: str, env: dict) -> str:
    return subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True,
                          timeout=30).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path / "home"),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid",
    }
    (tmp_path / "home").mkdir()
    remote = tmp_path / "remote.git"
    work = tmp_path / "work"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], env=env, check=True, timeout=30)
    work.mkdir()
    _git(work, "init", "-q", "-b", "main", env=env)
    _git(work, "remote", "add", "origin", str(remote), env=env)

    def write_versions(project: str, lock: str) -> None:
        (work / "pyproject.toml").write_text(f'[project]\nname = "winnow"\nversion = "{project}"\n')
        (work / "uv.lock").write_text(
            'version = 1\n\n[[package]]\nname = "other"\nversion = "9.9.9"\n\n'
            f'[[package]]\nname = "winnow"\nversion = "{lock}"\n'
        )

    write_versions("1.2.3", "1.2.3")
    _git(work, "add", ".", env=env)
    _git(work, "commit", "-q", "-m", "c1", env=env)
    c1 = _git(work, "rev-parse", "HEAD", env=env)
    (work / "f").write_text("x")
    _git(work, "add", ".", env=env)
    _git(work, "commit", "-q", "-m", "c2", env=env)
    c2 = _git(work, "rev-parse", "HEAD", env=env)
    _git(work, "push", "-q", "origin", "main", env=env)
    _git(work, "checkout", "-q", "--detach", c2, env=env)

    class Repo:
        pass

    r = Repo()
    r.env, r.work, r.remote, r.c1, r.c2, r.tmp = env, work, remote, c1, c2, tmp_path
    r.write_versions = write_versions
    r.git = lambda *a: _git(work, *a, env=env)
    return r


def run_step(repo, step: dict, extra_env: dict) -> tuple[int, dict, str]:
    return run_script(step["run"], cwd=repo.work, tmp=repo.tmp, env={**repo.env, **extra_env})


def _resolve(repo, **env):
    step = find_step(load("release.yml"), "source", "source")
    base = {"SOURCE_SHA": repo.c2, "TAG": "v1.2.3", "VERSION": "1.2.3"}
    base.update(env)
    return run_step(repo, step, base)


def test_release_source_resolves_pushed_tag(repo):
    repo.git("tag", "v1.2.3", repo.c2)
    rc, out, log = _resolve(repo)
    assert rc == 0, log
    assert out == {"sha": repo.c2, "tag": "v1.2.3", "version": "1.2.3"}


def test_release_source_accepts_annotated_tag_on_same_commit(repo):
    repo.git("tag", "-a", "-m", "r", "v1.2.3", repo.c2)
    rc, out, log = _resolve(repo)
    assert rc == 0, log
    assert out["sha"] == repo.c2


@pytest.mark.parametrize("case", ["lock_mismatch", "pyproject_mismatch", "tag_other_commit", "missing_tag",
                                  "head_differs", "tag_version_disagree", "version_not_project"])
def test_release_source_fails_closed(repo, case):
    env = {}
    tag, target = "v1.2.3", repo.c2
    if case == "lock_mismatch":
        repo.write_versions("1.2.3", "1.2.2")
    elif case == "pyproject_mismatch":
        repo.write_versions("1.2.2", "1.2.3")
    elif case == "tag_other_commit":
        target = repo.c1
    elif case == "head_differs":
        env["SOURCE_SHA"] = repo.c1
    elif case == "tag_version_disagree":
        env["VERSION"] = "1.2.4"
    elif case == "version_not_project":
        tag = "v1.2.4"
        env.update(TAG=tag, VERSION="1.2.4")
    if case != "missing_tag":
        repo.git("tag", tag, target)
    rc, out, log = _resolve(repo, **env)
    assert rc != 0 and "sha" not in out, log


def test_release_source_rejects_commit_not_on_main(repo):
    repo.git("checkout", "-q", "-b", "side", repo.c2)
    (repo.work / "side").write_text("off main")
    repo.git("add", ".")
    repo.git("commit", "-q", "-m", "side")
    sha = repo.git("rev-parse", "HEAD")
    repo.git("checkout", "-q", "--detach", sha)
    repo.git("tag", "v1.2.3", sha)
    rc, out, log = _resolve(repo, SOURCE_SHA=sha)
    assert rc != 0 and "sha" not in out, log
    assert "origin/main" in log


def test_release_source_fetches_main_when_tracking_ref_is_absent(repo):
    repo.git("tag", "v1.2.3", repo.c2)
    repo.git("update-ref", "-d", "refs/remotes/origin/main")
    rc, out, log = _resolve(repo)
    assert rc == 0, log
    assert out["sha"] == repo.c2
    assert repo.git("rev-parse", "refs/remotes/origin/main") == repo.c2


def _verify_tag(repo, **env):
    step = find_step(load("release.yml"), "release", "verify-tag")
    base = {"SOURCE_SHA": repo.c2, "TAG": "v1.2.3", "VERSION": "1.2.3"}
    base.update(env)
    return run_step(repo, step, base)


def test_verify_tag_accepts_tag_at_gated_sha(repo):
    repo.git("tag", "v1.2.3", repo.c2)
    rc, _, log = _verify_tag(repo)
    assert rc == 0, log


@pytest.mark.parametrize("case", ["tag_other_commit", "missing_tag", "lock_mismatch", "tag_version_disagree"])
def test_verify_tag_fails_closed(repo, case):
    env = {}
    if case == "tag_other_commit":
        repo.git("tag", "v1.2.3", repo.c1)
    elif case != "missing_tag":
        repo.git("tag", "v1.2.3", repo.c2)
    if case == "lock_mismatch":
        repo.write_versions("1.2.3", "1.2.2")
    if case == "tag_version_disagree":
        env["TAG"] = "v1.2.4"
    rc, _, log = _verify_tag(repo, **env)
    assert rc != 0, log


def _image_source(repo, **env):
    step = find_step(load("docker-publish.yml"), "source", "source")
    base = {"EVENT_SHA": repo.c2, "EVENT_REF": "refs/heads/dev"}
    base.update(env)
    return run_step(repo, step, base)


def test_image_source_dev_route_pins_event_sha(repo):
    rc, out, log = _image_source(repo)
    assert rc == 0, log
    assert out == {"sha": repo.c2, "tag": "", "version": "", "build_version": "dev"}


@pytest.mark.parametrize("env", [{"EVENT_REF": "refs/heads/main"}, {"EVENT_REF": "refs/tags/v1.2.3"},
                                 {"EVENT_SHA": "abc123"}, {"EVENT_SHA": "0" * 40}])
def test_image_source_fails_closed(repo, env):
    rc, out, _ = _image_source(repo, **env)
    assert rc != 0 and "sha" not in out


def test_quality_version_step(repo):
    step = find_step(load("quality.yml"), "checks", "versions")
    assert run_step(repo, step, {"EXPECTED_VERSION": ""})[0] == 0
    assert run_step(repo, step, {"EXPECTED_VERSION": "1.2.3"})[0] == 0
    assert run_step(repo, step, {"EXPECTED_VERSION": "1.2.4"})[0] != 0
    repo.write_versions("1.2.3", "1.2.2")
    assert run_step(repo, step, {"EXPECTED_VERSION": "1.2.3"})[0] != 0
