"""Release / image publication workflow checks.

* Every publishing job transitively needs the reusable quality gate and builds
  the one immutable SHA the workflow's `source` job resolved; actions are
  SHA-pinned and no `run:` step interpolates `${{ }}` expressions.
* Workflows run on Gitea only, and Docker work runs on the privileged runner.
* The source, tagging and release steps fail closed, executed locally against a
  throwaway git repository, a fake docker and a loopback API server.

Workflows are read with a small stdlib-only YAML-subset reader.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"
QUALITY = "./.github/workflows/quality.yml"

IMAGES = "./.github/workflows/images.yml"
EXPECTED_PUBLISHERS = {
    "docker-publish.yml": {"images"},
    "release.yml": {"release", "images"},
}

GHCR_IMAGE = "ghcr.io/sudolulo/winnow"
GITEA_IMAGE = "git.arch.fyi/flan/winnow"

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
    return problems



# secret-scan.yml is deliberately not listed: it pins its own checkout commit and
# runs Gitleaks from a digest-pinned container (`docker://...@sha256:`), which the
# 40-hex action-pin hygiene rule above does not model.
ALL_WORKFLOWS = ["test.yml", "lint.yml", "release.yml", "docker-publish.yml", "quality.yml", "images.yml"]
PUBLICATION_WORKFLOWS = ["release.yml", "docker-publish.yml"]
REUSABLE_WORKFLOWS = ["quality.yml", "images.yml"]


# --------------------------------------------------------------------------
# Real workflow checks: publication gate
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(EXPECTED_PUBLISHERS))
def test_every_publication_job_is_gated_on_the_published_sha(name):
    wf = load(name)
    assert gate_problems(wf, EXPECTED_PUBLISHERS[name]) == []
    assert jobs_of(wf)["images"]["uses"] == IMAGES


def test_release_images_wait_for_the_release():
    assert "release" in ancestors(jobs_of(load("release.yml")), "images")


@pytest.mark.parametrize("name", ALL_WORKFLOWS)
def test_no_lock_regeneration_visibility_mutation_or_unpinned_actions(name):
    assert hygiene_problems(load(name)) == []


@pytest.mark.parametrize("name", PUBLICATION_WORKFLOWS + REUSABLE_WORKFLOWS)
def test_no_run_step_in_publication_workflows_interpolates_expressions(name):
    # Expressions and step outputs reach shell only through `env:`; no allow-list is needed.
    offenders = [(job, step.get("name")) for job, step in all_steps(load(name)) if "${{" in str(step.get("run", ""))]
    assert offenders == []


@pytest.mark.parametrize("name", REUSABLE_WORKFLOWS)
def test_reusable_workflows_run_only_when_called_and_cannot_hide_a_failure(name):
    wf = load(name)
    assert set(wf["on"]) == {"workflow_call"}
    for job_name, job in jobs_of(wf).items():
        assert "if" not in job, job_name
        assert not any(continue_on_error_set(node) for node in [job, *steps_of(job)]), job_name
        refs = [(s.get("with") or {}).get("ref") for s in checkout_steps(job)]
        assert all(ref == "${{ inputs.sha }}" for ref in refs), job_name


def test_images_are_built_once_for_both_registries_and_tagged_after_every_build():
    wf = load("images.yml")
    jobs = jobs_of(wf)
    builds = [(name, s["with"]) for name, s in all_steps(wf)
              if str(s.get("uses", "")).startswith("docker/build-push-action@")]
    assert [name for name, _ in builds] == ["build"]
    assert wf["env"]["GHCR_IMAGE"] == GHCR_IMAGE
    assert wf["env"]["GITEA_IMAGE"] == GITEA_IMAGE
    assert builds[0][1]["tags"].split("\n")[:2] == ["${{ env.GHCR_IMAGE }}", "${{ env.GITEA_IMAGE }}"]
    assert builds[0][1]["context"] == "."
    rows = jobs["build"]["strategy"]["matrix"]["include"]
    assert {(r["variant"], r["platform"]) for r in rows} == {
        ("gpu", "linux/amd64"), ("rocm", "linux/amd64"), ("intel", "linux/amd64"),
        ("cpu", "linux/amd64"), ("cpu", "linux/arm64"),
    }
    assert set(jobs["build"]["outputs"]) == {r["id"] for r in rows}
    assert needs_of(jobs["publish"]) == ["build"]


def test_docker_jobs_use_the_privileged_runner_and_never_prune_it():
    # The privileged runner's Docker daemon is shared with other repositories.
    for name in ALL_WORKFLOWS:
        for job_name, job in jobs_of(load(name)).items():
            if job.get("uses"):
                continue
            runs = "\n".join(str(s.get("run", "")) for s in steps_of(job))
            docker = bool(re.search(r"^\s*docker\s", runs, re.M)) or any(
                str(s.get("uses", "")).startswith("docker/") for s in steps_of(job))
            assert job["runs-on"] == ("ubuntu-privileged" if docker else "ubuntu-latest"), (name, job_name)
            assert "prune" not in runs, (name, job_name)


@pytest.mark.parametrize("name", ["test.yml", "lint.yml", "secret-scan.yml", *PUBLICATION_WORKFLOWS])
def test_no_job_runs_on_github(name):
    # Jobs that need a skipped job are skipped too, so guarding the first jobs is enough
    # and no publishing job needs an `if:` of its own.
    first = [job for job in jobs_of(load(name)).values() if not needs_of(job)]
    assert first
    assert all(job.get("if") == "github.server_url != 'https://github.com'" for job in first)


@pytest.mark.parametrize("name", PUBLICATION_WORKFLOWS)
def test_a_running_publication_is_never_cancelled(name):
    assert load(name)["concurrency"]["cancel-in-progress"] is False


def test_workflows_live_where_gitea_reads_them():
    # Gitea reads only the FIRST of .gitea/workflows and .github/workflows that exists;
    # a .gitea/workflows directory would silently stop every workflow in .github.
    assert not (ROOT / ".gitea" / "workflows").exists()


# --------------------------------------------------------------------------
# Behavioral: execute workflow shell steps locally
# --------------------------------------------------------------------------

def find_step(wf: dict, job: str, step_id: str) -> dict:
    for step in steps_of(jobs_of(wf)[job]):
        if step.get("id") == step_id:
            return step
    raise AssertionError(f"step {step_id} not found in job {job}")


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
        **(env or {}),
    }
    proc = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
                          cwd=cwd, env=full_env, capture_output=True, text=True, timeout=60)
    return proc.returncode, _parse_output(out.read_text()), proc.stdout + proc.stderr


@needs_bash
@pytest.mark.parametrize(
    ("tag", "version"),
    [("v10.20.30", "10.20.30"), ("v1.0.0-rc.1", "1.0.0-rc.1")],
)
def test_release_tag_resolution_accepts_versions(tag, version, tmp_path):
    step = find_step(load("release.yml"), "source", "tag")
    rc, out, log = run_script(step["run"], cwd=tmp_path, tmp=tmp_path, env={"GITHUB_REF_NAME": tag})
    assert rc == 0, log
    assert out == {"TAG": tag, "VERSION": version}


@needs_bash
@pytest.mark.parametrize(
    "tag",
    ["v1.2", "v1.2.3$(id)", "v1.2.3\nX=1"],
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


@needs_bash
@pytest.mark.parametrize("name", PUBLICATION_WORKFLOWS)
@pytest.mark.parametrize("missing", ["GHCR_TOKEN", "REGISTRY_TOKEN"])
def test_missing_registry_secret_stops_the_run_and_is_named(name, missing, tmp_path):
    step = steps_of(jobs_of(load(name))["source"])[0]
    env = {"GHCR_TOKEN_SET": "yes", "REGISTRY_TOKEN_SET": "yes"}
    assert set(step["env"]) == set(env)
    assert run_script(step["run"], cwd=tmp_path, tmp=tmp_path, env=env)[0] == 0
    rc, _, log = run_script(step["run"], cwd=tmp_path, tmp=tmp_path, env={**env, f"{missing}_SET": "no"})
    assert rc != 0
    assert f"{missing} is not set" in log


DIGESTS = {name: f"sha256:{char * 64}" for name, char in
           [("GPU", "a"), ("CPU_AMD64", "b"), ("CPU_ARM64", "c"), ("ROCM", "d"), ("INTEL", "e")]}


def _tag_images(tmp_path, tag, inspect='echo "sha256:same"', **digests):
    """Run the tagging step with a fake docker; return its exit code and the `create` calls."""
    log = tmp_path / "docker_args"
    log.write_text("")
    (tmp_path / "bin").mkdir()
    fake = tmp_path / "bin" / "docker"
    fake.write_text(f'#!/bin/bash\nif [ "$3" = inspect ]; then {inspect}; else echo "$*" >> "{log}"; fi\n')
    fake.chmod(0o755)
    step = find_step(load("images.yml"), "publish", "tags")
    env = {"GHCR_IMAGE": GHCR_IMAGE, "GITEA_IMAGE": GITEA_IMAGE, "TAG": tag, **DIGESTS, **digests}
    rc, _, _ = run_script(step["run"], cwd=tmp_path, tmp=tmp_path, env=env)
    return rc, log.read_text().splitlines()


@needs_bash
@pytest.mark.parametrize(
    ("tag", "want"),
    [
        ("", [["dev", "dev-cpu"], ["dev-gpu"], ["dev-rocm"], ["dev-intel"]]),
        (
            "v1.2.3",
            [
                ["latest", "v1.2.3", "cpu", "v1.2.3-cpu"],
                ["gpu", "v1.2.3-gpu"],
                ["rocm", "v1.2.3-rocm"],
                ["intel", "v1.2.3-intel"],
            ],
        ),
    ],
)
def test_both_registries_get_the_same_tags_and_digests(tag, want, tmp_path):
    sources = [["CPU_AMD64", "CPU_ARM64"], ["GPU"], ["ROCM"], ["INTEL"]]
    expected = [
        " ".join(["buildx imagetools create", *(f"-t {image}:{t}" for t in tags),
                  *(f"{image}@{DIGESTS[name]}" for name in names)])
        for tags, names in zip(want, sources, strict=True)
        for image in (GHCR_IMAGE, GITEA_IMAGE)
    ]
    assert _tag_images(tmp_path, tag) == (0, expected)


@needs_bash
def test_no_tag_moves_when_a_build_reported_no_digest(tmp_path):
    rc, calls = _tag_images(tmp_path, "v1.2.3", INTEL="")
    assert rc != 0
    assert calls == []


@needs_bash
def test_tagging_fails_when_registries_serve_different_images(tmp_path):
    rc, _ = _tag_images(tmp_path, "", inspect='echo "sha256:${*: -1}"')
    assert rc != 0


@needs_bash
def test_gitea_release_is_created_once_and_api_errors_fail(tmp_path):
    releases, posts, failing = {}, [], []

    class Api(BaseHTTPRequestHandler):
        def _reply(self, status, body):
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_GET(self):
            tag = self.path.removeprefix("/api/v1/repos/flan/winnow/releases/tags/")
            if failing:
                self._reply(500, {})
            else:
                self._reply(200 if tag in releases else 404, releases.get(tag, {}))

        def do_POST(self):
            assert self.path == "/api/v1/repos/flan/winnow/releases"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            posts.append((self.headers["Authorization"], body))
            releases[body["tag_name"]] = {"id": 1}
            self._reply(201, {"id": 1})

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Api)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    step = find_step(load("release.yml"), "release", "publish")
    env = {
        # Gitea's server_url may end in a slash.
        "SERVER_URL": f"http://127.0.0.1:{server.server_port}/", "REPOSITORY": "flan/winnow", "TOKEN": "job-token",
        "RELEASE_TAG": "v1.2.3", "RELEASE_SHA": "a" * 40, "RELEASE_NOTES": '- "quoted" `notes`\n- two\n',
    }
    try:
        for _ in range(2):
            rc, _, log = run_script(step["run"], cwd=tmp_path, tmp=tmp_path, env=env)
            assert rc == 0, log
        failing.append(True)
        assert run_script(step["run"], cwd=tmp_path, tmp=tmp_path, env=env)[0] != 0
    finally:
        server.shutdown()
        server.server_close()
    assert posts == [("token job-token", {
        "tag_name": "v1.2.3", "target_commitish": "a" * 40, "name": "Release v1.2.3",
        "body": '- "quoted" `notes`\n- two', "draft": False, "prerelease": False,
    })]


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
