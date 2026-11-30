# Contributing to winnow

Bug reports, feature requests, and pull requests are all welcome.

## Before You Start

- Check [existing issues](https://github.com/sudolulo/winnow/issues) to avoid duplicates.
- For large changes, open an issue first to discuss the approach.
- All PRs target the `dev` branch — never `main` directly.

## Development Setup

Requires Python 3.13+ and [uv](https://astral.sh/uv).

```bash
git clone https://github.com/sudolulo/winnow.git
cd winnow
git checkout dev
uv sync
git config core.hooksPath .githooks
```

The last line activates the project's git hooks. The pre-commit hook automatically runs `uv lock` and stages the result whenever `pyproject.toml` is part of a commit, keeping the lockfile in sync without any extra steps.

## Running Tests and Lint

```bash
uv run pytest          # run the test suite
uv run ruff check      # lint
uv run ruff check --fix  # auto-fix lint issues
```

CI runs both on every push and PR to `main` and `dev`. PRs must pass before merging. CI installs with `uv sync --frozen`, so a stale `uv.lock` fails instead of being regenerated.

## Releases and the publication gate

Every publication route runs the reusable quality gate (`.github/workflows/quality.yml`) on the exact commit it publishes. Nothing is pushed, tagged or released unless the gate passes:

- **Routes.** Publication runs only from protected refs. A push to the protected `dev` branch publishes the `:dev*` images (`docker-publish.yml`). A pushed protected `v*` tag (`vMAJOR.MINOR.PATCH[-PRERELEASE]`) creates the GitHub release and then publishes the release images (`release.yml`). There is no manual dispatch route; `release.yml` builds the release images itself with copies of the `docker-publish.yml` image jobs that differ only in `needs:` (kept aligned by `tests/test_workflows.py`), so no release image is pushed unless the gate and the GitHub release succeed.
- **One immutable source.** Each route resolves its source once, in a `source` job, to a 40-character commit SHA: the pushed `dev` commit, or the commit a pushed tag points to. That SHA is passed to the gate and to every build checkout, so a branch that moves mid-run cannot change what is built. Image builds use the checked-out path context, not a Git URL.
- **Gate contents.** `uv lock --check` (never `uv lock`), `uv sync --frozen --extra cpu`, pytest with isolated paths and dummy service URLs, run from an empty directory after the hash-pinned build backend is in the uv cache (any skipped `tests/test_packaging.py` test fails the gate), Ruff, a wheel built from the source and installed with `--no-deps` into a fresh environment from the frozen lock (then `scripts/smoke_artifact.py` from outside the checkout), and a local `VARIANT=cpu` image that is built and loaded but not pushed. That image runs `scripts/smoke_artifact.py` with `--network none` and must run as uid 568. The multi-arch build, manifest merge, CPU, ROCm and Intel jobs and the release job all depend on the gate.
- **No bypass.** No publishing job, and no job it depends on, may use `always()`, `failure()` or `cancelled()` in its `if:` or set `continue-on-error`; the gate's own jobs and steps never set `continue-on-error`. Release sources must be ancestors of `origin/main`. Step outputs reach shell scripts only through `env:`.
- **Version and tag.** The release version must equal both the `pyproject.toml` version and the `winnow` version in `uv.lock`, and the installed wheel's `winnow.__version__`. This is checked before the gate runs and again before the release is created; the tag must point to the gated commit, or the release stops. No workflow creates or moves tags.
- **Not covered.** The gate runs on GitHub's x86-64 runners. It does not run the ARM64 image, any NVIDIA, ROCm or Intel image, or any hardware execution provider; those images are built only after the gate passes. Package visibility is not changed by any workflow. Running these workflows still needs the maintainer's release decision.

## Pull Request Guidelines

- One logical change per PR.
- If you add behaviour, add a test for it.
- Keep the `CHANGELOG.md` entry in the `[Unreleased]` section updated.
- Commit messages should be plain English describing what changed and why.

## Development Tooling

Development uses Claude Code (Anthropic) for implementation assistance. All code is reviewed and the final call on design, behavior, and what ships is made by the maintainer. Contributions from humans are equally welcome.

## License

By submitting a contribution you agree that your work will be released under the project's [AGPLv3+ license](LICENSE).
