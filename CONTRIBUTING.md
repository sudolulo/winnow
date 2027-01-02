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

CI runs on [Gitea](https://git.arch.fyi/flan/winnow), the main repository, for every push and PR to `main` and `dev` there. GitHub is a mirror and runs no workflows, so a PR opened on GitHub shows no checks: run the commands above yourself, and the maintainer runs CI on Gitea before merging. CI runs `uv lock --check` before installing with `uv sync --frozen --extra cpu`, so a stale lockfile fails instead of being regenerated.

## Releases and the publication gate

Every publication route runs the reusable quality gate (`.github/workflows/quality.yml`) on the exact commit it publishes. Nothing is pushed, tagged or released unless the gate passes:

- **Where it runs.** All workflows run on Gitea. The files stay in `.github/workflows` because Gitea reads that directory only while `.gitea/workflows` does not exist. On GitHub the first job of every workflow is skipped, and with it every job that depends on it.
- **Routes.** Publication runs only from protected refs. A push to `dev` publishes the `:dev*` images (`docker-publish.yml`), unless it changes only files in that workflow's `paths-ignore` list, such as Markdown or `uv.lock`. A pushed `v*` tag (`vMAJOR.MINOR.PATCH[-PRERELEASE]`) creates the Gitea release and then publishes the release images (`release.yml`). There is no manual route. GitHub gets the tag through the mirror but no GitHub release.
- **Images.** Both routes call `images.yml`. It builds each variant once, pushes that result by digest to `ghcr.io/sudolulo/winnow` and `git.arch.fyi/flan/winnow`, and moves the tags only after every variant has built, so one failed variant holds back all of them. Rerun the failed jobs to continue. A build cache is kept in `git.arch.fyi/flan/winnow-buildcache`; it can be deleted at any time.
- **Secrets.** Publication needs two Actions secrets on Gitea and stops at the first step if one is missing: `GHCR_TOKEN` (GitHub user `sudolulo`, a classic token with only `write:packages`) and `REGISTRY_TOKEN` (Gitea user `flan`, package read and write). The Gitea release uses the job's own token.
- **Runners.** Jobs that build or run winnow images use `ubuntu-privileged`, one at a time, on a Docker daemon shared with other repositories. They remove only their own builder and test image and must never prune. Other jobs run on `ubuntu-latest`, including the Gitleaks container action. The runner ends any job after one hour, which is why the ARM64 image is built in a job of its own.
- **One immutable source.** Each route resolves its source once, in a `source` job, to a 40-character commit SHA: the pushed `dev` commit, or the commit a pushed tag points to. That SHA is passed to the gate and to every build checkout, so a branch that moves mid-run cannot change what is built. Image builds use the checked-out path context, not a Git URL.
- **Gate contents.** `uv lock --check` (never `uv lock`), `uv sync --frozen --extra cpu`, pytest with isolated paths and dummy service URLs, run from an empty directory, Ruff, a wheel built from the source and installed with `--no-deps` into a fresh environment from the frozen lock (then `scripts/smoke_artifact.py` from outside the checkout), and a local `VARIANT=cpu` image that is built and loaded but not pushed. That image runs `scripts/smoke_artifact.py` with `--network none` and must run as uid 568. The image jobs and the release job all depend on the gate.
- **No bypass.** No publishing job, and no job it depends on, may use `always()`, `failure()` or `cancelled()` in its `if:` or set `continue-on-error`; the gate's own jobs and steps never set `continue-on-error`. Release sources must be ancestors of `origin/main`. Step outputs reach shell scripts only through `env:`.
- **Version and tag.** The release version must match `pyproject.toml`, the `winnow` entry in `uv.lock`, and the installed wheel's `winnow.__version__`. The workflow checks the first two before the gate and again before creating the release; the gate checks the installed wheel. The tag must point to the gated commit, or the release stops. No workflow creates or moves tags.
- **Not covered.** The gate runs on x86-64 runners. It does not run the ARM64 image, any NVIDIA, ROCm or Intel image, or any hardware execution provider; those images are built only after the gate passes. Package visibility is not changed by any workflow. Running these workflows still needs the maintainer's release decision.

## Pull Request Guidelines

- One logical change per PR.
- If you add behaviour, add a test for it.
- Keep the `CHANGELOG.md` entry in the `[Unreleased]` section updated.
- Commit messages should be plain English describing what changed and why.

## License

By submitting a contribution you agree that your work will be released under the project's [AGPLv3+ license](LICENSE).
