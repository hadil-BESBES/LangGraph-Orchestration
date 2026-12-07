---
name: github-actions-ci
description: >-
  Use this skill when setting up or verifying lightweight GitHub Actions CI/CD
  workflows for Python unit tests and repository compliance checks (formatting,
  linting, secret scanning, and required repository files).
---

# GitHub Actions CI/CD & Repository Compliance

Set up fast, reliable CI pipelines in `.github/workflows/ci.yml` that validate both code behavior and repository hygiene on every Pull Request and release tag.

## 1. Standard Workflow Triggers

Trigger CI on:
- `push` to `main` and version/test tags (`tags: ["v*"]`)
- `pull_request` targeting `main`

## 2. Recommended Two-Job Structure

1. **`repo-tests` job**:
   - Checks out repository (`actions/checkout@v4`).
   - Verifies required documentation/metadata files exist (`LICENSE`, `README.md`, `pyproject.toml`, `.pre-commit-config.yaml`).
   - Runs `astral-sh/setup-uv@v5` and `uv sync --locked` (or `uv sync`).
   - Runs formatting & lint checks (`uv run black --check .`, `uv run ruff check .`).
   - Runs secret scanning (`betterleaks git . -v` via the official `betterleaks` release binary).
2. **`unit-tests` job**:
   - Sets up `uv` and Python.
   - Runs `uv run pytest -v` (with mocked external APIs so CI requires zero API keys).

## 3. Local Repository Verification

Run [verify_repo_dod.sh](./scripts/verify_repo_dod.sh) to check that essential repository files are present and non-empty:

```bash
bash .agents/skills/github-actions-ci/scripts/verify_repo_dod.sh
```
