---
name: python-uv-packaging
description: >-
  Use this skill when initializing or managing Python projects, virtual
  environments, dependencies, and pyproject.toml package definitions with uv.
---

# Python Packaging & Environment Management with `uv`

Use `uv` for fast, reproducible Python virtual environments and package management across all Python projects.

## 1. Standard `src/` Package Layout

Organize installable Python packages cleanly:

```text
<project-root>/
├── pyproject.toml
├── uv.lock
├── src/
│   └── <package_name>/
│       └── __init__.py
└── tests/
    └── test_smoke.py
```

## 2. `pyproject.toml` Essentials

1. Define `[build-system]` using `hatchling` (or `uv_build`).
2. Define `[project]` with `name`, `version`, `description`, `readme = "README.md"`, `requires-python`, and `dependencies`.
3. Expose CLI commands under `[project.scripts]` (for example, `my-cli = "my_package.cli:main"`).
4. Place dev/test/lint dependencies (`pytest`, `black`, `ruff`) inside `[dependency-groups]` `dev`.

## 3. Daily Commands

- Sync environment and create `.venv`: `uv sync`
- Add runtime dependency: `uv add <package>`
- Add dev dependency: `uv add --dev <package>`
- Run any Python tool inside `.venv`: `uv run <command>`

## 4. Verification

Run [check_uv_project.sh](./scripts/check_uv_project.sh) to verify `uv`, `pyproject.toml`, `.venv` sync, and directory layout:

```bash
bash .agents/skills/python-uv-packaging/scripts/check_uv_project.sh
```
