---
name: python-quality
description: >-
  Use this skill when formatting Python code with black and linting with ruff
  via uv, both during development and before committing or running CI checks.
---

# Python Code Quality (`black` + `ruff`)

Keep Python code consistently formatted and free of unused imports or common bugs.

- **Formatter (`black`)**: Enforces uniform code formatting (default line length `88`).
- **Linter (`ruff`)**: Catches unused imports, undefined names, style issues, and common mistakes.

## 1. Recommended `pyproject.toml` Settings

```toml
[tool.black]
line-length = 88

[tool.ruff]
line-length = 88
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B"]
```

## 2. Check & Auto-Fix Workflow

Run [run_quality.sh](./scripts/run_quality.sh):

- Check only (used before PRs and in CI):
  ```bash
  bash .agents/skills/python-quality/scripts/run_quality.sh
  ```
- Auto-format and auto-fix lint issues:
  ```bash
  bash .agents/skills/python-quality/scripts/run_quality.sh --fix
  ```
