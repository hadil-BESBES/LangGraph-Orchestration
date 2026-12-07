#!/usr/bin/env bash
set -euo pipefail

MISSING=0

if ! command -v betterleaks >/dev/null 2>&1; then
  echo "MISSING: 'betterleaks' is not installed. Install with: brew install betterleaks" >&2
  MISSING=1
fi

if ! command -v pre-commit >/dev/null 2>&1; then
  echo "MISSING: 'pre-commit' is not installed. Install with: brew install pre-commit (or uv tool install pre-commit)" >&2
  MISSING=1
fi

if [[ ! -f ".pre-commit-config.yaml" ]]; then
  cat <<'EOF' > .pre-commit-config.yaml
repos:
  - repo: https://github.com/pre-commit/pre-commit-hooks
    rev: v5.0.0
    hooks:
      - id: trailing-whitespace
      - id: end-of-file-fixer
      - id: check-yaml
      - id: check-added-large-files
      - id: detect-private-key

  - repo: https://github.com/betterleaks/betterleaks
    rev: v1.10.1
    hooks:
      - id: betterleaks
EOF
  echo "Created .pre-commit-config.yaml"
else
  echo ".pre-commit-config.yaml already exists; keeping existing config."
fi

if [[ "$MISSING" -ne 0 ]]; then
  exit 1
fi

if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  pre-commit install
  pre-commit run --all-files
else
  echo "Not inside a Git repository yet. Run 'git init' first, then 'pre-commit install'."
fi
