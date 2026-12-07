#!/usr/bin/env bash
set -euo pipefail

REQUIRED_FILES=(
  "LICENSE"
  "README.md"
  "pyproject.toml"
  ".pre-commit-config.yaml"
  ".github/workflows/ci.yml"
  "AGENTS.md"
)

FAILED=0

for file in "${REQUIRED_FILES[@]}"; do
  if [[ -s "$file" ]]; then
    echo "[OK]      $file"
  else
    echo "[MISSING] $file (missing or empty)"
    FAILED=1
  fi
done

if [[ "$FAILED" -ne 0 ]]; then
  echo "Repository Definition-of-Done check failed." >&2
  exit 1
fi

echo "All required repository files are present and non-empty."
