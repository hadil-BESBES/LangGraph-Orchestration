#!/usr/bin/env bash
set -euo pipefail

FIX_MODE=false
if [[ "${1:-}" == "--fix" ]]; then
  FIX_MODE=true
elif [[ $# -gt 0 ]]; then
  echo "Usage: $0 [--fix]" >&2
  exit 2
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: 'uv' is required to run quality checks." >&2
  exit 1
fi

if [[ "$FIX_MODE" == true ]]; then
  echo "Running black formatter..."
  uv run black .
  if uv run ruff --version >/dev/null 2>&1; then
    echo "Running ruff linter (--fix)..."
    uv run ruff check --fix .
  else
    echo "Note: ruff is not installed in this environment; skipped ruff check."
  fi
else
  echo "Checking formatting with black..."
  uv run black --check .
  if uv run ruff --version >/dev/null 2>&1; then
    echo "Checking lint rules with ruff..."
    uv run ruff check .
  else
    echo "Note: ruff is not installed in this environment; skipped ruff check."
  fi
fi

echo "Python quality check passed."
