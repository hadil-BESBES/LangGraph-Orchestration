#!/usr/bin/env bash
set -euo pipefail

if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: 'uv' is not installed. Install with: brew install uv" >&2
  exit 1
fi

echo "uv version: $(uv --version)"

if [[ ! -f "pyproject.toml" ]]; then
  echo "ERROR: pyproject.toml not found in $(pwd)" >&2
  exit 1
fi

if [[ ! -d "src" ]]; then
  echo "WARNING: src/ directory not found." >&2
fi

if [[ ! -d "tests" ]]; then
  echo "WARNING: tests/ directory not found." >&2
fi

uv sync
echo "uv environment synced successfully."
