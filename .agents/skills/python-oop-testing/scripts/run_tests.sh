#!/usr/bin/env bash
set -euo pipefail

if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: 'uv' is required to run pytest." >&2
  exit 1
fi

uv run pytest -v "$@"
