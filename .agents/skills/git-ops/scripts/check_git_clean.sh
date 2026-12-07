#!/usr/bin/env bash
set -euo pipefail

ALLOW_MAIN=false
WARN_ONLY=false

for arg in "$@"; do
  case "$arg" in
    --allow-main) ALLOW_MAIN=true ;;
    --warn-only) WARN_ONLY=true ;;
    *)
      echo "Unknown argument: $arg" >&2
      echo "Usage: $0 [--allow-main] [--warn-only]" >&2
      exit 2
      ;;
  esac
done

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "ERROR: Not inside a Git repository." >&2
  exit 1
fi

BRANCH="$(git branch --show-current || true)"
if [[ -z "$BRANCH" ]]; then
  BRANCH="(detached HEAD)"
fi
echo "Current branch: $BRANCH"

if [[ "$ALLOW_MAIN" == false ]] && [[ "$BRANCH" == "main" || "$BRANCH" == "master" ]]; then
  echo "WARNING: You are on '$BRANCH'. Create a feature branch (e.g., feat/..., fix/...) before making changes." >&2
  if [[ "$WARN_ONLY" == false ]]; then
    exit 1
  fi
fi

STATUS_OUTPUT="$(git status --porcelain)"
if [[ -n "$STATUS_OUTPUT" ]]; then
  echo "Working tree is NOT clean:" >&2
  echo "$STATUS_OUTPUT" >&2
  if [[ "$WARN_ONLY" == false ]]; then
    exit 1
  fi
else
  echo "Working tree is clean."
fi
