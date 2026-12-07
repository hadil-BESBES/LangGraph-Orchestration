#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <commit-message-or-file>" >&2
  exit 2
fi

INPUT="$1"
if [[ -f "$INPUT" ]]; then
  MSG="$(head -n 1 "$INPUT")"
else
  MSG="$INPUT"
fi

PATTERN='^(feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert)(\([a-zA-Z0-9_.-]+\))?!?: .+$'

if [[ "$MSG" =~ $PATTERN ]]; then
  echo "Valid Conventional Commit: $MSG"
  exit 0
else
  echo "ERROR: Invalid Conventional Commit message: '$MSG'" >&2
  echo "Expected format: <type>(<optional-scope>): <description>" >&2
  echo "Examples:" >&2
  echo "  feat(models): add candidate profile schema" >&2
  echo "  fix: handle empty job description" >&2
  echo "  ci: run pytest and black on pull requests" >&2
  exit 1
fi
