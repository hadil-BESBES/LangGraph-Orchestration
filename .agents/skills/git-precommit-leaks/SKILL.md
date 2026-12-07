---
name: git-precommit-leaks
description: >-
  Use this skill when configuring or running pre-commit hooks and betterleaks secret
  scanning to block API keys, credentials, and .env secrets from being committed
  to a Git repository.
---

# Git Pre-Commit & Secret Leak Protection

Use this workflow in every repository to catch leaked secrets and formatting issues locally before commits reach Git history.

## 1. Protect `.gitignore`

Ensure `.gitignore` ignores local secret and environment files:
- `.env`
- `.env.*` (keep `.env.example` unignored as a safe template)
- `*.pem`
- `*.key`

## 2. Configure & Install `pre-commit` + `betterleaks`

Run [setup_precommit_leaks.sh](./scripts/setup_precommit_leaks.sh):

```bash
bash .agents/skills/git-precommit-leaks/scripts/setup_precommit_leaks.sh
```

The helper script will:
1. Check that `pre-commit` and `betterleaks` are installed (printing macOS/uv install instructions if missing).
2. Generate a starter `.pre-commit-config.yaml` with `betterleaks` and standard hygiene hooks if one does not already exist.
3. Run `pre-commit install` and `pre-commit run --all-files` when inside an initialized Git repository.

## 3. Manual Verification Before Push

- Run `pre-commit run --all-files` to scan the entire repository.
- Run `betterleaks git . -v` (commit history) and `betterleaks dir . -v` (working directory) for standalone secret scans.
