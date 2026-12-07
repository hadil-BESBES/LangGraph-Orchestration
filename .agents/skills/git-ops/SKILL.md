---
name: git-ops
description: >-
  Use this skill when performing GitOps workflows: verifying a clean working tree,
  creating feature branches, validating Conventional Commit messages, and opening
  Pull Requests or Merge Requests.
---

# GitOps Workflow

Follow this procedure to keep Git history clean, traceable, and safe across any repository.

## 1. Before Starting Work

1. Verify you are on an up-to-date base branch and have a clean working tree:
   Run [check_git_clean.sh](./scripts/check_git_clean.sh) with `--allow-main` before creating a branch:
   ```bash
   bash .agents/skills/git-ops/scripts/check_git_clean.sh --allow-main
   ```
2. Create a short-lived descriptive branch off `main`:
   - `feat/<short-name>` for new features
   - `fix/<short-name>` for bug fixes
   - `docs/<short-name>` for documentation updates
   - `ci/<short-name>` for CI/CD changes
   - `chore/<short-name>` for tooling or maintenance

## 2. Making & Validating Commits

1. Inspect `git status` and `git diff --staged` so no unintended files or secrets are staged.
2. Write a Conventional Commit message matching `<type>(<optional-scope>): <description>`:
   - Allowed types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`.
3. Validate the commit message with [validate_commit_msg.sh](./scripts/validate_commit_msg.sh):
   ```bash
   bash .agents/skills/git-ops/scripts/validate_commit_msg.sh "feat(cli): add profile match command"
   ```
4. Commit only after pre-commit hooks and tests pass.

## 3. Opening a Pull Request / Merge Request

1. Verify the working tree is clean using [check_git_clean.sh](./scripts/check_git_clean.sh) (without `--allow-main`, confirming you are on a feature branch).
2. Push your branch (`git push -u origin <branch-name>`) and open a PR with `gh pr create --fill` (adding relevant labels such as `CI` when applicable).
3. Merge via PR only after CI checks pass.
