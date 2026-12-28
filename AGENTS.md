# AGENTS.md — job-match-agent

## Project Overview

`job-match-agent` is a Python CLI AI assistant that analyzes a candidate's profile and matches, scores, and ranks tailored job offers (`Agent IA assistant recherche d'emploi sur mesure selon profil candidat`).

- **AI Compatibility (Local & BYOK)**: All LLM calls MUST use the OpenAI-compatible protocol (`LangChainOpenAIClient` via `langchain-openai` `ChatOpenAI`) so the tool works seamlessly with both local servers (e.g., Ollama at `http://localhost:11434/v1`) and Bring-Your-Own-Key (BYOK) cloud providers (OpenAI, Groq, OpenRouter, Mistral, etc.).
- **Configuration via Environment Variables**: Read AI connection settings from environment variables (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`), never from hardcoded values.

## Python & Architecture Standards

- **Package & Environment Management (`uv`)**: Always manage dependencies, virtual environments, and command execution with `uv` (`uv sync`, `uv add`, `uv run ...`). Never invoke global `pip`.
- **Package Layout (`pyproject.toml`)**: Use a `src/job_match_agent/` installable package layout organized into `config/` (agent registry & LLM settings), `agents/` (router, ReAct builders & deterministic workflows), `services/` (pure domain engines), and `graph/` (`MainOrchestrator`, state schemas, critique loop & `@tool` definitions), with CLI entrypoints defined under `[project.scripts]` in `pyproject.toml`.
- **Object-Oriented Design (OOP)**: Organize domain logic into clean, cohesive classes with single responsibilities, type annotations, and constructor dependency injection so external services (LLM clients, job fetchers) can be swapped or mocked.
- **Data Validation (`pydantic`)**: Use `pydantic` v2 (`BaseModel`, `Field`, `ConfigDict`) for all structured data boundaries (candidate profiles, job offers, match results, and runtime configuration). Never pass raw untyped dicts across module boundaries.
- **Code Formatting & Linting**: Format all Python code with `black` (line length `88`) and lint with `ruff` (`uv run black .` and `uv run ruff check .`). All `src/` modules must use PEP 484 type annotations and Google-style docstrings (`Args:`, `Returns:`, `Attributes:`, `Raises:`, omitting `self`/`cls` in `Args:`) enforced by `ruff` (`D` + `DOC`, Google convention) as documented in the `python-quality` skill.
- **Testing (`pytest`)**: Write unit tests in `tests/` covering OOP logic, Pydantic validation (happy paths and `ValidationError` edge cases), and mocked LLM/HTTP responses, plus repository compliance tests (`tests/test_repo.py`) verifying `LICENSE`, `README.md`, and project metadata.

## GitOps & Security Standards

- **Clean Working Tree & Branching**: Keep the working tree clean before switching tasks. After initial repository bootstrap on `main`, implement every change on a short-lived branch (`feat/...`, `fix/...`, `ci/...`, `docs/...`, `chore/...`) and merge via Pull Request.
- **Conventional Commits**: Every commit message MUST follow `<type>(<optional-scope>): <description>` (allowed types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`).
- **Secret Protection (`pre-commit` + `betterleaks`)**: Never commit `.env` files, API keys, tokens, or private keys. Keep `.pre-commit-config.yaml` with `betterleaks` installed and passing before every commit.

## Reusable Skills Index

Activate the corresponding skill in `.agents/skills/` whenever performing these workflows:

- **GitOps & PR workflow**: `git-ops`
- **Secret scanning & pre-commit setup**: `git-precommit-leaks`
- **Python `uv` & `pyproject.toml` packaging**: `python-uv-packaging`
- **Python `black` formatting & `ruff` linting**: `python-quality`
- **Python OOP, Pydantic v2 & `pytest` testing**: `python-oop-testing`
- **LangGraph state, routing & HITL orchestration**: `langgraph-orchestration`
- **GitHub Actions CI/CD & repo compliance checks**: `github-actions-ci`
