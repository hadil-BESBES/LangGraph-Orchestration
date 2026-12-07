<!-- Hidden until Phase 5 GitHub Actions workflow is live:
[![CI](https://github.com/hadil-BESBES/LangGraph-Orchestration/actions/workflows/ci.yml/badge.svg)](https://github.com/hadil-BESBES/LangGraph-Orchestration/actions/workflows/ci.yml)
-->

<div align="center">
  <h1>job-match-agent</h1>
  <p><b>Tailored AI Job Search & Candidate Profile Matching System</b></p>

  [![Python](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
  [![OpenAI Compatible](https://img.shields.io/badge/OpenAI-Compatible-412991?style=flat&logo=openai)](https://platform.openai.com/)
  [![Ollama](https://img.shields.io/badge/Ollama-Local%20AI-black?style=flat&logo=ollama)](https://ollama.com/)
  [![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?style=flat&logo=pydantic)](https://docs.pydantic.dev/)
  [![uv](https://img.shields.io/badge/uv-Package%20Manager-DE5FE9?style=flat&logo=uv)](https://docs.astral.sh/uv/)
  [![License](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
</div>

<br/>

`job-match-agent` is an end-to-end AI job-hunting assistant built to parse candidate profiles and match, score, and rank job offers with precision. It uses a **two-stage matching funnel** (fast multi-criteria & contract-weighted recall followed by constrained LLM evaluation) to surface the strongest opportunities and draft tailored application pitches.

Whether you pass a structured JSON profile or drop in a raw `cv.pdf`, it runs seamlessly against **100% local models** (via Ollama) and **Bring-Your-Own-Key (BYOK) cloud providers** (OpenAI, Groq, OpenRouter, Mistral) through a single OpenAI-compatible client.

## Key Features

- **Two-Stage Matching Funnel:** Stage 1 aggregates and pre-ranks live job feeds from **5 free zero-API-key boards** (`Arbeitnow`, `Remotive`, `Jobicy`, `Himalayas`, `RemoteOK`) across skills, domains, locations, and `3x`-weighted contract types (`CDI`, `CDD`); Stage 2 runs constrained LLM scoring (`0–100`) with skill-gap analysis and tailored pitches.
- **Dual AI Protocol (Local & BYOK):** Standard `openai` SDK driven strictly by environment variables (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`), supporting local Ollama (`http://localhost:11434/v1`) and cloud BYOK endpoints simultaneously.
- **PDF CV Ingestion (`pypdf` + Deterministic Enrichment):** Extracts raw text from any `cv.pdf`, structures candidate metadata via LLM, and deterministically captures sought contract types (`CDI`, `CDD`, `Stage`, `Alternance`, `Freelance`, `Full-time`) as high-priority search keywords.
- **Multi-Criteria Precision Matching:** Evaluates alignment across technical skills, target domains (`AI`, `SaaS`, `FinTech`), contract types, seniority level (*niveau*), work modes (`Remote`, `Hybrid`, `On-site`), preferred locations, and career interests.
- **Constrained JSON Generation & Fallback:** Uses low-variance sampling (`temperature=0.2`) and `response_format={"type": "json_object"}` with automatic retry fallback for strict minimal OpenAI-compatible proxies.
- **Strict Data Contracts (`Pydantic` v2):** Validates candidate profiles, job postings, runtime settings, and LLM outputs end-to-end with zero untyped dictionaries across module boundaries.
- **Object-Oriented Architecture & Dependency Injection:** Decoupled classes (`OpenAICompatibleClient`, `CVProfileParser`, `ArbeitnowJobSource`, `JobMatchAgent`, `JobAgentCLI`) enable fast offline unit testing without live API keys.
- **Wave Terminal Live Streaming:** Rich CLI tables and pitch panels mirror ANSI output to `.cache/live_terminal.log` for real-time terminal monitoring while keeping `*.pdf`, `*.local.json`, and `.env` gitignored.
- **DevSecOps & Agentic Guardrails:** Managed with `uv`, formatted with `black`, linted with `ruff`, tested with `pytest`, scanned by `pre-commit` + `betterleaks`, and guided by `AGENTS.md` + modular skills in `.agents/skills/`.

## Architecture Pipeline

```mermaid
flowchart LR
    A["Ingest CV / Profile (JSON or cv.pdf)"] --> C["Stage 1: Criteria & Contract Recall"]
    B["5 Free Job APIs / Local JSON"] --> C
    C --> D["Stage 2: Constrained LLM Scoring (Ollama / BYOK)"]
    D --> E["Pydantic v2 Schema Verification"]
    E --> F["Ranked Rich CLI & JSON Output"]
```

1. **Ingest and Enrich Profile:** Parses `CandidateProfile` from JSON or extracts raw PDF pages via `pypdf`, normalizing sought contracts (`CDI`, `CDD`) and promoting them into active search keywords.
2. **Acquire Job Corpus:** Loads offline benchmark listings (`JsonJobSource`) or aggregates live public postings across **5 free APIs** (`Arbeitnow`, `Remotive`, `Jobicy`, `Himalayas`, `RemoteOK`) via `MultiSourceJobAggregator`, stripping HTML noise and deduplicating `(title, company)`.
3. **Stage 1 - Criteria Recall:** Scores and sorts raw feed candidates locally across skills, domains, locations, interests, and `3x`-weighted contract matches to isolate top candidates.
4. **Stage 2 - Precision LLM Evaluation:** Sends structured prompts to the OpenAI-compatible endpoint (`Ollama` or `BYOK`) using JSON mode (`temperature=0.2`) to compute a `0–100` score, skill gaps, criteria alignment, and a tailored pitch.
5. **Schema Verification:** Validates every model response against `LLMJobEvaluation` (`Pydantic` v2), rejecting malformed payloads or out-of-range scores before presentation.
6. **Rank and Stream Output:** Sorts matches from highest to lowest fit, renders Rich terminal tables/panels (mirrored to `.cache/live_terminal.log`), and optionally exports structured JSON.

## Quick Start

1. **Install dependencies:**
   ```bash
   uv sync
   ```
2. **Environment Variables:** Create a `.env` file from `.env.example` for Local Ollama or BYOK Cloud.
   ```env
   # Local Ollama (default, free)
   LLM_BASE_URL=http://localhost:11434/v1
   LLM_API_KEY=ollama
   LLM_MODEL=gemma4:e4b
   ```
3. **Import your PDF CV (optional):**
   ```bash
   uv run job-agent import-cv --pdf my_cv.pdf --output my_profile.local.json
   ```
4. **Run Job Matching:**
   ```bash
   # Match against sample local jobs
   uv run job-agent match --profile examples/candidate_profile.json --jobs examples/sample_jobs.json

   # Or match live public jobs across all 5 free APIs using precision filters
   uv run job-agent match --profile my_profile.local.json --live --sources all --contract "CDI,Full-time" --domain "AI,SaaS" --limit 5
   ```
5. **Compare Your CV Against Any Single Offer (URL, File, or Text):**
   ```bash
   uv run job-agent compare --cv my_cv.pdf --offer-url "https://company.com/careers/ai-engineer"
   uv run job-agent compare --profile my_profile.local.json --offer-file examples/sample_offer.txt
   ```

## CLI Commands & Precision Flags

Inspect active settings, extract structured profiles from PDF CVs, or run multi-criteria job matching directly from your terminal (or watch live in Wave Terminal via `tail -f .cache/live_terminal.log`).

**Available Commands**

| Command | Description |
|---|---|
| `uv run job-agent config` | Displays resolved `LLM_BASE_URL`, masked `LLM_API_KEY`, `LLM_MODEL`, and `temperature`. |
| `uv run job-agent import-cv` | Extracts text from a `--pdf` CV, parses `CDI`/`CDD` & skills via LLM, and writes a gitignored JSON profile. |
| `uv run job-agent compare` | Scores compatibility between a CV (`--cv` or `--profile`) and one offer (`--offer-url`, `--offer-file`, or `--offer-text`). |
| `uv run job-agent match` | Scores, explains, and ranks local (`--jobs`) or live (`--live`) offers against a JSON profile or `--cv` PDF. |

**Precision Override Flags**

| Flag | Description |
|---|---|
| `--cv <path>` | Match directly from a PDF CV instead of a JSON `--profile`. |
| `--live` | Fetch live job postings across free public APIs and pre-rank by profile relevance. |
| `--sources <csv>` | Select APIs for `--live`: `all`, `arbeitnow`, `remotive`, `jobicy`, `himalayas`, `remoteok`. |
| `--contract <csv>` | Override sought contract types (e.g., `"CDI,Full-time"`) and promote them into active keywords. |
| `--domain <csv>` | Override target industry domains (e.g., `"AI,SaaS,FinTech"`). |
| `--location <csv>` | Override preferred work locations (e.g., `"Paris,Remote"`). |
| `--level <str>` | Override seniority level / *niveau* (e.g., `"Junior"`, `"Mid-Level"`, `"Senior"`). |
| `--keywords <csv>` | Override search keywords (`--interests <csv>` overrides career interests). |
| `--offer-url <url>` | Fetch an external job posting URL (JSON-LD `JobPosting` + HTML fallback) for `compare`. |
| `--output-json <path>` | Export ranked `JobMatchResult` objects to a formatted JSON file. |

## Quality & Verification Suite

Validated offline with mocked LLM/HTTP boundaries, strict schema checks, and pre-commit secret scanning.

| Check | Tool | Coverage / Note |
|---|---|---|
| **Unit & Repo Tests** | `pytest` | 27 tests covering Pydantic validation, PDF parsing (`CDI`/`CDD`), API pre-ranking, CLI, and repo compliance. |
| **Code Formatting** | `black` | Enforces consistent 88-character formatting across `src/` and `tests/`. |
| **Static Linting** | `ruff` | Checks `E`, `F`, `I`, `UP`, and `B` rule sets with zero warnings. |
| **Secret Protection** | `pre-commit` + `betterleaks` | Blocks API keys, private keys, and `.env` / `*.pdf` / `*.local.json` commits locally. |

Run the verification suite:
```bash
uv run pytest -v
uv run black --check . && uv run ruff check .
pre-commit run --all-files
```

## License

This project is licensed under the [MIT License](./LICENSE).
