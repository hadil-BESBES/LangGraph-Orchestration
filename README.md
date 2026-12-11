<!-- Hidden until Phase 5 GitHub Actions workflow is live:
[![CI](https://github.com/hadil-BESBES/LangGraph-Orchestration/actions/workflows/ci.yml/badge.svg)](https://github.com/hadil-BESBES/LangGraph-Orchestration/actions/workflows/ci.yml)
-->

<div align="center">
  <h1>job-match-agent</h1>
  <p><b>Tailored AI Job Search & Candidate Profile Matching System</b></p>

  [![Python](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
  [![LangGraph](https://img.shields.io/badge/LangGraph-Orchestrated-1C3C3C?style=flat&logo=langchain)](https://langchain-ai.github.io/langgraph/)
  [![OpenAI Compatible](https://img.shields.io/badge/OpenAI-Compatible-412991?style=flat&logo=openai)](https://platform.openai.com/)
  [![Ollama](https://img.shields.io/badge/Ollama-Local%20AI-black?style=flat&logo=ollama)](https://ollama.com/)
  [![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?style=flat&logo=pydantic)](https://docs.pydantic.dev/)
  [![uv](https://img.shields.io/badge/uv-Package%20Manager-DE5FE9?style=flat&logo=uv)](https://docs.astral.sh/uv/)
  [![License](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
</div>

<br/>

`job-match-agent` is an end-to-end **LangGraph-orchestrated** AI job-hunting assistant built to parse candidate profiles and match, self-critique, score, and rank job offers with precision. It combines **parallel `Send` fan-out**, a **self-critique/retry subgraph**, and optional **human-in-the-loop (HITL) checkpointing** (`InMemorySaver` + `interrupt()`) to surface the strongest opportunities and draft tailored application pitches.

Whether you pass a structured JSON profile or drop in a raw `cv.pdf`, it runs seamlessly against **100% local models** (via Ollama) and **Bring-Your-Own-Key (BYOK) cloud providers** (OpenAI, Groq, OpenRouter, Mistral) through `LangChainOpenAIClient` (`ChatOpenAI` with Ollama-safe JSON fallback).

## Key Features

- **Stateful LangGraph Orchestration:** Coordinates `ingest_profile`, mode-based routing (`acquire_jobs` vs `load_single_offer`), `human_review_gate`, parallel `Send` worker fan-out, and `rank_and_filter` inside a compiled `StateGraph`.
- **Self-Critique & Retry Subgraph:** Each worker executes `evaluate_offer -> critique_evaluation` and loops back with actionable revision feedback (up to `--max-retries`) on JSON/schema errors or skill/score inconsistencies.
- **Human-in-the-Loop Checkpointing:** Compile with `InMemorySaver` and run with `--interactive` to pause at `human_review_gate`, inspect candidate offers, choose which jobs to evaluate, and resume via `Command(resume=...)`.
- **Two-Stage Matching Funnel:** Stage 1 aggregates and pre-ranks live job feeds from **5 free zero-API-key boards** (`Arbeitnow`, `Remotive`, `Jobicy`, `Himalayas`, `RemoteOK`) across skills, domains, locations, and `3x`-weighted contract types (`CDI`, `CDD`); Stage 2 runs constrained LLM scoring (`0–100`) with skill-gap analysis and tailored pitches.
- **Dual AI Protocol (Local & BYOK via `ChatOpenAI`):** Driven strictly by environment variables (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`) with automatic fallback from `with_structured_output(..., method="json_mode")` to raw `invoke()` + `extract_json_object()`.
- **PDF CV Ingestion (`pypdf` + Deterministic Enrichment):** Extracts raw text from any `cv.pdf`, structures candidate metadata via LLM, and deterministically captures sought contract types (`CDI`, `CDD`, `Stage`, `Alternance`, `Freelance`, `Full-time`) as high-priority search keywords.
- **Multi-Criteria Precision Matching:** Evaluates alignment across technical skills, target domains (`AI`, `SaaS`, `FinTech`), contract types, seniority level (*niveau*), work modes (`Remote`, `Hybrid`, `On-site`), preferred locations, and career interests.
- **Constrained JSON Generation & Fallback:** Uses low-variance sampling (`temperature=0.2`) and `response_format={"type": "json_object"}` with automatic retry fallback for strict minimal OpenAI-compatible proxies.
- **Strict Data Contracts (`Pydantic` v2):** Validates candidate profiles, job postings, runtime settings, and LLM outputs end-to-end with zero untyped dictionaries across module boundaries.
- **Object-Oriented Architecture & Dependency Injection:** Decoupled classes (`OpenAICompatibleClient`, `CVProfileParser`, `ArbeitnowJobSource`, `JobMatchAgent`, `JobAgentCLI`) enable fast offline unit testing without live API keys.
- **Wave Terminal Live Streaming:** Rich CLI tables and pitch panels mirror ANSI output to `.cache/live_terminal.log` for real-time terminal monitoring while keeping `*.pdf`, `*.local.json`, and `.env` gitignored.
- **DevSecOps & Agentic Guardrails:** Managed with `uv`, formatted with `black`, linted with `ruff`, tested with `pytest`, scanned by `pre-commit` + `betterleaks`, and guided by `AGENTS.md` + modular skills in `.agents/skills/`.

## Architecture Pipeline

```mermaid
flowchart TD
    START([START]) --> INGEST["ingest_profile<br/>(CV PDF or JSON + Overrides)"]
    INGEST -->|match| ACQUIRE["acquire_jobs<br/>(5 Free APIs or Local JSON)"]
    INGEST -->|compare| SINGLE["load_single_offer<br/>(URL / File / Text)"]
    ACQUIRE --> GATE["human_review_gate<br/>(Optional HITL interrupt)"]
    SINGLE --> GATE
    GATE -->|Send fan-out| WORKER["evaluate_worker<br/>(evaluate_offer <-> critique_evaluation)"]
    GATE -->|no jobs| RANK["rank_and_filter<br/>(min_score + Sort)"]
    WORKER -->|operator.add reducer| RANK
    RANK --> END([END])
```

1. **Ingest and Enrich Profile (`ingest_profile`):** Parses `CandidateProfile` from JSON or extracts raw PDF pages via `pypdf`, normalizing sought contracts (`CDI`, `CDD`) and promoting them into active search keywords.
2. **Acquire Job Corpus (`acquire_jobs` / `load_single_offer`):** Loads offline benchmark listings (`JsonJobSource`), aggregates live postings across **5 free APIs** via `MultiSourceJobAggregator`, or parses a single external posting (`SingleOfferLoader`).
3. **Human Review Gate (`human_review_gate`):** Passes through all candidate offers by default, or pauses via LangGraph `interrupt()` when `--interactive` is enabled so you select specific jobs to evaluate.
4. **Parallel Fan-Out & Self-Critique (`evaluate_worker`):** Dispatches selected jobs via LangGraph `Send` into a retry-capable worker subgraph (`evaluate_offer` -> `critique_evaluation`) backed by `LangChainOpenAIClient` (`ChatOpenAI`) and `EvaluationCritic`.
5. **Reduce, Filter, and Render (`rank_and_filter`):** Aggregates results via `operator.add`, filters by `--min-score`, sorts descending, renders Rich tables/panels (mirrored to `.cache/live_terminal.log`), and optionally exports JSON.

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
| `uv run job-agent draft` | Drafts a tailored cover letter, recruiter email, and LinkedIn outreach message with self-critique retries. |
| `uv run job-agent improve-cv` | Analyzes skill gaps across target offers and generates CV bullet rewrites plus an upskilling roadmap. |
| `uv run job-agent research` | Searches public company info via free DuckDuckGo search (with optional `--summarize` LLM brief). |
| `uv run job-agent ats-check` | Audits a CV PDF for ATS compatibility (`%` score) and lists concrete fixes (`--no-llm` supported). |
| `uv run job-agent match` | Runs the LangGraph orchestration pipeline to score, critique, and rank local (`--jobs`) or live (`--live`) offers. |
| `uv run job-agent graph` | Prints or exports (`--output`) the compiled LangGraph Mermaid diagram (`--subgraph` or `--chat`). |
| `uv run job-agent tools` | Lists all registered LangGraph `@tool` capabilities and whether each invokes an LLM. |
| `uv run job-agent chat` | Starts an interactive multi-turn conversational session powered by `JobMatchChatAgent` (`ToolNode`). |

### Available `@tool` Capabilities

| Tool | LLM Call | Description |
|---|---|---|
| `list_job_sources` | No | Metadata only. Returns available job boards, masked LLM config, and registered tools. |
| `search_job_offers` | No | Retrieval & Stage-1 pre-ranking only across local JSON or the 5 free live APIs. |
| `import_cv_profile` | Yes | Extracts text from a PDF CV into a validated `CandidateProfile` JSON (`CDI`/`CDD` aware). |
| `match_and_rank_jobs` | Yes | Full LangGraph orchestration (`Send` fan-out + self-critique retry loop) returning ranked matches. |
| `compare_cv_to_offer` | Yes | Scores a CV/profile against one external offer (URL, file, or text) via the critique subgraph. |
| `draft_application` | Yes | Drafts a tailored cover letter, recruiter email, and LinkedIn message with self-critique. |
| `analyze_skill_gaps` | Yes | Analyzes skill gaps across target offers and generates CV bullet rewrites plus an upskilling roadmap. |
| `research_company` | Optional | Searches public company info via free DuckDuckGo search (no API key), with optional LLM synthesis. |
| `check_cv_ats` | Optional | Audits a CV PDF for ATS compatibility (0–100% score, section/keyword checks, and fixes). |
| `get_workflow_diagram` | No | Returns the live compiled Mermaid diagram for the main orchestrator or worker subgraph. |

**Precision & Orchestration Flags**

| Flag | Description |
|---|---|
| `--interactive` | Pause at the HITL review gate to pick which candidate jobs to evaluate before fan-out. |
| `--max-retries <n>` | Maximum self-critique / JSON repair retry attempts per job offer (default: `2`). |
| `--thread-id <id>` | Checkpoint thread identifier for stateful `InMemorySaver` runs (default: `default`). |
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
