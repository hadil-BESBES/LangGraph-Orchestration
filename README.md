<div align="center">
  <h1>Job-Search-Agent</h1>
  <p><b>Multi-Agent LangGraph AI Assistant for Bilingual (EN/FR) Job Search</b></p>

  [![CI](https://github.com/hadil-BESBES/LangGraph-Orchestration/actions/workflows/ci.yml/badge.svg)](https://github.com/hadil-BESBES/LangGraph-Orchestration/actions/workflows/ci.yml)
  [![Python](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
  [![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-1C3C3C?style=flat&logo=langchain)](https://langchain-ai.github.io/langgraph/)
  [![Ollama / BYOK](https://img.shields.io/badge/LLM-Ollama%20%7C%20BYOK-black?style=flat)](https://ollama.com/)
  [![License](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

  <p>
    <a href="#key-features">Features</a> •
    <a href="#quick-start">Quick Start</a> •
    <a href="#architecture-pipeline">Architecture</a> •
    <a href="#demo">Demo</a> •
    <a href="#reference">Reference</a> •
    <a href="#quality--privacy">Quality &amp; Privacy</a>
  </p>
</div>

**Job-Search-Agent** is a bilingual (**English / French**) multi-agent CLI assistant built with **LangGraph** that handles the repetitive parts of a real job search—without fabricating credentials or auto-applying on your behalf. It parses your PDF CV locally, audits ATS compatibility (`0–100%`), searches **7 live job boards** concurrently, scores fit with a grounded **100-point rubric**, builds weekly upskilling roadmaps, and drafts tailored cover letters and outreach.

Runs **100% locally on Ollama** (`gemma4:e4b` by default, GDPR/RGPD-friendly) or with any **OpenAI-compatible BYOK provider** (OpenAI, Groq, Mistral, OpenRouter)—including **hybrid per-agent routing** so you can keep raw PDF parsing local while assigning specialized models to scoring or drafting.

---

## Key Features

- **Hybrid LangGraph Orchestration (1 Root Graph + 5 Subgraphs):** A toolless `scoping_agent` (`RouterAgent`) shares a typed `ChatBlackboardState` with Python prerequisite guards and routes tasks to 3 allowlisted `ReActAgent` subgraphs (`profile`, `discovery` with RGPD PII-redaction, `cv`) and 2 deterministic workflow subgraphs (`MatchingWorkflow`, `ApplicationWorkflow` — **0 ReAct wrapper LLM calls**).
- **Grounded Scoring & Shared Critique Loop:** Parallel `Send` fan-out, optional human-in-the-loop `interrupt()` review, deterministic `EvaluationCritic` grounding (CV evidence verification, dealbreaker `excluded_terms`, and seniority checks), and a reusable `CritiqueLoopRunner` (`generate → critique → retry`) across matching, ATS coaching, skill gaps, and outreach drafting.
- **Ollama-Safe Structured Outputs:** Automatically disables hidden thinking mode (`reasoning_effort="none"`) on local Ollama endpoints (`:11434`) with structured-output → `json_object` → fenced-JSON fallback and real-LLM Pydantic v2 coercion.
- **Bilingual PDF CV Parsing & Hybrid ATS Audit (`0–100%`):** Extracts structured profiles (`experiences`, `education`, `certifications`, `excluded_terms`) and audits parseability, EN/FR headings, layout risks, and offer keywords (works completely offline with `--no-llm`).
- **7 Live Job Boards + Company Intel:** Concurrent search and deterministic Stage-1 pre-ranking across 5 zero-key global boards (`Arbeitnow`, `Remotive`, `Jobicy`, `Himalayas`, `RemoteOK`) plus optional `Adzuna` (FR/EU) and `France Travail API v2`, with DuckDuckGo company tech-stack research.
- **Tailored Applications & Skill-Gap Roadmaps:** Produces grounded CV bullet rewrites, weekly upskilling plans, cover letters, recruiter emails, and LinkedIn outreach—never submits applications automatically.

---

## Quick Start

```bash
# 1. Clone & install
git clone https://github.com/hadil-BESBES/LangGraph-Orchestration.git
cd LangGraph-Orchestration
uv sync

# 2. Configure your LLM (defaults to free local Ollama: gemma4:e4b)
cp .env.example .env

# 3. Start interactive multi-agent chat
uv run job-agent chat
```

**Common one-liners:**

```bash
uv run job-agent ats-check --cv my_cv.pdf --no-llm                              # Offline ATS audit (0-100%)
uv run job-agent match --profile examples/candidate_profile.json --jobs examples/sample_jobs.json
uv run job-agent match --profile my_profile.local.json --live --sources all --interactive --limit 5
uv run job-agent draft --profile my_profile.local.json --offer-file examples/sample_offer.txt
```

---

## Architecture Pipeline

![Job-Search-Agent — How It Works](./docs/assets/architecture-pipeline.svg)

| Agent | Mode | Responsibility | Tools |
|---|---|---|---|
| `scoping_agent` | `router` | Greets, enforces Python prerequisite guards, plans tasks & synthesizes compact replies | *(none — router only)* |
| `agent_profile` | `react` | Local RGPD PDF CV parsing, profile viewing & field updates | `import_cv_profile`, `get_candidate_profile`, `update_candidate_profile` |
| `agent_discovery` | `react` | PII-redacted job board search, Stage-1 pre-ranking & DuckDuckGo company intel | `list_job_sources`, `search_job_offers`, `research_company` |
| `agent_matching` | `workflow` | Direct `MatchingWorkflow`: 100-pt rubric scoring, parallel `Send` fan-out & offer comparison (0 ReAct wrapper calls) | `match_and_rank_jobs`, `compare_cv_to_offer` |
| `agent_cv` | `react` | Hybrid `0–100%` ATS audit, CV bullet rewrites & upskilling roadmaps | `check_cv_ats`, `analyze_skill_gaps` |
| `agent_application` | `workflow` | Direct `ApplicationWorkflow`: self-critiqued cover letters, recruiter emails & LinkedIn messages (0 ReAct wrapper calls) | `draft_application` |

<details>
<summary>View compiled LangGraph Mermaid diagram (<code>uv run job-agent graph --multi-agent --subgraph</code>)</summary>

```mermaid
flowchart TD
    START([START]) --> SCOPE["scoping_agent<br/>(RouterAgent — 0 tools + Prerequisite Guards)"]
    SCOPE -->|direct_reply or clarify| END([END])
    SCOPE -->|delegate| DISPATCH["dispatch_task<br/>(Plan-Ahead Queue + step_count Guard)"]
    DISPATCH -->|agent_profile| PROF["agent_profile<br/>(ReActAgent — 3 tools)"]
    DISPATCH -->|agent_discovery| DISC["agent_discovery<br/>(ReActAgent — PII-Redacted)"]
    DISPATCH -->|agent_matching| MATCH["agent_matching<br/>(MatchingWorkflow — Send Fan-Out)"]
    DISPATCH -->|agent_cv| CV["agent_cv<br/>(ReActAgent — 2 tools)"]
    DISPATCH -->|agent_application| APP["agent_application<br/>(ApplicationWorkflow — Draft ↔ Critic)"]
    DISPATCH -->|empty discovery before match| RECOVER["mark_recovery"]
    RECOVER --> SCOPE
    PROF --> DISPATCH
    DISC --> DISPATCH
    MATCH --> DISPATCH
    CV --> DISPATCH
    APP --> DISPATCH
    DISPATCH -->|all tasks complete| SYNTH["synthesize_response<br/>(Compact — no raw tool_outputs)"]
    SYNTH --> END
```

</details>

---

## Demo

### Interactive Multi-Agent Chat (`uv run job-agent chat`)

```text
╭─────────────────────── LangGraph Multi-Agent Chat ───────────────────────╮
│ Hello! I'm Job-Search-Agent, your AI job-search assistant.               │
│ Provide the path to your PDF CV file (e.g., my_cv.pdf) to get started.   │
╰──────────────────────────────────────────────────────────────────────────╯
You > my_cv.pdf
Route: delegate | Agents: agent_profile | Tools: import_cv_profile
CandidateProfile Highlights:
- Full Name: John Doe
- Target Roles: AI Engineer, Backend Developer
- Looking For (Contracts / Track): CDI, PhD
- Seniority Level: Junior | Years of Experience: 2
- Target Locations: Paris | Mobility: Île-de-France
Does everything look accurate? Edit any field or reply "confirm" to see actions.
```

### Offline ATS Audit (`uv run job-agent ats-check --cv my_cv.pdf --no-llm`)

```text
╭──────────────────── ATS CV Compatibility Report ─────────────────────╮
│ File: my_cv.pdf  |  ATS Score: 86/100 (ATS-Ready)  |  Keywords: 78%  │
│ Sections Detected: Summary, Experience, Skills, Education            │
│ Coaching Mode: Deterministic pypdf Audit (--no-llm)                  │
╰──────────────────────────────────────────────────────────────────────╯
```

---

## Reference

<details>
<summary><b>CLI Commands &amp; Key Flags</b></summary>

| Command | Description |
|---|---|
| `uv run job-agent chat` | Interactive multi-turn multi-agent session |
| `uv run job-agent import-cv --pdf <file>` | Parse a PDF CV into a gitignored `CandidateProfile` JSON |
| `uv run job-agent ats-check --cv <file>` | Hybrid ATS audit (`0–100%`, supports `--no-llm`) |
| `uv run job-agent match` | Score, critique, and rank local (`--jobs`) or live (`--live`) offers |
| `uv run job-agent compare` | Score fit against one offer (`--offer-url`, `--offer-file`, or `--offer-text`) |
| `uv run job-agent draft` | Draft cover letter, recruiter email, and LinkedIn message (`--tone`, `--language`) |
| `uv run job-agent improve-cv` | Skill-gap analysis, CV bullet rewrites, and weekly roadmap (`--weeks`) |
| `uv run job-agent research --company <name>` | DuckDuckGo company intel (`--summarize` for LLM brief) |
| `uv run job-agent agents` / `tools` / `config` | Inspect agent scopes, registered `@tool`s, and masked LLM config |
| `uv run job-agent graph` | Export Mermaid diagrams (`--subgraph` or `--multi-agent`) |

**Common flags:** `--interactive` (HITL `interrupt()`), `--max-retries <n>`, `--thread-id <id>`, `--cv <path>`, `--live --sources <csv>`, `--contract` / `--domain` / `--location` / `--level`, `--output-json <path>`.

</details>

<details>
<summary><b>Per-Agent Model Routing &amp; Optional FR/EU Job Boards (<code>.env</code>)</b></summary>

```env
# Global default fallback (Local Ollama — free & private)
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=gemma4:e4b
LLM_TEMPERATURE=0.2
```

Every agent inherits from `LLM_*` unless overridden. **100% Local Ollama** keeps all PII and CV data on-device, while **Hybrid mode** keeps raw PDF parsing local on Ollama and routes structured tasks (scoring, coaching, drafting) to your chosen BYOK endpoints:

| Prefix | Recommended Tier |
|---|---|
| `SCOPING_AGENT_LLM_*` | Fast, low-latency JSON router (e.g., `llama-3.1-8b-instant`, `temp=0.0`) |
| `PROFILE_AGENT_LLM_*` | Local Ollama (RGPD-private PDF CV parsing) |
| `DISCOVERY_AGENT_LLM_*` | Lightweight tool caller (discovery tools are zero-LLM) |
| `MATCHING_AGENT_LLM_*` | Strong reasoning for rubric scoring & critique (e.g., `gpt-4o-mini`) |
| `CV_AGENT_LLM_*` | Strong coaching & structured critique (ATS & skill gaps) |
| `APPLICATION_AGENT_LLM_*` | Strong copywriting (e.g., `mistral-large-latest`) |

**Optional FR/EU boards:** The 5 global boards require no keys. Set `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, and `ADZUNA_COUNTRY=fr` (and optionally `FRANCE_TRAVAIL_CLIENT_ID` / `FRANCE_TRAVAIL_CLIENT_SECRET`) in `.env` to auto-enable them inside `--sources all`.

</details>

<details>
<summary><b>Project Structure</b></summary>

```text
LangGraph-Orchestration/
├── pyproject.toml                       # uv dependencies, CLI entrypoints, black/ruff/pytest config
├── docs/assets/architecture-pipeline.svg
├── AGENTS.md                            # Engineering, GitOps, security & skill guardrails
├── .agents/skills/                      # Reusable workflow skills
├── .github/workflows/ci.yml             # GitHub Actions CI (DoD, black, ruff, pytest, betterleaks)
├── examples/                            # Sample profile, jobs JSON, and offer text
├── src/job_match_agent/
│   ├── cli.py                           # Rich CLI runner & live log redaction
│   ├── mcp_server.py                    # MCP server exposing the 11 @tool functions
│   ├── models.py                        # Pure Pydantic v2 domain models with LLM coercion
│   ├── config/
│   │   ├── agent_registry.py            # Single source of truth for all 6 agents (mode, tools, temp)
│   │   └── llm_config.py                # LLMSettings, AgentSpec & AgentLLMSettings (.env loader)
│   ├── graph/
│   │   ├── main_graph.py                # MainOrchestrator (THE 1 top-level LangGraph graph)
│   │   ├── state.py                     # ChatBlackboardState, MatchingState & WorkerScoreState
│   │   ├── critique_loop.py             # Shared generate -> critique -> retry runner
│   │   └── tools.py                     # 11 allowlisted @tool definitions
│   ├── agents/
│   │   ├── router_agent.py              # RouterAgent + deterministic prerequisite guards
│   │   ├── react_agent.py               # Reusable ReActAgent subgraph (with tool compaction)
│   │   ├── profile_agent.py             # Profile ReActAgent builder (local RGPD)
│   │   ├── discovery_agent.py           # Discovery ReActAgent builder (PII-redacted context)
│   │   ├── cv_agent.py                  # CV & ATS ReActAgent builder
│   │   ├── matching_workflow.py         # MatchingWorkflow subgraph (Send fan-out + EvaluationCritic)
│   │   └── application_workflow.py      # ApplicationWorkflow subgraph (draft <-> DraftCritic)
│   └── services/
│       ├── llm_client.py                # LangChainOpenAIClient (Ollama reasoning_effort="none" & BYOK)
│       ├── cv_parser.py                 # Line-aware PDF CV parser & EN/FR normalization
│       ├── ats_checker.py               # Hybrid deterministic + coached ATS auditor
│       ├── job_boards.py                # Local JSON + 5 zero-key & 2 FR/EU job boards
│       ├── offer_loader.py              # URL (JSON-LD/HTML), file, and text loader
│       ├── offer_scorer.py              # OfferScorer (weighted 100-pt rubric prompts)
│       ├── text_matching.py             # Public word-boundary, synonym & Stage-1 helpers
│       ├── application_drafter.py       # Cover letter, recruiter email & LinkedIn drafter
│       ├── skill_gap_advisor.py         # CV bullet rewrites & upskilling roadmap
│       └── company_researcher.py        # DuckDuckGo company researcher
└── tests/                               # 122 offline tests + 8 opt-in @pytest.mark.eval benchmarks
```

</details>

<details>
<summary><b>Troubleshooting</b></summary>

- **Ollama connection refused:** Start with `ollama serve`, pull your model (`ollama pull gemma4:e4b`), and verify via `uv run job-agent config`.
- **Small local model rejects tool calling in `chat`:** The executor falls back cleanly to CLI guidance; switch to a tool-calling model or BYOK endpoint for automatic execution.
- **ATS audit flags a scanned PDF (`High Risk`):** Export your CV as a selectable-text, single-column PDF.
- **Offer URL fails to parse (JS/login wall):** Copy the posting text into a `.txt` file and pass `--offer-file` or `--offer-text`.

</details>

---

## Quality & Privacy

- **Privacy-by-Design:** 100% local Ollama keeps all CV and PII data strictly on-device; hybrid per-agent routing keeps raw PDF parsing local while sending only structured context to chosen BYOK endpoints. External job boards and DuckDuckGo only receive search keywords or company names. `.env`, `*.pdf`, `*.local.json`, and `.cache/` are gitignored and scanned by `betterleaks`.
- **Grounded & Safe:** Never fabricates candidate credentials and never submits applications automatically.
- **Automated CI Guardrails:** `black`, `ruff` (Google docstrings), `pre-commit` + `betterleaks`, **122 offline `pytest` tests** in GitHub Actions CI, and **8 opt-in live LLM accuracy evals** (`@pytest.mark.eval`).

```bash
uv run pytest -v                                                # 122 offline tests (CI)
uv run pytest -m eval -v                                        # 8 opt-in live LLM accuracy evals
bash .agents/skills/python-quality/scripts/run_quality.sh       # black + ruff
bash .agents/skills/github-actions-ci/scripts/verify_repo_dod.sh
```

## License

This project is licensed under the [MIT License](./LICENSE). Third-party job listings fetched via public APIs remain subject to each board's respective terms of use.
