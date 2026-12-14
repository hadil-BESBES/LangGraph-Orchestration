<!-- CI Status Badge:
[![CI](https://github.com/hadil-BESBES/LangGraph-Orchestration/actions/workflows/ci.yml/badge.svg)](https://github.com/hadil-BESBES/LangGraph-Orchestration/actions/workflows/ci.yml)
-->

<div align="center">
  <h1>Job-Search-Agent</h1>
  <p><b>LangGraph-Orchestrated AI Career & Job-Search Assistant</b></p>

  [![Python](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
  [![LangGraph](https://img.shields.io/badge/LangGraph-Orchestrated-1C3C3C?style=flat&logo=langchain)](https://langchain-ai.github.io/langgraph/)
  [![OpenAI Compatible](https://img.shields.io/badge/OpenAI-Compatible-412991?style=flat&logo=openai)](https://platform.openai.com/)
  [![Ollama](https://img.shields.io/badge/Ollama-Local%20AI-black?style=flat&logo=ollama)](https://ollama.com/)
  [![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?style=flat&logo=pydantic)](https://docs.pydantic.dev/)
  [![MCP](https://img.shields.io/badge/MCP-Server-000000?style=flat)](https://modelcontextprotocol.io/)
  [![uv](https://img.shields.io/badge/uv-Package%20Manager-DE5FE9?style=flat&logo=uv)](https://docs.astral.sh/uv/)
  [![License](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
</div>

<br/>

**Job-Search-Agent** is an end-to-end **LangGraph-orchestrated** AI job-search assistant and **Model Context Protocol ([MCP](https://modelcontextprotocol.io/)) server** (`job-search-agent`) built to parse your CV, audit ATS compatibility (`0–100%`), discover live roles across **5 free zero-API-key job boards**, score and rank opportunities with self-critique retries, research hiring companies, map skill-gap upskilling roadmaps, and draft tailored cover letters and outreach—without inventing anything about you.

Use it interactively via the CLI (`uv run job-agent chat`), run it **100% locally** with Ollama (`gemma4:e4b`) or any **Bring-Your-Own-Key (BYOK)** OpenAI-compatible provider (OpenAI, Groq, OpenRouter, Mistral), or plug it directly into **Claude Desktop**, **Cursor**, and other AI projects via `uv run python mcp_server.py`.

---

## Table of Contents

- [Key Features](#key-features)
- [How It Works (Local & BYOK)](#how-it-works-local--byok)
- [Architecture Pipeline](#architecture-pipeline)
- [Quick Start](#quick-start)
- [Interactive Agent Tools (`@tool`)](#interactive-agent-tools-tool)
- [MCP Integration (Claude Desktop / Cursor)](#mcp-integration-claude-desktop--cursor)
- [CLI Commands & Common Examples](#cli-commands--common-examples)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [Data & Services](#data--services)
- [What It Won't Do](#what-it-wont-do)
- [Quality, Testing & DevSecOps](#quality-testing--devsecops)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## Key Features

- **Stateful LangGraph Orchestration:** Coordinates `ingest_profile`, mode-based routing (`acquire_jobs` vs `load_single_offer`), optional human-in-the-loop (HITL) `interrupt()` review, parallel `Send` worker fan-out, and `rank_and_filter` inside a compiled `StateGraph`.
- **Self-Critique & Automatic Retry Loops:** Dedicated LangGraph subgraphs (`evaluate_offer <-> critique_evaluation`, `generate_draft <-> critique_draft`, `analyze_gaps <-> critique_report`, `generate_coaching <-> critique_coaching`) catch malformed JSON, unfilled placeholders, and score/skill contradictions automatically.
- **Scoping + 4-Executor Multi-Agent Architecture:** A toolless `scoping_agent` classifies intent, greets/clarifies, and routes tasks to 4 specialized executor agents (`agent_discovery`, `agent_matching`, `agent_cv`, `agent_application`) with hard-enforced tool allowlists (`3 / 2 / 3 / 1`).
- **9 Focused LangGraph `@tool` Capabilities + MCP Server:** Talk naturally via `uv run job-agent chat` (multi-agent by default, or `--single-agent` for legacy `ToolNode`), invoke any capability from the CLI, or expose all 9 tools over the [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) via `uv run python mcp_server.py`.
- **Hybrid ATS CV Compatibility Checker (`0–100%`):** Combines objective `pypdf` checks (parseability, length, contact signals, English/French ATS sections, formatting metrics, and optional offer keyword match `%`) with optional LLM coaching fixes.
- **5 Free Zero-Key Live Job Boards:** Aggregates, cleans HTML, deduplicates, and pre-ranks offers from `Arbeitnow`, `Remotive`, `Jobicy`, `Himalayas`, and `RemoteOK` with `3x`-weighted contract matching (`CDI`, `CDD`, `Full-time`, `Internship`).
- **Free DuckDuckGo Company Research:** Gathers public company info and detects engineering tech signals with zero API keys (and optional `--summarize` LLM synthesis).
- **Strict Pydantic v2 Contracts & DevSecOps Guardrails:** Typed models end-to-end, `uv` lockfile, `black`, `ruff` (Google-style `D`/`DOC` docstring enforcement), `pytest` (86 offline tests), `pre-commit` + `betterleaks`, and GitHub Actions CI.

---

## How It Works (Local & BYOK)

**Job-Search-Agent** runs seamlessly in two AI modes through `LangChainOpenAIClient` (`ChatOpenAI` with automatic Ollama-safe JSON fallback):

- **Local Mode (Default — Free & Private):** Runs against local Ollama (`http://localhost:11434/v1`, default `gemma4:e4b`). Your CV and drafts never leave your machine when working with local JSON offers or deterministic `--no-llm` ATS audits.
- **BYOK Cloud Mode:** Point `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL` in `.env` to OpenAI, Groq, OpenRouter, or Mistral for faster parallel `Send` fan-out and native tool calling.

---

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

1. **Ingest & Enrich Profile (`ingest_profile`):** Parses `CandidateProfile` from JSON or extracts raw `cv.pdf` text via `pypdf`, normalizing sought contracts (`CDI`, `CDD`) into active search keywords.
2. **Acquire Job Corpus (`acquire_jobs` / `load_single_offer`):** Loads local benchmark offers, aggregates live postings across **5 free APIs** via `MultiSourceJobAggregator`, or parses a single external posting (`SingleOfferLoader`).
3. **Human Review Gate (`human_review_gate`):** Passes all candidate offers through by default, or pauses via LangGraph `interrupt()` when `--interactive` is set so you choose which offers to evaluate before resuming with `Command(resume=...)`.
4. **Parallel Fan-Out & Self-Critique (`evaluate_worker`):** Dispatches approved offers via LangGraph `Send` into retry-capable worker subgraphs (`evaluate_offer <-> critique_evaluation`).
5. **Reduce, Filter & Render (`rank_and_filter`):** Aggregates results via `operator.add`, filters by `--min-score`, sorts descending, renders Rich tables/panels (mirrored to `.cache/live_terminal.log`), and optionally exports JSON.

### Multi-Agent Chat Orchestration (`Scoping Agent → 4 Executor Agents`)

`MultiAgentOrchestrator` splits interactive chat into a toolless router (`scoping_agent`) and 4 isolated executor agents (`ScopedExecutorAgent`) with hard-enforced tool allowlists for tighter control, unit testing, and small-model tool reliability:

```mermaid
flowchart TD
    START([START]) --> SCOPE["scoping_agent<br/>(0 tools — Greet / Clarify / Plan)"]
    SCOPE -->|direct_reply or clarify| END([END])
    SCOPE -->|delegate| DISPATCH["dispatch_task<br/>(Next Scoped Step)"]
    DISPATCH -->|agent_discovery| DISC["agent_discovery (3 tools)"]
    DISPATCH -->|agent_matching| MATCH["agent_matching (2 tools)"]
    DISPATCH -->|agent_cv| CV["agent_cv (3 tools)"]
    DISPATCH -->|agent_application| APP["agent_application (1 tool)"]
    DISC --> DISPATCH
    MATCH --> DISPATCH
    CV --> DISPATCH
    APP --> DISPATCH
    DISPATCH -->|all tasks complete| SYNTH["synthesize_response"]
    SYNTH --> END
```

| Agent Role | Scope | Allowed Tools |
|---|---|---|
| `scoping_agent` | Entry gatekeeper: greets, clarifies missing inputs, declines out-of-scope asks, delegates, and synthesizes multi-step replies. | *(none — router only)* |
| `agent_discovery` | Job board discovery, live/local offer search with Stage-1 pre-ranking, and public company research. | `list_job_sources`, `search_job_offers`, `research_company` |
| `agent_matching` | Deep candidate-to-offer compatibility scoring, ranking, and single-offer comparison. | `match_and_rank_jobs`, `compare_cv_to_offer` |
| `agent_cv` | PDF CV parsing, hybrid ATS compatibility auditing (`0–100%`), skill-gap analysis, and CV tailoring. | `import_cv_profile`, `check_cv_ats`, `analyze_skill_gaps` |
| `agent_application` | Tailored cover letters, recruiter emails, and LinkedIn outreach copywriting. | `draft_application` |

---

## Quick Start

### 1. Install Dependencies
```bash
git clone https://github.com/hadil-BESBES/LangGraph-Orchestration.git
cd LangGraph-Orchestration
uv sync
```

### 2. Configure Your AI Endpoint (`.env`)
Copy `.env.example` to `.env` (never commit `.env`):
```env
# Local Ollama (default, free)
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=gemma4:e4b
```

### 3. Start Using the Agent
```bash
# Start interactive conversational mode (greets you with all 9 tools)
uv run job-agent chat

# Check active configuration or inspect all registered @tool capabilities
uv run job-agent config
uv run job-agent tools

# Audit your CV for ATS compatibility (0-100%, works even with --no-llm)
uv run job-agent ats-check --cv my_cv.pdf --no-llm

# Match against local sample offers or live public boards
uv run job-agent match --profile examples/candidate_profile.json --jobs examples/sample_jobs.json
uv run job-agent match --profile my_profile.local.json --live --sources all --contract "CDI,Full-time" --limit 5
```

---

## Interactive Agent Tools (`@tool`)

When you talk to the agent via `uv run job-agent chat` (or invoke tools programmatically via `build_agent_tools()`), LangGraph's `ToolNode` routes your request to one of **9 focused job-search tools**:

| You say | `@tool` | LLM? | What happens |
|---|---|---|---|
| *"Which job boards are available?"* | `list_job_sources` | No | Returns the 5 free job boards, masked LLM config, and registered tool metadata. |
| *"Find remote Python roles"* | `search_job_offers` | No | Fetches and Stage-1 pre-ranks offers across local JSON or the 5 free live APIs (no LLM scoring). |
| *"Parse my CV PDF"* | `import_cv_profile` | Yes | Extracts text from your PDF CV into a validated `CandidateProfile` JSON (`CDI`/`CDD` aware). |
| *"Is my CV ATS-friendly?"* | `check_cv_ats` | Optional | Audits parseability, contact signals, EN/FR sections, formatting, and offer keyword `%`, returning a `0–100%` score and concrete fixes. |
| *"Match and rank jobs for me"* | `match_and_rank_jobs` | Yes | Runs the full LangGraph orchestrator (`Send` fan-out + self-critique retries) and returns ranked matches. |
| *"How well do I fit this offer?"* | `compare_cv_to_offer` | Yes | Scores your CV/profile against one offer (URL, file, or inline text) via the critique subgraph. |
| *"Draft a cover letter & LinkedIn DM"* | `draft_application` | Yes | Generates a tailored cover letter, recruiter email, and concise LinkedIn message (`generate_draft <-> critique_draft`). |
| *"How do I improve my CV for these roles?"* | `analyze_skill_gaps` | Yes | Produces grounded CV bullet rewrites and a weekly upskilling roadmap (`analyze_gaps <-> critique_report`). |
| *"Research Mistral AI's tech stack"* | `research_company` | Optional | Runs free DuckDuckGo search (HTML + Instant Answer), detects tech signals, and optionally synthesizes a brief. |

---

## MCP Integration (Claude Desktop / Cursor)

Expose **Job-Search-Agent** as a standard [MCP server](https://modelcontextprotocol.io/) (`job-search-agent`) powered by the official `mcp` v2 `MCPServer` SDK so **Claude Desktop**, **Cursor**, or any external AI agent can call all **9 focused job-search tools** natively.

```bash
# Default stdio transport (for Claude Desktop, Cursor, and local MCP clients)
uv run python mcp_server.py

# Equivalent packaged console entrypoint
uv run job-agent-mcp

# Optional HTTP transport (for external services or remote workflows)
uv run python mcp_server.py --transport streamable-http --host 127.0.0.1 --port 8000
```

### Exposed MCP Tools

| Tool | LLM? | Description |
|---|---|---|
| `list_job_sources` | No | Metadata only. Returns available free job boards, masked LLM settings, and tool capabilities. |
| `search_job_offers` | No | Retrieval and Stage-1 pre-ranking only across local JSON or the 5 free live APIs. |
| `import_cv_profile` | Yes | Parses a CV PDF into a validated `CandidateProfile` JSON (`CDI`/`CDD` aware). |
| `match_and_rank_jobs` | Yes | Runs the full LangGraph orchestrator (`Send` fan-out + self-critique retries). |
| `compare_cv_to_offer` | Yes | Scores compatibility between a CV/profile and one offer (URL, file, or text). |
| `draft_application` | Yes | Drafts a tailored cover letter, recruiter email, and LinkedIn outreach message with self-critique. |
| `analyze_skill_gaps` | Yes | Generates grounded CV bullet rewrites and a weekly upskilling roadmap across target offers. |
| `research_company` | Optional | Searches public company info via free DuckDuckGo search, with optional LLM synthesis. |
| `check_cv_ats` | Optional | Audits a CV for ATS compatibility (`0–100%` score, optional offer keyword match %, and concrete fixes). |

### Claude Desktop / Cursor Config

Add `job-search-agent` to your MCP client configuration (`claude_desktop_config.json` or `.cursor/mcp.json`):

```json
{
  "mcpServers": {
    "job-search-agent": {
      "command": "uv",
      "args": ["run", "python", "mcp_server.py"],
      "cwd": "/Users/Mac/projects/LangGraph-Orchestration"
    }
  }
}
```

> **Connect from Other Python / LangGraph Projects:** Any external agent using the official `mcp` client (`stdio_client` / `ClientSession`) or `langchain-mcp-adapters` can spawn `uv run python mcp_server.py` (or connect to `--transport streamable-http`) to load all 9 tools automatically.

---

## CLI Commands & Common Examples

### Available Commands

| Command | Description |
|---|---|
| `uv run job-agent chat` | Starts an interactive multi-turn session (`MultiAgentOrchestrator` by default; pass `--single-agent` for legacy `ToolNode`). |
| `uv run job-agent agents` | Displays `scoping_agent` and the 4 executor agents with their scopes, actions, and strict tool allowlists. |
| `uv run job-agent tools` | Lists all 9 registered LangGraph `@tool` capabilities and LLM usage. |
| `uv run job-agent config` | Displays resolved `LLM_BASE_URL`, masked `LLM_API_KEY`, `LLM_MODEL`, and `temperature`. |
| `uv run job-agent import-cv` | Extracts text from a `--pdf` CV and saves a gitignored `CandidateProfile` JSON. |
| `uv run job-agent ats-check` | Audits a CV for ATS compatibility (`0–100%`) and concrete fixes (`--no-llm` supported). |
| `uv run job-agent match` | Scores, self-critiques, and ranks local (`--jobs`) or live (`--live`) offers (`--interactive` for HITL). |
| `uv run job-agent compare` | Evaluates your CV/profile against one external offer (`--offer-url`, `--offer-file`, or `--offer-text`). |
| `uv run job-agent draft` | Drafts a tailored cover letter, recruiter email, and LinkedIn message (`--tone`, `--language`). |
| `uv run job-agent improve-cv` | Analyzes skill gaps across target offers and generates CV bullet rewrites + weekly roadmap (`--weeks`). |
| `uv run job-agent research` | Searches public company info via free DuckDuckGo search (`--summarize` for LLM brief). |
| `uv run job-agent graph` | Developer utility: prints or exports (`--output`) the compiled Mermaid diagram (`--subgraph`, `--chat`, or `--multi-agent`). |

### Common Workflows

```bash
# 1. Import PDF CV -> Audit ATS compatibility against a target offer
uv run job-agent import-cv --pdf my_cv.pdf --output my_profile.local.json
uv run job-agent ats-check --cv my_cv.pdf --offer-file examples/sample_offer.txt --output-json ats.json

# 2. Interactive HITL job matching (pause to pick which offers to score)
uv run job-agent match --profile my_profile.local.json --live --sources all --interactive --limit 5

# 3. Research a company -> Draft a tailored cover letter & outreach bundle
uv run job-agent research --company "Mistral AI" --summarize
uv run job-agent draft --profile my_profile.local.json --offer-file examples/sample_offer.txt --tone professional

# 4. Generate CV bullet rewrites & a 4-week upskilling roadmap
uv run job-agent improve-cv --profile my_profile.local.json --jobs examples/sample_jobs.json --weeks 4

# 5. Inspect compiled LangGraph topology
uv run job-agent agents
uv run job-agent graph --multi-agent --output multi_agent.mmd
```

### Precision & Orchestration Flags

| Flag | Description |
|---|---|
| `--interactive` | Pause at `human_review_gate` (`interrupt()`) to pick which candidate jobs to evaluate before fan-out. |
| `--max-retries <n>` | Maximum self-critique / JSON repair retry attempts per subgraph (default: `2`). |
| `--thread-id <id>` | Checkpoint thread ID for stateful `InMemorySaver` runs (default: `default`). |
| `--cv <path>` | Load candidate data directly from a PDF CV instead of a JSON `--profile`. |
| `--live` / `--sources <csv>` | Fetch live jobs from `all`, `arbeitnow`, `remotive`, `jobicy`, `himalayas`, `remoteok`. |
| `--contract` / `--domain` / `--location` / `--level` | Override sought contract types (`CDI,Full-time`), domains (`AI,SaaS`), locations, or seniority. |
| `--output-json <path>` | Export structured Pydantic results to a formatted JSON file. |

---

## Project Structure

```text
LangGraph-Orchestration/
├── pyproject.toml                   # uv dependencies, CLI/MCP entrypoints, black & ruff (D/DOC) config
├── mcp_server.py                    # Root launcher for `uv run python mcp_server.py`
├── AGENTS.md                        # Engineering, GitOps, security, and skill guardrails
├── .agents/skills/                  # Reusable workflow skills (git-ops, python-quality, langgraph-orchestration, ...)
├── .github/workflows/ci.yml         # GitHub Actions CI (DoD, black, ruff, pytest, betterleaks)
├── examples/                        # Sample candidate profile, local jobs, and offer text
├── src/job_match_agent/
│   ├── cli.py                       # Rich CLI runner & Wave Terminal live log mirroring
│   ├── mcp_server.py                # Official MCP v2 MCPServer exposing all 9 focused tools
│   ├── models.py                    # Strict Pydantic v2 data contracts
│   ├── llm_client.py                # LangChainOpenAIClient (ChatOpenAI + Ollama-safe fallback)
│   ├── cv_parser.py                 # PDF text extraction + deterministic CDI/CDD enrichment
│   ├── ats_checker.py               # Hybrid deterministic + LangGraph ATS CV auditor
│   ├── job_source.py                # Local JSON loader + 5 free live public job API boards
│   ├── offer_loader.py              # Single-offer URL (JSON-LD/HTML), file, and text loader
│   ├── matcher.py                   # Core job evaluation prompt & scoring logic
│   ├── application_drafter.py       # Self-critique LangGraph cover letter & outreach drafter
│   ├── skill_gap_advisor.py         # Self-critique LangGraph CV tailoring & roadmap advisor
│   ├── company_researcher.py        # Free DuckDuckGo HTML + Instant Answer company researcher
│   └── graph/
│       ├── state.py                 # TypedDict states + operator.add fan-out reducers
│       ├── nodes.py                 # Dependency-injected LangGraph nodes & EvaluationCritic
│       ├── workflow.py              # JobMatchOrchestrator (Send fan-out + HITL + InMemorySaver)
│       ├── tools.py                 # 9 explicit LangGraph @tool definitions & TOOL_CATALOG
│       ├── chat_agent.py            # Legacy single-agent ToolNode chat (JobMatchChatAgent)
│       └── multi_agent.py           # Scoping agent + 4 allowlisted executor agents orchestrator
└── tests/                           # 86 offline unit, graph, multi-agent, MCP, and repo tests
```

---

## Configuration

All AI settings are loaded exclusively from environment variables (or CLI flags `--base-url`, `--api-key`, `--model`):

| Variable | Default | Description |
|---|---|---|
| `LLM_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible endpoint URL (Ollama or cloud BYOK). |
| `LLM_API_KEY` | `ollama` | API key (`ollama` for local, or your cloud provider secret). |
| `LLM_MODEL` | `gemma4:e4b` | Model identifier served by the endpoint. |
| `LLM_TEMPERATURE` | `0.2` | Sampling temperature (`0.0–2.0`). |

---

## Data & Services

Transparency on what talks to what—and what data is sent:

| Service / Target | When Used | What Is Sent |
|---|---|---|
| **Local Ollama (`localhost:11434`)** | Default mode | Prompts & CV text stay 100% on your local machine. |
| **BYOK Cloud LLM** | Only when configured in `.env` / CLI | Candidate profile, CV text, or job offers needed for the command you ran. |
| **5 Public Job APIs** (`Arbeitnow`, `Remotive`, `Jobicy`, `Himalayas`, `RemoteOK`) | `match --live`, `search_job_offers(live=True)` | Only optional search keywords—never your CV or personal profile. |
| **DuckDuckGo** (`html.duckduckgo.com`, `api.duckduckgo.com`) | `research` / `research_company` | Only the target company name and focus query—never your CV. |
| **Local Files (`*.pdf`, `*.local.json`, `.env`, `.cache/`)** | Always | Kept strictly local and gitignored (blocked from commits by `betterleaks`). |

---

## What It Won't Do

- **Never invents credentials or experience** on your CV, cover letters, or skill-gap bullet suggestions.
- **Never submits applications or sends emails/LinkedIn messages** automatically—it drafts and scores; you review and send.
- **Never scrapes behind logins or solves CAPTCHAs**—uses official free public job APIs and user-provided offers.
- **Never commits secrets or personal resumes**—`.env`, `*.pdf`, `*.local.json`, and `.cache/` are gitignored and scanned by `betterleaks`.

---

## Quality, Testing & DevSecOps

Validated offline with mocked LLM/HTTP boundaries, strict Pydantic v2 validation, Google-style docstrings, and pre-commit secret scanning:

| Check | Tool | Coverage / Standard |
|---|---|---|
| **Unit, Graph & Repo Tests** | `pytest` | **86 offline tests** covering models, clients, multi-agent scoping/executors, LangGraph orchestration, HITL, retries, all 9 `@tool`s, MCP server, CLI, and repo compliance. |
| **Code Formatting** | `black` | 88-character formatting across `src/` and `tests/`. |
| **Static & Docstring Linting** | `ruff` | `E`, `F`, `I`, `UP`, `B`, `D`, and `DOC` rules (Google-style `Args`/`Returns`/`Attributes`/`Raises`). |
| **Secret Scanning** | `pre-commit` + `betterleaks` | Blocks API keys, private keys, and sensitive files before every commit. |

```bash
uv run pytest -v
bash .agents/skills/python-quality/scripts/run_quality.sh
bash .agents/skills/github-actions-ci/scripts/verify_repo_dod.sh
pre-commit run --all-files
```

---

## Troubleshooting

- **Local Ollama connection refused:** Start Ollama with `ollama serve` and verify your model is pulled (`ollama pull gemma4:e4b`), or run `uv run job-agent config` to inspect `LLM_BASE_URL`.
- **Small local model rejects tool calling in `chat`:** `JobMatchChatAgent` automatically falls back to plain chat with a capability guide; switch to a tool-calling model (or cloud BYOK) for automatic `ToolNode` execution.
- **ATS check flags a scanned PDF (`High Risk`):** Export your CV as a selectable-text PDF (single-column, standard fonts) rather than a flattened image.
- **External offer URL fails to parse (JS/login wall):** Copy the posting text into a `.txt` file and pass `--offer-file` or `--offer-text` instead of `--offer-url`.

---

## License

This project is licensed under the [MIT License](./LICENSE).
