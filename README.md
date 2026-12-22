<div align="center">
  <h1>Job-Search-Agent</h1>
  <p><b>Multi-Agent LangGraph Orchestration &amp; MCP Server for AI-Assisted Job Search</b></p>

  [![CI](https://github.com/hadil-BESBES/LangGraph-Orchestration/actions/workflows/ci.yml/badge.svg)](https://github.com/hadil-BESBES/LangGraph-Orchestration/actions/workflows/ci.yml)
  [![Python](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
  [![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-1C3C3C?style=flat&logo=langchain)](https://langchain-ai.github.io/langgraph/)
  [![MCP](https://img.shields.io/badge/MCP-Server%20v2-000000?style=flat)](https://modelcontextprotocol.io/)
  [![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?style=flat&logo=pydantic)](https://docs.pydantic.dev/)
  [![Ollama](https://img.shields.io/badge/Ollama-Local%20AI-black?style=flat&logo=ollama)](https://ollama.com/)
  [![OpenAI Compatible](https://img.shields.io/badge/OpenAI-BYOK-412991?style=flat&logo=openai)](https://platform.openai.com/)
  [![uv](https://img.shields.io/badge/uv-Package%20Manager-DE5FE9?style=flat&logo=uv)](https://docs.astral.sh/uv/)
  [![License](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

  <p>
    <a href="#key-features">Features</a> •
    <a href="#architecture-pipeline">Architecture</a> •
    <a href="#demo--sample-output">Demo</a> •
    <a href="#quick-start">Quick Start</a> •
    <a href="#agent-tools-tool--capabilities">Tools</a> •
    <a href="#mcp-integration-claude-desktop--cursor">MCP Server</a> •
    <a href="#quality-testing--devsecops">Quality &amp; CI</a>
  </p>
</div>

<br/>

**Job-Search-Agent** is a production-minded **multi-agent LangGraph system** and **Model Context Protocol ([MCP](https://modelcontextprotocol.io/)) v2 server** (`job-search-agent`) that automates bilingual **English / French** job hunting (`CDI`, `CDD`, `Full-time`, `Internship`, `Alternance`, `PhD`). It parses PDF CVs into rich structured profiles, runs hybrid **`0–100%` ATS compatibility audits** (with dynamic offer keywords and layout-risk checks), aggregates live postings concurrently across **7 job boards** (5 zero-key global + optional Adzuna FR/EU & France Travail v2), scores opportunities via a weighted **100-pt rubric** with **4 grounded self-critique subgraphs**, researches hiring companies, builds upskilling roadmaps, and drafts tailored outreach—without fabricating candidate credentials.

Run it **100% locally & RGPD-friendly** with Ollama (`gemma4:e4b`), connect any **Bring-Your-Own-Key (BYOK)** OpenAI-compatible provider (OpenAI, Groq, OpenRouter, Mistral), or plug all 11 tools directly into **Claude Desktop**, **Cursor**, or external LangGraph agents via `uv run python mcp_server.py`.

---

## Key Features

- **Scoping + 5-Executor Multi-Agent Architecture:** A toolless `scoping_agent` (`0` tools) greets and onboards users, clarifies missing inputs, declines out-of-scope requests, and dispatches tasks sequentially to 5 strictly allowlisted executor agents (`agent_discovery`, `agent_matching`, `agent_profile`, `agent_cv`, `agent_application` — `3 / 2 / 3 / 2 / 1` split).
- **Per-Agent Heterogeneous Model & Key Routing:** Assign each agent its own endpoint, model, API key, and temperature (`SCOPING_AGENT_LLM_*`, `DISCOVERY_AGENT_LLM_*`, `MATCHING_AGENT_LLM_*`, `PROFILE_AGENT_LLM_*`, `CV_AGENT_LLM_*`, `APPLICATION_AGENT_LLM_*`) based on task strength—or inherit automatically from global `LLM_*` defaults.
- **Stateful LangGraph Map-Reduce & HITL:** `JobMatchOrchestrator` coordinates `ingest_profile`, conditional job acquisition, optional human-in-the-loop `interrupt()` review (`--interactive`), parallel `Send` worker fan-out, and `operator.add` reduction.
- **Weighted 100-pt Rubric & Grounded Self-Critique Loops:** `JobMatchAgent` scores across 4 anchored dimensions (`40` skills, `25` seniority/experience, `20` contract/location/work mode, `15` domain/role/dealbreakers). Generator-critic loops (`EvaluationCritic`, `DraftCritic`, `SkillGapCritic`, `ATSCoachingCritic`) backed by **Pydantic v2** schemas catch malformed JSON, unfilled `[Placeholders]`, ungrounded skills, false missing skills, dealbreaker conflicts, ≥2-tier seniority gaps, and inflated years-of-experience claims.
- **Rich Bilingual `CandidateProfile` & Line-Aware CV Parsing:** Canonical `ExperienceLevel` and `WorkMode` `Literal` types with EN/FR alias normalization, structured `experiences`, `education`, `certifications`, and `excluded_terms`, line-preserving PDF extraction, standalone heading slicing, and EN/FR text-month date parsing.
- **Hybrid Bilingual ATS CV Checker (`0–100%`):** Combines deterministic `pypdf` audits (extractability, length, contact signals, line-based EN/FR section headings, multi-column/table layout-risk heuristics, 84 curated + dynamic fallback offer keywords with synonym matching, works with `--no-llm`) with optional self-critiqued LLM coaching.
- **Official MCP v2 Server (`job-search-agent`):** Exposes all 11 focused tools over `stdio` (with `stderr`-only logs) or `streamable-http` / `sse` via `uv run python mcp_server.py` or `uv run job-agent-mcp`.
- **7 Live Job Boards (Concurrent) + DuckDuckGo Intel:** Fetches concurrently (`ThreadPoolExecutor`), cleans HTML, deduplicates, and Stage-1 pre-ranks offers (word-boundary matching, EN/FR synonyms, seniority/location scoring, `excluded_terms` penalties) across **5 zero-key global boards** (`Arbeitnow`, `Remotive`, `Jobicy`, `Himalayas`, `RemoteOK`) plus optional **FR/EU boards** (`Adzuna` & `France Travail API v2`), and detects company tech stacks via DuckDuckGo.
- **DevSecOps & Offline CI Guardrails:** `uv` lockfile, `black`, `ruff` (Google-style `D`/`DOC` docstrings), **116 offline `pytest` tests** in GitHub Actions CI + **8 opt-in live LLM accuracy evals** (`@pytest.mark.eval`), CLI `--api-key` log redaction, RGPD-enforced local `agent_profile` CV parsing, and `pre-commit` + `betterleaks` secret scanning.

---

## Architecture Pipeline

![Job-Search-Agent Excalidraw Architecture](./docs/assets/architecture-pipeline.svg)

1. **Entry Points (`CLI` & `MCP v2 Server`):** Interact via Rich terminal commands (mirrored to `.cache/live_terminal.log` for Wave Terminal) or expose the 11 tools over `stdio` / `streamable-http` using `mcp>=2.0.0`.
2. **LangGraph Multi-Agent Core (`MultiAgentOrchestrator` + `InMemorySaver`):** `scoping_agent` emits a validated `ScopingDecision` (`direct_reply`, `clarify`, or `delegate`), dispatching ordered tasks to strictly isolated executors powered by parallel `Send` fan-out, HITL `interrupt()`, and 4 self-critique retry loops:

| Agent Role | Scope | Allowed Tools |
|---|---|---|
| `scoping_agent` | Entry gatekeeper: greets and onboards the user (requests a PDF CV), clarifies missing inputs, declines out-of-scope asks, delegates, and synthesizes multi-step replies. | *(none — router only)* |
| `agent_discovery` | Job board discovery, live/local offer search with Stage-1 pre-ranking, and public company research. | `list_job_sources`, `search_job_offers`, `research_company` |
| `agent_matching` | Deep candidate-to-offer compatibility scoring, ranking, and single-offer comparison. | `match_and_rank_jobs`, `compare_cv_to_offer` |
| `agent_profile` | Candidate onboarding & `CandidateProfile` lifecycle: bilingual PDF CV parsing, viewing highlights anytime, and editing profile fields. | `import_cv_profile`, `get_candidate_profile`, `update_candidate_profile` |
| `agent_cv` | CV quality & career coaching: hybrid ATS compatibility auditing (`0–100%`), skill-gap analysis, and CV bullet tailoring. | `check_cv_ats`, `analyze_skill_gaps` |
| `agent_application` | Tailored cover letters, recruiter emails, and LinkedIn outreach copywriting. | `draft_application` |

3. **Privacy-First Backends & CI/CD:** `LangChainOpenAIClient` (with 3-tier JSON/structured fallback for local Ollama and BYOK endpoints), 7 live job APIs (5 zero-key global + optional Adzuna FR/EU & France Travail v2), DuckDuckGo search, gitignored local files, and `betterleaks` pre-commit protection.

<details>
<summary>View compiled LangGraph Mermaid source (CLI: <code>uv run job-agent graph --multi-agent</code>)</summary>

```mermaid
flowchart TD
    START([START]) --> SCOPE["scoping_agent<br/>(0 tools — Greet / Clarify / Plan)"]
    SCOPE -->|direct_reply or clarify| END([END])
    SCOPE -->|delegate| DISPATCH["dispatch_task<br/>(Next Scoped Step)"]
    DISPATCH -->|agent_discovery| DISC["agent_discovery (3 tools)"]
    DISPATCH -->|agent_matching| MATCH["agent_matching (2 tools)"]
    DISPATCH -->|agent_profile| PROF["agent_profile (3 tools)"]
    DISPATCH -->|agent_cv| CV["agent_cv (2 tools)"]
    DISPATCH -->|agent_application| APP["agent_application (1 tool)"]
    DISC --> DISPATCH
    MATCH --> DISPATCH
    PROF --> DISPATCH
    CV --> DISPATCH
    APP --> DISPATCH
    DISPATCH -->|all tasks complete| SYNTH["synthesize_response"]
    SYNTH --> END
```

</details>

---

## Demo & Sample Output

### Interactive Multi-Agent Chat (`uv run job-agent chat`)

```text
╭─────────────────────── LangGraph Multi-Agent Chat ───────────────────────╮
│ Routing: scoping_agent=gemma4:e4b, ... | Thread: chat-default            │
│                                                                          │
│ Hello! I'm Job-Search-Agent, your AI job-search assistant.               │
│                                                                          │
│ Let's start by providing the path to your PDF CV file (for example:      │
│ my_cv.pdf) so I can parse it and extract your CandidateProfile.          │
│                                                                          │
│ (Or tell me directly if you'd rather search job offers, research a       │
│ company, or use a sample profile first.)                                 │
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

### Hybrid ATS Audit (`uv run job-agent ats-check --cv my_cv.pdf --no-llm`)

```text
╭──────────────────── ATS CV Compatibility Report ─────────────────────╮
│ File: my_cv.pdf  |  ATS Score: 86/100 (ATS-Ready)  |  Keywords: 78%  │
│ Sections Detected: Summary, Experience, Skills, Education            │
│ Coaching Mode: Deterministic pypdf Audit (--no-llm)                  │
╰──────────────────────────────────────────────────────────────────────╯
```

---

## Engineering & Design Decisions

- **Least-Privilege Multi-Agent Split (`3 / 2 / 3 / 2 / 1`):** Splitting 11 tools across `scoping_agent` (`0` tools) and 5 hard-allowlisted executors (`ScopedExecutorAgent`) caps every executor at ≤3 tools, reducing tool-selection ambiguity on smaller local models (Ollama) and letting each agent's scope, prompts, and tool bindings be unit-tested in isolation.
- **Tiered Model Routing by Strength:** Lightweight routing (`scoping_agent`) and retrieval (`agent_discovery`) can use fast, low-cost local or Groq/mini models; `agent_profile` stays local on Ollama for RGPD-private CV parsing and zero-LLM profile CRUD; while `agent_matching` (scoring/critique), `agent_cv` (ATS & skill-gap coaching), and `agent_application` (copywriting) can each point to stronger specialized providers.
- **Hybrid Deterministic + LLM Execution:** High-frequency, objective checks (`pypdf` text/heading/contact/layout-risk extraction, 84 curated + dynamic ATS keywords, `CDI`/`CDD` normalization, word-boundary/synonym Stage-1 pre-ranking, and DuckDuckGo tech-signal detection) run deterministically at zero token cost, reserving LLM calls strictly for semantic evaluation and copywriting.
- **Grounded, Bounded Self-Critique Loops:** Rather than trusting one-shot LLM outputs, 4 LangGraph subgraphs validate every payload against **Pydantic v2** contracts and profile-grounding critics (verifying `matching_skills`, dealbreakers, seniority gaps, and experience claims), feeding exact errors back to the generator up to `--max-retries`.
- **RGPD / Privacy-by-Design:** Running against local Ollama keeps candidate CVs 100% on-premise with zero external PII transmission; every CLI/tool `CVProfileParser` path is routed strictly through `agent_profile`, and external job-board APIs/DuckDuckGo only ever receive search keywords or company names.
- **Fast Offline CI Testability:** Injecting `SupportsJsonCompletion` and mocking HTTP/PDF boundaries allows **116 deterministic tests** to run in GitHub Actions CI with zero external API keys or network calls.

---

## Quick Start

### 1. Install Dependencies
```bash
git clone https://github.com/hadil-BESBES/LangGraph-Orchestration.git
cd LangGraph-Orchestration
uv sync
```

### 2. Configure Your AI Endpoint (`.env`)
Copy `.env.example` to `.env` (never commit `.env`), or pass `--base-url`, `--api-key`, `--model`, `--temperature` via CLI:

```env
# Global default fallback (Local Ollama — free & private)
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=gemma4:e4b
LLM_TEMPERATURE=0.2
```

| Variable / Prefix | Default / Inherited | Recommended Strength Tier |
|---|---|---|
| `LLM_{BASE_URL,API_KEY,MODEL,TEMPERATURE}` | `http://localhost:11434/v1` / `ollama` / `gemma4:e4b` / `0.2` | Global default fallback for all agents |
| `SCOPING_AGENT_LLM_*` | Inherits from `LLM_*` | Fast low-latency router (e.g., `llama-3.1-8b-instant`, `temp=0.0`) |
| `DISCOVERY_AGENT_LLM_*` | Inherits from `LLM_*` | Lightweight tool caller (most discovery tools are zero-LLM) |
| `MATCHING_AGENT_LLM_*` | Inherits from `LLM_*` | Strong reasoning for scoring & self-critique (e.g., `gpt-4o-mini`) |
| `PROFILE_AGENT_LLM_*` | Inherits from `LLM_*` | Local Ollama (RGPD PDF CV parsing & zero-LLM profile CRUD) |
| `CV_AGENT_LLM_*` | Inherits from `LLM_*` | Strong coaching & structured critique (ATS & skill-gap roadmaps) |
| `APPLICATION_AGENT_LLM_*` | Inherits from `LLM_*` | Strong copywriting for cover letters & outreach (e.g., `mistral-large-latest`) |

> **Optional FR/EU Job Boards:** The 5 global boards require no keys. To auto-enable **Adzuna (FR/EU)** inside `--sources all`, add `ADZUNA_APP_ID=<your-id>`, `ADZUNA_APP_KEY=<your-key>`, and `ADZUNA_COUNTRY=fr` (optional `FRANCE_TRAVAIL_CLIENT_ID` / `FRANCE_TRAVAIL_CLIENT_SECRET` also supported for **France Travail API v2**).

### 3. Start Using the Agent
```bash
# Start interactive multi-agent chat (scoping + 5 specialized executors)
uv run job-agent chat

# Inspect active config, specialized agent scopes, or all 11 @tool capabilities
uv run job-agent config
uv run job-agent agents
uv run job-agent tools

# Audit your CV for ATS compatibility (0-100%, works offline with --no-llm)
uv run job-agent ats-check --cv my_cv.pdf --no-llm

# Match against local sample offers or live public boards
uv run job-agent match --profile examples/candidate_profile.json --jobs examples/sample_jobs.json
uv run job-agent match --profile my_profile.local.json --live --sources all --contract "CDI,Full-time" --limit 5
```

---

## Agent Tools (`@tool`) & Capabilities

All **11 focused tools** are defined once in [tools.py](./src/job_match_agent/graph/tools.py) and shared across `MultiAgentOrchestrator` (via allowlisted `ScopedExecutorAgent`s) and the `job-search-agent` MCP v2 server:

| `@tool` / MCP Tool | Executor Agent | LLM? | What It Does |
|---|---|---|---|
| `list_job_sources` | `agent_discovery` | No | Returns all 7 job boards with `source_status` readiness hints, masked LLM config, and `TOOL_CATALOG` metadata. |
| `search_job_offers` | `agent_discovery` | No | Fetches concurrently and Stage-1 pre-ranks offers across local JSON or active live APIs (5 zero-key + optional Adzuna/France Travail, no LLM scoring). |
| `research_company` | `agent_discovery` | Optional | Queries DuckDuckGo (HTML + Instant Answer), detects engineering tech signals, and optionally summarizes with LLM. |
| `match_and_rank_jobs` | `agent_matching` | Yes | Runs `JobMatchOrchestrator` (`Send` parallel fan-out + `EvaluationCritic` retries) and returns ranked matches. |
| `compare_cv_to_offer` | `agent_matching` | Yes | Scores CV/profile fit against one offer (external URL via JSON-LD/HTML, local file, or inline text). |
| `import_cv_profile` | `agent_profile` | Yes | Extracts bilingual EN/FR PDF CV text via `pypdf` into a normalized `CandidateProfile` JSON (`target_roles`, `mobility`, contracts, date-based experience fallback). |
| `get_candidate_profile` | `agent_profile` | No | Reads a saved `CandidateProfile` JSON and returns the full profile plus formatted highlights anytime. |
| `update_candidate_profile` | `agent_profile` | No | Partially updates a saved `CandidateProfile` JSON (cleaning stale `keywords`), re-validates via Pydantic v2, and saves it. |
| `check_cv_ats` | `agent_cv` | Optional | Audits parseability, contact info, EN/FR sections, formatting, and offer keyword `%`, returning `0–100%` + fixes. |
| `analyze_skill_gaps` | `agent_cv` | Yes | Generates grounded CV bullet rewrites and a weekly upskilling roadmap (`SkillGapCritic` verified). |
| `draft_application` | `agent_application` | Yes | Drafts a self-critiqued cover letter, recruiter email, and LinkedIn DM (`DraftCritic` verified, `.md`/`.json`). |

---

## MCP Integration (Claude Desktop / Cursor)

Expose **Job-Search-Agent** as a standard [MCP v2 server](https://modelcontextprotocol.io/) (`job-search-agent`) backed by `MCPServer` so **Claude Desktop**, **Cursor**, **Antigravity**, or external Python agents can invoke all 11 tools above natively:

```bash
# Default stdio transport (for Claude Desktop, Cursor, and local MCP clients)
uv run python mcp_server.py

# Equivalent packaged console entrypoint
uv run job-agent-mcp

# Optional HTTP transport (for remote apps or multi-service workflows)
uv run python mcp_server.py --transport streamable-http --host 127.0.0.1 --port 8000
```

Add `job-search-agent` to `claude_desktop_config.json` or `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "job-search-agent": {
      "command": "uv",
      "args": ["run", "python", "mcp_server.py"],
      "cwd": "/path/to/LangGraph-Orchestration"
    }
  }
}
```

> **Connect from Other Python / LangGraph Projects:** Any external agent using `mcp` (`stdio_client` / `ClientSession`) or `langchain-mcp-adapters` can launch `uv run python mcp_server.py` (or connect to `--transport streamable-http`) to load all 11 tool schemas automatically.

---

## CLI Commands & Common Examples

### Available Commands

| Command | Description |
|---|---|
| `uv run job-agent chat` | Starts an interactive multi-turn session powered by `MultiAgentOrchestrator`. |
| `uv run job-agent agents` | Displays `scoping_agent` and the 5 executor agents with their scopes, actions, and strict tool allowlists. |
| `uv run job-agent tools` | Lists all 11 registered LangGraph `@tool` capabilities and LLM usage. |
| `uv run job-agent config` | Displays resolved `LLM_BASE_URL`, masked `LLM_API_KEY`, `LLM_MODEL`, and `temperature`. |
| `uv run job-agent import-cv` | Extracts text from a `--pdf` CV and saves a gitignored `CandidateProfile` JSON. |
| `uv run job-agent ats-check` | Audits a CV for ATS compatibility (`0–100%`) and concrete fixes (`--no-llm` supported). |
| `uv run job-agent match` | Scores, self-critiques, and ranks local (`--jobs`) or live (`--live`) offers (`--interactive` for HITL). |
| `uv run job-agent compare` | Evaluates your CV/profile against one external offer (`--offer-url`, `--offer-file`, or `--offer-text`). |
| `uv run job-agent draft` | Drafts a tailored cover letter, recruiter email, and LinkedIn message (`--tone`, `--language`). |
| `uv run job-agent improve-cv` | Analyzes skill gaps across target offers and generates CV bullet rewrites + weekly roadmap (`--weeks`). |
| `uv run job-agent research` | Searches public company info via free DuckDuckGo search (`--summarize` for LLM brief). |
| `uv run job-agent graph` | Developer utility: prints or exports (`--output`) Mermaid diagrams (`--subgraph` or `--multi-agent`). |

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

# 5. Inspect agent scopes & compiled LangGraph topology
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
| `--live` / `--sources <csv>` | Fetch live jobs from `all`, `arbeitnow`, `remotive`, `jobicy`, `himalayas`, `remoteok`, `francetravail`, `adzuna`. |
| `--contract` / `--domain` / `--location` / `--level` | Override sought contract types (`CDI,Full-time`), domains (`AI,SaaS`), locations, or seniority. |
| `--output-json <path>` | Export structured Pydantic results to a formatted JSON file. |

---

## Project Structure

```text
LangGraph-Orchestration/
├── pyproject.toml                       # uv dependencies, CLI/MCP entrypoints, black & ruff (D/DOC) config
├── mcp_server.py                        # Thin root launcher wrapping job_match_agent.mcp_server
├── docs/
│   └── assets/architecture-pipeline.svg # Excalidraw-style architecture overview diagram
├── AGENTS.md                            # Engineering, GitOps, security, and skill guardrails
├── .agents/skills/                      # Reusable skills (git-ops, python-quality, langgraph-orchestration, ...)
├── .github/workflows/ci.yml             # GitHub Actions CI (DoD, black, ruff, pytest, betterleaks)
├── examples/                            # Sample candidate profile, local jobs, and offer text
├── src/job_match_agent/
│   ├── cli.py                           # Rich CLI runner & Wave Terminal live log mirroring
│   ├── mcp_server.py                    # Official MCP v2 MCPServer exposing all 11 focused tools
│   ├── models.py                        # Strict Pydantic v2 data contracts
│   ├── llm_client.py                    # LangChainOpenAIClient (ChatOpenAI + Ollama-safe fallback)
│   ├── cv_parser.py                     # PDF text extraction + deterministic CDI/CDD enrichment
│   ├── ats_checker.py                   # Hybrid deterministic + LangGraph ATS CV auditor
│   ├── job_source.py                    # Local JSON + 5 zero-key & 2 FR/EU APIs (concurrent + Stage-1 ranker)
│   ├── offer_loader.py                  # Single-offer URL (JSON-LD/HTML), file, and text loader
│   ├── matcher.py                       # Core job evaluation prompt & scoring logic
│   ├── matching/                        # Public text-matching, synonym, seniority & pre-ranking helpers
│   │   └── text.py                      # Word-boundary matching, EN/FR synonyms, Stage-1 scorer
│   ├── application_drafter.py           # Self-critique LangGraph cover letter & outreach drafter
│   ├── skill_gap_advisor.py             # Self-critique LangGraph CV tailoring & roadmap advisor
│   ├── company_researcher.py            # Free DuckDuckGo HTML + Instant Answer company researcher
│   └── graph/
│       ├── critique_loop.py             # Shared generate -> critique -> retry LangGraph runner
│       ├── state.py                     # TypedDict states + operator.add fan-out reducers
│       ├── nodes.py                     # Dependency-injected LangGraph nodes & EvaluationCritic
│       ├── workflow.py                  # JobMatchOrchestrator (Send fan-out + HITL + InMemorySaver)
│       ├── tools.py                     # 11 explicit LangGraph @tool definitions & TOOL_CATALOG
│       └── multi_agent.py               # Scoping agent + 5 allowlisted executor agents orchestrator
└── tests/                               # 116 offline unit/graph/repo tests + 8 opt-in @pytest.mark.eval live LLM benchmarks
```

---

## Privacy & Guardrails

### Data & Services (Privacy-by-Design)

| Service / Target | When Used | What Is Sent |
|---|---|---|
| **Local Ollama (`localhost:11434`)** | Default mode | Prompts & CV text stay 100% on your local machine (RGPD-safe). |
| **BYOK Cloud LLM** | Only when configured in `.env` / CLI | Candidate profile, CV text, or job offers needed for the command you ran. |
| **7 Live Job APIs** (`Arbeitnow`, `Remotive`, `Jobicy`, `Himalayas`, `RemoteOK`, optional `Adzuna` & `France Travail`) | `match --live`, `search_job_offers(live=True)` | Only optional search keywords (plus city/contract filters on FR/EU boards)—never your CV or full profile. |
| **DuckDuckGo** (`html.duckduckgo.com`, `api.duckduckgo.com`) | `research` / `research_company` | Only the target company name and focus query—never your CV. |
| **Local Files (`*.pdf`, `*.local.json`, `.env`, `.cache/`)** | Always | Kept strictly local and gitignored (blocked from commits by `betterleaks`). |

### What It Won't Do

- **Never invents credentials or experience** on your CV, cover letters, or skill-gap bullet suggestions.
- **Never submits applications or sends emails/LinkedIn messages** automatically—it drafts and scores; you review and send.
- **Never scrapes behind logins or solves CAPTCHAs**—uses official free public job APIs and user-provided offers.
- **Never commits secrets or personal resumes**—`.env`, `*.pdf`, `*.local.json`, and `.cache/` are gitignored and scanned by `betterleaks`.

---

## Quality, Testing & DevSecOps

Validated offline with mocked LLM/HTTP boundaries, strict Pydantic v2 validation, Google-style docstrings, and pre-commit secret scanning:

| Check | Tool | Coverage / Standard |
|---|---|---|
| **Unit, Graph & Repo Tests** | `pytest` | **116 offline tests** covering models, clients, multi-agent scoping/executors, per-agent routing, grounding critics, LangGraph orchestration, HITL, retries, all 11 `@tool`s, MCP server, CLI, and repo compliance. |
| **Live LLM Accuracy Evals** | `pytest -m eval` | **8 opt-in `@pytest.mark.eval` benchmarks** (skipped in CI) grading real LLM accuracy across EN/FR CV parsing, rubric calibration, critic grounding, ATS/skill-gap coaching, French drafting, and multi-agent routing. |
| **Code Formatting** | `black` | 88-character formatting across `src/` and `tests/`. |
| **Static & Docstring Linting** | `ruff` | `E`, `F`, `I`, `UP`, `B`, `D`, and `DOC` rules (Google-style `Args`/`Returns`/`Attributes`/`Raises`). |
| **Secret Scanning** | `pre-commit` + `betterleaks` | Blocks API keys, private keys, and sensitive files before every commit. |

```bash
uv run pytest -v
# Optional live LLM accuracy evals (requires running Ollama or BYOK .env)
uv run pytest -m eval -v
bash .agents/skills/python-quality/scripts/run_quality.sh
bash .agents/skills/github-actions-ci/scripts/verify_repo_dod.sh
pre-commit run --all-files
```

---

## Troubleshooting

- **Local Ollama connection refused:** Start Ollama with `ollama serve` and verify your model is pulled (`ollama pull gemma4:e4b`), or run `uv run job-agent config` to inspect `LLM_BASE_URL`.
- **Small local model rejects tool calling in `chat`:** `ScopedExecutorAgent` (`MultiAgentOrchestrator`) falls back cleanly to CLI/MCP guidance when `bind_tools` is unsupported; switch to a tool-calling model or cloud BYOK for automatic tool execution.
- **ATS check flags a scanned PDF (`High Risk`):** Export your CV as a selectable-text PDF (single-column, standard fonts) rather than a flattened image.
- **External offer URL fails to parse (JS/login wall):** Copy the posting text into a `.txt` file and pass `--offer-file` or `--offer-text` instead of `--offer-url`.

---

## License

This project is licensed under the [MIT License](./LICENSE).
