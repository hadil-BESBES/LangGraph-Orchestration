---
name: langgraph-orchestration
description: >-
  Use this skill when designing, modifying, or testing LangGraph stateful
  orchestration graphs, ChatOpenAI Ollama-safe clients, Send fan-out workers,
  self-critique retry loops, and human-in-the-loop (HITL) checkpoints.
---

# LangGraph Orchestration Patterns

Follow these conventions when building or extending workflows in
`src/job_match_agent/graph/`.

## 1. Typed State & Pydantic Payloads

- Define graph state schemas with `TypedDict` in `graph/state.py`.
- Use `Annotated[list[...], operator.add]` reducers for fan-out outputs
  (`evaluated_results`) and accumulated warnings (`warnings`).
- Store validated Pydantic v2 models (`CandidateProfile`, `JobOffer`,
  `JobMatchResult`, `CritiqueVerdict`) inside state rather than untyped dicts.

## 2. `ChatOpenAI` with Ollama-Safe JSON Fallback

- Use `LangChainOpenAIClient` (`langchain_openai.ChatOpenAI`) configured strictly
  from `LLMSettings` (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`).
- Prefer `with_structured_output(Schema, method="json_mode")` and automatically
  fall back to raw `invoke()` + `extract_json_object()` + `model_validate_json()`
  when local Ollama or proxy servers reject structured or `response_format` modes.

## 3. Core Graph Patterns

1. **Map-Reduce Fan-Out (`Send`):**
   - Route selected offers from `human_review_gate` using
     `[Send("evaluate_worker", {...}) for job in selected_jobs]` (or route directly
     to `rank_and_filter` when the list is empty).
2. **Self-Critique / Retry Loop (Subgraph):**
   - Run `evaluate_offer -> critique_evaluation` inside `EvaluationWorkerGraph`.
   - On quality-critique failure or transient `LLMClientError`, loop back to
     `evaluate_offer` with actionable `critique_feedback` up to `max_retries`.
3. **Human-in-the-Loop Checkpointing:**
   - Compile the orchestrator graph with `InMemorySaver()`.
   - When `enable_hitl=True`, pause in `human_review_gate` via `interrupt(...)`
     and resume via `Command(resume=selected_ids)` on the same `thread_id`.

## 4. Explicit `@tool` Layer & Multi-Agent Orchestrator

- Define explicit, self-describing `@tool` wrappers in `src/job_match_agent/graph/tools.py`
  (`TOOL_CATALOG` + `build_agent_tools(llm_client, settings, orchestrator)`), clearly
  separating metadata/retrieval-only tools (`list_job_sources`, `search_job_offers`)
  from LLM-backed and hybrid tools (`import_cv_profile`, `match_and_rank_jobs`,
  `compare_cv_to_offer`, `draft_application`, `analyze_skill_gaps`,
  `research_company`, `check_cv_ats`).
- Expose multi-turn interactive conversation via `MainOrchestrator` (wiring
  `RouterAgent`, 3 allowlisted `ReActAgent` subgraphs, and direct
  `MatchingWorkflow` / `ApplicationWorkflow` subgraphs) in
  `src/job_match_agent/graph/main_graph.py` using `StateGraph`, `ToolNode`,
  `tools_condition`, `InMemorySaver`, and an Ollama-safe fallback when
  `bind_tools` is unsupported.

## 5. Offline Testing & Visualization

- Inject deterministic fakes implementing `SupportsJsonCompletion` or mock
  `BaseChatModel` instances—unit tests must never require live API calls.
- Use a unique `thread_id` per test run when `InMemorySaver` is active.
- Expose `render_mermaid(include_worker=...)` via `get_graph().draw_mermaid()`.
