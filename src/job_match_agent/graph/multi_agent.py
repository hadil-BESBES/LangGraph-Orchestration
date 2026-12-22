"""Scoping agent + 5 specialized executor agents LangGraph orchestration."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import ValidationError

from job_match_agent.cv_parser import CVProfileParser, format_profile_highlights
from job_match_agent.graph.tools import (
    TOOL_CATALOG,
    _format_draft_markdown,
    build_agent_tools,
)
from job_match_agent.llm_client import (
    LangChainOpenAIClient,
    SupportsJsonCompletion,
    _extract_message_text,
    extract_json_object,
)
from job_match_agent.models import (
    AgentLLMSettings,
    AgentRole,
    AgentSpec,
    AgentTask,
    ApplicationDraftResult,
    CandidateProfile,
    ExecutorAgentRole,
    ExecutorTrace,
    LLMSettings,
    MultiAgentTurnResult,
    ScopingAction,
    ScopingDecision,
)

SCOPING_AGENT_SPEC = AgentSpec(
    role="scoping_agent",
    display_name="Scoping Agent",
    scope=(
        "Entry gatekeeper and coordinator. Greets users, clarifies missing inputs, "
        "declines out-of-scope requests, and routes tasks to specialized executors."
    ),
    actions=(
        "greet_and_answer_general",
        "clarify_missing_inputs",
        "delegate_to_executors",
        "synthesize_multi_step_reply",
    ),
    allowed_tools=(),
    recommended_tier="Fast Router (low-latency JSON)",
)

EXECUTOR_AGENT_SPECS: tuple[AgentSpec, ...] = (
    AgentSpec(
        role="agent_discovery",
        display_name="Discovery Agent",
        scope=(
            "Job board discovery, live or local job retrieval with Stage-1 "
            "pre-ranking, and public company intelligence."
        ),
        actions=(
            "list_job_boards",
            "search_and_prerank_offers",
            "research_hiring_company",
        ),
        allowed_tools=("list_job_sources", "search_job_offers", "research_company"),
        recommended_tier="Lightweight Tool Caller",
    ),
    AgentSpec(
        role="agent_matching",
        display_name="Matching Agent",
        scope=(
            "Deep candidate-to-offer compatibility scoring, ranking, and "
            "self-critiqued offer comparisons."
        ),
        actions=(
            "match_and_rank_batch",
            "compare_cv_against_single_offer",
        ),
        allowed_tools=("match_and_rank_jobs", "compare_cv_to_offer"),
        recommended_tier="Strong Reasoning (scoring & critique)",
    ),
    AgentSpec(
        role="agent_profile",
        display_name="Profile Agent",
        scope=(
            "Candidate onboarding and CandidateProfile lifecycle: bilingual PDF "
            "CV parsing, viewing highlights anytime, and editing profile fields."
        ),
        actions=(
            "parse_cv_pdf_to_profile",
            "view_candidate_profile",
            "update_candidate_profile",
        ),
        allowed_tools=(
            "import_cv_profile",
            "get_candidate_profile",
            "update_candidate_profile",
        ),
        recommended_tier="Local RGPD / Structured JSON",
    ),
    AgentSpec(
        role="agent_cv",
        display_name="CV Agent",
        scope=(
            "CV quality and career coaching: hybrid ATS compatibility auditing "
            "(0-100%), CV bullet tailoring, and upskilling roadmap generation."
        ),
        actions=(
            "audit_cv_ats_compatibility",
            "analyze_skill_gaps_and_tailor_cv",
        ),
        allowed_tools=(
            "check_cv_ats",
            "analyze_skill_gaps",
        ),
        recommended_tier="Strong Coaching & Structured Critique",
    ),
    AgentSpec(
        role="agent_application",
        display_name="Application Agent",
        scope=(
            "Outbound application copywriting: tailored cover letters, recruiter "
            "emails, and LinkedIn outreach notes."
        ),
        actions=("draft_application_bundle",),
        allowed_tools=("draft_application",),
        recommended_tier="Strong Copywriting (outreach & letters)",
    ),
)

ALL_AGENT_SPECS: tuple[AgentSpec, ...] = (
    SCOPING_AGENT_SPEC,
    *EXECUTOR_AGENT_SPECS,
)

AGENT_SPECS_BY_ROLE: dict[AgentRole, AgentSpec] = {
    spec.role: spec for spec in ALL_AGENT_SPECS
}

_GREETING_SECTION_TITLES: dict[ExecutorAgentRole, str] = {
    "agent_discovery": "Job Discovery",
    "agent_matching": "Job Matching",
    "agent_profile": "Candidate Profile",
    "agent_cv": "CV & ATS Analysis",
    "agent_application": "Application Drafting",
}

_MULTI_AGENT_TOOL_LABELS: dict[str, str] = {
    "list_job_sources": "List available job sources",
    "search_job_offers": (
        "Browse live job offers across supported boards (5 zero-key + France "
        "Travail & Adzuna FR/EU, fast Stage-1 pre-rank, no LLM)"
    ),
    "import_cv_profile": "Parse your CV PDF into a validated CandidateProfile",
    "get_candidate_profile": "View your current CandidateProfile anytime",
    "update_candidate_profile": (
        "Update your CandidateProfile details (roles, contracts, seniority, "
        "experience, locations/mobility, skills)"
    ),
    "match_and_rank_jobs": (
        "Match & score job offers against your profile (0–100% LLM ranking & "
        "tailored pitches)"
    ),
    "compare_cv_to_offer": (
        "Match and score a proposed external job offer against your profile"
    ),
    "draft_application": (
        "Draft a tailored cover letter, recruiter email, and LinkedIn message"
    ),
    "analyze_skill_gaps": (
        "Analyze skill gaps, suggest CV improvements, and build an upskilling roadmap"
    ),
    "research_company": ("Research a company (products, tech stack, and recent news)"),
    "check_cv_ats": ("Check if your CV is ATS-compatible (score % and concrete fixes)"),
}

_CONFIRMATION_RE = re.compile(
    r"^\s*(?:confirm|confirmed|looks\s+good|yes|yep|ok|okay|oui|parfait|"
    r"correct|good|great|c['’]est\s+bon|valider|valid[ée]?|continue)\s*[!.?]*\s*$",
    re.IGNORECASE,
)
_SAFE_THREAD_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_PROFILE_ONLY_TOOLS = frozenset(
    {"import_cv_profile", "get_candidate_profile", "update_candidate_profile"}
)


def _is_confirmation_message(text: str) -> bool:
    """Return True if text is a short user confirmation of the active profile.

    Args:
        text: Raw user chat message.

    Returns:
        ``True`` when the message matches a simple English/French confirmation.
    """
    return bool(_CONFIRMATION_RE.match(text))


def _compact_profile_summary(profile: CandidateProfile) -> str:
    """Build a compact single-line summary of key CandidateProfile fields.

    Args:
        profile: Validated ``CandidateProfile`` instance.

    Returns:
        Concise summary string for session context passed to ``scoping_agent``.
    """
    roles = ", ".join(profile.target_roles or [profile.title])
    contracts = ", ".join(profile.contract_types) or "unspecified contracts"
    locations = ", ".join(profile.preferred_locations) or "unspecified location"
    mobility = f" | Mobility: {profile.mobility}" if profile.mobility else ""
    return (
        f"{profile.name} | Roles: {roles} | {contracts} | "
        f"{profile.experience_level} ({profile.years_experience} yrs) | "
        f"Locations: {locations}{mobility}"
    )


def _extract_tool_outputs(messages: Sequence[BaseMessage]) -> list[dict[str, Any]]:
    """Extract parsed JSON outputs from ToolMessages in the latest turn.

    Args:
        messages: Full message history returned by an executor graph.

    Returns:
        Ordered list of ``{"tool": name, "output": dict}`` entries for JSON
        tool payloads produced in the most recent turn.
    """
    last_human_idx = -1
    for idx, msg in enumerate(messages):
        if isinstance(msg, HumanMessage):
            last_human_idx = idx

    turn_messages = messages[last_human_idx + 1 :] if last_human_idx >= 0 else messages
    outputs: list[dict[str, Any]] = []
    for msg in turn_messages:
        if getattr(msg, "type", "") != "tool":
            continue
        tool_name = str(getattr(msg, "name", "") or "").strip()
        raw_content = getattr(msg, "content", "")
        parsed: Any = None
        if isinstance(raw_content, dict):
            parsed = raw_content
        elif isinstance(raw_content, str):
            try:
                parsed = json.loads(raw_content)
            except Exception:
                continue
        if tool_name and isinstance(parsed, dict):
            outputs.append({"tool": tool_name, "output": parsed})
    return outputs


def _extract_turn_details(
    messages: Sequence[BaseMessage],
) -> tuple[str, list[str]]:
    """Extract the final assistant reply and tool names invoked in the latest turn.

    Args:
        messages: Full thread message history returned by ``MessagesState``.

    Returns:
        A ``(reply_text, tool_calls_made)`` tuple for the most recent turn.
    """
    last_human_idx = -1
    for idx, msg in enumerate(messages):
        if isinstance(msg, HumanMessage):
            last_human_idx = idx

    turn_messages = messages[last_human_idx + 1 :] if last_human_idx >= 0 else messages
    tool_calls_made: list[str] = []
    for msg in turn_messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for call in msg.tool_calls:
                name = call.get("name")
                if isinstance(name, str) and name:
                    tool_calls_made.append(name)

    reply = ""
    for msg in reversed(turn_messages):
        if isinstance(msg, AIMessage):
            try:
                reply = _extract_message_text(msg)
                break
            except Exception:
                continue
    return reply, tool_calls_made


class MultiAgentState(TypedDict, total=False):
    """Shared state circulating across the scoping and executor nodes."""

    messages: Annotated[list[BaseMessage], add_messages]
    user_input: str
    decision_action: ScopingAction
    decision_reasoning: str
    pending_tasks: list[AgentTask]
    current_task_index: int
    traces: list[ExecutorTrace]
    final_reply: str
    thread_id: str
    active_cv_path: str
    active_profile_path: str
    profile_confirmed: bool
    active_profile_summary: str
    active_offers_path: str
    active_offers_count: int


class ScopedExecutorAgent:
    """Isolated LangGraph executor bound strictly to its allowlisted ``@tool``s.

    Attributes:
        spec (AgentSpec): Specification defining role, scope, actions, and tools.
        tools (list[BaseTool]): Hard-filtered ``BaseTool`` instances for this role.
        tool_names (tuple[str, ...]): Ordered names of bound tools.
    """

    def __init__(
        self,
        spec: AgentSpec,
        all_tools: Sequence[BaseTool],
        chat_model: BaseChatModel,
    ) -> None:
        """Initialize an isolated executor agent with strict tool allowlist checks.

        Args:
            spec: Specialized executor specification.
            all_tools: Complete pool of available tools to filter from.
            chat_model: Chat model bound exclusively to ``spec.allowed_tools``.

        Raises:
            ValueError: If ``spec.role`` is ``scoping_agent`` or if any tool
                listed in ``spec.allowed_tools`` is missing from ``all_tools``.
        """
        if spec.role == "scoping_agent":
            raise ValueError(
                "scoping_agent is a toolless router and cannot be an executor."
            )

        tools_by_name = {tool.name: tool for tool in all_tools}
        missing = [name for name in spec.allowed_tools if name not in tools_by_name]
        if missing:
            raise ValueError(
                f"Executor '{spec.role}' missing required tools: {', '.join(missing)}"
            )

        self.spec = spec
        self.tools: list[BaseTool] = [
            tools_by_name[name] for name in spec.allowed_tools
        ]
        self.tool_names: tuple[str, ...] = tuple(tool.name for tool in self.tools)
        self._chat_model = chat_model
        self._system_prompt = self._build_system_prompt()
        self._graph = self._compile_graph()

    def _build_system_prompt(self) -> str:
        """Construct a tightly scoped system prompt listing actions and tools.

        Returns:
            System instruction string constraining the executor to its scope.
        """
        actions_text = ", ".join(self.spec.actions)
        tools_text = ", ".join(self.tool_names)
        return (
            f"You are {self.spec.display_name} ({self.spec.role}), a specialized "
            f"executor agent inside Job-Search-Agent.\n"
            f"Scope: {self.spec.scope}\n"
            f"Authorized actions: {actions_text}\n"
            f"Allowed tools: {tools_text}\n\n"
            "Rules:\n"
            "1. Only call tools from your allowed tool list above.\n"
            "2. Never invent job listings, ATS scores, supported job boards "
            "(only arbeitnow, remotive, jobicy, himalayas, remoteok, "
            "francetravail, adzuna exist), "
            "or candidate credentials not returned by a tool.\n"
            "3. Execute immediately using sensible defaults for optional "
            "arguments instead of asking follow-up questions:\n"
            "   - For search_job_offers: default to live=True, sources='all', "
            "limit=5, and profile_path=<Active Profile JSON> (unless the user "
            "explicitly asked for local sample JSON).\n"
            "   - For match_and_rank_jobs: if Active Fetched Offers JSON is "
            "present and the user wants to score/rank those fetched offers, "
            "pass live=False and jobs_path=<Active Fetched Offers JSON>; "
            "otherwise default to live=True, sources='all', limit=5.\n"
            "4. Never re-parse a PDF when Active Profile JSON is available: "
            "pass profile_path and leave cv_path unset for search_job_offers, "
            "match_and_rank_jobs, compare_cv_to_offer, analyze_skill_gaps, "
            "and draft_application. Only pass cv_path to check_cv_ats. "
            "For import_cv_profile, omit output_path unless the user "
            "explicitly specified a custom destination file path (the "
            "orchestrator auto-saves to session cache) and never invent "
            "placeholder filenames.\n"
            "5. When calling update_candidate_profile, pass ONLY the fields "
            "the user explicitly asked to change, using comma-separated values "
            "for list fields (target_roles, contract_types, skills, "
            "preferred_locations, work_modes, domains, languages, interests).\n"
            "6. When Original user message contains pasted job offer text or "
            "a job URL, pass that full verbatim text as offer_text (or URL as "
            "offer_url) directly to compare_cv_to_offer, draft_application, or "
            "analyze_skill_gaps.\n"
            "7. Return a concise, factual summary of the tool outputs for your "
            "assigned instruction."
        )

    def _invoke_model(self, messages: list[BaseMessage]) -> BaseMessage:
        """Invoke the chat model bound to only this executor's allowed tools.

        Args:
            messages: Conversation messages including scoped system prompt.

        Returns:
            Assistant message from the underlying chat model.
        """
        try:
            bound_model = self._chat_model.bind_tools(self.tools)
            return bound_model.invoke(messages)
        except Exception as exc:
            msg = str(exc).lower()
            if not any(
                token in msg
                for token in (
                    "tool",
                    "function",
                    "unsupported",
                    "bad request",
                    "not implemented",
                )
            ):
                raise
            allowed_summary = "\n".join(
                f"- {tool.name}: {tool.description}" for tool in self.tools
            )
            fallback_messages: list[BaseMessage] = [
                SystemMessage(
                    content=(
                        f"{self._system_prompt}\n\n"
                        "Native tool calling is unavailable on this model. Explain "
                        "how to run your scoped tools directly via CLI/MCP:\n"
                        f"{allowed_summary}"
                    )
                ),
                *messages[1:],
            ]
            return self._chat_model.invoke(fallback_messages)

    def _compile_graph(self) -> Any:
        """Compile an isolated ``MessagesState`` graph for this executor.

        Returns:
            Compiled LangGraph workflow containing ``agent`` and ``tools``.
        """

        def call_executor(state: MessagesState) -> dict[str, list[BaseMessage]]:
            """Run one reasoning step within this executor's isolated graph.

            Args:
                state: Local ``MessagesState`` for the executor invocation.

            Returns:
                Message append dictionary containing the model response.
            """
            full_messages: list[BaseMessage] = [
                SystemMessage(content=self._system_prompt),
                *state["messages"],
            ]
            return {"messages": [self._invoke_model(full_messages)]}

        builder = StateGraph(MessagesState)
        builder.add_node("agent", call_executor)
        builder.add_node("tools", ToolNode(self.tools, handle_tool_errors=True))

        builder.add_edge(START, "agent")
        builder.add_conditional_edges("agent", tools_condition)
        builder.add_edge("tools", "agent")
        return builder.compile()

    def execute(self, instruction: str, context: str = "") -> ExecutorTrace:
        """Execute one scoped instruction and enforce tool allowlist compliance.

        Args:
            instruction: Focused task assigned by the scoping agent.
            context: Optional summary of outputs from earlier steps.

        Returns:
            An ``ExecutorTrace`` capturing the reply and tools invoked.

        Raises:
            ValueError: If any invoked tool falls outside ``self.tool_names``.
        """
        prompt = (
            f"{instruction}\n\nPrevious step outputs:\n{context}"
            if context.strip()
            else instruction
        )
        final_state = self._graph.invoke({"messages": [HumanMessage(content=prompt)]})
        messages: Sequence[BaseMessage] = final_state.get("messages", [])
        reply, tool_calls_made = _extract_turn_details(messages)
        tool_outputs = _extract_tool_outputs(messages)

        unauthorized = [name for name in tool_calls_made if name not in self.tool_names]
        if unauthorized:
            raise ValueError(
                f"Executor '{self.spec.role}' invoked unauthorized tools: "
                f"{', '.join(unauthorized)}"
            )

        executor_role: ExecutorAgentRole = self.spec.role  # type: ignore[assignment]
        return ExecutorTrace(
            agent=executor_role,
            instruction=instruction,
            reply=reply,
            tool_calls_made=tool_calls_made,
            tool_outputs=tool_outputs,
        )


class ScopingRouter:
    """Toolless scoping agent that classifies intent, clarifies, and routes tasks."""

    def __init__(
        self,
        llm_client: SupportsJsonCompletion,
        max_retries: int = 2,
    ) -> None:
        """Initialize the scoping router with an LLM client and retry budget.

        Args:
            llm_client: JSON-capable LLM client used for scoping and synthesis.
            max_retries: Maximum retry attempts when scoping JSON fails parsing.
        """
        self._llm_client = llm_client
        self._max_retries = max(1, max_retries)

    @staticmethod
    def _build_scoping_system_prompt() -> str:
        """Build the routing prompt describing all 5 executor scopes and tools.

        Returns:
            System prompt constraining the LLM to emit a ``ScopingDecision`` JSON.
        """
        executor_lines = [
            (
                f"- {spec.role} ({spec.display_name}): {spec.scope} "
                f"Actions: {', '.join(spec.actions)}. "
                f"Tools: {', '.join(spec.allowed_tools)}."
            )
            for spec in EXECUTOR_AGENT_SPECS
        ]
        executors_block = "\n".join(executor_lines)
        return (
            "You are the Scoping Agent for Job-Search-Agent. You have ZERO tools.\n"
            "Your job is to greet the user, ask clarifying questions when essential "
            "inputs are missing, decline out-of-scope requests, or delegate tasks in "
            "order to the specialized Executor Agents below:\n"
            f"{executors_block}\n\n"
            "Return ONLY a JSON object matching this schema:\n"
            "{\n"
            '  "action": "direct_reply" | "clarify" | "delegate",\n'
            '  "reply": "non-empty message when action is direct_reply or clarify",\n'
            '  "tasks": [{"agent": "<executor_role>", "instruction": "<task>"}],\n'
            '  "reasoning": "short routing explanation"\n'
            "}\n"
            "Rules:\n"
            "- Onboarding: When the user provides a PDF CV file path (even a "
            'bare path like "my_cv.pdf"), ALWAYS delegate to agent_profile to '
            "call import_cv_profile with pdf_path only, omitting output_path "
            "unless the user explicitly specifies a destination file path "
            "(the orchestrator auto-saves the JSON to the session cache).\n"
            "- View profile anytime: When the user asks to view, display, or "
            'check their CandidateProfile (e.g. "show my profile", '
            '"view candidate profile", "voir mon profil"), ALWAYS delegate to '
            "agent_profile to call get_candidate_profile on the Active Profile "
            "JSON path (or clarify if none is active yet).\n"
            "- Profile review & edits: When an active profile exists and the "
            "user asks to fix or change any field (full name, target roles, "
            "contract types like CDI/CDD/Stage/Alternance/Internship/"
            "Apprenticeship/PhD, seniority level, years of experience, skills, "
            "locations, mobility, work modes), ALWAYS delegate to "
            "agent_profile to call update_candidate_profile on the Active "
            "Profile JSON path with ONLY the requested changes.\n"
            "- Profile confirmation: When an active profile exists and the "
            'user simply confirms it (e.g. "looks good", "confirm", "yes", '
            '"oui"), use direct_reply acknowledging confirmation (the '
            "orchestrator will append the available next actions).\n"
            "- Reuse session context: Whenever Active CV PDF, Active Profile "
            "JSON, or Active Fetched Offers JSON is present in Session context, "
            "pass those exact paths in delegated task instructions so the user "
            "never repeats them. When matching/ranking previously fetched "
            "offers, instruct agent_matching to use live=False with "
            "jobs_path=<Active Fetched Offers JSON>; when directly matching "
            "live offers, instruct live=True and sources='all'.\n"
            "- Discovery vs. Matching: agent_discovery only browses or fetches "
            "raw offers (no 0-100 compatibility score or pitch). Whenever the "
            "user asks to match, score, evaluate, or rank offers against their "
            "profile, you MUST delegate a task to agent_matching (either "
            "directly with live=True and sources='all', or as a second task "
            "after agent_discovery).\n"
            "- Use direct_reply for greetings, help/capabilities questions, or "
            "out-of-scope topics.\n"
            "- Use clarify if critical arguments (such as a CV/profile path or "
            "offer) are missing and not present in Session context.\n"
            "- Use delegate with 1 or more ordered tasks for actionable "
            "job-search, matching, CV/ATS, or application drafting requests."
        )

    @staticmethod
    def _format_history(history: Sequence[BaseMessage]) -> str:
        """Serialize recent conversation messages into compact plain text.

        Args:
            history: Prior LangGraph thread messages.

        Returns:
            Compact summary of up to the last 6 messages, or ``"(none)"``.
        """
        if not history:
            return "(none)"
        lines: list[str] = []
        for msg in history[-6:]:
            role = getattr(msg, "type", "message")
            content = str(getattr(msg, "content", "")).strip()
            if content:
                lines.append(f"{role}: {content[:240]}")
        return "\n".join(lines) if lines else "(none)"

    def route(
        self,
        user_input: str,
        history: Sequence[BaseMessage] = (),
        session_context: str = "",
    ) -> ScopingDecision:
        """Produce a validated ``ScopingDecision`` for the incoming user request.

        Args:
            user_input: Latest user message.
            history: Prior conversation history for multi-turn context.
            session_context: Optional formatted session state (active CV/profile
                paths and confirmation status).

        Returns:
            A validated ``ScopingDecision`` (falling back to ``clarify`` if JSON
            validation fails across all retries).
        """
        system_prompt = self._build_scoping_system_prompt()
        history_block = self._format_history(history)
        context_prefix = (
            f"Session context:\n{session_context}\n\n"
            if session_context.strip()
            else ""
        )
        base_user_prompt = (
            f"{context_prefix}"
            f"Recent conversation history:\n{history_block}\n\n"
            f"Current user request:\n{user_input}"
        )

        last_error = ""
        for attempt in range(self._max_retries):
            prompt = base_user_prompt
            if attempt > 0 and last_error:
                prompt = (
                    f"{base_user_prompt}\n\n"
                    f"Previous JSON failed validation ({last_error}). Fix and return "
                    "a valid ScopingDecision JSON object."
                )
            try:
                raw_json = self._llm_client.complete_json(system_prompt, prompt)
                return ScopingDecision.model_validate_json(raw_json)
            except (ValidationError, Exception) as exc:
                last_error = str(exc)

        return ScopingDecision(
            action="clarify",
            reply=(
                "Could you clarify how you'd like to proceed? I can discover jobs "
                "or research companies, match/rank offers, audit CV ATS "
                "compatibility or skill gaps, or draft an application."
            ),
            reasoning=f"Fallback clarification after scoping error: {last_error}",
        )

    def synthesize(self, user_input: str, traces: Sequence[ExecutorTrace]) -> str:
        """Combine traces from one or more executors into one final response.

        Args:
            user_input: Original user prompt for the turn.
            traces: Ordered ``ExecutorTrace`` objects produced during delegation.

        Returns:
            Final natural-language response string for the user.
        """
        if not traces:
            return "No executor agents ran for this request."
        if len(traces) == 1:
            return traces[0].reply or "(no response)"

        fallback_sections = [
            f"### {AGENT_SPECS_BY_ROLE[trace.agent].display_name}\n"
            f"{trace.reply or '(no response)'}"
            for trace in traces
        ]
        fallback_text = "\n\n".join(fallback_sections)

        system_prompt = (
            "You are the Scoping Agent synthesizing results from specialized "
            "executor agents into one cohesive, accurate response. Never invent "
            "facts not present in the executor traces. Return ONLY JSON: "
            '{"reply": "<synthesized markdown response>"}.'
        )
        serialized_traces = json.dumps(
            [trace.model_dump() for trace in traces],
            indent=2,
            ensure_ascii=False,
        )
        user_prompt = (
            f"User request: {user_input}\n\n" f"Executor traces:\n{serialized_traces}"
        )
        try:
            raw_json = self._llm_client.complete_json(system_prompt, user_prompt)
            extracted = json.loads(extract_json_object(raw_json))
            reply = str(extracted.get("reply", "")).strip()
            return reply or fallback_text
        except Exception:
            return fallback_text


class MultiAgentOrchestrator:
    """LangGraph coordinator wiring ``scoping_agent`` to 5 isolated executors.

    Attributes:
        agent_llm_settings (AgentLLMSettings): Resolved per-agent LLM settings.
        llm_clients_by_role (dict[AgentRole, SupportsJsonCompletion]): JSON
            clients mapped per agent role.
        chat_models_by_role (dict[ExecutorAgentRole, BaseChatModel]): Tool
            calling chat models mapped per executor role.
        tools (list[BaseTool]): All 11 registered job-search tools.
        scoping_router (ScopingRouter): Toolless scoping and synthesis router.
        executors (dict[ExecutorAgentRole, ScopedExecutorAgent]): Map from each
            executor role to its tool-restricted agent instance.
    """

    def __init__(
        self,
        settings: LLMSettings | None = None,
        llm_client: SupportsJsonCompletion | None = None,
        chat_model: BaseChatModel | None = None,
        tools: Sequence[BaseTool] | None = None,
        scoping_router: ScopingRouter | None = None,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        agent_llm_settings: AgentLLMSettings | None = None,
        llm_clients_by_role: Mapping[AgentRole, SupportsJsonCompletion] | None = None,
        chat_models_by_role: Mapping[ExecutorAgentRole, BaseChatModel] | None = None,
        profile_cache_dir: Path | None = None,
    ) -> None:
        """Initialize the multi-agent orchestrator and compile its LangGraph.

        Args:
            settings: Global fallback LLM endpoint settings (defaults to env).
            llm_client: Optional shared ``SupportsJsonCompletion`` override.
            chat_model: Optional shared ``BaseChatModel`` override for testing.
            tools: Optional custom pool of ``BaseTool`` instances.
            scoping_router: Optional pre-configured ``ScopingRouter`` instance.
            checkpointer: Optional LangGraph checkpointer (defaults to
                ``InMemorySaver``).
            agent_llm_settings: Optional resolved per-agent LLM settings.
            llm_clients_by_role: Optional per-role ``SupportsJsonCompletion`` map.
            chat_models_by_role: Optional per-executor ``BaseChatModel`` map.
            profile_cache_dir: Optional directory for auto-saved session
                ``CandidateProfile`` JSON files (defaults to ``.cache``).
        """
        self._profile_cache_dir = profile_cache_dir or Path(".cache")
        self.agent_llm_settings = agent_llm_settings or (
            AgentLLMSettings.from_default(settings)
            if settings is not None
            else AgentLLMSettings.from_env()
        )
        self._settings = settings or self.agent_llm_settings.default

        explicit_json_clients = dict(llm_clients_by_role or {})
        self.llm_clients_by_role: dict[AgentRole, SupportsJsonCompletion] = {}
        for spec in ALL_AGENT_SPECS:
            role: AgentRole = spec.role
            if role in explicit_json_clients:
                self.llm_clients_by_role[role] = explicit_json_clients[role]
            elif llm_client is not None:
                self.llm_clients_by_role[role] = llm_client
            else:
                self.llm_clients_by_role[role] = LangChainOpenAIClient(
                    settings=self.agent_llm_settings.for_role(role)
                )

        self._llm_client = self.llm_clients_by_role["scoping_agent"]
        self.tools: list[BaseTool] = (
            list(tools)
            if tools is not None
            else build_agent_tools(
                llm_client=self._llm_client,
                settings=self._settings,
                llm_clients_by_role=self.llm_clients_by_role,
                agent_llm_settings=self.agent_llm_settings,
            )
        )

        explicit_chat_models = dict(chat_models_by_role or {})
        self.chat_models_by_role: dict[ExecutorAgentRole, BaseChatModel] = {}
        for spec in EXECUTOR_AGENT_SPECS:
            exec_role: ExecutorAgentRole = spec.role  # type: ignore[assignment]
            if exec_role in explicit_chat_models:
                self.chat_models_by_role[exec_role] = explicit_chat_models[exec_role]
            elif chat_model is not None:
                self.chat_models_by_role[exec_role] = chat_model
            else:
                role_settings = self.agent_llm_settings.for_role(exec_role)
                self.chat_models_by_role[exec_role] = ChatOpenAI(
                    base_url=role_settings.base_url,
                    api_key=role_settings.api_key,
                    model=role_settings.model,
                    temperature=role_settings.temperature,
                    timeout=120.0,
                )

        self._chat_model = self.chat_models_by_role["agent_discovery"]
        self.scoping_router = scoping_router or ScopingRouter(
            llm_client=self.llm_clients_by_role["scoping_agent"]
        )
        self.executors: dict[ExecutorAgentRole, ScopedExecutorAgent] = {
            spec.role: ScopedExecutorAgent(  # type: ignore[misc]
                spec=spec,
                all_tools=self.tools,
                chat_model=self.chat_models_by_role[spec.role],  # type: ignore[index]
            )
            for spec in EXECUTOR_AGENT_SPECS
        }
        self._checkpointer: BaseCheckpointSaver[Any] = (
            checkpointer if checkpointer is not None else InMemorySaver()
        )
        self._graph = self._compile_graph()

    def _compile_graph(self) -> Any:
        """Build and compile the multi-agent ``StateGraph(MultiAgentState)``.

        Returns:
            Compiled LangGraph orchestrating scoping, dispatch, 5 executors,
            and response synthesis.
        """

        def scoping_node(state: MultiAgentState) -> dict[str, Any]:
            """Classify the user request and produce a routing plan.

            Args:
                state: Current ``MultiAgentState`` containing user input and
                    conversation history.

            Returns:
                Partial state update with routing decision or direct reply.
            """
            user_input = state.get("user_input", "")
            history = list(state.get("messages") or [])
            prior_history = history[:-1] if history else []
            active_cv_path = str(state.get("active_cv_path") or "")
            active_profile_path = str(state.get("active_profile_path") or "")
            active_offers_path = str(state.get("active_offers_path") or "")
            active_offers_count = int(state.get("active_offers_count") or 0)
            profile_confirmed = bool(state.get("profile_confirmed", False))
            profile_summary = str(state.get("active_profile_summary") or "")

            offers_context = (
                f"{active_offers_path} ({active_offers_count} offers)"
                if active_offers_path
                else "(none)"
            )
            session_context = "\n".join(
                [
                    f"- Active CV PDF: {active_cv_path or '(none)'}",
                    f"- Active Profile JSON: {active_profile_path or '(none)'}",
                    f"- Active Fetched Offers JSON: {offers_context}",
                    f"- Profile Confirmed: {'yes' if profile_confirmed else 'no'}",
                    f"- Candidate Highlights: {profile_summary or '(none)'}",
                ]
            )
            decision = self.scoping_router.route(
                user_input=user_input,
                history=prior_history,
                session_context=session_context,
            )
            if decision.action in {"direct_reply", "clarify"}:
                final_reply = decision.reply
                updates: dict[str, Any] = {
                    "decision_action": decision.action,
                    "decision_reasoning": decision.reasoning,
                    "pending_tasks": [],
                    "current_task_index": 0,
                    "traces": [],
                }
                if (
                    decision.action == "direct_reply"
                    and active_profile_path
                    and not profile_confirmed
                    and _is_confirmation_message(user_input)
                ):
                    updates["profile_confirmed"] = True
                    menu = self.build_actions_menu()
                    final_reply = (
                        "Change confirmed. I have updated your profile with the "
                        "latest details. How can I help you next?\n"
                        "Would you like to search for jobs, or perhaps refine "
                        "your CV?\n\n"
                        f"{menu}"
                    )
                updates["final_reply"] = final_reply
                updates["messages"] = [AIMessage(content=final_reply)]
                return updates

            return {
                "decision_action": "delegate",
                "decision_reasoning": decision.reasoning,
                "pending_tasks": list(decision.tasks),
                "current_task_index": 0,
                "traces": [],
                "final_reply": "",
            }

        def dispatch_node(state: MultiAgentState) -> dict[str, Any]:
            """Pass state unchanged before conditional routing picks the next step.

            Args:
                state: Current ``MultiAgentState``.

            Returns:
                Empty state update dictionary.
            """
            del state
            return {}

        def _make_executor_node(role: ExecutorAgentRole) -> Any:
            def executor_node(state: MultiAgentState) -> dict[str, Any]:
                tasks = list(state.get("pending_tasks") or [])
                idx = int(state.get("current_task_index", 0))
                task = tasks[idx]
                traces = list(state.get("traces") or [])
                context_parts: list[str] = []
                active_cv = str(state.get("active_cv_path") or "")
                active_profile = str(state.get("active_profile_path") or "")
                active_offers = str(state.get("active_offers_path") or "")
                active_offers_count = int(state.get("active_offers_count") or 0)
                include_cv = bool(
                    active_cv
                    and (role in {"agent_profile", "agent_cv"} or not active_profile)
                )
                include_offers = bool(
                    active_offers and role in {"agent_matching", "agent_cv"}
                )
                if include_cv or active_profile or include_offers:
                    session_lines = ["Active session context:"]
                    if include_cv:
                        session_lines.append(f"- Active CV PDF: {active_cv}")
                    if active_profile:
                        session_lines.append(f"- Active Profile JSON: {active_profile}")
                    if include_offers:
                        session_lines.append(
                            f"- Active Fetched Offers JSON: {active_offers} "
                            f"({active_offers_count} offers)"
                        )
                    context_parts.append("\n".join(session_lines))
                prior_replies = "\n\n".join(
                    f"[{trace.agent}] {trace.reply}"
                    for trace in traces
                    if trace.reply.strip()
                )
                if prior_replies:
                    context_parts.append(prior_replies)
                raw_user_input = str(state.get("user_input") or "").strip()
                if raw_user_input:
                    context_parts.append(f"Original user message:\n{raw_user_input}")
                context = "\n\n".join(context_parts)
                trace = self.executors[role].execute(
                    instruction=task.instruction,
                    context=context,
                )
                return {
                    "traces": [*traces, trace],
                    "current_task_index": idx + 1,
                }

            return executor_node

        def synthesize_node(state: MultiAgentState) -> dict[str, Any]:
            """Combine completed executor traces into one final reply.

            Updates persisted session profile state when ``import_cv_profile``
            or ``update_candidate_profile`` ran, and renders deterministic
            CandidateProfile highlights cards when profile tools executed.

            Args:
                state: Current ``MultiAgentState`` holding all executor traces.

            Returns:
                State update setting ``final_reply``, appending the
                ``AIMessage``, and persisting any active profile metadata.
            """
            user_input = state.get("user_input", "")
            traces = list(state.get("traces") or [])
            thread_id = str(state.get("thread_id") or "default")
            profile_confirmed = bool(state.get("profile_confirmed", False))
            active_profile_path = str(state.get("active_profile_path") or "")

            final_reply = self.scoping_router.synthesize(
                user_input=user_input,
                traces=traces,
            )
            state_updates: dict[str, Any] = {}

            tool_events = [event for trace in traces for event in trace.tool_outputs]
            invoked_tools = {
                tool_name for trace in traces for tool_name in trace.tool_calls_made
            }
            if (
                active_profile_path
                and not profile_confirmed
                and any(t not in _PROFILE_ONLY_TOOLS for t in invoked_tools)
            ):
                profile_confirmed = True
                state_updates["profile_confirmed"] = True

            profile_block = ""
            imported_events = [
                e for e in tool_events if e.get("tool") == "import_cv_profile"
            ]
            updated_events = [
                e for e in tool_events if e.get("tool") == "update_candidate_profile"
            ]
            viewed_events = [
                e for e in tool_events if e.get("tool") == "get_candidate_profile"
            ]
            search_events = [
                e for e in tool_events if e.get("tool") == "search_job_offers"
            ]
            if search_events:
                search_payload = search_events[-1].get("output") or {}
                raw_offers = search_payload.get("offers")
                if isinstance(raw_offers, list) and raw_offers:
                    offers_dest = self._default_offers_path(thread_id)
                    offers_dest.parent.mkdir(parents=True, exist_ok=True)
                    offers_dest.write_text(
                        json.dumps(raw_offers, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                    state_updates["active_offers_path"] = str(offers_dest)
                    state_updates["active_offers_count"] = len(raw_offers)

            if imported_events:
                payload = imported_events[-1].get("output") or {}
                raw_profile = payload.get("profile")
                if isinstance(raw_profile, dict):
                    profile = CandidateProfile.model_validate(raw_profile)
                    saved_to = str(payload.get("saved_to") or "")
                    if not saved_to:
                        dest = self._default_profile_path(thread_id)
                        CVProfileParser(
                            llm_client=self.llm_clients_by_role["agent_profile"]
                        ).save_profile_json(profile, dest)
                        saved_to = str(dest)
                    cv_path = str(payload.get("cv_path") or "")
                    if cv_path:
                        state_updates["active_cv_path"] = cv_path
                    state_updates["active_profile_path"] = saved_to
                    state_updates["profile_confirmed"] = False
                    state_updates["active_profile_summary"] = _compact_profile_summary(
                        profile
                    )
                    highlights = format_profile_highlights(profile, saved_to=saved_to)
                    profile_block = (
                        f"{highlights}\n\n"
                        "Does everything look accurate?\n"
                        "- Tell me anything you'd like to correct (for example: "
                        "seniority, years of experience, contracts like CDI/CDD/"
                        "Stage/Alternance/Internship/Apprenticeship/PhD, target "
                        "roles, locations/mobility, work modes, or skills).\n"
                        '- Or reply "confirm" to see available next actions.'
                    )
            elif updated_events:
                payload = updated_events[-1].get("output") or {}
                raw_profile = payload.get("profile")
                if isinstance(raw_profile, dict):
                    profile = CandidateProfile.model_validate(raw_profile)
                    saved_to = str(
                        payload.get("profile_path") or active_profile_path or ""
                    )
                    if saved_to:
                        state_updates["active_profile_path"] = saved_to
                    state_updates["active_profile_summary"] = _compact_profile_summary(
                        profile
                    )
                    highlights = format_profile_highlights(
                        profile,
                        saved_to=saved_to or None,
                    )
                    footer = (
                        "Updated! Anything else to fix, or what would you like "
                        "to do next?"
                        if profile_confirmed
                        else (
                            "Updated! Anything else to fix, or reply "
                            '"confirm" to see available next actions?'
                        )
                    )
                    profile_block = f"{highlights}\n\n{footer}"
            elif viewed_events:
                payload = viewed_events[-1].get("output") or {}
                raw_profile = payload.get("profile")
                if isinstance(raw_profile, dict):
                    profile = CandidateProfile.model_validate(raw_profile)
                    saved_to = str(
                        payload.get("profile_path") or active_profile_path or ""
                    )
                    profile_block = format_profile_highlights(
                        profile,
                        saved_to=saved_to or None,
                    )

            if profile_block:
                if len(traces) == 1:
                    final_reply = profile_block
                else:
                    final_reply = f"{final_reply}\n\n{profile_block}"

            draft_events = [
                e for e in tool_events if e.get("tool") == "draft_application"
            ]
            if draft_events:
                draft_payload = draft_events[-1].get("output") or {}
                raw_draft = draft_payload.get("draft")
                if isinstance(raw_draft, dict):
                    draft_result = ApplicationDraftResult.model_validate(raw_draft)
                    formatted_md = _format_draft_markdown(draft_result)
                    saved_to = str(draft_payload.get("saved_to") or "")
                    if not saved_to:
                        dest = self._default_draft_path(thread_id)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_text(formatted_md, encoding="utf-8")
                        saved_to = str(dest)
                    draft_block = (
                        f"{formatted_md.rstrip()}\n\nSaved draft to: {saved_to}"
                    )
                    if len(traces) == 1 and not profile_block:
                        final_reply = draft_block
                    else:
                        final_reply = f"{final_reply}\n\n{draft_block}"

            state_updates["final_reply"] = final_reply
            state_updates["messages"] = [AIMessage(content=final_reply)]
            return state_updates

        def route_after_scoping(state: MultiAgentState) -> str:
            """Route direct/clarify outcomes to END and delegations to dispatch.

            Args:
                state: Current ``MultiAgentState``.

            Returns:
                Next node identifier (``"dispatch_task"`` or ``"end"``).
            """
            if state.get("decision_action") == "delegate":
                return "dispatch_task"
            return "end"

        def route_after_dispatch(state: MultiAgentState) -> str:
            """Route to the current executor agent or finalize synthesis.

            Args:
                state: Current ``MultiAgentState``.

            Returns:
                Next executor role or ``"synthesize_response"`` when all tasks
                finish.
            """
            tasks = list(state.get("pending_tasks") or [])
            idx = int(state.get("current_task_index", 0))
            if idx < len(tasks):
                return tasks[idx].agent
            return "synthesize_response"

        builder = StateGraph(MultiAgentState)
        builder.add_node("scoping_agent", scoping_node)
        builder.add_node("dispatch_task", dispatch_node)
        for spec in EXECUTOR_AGENT_SPECS:
            role: ExecutorAgentRole = spec.role  # type: ignore[assignment]
            builder.add_node(role, _make_executor_node(role))
        builder.add_node("synthesize_response", synthesize_node)

        builder.add_edge(START, "scoping_agent")
        builder.add_conditional_edges(
            "scoping_agent",
            route_after_scoping,
            {"dispatch_task": "dispatch_task", "end": END},
        )
        builder.add_conditional_edges(
            "dispatch_task",
            route_after_dispatch,
            {
                "agent_discovery": "agent_discovery",
                "agent_matching": "agent_matching",
                "agent_profile": "agent_profile",
                "agent_cv": "agent_cv",
                "agent_application": "agent_application",
                "synthesize_response": "synthesize_response",
            },
        )
        for spec in EXECUTOR_AGENT_SPECS:
            builder.add_edge(spec.role, "dispatch_task")
        builder.add_edge("synthesize_response", END)

        return builder.compile(checkpointer=self._checkpointer)

    def chat(self, message: str, thread_id: str = "default") -> MultiAgentTurnResult:
        """Process one user turn through the scoping and executor graph.

        Args:
            message: User prompt or question for the multi-agent system.
            thread_id: Checkpoint thread ID preserving multi-turn memory.

        Returns:
            A ``MultiAgentTurnResult`` containing routing metadata, executor
            traces, invoked tools, and the final reply.
        """
        config = {"configurable": {"thread_id": thread_id}}
        final_state = self._graph.invoke(
            {
                "messages": [HumanMessage(content=message)],
                "user_input": message,
                "thread_id": thread_id,
                "pending_tasks": [],
                "current_task_index": 0,
                "traces": [],
                "final_reply": "",
            },
            config=config,
        )
        traces = list(final_state.get("traces") or [])
        agents_invoked = [trace.agent for trace in traces]
        tool_calls_made = [
            tool_name for trace in traces for tool_name in trace.tool_calls_made
        ]
        action: ScopingAction = final_state.get("decision_action", "direct_reply")
        reply = str(final_state.get("final_reply", ""))
        return MultiAgentTurnResult(
            action=action,
            reply=reply,
            agents_invoked=agents_invoked,
            tool_calls_made=tool_calls_made,
            traces=traces,
            thread_id=thread_id,
        )

    def _default_profile_path(self, thread_id: str) -> Path:
        """Compute the default local JSON path for a chat thread's profile.

        Args:
            thread_id: Checkpoint thread identifier.

        Returns:
            Gitignored local JSON path inside ``self._profile_cache_dir``.
        """
        safe_id = _SAFE_THREAD_ID_RE.sub("_", thread_id).strip("_") or "default"
        return self._profile_cache_dir / f"profile_{safe_id}.local.json"

    def _default_offers_path(self, thread_id: str) -> Path:
        """Compute the default local JSON path for a thread's fetched offers.

        Args:
            thread_id: Checkpoint thread identifier.

        Returns:
            Gitignored local JSON path inside ``self._profile_cache_dir``.
        """
        safe_id = _SAFE_THREAD_ID_RE.sub("_", thread_id).strip("_") or "default"
        return self._profile_cache_dir / f"offers_{safe_id}.local.json"

    def _default_draft_path(self, thread_id: str) -> Path:
        """Compute the default local Markdown path for a thread's latest draft.

        Args:
            thread_id: Checkpoint thread identifier.

        Returns:
            Gitignored local Markdown path inside ``self._profile_cache_dir``.
        """
        safe_id = _SAFE_THREAD_ID_RE.sub("_", thread_id).strip("_") or "default"
        return self._profile_cache_dir / f"draft_{safe_id}.md"

    def build_greeting(self) -> str:
        """Build the CV-first startup greeting for interactive chat.

        Returns:
            Concise onboarding greeting asking for the candidate's PDF CV path.
        """
        return (
            "Hello! I'm Job-Search-Agent, your AI job-search assistant.\n\n"
            "Let's start by providing the path to your PDF CV file "
            "(for example: my_cv.pdf) so I can parse it and extract your "
            "CandidateProfile.\n\n"
            "(Or tell me directly if you'd rather search job offers, research "
            "a company, or use a sample profile first.)"
        )

    def build_actions_menu(self) -> str:
        """Build the grouped post-onboarding actions menu.

        Returns:
            Formatted menu listing available capabilities across all agents
            (omitting initial CV import since the profile is already ready).
        """
        tools_by_name = {tool.name: tool for tool in self.tools}
        descriptions_by_name = {
            descriptor.name: descriptor.description for descriptor in TOOL_CATALOG
        }
        lines: list[str] = []
        for spec in EXECUTOR_AGENT_SPECS:
            role: ExecutorAgentRole = spec.role  # type: ignore[assignment]
            section_bullets: list[str] = []
            for tool_name in spec.allowed_tools:
                if tool_name == "import_cv_profile":
                    continue
                if tool_name not in tools_by_name:
                    continue
                label = (
                    _MULTI_AGENT_TOOL_LABELS.get(tool_name)
                    or descriptions_by_name.get(tool_name)
                    or tools_by_name[tool_name].description.strip()
                )
                section_bullets.append(f"- {label}")
            if section_bullets:
                section_title = _GREETING_SECTION_TITLES.get(role, spec.display_name)
                if lines:
                    lines.append("")
                lines.append(f"{section_title}:")
                lines.extend(section_bullets)
        return "\n".join(lines)

    def render_mermaid(self) -> str:
        """Render the compiled multi-agent LangGraph topology in Mermaid syntax.

        Returns:
            Mermaid flowchart definition string.
        """
        return str(self._graph.get_graph().draw_mermaid())
