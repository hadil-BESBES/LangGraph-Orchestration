"""Scoping agent + 4 specialized executor agents LangGraph orchestration."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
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

from job_match_agent.graph.tools import TOOL_CATALOG, build_agent_tools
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
        role="agent_cv",
        display_name="CV Agent",
        scope=(
            "CV PDF parsing, ATS compatibility auditing (0-100%), CV bullet "
            "tailoring, and upskilling roadmap generation."
        ),
        actions=(
            "parse_cv_pdf_to_profile",
            "audit_cv_ats_compatibility",
            "analyze_skill_gaps_and_tailor_cv",
        ),
        allowed_tools=("import_cv_profile", "check_cv_ats", "analyze_skill_gaps"),
        recommended_tier="High-Precision Structured / Local RGPD",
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
    "agent_cv": "CV & ATS Analysis",
    "agent_application": "Application Drafting",
}

_MULTI_AGENT_TOOL_LABELS: dict[str, str] = {
    "list_job_sources": "List available job sources",
    "search_job_offers": "Search job offers from available sources",
    "import_cv_profile": "Parse your CV PDF into a validated CandidateProfile",
    "match_and_rank_jobs": "Match and rank fetched job offers against your profile",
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
            "2. Never invent job listings, ATS scores, or candidate credentials "
            "that were not returned by a tool.\n"
            "3. Return a concise, factual summary of the tool outputs for your "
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
        builder.add_node("tools", ToolNode(self.tools))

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
        """Build the routing prompt describing all 4 executor scopes and tools.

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
            "- Use direct_reply for greetings, help/capabilities questions, or "
            "out-of-scope topics.\n"
            "- Use clarify if critical arguments (such as CV path when needed and "
            "no sample profile is requested) are ambiguous.\n"
            "- Use delegate with 1 or more ordered tasks for actionable job-search, "
            "matching, CV/ATS, or application drafting requests."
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
    ) -> ScopingDecision:
        """Produce a validated ``ScopingDecision`` for the incoming user request.

        Args:
            user_input: Latest user message.
            history: Prior conversation history for multi-turn context.

        Returns:
            A validated ``ScopingDecision`` (falling back to ``clarify`` if JSON
            validation fails across all retries).
        """
        system_prompt = self._build_scoping_system_prompt()
        history_block = self._format_history(history)
        base_user_prompt = (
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
    """LangGraph coordinator wiring ``scoping_agent`` to 4 isolated executors.

    Attributes:
        agent_llm_settings (AgentLLMSettings): Resolved per-agent LLM settings.
        llm_clients_by_role (dict[AgentRole, SupportsJsonCompletion]): JSON
            clients mapped per agent role.
        chat_models_by_role (dict[ExecutorAgentRole, BaseChatModel]): Tool
            calling chat models mapped per executor role.
        tools (list[BaseTool]): All 9 registered job-search tools.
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
        """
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
            Compiled LangGraph orchestrating scoping, dispatch, 4 executors,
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
            decision = self.scoping_router.route(
                user_input=user_input,
                history=prior_history,
            )
            if decision.action in {"direct_reply", "clarify"}:
                return {
                    "decision_action": decision.action,
                    "decision_reasoning": decision.reasoning,
                    "pending_tasks": [],
                    "current_task_index": 0,
                    "traces": [],
                    "final_reply": decision.reply,
                    "messages": [AIMessage(content=decision.reply)],
                }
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
                context = "\n\n".join(
                    f"[{trace.agent}] {trace.reply}"
                    for trace in traces
                    if trace.reply.strip()
                )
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

            Args:
                state: Current ``MultiAgentState`` holding all executor traces.

            Returns:
                State update setting ``final_reply`` and appending the
                ``AIMessage``.
            """
            user_input = state.get("user_input", "")
            traces = list(state.get("traces") or [])
            final_reply = self.scoping_router.synthesize(
                user_input=user_input,
                traces=traces,
            )
            return {
                "final_reply": final_reply,
                "messages": [AIMessage(content=final_reply)],
            }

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

    def build_greeting(self) -> str:
        """Build the startup greeting grouped by specialized agent domain.

        Returns:
            Formatted greeting introducing the multi-agent assistant.
        """
        tools_by_name = {tool.name: tool for tool in self.tools}
        descriptions_by_name = {
            descriptor.name: descriptor.description for descriptor in TOOL_CATALOG
        }
        lines: list[str] = ["Hello! How can I help you today? I can help you with:"]
        for spec in EXECUTOR_AGENT_SPECS:
            role: ExecutorAgentRole = spec.role  # type: ignore[assignment]
            section_bullets: list[str] = []
            for tool_name in spec.allowed_tools:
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
                lines.append("")
                lines.append(f"{section_title}:")
                lines.extend(section_bullets)
        lines.extend(["", "Where do you want to start?"])
        return "\n".join(lines)

    def render_mermaid(self) -> str:
        """Render the compiled multi-agent LangGraph topology in Mermaid syntax.

        Returns:
            Mermaid flowchart definition string.
        """
        return str(self._graph.get_graph().draw_mermaid())
