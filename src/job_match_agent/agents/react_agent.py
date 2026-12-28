"""Reusable tool-calling ReAct subgraph with strict tool allowlists."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from job_match_agent.config.llm_config import AgentSpec
from job_match_agent.models import ExecutorAgentRole, ExecutorTrace
from job_match_agent.services.llm_client import _extract_message_text

_MAX_DESCRIPTION_CHARS = 180


def _compact_tool_payload(raw: Any) -> str | None:
    """Truncate bulky offer descriptions inside tool JSON for model context.

    Args:
        raw: Raw ``ToolMessage.content`` string or object.

    Returns:
        Compact JSON string if payload was trimmed, otherwise ``None``.
    """
    if not isinstance(raw, str):
        return None
    try:
        parsed = json.loads(raw)
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None

    offers = parsed.get("offers")
    if not isinstance(offers, list) or not offers:
        return None

    changed = False
    compact_offers: list[Any] = []
    for item in offers:
        if not isinstance(item, dict):
            compact_offers.append(item)
            continue
        desc = item.get("description")
        if isinstance(desc, str) and len(desc) > _MAX_DESCRIPTION_CHARS:
            trimmed = dict(item)
            trimmed["description"] = desc[:_MAX_DESCRIPTION_CHARS].rstrip() + "..."
            compact_offers.append(trimmed)
            changed = True
        else:
            compact_offers.append(item)

    if not changed:
        return None
    compact_payload = dict(parsed)
    compact_payload["offers"] = compact_offers
    return json.dumps(compact_payload, ensure_ascii=False)


def _compact_messages_for_model(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    """Build a token-light view of messages for the chat model invocation.

    Original ``ToolMessage`` instances stay untouched in graph state so
    ``extract_tool_outputs()`` captures complete artifacts for the Blackboard.

    Args:
        messages: Full message list including system prompt and tool outputs.

    Returns:
        Message list with oversized tool offer descriptions compacted.
    """
    compacted: list[BaseMessage] = []
    for msg in messages:
        if isinstance(msg, ToolMessage):
            shrunk = _compact_tool_payload(msg.content)
            if shrunk is not None:
                compacted.append(
                    ToolMessage(
                        content=shrunk,
                        tool_call_id=msg.tool_call_id,
                        name=msg.name,
                    )
                )
                continue
        compacted.append(msg)
    return compacted


def extract_tool_outputs(messages: Sequence[BaseMessage]) -> list[dict[str, Any]]:
    """Extract parsed JSON outputs from ToolMessages in the latest turn.

    Args:
        messages: Full message history returned by a ReAct subgraph.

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


def extract_turn_details(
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


class ReActAgent:
    """Isolated LangGraph ReAct agent bound strictly to its allowlisted tools.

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
        """Initialize an isolated ReAct agent with strict tool allowlist checks.

        Args:
            spec: Specialized agent specification.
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
        self._bound_model: Any | None = None
        self._system_prompt = self._build_system_prompt()
        self._graph = self._compile_graph()

    @property
    def compiled_graph(self) -> Any:
        """Expose the compiled private ``StateGraph(MessagesState)``.

        Returns:
            Compiled LangGraph tool-calling subgraph.
        """
        return self._graph

    def _build_system_prompt(self) -> str:
        """Construct a tightly scoped system prompt listing actions and tools.

        Returns:
            System instruction string constraining the agent to its scope.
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
            "4. Never re-parse a PDF when Active Profile JSON is available: "
            "pass profile_path and leave cv_path unset for search_job_offers "
            "and analyze_skill_gaps. Only pass cv_path to check_cv_ats. "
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
            "offer_url) directly to analyze_skill_gaps.\n"
            "7. Return a concise, factual summary of the tool outputs for your "
            "assigned instruction."
        )

    def _invoke_model(self, messages: list[BaseMessage]) -> BaseMessage:
        """Invoke the chat model bound to only this agent's allowed tools.

        Args:
            messages: Conversation messages including scoped system prompt.

        Returns:
            Assistant message from the underlying chat model.
        """
        compact_messages = _compact_messages_for_model(messages)
        try:
            if self._bound_model is None:
                self._bound_model = self._chat_model.bind_tools(self.tools)
            return self._bound_model.invoke(compact_messages)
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
                *compact_messages[1:],
            ]
            return self._chat_model.invoke(fallback_messages)

    def _compile_graph(self) -> Any:
        """Compile an isolated ``MessagesState`` graph for this ReAct agent.

        Returns:
            Compiled LangGraph workflow containing ``agent`` and ``tools``.
        """

        def call_executor(state: MessagesState) -> dict[str, list[BaseMessage]]:
            """Run one reasoning step within this agent's isolated graph.

            Args:
                state: Local ``MessagesState`` for the agent invocation.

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
            instruction: Focused task assigned by the router agent.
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
        reply, tool_calls_made = extract_turn_details(messages)
        tool_outputs = extract_tool_outputs(messages)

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
