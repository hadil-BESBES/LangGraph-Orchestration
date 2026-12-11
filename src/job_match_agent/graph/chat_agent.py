"""Interactive conversational LangGraph agent backed by ToolNode."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from job_match_agent.graph.tools import TOOL_CATALOG, build_agent_tools
from job_match_agent.llm_client import (
    LangChainOpenAIClient,
    SupportsJsonCompletion,
    _extract_message_text,
)
from job_match_agent.models import ChatTurnResult, LLMSettings

_FRIENDLY_TOOL_LABELS: dict[str, str] = {
    "list_job_sources": "List available job sources",
    "search_job_offers": "Search job offers from available sources",
    "import_cv_profile": "Parse your CV PDF into a validated CandidateProfile",
    "match_and_rank_jobs": "Match and rank jobs",
    "compare_cv_to_offer": "Compare your CV to an offer",
    "draft_application": (
        "Draft a tailored cover letter, recruiter email, and LinkedIn message"
    ),
    "analyze_skill_gaps": (
        "Analyze skill gaps, suggest CV improvements, and build an upskilling roadmap"
    ),
    "research_company": ("Research a company (products, tech stack, and recent news)"),
    "check_cv_ats": ("Check if your CV is ATS-compatible (score % and concrete fixes)"),
    "get_workflow_diagram": "Show the workflow diagram",
}

_SYSTEM_PROMPT = (
    "You are an interactive AI job-search assistant powered by a LangGraph "
    "orchestration engine. Use the available tools whenever the user asks to list "
    "job boards, search offers, parse a CV PDF, check CV ATS compatibility, "
    "match/rank jobs, compare a CV to a single offer, draft a cover letter or "
    "outreach message, analyze skill gaps or tailor a CV, research a hiring "
    "company, or inspect the workflow diagram. Be concise, accurate, and never "
    "invent scores or job listings that were not returned by a tool."
)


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


class JobMatchChatAgent:
    """Conversational LangGraph ReAct-style agent with ``ToolNode`` and memory.

    Attributes:
        tools (list[BaseTool]): Registered LangChain tools exposed to the agent.
    """

    def __init__(
        self,
        settings: LLMSettings | None = None,
        llm_client: SupportsJsonCompletion | None = None,
        chat_model: BaseChatModel | None = None,
        tools: Sequence[BaseTool] | None = None,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
    ) -> None:
        """Initialize and compile the interactive conversational LangGraph agent.

        Args:
            settings: Runtime LLM endpoint configuration (defaults to env).
            llm_client: Optional ``SupportsJsonCompletion`` client used by tools.
            chat_model: Optional pre-configured ``BaseChatModel`` for testing.
            tools: Optional custom sequence of ``BaseTool`` instances.
            checkpointer: Optional LangGraph checkpointer (defaults to
                ``InMemorySaver``).
        """
        self._settings = settings or LLMSettings.from_env()
        self._llm_client = llm_client or LangChainOpenAIClient(settings=self._settings)
        self.tools: list[BaseTool] = (
            list(tools)
            if tools is not None
            else build_agent_tools(
                llm_client=self._llm_client,
                settings=self._settings,
            )
        )
        self._chat_model: BaseChatModel = chat_model or ChatOpenAI(
            base_url=self._settings.base_url,
            api_key=self._settings.api_key,
            model=self._settings.model,
            temperature=self._settings.temperature,
            timeout=120.0,
        )
        self._checkpointer: BaseCheckpointSaver[Any] = (
            checkpointer if checkpointer is not None else InMemorySaver()
        )
        self._graph = self._compile_graph()

    def _invoke_model(self, messages: list[BaseMessage]) -> BaseMessage:
        """Invoke the chat model with tool binding and an Ollama-safe fallback.

        Args:
            messages: Conversation messages including system prompt and history.

        Returns:
            Assistant response message from the underlying chat model.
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
            capability_summary = "\n".join(
                f"- {t.name}: {t.description}" for t in TOOL_CATALOG
            )
            fallback_messages: list[BaseMessage] = [
                SystemMessage(
                    content=(
                        f"{_SYSTEM_PROMPT}\n\n"
                        "Native tool calling is unavailable on this model. "
                        "Advise the user using these available CLI/MCP capabilities:\n"
                        f"{capability_summary}"
                    )
                ),
                *messages[1:],
            ]
            return self._chat_model.invoke(fallback_messages)

    def _compile_graph(self) -> Any:
        """Build and compile the ``MessagesState`` tool-calling graph.

        Returns:
            Compiled LangGraph conversational workflow with checkpointing.
        """

        def call_agent(state: MessagesState) -> dict[str, list[BaseMessage]]:
            """Invoke the model on current conversation messages.

            Args:
                state: Current ``MessagesState`` holding thread history.

            Returns:
                State update appending the model's ``AIMessage``.
            """
            full_messages: list[BaseMessage] = [
                SystemMessage(content=_SYSTEM_PROMPT),
                *state["messages"],
            ]
            response = self._invoke_model(full_messages)
            return {"messages": [response]}

        builder = StateGraph(MessagesState)
        builder.add_node("agent", call_agent)
        builder.add_node("tools", ToolNode(self.tools))

        builder.add_edge(START, "agent")
        builder.add_conditional_edges("agent", tools_condition)
        builder.add_edge("tools", "agent")

        return builder.compile(checkpointer=self._checkpointer)

    def chat(self, message: str, thread_id: str = "default") -> ChatTurnResult:
        """Send a user message and execute any required tool calls.

        Args:
            message: User prompt or question for the job-match agent.
            thread_id: Checkpoint thread identifier preserving multi-turn memory.

        Returns:
            A ``ChatTurnResult`` containing the assistant reply, invoked tool
            names, and ``thread_id``.
        """
        config = {"configurable": {"thread_id": thread_id}}
        final_state = self._graph.invoke(
            {"messages": [HumanMessage(content=message)]},
            config=config,
        )
        messages: Sequence[BaseMessage] = final_state.get("messages", [])
        reply, tool_calls_made = _extract_turn_details(messages)
        return ChatTurnResult(
            reply=reply,
            tool_calls_made=tool_calls_made,
            thread_id=thread_id,
        )

    def build_greeting(self) -> str:
        """Build the startup greeting listing all available tool capabilities.

        Returns:
            Formatted greeting introducing the agent, its tools, and a prompt.
        """
        by_name = {
            descriptor.name: descriptor.description for descriptor in TOOL_CATALOG
        }
        capabilities: list[str] = []
        for tool in self.tools:
            label = (
                _FRIENDLY_TOOL_LABELS.get(tool.name)
                or by_name.get(tool.name)
                or tool.description.strip()
            )
            capabilities.append(f"- {label}")
        lines = [
            "Hello! How can I help you today? I can:",
            *capabilities,
            "",
            "Where do you want to start?",
        ]
        return "\n".join(lines)

    def render_mermaid(self) -> str:
        """Render the conversational ``ToolNode`` graph as a Mermaid flowchart.

        Returns:
            Mermaid diagram definition string.
        """
        return str(self._graph.get_graph().draw_mermaid())
