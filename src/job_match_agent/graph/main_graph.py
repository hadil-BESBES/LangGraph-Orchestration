"""The single top-level LangGraph orchestrator composing all 5 subgraphs."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from job_match_agent.agents.application_workflow import (
    ApplicationWorkflow,
    format_draft_markdown,
)
from job_match_agent.agents.cv_agent import build_cv_agent
from job_match_agent.agents.discovery_agent import (
    build_discovery_agent,
    format_redacted_discovery_context,
)
from job_match_agent.agents.matching_workflow import MatchingWorkflow
from job_match_agent.agents.profile_agent import (
    build_profile_agent,
    compact_profile_summary,
)
from job_match_agent.agents.react_agent import ReActAgent
from job_match_agent.agents.router_agent import (
    RouterAgent,
    enforce_task_prerequisites,
)
from job_match_agent.config.agent_registry import (
    ALL_AGENT_SPECS,
    EXECUTOR_AGENT_SPECS,
    GREETING_SECTION_TITLES,
    TOOL_MENU_LABELS,
)
from job_match_agent.config.llm_config import (
    AgentLLMSettings,
    AgentRole,
    ExecutorAgentRole,
    LLMSettings,
    ScopingAction,
)
from job_match_agent.graph.state import ChatBlackboardState
from job_match_agent.graph.tools import TOOL_CATALOG, build_agent_tools
from job_match_agent.models import (
    ApplicationDraftResult,
    ATSCompatibilityReport,
    CandidateProfile,
    ExecutorTrace,
    JobOffer,
    MultiAgentTurnResult,
)
from job_match_agent.services.cv_parser import (
    CVProfileParser,
    format_profile_highlights,
)
from job_match_agent.services.llm_client import (
    LangChainOpenAIClient,
    SupportsJsonCompletion,
)

_CONFIRMATION_RE = re.compile(
    r"^\s*(?:confirm|confirmed|looks\s+good|yes|yep|ok|okay|oui|parfait|"
    r"correct|good|great|c['’]est\s+bon|valider|valid[ée]?|continue)\s*[!.?]*\s*$",
    re.IGNORECASE,
)
_SAFE_THREAD_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_PROFILE_ONLY_TOOLS = frozenset(
    {"import_cv_profile", "get_candidate_profile", "update_candidate_profile"}
)
_REACT_ROLES: tuple[ExecutorAgentRole, ...] = (
    "agent_profile",
    "agent_discovery",
    "agent_cv",
)
_MAX_STEPS = 8


def _is_confirmation_message(text: str) -> bool:
    """Return True if text is a short user confirmation of the active profile.

    Args:
        text: Raw user chat message.

    Returns:
        ``True`` when the message matches a simple English/French confirmation.
    """
    return bool(_CONFIRMATION_RE.match(text))


class MainOrchestrator:
    """THE single top-level LangGraph graph wiring router + 5 specialist subgraphs.

    - ReAct subgraphs (``agent_profile``, ``agent_discovery``, ``agent_cv``):
      isolated tool-calling agents in ``self.executors``.
    - Deterministic workflow subgraphs (``agent_matching``, ``agent_application``):
      invoked directly in ``self.workflows`` with **0 ReAct wrapper LLM calls**.

    Attributes:
        agent_llm_settings (AgentLLMSettings): Resolved per-agent LLM settings.
        llm_clients_by_role (dict[AgentRole, SupportsJsonCompletion]): JSON
            clients mapped per agent role.
        chat_models_by_role (dict[ExecutorAgentRole, BaseChatModel]): Tool
            calling chat models mapped per ReAct executor role.
        tools (list[BaseTool]): All 11 registered job-search tools.
        router_agent (RouterAgent): Toolless router and reply synthesizer.
        executors (dict[ExecutorAgentRole, ReActAgent]): Map of the 3 ReAct
            subgraphs (``profile``, ``discovery``, ``cv``).
        workflows (dict[ExecutorAgentRole, MatchingWorkflow | ApplicationWorkflow]):
            Map of the 2 deterministic workflow subgraphs.
    """

    def __init__(
        self,
        settings: LLMSettings | None = None,
        llm_client: SupportsJsonCompletion | None = None,
        chat_model: BaseChatModel | None = None,
        tools: Sequence[BaseTool] | None = None,
        scoping_router: RouterAgent | None = None,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        agent_llm_settings: AgentLLMSettings | None = None,
        llm_clients_by_role: Mapping[AgentRole, SupportsJsonCompletion] | None = None,
        chat_models_by_role: Mapping[ExecutorAgentRole, BaseChatModel] | None = None,
        profile_cache_dir: Path | None = None,
        matching_workflow: MatchingWorkflow | None = None,
        application_workflow: ApplicationWorkflow | None = None,
    ) -> None:
        """Initialize the Hybrid LangGraph orchestrator and compile its root graph.

        Args:
            settings: Global fallback LLM endpoint settings (defaults to env).
            llm_client: Optional shared ``SupportsJsonCompletion`` override.
            chat_model: Optional shared ``BaseChatModel`` override for testing.
            tools: Optional custom pool of ``BaseTool`` instances.
            scoping_router: Optional pre-configured ``RouterAgent`` instance.
            checkpointer: Optional LangGraph checkpointer (defaults to
                ``InMemorySaver``).
            agent_llm_settings: Optional resolved per-agent LLM settings.
            llm_clients_by_role: Optional per-role ``SupportsJsonCompletion`` map.
            chat_models_by_role: Optional per-executor ``BaseChatModel`` map.
            profile_cache_dir: Optional directory for auto-saved session files
                (defaults to ``.cache``).
            matching_workflow: Optional pre-built ``MatchingWorkflow`` override.
            application_workflow: Optional pre-built ``ApplicationWorkflow`` override.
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
        self.matching_workflow = matching_workflow or MatchingWorkflow(
            llm_client=self.llm_clients_by_role["agent_matching"],
            cv_parser=CVProfileParser(
                llm_client=self.llm_clients_by_role["agent_profile"]
            ),
        )
        self.application_workflow = application_workflow or ApplicationWorkflow(
            llm_client=self.llm_clients_by_role["agent_application"],
        )
        self.tools: list[BaseTool] = (
            list(tools)
            if tools is not None
            else build_agent_tools(
                llm_client=self._llm_client,
                settings=self._settings,
                orchestrator=self.matching_workflow,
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
        self.router_agent = scoping_router or RouterAgent(
            llm_client=self.llm_clients_by_role["scoping_agent"]
        )
        self.scoping_router = self.router_agent

        self.executors: dict[ExecutorAgentRole, ReActAgent] = {
            "agent_profile": build_profile_agent(
                self.tools, self.chat_models_by_role["agent_profile"]
            ),
            "agent_discovery": build_discovery_agent(
                self.tools, self.chat_models_by_role["agent_discovery"]
            ),
            "agent_cv": build_cv_agent(
                self.tools, self.chat_models_by_role["agent_cv"]
            ),
        }
        self.workflows: dict[
            ExecutorAgentRole, MatchingWorkflow | ApplicationWorkflow
        ] = {
            "agent_matching": self.matching_workflow,
            "agent_application": self.application_workflow,
        }
        self._checkpointer: BaseCheckpointSaver[Any] = (
            checkpointer if checkpointer is not None else InMemorySaver()
        )
        self._graph = self._compile_graph()

    @property
    def compiled_graph(self) -> Any:
        """Expose the compiled root LangGraph ``StateGraph``.

        Returns:
            Compiled LangGraph root orchestrator graph.
        """
        return self._graph

    def _sync_blackboard_after_trace(
        self,
        state: ChatBlackboardState,
        trace: ExecutorTrace,
        thread_id: str,
    ) -> dict[str, Any]:
        """Update Blackboard fields immediately after any specialist completes.

        Args:
            state: Current ``ChatBlackboardState`` snapshot.
            trace: Trace returned by the specialist node that just finished.
            thread_id: Active conversation checkpoint thread identifier.

        Returns:
            Partial ``ChatBlackboardState`` updates to persist immediately.
        """
        updates: dict[str, Any] = {
            "step_count": int(state.get("step_count", 0)) + 1,
        }
        active_profile_path = str(state.get("active_profile_path") or "")
        profile_confirmed = bool(state.get("profile_confirmed", False))

        if (
            active_profile_path
            and not profile_confirmed
            and any(t not in _PROFILE_ONLY_TOOLS for t in trace.tool_calls_made)
        ):
            updates["profile_confirmed"] = True

        for event in trace.tool_outputs:
            tool_name = str(event.get("tool") or "")
            payload = event.get("output")
            if not isinstance(payload, dict):
                continue

            if tool_name == "search_job_offers":
                raw_offers = payload.get("offers")
                if isinstance(raw_offers, list):
                    if raw_offers:
                        offers_dest = self._default_offers_path(thread_id)
                        offers_dest.parent.mkdir(parents=True, exist_ok=True)
                        offers_dest.write_text(
                            json.dumps(raw_offers, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8",
                        )
                        parsed_offers: list[JobOffer] = []
                        for item in raw_offers:
                            if isinstance(item, dict):
                                try:
                                    parsed_offers.append(JobOffer.model_validate(item))
                                except Exception:
                                    continue
                        updates["job_offers"] = parsed_offers
                        updates["active_offers_path"] = str(offers_dest)
                        updates["active_offers_count"] = len(raw_offers)
                    else:
                        updates["job_offers"] = []
                        updates["active_offers_path"] = ""
                        updates["active_offers_count"] = 0

            elif tool_name == "import_cv_profile":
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
                        updates["active_cv_path"] = cv_path
                    updates["candidate_profile"] = profile
                    updates["active_profile_path"] = saved_to
                    updates["profile_confirmed"] = False
                    updates["active_profile_summary"] = compact_profile_summary(profile)

            elif tool_name == "update_candidate_profile":
                raw_profile = payload.get("profile")
                if isinstance(raw_profile, dict):
                    profile = CandidateProfile.model_validate(raw_profile)
                    saved_to = str(
                        payload.get("profile_path") or active_profile_path or ""
                    )
                    updates["candidate_profile"] = profile
                    if saved_to:
                        updates["active_profile_path"] = saved_to
                    updates["active_profile_summary"] = compact_profile_summary(profile)

            elif tool_name == "get_candidate_profile":
                raw_profile = payload.get("profile")
                if isinstance(raw_profile, dict):
                    profile = CandidateProfile.model_validate(raw_profile)
                    saved_to = str(
                        payload.get("profile_path") or active_profile_path or ""
                    )
                    updates["candidate_profile"] = profile
                    if saved_to:
                        updates["active_profile_path"] = saved_to
                    updates["active_profile_summary"] = compact_profile_summary(profile)

            elif tool_name == "check_cv_ats":
                raw_report = payload.get("report")
                if isinstance(raw_report, dict):
                    try:
                        updates["ats_report"] = ATSCompatibilityReport.model_validate(
                            raw_report
                        )
                    except Exception:
                        pass

        return updates

    def _build_executor_context(
        self,
        role: ExecutorAgentRole,
        state: ChatBlackboardState,
        traces: Sequence[ExecutorTrace],
    ) -> str:
        """Assemble minimal, role-scoped context (PII-redacted for discovery).

        Args:
            role: Target ReAct executor role receiving the context.
            state: Current ``ChatBlackboardState`` snapshot.
            traces: Completed traces from earlier steps in the same turn.

        Returns:
            Formatted context string passed alongside the task instruction.
        """
        context_parts: list[str] = []
        active_cv = str(state.get("active_cv_path") or "")
        active_profile = str(state.get("active_profile_path") or "")
        active_offers = str(state.get("active_offers_path") or "")
        active_offers_count = int(state.get("active_offers_count") or 0)
        profile = state.get("candidate_profile")

        if role == "agent_discovery":
            session_lines: list[str] = []
            if active_profile:
                session_lines.append(f"- Active Profile JSON: {active_profile}")
            if active_offers:
                session_lines.append(
                    f"- Active Fetched Offers JSON: {active_offers} "
                    f"({active_offers_count} offers)"
                )
            if session_lines:
                context_parts.append(
                    "Active session context:\n" + "\n".join(session_lines)
                )
            if profile is not None:
                context_parts.append(format_redacted_discovery_context(profile))
        else:
            include_cv = bool(
                active_cv
                and (role in {"agent_profile", "agent_cv"} or not active_profile)
            )
            include_offers = bool(active_offers and role == "agent_cv")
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
            f"[{trace.agent}] {trace.reply}" for trace in traces if trace.reply.strip()
        )
        if prior_replies:
            context_parts.append(prior_replies)
        raw_user_input = str(state.get("user_input") or "").strip()
        if raw_user_input:
            context_parts.append(f"Original user message:\n{raw_user_input}")
        return "\n\n".join(context_parts)

    def _compile_graph(self) -> Any:
        """Build and compile THE single top-level ``StateGraph(ChatBlackboardState)``.

        Returns:
            Compiled LangGraph orchestrating routing, 3 ReAct subgraphs,
            2 deterministic workflow subgraphs, and lightweight synthesis.
        """

        def scoping_node(state: ChatBlackboardState) -> dict[str, Any]:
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
            decision = self.router_agent.route(
                user_input=user_input,
                history=prior_history,
                session_context=session_context,
            )
            decision = enforce_task_prerequisites(decision, state)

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

        def dispatch_node(state: ChatBlackboardState) -> dict[str, Any]:
            del state
            return {}

        def _make_react_node(role: ExecutorAgentRole) -> Any:
            def react_node(state: ChatBlackboardState) -> dict[str, Any]:
                tasks = list(state.get("pending_tasks") or [])
                idx = int(state.get("current_task_index", 0))
                task = tasks[idx]
                traces = list(state.get("traces") or [])
                thread_id = str(state.get("thread_id") or "default")

                context = self._build_executor_context(role, state, traces)
                trace = self.executors[role].execute(
                    instruction=task.instruction,
                    context=context,
                )
                bb_updates = self._sync_blackboard_after_trace(state, trace, thread_id)
                return {
                    **bb_updates,
                    "traces": [*traces, trace],
                    "current_task_index": idx + 1,
                }

            return react_node

        def matching_workflow_node(state: ChatBlackboardState) -> dict[str, Any]:
            tasks = list(state.get("pending_tasks") or [])
            idx = int(state.get("current_task_index", 0))
            task = tasks[idx]
            traces = list(state.get("traces") or [])
            thread_id = str(state.get("thread_id") or "default")

            trace, wf_updates = self.matching_workflow.run_from_blackboard(
                state=state,
                task=task,
                thread_id=thread_id,
            )
            bb_updates = self._sync_blackboard_after_trace(state, trace, thread_id)
            return {
                **bb_updates,
                **wf_updates,
                "traces": [*traces, trace],
                "current_task_index": idx + 1,
            }

        def application_workflow_node(state: ChatBlackboardState) -> dict[str, Any]:
            tasks = list(state.get("pending_tasks") or [])
            idx = int(state.get("current_task_index", 0))
            task = tasks[idx]
            traces = list(state.get("traces") or [])
            thread_id = str(state.get("thread_id") or "default")

            trace, wf_updates = self.application_workflow.run_from_blackboard(
                state=state,
                task=task,
                draft_path=self._default_draft_path(thread_id),
            )
            bb_updates = self._sync_blackboard_after_trace(state, trace, thread_id)
            return {
                **bb_updates,
                **wf_updates,
                "traces": [*traces, trace],
                "current_task_index": idx + 1,
            }

        def synthesize_node(state: ChatBlackboardState) -> dict[str, Any]:
            user_input = state.get("user_input", "")
            traces = list(state.get("traces") or [])
            thread_id = str(state.get("thread_id") or "default")
            profile_confirmed = bool(state.get("profile_confirmed", False))
            active_profile_path = str(state.get("active_profile_path") or "")

            tool_events = [event for trace in traces for event in trace.tool_outputs]
            imported_events = [
                e for e in tool_events if e.get("tool") == "import_cv_profile"
            ]
            updated_events = [
                e for e in tool_events if e.get("tool") == "update_candidate_profile"
            ]
            viewed_events = [
                e for e in tool_events if e.get("tool") == "get_candidate_profile"
            ]
            draft_events = [
                e for e in tool_events if e.get("tool") == "draft_application"
            ]

            profile_block = ""
            if imported_events:
                payload = imported_events[-1].get("output") or {}
                raw_profile = payload.get("profile")
                if isinstance(raw_profile, dict):
                    profile = CandidateProfile.model_validate(raw_profile)
                    saved_to = active_profile_path or str(payload.get("saved_to") or "")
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

            draft_block = ""
            if draft_events:
                draft_payload = draft_events[-1].get("output") or {}
                raw_draft = draft_payload.get("draft")
                if isinstance(raw_draft, dict):
                    draft_result = ApplicationDraftResult.model_validate(raw_draft)
                    formatted_md = format_draft_markdown(draft_result)
                    saved_to = str(draft_payload.get("saved_to") or "")
                    if not saved_to:
                        dest = self._default_draft_path(thread_id)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_text(formatted_md, encoding="utf-8")
                        saved_to = str(dest)
                    draft_block = (
                        f"{formatted_md.rstrip()}\n\nSaved draft to: {saved_to}"
                    )

            if len(traces) == 1:
                if profile_block:
                    final_reply = profile_block
                elif draft_block:
                    final_reply = draft_block
                else:
                    final_reply = traces[0].reply or "(no response)"
            else:
                final_reply = self.router_agent.synthesize(
                    user_input=user_input,
                    traces=traces,
                )
                if profile_block:
                    final_reply = f"{final_reply}\n\n{profile_block}"
                if draft_block and "Saved draft to:" not in final_reply:
                    final_reply = f"{final_reply}\n\n{draft_block}"

            return {
                "final_reply": final_reply,
                "messages": [AIMessage(content=final_reply)],
            }

        def route_after_scoping(state: ChatBlackboardState) -> str:
            if state.get("decision_action") == "delegate":
                return "dispatch_task"
            return "end"

        def route_after_dispatch(state: ChatBlackboardState) -> str:
            step_count = int(state.get("step_count", 0))
            if step_count >= _MAX_STEPS:
                return "synthesize_response"

            tasks = list(state.get("pending_tasks") or [])
            idx = int(state.get("current_task_index", 0))
            if idx >= len(tasks):
                return "synthesize_response"

            traces = list(state.get("traces") or [])
            next_task = tasks[idx]
            if (
                traces
                and traces[-1].agent == "agent_discovery"
                and next_task.agent == "agent_matching"
                and next_task.params.get("live") is False
                and not state.get("job_offers")
                and not state.get("active_offers_path")
                and not state.get("recovery_used", False)
            ):
                return "recover_with_router"

            return next_task.agent

        def mark_recovery_node(state: ChatBlackboardState) -> dict[str, Any]:
            del state
            return {"recovery_used": True}

        builder = StateGraph(ChatBlackboardState)
        builder.add_node("scoping_agent", scoping_node)
        builder.add_node("dispatch_task", dispatch_node)
        builder.add_node("mark_recovery", mark_recovery_node)
        for role in _REACT_ROLES:
            builder.add_node(role, _make_react_node(role))
        builder.add_node("agent_matching", matching_workflow_node)
        builder.add_node("agent_application", application_workflow_node)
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
                "recover_with_router": "mark_recovery",
                "synthesize_response": "synthesize_response",
            },
        )
        builder.add_edge("mark_recovery", "scoping_agent")
        for spec in EXECUTOR_AGENT_SPECS:
            builder.add_edge(spec.role, "dispatch_task")
        builder.add_edge("synthesize_response", END)

        return builder.compile(checkpointer=self._checkpointer)

    def chat(self, message: str, thread_id: str = "default") -> MultiAgentTurnResult:
        """Process one user turn through the Hybrid root graph.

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
                "step_count": 0,
                "recovery_used": False,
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
        safe_id = _SAFE_THREAD_ID_RE.sub("_", thread_id).strip("_") or "default"
        return self._profile_cache_dir / f"profile_{safe_id}.local.json"

    def _default_offers_path(self, thread_id: str) -> Path:
        safe_id = _SAFE_THREAD_ID_RE.sub("_", thread_id).strip("_") or "default"
        return self._profile_cache_dir / f"offers_{safe_id}.local.json"

    def _default_draft_path(self, thread_id: str) -> Path:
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
                    TOOL_MENU_LABELS.get(tool_name)
                    or descriptions_by_name.get(tool_name)
                    or tools_by_name[tool_name].description.strip()
                )
                section_bullets.append(f"- {label}")
            if section_bullets:
                section_title = GREETING_SECTION_TITLES.get(role, spec.display_name)
                if lines:
                    lines.append("")
                lines.append(f"{section_title}:")
                lines.extend(section_bullets)
        return "\n".join(lines)

    def render_mermaid(self, include_subgraphs: bool = False) -> str:
        """Render the compiled root LangGraph topology in Mermaid syntax.

        Args:
            include_subgraphs: When ``True``, append Mermaid diagrams for the
                ``MatchingWorkflow`` and ``ApplicationWorkflow`` subgraphs.

        Returns:
            Mermaid flowchart definition string.
        """
        root_diagram = str(self._graph.get_graph().draw_mermaid())
        if not include_subgraphs:
            return root_diagram
        return "\n\n".join(
            [
                root_diagram,
                "%% MatchingWorkflow subgraph\n"
                + self.matching_workflow.render_mermaid(),
                "%% ApplicationWorkflow subgraph\n"
                + self.application_workflow.render_mermaid(),
            ]
        )


MultiAgentOrchestrator = MainOrchestrator
