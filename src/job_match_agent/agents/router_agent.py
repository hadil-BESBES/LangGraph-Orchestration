"""Toolless router agent with deterministic Python prerequisite guards."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

from langchain_core.messages import BaseMessage
from pydantic import ValidationError

from job_match_agent.config.agent_registry import (
    AGENT_SPECS_BY_ROLE,
    EXECUTOR_AGENT_SPECS,
)
from job_match_agent.models import AgentTask, ExecutorTrace, ScopingDecision
from job_match_agent.services.llm_client import (
    SupportsJsonCompletion,
    extract_json_object,
)

if TYPE_CHECKING:
    from job_match_agent.graph.state import ChatBlackboardState

_PDF_PATH_RE = re.compile(r"[\w./\\-]+\.pdf\b", re.IGNORECASE)
_PROFILE_HINT_TOKENS = ("profile_path", ".json", "sample", "example")


def _task_mentions_profile_hint(task: AgentTask, user_input: str) -> bool:
    """Return True when a task or user prompt explicitly points to a profile.

    Args:
        task: Delegated task being inspected.
        user_input: Original user prompt string.

    Returns:
        ``True`` if explicit profile/sample guidance is present.
    """
    if task.params.get("profile_path") or task.params.get("cv_path"):
        return True
    combined = f"{user_input}\n{task.instruction}".lower()
    if any(token in combined for token in _PROFILE_HINT_TOKENS):
        return True
    return False


def enforce_task_prerequisites(
    decision: ScopingDecision,
    state: ChatBlackboardState,
) -> ScopingDecision:
    """Enforce hard workflow prerequisites deterministically in Python.

    Rules applied only when ``decision.action == "delegate"``:
    1. If ``agent_matching`` or ``agent_application`` runs without an active
       profile, Blackboard ``candidate_profile``, preceding ``agent_profile``
       task, or explicit profile/sample hint:
       - If the user message includes a ``.pdf`` path, prepend an
         ``agent_profile`` import task automatically.
       - Otherwise short-circuit to ``action="clarify"`` with 0 wasted calls.
    2. If ``agent_matching`` is scheduled in ``match`` mode with ``live=False``
       and no offers exist on the Blackboard, cached path, ``jobs_path``, or
       preceding ``agent_discovery`` task, switch ``live=True`` so matching
       fetches live offers instead of failing on empty input.

    Args:
        decision: Validated ``ScopingDecision`` returned by the router LLM.
        state: Current ``ChatBlackboardState`` snapshot.

    Returns:
        Original or deterministically adjusted ``ScopingDecision``.
    """
    if decision.action != "delegate":
        return decision

    user_input = str(state.get("user_input") or "")
    has_profile = bool(
        state.get("candidate_profile") is not None
        or str(state.get("active_profile_path") or "").strip()
    )
    has_offers = bool(
        state.get("job_offers") or str(state.get("active_offers_path") or "").strip()
    )

    tasks: list[AgentTask] = list(decision.tasks)
    seen_profile_task = False
    seen_discovery_task = False
    needs_profile_prepend = False

    for task in tasks:
        if task.agent == "agent_profile":
            seen_profile_task = True
            continue
        if task.agent == "agent_discovery":
            seen_discovery_task = True
            continue
        if (
            task.agent in {"agent_matching", "agent_application"}
            and not has_profile
            and not seen_profile_task
            and not _task_mentions_profile_hint(task, user_input)
        ):
            pdf_match = _PDF_PATH_RE.search(user_input)
            if pdf_match:
                needs_profile_prepend = True
                seen_profile_task = True
            else:
                return ScopingDecision(
                    action="clarify",
                    reply=(
                        "Please provide the path to your PDF CV (or specify a "
                        "profile JSON / sample profile) before I run matching or "
                        "draft an application."
                    ),
                    reasoning="Prerequisite guard: missing candidate profile.",
                )

    if needs_profile_prepend:
        pdf_match = _PDF_PATH_RE.search(user_input)
        pdf_path = pdf_match.group(0) if pdf_match else ""
        if pdf_path:
            tasks.insert(
                0,
                AgentTask(
                    agent="agent_profile",
                    instruction=f"Parse {pdf_path} into a validated CandidateProfile.",
                    params={"pdf_path": pdf_path},
                ),
            )

    adjusted_tasks: list[AgentTask] = []
    seen_discovery_task = False
    for task in tasks:
        if task.agent == "agent_discovery":
            seen_discovery_task = True
            adjusted_tasks.append(task)
            continue
        if task.agent == "agent_matching":
            params = dict(task.params)
            is_compare = params.get("mode") == "compare" or any(
                params.get(key) for key in ("offer_url", "offer_file", "offer_text")
            )
            if (
                not is_compare
                and params.get("live") is False
                and not has_offers
                and not params.get("jobs_path")
                and not seen_discovery_task
            ):
                params["live"] = True
                params.setdefault("sources", ["all"])
            adjusted_tasks.append(task.model_copy(update={"params": params}))
            continue
        adjusted_tasks.append(task)

    return decision.model_copy(update={"tasks": adjusted_tasks})


class RouterAgent:
    """Toolless router that classifies intent, clarifies, and delegates tasks."""

    def __init__(
        self,
        llm_client: SupportsJsonCompletion,
        max_retries: int = 2,
    ) -> None:
        """Initialize the router agent with an LLM client and retry budget.

        Args:
            llm_client: JSON-capable LLM client used for routing and synthesis.
            max_retries: Maximum retry attempts when routing JSON fails parsing.
        """
        self._llm_client = llm_client
        self._max_retries = max(1, max_retries)

    @staticmethod
    def _build_scoping_system_prompt() -> str:
        """Build the routing prompt describing all 5 specialist scopes and modes.

        Returns:
            System prompt constraining the LLM to emit a ``ScopingDecision`` JSON.
        """
        executor_lines = [
            (
                f"- {spec.role} ({spec.display_name}, {spec.execution_mode}): "
                f"{spec.scope} Actions: {', '.join(spec.actions)}. "
                f"Tools: {', '.join(spec.allowed_tools)}."
            )
            for spec in EXECUTOR_AGENT_SPECS
        ]
        executors_block = "\n".join(executor_lines)
        return (
            "You are the Scoping Agent for Job-Search-Agent. You have ZERO tools.\n"
            "Your job is to greet the user, ask clarifying questions when essential "
            "inputs are missing, decline out-of-scope requests, or delegate tasks in "
            "order to the specialized agents/workflows below:\n"
            f"{executors_block}\n\n"
            "Return ONLY a JSON object matching this schema:\n"
            "{\n"
            '  "action": "direct_reply" | "clarify" | "delegate",\n'
            '  "reply": "non-empty message when action is direct_reply or clarify",\n'
            '  "tasks": [{"agent": "<role>", "instruction": "<task>", '
            '"params": {<optional structured args>}}],\n'
            '  "reasoning": "short routing explanation"\n'
            "}\n"
            "Optional task.params examples:\n"
            '- agent_matching: {"mode": "match", "live": true, "limit": 5} or '
            '{"mode": "compare", "offer_url": "...", "offer_text": "..."}\n'
            '- agent_application: {"offer_index": 0, "tone": "professional", '
            '"language": "English"}\n'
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
            "offers, set params.live=false; when directly matching live offers, "
            "set params.live=true.\n"
            "- Discovery vs. Matching: agent_discovery only browses or fetches "
            "raw offers (no 0-100 compatibility score or pitch). Whenever the "
            "user asks to match, score, evaluate, or rank offers against their "
            "profile, you MUST delegate a task to agent_matching (either "
            "directly with live=true, or as a second task after agent_discovery).\n"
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
        """Combine traces from one or more specialists into one final response.

        Excludes raw ``tool_outputs`` JSON from the synthesis prompt to prevent
        context bloat and unnecessary token spend.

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
        compact_traces = [
            trace.model_dump(exclude={"tool_outputs"}) for trace in traces
        ]
        serialized_traces = json.dumps(
            compact_traces,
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


ScopingRouter = RouterAgent
