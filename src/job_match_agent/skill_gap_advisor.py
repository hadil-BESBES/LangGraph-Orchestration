"""LangGraph-orchestrated CV tailoring and skill-gap roadmap advisor."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from job_match_agent.llm_client import LLMClientError, SupportsJsonCompletion
from job_match_agent.models import (
    CandidateProfile,
    CritiqueVerdict,
    JobOffer,
    SkillGapPayload,
    SkillGapReport,
)

_PLACEHOLDER_TOKENS: tuple[str, ...] = (
    "[skill",
    "[your",
    "[role",
    "todo",
    "insert here",
)


class GapWorkerState(TypedDict):
    """State schema for the skill-gap analysis and self-critique subgraph.

    Attributes:
        profile (CandidateProfile): Candidate profile being evaluated.
        jobs (list[JobOffer]): Target job postings supplying role requirements.
        timeframe_weeks (int): Roadmap duration horizon in weeks.
        max_retries (int): Maximum analysis attempts allowed.
        attempt (int): Current 1-based attempt counter.
        critique_feedback (str): Revision guidance from the previous attempt.
        last_error (str): Last error message when JSON/schema validation failed.
        result (SkillGapReport | None): Latest generated skill-gap report.
        verdict (CritiqueVerdict | None): Latest self-critique verdict.
    """

    profile: CandidateProfile
    jobs: list[JobOffer]
    timeframe_weeks: int
    max_retries: int
    attempt: int
    critique_feedback: str
    last_error: str
    result: SkillGapReport | None
    verdict: CritiqueVerdict | None


class SkillGapCritic:
    """Validate CV tailoring & roadmap reports for completeness and consistency."""

    def evaluate(
        self,
        profile: CandidateProfile,
        jobs: Sequence[JobOffer],
        report: SkillGapReport,
    ) -> CritiqueVerdict:
        """Inspect a ``SkillGapReport`` and return a structured quality verdict.

        Args:
            profile: Source candidate profile.
            jobs: Target job postings analyzed.
            report: Generated ``SkillGapReport`` to validate.

        Returns:
            A ``CritiqueVerdict`` indicating pass/fail status and retry feedback.
        """
        del profile, jobs
        issues: list[str] = []

        text_blobs = [
            report.executive_summary,
            *[b.suggested_bullet for b in report.cv_bullet_suggestions],
            *[m.deliverable for m in report.upskilling_roadmap],
        ]
        combined = "\n".join(text_blobs).lower()
        found_placeholders = [
            token for token in _PLACEHOLDER_TOKENS if token in combined
        ]
        if found_placeholders:
            issues.append(
                "Remove unfilled template placeholders: "
                + ", ".join(found_placeholders)
            )

        if len(report.executive_summary.strip()) < 30:
            issues.append(
                "executive_summary is too brief (< 30 chars); provide a clear "
                "strategic positioning summary."
            )

        if not report.cv_bullet_suggestions:
            issues.append("Provide at least 1 concrete cv_bullet_suggestions entry.")

        if not report.upskilling_roadmap:
            issues.append("Provide at least 1 actionable upskilling_roadmap milestone.")

        strengths = {
            s.strip().lower() for s in report.transferable_strengths if s.strip()
        }
        missing = {
            s.strip().lower() for s in report.priority_missing_skills if s.strip()
        }
        overlap = sorted(strengths & missing)
        if overlap:
            issues.append(
                "Skills cannot appear in both transferable_strengths and "
                "priority_missing_skills: " + ", ".join(overlap)
            )

        if issues:
            feedback = "Revise the skill-gap report to resolve: " + " | ".join(issues)
            return CritiqueVerdict(passed=False, issues=issues, feedback=feedback)

        return CritiqueVerdict(
            passed=True,
            issues=[],
            feedback=(
                "Passed completeness, non-overlapping skills, and "
                "placeholder checks."
            ),
        )


def _generate_gap_payload(
    llm_client: SupportsJsonCompletion,
    system_prompt: str,
    user_prompt: str,
) -> SkillGapPayload:
    """Invoke ``structured_invoke`` when available, falling back to JSON mode.

    Args:
        llm_client: Active LLM client implementing ``SupportsJsonCompletion``.
        system_prompt: System instructions constraining role and JSON output.
        user_prompt: Serialized candidate profile and target job postings.

    Returns:
        Validated ``SkillGapPayload`` instance.

    Raises:
        LLMClientError: If the model output violates ``SkillGapPayload``.
    """
    structured_fn = getattr(llm_client, "structured_invoke", None)
    if callable(structured_fn):
        return structured_fn(SkillGapPayload, system_prompt, user_prompt)

    raw_json = llm_client.complete_json(system_prompt, user_prompt)
    try:
        return SkillGapPayload.model_validate_json(raw_json)
    except ValidationError as exc:
        raise LLMClientError(
            f"LLM output did not match SkillGapPayload schema: {exc}"
        ) from exc


class SkillGapAdvisor:
    """LangGraph-powered advisor producing CV bullet rewrites & upskilling plans."""

    def __init__(
        self,
        llm_client: SupportsJsonCompletion,
        critic: SkillGapCritic | None = None,
    ) -> None:
        """Initialize the advisor with an LLM client and optional ``SkillGapCritic``.

        Args:
            llm_client: Client implementing ``SupportsJsonCompletion``.
            critic: Optional custom ``SkillGapCritic`` validator.
        """
        self._llm_client = llm_client
        self._critic = critic or SkillGapCritic()
        self._graph = self._compile_graph()

    def build_prompts(
        self,
        profile: CandidateProfile,
        jobs: Sequence[JobOffer],
        timeframe_weeks: int,
    ) -> tuple[str, str]:
        """Construct system and user prompts for CV tailoring & skill-gap analysis.

        Args:
            profile: Candidate profile to evaluate and tailor.
            jobs: Target job offers supplying skill requirements.
            timeframe_weeks: Target roadmap horizon in weeks.

        Returns:
            A ``(system_prompt, user_prompt)`` tuple for the LLM client.
        """
        system_prompt = (
            "You are an expert technical career strategist and resume coach. "
            "Compare the candidate's real skills against the target job offers, "
            "identify non-overlapping transferable strengths vs priority missing "
            "skills, propose concrete CV bullet rewrites grounded strictly in the "
            "candidate's background, and build a realistic weekly upskilling "
            "roadmap with tangible deliverables. Never use placeholders like "
            "[Skill] or [Your Role]. Respond ONLY with a valid JSON object "
            "containing these exact keys: "
            '"priority_missing_skills" (list of strings), '
            '"transferable_strengths" (list of strings), '
            '"cv_bullet_suggestions" (list of objects with "target_skill", '
            '"suggested_bullet", "rationale"), '
            '"upskilling_roadmap" (list of objects with "week", "focus_skill", '
            '"action_items" [non-empty list of strings], "deliverable"), and '
            '"executive_summary" (concise strategic summary >= 30 characters).'
        )
        user_payload = {
            "timeframe_weeks": timeframe_weeks,
            "candidate_profile": profile.model_dump(),
            "target_jobs": [job.model_dump() for job in jobs],
        }
        user_prompt = (
            f"Analyze skill gaps and build a {timeframe_weeks}-week CV tailoring "
            "and upskilling roadmap, returning strictly valid JSON:\n"
            f"{json.dumps(user_payload, indent=2)}"
        )
        return system_prompt, user_prompt

    def _compile_graph(self) -> Any:
        """Compile the ``analyze_gaps -> critique_report`` LangGraph subgraph.

        Returns:
            Compiled LangGraph ``StateGraph`` handling self-critique retries.
        """

        def analyze_gaps(state: GapWorkerState) -> dict[str, object]:
            """Generate a skill-gap report and capture schema errors for retry.

            Args:
                state: Current ``GapWorkerState`` for one analysis run.

            Returns:
                Partial state update with ``attempt``, ``result``, and error info.

            Raises:
                LLMClientError: If all retry attempts fail with schema/client errors.
            """
            attempt = state.get("attempt", 0) + 1
            max_retries = max(1, state.get("max_retries", 2))
            profile = state["profile"]
            jobs = state["jobs"]
            timeframe_weeks = state["timeframe_weeks"]

            system_prompt, user_prompt = self.build_prompts(
                profile,
                jobs,
                timeframe_weeks=timeframe_weeks,
            )
            feedback = state.get("critique_feedback", "").strip()
            if feedback:
                user_prompt = (
                    f"{user_prompt}\n\n"
                    f"Revision feedback from previous attempt ({attempt - 1}):\n"
                    f"{feedback}\n"
                    "Fix every issue above and return strictly valid JSON."
                )

            try:
                payload = _generate_gap_payload(
                    self._llm_client,
                    system_prompt,
                    user_prompt,
                )
            except LLMClientError as exc:
                if attempt >= max_retries:
                    raise
                return {
                    "attempt": attempt,
                    "result": None,
                    "last_error": str(exc),
                    "critique_feedback": (
                        f"Previous attempt failed JSON/schema validation: {exc}. "
                        "Return strictly valid JSON with all required keys."
                    ),
                }

            report = SkillGapReport(
                candidate_name=profile.name,
                target_roles=[f"{job.title} @ {job.company}" for job in jobs],
                timeframe_weeks=timeframe_weeks,
                priority_missing_skills=payload.priority_missing_skills,
                transferable_strengths=payload.transferable_strengths,
                cv_bullet_suggestions=payload.cv_bullet_suggestions,
                upskilling_roadmap=payload.upskilling_roadmap,
                executive_summary=payload.executive_summary,
                analysis_attempts=attempt,
            )
            return {
                "attempt": attempt,
                "result": report,
                "last_error": "",
            }

        def critique_report(state: GapWorkerState) -> dict[str, object]:
            """Validate the generated ``SkillGapReport`` and attach critique notes.

            Args:
                state: Current ``GapWorkerState`` after ``analyze_gaps``.

            Returns:
                Partial state update with ``verdict``, updated ``result``, and
                ``critique_feedback``.
            """
            result = state.get("result")
            if result is None:
                error_msg = state.get("last_error") or "Skill-gap analysis failed."
                verdict = CritiqueVerdict(
                    passed=False,
                    issues=[error_msg],
                    feedback=state.get("critique_feedback", error_msg),
                )
                return {
                    "verdict": verdict,
                    "critique_feedback": verdict.feedback,
                }

            verdict = self._critic.evaluate(state["profile"], state["jobs"], result)
            updated_result = result.model_copy(
                update={"critique_notes": verdict.feedback}
            )
            return {
                "verdict": verdict,
                "result": updated_result,
                "critique_feedback": verdict.feedback,
            }

        def route_after_critique(state: GapWorkerState) -> str:
            """Route to retry or finish based on the critique verdict and budget.

            Args:
                state: Current ``GapWorkerState`` after ``critique_report``.

            Returns:
                ``"retry"`` when critique failed with remaining retries, else
                ``"done"``.
            """
            verdict = state.get("verdict")
            attempt = state.get("attempt", 1)
            max_retries = max(1, state.get("max_retries", 2))
            if verdict is not None and not verdict.passed and attempt < max_retries:
                return "retry"
            return "done"

        builder = StateGraph(GapWorkerState)
        builder.add_node("analyze_gaps", analyze_gaps)
        builder.add_node("critique_report", critique_report)

        builder.add_edge(START, "analyze_gaps")
        builder.add_edge("analyze_gaps", "critique_report")
        builder.add_conditional_edges(
            "critique_report",
            route_after_critique,
            {
                "retry": "analyze_gaps",
                "done": END,
            },
        )
        return builder.compile()

    def analyze(
        self,
        profile: CandidateProfile,
        jobs: Sequence[JobOffer],
        timeframe_weeks: int = 4,
        max_retries: int = 2,
    ) -> SkillGapReport:
        """Analyze skill gaps and produce a self-critiqued CV & roadmap report.

        Args:
            profile: Validated ``CandidateProfile`` to evaluate.
            jobs: Non-empty sequence of target ``JobOffer`` postings.
            timeframe_weeks: Roadmap horizon in weeks (default: ``4``).
            max_retries: Maximum generation attempts allowed (default: ``2``).

        Returns:
            Validated ``SkillGapReport`` with CV bullet rewrites and roadmap.

        Raises:
            ValueError: If ``jobs`` is empty.
            LLMClientError: If analysis finishes without a valid result.
        """
        job_list = list(jobs)
        if not job_list:
            raise ValueError("Provide at least one target job offer to analyze.")

        final_state = self._graph.invoke(
            {
                "profile": profile,
                "jobs": job_list,
                "timeframe_weeks": timeframe_weeks,
                "max_retries": max(1, max_retries),
                "attempt": 0,
                "critique_feedback": "",
                "last_error": "",
                "result": None,
                "verdict": None,
            }
        )
        result = final_state.get("result")
        if result is None:
            raise LLMClientError("Skill-gap analysis produced no valid result.")
        return result

    def render_mermaid(self) -> str:
        """Render the skill-gap analysis self-critique subgraph as Mermaid.

        Returns:
            Mermaid flowchart definition string.
        """
        return str(self._graph.get_graph().draw_mermaid())
