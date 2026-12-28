"""LangGraph-orchestrated CV tailoring and skill-gap roadmap advisor."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import TYPE_CHECKING

from pydantic import ValidationError

from job_match_agent.models import (
    CandidateProfile,
    CritiqueVerdict,
    JobOffer,
    SkillGapPayload,
    SkillGapReport,
)
from job_match_agent.services.llm_client import LLMClientError, SupportsJsonCompletion

if TYPE_CHECKING:
    from job_match_agent.graph.critique_loop import CritiqueLoopRunner

_PLACEHOLDER_TOKENS: tuple[str, ...] = (
    "[skill",
    "[your",
    "[role",
    "todo",
    "insert here",
)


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
        self._runner = self._build_runner()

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

    def _build_runner(
        self,
    ) -> CritiqueLoopRunner[
        tuple[CandidateProfile, list[JobOffer], int],
        SkillGapReport,
    ]:
        """Build the shared LangGraph runner for skill-gap analysis retries.

        Returns:
            Compiled ``CritiqueLoopRunner`` executing analysis and critique.
        """
        from job_match_agent.graph.critique_loop import (
            CritiqueLoopRunner,
            append_revision_feedback,
        )

        def analyze_gaps(
            context: tuple[CandidateProfile, list[JobOffer], int],
            feedback: str,
            attempt: int,
        ) -> SkillGapReport:
            profile, jobs, timeframe_weeks = context
            system_prompt, user_prompt = self.build_prompts(
                profile,
                jobs,
                timeframe_weeks=timeframe_weeks,
            )
            user_prompt = append_revision_feedback(user_prompt, feedback, attempt)
            payload = _generate_gap_payload(
                self._llm_client,
                system_prompt,
                user_prompt,
            )
            return SkillGapReport(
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

        def critique_report(
            context: tuple[CandidateProfile, list[JobOffer], int],
            result: SkillGapReport,
        ) -> CritiqueVerdict:
            profile, jobs, _ = context
            return self._critic.evaluate(profile, jobs, result)

        return CritiqueLoopRunner(
            generate_node="analyze_gaps",
            critique_node="critique_report",
            generate_fn=analyze_gaps,
            critique_fn=critique_report,
            attach_verdict=lambda result, verdict: result.model_copy(
                update={"critique_notes": verdict.feedback}
            ),
            failure_label="Skill-gap analysis",
        )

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

        outcome = self._runner.run(
            (profile, job_list, timeframe_weeks),
            max_retries=max_retries,
        )
        if outcome.result is None:
            raise LLMClientError("Skill-gap analysis produced no valid result.")
        return outcome.result

    def render_mermaid(self) -> str:
        """Render the skill-gap analysis self-critique subgraph as Mermaid.

        Returns:
            Mermaid flowchart definition string.
        """
        return self._runner.render_mermaid()
