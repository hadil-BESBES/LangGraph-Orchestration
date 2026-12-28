"""LangGraph-orchestrated application drafter with self-critique retries."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from job_match_agent.models import (
    ApplicationDraftPayload,
    ApplicationDraftResult,
    CandidateProfile,
    CritiqueVerdict,
    JobOffer,
)
from job_match_agent.services.llm_client import LLMClientError, SupportsJsonCompletion
from job_match_agent.services.text_matching import matches_any_synonym

if TYPE_CHECKING:
    from job_match_agent.graph.critique_loop import CritiqueLoopRunner

_PLACEHOLDER_TOKENS: tuple[str, ...] = (
    "[company",
    "[your name",
    "[hiring manager",
    "<company",
    "todo",
    "insert here",
)
_YEARS_CLAIM_RE = re.compile(
    r"\b(\d{1,2})\+?\s+years?\s+(?:of\s+)?(?:[\w\s]{0,20}\s+)?experience\b",
    re.IGNORECASE,
)


class DraftCritic:
    """Validate tailored application drafts for placeholders, length, and grounding."""

    def evaluate(
        self,
        profile: CandidateProfile,
        job: JobOffer,
        draft: ApplicationDraftResult,
    ) -> CritiqueVerdict:
        """Inspect an ``ApplicationDraftResult`` and return a structured verdict.

        Args:
            profile: Candidate profile used to ground the application draft.
            job: Target job posting used to check company grounding.
            draft: Candidate ``ApplicationDraftResult`` to validate.

        Returns:
            A ``CritiqueVerdict`` indicating pass/fail status and retry feedback.
        """
        issues: list[str] = []

        combined = "\n".join(
            [
                draft.subject_line,
                draft.cover_letter,
                draft.recruiter_email,
                draft.linkedin_message,
            ]
        ).lower()

        found_placeholders = [
            token for token in _PLACEHOLDER_TOKENS if token in combined
        ]
        if found_placeholders:
            issues.append(
                "Remove unfilled template placeholders: "
                + ", ".join(found_placeholders)
            )

        if len(draft.cover_letter.strip()) < 120:
            issues.append(
                "cover_letter is too short (< 120 chars); write a complete, "
                "personalized letter."
            )

        linkedin_len = len(draft.linkedin_message.strip())
        if linkedin_len < 20 or linkedin_len > 500:
            issues.append(
                "linkedin_message must be concise and complete (20-500 characters)."
            )

        draft_body = f"{draft.cover_letter}\n{draft.recruiter_email}"
        company = job.company.strip().lower()
        if company and company != "provided company":
            if company not in draft_body.lower():
                issues.append(
                    f"Mention the target company '{job.company}' explicitly in the "
                    "cover_letter or recruiter_email."
                )

        anchors = [*profile.skills, *profile.target_roles, profile.title]
        if any(a.strip() for a in anchors) and not any(
            matches_any_synonym(draft_body, anchor)
            for anchor in anchors
            if anchor.strip()
        ):
            issues.append(
                "Ground the draft in at least one verified skill or role from "
                "candidate_profile inside cover_letter or recruiter_email."
            )

        for match in _YEARS_CLAIM_RE.finditer(draft_body):
            claimed_years = int(match.group(1))
            if claimed_years > profile.years_experience + 2:
                issues.append(
                    f"Claimed {claimed_years} years of experience exceeds "
                    f"candidate_profile.years_experience "
                    f"({profile.years_experience})."
                )
                break

        if issues:
            feedback = "Revise the application draft to resolve: " + " | ".join(issues)
            return CritiqueVerdict(passed=False, issues=issues, feedback=feedback)

        return CritiqueVerdict(
            passed=True,
            issues=[],
            feedback=("Passed placeholder, length, grounding, and experience checks."),
        )


def _generate_payload_with_client(
    llm_client: SupportsJsonCompletion,
    system_prompt: str,
    user_prompt: str,
) -> ApplicationDraftPayload:
    """Invoke ``structured_invoke`` when available, falling back to JSON mode.

    Args:
        llm_client: Active LLM client implementing ``SupportsJsonCompletion``.
        system_prompt: System instructions constraining role and JSON output.
        user_prompt: Serialized candidate, job, tone, and language payload.

    Returns:
        Validated ``ApplicationDraftPayload`` instance.

    Raises:
        LLMClientError: If the model output violates ``ApplicationDraftPayload``.
    """
    structured_fn = getattr(llm_client, "structured_invoke", None)
    if callable(structured_fn):
        return structured_fn(ApplicationDraftPayload, system_prompt, user_prompt)

    raw_json = llm_client.complete_json(system_prompt, user_prompt)
    try:
        return ApplicationDraftPayload.model_validate_json(raw_json)
    except ValidationError as exc:
        raise LLMClientError(
            f"LLM output did not match ApplicationDraftPayload schema: {exc}"
        ) from exc


class ApplicationDrafter:
    """LangGraph-powered drafter generating cover letters and outreach messages."""

    def __init__(
        self,
        llm_client: SupportsJsonCompletion,
        critic: DraftCritic | None = None,
    ) -> None:
        """Initialize the drafter with an LLM client and optional ``DraftCritic``.

        Args:
            llm_client: Client implementing ``SupportsJsonCompletion``.
            critic: Optional custom ``DraftCritic`` validator.
        """
        self._llm_client = llm_client
        self._critic = critic or DraftCritic()
        self._runner = self._build_runner()

    def build_prompts(
        self,
        profile: CandidateProfile,
        job: JobOffer,
        tone: str,
        language: str,
    ) -> tuple[str, str]:
        """Construct system and user prompts for structured application drafting.

        Args:
            profile: Candidate profile supplying verified skills and experience.
            job: Target job posting to tailor the application toward.
            tone: Requested writing tone (for example, ``professional``).
            language: Target language for all drafted outreach text.

        Returns:
            A ``(system_prompt, user_prompt)`` tuple for the LLM client.
        """
        system_prompt = (
            "You are an expert technical career coach and executive copywriter. "
            "Draft a truthful, personalized job application grounded strictly in the "
            "candidate's real skills and experience—never invent credentials or leave "
            "placeholders such as [Company Name] or [Your Name]. "
            "Respond ONLY with a valid JSON object containing these exact keys: "
            '"subject_line" (concise email subject), '
            '"cover_letter" (well-structured cover letter >= 150 characters), '
            '"recruiter_email" (short direct email to a hiring manager/recruiter), '
            '"linkedin_message" (concise 20-500 character LinkedIn outreach note), '
            'and "key_talking_points" (list of 3-5 bullet strings).'
        )
        user_payload = {
            "tone": tone,
            "language": language,
            "candidate_profile": profile.model_dump(),
            "job_offer": job.model_dump(),
        }
        user_prompt = (
            f"Draft a tailored application in {language} with a {tone} tone, "
            "returning strictly valid JSON:\n"
            f"{json.dumps(user_payload, indent=2)}"
        )
        return system_prompt, user_prompt

    def _build_runner(
        self,
    ) -> CritiqueLoopRunner[
        tuple[CandidateProfile, JobOffer, str, str],
        ApplicationDraftResult,
    ]:
        """Build the shared LangGraph runner for drafting and self-critique.

        Returns:
            Compiled ``CritiqueLoopRunner`` executing draft retries.
        """
        from job_match_agent.graph.critique_loop import (
            CritiqueLoopRunner,
            append_revision_feedback,
        )

        def generate_draft(
            context: tuple[CandidateProfile, JobOffer, str, str],
            feedback: str,
            attempt: int,
        ) -> ApplicationDraftResult:
            profile, job, tone, language = context
            system_prompt, user_prompt = self.build_prompts(
                profile,
                job,
                tone=tone,
                language=language,
            )
            user_prompt = append_revision_feedback(user_prompt, feedback, attempt)
            payload = _generate_payload_with_client(
                self._llm_client,
                system_prompt,
                user_prompt,
            )
            return ApplicationDraftResult(
                job=job,
                candidate_name=profile.name,
                tone=tone,
                language=language,
                subject_line=payload.subject_line,
                cover_letter=payload.cover_letter,
                recruiter_email=payload.recruiter_email,
                linkedin_message=payload.linkedin_message,
                key_talking_points=payload.key_talking_points,
                draft_attempts=attempt,
            )

        def critique_draft(
            context: tuple[CandidateProfile, JobOffer, str, str],
            result: ApplicationDraftResult,
        ) -> CritiqueVerdict:
            profile, job, _, _ = context
            return self._critic.evaluate(profile, job, result)

        return CritiqueLoopRunner(
            generate_node="generate_draft",
            critique_node="critique_draft",
            generate_fn=generate_draft,
            critique_fn=critique_draft,
            attach_verdict=lambda result, verdict: result.model_copy(
                update={"critique_notes": verdict.feedback}
            ),
            failure_label="Draft generation",
        )

    def draft(
        self,
        profile: CandidateProfile,
        job: JobOffer,
        tone: str = "professional",
        language: str = "English",
        max_retries: int = 2,
    ) -> ApplicationDraftResult:
        """Generate a tailored, self-critiqued application bundle for one job.

        Args:
            profile: Validated ``CandidateProfile`` supplying candidate context.
            job: Target ``JobOffer`` to draft an application for.
            tone: Writing tone (default: ``"professional"``).
            language: Output language (default: ``"English"``).
            max_retries: Maximum generation attempts allowed (default: ``2``).

        Returns:
            Validated ``ApplicationDraftResult`` containing the cover letter,
            recruiter email, LinkedIn message, and critique notes.

        Raises:
            LLMClientError: If the drafting graph finishes without a valid result.
        """
        outcome = self._runner.run(
            (profile, job, tone, language),
            max_retries=max_retries,
        )
        if outcome.result is None:
            raise LLMClientError("Application drafting produced no valid result.")
        return outcome.result

    @property
    def compiled_graph(self) -> Any:
        """Expose the compiled LangGraph draft-and-critique subgraph.

        Returns:
            Compiled LangGraph ``StateGraph`` executing the draft retry loop.
        """
        return self._runner._graph

    def render_mermaid(self) -> str:
        """Render the application drafting self-critique subgraph as Mermaid.

        Returns:
            Mermaid flowchart definition string.
        """
        return self._runner.render_mermaid()
