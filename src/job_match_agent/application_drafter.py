"""LangGraph-orchestrated application drafter with self-critique retries."""

from __future__ import annotations

import json
import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from job_match_agent.llm_client import LLMClientError, SupportsJsonCompletion
from job_match_agent.matching.text import matches_any_synonym
from job_match_agent.models import (
    ApplicationDraftPayload,
    ApplicationDraftResult,
    CandidateProfile,
    CritiqueVerdict,
    JobOffer,
)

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


class DraftWorkerState(TypedDict):
    """State schema for the application drafting and self-critique subgraph.

    Attributes:
        profile (CandidateProfile): Candidate profile grounding the draft.
        job (JobOffer): Target job posting to apply for.
        tone (str): Requested writing tone.
        language (str): Target output language.
        max_retries (int): Maximum generation attempts allowed.
        attempt (int): Current 1-based generation attempt counter.
        critique_feedback (str): Revision guidance from the previous attempt.
        last_error (str): Last error message when JSON/schema validation failed.
        result (ApplicationDraftResult | None): Latest generated draft bundle.
        verdict (CritiqueVerdict | None): Latest quality critique verdict.
    """

    profile: CandidateProfile
    job: JobOffer
    tone: str
    language: str
    max_retries: int
    attempt: int
    critique_feedback: str
    last_error: str
    result: ApplicationDraftResult | None
    verdict: CritiqueVerdict | None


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
        self._graph = self._compile_graph()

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

    def _compile_graph(self) -> Any:
        """Compile the ``generate_draft -> critique_draft`` LangGraph subgraph.

        Returns:
            Compiled LangGraph ``StateGraph`` handling self-critique retries.
        """

        def generate_draft(state: DraftWorkerState) -> dict[str, object]:
            """Generate an application draft and capture schema errors for retry.

            Args:
                state: Current ``DraftWorkerState`` for one drafting run.

            Returns:
                Partial state update with ``attempt``, ``result``, and error info.

            Raises:
                LLMClientError: If all retry attempts fail with schema/client errors.
            """
            attempt = state.get("attempt", 0) + 1
            max_retries = max(1, state.get("max_retries", 2))
            profile = state["profile"]
            job = state["job"]
            tone = state["tone"]
            language = state["language"]

            system_prompt, user_prompt = self.build_prompts(
                profile,
                job,
                tone=tone,
                language=language,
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
                payload = _generate_payload_with_client(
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

            result = ApplicationDraftResult(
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
            return {
                "attempt": attempt,
                "result": result,
                "last_error": "",
            }

        def critique_draft(state: DraftWorkerState) -> dict[str, object]:
            """Validate the latest generated draft and record critique notes.

            Args:
                state: Current ``DraftWorkerState`` after ``generate_draft``.

            Returns:
                Partial state update with ``verdict``, updated ``result``, and
                ``critique_feedback``.
            """
            result = state.get("result")
            if result is None:
                error_msg = state.get("last_error") or "Draft generation failed."
                verdict = CritiqueVerdict(
                    passed=False,
                    issues=[error_msg],
                    feedback=state.get("critique_feedback", error_msg),
                )
                return {
                    "verdict": verdict,
                    "critique_feedback": verdict.feedback,
                }

            verdict = self._critic.evaluate(state["profile"], state["job"], result)
            updated_result = result.model_copy(
                update={"critique_notes": verdict.feedback}
            )
            return {
                "verdict": verdict,
                "result": updated_result,
                "critique_feedback": verdict.feedback,
            }

        def route_after_critique(state: DraftWorkerState) -> str:
            """Route to retry or finish based on the critique verdict and budget.

            Args:
                state: Current ``DraftWorkerState`` after ``critique_draft``.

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

        builder = StateGraph(DraftWorkerState)
        builder.add_node("generate_draft", generate_draft)
        builder.add_node("critique_draft", critique_draft)

        builder.add_edge(START, "generate_draft")
        builder.add_edge("generate_draft", "critique_draft")
        builder.add_conditional_edges(
            "critique_draft",
            route_after_critique,
            {
                "retry": "generate_draft",
                "done": END,
            },
        )
        return builder.compile()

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
        final_state = self._graph.invoke(
            {
                "profile": profile,
                "job": job,
                "tone": tone,
                "language": language,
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
            raise LLMClientError("Application drafting produced no valid result.")
        return result

    def render_mermaid(self) -> str:
        """Render the application drafting self-critique subgraph as Mermaid.

        Returns:
            Mermaid flowchart definition string.
        """
        return str(self._graph.get_graph().draw_mermaid())
