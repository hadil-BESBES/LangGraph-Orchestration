"""Core AI job matching and ranking agent."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence

from pydantic import ValidationError

from job_match_agent.llm_client import LLMClientError, SupportsJsonCompletion
from job_match_agent.models import (
    CandidateProfile,
    JobMatchResult,
    JobOffer,
    LLMJobEvaluation,
)


class JobMatchAgent:
    """Object-oriented agent that evaluates and ranks jobs for a candidate."""

    def __init__(self, llm_client: SupportsJsonCompletion) -> None:
        """Initialize the agent with an injected OpenAI-compatible LLM client.

        Args:
            llm_client: Client implementing JSON completion for scoring offers.
        """
        self._llm_client = llm_client

    def build_prompts(
        self, profile: CandidateProfile, job: JobOffer
    ) -> tuple[str, str]:
        """Construct system and user prompts for structured JSON job evaluation.

        Args:
            profile: Structured candidate profile to evaluate against.
            job: Target job offer to score.

        Returns:
            A ``(system_prompt, user_prompt)`` tuple for the LLM client.
        """
        system_prompt = (
            "You are an expert technical career advisor and recruiter. "
            "Evaluate how well the candidate matches the job offer using this "
            "strict 100-point rubric:\n"
            "- Skills & Technical Fit (40 pts): overlap across skills, "
            "experiences, and certifications.\n"
            "- Seniority & Experience Alignment (25 pts): fit between "
            "experience_level, years_experience, and experiences vs the role "
            "(penalize >=2-tier seniority gaps heavily).\n"
            "- Contract, Location & Work Mode Fit (20 pts): match on "
            "contract_types (e.g. CDI, CDD, Full-time, Internship), "
            "preferred_locations/mobility, and work_modes.\n"
            "- Domain, Role & Dealbreaker Alignment (15 pts): match on "
            "target_roles, domains, interests, and education; apply a strong "
            "penalty if any excluded_terms appear in the offer.\n\n"
            "Score calibration anchors:\n"
            "- 85-100: Exceptional fit across all 4 dimensions.\n"
            "- 70-84: Strong fit with minor gaps.\n"
            "- 50-69: Moderate or partial fit.\n"
            "- 25-49: Weak fit or major seniority/contract mismatch.\n"
            "- 0-24: Off-target domain or excluded_terms dealbreaker hit.\n\n"
            "Grounding rules:\n"
            "- Only list skills in matching_skills that are explicitly evidenced "
            "in candidate_profile.\n"
            "- Never list a skill already present in candidate_profile.skills "
            "under missing_skills.\n\n"
            "Respond ONLY with a valid JSON object containing these exact keys: "
            '"score" (integer 0-100), '
            '"matching_skills" (list of strings), '
            '"missing_skills" (list of strings), '
            '"criteria_alignment" (1-2 concise sentences evaluating fit on domain, '
            "contract type, location/work mode, seniority level, and interests), and "
            '"tailored_pitch" (2-3 concise sentences explaining why the candidate fits '
            "and what to highlight in their application)."
        )
        user_payload = {
            "candidate_profile": profile.model_dump(),
            "job_offer": job.model_dump(),
        }
        user_prompt = (
            "Analyze the following candidate profile and job offer, then return JSON:\n"
            f"{json.dumps(user_payload, indent=2)}"
        )
        return system_prompt, user_prompt

    def evaluate_job(self, profile: CandidateProfile, job: JobOffer) -> JobMatchResult:
        """Score a single job offer against the candidate profile.

        Args:
            profile: Candidate profile used as the evaluation baseline.
            job: Job offer to evaluate.

        Returns:
            A validated ``JobMatchResult`` with score, skill gaps, and pitch.

        Raises:
            LLMClientError: If the LLM response violates ``LLMJobEvaluation``.
        """
        system_prompt, user_prompt = self.build_prompts(profile, job)
        raw_json = self._llm_client.complete_json(system_prompt, user_prompt)
        try:
            evaluation = LLMJobEvaluation.model_validate_json(raw_json)
        except ValidationError as exc:
            raise LLMClientError(
                f"LLM output did not match expected evaluation schema: {exc}"
            ) from exc

        return JobMatchResult(
            job=job,
            score=evaluation.score,
            matching_skills=evaluation.matching_skills,
            missing_skills=evaluation.missing_skills,
            criteria_alignment=evaluation.criteria_alignment,
            tailored_pitch=evaluation.tailored_pitch,
        )

    def rank_jobs(
        self,
        profile: CandidateProfile,
        jobs: Sequence[JobOffer],
        min_score: int = 0,
        on_progress: Callable[[int, int, JobOffer], None] | None = None,
    ) -> list[JobMatchResult]:
        """Evaluate, filter, and rank job offers from highest to lowest score.

        Args:
            profile: Candidate profile used for compatibility scoring.
            jobs: Sequence of candidate job offers to evaluate.
            min_score: Minimum score threshold (0-100) required to keep a result.
            on_progress: Optional callback invoked before each offer evaluation
                with ``(current_index, total_jobs, job)``.

        Returns:
            Evaluated ``JobMatchResult`` objects filtered and sorted descending.
        """
        total = len(jobs)
        evaluated: list[JobMatchResult] = []
        for idx, job in enumerate(jobs, start=1):
            if on_progress is not None:
                on_progress(idx, total, job)
            evaluated.append(self.evaluate_job(profile, job))
        filtered = [result for result in evaluated if result.score >= min_score]
        return sorted(filtered, key=lambda result: result.score, reverse=True)
