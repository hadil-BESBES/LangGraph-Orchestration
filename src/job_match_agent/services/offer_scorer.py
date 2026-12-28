"""Core AI job matching and ranking agent."""

from __future__ import annotations

import json

from job_match_agent.models import CandidateProfile, JobOffer
from job_match_agent.services.llm_client import SupportsJsonCompletion


class OfferScorer:
    """Object-oriented scorer that builds rubric prompts for evaluating jobs."""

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


JobMatchAgent = OfferScorer
