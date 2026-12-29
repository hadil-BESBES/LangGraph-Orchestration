"""Unit tests for Pydantic v2 models and runtime settings."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from job_match_agent.config import LLMSettings
from job_match_agent.models import (
    CandidateProfile,
    EducationEntry,
    ExperienceEntry,
    JobMatchResult,
    JobOffer,
)


def test_llm_settings_defaults_for_local_ollama() -> None:
    """Empty mapping should resolve to local Ollama defaults."""
    settings = LLMSettings.from_env(env={})
    assert settings.base_url == "http://localhost:11434/v1"
    assert settings.api_key == "ollama"
    assert settings.model == "gemma4:e4b"
    assert settings.temperature == 0.2
    assert settings.masked_api_key() == "ollama"


def test_llm_settings_byok_and_masking() -> None:
    """BYOK env vars should override defaults and mask keys safely."""
    settings = LLMSettings.from_env(
        env={
            "LLM_BASE_URL": "https://api.openai.com/v1",
            "LLM_API_KEY": "demo-token-123456",
            "LLM_MODEL": "gpt-4o-mini",
            "LLM_TEMPERATURE": "0.5",
        }
    )
    assert settings.base_url == "https://api.openai.com/v1"
    assert settings.model == "gpt-4o-mini"
    assert settings.temperature == 0.5
    assert settings.masked_api_key() == "dem***"


def test_llm_settings_rejects_invalid_base_url() -> None:
    """Non-HTTP base URLs should raise a Pydantic ValidationError."""
    with pytest.raises(ValidationError):
        LLMSettings(base_url="ftp://invalid-endpoint")


def test_candidate_profile_validation_edges() -> None:
    """CandidateProfile should reject empty skills and negative experience."""
    profile = CandidateProfile(
        name="Alex",
        title="Python Developer",
        experience_level="Junior",
        years_experience=2,
        skills=["Python", "Pydantic"],
        interests=["AI Agents"],
        keywords=["LLM", "FastAPI"],
        domains=["AI", "SaaS"],
        contract_types=["CDI"],
        preferred_locations=["Paris", "Remote"],
        work_modes=["Hybrid", "Remote"],
    )
    assert profile.languages == ["English"]
    assert profile.experience_level == "Junior"
    assert profile.domains == ["AI", "SaaS"]
    assert profile.contract_types == ["CDI"]

    with pytest.raises(ValidationError):
        CandidateProfile(
            name="Alex",
            title="Python Developer",
            years_experience=-1,
            skills=["Python"],
        )

    with pytest.raises(ValidationError):
        CandidateProfile(
            name="Alex",
            title="Python Developer",
            years_experience=2,
            skills=[],
        )


def test_job_match_result_fit_labels_and_score_bounds() -> None:
    """JobMatchResult should enforce 0-100 scores and compute fit_label."""
    job = JobOffer(
        id="job-1",
        title="Python Engineer",
        company="Acme",
        description="Build Python tools.",
    )
    strong = JobMatchResult(job=job, score=85, tailored_pitch="Great fit.")
    moderate = JobMatchResult(job=job, score=60, tailored_pitch="Decent fit.")
    low = JobMatchResult(job=job, score=25, tailored_pitch="Weak fit.")

    assert strong.fit_label == "Strong Match"
    assert moderate.fit_label == "Moderate Match"
    assert low.fit_label == "Low Match"

    with pytest.raises(ValidationError):
        JobMatchResult(job=job, score=101, tailored_pitch="Out of range.")


def test_candidate_profile_aliases_structured_history_and_literals() -> None:
    """CandidateProfile should normalize EN/FR aliases and validate literals."""
    legacy = CandidateProfile(
        name="Alex",
        title="Python Developer",
        years_experience=2,
        skills=["Python"],
    )
    assert legacy.experiences == []
    assert legacy.education == []
    assert legacy.certifications == []
    assert legacy.excluded_terms == []

    rich = CandidateProfile(
        name="Camille",
        title="ML Engineer",
        experience_level="Confirmé",
        years_experience=4,
        skills=["Python", "PyTorch"],
        work_modes=["télétravail", "hybride", "sur site", "Remote"],
        experiences=[
            ExperienceEntry(
                role="ML Engineer",
                company="AlphaCorp",
                start_date="2022-01",
                end_date="Present",
                highlights=["Cut inference latency by 35%."],
            )
        ],
        education=[
            EducationEntry(
                degree="MSc AI",
                institution="Université Lyon",
                graduation_year="2021",
                field_of_study="Machine Learning",
            )
        ],
        certifications=["AWS Certified ML Specialty"],
        excluded_terms=["unpaid"],
    )
    assert rich.experience_level == "Mid-Level"
    assert rich.work_modes == ["Remote", "Hybrid", "On-site"]
    assert rich.experiences[0].company == "AlphaCorp"
    assert rich.education[0].graduation_year == "2021"
    assert rich.certifications == ["AWS Certified ML Specialty"]
    assert rich.excluded_terms == ["unpaid"]

    assert (
        CandidateProfile(
            name="A",
            title="B",
            experience_level="Stagiaire",
            years_experience=0,
            skills=["Py"],
        ).experience_level
        == "Intern"
    )
    assert (
        CandidateProfile(
            name="A",
            title="B",
            experience_level="Mid",
            years_experience=3,
            skills=["Py"],
        ).experience_level
        == "Mid-Level"
    )
    assert (
        CandidateProfile(
            name="A",
            title="B",
            experience_level="Tech Lead",
            years_experience=6,
            skills=["Py"],
        ).experience_level
        == "Lead"
    )

    with pytest.raises(ValidationError):
        CandidateProfile(
            name="A",
            title="B",
            experience_level="Wizard",
            years_experience=2,
            skills=["Python"],
        )

    with pytest.raises(ValidationError):
        CandidateProfile(
            name="A",
            title="B",
            work_modes=["Spaceship"],
            years_experience=2,
            skills=["Python"],
        )

    coerced = CandidateProfile.model_validate(
        {
            "name": "John Doe",
            "title": "Python Engineer",
            "years_experience": 2.6,
            "skills": ["Python"],
            "mobility": None,
            "summary": None,
            "certifications": None,
            "work_modes": None,
            "languages": None,
            "experiences": [
                {
                    "role": "Backend Dev",
                    "company": None,
                    "start_date": 2021,
                    "end_date": 2023,
                    "highlights": None,
                }
            ],
            "education": [
                {
                    "degree": "MSc CS",
                    "institution": None,
                    "graduation_year": 2022,
                    "field_of_study": None,
                }
            ],
        }
    )
    assert coerced.years_experience == 3
    assert coerced.mobility == ""
    assert coerced.summary == ""
    assert coerced.certifications == []
    assert coerced.work_modes == []
    assert coerced.languages == ["English"]
    assert coerced.experiences[0].company == ""
    assert coerced.experiences[0].start_date == "2021"
    assert coerced.experiences[0].end_date == "2023"
    assert coerced.experiences[0].highlights == []
    assert coerced.education[0].graduation_year == "2022"
    assert coerced.education[0].institution == ""
    assert coerced.education[0].field_of_study == ""


def test_payload_model_coercions_readiness_and_bounds() -> None:
    """Payload models coerce LLM nulls/floats and enforce bounds and tiers."""
    from job_match_agent.models import (
        AgentTask,
        ApplicationDraftPayload,
        ATSCoachingPayload,
        ATSCompatibilityReport,
        LLMJobEvaluation,
        ScopingDecision,
        SkillGapPayload,
        SkillGapReport,
    )

    eval_payload = LLMJobEvaluation.model_validate(
        {
            "score": 84.6,
            "matching_skills": None,
            "missing_skills": None,
            "criteria_alignment": None,
            "tailored_pitch": "Good fit.",
        }
    )
    assert eval_payload.score == 85
    assert eval_payload.matching_skills == []
    assert eval_payload.missing_skills == []
    assert eval_payload.criteria_alignment == ""

    draft_payload = ApplicationDraftPayload.model_validate(
        {
            "subject_line": "Hi",
            "cover_letter": "Letter body.",
            "recruiter_email": "Email body.",
            "linkedin_message": "LinkedIn note.",
            "key_talking_points": None,
        }
    )
    assert draft_payload.key_talking_points == []

    gap_payload = SkillGapPayload.model_validate(
        {
            "priority_missing_skills": None,
            "transferable_strengths": None,
            "cv_bullet_suggestions": None,
            "upskilling_roadmap": None,
            "executive_summary": "Focused growth plan.",
        }
    )
    assert gap_payload.priority_missing_skills == []
    assert gap_payload.transferable_strengths == []
    assert gap_payload.cv_bullet_suggestions == []
    assert gap_payload.upskilling_roadmap == []

    ats_payload = ATSCoachingPayload.model_validate(
        {
            "executive_summary": "Looks good overall.",
            "recommendations": None,
        }
    )
    assert ats_payload.recommendations == []

    task = AgentTask.model_validate(
        {"agent": "agent_matching", "instruction": "Score jobs", "params": None}
    )
    assert task.params == {}

    decision = ScopingDecision.model_validate(
        {
            "action": "direct_reply",
            "reply": "Hello!",
            "tasks": None,
            "reasoning": None,
        }
    )
    assert decision.tasks == []
    assert decision.reasoning == ""

    assert (
        ATSCompatibilityReport(
            source_file="cv.pdf",
            ats_score_percent=80,
            executive_summary="Ready.",
        ).readiness_label
        == "ATS-Ready"
    )
    assert (
        ATSCompatibilityReport(
            source_file="cv.pdf",
            ats_score_percent=65,
            executive_summary="Needs polish.",
        ).readiness_label
        == "Needs Polish"
    )
    assert (
        ATSCompatibilityReport(
            source_file="cv.pdf",
            ats_score_percent=59,
            executive_summary="High risk.",
        ).readiness_label
        == "High Risk"
    )

    with pytest.raises(ValidationError):
        SkillGapReport(
            candidate_name="Alex",
            timeframe_weeks=0,
            executive_summary="Too short timeframe.",
        )
    with pytest.raises(ValidationError):
        SkillGapReport(
            candidate_name="Alex",
            timeframe_weeks=25,
            executive_summary="Too long timeframe.",
        )
