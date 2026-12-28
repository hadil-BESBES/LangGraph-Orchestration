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
