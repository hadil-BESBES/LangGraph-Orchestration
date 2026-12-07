"""Pydantic v2 data models for job-match-agent."""

from __future__ import annotations

import os
from collections.abc import Mapping

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator


class LLMSettings(BaseModel):
    """Runtime settings for connecting to an OpenAI-compatible LLM endpoint."""

    model_config = ConfigDict(str_strip_whitespace=True, frozen=True)

    base_url: str = Field(default="http://localhost:11434/v1", min_length=1)
    api_key: str = Field(default="ollama", min_length=1)
    model: str = Field(default="gemma4:e4b", min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        """Ensure base_url uses http:// or https://."""
        if not value.startswith(("http://", "https://")):
            raise ValueError("base_url must start with 'http://' or 'https://'")
        return value

    def masked_api_key(self) -> str:
        """Return a safe masked representation of the configured API key."""
        if self.api_key == "ollama":
            return "ollama"
        if len(self.api_key) <= 4:
            return "***"
        return f"{self.api_key[:3]}***"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> LLMSettings:
        """Load LLM settings from environment variables or a custom mapping."""
        if env is None:
            load_dotenv(override=False)
            source: Mapping[str, str] = os.environ
        else:
            source = env

        base_url = (
            source.get("LLM_BASE_URL")
            or source.get("OPENAI_BASE_URL")
            or "http://localhost:11434/v1"
        )
        api_key = source.get("LLM_API_KEY") or source.get("OPENAI_API_KEY") or "ollama"
        model = source.get("LLM_MODEL") or "gemma4:e4b"
        raw_temp = source.get("LLM_TEMPERATURE")
        temperature = float(raw_temp) if raw_temp else 0.2

        return cls(
            base_url=base_url,
            api_key=api_key,
            model=model,
            temperature=temperature,
        )


class CandidateProfile(BaseModel):
    """Structured representation of a candidate's skills, criteria, and interests."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(min_length=1)
    title: str = Field(min_length=1)
    experience_level: str = Field(default="Junior", min_length=1)
    years_experience: int = Field(ge=0, le=60)
    skills: list[str] = Field(min_length=1)
    interests: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    domains: list[str] = Field(default_factory=list)
    contract_types: list[str] = Field(default_factory=list)
    preferred_locations: list[str] = Field(default_factory=list)
    work_modes: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=lambda: ["English"])
    summary: str = Field(default="")


class JobOffer(BaseModel):
    """Structured representation of a job posting."""

    model_config = ConfigDict(str_strip_whitespace=True)

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    company: str = Field(min_length=1)
    location: str = Field(default="Remote")
    work_mode: str = Field(default="Unspecified")
    contract_type: str = Field(default="Full-time")
    experience_level: str = Field(default="Unspecified")
    domain: str = Field(default="Technology")
    description: str = Field(min_length=1)
    required_skills: list[str] = Field(default_factory=list)
    url: str | None = Field(default=None)
    source: str = Field(default="local")


class LLMJobEvaluation(BaseModel):
    """Validated JSON evaluation payload returned by the LLM."""

    score: int = Field(ge=0, le=100)
    matching_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    criteria_alignment: str = Field(default="")
    tailored_pitch: str = Field(min_length=1)


class JobMatchResult(BaseModel):
    """Combined job offer and AI compatibility evaluation."""

    job: JobOffer
    score: int = Field(ge=0, le=100)
    matching_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    criteria_alignment: str = Field(default="")
    tailored_pitch: str = Field(min_length=1)

    @property
    def fit_label(self) -> str:
        """Return a human-readable fit category derived from the score."""
        if self.score >= 75:
            return "Strong Match"
        if self.score >= 50:
            return "Moderate Match"
        return "Low Match"
