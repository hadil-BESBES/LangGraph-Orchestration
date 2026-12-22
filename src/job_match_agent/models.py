"""Pydantic v2 data models for job-match-agent."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class LLMSettings(BaseModel):
    """Runtime settings for connecting to an OpenAI-compatible LLM endpoint.

    Attributes:
        base_url (str): Base URL of the OpenAI-compatible HTTP endpoint.
        api_key (str): API key or local placeholder token (for example, ``ollama``).
        model (str): Target model identifier served by the endpoint.
        temperature (float): Sampling temperature in the range ``[0.0, 2.0]``.
    """

    model_config = ConfigDict(str_strip_whitespace=True, frozen=True)

    base_url: str = Field(default="http://localhost:11434/v1", min_length=1)
    api_key: str = Field(default="ollama", min_length=1)
    model: str = Field(default="gemma4:e4b", min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        """Ensure base_url uses http:// or https://.

        Args:
            value: Raw base URL string to validate.

        Returns:
            The validated base URL string.

        Raises:
            ValueError: If ``value`` does not start with ``http://`` or ``https://``.
        """
        if not value.startswith(("http://", "https://")):
            raise ValueError("base_url must start with 'http://' or 'https://'")
        return value

    def masked_api_key(self) -> str:
        """Return a safe masked representation of the configured API key.

        Returns:
            A redacted key string safe for terminal display.
        """
        if self.api_key == "ollama":
            return "ollama"
        if len(self.api_key) <= 4:
            return "***"
        return f"{self.api_key[:3]}***"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> LLMSettings:
        """Load LLM settings from environment variables or a custom mapping.

        Args:
            env: Optional mapping of environment variable names to values. When
                omitted, loads ``.env`` and reads ``os.environ``.

        Returns:
            A validated ``LLMSettings`` instance populated from the environment.
        """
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


ExperienceLevel = Literal["Intern", "Junior", "Mid-Level", "Senior", "Lead"]
WorkMode = Literal["Remote", "Hybrid", "On-site"]

_EXPERIENCE_LEVEL_ALIASES: dict[str, ExperienceLevel] = {
    "intern": "Intern",
    "internship": "Intern",
    "stagiaire": "Intern",
    "stage": "Intern",
    "student": "Intern",
    "étudiant": "Intern",
    "etudiant": "Intern",
    "alternant": "Intern",
    "apprentice": "Intern",
    "junior": "Junior",
    "entry": "Junior",
    "entry-level": "Junior",
    "entry level": "Junior",
    "débutant": "Junior",
    "debutant": "Junior",
    "graduate": "Junior",
    "jeune diplômé": "Junior",
    "jeune diplome": "Junior",
    "mid": "Mid-Level",
    "mid-level": "Mid-Level",
    "mid level": "Mid-Level",
    "intermediate": "Mid-Level",
    "confirmé": "Mid-Level",
    "confirme": "Mid-Level",
    "intermédiaire": "Mid-Level",
    "intermediaire": "Mid-Level",
    "senior": "Senior",
    "sr": "Senior",
    "expérimenté": "Senior",
    "experimente": "Senior",
    "lead": "Lead",
    "staff": "Lead",
    "principal": "Lead",
    "architect": "Lead",
    "manager": "Lead",
    "head": "Lead",
    "director": "Lead",
    "tech lead": "Lead",
    "team lead": "Lead",
}

_WORK_MODE_ALIASES: dict[str, WorkMode] = {
    "remote": "Remote",
    "full remote": "Remote",
    "full-remote": "Remote",
    "télétravail": "Remote",
    "teletravail": "Remote",
    "hybrid": "Hybrid",
    "hybride": "Hybrid",
    "on-site": "On-site",
    "onsite": "On-site",
    "on site": "On-site",
    "présentiel": "On-site",
    "presentiel": "On-site",
    "sur site": "On-site",
    "sur-site": "On-site",
}


def _coerce_optional_str(value: object) -> object:
    """Coerce ``None`` or numeric JSON scalars emitted by LLMs into strings.

    Args:
        value: Raw field value prior to Pydantic validation.

    Returns:
        ``""`` for ``None``, stringified value for ``int``/``float`` (excluding
        booleans), or the original value unchanged.
    """
    if value is None:
        return ""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    return value


def _coerce_optional_list(value: object) -> object:
    """Coerce ``None`` emitted by LLMs for optional list fields into ``[]``.

    Args:
        value: Raw field value prior to Pydantic validation.

    Returns:
        An empty list when ``value`` is ``None``, else the original value.
    """
    return [] if value is None else value


def _coerce_rounded_int(value: object) -> object:
    """Coerce non-boolean float JSON numbers emitted by LLMs into rounded ints.

    Args:
        value: Raw field value prior to Pydantic validation.

    Returns:
        Rounded integer when ``value`` is a ``float``, else the original value.
    """
    if isinstance(value, float) and not isinstance(value, bool):
        return round(value)
    return value


class ExperienceEntry(BaseModel):
    """Structured record of one professional experience item from a CV.

    Attributes:
        role (str): Job title held during the role.
        company (str): Employer or organization name.
        start_date (str): Role start date (for example, ``"2022-01"`` or
            ``"Jan 2022"``).
        end_date (str): Role end date or ``"Present"`` when ongoing.
        highlights (list[str]): Concise achievement or responsibility bullets.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    role: str = Field(min_length=1)
    company: str = Field(default="")
    start_date: str = Field(default="")
    end_date: str = Field(default="")
    highlights: list[str] = Field(default_factory=list)

    @field_validator("company", "start_date", "end_date", mode="before")
    @classmethod
    def coerce_optional_str_fields(cls, value: object) -> object:
        """Coerce null or numeric scalars into strings for optional fields.

        Args:
            value: Raw field value supplied before validation.

        Returns:
            Normalized string or original value.
        """
        return _coerce_optional_str(value)

    @field_validator("highlights", mode="before")
    @classmethod
    def coerce_highlights_list(cls, value: object) -> object:
        """Coerce ``None`` into an empty highlights list.

        Args:
            value: Raw highlights value supplied before validation.

        Returns:
            Empty list for ``None`` or original value.
        """
        return _coerce_optional_list(value)


class EducationEntry(BaseModel):
    """Structured record of one academic degree or diploma from a CV.

    Attributes:
        degree (str): Degree title (for example, ``"MSc Computer Science"``).
        institution (str): University, school, or granting institution.
        graduation_year (str): Expected or completed graduation year.
        field_of_study (str): Primary academic major or specialization.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    degree: str = Field(min_length=1)
    institution: str = Field(default="")
    graduation_year: str = Field(default="")
    field_of_study: str = Field(default="")

    @field_validator("institution", "graduation_year", "field_of_study", mode="before")
    @classmethod
    def coerce_optional_str_fields(cls, value: object) -> object:
        """Coerce null or numeric scalars (such as year integers) into strings.

        Args:
            value: Raw field value supplied before validation.

        Returns:
            Normalized string or original value.
        """
        return _coerce_optional_str(value)


class CandidateProfile(BaseModel):
    """Structured representation of a candidate's skills, criteria, and interests.

    Attributes:
        name (str): Candidate full name.
        title (str): Current or target job title.
        target_roles (list[str]): Target or researched job titles (for example,
            ``["AI Engineer", "Backend Developer"]``).
        experience_level (ExperienceLevel): Canonical seniority tier
            (``"Intern"``, ``"Junior"``, ``"Mid-Level"``, ``"Senior"``, or
            ``"Lead"``).
        years_experience (int): Total years of relevant experience (0-60).
        skills (list[str]): Core technical and domain skills.
        interests (list[str]): Career interests or focus areas.
        keywords (list[str]): Search keywords for job matching.
        domains (list[str]): Target industry domains.
        contract_types (list[str]): Desired contract types (for example, ``CDI``).
        preferred_locations (list[str]): Preferred cities, countries, or ``Remote``.
        mobility (str): Optional geographic mobility note (for example,
            ``"Île-de-France"`` or ``"EU Relocation"``).
        work_modes (list[WorkMode]): Preferred canonical work modes
            (``"Remote"``, ``"Hybrid"``, ``"On-site"``).
        languages (list[str]): Spoken or working languages.
        summary (str): Short narrative summary of the candidate profile.
        experiences (list[ExperienceEntry]): Structured work history entries.
        education (list[EducationEntry]): Structured education/degree entries.
        certifications (list[str]): Relevant technical or industry certifications.
        excluded_terms (list[str]): Optional dealbreaker keywords to avoid.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(min_length=1)
    title: str = Field(min_length=1)
    target_roles: list[str] = Field(default_factory=list)
    experience_level: ExperienceLevel = Field(default="Junior")
    years_experience: int = Field(ge=0, le=60)
    skills: list[str] = Field(min_length=1)
    interests: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    domains: list[str] = Field(default_factory=list)
    contract_types: list[str] = Field(default_factory=list)
    preferred_locations: list[str] = Field(default_factory=list)
    mobility: str = Field(default="")
    work_modes: list[WorkMode] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=lambda: ["English"])
    summary: str = Field(default="")
    experiences: list[ExperienceEntry] = Field(default_factory=list)
    education: list[EducationEntry] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    excluded_terms: list[str] = Field(default_factory=list)

    @field_validator("experience_level", mode="before")
    @classmethod
    def normalize_experience_level(cls, value: object) -> object:
        """Normalize recognized EN/FR seniority aliases to canonical literals.

        Args:
            value: Raw seniority value supplied before Literal validation.

        Returns:
            Canonical ``ExperienceLevel`` string when matched, else raw value.
        """
        if not isinstance(value, str):
            return value
        cleaned = value.strip()
        return _EXPERIENCE_LEVEL_ALIASES.get(cleaned.lower(), cleaned)

    @field_validator("mobility", "summary", mode="before")
    @classmethod
    def coerce_optional_str_fields(cls, value: object) -> object:
        """Coerce null or numeric scalars into strings for optional text fields.

        Args:
            value: Raw field value supplied before validation.

        Returns:
            Normalized string or original value.
        """
        return _coerce_optional_str(value)

    @field_validator(
        "target_roles",
        "interests",
        "keywords",
        "domains",
        "contract_types",
        "preferred_locations",
        "experiences",
        "education",
        "certifications",
        "excluded_terms",
        mode="before",
    )
    @classmethod
    def coerce_optional_list_fields(cls, value: object) -> object:
        """Coerce ``None`` into empty lists for optional sequence fields.

        Args:
            value: Raw field value supplied before validation.

        Returns:
            Empty list for ``None`` or original value.
        """
        return _coerce_optional_list(value)

    @field_validator("languages", mode="before")
    @classmethod
    def coerce_languages_default(cls, value: object) -> object:
        """Default ``None`` languages emitted by LLMs to ``["English"]``.

        Args:
            value: Raw languages value supplied before validation.

        Returns:
            ``["English"]`` when ``value`` is ``None``, else original value.
        """
        return ["English"] if value is None else value

    @field_validator("years_experience", mode="before")
    @classmethod
    def coerce_years_experience(cls, value: object) -> object:
        """Round float years of experience emitted by LLMs to an integer.

        Args:
            value: Raw years_experience value supplied before validation.

        Returns:
            Rounded integer for ``float`` inputs, else original value.
        """
        return _coerce_rounded_int(value)

    @field_validator("work_modes", mode="before")
    @classmethod
    def normalize_work_modes_list(cls, value: object) -> object:
        """Normalize recognized EN/FR work-mode aliases and deduplicate entries.

        Args:
            value: Raw work-mode sequence supplied before Literal validation.

        Returns:
            Deduplicated list with known aliases mapped to canonical
            ``WorkMode`` literals, or raw value if not a list/tuple/set.
        """
        if value is None:
            return []
        if not isinstance(value, (list, tuple, set)):
            return value
        normalized: list[object] = []
        seen: set[str] = set()
        for item in value:
            if not isinstance(item, str):
                normalized.append(item)
                continue
            cleaned = item.strip()
            if not cleaned:
                continue
            canonical = _WORK_MODE_ALIASES.get(cleaned.lower(), cleaned)
            key = canonical.lower()
            if key not in seen:
                seen.add(key)
                normalized.append(canonical)
        return normalized


class JobOffer(BaseModel):
    """Structured representation of a job posting.

    Attributes:
        id (str): Unique job identifier within its source.
        title (str): Job posting title.
        company (str): Hiring company name.
        location (str): Geographic location or ``Remote``.
        work_mode (str): Work arrangement (``Remote``, ``Hybrid``, ``On-site``).
        contract_type (str): Employment contract type.
        experience_level (str): Expected seniority level.
        domain (str): Industry or technical domain.
        description (str): Full job description text.
        required_skills (list[str]): Listed required or tagged skills.
        url (str | None): Optional public URL to the job posting.
        source (str): Origin feed or loader identifier.
    """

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
    """Validated JSON evaluation payload returned by the LLM.

    Attributes:
        score (int): Compatibility score from 0 to 100.
        matching_skills (list[str]): Candidate skills aligned with the offer.
        missing_skills (list[str]): Offer skills missing from the candidate profile.
        criteria_alignment (str): Summary of alignment across job-search criteria.
        tailored_pitch (str): Concise application pitch tailored to the offer.
    """

    score: int = Field(ge=0, le=100)
    matching_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    criteria_alignment: str = Field(default="")
    tailored_pitch: str = Field(min_length=1)

    @field_validator("criteria_alignment", mode="before")
    @classmethod
    def coerce_criteria_alignment(cls, value: object) -> object:
        """Coerce null or numeric scalars into strings for criteria_alignment.

        Args:
            value: Raw criteria_alignment value supplied before validation.

        Returns:
            Normalized string or original value.
        """
        return _coerce_optional_str(value)

    @field_validator("matching_skills", "missing_skills", mode="before")
    @classmethod
    def coerce_skill_lists(cls, value: object) -> object:
        """Coerce ``None`` into empty lists for skill fields.

        Args:
            value: Raw skill list value supplied before validation.

        Returns:
            Empty list for ``None`` or original value.
        """
        return _coerce_optional_list(value)

    @field_validator("score", mode="before")
    @classmethod
    def coerce_score(cls, value: object) -> object:
        """Round float compatibility scores emitted by LLMs to integers.

        Args:
            value: Raw score value supplied before validation.

        Returns:
            Rounded integer for ``float`` inputs, else original value.
        """
        return _coerce_rounded_int(value)


class CritiqueVerdict(BaseModel):
    """Structured quality verdict produced by the self-critique node.

    Attributes:
        passed (bool): Whether the evaluation met all quality and consistency checks.
        issues (list[str]): Specific validation or consistency defects discovered.
        feedback (str): Actionable correction instructions for retry attempts.
    """

    passed: bool
    issues: list[str] = Field(default_factory=list)
    feedback: str = Field(default="")


class JobMatchResult(BaseModel):
    """Combined job offer and AI compatibility evaluation.

    Attributes:
        job (JobOffer): Evaluated job posting.
        score (int): Compatibility score from 0 to 100.
        matching_skills (list[str]): Candidate skills aligned with the offer.
        missing_skills (list[str]): Offer skills missing from the candidate profile.
        criteria_alignment (str): Summary of alignment across job-search criteria.
        tailored_pitch (str): Concise application pitch tailored to the offer.
        critique_notes (str): Notes recorded by the self-critique validator.
        evaluation_attempts (int): Number of evaluation attempts performed.
    """

    job: JobOffer
    score: int = Field(ge=0, le=100)
    matching_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    criteria_alignment: str = Field(default="")
    tailored_pitch: str = Field(min_length=1)
    critique_notes: str = Field(default="")
    evaluation_attempts: int = Field(default=1, ge=1)

    @property
    def fit_label(self) -> str:
        """Human-readable fit category derived from the score.

        Returns:
            One of ``Strong Match``, ``Moderate Match``, or ``Low Match``.
        """
        if self.score >= 75:
            return "Strong Match"
        if self.score >= 50:
            return "Moderate Match"
        return "Low Match"


class ToolDescriptor(BaseModel):
    """Metadata describing a single LangGraph or MCP agent capability.

    Attributes:
        name (str): Unique tool identifier.
        description (str): Concise summary of the tool's inputs and purpose.
        uses_llm (bool): Whether invoking the tool triggers an LLM call.
    """

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    uses_llm: bool = Field(default=False)


class ApplicationDraftPayload(BaseModel):
    """Validated JSON payload returned by the LLM for application drafting.

    Attributes:
        subject_line (str): Concise email subject line for the application.
        cover_letter (str): Tailored cover letter grounded in candidate skills.
        recruiter_email (str): Short direct outreach email to a recruiter.
        linkedin_message (str): Concise LinkedIn connection or InMail note.
        key_talking_points (list[str]): Highlighted bullet points to emphasize.
    """

    subject_line: str = Field(min_length=1)
    cover_letter: str = Field(min_length=1)
    recruiter_email: str = Field(min_length=1)
    linkedin_message: str = Field(min_length=1)
    key_talking_points: list[str] = Field(default_factory=list)

    @field_validator("key_talking_points", mode="before")
    @classmethod
    def coerce_talking_points(cls, value: object) -> object:
        """Coerce ``None`` into an empty list for key_talking_points.

        Args:
            value: Raw key_talking_points value supplied before validation.

        Returns:
            Empty list for ``None`` or original value.
        """
        return _coerce_optional_list(value)


class ApplicationDraftResult(BaseModel):
    """Complete tailored application bundle with self-critique metadata.

    Attributes:
        job (JobOffer): Target job posting used for drafting.
        candidate_name (str): Candidate name from the source profile.
        tone (str): Requested writing tone (for example, ``professional``).
        language (str): Target output language (for example, ``English``).
        subject_line (str): Concise email subject line for the application.
        cover_letter (str): Tailored cover letter grounded in candidate skills.
        recruiter_email (str): Short direct outreach email to a recruiter.
        linkedin_message (str): Concise LinkedIn connection or InMail note.
        key_talking_points (list[str]): Highlighted bullet points to emphasize.
        critique_notes (str): Verdict feedback recorded by ``DraftCritic``.
        draft_attempts (int): Number of generation attempts performed.
    """

    job: JobOffer
    candidate_name: str = Field(min_length=1)
    tone: str = Field(default="professional", min_length=1)
    language: str = Field(default="English", min_length=1)
    subject_line: str = Field(min_length=1)
    cover_letter: str = Field(min_length=1)
    recruiter_email: str = Field(min_length=1)
    linkedin_message: str = Field(min_length=1)
    key_talking_points: list[str] = Field(default_factory=list)
    critique_notes: str = Field(default="")
    draft_attempts: int = Field(default=1, ge=1)


class CVBulletSuggestion(BaseModel):
    """Tailored CV bullet rewrite addressing a specific target skill.

    Attributes:
        target_skill (str): Target role skill or requirement addressed.
        suggested_bullet (str): Action-oriented resume bullet suggestion.
        rationale (str): Brief explanation of why the rewrite boosts alignment.
    """

    target_skill: str = Field(min_length=1)
    suggested_bullet: str = Field(min_length=1)
    rationale: str = Field(default="")


class RoadmapMilestone(BaseModel):
    """Weekly upskilling milestone inside a personalized skill-gap roadmap.

    Attributes:
        week (str): Timeframe label (for example, ``Week 1`` or ``Weeks 1-2``).
        focus_skill (str): Primary skill or technology targeted in this phase.
        action_items (list[str]): Concrete study or hands-on implementation tasks.
        deliverable (str): Tangible portfolio or proof artifact to complete.
    """

    week: str = Field(min_length=1)
    focus_skill: str = Field(min_length=1)
    action_items: list[str] = Field(min_length=1)
    deliverable: str = Field(min_length=1)


class SkillGapPayload(BaseModel):
    """Validated JSON payload returned by the LLM for CV tailoring & roadmaps.

    Attributes:
        priority_missing_skills (list[str]): Highest-impact missing skills.
        transferable_strengths (list[str]): Existing skills transferring cleanly.
        cv_bullet_suggestions (list[CVBulletSuggestion]): Tailored CV rewrites.
        upskilling_roadmap (list[RoadmapMilestone]): Prioritized weekly roadmap.
        executive_summary (str): Concise strategic summary of CV positioning.
    """

    priority_missing_skills: list[str] = Field(default_factory=list)
    transferable_strengths: list[str] = Field(default_factory=list)
    cv_bullet_suggestions: list[CVBulletSuggestion] = Field(default_factory=list)
    upskilling_roadmap: list[RoadmapMilestone] = Field(default_factory=list)
    executive_summary: str = Field(min_length=1)

    @field_validator(
        "priority_missing_skills",
        "transferable_strengths",
        "cv_bullet_suggestions",
        "upskilling_roadmap",
        mode="before",
    )
    @classmethod
    def coerce_optional_list_fields(cls, value: object) -> object:
        """Coerce ``None`` into empty lists for optional skill-gap sequences.

        Args:
            value: Raw list value supplied before validation.

        Returns:
            Empty list for ``None`` or original value.
        """
        return _coerce_optional_list(value)


class SkillGapReport(BaseModel):
    """Complete CV tailoring and upskilling roadmap report with critique notes.

    Attributes:
        candidate_name (str): Candidate name from the source profile.
        target_roles (list[str]): Target job titles and companies analyzed.
        timeframe_weeks (int): Target roadmap horizon in weeks (1-24).
        priority_missing_skills (list[str]): Highest-impact missing skills.
        transferable_strengths (list[str]): Existing skills transferring cleanly.
        cv_bullet_suggestions (list[CVBulletSuggestion]): Tailored CV rewrites.
        upskilling_roadmap (list[RoadmapMilestone]): Prioritized weekly roadmap.
        executive_summary (str): Concise strategic summary of CV positioning.
        critique_notes (str): Verdict feedback recorded by ``SkillGapCritic``.
        analysis_attempts (int): Number of analysis attempts performed.
    """

    candidate_name: str = Field(min_length=1)
    target_roles: list[str] = Field(default_factory=list)
    timeframe_weeks: int = Field(default=4, ge=1, le=24)
    priority_missing_skills: list[str] = Field(default_factory=list)
    transferable_strengths: list[str] = Field(default_factory=list)
    cv_bullet_suggestions: list[CVBulletSuggestion] = Field(default_factory=list)
    upskilling_roadmap: list[RoadmapMilestone] = Field(default_factory=list)
    executive_summary: str = Field(min_length=1)
    critique_notes: str = Field(default="")
    analysis_attempts: int = Field(default=1, ge=1)


class CompanySearchResult(BaseModel):
    """Single public search hit describing a hiring company.

    Attributes:
        title (str): Result title or topic heading.
        url (str): Clean destination URL for the source page.
        snippet (str): Concise plain-text summary snippet.
        source (str): Search backend identifier (for example, ``duckduckgo_html``).
    """

    title: str = Field(min_length=1)
    url: str = Field(default="")
    snippet: str = Field(default="")
    source: str = Field(default="duckduckgo_html")


class CompanySummaryPayload(BaseModel):
    """Validated JSON payload returned by an LLM when summarizing company data.

    Attributes:
        overview (str): Concise 2-3 sentence company engineering/product overview.
        key_highlights (list[str]): Notable product, engineering, or hiring points.
        tech_signals (list[str]): Technologies and frameworks identified.
    """

    overview: str = Field(min_length=1)
    key_highlights: list[str] = Field(default_factory=list)
    tech_signals: list[str] = Field(default_factory=list)


class CompanyResearchBrief(BaseModel):
    """Complete company research brief grounded in DuckDuckGo search results.

    Attributes:
        company (str): Researched company name.
        focus (str): Search focus keywords applied to the query.
        query (str): Exact search query sent to DuckDuckGo.
        overview (str): Synthesized or snippet-derived company overview.
        key_highlights (list[str]): Key takeaways extracted from search hits.
        tech_signals (list[str]): Detected engineering and AI stack technologies.
        sources (list[CompanySearchResult]): Retrieved public search references.
        used_llm_summary (bool): Whether an LLM synthesized the overview.
        warnings (list[str]): Non-fatal search or synthesis warnings.
    """

    company: str = Field(min_length=1)
    focus: str = Field(default="")
    query: str = Field(min_length=1)
    overview: str = Field(default="")
    key_highlights: list[str] = Field(default_factory=list)
    tech_signals: list[str] = Field(default_factory=list)
    sources: list[CompanySearchResult] = Field(default_factory=list)
    used_llm_summary: bool = Field(default=False)
    warnings: list[str] = Field(default_factory=list)


class ATSCheckItem(BaseModel):
    """Single deterministic ATS compatibility audit category result.

    Attributes:
        category (str): Audited ATS category name.
        passed (bool): Whether the CV met the category threshold.
        score_awarded (int): Points earned in this category.
        max_score (int): Maximum points possible in this category.
        detail (str): Explanation of detected signals or gaps.
    """

    category: str = Field(min_length=1)
    passed: bool
    score_awarded: int = Field(ge=0)
    max_score: int = Field(ge=1)
    detail: str = Field(min_length=1)


class ATSRecommendation(BaseModel):
    """Concrete prioritized recommendation to improve CV ATS compatibility.

    Attributes:
        priority (str): Severity tier (``high``, ``medium``, or ``low``).
        category (str): Related ATS category (for example, ``Contact Info``).
        issue (str): Specific compatibility defect or missing signal.
        suggested_fix (str): Actionable change to make the CV more ATS-friendly.
    """

    priority: str = Field(default="medium", min_length=1)
    category: str = Field(min_length=1)
    issue: str = Field(min_length=1)
    suggested_fix: str = Field(min_length=1)


class ATSCoachingPayload(BaseModel):
    """Validated JSON payload returned by an LLM during ATS coaching.

    Attributes:
        executive_summary (str): Concise overall ATS readiness summary.
        recommendations (list[ATSRecommendation]): Prioritized actionable fixes.
    """

    executive_summary: str = Field(min_length=1)
    recommendations: list[ATSRecommendation] = Field(default_factory=list)

    @field_validator("recommendations", mode="before")
    @classmethod
    def coerce_recommendations(cls, value: object) -> object:
        """Coerce ``None`` into an empty list for ATS recommendations.

        Args:
            value: Raw recommendations value supplied before validation.

        Returns:
            Empty list for ``None`` or original value.
        """
        return _coerce_optional_list(value)


class ATSCompatibilityReport(BaseModel):
    """Complete ATS CV compatibility audit report with percentage score and fixes.

    Attributes:
        source_file (str): Path or filename of the audited CV document.
        ats_score_percent (int): Overall ATS compatibility score from 0 to 100.
        keyword_match_percent (int | None): Optional target-offer keyword match %.
        page_count (int): Number of pages detected in the CV document.
        word_count (int): Total extractable word count.
        detected_sections (list[str]): Standard ATS sections detected.
        missing_sections (list[str]): Standard ATS sections not found.
        matched_keywords (list[str]): Target offer keywords found in the CV.
        missing_keywords (list[str]): Target offer keywords absent from the CV.
        checks (list[ATSCheckItem]): Per-category deterministic score breakdown.
        recommendations (list[ATSRecommendation]): Prioritized improvement steps.
        executive_summary (str): Overall summary of ATS readiness and top fixes.
        used_llm_coaching (bool): Whether an LLM refined recommendations.
        critique_notes (str): Self-critique verdict notes when coaching ran.
        analysis_attempts (int): Number of coaching attempts performed.
    """

    source_file: str = Field(min_length=1)
    ats_score_percent: int = Field(ge=0, le=100)
    keyword_match_percent: int | None = Field(default=None, ge=0, le=100)
    page_count: int = Field(default=1, ge=0)
    word_count: int = Field(default=0, ge=0)
    detected_sections: list[str] = Field(default_factory=list)
    missing_sections: list[str] = Field(default_factory=list)
    matched_keywords: list[str] = Field(default_factory=list)
    missing_keywords: list[str] = Field(default_factory=list)
    checks: list[ATSCheckItem] = Field(default_factory=list)
    recommendations: list[ATSRecommendation] = Field(default_factory=list)
    executive_summary: str = Field(min_length=1)
    used_llm_coaching: bool = Field(default=False)
    critique_notes: str = Field(default="")
    analysis_attempts: int = Field(default=1, ge=1)

    @property
    def readiness_label(self) -> str:
        """Human-readable ATS readiness tier derived from ats_score_percent.

        Returns:
            One of ``ATS-Ready``, ``Needs Polish``, or ``High Risk``.
        """
        if self.ats_score_percent >= 80:
            return "ATS-Ready"
        if self.ats_score_percent >= 60:
            return "Needs Polish"
        return "High Risk"


ExecutorAgentRole = Literal[
    "agent_discovery",
    "agent_matching",
    "agent_profile",
    "agent_cv",
    "agent_application",
]
AgentRole = Literal[
    "scoping_agent",
    "agent_discovery",
    "agent_matching",
    "agent_profile",
    "agent_cv",
    "agent_application",
]
ScopingAction = Literal["direct_reply", "clarify", "delegate"]


class AgentSpec(BaseModel):
    """Immutable specification defining one agent's scope, actions, and tools.

    Attributes:
        role (AgentRole): Canonical graph node identifier for the agent.
        display_name (str): Human-readable title displayed in CLI/docs.
        scope (str): Clear boundary of what the agent is responsible for.
        actions (tuple[str, ...]): Defined actions the agent is authorized to
            perform.
        allowed_tools (tuple[str, ...]): Hard-enforced allowlist of ``@tool``
            names bound to this agent (empty for ``scoping_agent``).
        recommended_tier (str): Suggested model capability tier for this role.
    """

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    role: AgentRole
    display_name: str = Field(min_length=1)
    scope: str = Field(min_length=1)
    actions: tuple[str, ...] = Field(default_factory=tuple)
    allowed_tools: tuple[str, ...] = Field(default_factory=tuple)
    recommended_tier: str = Field(default="")


AGENT_LLM_ENV_PREFIXES: dict[AgentRole, str] = {
    "scoping_agent": "SCOPING_AGENT_LLM",
    "agent_discovery": "DISCOVERY_AGENT_LLM",
    "agent_matching": "MATCHING_AGENT_LLM",
    "agent_profile": "PROFILE_AGENT_LLM",
    "agent_cv": "CV_AGENT_LLM",
    "agent_application": "APPLICATION_AGENT_LLM",
}


class AgentLLMSettings(BaseModel):
    """Per-agent LLM endpoint, model, and API key configuration with inheritance.

    Attributes:
        default (LLMSettings): Global fallback configuration loaded from
            ``LLM_*`` environment variables.
        by_role (dict[AgentRole, LLMSettings]): Resolved ``LLMSettings`` per
            agent role, inheriting unset fields from ``default``.
    """

    model_config = ConfigDict(frozen=True)

    default: LLMSettings = Field(default_factory=LLMSettings)
    by_role: dict[AgentRole, LLMSettings] = Field(default_factory=dict)

    def for_role(self, role: AgentRole) -> LLMSettings:
        """Return resolved ``LLMSettings`` for the requested agent role.

        Args:
            role: Canonical agent role identifier.

        Returns:
            Role-specific ``LLMSettings`` when configured, else ``default``.
        """
        return self.by_role.get(role, self.default)

    def has_custom_override(self, role: AgentRole) -> bool:
        """Check whether an agent role differs from the global default settings.

        Args:
            role: Canonical agent role identifier.

        Returns:
            ``True`` if the role has custom base URL, key, model, or temperature.
        """
        return self.for_role(role) != self.default

    @classmethod
    def from_default(cls, settings: LLMSettings) -> AgentLLMSettings:
        """Build an ``AgentLLMSettings`` applying one config to every agent role.

        Args:
            settings: Shared ``LLMSettings`` used for ``default`` and all roles.

        Returns:
            A new ``AgentLLMSettings`` mapping every role to ``settings``.
        """
        return cls(
            default=settings,
            by_role={role: settings for role in AGENT_LLM_ENV_PREFIXES},
        )

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
    ) -> AgentLLMSettings:
        """Load global fallback and per-agent LLM overrides from environment.

        Args:
            env: Optional environment mapping for testing. When omitted, loads
                ``.env`` via ``load_dotenv`` and reads ``os.environ``.

        Returns:
            Validated ``AgentLLMSettings`` with field-level inheritance from
            ``default``.
        """
        if env is None:
            load_dotenv(override=False)
            source: Mapping[str, str] = os.environ
        else:
            source = env

        default = LLMSettings.from_env(env=source)
        by_role: dict[AgentRole, LLMSettings] = {}
        for role, prefix in AGENT_LLM_ENV_PREFIXES.items():
            raw_temp = source.get(f"{prefix}_TEMPERATURE")
            temperature = float(raw_temp) if raw_temp else default.temperature
            by_role[role] = LLMSettings(
                base_url=source.get(f"{prefix}_BASE_URL") or default.base_url,
                api_key=source.get(f"{prefix}_API_KEY") or default.api_key,
                model=source.get(f"{prefix}_MODEL") or default.model,
                temperature=temperature,
            )

        return cls(default=default, by_role=by_role)

    def with_global_override(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
    ) -> AgentLLMSettings:
        """Apply explicit CLI overrides uniformly across default and all roles.

        Args:
            base_url: Optional endpoint base URL override.
            api_key: Optional API key override.
            model: Optional model name override.
            temperature: Optional sampling temperature override.

        Returns:
            A new validated ``AgentLLMSettings`` containing applied overrides.
        """
        updates: dict[str, object] = {}
        if base_url is not None:
            updates["base_url"] = base_url
        if api_key is not None:
            updates["api_key"] = api_key
        if model is not None:
            updates["model"] = model
        if temperature is not None:
            updates["temperature"] = temperature
        if not updates:
            return self

        new_default = LLMSettings.model_validate(
            {**self.default.model_dump(), **updates}
        )
        new_by_role: dict[AgentRole, LLMSettings] = {
            role: LLMSettings.model_validate(
                {**self.for_role(role).model_dump(), **updates}
            )
            for role in AGENT_LLM_ENV_PREFIXES
        }
        return AgentLLMSettings(default=new_default, by_role=new_by_role)


class AgentTask(BaseModel):
    """A scoped task assigned by the scoping agent to one executor agent.

    Attributes:
        agent (ExecutorAgentRole): Target executor agent role.
        instruction (str): Focused task prompt passed to the executor agent.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    agent: ExecutorAgentRole
    instruction: str = Field(min_length=1)


class ScopingDecision(BaseModel):
    """Validated routing decision emitted by the scoping agent.

    Attributes:
        action (ScopingAction): Routing outcome (``direct_reply``, ``clarify``,
            or ``delegate``).
        reply (str): Direct greeting, clarification question, or out-of-scope
            response when ``action`` is ``direct_reply`` or ``clarify``.
        tasks (list[AgentTask]): Ordered list of executor tasks when
            ``action`` is ``delegate``.
        reasoning (str): Brief routing rationale for observability and testing.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    action: ScopingAction
    reply: str = Field(default="")
    tasks: list[AgentTask] = Field(default_factory=list)
    reasoning: str = Field(default="")

    @field_validator("reply", "reasoning", mode="before")
    @classmethod
    def coerce_optional_str_fields(cls, value: object) -> object:
        """Coerce null or numeric scalars into strings for reply and reasoning.

        Args:
            value: Raw field value supplied before validation.

        Returns:
            Normalized string or original value.
        """
        return _coerce_optional_str(value)

    @field_validator("tasks", mode="before")
    @classmethod
    def coerce_tasks_list(cls, value: object) -> object:
        """Coerce ``None`` into an empty list for delegated tasks.

        Args:
            value: Raw tasks value supplied before validation.

        Returns:
            Empty list for ``None`` or original value.
        """
        return _coerce_optional_list(value)

    @model_validator(mode="after")
    def validate_action_payload(self) -> ScopingDecision:
        """Ensure delegated decisions carry tasks and direct replies carry text.

        Returns:
            The validated ``ScopingDecision`` instance.

        Raises:
            ValueError: If ``delegate`` has no tasks or ``direct_reply`` /
                ``clarify`` has an empty ``reply``.
        """
        if self.action == "delegate" and not self.tasks:
            raise ValueError("action='delegate' requires at least one task.")
        if self.action in {"direct_reply", "clarify"} and not self.reply.strip():
            raise ValueError(
                f"action='{self.action}' requires a non-empty reply string."
            )
        return self


class ExecutorTrace(BaseModel):
    """Execution record produced by a single specialized executor agent.

    Attributes:
        agent (ExecutorAgentRole): Executor role that handled the task.
        instruction (str): Scoped instruction assigned to the executor.
        reply (str): Final natural-language output returned by the executor.
        tool_calls_made (list[str]): Ordered names of allowed tools invoked.
        tool_outputs (list[dict[str, Any]]): Parsed JSON payloads emitted by
            invoked tool calls (each entry holds ``tool`` and ``output``).
    """

    agent: ExecutorAgentRole
    instruction: str = Field(min_length=1)
    reply: str = Field(default="")
    tool_calls_made: list[str] = Field(default_factory=list)
    tool_outputs: list[dict[str, Any]] = Field(default_factory=list)


class MultiAgentTurnResult(BaseModel):
    """Structured outcome of one user turn through the multi-agent graph.

    Attributes:
        action (ScopingAction): Routing action chosen by the scoping agent.
        reply (str): Final assistant reply shown to the user.
        agents_invoked (list[ExecutorAgentRole]): Ordered executor roles that
            executed during this turn.
        tool_calls_made (list[str]): Flattened list of tool names invoked across
            all executed agents.
        traces (list[ExecutorTrace]): Per-executor execution traces for auditing
            and unit testing.
        thread_id (str): LangGraph checkpoint thread identifier.
    """

    action: ScopingAction
    reply: str
    agents_invoked: list[ExecutorAgentRole] = Field(default_factory=list)
    tool_calls_made: list[str] = Field(default_factory=list)
    traces: list[ExecutorTrace] = Field(default_factory=list)
    thread_id: str = Field(default="default", min_length=1)
