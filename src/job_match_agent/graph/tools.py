"""Clear LangChain/LangGraph @tool definitions exposing agent capabilities."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from uuid import uuid4

from langchain_core.tools import BaseTool, tool

from job_match_agent.agents.matching_workflow import MatchingWorkflow
from job_match_agent.config.llm_config import AgentLLMSettings, AgentRole, LLMSettings
from job_match_agent.models import (
    ApplicationDraftResult,
    ATSCompatibilityReport,
    CandidateProfile,
    CompanyResearchBrief,
    SkillGapReport,
    ToolDescriptor,
)
from job_match_agent.services.application_drafter import ApplicationDrafter
from job_match_agent.services.ats_checker import ATSCompatibilityChecker
from job_match_agent.services.company_researcher import CompanyResearcher
from job_match_agent.services.cv_parser import (
    CVProfileParser,
    format_profile_highlights,
    normalize_contract_types,
    normalize_work_modes,
)
from job_match_agent.services.job_boards import (
    JsonJobSource,
    MultiSourceJobAggregator,
    ProfileLoader,
)
from job_match_agent.services.llm_client import SupportsJsonCompletion
from job_match_agent.services.offer_loader import SingleOfferLoader
from job_match_agent.services.skill_gap_advisor import SkillGapAdvisor
from job_match_agent.services.text_matching import profile_relevance_score

TOOL_CATALOG: tuple[ToolDescriptor, ...] = (
    ToolDescriptor(
        name="list_job_sources",
        description=(
            "Metadata only. Returns available free job boards, masked LLM "
            "settings, and registered agent tool capabilities (no LLM call)."
        ),
        uses_llm=False,
    ),
    ToolDescriptor(
        name="search_job_offers",
        description=(
            "Retrieval and Stage-1 pre-ranking only. Fetches job offers from "
            "local JSON or live APIs (5 zero-key global boards + optional "
            "France Travail & Adzuna FR/EU) without calling the LLM."
        ),
        uses_llm=False,
    ),
    ToolDescriptor(
        name="import_cv_profile",
        description=(
            "Parses a candidate CV PDF into a validated CandidateProfile JSON "
            "with bilingual normalization and deterministic contract/experience "
            "enrichment."
        ),
        uses_llm=True,
    ),
    ToolDescriptor(
        name="get_candidate_profile",
        description=(
            "Reads a saved CandidateProfile JSON and returns the full profile "
            "plus formatted highlights (no LLM call)."
        ),
        uses_llm=False,
    ),
    ToolDescriptor(
        name="update_candidate_profile",
        description=(
            "Updates specific fields of a saved CandidateProfile JSON (roles, "
            "contracts, seniority, experience, locations, mobility, work modes, "
            "skills), re-validates via Pydantic v2, and saves it (no LLM call)."
        ),
        uses_llm=False,
    ),
    ToolDescriptor(
        name="match_and_rank_jobs",
        description=(
            "Full LangGraph orchestration. Runs profile ingestion, job "
            "acquisition, parallel Send fan-out, and self-critique retries."
        ),
        uses_llm=True,
    ),
    ToolDescriptor(
        name="compare_cv_to_offer",
        description=(
            "Scores compatibility between a candidate CV/profile and one "
            "external offer (URL, file, or text) via the critique subgraph."
        ),
        uses_llm=True,
    ),
    ToolDescriptor(
        name="draft_application",
        description=(
            "Drafts a tailored cover letter, recruiter email, and LinkedIn "
            "outreach message grounded in your CV and a job offer with "
            "self-critique."
        ),
        uses_llm=True,
    ),
    ToolDescriptor(
        name="analyze_skill_gaps",
        description=(
            "Analyzes skill gaps across one or more target job offers and "
            "produces tailored CV bullet rewrites plus a prioritized upskilling "
            "roadmap."
        ),
        uses_llm=True,
    ),
    ToolDescriptor(
        name="research_company",
        description=(
            "Searches public web info about a hiring company via free "
            "DuckDuckGo search (no API key), with optional LLM synthesis."
        ),
        uses_llm=False,
    ),
    ToolDescriptor(
        name="check_cv_ats",
        description=(
            "Audits a CV PDF for ATS compatibility (0-100% score, section/"
            "contact/formatting checks, optional offer keyword match %, and fixes)."
        ),
        uses_llm=False,
    ),
)


_PLACEHOLDER_OUTPUT_PATHS = frozenset(
    {
        "suggested profile path",
        "active profile json",
        "active cv pdf",
        "active fetched offers json",
        "none",
        "null",
    }
)


def _split_csv_arg(raw_value: str | None) -> list[str]:
    """Split a comma-separated string argument into stripped non-empty tokens.

    Args:
        raw_value: Optional comma-separated string.

    Returns:
        List of stripped non-empty string items.
    """
    if not raw_value:
        return []
    return [part.strip() for part in raw_value.split(",") if part.strip()]


def _sanitize_output_path(output_path: str | None) -> str | None:
    """Return a valid output path or ``None`` for blank/placeholder labels.

    Guards against smaller local models copying prompt context labels such as
    ``"Suggested Profile Path"`` or ``"<path>"`` literally as filenames.

    Args:
        output_path: Optional output file path supplied by a tool caller.

    Returns:
        Cleaned path string when safe to write, otherwise ``None``.
    """
    if not output_path:
        return None
    cleaned = output_path.strip()
    if not cleaned:
        return None
    if cleaned.startswith("<") and cleaned.endswith(">"):
        return None
    if cleaned.lower() in _PLACEHOLDER_OUTPUT_PATHS:
        return None
    return cleaned


def _format_draft_markdown(result: ApplicationDraftResult) -> str:
    """Format an ``ApplicationDraftResult`` as a readable Markdown document.

    Args:
        result: Completed application draft bundle.

    Returns:
        Markdown-formatted text containing all drafted sections.
    """
    points = "\n".join(f"- {point}" for point in result.key_talking_points) or "- None"
    return (
        f"# Application Draft — {result.job.title} @ {result.job.company}\n\n"
        f"**Candidate:** {result.candidate_name}  \n"
        f"**Tone:** {result.tone} | **Language:** {result.language}\n\n"
        f"## Subject Line\n{result.subject_line}\n\n"
        f"## Key Talking Points\n{points}\n\n"
        f"## Cover Letter\n{result.cover_letter}\n\n"
        f"## Recruiter Email\n{result.recruiter_email}\n\n"
        f"## LinkedIn Message\n{result.linkedin_message}\n"
    )


def _format_skill_gap_markdown(report: SkillGapReport) -> str:
    """Format a ``SkillGapReport`` as a readable Markdown report.

    Args:
        report: Completed CV tailoring and upskilling roadmap report.

    Returns:
        Markdown-formatted text summarizing gaps, CV bullets, and roadmap.
    """
    roles = ", ".join(report.target_roles) or "Target Roles"
    missing = ", ".join(report.priority_missing_skills) or "None"
    strengths = ", ".join(report.transferable_strengths) or "None"
    bullets = "\n".join(
        f"- **{item.target_skill}:** {item.suggested_bullet}"
        + (f" _({item.rationale})_" if item.rationale else "")
        for item in report.cv_bullet_suggestions
    )
    roadmap_lines = "\n".join(
        f"- **{step.week} ({step.focus_skill}):** "
        + "; ".join(step.action_items)
        + f" — Deliverable: {step.deliverable}"
        for step in report.upskilling_roadmap
    )
    return (
        f"# CV Tailoring & Skill-Gap Roadmap — {report.candidate_name}\n\n"
        f"**Target Roles:** {roles}  \n"
        f"**Horizon:** {report.timeframe_weeks} weeks\n\n"
        f"## Executive Summary\n{report.executive_summary}\n\n"
        f"**Transferable Strengths:** {strengths}\n\n"
        f"**Priority Missing Skills:** {missing}\n\n"
        f"## Suggested CV Bullet Rewrites\n{bullets or '- None'}\n\n"
        f"## Upskilling Roadmap\n{roadmap_lines or '- None'}\n"
    )


def _format_company_research_markdown(brief: CompanyResearchBrief) -> str:
    """Format a ``CompanyResearchBrief`` as a readable Markdown report.

    Args:
        brief: Completed company research brief.

    Returns:
        Markdown-formatted text summarizing overview, signals, and sources.
    """
    signals = ", ".join(brief.tech_signals) or "None detected"
    highlights = "\n".join(f"- {item}" for item in brief.key_highlights) or "- None"
    sources = (
        "\n".join(
            f"- [{src.title}]({src.url or '#'}) ({src.source}): {src.snippet}"
            for src in brief.sources
        )
        or "- None"
    )
    return (
        f"# Company Research Brief — {brief.company}\n\n"
        f"**Query:** `{brief.query}`  \n"
        f"**Tech Signals:** {signals}\n\n"
        f"## Overview\n{brief.overview}\n\n"
        f"## Key Highlights\n{highlights}\n\n"
        f"## Public Sources\n{sources}\n"
    )


def _format_ats_report_markdown(report: ATSCompatibilityReport) -> str:
    """Format an ``ATSCompatibilityReport`` as a readable Markdown report.

    Args:
        report: Completed ATS CV compatibility audit report.

    Returns:
        Markdown-formatted text summarizing score, checks, and fixes.
    """
    checks_md = "\n".join(
        f"- **{'PASS' if item.passed else 'FAIL'} {item.category}** "
        f"({item.score_awarded}/{item.max_score}): {item.detail}"
        for item in report.checks
    )
    recs_md = "\n".join(
        f"- **[{rec.priority.upper()}] {rec.category}:** {rec.issue} "
        f"-> Fix: {rec.suggested_fix}"
        for rec in report.recommendations
    )
    kw_line = (
        f"**Target Keyword Match:** {report.keyword_match_percent}% "
        f"(Missing: {', '.join(report.missing_keywords) or 'None'})\n"
        if report.keyword_match_percent is not None
        else ""
    )
    return (
        f"# ATS Compatibility Report — {report.source_file}\n\n"
        f"**ATS Score:** {report.ats_score_percent}% ({report.readiness_label})  \n"
        f"**Pages / Words:** {report.page_count} page(s), {report.word_count} words\n"
        f"{kw_line}\n"
        f"## Executive Summary\n{report.executive_summary}\n\n"
        f"## Category Breakdown\n{checks_md or '- None'}\n\n"
        f"## Recommended Improvements\n{recs_md or '- None'}\n"
    )


def build_agent_tools(
    llm_client: SupportsJsonCompletion,
    settings: LLMSettings | None = None,
    orchestrator: MatchingWorkflow | None = None,
    llm_clients_by_role: Mapping[AgentRole, SupportsJsonCompletion] | None = None,
    agent_llm_settings: AgentLLMSettings | None = None,
) -> list[BaseTool]:
    """Construct dependency-injected LangGraph ``@tool`` wrappers.

    Args:
        llm_client: Active default LLM client implementing
            ``SupportsJsonCompletion``.
        settings: Optional resolved ``LLMSettings`` for metadata reporting.
        orchestrator: Optional pre-built ``MatchingWorkflow`` instance.
        llm_clients_by_role: Optional per-role ``SupportsJsonCompletion`` map
            routing specialized tools to role-specific models/keys.
        agent_llm_settings: Optional resolved ``AgentLLMSettings`` for masked
            per-agent metadata reporting.

    Returns:
        Ordered list of 11 ``BaseTool`` instances matching ``TOOL_CATALOG``.
    """
    active_agent_settings = agent_llm_settings or (
        AgentLLMSettings.from_default(settings)
        if settings is not None
        else AgentLLMSettings.from_env()
    )
    active_settings = settings or active_agent_settings.default
    role_clients = dict(llm_clients_by_role or {})

    def _client_for(role: AgentRole) -> SupportsJsonCompletion:
        return role_clients.get(role, llm_client)

    active_orchestrator = orchestrator or MatchingWorkflow(
        llm_client=_client_for("agent_matching"),
        cv_parser=CVProfileParser(llm_client=_client_for("agent_profile")),
    )

    @tool
    def list_job_sources() -> dict[str, object]:
        """List supported job boards, masked LLM configuration, and tool metadata.

        Returns:
            Dictionary containing available job board names, masked LLM
            configuration (including per-agent configs), and the structured
            ``TOOL_CATALOG`` entries.
        """
        agent_configs: dict[str, object] = {}
        for role in active_agent_settings.by_role:
            role_settings = active_agent_settings.for_role(role)
            agent_configs[role] = {
                "base_url": role_settings.base_url,
                "api_key": role_settings.masked_api_key(),
                "model": role_settings.model,
                "temperature": role_settings.temperature,
                "custom_override": active_agent_settings.has_custom_override(role),
            }
        return {
            "sources": list(MultiSourceJobAggregator.SOURCE_REGISTRY),
            "source_status": {
                name: cls().config_hint()
                for name, cls in MultiSourceJobAggregator.SOURCE_REGISTRY.items()
            },
            "llm_config": {
                "base_url": active_settings.base_url,
                "api_key": active_settings.masked_api_key(),
                "model": active_settings.model,
                "temperature": active_settings.temperature,
            },
            "agent_llm_configs": agent_configs,
            "tools": [descriptor.model_dump() for descriptor in TOOL_CATALOG],
        }

    @tool
    def search_job_offers(
        live: bool = False,
        sources: str = "all",
        jobs_path: str = "examples/sample_jobs.json",
        profile_path: str | None = None,
        keyword: str | None = None,
        limit: int = 5,
    ) -> dict[str, object]:
        """Fetch and Stage-1 pre-rank job offers without calling an LLM.

        Supported live job boards: ``arbeitnow``, ``remotive``, ``jobicy``,
        ``himalayas``, ``remoteok``, ``francetravail`` (OAuth2), ``adzuna``
        (FR/EU key), or ``"all"``.

        Args:
            live: When ``True``, query free public job boards; else read local
                JSON.
            sources: Comma-separated supported live board names (``arbeitnow``,
                ``remotive``, ``jobicy``, ``himalayas``, ``remoteok``,
                ``francetravail``, ``adzuna``) or ``"all"``.
            jobs_path: Path to local job offers JSON when ``live=False``.
            profile_path: Optional candidate profile JSON path for pre-ranking.
            keyword: Optional keyword filter applied to fetched job offers.
            limit: Maximum number of pre-ranked offers to return.

        Returns:
            Dictionary with ``count``, serialized ``offers``, and ``warnings``.
        """
        profile = ProfileLoader().load(Path(profile_path)) if profile_path else None
        if live:
            source_list = _split_csv_arg(sources) or ["all"]
            aggregator = MultiSourceJobAggregator.from_names(source_list)
            offers = aggregator.fetch_jobs(
                keyword=keyword,
                profile=profile,
                limit=limit,
            )
            warnings = list(aggregator.last_errors)
        else:
            if profile is not None:
                all_offers = JsonJobSource().load_jobs(Path(jobs_path), limit=None)
                all_offers.sort(
                    key=lambda offer: profile_relevance_score(offer, profile),
                    reverse=True,
                )
                offers = all_offers[:limit]
            else:
                offers = JsonJobSource().load_jobs(Path(jobs_path), limit=limit)
            warnings = []

        return {
            "count": len(offers),
            "offers": [offer.model_dump() for offer in offers],
            "warnings": warnings,
        }

    @tool
    def import_cv_profile(
        pdf_path: str,
        output_path: str | None = None,
    ) -> dict[str, object]:
        """Extract text from a PDF CV and return a validated CandidateProfile.

        Args:
            pdf_path: Filesystem path to the candidate's PDF CV file.
            output_path: Optional destination path to save the parsed JSON profile.

        Returns:
            Dictionary containing the parsed ``profile`` and ``saved_to`` path.
        """
        parser = CVProfileParser(llm_client=_client_for("agent_profile"))
        profile = parser.parse_pdf(Path(pdf_path))
        saved_to: str | None = None
        safe_output_path = _sanitize_output_path(output_path)
        if safe_output_path:
            written = parser.save_profile_json(profile, Path(safe_output_path))
            saved_to = str(written)
        return {
            "profile": profile.model_dump(),
            "cv_path": str(pdf_path),
            "saved_to": saved_to,
            "highlights": format_profile_highlights(profile, saved_to=saved_to),
        }

    @tool
    def get_candidate_profile(profile_path: str) -> dict[str, object]:
        """Read a saved CandidateProfile JSON and return profile highlights.

        Args:
            profile_path: Path to the saved ``CandidateProfile`` JSON file.

        Returns:
            Dictionary containing ``profile``, ``profile_path``, and formatted
            ``highlights``.
        """
        path = Path(profile_path)
        profile = ProfileLoader().load(path)
        return {
            "profile": profile.model_dump(),
            "profile_path": str(path),
            "highlights": format_profile_highlights(profile, saved_to=str(path)),
        }

    @tool
    def update_candidate_profile(
        profile_path: str,
        name: str | None = None,
        title: str | None = None,
        target_roles: str | None = None,
        contract_types: str | None = None,
        experience_level: str | None = None,
        years_experience: int | None = None,
        skills: str | None = None,
        preferred_locations: str | None = None,
        mobility: str | None = None,
        work_modes: str | None = None,
        domains: str | None = None,
        languages: str | None = None,
        interests: str | None = None,
        certifications: str | None = None,
        excluded_terms: str | None = None,
        summary: str | None = None,
    ) -> dict[str, object]:
        """Update specific fields of a saved CandidateProfile JSON cleanly.

        Pass ``None`` to leave a field unchanged, or ``""`` to clear an
        optional string or list field. When ``contract_types`` or
        ``target_roles`` change, dropped old values are removed from
        ``keywords`` before merging the updated values.

        Args:
            profile_path: Path to the saved ``CandidateProfile`` JSON file.
            name: Optional updated candidate full name.
            title: Optional updated primary job title.
            target_roles: Optional comma-separated target job titles.
            contract_types: Optional comma-separated sought contracts/tracks.
            experience_level: Optional updated seniority tier.
            years_experience: Optional updated years of experience (0-60).
            skills: Optional comma-separated technical/domain skills.
            preferred_locations: Optional comma-separated target locations.
            mobility: Optional updated geographic mobility note.
            work_modes: Optional comma-separated work modes.
            domains: Optional comma-separated target domains/sectors.
            languages: Optional comma-separated spoken/working languages.
            interests: Optional comma-separated career interests.
            certifications: Optional comma-separated certifications.
            excluded_terms: Optional comma-separated dealbreaker keywords to avoid.
            summary: Optional updated short narrative summary.

        Returns:
            Dictionary containing updated ``profile``, ``profile_path``,
            ``updated_fields``, and formatted ``highlights``.
        """
        path = Path(profile_path)
        existing = ProfileLoader().load(path)
        data: dict[str, object] = existing.model_dump()
        updated_fields: list[str] = []

        old_contracts = list(existing.contract_types)
        old_roles = list(existing.target_roles)
        removed_keyword_keys: set[str] = set()

        scalar_updates: dict[str, object | None] = {
            "name": name,
            "title": title,
            "experience_level": experience_level,
            "years_experience": years_experience,
            "mobility": mobility,
            "summary": summary,
        }
        for field_name, value in scalar_updates.items():
            if value is not None:
                data[field_name] = value
                updated_fields.append(field_name)

        list_updates: dict[str, str | None] = {
            "target_roles": target_roles,
            "contract_types": contract_types,
            "skills": skills,
            "preferred_locations": preferred_locations,
            "work_modes": work_modes,
            "domains": domains,
            "languages": languages,
            "interests": interests,
            "certifications": certifications,
            "excluded_terms": excluded_terms,
        }
        for field_name, raw_value in list_updates.items():
            if raw_value is None:
                continue
            tokens = _split_csv_arg(raw_value)
            if field_name == "contract_types":
                tokens = normalize_contract_types(tokens)
                new_keys = {item.lower() for item in tokens}
                removed_keyword_keys.update(
                    item.lower()
                    for item in old_contracts
                    if item.lower() not in new_keys
                )
            elif field_name == "work_modes":
                tokens = normalize_work_modes(tokens)
            elif field_name == "target_roles":
                new_keys = {item.lower() for item in tokens}
                removed_keyword_keys.update(
                    item.lower() for item in old_roles if item.lower() not in new_keys
                )
            data[field_name] = tokens
            updated_fields.append(field_name)

        if "contract_types" in updated_fields or "target_roles" in updated_fields:
            raw_keywords = existing.keywords
            filtered_keywords = [
                kw
                for kw in raw_keywords
                if kw.strip().lower() not in removed_keyword_keys
            ]
            additions = list(data["contract_types"]) + list(data["target_roles"])  # type: ignore[arg-type]
            merged_keywords: list[str] = []
            seen: set[str] = set()
            for item in filtered_keywords + additions:
                cleaned = str(item).strip()
                key = cleaned.lower()
                if cleaned and key not in seen:
                    seen.add(key)
                    merged_keywords.append(cleaned)
            data["keywords"] = merged_keywords

        updated = CandidateProfile.model_validate(data)
        parser = CVProfileParser(llm_client=_client_for("agent_profile"))
        written = parser.save_profile_json(updated, path)
        return {
            "profile": updated.model_dump(),
            "profile_path": str(written),
            "updated_fields": updated_fields,
            "highlights": format_profile_highlights(updated, saved_to=str(written)),
        }

    @tool
    def match_and_rank_jobs(
        profile_path: str = "examples/candidate_profile.json",
        cv_path: str | None = None,
        live: bool = False,
        sources: str = "all",
        jobs_path: str = "examples/sample_jobs.json",
        keyword: str | None = None,
        limit: int = 5,
        min_score: int = 0,
        max_retries: int = 2,
    ) -> dict[str, object]:
        """Run the full LangGraph orchestrator to score, critique, and rank offers.

        Args:
            profile_path: Path to candidate profile JSON (used when ``cv_path`` is
                omitted).
            cv_path: Optional path to a PDF CV file overriding ``profile_path``.
            live: When ``True``, fetch live offers across public boards.
            sources: Comma-separated live board names or ``"all"``.
            jobs_path: Local job offers JSON file path when ``live=False``.
            keyword: Optional keyword filter for live job feeds.
            limit: Maximum number of candidate jobs to evaluate.
            min_score: Minimum compatibility score threshold (0-100).
            max_retries: Maximum self-critique/JSON retry attempts per offer.

        Returns:
            Dictionary containing ``count``, ranked ``results``, and ``warnings``.
        """
        run_id = f"tool-match-{uuid4().hex[:8]}"
        final_state = active_orchestrator.run(
            {
                "mode": "match",
                "profile_path": Path(profile_path),
                "cv_path": Path(cv_path) if cv_path else None,
                "live": live,
                "sources": _split_csv_arg(sources) or ["all"],
                "jobs_path": Path(jobs_path),
                "keyword": keyword,
                "limit": limit,
                "min_score": min_score,
                "max_retries": max_retries,
                "enable_hitl": False,
            },
            thread_id=run_id,
        )
        ranked = list(final_state.get("ranked_results") or [])
        return {
            "count": len(ranked),
            "results": [item.model_dump() for item in ranked],
            "warnings": list(final_state.get("warnings") or []),
        }

    @tool
    def compare_cv_to_offer(
        profile_path: str = "examples/candidate_profile.json",
        cv_path: str | None = None,
        offer_url: str | None = None,
        offer_file: str | None = None,
        offer_text: str | None = None,
        offer_title: str | None = None,
        offer_company: str | None = None,
        max_retries: int = 2,
    ) -> dict[str, object]:
        """Score compatibility between a CV/profile and a single job offer.

        Args:
            profile_path: Path to candidate profile JSON (used when ``cv_path`` is
                omitted).
            cv_path: Optional path to a PDF CV file overriding ``profile_path``.
            offer_url: External HTTP/HTTPS URL of the job posting.
            offer_file: Local file path (``.txt``, ``.md``, or ``.json``) for offer.
            offer_text: Raw inline job offer description text.
            offer_title: Optional title override for the job offer.
            offer_company: Optional company name override for the job offer.
            max_retries: Maximum self-critique/JSON retry attempts.

        Returns:
            Dictionary wrapping the validated ``JobMatchResult`` under ``result``.

        Raises:
            ValueError: If no offer input is supplied or evaluation yields no result.
        """
        if not (offer_url or offer_file or offer_text):
            raise ValueError(
                "Provide at least one of offer_url, offer_file, or offer_text."
            )

        run_id = f"tool-compare-{uuid4().hex[:8]}"
        final_state = active_orchestrator.run(
            {
                "mode": "compare",
                "profile_path": Path(profile_path),
                "cv_path": Path(cv_path) if cv_path else None,
                "offer_url": offer_url,
                "offer_file": Path(offer_file) if offer_file else None,
                "offer_text": offer_text,
                "offer_overrides": {
                    "title": offer_title,
                    "company": offer_company,
                },
                "max_retries": max_retries,
                "enable_hitl": False,
            },
            thread_id=run_id,
        )
        ranked = list(final_state.get("ranked_results") or [])
        if not ranked:
            raise ValueError("Offer comparison produced no evaluation result.")
        return {"result": ranked[0].model_dump()}

    @tool
    def draft_application(
        profile_path: str = "examples/candidate_profile.json",
        cv_path: str | None = None,
        offer_url: str | None = None,
        offer_file: str | None = None,
        offer_text: str | None = None,
        offer_title: str | None = None,
        offer_company: str | None = None,
        tone: str = "professional",
        language: str = "English",
        max_retries: int = 2,
        output_path: str | None = None,
    ) -> dict[str, object]:
        """Draft a cover letter, recruiter email, and LinkedIn outreach message.

        Args:
            profile_path: Path to candidate profile JSON (used when ``cv_path`` is
                omitted).
            cv_path: Optional path to a PDF CV file overriding ``profile_path``.
            offer_url: External HTTP/HTTPS URL of the job posting.
            offer_file: Local file path (``.txt``, ``.md``, or ``.json``) for offer.
            offer_text: Raw inline job offer description text.
            offer_title: Optional title override for the job offer.
            offer_company: Optional company name override for the job offer.
            tone: Desired writing tone (default: ``"professional"``).
            language: Output language (default: ``"English"``).
            max_retries: Maximum self-critique retry attempts (default: ``2``).
            output_path: Optional path to save the draft (``.json`` or Markdown).

        Returns:
            Dictionary containing the serialized ``draft`` and ``saved_to`` path.

        Raises:
            ValueError: If none of ``offer_url``, ``offer_file``, or
                ``offer_text`` is provided.
        """
        if not (offer_url or offer_file or offer_text):
            raise ValueError(
                "Provide at least one of offer_url, offer_file, or offer_text."
            )

        if cv_path:
            profile = CVProfileParser(
                llm_client=_client_for("agent_profile")
            ).parse_pdf(Path(cv_path))
        else:
            profile = ProfileLoader().load(Path(profile_path))

        loader = SingleOfferLoader()
        if offer_url:
            job = loader.load_from_url(
                offer_url,
                title=offer_title,
                company=offer_company,
            )
        elif offer_file:
            job = loader.load_from_file(
                Path(offer_file),
                title=offer_title,
                company=offer_company,
            )
        else:
            job = loader.from_text(
                str(offer_text),
                title=offer_title or "Provided Job Offer",
                company=offer_company or "Provided Company",
            )

        drafter = ApplicationDrafter(llm_client=_client_for("agent_application"))
        result = drafter.draft(
            profile=profile,
            job=job,
            tone=tone,
            language=language,
            max_retries=max_retries,
        )

        saved_to: str | None = None
        if output_path:
            dest = Path(output_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.suffix.lower() == ".json":
                dest.write_text(
                    json.dumps(result.model_dump(), indent=2, ensure_ascii=False)
                    + "\n",
                    encoding="utf-8",
                )
            else:
                dest.write_text(_format_draft_markdown(result), encoding="utf-8")
            saved_to = str(dest)

        return {"draft": result.model_dump(), "saved_to": saved_to}

    @tool
    def analyze_skill_gaps(
        profile_path: str = "examples/candidate_profile.json",
        cv_path: str | None = None,
        offer_url: str | None = None,
        offer_file: str | None = None,
        offer_text: str | None = None,
        jobs_path: str = "examples/sample_jobs.json",
        live: bool = False,
        sources: str = "all",
        keyword: str | None = None,
        limit: int = 3,
        timeframe_weeks: int = 4,
        max_retries: int = 2,
        output_path: str | None = None,
    ) -> dict[str, object]:
        """Analyze skill gaps across target offers and suggest CV improvements.

        Args:
            profile_path: Path to candidate profile JSON (used when ``cv_path`` is
                omitted).
            cv_path: Optional path to a PDF CV file overriding ``profile_path``.
            offer_url: Optional external URL for a single target job offer.
            offer_file: Optional local file path for a single target job offer.
            offer_text: Optional inline text for a single target job offer.
            jobs_path: Local job offers JSON path when no single offer is passed.
            live: When ``True``, fetch live offers across public boards.
            sources: Comma-separated live board names or ``"all"``.
            keyword: Optional keyword filter for live job feeds.
            limit: Maximum number of target offers to include (default: ``3``).
            timeframe_weeks: Roadmap horizon in weeks (default: ``4``).
            max_retries: Maximum self-critique retry attempts (default: ``2``).
            output_path: Optional path to save the report (``.json`` or Markdown).

        Returns:
            Dictionary containing the serialized ``report`` and ``saved_to`` path.
        """
        if cv_path:
            profile = CVProfileParser(
                llm_client=_client_for("agent_profile")
            ).parse_pdf(Path(cv_path))
        else:
            profile = ProfileLoader().load(Path(profile_path))

        loader = SingleOfferLoader()
        if offer_url:
            jobs = [loader.load_from_url(offer_url)]
        elif offer_file:
            jobs = [loader.load_from_file(Path(offer_file))]
        elif offer_text:
            jobs = [loader.from_text(offer_text)]
        elif live:
            source_list = _split_csv_arg(sources) or ["all"]
            aggregator = MultiSourceJobAggregator.from_names(source_list)
            jobs = aggregator.fetch_jobs(
                keyword=keyword,
                profile=profile,
                limit=limit,
            )
        else:
            jobs = JsonJobSource().load_jobs(Path(jobs_path), limit=limit)

        advisor = SkillGapAdvisor(llm_client=_client_for("agent_cv"))
        report = advisor.analyze(
            profile=profile,
            jobs=jobs,
            timeframe_weeks=timeframe_weeks,
            max_retries=max_retries,
        )

        saved_to: str | None = None
        if output_path:
            dest = Path(output_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.suffix.lower() == ".json":
                dest.write_text(
                    json.dumps(report.model_dump(), indent=2, ensure_ascii=False)
                    + "\n",
                    encoding="utf-8",
                )
            else:
                dest.write_text(_format_skill_gap_markdown(report), encoding="utf-8")
            saved_to = str(dest)

        return {"report": report.model_dump(), "saved_to": saved_to}

    @tool
    def research_company(
        company: str,
        focus: str = "products engineering tech stack",
        max_results: int = 5,
        summarize: bool = False,
        output_path: str | None = None,
    ) -> dict[str, object]:
        """Search public info about a hiring company via free DuckDuckGo search.

        Args:
            company: Hiring company name to research.
            focus: Search focus keywords (default: ``products engineering tech stack``).
            max_results: Maximum number of search references to return.
            summarize: When ``True``, synthesize highlights with the active LLM.
            output_path: Optional path to save the brief (``.json`` or Markdown).

        Returns:
            Dictionary containing the serialized ``brief`` and ``saved_to`` path.
        """
        researcher = CompanyResearcher(
            llm_client=_client_for("agent_discovery") if summarize else None,
        )
        brief = researcher.research(
            company=company,
            focus=focus,
            max_results=max_results,
            summarize=summarize,
        )

        saved_to: str | None = None
        if output_path:
            dest = Path(output_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.suffix.lower() == ".json":
                dest.write_text(
                    json.dumps(brief.model_dump(), indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
            else:
                dest.write_text(
                    _format_company_research_markdown(brief),
                    encoding="utf-8",
                )
            saved_to = str(dest)

        return {"brief": brief.model_dump(), "saved_to": saved_to}

    @tool
    def check_cv_ats(
        cv_path: str,
        offer_url: str | None = None,
        offer_file: str | None = None,
        offer_text: str | None = None,
        use_llm: bool = True,
        max_retries: int = 2,
        output_path: str | None = None,
    ) -> dict[str, object]:
        """Audit a CV PDF for ATS compatibility (0-100%) and suggest fixes.

        Args:
            cv_path: Path to the candidate's CV file (``.pdf``, ``.txt``, or
                ``.md``).
            offer_url: Optional external URL of a target job posting.
            offer_file: Optional local file path of a target job posting.
            offer_text: Optional inline text of a target job posting.
            use_llm: When ``True``, enrich deterministic findings with LLM fixes.
            max_retries: Maximum coaching self-critique retries (default: ``2``).
            output_path: Optional path to save the report (``.json`` or Markdown).

        Returns:
            Dictionary containing the serialized ``report`` and ``saved_to`` path.
        """
        target_offer = None
        loader = SingleOfferLoader()
        if offer_url:
            target_offer = loader.load_from_url(offer_url)
        elif offer_file:
            target_offer = loader.load_from_file(Path(offer_file))
        elif offer_text:
            target_offer = loader.from_text(offer_text)

        checker = ATSCompatibilityChecker(
            llm_client=_client_for("agent_cv") if use_llm else None,
        )
        report = checker.check_cv(
            cv_path=Path(cv_path),
            target_offer=target_offer,
            use_llm=use_llm,
            max_retries=max_retries,
        )

        saved_to: str | None = None
        if output_path:
            dest = Path(output_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.suffix.lower() == ".json":
                dest.write_text(
                    json.dumps(report.model_dump(), indent=2, ensure_ascii=False)
                    + "\n",
                    encoding="utf-8",
                )
            else:
                dest.write_text(_format_ats_report_markdown(report), encoding="utf-8")
            saved_to = str(dest)

        return {"report": report.model_dump(), "saved_to": saved_to}

    return [
        list_job_sources,
        search_job_offers,
        import_cv_profile,
        get_candidate_profile,
        update_candidate_profile,
        match_and_rank_jobs,
        compare_cv_to_offer,
        draft_application,
        analyze_skill_gaps,
        research_company,
        check_cv_ats,
    ]
