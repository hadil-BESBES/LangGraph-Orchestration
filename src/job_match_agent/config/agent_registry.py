"""Central registry defining all 6 agents, their tools, and execution modes."""

from __future__ import annotations

from job_match_agent.config.llm_config import (
    AgentRole,
    AgentSpec,
    ExecutorAgentRole,
)

SCOPING_AGENT_SPEC = AgentSpec(
    role="scoping_agent",
    display_name="Scoping Agent",
    scope=(
        "Entry gatekeeper and coordinator. Greets users, clarifies missing inputs, "
        "declines out-of-scope requests, and routes tasks to specialized executors."
    ),
    actions=(
        "greet_and_answer_general",
        "clarify_missing_inputs",
        "delegate_to_executors",
        "synthesize_multi_step_reply",
    ),
    allowed_tools=(),
    recommended_tier="Fast Router (low-latency JSON)",
    execution_mode="router",
    default_temperature=0.0,
)

EXECUTOR_AGENT_SPECS: tuple[AgentSpec, ...] = (
    AgentSpec(
        role="agent_discovery",
        display_name="Discovery Agent",
        scope=(
            "Job board discovery, live or local job retrieval with Stage-1 "
            "pre-ranking, and public company intelligence."
        ),
        actions=(
            "list_job_boards",
            "search_and_prerank_offers",
            "research_hiring_company",
        ),
        allowed_tools=("list_job_sources", "search_job_offers", "research_company"),
        recommended_tier="Lightweight Tool Caller",
        execution_mode="react",
        default_temperature=0.2,
    ),
    AgentSpec(
        role="agent_matching",
        display_name="Matching Agent",
        scope=(
            "Deep candidate-to-offer compatibility scoring, ranking, and "
            "self-critiqued offer comparisons."
        ),
        actions=(
            "match_and_rank_batch",
            "compare_cv_against_single_offer",
        ),
        allowed_tools=("match_and_rank_jobs", "compare_cv_to_offer"),
        recommended_tier="Strong Reasoning (scoring & critique)",
        execution_mode="workflow",
        default_temperature=0.1,
    ),
    AgentSpec(
        role="agent_profile",
        display_name="Profile Agent",
        scope=(
            "Candidate onboarding and CandidateProfile lifecycle: bilingual PDF "
            "CV parsing, viewing highlights anytime, and editing profile fields."
        ),
        actions=(
            "parse_cv_pdf_to_profile",
            "view_candidate_profile",
            "update_candidate_profile",
        ),
        allowed_tools=(
            "import_cv_profile",
            "get_candidate_profile",
            "update_candidate_profile",
        ),
        recommended_tier="Local RGPD / Structured JSON",
        execution_mode="react",
        default_temperature=0.1,
    ),
    AgentSpec(
        role="agent_cv",
        display_name="CV Agent",
        scope=(
            "CV quality and career coaching: hybrid ATS compatibility auditing "
            "(0-100%), CV bullet tailoring, and upskilling roadmap generation."
        ),
        actions=(
            "audit_cv_ats_compatibility",
            "analyze_skill_gaps_and_tailor_cv",
        ),
        allowed_tools=(
            "check_cv_ats",
            "analyze_skill_gaps",
        ),
        recommended_tier="Strong Coaching & Structured Critique",
        execution_mode="react",
        default_temperature=0.2,
    ),
    AgentSpec(
        role="agent_application",
        display_name="Application Agent",
        scope=(
            "Outbound application copywriting: tailored cover letters, recruiter "
            "emails, and LinkedIn outreach notes."
        ),
        actions=("draft_application_bundle",),
        allowed_tools=("draft_application",),
        recommended_tier="Strong Copywriting (outreach & letters)",
        execution_mode="workflow",
        default_temperature=0.4,
    ),
)

ALL_AGENT_SPECS: tuple[AgentSpec, ...] = (
    SCOPING_AGENT_SPEC,
    *EXECUTOR_AGENT_SPECS,
)

AGENT_SPECS_BY_ROLE: dict[AgentRole, AgentSpec] = {
    spec.role: spec for spec in ALL_AGENT_SPECS
}

AGENT_REGISTRY: dict[AgentRole, AgentSpec] = AGENT_SPECS_BY_ROLE

GREETING_SECTION_TITLES: dict[ExecutorAgentRole, str] = {
    "agent_discovery": "Job Discovery",
    "agent_matching": "Job Matching",
    "agent_profile": "Candidate Profile",
    "agent_cv": "CV & ATS Analysis",
    "agent_application": "Application Drafting",
}

TOOL_MENU_LABELS: dict[str, str] = {
    "list_job_sources": "List available job sources",
    "search_job_offers": (
        "Browse live job offers across supported boards (5 zero-key + France "
        "Travail & Adzuna FR/EU, fast Stage-1 pre-rank, no LLM)"
    ),
    "import_cv_profile": "Parse your CV PDF into a validated CandidateProfile",
    "get_candidate_profile": "View your current CandidateProfile anytime",
    "update_candidate_profile": (
        "Update your CandidateProfile details (roles, contracts, seniority, "
        "experience, locations/mobility, skills)"
    ),
    "match_and_rank_jobs": (
        "Match & score job offers against your profile (0–100% LLM ranking & "
        "tailored pitches)"
    ),
    "compare_cv_to_offer": (
        "Match and score a proposed external job offer against your profile"
    ),
    "draft_application": (
        "Draft a tailored cover letter, recruiter email, and LinkedIn message"
    ),
    "analyze_skill_gaps": (
        "Analyze skill gaps, suggest CV improvements, and build an upskilling roadmap"
    ),
    "research_company": ("Research a company (products, tech stack, and recent news)"),
    "check_cv_ats": ("Check if your CV is ATS-compatible (score % and concrete fixes)"),
}
