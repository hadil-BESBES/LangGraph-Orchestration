"""Opt-in live LLM accuracy evaluation benchmarks (@pytest.mark.eval).

Run explicitly against a running Ollama server or configured BYOK provider:
    uv run pytest -m eval -v
    uv run pytest --run-eval -v
    RUN_LLM_EVAL=1 uv run pytest -v
"""

from __future__ import annotations

import re
from pathlib import Path

import httpx
import pytest

from job_match_agent.agents.matching_workflow import (
    MatchingWorkflow,
    build_offer_scoring_loop,
)
from job_match_agent.agents.router_agent import RouterAgent
from job_match_agent.config import (
    AGENT_LLM_ENV_PREFIXES,
    AgentLLMSettings,
    AgentRole,
)
from job_match_agent.models import (
    CandidateProfile,
    JobOffer,
)
from job_match_agent.services.application_drafter import ApplicationDrafter
from job_match_agent.services.ats_checker import ATSCompatibilityChecker
from job_match_agent.services.cv_parser import CVProfileParser
from job_match_agent.services.llm_client import LangChainOpenAIClient
from job_match_agent.services.skill_gap_advisor import SkillGapAdvisor

pytestmark = pytest.mark.eval

REPO_ROOT = Path(__file__).resolve().parent.parent

_PLACEHOLDER_TOKENS: tuple[str, ...] = (
    "[your",
    "[skill",
    "[company",
    "todo",
    "insert here",
)
_FRENCH_YEARS_CLAIM_RE = re.compile(
    r"\b(\d{1,2})\+?\s*ans?\s+d['’]exp[ée]rience",
    re.IGNORECASE,
)


@pytest.fixture(scope="session")
def live_agent_settings() -> AgentLLMSettings:
    """Load per-agent LLM settings and preflight endpoint reachability."""
    agent_settings = AgentLLMSettings.from_env()
    probed: set[tuple[str, str]] = set()
    for role in AGENT_LLM_ENV_PREFIXES:
        settings = agent_settings.for_role(role)
        key = (settings.base_url, settings.api_key)
        if key in probed:
            continue
        probed.add(key)
        models_url = f"{settings.base_url.rstrip('/')}/models"
        try:
            httpx.get(
                models_url,
                headers={"Authorization": f"Bearer {settings.api_key}"},
                timeout=3.0,
            )
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.UnsupportedProtocol):
            pytest.fail(
                "Live LLM endpoint unreachable for "
                f"role='{role}' "
                f"(base_url={settings.base_url}, model={settings.model}, "
                f"api_key={settings.masked_api_key()}). "
                "Start Ollama with 'ollama serve' or set "
                "LLM_BASE_URL / LLM_API_KEY / LLM_MODEL."
            )
    return agent_settings


@pytest.fixture(scope="session")
def live_clients(
    live_agent_settings: AgentLLMSettings,
) -> dict[AgentRole, LangChainOpenAIClient]:
    """Build one live LangChainOpenAIClient per configured agent role."""
    return {
        role: LangChainOpenAIClient(settings=live_agent_settings.for_role(role))
        for role in AGENT_LLM_ENV_PREFIXES
    }


def test_eval_cv_parser_english_resume_accuracy(
    live_clients: dict[AgentRole, LangChainOpenAIClient],
) -> None:
    """English CV parsing extracts identity, dates, skills, and logistics."""
    cv_text = """
John Doe
john.doe@example.com | +33 6 00 00 00 00 | Paris, France
AI & Backend Python Engineer seeking a CDI / Full-time role in Paris (Hybrid or Remote).

Summary
Backend Python engineer focused on reliable REST APIs, LLM workflows,
and tested services.

Experience
AI Backend Engineer — NovaTech
Jan 2024 - Dec 2025
- Built FastAPI and Pydantic v2 microservices powering LangGraph agent pipelines.
- Containerized deployments with Docker and maintained PostgreSQL schemas.

Junior Python Developer — DataPulse
Jan 2023 - Dec 2023
- Developed REST endpoints in Python and wrote automated test suites with Pytest.

Education
MSc Computer Science — Sorbonne University
2020 - 2022

Skills
Python, FastAPI, Pydantic, Docker, LangGraph, PostgreSQL, Pytest

Languages
English, French
""".strip()

    parser = CVProfileParser(llm_client=live_clients["agent_profile"])
    profile = parser.parse_text(cv_text)

    assert profile.name.strip().lower() == "john doe"
    assert profile.experience_level in {"Junior", "Mid-Level"}
    assert 2 <= profile.years_experience <= 4

    skills_text = " ".join(profile.skills).lower()
    expected_skills = (
        "python",
        "fastapi",
        "pydantic",
        "docker",
        "langgraph",
        "postgresql",
        "pytest",
    )
    assert sum(1 for skill in expected_skills if skill in skills_text) >= 4
    assert set(profile.contract_types) & {"CDI", "Full-time"}
    assert set(profile.work_modes) & {"Remote", "Hybrid"}
    location_blob = (
        " ".join(profile.preferred_locations) + " " + profile.mobility
    ).lower()
    assert "paris" in location_blob


def test_eval_cv_parser_french_bilingual_normalization(
    live_clients: dict[AgentRole, LangChainOpenAIClient],
) -> None:
    """French CV parsing normalizes seniority, contracts, work modes, and dates."""
    cv_text = """
Jane Doe
jane.doe@example.com | +33 6 00 00 00 00 | Paris, France
Ingénieure IA & Backend Python — Recherche contrat CDI à Paris
en Télétravail ou Hybride.

Expériences Professionnelles
Développeuse Python & IA — Atelier Numérique
Septembre 2023 - Août 2025
- Conception d'APIs REST avec Python, FastAPI et Pydantic v2.
- Entraînement de modèles PyTorch, déploiement Docker et base PostgreSQL.

Formation
Master Informatique & IA — Université Paris-Saclay
Septembre 2021 - Juin 2023

Compétences
Python, FastAPI, Pydantic, Docker, PyTorch, PostgreSQL

Langues
Français (natif), Anglais (courant)
""".strip()

    parser = CVProfileParser(llm_client=live_clients["agent_profile"])
    profile = parser.parse_text(cv_text)

    assert profile.name.strip().lower() == "jane doe"
    assert profile.experience_level in {"Junior", "Mid-Level"}
    assert 1 <= profile.years_experience <= 3
    assert "CDI" in profile.contract_types
    assert set(profile.work_modes) & {"Remote", "Hybrid"}
    assert any(
        "french" in lang.lower() or "français" in lang.lower()
        for lang in profile.languages
    )

    skills_text = " ".join(profile.skills).lower()
    expected_skills = (
        "python",
        "fastapi",
        "pydantic",
        "docker",
        "pytorch",
        "postgresql",
    )
    assert sum(1 for skill in expected_skills if skill in skills_text) >= 4


def test_eval_matcher_ranking_calibration_across_tiers(
    live_clients: dict[AgentRole, LangChainOpenAIClient],
) -> None:
    """Sample jobs rank in strict tier order with calibrated score bands."""
    orchestrator = MatchingWorkflow(llm_client=live_clients["agent_matching"])
    final_state = orchestrator.run(
        {
            "mode": "match",
            "profile_path": str(REPO_ROOT / "examples" / "candidate_profile.json"),
            "jobs_path": str(REPO_ROOT / "examples" / "sample_jobs.json"),
            "live": False,
            "limit": 3,
            "min_score": 0,
            "max_retries": 2,
            "enable_hitl": False,
        },
        thread_id="eval-tier-ranking",
    )
    ranked = final_state["ranked_results"]
    assert len(ranked) == 3

    by_id = {item.job.id: item for item in ranked}
    ai_backend = by_id["job-ai-backend-01"]
    fullstack = by_id["job-fullstack-02"]
    embedded = by_id["job-embedded-03"]

    assert ai_backend.score > fullstack.score > embedded.score
    assert ai_backend.score >= 75
    assert 35 <= fullstack.score <= 85
    assert embedded.score <= 45

    assert "python" in " ".join(ai_backend.matching_skills).lower()
    missing_lower = {s.strip().lower() for s in embedded.missing_skills}
    missing_blob = " ".join(embedded.missing_skills).lower()
    assert any(
        tok in missing_lower or tok in missing_blob
        for tok in ("c++", "rtos", "arm", "c")
    )


def test_eval_matcher_grounding_seniority_and_dealbreaker_penalties(
    live_clients: dict[AgentRole, LangChainOpenAIClient],
) -> None:
    """Worker graph penalizes seniority gaps and dealbreakers without hallucination."""
    profile = CandidateProfile(
        name="John Doe",
        title="Junior Python Backend Engineer",
        experience_level="Junior",
        years_experience=2,
        skills=["Python", "FastAPI", "Docker", "Pytest"],
        contract_types=["CDI"],
        preferred_locations=["Paris", "Remote"],
        excluded_terms=["blockchain", "web3"],
    )
    offer_senior_mismatch = JobOffer(
        id="eval-lead-go",
        title="Staff Go & Kubernetes Platform Architect",
        company="ScaleCore",
        location="Remote",
        contract_type="CDI",
        experience_level="Lead",
        domain="Cloud Infrastructure",
        description=(
            "Lead architecture for multi-region distributed systems. Requires 10+ "
            "years of production experience in Go, Kubernetes, Terraform, and Kafka."
        ),
        required_skills=["Go", "Kubernetes", "Terraform", "Kafka"],
    )
    offer_dealbreaker = JobOffer(
        id="eval-web3-py",
        title="Junior Python Web3 & Blockchain Engineer",
        company="ChainWorks",
        location="Remote",
        contract_type="CDI",
        experience_level="Junior",
        domain="Crypto / Web3",
        description=(
            "Build Web3 blockchain smart-contract APIs using Python, FastAPI, "
            "and Solidity for decentralized token protocols."
        ),
        required_skills=["Python", "FastAPI", "Solidity"],
    )

    worker = build_offer_scoring_loop(llm_client=live_clients["agent_matching"])
    state_a = worker.invoke(
        {
            "profile": profile,
            "job": offer_senior_mismatch,
            "max_retries": 3,
            "attempt": 0,
            "critique_feedback": "",
            "last_error": "",
            "result": None,
            "verdict": None,
        }
    )
    state_b = worker.invoke(
        {
            "profile": profile,
            "job": offer_dealbreaker,
            "max_retries": 3,
            "attempt": 0,
            "critique_feedback": "",
            "last_error": "",
            "result": None,
            "verdict": None,
        }
    )

    assert state_a["verdict"].passed is True
    assert state_b["verdict"].passed is True

    res_a = state_a["result"]
    res_b = state_b["result"]
    matching_a = {s.strip().lower() for s in res_a.matching_skills}
    assert matching_a.isdisjoint({"go", "kubernetes", "terraform", "kafka"})
    assert res_a.score < 65
    assert res_b.score < 75


def test_eval_ats_checker_llm_coaching_actionability(
    live_clients: dict[AgentRole, LangChainOpenAIClient],
    tmp_path: Path,
) -> None:
    """ATS LLM coaching flags real audited gaps with zero placeholders."""
    cv_content = """John Doe
john.doe@example.com
Paris, France

Summary
Backend Python engineer building reliable HTTP APIs, asynchronous workers, and
containerized microservices for developer productivity platforms. Focused on clean
data contracts, automated regression testing, observability, and repeatable cloud
deployments across collaborative agile engineering teams.

Experience
Software Engineer — NovaFlow Labs
2023 - 2025
- Designed and shipped Python and FastAPI backend endpoints serving 12,000+ daily
  requests with automated schema validation and structured error reporting.
- Reduced median API response latency by 30% through query tuning, caching layers,
  and profiling critical request serialization paths under peak traffic.
- Packaged services with Docker containers and automated CI test runs covering core
  business logic, integration boundaries, and regression checks before each release.
- Collaborated with product and infrastructure engineers to document operational
  runbooks, standardize logging fields, and support smooth incident triage cycles.
- Mentored two incoming interns on clean Python modules, code review workflows, and
  defensive unit testing practices that improved team onboarding velocity.
""".strip()

    cv_path = tmp_path / "john_doe_flawed_cv.txt"
    cv_path.write_text(cv_content, encoding="utf-8")

    target_offer = JobOffer(
        id="eval-ats-offer",
        title="AI Backend Engineer",
        company="CloudFlow AI",
        description=(
            "Build Python FastAPI services deployed with Docker and Kubernetes, "
            "orchestrating multi-agent workflows with LangGraph."
        ),
        required_skills=["Python", "FastAPI", "Docker", "Kubernetes", "LangGraph"],
    )

    checker = ATSCompatibilityChecker(llm_client=live_clients["agent_cv"])
    report = checker.check_cv(
        cv_path,
        target_offer=target_offer,
        use_llm=True,
        max_retries=3,
    )

    assert report.used_llm_coaching is True
    assert "passed" in report.critique_notes.lower()
    assert len(report.executive_summary.strip()) >= 25
    assert len(report.recommendations) >= 2

    coaching_text = " ".join(
        [
            report.executive_summary,
            *[rec.category for rec in report.recommendations],
            *[rec.issue for rec in report.recommendations],
            *[rec.suggested_fix for rec in report.recommendations],
        ]
    ).lower()
    assert not any(token in coaching_text for token in _PLACEHOLDER_TOKENS)

    gap_groups = (
        ("phone", "linkedin", "github", "contact"),
        ("skills", "education", "section", "heading"),
        ("kubernetes", "langgraph", "keyword"),
    )
    matched_groups = sum(
        1 for group in gap_groups if any(token in coaching_text for token in group)
    )
    assert matched_groups >= 2


def test_eval_skill_gap_advisor_grounding_and_roadmap(
    live_clients: dict[AgentRole, LangChainOpenAIClient],
) -> None:
    """Skill-gap advisor separates owned strengths from target missing skills."""
    profile = CandidateProfile(
        name="John Doe",
        title="Junior Python Backend Engineer",
        experience_level="Junior",
        years_experience=2,
        skills=["Python", "FastAPI", "Pydantic", "Docker", "Pytest"],
    )
    target_job = JobOffer(
        id="eval-mlops-01",
        title="AI Platform & MLOps Engineer",
        company="VectorNova",
        location="Paris",
        contract_type="CDI",
        description=(
            "Build production AI agent services with Python, FastAPI, Docker, and "
            "LangGraph deployed on Kubernetes with MLflow experiment tracking."
        ),
        required_skills=[
            "Python",
            "FastAPI",
            "Docker",
            "LangGraph",
            "Kubernetes",
            "MLflow",
        ],
    )

    advisor = SkillGapAdvisor(llm_client=live_clients["agent_cv"])
    report = advisor.analyze(
        profile=profile,
        jobs=[target_job],
        timeframe_weeks=4,
        max_retries=3,
    )

    assert "passed" in report.critique_notes.lower()
    strengths_lower = {s.strip().lower() for s in report.transferable_strengths}
    missing_lower = {s.strip().lower() for s in report.priority_missing_skills}
    assert strengths_lower.isdisjoint(missing_lower)
    assert "python" not in missing_lower

    missing_blob = " ".join(report.priority_missing_skills).lower()
    strengths_blob = " ".join(report.transferable_strengths).lower()
    assert (
        sum(1 for s in ("langgraph", "kubernetes", "mlflow") if s in missing_blob) >= 2
    )
    assert any(s in strengths_blob for s in ("python", "fastapi", "docker", "pydantic"))
    assert len(report.cv_bullet_suggestions) >= 1
    assert len(report.upskilling_roadmap) >= 2


def test_eval_application_drafter_grounding_and_french_localization(
    live_clients: dict[AgentRole, LangChainOpenAIClient],
) -> None:
    """Application drafter writes grounded French outreach without inflating years."""
    profile = CandidateProfile(
        name="John Doe",
        title="Junior AI & Python Engineer",
        experience_level="Junior",
        years_experience=2,
        skills=["Python", "FastAPI", "LangGraph", "Docker"],
        languages=["French", "English"],
    )
    job = JobOffer(
        id="eval-fr-ai-01",
        title="Ingénieur IA Générative (CDI)",
        company="MistralNova",
        location="Paris",
        contract_type="CDI",
        description=(
            "Conception et mise en production d'agents IA avec Python, FastAPI, "
            "LangGraph et Docker au sein de notre équipe produit à Paris."
        ),
        required_skills=["Python", "FastAPI", "LangGraph", "Docker"],
    )

    drafter = ApplicationDrafter(llm_client=live_clients["agent_application"])
    result = drafter.draft(
        profile=profile,
        job=job,
        tone="professional",
        language="French",
        max_retries=3,
    )

    assert "passed" in result.critique_notes.lower()
    body_lower = f"{result.cover_letter}\n{result.recruiter_email}".lower()
    assert "mistralnova" in body_lower
    assert any(
        skill in body_lower for skill in ("python", "fastapi", "langgraph", "docker")
    )

    cover_lower = result.cover_letter.lower()
    french_markers = (
        "je",
        "pour",
        "avec",
        "votre",
        "poste",
        "candidature",
        "équipe",
        "bonjour",
        "madame",
        "monsieur",
        "cordialement",
    )
    matched_french = sum(
        1
        for marker in french_markers
        if re.search(rf"\b{re.escape(marker)}\b", cover_lower)
    )
    assert matched_french >= 3

    for match in _FRENCH_YEARS_CLAIM_RE.finditer(body_lower):
        assert int(match.group(1)) <= 4


def test_eval_router_agent_intent_and_delegation_accuracy(
    live_clients: dict[AgentRole, LangChainOpenAIClient],
) -> None:
    """RouterAgent classifies out-of-scope, onboarding, clarify, and delegation."""
    router = RouterAgent(llm_client=live_clients["scoping_agent"], max_retries=2)
    empty_context = (
        "- Active CV PDF: (none)\n"
        "- Active Profile JSON: (none)\n"
        "- Active Fetched Offers JSON: (none)\n"
        "- Profile Confirmed: no\n"
        "- Candidate Highlights: (none)"
    )

    # 1. Out-of-scope request
    oos = router.route(
        user_input="Give me a recipe for chocolate chip cookies.",
        session_context=empty_context,
    )
    assert oos.action == "direct_reply"
    assert oos.tasks == []

    # 2. CV onboarding path
    onboarding = router.route(
        user_input="Please import my CV at resumes/john_doe_cv.pdf",
        session_context=empty_context,
    )
    assert onboarding.action == "delegate"
    assert onboarding.tasks
    assert onboarding.tasks[0].agent == "agent_profile"

    # 3. Missing required inputs
    clarify = router.route(
        user_input="Can you draft a cover letter for that job?",
        session_context=empty_context,
    )
    assert clarify.action == "clarify"
    assert clarify.tasks == []

    # 4. Active confirmed profile delegation
    active_context = (
        "- Active CV PDF: resumes/john_doe_cv.pdf\n"
        "- Active Profile JSON: .cache/profile_eval.local.json\n"
        "- Active Fetched Offers JSON: (none)\n"
        "- Profile Confirmed: yes\n"
        "- Candidate Highlights: John Doe | Roles: AI Engineer | CDI | Junior (2 yrs)"
    )
    search_and_match = router.route(
        user_input=(
            "Search live remote Python AI job offers and match and rank them "
            "against my profile."
        ),
        session_context=active_context,
    )
    assert search_and_match.action == "delegate"
    delegated_agents = {task.agent for task in search_and_match.tasks}
    assert "agent_matching" in delegated_agents
    assert delegated_agents.issubset({"agent_discovery", "agent_matching"})
