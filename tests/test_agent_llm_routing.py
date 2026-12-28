"""Offline unit tests for per-agent model, endpoint, and API key routing."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from langchain_openai import ChatOpenAI
from pydantic import ValidationError
from rich.console import Console

from job_match_agent.cli import JobAgentCLI
from job_match_agent.config import (
    AGENT_LLM_ENV_PREFIXES,
    AgentLLMSettings,
)
from job_match_agent.graph import MainOrchestrator, build_agent_tools
from job_match_agent.mcp_server import create_mcp_server
from job_match_agent.models import CompanySearchResult
from job_match_agent.services.company_researcher import DuckDuckGoCompanySearcher
from job_match_agent.services.cv_parser import PdfTextExtractor
from job_match_agent.services.llm_client import LangChainOpenAIClient

REPO_ROOT = Path(__file__).resolve().parent.parent


class _RoleTaggedFakeLLM:
    """Fake JSON LLM tracking calls and returning role-appropriate valid payloads."""

    def __init__(self, label: str) -> None:
        self.label = label
        self.calls = 0

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        self.calls += 1
        combined = f"{system_prompt}\n{user_prompt}"
        if "Extract a structured CandidateProfile" in user_prompt:
            return json.dumps(
                {
                    "name": "Samira",
                    "title": "AI Engineer",
                    "experience_level": "Junior",
                    "years_experience": 2,
                    "skills": ["Python", "LangGraph"],
                    "contract_types": ["CDI"],
                    "keywords": ["Python", "CDI"],
                    "summary": "AI engineer focused on LangGraph workflows.",
                }
            )
        if "cover_letter" in combined:
            return json.dumps(
                {
                    "subject_line": "Application for AI Agent Engineer at NovaFlow AI",
                    "cover_letter": (
                        "Dear NovaFlow AI Hiring Team,\n\n"
                        "I am excited to apply for the AI Agent Engineer role. "
                        "Over the past two years, I have built Python and LangGraph "
                        "orchestration systems with automated self-critique."
                    ),
                    "recruiter_email": (
                        "Hello, I noticed NovaFlow AI is hiring an AI Agent Engineer. "
                        "My background in Python and LangGraph aligns closely."
                    ),
                    "linkedin_message": (
                        "Hi! Excited about the AI Agent Engineer role at NovaFlow AI "
                        "and would love to connect."
                    ),
                    "key_talking_points": [
                        "Built LangGraph multi-agent orchestration pipelines",
                        "Experienced in Python and Pydantic v2 validation",
                    ],
                }
            )
        if "upskilling_roadmap" in combined:
            return json.dumps(
                {
                    "priority_missing_skills": ["Docker", "Redis"],
                    "transferable_strengths": ["Python", "LangGraph"],
                    "cv_bullet_suggestions": [
                        {
                            "target_skill": "LangGraph",
                            "suggested_bullet": (
                                "Engineered stateful LangGraph orchestration pipelines "
                                "with automated self-critique retries."
                            ),
                            "rationale": "Highlights production workflow design.",
                        }
                    ],
                    "upskilling_roadmap": [
                        {
                            "week": "Week 1-2",
                            "focus_skill": "Docker",
                            "action_items": ["Containerize Job-Search-Agent CLI"],
                            "deliverable": "Reproducible Dockerized setup",
                        }
                    ],
                    "executive_summary": (
                        "Strong Python/LangGraph core; Docker closes infra gaps."
                    ),
                }
            )
        if "highlights" in combined and "overview" in combined:
            return json.dumps(
                {
                    "overview": "NovaFlow AI builds LangGraph automation tooling.",
                    "highlights": ["Uses Python, LangGraph, and Docker in prod."],
                }
            )
        return json.dumps(
            {
                "score": 88,
                "matching_skills": ["Python"],
                "missing_skills": [],
                "criteria_alignment": "Strong alignment.",
                "tailored_pitch": "Strong Python & LangGraph background.",
            }
        )


def _sample_heterogeneous_env() -> dict[str, str]:
    return {
        "LLM_BASE_URL": "http://localhost:11434/v1",
        "LLM_API_KEY": "ollama",
        "LLM_MODEL": "gemma4:e4b",
        "LLM_TEMPERATURE": "0.2",
        "SCOPING_AGENT_LLM_BASE_URL": "https://api.groq.com/openai/v1",
        "SCOPING_AGENT_LLM_API_KEY": "groq-token-1111",
        "SCOPING_AGENT_LLM_MODEL": "llama-3.1-8b-instant",
        "SCOPING_AGENT_LLM_TEMPERATURE": "0.0",
        "MATCHING_AGENT_LLM_BASE_URL": "https://api.openai.com/v1",
        "MATCHING_AGENT_LLM_API_KEY": "match-token-2222",
        "MATCHING_AGENT_LLM_MODEL": "gpt-4o-mini",
        "MATCHING_AGENT_LLM_TEMPERATURE": "0.1",
        "PROFILE_AGENT_LLM_MODEL": "gemma4:e4b",
        "APPLICATION_AGENT_LLM_BASE_URL": "https://api.mistral.ai/v1",
        "APPLICATION_AGENT_LLM_API_KEY": "mistral-token-3333",
        "APPLICATION_AGENT_LLM_MODEL": "mistral-large-latest",
        "APPLICATION_AGENT_LLM_TEMPERATURE": "0.4",
    }


def test_agent_llm_settings_from_env_inheritance_and_validation() -> None:
    """AgentLLMSettings should inherit global defaults and validate overrides."""
    resolved = AgentLLMSettings.from_env(_sample_heterogeneous_env())

    assert resolved.default.model == "gemma4:e4b"
    assert resolved.for_role("scoping_agent").model == "llama-3.1-8b-instant"
    assert resolved.for_role("scoping_agent").temperature == 0.0
    assert resolved.has_custom_override("scoping_agent") is True

    # agent_discovery and agent_cv were omitted -> cleanly inherit global defaults.
    assert resolved.for_role("agent_discovery") == resolved.default
    assert resolved.has_custom_override("agent_discovery") is False
    assert resolved.for_role("agent_cv") == resolved.default
    assert resolved.has_custom_override("agent_cv") is False

    assert resolved.for_role("agent_profile").model == "gemma4:e4b"
    assert resolved.for_role("agent_profile").base_url == "http://localhost:11434/v1"
    assert resolved.has_custom_override("agent_profile") is False
    assert resolved.for_role("agent_matching").model == "gpt-4o-mini"
    assert resolved.for_role("agent_application").model == "mistral-large-latest"

    # Partial override (model only) inherits global base_url and api_key.
    partial = AgentLLMSettings.from_env(
        {
            "LLM_BASE_URL": "http://localhost:11434/v1",
            "LLM_API_KEY": "ollama",
            "LLM_MODEL": "gemma4:e4b",
            "CV_AGENT_LLM_MODEL": "qwen2.5:14b",
        }
    )
    cv_cfg = partial.for_role("agent_cv")
    assert cv_cfg.model == "qwen2.5:14b"
    assert cv_cfg.base_url == "http://localhost:11434/v1"
    assert cv_cfg.api_key == "ollama"

    overridden = resolved.with_global_override(model="gpt-4o")
    for role in AGENT_LLM_ENV_PREFIXES:
        assert overridden.for_role(role).model == "gpt-4o"

    with pytest.raises(ValidationError):
        AgentLLMSettings.from_env({"CV_AGENT_LLM_BASE_URL": "ftp://bad-scheme"})


def test_multi_agent_orchestrator_wires_heterogeneous_models_and_keys(
    tmp_path: Path,
) -> None:
    """MainOrchestrator should instantiate per-role clients and ChatOpenAIs."""
    agent_settings = AgentLLMSettings.from_env(_sample_heterogeneous_env())
    orchestrator = MainOrchestrator(
        agent_llm_settings=agent_settings,
        profile_cache_dir=tmp_path,
    )

    scoping_client = orchestrator.llm_clients_by_role["scoping_agent"]
    assert isinstance(scoping_client, LangChainOpenAIClient)
    assert scoping_client.settings.model == "llama-3.1-8b-instant"
    assert scoping_client.settings.api_key == "groq-token-1111"

    # Workflow roles use llm_clients_by_role directly — no unused ChatOpenAI wrappers.
    assert set(orchestrator.chat_models_by_role.keys()) == {
        "agent_profile",
        "agent_discovery",
        "agent_cv",
    }

    matching_client = orchestrator.llm_clients_by_role["agent_matching"]
    assert isinstance(matching_client, LangChainOpenAIClient)
    assert matching_client.settings.model == "gpt-4o-mini"
    assert matching_client.settings.base_url == "https://api.openai.com/v1"
    assert matching_client.settings.api_key == "match-token-2222"

    profile_chat = orchestrator.chat_models_by_role["agent_profile"]
    assert isinstance(profile_chat, ChatOpenAI)
    assert profile_chat.model_name == "gemma4:e4b"
    assert profile_chat.openai_api_base == "http://localhost:11434/v1"

    cv_chat = orchestrator.chat_models_by_role["agent_cv"]
    assert isinstance(cv_chat, ChatOpenAI)
    assert cv_chat.model_name == "gemma4:e4b"
    assert cv_chat.openai_api_base == "http://localhost:11434/v1"

    app_client = orchestrator.llm_clients_by_role["agent_application"]
    assert isinstance(app_client, LangChainOpenAIClient)
    assert app_client.settings.model == "mistral-large-latest"
    assert app_client.settings.temperature == 0.4


def test_build_agent_tools_routes_to_per_role_clients_and_masks_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each @tool should invoke only its assigned executor role's LLM client."""
    monkeypatch.setattr(
        PdfTextExtractor,
        "extract_text",
        lambda self, path: "Samira — AI Engineer seeking CDI in Paris.",
    )
    monkeypatch.setattr(
        DuckDuckGoCompanySearcher,
        "search",
        lambda self, company, focus="", max_results=5: (
            [
                CompanySearchResult(
                    title="NovaFlow AI Engineering",
                    url="https://novaflow.ai/eng",
                    snippet="NovaFlow AI uses Python, LangGraph, and Docker.",
                )
            ],
            [],
        ),
    )

    agent_settings = AgentLLMSettings.from_env(_sample_heterogeneous_env())
    clients = {
        "scoping_agent": _RoleTaggedFakeLLM("scoping"),
        "agent_discovery": _RoleTaggedFakeLLM("discovery"),
        "agent_matching": _RoleTaggedFakeLLM("matching"),
        "agent_profile": _RoleTaggedFakeLLM("profile"),
        "agent_cv": _RoleTaggedFakeLLM("cv"),
        "agent_application": _RoleTaggedFakeLLM("application"),
    }
    tools = {
        t.name: t
        for t in build_agent_tools(
            llm_client=clients["scoping_agent"],
            settings=agent_settings.default,
            llm_clients_by_role=clients,
            agent_llm_settings=agent_settings,
        )
    }

    metadata = tools["list_job_sources"].invoke({})
    per_agent_meta = metadata["agent_llm_configs"]
    assert per_agent_meta["scoping_agent"]["model"] == "llama-3.1-8b-instant"
    assert per_agent_meta["scoping_agent"]["api_key"] == "gro***"
    assert per_agent_meta["agent_application"]["api_key"] == "mis***"
    assert "groq-token-1111" not in json.dumps(metadata)
    assert "mistral-token-3333" not in json.dumps(metadata)
    assert clients["scoping_agent"].calls == 0

    tools["import_cv_profile"].invoke({"pdf_path": "fake.pdf"})
    assert clients["agent_profile"].calls == 1
    assert clients["agent_cv"].calls == 0
    assert clients["agent_matching"].calls == 0

    tools["analyze_skill_gaps"].invoke(
        {
            "profile_path": str(REPO_ROOT / "examples" / "candidate_profile.json"),
            "jobs_path": str(REPO_ROOT / "examples" / "sample_jobs.json"),
            "limit": 1,
        }
    )
    assert clients["agent_cv"].calls == 1
    assert clients["agent_profile"].calls == 1

    tools["match_and_rank_jobs"].invoke(
        {
            "profile_path": str(REPO_ROOT / "examples" / "candidate_profile.json"),
            "jobs_path": str(REPO_ROOT / "examples" / "sample_jobs.json"),
            "limit": 1,
        }
    )
    assert clients["agent_matching"].calls == 1

    tools["match_and_rank_jobs"].invoke(
        {
            "cv_path": "fake.pdf",
            "jobs_path": str(REPO_ROOT / "examples" / "sample_jobs.json"),
            "limit": 1,
        }
    )
    assert clients["agent_profile"].calls == 2
    assert clients["agent_matching"].calls == 2

    tools["compare_cv_to_offer"].invoke(
        {
            "profile_path": str(REPO_ROOT / "examples" / "candidate_profile.json"),
            "offer_text": "Seeking Python and LangGraph engineer.",
        }
    )
    assert clients["agent_matching"].calls == 3

    tools["compare_cv_to_offer"].invoke(
        {
            "cv_path": "fake.pdf",
            "offer_text": "Seeking Python and LangGraph engineer.",
        }
    )
    assert clients["agent_profile"].calls == 3
    assert clients["agent_matching"].calls == 4

    tools["draft_application"].invoke(
        {
            "profile_path": str(REPO_ROOT / "examples" / "candidate_profile.json"),
            "offer_text": "Seeking Python and LangGraph engineer at NovaFlow AI.",
            "offer_company": "NovaFlow AI",
        }
    )
    assert clients["agent_application"].calls == 1

    tools["research_company"].invoke({"company": "NovaFlow AI", "summarize": True})
    assert clients["agent_discovery"].calls == 1
    assert clients["scoping_agent"].calls == 0


def test_mcp_server_exposes_masked_per_agent_llm_configs() -> None:
    """create_mcp_server(agent_llm_settings=...) should expose masked role configs."""
    agent_settings = AgentLLMSettings.from_env(_sample_heterogeneous_env())
    server = create_mcp_server(agent_llm_settings=agent_settings)
    res = asyncio.run(server.call_tool("list_job_sources", {}))
    assert not res.is_error
    payload = res.structured_content
    assert payload is not None
    configs = payload["agent_llm_configs"]
    assert set(configs) == set(AGENT_LLM_ENV_PREFIXES)
    assert configs["agent_matching"]["model"] == "gpt-4o-mini"
    assert configs["agent_matching"]["api_key"] == "mat***"
    assert "match-token-2222" not in json.dumps(payload)


def test_cli_config_and_agents_display_per_agent_routing_and_mask_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI config and agents commands should show per-agent models and masked keys."""
    env = _sample_heterogeneous_env()
    for key, val in env.items():
        monkeypatch.setenv(key, val)

    console = Console(record=True, width=140)
    cli = JobAgentCLI(console=console)

    assert cli.run(["config"]) == 0
    assert cli.run(["agents"]) == 0
    output = console.export_text()

    for expected in (
        "llama-3.1-8b-instant",
        "gpt-4o-mini",
        "mistral-large-latest",
        "gemma4:e4b",
        "gro***",
        "mat***",
        "mis***",
    ):
        assert expected in output

    for raw_secret in ("groq-token-1111", "match-token-2222", "mistral-token-3333"):
        assert raw_secret not in output


def test_cli_cv_parsing_always_routes_through_agent_profile(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """All CLI subcommands parsing --cv PDFs must use PROFILE_AGENT_LLM settings."""
    from job_match_agent.services.cv_parser import CVProfileParser

    env = {
        "LLM_BASE_URL": "http://localhost:11434/v1",
        "LLM_API_KEY": "ollama",
        "LLM_MODEL": "global-model",
        "PROFILE_AGENT_LLM_BASE_URL": "http://localhost:11434/v1",
        "PROFILE_AGENT_LLM_API_KEY": "ollama",
        "PROFILE_AGENT_LLM_MODEL": "local-rgpd-profile-model",
        "MATCHING_AGENT_LLM_BASE_URL": "https://api.openai.com/v1",
        "MATCHING_AGENT_LLM_API_KEY": "match-secret",
        "MATCHING_AGENT_LLM_MODEL": "cloud-matching-model",
        "CV_AGENT_LLM_BASE_URL": "https://api.openai.com/v1",
        "CV_AGENT_LLM_API_KEY": "cv-secret",
        "CV_AGENT_LLM_MODEL": "cloud-cv-model",
        "APPLICATION_AGENT_LLM_BASE_URL": "https://api.mistral.ai/v1",
        "APPLICATION_AGENT_LLM_API_KEY": "app-secret",
        "APPLICATION_AGENT_LLM_MODEL": "cloud-app-model",
    }
    for key, val in env.items():
        monkeypatch.setenv(key, val)

    monkeypatch.setattr(
        PdfTextExtractor,
        "extract_text",
        lambda self, path: "Samira — AI Engineer seeking CDI in Paris.",
    )

    parser_models: list[str] = []
    original_init = CVProfileParser.__init__

    def _spy_init(self: CVProfileParser, llm_client: object, **kwargs: object) -> None:
        settings = getattr(llm_client, "settings", None)
        if settings is not None:
            parser_models.append(settings.model)
        original_init(self, llm_client, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(CVProfileParser, "__init__", _spy_init)
    monkeypatch.setattr(
        LangChainOpenAIClient,
        "complete_json",
        lambda self, system_prompt, user_prompt: _RoleTaggedFakeLLM(
            self.settings.model
        ).complete_json(system_prompt, user_prompt),
    )

    fake_pdf = tmp_path / "cv.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4 fake")
    out_profile = tmp_path / "profile.json"
    jobs_path = str(REPO_ROOT / "examples" / "sample_jobs.json")

    cli = JobAgentCLI(console=Console(record=True))
    commands = [
        ["import-cv", "--pdf", str(fake_pdf), "--output", str(out_profile)],
        ["match", "--cv", str(fake_pdf), "--jobs", jobs_path, "--limit", "1"],
        [
            "compare",
            "--cv",
            str(fake_pdf),
            "--offer-text",
            "Seeking Python and LangGraph engineer at NovaFlow AI.",
            "--offer-company",
            "NovaFlow AI",
        ],
        [
            "draft",
            "--cv",
            str(fake_pdf),
            "--offer-text",
            "Seeking Python and LangGraph engineer at NovaFlow AI.",
            "--offer-company",
            "NovaFlow AI",
        ],
        [
            "improve-cv",
            "--cv",
            str(fake_pdf),
            "--jobs",
            jobs_path,
            "--limit",
            "1",
        ],
    ]
    for argv in commands:
        assert cli.run(argv) == 0

    assert len(parser_models) == len(commands)
    assert all(model == "local-rgpd-profile-model" for model in parser_models)


def test_cli_live_log_redacts_api_keys(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """_redact_cli_args and LIVE_LOG_PATH must mask API keys and keep ollama."""
    import job_match_agent.cli as cli_module

    assert cli_module._redact_cli_args(["config", "--api-key", "sk-secret-12345"]) == [
        "config",
        "--api-key",
        "sk-***",
    ]
    assert cli_module._redact_cli_args(["config", "--api-key=sk-secret-12345"]) == [
        "config",
        "--api-key=sk-***",
    ]
    assert cli_module._redact_cli_args(["config", "--api-key", "abcd"]) == [
        "config",
        "--api-key",
        "***",
    ]
    assert cli_module._redact_cli_args(["config", "--api-key", "ollama"]) == [
        "config",
        "--api-key",
        "ollama",
    ]

    log_file = tmp_path / "live.log"
    monkeypatch.setattr(cli_module, "LIVE_LOG_PATH", log_file)
    cli = JobAgentCLI()
    assert cli.run(["config", "--api-key", "sk-secret-12345"]) == 0
    assert cli.run(["config", "--api-key=sk-other-98765"]) == 0
    log_text = log_file.read_text(encoding="utf-8")
    assert "sk-secret-12345" not in log_text
    assert "sk-other-98765" not in log_text
    assert "--api-key sk-***" in log_text
    assert "--api-key=sk-***" in log_text
