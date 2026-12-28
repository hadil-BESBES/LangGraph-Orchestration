"""Offline unit tests for the job-search-agent MCP server and CLI wrapper."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

import mcp_server as root_mcp_server
from job_match_agent.config import LLMSettings
from job_match_agent.graph.tools import TOOL_CATALOG
from job_match_agent.mcp_server import (
    MCP_SERVER_NAME,
    _build_arg_parser,
    create_mcp_server,
    main,
)
from job_match_agent.models import CompanySearchResult
from job_match_agent.services.company_researcher import DuckDuckGoCompanySearcher
from job_match_agent.services.cv_parser import PdfTextExtractor

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeMCPToolLLM:
    """Deterministic fake LLM routing prompt types to valid Pydantic JSON payloads."""

    def __init__(self) -> None:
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
                        "orchestration pipelines with self-critique loops."
                    ),
                    "recruiter_email": (
                        "Hello, I noticed NovaFlow AI is hiring an AI Agent Engineer. "
                        "My Python and LangGraph experience aligns closely."
                    ),
                    "linkedin_message": (
                        "Hi! Excited about the AI Agent Engineer role at NovaFlow AI "
                        "and would love to connect."
                    ),
                    "key_talking_points": [
                        "Built LangGraph orchestration workflows with retries",
                        "Experienced in Python and Pydantic v2",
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
                            "rationale": (
                                "Highlights production workflow orchestration."
                            ),
                        }
                    ],
                    "upskilling_roadmap": [
                        {
                            "week": "Week 1-2",
                            "focus_skill": "Docker",
                            "action_items": [
                                "Containerize Job-Search-Agent with Docker",
                            ],
                            "deliverable": "Containerized MCP server deployment",
                        }
                    ],
                    "executive_summary": (
                        "Strong Python/LangGraph core; adding Docker closes key gaps."
                    ),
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


def test_create_mcp_server_registers_all_eleven_tools() -> None:
    """create_mcp_server should advertise job-search-agent and all 11 tools."""
    server = create_mcp_server(
        llm_client=_FakeMCPToolLLM(),
        settings=LLMSettings(api_key="sk-secret1234"),
    )
    assert server.name == MCP_SERVER_NAME == "job-search-agent"

    registered = asyncio.run(server.list_tools())
    assert [tool.name for tool in registered] == [d.name for d in TOOL_CATALOG]
    assert len(registered) == 11

    schemas_by_name = {tool.name: tool.input_schema for tool in registered}
    for tool in registered:
        assert tool.description and tool.description.strip()

    assert set(schemas_by_name["list_job_sources"].get("properties", {})) == set()
    assert {"live", "limit", "jobs_path"}.issubset(
        schemas_by_name["search_job_offers"]["properties"]
    )
    assert {"pdf_path", "output_path"}.issubset(
        schemas_by_name["import_cv_profile"]["properties"]
    )
    assert {"profile_path"}.issubset(
        schemas_by_name["get_candidate_profile"]["properties"]
    )
    assert {"profile_path", "target_roles", "mobility", "contract_types"}.issubset(
        schemas_by_name["update_candidate_profile"]["properties"]
    )
    assert {"profile_path", "jobs_path", "min_score"}.issubset(
        schemas_by_name["match_and_rank_jobs"]["properties"]
    )
    assert {"offer_url", "offer_file", "offer_text"}.issubset(
        schemas_by_name["compare_cv_to_offer"]["properties"]
    )
    assert {"tone", "language", "offer_text"}.issubset(
        schemas_by_name["draft_application"]["properties"]
    )
    assert {"timeframe_weeks", "jobs_path"}.issubset(
        schemas_by_name["analyze_skill_gaps"]["properties"]
    )
    assert {"company", "focus", "summarize"}.issubset(
        schemas_by_name["research_company"]["properties"]
    )
    assert {"cv_path", "use_llm", "offer_text"}.issubset(
        schemas_by_name["check_cv_ats"]["properties"]
    )


def test_mcp_zero_llm_tools_execute_without_llm_calls(tmp_path: Path) -> None:
    """Zero-LLM MCP tools should run offline without invoking the LLM client."""
    llm = _FakeMCPToolLLM()
    server = create_mcp_server(
        llm_client=llm,
        settings=LLMSettings(api_key="sk-secret1234"),
    )

    sources_res = asyncio.run(server.call_tool("list_job_sources", {}))
    assert not sources_res.is_error
    sources_data = sources_res.structured_content
    assert sources_data is not None
    assert "arbeitnow" in sources_data["sources"]
    assert sources_data["llm_config"]["api_key"] == "sk-***"
    assert len(sources_data["tools"]) == 11

    search_res = asyncio.run(
        server.call_tool(
            "search_job_offers",
            {
                "live": False,
                "jobs_path": str(REPO_ROOT / "examples" / "sample_jobs.json"),
                "limit": 2,
            },
        )
    )
    assert not search_res.is_error
    assert search_res.structured_content is not None
    assert search_res.structured_content["count"] == 2
    assert len(search_res.structured_content["offers"]) == 2

    cv_file = tmp_path / "sample_cv.txt"
    cv_file.write_text(
        (
            "Samira Ben Ali\n"
            "samira@example.com | +33 6 12 34 56 78 | linkedin.com/in/samira\n"
            "Summary\nAI engineer with 2 years of Python and LangGraph.\n"
            "Experience\nAI Engineer - Built Pydantic/FastAPI flows (2024-2026).\n"
            "Skills\nPython, LangGraph, Pydantic, FastAPI, Docker\n"
            "Education\nMSc Computer Science\n"
        ),
        encoding="utf-8",
    )
    ats_res = asyncio.run(
        server.call_tool(
            "check_cv_ats",
            {"cv_path": str(cv_file), "use_llm": False},
        )
    )
    assert not ats_res.is_error
    assert ats_res.structured_content is not None
    report = ats_res.structured_content["report"]
    assert 0 <= report["ats_score_percent"] <= 100
    assert llm.calls == 0


def test_mcp_llm_and_web_tools_execute_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """All LLM-backed and web-search MCP tools should execute end-to-end."""
    monkeypatch.setattr(
        PdfTextExtractor,
        "extract_text",
        lambda self, path: "Samira — AI Engineer looking for CDI in Paris.",
    )
    monkeypatch.setattr(
        DuckDuckGoCompanySearcher,
        "search",
        lambda self, company, focus="", max_results=5: (
            [
                CompanySearchResult(
                    title="NovaFlow AI Engineering",
                    url="https://novaflow.ai/engineering",
                    snippet=(
                        "NovaFlow AI builds LangGraph workflows with Python & Docker."
                    ),
                )
            ],
            [],
        ),
    )

    llm = _FakeMCPToolLLM()
    server = create_mcp_server(llm_client=llm, settings=LLMSettings())

    profile_out = tmp_path / "parsed_profile.json"
    import_res = asyncio.run(
        server.call_tool(
            "import_cv_profile",
            {"pdf_path": "fake_cv.pdf", "output_path": str(profile_out)},
        )
    )
    assert not import_res.is_error
    assert import_res.structured_content is not None
    assert import_res.structured_content["profile"]["name"] == "Samira"
    assert profile_out.is_file()

    match_res = asyncio.run(
        server.call_tool(
            "match_and_rank_jobs",
            {
                "profile_path": str(REPO_ROOT / "examples" / "candidate_profile.json"),
                "jobs_path": str(REPO_ROOT / "examples" / "sample_jobs.json"),
                "limit": 2,
            },
        )
    )
    assert not match_res.is_error
    assert match_res.structured_content is not None
    assert match_res.structured_content["count"] == 2
    assert match_res.structured_content["results"][0]["score"] == 88

    compare_res = asyncio.run(
        server.call_tool(
            "compare_cv_to_offer",
            {
                "profile_path": str(REPO_ROOT / "examples" / "candidate_profile.json"),
                "offer_text": "Seeking Python and LangGraph AI Engineer.",
                "offer_company": "NovaFlow AI",
            },
        )
    )
    assert not compare_res.is_error
    assert compare_res.structured_content is not None
    assert compare_res.structured_content["result"]["job"]["company"] == "NovaFlow AI"

    draft_res = asyncio.run(
        server.call_tool(
            "draft_application",
            {
                "profile_path": str(REPO_ROOT / "examples" / "candidate_profile.json"),
                "offer_text": "Build Python & LangGraph agents at NovaFlow AI.",
                "offer_company": "NovaFlow AI",
            },
        )
    )
    assert not draft_res.is_error
    assert draft_res.structured_content is not None
    assert "NovaFlow AI" in draft_res.structured_content["draft"]["cover_letter"]

    gap_res = asyncio.run(
        server.call_tool(
            "analyze_skill_gaps",
            {
                "profile_path": str(REPO_ROOT / "examples" / "candidate_profile.json"),
                "jobs_path": str(REPO_ROOT / "examples" / "sample_jobs.json"),
                "limit": 2,
                "timeframe_weeks": 4,
            },
        )
    )
    assert not gap_res.is_error
    assert gap_res.structured_content is not None
    assert gap_res.structured_content["report"]["timeframe_weeks"] == 4

    research_res = asyncio.run(
        server.call_tool(
            "research_company",
            {"company": "NovaFlow AI", "summarize": False},
        )
    )
    assert not research_res.is_error
    assert research_res.structured_content is not None
    assert research_res.structured_content["brief"]["company"] == "NovaFlow AI"
    assert "Python" in research_res.structured_content["brief"]["tech_signals"]


def test_mcp_cli_parser_main_dispatch_and_root_wrapper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI parser, transport dispatch, and root mcp_server module should work."""
    parser = _build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.transport == "stdio"
    assert defaults.host == "127.0.0.1"
    assert defaults.port == 8000

    http_args = parser.parse_args(
        ["--transport", "streamable-http", "--host", "0.0.0.0", "--port", "9001"]
    )
    assert http_args.transport == "streamable-http"
    assert http_args.host == "0.0.0.0"
    assert http_args.port == 9001

    recorded_runs: list[tuple[str, dict[str, Any]]] = []

    class _DummyServer:
        def run(self, transport: str = "stdio", **kwargs: Any) -> None:
            recorded_runs.append((transport, kwargs))

    monkeypatch.setattr(
        "job_match_agent.mcp_server.create_mcp_server",
        lambda settings=None, **kwargs: _DummyServer(),
    )

    assert main([]) == 0
    assert main(["--transport", "streamable-http", "--port", "9001"]) == 0
    assert recorded_runs == [
        ("stdio", {}),
        ("streamable-http", {"host": "127.0.0.1", "port": 9001}),
    ]
    assert root_mcp_server.create_mcp_server is create_mcp_server
    assert root_mcp_server.main is main
