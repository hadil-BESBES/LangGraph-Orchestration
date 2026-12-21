"""Unit tests for LangGraph @tool definitions and CLI tools listing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from rich.console import Console

from job_match_agent.cli import JobAgentCLI
from job_match_agent.cv_parser import PdfTextExtractor
from job_match_agent.graph import TOOL_CATALOG, build_agent_tools
from job_match_agent.models import LLMSettings

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeToolLLM:
    """Deterministic fake LLM client for offline @tool testing."""

    def __init__(self) -> None:
        self.calls = 0

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        del system_prompt
        self.calls += 1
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
        return json.dumps(
            {
                "score": 88,
                "matching_skills": ["Python"],
                "missing_skills": [],
                "criteria_alignment": "Strong alignment.",
                "tailored_pitch": "Strong Python & LangGraph background.",
            }
        )


def test_build_agent_tools_matches_tool_catalog() -> None:
    """build_agent_tools should expose all 9 job-search tools in TOOL_CATALOG."""
    tools = build_agent_tools(llm_client=_FakeToolLLM(), settings=LLMSettings())
    names = [tool.name for tool in tools]
    expected = [descriptor.name for descriptor in TOOL_CATALOG]
    assert names == expected
    assert len(names) == 9
    assert "get_workflow_diagram" not in names


def test_list_job_sources_and_search_job_offers_skip_llm() -> None:
    """Metadata and search tools should return expected payloads without LLM calls."""
    llm = _FakeToolLLM()
    tools = {
        t.name: t
        for t in build_agent_tools(
            llm_client=llm,
            settings=LLMSettings(api_key="sk-secret1234"),
        )
    }

    sources_payload = tools["list_job_sources"].invoke({})
    assert "arbeitnow" in sources_payload["sources"]
    assert sources_payload["llm_config"]["api_key"] == "sk-***"
    assert len(sources_payload["tools"]) == 9

    search_payload = tools["search_job_offers"].invoke(
        {
            "live": False,
            "jobs_path": str(REPO_ROOT / "examples" / "sample_jobs.json"),
            "limit": 2,
        }
    )
    assert search_payload["count"] == 2
    assert len(search_payload["offers"]) == 2
    assert llm.calls == 0


def test_import_cv_profile_tool_parses_and_saves_json(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """import_cv_profile tool should parse CV text and optionally write JSON."""
    monkeypatch.setattr(
        PdfTextExtractor,
        "extract_text",
        lambda self, path: "Samira — AI Engineer looking for CDI in Paris.",
    )
    out_file = tmp_path / "profile.json"
    tools = {
        t.name: t
        for t in build_agent_tools(llm_client=_FakeToolLLM(), settings=LLMSettings())
    }

    payload = tools["import_cv_profile"].invoke(
        {"pdf_path": "fake_cv.pdf", "output_path": str(out_file)}
    )
    assert payload["profile"]["name"] == "Samira"
    assert payload["saved_to"] == str(out_file)
    assert out_file.is_file()


def test_match_and_compare_tools_end_to_end() -> None:
    """match_and_rank_jobs and compare_cv_to_offer tools should run end-to-end."""
    tools = {
        t.name: t
        for t in build_agent_tools(llm_client=_FakeToolLLM(), settings=LLMSettings())
    }

    matched = tools["match_and_rank_jobs"].invoke(
        {
            "profile_path": str(REPO_ROOT / "examples" / "candidate_profile.json"),
            "jobs_path": str(REPO_ROOT / "examples" / "sample_jobs.json"),
            "limit": 2,
        }
    )
    assert matched["count"] == 2
    assert matched["results"][0]["score"] == 88

    compared = tools["compare_cv_to_offer"].invoke(
        {
            "profile_path": str(REPO_ROOT / "examples" / "candidate_profile.json"),
            "offer_text": "Seeking Python & LangGraph AI engineer.",
            "offer_company": "ToolLabs",
        }
    )
    assert compared["result"]["job"]["company"] == "ToolLabs"


def test_cli_tools_lists_registered_tools() -> None:
    """CLI tools command should display registered LangGraph @tool entries."""
    console = Console(record=True)
    cli = JobAgentCLI(llm_client=_FakeToolLLM(), console=console)

    assert cli.run(["tools"]) == 0
    assert "match_and_rank_jobs" in console.export_text()
