"""Unit tests for LangGraph @tool definitions and CLI tools listing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from rich.console import Console

from job_match_agent.cli import JobAgentCLI
from job_match_agent.graph import TOOL_CATALOG, build_agent_tools
from job_match_agent.models import LLMSettings
from job_match_agent.services.cv_parser import PdfTextExtractor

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
    """build_agent_tools should expose all 11 job-search tools in TOOL_CATALOG."""
    tools = build_agent_tools(llm_client=_FakeToolLLM(), settings=LLMSettings())
    names = [tool.name for tool in tools]
    expected = [descriptor.name for descriptor in TOOL_CATALOG]
    assert names == expected
    assert len(names) == 11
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
    assert "francetravail" in sources_payload["sources"]
    assert "adzuna" in sources_payload["sources"]
    assert "francetravail" in sources_payload["source_status"]
    assert "adzuna" in sources_payload["source_status"]
    assert sources_payload["llm_config"]["api_key"] == "sk-***"
    assert len(sources_payload["tools"]) == 11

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


def test_get_and_update_candidate_profile_tools(tmp_path: Path) -> None:
    """Profile tools should read, update, clean stale keywords, and validate."""
    from pydantic import ValidationError

    from job_match_agent.models import CandidateProfile

    profile_path = tmp_path / "profile.local.json"
    initial = CandidateProfile(
        name="John Doe",
        title="AI Intern",
        target_roles=["AI Intern"],
        experience_level="Intern",
        years_experience=1,
        skills=["Python", "FastAPI"],
        contract_types=["Stage"],
        preferred_locations=["Paris"],
        mobility="Île-de-France",
        work_modes=["Hybrid"],
        keywords=["Python", "Stage", "AI Intern"],
    )
    profile_path.write_text(
        json.dumps(initial.model_dump(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    llm = _FakeToolLLM()
    tools = {
        t.name: t for t in build_agent_tools(llm_client=llm, settings=LLMSettings())
    }

    viewed = tools["get_candidate_profile"].invoke({"profile_path": str(profile_path)})
    assert viewed["profile"]["name"] == "John Doe"
    assert "Mobility: Île-de-France" in viewed["highlights"]
    assert llm.calls == 0

    updated = tools["update_candidate_profile"].invoke(
        {
            "profile_path": str(profile_path),
            "target_roles": "AI Engineer, Backend Developer",
            "contract_types": "CDI, thèse",
            "experience_level": "Senior",
            "years_experience": 4,
            "work_modes": "télétravail, hybride",
            "mobility": "",
        }
    )
    assert llm.calls == 0
    prof = updated["profile"]
    assert prof["contract_types"] == ["CDI", "PhD"]
    assert prof["work_modes"] == ["Remote", "Hybrid"]
    assert prof["target_roles"] == ["AI Engineer", "Backend Developer"]
    assert prof["mobility"] == ""
    assert prof["years_experience"] == 4
    # Dropped old contracts/roles must be cleaned out of keywords.
    assert "Stage" not in prof["keywords"]
    assert "AI Intern" not in prof["keywords"]
    for token in ("CDI", "PhD", "AI Engineer", "Backend Developer", "Python"):
        assert token in prof["keywords"]

    with pytest.raises(ValidationError):
        tools["update_candidate_profile"].invoke(
            {"profile_path": str(profile_path), "skills": ""}
        )


def test_search_job_offers_local_preranks_with_profile(tmp_path: Path) -> None:
    """search_job_offers(live=False) should pre-rank local JSON offers by profile."""
    from job_match_agent.models import CandidateProfile

    profile_path = tmp_path / "profile.json"
    profile_path.write_text(
        json.dumps(
            CandidateProfile(
                name="Samira",
                title="AI Engineer",
                target_roles=["AI Engineer"],
                years_experience=2,
                skills=["Python", "LangGraph"],
                contract_types=["CDI"],
            ).model_dump()
        ),
        encoding="utf-8",
    )
    jobs_path = tmp_path / "jobs.json"
    jobs_path.write_text(
        json.dumps(
            [
                {
                    "id": "low-fit",
                    "title": "Sales Manager",
                    "company": "OtherCo",
                    "contract_type": "Freelance",
                    "description": "Enterprise B2B outbound sales.",
                },
                {
                    "id": "high-fit",
                    "title": "AI Engineer",
                    "company": "NovaFlow",
                    "contract_type": "CDI",
                    "description": "Build Python and LangGraph agents.",
                    "required_skills": ["Python", "LangGraph"],
                },
            ]
        ),
        encoding="utf-8",
    )

    llm = _FakeToolLLM()
    tools = {
        t.name: t for t in build_agent_tools(llm_client=llm, settings=LLMSettings())
    }
    res = tools["search_job_offers"].invoke(
        {
            "live": False,
            "jobs_path": str(jobs_path),
            "profile_path": str(profile_path),
            "limit": 2,
        }
    )
    assert llm.calls == 0
    assert res["offers"][0]["id"] == "high-fit"


def test_update_candidate_profile_rejects_invalid_years_and_missing_file(
    tmp_path: Path,
) -> None:
    """update_candidate_profile should reject bad years_experience and missing files."""
    from pydantic import ValidationError

    from job_match_agent.models import CandidateProfile

    profile_path = tmp_path / "profile.local.json"
    profile_path.write_text(
        json.dumps(
            CandidateProfile(
                name="John Doe",
                title="AI Engineer",
                years_experience=2,
                skills=["Python"],
            ).model_dump()
        ),
        encoding="utf-8",
    )

    tools = {
        t.name: t
        for t in build_agent_tools(llm_client=_FakeToolLLM(), settings=LLMSettings())
    }
    for bad_years in (-1, 65):
        with pytest.raises(ValidationError):
            tools["update_candidate_profile"].invoke(
                {
                    "profile_path": str(profile_path),
                    "years_experience": bad_years,
                }
            )

    with pytest.raises(FileNotFoundError):
        tools["update_candidate_profile"].invoke(
            {
                "profile_path": str(tmp_path / "does_not_exist.json"),
                "experience_level": "Senior",
            }
        )
