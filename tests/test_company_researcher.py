"""Unit tests for DuckDuckGoCompanySearcher, CompanyResearcher, @tool, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from rich.console import Console

from job_match_agent.cli import JobAgentCLI
from job_match_agent.config import LLMSettings
from job_match_agent.graph import build_agent_tools
from job_match_agent.models import CompanySearchResult
from job_match_agent.services.company_researcher import (
    CompanyResearcher,
    DuckDuckGoCompanySearcher,
)

_SAMPLE_DDG_HTML = """
<html>
  <body>
    <div class="result">
      <a class="result__a"
         href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fnovaflow.ai%2Fengineering">
        NovaFlow AI Engineering Blog
      </a>
      <a class="result__snippet">
        NovaFlow AI builds LangGraph and Python agent orchestration with
        FastAPI and Docker.
      </a>
    </div>
    <div class="result">
      <a class="result__a" href="https://novaflow.ai/careers">
        Careers at NovaFlow AI
      </a>
      <div class="result__snippet">
        Hiring engineers experienced in PyTorch, Redis, and AWS.
      </div>
    </div>
  </body>
</html>
"""

_SAMPLE_INSTANT_JSON = {
    "Heading": "NovaFlow AI",
    "AbstractText": "NovaFlow AI develops enterprise LLM workflow software.",
    "AbstractURL": "https://novaflow.ai",
    "RelatedTopics": [
        {
            "Text": "NovaFlow Cloud - Hosted Kubernetes orchestration platform.",
            "FirstURL": "https://novaflow.ai/cloud",
        }
    ],
}


class _FakeSummaryLLM:
    """Deterministic fake LLM returning a CompanySummaryPayload JSON string."""

    def __init__(self) -> None:
        self.calls = 0

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        del system_prompt, user_prompt
        self.calls += 1
        return json.dumps(
            {
                "overview": (
                    "NovaFlow AI builds LangGraph-powered enterprise workflows "
                    "using Python, FastAPI, Docker, and Kubernetes."
                ),
                "key_highlights": [
                    "Runs Python & LangGraph agent orchestration in production",
                    "Operates hosted Kubernetes infrastructure on AWS",
                ],
                "tech_signals": ["Python", "LangGraph", "Kubernetes"],
            }
        )


def test_duckduckgo_searcher_parses_html_and_supplements_instant_answer() -> None:
    """Searcher should decode uddg redirects and supplement with Instant Answer."""

    def handler(request: httpx.Request) -> httpx.Response:
        if "html.duckduckgo.com" in str(request.url):
            return httpx.Response(200, text=_SAMPLE_DDG_HTML)
        return httpx.Response(200, json=_SAMPLE_INSTANT_JSON)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    searcher = DuckDuckGoCompanySearcher(http_client=client)

    results, warnings = searcher.search("NovaFlow AI", "tech stack", max_results=4)
    assert warnings == []
    assert len(results) == 4
    assert results[0].url == "https://novaflow.ai/engineering"
    assert results[0].source == "duckduckgo_html"
    assert any(item.source == "duckduckgo_instant" for item in results)


def test_duckduckgo_searcher_records_html_error_and_falls_back() -> None:
    """HTML endpoint errors should become warnings and still return Instant Answer."""

    def handler(request: httpx.Request) -> httpx.Response:
        if "html.duckduckgo.com" in str(request.url):
            return httpx.Response(503, text="Service unavailable")
        return httpx.Response(200, json=_SAMPLE_INSTANT_JSON)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    searcher = DuckDuckGoCompanySearcher(http_client=client)

    results, warnings = searcher.search("NovaFlow AI", max_results=2)
    assert len(warnings) == 1
    assert "duckduckgo_html" in warnings[0]
    assert len(results) == 2
    assert results[0].source == "duckduckgo_instant"


def test_company_researcher_retrieval_only_and_llm_summary() -> None:
    """CompanyResearcher should work without LLM and synthesize when summarize=True."""

    def handler(request: httpx.Request) -> httpx.Response:
        if "html.duckduckgo.com" in str(request.url):
            return httpx.Response(200, text=_SAMPLE_DDG_HTML)
        return httpx.Response(200, json=_SAMPLE_INSTANT_JSON)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    searcher = DuckDuckGoCompanySearcher(http_client=client)
    llm = _FakeSummaryLLM()
    researcher = CompanyResearcher(searcher=searcher, llm_client=llm)

    with pytest.raises(ValueError, match="empty"):
        researcher.research("   ")

    raw_brief = researcher.research("NovaFlow AI", summarize=False)
    assert llm.calls == 0
    assert raw_brief.used_llm_summary is False
    assert "Python" in raw_brief.tech_signals
    assert "LangGraph" in raw_brief.tech_signals
    assert "FastAPI" in raw_brief.tech_signals

    llm_brief = researcher.research("NovaFlow AI", summarize=True)
    assert llm.calls == 1
    assert llm_brief.used_llm_summary is True
    assert "Kubernetes" in llm_brief.tech_signals
    assert "enterprise workflows" in llm_brief.overview


def test_research_company_tool_and_cli_command(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """research_company @tool and job-agent research CLI should run offline cleanly."""
    fake_results = [
        CompanySearchResult(
            title="NovaFlow AI Stack",
            url="https://novaflow.ai/stack",
            snippet="Uses Python, LangGraph, FastAPI, and Docker in production.",
            source="duckduckgo_html",
        )
    ]
    monkeypatch.setattr(
        DuckDuckGoCompanySearcher,
        "search",
        lambda self, company, focus="", max_results=5: (fake_results, []),
    )

    llm = _FakeSummaryLLM()
    tools = {
        t.name: t for t in build_agent_tools(llm_client=llm, settings=LLMSettings())
    }

    md_out = tmp_path / "company.md"
    tool_payload = tools["research_company"].invoke(
        {
            "company": "NovaFlow AI",
            "summarize": False,
            "output_path": str(md_out),
        }
    )
    assert tool_payload["saved_to"] == str(md_out)
    assert md_out.is_file()
    assert "## Public Sources" in md_out.read_text(encoding="utf-8")
    assert llm.calls == 0

    cli_json_out = tmp_path / "research.json"
    console = Console(record=True)
    cli = JobAgentCLI(llm_client=llm, console=console)
    exit_code = cli.run(
        [
            "research",
            "--company",
            "NovaFlow AI",
            "--summarize",
            "--output-json",
            str(cli_json_out),
        ]
    )
    assert exit_code == 0
    assert llm.calls == 1
    assert cli_json_out.is_file()
    rendered = console.export_text()
    assert "Company Research Brief" in rendered
    assert "NovaFlow AI Stack" in rendered
