"""Unit tests for LangGraph @tool definitions, JobMatchChatAgent, and CLI chat."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from rich.console import Console

from job_match_agent.cli import JobAgentCLI
from job_match_agent.cv_parser import PdfTextExtractor
from job_match_agent.graph import TOOL_CATALOG, JobMatchChatAgent, build_agent_tools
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
    """build_agent_tools should expose all 10 tools defined in TOOL_CATALOG."""
    tools = build_agent_tools(llm_client=_FakeToolLLM(), settings=LLMSettings())
    names = [tool.name for tool in tools]
    expected = [descriptor.name for descriptor in TOOL_CATALOG]
    assert names == expected
    assert len(names) == 10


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
    assert len(sources_payload["tools"]) == 10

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


def test_match_compare_and_diagram_tools_end_to_end() -> None:
    """match_and_rank_jobs, compare_cv_to_offer, and diagram tools should work."""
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

    main_mermaid = tools["get_workflow_diagram"].invoke({"include_worker": False})
    worker_mermaid = tools["get_workflow_diagram"].invoke({"include_worker": True})
    assert "human_review_gate" in main_mermaid
    assert "critique_evaluation" in worker_mermaid


def test_chat_agent_executes_tool_node_loop_and_keeps_memory() -> None:
    """JobMatchChatAgent should invoke ToolNode and preserve multi-turn memory."""
    recorded_histories: list[list[Any]] = []

    def _fake_bound_invoke(messages: list[Any]) -> AIMessage:
        recorded_histories.append(list(messages))
        last_msg = messages[-1]
        if isinstance(last_msg, HumanMessage) and "search" in str(last_msg.content):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_job_offers",
                        "args": {
                            "live": False,
                            "jobs_path": str(
                                REPO_ROOT / "examples" / "sample_jobs.json"
                            ),
                            "limit": 1,
                        },
                        "id": "call_search_1",
                        "type": "tool_call",
                    }
                ],
            )
        if getattr(last_msg, "type", "") == "tool":
            return AIMessage(content="Found 1 local job offer for you.")
        return AIMessage(
            content=f"Conversation has {len(messages)} messages in this thread."
        )

    bound_runnable = MagicMock()
    bound_runnable.invoke.side_effect = _fake_bound_invoke

    fake_chat_model = MagicMock()
    fake_chat_model.bind_tools.return_value = bound_runnable

    agent = JobMatchChatAgent(
        settings=LLMSettings(),
        llm_client=_FakeToolLLM(),
        chat_model=fake_chat_model,
    )

    turn1 = agent.chat("Please search local jobs.", thread_id="thread-1")
    assert turn1.tool_calls_made == ["search_job_offers"]
    assert "Found 1 local job offer" in turn1.reply
    assert turn1.thread_id == "thread-1"

    greeting = agent.build_greeting()
    assert "Hello! How can I help you today? I can:" in greeting
    for expected_line in (
        "- List available job sources",
        "- Search job offers from available sources",
        "- Parse your CV PDF into a validated CandidateProfile",
        "- Match and rank jobs",
        "- Compare your CV to an offer",
        "- Draft a tailored cover letter, recruiter email, and LinkedIn message",
        (
            "- Analyze skill gaps, suggest CV improvements, and build an "
            "upskilling roadmap"
        ),
        "- Research a company (products, tech stack, and recent news)",
        "- Check if your CV is ATS-compatible (score % and concrete fixes)",
        "- Show the workflow diagram",
    ):
        assert expected_line in greeting
    assert "Where do you want to start?" in greeting

    turn2 = agent.chat("How many messages so far?", thread_id="thread-1")
    assert turn2.tool_calls_made == []
    assert len(recorded_histories[-1]) > len(recorded_histories[0])
    assert "tools" in agent.render_mermaid()


def test_chat_agent_falls_back_when_bind_tools_unsupported() -> None:
    """JobMatchChatAgent should fall back cleanly when bind_tools is rejected."""
    fake_chat_model = MagicMock()
    fake_chat_model.bind_tools.side_effect = ValueError(
        "Tool calling is not supported by this model."
    )
    fake_chat_model.invoke.return_value = AIMessage(
        content="Use job-agent match to rank offers."
    )

    agent = JobMatchChatAgent(
        settings=LLMSettings(),
        llm_client=_FakeToolLLM(),
        chat_model=fake_chat_model,
    )
    turn = agent.chat("What can you do?", thread_id="fallback-thread")
    assert turn.tool_calls_made == []
    assert "job-agent match" in turn.reply
    fake_chat_model.invoke.assert_called_once()


def test_cli_tools_graph_chat_and_interactive_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI should support tools, graph --chat, and multi-turn chat commands."""
    bound_runnable = MagicMock()
    bound_runnable.invoke.return_value = AIMessage(content="Hello from chat agent!")
    fake_chat_model = MagicMock()
    fake_chat_model.bind_tools.return_value = bound_runnable

    console = Console(record=True)
    cli = JobAgentCLI(
        llm_client=_FakeToolLLM(),
        console=console,
        chat_model=fake_chat_model,
    )

    assert cli.run(["tools"]) == 0
    assert "match_and_rank_jobs" in console.export_text()

    assert cli.run(["graph", "--chat"]) == 0
    assert "tools" in console.export_text()

    inputs = iter(["Hi agent", "exit"])
    monkeypatch.setattr(cli, "_read_chat_input", lambda: next(inputs))
    assert cli.run(["chat", "--thread-id", "cli-chat-1"]) == 0
    rendered = console.export_text()
    assert "Hello! How can I help you today? I can:" in rendered
    assert "Where do you want to start?" in rendered
    assert "Hello from chat agent!" in rendered
