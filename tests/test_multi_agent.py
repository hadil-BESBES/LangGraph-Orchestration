"""Offline unit tests for scoping + 4 specialized executor multi-agent graph."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import ValidationError
from rich.console import Console

from job_match_agent.cli import JobAgentCLI
from job_match_agent.graph import (
    AGENT_SPECS_BY_ROLE,
    ALL_AGENT_SPECS,
    EXECUTOR_AGENT_SPECS,
    SCOPING_AGENT_SPEC,
    TOOL_CATALOG,
    MultiAgentOrchestrator,
    ScopedExecutorAgent,
    ScopingRouter,
    build_agent_tools,
)
from job_match_agent.models import LLMSettings, ScopingDecision

REPO_ROOT = Path(__file__).resolve().parent.parent


class _ScriptedScopingLLM:
    """Fake JSON LLM returning pre-scripted responses for ScopingRouter."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        del system_prompt
        self.prompts.append(user_prompt)
        if len(self._responses) > 1:
            return self._responses.pop(0)
        return self._responses[0]


class _FakeToolBackendLLM:
    """Deterministic fake LLM used by tools and fallback paths."""

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        del system_prompt, user_prompt
        return json.dumps(
            {
                "score": 88,
                "matching_skills": ["Python"],
                "missing_skills": [],
                "criteria_alignment": "Strong alignment.",
                "tailored_pitch": "Strong Python & LangGraph background.",
            }
        )


def test_agent_specs_cover_all_nine_tools_with_zero_overlap() -> None:
    """Option 1 specs should split 9 tools cleanly (3/2/3/1) with 0 for scoping."""
    assert SCOPING_AGENT_SPEC.role == "scoping_agent"
    assert SCOPING_AGENT_SPEC.allowed_tools == ()
    assert len(EXECUTOR_AGENT_SPECS) == 4
    assert len(ALL_AGENT_SPECS) == 5

    expected_split = {
        "agent_discovery": (
            "list_job_sources",
            "search_job_offers",
            "research_company",
        ),
        "agent_matching": ("match_and_rank_jobs", "compare_cv_to_offer"),
        "agent_cv": ("import_cv_profile", "check_cv_ats", "analyze_skill_gaps"),
        "agent_application": ("draft_application",),
    }

    seen_tools: list[str] = []
    for role, expected_tools in expected_split.items():
        spec = AGENT_SPECS_BY_ROLE[role]  # type: ignore[index]
        assert spec.allowed_tools == expected_tools
        seen_tools.extend(spec.allowed_tools)

    assert len(seen_tools) == len(set(seen_tools)) == 9
    assert set(seen_tools) == {d.name for d in TOOL_CATALOG}


def test_scoped_executor_enforces_strict_allowlist_and_rejects_scoping() -> None:
    """ScopedExecutorAgent should bind only allowed tools and reject misconfig."""
    all_tools = build_agent_tools(
        llm_client=_FakeToolBackendLLM(),
        settings=LLMSettings(),
    )
    fake_chat_model = MagicMock()

    with pytest.raises(ValueError, match="toolless router"):
        ScopedExecutorAgent(
            spec=SCOPING_AGENT_SPEC,
            all_tools=all_tools,
            chat_model=fake_chat_model,
        )

    with pytest.raises(ValueError, match="missing required tools"):
        ScopedExecutorAgent(
            spec=AGENT_SPECS_BY_ROLE["agent_application"],
            all_tools=[t for t in all_tools if t.name != "draft_application"],
            chat_model=fake_chat_model,
        )

    orchestrator = MultiAgentOrchestrator(
        settings=LLMSettings(),
        llm_client=_FakeToolBackendLLM(),
        chat_model=fake_chat_model,
    )
    for role, executor in orchestrator.executors.items():
        assert executor.tool_names == AGENT_SPECS_BY_ROLE[role].allowed_tools


def test_scoping_decision_validation_edges() -> None:
    """ScopingDecision should enforce payload rules and valid agent roles."""
    with pytest.raises(ValidationError, match="requires at least one task"):
        ScopingDecision(action="delegate", tasks=[])

    with pytest.raises(ValidationError, match="requires a non-empty reply"):
        ScopingDecision(action="direct_reply", reply="   ")

    with pytest.raises(ValidationError, match="requires a non-empty reply"):
        ScopingDecision(action="clarify", reply="")

    with pytest.raises(ValidationError):
        ScopingDecision.model_validate(
            {
                "action": "delegate",
                "tasks": [{"agent": "unknown_agent", "instruction": "Do stuff"}],
            }
        )


def test_scoping_router_retries_and_falls_back_to_clarify() -> None:
    """ScopingRouter should retry malformed JSON and fall back cleanly."""
    llm = _ScriptedScopingLLM(
        [
            "not valid json",
            json.dumps(
                {
                    "action": "clarify",
                    "reply": "Please provide your CV PDF path for the ATS audit.",
                    "tasks": [],
                    "reasoning": "Missing CV path.",
                }
            ),
        ]
    )
    router = ScopingRouter(llm_client=llm, max_retries=2)
    decision = router.route("Audit my CV")
    assert decision.action == "clarify"
    assert "CV PDF path" in decision.reply
    assert len(llm.prompts) == 2

    broken_router = ScopingRouter(
        llm_client=_ScriptedScopingLLM(["still broken", "{bad}"]),
        max_retries=2,
    )
    fallback = broken_router.route("Do something")
    assert fallback.action == "clarify"
    assert "clarify" in fallback.reply.lower()


def test_multi_agent_direct_reply_and_clarify_skip_executors() -> None:
    """Greetings and clarifications should end at scoping_agent with 0 tools."""
    scoping_llm = _ScriptedScopingLLM(
        [
            json.dumps(
                {
                    "action": "direct_reply",
                    "reply": "Hello! Tell me which role or CV task you want.",
                    "tasks": [],
                    "reasoning": "User greeting.",
                }
            ),
            json.dumps(
                {
                    "action": "clarify",
                    "reply": "Which CV file should I audit?",
                    "tasks": [],
                    "reasoning": "Missing file path.",
                }
            ),
        ]
    )
    fake_chat_model = MagicMock()
    orchestrator = MultiAgentOrchestrator(
        settings=LLMSettings(),
        llm_client=_FakeToolBackendLLM(),
        chat_model=fake_chat_model,
        scoping_router=ScopingRouter(llm_client=scoping_llm),
    )

    turn1 = orchestrator.chat("Hello!", thread_id="t-direct")
    assert turn1.action == "direct_reply"
    assert turn1.agents_invoked == []
    assert turn1.tool_calls_made == []
    assert "Hello!" in turn1.reply
    fake_chat_model.bind_tools.assert_not_called()

    turn2 = orchestrator.chat("Check my ATS score", thread_id="t-direct")
    assert turn2.action == "clarify"
    assert turn2.agents_invoked == []
    assert "Which CV file" in turn2.reply


def test_multi_agent_single_executor_discovery_and_cv_routing(
    tmp_path: Path,
) -> None:
    """Scoping agent should dispatch isolated executors with bound tools."""
    cv_file = tmp_path / "cv.txt"
    cv_file.write_text(
        (
            "Hadil Besbes\nhadil@example.com | +33 6 12 34 56 78\n"
            "Summary\nAI Engineer\nExperience\nLangGraph developer.\n"
            "Skills\nPython, LangGraph\nEducation\nMSc CS\n"
        ),
        encoding="utf-8",
    )

    scoping_llm = _ScriptedScopingLLM(
        [
            json.dumps(
                {
                    "action": "delegate",
                    "reply": "",
                    "tasks": [
                        {
                            "agent": "agent_discovery",
                            "instruction": "Search local sample jobs.",
                        }
                    ],
                    "reasoning": "Job discovery task.",
                }
            ),
            json.dumps(
                {
                    "action": "delegate",
                    "reply": "",
                    "tasks": [
                        {
                            "agent": "agent_cv",
                            "instruction": "Check CV ATS score without LLM.",
                        }
                    ],
                    "reasoning": "ATS check task.",
                }
            ),
        ]
    )

    bound_tools_seen: list[list[str]] = []

    def _fake_bind_tools(tools: list[Any]) -> MagicMock:
        tool_names = [t.name for t in tools]
        bound_tools_seen.append(tool_names)
        runnable = MagicMock()

        def _invoke(messages: list[BaseMessage]) -> AIMessage:
            last = messages[-1]
            if getattr(last, "type", "") == "tool":
                return AIMessage(content=f"Executed {tool_names} cleanly.")
            if "search_job_offers" in tool_names:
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
                                "limit": 2,
                            },
                            "id": "call_disc_1",
                            "type": "tool_call",
                        }
                    ],
                )
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "check_cv_ats",
                        "args": {"cv_path": str(cv_file), "use_llm": False},
                        "id": "call_cv_1",
                        "type": "tool_call",
                    }
                ],
            )

        runnable.invoke.side_effect = _invoke
        return runnable

    fake_chat_model = MagicMock()
    fake_chat_model.bind_tools.side_effect = _fake_bind_tools

    orchestrator = MultiAgentOrchestrator(
        settings=LLMSettings(),
        llm_client=_FakeToolBackendLLM(),
        chat_model=fake_chat_model,
        scoping_router=ScopingRouter(llm_client=scoping_llm),
    )

    disc_turn = orchestrator.chat("Find local Python jobs", thread_id="single-1")
    assert disc_turn.action == "delegate"
    assert disc_turn.agents_invoked == ["agent_discovery"]
    assert disc_turn.tool_calls_made == ["search_job_offers"]
    assert len(disc_turn.traces) == 1

    cv_turn = orchestrator.chat("Audit my CV ATS score", thread_id="single-2")
    assert cv_turn.action == "delegate"
    assert cv_turn.agents_invoked == ["agent_cv"]
    assert cv_turn.tool_calls_made == ["check_cv_ats"]
    assert bound_tools_seen[0] == [
        "list_job_sources",
        "search_job_offers",
        "research_company",
    ]
    assert bound_tools_seen[-1] == [
        "import_cv_profile",
        "check_cv_ats",
        "analyze_skill_gaps",
    ]


def test_multi_agent_sequential_multi_step_and_memory(tmp_path: Path) -> None:
    """Multi-step requests should chain multiple executors and preserve context."""
    cv_file = tmp_path / "cv_multi.txt"
    cv_file.write_text(
        (
            "Hadil Besbes\nhadil@example.com\nSummary\nAI Engineer\n"
            "Experience\nPython and LangGraph.\nSkills\nPython\nEducation\nMSc\n"
        ),
        encoding="utf-8",
    )

    scoping_llm = _ScriptedScopingLLM(
        [
            json.dumps(
                {
                    "action": "delegate",
                    "reply": "",
                    "tasks": [
                        {
                            "agent": "agent_cv",
                            "instruction": "Audit CV ATS readiness.",
                        },
                        {
                            "agent": "agent_discovery",
                            "instruction": "Search matching local offers.",
                        },
                    ],
                    "reasoning": "Audit CV first then discover jobs.",
                }
            ),
            json.dumps(
                {
                    "reply": (
                        "1) ATS audit completed by CV Agent. "
                        "2) Discovery Agent found 1 local offer."
                    )
                }
            ),
            json.dumps(
                {
                    "action": "direct_reply",
                    "reply": "We just audited your CV and searched local jobs.",
                    "tasks": [],
                    "reasoning": "Follow-up recall.",
                }
            ),
        ]
    )

    seen_prompts: list[str] = []

    def _fake_bind_tools(tools: list[Any]) -> MagicMock:
        tool_names = [t.name for t in tools]
        runnable = MagicMock()

        def _invoke(messages: list[BaseMessage]) -> AIMessage:
            last = messages[-1]
            if isinstance(last, HumanMessage):
                seen_prompts.append(str(last.content))
            if getattr(last, "type", "") == "tool":
                if "check_cv_ats" in tool_names:
                    return AIMessage(content="ATS score is 85%.")
                return AIMessage(content="Found 1 AI Engineer role.")
            if "check_cv_ats" in tool_names:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "check_cv_ats",
                            "args": {"cv_path": str(cv_file), "use_llm": False},
                            "id": "call_step1",
                            "type": "tool_call",
                        }
                    ],
                )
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
                        "id": "call_step2",
                        "type": "tool_call",
                    }
                ],
            )

        runnable.invoke.side_effect = _invoke
        return runnable

    fake_chat_model = MagicMock()
    fake_chat_model.bind_tools.side_effect = _fake_bind_tools

    orchestrator = MultiAgentOrchestrator(
        settings=LLMSettings(),
        llm_client=_FakeToolBackendLLM(),
        chat_model=fake_chat_model,
        scoping_router=ScopingRouter(llm_client=scoping_llm),
    )

    turn1 = orchestrator.chat("Audit my CV and find jobs", thread_id="multi-1")
    assert turn1.action == "delegate"
    assert turn1.agents_invoked == ["agent_cv", "agent_discovery"]
    assert turn1.tool_calls_made == ["check_cv_ats", "search_job_offers"]
    assert len(turn1.traces) == 2
    assert "ATS score is 85%." in seen_prompts[-1]
    assert "CV Agent" in turn1.reply and "Discovery Agent" in turn1.reply

    turn2 = orchestrator.chat("What did we just do?", thread_id="multi-1")
    assert turn2.action == "direct_reply"
    assert turn2.agents_invoked == []
    assert turn2.traces == []
    assert "ATS audit" in scoping_llm.prompts[-1] or "audit" in scoping_llm.prompts[-1]


def test_mermaid_topology_and_cli_agents_graph_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mermaid graph and CLI agents/graph/chat commands should work end-to-end."""
    fake_chat_model = MagicMock()
    console = Console(record=True)

    class _FakeCLIScopingLLM:
        def complete_json(self, system_prompt: str, user_prompt: str) -> str:
            del system_prompt, user_prompt
            return json.dumps(
                {
                    "action": "direct_reply",
                    "reply": "Hello from the scoping agent!",
                    "tasks": [],
                    "reasoning": "Greeting.",
                }
            )

    cli = JobAgentCLI(
        llm_client=_FakeCLIScopingLLM(),
        console=console,
        chat_model=fake_chat_model,
    )

    assert cli.run(["agents"]) == 0
    agents_out = console.export_text()
    for role_name in (
        "scoping_agent",
        "agent_discovery",
        "agent_matching",
        "agent_cv",
        "agent_application",
    ):
        assert role_name in agents_out

    assert cli.run(["graph", "--multi-agent"]) == 0
    graph_out = console.export_text()
    for node_name in (
        "scoping_agent",
        "dispatch_task",
        "agent_discovery",
        "agent_matching",
        "agent_cv",
        "agent_application",
        "synthesize_response",
    ):
        assert node_name in graph_out

    inputs = iter(["Hello", "exit"])
    monkeypatch.setattr(cli, "_read_chat_input", lambda: next(inputs))
    assert cli.run(["chat", "--thread-id", "cli-ma-1"]) == 0
    chat_out = console.export_text()
    assert "Hello! How can I help you today? I can help you with:" in chat_out
    for expected_line in (
        "Job Discovery:",
        "Job Matching:",
        "Match and rank fetched job offers against your profile",
        "Match and score a proposed external job offer against your profile",
        "CV & ATS Analysis:",
        "Application Drafting:",
        "Where do you want to start?",
    ):
        assert expected_line in chat_out
    assert "Route: direct_reply | Agents: scoping_agent | Tools: none" in chat_out
    assert "Hello from the scoping agent!" in chat_out
