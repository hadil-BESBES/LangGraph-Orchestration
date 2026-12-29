"""Offline unit tests for scoping + 5 specialized executor multi-agent graph."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import ValidationError
from rich.console import Console

from job_match_agent.agents import (
    ApplicationWorkflow,
    MatchingWorkflow,
    ReActAgent,
    RouterAgent,
    build_discovery_agent,
    enforce_task_prerequisites,
    format_redacted_discovery_context,
    redact_profile_for_discovery,
)
from job_match_agent.cli import JobAgentCLI
from job_match_agent.config import AGENT_REGISTRY, LLMSettings
from job_match_agent.graph import (
    ALL_AGENT_SPECS,
    EXECUTOR_AGENT_SPECS,
    SCOPING_AGENT_SPEC,
    TOOL_CATALOG,
    MainOrchestrator,
    build_agent_tools,
)
from job_match_agent.models import (
    AgentTask,
    CandidateProfile,
    ExecutorTrace,
    ScopingDecision,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class _ScriptedScopingLLM:
    """Fake JSON LLM returning pre-scripted responses for RouterAgent."""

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


def test_agent_specs_cover_all_eleven_tools_with_zero_overlap() -> None:
    """Agent specs should split 11 tools cleanly (3/2/3/2/1) with 0 for scoping."""
    assert SCOPING_AGENT_SPEC.role == "scoping_agent"
    assert SCOPING_AGENT_SPEC.allowed_tools == ()
    assert len(EXECUTOR_AGENT_SPECS) == 5
    assert len(ALL_AGENT_SPECS) == 6

    expected_split = {
        "agent_discovery": (
            "list_job_sources",
            "search_job_offers",
            "research_company",
        ),
        "agent_matching": ("match_and_rank_jobs", "compare_cv_to_offer"),
        "agent_profile": (
            "import_cv_profile",
            "get_candidate_profile",
            "update_candidate_profile",
        ),
        "agent_cv": (
            "check_cv_ats",
            "analyze_skill_gaps",
        ),
        "agent_application": ("draft_application",),
    }

    seen_tools: list[str] = []
    for role, expected_tools in expected_split.items():
        spec = AGENT_REGISTRY[role]  # type: ignore[index]
        assert spec.allowed_tools == expected_tools
        seen_tools.extend(spec.allowed_tools)

    assert len(seen_tools) == len(set(seen_tools)) == 11
    assert set(seen_tools) == {d.name for d in TOOL_CATALOG}

    assert AGENT_REGISTRY["scoping_agent"].execution_mode == "router"
    assert AGENT_REGISTRY["agent_profile"].execution_mode == "react"
    assert AGENT_REGISTRY["agent_discovery"].execution_mode == "react"
    assert AGENT_REGISTRY["agent_cv"].execution_mode == "react"
    assert AGENT_REGISTRY["agent_matching"].execution_mode == "workflow"
    assert AGENT_REGISTRY["agent_application"].execution_mode == "workflow"


def test_scoped_executor_enforces_strict_allowlist_and_rejects_scoping(
    tmp_path: Path,
) -> None:
    """ReActAgent should bind only allowed tools and reject misconfig."""
    all_tools = build_agent_tools(
        llm_client=_FakeToolBackendLLM(),
        settings=LLMSettings(),
    )
    fake_chat_model = MagicMock()

    with pytest.raises(ValueError, match="toolless router"):
        ReActAgent(
            spec=SCOPING_AGENT_SPEC,
            all_tools=all_tools,
            chat_model=fake_chat_model,
        )

    with pytest.raises(ValueError, match="missing required tools"):
        ReActAgent(
            spec=AGENT_REGISTRY["agent_application"],
            all_tools=[t for t in all_tools if t.name != "draft_application"],
            chat_model=fake_chat_model,
        )

    orchestrator = MainOrchestrator(
        settings=LLMSettings(),
        llm_client=_FakeToolBackendLLM(),
        chat_model=fake_chat_model,
        profile_cache_dir=tmp_path,
    )
    assert set(orchestrator.executors.keys()) == {
        "agent_profile",
        "agent_discovery",
        "agent_cv",
    }
    assert set(orchestrator.workflows.keys()) == {
        "agent_matching",
        "agent_application",
    }
    assert isinstance(orchestrator.workflows["agent_matching"], MatchingWorkflow)
    assert isinstance(orchestrator.workflows["agent_application"], ApplicationWorkflow)
    for role, executor in orchestrator.executors.items():
        assert isinstance(executor, ReActAgent)
        assert executor.tool_names == AGENT_REGISTRY[role].allowed_tools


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


def test_router_agent_retries_and_falls_back_to_clarify() -> None:
    """RouterAgent should retry malformed JSON and fall back cleanly."""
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
    router = RouterAgent(llm_client=llm, max_retries=2)
    decision = router.route("Audit my CV")
    assert decision.action == "clarify"
    assert "CV PDF path" in decision.reply
    assert len(llm.prompts) == 2

    broken_router = RouterAgent(
        llm_client=_ScriptedScopingLLM(["still broken", "{bad}"]),
        max_retries=2,
    )
    fallback = broken_router.route("Do something")
    assert fallback.action == "clarify"
    assert "clarify" in fallback.reply.lower()


def test_multi_agent_direct_reply_and_clarify_skip_executors(
    tmp_path: Path,
) -> None:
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
    orchestrator = MainOrchestrator(
        settings=LLMSettings(),
        llm_client=_FakeToolBackendLLM(),
        chat_model=fake_chat_model,
        router_agent=RouterAgent(llm_client=scoping_llm),
        profile_cache_dir=tmp_path,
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
            "John Doe\njohn.doe@example.com | +33 6 12 34 56 78\n"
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

    orchestrator = MainOrchestrator(
        settings=LLMSettings(),
        llm_client=_FakeToolBackendLLM(),
        chat_model=fake_chat_model,
        router_agent=RouterAgent(llm_client=scoping_llm),
        profile_cache_dir=tmp_path,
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
        "check_cv_ats",
        "analyze_skill_gaps",
    ]


def test_multi_agent_sequential_multi_step_and_memory(tmp_path: Path) -> None:
    """Multi-step requests should chain multiple executors and preserve context."""
    cv_file = tmp_path / "cv_multi.txt"
    cv_file.write_text(
        (
            "John Doe\njohn.doe@example.com\nSummary\nAI Engineer\n"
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

    orchestrator = MainOrchestrator(
        settings=LLMSettings(),
        llm_client=_FakeToolBackendLLM(),
        chat_model=fake_chat_model,
        router_agent=RouterAgent(llm_client=scoping_llm),
        profile_cache_dir=tmp_path,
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
    tmp_path: Path,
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
        "agent_profile",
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
        "agent_profile",
        "agent_cv",
        "agent_application",
        "synthesize_response",
    ):
        assert node_name in graph_out

    inputs = iter(["Hello", "exit"])
    monkeypatch.setattr(cli, "_read_chat_input", lambda: next(inputs))
    assert cli.run(["chat", "--thread-id", "cli-ma-1"]) == 0
    chat_out = console.export_text()
    assert "Let's start by providing the path to your PDF CV file" in chat_out
    assert "CandidateProfile" in chat_out
    assert "Route: direct_reply | Agents: scoping_agent | Tools: none" in chat_out
    assert "Hello from the scoping agent!" in chat_out

    orchestrator = MainOrchestrator(
        settings=LLMSettings(),
        llm_client=_FakeCLIScopingLLM(),
        chat_model=fake_chat_model,
        profile_cache_dir=tmp_path,
    )
    menu = orchestrator.build_actions_menu()
    assert menu.startswith("Job Discovery:")
    assert "Your CandidateProfile is ready!" not in menu
    for expected_line in (
        "Job Discovery:",
        "Browse live job offers across supported boards",
        "Job Matching:",
        "Match & score job offers against your profile",
        "Candidate Profile:",
        "View your current CandidateProfile anytime",
        "Update your CandidateProfile details",
        "CV & ATS Analysis:",
        "Application Drafting:",
    ):
        assert expected_line in menu
    assert "Parse your CV PDF into a validated CandidateProfile" not in menu


def test_multi_agent_cv_onboarding_edit_confirm_and_view_profile(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """CV onboarding should auto-save, support edits, confirm, and view anytime."""
    from job_match_agent.services.cv_parser import PdfTextExtractor

    monkeypatch.setattr(
        PdfTextExtractor,
        "extract_text",
        lambda self, path: "John Doe - AI Engineer - Recherche CDI a Paris",
    )

    class _CVToolBackendLLM:
        def complete_json(self, system_prompt: str, user_prompt: str) -> str:
            del user_prompt
            if "resume parser" in system_prompt:
                return json.dumps(
                    {
                        "name": "John Doe",
                        "title": "AI Engineer",
                        "target_roles": ["AI Engineer", "Backend Developer"],
                        "experience_level": "Junior",
                        "years_experience": 2,
                        "skills": ["Python", "LangGraph", "FastAPI"],
                        "keywords": ["Python", "AI Engineer"],
                        "domains": ["AI"],
                        "contract_types": ["CDI"],
                        "preferred_locations": ["Paris"],
                        "mobility": "Île-de-France",
                        "work_modes": ["Hybrid"],
                        "languages": ["French", "English"],
                        "summary": "AI engineer building LangGraph systems.",
                    }
                )
            return json.dumps({})

    scoping_llm = _ScriptedScopingLLM(
        [
            json.dumps(
                {
                    "action": "delegate",
                    "reply": "",
                    "tasks": [
                        {
                            "agent": "agent_profile",
                            "instruction": "Parse cv.pdf into CandidateProfile.",
                        }
                    ],
                    "reasoning": "User provided PDF CV path.",
                }
            ),
            json.dumps(
                {
                    "action": "delegate",
                    "reply": "",
                    "tasks": [
                        {
                            "agent": "agent_profile",
                            "instruction": "Update profile to Senior and PhD.",
                        }
                    ],
                    "reasoning": "User requested profile edit.",
                }
            ),
            json.dumps(
                {
                    "action": "direct_reply",
                    "reply": "Great, your profile is confirmed!",
                    "tasks": [],
                    "reasoning": "User confirmed profile.",
                }
            ),
            json.dumps(
                {
                    "action": "delegate",
                    "reply": "",
                    "tasks": [
                        {
                            "agent": "agent_profile",
                            "instruction": "Display active CandidateProfile.",
                        }
                    ],
                    "reasoning": "User asked to view profile.",
                }
            ),
        ]
    )

    saved_profile_path = tmp_path / "profile_onboard-1.local.json"
    call_step = 0
    seen_contexts: list[str] = []

    def _fake_bind_tools(tools: list[Any]) -> MagicMock:
        del tools
        runnable = MagicMock()

        def _invoke(messages: list[BaseMessage]) -> AIMessage:
            nonlocal call_step
            last = messages[-1]
            if isinstance(last, HumanMessage):
                seen_contexts.append(str(last.content))
            if getattr(last, "type", "") == "tool":
                return AIMessage(content="Profile tool executed.")
            call_step += 1
            if call_step == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "import_cv_profile",
                            "args": {"pdf_path": "fake_cv.pdf"},
                            "id": "call_import_1",
                            "type": "tool_call",
                        }
                    ],
                )
            if call_step == 2:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "update_candidate_profile",
                            "args": {
                                "profile_path": str(saved_profile_path),
                                "experience_level": "Senior",
                                "years_experience": 4,
                                "contract_types": "CDI, PhD",
                            },
                            "id": "call_update_1",
                            "type": "tool_call",
                        }
                    ],
                )
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_candidate_profile",
                        "args": {"profile_path": str(saved_profile_path)},
                        "id": "call_get_1",
                        "type": "tool_call",
                    }
                ],
            )

        runnable.invoke.side_effect = _invoke
        return runnable

    fake_chat_model = MagicMock()
    fake_chat_model.bind_tools.side_effect = _fake_bind_tools

    orchestrator = MainOrchestrator(
        settings=LLMSettings(),
        llm_client=_CVToolBackendLLM(),
        chat_model=fake_chat_model,
        router_agent=RouterAgent(llm_client=scoping_llm),
        profile_cache_dir=tmp_path,
    )

    turn1 = orchestrator.chat("fake_cv.pdf", thread_id="onboard-1")
    assert turn1.agents_invoked == ["agent_profile"]
    assert turn1.tool_calls_made == ["import_cv_profile"]
    assert saved_profile_path.is_file()
    assert "CandidateProfile Highlights:" in turn1.reply
    assert "Full Name: John Doe" in turn1.reply
    assert "Target Roles: AI Engineer, Backend Developer" in turn1.reply
    assert "Mobility: Île-de-France" in turn1.reply
    assert 'reply "confirm"' in turn1.reply

    turn2 = orchestrator.chat(
        "Change seniority to Senior, 4 years, CDI or PhD",
        thread_id="onboard-1",
    )
    assert turn2.agents_invoked == ["agent_profile"]
    assert turn2.tool_calls_made == ["update_candidate_profile"]
    assert str(saved_profile_path) in scoping_llm.prompts[1]
    assert str(saved_profile_path) in seen_contexts[1]
    assert "Seniority Level: Senior" in turn2.reply
    assert "Years of Experience: 4" in turn2.reply
    assert "CDI, PhD" in turn2.reply
    assert "Updated!" in turn2.reply

    turn3 = orchestrator.chat("confirm", thread_id="onboard-1")
    assert turn3.action == "direct_reply"
    assert (
        "Change confirmed. I have updated your profile with the latest "
        "details. How can I help you next?\n"
        "Would you like to search for jobs, or perhaps refine your CV?"
    ) in turn3.reply
    assert "Your CandidateProfile is ready!" not in turn3.reply
    assert "View your current CandidateProfile anytime" in turn3.reply

    turn4 = orchestrator.chat("show my profile", thread_id="onboard-1")
    assert turn4.agents_invoked == ["agent_profile"]
    assert turn4.tool_calls_made == ["get_candidate_profile"]
    assert "CandidateProfile Highlights:" in turn4.reply
    assert "Seniority Level: Senior" in turn4.reply
    assert "How can I help you next?" not in turn4.reply


def test_multi_agent_chains_fetched_offers_to_matching_and_hides_cv_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Fetched offers should persist to session state and skip CV PDF re-parsing."""
    from job_match_agent.services.cv_parser import PdfTextExtractor

    monkeypatch.setattr(
        PdfTextExtractor,
        "extract_text",
        lambda self, path: "Samira Benali - AI Engineer - CDI Paris",
    )

    class _ChainBackendLLM:
        def complete_json(self, system_prompt: str, user_prompt: str) -> str:
            if "resume parser" in system_prompt:
                return json.dumps(
                    {
                        "name": "Samira Benali",
                        "title": "AI Engineer",
                        "target_roles": ["AI Engineer"],
                        "experience_level": "Junior",
                        "years_experience": 2,
                        "skills": ["Python", "LangGraph"],
                        "keywords": ["Python", "CDI"],
                        "domains": ["AI"],
                        "contract_types": ["CDI"],
                        "preferred_locations": ["Paris"],
                        "work_modes": ["Hybrid"],
                        "languages": ["English"],
                        "summary": "AI engineer.",
                    }
                )
            return json.dumps(
                {
                    "score": 91,
                    "matching_skills": ["Python"],
                    "missing_skills": [],
                    "criteria_alignment": "Strong fit.",
                    "tailored_pitch": "Ready to contribute with Python and LangGraph.",
                }
            )

    scoping_llm = _ScriptedScopingLLM(
        [
            json.dumps(
                {
                    "action": "delegate",
                    "reply": "",
                    "tasks": [
                        {
                            "agent": "agent_profile",
                            "instruction": "Import fake_cv.pdf.",
                        }
                    ],
                    "reasoning": "Onboarding.",
                }
            ),
            json.dumps(
                {
                    "action": "delegate",
                    "reply": "",
                    "tasks": [
                        {
                            "agent": "agent_discovery",
                            "instruction": "Browse local offers.",
                        }
                    ],
                    "reasoning": "Discovery.",
                }
            ),
            json.dumps(
                {
                    "action": "delegate",
                    "reply": "",
                    "tasks": [
                        {
                            "agent": "agent_matching",
                            "instruction": "Score those fetched offers.",
                        }
                    ],
                    "reasoning": "Matching.",
                }
            ),
        ]
    )

    offers_cache_path = tmp_path / "offers_chain-1.local.json"
    profile_cache_path = tmp_path / "profile_chain-1.local.json"
    seen_contexts: dict[str, str] = {}
    step = 0

    def _fake_bind_tools(tools: list[Any]) -> MagicMock:
        tool_names = [t.name for t in tools]
        runnable = MagicMock()

        def _invoke(messages: list[BaseMessage]) -> AIMessage:
            nonlocal step
            last = messages[-1]
            if isinstance(last, HumanMessage):
                if "import_cv_profile" in tool_names:
                    seen_contexts["profile"] = str(last.content)
                elif "search_job_offers" in tool_names:
                    seen_contexts["discovery"] = str(last.content)
                elif "match_and_rank_jobs" in tool_names:
                    seen_contexts["matching"] = str(last.content)
            if getattr(last, "type", "") == "tool":
                return AIMessage(content="Step executed cleanly.")
            step += 1
            if step == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "import_cv_profile",
                            "args": {"pdf_path": "fake_cv.pdf"},
                            "id": "call_imp",
                            "type": "tool_call",
                        }
                    ],
                )
            if step == 2:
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
                                "profile_path": str(profile_cache_path),
                                "limit": 2,
                            },
                            "id": "call_srch",
                            "type": "tool_call",
                        }
                    ],
                )
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "match_and_rank_jobs",
                        "args": {
                            "live": False,
                            "jobs_path": str(offers_cache_path),
                            "profile_path": str(profile_cache_path),
                            "limit": 2,
                        },
                        "id": "call_mtch",
                        "type": "tool_call",
                    }
                ],
            )

        runnable.invoke.side_effect = _invoke
        return runnable

    fake_chat_model = MagicMock()
    fake_chat_model.bind_tools.side_effect = _fake_bind_tools

    orchestrator = MainOrchestrator(
        settings=LLMSettings(),
        llm_client=_ChainBackendLLM(),
        chat_model=fake_chat_model,
        router_agent=RouterAgent(llm_client=scoping_llm),
        profile_cache_dir=tmp_path,
    )

    orchestrator.chat("fake_cv.pdf", thread_id="chain-1")
    disc_turn = orchestrator.chat("search local offers", thread_id="chain-1")
    assert disc_turn.tool_calls_made == ["search_job_offers"]
    assert offers_cache_path.is_file()
    cached_offers = json.loads(offers_cache_path.read_text(encoding="utf-8"))
    assert len(cached_offers) == 2

    # Once active_profile_path exists, discovery must NOT receive cv_path or PII name.
    assert "Active CV PDF:" not in seen_contexts["discovery"]
    assert "Samira Benali" not in seen_contexts["discovery"]
    assert str(profile_cache_path) in seen_contexts["discovery"]

    match_turn = orchestrator.chat("score them", thread_id="chain-1")
    assert match_turn.tool_calls_made == ["match_and_rank_jobs"]
    assert str(offers_cache_path) in scoping_llm.prompts[2]
    # Matching runs directly as a workflow subgraph — zero ReAct wrapper call!
    assert "matching" not in seen_contexts
    assert "Ranked Job Matches" in match_turn.reply


def test_executor_receives_multiline_offer_and_recovers_from_tool_value_error(
    tmp_path: Path,
) -> None:
    """Matching workflow should score pasted multiline offers with 0 ReAct calls."""
    multiline_offer = (
        "match and score this offer with my profile:\n"
        "Assistant Ressources Humaines - H/F\n"
        "Paris 13e - Inserm\n"
        "Maitrise d'Excel et gestion administrative."
    )
    scoping_llm = _ScriptedScopingLLM(
        [
            json.dumps(
                {
                    "action": "delegate",
                    "reply": "",
                    "tasks": [
                        {
                            "agent": "agent_matching",
                            "instruction": "Compare the user's pasted offer.",
                            "params": {
                                "mode": "compare",
                                "profile_path": str(
                                    REPO_ROOT / "examples" / "candidate_profile.json"
                                ),
                            },
                        }
                    ],
                    "reasoning": "Single-offer comparison.",
                }
            ),
        ]
    )

    fake_chat_model = MagicMock()
    orchestrator = MainOrchestrator(
        settings=LLMSettings(),
        llm_client=_FakeToolBackendLLM(),
        chat_model=fake_chat_model,
        router_agent=RouterAgent(llm_client=scoping_llm),
        profile_cache_dir=tmp_path,
    )

    turn = orchestrator.chat(multiline_offer, thread_id="paste-recover-1")
    assert turn.agents_invoked == ["agent_matching"]
    assert turn.tool_calls_made == ["compare_cv_to_offer"]
    assert "88/100" in turn.reply
    fake_chat_model.bind_tools.assert_not_called()


def test_cli_chat_survives_blank_lines_and_turn_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interactive chat should ignore blank lines and survive orchestrator errors."""
    console = Console(record=True)
    cli = JobAgentCLI(
        llm_client=_FakeToolBackendLLM(),
        console=console,
        chat_model=MagicMock(),
    )

    call_count = 0

    def _flaky_chat(
        self: MainOrchestrator, message: str, thread_id: str = "default"
    ) -> Any:
        nonlocal call_count
        del self, thread_id
        call_count += 1
        if call_count == 1:
            raise ValueError(
                "Provide at least one of offer_url, offer_file, or offer_text."
            )
        from job_match_agent.models import MultiAgentTurnResult

        return MultiAgentTurnResult(
            action="direct_reply",
            reply=f"Recovered on: {message}",
            thread_id="resilient-1",
        )

    monkeypatch.setattr(MainOrchestrator, "chat", _flaky_chat)
    inputs = iter(["", "bad offer", "hello again", "exit"])
    monkeypatch.setattr(cli, "_read_chat_input", lambda: next(inputs))

    assert cli.run(["chat", "--thread-id", "resilient-1"]) == 0
    rendered = console.export_text()
    assert "Provide at least one of offer_url" in rendered
    assert "Recovered on: hello again" in rendered
    assert call_count == 2


def test_clean_pasted_chat_text_strips_rich_panel_borders() -> None:
    """Copied Rich panel borders should be stripped without cutting off offer lines."""
    from job_match_agent.cli import _clean_pasted_chat_text

    boxed = (
        "╭──────────────────────────────────────────────╮\n"
        "Analyze skill gaps with this offer : "
        "1.  **Machine Learning Engineer | Practice IA**  │\n"
        "│     *   **Company:** MARGO                     │\n"
        "│     *   **Contract Type:** Permanent contract  │\n"
        "│     *   **Location:** Paris                    │\n"
        "│     *   **Key Focus:** Industrialization and   │\n"
        "│ Kubernetes, FastAPI).                          │\n"
        "╰──────────────────────────────────────────────╯\n"
    )
    cleaned = _clean_pasted_chat_text(boxed)
    assert "╭" not in cleaned
    assert "╰" not in cleaned
    assert "│" not in cleaned
    assert "Machine Learning Engineer | Practice IA" in cleaned
    assert "**Company:** MARGO" in cleaned
    assert "Kubernetes, FastAPI)." in cleaned


def test_read_chat_input_captures_full_tty_multiline_paste(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TTY reader should keep readline line 1, drain chunks, and wait for tail."""
    import builtins
    import os
    import select
    import sys

    from rich.console import Console

    line_1 = (
        "Analyze skill gaps with this offer : "
        "1.  **Machine Learning Engineer | Practice IA**  │"
    )
    burst_no_newline = (
        "│     *   **Company:** MARGO                     │\n"
        "│     *   **Contract Type:** Permanent contract  │\n"
        "│     *   **Location:** Paris                    │\n"
        "│     *   **Key Focus:** MLOps, Docker,          │"
    ).encode()
    trailing_line = "│ Kubernetes, FastAPI).                          │\n".encode()

    select_calls = iter([([0], [], []), ([], [], []), ([], [], [])])
    read_calls = iter([burst_no_newline, trailing_line])
    monkeypatch.setattr(builtins, "input", lambda prompt="": line_1)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdin, "fileno", lambda: 0)
    monkeypatch.setattr(select, "select", lambda r, w, x, t: next(select_calls))
    monkeypatch.setattr(os, "read", lambda fd, n: next(read_calls))

    console = Console(record=True)
    cli = JobAgentCLI(llm_client=_FakeToolBackendLLM(), console=console)
    captured = cli._read_chat_input()

    assert "Machine Learning Engineer | Practice IA" in captured
    assert "MARGO" in captured
    assert "Kubernetes, FastAPI)." in captured
    assert "│" not in captured


def test_multi_agent_draft_application_renders_full_bundle_and_auto_saves(
    tmp_path: Path,
) -> None:
    """draft_application should render the full bundle and auto-save Markdown."""

    class _DraftBackendLLM:
        def complete_json(self, system_prompt: str, user_prompt: str) -> str:
            del system_prompt, user_prompt
            return json.dumps(
                {
                    "subject_line": "Application for Architecte Data & IA at 5 Degres",
                    "cover_letter": (
                        "Dear 5 Degres Toulouse team, I am excited to apply for "
                        "the Architecte Data & IA role. My background in Python, "
                        "RAG, and LLM architectures aligns with your Product Data "
                        "practice and client transformation roadmap."
                    ),
                    "recruiter_email": (
                        "Hello, I am reaching out regarding the Architecte Data & "
                        "IA position at 5 Degres Toulouse. I would love to discuss "
                        "how my experience in RAG, knowledge bases, and Python "
                        "can support your clients."
                    ),
                    "linkedin_message": (
                        "Hi! I just applied for the Architecte Data & IA role at "
                        "5 Degres Toulouse and would be glad to connect about your "
                        "Product Data practice."
                    ),
                    "key_talking_points": [
                        "Hands-on RAG and LLM architecture delivery",
                        "Structured roadmap framing for client projects",
                    ],
                }
            )

    scoping_llm = _ScriptedScopingLLM(
        [
            json.dumps(
                {
                    "action": "delegate",
                    "reply": "",
                    "tasks": [
                        {
                            "agent": "agent_application",
                            "instruction": "Draft application for 5 Degres.",
                            "params": {
                                "profile_path": str(
                                    REPO_ROOT / "examples" / "candidate_profile.json"
                                ),
                                "offer_text": (
                                    "Architecte Data & IA at 5 Degres Toulouse."
                                ),
                                "offer_title": "Architecte Data & IA",
                                "offer_company": "5 Degres Toulouse",
                            },
                        }
                    ],
                    "reasoning": "Application drafting.",
                }
            ),
        ]
    )

    fake_chat_model = MagicMock()
    orchestrator = MainOrchestrator(
        settings=LLMSettings(),
        llm_client=_DraftBackendLLM(),
        chat_model=fake_chat_model,
        router_agent=RouterAgent(llm_client=scoping_llm),
        profile_cache_dir=tmp_path,
    )

    turn = orchestrator.chat("Draft cover letter and email", thread_id="app-1")
    draft_path = tmp_path / "draft_app-1.md"
    assert draft_path.is_file()
    fake_chat_model.bind_tools.assert_not_called()
    assert "## Subject Line" in turn.reply
    assert "## Key Talking Points" in turn.reply
    assert "## Cover Letter" in turn.reply
    assert "## Recruiter Email" in turn.reply
    assert "## LinkedIn Message" in turn.reply
    assert "Dear 5 Degres Toulouse team" in turn.reply
    assert f"Saved draft to: {draft_path}" in turn.reply


def test_read_chat_input_paste_mode_and_eof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit /paste and triple-quote modes should collect lines; EOF exits."""
    import builtins
    import sys

    from rich.console import Console

    console = Console(record=True)
    cli = JobAgentCLI(llm_client=_FakeToolBackendLLM(), console=console)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)

    paste_lines = iter(["/paste", "│ Line 1 │", "│ Line 2 │", "END"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(paste_lines))
    assert cli._read_chat_input() == "Line 1\nLine 2"

    quote_lines = iter(['"""', "Offer A", "Offer B", '"""'])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(quote_lines))
    assert cli._read_chat_input() == "Offer A\nOffer B"

    def _raise_eof(prompt: str = "") -> str:
        raise EOFError

    monkeypatch.setattr(builtins, "input", _raise_eof)
    assert cli._read_chat_input() == "exit"


def test_multi_agent_implicit_confirmation_on_direct_action(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Jumping straight to job search after CV import confirms the profile."""
    from job_match_agent.services.cv_parser import PdfTextExtractor

    monkeypatch.setattr(
        PdfTextExtractor,
        "extract_text",
        lambda self, path: "Samira Benali - AI Engineer - CDI Paris",
    )

    class _ImportBackendLLM:
        def complete_json(self, system_prompt: str, user_prompt: str) -> str:
            del system_prompt, user_prompt
            return json.dumps(
                {
                    "name": "Samira Benali",
                    "title": "AI Engineer",
                    "target_roles": ["AI Engineer"],
                    "experience_level": "Junior",
                    "years_experience": 2,
                    "skills": ["Python", "LangGraph"],
                    "keywords": ["Python", "CDI"],
                    "domains": ["AI"],
                    "contract_types": ["CDI"],
                    "preferred_locations": ["Paris"],
                    "work_modes": ["Hybrid"],
                    "languages": ["English"],
                    "summary": "AI engineer.",
                }
            )

    scoping_llm = _ScriptedScopingLLM(
        [
            json.dumps(
                {
                    "action": "delegate",
                    "reply": "",
                    "tasks": [
                        {
                            "agent": "agent_profile",
                            "instruction": "Import fake_cv.pdf.",
                        }
                    ],
                    "reasoning": "Onboarding.",
                }
            ),
            json.dumps(
                {
                    "action": "delegate",
                    "reply": "",
                    "tasks": [
                        {
                            "agent": "agent_discovery",
                            "instruction": "Browse local offers.",
                        }
                    ],
                    "reasoning": "Skip confirm and browse.",
                }
            ),
            json.dumps(
                {
                    "action": "direct_reply",
                    "reply": "Ready for the next step.",
                    "tasks": [],
                    "reasoning": "Follow-up.",
                }
            ),
        ]
    )

    step = 0

    def _fake_bind_tools(tools: list[Any]) -> MagicMock:
        del tools
        runnable = MagicMock()

        def _invoke(messages: list[BaseMessage]) -> AIMessage:
            nonlocal step
            last = messages[-1]
            if getattr(last, "type", "") == "tool":
                return AIMessage(content="Done.")
            step += 1
            if step == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "import_cv_profile",
                            "args": {"pdf_path": "fake_cv.pdf"},
                            "id": "call_imp_implicit",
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
                        "id": "call_srch_implicit",
                        "type": "tool_call",
                    }
                ],
            )

        runnable.invoke.side_effect = _invoke
        return runnable

    fake_chat_model = MagicMock()
    fake_chat_model.bind_tools.side_effect = _fake_bind_tools

    orchestrator = MainOrchestrator(
        settings=LLMSettings(),
        llm_client=_ImportBackendLLM(),
        chat_model=fake_chat_model,
        router_agent=RouterAgent(llm_client=scoping_llm),
        profile_cache_dir=tmp_path,
    )

    orchestrator.chat("fake_cv.pdf", thread_id="implicit-1")
    orchestrator.chat("search local offers", thread_id="implicit-1")
    assert "Profile Confirmed: no" in scoping_llm.prompts[1]

    orchestrator.chat("what now?", thread_id="implicit-1")
    assert "Profile Confirmed: yes" in scoping_llm.prompts[2]


def test_import_cv_profile_ignores_placeholder_output_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Placeholder output_path labels must not create files in cwd."""
    from job_match_agent.services.cv_parser import PdfTextExtractor

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        PdfTextExtractor,
        "extract_text",
        lambda self, path: "Samira Benali - AI Engineer - CDI Paris",
    )

    class _ImportBackendLLM:
        def complete_json(self, system_prompt: str, user_prompt: str) -> str:
            del system_prompt, user_prompt
            return json.dumps(
                {
                    "name": "Samira Benali",
                    "title": "AI Engineer",
                    "target_roles": ["AI Engineer"],
                    "experience_level": "Junior",
                    "years_experience": 2,
                    "skills": ["Python", "LangGraph"],
                    "keywords": ["Python", "CDI"],
                    "domains": ["AI"],
                    "contract_types": ["CDI"],
                    "preferred_locations": ["Paris"],
                    "work_modes": ["Hybrid"],
                    "languages": ["English"],
                    "summary": "AI engineer.",
                }
            )

    scoping_llm = _ScriptedScopingLLM(
        [
            json.dumps(
                {
                    "action": "delegate",
                    "reply": "",
                    "tasks": [
                        {
                            "agent": "agent_profile",
                            "instruction": "Import fake_cv.pdf.",
                        }
                    ],
                    "reasoning": "Onboarding.",
                }
            ),
        ]
    )

    step = 0

    def _fake_bind_tools(tools: list[Any]) -> MagicMock:
        del tools
        runnable = MagicMock()

        def _invoke(messages: list[BaseMessage]) -> AIMessage:
            nonlocal step
            last = messages[-1]
            if getattr(last, "type", "") == "tool":
                return AIMessage(content="Profile imported.")
            step += 1
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "import_cv_profile",
                        "args": {
                            "pdf_path": "fake_cv.pdf",
                            "output_path": "Suggested Profile Path",
                        },
                        "id": "call_imp_placeholder",
                        "type": "tool_call",
                    }
                ],
            )

        runnable.invoke.side_effect = _invoke
        return runnable

    fake_chat_model = MagicMock()
    fake_chat_model.bind_tools.side_effect = _fake_bind_tools

    cache_dir = tmp_path / "cache"
    orchestrator = MainOrchestrator(
        settings=LLMSettings(),
        llm_client=_ImportBackendLLM(),
        chat_model=fake_chat_model,
        router_agent=RouterAgent(llm_client=scoping_llm),
        profile_cache_dir=cache_dir,
    )

    turn = orchestrator.chat("fake_cv.pdf", thread_id="safe-path-1")
    assert turn.tool_calls_made == ["import_cv_profile"]
    assert "Suggested Profile Path" not in scoping_llm.prompts[0]
    assert not (tmp_path / "Suggested Profile Path").exists()
    assert (cache_dir / "profile_safe-path-1.local.json").is_file()

    tools = {
        t.name: t
        for t in build_agent_tools(
            llm_client=_ImportBackendLLM(),
            settings=LLMSettings(),
        )
    }
    angle_result = tools["import_cv_profile"].invoke(
        {"pdf_path": "fake_cv.pdf", "output_path": "<Suggested Profile Path>"}
    )
    assert angle_result["saved_to"] is None
    assert not (tmp_path / "<Suggested Profile Path>").exists()


def test_hybrid_same_turn_blackboard_chaining_zero_react_for_workflows(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """One turn chaining profile->discovery->matching->application shares Blackboard."""
    from job_match_agent.services.cv_parser import PdfTextExtractor

    monkeypatch.setattr(
        PdfTextExtractor,
        "extract_text",
        lambda self, path: "Samira Benali - Senior Python Engineer - CDI Paris",
    )

    class _FullChainLLM:
        def complete_json(self, system_prompt: str, user_prompt: str) -> str:
            if "resume parser" in system_prompt:
                return json.dumps(
                    {
                        "name": "Samira Benali",
                        "title": "AI Engineer",
                        "target_roles": ["AI Engineer"],
                        "experience_level": "Senior",
                        "years_experience": 5,
                        "skills": ["Python", "LangGraph"],
                        "keywords": ["Python", "CDI"],
                        "domains": ["AI"],
                        "contract_types": ["CDI"],
                        "preferred_locations": ["Paris"],
                        "work_modes": ["Hybrid"],
                        "languages": ["English"],
                        "summary": "AI engineer.",
                    }
                )
            if "cover_letter" in system_prompt or "Draft a tailored" in user_prompt:
                return json.dumps(
                    {
                        "subject_line": "Application for AI Engineer role",
                        "cover_letter": (
                            "Dear Hiring Team, I am excited to apply for this AI "
                            "Engineer role. My experience in Python and LangGraph "
                            "allows me to deliver reliable multi-agent systems."
                        ),
                        "recruiter_email": (
                            "Hello, I am reaching out regarding the AI Engineer role "
                            "and would love to discuss my Python and LangGraph work."
                        ),
                        "linkedin_message": (
                            "Hi! I just applied for the AI Engineer role and would "
                            "be glad to connect."
                        ),
                        "key_talking_points": [
                            "5 years building Python & LangGraph systems",
                            "Strong focus on reliable orchestration",
                        ],
                    }
                )
            if "synthesizing results" in system_prompt:
                assert '"tool_outputs"' not in user_prompt
                return json.dumps(
                    {"reply": "Profile imported, 2 offers ranked, draft generated."}
                )
            return json.dumps(
                {
                    "score": 92,
                    "matching_skills": ["Python"],
                    "missing_skills": [],
                    "criteria_alignment": "Strong alignment.",
                    "tailored_pitch": (
                        "Strong Python & LangGraph delivery track record."
                    ),
                }
            )

    scoping_llm = _ScriptedScopingLLM(
        [
            json.dumps(
                {
                    "action": "delegate",
                    "reply": "",
                    "tasks": [
                        {
                            "agent": "agent_profile",
                            "instruction": "Import fake_cv.pdf.",
                        },
                        {
                            "agent": "agent_discovery",
                            "instruction": "Search local sample offers.",
                        },
                        {
                            "agent": "agent_matching",
                            "instruction": "Score those fetched offers.",
                            "params": {"live": False, "limit": 2},
                        },
                        {
                            "agent": "agent_application",
                            "instruction": "Draft application for #1.",
                            "params": {"offer_index": 0},
                        },
                    ],
                    "reasoning": "Full same-turn chain.",
                }
            ),
        ]
    )

    react_roles_invoked: list[str] = []
    discovery_context_seen: list[str] = []

    def _fake_bind_tools(tools: list[Any]) -> MagicMock:
        tool_names = [t.name for t in tools]
        runnable = MagicMock()

        def _invoke(messages: list[BaseMessage]) -> AIMessage:
            last = messages[-1]
            if isinstance(last, HumanMessage):
                if "search_job_offers" in tool_names:
                    discovery_context_seen.append(str(last.content))
            if getattr(last, "type", "") == "tool":
                return AIMessage(content="Step complete.")
            if "import_cv_profile" in tool_names:
                react_roles_invoked.append("agent_profile")
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "import_cv_profile",
                            "args": {"pdf_path": "fake_cv.pdf"},
                            "id": "c_imp",
                            "type": "tool_call",
                        }
                    ],
                )
            if "search_job_offers" in tool_names:
                react_roles_invoked.append("agent_discovery")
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
                            "id": "c_src",
                            "type": "tool_call",
                        }
                    ],
                )
            raise AssertionError(f"Unexpected ReAct call for tools: {tool_names}")

        runnable.invoke.side_effect = _invoke
        return runnable

    fake_chat_model = MagicMock()
    fake_chat_model.bind_tools.side_effect = _fake_bind_tools

    orchestrator = MainOrchestrator(
        settings=LLMSettings(),
        llm_client=_FullChainLLM(),
        chat_model=fake_chat_model,
        router_agent=RouterAgent(llm_client=scoping_llm),
        profile_cache_dir=tmp_path,
    )

    turn = orchestrator.chat(
        "Import fake_cv.pdf, find jobs, rank them, draft #1",
        thread_id="hybrid-full-1",
    )
    assert turn.agents_invoked == [
        "agent_profile",
        "agent_discovery",
        "agent_matching",
        "agent_application",
    ]
    assert react_roles_invoked == ["agent_profile", "agent_discovery"]
    assert len(discovery_context_seen) == 1
    assert "Samira Benali" not in discovery_context_seen[0]
    assert "Active CV PDF:" not in discovery_context_seen[0]
    assert "AI Engineer" in discovery_context_seen[0]
    assert (tmp_path / "draft_hybrid-full-1.md").is_file()
    assert "Saved draft to:" in turn.reply


def test_prerequisite_guards_enforce_profile_and_live_fallback() -> None:
    """Python guards should block missing profiles and auto-prepend PDF imports."""
    missing_profile_decision = ScopingDecision(
        action="delegate",
        tasks=[AgentTask(agent="agent_matching", instruction="Rank jobs")],
        reasoning="Match requested.",
    )
    clarified = enforce_task_prerequisites(
        missing_profile_decision,
        {"user_input": "Rank matching jobs for me"},
    )
    assert clarified.action == "clarify"
    assert "PDF CV" in clarified.reply

    with_pdf = enforce_task_prerequisites(
        missing_profile_decision,
        {"user_input": "Match offers for my_resume.pdf"},
    )
    assert with_pdf.action == "delegate"
    assert with_pdf.tasks[0].agent == "agent_profile"
    assert with_pdf.tasks[0].params["pdf_path"] == "my_resume.pdf"
    assert with_pdf.tasks[1].agent == "agent_matching"

    empty_offers_decision = ScopingDecision(
        action="delegate",
        tasks=[
            AgentTask(
                agent="agent_matching",
                instruction="Score jobs",
                params={"live": False},
            )
        ],
    )
    adjusted = enforce_task_prerequisites(
        empty_offers_decision,
        {"user_input": "score offers", "active_profile_path": "p.json"},
    )
    assert adjusted.tasks[0].params["live"] is True
    assert adjusted.tasks[0].params["sources"] == ["all"]


def test_rgpd_redaction_strips_pii_for_discovery() -> None:
    """Discovery context must strip PII while keeping search criteria."""
    profile = CandidateProfile(
        name="Jean Dupont",
        title="ML Engineer",
        target_roles=["ML Engineer", "AI Engineer"],
        experience_level="Senior",
        years_experience=6,
        skills=["Python", "PyTorch"],
        preferred_locations=["Paris", "Lyon"],
        mobility="France",
        contract_types=["CDI"],
        work_modes=["Hybrid"],
        domains=["AI"],
        languages=["French"],
        excluded_terms=["PHP"],
        summary="Jean Dupont has built ML pipelines at SecretCorp.",
    )
    projected = redact_profile_for_discovery(profile)
    assert "name" not in projected
    assert "summary" not in projected
    assert "languages" not in projected
    assert "experiences" not in projected
    assert projected["target_roles"] == ["ML Engineer", "AI Engineer"]
    assert projected["skills"] == ["Python", "PyTorch"]
    assert projected["preferred_locations"] == ["Paris", "Lyon"]
    assert projected["contract_types"] == ["CDI"]

    rendered = format_redacted_discovery_context(profile)
    assert "Jean Dupont" not in rendered
    assert "SecretCorp" not in rendered
    assert "ML Engineer" in rendered


def test_router_synthesize_excludes_raw_tool_outputs() -> None:
    """RouterAgent.synthesize must never serialize bulky raw tool_outputs JSON."""
    llm = _ScriptedScopingLLM([json.dumps({"reply": "Clean combined summary."})])
    router = RouterAgent(llm_client=llm)
    traces = [
        ExecutorTrace(
            agent="agent_discovery",
            instruction="Search jobs",
            reply="Found 1 offer.",
            tool_calls_made=["search_job_offers"],
            tool_outputs=[
                {
                    "tool": "search_job_offers",
                    "output": {"secret_bulky_blob": "X" * 500},
                }
            ],
        ),
        ExecutorTrace(
            agent="agent_matching",
            instruction="Rank jobs",
            reply="Top offer scored 90/100.",
            tool_calls_made=["match_and_rank_jobs"],
            tool_outputs=[{"tool": "match_and_rank_jobs", "output": {"raw": 123}}],
        ),
    ]
    reply = router.synthesize("Search and rank jobs", traces)
    assert reply == "Clean combined summary."
    assert "secret_bulky_blob" not in llm.prompts[-1]
    assert "tool_outputs" not in llm.prompts[-1]


def test_react_agent_compacts_tool_descriptions_for_model_but_keeps_full_blackboard(
    tmp_path: Path,
) -> None:
    """ReActAgent compacts long descriptions for LLM while preserving full data."""
    long_desc = ("Detailed Python and LangGraph engineering role. " * 20).strip()
    jobs_file = tmp_path / "long_jobs.json"
    jobs_file.write_text(
        json.dumps(
            [
                {
                    "id": "job-long-1",
                    "title": "AI Engineer",
                    "company": "Acme AI",
                    "location": "Paris",
                    "contract_type": "CDI",
                    "description": long_desc,
                }
            ]
        ),
        encoding="utf-8",
    )

    tools = build_agent_tools(llm_client=_FakeToolBackendLLM(), settings=LLMSettings())
    model_seen_tool_content: list[str] = []

    def _fake_bind_tools(bound_tools: list[Any]) -> MagicMock:
        del bound_tools
        runnable = MagicMock()

        def _invoke(messages: list[BaseMessage]) -> AIMessage:
            last = messages[-1]
            if getattr(last, "type", "") == "tool":
                model_seen_tool_content.append(str(last.content))
                return AIMessage(content="Found 1 AI Engineer offer.")
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_job_offers",
                        "args": {
                            "live": False,
                            "jobs_path": str(jobs_file),
                            "limit": 1,
                        },
                        "id": "call_long_1",
                        "type": "tool_call",
                    }
                ],
            )

        runnable.invoke.side_effect = _invoke
        return runnable

    fake_chat_model = MagicMock()
    fake_chat_model.bind_tools.side_effect = _fake_bind_tools

    discovery = build_discovery_agent(tools, fake_chat_model)
    trace = discovery.execute("Search long jobs")
    assert len(model_seen_tool_content) == 1
    model_payload = json.loads(model_seen_tool_content[0])
    assert len(model_payload["offers"][0]["description"]) < len(long_desc)
    assert model_payload["offers"][0]["description"].endswith("...")
    # Full description preserved in trace.tool_outputs for Blackboard persistence!
    full_offer = trace.tool_outputs[0]["output"]["offers"][0]
    assert full_offer["description"] == long_desc


def test_step_count_and_empty_discovery_recovery_guard(tmp_path: Path) -> None:
    """Empty discovery before match triggers recovery once; step cap stops loops."""
    empty_jobs = tmp_path / "empty_jobs.json"
    empty_jobs.write_text("[]", encoding="utf-8")
    scoping_llm = _ScriptedScopingLLM(
        [
            json.dumps(
                {
                    "action": "delegate",
                    "reply": "",
                    "tasks": [
                        {
                            "agent": "agent_discovery",
                            "instruction": "Search empty local offers.",
                        },
                        {
                            "agent": "agent_matching",
                            "instruction": "Match fetched offers.",
                            "params": {"live": False},
                        },
                    ],
                    "reasoning": "Discover then match.",
                }
            ),
            json.dumps(
                {
                    "action": "direct_reply",
                    "reply": "No matching offers were found; try broader filters.",
                    "tasks": [],
                    "reasoning": "Recovered cleanly after empty discovery.",
                }
            ),
        ]
    )

    def _fake_bind_tools(tools: list[Any]) -> MagicMock:
        del tools
        runnable = MagicMock()

        def _invoke(messages: list[BaseMessage]) -> AIMessage:
            last = messages[-1]
            if getattr(last, "type", "") == "tool":
                return AIMessage(content="Found 0 offers.")
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_job_offers",
                        "args": {
                            "live": False,
                            "jobs_path": str(empty_jobs),
                            "limit": 2,
                        },
                        "id": "call_empty_1",
                        "type": "tool_call",
                    }
                ],
            )

        runnable.invoke.side_effect = _invoke
        return runnable

    fake_chat_model = MagicMock()
    fake_chat_model.bind_tools.side_effect = _fake_bind_tools

    orchestrator = MainOrchestrator(
        settings=LLMSettings(),
        llm_client=_FakeToolBackendLLM(),
        chat_model=fake_chat_model,
        router_agent=RouterAgent(llm_client=scoping_llm),
        profile_cache_dir=tmp_path,
    )
    # Seed active_profile_path implicitly via task param? No, test direct route:
    turn = orchestrator.chat(
        "Find and match offers using examples/candidate_profile.json",
        thread_id="recover-1",
    )
    assert turn.action == "direct_reply"
    assert "No matching offers" in turn.reply
    assert len(scoping_llm.prompts) == 2


def test_is_confirmation_message_en_fr_and_rejects_edits() -> None:
    """_is_confirmation_message should match short EN/FR confirmations only."""
    from job_match_agent.graph.main_graph import _is_confirmation_message

    for phrase in (
        "confirm",
        "Looks good!",
        "oui",
        "c'est bon",
        "c’est bon",
        "valider",
        "parfait.",
        "OK",
    ):
        assert _is_confirmation_message(phrase) is True, phrase

    for phrase in (
        "",
        "yes, change my location to Lyon",
        "confirm and search jobs",
        "update my skills",
    ):
        assert _is_confirmation_message(phrase) is False, phrase


def test_router_synthesize_edge_cases_and_format_history_truncation() -> None:
    """RouterAgent.synthesize and _format_history should handle edge cases cleanly."""
    llm = _ScriptedScopingLLM([json.dumps({"reply": "   "})])
    router = RouterAgent(llm_client=llm)

    assert router.synthesize("q", []) == "No executor agents ran for this request."
    assert len(llm.prompts) == 0

    single_trace = ExecutorTrace(
        agent="agent_discovery", instruction="Find jobs", reply="Found 2 roles."
    )
    assert router.synthesize("q", [single_trace]) == "Found 2 roles."
    empty_single = ExecutorTrace(
        agent="agent_discovery", instruction="Find jobs", reply=""
    )
    assert router.synthesize("q", [empty_single]) == "(no response)"
    assert len(llm.prompts) == 0

    multi_traces = [
        ExecutorTrace(agent="agent_discovery", instruction="Search", reply="2 offers."),
        ExecutorTrace(
            agent="agent_matching", instruction="Match", reply="Top: 90/100."
        ),
    ]
    blank_fallback = router.synthesize("q", multi_traces)
    assert "### Discovery Agent" in blank_fallback
    assert "### Matching Agent" in blank_fallback

    class _BoomLLM:
        def complete_json(self, system_prompt: str, user_prompt: str) -> str:
            del system_prompt, user_prompt
            raise RuntimeError("boom")

    err_fallback = RouterAgent(llm_client=_BoomLLM()).synthesize("q", multi_traces)
    assert "### Discovery Agent" in err_fallback
    assert "Top: 90/100." in err_fallback

    assert RouterAgent._format_history([]) == "(none)"
    history = [HumanMessage(content=f"msg-{i}-" + ("x" * 300)) for i in range(8)]
    formatted = RouterAgent._format_history(history)
    lines = formatted.splitlines()
    assert len(lines) == 6
    assert "msg-0-" not in formatted
    assert "msg-2-" in formatted
    assert "msg-7-" in formatted
    for line in lines:
        _, _, content_part = line.partition(": ")
        assert len(content_part) == 240


def test_enforce_task_prerequisites_remaining_branches() -> None:
    """Prerequisite guards cover non-delegate, application PDF, compare, and hints."""
    direct = ScopingDecision(action="direct_reply", reply="Hello!")
    assert enforce_task_prerequisites(direct, {"user_input": "hi"}) == direct

    app_decision = ScopingDecision(
        action="delegate",
        tasks=[AgentTask(agent="agent_application", instruction="Draft letter")],
    )
    app_clarify = enforce_task_prerequisites(
        app_decision,
        {"user_input": "Draft my cover letter"},
    )
    assert app_clarify.action == "clarify"
    assert "PDF CV" in app_clarify.reply

    app_with_pdf = enforce_task_prerequisites(
        app_decision,
        {"user_input": "Draft my cover letter using my_cv.pdf"},
    )
    assert app_with_pdf.action == "delegate"
    assert app_with_pdf.tasks[0].agent == "agent_profile"
    assert app_with_pdf.tasks[0].params["pdf_path"] == "my_cv.pdf"
    assert app_with_pdf.tasks[1].agent == "agent_application"

    compare_decision = ScopingDecision(
        action="delegate",
        tasks=[
            AgentTask(
                agent="agent_matching",
                instruction="Compare offer",
                params={"mode": "compare", "live": False},
            )
        ],
    )
    compare_out = enforce_task_prerequisites(
        compare_decision,
        {"user_input": "Compare offer", "active_profile_path": "p.json"},
    )
    assert compare_out.tasks[0].params["live"] is False

    disc_then_match = ScopingDecision(
        action="delegate",
        tasks=[
            AgentTask(agent="agent_discovery", instruction="Browse offers"),
            AgentTask(
                agent="agent_matching",
                instruction="Score offers",
                params={"live": False},
            ),
        ],
    )
    disc_out = enforce_task_prerequisites(
        disc_then_match,
        {"user_input": "Find and score", "active_profile_path": "p.json"},
    )
    assert disc_out.tasks[1].params["live"] is False

    sample_out = enforce_task_prerequisites(
        ScopingDecision(
            action="delegate",
            tasks=[AgentTask(agent="agent_matching", instruction="Match sample jobs")],
        ),
        {"user_input": "Match against the sample profile"},
    )
    assert sample_out.action == "delegate"
    assert sample_out.tasks[0].agent == "agent_matching"

    param_profile_out = enforce_task_prerequisites(
        ScopingDecision(
            action="delegate",
            tasks=[
                AgentTask(
                    agent="agent_matching",
                    instruction="Match jobs",
                    params={"profile_path": "p.json"},
                )
            ],
        ),
        {"user_input": "Rank jobs"},
    )
    assert param_profile_out.action == "delegate"
    assert param_profile_out.tasks[0].agent == "agent_matching"


def test_main_orchestrator_step_count_cap_and_blackboard_sync_edges(
    tmp_path: Path,
) -> None:
    """Orchestrator enforces _MAX_STEPS=8 and syncs empty offers and ATS reports."""
    from job_match_agent.models import ATSCompatibilityReport

    ten_tasks = [
        {"agent": "agent_discovery", "instruction": f"Search batch {i}"}
        for i in range(10)
    ]
    scoping_llm = _ScriptedScopingLLM(
        [
            json.dumps(
                {
                    "action": "delegate",
                    "reply": "",
                    "tasks": ten_tasks,
                    "reasoning": "Over-limit plan.",
                }
            ),
            json.dumps({"reply": "Stopped safely after 8 steps."}),
        ]
    )

    def _fake_bind_tools(tools: list[Any]) -> MagicMock:
        del tools
        runnable = MagicMock()

        def _invoke(messages: list[BaseMessage]) -> AIMessage:
            last = messages[-1]
            if getattr(last, "type", "") == "tool":
                return AIMessage(content="Batch done.")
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
                        "id": "call_step",
                        "type": "tool_call",
                    }
                ],
            )

        runnable.invoke.side_effect = _invoke
        return runnable

    fake_chat_model = MagicMock()
    fake_chat_model.bind_tools.side_effect = _fake_bind_tools

    orchestrator = MainOrchestrator(
        settings=LLMSettings(),
        llm_client=_FakeToolBackendLLM(),
        chat_model=fake_chat_model,
        router_agent=RouterAgent(llm_client=scoping_llm),
        profile_cache_dir=tmp_path,
    )
    turn = orchestrator.chat("Run 10 batches", thread_id="step-cap-1")
    assert turn.action == "delegate"
    assert len(turn.agents_invoked) == 8
    assert "Stopped safely after 8 steps." in turn.reply

    # Empty search_job_offers clears Blackboard offer fields
    empty_trace = ExecutorTrace(
        agent="agent_discovery",
        instruction="Search",
        reply="0 offers",
        tool_calls_made=["search_job_offers"],
        tool_outputs=[{"tool": "search_job_offers", "output": {"offers": []}}],
    )
    cleared = orchestrator._sync_blackboard_after_trace(
        {"step_count": 0, "active_offers_path": "old.json", "active_offers_count": 5},
        empty_trace,
        thread_id="sync-1",
    )
    assert cleared["step_count"] == 1
    assert cleared["job_offers"] == []
    assert cleared["active_offers_path"] == ""
    assert cleared["active_offers_count"] == 0

    # check_cv_ats populates ats_report as ATSCompatibilityReport
    sample_report = ATSCompatibilityReport(
        source_file="cv.pdf",
        ats_score_percent=88,
        executive_summary="Solid ATS compatibility.",
    )
    ats_trace = ExecutorTrace(
        agent="agent_cv",
        instruction="Check ATS",
        reply="88%",
        tool_calls_made=["check_cv_ats"],
        tool_outputs=[
            {"tool": "check_cv_ats", "output": {"report": sample_report.model_dump()}}
        ],
    )
    ats_updates = orchestrator._sync_blackboard_after_trace(
        {"step_count": 1},
        ats_trace,
        thread_id="sync-1",
    )
    assert isinstance(ats_updates["ats_report"], ATSCompatibilityReport)
    assert ats_updates["ats_report"].ats_score_percent == 88
