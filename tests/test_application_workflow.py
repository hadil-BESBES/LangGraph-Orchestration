"""Offline unit tests for ApplicationWorkflow deterministic routing helpers."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from job_match_agent.agents.application_workflow import (
    ApplicationWorkflow,
    _resolve_offer_index,
)
from job_match_agent.models import (
    AgentTask,
    CandidateProfile,
    JobMatchResult,
    JobOffer,
)
from job_match_agent.services.offer_loader import SingleOfferLoader


class _StaticDraftLLM:
    """Deterministic fake LLM returning a valid ApplicationDraftPayload."""

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        del system_prompt, user_prompt
        return json.dumps(
            {
                "subject_line": "Application for AI Engineer at Acme AI",
                "cover_letter": (
                    "Dear Acme AI Hiring Team, I am excited to apply for the AI "
                    "Engineer position. Over the past two years I have built "
                    "production Python and LangGraph systems with Pydantic validation."
                ),
                "recruiter_email": (
                    "Hello Acme AI team, my Python and LangGraph background aligns "
                    "closely with your AI Engineer opening."
                ),
                "linkedin_message": (
                    "Hi! Excited about the AI Engineer role at Acme AI—I build "
                    "Python and LangGraph systems and would love to connect."
                ),
                "key_talking_points": [
                    "Hands-on Python and LangGraph orchestration",
                    "Strong Pydantic v2 data modeling",
                ],
            }
        )


def _sample_profile() -> CandidateProfile:
    return CandidateProfile(
        name="John Doe",
        title="AI Engineer",
        experience_level="Junior",
        years_experience=2,
        skills=["Python", "LangGraph", "Pydantic"],
        contract_types=["CDI"],
    )


def _make_offer(offer_id: str, company: str) -> JobOffer:
    return JobOffer(
        id=offer_id,
        title="AI Engineer",
        company=company,
        description="Build Python and LangGraph workflows.",
    )


def test_resolve_offer_index_clamping_regex_and_state_fallback() -> None:
    """_resolve_offer_index should clamp bounds and resolve regex/state fallbacks."""
    base_task = AgentTask(agent="agent_application", instruction="Draft outreach")
    assert (
        _resolve_offer_index(
            {},
            base_task.model_copy(update={"params": {"offer_index": 3}}),
            available_count=1,
        )
        == 0
    )

    assert (
        _resolve_offer_index(
            {},
            base_task.model_copy(update={"params": {"offer_index": -2}}),
            available_count=3,
        )
        == 0
    )
    assert (
        _resolve_offer_index(
            {},
            base_task.model_copy(update={"params": {"offer_index": 99}}),
            available_count=3,
        )
        == 2
    )
    assert (
        _resolve_offer_index(
            {},
            base_task.model_copy(update={"params": {"offer_index": 1}}),
            available_count=3,
        )
        == 1
    )

    assert (
        _resolve_offer_index(
            {},
            AgentTask(agent="agent_application", instruction="Draft for offer #2"),
            available_count=3,
        )
        == 1
    )
    assert (
        _resolve_offer_index(
            {"user_input": "Use job 3"},
            base_task,
            available_count=3,
        )
        == 2
    )
    assert (
        _resolve_offer_index(
            {"user_input": "Apply to #99"},
            base_task,
            available_count=3,
        )
        == 2
    )

    assert (
        _resolve_offer_index(
            {"selected_offer_index": 1},
            base_task,
            available_count=3,
        )
        == 1
    )
    assert (
        _resolve_offer_index(
            {"selected_offer_index": 10},
            base_task,
            available_count=3,
        )
        == 2
    )
    assert _resolve_offer_index({}, base_task, available_count=3) == 0


def test_application_workflow_resolve_offer_priority_and_empty_error() -> None:
    """_resolve_offer enforces param > ranked > offers > URL > text > ValueError."""
    loader = MagicMock(spec=SingleOfferLoader)
    url_offer = _make_offer("url-1", "URLCorp")
    param_offer = _make_offer("param-1", "ParamCorp")
    text_offer = _make_offer("text-1", "Provided Company")
    loader.load.return_value = param_offer
    loader.load_from_url.return_value = url_offer
    loader.from_text.return_value = text_offer

    workflow = ApplicationWorkflow(llm_client=_StaticDraftLLM(), offer_loader=loader)
    ranked_offer = _make_offer("rank-1", "RankedCorp")
    board_offer = _make_offer("board-1", "BoardCorp")
    base_task = AgentTask(agent="agent_application", instruction="Draft application")

    # 1. Explicit offer_text overrides ranked_matches and job_offers.
    chosen = workflow._resolve_offer(
        {
            "ranked_matches": [
                JobMatchResult(job=ranked_offer, score=90, tailored_pitch="Fit.")
            ],
            "job_offers": [board_offer],
        },
        base_task.model_copy(
            update={"params": {"offer_text": "Explicit offer description"}}
        ),
    )
    assert chosen == param_offer

    # 2. ranked_matches overrides job_offers.
    chosen_ranked = workflow._resolve_offer(
        {
            "ranked_matches": [
                JobMatchResult(job=ranked_offer, score=90, tailored_pitch="Fit.")
            ],
            "job_offers": [board_offer],
        },
        base_task,
    )
    assert chosen_ranked == ranked_offer

    # 3. job_offers used when ranked_matches absent.
    chosen_board = workflow._resolve_offer({"job_offers": [board_offer]}, base_task)
    assert chosen_board == board_offer

    # 4. URL in user_input delegates to load_from_url.
    chosen_url = workflow._resolve_offer(
        {"user_input": "Draft for https://example.com/jobs/42"},
        base_task,
    )
    assert chosen_url == url_offer
    loader.load_from_url.assert_called_once_with(
        "https://example.com/jobs/42",
        title=None,
        company=None,
    )

    # 5. Plain text in user_input delegates to from_text with defaults.
    chosen_text = workflow._resolve_offer(
        {"user_input": "Hiring Python AI Engineer."},
        base_task,
    )
    assert chosen_text == text_offer
    loader.from_text.assert_called_once_with(
        "Hiring Python AI Engineer.",
        title="Provided Job Offer",
        company="Provided Company",
    )

    # 6. Empty state and params raises ValueError.
    with pytest.raises(ValueError, match="Provide a target job offer"):
        workflow._resolve_offer({}, base_task)


def test_application_workflow_language_detection_custom_output_and_mermaid(
    tmp_path: Path,
) -> None:
    """run_from_blackboard handles explicit/inferred language, output_path, mermaid."""
    workflow = ApplicationWorkflow(llm_client=_StaticDraftLLM())
    profile = _sample_profile()
    offer = _make_offer("acme-1", "Acme AI")
    default_draft = tmp_path / "default_draft.md"
    custom_draft = tmp_path / "custom.md"

    # Explicit language + custom output_path
    trace_es, updates_es = workflow.run_from_blackboard(
        state={
            "candidate_profile": profile,
            "job_offers": [offer],
            "user_input": "Write my application",
        },
        task=AgentTask(
            agent="agent_application",
            instruction="Draft in Spanish",
            params={"language": "Spanish", "output_path": str(custom_draft)},
        ),
        draft_path=default_draft,
    )
    assert updates_es["application_draft"].language == "Spanish"
    assert custom_draft.is_file()
    assert not default_draft.exists()
    assert str(custom_draft) in trace_es.reply

    # Inferred French from user_input
    _, updates_fr = workflow.run_from_blackboard(
        state={
            "candidate_profile": profile,
            "job_offers": [offer],
            "user_input": "Rédige en français",
        },
        task=AgentTask(agent="agent_application", instruction="Draft application"),
        draft_path=default_draft,
    )
    assert updates_fr["application_draft"].language == "French"

    # Default English
    _, updates_en = workflow.run_from_blackboard(
        state={
            "candidate_profile": profile,
            "job_offers": [offer],
            "user_input": "Draft an application for Acme AI",
        },
        task=AgentTask(agent="agent_application", instruction="Draft application"),
        draft_path=default_draft,
    )
    assert updates_en["application_draft"].language == "English"

    mermaid = workflow.render_mermaid()
    assert "generate_draft" in mermaid
    assert "critique_draft" in mermaid
