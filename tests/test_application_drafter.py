"""Unit tests for ApplicationDrafter, DraftCritic, draft_application @tool, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from rich.console import Console

from job_match_agent.cli import JobAgentCLI
from job_match_agent.config import LLMSettings
from job_match_agent.graph import build_agent_tools
from job_match_agent.models import (
    ApplicationDraftResult,
    CandidateProfile,
    JobOffer,
)
from job_match_agent.services.application_drafter import ApplicationDrafter, DraftCritic

REPO_ROOT = Path(__file__).resolve().parent.parent


class _SequencedDraftLLM:
    """Deterministic fake LLM returning scripted draft JSON responses."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        del system_prompt
        self.prompts.append(user_prompt)
        if len(self._responses) > 1:
            return self._responses.pop(0)
        return self._responses[0]


def _sample_profile() -> CandidateProfile:
    return CandidateProfile(
        name="John Doe",
        title="AI Engineer",
        experience_level="Junior",
        years_experience=2,
        skills=["Python", "LangGraph", "Pydantic"],
        contract_types=["CDI"],
    )


def _sample_offer() -> JobOffer:
    return JobOffer(
        id="nova-1",
        title="AI Agent Engineer",
        company="NovaFlow AI",
        location="Paris / Remote",
        contract_type="CDI",
        description="Build stateful LangGraph orchestration pipelines in Python.",
    )


def _valid_draft_json(company: str = "NovaFlow AI") -> str:
    return json.dumps(
        {
            "subject_line": f"Application for AI Agent Engineer at {company}",
            "cover_letter": (
                f"Dear {company} Hiring Team,\n\n"
                "I am excited to apply for the AI Agent Engineer role. Over the past "
                "two years, I have built production Python, Pydantic, and LangGraph "
                "multi-step orchestration systems with automated self-critique loops."
            ),
            "recruiter_email": (
                f"Hello, I noticed {company} is hiring an AI Agent Engineer. My "
                "background in Python and LangGraph aligns closely with your stack."
            ),
            "linkedin_message": (
                f"Hi! Excited about the AI Agent Engineer role at {company}—I build "
                "Python and LangGraph systems and would love to connect."
            ),
            "key_talking_points": [
                "Built LangGraph orchestration graphs with self-critique retries",
                "Strong Python and Pydantic v2 validation experience",
            ],
        }
    )


def test_draft_critic_flags_placeholders_length_and_missing_company() -> None:
    """DraftCritic should catch placeholders, short text, and missing company."""
    critic = DraftCritic()
    bad_draft = ApplicationDraftResult(
        job=_sample_offer(),
        candidate_name="John Doe",
        subject_line="Application for [Company Name]",
        cover_letter="Too short for [Your Name].",
        recruiter_email="Hello there.",
        linkedin_message="Hi!",
    )
    verdict = critic.evaluate(_sample_profile(), _sample_offer(), bad_draft)
    assert not verdict.passed
    assert any("placeholder" in issue.lower() for issue in verdict.issues)
    assert any("120" in issue for issue in verdict.issues)
    assert any("linkedin_message" in issue for issue in verdict.issues)
    assert any("NovaFlow AI" in issue for issue in verdict.issues)


def test_application_drafter_happy_path_and_mermaid() -> None:
    """ApplicationDrafter should generate a validated draft on attempt 1."""
    llm = _SequencedDraftLLM([_valid_draft_json("NovaFlow AI")])
    drafter = ApplicationDrafter(llm_client=llm)

    result = drafter.draft(_sample_profile(), _sample_offer(), tone="concise")
    assert result.draft_attempts == 1
    assert result.candidate_name == "John Doe"
    assert result.tone == "concise"
    assert "NovaFlow AI" in result.cover_letter
    assert "generate_draft" in drafter.render_mermaid()
    assert "critique_draft" in drafter.render_mermaid()


def test_application_drafter_retries_on_critique_and_malformed_json() -> None:
    """ApplicationDrafter should retry with feedback on bad JSON or critique fail."""
    placeholder_json = json.dumps(
        {
            "subject_line": "Applying to [Company Name]",
            "cover_letter": "Short placeholder letter for [Company Name].",
            "recruiter_email": "Hello [Hiring Manager].",
            "linkedin_message": "Hi!",
            "key_talking_points": ["Python"],
        }
    )
    llm = _SequencedDraftLLM(
        [
            "not json at all",
            placeholder_json,
            _valid_draft_json("NovaFlow AI"),
        ]
    )
    drafter = ApplicationDrafter(llm_client=llm)

    result = drafter.draft(_sample_profile(), _sample_offer(), max_retries=3)
    assert result.draft_attempts == 3
    assert "Revision feedback" in llm.prompts[1]
    assert "Revision feedback" in llm.prompts[2]
    assert "Passed" in result.critique_notes


def test_draft_application_tool_saves_markdown_and_json(tmp_path: Path) -> None:
    """draft_application @tool should run end-to-end and write Markdown or JSON."""
    llm = _SequencedDraftLLM([_valid_draft_json("NovaFlow AI")])
    tools = {
        t.name: t for t in build_agent_tools(llm_client=llm, settings=LLMSettings())
    }

    md_out = tmp_path / "draft.md"
    md_payload = tools["draft_application"].invoke(
        {
            "profile_path": str(REPO_ROOT / "examples" / "candidate_profile.json"),
            "offer_text": "Build Python & LangGraph agents at NovaFlow AI.",
            "offer_title": "AI Agent Engineer",
            "offer_company": "NovaFlow AI",
            "output_path": str(md_out),
        }
    )
    assert md_payload["saved_to"] == str(md_out)
    assert md_out.is_file()
    assert "## Cover Letter" in md_out.read_text(encoding="utf-8")

    json_out = tmp_path / "draft.json"
    json_payload = tools["draft_application"].invoke(
        {
            "profile_path": str(REPO_ROOT / "examples" / "candidate_profile.json"),
            "offer_file": str(REPO_ROOT / "examples" / "sample_offer.txt"),
            "offer_company": "NovaFlow AI",
            "output_path": str(json_out),
        }
    )
    assert json_payload["saved_to"] == str(json_out)
    saved_json = json.loads(json_out.read_text(encoding="utf-8"))
    assert "cover_letter" in saved_json

    with pytest.raises(ValueError, match="offer_url, offer_file, or offer_text"):
        tools["draft_application"].invoke(
            {"profile_path": str(REPO_ROOT / "examples" / "candidate_profile.json")}
        )


def test_cli_draft_command_renders_and_writes_json(tmp_path: Path) -> None:
    """job-agent draft should render draft panels and optionally save JSON."""
    llm = _SequencedDraftLLM([_valid_draft_json("NovaFlow AI")])
    out_file = tmp_path / "cli_draft.json"
    console = Console(record=True)
    cli = JobAgentCLI(llm_client=llm, console=console)

    exit_code = cli.run(
        [
            "draft",
            "--profile",
            str(REPO_ROOT / "examples" / "candidate_profile.json"),
            "--offer-text",
            "Build Python & LangGraph agents at NovaFlow AI.",
            "--offer-title",
            "AI Agent Engineer",
            "--offer-company",
            "NovaFlow AI",
            "--tone",
            "enthusiastic",
            "--output-json",
            str(out_file),
        ]
    )
    assert exit_code == 0
    assert out_file.is_file()
    rendered = console.export_text()
    assert "Cover Letter" in rendered
    assert "Recruiter Email" in rendered
    assert "LinkedIn Message" in rendered


def test_draft_critic_enforces_skill_grounding_and_experience_truth() -> None:
    """DraftCritic should reject generic ungrounded drafts and inflated years."""
    critic = DraftCritic()
    profile = _sample_profile()
    offer = _sample_offer()

    generic_draft = ApplicationDraftResult(
        job=offer,
        candidate_name="John Doe",
        subject_line="Application for NovaFlow AI",
        cover_letter=(
            "Dear NovaFlow AI Hiring Team, I am a motivated professional eager to "
            "contribute to your organization and grow my career alongside your "
            "talented colleagues over the coming years."
        ),
        recruiter_email="Hello NovaFlow AI team, I would love to discuss this role.",
        linkedin_message=(
            "Hi! Interested in the role at NovaFlow AI and would love to connect."
        ),
    )
    generic_verdict = critic.evaluate(profile, offer, generic_draft)
    assert not generic_verdict.passed
    assert any("verified skill or role" in issue for issue in generic_verdict.issues)

    inflated_draft = ApplicationDraftResult(
        job=offer,
        candidate_name="John Doe",
        subject_line="Application for AI Agent Engineer at NovaFlow AI",
        cover_letter=(
            "Dear NovaFlow AI Hiring Team, I bring 10 years of experience building "
            "production Python and LangGraph systems for demanding enterprise teams "
            "and look forward to contributing immediately."
        ),
        recruiter_email=("Hello NovaFlow AI, I have 10+ years of Python experience."),
        linkedin_message=(
            "Hi! Excited about the AI Agent Engineer role at NovaFlow AI."
        ),
    )
    inflated_verdict = critic.evaluate(profile, offer, inflated_draft)
    assert not inflated_verdict.passed
    assert any("10 years of experience" in issue for issue in inflated_verdict.issues)

    truthful_draft = ApplicationDraftResult(
        job=offer,
        candidate_name="John Doe",
        subject_line="Application for AI Agent Engineer at NovaFlow AI",
        cover_letter=(
            "Dear NovaFlow AI Hiring Team, I bring 2 years of experience building "
            "production Python, Pydantic, and LangGraph orchestration systems and "
            "would love to contribute to your team."
        ),
        recruiter_email=(
            "Hello NovaFlow AI, my Python and LangGraph background aligns closely."
        ),
        linkedin_message=(
            "Hi! Excited about the AI Agent Engineer role at NovaFlow AI."
        ),
    )
    assert critic.evaluate(profile, offer, truthful_draft).passed
