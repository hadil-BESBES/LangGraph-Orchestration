"""Unit tests for SkillGapAdvisor, SkillGapCritic, analyze_skill_gaps @tool, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from rich.console import Console

from job_match_agent.cli import JobAgentCLI
from job_match_agent.config import LLMSettings
from job_match_agent.graph import build_agent_tools
from job_match_agent.models import (
    CandidateProfile,
    CVBulletSuggestion,
    JobOffer,
    RoadmapMilestone,
    SkillGapReport,
)
from job_match_agent.services.skill_gap_advisor import SkillGapAdvisor, SkillGapCritic

REPO_ROOT = Path(__file__).resolve().parent.parent


class _SequencedGapLLM:
    """Deterministic fake LLM returning scripted skill-gap JSON payloads."""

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


def _sample_jobs() -> list[JobOffer]:
    return [
        JobOffer(
            id="nova-1",
            title="AI Agent Engineer",
            company="NovaFlow AI",
            description="Build LangGraph agents with FastAPI, Docker, and Redis.",
        )
    ]


def _valid_gap_json() -> str:
    return json.dumps(
        {
            "priority_missing_skills": ["Docker", "Redis"],
            "transferable_strengths": ["Python", "LangGraph"],
            "cv_bullet_suggestions": [
                {
                    "target_skill": "LangGraph",
                    "suggested_bullet": (
                        "Engineered stateful LangGraph orchestration pipelines with "
                        "self-critique loops and Pydantic v2 validation."
                    ),
                    "rationale": "Highlights production multi-step agent design.",
                }
            ],
            "upskilling_roadmap": [
                {
                    "week": "Week 1-2",
                    "focus_skill": "Docker",
                    "action_items": [
                        "Containerize the job-match-agent CLI with Docker",
                        "Add docker-compose with local Ollama service",
                    ],
                    "deliverable": "Reproducible Dockerized deployment repository",
                }
            ],
            "executive_summary": (
                "Strong Python and LangGraph core; containerizing workflows and "
                "adding Redis checkpointing closes the main infrastructure gaps."
            ),
        }
    )


def test_skill_gap_critic_detects_placeholders_overlap_and_missing_sections() -> None:
    """SkillGapCritic should catch placeholders, overlap, and empty sections."""
    critic = SkillGapCritic()
    bad_report = SkillGapReport(
        candidate_name="John Doe",
        priority_missing_skills=["Python", "Docker"],
        transferable_strengths=["python"],
        cv_bullet_suggestions=[],
        upskilling_roadmap=[],
        executive_summary="Too short [Skill].",
    )
    verdict = critic.evaluate(_sample_profile(), _sample_jobs(), bad_report)
    assert not verdict.passed
    assert any("placeholder" in issue.lower() for issue in verdict.issues)
    assert any("executive_summary" in issue for issue in verdict.issues)
    assert any("cv_bullet_suggestions" in issue for issue in verdict.issues)
    assert any("upskilling_roadmap" in issue for issue in verdict.issues)
    assert any("python" in issue.lower() for issue in verdict.issues)


def test_skill_gap_advisor_happy_path_empty_guard_and_mermaid() -> None:
    """SkillGapAdvisor should generate a valid report, guard empty jobs, and draw."""
    llm = _SequencedGapLLM([_valid_gap_json()])
    advisor = SkillGapAdvisor(llm_client=llm)

    report = advisor.analyze(_sample_profile(), _sample_jobs(), timeframe_weeks=4)
    assert report.analysis_attempts == 1
    assert report.priority_missing_skills == ["Docker", "Redis"]
    assert isinstance(report.cv_bullet_suggestions[0], CVBulletSuggestion)
    assert isinstance(report.upskilling_roadmap[0], RoadmapMilestone)
    assert "analyze_gaps" in advisor.render_mermaid()
    assert "critique_report" in advisor.render_mermaid()

    with pytest.raises(ValueError, match="at least one target job"):
        advisor.analyze(_sample_profile(), [])


def test_skill_gap_advisor_retries_on_bad_json_and_critique_failure() -> None:
    """SkillGapAdvisor should retry with revision feedback on bad JSON or critique."""
    incomplete_json = json.dumps(
        {
            "priority_missing_skills": ["Python"],
            "transferable_strengths": ["Python"],
            "cv_bullet_suggestions": [],
            "upskilling_roadmap": [],
            "executive_summary": "Short",
        }
    )
    llm = _SequencedGapLLM(
        [
            "not valid json",
            incomplete_json,
            _valid_gap_json(),
        ]
    )
    advisor = SkillGapAdvisor(llm_client=llm)

    report = advisor.analyze(_sample_profile(), _sample_jobs(), max_retries=3)
    assert report.analysis_attempts == 3
    assert "Revision feedback" in llm.prompts[1]
    assert "Revision feedback" in llm.prompts[2]
    assert "Passed" in report.critique_notes


def test_analyze_skill_gaps_tool_multi_and_single_offer_outputs(
    tmp_path: Path,
) -> None:
    """analyze_skill_gaps @tool should support multi-offer JSON, text, and files."""
    llm = _SequencedGapLLM([_valid_gap_json()])
    tools = {
        t.name: t for t in build_agent_tools(llm_client=llm, settings=LLMSettings())
    }

    md_out = tmp_path / "roadmap.md"
    multi_payload = tools["analyze_skill_gaps"].invoke(
        {
            "profile_path": str(REPO_ROOT / "examples" / "candidate_profile.json"),
            "jobs_path": str(REPO_ROOT / "examples" / "sample_jobs.json"),
            "limit": 2,
            "timeframe_weeks": 6,
            "output_path": str(md_out),
        }
    )
    assert multi_payload["saved_to"] == str(md_out)
    assert md_out.is_file()
    assert "## Upskilling Roadmap" in md_out.read_text(encoding="utf-8")
    assert multi_payload["report"]["timeframe_weeks"] == 6

    json_out = tmp_path / "roadmap.json"
    single_payload = tools["analyze_skill_gaps"].invoke(
        {
            "profile_path": str(REPO_ROOT / "examples" / "candidate_profile.json"),
            "offer_text": "Seeking Python engineer with Docker & Redis experience.",
            "output_path": str(json_out),
        }
    )
    assert single_payload["saved_to"] == str(json_out)
    assert json_out.is_file()
    saved = json.loads(json_out.read_text(encoding="utf-8"))
    assert saved["priority_missing_skills"] == ["Docker", "Redis"]


def test_cli_improve_cv_command_renders_and_writes_json(tmp_path: Path) -> None:
    """job-agent improve-cv should render CV bullet & roadmap tables and save JSON."""
    llm = _SequencedGapLLM([_valid_gap_json()])
    out_file = tmp_path / "improve_cv.json"
    console = Console(record=True)
    cli = JobAgentCLI(llm_client=llm, console=console)

    exit_code = cli.run(
        [
            "improve-cv",
            "--profile",
            str(REPO_ROOT / "examples" / "candidate_profile.json"),
            "--jobs",
            str(REPO_ROOT / "examples" / "sample_jobs.json"),
            "--weeks",
            "4",
            "--output-json",
            str(out_file),
        ]
    )
    assert exit_code == 0
    assert out_file.is_file()
    rendered = console.export_text()
    assert "Suggested CV Bullet Rewrites" in rendered
    assert "Upskilling Roadmap" in rendered
