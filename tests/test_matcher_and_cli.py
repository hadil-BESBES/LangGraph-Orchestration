"""Unit tests for JobMatchAgent ranking and JobAgentCLI commands."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from rich.console import Console

from job_match_agent.cli import JobAgentCLI
from job_match_agent.job_source import MultiSourceJobAggregator
from job_match_agent.matcher import JobMatchAgent
from job_match_agent.models import CandidateProfile, JobOffer

REPO_ROOT = Path(__file__).resolve().parent.parent


class FakeLLMClient:
    """Deterministic in-memory fake implementing SupportsJsonCompletion."""

    def __init__(self, responses_by_keyword: dict[str, dict[str, object]]) -> None:
        self._responses = responses_by_keyword

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        for keyword, payload in self._responses.items():
            if keyword in user_prompt:
                return json.dumps(payload)
        return json.dumps(
            {
                "score": 50,
                "matching_skills": [],
                "missing_skills": [],
                "tailored_pitch": "Default evaluation.",
            }
        )


def test_job_match_agent_ranks_descending_and_filters_min_score() -> None:
    """JobMatchAgent.rank_jobs should sort descending and respect min_score."""
    profile = CandidateProfile(
        name="Alex",
        title="Python Engineer",
        years_experience=3,
        skills=["Python", "Pydantic", "Pytest"],
    )
    jobs = [
        JobOffer(
            id="low",
            title="Firmware C++",
            company="HardwareCo",
            description="Write C++ firmware.",
        ),
        JobOffer(
            id="high",
            title="AI Python Backend",
            company="SoftAI",
            description="Build Python & Pydantic services.",
        ),
    ]
    fake_client = FakeLLMClient(
        {
            "Firmware C++": {
                "score": 20,
                "matching_skills": [],
                "missing_skills": ["C++"],
                "tailored_pitch": "Low alignment.",
            },
            "AI Python Backend": {
                "score": 92,
                "matching_skills": ["Python", "Pydantic"],
                "missing_skills": [],
                "tailored_pitch": "Strong Python backend fit.",
            },
        }
    )

    agent = JobMatchAgent(llm_client=fake_client)
    ranked = agent.rank_jobs(profile=profile, jobs=jobs, min_score=50)

    assert len(ranked) == 1
    assert ranked[0].job.id == "high"
    assert ranked[0].score == 92
    assert ranked[0].fit_label == "Strong Match"


def test_cli_config_command_runs_cleanly() -> None:
    """job-agent config should exit with status 0."""
    console = Console(record=True)
    cli = JobAgentCLI(console=console)
    exit_code = cli.run(["config", "--model", "gemma4:e4b"])
    assert exit_code == 0
    output = console.export_text()
    assert "gemma4:e4b" in output


def test_cli_match_command_writes_ranked_output_json(tmp_path: Path) -> None:
    """job-agent match should evaluate jobs and write sorted JSON output."""
    fake_client = FakeLLMClient(
        {
            "NovaFlow AI": {
                "score": 95,
                "matching_skills": ["Python", "Pydantic", "Pytest"],
                "missing_skills": [],
                "tailored_pitch": "Ideal Python & AI match.",
            },
            "CloudBridge": {
                "score": 68,
                "matching_skills": ["Python", "Git"],
                "missing_skills": ["React"],
                "tailored_pitch": "Good Python foundation.",
            },
            "AeroSensors": {
                "score": 15,
                "matching_skills": [],
                "missing_skills": ["C", "C++"],
                "tailored_pitch": "Different domain.",
            },
        }
    )
    out_file = tmp_path / "ranked.json"
    console = Console(record=True)
    cli = JobAgentCLI(llm_client=fake_client, console=console)

    exit_code = cli.run(
        [
            "match",
            "--profile",
            str(REPO_ROOT / "examples" / "candidate_profile.json"),
            "--jobs",
            str(REPO_ROOT / "examples" / "sample_jobs.json"),
            "--level",
            "Junior",
            "--contract",
            "CDI",
            "--domain",
            "AI,SaaS",
            "--location",
            "Remote,Paris",
            "--keywords",
            "Python,Agents",
            "--interests",
            "Open Source",
            "--output-json",
            str(out_file),
        ]
    )

    assert exit_code == 0
    assert out_file.is_file()
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert [item["score"] for item in saved] == [95, 68, 15]
    assert saved[0]["job"]["company"] == "NovaFlow AI"
    assert saved[0]["job"]["contract_type"] == "CDI"


def test_job_match_agent_captures_criteria_alignment() -> None:
    """JobMatchAgent should include criteria_alignment in JobMatchResult."""
    profile = CandidateProfile(
        name="Alex",
        title="AI Engineer",
        experience_level="Junior",
        years_experience=2,
        skills=["Python"],
        domains=["FinTech"],
        contract_types=["CDI"],
    )
    job = JobOffer(
        id="fin-1",
        title="Junior Python FinTech Dev",
        company="PayFlow",
        contract_type="CDI",
        experience_level="Junior",
        domain="FinTech",
        description="Build FinTech Python services.",
    )
    fake_client = FakeLLMClient(
        {
            "PayFlow": {
                "score": 91,
                "matching_skills": ["Python"],
                "missing_skills": [],
                "criteria_alignment": (
                    "Matches Junior level, CDI contract, and FinTech."
                ),
                "tailored_pitch": "Great FinTech Junior fit.",
            }
        }
    )
    result = JobMatchAgent(llm_client=fake_client).evaluate_job(profile, job)
    assert "FinTech" in result.criteria_alignment
    assert result.score == 91


def test_cli_match_live_uses_multi_source_aggregator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """job-agent match --live --sources should fetch via MultiSourceJobAggregator."""
    fake_offers = [
        JobOffer(
            id="rem-1",
            title="Python AI Engineer",
            company="RemotiveAI",
            location="Remote",
            contract_type="CDI",
            description="Python and LLM agents.",
            source="remotive",
        )
    ]

    class _FakeAggregator:
        def __init__(self) -> None:
            self.sources = [type("S", (), {"source_name": "remotive"})()]
            self.last_source_counts = {"remotive": 1}
            self.last_errors: list[str] = []

        def fetch_jobs(
            self,
            keyword: str | None = None,
            profile: CandidateProfile | None = None,
            limit: int = 5,
        ) -> list[JobOffer]:
            return fake_offers

    monkeypatch.setattr(
        MultiSourceJobAggregator,
        "from_names",
        classmethod(lambda cls, names=None: _FakeAggregator()),
    )

    fake_client = FakeLLMClient(
        {
            "RemotiveAI": {
                "score": 90,
                "matching_skills": ["Python"],
                "missing_skills": [],
                "criteria_alignment": "Strong remote match.",
                "tailored_pitch": "Great fit.",
            }
        }
    )
    console = Console(record=True)
    cli = JobAgentCLI(llm_client=fake_client, console=console)
    exit_code = cli.run(
        [
            "match",
            "--profile",
            str(REPO_ROOT / "examples" / "candidate_profile.json"),
            "--live",
            "--sources",
            "remotive",
            "--limit",
            "1",
        ]
    )
    assert exit_code == 0
    rendered = console.export_text()
    assert "RemotiveAI" in rendered
    assert "remotive" in rendered


def test_job_match_agent_prompt_includes_weighted_rubric_and_grounding() -> None:
    """build_prompts should include the 100-pt rubric, anchors, and grounding rules."""
    profile = CandidateProfile(
        name="Alex",
        title="AI Engineer",
        experience_level="Junior",
        years_experience=2,
        skills=["Python", "LangGraph"],
        contract_types=["CDI"],
    )
    job = JobOffer(
        id="rubric-1",
        title="Junior AI Engineer",
        company="Acme",
        description="Build Python agents.",
    )
    system_prompt, _ = JobMatchAgent(llm_client=FakeLLMClient({})).build_prompts(
        profile, job
    )
    for token in (
        "40 pts",
        "25 pts",
        "20 pts",
        "15 pts",
        "85-100",
        "70-84",
        "50-69",
        "25-49",
        "0-24",
        "matching_skills",
        "missing_skills",
        "excluded_terms",
    ):
        assert token in system_prompt
