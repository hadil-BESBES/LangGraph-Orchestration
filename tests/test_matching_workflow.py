"""Unit and integration tests for LangGraph orchestration workflows."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from rich.console import Console

from job_match_agent.cli import JobAgentCLI
from job_match_agent.graph import EvaluationCritic, MatchingWorkflow
from job_match_agent.models import CandidateProfile, JobMatchResult, JobOffer

REPO_ROOT = Path(__file__).resolve().parent.parent


class _SequencedFakeLLM:
    """Fake LLM client supporting per-offer scripted response sequences."""

    def __init__(self, sequences_by_keyword: dict[str, list[str]]) -> None:
        self._sequences = {k: list(v) for k, v in sequences_by_keyword.items()}
        self.calls: list[str] = []

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        del system_prompt
        self.calls.append(user_prompt)
        for keyword, replies in self._sequences.items():
            if keyword in user_prompt:
                if len(replies) > 1:
                    return replies.pop(0)
                return replies[0]
        return json.dumps(
            {
                "score": 55,
                "matching_skills": ["Python"],
                "missing_skills": [],
                "criteria_alignment": "Moderate fit.",
                "tailored_pitch": "Solid Python background for this role.",
            }
        )


def _sample_profile() -> CandidateProfile:
    return CandidateProfile(
        name="Alex",
        title="AI Engineer",
        experience_level="Junior",
        years_experience=2,
        skills=["Python", "Pydantic", "LangGraph"],
        contract_types=["CDI"],
    )


def test_orchestrator_match_fanout_ranks_and_filters() -> None:
    """Parallel Send fan-out should evaluate all offers, filter min_score, and sort."""
    llm = _SequencedFakeLLM(
        {
            "NovaFlow AI": [
                json.dumps(
                    {
                        "score": 94,
                        "matching_skills": ["Python", "Pydantic"],
                        "missing_skills": [],
                        "criteria_alignment": "Strong CDI match.",
                        "tailored_pitch": "Strong Python & AI match for NovaFlow.",
                    }
                )
            ],
            "CloudBridge": [
                json.dumps(
                    {
                        "score": 66,
                        "matching_skills": ["Python"],
                        "missing_skills": ["React"],
                        "criteria_alignment": "Partial stack match.",
                        "tailored_pitch": "Solid Python backend foundation.",
                    }
                )
            ],
            "AeroSensors": [
                json.dumps(
                    {
                        "score": 18,
                        "matching_skills": [],
                        "missing_skills": ["C", "C++"],
                        "criteria_alignment": "Different domain.",
                        "tailored_pitch": "Different embedded hardware domain.",
                    }
                )
            ],
        }
    )

    orchestrator = MatchingWorkflow(llm_client=llm)
    final_state = orchestrator.run(
        {
            "mode": "match",
            "profile_path": REPO_ROOT / "examples" / "candidate_profile.json",
            "jobs_path": REPO_ROOT / "examples" / "sample_jobs.json",
            "limit": 5,
            "min_score": 50,
            "max_retries": 2,
            "enable_hitl": False,
        },
        thread_id="test-fanout",
    )

    ranked: list[JobMatchResult] = final_state["ranked_results"]
    assert [r.score for r in ranked] == [94, 66]
    assert ranked[0].job.company == "NovaFlow AI"
    assert ranked[0].evaluation_attempts == 1


def test_orchestrator_compare_mode_single_offer() -> None:
    """Compare mode should route through load_single_offer and evaluate once."""
    llm = _SequencedFakeLLM(
        {
            "VectorLabs": [
                json.dumps(
                    {
                        "score": 88,
                        "matching_skills": ["Python", "LangGraph"],
                        "missing_skills": [],
                        "criteria_alignment": "Great AI agent alignment.",
                        "tailored_pitch": "Built stateful LangGraph pipelines.",
                    }
                )
            ]
        }
    )
    orchestrator = MatchingWorkflow(llm_client=llm)
    final_state = orchestrator.run(
        {
            "mode": "compare",
            "profile": _sample_profile(),
            "offer_text": "Looking for a Python & LangGraph AI engineer.",
            "offer_overrides": {
                "title": "AI Engineer",
                "company": "VectorLabs",
                "location": "Remote",
                "contract_type": "CDI",
            },
            "max_retries": 2,
            "enable_hitl": False,
        },
        thread_id="test-compare",
    )

    ranked: list[JobMatchResult] = final_state["ranked_results"]
    assert len(ranked) == 1
    assert ranked[0].job.company == "VectorLabs"
    assert ranked[0].score == 88


def test_self_critique_retries_on_inconsistent_evaluation() -> None:
    """Worker subgraph should retry with critique feedback when evaluation fails."""
    llm = _SequencedFakeLLM(
        {
            "CritiqueJob": [
                json.dumps(
                    {
                        "score": 90,
                        "matching_skills": [],
                        "missing_skills": ["Python"],
                        "criteria_alignment": "Inconsistent.",
                        "tailored_pitch": "Short",
                    }
                ),
                json.dumps(
                    {
                        "score": 85,
                        "matching_skills": ["Python"],
                        "missing_skills": ["Go"],
                        "criteria_alignment": "Strong Python fit.",
                        "tailored_pitch": "Strong Python & LangGraph experience.",
                    }
                ),
            ]
        }
    )
    orchestrator = MatchingWorkflow(llm_client=llm)
    final_state = orchestrator.run(
        {
            "mode": "compare",
            "profile": _sample_profile(),
            "offer_text": "Python & Go backend role.",
            "offer_overrides": {"title": "CritiqueJob", "company": "RetryCo"},
            "max_retries": 2,
            "enable_hitl": False,
        },
        thread_id="test-critique-retry",
    )

    ranked = final_state["ranked_results"]
    assert len(ranked) == 1
    assert ranked[0].evaluation_attempts == 2
    assert ranked[0].score == 85
    assert "Revision feedback" in llm.calls[1]


def test_self_critique_retries_on_malformed_json_then_succeeds() -> None:
    """Worker subgraph should recover from invalid JSON within max_retries."""
    llm = _SequencedFakeLLM(
        {
            "JsonRetryCo": [
                "not valid json at all",
                json.dumps(
                    {
                        "score": 79,
                        "matching_skills": ["Python"],
                        "missing_skills": [],
                        "criteria_alignment": "Good fit.",
                        "tailored_pitch": "Ready to contribute on Python workflows.",
                    }
                ),
            ]
        }
    )
    orchestrator = MatchingWorkflow(llm_client=llm)
    final_state = orchestrator.run(
        {
            "mode": "compare",
            "profile": _sample_profile(),
            "offer_text": "Python engineer.",
            "offer_overrides": {"title": "Engineer", "company": "JsonRetryCo"},
            "max_retries": 2,
            "enable_hitl": False,
        },
        thread_id="test-json-retry",
    )

    assert len(final_state["ranked_results"]) == 1
    assert final_state["ranked_results"][0].evaluation_attempts == 2


def test_self_critique_respects_max_retries_cap() -> None:
    """Worker subgraph should stop after max_retries even if critique still fails."""
    bad_payload = json.dumps(
        {
            "score": 95,
            "matching_skills": [],
            "missing_skills": ["Rust"],
            "criteria_alignment": "Mismatch.",
            "tailored_pitch": "Too short",
        }
    )
    llm = _SequencedFakeLLM({"CapCo": [bad_payload, bad_payload, bad_payload]})
    orchestrator = MatchingWorkflow(llm_client=llm)
    final_state = orchestrator.run(
        {
            "mode": "compare",
            "profile": _sample_profile(),
            "offer_text": "Rust systems role.",
            "offer_overrides": {"title": "Systems", "company": "CapCo"},
            "max_retries": 2,
            "enable_hitl": False,
        },
        thread_id="test-retry-cap",
    )

    assert len(llm.calls) == 2
    assert final_state["ranked_results"][0].evaluation_attempts == 2
    assert "Revise the evaluation" in final_state["ranked_results"][0].critique_notes


def test_hitl_interrupt_and_resume_evaluates_selected_only() -> None:
    """HITL interrupt should pause and evaluate only the human-selected job."""
    llm = _SequencedFakeLLM(
        {
            "CloudBridge": [
                json.dumps(
                    {
                        "score": 77,
                        "matching_skills": ["Python"],
                        "missing_skills": ["React"],
                        "criteria_alignment": "Good backend match.",
                        "tailored_pitch": "Strong Python engineering background.",
                    }
                )
            ]
        }
    )
    orchestrator = MatchingWorkflow(llm_client=llm)
    interrupted = orchestrator.run(
        {
            "mode": "match",
            "profile_path": REPO_ROOT / "examples" / "candidate_profile.json",
            "jobs_path": REPO_ROOT / "examples" / "sample_jobs.json",
            "limit": 3,
            "enable_hitl": True,
        },
        thread_id="test-hitl",
    )

    assert "__interrupt__" in interrupted
    assert len(llm.calls) == 0

    completed = orchestrator.resume(["2"], thread_id="test-hitl")
    ranked = completed["ranked_results"]
    assert len(ranked) == 1
    assert ranked[0].job.company == "CloudBridge"
    assert len(llm.calls) == 1


def test_empty_job_pool_routes_cleanly_to_rank_and_filter() -> None:
    """Empty candidate job lists should skip fan-out and return empty ranked_results."""
    llm = _SequencedFakeLLM({})
    orchestrator = MatchingWorkflow(llm_client=llm)
    empty_jobs_path = REPO_ROOT / "tests" / "__nonexistent_empty_skip.json"
    assert not empty_jobs_path.exists()

    final_state = orchestrator.run(
        {
            "mode": "match",
            "profile": _sample_profile(),
            "jobs_path": None,
            "live": False,
            "enable_hitl": False,
        },
        thread_id="test-empty",
    )
    assert final_state["ranked_results"] == []
    assert llm.calls == []


def test_render_mermaid_contains_graph_nodes() -> None:
    """render_mermaid should include top-level and worker subgraph node names."""
    orchestrator = MatchingWorkflow(llm_client=_SequencedFakeLLM({}))
    main_diagram = orchestrator.render_mermaid()
    worker_diagram = orchestrator.render_mermaid(include_worker=True)

    for node_name in (
        "ingest_profile",
        "acquire_jobs",
        "load_single_offer",
        "human_review_gate",
        "evaluate_worker",
        "rank_and_filter",
    ):
        assert node_name in main_diagram

    assert "evaluate_offer" in worker_diagram
    assert "critique_evaluation" in worker_diagram


def test_cli_graph_subcommand_prints_and_saves_mermaid(tmp_path: Path) -> None:
    """job-agent graph should print Mermaid text and optionally write --output."""
    out_file = tmp_path / "workflow.mmd"
    console = Console(record=True)
    cli = JobAgentCLI(llm_client=_SequencedFakeLLM({}), console=console)

    exit_code = cli.run(["graph", "--output", str(out_file)])
    assert exit_code == 0
    assert out_file.is_file()
    saved_text = out_file.read_text(encoding="utf-8")
    assert "human_review_gate" in saved_text
    assert "evaluate_worker" in console.export_text()


def test_cli_match_interactive_prompts_and_resumes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """job-agent match --interactive should pause for HITL selection and resume."""
    llm = _SequencedFakeLLM(
        {
            "NovaFlow AI": [
                json.dumps(
                    {
                        "score": 93,
                        "matching_skills": ["Python"],
                        "missing_skills": [],
                        "criteria_alignment": "Strong AI match.",
                        "tailored_pitch": "Strong Python & AI agent fit.",
                    }
                )
            ]
        }
    )
    console = Console(record=True)
    cli = JobAgentCLI(llm_client=llm, console=console)
    monkeypatch.setattr(cli, "_prompt_hitl_selection", lambda jobs: "1")

    exit_code = cli.run(
        [
            "match",
            "--profile",
            str(REPO_ROOT / "examples" / "candidate_profile.json"),
            "--jobs",
            str(REPO_ROOT / "examples" / "sample_jobs.json"),
            "--interactive",
            "--thread-id",
            "cli-hitl-test",
        ]
    )

    assert exit_code == 0
    rendered = console.export_text()
    assert "NovaFlow AI" in rendered
    assert len(llm.calls) == 1


def test_evaluation_critic_detects_skill_overlap() -> None:
    """EvaluationCritic should reject overlapping matching and missing skills."""
    critic = EvaluationCritic()
    result = JobMatchResult(
        job=JobOffer(
            id="1",
            title="AI Engineer",
            company="TestCo",
            description="Python role.",
        ),
        score=70,
        matching_skills=["Python"],
        missing_skills=["python"],
        tailored_pitch="Good fit for Python engineering.",
    )
    verdict = critic.evaluate(_sample_profile(), result.job, result)
    assert not verdict.passed
    assert "python" in verdict.feedback.lower()


def test_evaluation_critic_enforces_grounding_dealbreakers_and_seniority() -> None:
    """EvaluationCritic should catch hallucinations, false missing, and mismatches."""
    from job_match_agent.models import ExperienceEntry

    profile = CandidateProfile(
        name="Alex",
        title="AI Engineer",
        experience_level="Junior",
        years_experience=2,
        skills=["Python", "Pydantic", "LangGraph"],
        contract_types=["CDI"],
        certifications=["AWS Certified Cloud Practitioner"],
        excluded_terms=["unpaid"],
        experiences=[
            ExperienceEntry(
                role="Backend Intern",
                company="StartupCo",
                highlights=["Deployed FastAPI microservices with Docker."],
            )
        ],
    )
    critic = EvaluationCritic()

    # Hallucinated matching skill + skill already in profile.skills marked missing
    ungrounded_result = JobMatchResult(
        job=JobOffer(
            id="g-1",
            title="AI Engineer",
            company="TestCo",
            description="Build AI services.",
        ),
        score=70,
        matching_skills=["Kubernetes", "Python"],
        missing_skills=["Pydantic"],
        tailored_pitch="Strong fit for Python and Pydantic workflows.",
    )
    verdict = critic.evaluate(profile, ungrounded_result.job, ungrounded_result)
    assert not verdict.passed
    assert any("Kubernetes" in issue for issue in verdict.issues)
    assert any("Pydantic" in issue for issue in verdict.issues)

    # Valid skills evidenced via experience highlights and certifications should pass
    grounded_result = JobMatchResult(
        job=JobOffer(
            id="g-2",
            title="Junior AI Engineer",
            company="TestCo",
            experience_level="Junior",
            description="Build FastAPI & Docker apps.",
        ),
        score=82,
        matching_skills=["Python", "Docker", "AWS Certified Cloud Practitioner"],
        missing_skills=["Rust"],
        tailored_pitch="Strong Python and Docker experience.",
    )
    assert critic.evaluate(profile, grounded_result.job, grounded_result).passed

    # Excluded term dealbreaker with score >= 75 should fail
    dealbreaker_result = JobMatchResult(
        job=JobOffer(
            id="g-3",
            title="Junior AI Engineer",
            company="FreeWork",
            description="Unpaid internship using Python.",
        ),
        score=80,
        matching_skills=["Python"],
        missing_skills=[],
        tailored_pitch="Great Python match.",
    )
    db_verdict = critic.evaluate(profile, dealbreaker_result.job, dealbreaker_result)
    assert not db_verdict.passed
    assert any("unpaid" in issue.lower() for issue in db_verdict.issues)

    # >=2-tier seniority gap with score >= 85 should fail
    seniority_result = JobMatchResult(
        job=JobOffer(
            id="g-4",
            title="Staff AI Engineer",
            company="BigTech",
            experience_level="Staff",
            description="Lead AI architecture in Python.",
        ),
        score=90,
        matching_skills=["Python"],
        missing_skills=[],
        tailored_pitch="Strong Python foundation.",
    )
    sr_verdict = critic.evaluate(profile, seniority_result.job, seniority_result)
    assert not sr_verdict.passed
    assert any("seniority gap" in issue.lower() for issue in sr_verdict.issues)


def test_worker_subgraph_retries_on_ungrounded_matching_skills() -> None:
    """Worker subgraph should retry when EvaluationCritic flags hallucinated skills."""
    llm = _SequencedFakeLLM(
        {
            "GroundedCo": [
                json.dumps(
                    {
                        "score": 84,
                        "matching_skills": ["Rust", "Python"],
                        "missing_skills": [],
                        "criteria_alignment": "Looks good.",
                        "tailored_pitch": "Strong Python and Rust background.",
                    }
                ),
                json.dumps(
                    {
                        "score": 78,
                        "matching_skills": ["Python"],
                        "missing_skills": ["Rust"],
                        "criteria_alignment": "Strong Python fit, missing Rust.",
                        "tailored_pitch": "Strong Python and LangGraph background.",
                    }
                ),
            ]
        }
    )
    orchestrator = MatchingWorkflow(llm_client=llm)
    final_state = orchestrator.run(
        {
            "mode": "compare",
            "profile": _sample_profile(),
            "offer_text": "Python and Rust engineer.",
            "offer_overrides": {"title": "AI Engineer", "company": "GroundedCo"},
            "max_retries": 2,
            "enable_hitl": False,
        },
        thread_id="test-grounding-retry",
    )
    ranked = final_state["ranked_results"]
    assert len(ranked) == 1
    assert ranked[0].evaluation_attempts == 2
    assert ranked[0].matching_skills == ["Python"]
    assert "Rust" in llm.calls[1]


def test_resolve_hitl_selection_variants_and_errors() -> None:
    """_resolve_hitl_selection should handle all, CSV dedup, invalid IDs, and types."""
    from job_match_agent.agents.matching_workflow import _resolve_hitl_selection

    jobs = [
        JobOffer(id="j1", title="T1", company="C1", description="D1"),
        JobOffer(id="j2", title="T2", company="C2", description="D2"),
        JobOffer(id="j3", title="T3", company="C3", description="D3"),
    ]
    assert _resolve_hitl_selection(jobs, None) == jobs
    assert _resolve_hitl_selection(jobs, "") == jobs
    assert _resolve_hitl_selection(jobs, "all") == jobs
    assert _resolve_hitl_selection(jobs, ["all"]) == jobs
    assert [j.id for j in _resolve_hitl_selection(jobs, "2, j1, 2")] == ["j2", "j1"]

    with pytest.raises(ValueError, match="No valid job IDs or indices matched"):
        _resolve_hitl_selection(jobs, "99, unknown")

    with pytest.raises(ValueError, match="Unsupported HITL selection payload"):
        _resolve_hitl_selection(jobs, 123)


def test_evaluation_critic_score_extremes_overrides_and_empty_markdown() -> None:
    """Verify critic extreme score checks, override promotion, and empty markdown."""
    from job_match_agent.agents.matching_workflow import (
        _apply_overrides_dict,
        format_match_results_markdown,
    )

    critic = EvaluationCritic()
    profile = _sample_profile()
    job = JobOffer(id="ext-1", title="AI Engineer", company="ExtCo", description="Py")

    low_extreme = JobMatchResult(
        job=job,
        score=15,
        matching_skills=["Python", "Pydantic", "LangGraph"],
        missing_skills=[],
        tailored_pitch="Strong match across all listed skills.",
    )
    low_verdict = critic.evaluate(profile, job, low_extreme)
    assert not low_verdict.passed
    assert "Score <= 20" in low_verdict.feedback

    high_extreme = JobMatchResult(
        job=job,
        score=85,
        matching_skills=[],
        missing_skills=["Rust"],
        tailored_pitch="Strong overall alignment for this role.",
    )
    high_verdict = critic.evaluate(profile, job, high_extreme)
    assert not high_verdict.passed
    assert "Score >= 80" in high_verdict.feedback

    base_with_kw = profile.model_copy(update={"keywords": ["CDI", "Python"]})
    overridden = _apply_overrides_dict(
        base_with_kw,
        {
            "contract_types": ["CDD", "CDI"],
            "experience_level": "Senior",
            "domains": ["FinTech"],
        },
    )
    assert overridden.experience_level == "Senior"
    assert overridden.domains == ["FinTech"]
    assert overridden.contract_types == ["CDD", "CDI"]
    assert "CDD" in overridden.keywords
    assert [kw.lower() for kw in overridden.keywords].count("cdi") == 1

    empty_md = format_match_results_markdown([], warnings=["adzuna failed"])
    assert "No matching job offers" in empty_md
    assert "Warnings: adzuna failed" in empty_md
