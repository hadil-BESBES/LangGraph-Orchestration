"""Unit tests for ATS CV compatibility auditing, LLM coaching, @tool, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console

from job_match_agent.ats_checker import (
    ATSCompatibilityChecker,
    CVDocumentReader,
    DeterministicATSAuditor,
)
from job_match_agent.cli import JobAgentCLI
from job_match_agent.graph import build_agent_tools
from job_match_agent.models import JobOffer, LLMSettings

_STRONG_CV_TEXT = """
Hadil Besbes
hadil.besbes@example.com | +33 6 12 34 56 78 | https://linkedin.com/in/hadil
https://github.com/hadil-BESBES

Summary
AI Engineer with 3+ years building Python, FastAPI, Pydantic, and LangGraph systems.

Experience
- AI Engineer, TechCorp (2023 - 2025): Built LangGraph orchestration pipelines,
  reducing evaluation latency by 40% and automating Docker CI/CD workflows.
- Backend Intern, DataLab (2022 - 2023): Delivered 12+ REST endpoints in FastAPI
  with PostgreSQL and pytest coverage above 90%.

Education
- MSc Computer Science & AI (2020 - 2023)

Skills
Python, FastAPI, LangGraph, Pydantic, Docker, PostgreSQL, Pytest, Git

Projects
- Job Match Agent: Multi-agent LangGraph assistant with 95% test pass rate.
"""


class _MemoryCVReader(CVDocumentReader):
    """In-memory CV reader returning scripted page strings."""

    def __init__(self, pages: list[str]) -> None:
        self._pages = pages

    def read_pages(self, cv_path: Path) -> list[str]:
        del cv_path
        return list(self._pages)


class _SequencedATSLLM:
    """Deterministic fake LLM returning scripted ATS coaching JSON responses."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        del system_prompt
        self.prompts.append(user_prompt)
        if len(self._responses) > 1:
            return self._responses.pop(0)
        return self._responses[0]


def test_deterministic_auditor_flags_scanned_empty_pdf() -> None:
    """Empty or scanned CVs should score High Risk with high-priority parse fix."""
    auditor = DeterministicATSAuditor(reader=_MemoryCVReader(["   "]))
    report = auditor.audit(Path("scanned.pdf"))

    assert report.ats_score_percent < 60
    assert report.readiness_label == "High Risk"
    assert report.word_count == 0
    assert any(rec.category == "Parseability" for rec in report.recommendations)


def test_deterministic_auditor_scores_strong_cv_and_offer_keywords() -> None:
    """Strong CVs should score ATS-Ready and compute target keyword match %."""
    auditor = DeterministicATSAuditor(reader=_MemoryCVReader([_STRONG_CV_TEXT]))
    report = auditor.audit(Path("strong.pdf"))

    assert report.ats_score_percent >= 80
    assert report.readiness_label == "ATS-Ready"
    assert len(report.detected_sections) == 5
    assert report.missing_sections == []

    offer = JobOffer(
        id="offer-1",
        title="AI Agent Engineer",
        company="NovaFlow AI",
        description="Build Python, LangGraph, Docker, and Kubernetes services.",
        required_skills=["Python", "LangGraph", "Kubernetes"],
    )
    targeted = auditor.audit(Path("strong.pdf"), target_offer=offer)
    assert targeted.keyword_match_percent == 75
    assert "Python" in targeted.matched_keywords
    assert "Kubernetes" in targeted.missing_keywords


def test_ats_checker_llm_coaching_retries_on_placeholders_and_renders() -> None:
    """ATSCompatibilityChecker should retry coaching on placeholders and succeed."""
    auditor = DeterministicATSAuditor(reader=_MemoryCVReader([_STRONG_CV_TEXT]))
    bad_json = json.dumps(
        {
            "executive_summary": "Add [Skill] now.",
            "recommendations": [
                {
                    "priority": "high",
                    "category": "Keywords",
                    "issue": "Missing [Skill]",
                    "suggested_fix": "Insert TODO here.",
                }
            ],
        }
    )
    good_json = json.dumps(
        {
            "executive_summary": (
                "Strong ATS structure (5/5 sections). Adding Kubernetes and "
                "quantified deployment scale will lift target keyword match."
            ),
            "recommendations": [
                {
                    "priority": "high",
                    "category": "Target Keywords",
                    "issue": "Kubernetes is absent from Skills and Experience.",
                    "suggested_fix": (
                        "Add a bullet describing container orchestration with "
                        "Docker and Kubernetes if used in production."
                    ),
                }
            ],
        }
    )
    llm = _SequencedATSLLM([bad_json, good_json])
    checker = ATSCompatibilityChecker(auditor=auditor, llm_client=llm)

    report = checker.check_cv(Path("strong.pdf"), use_llm=True, max_retries=2)
    assert report.used_llm_coaching is True
    assert report.analysis_attempts == 2
    assert "Revision feedback" in llm.prompts[1]
    assert "Kubernetes" in report.executive_summary
    assert "generate_coaching" in checker.render_mermaid()
    assert "critique_coaching" in checker.render_mermaid()


def test_check_cv_ats_tool_and_cli_command(tmp_path: Path) -> None:
    """check_cv_ats @tool and job-agent ats-check CLI should run offline cleanly."""
    cv_file = tmp_path / "candidate_cv.txt"
    cv_file.write_text(_STRONG_CV_TEXT, encoding="utf-8")

    llm = _SequencedATSLLM(
        [
            json.dumps(
                {
                    "executive_summary": (
                        "Your CV parses cleanly across all 5 ATS sections; add "
                        "Kubernetes under Skills if applicable."
                    ),
                    "recommendations": [
                        {
                            "priority": "medium",
                            "category": "Target Keywords",
                            "issue": "Kubernetes not listed.",
                            "suggested_fix": "Add Kubernetes under Skills.",
                        }
                    ],
                }
            )
        ]
    )
    tools = {
        t.name: t for t in build_agent_tools(llm_client=llm, settings=LLMSettings())
    }

    md_out = tmp_path / "ats_report.md"
    payload = tools["check_cv_ats"].invoke(
        {
            "cv_path": str(cv_file),
            "offer_text": "Seeking Python, LangGraph, and Kubernetes engineer.",
            "use_llm": False,
            "output_path": str(md_out),
        }
    )
    assert payload["saved_to"] == str(md_out)
    assert md_out.is_file()
    assert "## Category Breakdown" in md_out.read_text(encoding="utf-8")
    assert payload["report"]["ats_score_percent"] >= 80
    assert len(llm.prompts) == 0

    cli_json_out = tmp_path / "ats_cli.json"
    console = Console(record=True)
    cli = JobAgentCLI(llm_client=llm, console=console)
    exit_code = cli.run(
        [
            "ats-check",
            "--cv",
            str(cv_file),
            "--offer-text",
            "Seeking Python, LangGraph, and Kubernetes engineer.",
            "--output-json",
            str(cli_json_out),
        ]
    )
    assert exit_code == 0
    assert len(llm.prompts) == 1
    assert cli_json_out.is_file()
    rendered = console.export_text()
    assert "ATS Compatibility Audit" in rendered
    assert "Recommended ATS Fixes" in rendered
