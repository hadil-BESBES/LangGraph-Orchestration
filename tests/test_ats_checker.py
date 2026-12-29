"""Unit tests for ATS CV compatibility auditing, LLM coaching, @tool, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console

from job_match_agent.cli import JobAgentCLI
from job_match_agent.config import LLMSettings
from job_match_agent.graph import build_agent_tools
from job_match_agent.models import JobOffer
from job_match_agent.services.ats_checker import (
    ATSCompatibilityChecker,
    CVDocumentReader,
    DeterministicATSAuditor,
)

_STRONG_CV_TEXT = """
John Doe
john.doe@example.com | +33 6 12 34 56 78 | https://linkedin.com/in/johndoe
https://github.com/johndoe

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


def test_ats_dynamic_keywords_synonyms_and_no_fake_100() -> None:
    """Dynamic extraction, expanded ML vocab, synonyms, and empty-offer handling."""
    from job_match_agent.services.ats_checker import _extract_offer_keywords

    ml_offer = JobOffer(
        id="ml-1",
        title="MLOps Engineer",
        company="DataCorp",
        description=(
            "Experience with Scikit-learn, Pandas, MLOps, Terraform, and MLflow."
        ),
    )
    ml_kw = _extract_offer_keywords(ml_offer)
    for expected in ("Scikit-learn", "Pandas", "MLOps", "Terraform", "MLflow"):
        assert expected in ml_kw

    finance_offer = JobOffer(
        id="fin-1",
        title="Senior Accountant",
        company="AuditCo",
        description=(
            "Manage IFRS consolidation, SAP reporting, and statutory audit cycles "
            "with strong consolidation accuracy."
        ),
    )
    fin_kw = _extract_offer_keywords(finance_offer)
    assert "IFRS" in fin_kw
    assert "SAP" in fin_kw
    assert any(k.lower() == "consolidation" for k in fin_kw)

    synonym_cv = (
        "Alex\nalex@example.com | +33 6 00 00 00 00 | github.com/alex\n\n"
        "Summary\nBackend engineer.\n\n"
        "Experience\n- Built K8s clusters and Large Language Models APIs (2022-2025), "
        "improving throughput by 30%.\n\n"
        "Education\n- MSc CS\n\n"
        "Skills\nPython, K8s, Large Language Models\n\n"
        "Projects\n- Infra automation.\n"
    )
    auditor = DeterministicATSAuditor(reader=_MemoryCVReader([synonym_cv]))
    syn_offer = JobOffer(
        id="syn-1",
        title="Platform Engineer",
        company="CloudCo",
        description="Deploy LLM services on Kubernetes with Python.",
        required_skills=["Kubernetes", "LLM", "Python"],
    )
    syn_report = auditor.audit(Path("syn.pdf"), target_offer=syn_offer)
    assert syn_report.keyword_match_percent == 100
    assert "Kubernetes" in syn_report.matched_keywords
    assert "LLM" in syn_report.matched_keywords

    # Stopword-only offer should NOT fabricate a fake 100% keyword match
    empty_signal_offer = JobOffer(
        id="empty-1",
        title="Role",
        company="Co",
        description="Join our team and work with us for this great role.",
    )
    empty_report = auditor.audit(Path("syn.pdf"), target_offer=empty_signal_offer)
    assert empty_report.keyword_match_percent is None


def test_ats_line_based_sections_and_layout_risk_heuristics() -> None:
    """Body mentions must not pass sections; multi-column/tables must be flagged."""
    paragraph_only_cv = (
        "alex@example.com\n"
        "I have experience building backend tools after my education in computer "
        "science where I gained strong skills working on several team projects "
        "and writing a brief summary of each deliverable every week.\n"
    )
    auditor = DeterministicATSAuditor(reader=_MemoryCVReader([paragraph_only_cv]))
    para_report = auditor.audit(Path("para.pdf"))
    assert len(para_report.detected_sections) == 0
    assert len(para_report.missing_sections) == 5

    multicolumn_cv = (
        "John Doe      john.doe@example.com\n"
        "Paris, France     +33 6 12 34 56 78\n"
        "Summary           Skills\n"
        "AI Engineer       Python, FastAPI, Docker\n"
        "Experience        Education\n"
        "- Built APIs      MSc CS (2020-2023)\n"
        "- Cut latency 30% LangGraph, Pytest\n"
        "Projects\n"
        "- Built an agent orchestrator with evaluation loops and clean tooling.\n"
    )
    clean_score = (
        DeterministicATSAuditor(reader=_MemoryCVReader([_STRONG_CV_TEXT]))
        .audit(Path("clean.pdf"))
        .checks[0]
        .score_awarded
    )
    col_report = DeterministicATSAuditor(
        reader=_MemoryCVReader([multicolumn_cv])
    ).audit(Path("twocol.pdf"))
    assert col_report.checks[0].score_awarded < clean_score
    assert any(
        rec.category == "Layout & ATS Structure" and rec.priority == "high"
        for rec in col_report.recommendations
    )

    table_cv = (
        "John Doe\njohn.doe@example.com | +33 6 12 34 56 78\n"
        "Experience\n"
        "| 2023-2025 | AI Engineer | TechCorp |\n"
        "| 2022-2023 | Backend Dev | DataLab |\n"
        "| 2021-2022 | Intern      | LabCo   |\n"
        "Summary\nPython engineer delivering APIs and ML pipelines with 30% gains.\n"
    )
    table_report = DeterministicATSAuditor(reader=_MemoryCVReader([table_cv])).audit(
        Path("table.pdf")
    )
    assert any(
        rec.category == "Layout & ATS Structure" for rec in table_report.recommendations
    )


def test_deterministic_auditor_encoding_length_short_and_layout_risks() -> None:
    """Flag garbled encoding, >2 pages, <150 words, box chars, and fragmentation."""
    garbled_cv = _STRONG_CV_TEXT + "\n\ufffd\ufffd\n"
    clean_parse = (
        DeterministicATSAuditor(reader=_MemoryCVReader([_STRONG_CV_TEXT]))
        .audit(Path("clean.pdf"))
        .checks[0]
        .score_awarded
    )
    garbled_report = DeterministicATSAuditor(
        reader=_MemoryCVReader([garbled_cv])
    ).audit(Path("garbled.pdf"))
    assert garbled_report.checks[0].score_awarded < clean_parse
    assert any(
        rec.category == "Parseability"
        and rec.priority == "high"
        and "unicode" in rec.issue.lower()
        for rec in garbled_report.recommendations
    )

    page = "Python FastAPI engineer building APIs. " * 20
    three_page_report = DeterministicATSAuditor(
        reader=_MemoryCVReader([page, page, page])
    ).audit(Path("long.pdf"))
    assert any(rec.category == "Length" for rec in three_page_report.recommendations)

    short_cv = "Summary\n" + "Python FastAPI Docker backend engineer " * 8
    short_report = DeterministicATSAuditor(reader=_MemoryCVReader([short_cv])).audit(
        Path("short.pdf")
    )
    assert 30 <= short_report.word_count < 150
    assert any(
        rec.category == "Parseability" and rec.priority == "medium"
        for rec in short_report.recommendations
    )

    box_cv = _STRONG_CV_TEXT + "\n┌────┐\n│ CV │\n└────┘\n"
    box_report = DeterministicATSAuditor(reader=_MemoryCVReader([box_cv])).audit(
        Path("box.pdf")
    )
    assert any(
        rec.category == "Layout & ATS Structure"
        and rec.priority == "high"
        and "box-drawing" in rec.issue.lower()
        for rec in box_report.recommendations
    )

    fragmented_lines = [
        "Python",
        "Docker",
        "FastAPI",
        "Redis",
        "Pytest",
        "Git",
        "Linux",
        "SQL",
        "Cloud",
        "AWS",
        "GCP",
        "Azure",
        "Terraform",
        "Kafka",
        "Spark",
        "Airflow",
        "Built scalable backend services with automated tests and CI pipelines.",
        "Managed production deployments across multiple regions with monitoring.",
    ]
    frag_report = DeterministicATSAuditor(
        reader=_MemoryCVReader(["\n".join(fragmented_lines)])
    ).audit(Path("frag.pdf"))
    assert any(
        rec.category == "Layout & ATS Structure"
        and rec.priority == "high"
        and "fragmentation" in rec.issue.lower()
        for rec in frag_report.recommendations
    )
