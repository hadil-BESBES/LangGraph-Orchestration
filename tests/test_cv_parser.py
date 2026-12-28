"""Unit tests for PDF text extraction, CVProfileParser, and CV CLI flows."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pypdf import PdfWriter
from rich.console import Console

from job_match_agent.cli import JobAgentCLI
from job_match_agent.models import CandidateProfile
from job_match_agent.services.cv_parser import CVProfileParser, PdfTextExtractor
from job_match_agent.services.llm_client import LLMClientError

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_minimal_text_pdf(path: Path, text: str) -> Path:
    """Create a minimal valid single-page PDF containing extractable text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n"
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\n"
            b"endobj\n"
        ),
        (
            f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream\nendobj\n"
        ),
        (
            b"5 0 obj\n"
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\n"
            b"endobj\n"
        ),
    ]
    header = b"%PDF-1.4\n"
    offsets = [0]
    body = bytearray(header)
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)

    xref_offset = len(body)
    body.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    body.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        body.extend(f"{offset:010d} 00000 n \n".encode("latin-1"))
    body.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("latin-1")
    )
    path.write_bytes(bytes(body))
    return path


class _FakeCVAndMatchClient:
    """In-memory fake supporting both CV extraction and job match prompts."""

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        if "resume parser" in system_prompt:
            return json.dumps(
                {
                    "name": "Samira Benali",
                    "title": "Junior AI & Python Engineer",
                    "experience_level": "Junior",
                    "years_experience": 2,
                    "skills": ["Python", "FastAPI", "Pydantic", "Pytest"],
                    "interests": ["AI Agents"],
                    "keywords": ["Python", "LLM", "Backend"],
                    "domains": ["SaaS"],
                    "contract_types": ["Full-time"],
                    "preferred_locations": ["Paris"],
                    "work_modes": ["Hybrid"],
                    "languages": ["English", "French"],
                    "summary": "Python backend developer building AI tools.",
                }
            )
        return json.dumps(
            {
                "score": 88,
                "matching_skills": ["Python", "FastAPI"],
                "missing_skills": [],
                "criteria_alignment": "Strong alignment on Junior AI role.",
                "tailored_pitch": "Ready to contribute with Python and Pydantic.",
            }
        )


def test_pdf_text_extractor_reads_text_and_rejects_missing_or_empty(
    tmp_path: Path,
) -> None:
    """PdfTextExtractor should extract text and fail cleanly on missing/blank PDFs."""
    pdf_path = _write_minimal_text_pdf(
        tmp_path / "cv.pdf",
        "Samira Benali Python FastAPI Pydantic Engineer",
    )
    extracted = PdfTextExtractor().extract_text(pdf_path)
    assert "Samira Benali" in extracted
    assert "FastAPI" in extracted

    with pytest.raises(FileNotFoundError):
        PdfTextExtractor().extract_text(tmp_path / "missing.pdf")

    blank_pdf = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with blank_pdf.open("wb") as handle:
        writer.write(handle)

    with pytest.raises(ValueError, match="No extractable text"):
        PdfTextExtractor().extract_text(blank_pdf)


def test_cv_profile_parser_parses_pdf_and_saves_json(tmp_path: Path) -> None:
    """CVProfileParser should convert PDF text to validated CandidateProfile JSON."""
    pdf_path = _write_minimal_text_pdf(tmp_path / "cv.pdf", "Samira Python Engineer")
    parser = CVProfileParser(llm_client=_FakeCVAndMatchClient())

    profile = parser.parse_pdf(pdf_path)
    assert profile.name == "Samira Benali"
    assert "FastAPI" in profile.skills

    out_path = tmp_path / "nested" / "my_profile.local.json"
    parser.save_profile_json(profile, out_path)
    assert out_path.is_file()
    loaded = CandidateProfile.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert loaded == profile


def test_cv_profile_parser_rejects_invalid_llm_schema() -> None:
    """CVProfileParser should raise LLMClientError if LLM omits required fields."""

    class _BadClient:
        def complete_json(self, system_prompt: str, user_prompt: str) -> str:
            return '{"name": "Incomplete Only"}'

    parser = CVProfileParser(llm_client=_BadClient())
    with pytest.raises(LLMClientError, match="CandidateProfile schema"):
        parser.parse_text("Some CV text")


def test_cli_import_cv_and_match_cv_end_to_end(tmp_path: Path) -> None:
    """job-agent import-cv and match --cv should run end-to-end cleanly."""
    pdf_path = _write_minimal_text_pdf(tmp_path / "cv.pdf", "Samira Python AI")
    out_json = tmp_path / "profile.local.json"

    console = Console(record=True)
    cli = JobAgentCLI(llm_client=_FakeCVAndMatchClient(), console=console)

    import_code = cli.run(
        [
            "import-cv",
            "--pdf",
            str(pdf_path),
            "--output",
            str(out_json),
            "--contract",
            "CDI",
            "--domain",
            "AI",
        ]
    )
    assert import_code == 0
    assert out_json.is_file()
    saved = CandidateProfile.model_validate_json(out_json.read_text(encoding="utf-8"))
    assert saved.contract_types == ["CDI"]
    assert saved.domains == ["AI"]

    match_code = cli.run(
        [
            "match",
            "--cv",
            str(pdf_path),
            "--jobs",
            str(REPO_ROOT / "examples" / "sample_jobs.json"),
            "--limit",
            "1",
        ]
    )
    assert match_code == 0
    assert "NovaFlow AI" in console.export_text()


def test_cv_profile_parser_extracts_cdi_cdd_into_contracts_and_keywords(
    tmp_path: Path,
) -> None:
    """CDI and CDD in CV text should populate contract_types and keywords."""

    class _NoContractLLMClient:
        def complete_json(self, system_prompt: str, user_prompt: str) -> str:
            return json.dumps(
                {
                    "name": "John Doe",
                    "title": "Ingenieur IA",
                    "experience_level": "Junior",
                    "years_experience": 1,
                    "skills": ["Python", "FastAPI"],
                    "keywords": ["Python"],
                    "contract_types": [],
                }
            )

    pdf_path = _write_minimal_text_pdf(
        tmp_path / "cv_fr.pdf",
        "Ingenieur IA - Recherche CDI ou CDD a Paris",
    )
    parser = CVProfileParser(llm_client=_NoContractLLMClient())
    profile = parser.parse_pdf(pdf_path)

    assert "CDI" in profile.contract_types
    assert "CDD" in profile.contract_types
    assert "CDI" in profile.keywords
    assert "CDD" in profile.keywords

    console = Console(record=True)
    cli = JobAgentCLI(llm_client=_NoContractLLMClient(), console=console)
    out_json = tmp_path / "out.local.json"
    assert (
        cli.run(["import-cv", "--pdf", str(pdf_path), "--output", str(out_json)]) == 0
    )
    rendered = console.export_text()
    assert "Contract Types" in rendered
    assert "CDI, CDD" in rendered


def test_cv_profile_parser_french_normalization_date_fallback_and_highlights(
    tmp_path: Path,
) -> None:
    """French CVs should normalize contracts/modes, estimate exp, and format cards."""
    from datetime import date

    from job_match_agent.services.cv_parser import (
        _estimate_years_from_dates,
        format_profile_highlights,
    )

    class _FrenchMinimalLLMClient:
        def complete_json(self, system_prompt: str, user_prompt: str) -> str:
            assert "Today's date is" in system_prompt
            assert "target_roles" in system_prompt
            assert "mobility" in system_prompt
            return json.dumps(
                {
                    "name": "Camille Laurent",
                    "title": "AI Engineer",
                    "target_roles": [],
                    "experience_level": "Mid-Level",
                    "years_experience": 0,
                    "skills": ["Python", "PyTorch", "SQL"],
                    "keywords": ["Python"],
                    "domains": ["AI"],
                    "contract_types": ["thèse", "apprentissage"],
                    "preferred_locations": ["Lyon"],
                    "mobility": "National (France)",
                    "work_modes": ["télétravail", "hybride"],
                    "languages": ["English"],
                    "summary": "ML engineer focused on NLP.",
                }
            )

    fr_cv_text = (
        "Camille Laurent Recherche CDI ou These - Mobilite France "
        "Experience professionnelle "
        "01/2022 - 12/2023 Ingenieur IA AlphaCorp "
        "06/2023 - Aujourd'hui Senior ML BetaCorp "
        "Formation 2016 - 2021 Master Informatique Universite Lyon "
        "Competences Python PyTorch SQL"
    )
    pdf_path = _write_minimal_text_pdf(tmp_path / "cv_fr_dates.pdf", fr_cv_text)
    parser = CVProfileParser(llm_client=_FrenchMinimalLLMClient())
    profile = parser.parse_pdf(pdf_path)

    assert "PhD" in profile.contract_types
    assert "Apprenticeship" in profile.contract_types
    assert profile.work_modes == ["Remote", "Hybrid"]
    assert profile.target_roles == ["AI Engineer"]
    assert "French" in profile.languages
    assert profile.mobility == "National (France)"
    assert profile.years_experience >= 3

    # Overlapping ranges (2022-01..2023-12 and 2023-06..2026-01) -> 4 years,
    # Education dates (2016-2021) MUST be ignored.
    estimated = _estimate_years_from_dates(fr_cv_text, today=date(2026, 1, 1))
    assert estimated == 4

    card = format_profile_highlights(profile, saved_to="/tmp/profile.json")
    assert "CandidateProfile Highlights:" in card
    assert "Full Name: Camille Laurent" in card
    assert "Target Roles: AI Engineer" in card
    assert "Mobility: National (France)" in card
    assert "Saved Profile: /tmp/profile.json" in card


def test_estimate_years_from_dates_ignores_education_only_and_supports_depuis() -> None:
    """Date fallback must return 0 without Experience and handle 'Depuis YYYY'."""
    from datetime import date

    from job_match_agent.services.cv_parser import _estimate_years_from_dates

    education_only = "Jean Dupont Formation 2018 - 2023 Master Informatique"
    assert _estimate_years_from_dates(education_only, today=date(2026, 1, 1)) == 0

    depuis_cv = (
        "Jean Dupont Expérience professionnelle Depuis 01/2022 Développeur IA "
        "Formation 2017 - 2021 Master"
    )
    assert _estimate_years_from_dates(depuis_cv, today=date(2026, 1, 1)) == 4


def test_multiline_experience_section_and_en_fr_text_months(tmp_path: Path) -> None:
    """Line-based slicing must ignore body keywords and parse EN/FR text months."""
    from datetime import date

    from job_match_agent.models import ExperienceEntry
    from job_match_agent.services.cv_parser import (
        _estimate_years_from_dates,
        _estimate_years_from_entries,
        _extract_experience_segment,
        format_profile_highlights,
    )

    multiline_cv = (
        "Camille Laurent\n"
        "Professional Experience\n"
        "ML Engineer @ BetaCorp | Jan 2023 - Present\n"
        "- Led AI projects and improved core skills in LangGraph.\n"
        "- Delivered formation sessions for junior engineers.\n"
        "Data Scientist @ AlphaCorp | Septembre 2021 - Août 2023\n"
        "- Built NLP pipelines and shared compétences with backend teams.\n"
        "Education\n"
        "2016 - 2021 MSc Computer Science\n"
    )
    segment = _extract_experience_segment(multiline_cv)
    assert "AlphaCorp" in segment
    assert "Septembre 2021 - Août 2023" in segment
    assert "MSc Computer Science" not in segment

    # 2021-09..2023-08 merged with 2023-01..2026-01 => 52 months => 4 years
    assert _estimate_years_from_dates(multiline_cv, today=date(2026, 1, 1)) == 4

    fr_abbrev = (
        "Expériences professionnelles\n"
        "Fév. 2022 – Juin 2024 Ingénieur Data\n"
        "Projets\n"
        "2020 - 2021 Side project\n"
    )
    assert _estimate_years_from_dates(fr_abbrev, today=date(2026, 1, 1)) == 2

    assert (
        _estimate_years_from_dates(
            "Experience\nDepuis Septembre 2023 Développeur IA\n",
            today=date(2026, 1, 1),
        )
        == 2
    )
    assert (
        _estimate_years_from_dates(
            "Experience\nSince Mar 2022 AI Engineer\n",
            today=date(2026, 1, 1),
        )
        == 4
    )

    entries = [
        ExperienceEntry(
            role="AI Engineer", company="A", start_date="2022-01", end_date="2024-01"
        ),
        ExperienceEntry(
            role="ML Engineer", company="B", start_date="2024-01", end_date="Present"
        ),
    ]
    assert _estimate_years_from_entries(entries, today=date(2026, 1, 1)) == 4

    class _StructuredHistoryLLM:
        def complete_json(self, system_prompt: str, user_prompt: str) -> str:
            assert "experiences" in system_prompt
            assert "education" in system_prompt
            return json.dumps(
                {
                    "name": "Camille Laurent",
                    "title": "ML Engineer",
                    "experience_level": "Confirmé",
                    "years_experience": 0,
                    "skills": ["Python", "PyTorch"],
                    "work_modes": ["télétravail"],
                    "experiences": [
                        {
                            "role": "ML Engineer",
                            "company": "BetaCorp",
                            "start_date": "2022-01",
                            "end_date": "Present",
                            "highlights": ["Shipped RAG APIs"],
                        }
                    ],
                    "education": [
                        {
                            "degree": "MSc CS",
                            "institution": "Université Lyon",
                            "graduation_year": "2021",
                            "field_of_study": "AI",
                        }
                    ],
                    "certifications": ["CKAD"],
                }
            )

    profile = CVProfileParser(llm_client=_StructuredHistoryLLM()).parse_text(
        "Camille Laurent\nNo inline dates here"
    )
    assert profile.experience_level == "Mid-Level"
    assert profile.work_modes == ["Remote"]
    assert profile.years_experience >= 3
    card = format_profile_highlights(profile)
    assert "Experience History: 1 role(s) (latest: ML Engineer @ BetaCorp)" in card
    assert "Education: MSc CS (Université Lyon)" in card
    assert "Certifications: CKAD" in card

    # PdfTextExtractor should preserve line breaks for multi-line PDF streams
    pdf_path = tmp_path / "multiline.pdf"
    stream = (
        b"BT /F1 12 Tf 72 720 Td (Experience) Tj "
        b"0 -16 Td (Jan 2023 - Present Engineer) Tj "
        b"0 -16 Td (Education) Tj ET"
    )
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n"
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\n"
            b"endobj\n"
        ),
        (
            f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream\nendobj\n"
        ),
        (
            b"5 0 obj\n"
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\n"
            b"endobj\n"
        ),
    ]
    body = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)
    xref_offset = len(body)
    body.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("latin-1"))
    for offset in offsets[1:]:
        body.extend(f"{offset:010d} 00000 n \n".encode("latin-1"))
    body.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode("latin-1")
    )
    pdf_path.write_bytes(bytes(body))
    extracted = PdfTextExtractor().extract_text(pdf_path)
    assert "\n" in extracted
    assert "Experience\nJan 2023 - Present Engineer\nEducation" in extracted
