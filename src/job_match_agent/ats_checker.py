"""Hybrid deterministic + LangGraph LLM ATS CV compatibility checker."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError
from pypdf import PdfReader

from job_match_agent.llm_client import LLMClientError, SupportsJsonCompletion
from job_match_agent.matching.text import matches_any_synonym
from job_match_agent.models import (
    ATSCheckItem,
    ATSCoachingPayload,
    ATSCompatibilityReport,
    ATSRecommendation,
    CritiqueVerdict,
    JobOffer,
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?\d[\d\s().-]{7,}\d)")
_PROFILE_URL_RE = re.compile(r"(?:linkedin\.com/in/|github\.com/)", re.IGNORECASE)
_BULLET_LINE_RE = re.compile(r"(?:^|\n)\s*(?:[-*•▪●]|\d+[.)])\s+")
_DATE_RANGE_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_METRIC_RE = re.compile(r"(?:\b\d+(?:\.\d+)?%|\b\d+\+|\$\d+|€\d+)")
_WORD_RE = re.compile(r"\b\w+\b")

_SECTION_PATTERNS: dict[str, tuple[str, ...]] = {
    "Summary": ("summary", "profile", "profil", "objective", "about me", "à propos"),
    "Experience": (
        "experience",
        "expérience",
        "work history",
        "employment",
        "parcours professionnel",
    ),
    "Education": (
        "education",
        "formation",
        "études",
        "academic",
        "diplôme",
        "degree",
    ),
    "Skills": (
        "skills",
        "compétences",
        "technologies",
        "tech stack",
        "technical skills",
    ),
    "Projects": ("projects", "projets", "portfolio", "achievements", "réalisations"),
}

_OFFER_TECH_KEYWORDS: tuple[str, ...] = (
    "Python",
    "TypeScript",
    "JavaScript",
    "Go",
    "Rust",
    "Java",
    "Scala",
    "C++",
    "SQL",
    "FastAPI",
    "Django",
    "Flask",
    "Spring",
    "Node.js",
    "React",
    "Next.js",
    "Vue",
    "Angular",
    "GraphQL",
    "REST",
    "gRPC",
    "Docker",
    "Kubernetes",
    "Helm",
    "ArgoCD",
    "Terraform",
    "Linux",
    "AWS",
    "GCP",
    "Azure",
    "PostgreSQL",
    "MySQL",
    "MongoDB",
    "Redis",
    "Elasticsearch",
    "PyTorch",
    "TensorFlow",
    "Scikit-learn",
    "Pandas",
    "NumPy",
    "MLOps",
    "MLflow",
    "NLP",
    "GenAI",
    "Generative AI",
    "Machine Learning",
    "Deep Learning",
    "HuggingFace",
    "Transformers",
    "vLLM",
    "LangGraph",
    "LangChain",
    "LangSmith",
    "OpenAI",
    "Pydantic",
    "MCP",
    "LLM",
    "RAG",
    "Qdrant",
    "Pinecone",
    "Chroma",
    "FAISS",
    "Airflow",
    "dbt",
    "Spark",
    "Kafka",
    "Snowflake",
    "Databricks",
    "BigQuery",
    "Tableau",
    "Power BI",
    "Excel",
    "Git",
    "CI/CD",
    "GitHub Actions",
    "GitLab CI",
    "Prometheus",
    "Grafana",
    "OpenTelemetry",
    "Pytest",
    "DevSecOps",
    "Cybersecurity",
    "OAuth",
)

_DYNAMIC_TOKEN_RE = re.compile(r"\b[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ0-9+#.\-]{1,}\b")
_DYNAMIC_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "your",
        "you",
        "our",
        "will",
        "are",
        "have",
        "has",
        "who",
        "can",
        "all",
        "not",
        "but",
        "its",
        "their",
        "about",
        "into",
        "more",
        "over",
        "than",
        "across",
        "work",
        "team",
        "role",
        "position",
        "job",
        "company",
        "seeking",
        "looking",
        "hiring",
        "join",
        "strong",
        "experience",
        "years",
        "year",
        "build",
        "building",
        "develop",
        "manage",
        "help",
        "new",
        "full",
        "time",
        "remote",
        "hybrid",
        "onsite",
        "paris",
        "france",
        "les",
        "des",
        "une",
        "pour",
        "avec",
        "dans",
        "sur",
        "par",
        "plus",
        "vous",
        "nous",
        "est",
        "sont",
        "etre",
        "être",
        "avoir",
        "recherche",
        "poste",
        "mission",
        "entreprise",
        "equipe",
        "équipe",
        "cdi",
        "cdd",
        "stage",
        "alternance",
        "services",
        "tools",
        "using",
        "required",
        "preferred",
        "skills",
        "skill",
        "responsibilities",
        "qualifications",
        "candidate",
        "must",
        "able",
        "good",
        "great",
        "high",
        "based",
        "level",
    }
)
_HEADING_PREFIX_RE = re.compile(r"^\s*(?:[#*•▪●\-–—]+\s*)?")
_COLUMN_GAP_RE = re.compile(r"\S(?: {4,}|\t+)\S")
_BOX_DRAWING_RE = re.compile(r"[\u2500-\u257f]")

_PLACEHOLDER_TOKENS: tuple[str, ...] = (
    "[your",
    "[skill",
    "[company",
    "todo",
    "insert here",
)


class ATSCoachingState(TypedDict):
    """State schema for the LangGraph ATS coaching and self-critique subgraph.

    Attributes:
        base_report (ATSCompatibilityReport): Deterministic ATS audit baseline.
        target_offer (JobOffer | None): Optional target job offer for tailoring.
        max_retries (int): Maximum LLM coaching attempts allowed.
        attempt (int): Current 1-based coaching attempt counter.
        critique_feedback (str): Revision guidance from the previous attempt.
        last_error (str): Last error message when JSON/schema validation failed.
        payload (ATSCoachingPayload | None): Latest generated coaching payload.
        verdict (CritiqueVerdict | None): Latest quality critique verdict.
    """

    base_report: ATSCompatibilityReport
    target_offer: JobOffer | None
    max_retries: int
    attempt: int
    critique_feedback: str
    last_error: str
    payload: ATSCoachingPayload | None
    verdict: CritiqueVerdict | None


class CVDocumentReader:
    """Read text pages from a candidate PDF, TXT, or Markdown CV file."""

    def read_pages(self, cv_path: Path) -> list[str]:
        """Extract raw text per page from ``cv_path``.

        Args:
            cv_path: Filesystem path to the CV file (``.pdf``, ``.txt``, or ``.md``).

        Returns:
            List of raw page text strings (one entry per page).

        Raises:
            FileNotFoundError: If ``cv_path`` does not point to an existing file.
        """
        if not cv_path.is_file():
            raise FileNotFoundError(f"CV file not found: {cv_path}")

        if cv_path.suffix.lower() in {".txt", ".md"}:
            return [cv_path.read_text(encoding="utf-8")]

        reader = PdfReader(str(cv_path))
        return [(page.extract_text() or "") for page in reader.pages]


def _extract_offer_keywords(offer: JobOffer) -> list[str]:
    """Extract deduplicated ATS keywords from a target ``JobOffer``.

    Prioritizes explicit ``required_skills`` and curated tech terms. When fewer
    than 3 keywords are found (for example, non-tech or niche postings), falls
    back to dynamic extraction of acronyms, proper terms, and high-frequency
    domain words (capped at 12 keywords total).

    Args:
        offer: Target job posting supplying required skills and description.

    Returns:
        Order-preserving list of target ATS keywords (max 12 entries).
    """
    keywords: list[str] = []
    seen: set[str] = set()
    for skill in offer.required_skills:
        cleaned = skill.strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            keywords.append(cleaned)

    corpus = f"{offer.title} {offer.description}"
    for token in _OFFER_TECH_KEYWORDS:
        pattern = re.compile(rf"(?<!\w){re.escape(token)}(?!\w)", re.IGNORECASE)
        if pattern.search(corpus) and token.lower() not in seen:
            seen.add(token.lower())
            keywords.append(token)

    if len(keywords) < 3:
        counts: Counter[str] = Counter()
        display_form: dict[str, str] = {}
        is_special: dict[str, bool] = {}
        for match in _DYNAMIC_TOKEN_RE.finditer(corpus):
            raw_tok = match.group(0).strip(".-")
            low = raw_tok.lower()
            if len(raw_tok) < 2 or low in _DYNAMIC_STOPWORDS:
                continue
            has_upper_sig = (raw_tok.isupper() and len(raw_tok) >= 2) or (
                any(ch.isupper() for ch in raw_tok[1:]) and len(raw_tok) >= 3
            )
            if not has_upper_sig and len(raw_tok) < 4:
                continue
            counts[low] += 1
            display_form.setdefault(low, raw_tok)
            if has_upper_sig:
                is_special[low] = True

        ranked_dynamic = sorted(
            counts.keys(),
            key=lambda key: (1 if is_special.get(key) else 0, counts[key], len(key)),
            reverse=True,
        )
        for key in ranked_dynamic:
            if len(keywords) >= 12:
                break
            if key not in seen:
                seen.add(key)
                keywords.append(display_form[key])

    return keywords[:12]


def _detect_sections(raw_text: str) -> tuple[list[str], list[str]]:
    """Detect standard ATS sections using standalone headings when multi-line.

    When newlines are present, restricts checks to concise standalone heading
    lines (<= 50 characters, <= 5 words) so body sentences mentioning words like
    ``"experience"`` or ``"skills"`` do not create false positives. Falls back
    to word-boundary text search for single-line flattened text.

    Args:
        raw_text: Extracted CV text across all pages.

    Returns:
        Tuple of ``(detected_sections, missing_sections)``.
    """
    detected_sections: list[str] = []
    missing_sections: list[str] = []

    if "\n" in raw_text:
        candidate_lines: list[str] = []
        for line in raw_text.splitlines():
            cleaned = _HEADING_PREFIX_RE.sub("", line).strip().rstrip(":").strip()
            if not cleaned or len(cleaned) > 50 or len(cleaned.split()) > 5:
                continue
            candidate_lines.append(cleaned.lower())

        for section, aliases in _SECTION_PATTERNS.items():
            if any(
                any(re.search(rf"\b{re.escape(alias)}\b", line) for alias in aliases)
                for line in candidate_lines
            ):
                detected_sections.append(section)
            else:
                missing_sections.append(section)
        return detected_sections, missing_sections

    lowered = raw_text.lower()
    for section, aliases in _SECTION_PATTERNS.items():
        if any(re.search(rf"\b{re.escape(alias)}\b", lowered) for alias in aliases):
            detected_sections.append(section)
        else:
            missing_sections.append(section)
    return detected_sections, missing_sections


def _detect_layout_risks(raw_text: str) -> list[str]:
    """Identify text-level indicators of multi-column, table, or box layouts.

    Args:
        raw_text: Extracted CV text across all pages.

    Returns:
        List of concise human-readable layout risk descriptions.
    """
    risks: list[str] = []
    non_empty_lines = [line for line in raw_text.splitlines() if line.strip()]

    column_gap_lines = sum(1 for line in non_empty_lines if _COLUMN_GAP_RE.search(line))
    if column_gap_lines >= 4:
        risks.append(
            f"wide multi-column spacing detected on {column_gap_lines} line(s)"
        )

    pipe_table_lines = sum(1 for line in non_empty_lines if line.count("|") >= 2)
    if pipe_table_lines >= 3:
        risks.append(f"table-like pipe formatting on {pipe_table_lines} line(s)")

    if len(non_empty_lines) >= 15:
        short_fragments = 0
        for line in non_empty_lines:
            stripped = _HEADING_PREFIX_RE.sub("", line).strip().rstrip(":").strip()
            if not stripped or _BULLET_LINE_RE.match(line):
                continue
            words = stripped.split()
            if len(words) <= 2 and not any(
                re.search(rf"\b{re.escape(alias)}\b", stripped.lower())
                for aliases in _SECTION_PATTERNS.values()
                for alias in aliases
            ):
                short_fragments += 1
        if short_fragments / len(non_empty_lines) >= 0.45:
            risks.append(
                f"high line fragmentation ({short_fragments}/{len(non_empty_lines)} "
                "very short lines)"
            )

    if _BOX_DRAWING_RE.search(raw_text):
        risks.append("box-drawing characters detected")

    return risks


class DeterministicATSAuditor:
    """Perform objective ATS parseability, structure, and keyword checks."""

    def __init__(self, reader: CVDocumentReader | None = None) -> None:
        """Initialize the auditor with an optional ``CVDocumentReader``.

        Args:
            reader: Optional custom ``CVDocumentReader`` for testing.
        """
        self._reader = reader or CVDocumentReader()

    def audit(
        self,
        cv_path: Path,
        target_offer: JobOffer | None = None,
    ) -> ATSCompatibilityReport:
        """Audit ``cv_path`` for ATS compatibility and compute a 0-100% score.

        Args:
            cv_path: Path to the candidate's CV file.
            target_offer: Optional ``JobOffer`` enabling keyword match scoring.

        Returns:
            Deterministic ``ATSCompatibilityReport`` with score and fixes.
        """
        pages = self._reader.read_pages(cv_path)
        page_count = len(pages)
        raw_text = "\n".join(pages)
        words = _WORD_RE.findall(raw_text)
        word_count = len(words)

        checks: list[ATSCheckItem] = []
        recommendations: list[ATSRecommendation] = []

        # 1. Text Extractability & Length (25 pts)
        parse_score = 0
        if word_count < 30:
            parse_detail = (
                "Very little or no extractable text found (likely image/scanned PDF)."
            )
            recommendations.append(
                ATSRecommendation(
                    priority="high",
                    category="Parseability",
                    issue="CV PDF contains little or no machine-readable text.",
                    suggested_fix=(
                        "Export your CV as a text-based PDF (not a scanned image or "
                        "flattened Canva export) using a single-column layout."
                    ),
                )
            )
        else:
            parse_score = 15
            notes: list[str] = []
            if word_count >= 150:
                parse_score += 5
            else:
                notes.append("word count is under 150")
                recommendations.append(
                    ATSRecommendation(
                        priority="medium",
                        category="Parseability",
                        issue=f"CV has only {word_count} extractable words.",
                        suggested_fix=(
                            "Expand experience and project bullets to 250-700 words "
                            "with concrete tools and outcomes."
                        ),
                    )
                )

            if page_count <= 2:
                parse_score += 5
            else:
                notes.append(f"{page_count} pages (>2)")
                recommendations.append(
                    ATSRecommendation(
                        priority="low",
                        category="Length",
                        issue=f"CV spans {page_count} pages.",
                        suggested_fix=(
                            "Condense older roles to keep the CV to 1-2 pages."
                        ),
                    )
                )

            if "\ufffd" in raw_text:
                parse_score = max(0, parse_score - 5)
                notes.append("garbled encoding characters detected")
                recommendations.append(
                    ATSRecommendation(
                        priority="high",
                        category="Parseability",
                        issue="Garbled unicode replacement characters found in PDF.",
                        suggested_fix=(
                            "Replace custom icon fonts or ligatures with standard "
                            "system fonts (Arial, Calibri, Inter, or Helvetica)."
                        ),
                    )
                )

            layout_risks = _detect_layout_risks(raw_text)
            if layout_risks:
                parse_score = max(0, parse_score - 5)
                notes.append("; ".join(layout_risks))
                recommendations.append(
                    ATSRecommendation(
                        priority="high",
                        category="Layout & ATS Structure",
                        issue=(
                            "Potential ATS-breaking layout detected: "
                            + "; ".join(layout_risks)
                            + "."
                        ),
                        suggested_fix=(
                            "Switch to a clean single-column layout without tables, "
                            "sidebars, text boxes, or decorative borders."
                        ),
                    )
                )

            parse_detail = (
                f"Extracted {word_count} words across {page_count} page(s)."
                + (f" Notes: {', '.join(notes)}." if notes else "")
            )

        checks.append(
            ATSCheckItem(
                category="Text Extractability & Length",
                passed=parse_score >= 20,
                score_awarded=parse_score,
                max_score=25,
                detail=parse_detail,
            )
        )

        # 2. Contact Information (15 pts)
        has_email = bool(_EMAIL_RE.search(raw_text))
        has_phone = bool(_PHONE_RE.search(raw_text))
        has_profile_url = bool(_PROFILE_URL_RE.search(raw_text))
        contact_score = (
            (7 if has_email else 0)
            + (4 if has_phone else 0)
            + (4 if has_profile_url else 0)
        )
        missing_contact = [
            label
            for label, ok in (
                ("email", has_email),
                ("phone", has_phone),
                ("LinkedIn/GitHub URL", has_profile_url),
            )
            if not ok
        ]
        if missing_contact:
            recommendations.append(
                ATSRecommendation(
                    priority="high" if not has_email else "medium",
                    category="Contact Info",
                    issue=f"Missing {', '.join(missing_contact)} in extractable text.",
                    suggested_fix=(
                        "Place plain-text email, phone number, and LinkedIn/GitHub "
                        "URL in the top body (not inside an image or PDF header)."
                    ),
                )
            )
        checks.append(
            ATSCheckItem(
                category="Contact Information",
                passed=contact_score >= 11,
                score_awarded=contact_score,
                max_score=15,
                detail=(
                    "All core contact signals detected."
                    if not missing_contact
                    else f"Missing: {', '.join(missing_contact)}."
                ),
            )
        )

        # 3. Standard ATS Sections (25 pts)
        detected_sections, missing_sections = _detect_sections(raw_text)

        sections_score = len(detected_sections) * 5
        if missing_sections:
            recommendations.append(
                ATSRecommendation(
                    priority="high" if "Experience" in missing_sections else "medium",
                    category="Standard Sections",
                    issue=(
                        "Missing standard ATS section headings: "
                        + ", ".join(missing_sections)
                    ),
                    suggested_fix=(
                        "Add explicit standard headings (Summary, Experience, "
                        "Education, Skills, Projects) so ATS parsers map sections."
                    ),
                )
            )
        checks.append(
            ATSCheckItem(
                category="Standard ATS Sections",
                passed=sections_score >= 20,
                score_awarded=sections_score,
                max_score=25,
                detail=(
                    f"Detected {len(detected_sections)}/5 sections: "
                    + (", ".join(detected_sections) or "none")
                ),
            )
        )

        # 4. Formatting & Impact Signals (15 pts)
        has_bullets = bool(_BULLET_LINE_RE.search(raw_text))
        has_dates = len(_DATE_RANGE_RE.findall(raw_text)) >= 2
        has_metrics = bool(_METRIC_RE.search(raw_text))
        format_score = (
            (5 if has_bullets else 0)
            + (5 if has_dates else 0)
            + (5 if has_metrics else 0)
        )
        missing_formatting = [
            label
            for label, ok in (
                ("bullet points", has_bullets),
                ("clear YYYY date ranges", has_dates),
                ("quantified metrics (%, +, numbers)", has_metrics),
            )
            if not ok
        ]
        if missing_formatting:
            recommendations.append(
                ATSRecommendation(
                    priority="medium",
                    category="Formatting & Impact",
                    issue=f"Missing {', '.join(missing_formatting)}.",
                    suggested_fix=(
                        "Use standard hyphen/bullet lists with YYYY-YYYY dates and "
                        "quantify achievements (e.g., 'Reduced latency by 35%')."
                    ),
                )
            )
        checks.append(
            ATSCheckItem(
                category="Formatting & Impact Signals",
                passed=format_score >= 10,
                score_awarded=format_score,
                max_score=15,
                detail=(
                    "Structured bullets, dates, and metrics detected."
                    if not missing_formatting
                    else f"Missing: {', '.join(missing_formatting)}."
                ),
            )
        )

        structural_awarded = parse_score + contact_score + sections_score + format_score

        # 5. Optional Target Offer Keyword Match (20 pts)
        matched_keywords: list[str] = []
        missing_keywords: list[str] = []
        keyword_match_percent: int | None = None

        if target_offer is not None:
            target_keywords = _extract_offer_keywords(target_offer)
            if target_keywords:
                for kw in target_keywords:
                    if matches_any_synonym(raw_text, kw):
                        matched_keywords.append(kw)
                    else:
                        missing_keywords.append(kw)

                keyword_match_percent = round(
                    100 * len(matched_keywords) / len(target_keywords)
                )
                keyword_score = round(20 * len(matched_keywords) / len(target_keywords))

                if missing_keywords:
                    recommendations.append(
                        ATSRecommendation(
                            priority="high" if keyword_match_percent < 60 else "medium",
                            category="Target Keywords",
                            issue=(
                                f"Missing {len(missing_keywords)} target offer "
                                "keywords: " + ", ".join(missing_keywords[:8])
                            ),
                            suggested_fix=(
                                "Incorporate relevant missing keywords naturally into "
                                "your Skills section and project/experience bullets "
                                "where true."
                            ),
                        )
                    )
                checks.append(
                    ATSCheckItem(
                        category="Target Offer Keyword Match",
                        passed=keyword_match_percent >= 60,
                        score_awarded=keyword_score,
                        max_score=20,
                        detail=(
                            f"Matched {len(matched_keywords)}/{len(target_keywords)} "
                            f"target keywords ({keyword_match_percent}%)."
                        ),
                    )
                )
                ats_score_percent = min(100, structural_awarded + keyword_score)
            else:
                ats_score_percent = min(100, round(100 * structural_awarded / 80))
        else:
            ats_score_percent = min(100, round(100 * structural_awarded / 80))

        summary = (
            f"ATS compatibility score is {ats_score_percent}% "
            f"({len(detected_sections)}/5 standard sections, {word_count} words"
            + (
                f", {keyword_match_percent}% target keyword match)."
                if keyword_match_percent is not None
                else ")."
            )
        )
        return ATSCompatibilityReport(
            source_file=str(cv_path),
            ats_score_percent=ats_score_percent,
            keyword_match_percent=keyword_match_percent,
            page_count=page_count,
            word_count=word_count,
            detected_sections=detected_sections,
            missing_sections=missing_sections,
            matched_keywords=matched_keywords,
            missing_keywords=missing_keywords,
            checks=checks,
            recommendations=recommendations,
            executive_summary=summary,
        )


class ATSCoachingCritic:
    """Validate LLM-generated ATS recommendations for specificity and placeholders."""

    def evaluate(self, payload: ATSCoachingPayload) -> CritiqueVerdict:
        """Inspect an ``ATSCoachingPayload`` and return a quality verdict.

        Args:
            payload: Candidate LLM coaching payload to validate.

        Returns:
            A ``CritiqueVerdict`` indicating pass/fail status and retry feedback.
        """
        issues: list[str] = []
        blobs = [
            payload.executive_summary,
            *[rec.issue for rec in payload.recommendations],
            *[rec.suggested_fix for rec in payload.recommendations],
        ]
        combined = "\n".join(blobs).lower()
        found = [token for token in _PLACEHOLDER_TOKENS if token in combined]
        if found:
            issues.append("Remove template placeholders: " + ", ".join(found))

        if len(payload.executive_summary.strip()) < 25:
            issues.append(
                "executive_summary is too brief (< 25 chars); explain top ATS risks."
            )

        if not payload.recommendations:
            issues.append("Provide at least 1 actionable ATSRecommendation entry.")

        if issues:
            feedback = "Revise the ATS coaching payload to resolve: " + " | ".join(
                issues
            )
            return CritiqueVerdict(passed=False, issues=issues, feedback=feedback)

        return CritiqueVerdict(
            passed=True,
            issues=[],
            feedback="Passed specificity, placeholder, and actionability checks.",
        )


def _generate_coaching_payload(
    llm_client: SupportsJsonCompletion,
    system_prompt: str,
    user_prompt: str,
) -> ATSCoachingPayload:
    """Invoke ``structured_invoke`` when available, falling back to JSON mode.

    Args:
        llm_client: Active LLM client implementing ``SupportsJsonCompletion``.
        system_prompt: System instructions constraining role and JSON output.
        user_prompt: Serialized deterministic audit and optional job offer.

    Returns:
        Validated ``ATSCoachingPayload`` instance.

    Raises:
        LLMClientError: If the model output violates ``ATSCoachingPayload``.
    """
    structured_fn = getattr(llm_client, "structured_invoke", None)
    if callable(structured_fn):
        return structured_fn(ATSCoachingPayload, system_prompt, user_prompt)

    raw_json = llm_client.complete_json(system_prompt, user_prompt)
    try:
        return ATSCoachingPayload.model_validate_json(raw_json)
    except ValidationError as exc:
        raise LLMClientError(
            f"LLM output did not match ATSCoachingPayload schema: {exc}"
        ) from exc


class ATSCompatibilityChecker:
    """Audit CV ATS compatibility with optional LangGraph self-critique coaching."""

    def __init__(
        self,
        auditor: DeterministicATSAuditor | None = None,
        llm_client: SupportsJsonCompletion | None = None,
        critic: ATSCoachingCritic | None = None,
    ) -> None:
        """Initialize the checker with injected auditor, LLM, and critic.

        Args:
            auditor: Optional ``DeterministicATSAuditor`` override.
            llm_client: Optional ``SupportsJsonCompletion`` for coaching fixes.
            critic: Optional ``ATSCoachingCritic`` validator.
        """
        self._auditor = auditor or DeterministicATSAuditor()
        self._llm_client = llm_client
        self._critic = critic or ATSCoachingCritic()
        self._graph = self._compile_graph()

    def build_prompts(
        self,
        base_report: ATSCompatibilityReport,
        target_offer: JobOffer | None,
    ) -> tuple[str, str]:
        """Construct prompts to turn ATS audit findings into concrete CV edits.

        Args:
            base_report: Deterministic ``ATSCompatibilityReport`` baseline.
            target_offer: Optional target job offer for keyword tailoring.

        Returns:
            A ``(system_prompt, user_prompt)`` tuple for the LLM client.
        """
        system_prompt = (
            "You are an expert ATS (Applicant Tracking System) recruiter and "
            "resume formatter. Based strictly on the deterministic audit below, "
            "provide concrete, prioritized fixes to raise the candidate's ATS "
            "compatibility percentage without inventing fake experience. Never leave "
            "placeholders like [Your Name] or [Skill]. Respond ONLY with a valid "
            "JSON object containing these exact keys: "
            '"executive_summary" (2-3 concise sentences >= 25 characters), and '
            '"recommendations" (non-empty list of objects with "priority" '
            '["high"|"medium"|"low"], "category", "issue", and "suggested_fix").'
        )
        user_payload: dict[str, object] = {
            "ats_audit": base_report.model_dump(),
            "target_offer": target_offer.model_dump() if target_offer else None,
        }
        user_prompt = (
            "Generate concrete ATS optimization fixes from this audit JSON:\n"
            f"{json.dumps(user_payload, indent=2)}"
        )
        return system_prompt, user_prompt

    def _compile_graph(self) -> Any:
        """Compile the ``generate_coaching -> critique_coaching`` LangGraph subgraph.

        Returns:
            Compiled LangGraph ``StateGraph`` handling self-critique retries.
        """

        def generate_coaching(state: ATSCoachingState) -> dict[str, object]:
            """Generate ATS improvement coaching and capture schema errors for retry.

            Args:
                state: Current ``ATSCoachingState`` for one coaching run.

            Returns:
                Partial state update with ``attempt``, ``payload``, and errors.

            Raises:
                LLMClientError: If no LLM client is set or all retries fail.
            """
            if self._llm_client is None:
                raise LLMClientError("LLM client is required for ATS coaching.")

            attempt = state.get("attempt", 0) + 1
            max_retries = max(1, state.get("max_retries", 2))
            system_prompt, user_prompt = self.build_prompts(
                state["base_report"],
                state["target_offer"],
            )
            feedback = state.get("critique_feedback", "").strip()
            if feedback:
                user_prompt = (
                    f"{user_prompt}\n\n"
                    f"Revision feedback from previous attempt ({attempt - 1}):\n"
                    f"{feedback}\n"
                    "Fix every issue above and return strictly valid JSON."
                )

            try:
                payload = _generate_coaching_payload(
                    self._llm_client,
                    system_prompt,
                    user_prompt,
                )
            except LLMClientError as exc:
                if attempt >= max_retries:
                    raise
                return {
                    "attempt": attempt,
                    "payload": None,
                    "last_error": str(exc),
                    "critique_feedback": (
                        f"Previous attempt failed JSON/schema validation: {exc}. "
                        "Return strictly valid JSON with all required keys."
                    ),
                }

            return {
                "attempt": attempt,
                "payload": payload,
                "last_error": "",
            }

        def critique_coaching(state: ATSCoachingState) -> dict[str, object]:
            """Validate generated ATS recommendations via ``ATSCoachingCritic``.

            Args:
                state: Current ``ATSCoachingState`` after ``generate_coaching``.

            Returns:
                Partial state update with ``verdict`` and ``critique_feedback``.
            """
            payload = state.get("payload")
            if payload is None:
                error_msg = state.get("last_error") or "ATS coaching failed."
                verdict = CritiqueVerdict(
                    passed=False,
                    issues=[error_msg],
                    feedback=state.get("critique_feedback", error_msg),
                )
                return {
                    "verdict": verdict,
                    "critique_feedback": verdict.feedback,
                }

            verdict = self._critic.evaluate(payload)
            return {
                "verdict": verdict,
                "critique_feedback": verdict.feedback,
            }

        def route_after_critique(state: ATSCoachingState) -> str:
            """Route to retry or finish based on verdict and retry budget.

            Args:
                state: Current ``ATSCoachingState`` after ``critique_coaching``.

            Returns:
                ``"retry"`` when critique failed with remaining retries, else
                ``"done"``.
            """
            verdict = state.get("verdict")
            attempt = state.get("attempt", 1)
            max_retries = max(1, state.get("max_retries", 2))
            if verdict is not None and not verdict.passed and attempt < max_retries:
                return "retry"
            return "done"

        builder = StateGraph(ATSCoachingState)
        builder.add_node("generate_coaching", generate_coaching)
        builder.add_node("critique_coaching", critique_coaching)

        builder.add_edge(START, "generate_coaching")
        builder.add_edge("generate_coaching", "critique_coaching")
        builder.add_conditional_edges(
            "critique_coaching",
            route_after_critique,
            {
                "retry": "generate_coaching",
                "done": END,
            },
        )
        return builder.compile()

    def check_cv(
        self,
        cv_path: Path,
        target_offer: JobOffer | None = None,
        use_llm: bool = True,
        max_retries: int = 2,
    ) -> ATSCompatibilityReport:
        """Audit CV ATS compatibility and optionally enrich fixes via LangGraph.

        Args:
            cv_path: Filesystem path to the candidate's CV file.
            target_offer: Optional ``JobOffer`` for keyword alignment scoring.
            use_llm: When ``True`` and an LLM client is available, run coaching.
            max_retries: Maximum coaching retry attempts (default: ``2``).

        Returns:
            Validated ``ATSCompatibilityReport`` with score % and fixes.
        """
        base_report = self._auditor.audit(cv_path, target_offer=target_offer)
        if not use_llm or self._llm_client is None or base_report.word_count < 30:
            return base_report

        final_state = self._graph.invoke(
            {
                "base_report": base_report,
                "target_offer": target_offer,
                "max_retries": max(1, max_retries),
                "attempt": 0,
                "critique_feedback": "",
                "last_error": "",
                "payload": None,
                "verdict": None,
            }
        )
        payload: ATSCoachingPayload | None = final_state.get("payload")
        if payload is None:
            return base_report

        verdict: CritiqueVerdict | None = final_state.get("verdict")
        merged_recs = list(payload.recommendations)
        seen_issues = {rec.issue.strip().lower() for rec in merged_recs}
        for det_rec in base_report.recommendations:
            if det_rec.issue.strip().lower() not in seen_issues:
                merged_recs.append(det_rec)

        return base_report.model_copy(
            update={
                "executive_summary": payload.executive_summary,
                "recommendations": merged_recs,
                "used_llm_coaching": True,
                "critique_notes": verdict.feedback if verdict else "",
                "analysis_attempts": final_state.get("attempt", 1),
            }
        )

    def render_mermaid(self) -> str:
        """Render the ATS coaching self-critique subgraph as Mermaid.

        Returns:
            Mermaid flowchart definition string.
        """
        return str(self._graph.get_graph().draw_mermaid())
