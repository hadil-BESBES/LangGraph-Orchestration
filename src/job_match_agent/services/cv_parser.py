"""PDF CV text extraction and AI-powered CandidateProfile JSON generation."""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

from pydantic import ValidationError
from pypdf import PdfReader

from job_match_agent.models import CandidateProfile, ExperienceEntry
from job_match_agent.services.llm_client import LLMClientError, SupportsJsonCompletion

_HORIZONTAL_WS_RE = re.compile(r"[ \t]+")
_CONTRACT_CONTEXT_RE = re.compile(
    r"(?:recherche|cherch\w*|seeking|looking for|contrat\s*:?|"
    r"contract\s*:?|objectif\s*:?|disponible[^.\n]{0,30})([^.\n]{0,80})",
    re.IGNORECASE,
)
_CONTRACT_TOKEN_RE = re.compile(
    r"\b(CDI|CDD|Stage|Alternance|Apprentissage|Freelance|Full[- ]time|"
    r"Part[- ]time|Internship|Apprenticeship|PhD|Th[èe]se|Doctorat)\b",
    re.IGNORECASE,
)
_CDI_CDD_RE = re.compile(r"\b(CDI|CDD)\b", re.IGNORECASE)

_CANONICAL_CONTRACTS = {
    "cdi": "CDI",
    "cdd": "CDD",
    "stage": "Stage",
    "alternance": "Alternance",
    "apprentissage": "Apprenticeship",
    "freelance": "Freelance",
    "full-time": "Full-time",
    "full time": "Full-time",
    "part-time": "Part-time",
    "part time": "Part-time",
    "internship": "Internship",
    "apprenticeship": "Apprenticeship",
    "phd": "PhD",
    "thèse": "PhD",
    "these": "PhD",
    "doctorat": "PhD",
}

_CANONICAL_WORK_MODES = {
    "remote": "Remote",
    "full remote": "Remote",
    "télétravail": "Remote",
    "teletravail": "Remote",
    "hybrid": "Hybrid",
    "hybride": "Hybrid",
    "on-site": "On-site",
    "onsite": "On-site",
    "on site": "On-site",
    "présentiel": "On-site",
    "presentiel": "On-site",
    "sur site": "On-site",
}

_WORK_MODE_TOKEN_RE = re.compile(
    r"\b(t[ée]l[ée]travail|full[- ]remote|remote|hybride|hybrid|"
    r"pr[ée]sentiel|sur[- ]site|on[- ]site|onsite)\b",
    re.IGNORECASE,
)

_FRENCH_CV_MARKER_RE = re.compile(
    r"\b(exp[ée]riences?|formation|comp[ée]tences?|recherche|t[ée]l[ée]travail|"
    r"mobilit[ée]|alternance|apprentissage|th[èe]se|doctorat|fran[çc]ais|"
    r"aujourd['’]hui|en\s+cours|langues?)\b",
    re.IGNORECASE,
)

_EXPERIENCE_HEADER_RE = re.compile(
    r"\b(professional\s+experience|work\s+experience|work\s+history|"
    r"exp[ée]riences?\s+professionnelles?|parcours\s+professionnel|"
    r"exp[ée]riences?)\b",
    re.IGNORECASE,
)

_NON_EXPERIENCE_HEADER_RE = re.compile(
    r"\b(education|formation|dipl[ôo]mes?|academic\s+background|"
    r"skills|comp[ée]tences?|languages|langues?|projects|projets?|"
    r"certifications?|interests|centres?\s+d['’]int[ée]r[êe]t|hobbies|loisirs)\b",
    re.IGNORECASE,
)

_EXPERIENCE_HEADING_LINE_RE = re.compile(
    r"^\s*(?:[#*•▪●\-–—]+\s*)?"
    r"(?:professional\s+experience|work\s+experience|work\s+history|"
    r"exp[ée]riences?\s+professionnelles?|parcours\s+professionnel|"
    r"exp[ée]riences?)\s*:?\s*$",
    re.IGNORECASE,
)

_NON_EXPERIENCE_HEADING_LINE_RE = re.compile(
    r"^\s*(?:[#*•▪●\-–—]+\s*)?"
    r"(?:education|formation|dipl[ôo]mes?|academic\s+background|"
    r"skills|technical\s+skills|comp[ée]tences?(?:\s+techniques?)?|"
    r"languages|langues?|projects|projets?|certifications?|"
    r"interests|centres?\s+d['’]int[ée]r[êe]t|hobbies|loisirs|"
    r"summary|profile|profil|objectif|objective|references|r[ée]f[ée]rences?)"
    r"\s*:?\s*$",
    re.IGNORECASE,
)

_MONTH_NAME_MAP: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "janv": 1,
    "janvier": 1,
    "feb": 2,
    "february": 2,
    "fev": 2,
    "fév": 2,
    "fevr": 2,
    "févr": 2,
    "fevrier": 2,
    "février": 2,
    "mar": 3,
    "march": 3,
    "mars": 3,
    "apr": 4,
    "april": 4,
    "avr": 4,
    "avril": 4,
    "may": 5,
    "mai": 5,
    "jun": 6,
    "june": 6,
    "juin": 6,
    "jul": 7,
    "july": 7,
    "juil": 7,
    "juillet": 7,
    "aug": 8,
    "august": 8,
    "aout": 8,
    "août": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "septembre": 9,
    "oct": 10,
    "october": 10,
    "octobre": 10,
    "nov": 11,
    "november": 11,
    "novembre": 11,
    "dec": 12,
    "december": 12,
    "déc": 12,
    "decembre": 12,
    "décembre": 12,
}

_MONTH_NAME_PATTERN = (
    r"(?:janvier|january|janv|jan|f[ée]vrier|february|f[ée]vr|f[ée]v|feb|"
    r"march|mars|mar|april|avril|avr|apr|may|mai|june|juin|jun|"
    r"juillet|july|juil|jul|august|ao[ûu]t|aug|septembre|september|sept|sep|"
    r"octobre|october|oct|novembre|november|nov|d[ée]cembre|december|d[ée]c|dec)\.?"
)
_SINGLE_DATE_PATTERN = (
    rf"(?:{_MONTH_NAME_PATTERN}\s+(?:19|20)\d{{2}}"
    rf"|(?:19|20)\d{{2}}[/\-](?:0?[1-9]|1[0-2])(?!\d)"
    rf"|(?:0?[1-9]|1[0-2])[/\-](?:19|20)\d{{2}}"
    rf"|(?:19|20)\d{{2}}(?!\d))"
)
_PRESENT_TOKEN_RE = (
    r"(?:present|pr[ée]sent|aujourd['’]hui|actuel(?:le)?|en\s+cours|now)"
)
_DATE_RANGE_RE = re.compile(
    rf"(?P<start>{_SINGLE_DATE_PATTERN})\s*"
    rf"(?:[–—\-]|\bto\b|\bau\b|\bà\b)\s*"
    rf"(?P<end>{_PRESENT_TOKEN_RE}|{_SINGLE_DATE_PATTERN})",
    re.IGNORECASE,
)
_SINCE_YEAR_RE = re.compile(
    rf"\b(?:depuis|since)\s+(?P<start>{_SINGLE_DATE_PATTERN})\b",
    re.IGNORECASE,
)
_TEXT_MONTH_DATE_RE = re.compile(
    rf"^(?P<mname>{_MONTH_NAME_PATTERN})\s+(?P<year>(?:19|20)\d{{2}})$",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"^(?P<year>(?:19|20)\d{2})[/\-](?P<month>0?[1-9]|1[0-2])$")
_NUM_MONTH_DATE_RE = re.compile(
    r"^(?P<month>0?[1-9]|1[0-2])[/\-](?P<year>(?:19|20)\d{2})$"
)
_YEAR_ONLY_RE = re.compile(r"^(?P<year>(?:19|20)\d{2})$")
_PRESENT_FULL_RE = re.compile(rf"^{_PRESENT_TOKEN_RE}$", re.IGNORECASE)


def _canonicalize_contract(raw_value: str) -> str:
    """Normalize known contract names such as CDI, CDD, and PhD.

    Args:
        raw_value: Raw contract string extracted from text or LLM output.

    Returns:
        Canonicalized contract label when recognized, otherwise stripped text.
    """
    cleaned = raw_value.strip()
    return _CANONICAL_CONTRACTS.get(cleaned.lower(), cleaned)


def normalize_contract_types(items: list[str]) -> list[str]:
    """Normalize and deduplicate contract/track labels.

    Args:
        items: Raw contract or academic-track labels.

    Returns:
        Ordered, case-insensitively deduplicated canonical contract labels.
    """
    normalized = [_canonicalize_contract(item) for item in items if item.strip()]
    return _merge_unique([], normalized)


def normalize_work_modes(items: list[str]) -> list[str]:
    """Normalize bilingual work-mode labels to Remote, Hybrid, or On-site.

    Args:
        items: Raw work-mode strings in English or French.

    Returns:
        Ordered, case-insensitively deduplicated canonical work-mode labels.
    """
    normalized: list[str] = []
    for item in items:
        cleaned = item.strip()
        if not cleaned:
            continue
        normalized.append(_CANONICAL_WORK_MODES.get(cleaned.lower(), cleaned))
    return _merge_unique([], normalized)


def _detect_french_cv(cv_text: str) -> bool:
    """Return True when extracted CV text contains strong French markers.

    Args:
        cv_text: Plain text extracted from the candidate CV.

    Returns:
        ``True`` if French resume vocabulary is detected, else ``False``.
    """
    matches = _FRENCH_CV_MARKER_RE.findall(cv_text)
    return len({match.lower() for match in matches}) >= 2


def _parse_month(month_token: str | None, default: int) -> int:
    """Parse a numeric or EN/FR text month name into an integer in ``[1, 12]``.

    Args:
        month_token: Raw month string (for example, ``"09"``, ``"Sep."``, or
            ``"Septembre"``).
        default: Fallback month integer when ``month_token`` is missing/unknown.

    Returns:
        Month number from ``1`` to ``12``.
    """
    if not month_token:
        return default
    cleaned = month_token.strip().rstrip(".").lower()
    if cleaned.isdigit():
        num = int(cleaned)
        if 1 <= num <= 12:
            return num
    return _MONTH_NAME_MAP.get(cleaned, default)


def _parse_date_token(
    raw_token: str,
    default_month: int,
    ref_month: int,
) -> int | None:
    """Convert a single date string or present marker to absolute month index.

    Args:
        raw_token: Date expression (``YYYY-MM``, ``MM/YYYY``, ``Jan 2023``,
            ``YYYY``, or ``Present`` / ``Aujourd'hui``).
        default_month: Month assumed for bare year values (``1`` or ``12``).
        ref_month: Absolute month index representing the reference date.

    Returns:
        Absolute month integer (``year * 12 + month``), or ``None`` if invalid.
    """
    cleaned = raw_token.strip()
    if not cleaned:
        return None
    if _PRESENT_FULL_RE.match(cleaned):
        return ref_month
    match = _TEXT_MONTH_DATE_RE.match(cleaned)
    if match:
        return int(match.group("year")) * 12 + _parse_month(
            match.group("mname"), default_month
        )
    match = _ISO_DATE_RE.match(cleaned)
    if match:
        return int(match.group("year")) * 12 + int(match.group("month"))
    match = _NUM_MONTH_DATE_RE.match(cleaned)
    if match:
        return int(match.group("year")) * 12 + int(match.group("month"))
    match = _YEAR_ONLY_RE.match(cleaned)
    if match:
        return int(match.group("year")) * 12 + default_month
    return None


def _merge_and_sum_years(intervals: list[tuple[int, int]]) -> int:
    """Merge overlapping absolute-month intervals and convert total to years.

    Args:
        intervals: Non-empty list of ``(start_month, end_month)`` pairs.

    Returns:
        Rounded integer years of experience clamped to ``[0, 60]``.
    """
    if not intervals:
        return 0
    ordered = sorted(intervals)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start_abs, end_abs in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start_abs <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end_abs))
        else:
            merged.append((start_abs, end_abs))
    total_months = sum(max(1, end_abs - start_abs) for start_abs, end_abs in merged)
    return max(0, min(60, round(total_months / 12)))


def _extract_experience_segment(cv_text: str) -> str:
    """Slice only the Experience section from extracted CV text.

    Prefers line-based standalone heading matching when newlines are present so
    bullet sentences mentioning words like ``"projects"`` or ``"skills"`` do
    not truncate remaining work history. Falls back to inline header matching
    for flattened single-line text.

    Args:
        cv_text: Extracted CV text (multi-line or single-line).

    Returns:
        Substring spanning the Experience section, or ``""`` when no header is
        found so Education dates are never miscounted.
    """
    if "\n" in cv_text:
        lines = cv_text.splitlines()
        capturing = False
        captured: list[str] = []
        for line in lines:
            if not capturing:
                if _EXPERIENCE_HEADING_LINE_RE.match(line):
                    capturing = True
                continue
            if _NON_EXPERIENCE_HEADING_LINE_RE.match(line):
                break
            captured.append(line)
        if capturing:
            return "\n".join(captured)

    start_match = _EXPERIENCE_HEADER_RE.search(cv_text)
    if start_match is None:
        return ""
    remainder = cv_text[start_match.end() :]
    end_match = _NON_EXPERIENCE_HEADER_RE.search(remainder)
    return remainder[: end_match.start()] if end_match is not None else remainder


def _estimate_years_from_dates(cv_text: str, today: date | None = None) -> int:
    """Estimate total years of experience from date ranges in the Experience section.

    Supports numeric (``01/2022 - 12/2023``), ISO (``2022-01 - Present``),
    EN/FR text-month (``Septembre 2021 - Août 2023``, ``Jan 2023 - Present``),
    bare year ranges, and ``Depuis`` / ``Since`` phrases.

    Args:
        cv_text: Plain text extracted from the candidate CV.
        today: Optional reference date for open-ended ranges (defaults to today).

    Returns:
        Rounded integer years of experience clamped to ``[0, 60]``, or ``0`` if
        no Experience section or date ranges are detected.
    """
    segment = _extract_experience_segment(cv_text)
    if not segment:
        return 0

    ref = today or date.today()
    ref_month = ref.year * 12 + ref.month
    intervals: list[tuple[int, int]] = []

    for match in _DATE_RANGE_RE.finditer(segment):
        start_abs = _parse_date_token(match.group("start"), 1, ref_month)
        end_abs = _parse_date_token(match.group("end"), 12, ref_month)
        if (
            start_abs is not None
            and end_abs is not None
            and start_abs <= end_abs <= ref_month + 12
        ):
            intervals.append((start_abs, min(end_abs, ref_month)))

    for match in _SINCE_YEAR_RE.finditer(segment):
        start_abs = _parse_date_token(match.group("start"), 1, ref_month)
        if start_abs is not None and start_abs <= ref_month:
            intervals.append((start_abs, ref_month))

    return _merge_and_sum_years(intervals)


def _estimate_years_from_entries(
    experiences: list[ExperienceEntry],
    today: date | None = None,
) -> int:
    """Estimate total years of experience from structured ``ExperienceEntry`` dates.

    Args:
        experiences: Structured work history entries extracted by the LLM.
        today: Optional reference date for ongoing roles (defaults to today).

    Returns:
        Rounded integer years of experience clamped to ``[0, 60]``, or ``0`` if
        no parseable date intervals exist.
    """
    ref = today or date.today()
    ref_month = ref.year * 12 + ref.month
    intervals: list[tuple[int, int]] = []
    for entry in experiences:
        start_abs = _parse_date_token(entry.start_date, 1, ref_month)
        end_raw = entry.end_date.strip()
        end_abs = (
            ref_month if not end_raw else _parse_date_token(end_raw, 12, ref_month)
        )
        if (
            start_abs is not None
            and end_abs is not None
            and start_abs <= end_abs <= ref_month + 12
        ):
            intervals.append((start_abs, min(end_abs, ref_month)))
    return _merge_and_sum_years(intervals)


def format_profile_highlights(
    profile: CandidateProfile,
    saved_to: str | None = None,
) -> str:
    """Format a concise human-readable CandidateProfile highlights block.

    Args:
        profile: Validated ``CandidateProfile`` to summarize.
        saved_to: Optional filesystem path where the profile JSON is persisted.

    Returns:
        Multi-line bullet summary of key candidate profile highlights.
    """
    roles = profile.target_roles or [profile.title]
    top_skills = profile.skills[:8]
    skills_text = ", ".join(top_skills)
    extra_skills = len(profile.skills) - len(top_skills)
    if extra_skills > 0:
        skills_text = f"{skills_text} (+{extra_skills} more)"

    lines = [
        "CandidateProfile Highlights:",
        f"- Full Name: {profile.name}",
        f"- Target Roles: {', '.join(roles)}",
        (
            "- Looking For (Contracts / Track): "
            f"{', '.join(profile.contract_types) or 'Not specified'}"
        ),
        f"- Seniority Level: {profile.experience_level}",
        f"- Years of Experience: {profile.years_experience}",
        (
            "- Target Locations: "
            f"{', '.join(profile.preferred_locations) or 'Not specified'}"
        ),
        f"- Mobility: {profile.mobility or 'Not specified'}",
        f"- Work Modes: {', '.join(profile.work_modes) or 'Not specified'}",
        f"- Top Skills: {skills_text}",
        f"- Languages: {', '.join(profile.languages) or 'Not specified'}",
    ]
    if profile.experiences:
        latest = profile.experiences[0]
        latest_label = (
            f"{latest.role} @ {latest.company}" if latest.company else latest.role
        )
        lines.append(
            f"- Experience History: {len(profile.experiences)} role(s) "
            f"(latest: {latest_label})"
        )
    if profile.education:
        edu_labels = [
            (
                f"{entry.degree} ({entry.institution})"
                if entry.institution
                else entry.degree
            )
            for entry in profile.education[:2]
        ]
        lines.append(f"- Education: {', '.join(edu_labels)}")
    if profile.certifications:
        lines.append(f"- Certifications: {', '.join(profile.certifications)}")
    if saved_to:
        lines.append(f"- Saved Profile: {saved_to}")
    return "\n".join(lines)


def _merge_unique(existing: list[str], additions: list[str]) -> list[str]:
    """Merge lists preserving order and deduplicating case-insensitively.

    Args:
        existing: Primary list whose order takes precedence.
        additions: Additional items to append if not already present.

    Returns:
        Deduplicated list of non-empty stripped strings.
    """
    merged: list[str] = []
    seen: set[str] = set()
    for item in existing + additions:
        cleaned = item.strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            merged.append(cleaned)
    return merged


class PdfTextExtractor:
    """Extract clean plain text from a candidate's PDF CV."""

    def extract_text(self, pdf_path: Path) -> str:
        """Read all pages from pdf_path and return normalized text.

        Args:
            pdf_path: Filesystem path to the candidate PDF resume.

        Returns:
            Whitespace-normalized plain text extracted from all pages.

        Raises:
            FileNotFoundError: If ``pdf_path`` does not point to an existing file.
            ValueError: If no extractable text is found across the PDF pages.
        """
        if not pdf_path.is_file():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        reader = PdfReader(str(pdf_path))
        cleaned_lines: list[str] = []
        for page in reader.pages:
            raw_page = page.extract_text() or ""
            for line in raw_page.splitlines():
                normalized = _HORIZONTAL_WS_RE.sub(" ", line).strip()
                if normalized:
                    cleaned_lines.append(normalized)
        combined = "\n".join(cleaned_lines).strip()
        if not combined:
            raise ValueError(f"No extractable text found in PDF: {pdf_path}")
        return combined


class CVProfileParser:
    """Parse raw CV text or a PDF file into a validated CandidateProfile."""

    def __init__(
        self,
        llm_client: SupportsJsonCompletion,
        text_extractor: PdfTextExtractor | None = None,
    ) -> None:
        """Initialize the parser with an OpenAI-compatible LLM client.

        Args:
            llm_client: Client implementing JSON completion for CV extraction.
            text_extractor: Optional PDF text extractor override for testing.
        """
        self._llm_client = llm_client
        self._text_extractor = text_extractor or PdfTextExtractor()

    def build_prompts(self, cv_text: str) -> tuple[str, str]:
        """Construct system and user prompts for structured CV extraction.

        Args:
            cv_text: Plain text extracted from the candidate's CV.

        Returns:
            A ``(system_prompt, user_prompt)`` tuple for the LLM client.
        """
        today_str = date.today().strftime("%Y-%m")
        system_prompt = (
            "You are an expert bilingual (English/French) technical recruiter "
            f"and resume parser. Today's date is {today_str}.\n\n"
            "Language & translation rules:\n"
            "- The CV may be written in English, French, or both.\n"
            '- Translate and normalize "title", "target_roles", '
            '"experience_level", "skills", "domains", "work_modes", and '
            '"summary" into clear canonical English so international job-board '
            "matching works accurately.\n"
            "- Do NOT translate proper place names (for example, keep Paris, "
            'Lyon, Île-de-France) in "preferred_locations" or "mobility".\n'
            '- If the CV is in French, ensure "French" is included in '
            '"languages".\n'
            '- Normalize "work_modes" to "Remote", "Hybrid", or "On-site" '
            '(e.g. "Télétravail" -> "Remote", "Hybride" -> "Hybrid", '
            '"Présentiel" -> "On-site").\n'
            '- Keep recognized contract/track tokens normalized: "CDI", "CDD", '
            '"Stage", "Alternance", "Internship", "Apprenticeship", "PhD", '
            '"Freelance", "Full-time", "Part-time" '
            '(e.g. "Thèse"/"Doctorat" -> "PhD", '
            '"Apprentissage" -> "Apprenticeship").\n\n'
            "Years of experience rule:\n"
            "- If total years of experience is explicitly stated in the CV, "
            "extract that integer.\n"
            "- Otherwise, calculate it by summing non-overlapping professional "
            "experience date ranges (count full-time, freelance, and alternance "
            "roles; count internships only if no other professional roles exist), "
            f'using {today_str} for "Present"/"Aujourd\'hui"/"Actuel"/'
            '"En cours", excluding education/school dates, and rounding to the '
            "nearest integer (0-60).\n\n"
            "Respond ONLY with a valid JSON object matching these exact keys: "
            '"name" (non-empty string), '
            '"title" (string, primary job title in English), '
            '"target_roles" (list of 1-5 target/researched job titles in '
            'English, e.g. ["AI Engineer", "Backend Developer"]), '
            '"experience_level" (one of "Intern", "Junior", "Mid-Level", '
            '"Senior", "Lead"), '
            '"years_experience" (integer 0-60), '
            '"skills" (non-empty list of strings in English), '
            '"interests" (list of strings), '
            '"keywords" (list of job-search keywords including target roles and '
            'sought contract types like "CDI" or "CDD"), '
            '"domains" (list of target sectors/domains in English), '
            '"contract_types" (list of sought contract/track types, or [] if '
            "not stated), "
            '"preferred_locations" (list of target cities/regions/countries or '
            '"Remote", preserving proper place names, or [] if not stated), '
            '"mobility" (short geographic mobility note, e.g. '
            '"Paris / Île-de-France", "National (France)", "EU relocation", '
            'or "" if not stated), '
            '"work_modes" (list of "Remote", "Hybrid", "On-site", or [] if not '
            "stated), "
            '"languages" (list of spoken/working languages), '
            '"summary" (1-2 concise sentences in English), '
            '"experiences" (optional list of objects with "role", "company", '
            '"start_date", "end_date", and "highlights" [list of concise '
            "achievement bullets]), "
            '"education" (optional list of objects with "degree", '
            '"institution", "graduation_year", and "field_of_study"), '
            '"certifications" (optional list of strings), and '
            '"excluded_terms" (optional list of dealbreaker keywords to avoid, '
            "or [] if not stated)."
        )
        user_prompt = (
            "Extract a structured CandidateProfile JSON object from this CV:\n\n"
            f"{cv_text}"
        )
        return system_prompt, user_prompt

    @staticmethod
    def _enrich_contracts_and_keywords(
        cv_text: str, profile: CandidateProfile
    ) -> CandidateProfile:
        """Detect CDI/CDD contract types deterministically and sync into keywords.

        Args:
            cv_text: Raw extracted CV text scanned for contract patterns.
            profile: Initial ``CandidateProfile`` produced by the LLM.

        Returns:
            Updated ``CandidateProfile`` with normalized contract types and
            keywords.
        """
        normalized_llm_contracts = normalize_contract_types(profile.contract_types)

        detected: list[str] = []
        for phrase in _CONTRACT_CONTEXT_RE.findall(cv_text):
            for token in _CONTRACT_TOKEN_RE.findall(phrase):
                detected.append(_canonicalize_contract(token))

        for token in _CDI_CDD_RE.findall(cv_text[:800]):
            detected.append(_canonicalize_contract(token))

        merged_contracts = _merge_unique(normalized_llm_contracts, detected)
        if not merged_contracts:
            fallback_cdi_cdd = [
                _canonicalize_contract(token) for token in _CDI_CDD_RE.findall(cv_text)
            ]
            merged_contracts = _merge_unique(merged_contracts, fallback_cdi_cdd)

        normalized_modes = normalize_work_modes(profile.work_modes)
        if not normalized_modes:
            detected_modes = [
                token for token in _WORK_MODE_TOKEN_RE.findall(cv_text[:1200])
            ]
            normalized_modes = normalize_work_modes(detected_modes)

        target_roles = _merge_unique(profile.target_roles, []) or [profile.title]

        languages = list(profile.languages)
        if _detect_french_cv(cv_text):
            languages = _merge_unique(languages, ["French"])

        years_experience = profile.years_experience
        if years_experience == 0:
            estimated_years = _estimate_years_from_dates(cv_text)
            if estimated_years == 0 and profile.experiences:
                estimated_years = _estimate_years_from_entries(profile.experiences)
            if estimated_years > 0:
                years_experience = estimated_years

        merged_keywords = _merge_unique(
            profile.keywords,
            merged_contracts + target_roles,
        )
        return profile.model_copy(
            update={
                "target_roles": target_roles,
                "contract_types": merged_contracts,
                "work_modes": normalized_modes,
                "languages": languages,
                "years_experience": years_experience,
                "keywords": merged_keywords,
            }
        )

    def parse_text(self, cv_text: str) -> CandidateProfile:
        """Convert extracted CV text into a validated CandidateProfile.

        Args:
            cv_text: Plain text extracted from a candidate resume.

        Returns:
            Enriched and validated ``CandidateProfile`` instance.

        Raises:
            LLMClientError: If the LLM response fails ``CandidateProfile``
                schema validation.
        """
        system_prompt, user_prompt = self.build_prompts(cv_text)
        raw_json = self._llm_client.complete_json(system_prompt, user_prompt)
        try:
            profile = CandidateProfile.model_validate_json(raw_json)
        except ValidationError as exc:
            raise LLMClientError(
                f"LLM output did not match CandidateProfile schema: {exc}"
            ) from exc
        return self._enrich_contracts_and_keywords(cv_text, profile)

    def parse_pdf(self, pdf_path: Path) -> CandidateProfile:
        """Extract text from a PDF file and parse it into a CandidateProfile.

        Args:
            pdf_path: Path to the candidate's PDF CV file.

        Returns:
            Validated and contract-enriched ``CandidateProfile``.
        """
        cv_text = self._text_extractor.extract_text(pdf_path)
        return self.parse_text(cv_text)

    @staticmethod
    def save_profile_json(profile: CandidateProfile, output_path: Path) -> Path:
        """Persist a validated CandidateProfile as formatted JSON.

        Args:
            profile: Validated ``CandidateProfile`` to serialize.
            output_path: Destination file path for the JSON output.

        Returns:
            The written ``output_path``.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(profile.model_dump(), indent=2, ensure_ascii=False)
        output_path.write_text(f"{payload}\n", encoding="utf-8")
        return output_path
