"""PDF CV text extraction and AI-powered CandidateProfile JSON generation."""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

from pydantic import ValidationError
from pypdf import PdfReader

from job_match_agent.llm_client import LLMClientError, SupportsJsonCompletion
from job_match_agent.models import CandidateProfile

_WHITESPACE_RE = re.compile(r"\s+")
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

_PRESENT_TOKEN_RE = (
    r"(?:present|pr[ée]sent|aujourd['’]hui|actuel(?:le)?|en\s+cours|now)"
)
_DATE_RANGE_RE = re.compile(
    rf"(?P<sm>(?:0?[1-9]|1[0-2]))?[/\-]?(?P<sy>(?:19|20)\d{{2}})\s*"
    rf"(?:[–—\-]|to|au|à)\s*"
    rf"(?:(?P<present>{_PRESENT_TOKEN_RE})|"
    rf"(?P<em>(?:0?[1-9]|1[0-2]))?[/\-]?(?P<ey>(?:19|20)\d{{2}}))",
    re.IGNORECASE,
)
_SINCE_YEAR_RE = re.compile(
    r"\b(?:depuis|since)\s+(?:(?P<sm>0?[1-9]|1[0-2])[/\-])?(?P<sy>(?:19|20)\d{2})\b",
    re.IGNORECASE,
)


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


def _extract_experience_segment(cv_text: str) -> str:
    """Slice only the Experience section from flattened PDF CV text.

    Args:
        cv_text: Whitespace-normalized single-line CV text.

    Returns:
        Substring spanning the Experience section, or ``""`` when no header is
        found so Education dates are never miscounted.
    """
    start_match = _EXPERIENCE_HEADER_RE.search(cv_text)
    if start_match is None:
        return ""
    remainder = cv_text[start_match.end() :]
    end_match = _NON_EXPERIENCE_HEADER_RE.search(remainder)
    return remainder[: end_match.start()] if end_match is not None else remainder


def _estimate_years_from_dates(cv_text: str, today: date | None = None) -> int:
    """Estimate total years of experience from date ranges in the Experience section.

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
        start_year = int(match.group("sy"))
        start_month = int(match.group("sm")) if match.group("sm") else 1
        start_abs = start_year * 12 + start_month

        if match.group("present"):
            end_abs = ref_month
        else:
            end_year = int(match.group("ey"))
            end_month = int(match.group("em")) if match.group("em") else 12
            end_abs = end_year * 12 + end_month

        if start_abs <= end_abs <= ref_month + 12:
            intervals.append((start_abs, min(end_abs, ref_month)))

    for match in _SINCE_YEAR_RE.finditer(segment):
        start_year = int(match.group("sy"))
        start_month = int(match.group("sm")) if match.group("sm") else 1
        start_abs = start_year * 12 + start_month
        if start_abs <= ref_month:
            intervals.append((start_abs, ref_month))

    if not intervals:
        return 0

    intervals.sort()
    merged: list[tuple[int, int]] = [intervals[0]]
    for start_abs, end_abs in intervals[1:]:
        prev_start, prev_end = merged[-1]
        if start_abs <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end_abs))
        else:
            merged.append((start_abs, end_abs))

    total_months = sum(max(1, end_abs - start_abs) for start_abs, end_abs in merged)
    return max(0, min(60, round(total_months / 12)))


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
        pages_text = [(page.extract_text() or "").strip() for page in reader.pages]
        combined = _WHITESPACE_RE.sub(" ", " ".join(pages_text)).strip()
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
            '"languages" (list of spoken/working languages), and '
            '"summary" (1-2 concise sentences in English).'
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

    def save_profile_json(self, profile: CandidateProfile, output_path: Path) -> Path:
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
