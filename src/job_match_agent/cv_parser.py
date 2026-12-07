"""PDF CV text extraction and AI-powered CandidateProfile JSON generation."""

from __future__ import annotations

import json
import re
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
    r"\b(CDI|CDD|Stage|Alternance|Freelance|Full[- ]time|Part[- ]time|"
    r"Internship|Apprenticeship)\b",
    re.IGNORECASE,
)
_CDI_CDD_RE = re.compile(r"\b(CDI|CDD)\b", re.IGNORECASE)

_CANONICAL_CONTRACTS = {
    "cdi": "CDI",
    "cdd": "CDD",
    "stage": "Stage",
    "alternance": "Alternance",
    "freelance": "Freelance",
    "full-time": "Full-time",
    "full time": "Full-time",
    "part-time": "Part-time",
    "part time": "Part-time",
    "internship": "Internship",
    "apprenticeship": "Apprenticeship",
}


def _canonicalize_contract(raw_value: str) -> str:
    """Normalize known contract names such as CDI and CDD.

    Args:
        raw_value: Raw contract string extracted from text or LLM output.

    Returns:
        Canonicalized contract label when recognized, otherwise stripped text.
    """
    cleaned = raw_value.strip()
    return _CANONICAL_CONTRACTS.get(cleaned.lower(), cleaned)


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
        system_prompt = (
            "You are an expert technical recruiter and resume parser. "
            "Extract the candidate's information from the CV text and respond ONLY "
            "with a valid JSON object matching these exact keys: "
            '"name" (non-empty string), '
            '"title" (string, current or target job title), '
            '"experience_level" (string: e.g. "Intern", "Junior", "Mid-Level", '
            '"Senior", or "Lead"), '
            '"years_experience" (integer 0-60), '
            '"skills" (non-empty list of strings), '
            '"interests" (list of strings), '
            '"keywords" (list of job-search keywords derived from the CV; MUST also '
            'include any sought contract types like "CDI" or "CDD"), '
            '"domains" (list of target sectors/domains), '
            '"contract_types" (list of sought contract types carefully extracted from '
            'the CV header, title, or objective—especially "CDI", "CDD", "Stage", '
            '"Alternance", "Freelance", "Full-time", "Internship", normalized to '
            'uppercase "CDI"/"CDD" when present, or [] if not stated), '
            '"preferred_locations" (list of strings, or [] if not stated), '
            '"work_modes" (list of strings such as "Remote", "Hybrid", "On-site", '
            "or [] if not stated), "
            '"languages" (list of strings, default ["English"] if not stated), and '
            '"summary" (1-2 concise sentences summarizing the candidate).'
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
        normalized_llm_contracts = [
            _canonicalize_contract(item) for item in profile.contract_types
        ]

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

        merged_keywords = _merge_unique(profile.keywords, merged_contracts)
        return profile.model_copy(
            update={
                "contract_types": merged_contracts,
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
