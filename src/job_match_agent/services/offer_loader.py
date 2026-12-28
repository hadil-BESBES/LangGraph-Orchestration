"""Load a single external job offer from URL, file (.txt/.md/.json), or raw text."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

import httpx

from job_match_agent.models import JobOffer

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_STYLE_RE = re.compile(
    r"<(script|style|noscript|svg)\b[^>]*>.*?</\1>",
    re.IGNORECASE | re.DOTALL,
)
_TITLE_TAG_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_JSON_LD_RE = re.compile(
    r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
    re.IGNORECASE | re.DOTALL,
)
_WHITESPACE_RE = re.compile(r"\s+")


def _strip_html(raw_html: str) -> str:
    """Remove HTML tags, decode HTML entities, and collapse whitespace.

    Args:
        raw_html: Raw HTML string to sanitize.

    Returns:
        Clean plain-text representation.
    """
    without_tags = _HTML_TAG_RE.sub(" ", raw_html)
    decoded = html.unescape(without_tags)
    return _WHITESPACE_RE.sub(" ", decoded).strip()


def _extract_json_ld_job_posting(raw_html: str) -> dict[str, object] | None:
    """Extract a schema.org JobPosting dictionary from JSON-LD script tags.

    Args:
        raw_html: Full HTML document text.

    Returns:
        First matching ``JobPosting`` dictionary if found, otherwise ``None``.
    """

    def _find_posting(node: object) -> dict[str, object] | None:
        if isinstance(node, dict):
            node_type = node.get("@type")
            is_posting = (
                isinstance(node_type, str) and "jobposting" in node_type.lower()
            ) or (
                isinstance(node_type, list)
                and any("jobposting" in str(t).lower() for t in node_type)
            )
            if is_posting:
                return node
            if "@graph" in node:
                found = _find_posting(node["@graph"])
                if found is not None:
                    return found
        elif isinstance(node, list):
            for item in node:
                found = _find_posting(item)
                if found is not None:
                    return found
        return None

    for block in _JSON_LD_RE.findall(raw_html):
        try:
            parsed = json.loads(block.strip())
        except json.JSONDecodeError:
            continue
        found = _find_posting(parsed)
        if found is not None:
            return found
    return None


def _extract_json_ld_location(posting: dict[str, object]) -> str:
    """Extract a readable location string from a schema.org JobPosting.

    Args:
        posting: Parsed JSON-LD ``JobPosting`` dictionary.

    Returns:
        Human-readable location string, ``Remote``, or ``Unspecified``.
    """
    job_loc = posting.get("jobLocation")
    first_loc = job_loc[0] if isinstance(job_loc, list) and job_loc else job_loc
    if isinstance(first_loc, dict):
        address = first_loc.get("address")
        if isinstance(address, dict):
            parts = [
                str(address.get(field) or "").strip()
                for field in ("addressLocality", "addressRegion", "addressCountry")
            ]
            joined = ", ".join(p for p in parts if p)
            if joined:
                return joined
        name = str(first_loc.get("name") or "").strip()
        if name:
            return name
    if str(posting.get("jobLocationType") or "").upper() == "TELECOMMUTE":
        return "Remote"
    return "Unspecified"


class SingleOfferLoader:
    """Load a single job offer from plain text, Markdown, JSON, or an external URL."""

    def __init__(self, http_client: httpx.Client | None = None) -> None:
        """Initialize the loader with an optional injected httpx.Client.

        Args:
            http_client: Optional pre-configured ``httpx.Client`` instance.
        """
        self._http_client = http_client

    def load(
        self,
        *,
        offer_url: str | None = None,
        offer_file: Path | str | None = None,
        offer_text: str | None = None,
        title: str | None = None,
        company: str | None = None,
        location: str | None = None,
        contract_type: str | None = None,
    ) -> JobOffer:
        """Load a single ``JobOffer`` from URL, file path, or inline text.

        Args:
            offer_url: External HTTP/HTTPS URL of the job posting.
            offer_file: Local file path (``.json``, ``.txt``, or ``.md``).
            offer_text: Raw inline job offer description text.
            title: Optional job title fallback or override.
            company: Optional company name fallback or override.
            location: Optional work location fallback or override.
            contract_type: Optional contract type fallback or override.

        Returns:
            Validated ``JobOffer`` loaded from the first supplied input.

        Raises:
            ValueError: If none of ``offer_url``, ``offer_file``, or
                ``offer_text`` is provided.
        """
        if offer_url:
            return self.load_from_url(
                offer_url,
                title=title,
                company=company,
                location=location,
                contract_type=contract_type,
            )
        if offer_file is not None:
            return self.load_from_file(
                Path(offer_file),
                title=title,
                company=company,
                location=location,
                contract_type=contract_type,
            )
        if offer_text:
            return self.from_text(
                offer_text,
                title=title or "Provided Job Offer",
                company=company or "Provided Company",
                location=location or "Unspecified",
                contract_type=contract_type or "Unspecified",
            )
        raise ValueError("Provide offer_url, offer_file, or offer_text.")

    def from_text(
        self,
        text: str,
        title: str = "Provided Job Offer",
        company: str = "Provided Company",
        location: str = "Unspecified",
        contract_type: str = "Unspecified",
    ) -> JobOffer:
        """Build a validated JobOffer from raw job description text.

        Args:
            text: Raw job offer description text.
            title: Job title fallback or override.
            company: Company name fallback or override.
            location: Work location fallback or override.
            contract_type: Contract type fallback or override.

        Returns:
            Validated ``JobOffer`` built from the provided text.

        Raises:
            ValueError: If ``text`` is empty after stripping whitespace.
        """
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Job offer text cannot be empty.")
        return JobOffer(
            id="provided-offer",
            title=title.strip() or "Provided Job Offer",
            company=company.strip() or "Provided Company",
            location=location.strip() or "Unspecified",
            contract_type=contract_type.strip() or "Unspecified",
            description=cleaned,
            source="provided",
        )

    def load_from_file(
        self,
        path: Path,
        title: str | None = None,
        company: str | None = None,
        location: str | None = None,
        contract_type: str | None = None,
    ) -> JobOffer:
        """Load a single JobOffer from a .json, .txt, or .md file.

        Args:
            path: Path to the local job offer file.
            title: Optional job title override.
            company: Optional company name override.
            location: Optional work location override.
            contract_type: Optional contract type override.

        Returns:
            Validated ``JobOffer`` loaded from ``path``.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
            ValueError: If the file is empty.
        """
        if not path.is_file():
            raise FileNotFoundError(f"Job offer file not found: {path}")

        raw_text = path.read_text(encoding="utf-8").strip()
        if not raw_text:
            raise ValueError(f"Job offer file is empty: {path}")

        if path.suffix.lower() == ".json" or raw_text.startswith("{"):
            offer = JobOffer.model_validate_json(raw_text)
            updates: dict[str, object] = {"source": "provided"}
            if title:
                updates["title"] = title
            if company:
                updates["company"] = company
            if location:
                updates["location"] = location
            if contract_type:
                updates["contract_type"] = contract_type
            return offer.model_copy(update=updates) if updates else offer

        return self.from_text(
            text=raw_text,
            title=title or path.stem.replace("_", " ").replace("-", " ").title(),
            company=company or "Provided Company",
            location=location or "Unspecified",
            contract_type=contract_type or "Unspecified",
        )

    def load_from_url(
        self,
        url: str,
        title: str | None = None,
        company: str | None = None,
        location: str | None = None,
        contract_type: str | None = None,
    ) -> JobOffer:
        """Fetch and extract a single JobOffer from an external job posting URL.

        Args:
            url: External HTTP/HTTPS URL of the job posting.
            title: Optional job title override.
            company: Optional company name override.
            location: Optional work location override.
            contract_type: Optional contract type override.

        Returns:
            Validated ``JobOffer`` extracted from JSON-LD or HTML body text.

        Raises:
            ValueError: If the URL scheme is invalid, fetching fails, or the
                extracted description is too short.
        """
        cleaned_url = url.strip()
        if not cleaned_url.startswith(("http://", "https://")):
            raise ValueError("Job offer URL must start with 'http://' or 'https://'.")

        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(
            timeout=15.0,
            follow_redirects=True,
            headers={"User-Agent": "job-match-agent/0.1"},
        )
        try:
            response = client.get(cleaned_url)
            response.raise_for_status()
            page_html = response.text
        except httpx.HTTPError as exc:
            raise ValueError(
                f"Could not fetch job offer URL ({cleaned_url}): {exc}. "
                "If the site requires login or JavaScript rendering, copy the text "
                "and pass --offer-file or --offer-text instead."
            ) from exc
        finally:
            if owns_client:
                client.close()

        parsed_title = ""
        parsed_company = ""
        parsed_location = ""
        parsed_contract = ""
        parsed_desc = ""

        posting = _extract_json_ld_job_posting(page_html)
        if posting is not None:
            parsed_title = str(posting.get("title") or "").strip()
            org = posting.get("hiringOrganization")
            if isinstance(org, dict):
                parsed_company = str(org.get("name") or "").strip()
            elif isinstance(org, str):
                parsed_company = org.strip()
            parsed_location = _extract_json_ld_location(posting)
            emp_type = posting.get("employmentType")
            if isinstance(emp_type, list):
                parsed_contract = ", ".join(
                    str(item).strip() for item in emp_type if str(item).strip()
                )
            elif emp_type:
                parsed_contract = str(emp_type).strip()
            parsed_desc = _strip_html(str(posting.get("description") or ""))[:8000]

        if not parsed_desc:
            title_match = _TITLE_TAG_RE.search(page_html)
            if title_match and not parsed_title:
                parsed_title = _strip_html(title_match.group(1))
            cleaned_html = _SCRIPT_STYLE_RE.sub(" ", page_html)
            parsed_desc = _strip_html(cleaned_html)[:8000]

        if len(parsed_desc) < 40:
            raise ValueError(
                f"Could not extract enough job text from {cleaned_url} "
                "(page may require login or JavaScript). Copy the text and pass "
                "--offer-file or --offer-text instead."
            )

        return JobOffer(
            id="url-offer",
            title=title or parsed_title or "Provided Job Offer",
            company=company or parsed_company or "Provided Company",
            location=location or parsed_location or "Unspecified",
            contract_type=contract_type or parsed_contract or "Unspecified",
            description=parsed_desc,
            url=cleaned_url,
            source="url",
        )
