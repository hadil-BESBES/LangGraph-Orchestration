"""Free zero-key DuckDuckGo company research and optional LLM synthesis."""

from __future__ import annotations

import html
import json
import re
from collections.abc import Sequence
from urllib.parse import parse_qs, unquote, urlparse

import httpx
from pydantic import ValidationError

from job_match_agent.models import (
    CompanyResearchBrief,
    CompanySearchResult,
    CompanySummaryPayload,
)
from job_match_agent.services.llm_client import LLMClientError, SupportsJsonCompletion

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_DDG_LINK_RE = re.compile(
    r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
    re.IGNORECASE | re.DOTALL,
)
_DDG_SNIPPET_RE = re.compile(
    r'class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</(?:a|div|span)>',
    re.IGNORECASE | re.DOTALL,
)

_KNOWN_TECH_KEYWORDS: tuple[str, ...] = (
    "Python",
    "TypeScript",
    "Go",
    "Rust",
    "Java",
    "FastAPI",
    "Django",
    "React",
    "Next.js",
    "Docker",
    "Kubernetes",
    "AWS",
    "GCP",
    "Azure",
    "PostgreSQL",
    "Redis",
    "PyTorch",
    "TensorFlow",
    "LangGraph",
    "LangChain",
    "LLM",
    "RAG",
    "GraphQL",
    "Kafka",
    "Snowflake",
    "Databricks",
    "Spark",
)


def _strip_html(raw_html: str) -> str:
    """Remove HTML tags, decode HTML entities, and collapse whitespace.

    Args:
        raw_html: Raw HTML fragment to sanitize.

    Returns:
        Clean plain-text string.
    """
    without_tags = _HTML_TAG_RE.sub(" ", raw_html)
    decoded = html.unescape(without_tags)
    return _WHITESPACE_RE.sub(" ", decoded).strip()


def _unwrap_ddg_url(raw_href: str) -> str:
    """Decode DuckDuckGo ``/l/?uddg=...`` redirect links into target URLs.

    Args:
        raw_href: Raw ``href`` attribute extracted from DuckDuckGo HTML.

    Returns:
        Decoded destination URL when present, otherwise a clean URL string.
    """
    cleaned = html.unescape(raw_href).strip()
    if cleaned.startswith("//"):
        cleaned = f"https:{cleaned}"
    parsed = urlparse(cleaned)
    if parsed.path.startswith("/l/") or "uddg=" in parsed.query:
        params = parse_qs(parsed.query)
        target = params.get("uddg")
        if target and target[0]:
            return unquote(target[0]).strip()
    if cleaned.startswith(("http://", "https://")):
        return cleaned
    return ""


def _detect_tech_signals(texts: Sequence[str]) -> list[str]:
    """Extract recognized engineering and AI technologies from search snippets.

    Args:
        texts: Sequence of titles and snippets to scan.

    Returns:
        Order-preserving list of matched technology keywords.
    """
    corpus = " ".join(texts)
    found: list[str] = []
    for tech in _KNOWN_TECH_KEYWORDS:
        pattern = re.compile(rf"(?<!\w){re.escape(tech)}(?!\w)", re.IGNORECASE)
        if pattern.search(corpus):
            found.append(tech)
    return found


def _merge_unique(primary: Sequence[str], secondary: Sequence[str]) -> list[str]:
    """Merge string lists preserving order and case-insensitive uniqueness.

    Args:
        primary: Primary items whose ordering takes precedence.
        secondary: Additional items to append if unseen.

    Returns:
        Deduplicated list of stripped non-empty strings.
    """
    merged: list[str] = []
    seen: set[str] = set()
    for item in [*primary, *secondary]:
        cleaned = item.strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            merged.append(cleaned)
    return merged


class DuckDuckGoCompanySearcher:
    """Zero-API-key searcher querying DuckDuckGo HTML and Instant Answer APIs.

    Attributes:
        html_url (str): DuckDuckGo HTML search endpoint URL.
        instant_url (str): DuckDuckGo Instant Answer JSON API endpoint URL.
    """

    html_url: str = "https://html.duckduckgo.com/html/"
    instant_url: str = "https://api.duckduckgo.com/"

    def __init__(self, http_client: httpx.Client | None = None) -> None:
        """Initialize the searcher with an optional injected ``httpx.Client``.

        Args:
            http_client: Optional pre-configured ``httpx.Client`` for testing.
        """
        self._http_client = http_client

    def _create_client(self) -> tuple[httpx.Client, bool]:
        """Return an active ``httpx.Client`` and whether the caller owns closing it.

        Returns:
            Tuple of ``(client, owns_client)``.
        """
        if self._http_client is not None:
            return self._http_client, False
        return (
            httpx.Client(
                timeout=15.0,
                follow_redirects=True,
                headers={"User-Agent": "job-match-agent/0.1"},
            ),
            True,
        )

    def search_html(
        self, query: str, max_results: int = 5
    ) -> list[CompanySearchResult]:
        """Query DuckDuckGo HTML search and parse titles, URLs, and snippets.

        Args:
            query: Search query string.
            max_results: Maximum number of search results to return.

        Returns:
            List of ``CompanySearchResult`` entries parsed from HTML.
        """
        client, owns_client = self._create_client()
        try:
            response = client.get(self.html_url, params={"q": query})
            response.raise_for_status()
            raw_html = response.text
        finally:
            if owns_client:
                client.close()

        links = _DDG_LINK_RE.findall(raw_html)
        snippets = _DDG_SNIPPET_RE.findall(raw_html)
        results: list[CompanySearchResult] = []
        for idx, (href, raw_title) in enumerate(links):
            title = _strip_html(raw_title)
            if not title:
                continue
            url = _unwrap_ddg_url(href)
            snippet = _strip_html(snippets[idx]) if idx < len(snippets) else ""
            results.append(
                CompanySearchResult(
                    title=title,
                    url=url,
                    snippet=snippet,
                    source="duckduckgo_html",
                )
            )
            if len(results) >= max_results:
                break
        return results

    def search_instant_answer(
        self,
        company: str,
        max_results: int = 5,
    ) -> list[CompanySearchResult]:
        """Query the DuckDuckGo Instant Answer JSON API for a company overview.

        Args:
            company: Company name to query.
            max_results: Maximum number of topic entries to extract.

        Returns:
            List of ``CompanySearchResult`` entries from Instant Answer JSON.
        """
        client, owns_client = self._create_client()
        try:
            response = client.get(
                self.instant_url,
                params={
                    "q": company,
                    "format": "json",
                    "no_html": "1",
                    "skip_disambig": "1",
                },
            )
            response.raise_for_status()
            payload = response.json()
        finally:
            if owns_client:
                client.close()

        if not isinstance(payload, dict):
            return []

        results: list[CompanySearchResult] = []
        abstract = str(payload.get("AbstractText") or "").strip()
        abstract_url = str(payload.get("AbstractURL") or "").strip()
        heading = str(payload.get("Heading") or company).strip()
        if abstract:
            results.append(
                CompanySearchResult(
                    title=heading or company,
                    url=abstract_url,
                    snippet=abstract,
                    source="duckduckgo_instant",
                )
            )

        for topic in payload.get("RelatedTopics") or []:
            if len(results) >= max_results:
                break
            if not isinstance(topic, dict):
                continue
            text = str(topic.get("Text") or "").strip()
            first_url = str(topic.get("FirstURL") or "").strip()
            if text:
                results.append(
                    CompanySearchResult(
                        title=text.split(" - ")[0][:80] or company,
                        url=first_url,
                        snippet=text,
                        source="duckduckgo_instant",
                    )
                )
        return results[:max_results]

    def search(
        self,
        company: str,
        focus: str = "",
        max_results: int = 5,
    ) -> tuple[list[CompanySearchResult], list[str]]:
        """Search DuckDuckGo HTML and Instant Answer APIs with graceful fallback.

        Args:
            company: Target hiring company name.
            focus: Optional focus keywords appended to the HTML query.
            max_results: Maximum number of deduplicated results to return.

        Returns:
            Tuple of ``(results, warnings)``.
        """
        query = f"{company.strip()} {focus.strip()}".strip()
        combined: list[CompanySearchResult] = []
        seen_keys: set[str] = set()
        warnings: list[str] = []

        try:
            for item in self.search_html(query, max_results=max_results):
                key = (item.url or item.title).strip().lower()
                if key and key not in seen_keys:
                    seen_keys.add(key)
                    combined.append(item)
        except (httpx.HTTPError, ValueError) as exc:
            warnings.append(f"duckduckgo_html: {exc}")

        if len(combined) < max_results:
            try:
                for item in self.search_instant_answer(
                    company.strip(),
                    max_results=max_results,
                ):
                    key = (item.url or item.title).strip().lower()
                    if key and key not in seen_keys:
                        seen_keys.add(key)
                        combined.append(item)
                    if len(combined) >= max_results:
                        break
            except (httpx.HTTPError, ValueError) as exc:
                warnings.append(f"duckduckgo_instant: {exc}")

        return combined[:max_results], warnings


class CompanyResearcher:
    """Gather public DuckDuckGo company intel with optional LLM synthesis."""

    def __init__(
        self,
        searcher: DuckDuckGoCompanySearcher | None = None,
        llm_client: SupportsJsonCompletion | None = None,
    ) -> None:
        """Initialize the researcher with injected DuckDuckGo and LLM clients.

        Args:
            searcher: Optional ``DuckDuckGoCompanySearcher`` override.
            llm_client: Optional ``SupportsJsonCompletion`` client for summaries.
        """
        self._searcher = searcher or DuckDuckGoCompanySearcher()
        self._llm_client = llm_client

    def build_summary_prompts(
        self,
        company: str,
        focus: str,
        sources: Sequence[CompanySearchResult],
    ) -> tuple[str, str]:
        """Construct prompts for synthesizing retrieved company search snippets.

        Args:
            company: Target company name.
            focus: Research focus areas requested by the user.
            sources: Retrieved ``CompanySearchResult`` records.

        Returns:
            A ``(system_prompt, user_prompt)`` tuple for the LLM client.
        """
        system_prompt = (
            "You are a technical career researcher summarizing public company "
            "information strictly from the provided search snippets. Never invent "
            "facts beyond the sources. Respond ONLY with a valid JSON object "
            "containing these exact keys: "
            '"overview" (2-3 concise sentences summarizing the company), '
            '"key_highlights" (list of 2-4 factual bullet strings), and '
            '"tech_signals" (list of technology or domain keywords observed).'
        )
        user_payload = {
            "company": company,
            "focus": focus,
            "sources": [source.model_dump() for source in sources],
        }
        user_prompt = (
            f"Synthesize a factual research brief for {company} from these "
            "DuckDuckGo search results:\n"
            f"{json.dumps(user_payload, indent=2)}"
        )
        return system_prompt, user_prompt

    def _synthesize_with_llm(
        self,
        company: str,
        focus: str,
        sources: Sequence[CompanySearchResult],
    ) -> CompanySummaryPayload:
        """Synthesize retrieved search snippets using the injected LLM client.

        Args:
            company: Target company name.
            focus: Research focus areas.
            sources: Retrieved public search records.

        Returns:
            Validated ``CompanySummaryPayload`` instance.

        Raises:
            LLMClientError: If no LLM client is configured or output is invalid.
        """
        if self._llm_client is None:
            raise LLMClientError("LLM client is required for company synthesis.")

        system_prompt, user_prompt = self.build_summary_prompts(
            company,
            focus,
            sources,
        )
        structured_fn = getattr(self._llm_client, "structured_invoke", None)
        if callable(structured_fn):
            return structured_fn(CompanySummaryPayload, system_prompt, user_prompt)

        raw_json = self._llm_client.complete_json(system_prompt, user_prompt)
        try:
            return CompanySummaryPayload.model_validate_json(raw_json)
        except ValidationError as exc:
            raise LLMClientError(
                f"LLM output did not match CompanySummaryPayload schema: {exc}"
            ) from exc

    def research(
        self,
        company: str,
        focus: str = "products engineering tech stack",
        max_results: int = 5,
        summarize: bool = False,
    ) -> CompanyResearchBrief:
        """Research a hiring company via DuckDuckGo with optional LLM summary.

        Args:
            company: Company name to research.
            focus: Search focus keywords (default: ``products engineering tech stack``).
            max_results: Maximum number of search sources to keep (default: ``5``).
            summarize: When ``True`` and an LLM client is available, synthesize an
                overview and highlights from the retrieved snippets.

        Returns:
            Validated ``CompanyResearchBrief`` with sources, signals, and brief.

        Raises:
            ValueError: If ``company`` is blank.
        """
        cleaned_company = company.strip()
        if not cleaned_company:
            raise ValueError("Company name cannot be empty.")

        cleaned_focus = focus.strip()
        query = f"{cleaned_company} {cleaned_focus}".strip()
        sources, warnings = self._searcher.search(
            company=cleaned_company,
            focus=cleaned_focus,
            max_results=max(1, max_results),
        )

        texts = [f"{item.title} {item.snippet}" for item in sources]
        tech_signals = _detect_tech_signals(texts)
        highlights = [
            item.snippet or item.title
            for item in sources[:3]
            if (item.snippet or item.title).strip()
        ]
        if sources:
            overview = sources[0].snippet or f"Found {len(sources)} public results."
        else:
            overview = f"No public DuckDuckGo results found for '{cleaned_company}'."

        used_llm = False
        if summarize and self._llm_client is not None and sources:
            synthesized = self._synthesize_with_llm(
                cleaned_company,
                cleaned_focus,
                sources,
            )
            overview = synthesized.overview
            highlights = synthesized.key_highlights or highlights
            tech_signals = _merge_unique(tech_signals, synthesized.tech_signals)
            used_llm = True

        return CompanyResearchBrief(
            company=cleaned_company,
            focus=cleaned_focus,
            query=query,
            overview=overview,
            key_highlights=highlights,
            tech_signals=tech_signals,
            sources=sources,
            used_llm_summary=used_llm,
            warnings=warnings,
        )
