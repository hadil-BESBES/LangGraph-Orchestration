"""Job offer and candidate profile loaders (local, 5 zero-key & 2 FR/EU APIs)."""

from __future__ import annotations

import json
import os
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import httpx
from dotenv import load_dotenv

from job_match_agent.models import CandidateProfile, JobOffer

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")

_SYNONYM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"cdi", "permanent", "full-time", "full time", "full_time"}),
    frozenset({"cdd", "fixed-term", "fixed term", "contract"}),
    frozenset({"internship", "stage", "intern", "stagiaire"}),
    frozenset({"apprenticeship", "alternance", "apprentissage", "apprentice"}),
    frozenset({"phd", "thèse", "these", "doctorat", "doctoral"}),
    frozenset({"genai", "generative ai", "generative-ai"}),
    frozenset({"llm", "llms", "large language model", "large language models"}),
    frozenset({"ml", "machine learning"}),
    frozenset({"nlp", "natural language processing"}),
    frozenset({"ai", "artificial intelligence", "intelligence artificielle"}),
    frozenset({"k8s", "kubernetes"}),
    frozenset({"remote", "télétravail", "teletravail", "worldwide", "anywhere"}),
    frozenset({"hybrid", "hybride"}),
    frozenset({"on-site", "onsite", "on site", "présentiel", "presentiel", "sur site"}),
)

_SYNONYM_MAP: dict[str, tuple[str, ...]] = {
    term: tuple(sorted(group)) for group in _SYNONYM_GROUPS for term in group
}

_SENIORITY_RANK: dict[str, int] = {
    "Intern": 0,
    "Junior": 1,
    "Mid-Level": 2,
    "Senior": 3,
    "Lead": 4,
}

_SENIORITY_TOKEN_RANKS: tuple[tuple[str, int], ...] = (
    ("tech lead", 4),
    ("principal", 4),
    ("staff", 4),
    ("director", 4),
    ("head", 4),
    ("lead", 4),
    ("senior", 3),
    ("sr", 3),
    ("mid-level", 2),
    ("mid level", 2),
    ("confirmé", 2),
    ("confirme", 2),
    ("intermediate", 2),
    ("entry-level", 1),
    ("entry level", 1),
    ("junior", 1),
    ("stagiaire", 0),
    ("alternant", 0),
    ("apprentice", 0),
    ("intern", 0),
)

_US_ONLY_RE = re.compile(r"\b(?:us|usa|united states)\s+only\b", re.IGNORECASE)
_US_LOCATION_RE = re.compile(
    r"\b(?:us|usa|united states|america|new york|san francisco|remote\s*\(us\))\b",
    re.IGNORECASE,
)


@lru_cache(maxsize=512)
def _compile_term_pattern(term: str) -> re.Pattern[str]:
    """Compile and cache a case-insensitive word-boundary regex for ``term``.

    Args:
        term: Normalized search or skill keyword.

    Returns:
        Compiled ``re.Pattern`` enforcing non-word boundaries around ``term``.
    """
    return re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)


def _contains_term(text: str, term: str) -> bool:
    """Return True when ``term`` appears as a standalone word/phrase in ``text``.

    Args:
        text: Haystack text to search.
        term: Target word or multi-word phrase.

    Returns:
        ``True`` if ``term`` matches with word boundaries, else ``False``.
    """
    cleaned = term.strip()
    if not cleaned:
        return False
    return bool(_compile_term_pattern(cleaned).search(text))


def _matches_any_synonym(text: str, term: str) -> bool:
    """Return True when ``term`` or any configured EN/FR synonym matches ``text``.

    Args:
        text: Haystack text to search.
        term: Primary term whose synonym group will be checked.

    Returns:
        ``True`` if any canonical alias matches with word boundaries.
    """
    cleaned = term.strip().lower()
    if not cleaned:
        return False
    candidates = _SYNONYM_MAP.get(cleaned, (cleaned,))
    return any(_contains_term(text, alias) for alias in candidates)


def _infer_offer_seniority_rank(offer: JobOffer) -> int | None:
    """Infer an ordinal seniority rank (0-4) from offer level and title.

    Args:
        offer: Job offer being pre-ranked.

    Returns:
        Integer rank ``0`` (Intern) through ``4`` (Lead/Staff), or ``None``
        when seniority cannot be inferred.
    """
    sources = [offer.experience_level, offer.title]
    for text in sources:
        if not text or text.strip().lower() == "unspecified":
            continue
        for token, rank in _SENIORITY_TOKEN_RANKS:
            if _contains_term(text, token):
                return rank
    return None


def _strip_html(raw_html: str) -> str:
    """Remove HTML tags and collapse redundant whitespace.

    Args:
        raw_html: Raw HTML string from a job API payload.

    Returns:
        Normalized plain-text string.
    """
    without_tags = _HTML_TAG_RE.sub(" ", raw_html)
    return _WHITESPACE_RE.sub(" ", without_tags).strip()


def _profile_relevance_score(offer: JobOffer, profile: CandidateProfile) -> int:
    """Score how closely a job offer matches candidate profile criteria.

    Uses word-boundary matching, bilingual/tech synonym expansion, seniority
    alignment, location/US-only gating, and ``excluded_terms`` dealbreaker
    penalties to produce a cleaner Stage-1 pre-ranking score.

    Args:
        offer: Candidate job offer to score.
        profile: Candidate profile supplying skills, roles, criteria, and
            dealbreakers.

    Returns:
        Integer heuristic relevance score (may be negative when dealbreakers
        or strong mismatches dominate).
    """
    haystack = " ".join(
        [
            offer.title,
            offer.company,
            offer.location,
            offer.work_mode,
            offer.contract_type,
            offer.domain,
            offer.description,
            " ".join(offer.required_skills),
        ]
    )
    contract_haystack = " ".join([offer.contract_type, offer.title, offer.description])
    location_text = f"{offer.location} {offer.work_mode}"

    contract_terms = {
        term.strip().lower() for term in profile.contract_types if term.strip()
    }
    skill_terms = {term.strip().lower() for term in profile.skills if term.strip()}
    secondary_terms = (
        {
            term.strip().lower()
            for term in (profile.keywords + profile.domains + profile.interests)
            if term.strip()
        }
        - skill_terms
        - contract_terms
    )
    role_terms = {
        term.strip().lower()
        for term in (profile.target_roles or [profile.title])
        if term.strip()
    }

    score = 0

    for skill in skill_terms:
        if _matches_any_synonym(haystack, skill):
            score += 2

    for term in secondary_terms:
        if _matches_any_synonym(haystack, term):
            score += 1

    for role in role_terms:
        if _matches_any_synonym(offer.title, role):
            score += 4
        elif _matches_any_synonym(haystack, role):
            score += 2

    for contract in contract_terms:
        if _matches_any_synonym(contract_haystack, contract):
            score += 4

    accepts_remote = any(
        item.strip().lower() == "remote"
        for item in (*profile.work_modes, *profile.preferred_locations)
    )
    location_matched = any(
        _matches_any_synonym(location_text, loc)
        for loc in profile.preferred_locations
        if loc.strip()
    )
    if not location_matched and accepts_remote:
        location_matched = _matches_any_synonym(location_text, "remote")
    if location_matched:
        score += 3

    if any(
        _matches_any_synonym(location_text, mode)
        for mode in profile.work_modes
        if mode.strip()
    ):
        score += 2

    candidate_geo = " ".join([*profile.preferred_locations, profile.mobility])
    if _US_ONLY_RE.search(f"{offer.location} {offer.description}") and not (
        _US_LOCATION_RE.search(candidate_geo)
    ):
        score -= 3

    offer_rank = _infer_offer_seniority_rank(offer)
    candidate_rank = _SENIORITY_RANK.get(profile.experience_level)
    if offer_rank is not None and candidate_rank is not None:
        diff = abs(offer_rank - candidate_rank)
        if diff == 0:
            score += 4
        elif diff == 1:
            score += 1
        else:
            score -= 4

    for excluded in profile.excluded_terms:
        if _contains_term(haystack, excluded):
            score -= 10

    return score


class ProfileLoader:
    """Load and validate a candidate profile from a JSON file."""

    def load(self, path: Path) -> CandidateProfile:
        """Read a JSON file and return a validated CandidateProfile.

        Args:
            path: Filesystem path to a candidate profile JSON file.

        Returns:
            Validated ``CandidateProfile`` instance.
        """
        raw_json = path.read_text(encoding="utf-8")
        return CandidateProfile.model_validate_json(raw_json)


class JsonJobSource:
    """Load and validate job offers from a local JSON file."""

    def load_jobs(self, path: Path, limit: int | None = None) -> list[JobOffer]:
        """Read a JSON array of job offers and return validated JobOffer models.

        Args:
            path: Filesystem path to a JSON file containing a list of job offers.
            limit: Optional maximum number of offers to return.

        Returns:
            List of validated ``JobOffer`` models.

        Raises:
            ValueError: If the JSON root element is not a list.
        """
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError("Job JSON file must contain a top-level list of offers.")
        jobs = [JobOffer.model_validate(item) for item in payload]
        if limit is not None:
            return jobs[:limit]
        return jobs


def _infer_work_mode(text: str) -> str:
    """Infer work arrangement (``Remote``, ``Hybrid``, or ``On-site / Hybrid``).

    Args:
        text: Offer title, location, and/or description text.

    Returns:
        Canonical inferred work-mode string.
    """
    if _contains_term(text, "hybride") or _contains_term(text, "hybrid"):
        return "Hybrid"
    if (
        _contains_term(text, "télétravail")
        or _contains_term(text, "teletravail")
        or _contains_term(text, "remote")
    ):
        return "Remote"
    return "On-site / Hybrid"


class BaseJobSource(ABC):
    """Abstract base class for public job API sources.

    Attributes:
        source_name (str): Canonical lowercase identifier for the job board.
        default_api_url (str): Default public API endpoint URL.
        requires_auth (bool): Whether this source requires API credentials.
        api_url (str): Active endpoint URL used for fetching postings.
    """

    source_name: str = "unknown"
    default_api_url: str = ""
    requires_auth: bool = False

    def __init__(
        self,
        http_client: httpx.Client | None = None,
        api_url: str | None = None,
    ) -> None:
        """Initialize the fetcher with an optional injected httpx.Client.

        Args:
            http_client: Optional pre-configured ``httpx.Client`` instance.
            api_url: Optional endpoint URL overriding ``default_api_url``.
        """
        self._http_client = http_client
        self.api_url = api_url or self.default_api_url

    def is_configured(self) -> bool:
        """Return whether required credentials for this source are available.

        Returns:
            ``True`` for zero-key sources or when required keys are configured.
        """
        return True

    def config_hint(self) -> str:
        """Return a short setup/status string describing source readiness.

        Returns:
            Human-readable readiness status or environment variable hint.
        """
        return "ready (no key)"

    def _get_json(self, url: str, params: dict[str, str] | None = None) -> object:
        """Execute an HTTP GET request and return parsed JSON.

        Args:
            url: Target HTTP endpoint URL.
            params: Optional query string parameters.

        Returns:
            Parsed JSON response payload.
        """
        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(
            timeout=15.0,
            follow_redirects=True,
            headers={"User-Agent": "job-match-agent/0.1"},
        )
        try:
            response = client.get(url, params=params)
            response.raise_for_status()
            return response.json()
        finally:
            if owns_client:
                client.close()

    @staticmethod
    def _filter_and_rank(
        offers: list[JobOffer],
        keyword: str | None,
        profile: CandidateProfile | None,
        limit: int,
    ) -> list[JobOffer]:
        """Filter offers by keyword, pre-rank by profile relevance, and slice.

        Args:
            offers: Normalized ``JobOffer`` list from a source feed.
            keyword: Optional substring filter across offer fields.
            profile: Optional candidate profile used for relevance sorting.
            limit: Maximum number of offers to return.

        Returns:
            Filtered and ranked ``JobOffer`` list truncated to ``limit``.
        """
        filtered = offers
        if keyword and keyword.strip():
            query = keyword.strip()
            filtered = [
                offer
                for offer in offers
                if _contains_term(
                    " ".join(
                        [
                            offer.title,
                            offer.company,
                            offer.location,
                            offer.contract_type,
                            offer.domain,
                            offer.description,
                            " ".join(offer.required_skills),
                        ]
                    ),
                    query,
                )
            ]
        if profile is not None:
            filtered = sorted(
                filtered,
                key=lambda offer: _profile_relevance_score(offer, profile),
                reverse=True,
            )
        return filtered[:limit]

    @abstractmethod
    def fetch_jobs(
        self,
        keyword: str | None = None,
        profile: CandidateProfile | None = None,
        limit: int = 5,
    ) -> list[JobOffer]:
        """Fetch, normalize, filter, and pre-rank job offers.

        Args:
            keyword: Optional search keyword filter.
            profile: Optional candidate profile for relevance pre-ranking.
            limit: Maximum number of offers to return.

        Returns:
            List of normalized and pre-ranked ``JobOffer`` models.
        """


class ArbeitnowJobSource(BaseJobSource):
    """Fetch public remote/tech jobs from the Arbeitnow Job Board API."""

    source_name = "arbeitnow"
    default_api_url = "https://www.arbeitnow.com/api/job-board-api"

    def fetch_jobs(
        self,
        keyword: str | None = None,
        profile: CandidateProfile | None = None,
        limit: int = 5,
    ) -> list[JobOffer]:
        """Fetch and validate job offers from Arbeitnow.

        Args:
            keyword: Optional search keyword filter.
            profile: Optional candidate profile for relevance pre-ranking.
            limit: Maximum number of offers to return.

        Returns:
            List of validated ``JobOffer`` postings from Arbeitnow.
        """
        payload = self._get_json(self.api_url)
        items = payload.get("data", []) if isinstance(payload, dict) else []
        if not isinstance(items, list):
            return []

        offers: list[JobOffer] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title", "")).strip()
            company = str(item.get("company_name", "")).strip()
            description = _strip_html(str(item.get("description", "")))
            tags = [
                str(tag).strip() for tag in item.get("tags", []) if str(tag).strip()
            ]
            location = str(item.get("location") or "Remote")
            work_mode = "Remote" if item.get("remote") else "On-site / Hybrid"
            raw_types = item.get("job_types") or []
            contract_type = (
                ", ".join(str(t).strip() for t in raw_types if str(t).strip())
                if isinstance(raw_types, list)
                else ""
            ) or "Full-time"
            job_id = str(item.get("slug") or f"{company}-{title}").strip()
            if not (job_id and title and company and description):
                continue

            offers.append(
                JobOffer(
                    id=job_id,
                    title=title,
                    company=company,
                    location=location,
                    work_mode=work_mode,
                    contract_type=contract_type,
                    description=description,
                    required_skills=tags,
                    url=item.get("url"),
                    source=self.source_name,
                )
            )
        return self._filter_and_rank(offers, keyword, profile, limit)


class RemotiveJobSource(BaseJobSource):
    """Fetch public remote tech jobs from the Remotive API."""

    source_name = "remotive"
    default_api_url = "https://remotive.com/api/remote-jobs"

    def fetch_jobs(
        self,
        keyword: str | None = None,
        profile: CandidateProfile | None = None,
        limit: int = 5,
    ) -> list[JobOffer]:
        """Fetch and validate job offers from Remotive.

        Args:
            keyword: Optional search keyword sent to the Remotive search query.
            profile: Optional candidate profile for relevance pre-ranking.
            limit: Maximum number of offers to return.

        Returns:
            List of validated ``JobOffer`` postings from Remotive.
        """
        params = {"search": keyword.strip()} if keyword and keyword.strip() else None
        payload = self._get_json(self.api_url, params=params)
        items = payload.get("jobs", []) if isinstance(payload, dict) else []
        if not isinstance(items, list):
            return []

        offers: list[JobOffer] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title", "")).strip()
            company = str(item.get("company_name", "")).strip()
            description = _strip_html(str(item.get("description", "")))
            tags = [str(t).strip() for t in item.get("tags", []) if str(t).strip()]
            job_id = str(item.get("id") or f"{company}-{title}").strip()
            if not (job_id and title and company and description):
                continue

            offers.append(
                JobOffer(
                    id=f"remotive-{job_id}",
                    title=title,
                    company=company,
                    location=str(item.get("candidate_required_location") or "Remote"),
                    work_mode="Remote",
                    contract_type=str(item.get("job_type") or "Full-time"),
                    domain=str(item.get("category") or "Technology"),
                    description=description,
                    required_skills=tags,
                    url=item.get("url"),
                    source=self.source_name,
                )
            )
        return self._filter_and_rank(offers, keyword, profile, limit)


class JobicyJobSource(BaseJobSource):
    """Fetch public remote jobs from the Jobicy v2 API."""

    source_name = "jobicy"
    default_api_url = "https://jobicy.com/api/v2/remote-jobs"

    def fetch_jobs(
        self,
        keyword: str | None = None,
        profile: CandidateProfile | None = None,
        limit: int = 5,
    ) -> list[JobOffer]:
        """Fetch and validate job offers from Jobicy.

        Args:
            keyword: Optional search keyword filter.
            profile: Optional candidate profile for relevance pre-ranking.
            limit: Maximum number of offers to return.

        Returns:
            List of validated ``JobOffer`` postings from Jobicy.
        """
        payload = self._get_json(self.api_url, params={"count": "50"})
        items = payload.get("jobs", []) if isinstance(payload, dict) else []
        if not isinstance(items, list):
            return []

        offers: list[JobOffer] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            title = str(item.get("jobTitle", "")).strip()
            company = str(item.get("companyName", "")).strip()
            raw_desc = str(item.get("jobDescription") or item.get("jobExcerpt") or "")
            description = _strip_html(raw_desc)
            raw_types = item.get("jobType") or "Full-time"
            contract_type = (
                ", ".join(str(t).strip() for t in raw_types if str(t).strip())
                if isinstance(raw_types, list)
                else str(raw_types)
            ) or "Full-time"
            raw_ind = item.get("jobIndustry") or "Technology"
            domain = (
                ", ".join(str(d).strip() for d in raw_ind if str(d).strip())
                if isinstance(raw_ind, list)
                else str(raw_ind)
            ) or "Technology"
            job_id = str(item.get("jobSlug") or item.get("id") or f"{company}-{title}")
            if not (job_id and title and company and description):
                continue

            offers.append(
                JobOffer(
                    id=job_id.strip(),
                    title=title,
                    company=company,
                    location=str(item.get("jobGeo") or "Remote"),
                    work_mode="Remote",
                    contract_type=contract_type,
                    experience_level=str(item.get("jobLevel") or "Unspecified"),
                    domain=domain,
                    description=description,
                    required_skills=[],
                    url=item.get("url"),
                    source=self.source_name,
                )
            )
        return self._filter_and_rank(offers, keyword, profile, limit)


class HimalayasJobSource(BaseJobSource):
    """Fetch public remote jobs from the Himalayas API."""

    source_name = "himalayas"
    default_api_url = "https://himalayas.app/jobs/api"

    def fetch_jobs(
        self,
        keyword: str | None = None,
        profile: CandidateProfile | None = None,
        limit: int = 5,
    ) -> list[JobOffer]:
        """Fetch and validate job offers from Himalayas.

        Args:
            keyword: Optional search keyword filter.
            profile: Optional candidate profile for relevance pre-ranking.
            limit: Maximum number of offers to return.

        Returns:
            List of validated ``JobOffer`` postings from Himalayas.
        """
        payload = self._get_json(self.api_url, params={"limit": "50"})
        items = payload.get("jobs", []) if isinstance(payload, dict) else []
        if not isinstance(items, list):
            return []

        offers: list[JobOffer] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title", "")).strip()
            company = str(item.get("companyName", "")).strip()
            raw_desc = str(item.get("description") or item.get("excerpt") or "")
            description = _strip_html(raw_desc)
            raw_locs = item.get("locationRestrictions") or []
            location = (
                ", ".join(str(loc).strip() for loc in raw_locs if str(loc).strip())
                if isinstance(raw_locs, list) and raw_locs
                else "Worldwide"
            )
            raw_seniority = item.get("seniority") or []
            level = (
                ", ".join(str(s).strip() for s in raw_seniority if str(s).strip())
                if isinstance(raw_seniority, list) and raw_seniority
                else "Unspecified"
            )
            categories = [
                str(c).strip() for c in (item.get("categories") or []) if str(c).strip()
            ]
            job_id = str(item.get("guid") or f"{company}-{title}").strip()
            if not (job_id and title and company and description):
                continue

            offers.append(
                JobOffer(
                    id=job_id,
                    title=title,
                    company=company,
                    location=location,
                    work_mode="Remote",
                    contract_type=str(item.get("employmentType") or "Full-time"),
                    experience_level=level,
                    domain=categories[0] if categories else "Technology",
                    description=description,
                    required_skills=categories,
                    url=item.get("applicationLink") or item.get("guid"),
                    source=self.source_name,
                )
            )
        return self._filter_and_rank(offers, keyword, profile, limit)


class RemoteOKJobSource(BaseJobSource):
    """Fetch public remote tech jobs from the RemoteOK JSON API."""

    source_name = "remoteok"
    default_api_url = "https://remoteok.com/api"

    def fetch_jobs(
        self,
        keyword: str | None = None,
        profile: CandidateProfile | None = None,
        limit: int = 5,
    ) -> list[JobOffer]:
        """Fetch and validate job offers from RemoteOK.

        Args:
            keyword: Optional search keyword filter.
            profile: Optional candidate profile for relevance pre-ranking.
            limit: Maximum number of offers to return.

        Returns:
            List of validated ``JobOffer`` postings from RemoteOK.
        """
        payload = self._get_json(self.api_url)
        if not isinstance(payload, list):
            return []

        offers: list[JobOffer] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            title = str(item.get("position", "")).strip()
            company = str(item.get("company", "")).strip()
            if not (title and company):
                continue
            description = _strip_html(str(item.get("description", "")))
            if not description:
                continue
            tags = [str(t).strip() for t in (item.get("tags") or []) if str(t).strip()]
            job_id = str(item.get("slug") or item.get("id") or f"{company}-{title}")
            offers.append(
                JobOffer(
                    id=job_id.strip(),
                    title=title,
                    company=company,
                    location=str(item.get("location") or "Remote"),
                    work_mode="Remote",
                    contract_type="Full-time",
                    description=description,
                    required_skills=tags,
                    url=item.get("url") or item.get("apply_url"),
                    source=self.source_name,
                )
            )
        return self._filter_and_rank(offers, keyword, profile, limit)


class FranceTravailJobSource(BaseJobSource):
    """Fetch official French job offers via France Travail API v2 (OAuth2)."""

    source_name = "francetravail"
    requires_auth = True
    default_api_url = (
        "https://api.francetravail.io/partenaire/offresdemploi/v2/offres/search"
    )
    default_token_url = (
        "https://entreprise.francetravail.fr/connexion/oauth2/access_token"
        "?realm=/partenaire"
    )
    default_scope = "api_offresdemploiv2 o2dsoffre"

    _EXPERIENCE_MAP: dict[str, str] = {
        "D": "Junior",
        "S": "Mid-Level",
        "E": "Senior",
    }
    _CONTRACT_CODES: frozenset[str] = frozenset({"CDI", "CDD", "MIS", "LIB"})

    def __init__(
        self,
        http_client: httpx.Client | None = None,
        api_url: str | None = None,
        token_url: str | None = None,
        client_id: str | None = None,
        client_secret: str | None = None,
        scope: str | None = None,
    ) -> None:
        """Initialize France Travail source with optional explicit credentials.

        Args:
            http_client: Optional pre-configured ``httpx.Client`` instance.
            api_url: Optional search endpoint override.
            token_url: Optional OAuth2 token endpoint override.
            client_id: Optional client ID (defaults to ``FRANCE_TRAVAIL_CLIENT_ID``).
            client_secret: Optional client secret (defaults to
                ``FRANCE_TRAVAIL_CLIENT_SECRET``).
            scope: Optional OAuth2 scope string.
        """
        super().__init__(http_client=http_client, api_url=api_url)
        if client_id is None or client_secret is None:
            load_dotenv(override=False)
        self.token_url = token_url or self.default_token_url
        self.client_id = (
            client_id
            if client_id is not None
            else os.environ.get("FRANCE_TRAVAIL_CLIENT_ID", "").strip()
        )
        self.client_secret = (
            client_secret
            if client_secret is not None
            else os.environ.get("FRANCE_TRAVAIL_CLIENT_SECRET", "").strip()
        )
        self.scope = scope or self.default_scope
        self._access_token: str | None = None
        self._token_expires_at: float = 0.0

    def is_configured(self) -> bool:
        """Return True when both France Travail OAuth2 credentials are set.

        Returns:
            ``True`` if ``client_id`` and ``client_secret`` are non-empty.
        """
        return bool(self.client_id and self.client_secret)

    def config_hint(self) -> str:
        """Return configuration status or required environment variable names.

        Returns:
            Readiness status string safe for terminal/tool display.
        """
        if self.is_configured():
            return "ready (configured)"
        return "set FRANCE_TRAVAIL_CLIENT_ID & FRANCE_TRAVAIL_CLIENT_SECRET"

    def _get_access_token(self, client: httpx.Client) -> str:
        """Fetch or reuse a cached OAuth2 ``client_credentials`` bearer token.

        Args:
            client: Active ``httpx.Client`` instance.

        Returns:
            Valid OAuth2 access token string.

        Raises:
            ValueError: If the token endpoint omits ``access_token``.
        """
        if self._access_token and time.monotonic() < self._token_expires_at - 30:
            return self._access_token

        response = client.post(
            self.token_url,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            data={
                "grant_type": "client_credentials",
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "scope": self.scope,
            },
        )
        response.raise_for_status()
        payload = response.json()
        token = (
            str(payload.get("access_token") or "").strip()
            if isinstance(payload, dict)
            else ""
        )
        if not token:
            raise ValueError("France Travail token response missing access_token.")
        raw_expires = payload.get("expires_in", 1499)
        expires_in = (
            float(raw_expires) if isinstance(raw_expires, (int, float)) else 1499.0
        )
        self._access_token = token
        self._token_expires_at = time.monotonic() + max(60.0, expires_in)
        return token

    def fetch_jobs(
        self,
        keyword: str | None = None,
        profile: CandidateProfile | None = None,
        limit: int = 5,
    ) -> list[JobOffer]:
        """Fetch, normalize, and pre-rank French offers from France Travail v2.

        Args:
            keyword: Optional keyword query (``motsCles``).
            profile: Optional candidate profile supplying fallback query,
                contracts, and Stage-1 ranking criteria.
            limit: Maximum number of offers to return.

        Returns:
            Normalized and pre-ranked ``JobOffer`` postings from France Travail.

        Raises:
            ValueError: If France Travail OAuth2 credentials are missing.
        """
        if not self.is_configured():
            raise ValueError(
                "France Travail credentials not configured. Set "
                "FRANCE_TRAVAIL_CLIENT_ID and FRANCE_TRAVAIL_CLIENT_SECRET in .env "
                "(free account at https://francetravail.io)."
            )

        params: dict[str, str] = {"range": "0-49"}
        search_query = (
            keyword.strip()
            if keyword and keyword.strip()
            else (
                (profile.target_roles[0] if profile.target_roles else profile.title)
                if profile is not None
                else ""
            )
        )
        if search_query:
            params["motsCles"] = search_query

        if profile is not None and profile.contract_types:
            ft_codes = [
                code.strip().upper()
                for code in profile.contract_types
                if code.strip().upper() in self._CONTRACT_CODES
            ]
            if ft_codes:
                params["typeContrat"] = ",".join(dict.fromkeys(ft_codes))

        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(
            timeout=15.0,
            follow_redirects=True,
            headers={"User-Agent": "job-match-agent/0.1"},
        )
        try:
            token = self._get_access_token(client)
            response = client.get(
                self.api_url,
                params=params,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/json",
                },
            )
            if response.status_code == 204:
                return []
            response.raise_for_status()
            payload = response.json()
        finally:
            if owns_client:
                client.close()

        items = payload.get("resultats", []) if isinstance(payload, dict) else []
        if not isinstance(items, list):
            return []

        offers: list[JobOffer] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            raw_id = str(item.get("id") or "").strip()
            title = str(item.get("intitule") or "").strip()
            description = _strip_html(str(item.get("description") or ""))
            if not (raw_id and title and description):
                continue

            entreprise = item.get("entreprise")
            company = (
                str(entreprise.get("nom") or "").strip()
                if isinstance(entreprise, dict)
                else ""
            ) or "Confidential (France Travail)"

            lieu = item.get("lieuTravail")
            location = (
                str(lieu.get("libelle") or "").strip() if isinstance(lieu, dict) else ""
            ) or "France"

            nature = str(item.get("natureContrat") or "").lower()
            if "apprentissage" in nature or "professionnalisation" in nature:
                contract_type = "Alternance"
            else:
                contract_type = (
                    str(item.get("typeContrat") or "").strip()
                    or str(item.get("typeContratLibelle") or "").strip()
                    or "Full-time"
                )

            exp_code = str(item.get("experienceExigee") or "").strip().upper()
            experience_level = (
                self._EXPERIENCE_MAP.get(exp_code)
                or str(item.get("experienceLibelle") or "").strip()
                or "Unspecified"
            )

            domain = (
                str(item.get("secteurActiviteLibelle") or "").strip()
                or str(item.get("romeLibelle") or "").strip()
                or "Technology"
            )

            raw_skills = item.get("competences") or []
            skills = (
                [
                    str(comp.get("libelle")).strip()
                    for comp in raw_skills
                    if isinstance(comp, dict) and str(comp.get("libelle") or "").strip()
                ]
                if isinstance(raw_skills, list)
                else []
            )

            origine = item.get("origineOffre")
            url = (
                (
                    (
                        str(origine.get("urlOrigine") or "").strip()
                        or str(origine.get("urlWeb") or "").strip()
                    )
                    if isinstance(origine, dict)
                    else ""
                )
                or f"https://candidat.francetravail.fr/offres/recherche/detail/{raw_id}"
            )

            offers.append(
                JobOffer(
                    id=f"francetravail-{raw_id}",
                    title=title,
                    company=company,
                    location=location,
                    work_mode=_infer_work_mode(f"{title} {description}"),
                    contract_type=contract_type,
                    experience_level=experience_level,
                    domain=domain,
                    description=description,
                    required_skills=skills,
                    url=url,
                    source=self.source_name,
                )
            )
        return self._filter_and_rank(offers, keyword=None, profile=profile, limit=limit)


class AdzunaJobSource(BaseJobSource):
    """Fetch French and EU job offers via the Adzuna Job Search API."""

    source_name = "adzuna"
    requires_auth = True
    default_country = "fr"
    default_api_url = "https://api.adzuna.com/v1/api/jobs/{country}/search/1"

    def __init__(
        self,
        http_client: httpx.Client | None = None,
        api_url: str | None = None,
        app_id: str | None = None,
        app_key: str | None = None,
        country: str | None = None,
    ) -> None:
        """Initialize Adzuna source with optional explicit credentials/country.

        Args:
            http_client: Optional pre-configured ``httpx.Client`` instance.
            api_url: Optional endpoint URL override.
            app_id: Optional Adzuna App ID (defaults to ``ADZUNA_APP_ID``).
            app_key: Optional Adzuna App Key (defaults to ``ADZUNA_APP_KEY``).
            country: Optional ISO country code (defaults to ``ADZUNA_COUNTRY``
                or ``"fr"``).
        """
        if app_id is None or app_key is None or country is None:
            load_dotenv(override=False)
        self.app_id = (
            app_id
            if app_id is not None
            else os.environ.get("ADZUNA_APP_ID", "").strip()
        )
        self.app_key = (
            app_key
            if app_key is not None
            else os.environ.get("ADZUNA_APP_KEY", "").strip()
        )
        raw_country = (
            country
            if country is not None
            else os.environ.get("ADZUNA_COUNTRY", self.default_country)
        )
        self.country = raw_country.strip().lower() or self.default_country
        resolved_url = api_url or self.default_api_url.format(country=self.country)
        super().__init__(http_client=http_client, api_url=resolved_url)

    def is_configured(self) -> bool:
        """Return True when both Adzuna credentials are set.

        Returns:
            ``True`` if ``app_id`` and ``app_key`` are non-empty.
        """
        return bool(self.app_id and self.app_key)

    def config_hint(self) -> str:
        """Return configuration status or required environment variable names.

        Returns:
            Readiness status string safe for terminal/tool display.
        """
        if self.is_configured():
            return f"ready (configured, country={self.country})"
        return "set ADZUNA_APP_ID & ADZUNA_APP_KEY (optional ADZUNA_COUNTRY=fr)"

    def fetch_jobs(
        self,
        keyword: str | None = None,
        profile: CandidateProfile | None = None,
        limit: int = 5,
    ) -> list[JobOffer]:
        """Fetch, normalize, and pre-rank FR/EU offers from Adzuna.

        Args:
            keyword: Optional search keyword (``what``).
            profile: Optional candidate profile supplying fallback query,
                location (``where``), and Stage-1 ranking criteria.
            limit: Maximum number of offers to return.

        Returns:
            Normalized and pre-ranked ``JobOffer`` postings from Adzuna.

        Raises:
            ValueError: If Adzuna API credentials are missing.
        """
        if not self.is_configured():
            raise ValueError(
                "Adzuna credentials not configured. Set ADZUNA_APP_ID and "
                "ADZUNA_APP_KEY in .env (free tier at https://developer.adzuna.com)."
            )

        params: dict[str, str] = {
            "app_id": self.app_id,
            "app_key": self.app_key,
            "results_per_page": "50",
            "content-type": "application/json",
        }
        search_query = (
            keyword.strip()
            if keyword and keyword.strip()
            else (
                (profile.target_roles[0] if profile.target_roles else profile.title)
                if profile is not None
                else ""
            )
        )
        if search_query:
            params["what"] = search_query

        if profile is not None:
            physical_locs = [
                loc.strip()
                for loc in profile.preferred_locations
                if loc.strip() and loc.strip().lower() != "remote"
            ]
            if physical_locs:
                params["where"] = physical_locs[0]

        payload = self._get_json(self.api_url, params=params)
        items = payload.get("results", []) if isinstance(payload, dict) else []
        if not isinstance(items, list):
            return []

        offers: list[JobOffer] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            raw_id = str(item.get("id") or "").strip()
            title = _strip_html(str(item.get("title") or ""))
            description = _strip_html(str(item.get("description") or ""))
            if not (raw_id and title and description):
                continue

            company_obj = item.get("company")
            company = (
                str(company_obj.get("display_name") or "").strip()
                if isinstance(company_obj, dict)
                else ""
            ) or "Unspecified"

            loc_obj = item.get("location")
            location = (
                str(loc_obj.get("display_name") or "").strip()
                if isinstance(loc_obj, dict)
                else ""
            ) or self.country.upper()

            raw_contract = str(item.get("contract_type") or "").strip().lower()
            if raw_contract == "permanent":
                contract_type = "CDI"
            elif raw_contract == "contract":
                contract_type = "CDD"
            else:
                contract_type = (
                    str(item.get("contract_type") or "").strip()
                    or str(item.get("contract_time") or "").strip()
                    or "Full-time"
                )

            cat_obj = item.get("category")
            domain = (
                str(cat_obj.get("label") or "").strip()
                if isinstance(cat_obj, dict)
                else ""
            ) or "Technology"

            offers.append(
                JobOffer(
                    id=f"adzuna-{self.country}-{raw_id}",
                    title=title,
                    company=company,
                    location=location,
                    work_mode=_infer_work_mode(f"{title} {location} {description}"),
                    contract_type=contract_type,
                    domain=domain,
                    description=description,
                    required_skills=[],
                    url=item.get("redirect_url"),
                    source=self.source_name,
                )
            )
        return self._filter_and_rank(offers, keyword=None, profile=profile, limit=limit)


class MultiSourceJobAggregator:
    """Aggregate, deduplicate, and pre-rank jobs across global & FR/EU APIs.

    Attributes:
        sources (list[BaseJobSource]): Configured job source instances to query.
        last_errors (list[str]): Error messages recorded during the last fetch.
        last_source_counts (dict[str, int]): Offer counts per source from last run.
    """

    SOURCE_REGISTRY: dict[str, type[BaseJobSource]] = {
        "arbeitnow": ArbeitnowJobSource,
        "remotive": RemotiveJobSource,
        "jobicy": JobicyJobSource,
        "himalayas": HimalayasJobSource,
        "remoteok": RemoteOKJobSource,
        "francetravail": FranceTravailJobSource,
        "adzuna": AdzunaJobSource,
    }

    def __init__(self, sources: Sequence[BaseJobSource] | None = None) -> None:
        """Initialize the aggregator with active sources or a custom subset.

        When ``sources`` is omitted, includes all zero-key sources plus any
        auth-backed sources (such as France Travail or Adzuna) whose credentials
        are configured in the environment.

        Args:
            sources: Optional sequence of ``BaseJobSource`` instances.
        """
        if sources is not None:
            self.sources: list[BaseJobSource] = list(sources)
        else:
            candidates = [cls() for cls in self.SOURCE_REGISTRY.values()]
            self.sources = [
                src
                for src in candidates
                if not src.requires_auth or src.is_configured()
            ]
        self.last_errors: list[str] = []
        self.last_source_counts: dict[str, int] = {}

    @classmethod
    def from_names(cls, names: Sequence[str] | None = None) -> MultiSourceJobAggregator:
        """Construct an aggregator from source names (or ['all']).

        Args:
            names: Sequence of source names from ``SOURCE_REGISTRY`` or ``["all"]``.

        Returns:
            A configured ``MultiSourceJobAggregator`` instance.

        Raises:
            ValueError: If any requested source name is not in ``SOURCE_REGISTRY``.
        """
        if not names or [n.strip().lower() for n in names] == ["all"]:
            return cls()

        selected: list[BaseJobSource] = []
        seen: set[str] = set()
        for raw_name in names:
            key = raw_name.strip().lower()
            if not key or key in seen:
                continue
            if key not in cls.SOURCE_REGISTRY:
                available = ", ".join(cls.SOURCE_REGISTRY)
                raise ValueError(
                    f"Unknown job source '{raw_name}'. Available: all, {available}"
                )
            seen.add(key)
            selected.append(cls.SOURCE_REGISTRY[key]())
        return cls(sources=selected)

    def fetch_jobs(
        self,
        keyword: str | None = None,
        profile: CandidateProfile | None = None,
        limit: int = 5,
    ) -> list[JobOffer]:
        """Fetch from all configured sources, deduplicate, rank, and slice.

        Args:
            keyword: Optional search keyword filter passed to each source.
            profile: Optional candidate profile for relevance pre-ranking.
            limit: Maximum number of deduplicated offers to return.

        Returns:
            Combined, deduplicated, and pre-ranked ``JobOffer`` list.
        """
        self.last_errors = []
        self.last_source_counts = {}

        per_source_limit = max(limit * 3, 15)
        combined: list[JobOffer] = []
        seen_keys: set[tuple[str, str]] = set()

        def _fetch_one(
            source: BaseJobSource,
        ) -> tuple[str, list[JobOffer], str | None]:
            try:
                offers = source.fetch_jobs(
                    keyword=keyword,
                    profile=profile,
                    limit=per_source_limit,
                )
                return source.source_name, offers, None
            except (httpx.HTTPError, ValueError) as exc:
                return source.source_name, [], f"{source.source_name}: {exc}"

        if len(self.sources) <= 1:
            results = [_fetch_one(source) for source in self.sources]
        else:
            max_workers = min(len(self.sources), 7)
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(_fetch_one, source) for source in self.sources
                ]
                results = [future.result() for future in futures]

        for source_name, offers, error in results:
            if error is not None:
                self.last_errors.append(error)
                self.last_source_counts[source_name] = 0
                continue

            self.last_source_counts[source_name] = len(offers)
            for offer in offers:
                dedup_key = (offer.title.strip().lower(), offer.company.strip().lower())
                if dedup_key not in seen_keys:
                    seen_keys.add(dedup_key)
                    combined.append(offer)

        if profile is not None:
            combined.sort(
                key=lambda offer: _profile_relevance_score(offer, profile),
                reverse=True,
            )

        return combined[:limit]
