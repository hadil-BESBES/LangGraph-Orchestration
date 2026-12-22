"""Job offer and candidate profile loaders (local files and 5 free public APIs)."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path

import httpx

from job_match_agent.models import CandidateProfile, JobOffer

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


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
    """Score how closely a job offer matches candidate criteria and contracts.

    Args:
        offer: Candidate job offer to score.
        profile: Candidate profile supplying criteria, skills, and contracts.

    Returns:
        Integer heuristic recall score combining general and 3x contract hits.
    """
    general_terms = {
        term.strip().lower()
        for term in (
            profile.keywords
            + profile.target_roles
            + profile.skills
            + profile.domains
            + profile.interests
            + profile.preferred_locations
            + profile.work_modes
        )
        if term.strip()
    }
    contract_terms = {
        term.strip().lower() for term in profile.contract_types if term.strip()
    }
    if not general_terms and not contract_terms:
        return 0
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
    ).lower()
    general_hits = sum(1 for term in general_terms if term in haystack)
    contract_hits = sum(3 for term in contract_terms if term in haystack)
    return general_hits + contract_hits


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


class BaseJobSource(ABC):
    """Abstract base class for free no-key public job API sources.

    Attributes:
        source_name (str): Canonical lowercase identifier for the job board.
        default_api_url (str): Default public API endpoint URL.
        api_url (str): Active endpoint URL used for fetching postings.
    """

    source_name: str = "unknown"
    default_api_url: str = ""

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
            query = keyword.strip().lower()
            filtered = [
                offer
                for offer in offers
                if query
                in " ".join(
                    [
                        offer.title,
                        offer.company,
                        offer.location,
                        offer.contract_type,
                        offer.domain,
                        offer.description,
                        " ".join(offer.required_skills),
                    ]
                ).lower()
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


class MultiSourceJobAggregator:
    """Aggregate, deduplicate, and pre-rank jobs across multiple free public APIs.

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
    }

    def __init__(self, sources: Sequence[BaseJobSource] | None = None) -> None:
        """Initialize the aggregator with all 5 free sources or a custom subset.

        Args:
            sources: Optional sequence of ``BaseJobSource`` instances. Defaults to
                all sources registered in ``SOURCE_REGISTRY``.
        """
        self.sources: list[BaseJobSource] = (
            list(sources)
            if sources is not None
            else [cls() for cls in self.SOURCE_REGISTRY.values()]
        )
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

        for source in self.sources:
            try:
                offers = source.fetch_jobs(
                    keyword=keyword,
                    profile=profile,
                    limit=per_source_limit,
                )
            except (httpx.HTTPError, ValueError) as exc:
                self.last_errors.append(f"{source.source_name}: {exc}")
                self.last_source_counts[source.source_name] = 0
                continue

            self.last_source_counts[source.source_name] = len(offers)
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
