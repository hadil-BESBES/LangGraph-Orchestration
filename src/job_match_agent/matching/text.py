"""Shared text matching, synonym expansion, seniority, and pre-ranking helpers."""

from __future__ import annotations

import re
from functools import lru_cache

from job_match_agent.models import CandidateProfile, JobOffer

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

SENIORITY_RANK: dict[str, int] = {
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


def contains_term(text: str, term: str) -> bool:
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


def matches_any_synonym(text: str, term: str) -> bool:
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
    return any(contains_term(text, alias) for alias in candidates)


def infer_offer_seniority_rank(offer: JobOffer) -> int | None:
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
            if contains_term(text, token):
                return rank
    return None


def profile_relevance_score(offer: JobOffer, profile: CandidateProfile) -> int:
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
        if matches_any_synonym(haystack, skill):
            score += 2

    for term in secondary_terms:
        if matches_any_synonym(haystack, term):
            score += 1

    for role in role_terms:
        if matches_any_synonym(offer.title, role):
            score += 4
        elif matches_any_synonym(haystack, role):
            score += 2

    for contract in contract_terms:
        if matches_any_synonym(contract_haystack, contract):
            score += 4

    accepts_remote = any(
        item.strip().lower() == "remote"
        for item in (*profile.work_modes, *profile.preferred_locations)
    )
    location_matched = any(
        matches_any_synonym(location_text, loc)
        for loc in profile.preferred_locations
        if loc.strip()
    )
    if not location_matched and accepts_remote:
        location_matched = matches_any_synonym(location_text, "remote")
    if location_matched:
        score += 3

    if any(
        matches_any_synonym(location_text, mode)
        for mode in profile.work_modes
        if mode.strip()
    ):
        score += 2

    candidate_geo = " ".join([*profile.preferred_locations, profile.mobility])
    if _US_ONLY_RE.search(f"{offer.location} {offer.description}") and not (
        _US_LOCATION_RE.search(candidate_geo)
    ):
        score -= 3

    offer_rank = infer_offer_seniority_rank(offer)
    candidate_rank = SENIORITY_RANK.get(profile.experience_level)
    if offer_rank is not None and candidate_rank is not None:
        diff = abs(offer_rank - candidate_rank)
        if diff == 0:
            score += 4
        elif diff == 1:
            score += 1
        else:
            score -= 4

    for excluded in profile.excluded_terms:
        if contains_term(haystack, excluded):
            score -= 10

    return score
