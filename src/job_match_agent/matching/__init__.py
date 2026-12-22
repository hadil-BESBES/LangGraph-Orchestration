"""Public text-matching, synonym, seniority, and relevance-scoring helpers."""

from job_match_agent.matching.text import (
    SENIORITY_RANK,
    contains_term,
    infer_offer_seniority_rank,
    matches_any_synonym,
    profile_relevance_score,
)

__all__ = [
    "SENIORITY_RANK",
    "contains_term",
    "infer_offer_seniority_rank",
    "matches_any_synonym",
    "profile_relevance_score",
]
