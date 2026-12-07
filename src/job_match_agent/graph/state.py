"""Typed LangGraph state schemas for job matching orchestration."""

from __future__ import annotations

import operator
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from job_match_agent.models import (
    CandidateProfile,
    CritiqueVerdict,
    JobMatchResult,
    JobOffer,
)


class WorkerEvaluationState(TypedDict):
    """State schema for a single job offer evaluation and self-critique subgraph.

    Attributes:
        profile (CandidateProfile): Normalized candidate profile.
        job (JobOffer): Target job posting under evaluation.
        max_retries (int): Maximum evaluation attempts allowed per offer.
        attempt (int): Current 1-based attempt counter.
        critique_feedback (str): Revision guidance from the previous attempt.
        last_error (str): Last error message when JSON/schema validation failed.
        result (JobMatchResult | None): Latest evaluated job match result.
        verdict (CritiqueVerdict | None): Latest self-critique verdict.
    """

    profile: CandidateProfile
    job: JobOffer
    max_retries: int
    attempt: int
    critique_feedback: str
    last_error: str
    result: JobMatchResult | None
    verdict: CritiqueVerdict | None


class OrchestrationState(TypedDict, total=False):
    """Top-level LangGraph state shared across ingestion, HITL, fan-out, and ranking.

    Attributes:
        mode (Literal["match", "compare"]): Execution workflow mode.
        profile (CandidateProfile | None): Pre-loaded candidate profile.
        profile_path (Path | None): Path to a JSON candidate profile file.
        cv_path (Path | None): Optional path to a candidate CV PDF file.
        profile_overrides (dict[str, object]): CLI overrides for profile fields.
        live (bool): Whether to fetch live jobs from public boards.
        sources (list[str]): Selected live job source names.
        jobs_path (Path | None): Path to local job offers JSON file.
        keyword (str | None): Optional search keyword filter for live boards.
        limit (int): Maximum number of job offers to evaluate.
        min_score (int): Minimum compatibility score threshold (0-100).
        max_retries (int): Maximum self-critique/JSON retry attempts per offer.
        enable_hitl (bool): Whether to pause at the HITL review gate.
        offer_url (str | None): External job posting URL for compare mode.
        offer_file (Path | None): Local job posting file path for compare mode.
        offer_text (str | None): Inline job posting description for compare mode.
        offer_overrides (dict[str, str | None]): Metadata overrides for compare mode.
        candidate_jobs (list[JobOffer]): Acquired job offers prior to HITL selection.
        selected_jobs (list[JobOffer]): Offers approved for parallel fan-out.
        source_names (list[str]): Active job board names queried in live mode.
        source_counts (dict[str, int]): Offer counts returned per live source.
        warnings (Annotated[list[str], operator.add]): Accumulated non-fatal warnings.
        evaluated_results (Annotated[list[JobMatchResult], operator.add]): Fan-out
            worker results aggregated via addition reducer.
        ranked_results (list[JobMatchResult]): Final filtered and sorted results.
    """

    mode: Literal["match", "compare"]
    profile: CandidateProfile | None
    profile_path: Path | None
    cv_path: Path | None
    profile_overrides: dict[str, object]
    live: bool
    sources: list[str]
    jobs_path: Path | None
    keyword: str | None
    limit: int
    min_score: int
    max_retries: int
    enable_hitl: bool
    offer_url: str | None
    offer_file: Path | None
    offer_text: str | None
    offer_overrides: dict[str, str | None]
    candidate_jobs: list[JobOffer]
    selected_jobs: list[JobOffer]
    source_names: list[str]
    source_counts: dict[str, int]
    warnings: Annotated[list[str], operator.add]
    evaluated_results: Annotated[list[JobMatchResult], operator.add]
    ranked_results: list[JobMatchResult]
