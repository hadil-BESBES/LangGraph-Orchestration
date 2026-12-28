"""Typed LangGraph state schemas for the root graph and matching subgraph."""

from __future__ import annotations

import operator
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from job_match_agent.config.llm_config import ScopingAction
from job_match_agent.models import (
    AgentTask,
    ApplicationDraftResult,
    ATSCompatibilityReport,
    CandidateProfile,
    CritiqueVerdict,
    ExecutorTrace,
    JobMatchResult,
    JobOffer,
)


class WorkerScoreState(TypedDict):
    """State schema for a single job offer scoring and self-critique subgraph.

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


class MatchingState(TypedDict, total=False):
    """LangGraph state shared across ingestion, HITL, fan-out, and ranking.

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


class ChatBlackboardState(TypedDict, total=False):
    """Shared Blackboard state across the root router and all 5 subgraphs.

    Attributes:
        messages (Annotated[list[BaseMessage], add_messages]): Conversation
            history across turns.
        user_input (str): Latest raw user message for the current turn.
        decision_action (ScopingAction): Routing outcome chosen by router agent.
        decision_reasoning (str): Short routing rationale for observability.
        pending_tasks (list[AgentTask]): Plan-ahead queue of delegated tasks.
        current_task_index (int): Index of the next task to run in the queue.
        traces (list[ExecutorTrace]): Per-step execution traces for the turn.
        final_reply (str): Final assistant reply returned to the user.
        thread_id (str): LangGraph checkpoint thread identifier.
        step_count (int): Guard counter limiting steps executed in a single turn.
        recovery_used (bool): Whether empty-discovery recovery already ran.
        candidate_profile (CandidateProfile | None): Structured profile artifact
            shared immediately across steps in the same turn.
        job_offers (list[JobOffer]): Discovered offers shared immediately across
            steps in the same turn.
        ranked_matches (list[JobMatchResult]): Scored and ranked match results
            produced by ``MatchingWorkflow``.
        selected_offer_index (int | None): Optional 0-based index of the offer
            chosen by the user for follow-up actions.
        ats_report (ATSCompatibilityReport | None): Latest ATS audit report.
        application_draft (ApplicationDraftResult | None): Latest application
            draft bundle produced by ``ApplicationWorkflow``.
        active_cv_path (str): Path to the user's PDF CV file on disk.
        active_profile_path (str): Path to the saved CandidateProfile JSON.
        profile_confirmed (bool): Whether the active profile was confirmed.
        active_profile_summary (str): Compact single-line summary for routing.
        active_offers_path (str): Path to the cached fetched offers JSON.
        active_offers_count (int): Count of offers saved at ``active_offers_path``.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    user_input: str
    decision_action: ScopingAction
    decision_reasoning: str
    pending_tasks: list[AgentTask]
    current_task_index: int
    traces: list[ExecutorTrace]
    final_reply: str
    thread_id: str
    step_count: int
    recovery_used: bool
    candidate_profile: CandidateProfile | None
    job_offers: list[JobOffer]
    ranked_matches: list[JobMatchResult]
    selected_offer_index: int | None
    ats_report: ATSCompatibilityReport | None
    application_draft: ApplicationDraftResult | None
    active_cv_path: str
    active_profile_path: str
    profile_confirmed: bool
    active_profile_summary: str
    active_offers_path: str
    active_offers_count: int


# Backwards-compatible aliases
WorkerEvaluationState = WorkerScoreState
OrchestrationState = MatchingState
MultiAgentState = ChatBlackboardState
