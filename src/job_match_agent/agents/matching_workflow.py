"""Deterministic job matching workflow subgraph (Send fan-out + critique)."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt
from pydantic import ValidationError

from job_match_agent.graph.critique_loop import build_critique_graph
from job_match_agent.graph.state import MatchingState, WorkerScoreState
from job_match_agent.models import (
    AgentTask,
    CandidateProfile,
    CritiqueVerdict,
    ExecutorTrace,
    JobMatchResult,
    JobOffer,
    LLMJobEvaluation,
)
from job_match_agent.services.cv_parser import CVProfileParser
from job_match_agent.services.job_boards import (
    JsonJobSource,
    MultiSourceJobAggregator,
    ProfileLoader,
)
from job_match_agent.services.llm_client import LLMClientError, SupportsJsonCompletion
from job_match_agent.services.offer_loader import SingleOfferLoader
from job_match_agent.services.offer_scorer import OfferScorer
from job_match_agent.services.text_matching import (
    SENIORITY_RANK,
    contains_term,
    infer_offer_seniority_rank,
    matches_any_synonym,
)

if TYPE_CHECKING:
    from job_match_agent.graph.state import ChatBlackboardState

_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_REPO_ROOT = Path(__file__).resolve().parents[3]


def _build_candidate_evidence_text(profile: CandidateProfile) -> str:
    """Concatenate factual candidate profile fields for grounding checks.

    Args:
        profile: Source ``CandidateProfile`` supplying verified background.

    Returns:
        Combined plain-text corpus of skills, roles, summary, certifications,
        and structured work history highlights.
    """
    parts: list[str] = [
        profile.title,
        *profile.target_roles,
        *profile.skills,
        *profile.keywords,
        *profile.domains,
        *profile.certifications,
        profile.summary,
    ]
    for entry in profile.experiences:
        parts.append(entry.role)
        parts.extend(entry.highlights)
    return " ".join(part for part in parts if part)


class EvaluationCritic:
    """Validate evaluated job matches for pitch quality and score consistency."""

    def evaluate(
        self,
        profile: CandidateProfile,
        job: JobOffer,
        result: JobMatchResult,
    ) -> CritiqueVerdict:
        """Inspect a ``JobMatchResult`` and return a structured quality verdict.

        Args:
            profile: Candidate profile used for the evaluation.
            job: Target job offer evaluated by the LLM.
            result: Candidate evaluation produced by the worker node.

        Returns:
            A ``CritiqueVerdict`` indicating pass/fail status and retry feedback.
        """
        issues: list[str] = []

        if len(result.tailored_pitch.strip()) < 8:
            issues.append(
                "tailored_pitch is too brief; provide 2-3 specific sentences."
            )

        matching_set = {s.strip().lower() for s in result.matching_skills if s.strip()}
        missing_set = {s.strip().lower() for s in result.missing_skills if s.strip()}
        overlap = sorted(matching_set & missing_set)
        if overlap:
            issues.append(
                "Skills cannot appear in both matching_skills and missing_skills: "
                + ", ".join(overlap)
            )

        evidence_text = _build_candidate_evidence_text(profile)
        ungrounded = [
            skill
            for skill in result.matching_skills
            if skill.strip() and not matches_any_synonym(evidence_text, skill)
        ]
        if ungrounded:
            issues.append(
                "matching_skills must be grounded in candidate_profile evidence; "
                "remove ungrounded skills: " + ", ".join(ungrounded)
            )

        profile_skills_lower = {s.strip().lower() for s in profile.skills if s.strip()}
        false_missing = [
            skill
            for skill in result.missing_skills
            if skill.strip() and skill.strip().lower() in profile_skills_lower
        ]
        if false_missing:
            issues.append(
                "Skills already present in candidate_profile.skills cannot be "
                "listed in missing_skills: " + ", ".join(false_missing)
            )

        offer_text = " ".join(
            [
                job.title,
                job.company,
                job.location,
                job.contract_type,
                job.domain,
                job.description,
                " ".join(job.required_skills),
            ]
        )
        hit_excluded = [
            term for term in profile.excluded_terms if contains_term(offer_text, term)
        ]
        if hit_excluded and result.score >= 75:
            issues.append(
                "Score >= 75 conflicts with excluded_terms dealbreaker(s) found "
                "in the offer: " + ", ".join(hit_excluded)
            )

        offer_rank = infer_offer_seniority_rank(job)
        candidate_rank = SENIORITY_RANK.get(profile.experience_level)
        if (
            offer_rank is not None
            and candidate_rank is not None
            and abs(offer_rank - candidate_rank) >= 2
            and result.score >= 85
        ):
            issues.append(
                "Score >= 85 is inconsistent with a >=2-tier seniority gap "
                f"(candidate={profile.experience_level}, offer={job.experience_level})."
            )

        if result.score >= 80 and not matching_set and missing_set:
            issues.append(
                "Score >= 80 is inconsistent with zero matching_skills and "
                "non-empty missing_skills."
            )

        if result.score <= 20 and len(matching_set) >= 3 and not missing_set:
            issues.append(
                "Score <= 20 is inconsistent with >= 3 matching_skills and zero "
                "missing_skills."
            )

        if issues:
            feedback = "Revise the evaluation to resolve: " + " | ".join(issues)
            return CritiqueVerdict(passed=False, issues=issues, feedback=feedback)

        return CritiqueVerdict(
            passed=True,
            issues=[],
            feedback="Passed quality, grounding, and consistency checks.",
        )


def _evaluate_with_client(
    llm_client: SupportsJsonCompletion,
    system_prompt: str,
    user_prompt: str,
) -> LLMJobEvaluation:
    """Evaluate prompts using ``structured_invoke`` when available, else JSON mode.

    Args:
        llm_client: Active LLM client implementing ``SupportsJsonCompletion``.
        system_prompt: System instructions for structured job scoring.
        user_prompt: Serialized candidate and offer payload.

    Returns:
        Validated ``LLMJobEvaluation`` payload.

    Raises:
        LLMClientError: If the model output violates ``LLMJobEvaluation``.
    """
    structured_fn = getattr(llm_client, "structured_invoke", None)
    if callable(structured_fn):
        return structured_fn(LLMJobEvaluation, system_prompt, user_prompt)

    raw_json = llm_client.complete_json(system_prompt, user_prompt)
    try:
        return LLMJobEvaluation.model_validate_json(raw_json)
    except ValidationError as exc:
        raise LLMClientError(
            f"LLM output did not match expected evaluation schema: {exc}"
        ) from exc


def build_worker_nodes(
    llm_client: SupportsJsonCompletion,
    critic: EvaluationCritic,
) -> tuple[
    Callable[[WorkerScoreState], dict[str, object]],
    Callable[[WorkerScoreState], dict[str, object]],
]:
    """Create the ``evaluate_offer`` and ``critique_evaluation`` worker callables.

    Args:
        llm_client: Injected LLM client used for scoring job offers.
        critic: Validator checking output quality and score consistency.

    Returns:
        A ``(evaluate_offer, critique_evaluation)`` node function tuple.
    """
    scorer = OfferScorer(llm_client=llm_client)

    def evaluate_offer(state: WorkerScoreState) -> dict[str, object]:
        """Score one job offer and capture transient schema errors for retry.

        Args:
            state: Current worker subgraph state for one job offer.

        Returns:
            Partial worker state update containing ``attempt``, ``result``, and
            any error/feedback metadata.

        Raises:
            LLMClientError: If all retry attempts fail with client/schema errors.
        """
        attempt = state.get("attempt", 0) + 1
        max_retries = max(1, state.get("max_retries", 2))
        profile = state["profile"]
        job = state["job"]
        system_prompt, user_prompt = scorer.build_prompts(profile, job)

        feedback = state.get("critique_feedback", "").strip()
        if feedback:
            user_prompt = (
                f"{user_prompt}\n\n"
                f"Revision feedback from previous attempt ({attempt - 1}):\n"
                f"{feedback}\n"
                "Ensure strictly valid JSON and resolve every listed issue."
            )

        try:
            evaluation = _evaluate_with_client(llm_client, system_prompt, user_prompt)
        except LLMClientError as exc:
            if attempt >= max_retries:
                raise
            return {
                "attempt": attempt,
                "result": None,
                "last_error": str(exc),
                "critique_feedback": (
                    f"Previous attempt failed JSON/schema validation: {exc}. "
                    "Return strictly valid JSON with all required fields."
                ),
            }

        result = JobMatchResult(
            job=job,
            score=evaluation.score,
            matching_skills=evaluation.matching_skills,
            missing_skills=evaluation.missing_skills,
            criteria_alignment=evaluation.criteria_alignment,
            tailored_pitch=evaluation.tailored_pitch,
            evaluation_attempts=attempt,
        )
        return {
            "attempt": attempt,
            "result": result,
            "last_error": "",
        }

    def critique_evaluation(state: WorkerScoreState) -> dict[str, object]:
        """Validate the latest worker evaluation and annotate ``critique_notes``.

        Args:
            state: Current worker subgraph state after ``evaluate_offer``.

        Returns:
            Partial worker state update with ``verdict``, updated ``result``,
            and ``critique_feedback``.
        """
        result = state.get("result")
        if result is None:
            error_msg = state.get("last_error") or "Evaluation returned no result."
            verdict = CritiqueVerdict(
                passed=False,
                issues=[error_msg],
                feedback=state.get("critique_feedback", error_msg),
            )
            return {
                "verdict": verdict,
                "critique_feedback": verdict.feedback,
            }

        verdict = critic.evaluate(state["profile"], state["job"], result)
        updated_result = result.model_copy(update={"critique_notes": verdict.feedback})
        return {
            "verdict": verdict,
            "result": updated_result,
            "critique_feedback": verdict.feedback,
        }

    return evaluate_offer, critique_evaluation


def build_offer_scoring_loop(
    llm_client: SupportsJsonCompletion,
    critic: EvaluationCritic | None = None,
) -> Any:
    """Build and compile the single-offer scoring and self-critique subgraph.

    Args:
        llm_client: Injected LLM client implementing ``SupportsJsonCompletion``.
        critic: Optional custom ``EvaluationCritic`` validator.

    Returns:
        Compiled LangGraph ``StateGraph`` executing the evaluate/critique loop.
    """
    active_critic = critic or EvaluationCritic()
    evaluate_offer, critique_evaluation = build_worker_nodes(
        llm_client=llm_client,
        critic=active_critic,
    )

    return build_critique_graph(
        WorkerScoreState,
        generate_node="evaluate_offer",
        critique_node="critique_evaluation",
        generate_fn=evaluate_offer,
        critique_fn=critique_evaluation,
    )


def _apply_overrides_dict(
    profile: CandidateProfile,
    overrides: dict[str, object],
) -> CandidateProfile:
    """Apply normalized CLI override values onto a ``CandidateProfile``.

    Args:
        profile: Base ``CandidateProfile`` loaded from JSON or PDF.
        overrides: Mapping of override field names to sanitized values.

    Returns:
        Updated ``CandidateProfile`` with any contract types promoted to keywords.
    """
    if not overrides:
        return profile

    updates: dict[str, object] = {}
    for key in (
        "experience_level",
        "domains",
        "preferred_locations",
        "keywords",
        "interests",
    ):
        val = overrides.get(key)
        if val:
            updates[key] = val

    contracts = overrides.get("contract_types")
    if isinstance(contracts, list) and contracts:
        updates["contract_types"] = contracts
        raw_base = updates.get("keywords", profile.keywords)
        base_keywords = list(raw_base) if isinstance(raw_base, list) else []
        seen = {str(item).lower() for item in base_keywords}
        for contract in contracts:
            token = str(contract)
            if token.lower() not in seen:
                seen.add(token.lower())
                base_keywords.append(token)
        updates["keywords"] = base_keywords

    return profile.model_copy(update=updates) if updates else profile


def _resolve_hitl_selection(
    jobs: list[JobOffer],
    selection: object,
) -> list[JobOffer]:
    """Resolve a human-in-the-loop selection payload into chosen ``JobOffer`` objects.

    Args:
        jobs: Candidate job offers presented at the HITL review gate.
        selection: User resume payload (``"all"``, list of IDs, or 1-based indices).

    Returns:
        Filtered list of ``JobOffer`` instances selected for evaluation.

    Raises:
        ValueError: If the selection resolves to zero matching jobs when non-empty
            input was given, or has an unsupported format.
    """
    if selection is None:
        return list(jobs)

    if isinstance(selection, str):
        cleaned = selection.strip()
        if not cleaned or cleaned.lower() == "all":
            return list(jobs)
        tokens = [part.strip() for part in cleaned.split(",") if part.strip()]
    elif isinstance(selection, list):
        tokens = [str(item).strip() for item in selection if str(item).strip()]
    else:
        raise ValueError(f"Unsupported HITL selection payload: {selection!r}")

    if not tokens or (len(tokens) == 1 and tokens[0].lower() == "all"):
        return list(jobs)

    selected: list[JobOffer] = []
    seen_ids: set[str] = set()
    by_id = {job.id: job for job in jobs}

    for token in tokens:
        matched: JobOffer | None = None
        if token in by_id:
            matched = by_id[token]
        elif token.isdigit():
            idx = int(token)
            if 1 <= idx <= len(jobs):
                matched = jobs[idx - 1]
        if matched is not None and matched.id not in seen_ids:
            seen_ids.add(matched.id)
            selected.append(matched)

    if not selected:
        raise ValueError("No valid job IDs or indices matched the HITL selection.")
    return selected


def format_match_results_markdown(
    ranked: Sequence[JobMatchResult],
    warnings: Sequence[str] = (),
) -> str:
    """Format ranked ``JobMatchResult`` records into a concise Markdown report.

    Args:
        ranked: Sorted list of scored job matches.
        warnings: Optional non-fatal acquisition warnings.

    Returns:
        Markdown-formatted match ranking summary.
    """
    if not ranked:
        warning_line = f"\n\nWarnings: {'; '.join(warnings)}" if warnings else ""
        return f"No matching job offers were scored.{warning_line}"

    lines = ["## Ranked Job Matches"]
    for idx, item in enumerate(ranked, start=1):
        matching = ", ".join(item.matching_skills) or "none"
        missing = ", ".join(item.missing_skills) or "none"
        url_line = f" — {item.job.url}" if item.job.url else ""
        lines.append(
            f"\n{idx}. **{item.job.title}** @ **{item.job.company}** "
            f"({item.job.location} | {item.job.contract_type}) — "
            f"**{item.score}/100**{url_line}\n"
            f"   - Matching skills: {matching}\n"
            f"   - Missing skills: {missing}\n"
            f"   - Alignment: {item.criteria_alignment}\n"
            f"   - Pitch: {item.tailored_pitch}"
        )
    if warnings:
        lines.append(f"\n_Warnings: {'; '.join(warnings)}_")
    return "\n".join(lines)


class MatchingWorkflow:
    """Deterministic LangGraph workflow for job acquisition, HITL, and fan-out."""

    def __init__(
        self,
        llm_client: SupportsJsonCompletion,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        critic: EvaluationCritic | None = None,
        profile_loader: ProfileLoader | None = None,
        json_job_source: JsonJobSource | None = None,
        offer_loader: SingleOfferLoader | None = None,
        cv_parser: CVProfileParser | None = None,
        on_progress: Callable[[JobOffer], None] | None = None,
    ) -> None:
        """Initialize and compile the matching LangGraph workflow subgraph.

        Args:
            llm_client: LLM client used for CV parsing and offer scoring.
            checkpointer: Optional LangGraph checkpointer (defaults to
                ``InMemorySaver``).
            critic: Optional ``EvaluationCritic`` instance for worker validation.
            profile_loader: Optional JSON profile loader instance.
            json_job_source: Optional local JSON job loader instance.
            offer_loader: Optional single-offer loader for compare mode.
            cv_parser: Optional PDF CV parser instance.
            on_progress: Optional callback invoked when a worker starts an offer.
        """
        self._llm_client = llm_client
        self._worker_graph = build_offer_scoring_loop(
            llm_client=llm_client,
            critic=critic,
        )
        self._checkpointer: BaseCheckpointSaver[Any] = (
            checkpointer if checkpointer is not None else InMemorySaver()
        )
        self._profile_loader = profile_loader or ProfileLoader()
        self._json_job_source = json_job_source or JsonJobSource()
        self._offer_loader = offer_loader or SingleOfferLoader()
        self._cv_parser = cv_parser or CVProfileParser(llm_client=llm_client)
        self._on_progress = on_progress
        self._graph = self._compile_graph()

    @property
    def compiled_graph(self) -> Any:
        """Expose the compiled LangGraph ``StateGraph(MatchingState)``.

        Returns:
            Compiled matching workflow graph suitable for subgraph mounting.
        """
        return self._graph

    def _ingest_profile(self, state: MatchingState) -> dict[str, object]:
        existing = state.get("profile")
        if existing is not None:
            base_profile = existing
        elif state.get("cv_path") is not None:
            base_profile = self._cv_parser.parse_pdf(Path(state["cv_path"]))  # type: ignore[arg-type]
        elif state.get("profile_path") is not None:
            base_profile = self._profile_loader.load(Path(state["profile_path"]))  # type: ignore[arg-type]
        else:
            raise ValueError("Provide a profile, cv_path, or profile_path.")

        overrides = state.get("profile_overrides") or {}
        profile = _apply_overrides_dict(base_profile, dict(overrides))
        return {"profile": profile}

    def _acquire_jobs(self, state: MatchingState) -> dict[str, object]:
        limit = state.get("limit", 5)
        profile = state.get("profile")

        existing_jobs = list(state.get("candidate_jobs") or [])
        if existing_jobs and not state.get("live", False):
            sliced = existing_jobs[:limit] if limit > 0 else existing_jobs
            return {
                "candidate_jobs": sliced,
                "source_names": ["blackboard"],
                "source_counts": {"blackboard": len(sliced)},
            }

        if state.get("live", False):
            sources = state.get("sources") or ["all"]
            aggregator = MultiSourceJobAggregator.from_names(sources)
            jobs = aggregator.fetch_jobs(
                keyword=state.get("keyword"),
                profile=profile,
                limit=limit,
            )
            return {
                "candidate_jobs": jobs,
                "source_names": [s.source_name for s in aggregator.sources],
                "source_counts": dict(aggregator.last_source_counts),
                "warnings": list(aggregator.last_errors),
            }

        jobs_path = state.get("jobs_path")
        if jobs_path is None:
            return {"candidate_jobs": []}
        jobs = self._json_job_source.load_jobs(Path(jobs_path), limit=limit)
        return {
            "candidate_jobs": jobs,
            "source_names": ["local"],
            "source_counts": {"local": len(jobs)},
        }

    def _load_single_offer(self, state: MatchingState) -> dict[str, object]:
        overrides = state.get("offer_overrides") or {}
        title = overrides.get("title")
        company = overrides.get("company")
        location = overrides.get("location")
        contract_type = overrides.get("contract_type")

        offer_url = state.get("offer_url")
        offer_file = state.get("offer_file")
        offer_text = state.get("offer_text")

        if offer_url:
            offer = self._offer_loader.load_from_url(
                offer_url,
                title=title,
                company=company,
                location=location,
                contract_type=contract_type,
            )
        elif offer_file is not None:
            offer = self._offer_loader.load_from_file(
                Path(offer_file),
                title=title,
                company=company,
                location=location,
                contract_type=contract_type,
            )
        elif offer_text:
            offer = self._offer_loader.from_text(
                offer_text,
                title=title or "Provided Job Offer",
                company=company or "Provided Company",
                location=location or "Unspecified",
                contract_type=contract_type or "Unspecified",
            )
        else:
            raise ValueError("Provide --offer-url, --offer-file, or --offer-text.")

        return {
            "candidate_jobs": [offer],
            "source_names": [offer.source],
            "source_counts": {offer.source: 1},
        }

    def _human_review_gate(self, state: MatchingState) -> dict[str, object]:
        jobs = list(state.get("candidate_jobs") or [])
        if not jobs:
            return {"selected_jobs": []}

        if not state.get("enable_hitl", False):
            return {"selected_jobs": jobs}

        payload = {
            "prompt": (
                "Select job IDs or 1-based indices to evaluate "
                "(comma-separated, or 'all')."
            ),
            "jobs": [
                {
                    "index": idx,
                    "id": job.id,
                    "title": job.title,
                    "company": job.company,
                    "location": job.location,
                    "contract_type": job.contract_type,
                    "source": job.source,
                }
                for idx, job in enumerate(jobs, start=1)
            ],
        }
        selection = interrupt(payload)
        chosen = _resolve_hitl_selection(jobs, selection)
        return {"selected_jobs": chosen}

    def _evaluate_worker(self, state: WorkerScoreState) -> dict[str, object]:
        job = state["job"]
        if self._on_progress is not None:
            self._on_progress(job)

        final_state = self._worker_graph.invoke(state)
        result = final_state.get("result")
        if result is None:
            raise LLMClientError(
                f"Worker failed to evaluate job '{job.title}' ({job.id})."
            )
        return {"evaluated_results": [result]}

    def _rank_and_filter(self, state: MatchingState) -> dict[str, object]:
        min_score = state.get("min_score", 0)
        evaluated = list(state.get("evaluated_results") or [])
        filtered = [item for item in evaluated if item.score >= min_score]
        ranked = sorted(filtered, key=lambda item: item.score, reverse=True)
        return {"ranked_results": ranked}

    def _compile_graph(self) -> Any:
        def route_acquisition(state: MatchingState) -> str:
            if state.get("mode") == "compare":
                return "load_single_offer"
            return "acquire_jobs"

        def fan_out_evaluations(state: MatchingState) -> list[Send] | str:
            selected_jobs = list(state.get("selected_jobs") or [])
            profile = state.get("profile")
            if not selected_jobs or profile is None:
                return "rank_and_filter"

            max_retries = max(1, state.get("max_retries", 2))
            return [
                Send(
                    "evaluate_worker",
                    {
                        "profile": profile,
                        "job": job,
                        "max_retries": max_retries,
                        "attempt": 0,
                        "critique_feedback": "",
                        "last_error": "",
                        "result": None,
                        "verdict": None,
                    },
                )
                for job in selected_jobs
            ]

        builder = StateGraph(MatchingState)
        builder.add_node("ingest_profile", self._ingest_profile)
        builder.add_node("acquire_jobs", self._acquire_jobs)
        builder.add_node("load_single_offer", self._load_single_offer)
        builder.add_node("human_review_gate", self._human_review_gate)
        builder.add_node("evaluate_worker", self._evaluate_worker)
        builder.add_node("rank_and_filter", self._rank_and_filter)

        builder.add_edge(START, "ingest_profile")
        builder.add_conditional_edges(
            "ingest_profile",
            route_acquisition,
            {
                "acquire_jobs": "acquire_jobs",
                "load_single_offer": "load_single_offer",
            },
        )
        builder.add_edge("acquire_jobs", "human_review_gate")
        builder.add_edge("load_single_offer", "human_review_gate")
        builder.add_conditional_edges(
            "human_review_gate",
            fan_out_evaluations,
            ["evaluate_worker", "rank_and_filter"],
        )
        builder.add_edge("evaluate_worker", "rank_and_filter")
        builder.add_edge("rank_and_filter", END)

        return builder.compile(checkpointer=self._checkpointer)

    def run(
        self,
        initial_state: MatchingState,
        thread_id: str = "default",
    ) -> dict[str, Any]:
        """Execute the matching workflow from ``initial_state`` on ``thread_id``.

        Args:
            initial_state: Initial ``MatchingState`` payload.
            thread_id: Checkpoint thread identifier for stateful execution.

        Returns:
            Final or interrupted LangGraph state dictionary.
        """
        config = {"configurable": {"thread_id": thread_id}}
        return dict(self._graph.invoke(initial_state, config=config))

    def resume(
        self,
        resume_value: object,
        thread_id: str = "default",
    ) -> dict[str, Any]:
        """Resume an interrupted workflow run with human feedback.

        Args:
            resume_value: Selection payload forwarded to ``Command(resume=...)``.
            thread_id: Checkpoint thread identifier of the paused run.

        Returns:
            Completed LangGraph state dictionary after resuming.
        """
        config = {"configurable": {"thread_id": thread_id}}
        return dict(self._graph.invoke(Command(resume=resume_value), config=config))

    def run_from_blackboard(
        self,
        state: ChatBlackboardState,
        task: AgentTask,
        thread_id: str,
    ) -> tuple[ExecutorTrace, dict[str, Any]]:
        """Execute matching directly from Blackboard state (0 ReAct LLM calls).

        Args:
            state: Current ``ChatBlackboardState`` snapshot.
            task: Delegated ``AgentTask`` carrying optional structured ``params``.
            thread_id: Parent conversation thread ID.

        Returns:
            A ``(trace, blackboard_updates)`` tuple containing the formatted
            ranking summary and updated ``ranked_matches``.
        """
        params = dict(task.params or {})
        user_input = str(state.get("user_input") or "").strip()
        profile = state.get("candidate_profile")
        active_profile_path = str(state.get("active_profile_path") or "").strip()
        profile_path_param = params.get("profile_path")
        profile_path: Path | None = None
        if profile is None:
            if profile_path_param:
                profile_path = Path(str(profile_path_param))
            elif active_profile_path:
                profile_path = Path(active_profile_path)
            else:
                sample = _REPO_ROOT / "examples" / "candidate_profile.json"
                if sample.is_file():
                    profile_path = sample

        blackboard_offers = list(state.get("job_offers") or [])
        active_offers_path = str(state.get("active_offers_path") or "").strip()

        url_match = _URL_RE.search(user_input)
        explicit_compare = params.get("mode") == "compare" or any(
            params.get(k) for k in ("offer_url", "offer_file", "offer_text")
        )
        implicit_compare = (
            not explicit_compare
            and not blackboard_offers
            and not active_offers_path
            and not params.get("live")
            and bool(url_match or ("\n" in user_input and len(user_input) >= 40))
        )
        is_compare = explicit_compare or implicit_compare

        limit = int(params.get("limit") or 5)
        min_score = int(params.get("min_score") or 0)
        max_retries = int(params.get("max_retries") or 2)

        matching_input: MatchingState
        if is_compare:
            offer_url = params.get("offer_url") or (
                url_match.group(0)
                if (url_match and not params.get("offer_text"))
                else None
            )
            offer_file = params.get("offer_file")
            offer_text = params.get("offer_text") or (
                None if (offer_url or offer_file) else user_input
            )
            matching_input = {
                "mode": "compare",
                "profile": profile,
                "profile_path": profile_path,
                "offer_url": str(offer_url) if offer_url else None,
                "offer_file": Path(str(offer_file)) if offer_file else None,
                "offer_text": str(offer_text) if offer_text else None,
                "offer_overrides": {
                    "title": params.get("offer_title"),
                    "company": params.get("offer_company"),
                },
                "max_retries": max_retries,
                "enable_hitl": False,
            }
            tool_name = "compare_cv_to_offer"
        else:
            raw_sources = params.get("sources")
            if isinstance(raw_sources, str):
                sources = [s.strip() for s in raw_sources.split(",") if s.strip()]
            elif isinstance(raw_sources, list):
                sources = [str(s).strip() for s in raw_sources if str(s).strip()]
            else:
                sources = ["all"]

            has_cached_offers = bool(
                blackboard_offers or active_offers_path or params.get("jobs_path")
            )
            live = (
                bool(params["live"])
                if "live" in params and params["live"] is not None
                else not has_cached_offers
            )
            jobs_path: Path | None = None
            candidate_jobs: list[JobOffer] = []
            if not live:
                if params.get("jobs_path"):
                    jobs_path = Path(str(params["jobs_path"]))
                elif blackboard_offers:
                    candidate_jobs = blackboard_offers
                elif active_offers_path:
                    jobs_path = Path(active_offers_path)

            matching_input = {
                "mode": "match",
                "profile": profile,
                "profile_path": profile_path,
                "live": live,
                "sources": sources or ["all"],
                "jobs_path": jobs_path,
                "candidate_jobs": candidate_jobs,
                "keyword": params.get("keyword"),
                "limit": limit,
                "min_score": min_score,
                "max_retries": max_retries,
                "enable_hitl": False,
            }
            tool_name = "match_and_rank_jobs"

        run_id = f"{thread_id}-match-{uuid4().hex[:6]}"
        final_state = self.run(matching_input, thread_id=run_id)
        ranked: list[JobMatchResult] = list(final_state.get("ranked_results") or [])
        warnings: list[str] = list(final_state.get("warnings") or [])
        reply = format_match_results_markdown(ranked, warnings=warnings)

        if is_compare:
            tool_output = (
                {"result": ranked[0].model_dump()} if ranked else {"result": None}
            )
        else:
            tool_output = {
                "count": len(ranked),
                "results": [item.model_dump() for item in ranked],
                "warnings": warnings,
            }

        trace = ExecutorTrace(
            agent="agent_matching",
            instruction=task.instruction,
            reply=reply,
            tool_calls_made=[tool_name],
            tool_outputs=[{"tool": tool_name, "output": tool_output}],
        )
        return trace, {"ranked_matches": ranked}

    def render_mermaid(self, include_worker: bool = False) -> str:
        """Render the compiled LangGraph topology as a Mermaid flowchart string.

        Args:
            include_worker: When ``True``, render the scoring/self-critique
                worker subgraph instead of the top-level matching graph.

        Returns:
            Mermaid syntax string representing the graph.
        """
        graph = self._worker_graph if include_worker else self._graph
        return str(graph.get_graph().draw_mermaid())


# Backwards-compatible aliases
build_evaluation_worker_graph = build_offer_scoring_loop
JobMatchOrchestrator = MatchingWorkflow
