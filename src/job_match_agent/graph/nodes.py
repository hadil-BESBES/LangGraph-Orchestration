"""LangGraph node implementations for job matching, self-critique, and HITL."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from langgraph.types import interrupt
from pydantic import ValidationError

from job_match_agent.cv_parser import CVProfileParser
from job_match_agent.graph.state import OrchestrationState, WorkerEvaluationState
from job_match_agent.job_source import (
    JsonJobSource,
    MultiSourceJobAggregator,
    ProfileLoader,
)
from job_match_agent.llm_client import LLMClientError, SupportsJsonCompletion
from job_match_agent.matcher import JobMatchAgent
from job_match_agent.matching.text import (
    SENIORITY_RANK,
    contains_term,
    infer_offer_seniority_rank,
    matches_any_synonym,
)
from job_match_agent.models import (
    CandidateProfile,
    CritiqueVerdict,
    JobMatchResult,
    JobOffer,
    LLMJobEvaluation,
)
from job_match_agent.offer_loader import SingleOfferLoader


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
    Callable[[WorkerEvaluationState], dict[str, object]],
    Callable[[WorkerEvaluationState], dict[str, object]],
]:
    """Create the ``evaluate_offer`` and ``critique_evaluation`` worker callables.

    Args:
        llm_client: Injected LLM client used for scoring job offers.
        critic: Validator checking output quality and score consistency.

    Returns:
        A ``(evaluate_offer, critique_evaluation)`` node function tuple.
    """
    matcher = JobMatchAgent(llm_client=llm_client)

    def evaluate_offer(state: WorkerEvaluationState) -> dict[str, object]:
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
        system_prompt, user_prompt = matcher.build_prompts(profile, job)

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

    def critique_evaluation(state: WorkerEvaluationState) -> dict[str, object]:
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


class OrchestrationNodes:
    """Dependency-injected collection of LangGraph workflow node callables."""

    def __init__(
        self,
        llm_client: SupportsJsonCompletion,
        worker_graph: Any,
        profile_loader: ProfileLoader | None = None,
        json_job_source: JsonJobSource | None = None,
        offer_loader: SingleOfferLoader | None = None,
        cv_parser: CVProfileParser | None = None,
        on_progress: Callable[[JobOffer], None] | None = None,
    ) -> None:
        """Initialize orchestration node handlers with injected services.

        Args:
            llm_client: LLM client used for CV parsing and worker evaluation.
            worker_graph: Compiled ``WorkerEvaluationState`` subgraph.
            profile_loader: Optional JSON profile loader instance.
            json_job_source: Optional local JSON job loader instance.
            offer_loader: Optional single-offer loader for compare mode.
            cv_parser: Optional PDF CV parser instance.
            on_progress: Optional callback invoked when a worker starts an offer.
        """
        self._llm_client = llm_client
        self._worker_graph = worker_graph
        self._profile_loader = profile_loader or ProfileLoader()
        self._json_job_source = json_job_source or JsonJobSource()
        self._offer_loader = offer_loader or SingleOfferLoader()
        self._cv_parser = cv_parser or CVProfileParser(llm_client=llm_client)
        self._on_progress = on_progress

    def ingest_profile(self, state: OrchestrationState) -> dict[str, object]:
        """Load the candidate profile from state, PDF CV, or JSON and apply overrides.

        Args:
            state: Current top-level orchestration state.

        Returns:
            Partial state update containing the normalized ``profile``.

        Raises:
            ValueError: If no profile, CV path, or profile path is provided.
        """
        existing = state.get("profile")
        if existing is not None:
            base_profile = existing
        elif state.get("cv_path") is not None:
            cv_path = Path(state["cv_path"])  # type: ignore[arg-type]
            base_profile = self._cv_parser.parse_pdf(cv_path)
        elif state.get("profile_path") is not None:
            profile_path = Path(state["profile_path"])  # type: ignore[arg-type]
            base_profile = self._profile_loader.load(profile_path)
        else:
            raise ValueError("Provide a profile, cv_path, or profile_path.")

        overrides = state.get("profile_overrides") or {}
        profile = _apply_overrides_dict(base_profile, dict(overrides))
        return {"profile": profile}

    def acquire_jobs(self, state: OrchestrationState) -> dict[str, object]:
        """Fetch job offers from live public APIs or a local JSON file.

        Args:
            state: Current orchestration state containing source options and profile.

        Returns:
            Partial state update with ``candidate_jobs``, source metadata, and warnings.
        """
        limit = state.get("limit", 5)
        profile = state.get("profile")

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

    def load_single_offer(self, state: OrchestrationState) -> dict[str, object]:
        """Load one job offer from URL, file, or inline text for compare mode.

        Args:
            state: Current orchestration state specifying one offer input source.

        Returns:
            Partial state update containing the single-item ``candidate_jobs`` list.

        Raises:
            ValueError: If none of ``offer_url``, ``offer_file``, or ``offer_text``
                is supplied.
        """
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

    def human_review_gate(self, state: OrchestrationState) -> dict[str, object]:
        """Optionally pause via LangGraph ``interrupt()`` so a human selects jobs.

        Args:
            state: Current orchestration state containing ``candidate_jobs``.

        Returns:
            Partial state update with ``selected_jobs`` approved for fan-out.
        """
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

    def evaluate_worker(self, state: WorkerEvaluationState) -> dict[str, object]:
        """Execute the compiled self-critique worker subgraph for one job offer.

        Args:
            state: Per-offer ``WorkerEvaluationState`` dispatched via ``Send``.

        Returns:
            Partial state update appending the validated ``JobMatchResult`` to
            ``evaluated_results``.

        Raises:
            LLMClientError: If the worker finishes without a valid result.
        """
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

    def rank_and_filter(self, state: OrchestrationState) -> dict[str, object]:
        """Filter evaluated matches by ``min_score`` and sort descending by score.

        Args:
            state: Orchestration state containing ``evaluated_results``.

        Returns:
            Partial state update containing ``ranked_results``.
        """
        min_score = state.get("min_score", 0)
        evaluated = list(state.get("evaluated_results") or [])
        filtered = [item for item in evaluated if item.score >= min_score]
        ranked = sorted(filtered, key=lambda item: item.score, reverse=True)
        return {"ranked_results": ranked}
