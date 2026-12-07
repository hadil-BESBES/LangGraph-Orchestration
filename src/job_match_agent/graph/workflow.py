"""Compiled LangGraph state graphs for job evaluation and orchestration."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send

from job_match_agent.cv_parser import CVProfileParser
from job_match_agent.graph.nodes import (
    EvaluationCritic,
    OrchestrationNodes,
    build_worker_nodes,
)
from job_match_agent.graph.state import OrchestrationState, WorkerEvaluationState
from job_match_agent.job_source import JsonJobSource, ProfileLoader
from job_match_agent.llm_client import SupportsJsonCompletion
from job_match_agent.models import JobOffer
from job_match_agent.offer_loader import SingleOfferLoader


def build_evaluation_worker_graph(
    llm_client: SupportsJsonCompletion,
    critic: EvaluationCritic | None = None,
) -> Any:
    """Build and compile the single-offer evaluation and self-critique subgraph.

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

    def route_after_critique(state: WorkerEvaluationState) -> str:
        """Route to retry or finish based on the critique verdict and retry budget.

        Args:
            state: Current worker subgraph state after ``critique_evaluation``.

        Returns:
            ``"retry"`` when critique failed with remaining retries, else ``"done"``.
        """
        verdict = state.get("verdict")
        attempt = state.get("attempt", 1)
        max_retries = max(1, state.get("max_retries", 2))
        if verdict is not None and not verdict.passed and attempt < max_retries:
            return "retry"
        return "done"

    builder = StateGraph(WorkerEvaluationState)
    builder.add_node("evaluate_offer", evaluate_offer)
    builder.add_node("critique_evaluation", critique_evaluation)

    builder.add_edge(START, "evaluate_offer")
    builder.add_edge("evaluate_offer", "critique_evaluation")
    builder.add_conditional_edges(
        "critique_evaluation",
        route_after_critique,
        {
            "retry": "evaluate_offer",
            "done": END,
        },
    )
    return builder.compile()


class JobMatchOrchestrator:
    """Stateful LangGraph orchestrator combining acquisition, HITL, and fan-out."""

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
        """Initialize and compile the top-level LangGraph orchestration workflow.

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
        self._worker_graph = build_evaluation_worker_graph(
            llm_client=llm_client,
            critic=critic,
        )
        self._checkpointer: BaseCheckpointSaver[Any] = (
            checkpointer if checkpointer is not None else InMemorySaver()
        )
        self._nodes = OrchestrationNodes(
            llm_client=llm_client,
            worker_graph=self._worker_graph,
            profile_loader=profile_loader,
            json_job_source=json_job_source,
            offer_loader=offer_loader,
            cv_parser=cv_parser,
            on_progress=on_progress,
        )
        self._graph = self._compile_graph()

    def _compile_graph(self) -> Any:
        """Construct and compile the main ``OrchestrationState`` graph.

        Returns:
            Compiled top-level LangGraph workflow bound to ``self._checkpointer``.
        """

        def route_acquisition(state: OrchestrationState) -> str:
            """Select job acquisition path based on execution mode.

            Args:
                state: Current orchestration state after profile ingestion.

            Returns:
                ``"load_single_offer"`` for compare mode, else ``"acquire_jobs"``.
            """
            if state.get("mode") == "compare":
                return "load_single_offer"
            return "acquire_jobs"

        def fan_out_evaluations(state: OrchestrationState) -> list[Send] | str:
            """Dispatch selected offers to parallel worker nodes via ``Send``.

            Args:
                state: Current orchestration state after ``human_review_gate``.

            Returns:
                List of ``Send`` instructions targeting ``evaluate_worker``, or
                ``"rank_and_filter"`` when no offers were selected.
            """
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

        builder = StateGraph(OrchestrationState)
        builder.add_node("ingest_profile", self._nodes.ingest_profile)
        builder.add_node("acquire_jobs", self._nodes.acquire_jobs)
        builder.add_node("load_single_offer", self._nodes.load_single_offer)
        builder.add_node("human_review_gate", self._nodes.human_review_gate)
        builder.add_node("evaluate_worker", self._nodes.evaluate_worker)
        builder.add_node("rank_and_filter", self._nodes.rank_and_filter)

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
        initial_state: OrchestrationState,
        thread_id: str = "default",
    ) -> dict[str, Any]:
        """Execute the orchestration graph from ``initial_state`` on ``thread_id``.

        Args:
            initial_state: Initial ``OrchestrationState`` payload.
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
        """Resume an interrupted orchestration run with human feedback.

        Args:
            resume_value: Selection payload forwarded to ``Command(resume=...)``.
            thread_id: Checkpoint thread identifier of the paused run.

        Returns:
            Completed LangGraph state dictionary after resuming.
        """
        config = {"configurable": {"thread_id": thread_id}}
        return dict(self._graph.invoke(Command(resume=resume_value), config=config))

    def render_mermaid(self, include_worker: bool = False) -> str:
        """Render the compiled LangGraph topology as a Mermaid flowchart string.

        Args:
            include_worker: When ``True``, render the evaluation/self-critique
                worker subgraph instead of the top-level orchestrator graph.

        Returns:
            Mermaid diagram definition text.
        """
        target = self._worker_graph if include_worker else self._graph
        return str(target.get_graph().draw_mermaid())
