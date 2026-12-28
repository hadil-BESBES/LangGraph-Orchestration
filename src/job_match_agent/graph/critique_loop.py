"""Reusable LangGraph generate -> critique -> retry loop orchestration."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from job_match_agent.models import CritiqueVerdict
from job_match_agent.services.llm_client import LLMClientError


def append_revision_feedback(
    user_prompt: str,
    feedback: str,
    attempt: int,
) -> str:
    """Append critique revision feedback to a prompt on retry attempts.

    Args:
        user_prompt: Base user prompt payload for the current attempt.
        feedback: Revision instructions returned by the previous critique.
        attempt: 1-based attempt number currently being executed.

    Returns:
        Original ``user_prompt`` when ``feedback`` is blank, otherwise a prompt
        including the previous attempt's revision instructions.
    """
    cleaned = feedback.strip()
    if not cleaned:
        return user_prompt
    return (
        f"{user_prompt}\n\n"
        f"Revision feedback from previous attempt ({attempt - 1}):\n"
        f"{cleaned}\n"
        "Fix every issue above and return strictly valid JSON."
    )


def build_critique_graph(
    state_schema: type[Any],
    *,
    generate_node: str,
    critique_node: str,
    generate_fn: Callable[[Any], dict[str, object]],
    critique_fn: Callable[[Any], dict[str, object]],
) -> Any:
    """Compile a two-node ``generate -> critique -> (retry | done)`` graph.

    Args:
        state_schema: LangGraph state ``TypedDict`` class used by the subgraph.
        generate_node: Node name registered for generation.
        critique_node: Node name registered for self-critique validation.
        generate_fn: Node callable executing one generation attempt.
        critique_fn: Node callable evaluating the latest generated result.

    Returns:
        Compiled LangGraph ``StateGraph`` enforcing bounded retry routing.
    """

    def route_after_critique(state: dict[str, Any]) -> str:
        """Route to retry or finish based on the critique verdict and budget.

        Args:
            state: Current graph state after ``critique_node`` completes.

        Returns:
            ``"retry"`` when critique failed with remaining retries, else
            ``"done"``.
        """
        verdict = state.get("verdict")
        attempt = state.get("attempt", 1)
        max_retries = max(1, state.get("max_retries", 2))
        if verdict is not None and not verdict.passed and attempt < max_retries:
            return "retry"
        return "done"

    builder = StateGraph(state_schema)
    builder.add_node(generate_node, generate_fn)
    builder.add_node(critique_node, critique_fn)

    builder.add_edge(START, generate_node)
    builder.add_edge(generate_node, critique_node)
    builder.add_conditional_edges(
        critique_node,
        route_after_critique,
        {
            "retry": generate_node,
            "done": END,
        },
    )
    return builder.compile()


class CritiqueLoopState(TypedDict):
    """Generic state schema backing ``CritiqueLoopRunner``.

    Attributes:
        context (Any): Domain-specific immutable input bundle passed to nodes.
        max_retries (int): Maximum generation attempts allowed.
        attempt (int): Current 1-based attempt counter.
        critique_feedback (str): Revision guidance from the previous attempt.
        last_error (str): Last error message when JSON/schema validation failed.
        result (Any): Latest generated domain result, or ``None`` on error.
        verdict (CritiqueVerdict | None): Latest quality critique verdict.
    """

    context: Any
    max_retries: int
    attempt: int
    critique_feedback: str
    last_error: str
    result: Any
    verdict: CritiqueVerdict | None


@dataclass(frozen=True)
class CritiqueLoopOutcome[TResult]:
    """Final outcome returned by ``CritiqueLoopRunner.run``.

    Attributes:
        result (TResult | None): Final generated artifact, or ``None`` if no
            attempt produced a valid result.
        verdict (CritiqueVerdict | None): Critique verdict for the last attempt.
        attempts (int): Total number of generation attempts executed.
    """

    result: TResult | None
    verdict: CritiqueVerdict | None
    attempts: int


class CritiqueLoopRunner[TContext, TResult]:
    """Reusable LangGraph runner for bounded generate-and-critique loops."""

    def __init__(
        self,
        *,
        generate_node: str,
        critique_node: str,
        generate_fn: Callable[[TContext, str, int], TResult],
        critique_fn: Callable[[TContext, TResult], CritiqueVerdict],
        attach_verdict: Callable[[TResult, CritiqueVerdict], TResult] | None = None,
        failure_label: str = "Generation",
    ) -> None:
        """Compile a reusable generate -> critique -> retry subgraph.

        Args:
            generate_node: LangGraph node name for the generation step.
            critique_node: LangGraph node name for the critique step.
            generate_fn: Callback accepting ``(context, feedback, attempt)``
                and returning a validated result object.
            critique_fn: Callback accepting ``(context, result)`` and returning
                a ``CritiqueVerdict``.
            attach_verdict: Optional callback attaching critique feedback onto
                the result object after validation.
            failure_label: Fallback label used when an attempt produces no
                result and no error message is recorded.
        """
        self._generate_node = generate_node
        self._critique_node = critique_node
        self._generate_fn = generate_fn
        self._critique_fn = critique_fn
        self._attach_verdict = attach_verdict
        self._failure_label = failure_label
        self._graph = self._compile()

    def _compile(self) -> Any:
        """Compile the internal ``CritiqueLoopState`` graph.

        Returns:
            Compiled LangGraph ``StateGraph`` executing the retry loop.
        """

        def run_generate(state: CritiqueLoopState) -> dict[str, object]:
            """Execute one generation attempt and capture retryable errors.

            Args:
                state: Current ``CritiqueLoopState`` for this run.

            Returns:
                Partial state update containing ``attempt``, ``result``, and
                any captured error/feedback metadata.

            Raises:
                LLMClientError: If the final allowed attempt fails.
            """
            attempt = state.get("attempt", 0) + 1
            max_retries = max(1, state.get("max_retries", 2))
            feedback = state.get("critique_feedback", "")
            try:
                result = self._generate_fn(state["context"], feedback, attempt)
            except LLMClientError as exc:
                if attempt >= max_retries:
                    raise
                return {
                    "attempt": attempt,
                    "result": None,
                    "last_error": str(exc),
                    "critique_feedback": (
                        f"Previous attempt failed JSON/schema validation: {exc}. "
                        "Return strictly valid JSON with all required keys."
                    ),
                }
            return {
                "attempt": attempt,
                "result": result,
                "last_error": "",
            }

        def run_critique(state: CritiqueLoopState) -> dict[str, object]:
            """Validate the latest generated result and attach verdict notes.

            Args:
                state: Current ``CritiqueLoopState`` after generation.

            Returns:
                Partial state update with ``verdict``, optional updated
                ``result``, and ``critique_feedback``.
            """
            result = state.get("result")
            if result is None:
                error_msg = state.get("last_error") or f"{self._failure_label} failed."
                verdict = CritiqueVerdict(
                    passed=False,
                    issues=[error_msg],
                    feedback=state.get("critique_feedback", error_msg),
                )
                return {
                    "verdict": verdict,
                    "critique_feedback": verdict.feedback,
                }

            verdict = self._critique_fn(state["context"], result)
            updates: dict[str, object] = {
                "verdict": verdict,
                "critique_feedback": verdict.feedback,
            }
            if self._attach_verdict is not None:
                updates["result"] = self._attach_verdict(result, verdict)
            return updates

        return build_critique_graph(
            CritiqueLoopState,
            generate_node=self._generate_node,
            critique_node=self._critique_node,
            generate_fn=run_generate,
            critique_fn=run_critique,
        )

    def run(
        self,
        context: TContext,
        max_retries: int = 2,
    ) -> CritiqueLoopOutcome[TResult]:
        """Execute the compiled generate -> critique loop for ``context``.

        Args:
            context: Immutable domain input bundle passed to callbacks.
            max_retries: Maximum number of generation attempts (default: ``2``).

        Returns:
            ``CritiqueLoopOutcome`` containing the final result, verdict, and
            attempt count.
        """
        final_state = self._graph.invoke(
            {
                "context": context,
                "max_retries": max(1, max_retries),
                "attempt": 0,
                "critique_feedback": "",
                "last_error": "",
                "result": None,
                "verdict": None,
            }
        )
        return CritiqueLoopOutcome(
            result=final_state.get("result"),
            verdict=final_state.get("verdict"),
            attempts=int(final_state.get("attempt", 1)),
        )

    def render_mermaid(self) -> str:
        """Render the compiled self-critique subgraph as a Mermaid flowchart.

        Returns:
            Mermaid flowchart definition string.
        """
        return str(self._graph.get_graph().draw_mermaid())
