"""Offline unit tests for CritiqueLoopRunner and feedback helpers."""

from __future__ import annotations

import pytest

from job_match_agent.graph.critique_loop import (
    CritiqueLoopRunner,
    append_revision_feedback,
)
from job_match_agent.models import CritiqueVerdict
from job_match_agent.services.llm_client import LLMClientError


def test_append_revision_feedback_blank_and_non_blank() -> None:
    """append_revision_feedback preserves blank prompts and appends numbered hints."""
    assert append_revision_feedback("Base prompt", "", attempt=2) == "Base prompt"
    assert append_revision_feedback("Base prompt", "   \n  ", attempt=2) == (
        "Base prompt"
    )

    revised = append_revision_feedback("Base prompt", "Fix missing key", attempt=2)
    assert "Revision feedback from previous attempt (1):" in revised
    assert "Fix missing key" in revised
    assert "strictly valid JSON" in revised


def test_critique_loop_runner_retries_llm_errors_and_raises_on_final_attempt() -> None:
    """CritiqueLoopRunner retries transient LLMClientError and re-raises final cap."""
    seen_feedback: list[str] = []
    attached: list[tuple[str, bool]] = []

    def generate_flaky(ctx: str, feedback: str, attempt: int) -> str:
        del ctx
        seen_feedback.append(feedback)
        if attempt == 1:
            raise LLMClientError("bad json")
        return "ok"

    def critique_ok(ctx: str, result: str) -> CritiqueVerdict:
        del ctx, result
        return CritiqueVerdict(passed=True, issues=[], feedback="Looks solid.")

    def attach(result: str, verdict: CritiqueVerdict) -> str:
        attached.append((result, verdict.passed))
        return f"{result}:{verdict.feedback}"

    runner = CritiqueLoopRunner(
        generate_node="custom_gen",
        critique_node="custom_crit",
        generate_fn=generate_flaky,
        critique_fn=critique_ok,
        attach_verdict=attach,
    )

    outcome = runner.run("input", max_retries=2)
    assert outcome.attempts == 2
    assert outcome.verdict is not None
    assert outcome.verdict.passed is True
    assert outcome.result == "ok:Looks solid."
    assert attached == [("ok", True)]
    assert "JSON/schema validation" in seen_feedback[1]

    def generate_always_bad(ctx: str, feedback: str, attempt: int) -> str:
        del ctx, feedback, attempt
        raise LLMClientError("still broken")

    failing_runner = CritiqueLoopRunner(
        generate_node="custom_gen",
        critique_node="custom_crit",
        generate_fn=generate_always_bad,
        critique_fn=critique_ok,
    )
    with pytest.raises(LLMClientError, match="still broken"):
        failing_runner.run("input", max_retries=2)

    mermaid = runner.render_mermaid()
    assert "custom_gen" in mermaid
    assert "custom_crit" in mermaid
