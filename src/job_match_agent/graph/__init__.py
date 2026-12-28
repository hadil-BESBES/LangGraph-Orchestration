"""LangGraph orchestration subpackage for Job-Search-Agent."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from job_match_agent.config import (
    AGENT_REGISTRY,
    AGENT_SPECS_BY_ROLE,
    ALL_AGENT_SPECS,
    EXECUTOR_AGENT_SPECS,
    SCOPING_AGENT_SPEC,
)
from job_match_agent.graph.critique_loop import (
    CritiqueLoopOutcome,
    CritiqueLoopRunner,
    CritiqueLoopState,
    append_revision_feedback,
    build_critique_graph,
)
from job_match_agent.graph.state import (
    ChatBlackboardState,
    MatchingState,
    MultiAgentState,
    OrchestrationState,
    WorkerEvaluationState,
    WorkerScoreState,
)

if TYPE_CHECKING:
    from job_match_agent.agents import (
        ApplicationWorkflow,
        EvaluationCritic,
        JobMatchOrchestrator,
        MatchingWorkflow,
        ReActAgent,
        RouterAgent,
        ScopedExecutorAgent,
        ScopingRouter,
        build_evaluation_worker_graph,
        build_offer_scoring_loop,
    )
    from job_match_agent.graph.main_graph import (
        MainOrchestrator,
        MultiAgentOrchestrator,
    )
    from job_match_agent.graph.tools import TOOL_CATALOG, build_agent_tools

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ApplicationWorkflow": ("job_match_agent.agents", "ApplicationWorkflow"),
    "EvaluationCritic": ("job_match_agent.agents", "EvaluationCritic"),
    "JobMatchOrchestrator": ("job_match_agent.agents", "JobMatchOrchestrator"),
    "MainOrchestrator": ("job_match_agent.graph.main_graph", "MainOrchestrator"),
    "MatchingWorkflow": ("job_match_agent.agents", "MatchingWorkflow"),
    "MultiAgentOrchestrator": (
        "job_match_agent.graph.main_graph",
        "MultiAgentOrchestrator",
    ),
    "ReActAgent": ("job_match_agent.agents", "ReActAgent"),
    "RouterAgent": ("job_match_agent.agents", "RouterAgent"),
    "ScopedExecutorAgent": ("job_match_agent.agents", "ScopedExecutorAgent"),
    "ScopingRouter": ("job_match_agent.agents", "ScopingRouter"),
    "TOOL_CATALOG": ("job_match_agent.graph.tools", "TOOL_CATALOG"),
    "build_agent_tools": ("job_match_agent.graph.tools", "build_agent_tools"),
    "build_evaluation_worker_graph": (
        "job_match_agent.agents",
        "build_evaluation_worker_graph",
    ),
    "build_offer_scoring_loop": ("job_match_agent.agents", "build_offer_scoring_loop"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    from importlib import import_module

    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value


__all__ = [
    "AGENT_REGISTRY",
    "AGENT_SPECS_BY_ROLE",
    "ALL_AGENT_SPECS",
    "ApplicationWorkflow",
    "ChatBlackboardState",
    "CritiqueLoopOutcome",
    "CritiqueLoopRunner",
    "CritiqueLoopState",
    "EXECUTOR_AGENT_SPECS",
    "EvaluationCritic",
    "JobMatchOrchestrator",
    "MainOrchestrator",
    "MatchingState",
    "MatchingWorkflow",
    "MultiAgentOrchestrator",
    "MultiAgentState",
    "OrchestrationState",
    "ReActAgent",
    "RouterAgent",
    "SCOPING_AGENT_SPEC",
    "ScopedExecutorAgent",
    "ScopingRouter",
    "TOOL_CATALOG",
    "WorkerEvaluationState",
    "WorkerScoreState",
    "append_revision_feedback",
    "build_agent_tools",
    "build_critique_graph",
    "build_evaluation_worker_graph",
    "build_offer_scoring_loop",
]
