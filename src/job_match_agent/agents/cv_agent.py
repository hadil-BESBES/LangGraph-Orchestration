"""CV & ATS ReAct agent builder (ATS audits & skill-gap coaching)."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool

from job_match_agent.agents.react_agent import ReActAgent
from job_match_agent.config.agent_registry import AGENT_REGISTRY


def build_cv_agent(
    all_tools: Sequence[BaseTool],
    chat_model: BaseChatModel,
) -> ReActAgent:
    """Build the isolated ``agent_cv`` ReAct agent subgraph.

    Args:
        all_tools: Pool of all registered job-search ``BaseTool`` instances.
        chat_model: Chat model bound strictly to ``check_cv_ats`` and
            ``analyze_skill_gaps``.

    Returns:
        Configured ``ReActAgent`` for ATS compatibility audits and coaching.
    """
    return ReActAgent(
        spec=AGENT_REGISTRY["agent_cv"],
        all_tools=all_tools,
        chat_model=chat_model,
    )
