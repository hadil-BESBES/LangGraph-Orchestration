"""Profile ReAct agent builder (local RGPD CV parsing & profile updates)."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool

from job_match_agent.agents.react_agent import ReActAgent
from job_match_agent.config.agent_registry import AGENT_REGISTRY
from job_match_agent.models import CandidateProfile


def compact_profile_summary(profile: CandidateProfile) -> str:
    """Build a compact single-line summary of key CandidateProfile fields.

    Args:
        profile: Validated ``CandidateProfile`` instance.

    Returns:
        Concise summary string for session context passed to ``scoping_agent``.
    """
    roles = ", ".join(profile.target_roles or [profile.title])
    contracts = ", ".join(profile.contract_types) or "unspecified contracts"
    locations = ", ".join(profile.preferred_locations) or "unspecified location"
    mobility = f" | Mobility: {profile.mobility}" if profile.mobility else ""
    return (
        f"{profile.name} | Roles: {roles} | {contracts} | "
        f"{profile.experience_level} ({profile.years_experience} yrs) | "
        f"Locations: {locations}{mobility}"
    )


def build_profile_agent(
    all_tools: Sequence[BaseTool],
    chat_model: BaseChatModel,
) -> ReActAgent:
    """Build the isolated ``agent_profile`` ReAct agent subgraph.

    Args:
        all_tools: Pool of all registered job-search ``BaseTool`` instances.
        chat_model: Chat model bound strictly to the 3 profile tools.

    Returns:
        Configured ``ReActAgent`` for CV import, viewing, and profile edits.
    """
    return ReActAgent(
        spec=AGENT_REGISTRY["agent_profile"],
        all_tools=all_tools,
        chat_model=chat_model,
    )
