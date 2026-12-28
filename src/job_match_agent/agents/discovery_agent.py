"""Discovery ReAct agent builder with RGPD PII-redacted search context."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool

from job_match_agent.agents.react_agent import ReActAgent
from job_match_agent.config.agent_registry import AGENT_REGISTRY
from job_match_agent.models import CandidateProfile


def redact_profile_for_discovery(profile: CandidateProfile) -> dict[str, Any]:
    """Project only non-PII job-search criteria from a ``CandidateProfile``.

    Strips candidate ``name``, ``experiences``, ``education``, ``certifications``,
    ``summary``, and ``languages`` so discovery calls enforce RGPD data
    minimization.

    Args:
        profile: Validated ``CandidateProfile`` containing full candidate data.

    Returns:
        Dictionary containing strictly non-PII search criteria fields.
    """
    return {
        "target_roles": list(
            profile.target_roles or ([profile.title] if profile.title else [])
        ),
        "skills": list(profile.skills),
        "preferred_locations": list(profile.preferred_locations),
        "mobility": profile.mobility,
        "contract_types": list(profile.contract_types),
        "work_modes": list(profile.work_modes),
        "experience_level": profile.experience_level,
        "domains": list(profile.domains),
        "excluded_terms": list(profile.excluded_terms),
    }


def format_redacted_discovery_context(profile: CandidateProfile) -> str:
    """Format PII-redacted search criteria as compact text for discovery.

    Args:
        profile: Validated ``CandidateProfile`` to project.

    Returns:
        Formatted text block containing strictly non-PII search criteria.
    """
    projected = redact_profile_for_discovery(profile)
    return (
        "Redacted Search Criteria (RGPD — no PII):\n"
        f"{json.dumps(projected, ensure_ascii=False)}"
    )


def build_discovery_agent(
    all_tools: Sequence[BaseTool],
    chat_model: BaseChatModel,
) -> ReActAgent:
    """Build the isolated ``agent_discovery`` ReAct agent subgraph.

    Args:
        all_tools: Pool of all registered job-search ``BaseTool`` instances.
        chat_model: Chat model bound strictly to the 3 discovery tools.

    Returns:
        Configured ``ReActAgent`` for job board search and company research.
    """
    return ReActAgent(
        spec=AGENT_REGISTRY["agent_discovery"],
        all_tools=all_tools,
        chat_model=chat_model,
    )
