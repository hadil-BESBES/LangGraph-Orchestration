"""Configuration models and agent registry for Job-Search-Agent."""

from job_match_agent.config.agent_registry import (
    AGENT_REGISTRY,
    AGENT_SPECS_BY_ROLE,
    ALL_AGENT_SPECS,
    EXECUTOR_AGENT_SPECS,
    GREETING_SECTION_TITLES,
    SCOPING_AGENT_SPEC,
    TOOL_MENU_LABELS,
)
from job_match_agent.config.llm_config import (
    AGENT_LLM_ENV_PREFIXES,
    AgentLLMSettings,
    AgentRole,
    AgentSpec,
    ExecutionMode,
    ExecutorAgentRole,
    LLMSettings,
    ScopingAction,
)

__all__ = [
    "AGENT_LLM_ENV_PREFIXES",
    "AGENT_REGISTRY",
    "AGENT_SPECS_BY_ROLE",
    "ALL_AGENT_SPECS",
    "AgentLLMSettings",
    "AgentRole",
    "AgentSpec",
    "EXECUTOR_AGENT_SPECS",
    "ExecutionMode",
    "ExecutorAgentRole",
    "GREETING_SECTION_TITLES",
    "LLMSettings",
    "SCOPING_AGENT_SPEC",
    "ScopingAction",
    "TOOL_MENU_LABELS",
]
