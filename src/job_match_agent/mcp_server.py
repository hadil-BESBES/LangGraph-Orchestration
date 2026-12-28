"""Model Context Protocol (MCP) server exposing the 11 job-search tools."""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Literal

from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer

from job_match_agent.agents.matching_workflow import MatchingWorkflow
from job_match_agent.config.llm_config import (
    AGENT_LLM_ENV_PREFIXES,
    AgentLLMSettings,
    AgentRole,
    LLMSettings,
)
from job_match_agent.graph.tools import TOOL_CATALOG, build_agent_tools
from job_match_agent.services.llm_client import (
    LangChainOpenAIClient,
    SupportsJsonCompletion,
)

MCP_SERVER_NAME = "job-search-agent"

MCP_SERVER_INSTRUCTIONS = (
    "Job-Search-Agent exposes 11 focused LangGraph job-search tools: "
    "list_job_sources, search_job_offers, import_cv_profile, "
    "get_candidate_profile, update_candidate_profile, "
    "match_and_rank_jobs, compare_cv_to_offer, draft_application, "
    "analyze_skill_gaps, research_company, and check_cv_ats. "
    "Always call these tools for job board lookups, CV parsing, profile "
    "viewing/updating, ATS audits, company research, skill-gap roadmaps, or "
    "application drafts, and never invent scores, job listings, or candidate "
    "credentials not returned by a tool."
)

TransportMode = Literal["stdio", "streamable-http", "sse"]


def create_mcp_server(
    llm_client: SupportsJsonCompletion | None = None,
    settings: LLMSettings | None = None,
    orchestrator: MatchingWorkflow | None = None,
    server_name: str = MCP_SERVER_NAME,
    agent_llm_settings: AgentLLMSettings | None = None,
) -> MCPServer:
    """Create and configure the ``job-search-agent`` MCP server.

    Registers all 11 tools from ``build_agent_tools()`` with descriptions mapped
    from ``TOOL_CATALOG``. Zero-LLM tools (``list_job_sources``,
    ``search_job_offers``, ``get_candidate_profile``,
    ``update_candidate_profile``, ``research_company`` without ``summarize``,
    and ``check_cv_ats`` with ``use_llm=False``) execute without contacting an
    LLM.

    Args:
        llm_client: Optional custom LLM client implementing
            ``SupportsJsonCompletion``. When omitted, builds per-role
            ``LangChainOpenAIClient`` instances from ``agent_llm_settings``.
        settings: Optional shared ``LLMSettings`` fallback when
            ``agent_llm_settings`` is omitted.
        orchestrator: Optional pre-built ``MatchingWorkflow`` instance.
        server_name: Public MCP server name advertised to clients.
        agent_llm_settings: Optional resolved per-agent LLM settings routing each
            MCP tool to its specialized agent model and key.

    Returns:
        A configured ``MCPServer`` instance exposing all 11 job-search tools.

    Raises:
        RuntimeError: If any built LangChain tool lacks an underlying callable
            ``func`` attribute.
    """
    active_agent_settings = agent_llm_settings or (
        AgentLLMSettings.from_default(settings)
        if settings is not None
        else AgentLLMSettings.from_env()
    )
    active_settings = settings or active_agent_settings.default

    if llm_client is not None:
        active_llm_client = llm_client
        clients_by_role: dict[AgentRole, SupportsJsonCompletion] | None = None
    else:
        clients_by_role = {
            role: LangChainOpenAIClient(settings=active_agent_settings.for_role(role))
            for role in AGENT_LLM_ENV_PREFIXES
        }
        active_llm_client = clients_by_role["scoping_agent"]

    agent_tools = build_agent_tools(
        llm_client=active_llm_client,
        settings=active_settings,
        orchestrator=orchestrator,
        llm_clients_by_role=clients_by_role,
        agent_llm_settings=active_agent_settings,
    )
    catalog_descriptions = {
        descriptor.name: descriptor.description for descriptor in TOOL_CATALOG
    }

    server = MCPServer(
        name=server_name,
        instructions=MCP_SERVER_INSTRUCTIONS,
    )
    for tool_obj in agent_tools:
        tool_func = getattr(tool_obj, "func", None)
        if tool_func is None or not callable(tool_func):
            raise RuntimeError(
                f"Tool '{tool_obj.name}' does not expose a callable 'func'."
            )
        description = catalog_descriptions.get(tool_obj.name, tool_obj.description)
        server.add_tool(
            tool_func,
            name=tool_obj.name,
            description=description,
        )

    return server


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the MCP server entrypoint.

    Returns:
        Configured ``argparse.ArgumentParser`` supporting transport and LLM
        endpoint overrides.
    """
    parser = argparse.ArgumentParser(
        prog="job-agent-mcp",
        description=(
            "Run the job-search-agent MCP server over stdio, streamable-http, or sse."
        ),
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http", "sse"],
        default="stdio",
        help="MCP transport protocol to serve (default: stdio).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface for HTTP/SSE transports (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="TCP port for HTTP/SSE transports (default: 8000).",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Override LLM_BASE_URL for LLM-backed MCP tools.",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Override LLM_API_KEY for LLM-backed MCP tools.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override LLM_MODEL for LLM-backed MCP tools.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Override LLM_TEMPERATURE (0.0-2.0) for LLM-backed MCP tools.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the ``job-search-agent`` MCP server from the command line.

    Logs are directed exclusively to ``sys.stderr`` so ``sys.stdout`` stays
    clean for MCP JSON-RPC frames over ``stdio``.

    Args:
        argv: Optional list of CLI argument strings. Defaults to ``sys.argv``.

    Returns:
        Process exit status code (``0`` on clean shutdown).
    """
    load_dotenv()
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)

    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    base_agent_settings = AgentLLMSettings.from_env()
    resolved_agent_settings = base_agent_settings.with_global_override(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        temperature=args.temperature,
    )
    server = create_mcp_server(
        settings=resolved_agent_settings.default,
        agent_llm_settings=resolved_agent_settings,
    )

    transport: TransportMode = args.transport
    if transport == "stdio":
        server.run(transport="stdio")
    else:
        server.run(transport=transport, host=args.host, port=args.port)
    return 0
