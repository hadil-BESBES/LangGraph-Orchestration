"""Model Context Protocol (MCP) server exposing the 9 job-search tools."""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Literal

from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer

from job_match_agent.graph.tools import TOOL_CATALOG, build_agent_tools
from job_match_agent.graph.workflow import JobMatchOrchestrator
from job_match_agent.llm_client import LangChainOpenAIClient, SupportsJsonCompletion
from job_match_agent.models import LLMSettings

MCP_SERVER_NAME = "job-search-agent"

MCP_SERVER_INSTRUCTIONS = (
    "Job-Search-Agent exposes 9 focused LangGraph job-search tools: "
    "list_job_sources, search_job_offers, import_cv_profile, "
    "match_and_rank_jobs, compare_cv_to_offer, draft_application, "
    "analyze_skill_gaps, research_company, and check_cv_ats. "
    "Always call these tools for job board lookups, CV parsing, ATS audits, "
    "company research, skill-gap roadmaps, or application drafts, and never "
    "invent scores, job listings, or candidate credentials not returned by a tool."
)

TransportMode = Literal["stdio", "streamable-http", "sse"]


def create_mcp_server(
    llm_client: SupportsJsonCompletion | None = None,
    settings: LLMSettings | None = None,
    orchestrator: JobMatchOrchestrator | None = None,
    server_name: str = MCP_SERVER_NAME,
) -> MCPServer:
    """Create and configure the ``job-search-agent`` MCP server.

    Registers all 9 tools from ``build_agent_tools()`` with descriptions mapped
    from ``TOOL_CATALOG``. Zero-LLM tools (``list_job_sources``,
    ``search_job_offers``, ``research_company`` without ``summarize``, and
    ``check_cv_ats`` with ``use_llm=False``) execute without contacting an LLM.

    Args:
        llm_client: Optional custom LLM client implementing
            ``SupportsJsonCompletion``. When omitted, constructs a
            ``LangChainOpenAIClient`` from ``settings``.
        settings: Optional validated ``LLMSettings``. When omitted, loads
            settings via ``LLMSettings.from_env()``.
        orchestrator: Optional pre-built ``JobMatchOrchestrator`` instance.
        server_name: Public MCP server name advertised to clients.

    Returns:
        A configured ``MCPServer`` instance exposing all 9 job-search tools.

    Raises:
        RuntimeError: If any built LangChain tool lacks an underlying callable
            ``func`` attribute.
    """
    active_settings = settings or LLMSettings.from_env()
    active_llm_client = llm_client or LangChainOpenAIClient(settings=active_settings)

    agent_tools = build_agent_tools(
        llm_client=active_llm_client,
        settings=active_settings,
        orchestrator=orchestrator,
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

    base_settings = LLMSettings.from_env()
    updates: dict[str, object] = {}
    if args.base_url is not None:
        updates["base_url"] = args.base_url
    if args.api_key is not None:
        updates["api_key"] = args.api_key
    if args.model is not None:
        updates["model"] = args.model
    if args.temperature is not None:
        updates["temperature"] = args.temperature

    resolved_settings = (
        LLMSettings.model_validate({**base_settings.model_dump(), **updates})
        if updates
        else base_settings
    )
    server = create_mcp_server(settings=resolved_settings)

    transport: TransportMode = args.transport
    if transport == "stdio":
        server.run(transport="stdio")
    else:
        server.run(transport=transport, host=args.host, port=args.port)
    return 0
