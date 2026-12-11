"""Root entrypoint launching the job-search-agent MCP server."""

from __future__ import annotations

from job_match_agent.mcp_server import create_mcp_server, main

__all__ = ["create_mcp_server", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
