"""Command-line interface entrypoint for job-match-agent."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import select
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

from pydantic import ValidationError
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from job_match_agent import __version__
from job_match_agent.application_drafter import ApplicationDrafter
from job_match_agent.ats_checker import ATSCompatibilityChecker
from job_match_agent.company_researcher import CompanyResearcher
from job_match_agent.cv_parser import CVProfileParser
from job_match_agent.graph import (
    ALL_AGENT_SPECS,
    TOOL_CATALOG,
    JobMatchOrchestrator,
    MultiAgentOrchestrator,
)
from job_match_agent.job_source import (
    JsonJobSource,
    MultiSourceJobAggregator,
    ProfileLoader,
)
from job_match_agent.llm_client import (
    LangChainOpenAIClient,
    LLMClientError,
    SupportsJsonCompletion,
)
from job_match_agent.models import (
    AgentLLMSettings,
    AgentRole,
    ApplicationDraftResult,
    ATSCompatibilityReport,
    CandidateProfile,
    CompanyResearchBrief,
    JobMatchResult,
    LLMSettings,
    SkillGapReport,
)
from job_match_agent.offer_loader import SingleOfferLoader
from job_match_agent.skill_gap_advisor import SkillGapAdvisor

LIVE_LOG_PATH = Path(".cache/live_terminal.log")

_PANEL_HORIZONTAL_BORDER_RE = re.compile(r"^\s*[╭╰├┌└][─━─]+[╮╯┤┐┘]\s*$")


def _clean_pasted_chat_text(text: str) -> str:
    """Strip Rich panel box-drawing borders copied alongside pasted chat text.

    Args:
        text: Raw user chat input that may include copied ``│`` borders or
            horizontal ``╭───╮`` / ``╰───╯`` lines from terminal panels.

    Returns:
        Cleaned text with box-drawing borders removed and internal newlines
        preserved.
    """
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        if _PANEL_HORIZONTAL_BORDER_RE.match(line):
            continue
        stripped = line
        if stripped.lstrip().startswith("│"):
            stripped = stripped.lstrip()[1:]
            if stripped.startswith(" "):
                stripped = stripped[1:]
        if stripped.rstrip().endswith("│"):
            stripped = stripped.rstrip()[:-1].rstrip()
        cleaned_lines.append(stripped)
    return "\n".join(cleaned_lines).strip()


class _TeeStream:
    """Mirror terminal output to both stdout and a live log file for Wave Terminal."""

    def __init__(self, primary: TextIO, mirror: TextIO) -> None:
        """Initialize the tee stream with primary and mirror text streams.

        Args:
            primary: Primary stream (such as ``sys.stdout``).
            mirror: Secondary file stream receiving mirrored output.
        """
        self._primary = primary
        self._mirror = mirror

    def write(self, data: str) -> int:
        """Write text to both the primary stream and mirror log file.

        Args:
            data: Text payload to write.

        Returns:
            Number of characters written to the primary stream.
        """
        written = self._primary.write(data)
        self._primary.flush()
        self._mirror.write(data)
        self._mirror.flush()
        return written

    def flush(self) -> None:
        """Flush both the primary and mirror output streams."""
        self._primary.flush()
        self._mirror.flush()


def _parse_csv(raw_value: str) -> list[str]:
    """Split a comma-separated CLI flag value into clean non-empty items.

    Args:
        raw_value: Comma-separated CLI string value.

    Returns:
        List of stripped non-empty tokens.
    """
    return [part.strip() for part in raw_value.split(",") if part.strip()]


def _mask_secret(value: str) -> str:
    """Return a masked representation of a secret value for log output.

    Args:
        value: Raw secret string such as an API key.

    Returns:
        Redacted string preserving ``"ollama"`` and hiding sensitive characters.
    """
    if value == "ollama":
        return "ollama"
    if len(value) <= 4:
        return "***"
    return f"{value[:3]}***"


def _redact_cli_args(raw_args: Sequence[str]) -> list[str]:
    """Mask ``--api-key`` values in CLI argument lists before logging to disk.

    Handles both ``--api-key <value>`` and ``--api-key=<value>`` forms.

    Args:
        raw_args: Raw CLI arguments passed to ``JobAgentCLI.run()``.

    Returns:
        Copy of ``raw_args`` with any API key values redacted.
    """
    redacted: list[str] = []
    redact_next = False
    for arg in raw_args:
        if redact_next:
            redacted.append(_mask_secret(arg))
            redact_next = False
            continue
        if arg == "--api-key":
            redacted.append(arg)
            redact_next = True
            continue
        if arg.startswith("--api-key="):
            secret = arg.split("=", 1)[1]
            redacted.append(f"--api-key={_mask_secret(secret)}")
            continue
        redacted.append(arg)
    return redacted


class JobAgentCLI:
    """Object-oriented CLI runner for the job-match-agent assistant.

    Attributes:
        prog (str): Program name displayed in CLI usage and logs.
    """

    def __init__(
        self,
        prog: str = "job-agent",
        llm_client: SupportsJsonCompletion | None = None,
        console: Console | None = None,
        chat_model: Any = None,
    ) -> None:
        """Initialize the CLI runner with optional injected client and console.

        Args:
            prog: Program name shown in help and usage output.
            llm_client: Optional injected LLM client for offline testing.
            console: Optional Rich ``Console`` instance for capturing output.
            chat_model: Optional LangChain ``BaseChatModel`` for chat testing.
        """
        self.prog = prog
        self._llm_client = llm_client
        self._injected_console = console
        self._console = console or Console()
        self._chat_model = chat_model

    def build_parser(self) -> argparse.ArgumentParser:
        """Build and return the argument parser with subcommands.

        Returns:
            Configured ``argparse.ArgumentParser`` with all CLI subcommands.
        """
        parser = argparse.ArgumentParser(
            prog=self.prog,
            description=(
                "AI-powered job search assistant that matches, scores, and ranks "
                "job offers against a candidate profile using any OpenAI-compatible "
                "endpoint (local Ollama or cloud BYOK)."
            ),
        )
        parser.add_argument(
            "--version",
            action="version",
            version=f"%(prog)s {__version__}",
        )

        subparsers = parser.add_subparsers(dest="command")

        config_parser = subparsers.add_parser(
            "config",
            help="Show resolved OpenAI-compatible AI settings (Local Ollama / BYOK).",
        )
        self._add_llm_override_args(config_parser)

        import_parser = subparsers.add_parser(
            "import-cv",
            help="Extract text from a CV PDF and save a CandidateProfile JSON file.",
        )
        import_parser.add_argument(
            "--pdf",
            type=Path,
            required=True,
            help="Path to the candidate CV PDF file.",
        )
        import_parser.add_argument(
            "--output",
            type=Path,
            default=Path("my_profile.local.json"),
            help="Output path for the generated CandidateProfile JSON.",
        )
        self._add_profile_override_args(import_parser)
        self._add_llm_override_args(import_parser)

        match_parser = subparsers.add_parser(
            "match",
            help="Match and rank job offers against a candidate profile.",
        )
        match_parser.add_argument(
            "--profile",
            type=Path,
            default=Path("examples/candidate_profile.json"),
            help="Path to candidate profile JSON file.",
        )
        match_parser.add_argument(
            "--cv",
            type=Path,
            default=None,
            help="Optional path to a candidate CV PDF file (overrides --profile).",
        )
        match_parser.add_argument(
            "--jobs",
            type=Path,
            default=Path("examples/sample_jobs.json"),
            help="Path to local job offers JSON file (ignored when --live is set).",
        )
        match_parser.add_argument(
            "--live",
            action="store_true",
            help="Fetch live job postings from free public job APIs.",
        )
        match_parser.add_argument(
            "--sources",
            type=str,
            default="all",
            help=(
                "Comma-separated job APIs for --live: "
                "all, arbeitnow, remotive, jobicy, himalayas, remoteok, "
                "francetravail, adzuna."
            ),
        )
        match_parser.add_argument(
            "--keyword",
            type=str,
            default=None,
            help="Optional keyword filter when fetching --live job postings.",
        )
        match_parser.add_argument(
            "--limit",
            type=int,
            default=5,
            help="Maximum number of job offers to evaluate (default: 5).",
        )
        match_parser.add_argument(
            "--min-score",
            type=int,
            default=0,
            help="Minimum compatibility score (0-100) to include in output.",
        )
        self._add_profile_override_args(match_parser)
        self._add_orchestration_args(match_parser)
        match_parser.add_argument(
            "--output-json",
            type=Path,
            default=None,
            help="Optional path to save ranked match results as JSON.",
        )
        self._add_llm_override_args(match_parser)

        compare_parser = subparsers.add_parser(
            "compare",
            help=(
                "Score compatibility between a provided CV and a single external "
                "job offer (URL, file, or text)."
            ),
        )
        self._add_single_offer_args(compare_parser)
        self._add_profile_override_args(compare_parser)
        self._add_orchestration_args(compare_parser)
        compare_parser.add_argument(
            "--output-json",
            type=Path,
            default=None,
            help="Optional path to save the compatibility report as JSON.",
        )
        self._add_llm_override_args(compare_parser)

        draft_parser = subparsers.add_parser(
            "draft",
            help=(
                "Draft a tailored cover letter, recruiter email, and LinkedIn "
                "outreach message for a job offer."
            ),
        )
        self._add_single_offer_args(draft_parser)
        draft_parser.add_argument(
            "--tone",
            type=str,
            default="professional",
            help="Writing tone for drafted outreach (default: professional).",
        )
        draft_parser.add_argument(
            "--language",
            type=str,
            default="English",
            help="Output language for drafted outreach (default: English).",
        )
        draft_parser.add_argument(
            "--max-retries",
            type=int,
            default=2,
            help="Maximum self-critique/JSON retry attempts (default: 2).",
        )
        self._add_profile_override_args(draft_parser)
        draft_parser.add_argument(
            "--output-json",
            type=Path,
            default=None,
            help="Optional path to save the generated application draft as JSON.",
        )
        self._add_llm_override_args(draft_parser)

        improve_parser = subparsers.add_parser(
            "improve-cv",
            help=(
                "Analyze skill gaps across target offers and generate CV bullet "
                "rewrites plus an upskilling roadmap."
            ),
        )
        self._add_single_offer_args(improve_parser)
        improve_parser.add_argument(
            "--jobs",
            type=Path,
            default=Path("examples/sample_jobs.json"),
            help="Path to local job offers JSON when no single offer is given.",
        )
        improve_parser.add_argument(
            "--live",
            action="store_true",
            help="Fetch live offers from free public job APIs.",
        )
        improve_parser.add_argument(
            "--sources",
            type=str,
            default="all",
            help="Comma-separated free job APIs for --live.",
        )
        improve_parser.add_argument(
            "--keyword",
            type=str,
            default=None,
            help="Optional keyword filter when fetching --live job postings.",
        )
        improve_parser.add_argument(
            "--limit",
            type=int,
            default=3,
            help="Maximum number of target offers to analyze (default: 3).",
        )
        improve_parser.add_argument(
            "--weeks",
            type=int,
            default=4,
            help="Target roadmap horizon in weeks (default: 4).",
        )
        improve_parser.add_argument(
            "--max-retries",
            type=int,
            default=2,
            help="Maximum self-critique/JSON retry attempts (default: 2).",
        )
        self._add_profile_override_args(improve_parser)
        improve_parser.add_argument(
            "--output-json",
            type=Path,
            default=None,
            help="Optional path to save the skill-gap report as JSON.",
        )
        self._add_llm_override_args(improve_parser)

        research_parser = subparsers.add_parser(
            "research",
            help=(
                "Research a hiring company via free DuckDuckGo search with "
                "optional LLM synthesis."
            ),
        )
        research_parser.add_argument(
            "--company",
            type=str,
            required=True,
            help="Target hiring company name to research.",
        )
        research_parser.add_argument(
            "--focus",
            type=str,
            default="products engineering tech stack",
            help="Search focus keywords (default: products engineering tech stack).",
        )
        research_parser.add_argument(
            "--max-results",
            type=int,
            default=5,
            help="Maximum number of DuckDuckGo search results (default: 5).",
        )
        research_parser.add_argument(
            "--summarize",
            action="store_true",
            help="Synthesize overview and highlights using the active LLM.",
        )
        research_parser.add_argument(
            "--output-json",
            type=Path,
            default=None,
            help="Optional path to save the company research brief as JSON.",
        )
        self._add_llm_override_args(research_parser)

        ats_parser = subparsers.add_parser(
            "ats-check",
            help=(
                "Audit a CV PDF for ATS compatibility (% score) and get "
                "concrete improvement fixes."
            ),
        )
        ats_parser.add_argument(
            "--cv",
            type=Path,
            required=True,
            help="Path to the candidate CV file (.pdf, .txt, or .md).",
        )
        ats_parser.add_argument(
            "--offer-url",
            type=str,
            default=None,
            help="Optional external URL of a target job offer.",
        )
        ats_parser.add_argument(
            "--offer-file",
            type=Path,
            default=None,
            help="Optional local file path of a target job offer.",
        )
        ats_parser.add_argument(
            "--offer-text",
            type=str,
            default=None,
            help="Optional inline text of a target job offer.",
        )
        ats_parser.add_argument(
            "--offer-title",
            type=str,
            default=None,
            help="Optional title override for the target job offer.",
        )
        ats_parser.add_argument(
            "--offer-company",
            type=str,
            default=None,
            help="Optional company override for the target job offer.",
        )
        ats_parser.add_argument(
            "--no-llm",
            action="store_true",
            help="Run deterministic ATS scoring only without LLM coaching.",
        )
        ats_parser.add_argument(
            "--max-retries",
            type=int,
            default=2,
            help="Maximum coaching self-critique retry attempts (default: 2).",
        )
        ats_parser.add_argument(
            "--output-json",
            type=Path,
            default=None,
            help="Optional path to save the ATS compatibility report as JSON.",
        )
        self._add_llm_override_args(ats_parser)

        graph_parser = subparsers.add_parser(
            "graph",
            help="Print or export the compiled LangGraph Mermaid diagram.",
        )
        graph_parser.add_argument(
            "--subgraph",
            action="store_true",
            help="Render the evaluation/self-critique worker subgraph instead.",
        )
        graph_parser.add_argument(
            "--multi-agent",
            action="store_true",
            help="Render the scoping + 5 executor multi-agent graph instead.",
        )
        graph_parser.add_argument(
            "--output",
            type=Path,
            default=None,
            help="Optional file path to save the Mermaid diagram.",
        )

        subparsers.add_parser(
            "tools",
            help="List all registered LangGraph @tool capabilities and LLM usage.",
        )
        subparsers.add_parser(
            "agents",
            help="List the scoping agent and 5 specialized executor agents.",
        )

        chat_parser = subparsers.add_parser(
            "chat",
            help="Start an interactive conversational session with the agent.",
        )
        chat_parser.add_argument(
            "--thread-id",
            type=str,
            default="chat-default",
            help="Checkpoint thread ID preserving multi-turn chat memory.",
        )
        self._add_llm_override_args(chat_parser)

        return parser

    @staticmethod
    def _add_single_offer_args(subparser: argparse.ArgumentParser) -> None:
        """Attach CV/profile and single-offer input flags to a subcommand parser.

        Args:
            subparser: Subcommand parser receiving profile and offer arguments.
        """
        subparser.add_argument(
            "--profile",
            type=Path,
            default=Path("examples/candidate_profile.json"),
            help="Path to candidate profile JSON file.",
        )
        subparser.add_argument(
            "--cv",
            type=Path,
            default=None,
            help="Optional path to a candidate CV PDF file (overrides --profile).",
        )
        subparser.add_argument(
            "--offer-url",
            type=str,
            default=None,
            help="External URL to a single job offer page.",
        )
        subparser.add_argument(
            "--offer-file",
            type=Path,
            default=None,
            help="Path to a single job offer file (.txt, .md, or .json).",
        )
        subparser.add_argument(
            "--offer-text",
            type=str,
            default=None,
            help="Raw job offer description text provided inline.",
        )
        subparser.add_argument(
            "--offer-title",
            type=str,
            default=None,
            help="Optional title override for the provided job offer.",
        )
        subparser.add_argument(
            "--offer-company",
            type=str,
            default=None,
            help="Optional company name override for the provided job offer.",
        )
        subparser.add_argument(
            "--offer-location",
            type=str,
            default=None,
            help="Optional location override for the provided job offer.",
        )
        subparser.add_argument(
            "--offer-contract",
            type=str,
            default=None,
            help="Optional contract type override (e.g., CDI, CDD, Full-time).",
        )

    @staticmethod
    def _add_profile_override_args(subparser: argparse.ArgumentParser) -> None:
        """Attach precision job-hunting override flags to a subcommand parser.

        Args:
            subparser: Subcommand parser receiving profile override options.
        """
        subparser.add_argument(
            "--level",
            type=str,
            default=None,
            help="Override target experience level / seniority (e.g., Junior, Mid).",
        )
        subparser.add_argument(
            "--contract",
            type=str,
            default=None,
            help="Override contract types (comma-separated, e.g., CDI,Full-time).",
        )
        subparser.add_argument(
            "--domain",
            type=str,
            default=None,
            help="Override target domains (comma-separated, e.g., AI,FinTech).",
        )
        subparser.add_argument(
            "--location",
            type=str,
            default=None,
            help="Override preferred locations (comma-separated, e.g., Paris,Remote).",
        )
        subparser.add_argument(
            "--keywords",
            type=str,
            default=None,
            help="Override search keywords (comma-separated, e.g., FastAPI,Agents).",
        )
        subparser.add_argument(
            "--interests",
            type=str,
            default=None,
            help="Override candidate interests (comma-separated).",
        )

    @staticmethod
    def _add_orchestration_args(subparser: argparse.ArgumentParser) -> None:
        """Attach LangGraph orchestration flags to a subcommand parser.

        Args:
            subparser: Subcommand parser receiving orchestration options.
        """
        subparser.add_argument(
            "--interactive",
            action="store_true",
            help="Pause at the HITL review gate to select jobs before evaluation.",
        )
        subparser.add_argument(
            "--max-retries",
            type=int,
            default=2,
            help="Maximum self-critique/JSON retry attempts per offer (default: 2).",
        )
        subparser.add_argument(
            "--thread-id",
            type=str,
            default="default",
            help="Checkpoint thread ID for stateful LangGraph execution.",
        )

    @staticmethod
    def _add_llm_override_args(subparser: argparse.ArgumentParser) -> None:
        """Attach common LLM endpoint override flags to a subcommand parser.

        Args:
            subparser: Subcommand parser receiving endpoint override options.
        """
        subparser.add_argument(
            "--base-url",
            type=str,
            default=None,
            help="Override LLM_BASE_URL (e.g., http://localhost:11434/v1).",
        )
        subparser.add_argument(
            "--api-key",
            type=str,
            default=None,
            help="Override LLM_API_KEY (e.g., ollama or BYOK secret).",
        )
        subparser.add_argument(
            "--model",
            type=str,
            default=None,
            help="Override LLM_MODEL (e.g., gemma4:e4b, gpt-4o-mini).",
        )

    @staticmethod
    def _resolve_agent_llm_settings(args: argparse.Namespace) -> AgentLLMSettings:
        """Load per-agent LLM settings from env with optional global CLI flags.

        Args:
            args: Parsed CLI namespace containing optional endpoint overrides.

        Returns:
            Resolved ``AgentLLMSettings`` covering global fallback and all roles.
        """
        base = AgentLLMSettings.from_env()
        return base.with_global_override(
            base_url=getattr(args, "base_url", None) or None,
            api_key=getattr(args, "api_key", None) or None,
            model=getattr(args, "model", None) or None,
        )

    @staticmethod
    def _resolve_settings(
        args: argparse.Namespace,
        role: AgentRole | None = None,
    ) -> LLMSettings:
        """Load LLMSettings from environment variables with optional CLI overrides.

        Args:
            args: Parsed CLI namespace containing optional endpoint overrides.
            role: Optional agent role selecting role-specific settings when set.

        Returns:
            Resolved immutable ``LLMSettings`` instance.
        """
        agent_settings = JobAgentCLI._resolve_agent_llm_settings(args)
        if role is not None:
            return agent_settings.for_role(role)
        return agent_settings.default

    @staticmethod
    def _build_profile_overrides(args: argparse.Namespace) -> dict[str, object]:
        """Extract normalized profile override fields from parsed CLI arguments.

        Args:
            args: Parsed CLI namespace containing optional override flags.

        Returns:
            Dictionary of non-empty profile override values.
        """
        overrides: dict[str, object] = {}
        if getattr(args, "level", None):
            overrides["experience_level"] = args.level.strip()
        if getattr(args, "domain", None):
            overrides["domains"] = _parse_csv(args.domain)
        if getattr(args, "location", None):
            overrides["preferred_locations"] = _parse_csv(args.location)
        if getattr(args, "keywords", None):
            overrides["keywords"] = _parse_csv(args.keywords)
        if getattr(args, "interests", None):
            overrides["interests"] = _parse_csv(args.interests)
        if getattr(args, "contract", None):
            overrides["contract_types"] = _parse_csv(args.contract)
        return overrides

    @staticmethod
    def _apply_profile_overrides(
        profile: CandidateProfile, args: argparse.Namespace
    ) -> CandidateProfile:
        """Apply optional CLI precision-criteria overrides to CandidateProfile.

        Args:
            profile: Base ``CandidateProfile`` loaded from JSON or PDF.
            args: Parsed CLI namespace with optional profile override flags.

        Returns:
            Updated ``CandidateProfile`` reflecting CLI overrides.
        """
        updates: dict[str, object] = {}
        if getattr(args, "level", None):
            updates["experience_level"] = args.level.strip()
        if getattr(args, "domain", None):
            updates["domains"] = _parse_csv(args.domain)
        if getattr(args, "location", None):
            updates["preferred_locations"] = _parse_csv(args.location)
        if getattr(args, "keywords", None):
            updates["keywords"] = _parse_csv(args.keywords)
        if getattr(args, "interests", None):
            updates["interests"] = _parse_csv(args.interests)
        if getattr(args, "contract", None):
            contracts = _parse_csv(args.contract)
            updates["contract_types"] = contracts
            base_keywords = list(updates.get("keywords", profile.keywords))
            seen = {item.lower() for item in base_keywords}
            for contract in contracts:
                if contract.lower() not in seen:
                    seen.add(contract.lower())
                    base_keywords.append(contract)
            updates["keywords"] = base_keywords
        return profile.model_copy(update=updates) if updates else profile

    def _render_config(
        self,
        settings: LLMSettings,
        agent_settings: AgentLLMSettings | None = None,
    ) -> None:
        """Print global fallback and per-agent AI endpoint config safely.

        Args:
            settings: Active default ``LLMSettings`` to display with masked secrets.
            agent_settings: Optional resolved ``AgentLLMSettings`` displaying
                each agent's model, endpoint, and masked API key.
        """
        table = Table(show_header=False, box=None)
        table.add_row("[bold cyan]Base URL[/bold cyan]", settings.base_url)
        table.add_row("[bold cyan]API Key[/bold cyan]", settings.masked_api_key())
        table.add_row("[bold cyan]Model[/bold cyan]", settings.model)
        table.add_row("[bold cyan]Temperature[/bold cyan]", str(settings.temperature))
        self._console.print(
            Panel(table, title="AI Endpoint Configuration (Global Default Fallback)")
        )

        if agent_settings is None:
            return

        roles_table = Table(title="Per-Agent Model & API Key Routing")
        roles_table.add_column("Agent Role", style="bold cyan")
        roles_table.add_column("Recommended Tier")
        roles_table.add_column("Model", style="bold green")
        roles_table.add_column("Base URL")
        roles_table.add_column("API Key")
        roles_table.add_column("Temp", justify="right")
        roles_table.add_column("Source", justify="center")
        for spec in ALL_AGENT_SPECS:
            role_cfg = agent_settings.for_role(spec.role)
            is_custom = agent_settings.has_custom_override(spec.role)
            source_label = (
                "[green]Custom[/green]" if is_custom else "[dim]Default[/dim]"
            )
            roles_table.add_row(
                f"{spec.role} ({spec.display_name})",
                spec.recommended_tier or "General",
                role_cfg.model,
                role_cfg.base_url,
                role_cfg.masked_api_key(),
                str(role_cfg.temperature),
                source_label,
            )
        self._console.print(roles_table)

    def _render_imported_profile(
        self, profile: CandidateProfile, output_path: Path
    ) -> None:
        """Print a summary panel of the extracted CandidateProfile JSON.

        Args:
            profile: Extracted and enriched ``CandidateProfile``.
            output_path: File path where the profile JSON was saved.
        """
        table = Table(show_header=False, box=None)
        table.add_row("[bold cyan]Name[/bold cyan]", profile.name)
        table.add_row("[bold cyan]Title[/bold cyan]", profile.title)
        table.add_row(
            "[bold cyan]Target Roles[/bold cyan]",
            ", ".join(profile.target_roles or [profile.title]),
        )
        table.add_row(
            "[bold cyan]Level[/bold cyan]",
            f"{profile.experience_level} ({profile.years_experience} yrs)",
        )
        table.add_row(
            "[bold cyan]Contract Types[/bold cyan]",
            ", ".join(profile.contract_types) or "None specified",
        )
        table.add_row(
            "[bold cyan]Locations[/bold cyan]",
            ", ".join(profile.preferred_locations) or "None specified",
        )
        table.add_row(
            "[bold cyan]Mobility[/bold cyan]",
            profile.mobility or "None specified",
        )
        table.add_row(
            "[bold cyan]Work Modes[/bold cyan]",
            ", ".join(profile.work_modes) or "None specified",
        )
        table.add_row("[bold cyan]Skills[/bold cyan]", ", ".join(profile.skills))
        table.add_row(
            "[bold cyan]Domains[/bold cyan]",
            ", ".join(profile.domains) or "None specified",
        )
        table.add_row(
            "[bold cyan]Keywords[/bold cyan]",
            ", ".join(profile.keywords) or "None specified",
        )
        self._console.print(Panel(table, title="Imported Candidate Profile"))
        self._console.print(f"[green]Saved profile JSON to {output_path}[/green]")

    def _render_results(self, results: Sequence[JobMatchResult]) -> None:
        """Render ranked job match results in a Rich table and detail panels.

        Args:
            results: Ordered sequence of ``JobMatchResult`` entries to render.
        """
        if not results:
            self._console.print(
                "[yellow]No job offers matched the minimum score threshold.[/yellow]"
            )
            return

        table = Table(title="Ranked Job Matches")
        table.add_column("Rank", justify="right", style="bold")
        table.add_column("Score", justify="right")
        table.add_column("Fit")
        table.add_column("Role", style="bold cyan")
        table.add_column("Company")
        table.add_column("Source")
        table.add_column("Contract")
        table.add_column("Level")
        table.add_column("Location")

        for idx, result in enumerate(results, start=1):
            table.add_row(
                str(idx),
                f"{result.score}/100",
                result.fit_label,
                result.job.title,
                result.job.company,
                result.job.source,
                result.job.contract_type,
                result.job.experience_level,
                result.job.location,
            )

        self._console.print(table)
        for idx, result in enumerate(results, start=1):
            matching = ", ".join(result.matching_skills) or "None listed"
            missing = ", ".join(result.missing_skills) or "None"
            criteria = result.criteria_alignment or "Not specified"
            body = (
                f"[bold]Domain / Mode:[/bold] {result.job.domain} | "
                f"{result.job.work_mode}\n"
                f"[bold]Matching Skills:[/bold] {matching}\n"
                f"[bold]Missing Skills:[/bold] {missing}\n"
                f"[bold]Criteria Alignment:[/bold] {criteria}\n"
                f"[bold]Tailored Pitch:[/bold] {result.tailored_pitch}"
            )
            self._console.print(
                Panel(
                    body,
                    title=f"#{idx} — {result.job.title} @ {result.job.company} "
                    f"({result.score}/100)",
                )
            )

    def _run_import_cv(self, args: argparse.Namespace) -> int:
        """Execute the import-cv subcommand.

        Args:
            args: Parsed CLI arguments for ``import-cv``.

        Returns:
            Process exit code (``0`` on success).
        """
        settings = self._resolve_settings(args, role="agent_profile")
        client = self._llm_client or LangChainOpenAIClient(settings=settings)
        self._console.print(
            "[dim]Extracting text and generating structured profile from "
            f"{args.pdf}...[/dim]"
        )
        parser = CVProfileParser(llm_client=client)
        parsed = parser.parse_pdf(args.pdf)
        profile = self._apply_profile_overrides(parsed, args)
        parser.save_profile_json(profile, args.output)
        self._render_imported_profile(profile, args.output)
        return 0

    def _prompt_hitl_selection(self, jobs_payload: list[dict[str, object]]) -> str:
        """Display candidate jobs at the HITL gate and prompt for user selection.

        Args:
            jobs_payload: List of candidate job metadata dictionaries from interrupt.

        Returns:
            Raw user selection string (indices, IDs, or ``"all"``).
        """
        table = Table(title="Candidate Job Offers (Human Review Gate)")
        table.add_column("#", justify="right", style="bold")
        table.add_column("ID")
        table.add_column("Role", style="bold cyan")
        table.add_column("Company")
        table.add_column("Contract")
        table.add_column("Source")
        for item in jobs_payload:
            table.add_row(
                str(item.get("index", "")),
                str(item.get("id", "")),
                str(item.get("title", "")),
                str(item.get("company", "")),
                str(item.get("contract_type", "")),
                str(item.get("source", "")),
            )
        self._console.print(table)
        return input(
            "Select job numbers/IDs to evaluate (comma-separated, or 'all'): "
        ).strip()

    def _execute_orchestrator(
        self,
        orchestrator: JobMatchOrchestrator,
        initial_state: dict[str, object],
        thread_id: str,
    ) -> dict[str, object]:
        """Run the LangGraph orchestrator and handle any HITL interrupt loops.

        Args:
            orchestrator: Compiled ``JobMatchOrchestrator`` instance.
            initial_state: Initial ``OrchestrationState`` mapping.
            thread_id: Checkpoint thread ID for stateful execution.

        Returns:
            Final completed orchestration state dictionary.
        """
        state = orchestrator.run(
            initial_state,  # type: ignore[arg-type]
            thread_id=thread_id,
        )
        while "__interrupt__" in state and state["__interrupt__"]:
            interrupt_entry = state["__interrupt__"][0]
            payload = getattr(interrupt_entry, "value", interrupt_entry)
            jobs_payload = payload.get("jobs", []) if isinstance(payload, dict) else []
            selection = self._prompt_hitl_selection(jobs_payload)
            state = orchestrator.resume(selection or "all", thread_id=thread_id)
        return state

    def _run_match(self, args: argparse.Namespace) -> int:
        """Execute the match subcommand via the LangGraph orchestrator.

        Args:
            args: Parsed CLI arguments for ``match``.

        Returns:
            Process exit code (``0`` on success).
        """
        settings = self._resolve_settings(args, role="agent_matching")
        client = self._llm_client or LangChainOpenAIClient(settings=settings)
        profile_settings = self._resolve_settings(args, role="agent_profile")
        profile_client = self._llm_client or LangChainOpenAIClient(
            settings=profile_settings
        )
        orchestrator = JobMatchOrchestrator(
            llm_client=client,
            cv_parser=CVProfileParser(llm_client=profile_client),
            on_progress=lambda job: self._console.print(
                f"[dim]Evaluating job: {job.title} @ {job.company}...[/dim]"
            ),
        )
        if args.cv is not None:
            self._console.print(
                f"[dim]Extracting candidate profile from {args.cv}...[/dim]"
            )
        if args.live:
            self._console.print(
                f"[dim]Fetching live offers from: {args.sources}...[/dim]"
            )

        initial_state: dict[str, object] = {
            "mode": "match",
            "profile_path": args.profile,
            "cv_path": args.cv,
            "profile_overrides": self._build_profile_overrides(args),
            "live": args.live,
            "sources": _parse_csv(args.sources),
            "jobs_path": args.jobs,
            "keyword": args.keyword,
            "limit": args.limit,
            "min_score": args.min_score,
            "max_retries": args.max_retries,
            "enable_hitl": args.interactive,
        }
        final_state = self._execute_orchestrator(
            orchestrator,
            initial_state,
            thread_id=args.thread_id,
        )

        source_counts = final_state.get("source_counts") or {}
        if args.live and isinstance(source_counts, dict) and source_counts:
            counts_summary = ", ".join(
                f"{name}={count}" for name, count in source_counts.items()
            )
            self._console.print(f"[dim]Fetched candidate pools: {counts_summary}[/dim]")
        for warning in final_state.get("warnings") or []:
            self._console.print(f"[yellow]Warning ({warning})[/yellow]")

        candidate_jobs = final_state.get("candidate_jobs") or []
        if not candidate_jobs:
            self._console.print("[yellow]No job offers found to evaluate.[/yellow]")
            return 0

        results: list[JobMatchResult] = list(final_state.get("ranked_results") or [])
        self._render_results(results)

        if args.output_json:
            payload = [result.model_dump() for result in results]
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(
                json.dumps(payload, indent=2),
                encoding="utf-8",
            )
            self._console.print(
                f"[green]Saved {len(results)} result(s) to {args.output_json}[/green]"
            )
        return 0

    def _render_comparison(self, result: JobMatchResult) -> None:
        """Render a single CV-vs-offer compatibility report panel.

        Args:
            result: Evaluated ``JobMatchResult`` to display.
        """
        matching = ", ".join(result.matching_skills) or "None listed"
        missing = ", ".join(result.missing_skills) or "None"
        criteria = result.criteria_alignment or "Not specified"
        summary = Table(show_header=False, box=None)
        summary.add_row(
            "[bold cyan]Compatibility[/bold cyan]",
            f"[bold]{result.score}/100[/bold] ({result.fit_label})",
        )
        summary.add_row("[bold cyan]Role[/bold cyan]", result.job.title)
        summary.add_row("[bold cyan]Company[/bold cyan]", result.job.company)
        summary.add_row(
            "[bold cyan]Location / Contract[/bold cyan]",
            f"{result.job.location} | {result.job.contract_type}",
        )
        summary.add_row("[bold cyan]Matching Skills[/bold cyan]", matching)
        summary.add_row("[bold cyan]Missing Skills[/bold cyan]", missing)
        summary.add_row("[bold cyan]Criteria Fit[/bold cyan]", criteria)
        summary.add_row("[bold cyan]Tailored Pitch[/bold cyan]", result.tailored_pitch)
        self._console.print(
            Panel(summary, title="CV vs. Job Offer Compatibility Report")
        )

    def _run_compare(self, args: argparse.Namespace) -> int:
        """Execute the compare subcommand via the LangGraph orchestrator.

        Args:
            args: Parsed CLI arguments for ``compare``.

        Returns:
            Process exit code (``0`` on success).

        Raises:
            ValueError: If none of ``--offer-url``, ``--offer-file``, or
                ``--offer-text`` is provided.
        """
        if not (args.offer_url or args.offer_file or args.offer_text):
            raise ValueError("Provide --offer-url, --offer-file, or --offer-text.")

        settings = self._resolve_settings(args, role="agent_matching")
        client = self._llm_client or LangChainOpenAIClient(settings=settings)
        profile_settings = self._resolve_settings(args, role="agent_profile")
        profile_client = self._llm_client or LangChainOpenAIClient(
            settings=profile_settings
        )
        orchestrator = JobMatchOrchestrator(
            llm_client=client,
            cv_parser=CVProfileParser(llm_client=profile_client),
            on_progress=lambda job: self._console.print(
                f"[dim]Scoring compatibility vs {job.title} @ {job.company}...[/dim]"
            ),
        )

        if args.cv is not None:
            self._console.print(
                f"[dim]Extracting candidate profile from {args.cv}...[/dim]"
            )
        if args.offer_url:
            self._console.print(
                f"[dim]Fetching job offer from URL: {args.offer_url}...[/dim]"
            )

        initial_state: dict[str, object] = {
            "mode": "compare",
            "profile_path": args.profile,
            "cv_path": args.cv,
            "profile_overrides": self._build_profile_overrides(args),
            "offer_url": args.offer_url,
            "offer_file": args.offer_file,
            "offer_text": args.offer_text,
            "offer_overrides": {
                "title": args.offer_title,
                "company": args.offer_company,
                "location": args.offer_location,
                "contract_type": args.offer_contract,
            },
            "max_retries": args.max_retries,
            "enable_hitl": args.interactive,
        }
        final_state = self._execute_orchestrator(
            orchestrator,
            initial_state,
            thread_id=args.thread_id,
        )
        ranked = list(final_state.get("ranked_results") or [])
        if not ranked:
            raise ValueError("Comparison produced no evaluation result.")

        result = ranked[0]
        self._render_comparison(result)

        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(
                json.dumps(result.model_dump(), indent=2),
                encoding="utf-8",
            )
            self._console.print(
                f"[green]Saved compatibility report to {args.output_json}[/green]"
            )
        return 0

    def _render_draft(self, result: ApplicationDraftResult) -> None:
        """Render a tailored application draft bundle using Rich panels.

        Args:
            result: Completed ``ApplicationDraftResult`` to display.
        """
        points = "\n".join(f"• {pt}" for pt in result.key_talking_points) or "None"
        header = Table(show_header=False, box=None)
        header.add_row("[bold cyan]Target Role[/bold cyan]", result.job.title)
        header.add_row("[bold cyan]Company[/bold cyan]", result.job.company)
        header.add_row(
            "[bold cyan]Tone / Language[/bold cyan]",
            f"{result.tone} | {result.language} (attempts: {result.draft_attempts})",
        )
        header.add_row("[bold cyan]Subject Line[/bold cyan]", result.subject_line)
        header.add_row("[bold cyan]Talking Points[/bold cyan]", points)
        self._console.print(Panel(header, title="Application Draft Summary"))
        self._console.print(Panel(result.cover_letter, title="Cover Letter"))
        self._console.print(Panel(result.recruiter_email, title="Recruiter Email"))
        self._console.print(Panel(result.linkedin_message, title="LinkedIn Message"))

    def _run_draft(self, args: argparse.Namespace) -> int:
        """Execute the draft subcommand to generate cover letter and outreach.

        Args:
            args: Parsed CLI arguments for ``draft``.

        Returns:
            Process exit code (``0`` on success).

        Raises:
            ValueError: If none of ``--offer-url``, ``--offer-file``, or
                ``--offer-text`` is provided.
        """
        if not (args.offer_url or args.offer_file or args.offer_text):
            raise ValueError("Provide --offer-url, --offer-file, or --offer-text.")

        app_settings = self._resolve_settings(args, role="agent_application")
        app_client = self._llm_client or LangChainOpenAIClient(settings=app_settings)

        if args.cv is not None:
            cv_settings = self._resolve_settings(args, role="agent_profile")
            cv_client = self._llm_client or LangChainOpenAIClient(settings=cv_settings)
            self._console.print(
                f"[dim]Extracting candidate profile from {args.cv}...[/dim]"
            )
            base_profile = CVProfileParser(llm_client=cv_client).parse_pdf(args.cv)
        else:
            base_profile = ProfileLoader().load(args.profile)

        profile = self._apply_profile_overrides(base_profile, args)
        loader = SingleOfferLoader()
        if args.offer_url:
            offer = loader.load_from_url(
                args.offer_url,
                title=args.offer_title,
                company=args.offer_company,
                location=args.offer_location,
                contract_type=args.offer_contract,
            )
        elif args.offer_file:
            offer = loader.load_from_file(
                args.offer_file,
                title=args.offer_title,
                company=args.offer_company,
                location=args.offer_location,
                contract_type=args.offer_contract,
            )
        else:
            offer = loader.from_text(
                args.offer_text,
                title=args.offer_title or "Provided Job Offer",
                company=args.offer_company or "Provided Company",
                location=args.offer_location or "Unspecified",
                contract_type=args.offer_contract or "Unspecified",
            )

        self._console.print(
            f"[dim]Drafting application for {offer.title} @ {offer.company}...[/dim]"
        )
        drafter = ApplicationDrafter(llm_client=app_client)
        result = drafter.draft(
            profile=profile,
            job=offer,
            tone=args.tone,
            language=args.language,
            max_retries=args.max_retries,
        )
        self._render_draft(result)

        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(
                json.dumps(result.model_dump(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            self._console.print(
                f"[green]Saved application draft to {args.output_json}[/green]"
            )
        return 0

    def _render_skill_gap_report(self, report: SkillGapReport) -> None:
        """Render CV tailoring bullet rewrites and upskilling roadmap in Rich.

        Args:
            report: Completed ``SkillGapReport`` to display.
        """
        roles = ", ".join(report.target_roles) or "Target Roles"
        missing = ", ".join(report.priority_missing_skills) or "None"
        strengths = ", ".join(report.transferable_strengths) or "None"
        summary = Table(show_header=False, box=None)
        summary.add_row("[bold cyan]Candidate[/bold cyan]", report.candidate_name)
        summary.add_row("[bold cyan]Target Roles[/bold cyan]", roles)
        summary.add_row(
            "[bold cyan]Horizon[/bold cyan]",
            f"{report.timeframe_weeks} weeks (attempts: {report.analysis_attempts})",
        )
        summary.add_row("[bold cyan]Strengths[/bold cyan]", strengths)
        summary.add_row("[bold cyan]Missing Skills[/bold cyan]", missing)
        summary.add_row("[bold cyan]Summary[/bold cyan]", report.executive_summary)
        self._console.print(Panel(summary, title="CV Tailoring & Skill-Gap Summary"))

        bullets_table = Table(title="Suggested CV Bullet Rewrites")
        bullets_table.add_column("Target Skill", style="bold cyan")
        bullets_table.add_column("Suggested Bullet")
        bullets_table.add_column("Rationale")
        for suggestion in report.cv_bullet_suggestions:
            bullets_table.add_row(
                suggestion.target_skill,
                suggestion.suggested_bullet,
                suggestion.rationale or "-",
            )
        self._console.print(bullets_table)

        roadmap_table = Table(title="Upskilling Roadmap")
        roadmap_table.add_column("Week", style="bold")
        roadmap_table.add_column("Focus Skill", style="bold cyan")
        roadmap_table.add_column("Action Items")
        roadmap_table.add_column("Deliverable")
        for milestone in report.upskilling_roadmap:
            roadmap_table.add_row(
                milestone.week,
                milestone.focus_skill,
                "; ".join(milestone.action_items),
                milestone.deliverable,
            )
        self._console.print(roadmap_table)

    def _run_improve_cv(self, args: argparse.Namespace) -> int:
        """Execute the improve-cv subcommand for CV tailoring and roadmaps.

        Args:
            args: Parsed CLI arguments for ``improve-cv``.

        Returns:
            Process exit code (``0`` on success).
        """
        settings = self._resolve_settings(args, role="agent_cv")
        client = self._llm_client or LangChainOpenAIClient(settings=settings)

        if args.cv is not None:
            profile_settings = self._resolve_settings(args, role="agent_profile")
            profile_client = self._llm_client or LangChainOpenAIClient(
                settings=profile_settings
            )
            self._console.print(
                f"[dim]Extracting candidate profile from {args.cv}...[/dim]"
            )
            base_profile = CVProfileParser(llm_client=profile_client).parse_pdf(args.cv)
        else:
            base_profile = ProfileLoader().load(args.profile)

        profile = self._apply_profile_overrides(base_profile, args)
        loader = SingleOfferLoader()

        if args.offer_url:
            jobs = [
                loader.load_from_url(
                    args.offer_url,
                    title=args.offer_title,
                    company=args.offer_company,
                    location=args.offer_location,
                    contract_type=args.offer_contract,
                )
            ]
        elif args.offer_file:
            jobs = [
                loader.load_from_file(
                    args.offer_file,
                    title=args.offer_title,
                    company=args.offer_company,
                    location=args.offer_location,
                    contract_type=args.offer_contract,
                )
            ]
        elif args.offer_text:
            jobs = [
                loader.from_text(
                    args.offer_text,
                    title=args.offer_title or "Provided Job Offer",
                    company=args.offer_company or "Provided Company",
                    location=args.offer_location or "Unspecified",
                    contract_type=args.offer_contract or "Unspecified",
                )
            ]
        elif args.live:
            aggregator = MultiSourceJobAggregator.from_names(_parse_csv(args.sources))
            jobs = aggregator.fetch_jobs(
                keyword=args.keyword,
                profile=profile,
                limit=args.limit,
            )
        else:
            jobs = JsonJobSource().load_jobs(args.jobs, limit=args.limit)

        if not jobs:
            self._console.print(
                "[yellow]No target job offers found to analyze.[/yellow]"
            )
            return 0

        self._console.print(
            f"[dim]Analyzing skill gaps across {len(jobs)} offer(s)...[/dim]"
        )
        advisor = SkillGapAdvisor(llm_client=client)
        report = advisor.analyze(
            profile=profile,
            jobs=jobs,
            timeframe_weeks=args.weeks,
            max_retries=args.max_retries,
        )
        self._render_skill_gap_report(report)

        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(
                json.dumps(report.model_dump(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            self._console.print(
                f"[green]Saved skill-gap report to {args.output_json}[/green]"
            )
        return 0

    def _render_company_research(self, brief: CompanyResearchBrief) -> None:
        """Render a DuckDuckGo company research brief and source table in Rich.

        Args:
            brief: Completed ``CompanyResearchBrief`` to display.
        """
        highlights = "\n".join(f"• {item}" for item in brief.key_highlights) or "None"
        signals = ", ".join(brief.tech_signals) or "None detected"
        summary = Table(show_header=False, box=None)
        summary.add_row("[bold cyan]Company[/bold cyan]", brief.company)
        summary.add_row("[bold cyan]Query[/bold cyan]", brief.query)
        summary.add_row("[bold cyan]Tech Signals[/bold cyan]", signals)
        summary.add_row(
            "[bold cyan]LLM Summary[/bold cyan]",
            "Yes" if brief.used_llm_summary else "No (retrieval only)",
        )
        summary.add_row("[bold cyan]Overview[/bold cyan]", brief.overview)
        summary.add_row("[bold cyan]Highlights[/bold cyan]", highlights)
        self._console.print(Panel(summary, title="Company Research Brief"))

        sources_table = Table(title="DuckDuckGo Sources")
        sources_table.add_column("Title", style="bold cyan")
        sources_table.add_column("Source")
        sources_table.add_column("URL")
        sources_table.add_column("Snippet")
        for src in brief.sources:
            sources_table.add_row(
                src.title,
                src.source,
                src.url or "-",
                src.snippet,
            )
        self._console.print(sources_table)

    def _run_research(self, args: argparse.Namespace) -> int:
        """Execute the research subcommand via ``CompanyResearcher``.

        Args:
            args: Parsed CLI arguments for ``research``.

        Returns:
            Process exit code (``0`` on success).
        """
        llm_client: SupportsJsonCompletion | None = None
        if args.summarize:
            settings = self._resolve_settings(args, role="agent_discovery")
            llm_client = self._llm_client or LangChainOpenAIClient(settings=settings)

        self._console.print(
            f"[dim]Researching '{args.company}' via DuckDuckGo...[/dim]"
        )
        researcher = CompanyResearcher(llm_client=llm_client)
        brief = researcher.research(
            company=args.company,
            focus=args.focus,
            max_results=args.max_results,
            summarize=args.summarize,
        )
        for warning in brief.warnings:
            self._console.print(f"[yellow]Warning ({warning})[/yellow]")

        self._render_company_research(brief)

        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(
                json.dumps(brief.model_dump(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            self._console.print(
                f"[green]Saved company research to {args.output_json}[/green]"
            )
        return 0

    def _render_ats_report(self, report: ATSCompatibilityReport) -> None:
        """Render an ATS CV compatibility audit report using Rich panels/tables.

        Args:
            report: Completed ``ATSCompatibilityReport`` to display.
        """
        summary = Table(show_header=False, box=None)
        summary.add_row("[bold cyan]CV File[/bold cyan]", report.source_file)
        summary.add_row(
            "[bold cyan]ATS Score[/bold cyan]",
            f"[bold]{report.ats_score_percent}%[/bold] ({report.readiness_label})",
        )
        summary.add_row(
            "[bold cyan]Pages / Words[/bold cyan]",
            f"{report.page_count} page(s) | {report.word_count} words",
        )
        summary.add_row(
            "[bold cyan]Sections Found[/bold cyan]",
            ", ".join(report.detected_sections) or "None",
        )
        summary.add_row(
            "[bold cyan]Missing Sections[/bold cyan]",
            ", ".join(report.missing_sections) or "None",
        )
        if report.keyword_match_percent is not None:
            summary.add_row(
                "[bold cyan]Keyword Match[/bold cyan]",
                f"{report.keyword_match_percent}% "
                f"(Missing: {', '.join(report.missing_keywords) or 'None'})",
            )
        summary.add_row("[bold cyan]Summary[/bold cyan]", report.executive_summary)
        self._console.print(Panel(summary, title="ATS Compatibility Audit"))

        checks_table = Table(title="ATS Category Breakdown")
        checks_table.add_column("Category", style="bold cyan")
        checks_table.add_column("Status", justify="center")
        checks_table.add_column("Score", justify="right")
        checks_table.add_column("Detail")
        for item in report.checks:
            checks_table.add_row(
                item.category,
                "[green]PASS[/green]" if item.passed else "[red]FAIL[/red]",
                f"{item.score_awarded}/{item.max_score}",
                item.detail,
            )
        self._console.print(checks_table)

        recs_table = Table(title="Recommended ATS Fixes")
        recs_table.add_column("Priority", style="bold")
        recs_table.add_column("Category", style="bold cyan")
        recs_table.add_column("Issue")
        recs_table.add_column("Suggested Fix")
        for rec in report.recommendations:
            recs_table.add_row(
                rec.priority.upper(),
                rec.category,
                rec.issue,
                rec.suggested_fix,
            )
        self._console.print(recs_table)

    def _run_ats_check(self, args: argparse.Namespace) -> int:
        """Execute the ats-check subcommand via ``ATSCompatibilityChecker``.

        Args:
            args: Parsed CLI arguments for ``ats-check``.

        Returns:
            Process exit code (``0`` on success).
        """
        use_llm = not args.no_llm
        llm_client: SupportsJsonCompletion | None = None
        if use_llm:
            settings = self._resolve_settings(args, role="agent_cv")
            llm_client = self._llm_client or LangChainOpenAIClient(settings=settings)

        target_offer = None
        loader = SingleOfferLoader()
        if args.offer_url:
            target_offer = loader.load_from_url(
                args.offer_url,
                title=args.offer_title,
                company=args.offer_company,
            )
        elif args.offer_file:
            target_offer = loader.load_from_file(
                args.offer_file,
                title=args.offer_title,
                company=args.offer_company,
            )
        elif args.offer_text:
            target_offer = loader.from_text(
                args.offer_text,
                title=args.offer_title or "Provided Job Offer",
                company=args.offer_company or "Provided Company",
            )

        self._console.print(f"[dim]Auditing ATS compatibility for {args.cv}...[/dim]")
        checker = ATSCompatibilityChecker(llm_client=llm_client)
        report = checker.check_cv(
            cv_path=args.cv,
            target_offer=target_offer,
            use_llm=use_llm,
            max_retries=args.max_retries,
        )
        self._render_ats_report(report)

        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(
                json.dumps(report.model_dump(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            self._console.print(
                f"[green]Saved ATS report to {args.output_json}[/green]"
            )
        return 0

    def _run_graph(self, args: argparse.Namespace) -> int:
        """Render or export the compiled LangGraph Mermaid diagram.

        Args:
            args: Parsed CLI arguments for ``graph``.

        Returns:
            Process exit code (``0`` on success).
        """
        client = self._llm_client or LangChainOpenAIClient(settings=LLMSettings())
        if getattr(args, "multi_agent", False):
            multi_agent = MultiAgentOrchestrator(
                settings=LLMSettings(),
                llm_client=client,
                chat_model=self._chat_model,
            )
            mermaid = multi_agent.render_mermaid()
        else:
            orchestrator = JobMatchOrchestrator(llm_client=client)
            mermaid = orchestrator.render_mermaid(include_worker=args.subgraph)
        self._console.print(mermaid)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(f"{mermaid}\n", encoding="utf-8")
            self._console.print(
                f"[green]Saved Mermaid diagram to {args.output}[/green]"
            )
        return 0

    def _run_tools(self) -> int:
        """Display all registered LangGraph @tool capabilities in a Rich table.

        Returns:
            Process exit code (``0`` on success).
        """
        table = Table(title="Available LangGraph Agent Tools (@tool)")
        table.add_column("Tool", style="bold cyan")
        table.add_column("LLM Call", justify="center")
        table.add_column("Description")
        for descriptor in TOOL_CATALOG:
            table.add_row(
                descriptor.name,
                "Yes" if descriptor.uses_llm else "No",
                descriptor.description,
            )
        self._console.print(table)
        return 0

    def _run_agents(
        self,
        agent_settings: AgentLLMSettings | None = None,
    ) -> int:
        """Display the scoping agent and 5 executor agents with active models.

        Args:
            agent_settings: Optional resolved ``AgentLLMSettings`` showing the
                active model configured for each agent role.

        Returns:
            Process exit code (``0`` on success).
        """
        resolved_settings = agent_settings or AgentLLMSettings.from_env()
        table = Table(title="Multi-Agent Architecture (Scoping + 5 Executor Agents)")
        table.add_column("Agent Role", style="bold cyan", no_wrap=True)
        table.add_column("Active Model & Tier", style="magenta")
        table.add_column("Scope")
        table.add_column("Defined Actions")
        table.add_column("Allowed Tools", style="bold green")
        for spec in ALL_AGENT_SPECS:
            tools_label = (
                ", ".join(spec.allowed_tools)
                if spec.allowed_tools
                else "(none — router only)"
            )
            role_model = resolved_settings.for_role(spec.role).model
            tier_text = spec.recommended_tier or "General"
            table.add_row(
                f"{spec.role}\n({spec.display_name})",
                f"{role_model}\n[dim]{tier_text}[/dim]",
                spec.scope,
                "\n".join(spec.actions),
                tools_label,
            )
        self._console.print(table)
        return 0

    def _read_chat_input(self) -> str:
        """Read one user message during chat with arrow-key editing and pastes.

        Reads the first line via ``input()`` so ``readline``/``libedit`` arrow
        keys and history work normally. On an interactive TTY, checks OS
        ``stdin`` immediately after line 1 and drains any buffered multi-line
        paste chunks (waiting for one final Enter if the burst lacks a trailing
        newline so the last line is never cut off). Users can also type
        ``/paste`` or triple double-quotes to enter explicit multi-line mode
        ending with ``END`` or the same marker.

        Returns:
            Cleaned, stripped user input string (preserving internal newlines),
            or ``"exit"`` on EOF/interrupt.
        """
        try:
            first_line = input("You > ")
        except (EOFError, KeyboardInterrupt):
            return "exit"

        if first_line.strip() in {'"""', "/paste"}:
            self._console.print(
                "[dim]Multi-line mode — paste text and finish with "
                "'\"\"\"' or 'END' on its own line.[/dim]"
            )
            lines: list[str] = []
            while True:
                try:
                    line = input("... ")
                except (EOFError, KeyboardInterrupt):
                    break
                if line.strip() in {'"""', "END"}:
                    break
                lines.append(line)
            return _clean_pasted_chat_text("\n".join(lines))

        collected_text = first_line
        if sys.stdin.isatty():
            try:
                fd = sys.stdin.fileno()

                def _drain(timeout: float) -> bytes:
                    chunks: list[bytes] = []
                    while True:
                        ready, _, _ = select.select([fd], [], [], timeout)
                        if not ready:
                            break
                        data = os.read(fd, 65536)
                        if not data:
                            break
                        chunks.append(data)
                        timeout = 0.25
                    return b"".join(chunks)

                extra_bytes = _drain(0.05)
                if extra_bytes:
                    if not extra_bytes.endswith(b"\n"):
                        self._console.print(
                            "[dim]Multi-line paste detected — press Enter to "
                            "send...[/dim]"
                        )
                        tail_chunk = os.read(fd, 65536)
                        if tail_chunk:
                            separator = (
                                b"" if tail_chunk.startswith((b"\n", b"\r")) else b"\n"
                            )
                            extra_bytes += separator + tail_chunk + _drain(0.15)
                    extra_text = extra_bytes.decode("utf-8", errors="replace")
                    collected_text = f"{first_line}\n{extra_text}"
            except (EOFError, KeyboardInterrupt):
                return "exit"
            except (OSError, ValueError):
                pass

        return _clean_pasted_chat_text(collected_text)

    def _run_chat(self, args: argparse.Namespace) -> int:
        """Run an interactive multi-turn multi-agent chat loop.

        Args:
            args: Parsed CLI arguments for ``chat``.

        Returns:
            Process exit code (``0`` on success).
        """
        try:
            importlib.import_module("readline")
        except ImportError:
            pass

        agent_settings = self._resolve_agent_llm_settings(args)
        settings = agent_settings.default

        orchestrator = MultiAgentOrchestrator(
            settings=settings,
            llm_client=self._llm_client,
            chat_model=self._chat_model,
            agent_llm_settings=agent_settings,
        )
        greeting = orchestrator.build_greeting()
        active_models_summary = ", ".join(
            f"{spec.role}={agent_settings.for_role(spec.role).model}"
            for spec in ALL_AGENT_SPECS
        )
        self._console.print(
            Panel(
                f"[dim]Routing: {active_models_summary} | "
                f"Thread: {args.thread_id} (type '/paste' for multi-line offers, "
                "'exit' to quit)[/dim]\n\n"
                f"{greeting}",
                title="LangGraph Multi-Agent Chat",
            )
        )
        while True:
            user_input = self._read_chat_input()
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit"}:
                self._console.print("[dim]Ending chat session.[/dim]")
                break
            try:
                turn = orchestrator.chat(user_input, thread_id=args.thread_id)
            except Exception as exc:
                self._console.print(
                    Panel(
                        f"[red]{exc}[/red]\n\n"
                        "[dim]Tip: for very long job offers, you can also type "
                        "'/paste' first or save the offer to a .txt file.[/dim]",
                        title="Error",
                    )
                )
                continue
            agents_label = (
                ", ".join(turn.agents_invoked)
                if turn.agents_invoked
                else "scoping_agent"
            )
            tools_label = (
                ", ".join(turn.tool_calls_made) if turn.tool_calls_made else "none"
            )
            self._console.print(
                f"[dim]Route: {turn.action} | Agents: {agents_label} | "
                f"Tools: {tools_label}[/dim]"
            )
            self._console.print(Panel(turn.reply or "(no response)", title="Agent"))
        return 0

    def run(self, argv: Sequence[str] | None = None) -> int:
        """Parse CLI arguments and execute the requested subcommand.

        Args:
            argv: Optional argument sequence replacing ``sys.argv[1:]``.

        Returns:
            Exit status code (``0`` on success, ``1`` on handled runtime errors).
        """
        parser = self.build_parser()
        raw_args = list(argv) if argv is not None else sys.argv[1:]
        args = parser.parse_args(raw_args)

        if not args.command:
            parser.print_help()
            return 0

        mirror_file: TextIO | None = None
        if self._injected_console is None:
            LIVE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            mirror_file = LIVE_LOG_PATH.open("a", encoding="utf-8")
            mirror_file.write(
                f"\n$ {self.prog} {' '.join(_redact_cli_args(raw_args))}\n"
            )
            mirror_file.flush()
            self._console = Console(
                file=_TeeStream(sys.stdout, mirror_file),
                force_terminal=True,
                width=100,
            )

        try:
            if args.command == "config":
                agent_settings = self._resolve_agent_llm_settings(args)
                self._render_config(
                    agent_settings.default,
                    agent_settings=agent_settings,
                )
                return 0
            if args.command == "import-cv":
                return self._run_import_cv(args)
            if args.command == "compare":
                return self._run_compare(args)
            if args.command == "draft":
                return self._run_draft(args)
            if args.command == "improve-cv":
                return self._run_improve_cv(args)
            if args.command == "research":
                return self._run_research(args)
            if args.command == "ats-check":
                return self._run_ats_check(args)
            if args.command == "match":
                return self._run_match(args)
            if args.command == "graph":
                return self._run_graph(args)
            if args.command == "tools":
                return self._run_tools()
            if args.command == "agents":
                return self._run_agents(self._resolve_agent_llm_settings(args))
            if args.command == "chat":
                return self._run_chat(args)
        except (FileNotFoundError, ValueError, ValidationError, LLMClientError) as exc:
            self._console.print(f"[bold red]Error:[/bold red] {exc}")
            return 1
        finally:
            if mirror_file is not None:
                mirror_file.close()

        parser.print_help()
        return 0


def main() -> None:
    """Console script entrypoint registered in pyproject.toml.

    Raises:
        SystemExit: Always exits with the integer status code returned by
            ``JobAgentCLI.run()``.
    """
    raise SystemExit(JobAgentCLI().run())
