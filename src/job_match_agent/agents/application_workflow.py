"""Deterministic application drafting workflow subgraph (draft <-> critique)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from job_match_agent.models import (
    AgentTask,
    ApplicationDraftResult,
    CandidateProfile,
    ExecutorTrace,
    JobMatchResult,
    JobOffer,
)
from job_match_agent.services.application_drafter import ApplicationDrafter
from job_match_agent.services.job_boards import ProfileLoader
from job_match_agent.services.llm_client import SupportsJsonCompletion
from job_match_agent.services.offer_loader import SingleOfferLoader

if TYPE_CHECKING:
    from job_match_agent.graph.state import ChatBlackboardState

_INDEX_RE = re.compile(r"(?:#|\boffer\s*#?|\bjob\s*#?)(\d+)\b", re.IGNORECASE)
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_REPO_ROOT = Path(__file__).resolve().parents[3]


def format_draft_markdown(result: ApplicationDraftResult) -> str:
    """Format an ``ApplicationDraftResult`` as a readable Markdown document.

    Args:
        result: Completed application draft bundle.

    Returns:
        Markdown-formatted text containing all drafted sections.
    """
    points = "\n".join(f"- {point}" for point in result.key_talking_points) or "- None"
    return (
        f"# Application Draft — {result.job.title} @ {result.job.company}\n\n"
        f"**Candidate:** {result.candidate_name}  \n"
        f"**Tone:** {result.tone} | **Language:** {result.language}\n\n"
        f"## Subject Line\n{result.subject_line}\n\n"
        f"## Key Talking Points\n{points}\n\n"
        f"## Cover Letter\n{result.cover_letter}\n\n"
        f"## Recruiter Email\n{result.recruiter_email}\n\n"
        f"## LinkedIn Message\n{result.linkedin_message}\n"
    )


def _resolve_offer_index(
    state: ChatBlackboardState,
    task: AgentTask,
    available_count: int,
) -> int:
    """Determine a safe 0-based offer index from params, prompt, or state.

    Args:
        state: Current ``ChatBlackboardState``.
        task: Delegated application task.
        available_count: Number of available offers to index into.

    Returns:
        Clamped 0-based index into the available offers list.
    """
    if available_count <= 1:
        return 0
    raw_idx = task.params.get("offer_index")
    if isinstance(raw_idx, int):
        return max(0, min(raw_idx, available_count - 1))
    user_input = str(state.get("user_input") or "")
    for text in (task.instruction, user_input):
        match = _INDEX_RE.search(text)
        if match:
            one_based = int(match.group(1))
            return max(0, min(one_based - 1, available_count - 1))
    selected = state.get("selected_offer_index")
    if isinstance(selected, int):
        return max(0, min(selected, available_count - 1))
    return 0


class ApplicationWorkflow:
    """Deterministic draft <-> DraftCritic workflow (0 ReAct wrapper LLM calls)."""

    def __init__(
        self,
        llm_client: SupportsJsonCompletion,
        drafter: ApplicationDrafter | None = None,
        offer_loader: SingleOfferLoader | None = None,
        profile_loader: ProfileLoader | None = None,
    ) -> None:
        """Initialize the application drafting workflow subgraph.

        Args:
            llm_client: JSON-capable LLM client routed for ``agent_application``.
            drafter: Optional pre-built ``ApplicationDrafter`` override.
            offer_loader: Optional ``SingleOfferLoader`` override.
            profile_loader: Optional ``ProfileLoader`` override.
        """
        self._drafter = drafter or ApplicationDrafter(llm_client=llm_client)
        self._offer_loader = offer_loader or SingleOfferLoader()
        self._profile_loader = profile_loader or ProfileLoader()

    @property
    def compiled_graph(self) -> Any:
        """Expose the underlying LangGraph draft-and-critique subgraph.

        Returns:
            Compiled ``StateGraph`` executing generation and critique retries.
        """
        return self._drafter.compiled_graph

    def _resolve_profile(
        self,
        state: ChatBlackboardState,
        task: AgentTask,
    ) -> CandidateProfile:
        profile = state.get("candidate_profile")
        if profile is not None:
            return profile
        profile_path_param = task.params.get("profile_path")
        if profile_path_param:
            return self._profile_loader.load(Path(str(profile_path_param)))
        active_profile_path = str(state.get("active_profile_path") or "").strip()
        if active_profile_path:
            return self._profile_loader.load(Path(active_profile_path))
        sample = _REPO_ROOT / "examples" / "candidate_profile.json"
        return self._profile_loader.load(sample)

    def _resolve_offer(
        self,
        state: ChatBlackboardState,
        task: AgentTask,
    ) -> JobOffer:
        params = task.params
        title = params.get("offer_title")
        company = params.get("offer_company")

        if params.get("offer_url"):
            return self._offer_loader.load_from_url(
                str(params["offer_url"]),
                title=title,
                company=company,
            )
        if params.get("offer_file"):
            return self._offer_loader.load_from_file(
                Path(str(params["offer_file"])),
                title=title,
                company=company,
            )
        if params.get("offer_text"):
            return self._offer_loader.from_text(
                str(params["offer_text"]),
                title=title or "Provided Job Offer",
                company=company or "Provided Company",
            )

        ranked: list[JobMatchResult] = list(state.get("ranked_matches") or [])
        if ranked:
            idx = _resolve_offer_index(state, task, len(ranked))
            return ranked[idx].job

        offers: list[JobOffer] = list(state.get("job_offers") or [])
        if offers:
            idx = _resolve_offer_index(state, task, len(offers))
            return offers[idx]

        user_input = str(state.get("user_input") or "").strip()
        url_match = _URL_RE.search(user_input)
        if url_match:
            return self._offer_loader.load_from_url(
                url_match.group(0),
                title=title,
                company=company,
            )
        if user_input:
            return self._offer_loader.from_text(
                user_input,
                title=title or "Provided Job Offer",
                company=company or "Provided Company",
            )
        raise ValueError("Provide a target job offer before drafting an application.")

    def run_from_blackboard(
        self,
        state: ChatBlackboardState,
        task: AgentTask,
        draft_path: Path,
    ) -> tuple[ExecutorTrace, dict[str, Any]]:
        """Draft an application bundle directly from Blackboard state.

        Args:
            state: Current ``ChatBlackboardState`` snapshot.
            task: Delegated ``AgentTask`` with optional ``params``.
            draft_path: Destination Markdown file path for saving the draft.

        Returns:
            A ``(trace, blackboard_updates)`` tuple with full formatted Markdown
            and the typed ``application_draft`` artifact.
        """
        profile = self._resolve_profile(state, task)
        offer = self._resolve_offer(state, task)
        params = task.params
        user_input = str(state.get("user_input") or "")

        tone = str(params.get("tone") or "professional").strip() or "professional"
        raw_language = params.get("language")
        if raw_language:
            language = str(raw_language).strip()
        elif any(
            tok in user_input.lower() for tok in ("french", "français", "francais")
        ):
            language = "French"
        else:
            language = "English"
        max_retries = int(params.get("max_retries") or 2)

        draft = self._drafter.draft(
            profile=profile,
            job=offer,
            tone=tone,
            language=language,
            max_retries=max_retries,
        )

        formatted_md = format_draft_markdown(draft)
        dest = (
            Path(str(params["output_path"]))
            if params.get("output_path")
            else draft_path
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(formatted_md, encoding="utf-8")

        reply = f"{formatted_md.rstrip()}\n\nSaved draft to: {dest}"
        trace = ExecutorTrace(
            agent="agent_application",
            instruction=task.instruction,
            reply=reply,
            tool_calls_made=["draft_application"],
            tool_outputs=[
                {
                    "tool": "draft_application",
                    "output": {"draft": draft.model_dump(), "saved_to": str(dest)},
                }
            ],
        )
        return trace, {"application_draft": draft}

    def render_mermaid(self) -> str:
        """Render the application drafting self-critique subgraph as Mermaid.

        Returns:
            Mermaid flowchart definition string.
        """
        return self._drafter.render_mermaid()
