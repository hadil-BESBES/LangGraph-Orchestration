"""AI-powered candidate-to-job matching assistant."""

from job_match_agent.application_drafter import ApplicationDrafter, DraftCritic
from job_match_agent.cv_parser import CVProfileParser, PdfTextExtractor
from job_match_agent.graph import (
    JobMatchChatAgent,
    JobMatchOrchestrator,
    build_agent_tools,
)
from job_match_agent.job_source import (
    ArbeitnowJobSource,
    BaseJobSource,
    HimalayasJobSource,
    JobicyJobSource,
    JsonJobSource,
    MultiSourceJobAggregator,
    ProfileLoader,
    RemoteOKJobSource,
    RemotiveJobSource,
)
from job_match_agent.llm_client import LangChainOpenAIClient, OpenAICompatibleClient
from job_match_agent.matcher import JobMatchAgent
from job_match_agent.models import (
    ApplicationDraftPayload,
    ApplicationDraftResult,
    CandidateProfile,
    ChatTurnResult,
    CritiqueVerdict,
    JobMatchResult,
    JobOffer,
    LLMSettings,
    ToolDescriptor,
)
from job_match_agent.offer_loader import SingleOfferLoader

__all__ = [
    "__version__",
    "ApplicationDraftPayload",
    "ApplicationDraftResult",
    "ApplicationDrafter",
    "ArbeitnowJobSource",
    "BaseJobSource",
    "CVProfileParser",
    "CandidateProfile",
    "ChatTurnResult",
    "CritiqueVerdict",
    "DraftCritic",
    "HimalayasJobSource",
    "JobAgent",
    "JobMatchAgent",
    "JobMatchChatAgent",
    "JobMatchOrchestrator",
    "JobMatchResult",
    "JobOffer",
    "JobicyJobSource",
    "JsonJobSource",
    "LLMSettings",
    "LangChainOpenAIClient",
    "MultiSourceJobAggregator",
    "OpenAICompatibleClient",
    "PdfTextExtractor",
    "ProfileLoader",
    "RemoteOKJobSource",
    "RemotiveJobSource",
    "SingleOfferLoader",
    "ToolDescriptor",
    "build_agent_tools",
]

JobAgent = JobMatchAgent
__version__ = "0.1.0"
