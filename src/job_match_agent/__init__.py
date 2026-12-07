"""AI-powered candidate-to-job matching assistant."""

from job_match_agent.cv_parser import CVProfileParser, PdfTextExtractor
from job_match_agent.graph import JobMatchOrchestrator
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
    CandidateProfile,
    CritiqueVerdict,
    JobMatchResult,
    JobOffer,
    LLMSettings,
)
from job_match_agent.offer_loader import SingleOfferLoader

__all__ = [
    "__version__",
    "ArbeitnowJobSource",
    "BaseJobSource",
    "CVProfileParser",
    "CandidateProfile",
    "CritiqueVerdict",
    "HimalayasJobSource",
    "JobAgent",
    "JobMatchAgent",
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
]

JobAgent = JobMatchAgent
__version__ = "0.1.0"
