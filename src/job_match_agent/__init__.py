"""AI-powered candidate-to-job matching assistant."""

from job_match_agent.application_drafter import ApplicationDrafter, DraftCritic
from job_match_agent.company_researcher import (
    CompanyResearcher,
    DuckDuckGoCompanySearcher,
)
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
    CompanyResearchBrief,
    CompanySearchResult,
    CompanySummaryPayload,
    CritiqueVerdict,
    CVBulletSuggestion,
    JobMatchResult,
    JobOffer,
    LLMSettings,
    RoadmapMilestone,
    SkillGapPayload,
    SkillGapReport,
    ToolDescriptor,
)
from job_match_agent.offer_loader import SingleOfferLoader
from job_match_agent.skill_gap_advisor import SkillGapAdvisor, SkillGapCritic

__all__ = [
    "__version__",
    "ApplicationDraftPayload",
    "ApplicationDraftResult",
    "ApplicationDrafter",
    "ArbeitnowJobSource",
    "BaseJobSource",
    "CVBulletSuggestion",
    "CVProfileParser",
    "CandidateProfile",
    "ChatTurnResult",
    "CompanyResearchBrief",
    "CompanyResearcher",
    "CompanySearchResult",
    "CompanySummaryPayload",
    "CritiqueVerdict",
    "DraftCritic",
    "DuckDuckGoCompanySearcher",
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
    "RoadmapMilestone",
    "SingleOfferLoader",
    "SkillGapAdvisor",
    "SkillGapCritic",
    "SkillGapPayload",
    "SkillGapReport",
    "ToolDescriptor",
    "build_agent_tools",
]

JobAgent = JobMatchAgent
__version__ = "0.1.0"
