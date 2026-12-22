"""Unit tests for candidate profile and job offer loaders."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from job_match_agent.job_source import (
    ArbeitnowJobSource,
    HimalayasJobSource,
    JobicyJobSource,
    JsonJobSource,
    MultiSourceJobAggregator,
    ProfileLoader,
    RemoteOKJobSource,
    RemotiveJobSource,
)
from job_match_agent.models import CandidateProfile

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_profile_and_json_job_source_load_examples() -> None:
    """Sample profile and jobs JSON files should load and validate cleanly."""
    profile = ProfileLoader().load(REPO_ROOT / "examples" / "candidate_profile.json")
    assert profile.name == "Alex Rivera"
    assert "Python" in profile.skills

    all_jobs = JsonJobSource().load_jobs(REPO_ROOT / "examples" / "sample_jobs.json")
    assert len(all_jobs) == 3

    limited = JsonJobSource().load_jobs(
        REPO_ROOT / "examples" / "sample_jobs.json", limit=2
    )
    assert len(limited) == 2


def test_arbeitnow_job_source_strips_html_and_filters_keyword() -> None:
    """ArbeitnowJobSource should strip HTML and filter by keyword cleanly."""
    mock_payload = {
        "data": [
            {
                "slug": "python-ai-dev",
                "title": "Python AI Engineer",
                "company_name": "TechCorp",
                "location": "Remote",
                "description": (
                    "<p>Build <strong>Python</strong> APIs &amp; agents.</p>"
                ),
                "tags": ["Python", "FastAPI"],
                "url": "https://example.com/1",
            },
            {
                "slug": "java-dev",
                "title": "Java Enterprise Developer",
                "company_name": "LegacyInc",
                "location": "Berlin",
                "description": "<p>Maintain Java monoliths.</p>",
                "tags": ["Java", "Spring"],
                "url": "https://example.com/2",
            },
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=mock_payload)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    source = ArbeitnowJobSource(http_client=http_client)
    jobs = source.fetch_jobs(keyword="python", limit=5)

    assert len(jobs) == 1
    assert jobs[0].id == "python-ai-dev"
    assert jobs[0].company == "TechCorp"
    assert "<p>" not in jobs[0].description
    assert "Python" in jobs[0].description


def test_arbeitnow_job_source_prioritizes_by_profile_criteria() -> None:
    """ArbeitnowJobSource should sort offers by profile keyword/domain relevance."""
    mock_payload = {
        "data": [
            {
                "slug": "generic-office",
                "title": "Office Manager",
                "company_name": "AdminCo",
                "location": "Berlin",
                "remote": False,
                "job_types": ["Full-time"],
                "description": "<p>Manage schedules and office supplies.</p>",
                "tags": ["Operations"],
            },
            {
                "slug": "ai-paris-cdi",
                "title": "Junior AI FastAPI Engineer",
                "company_name": "ParisAI",
                "location": "Paris",
                "remote": True,
                "job_types": ["CDI"],
                "description": (
                    "<p>Build LLM AI Agents in Python with FastAPI for SaaS.</p>"
                ),
                "tags": ["Python", "AI", "FastAPI"],
            },
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=mock_payload)

    profile = CandidateProfile(
        name="Alex",
        title="Python AI Engineer",
        experience_level="Junior",
        years_experience=2,
        skills=["Python", "FastAPI"],
        interests=["AI Agents"],
        keywords=["LLM", "AI"],
        domains=["SaaS"],
        contract_types=["CDI"],
        preferred_locations=["Paris"],
    )
    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    source = ArbeitnowJobSource(http_client=http_client)
    jobs = source.fetch_jobs(profile=profile, limit=2)

    assert len(jobs) == 2
    assert jobs[0].id == "ai-paris-cdi"
    assert jobs[0].work_mode == "Remote"
    assert jobs[0].contract_type == "CDI"


def _mock_client(payload: object, status_code: int = 200) -> httpx.Client:
    """Create a mocked httpx.Client returning a fixed JSON payload."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json=payload)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_remotive_jobicy_himalayas_and_remoteok_sources() -> None:
    """All 4 additional free job API sources should normalize HTML and fields."""
    remotive = RemotiveJobSource(
        http_client=_mock_client(
            {
                "jobs": [
                    {
                        "id": 101,
                        "title": "Python Backend Developer",
                        "company_name": "RemotiveCo",
                        "candidate_required_location": "Worldwide",
                        "job_type": "full_time",
                        "category": "Software Development",
                        "tags": ["Python", "FastAPI"],
                        "description": "<p>Build <b>Python</b> APIs.</p>",
                        "url": "https://remotive.com/101",
                    }
                ]
            }
        )
    )
    rem_jobs = remotive.fetch_jobs(limit=5)
    assert len(rem_jobs) == 1
    assert rem_jobs[0].source == "remotive"
    assert rem_jobs[0].domain == "Software Development"
    assert "<b>" not in rem_jobs[0].description

    jobicy = JobicyJobSource(
        http_client=_mock_client(
            {
                "jobs": [
                    {
                        "jobSlug": "ai-engineer-1",
                        "jobTitle": "Junior AI Engineer",
                        "companyName": "JobicyCo",
                        "jobGeo": "Europe",
                        "jobType": ["CDI"],
                        "jobLevel": "Junior",
                        "jobIndustry": ["AI"],
                        "jobDescription": "<p>Python LLM agents.</p>",
                        "url": "https://jobicy.com/1",
                    }
                ]
            }
        )
    )
    jbc_jobs = jobicy.fetch_jobs(limit=5)
    assert len(jbc_jobs) == 1
    assert jbc_jobs[0].source == "jobicy"
    assert jbc_jobs[0].experience_level == "Junior"
    assert jbc_jobs[0].contract_type == "CDI"

    himalayas = HimalayasJobSource(
        http_client=_mock_client(
            {
                "jobs": [
                    {
                        "guid": "https://himalayas.app/jobs/1",
                        "title": "MLOps Engineer",
                        "companyName": "PeakAI",
                        "locationRestrictions": ["France", "Germany"],
                        "employmentType": "Full-time",
                        "seniority": ["Mid-Level"],
                        "categories": ["Artificial Intelligence"],
                        "description": "<p>Deploy models.</p>",
                        "applicationLink": "https://himalayas.app/apply/1",
                    }
                ]
            }
        )
    )
    him_jobs = himalayas.fetch_jobs(limit=5)
    assert len(him_jobs) == 1
    assert him_jobs[0].source == "himalayas"
    assert him_jobs[0].location == "France, Germany"

    remoteok = RemoteOKJobSource(
        http_client=_mock_client(
            [
                {"legal": "API terms of use metadata object"},
                {
                    "id": "555",
                    "slug": "python-agent-dev",
                    "position": "Python Agent Engineer",
                    "company": "RemoteOKCo",
                    "location": "Remote",
                    "tags": ["python", "ai"],
                    "description": "<p>Build agent pipelines.</p>",
                    "url": "https://remoteok.com/555",
                },
            ]
        )
    )
    rok_jobs = remoteok.fetch_jobs(limit=5)
    assert len(rok_jobs) == 1
    assert rok_jobs[0].source == "remoteok"
    assert rok_jobs[0].title == "Python Agent Engineer"


def test_multi_source_aggregator_deduplicates_ranks_and_handles_errors() -> None:
    """Aggregator should deduplicate, survive HTTP errors, and validate names."""
    dup_source = ArbeitnowJobSource(
        http_client=_mock_client(
            {
                "data": [
                    {
                        "slug": "a-1",
                        "title": "Python AI Engineer",
                        "company_name": "SharedCo",
                        "location": "Paris",
                        "remote": True,
                        "job_types": ["CDI"],
                        "description": "<p>Python FastAPI AI CDI role.</p>",
                        "tags": ["Python", "AI"],
                    },
                    {
                        "slug": "a-2",
                        "title": "Office Assistant",
                        "company_name": "OtherCo",
                        "location": "Berlin",
                        "remote": False,
                        "job_types": ["Full-time"],
                        "description": "<p>Manage office supplies.</p>",
                        "tags": ["Admin"],
                    },
                ]
            }
        )
    )
    second_source = RemotiveJobSource(
        http_client=_mock_client(
            {
                "jobs": [
                    {
                        "id": 99,
                        "title": "Python AI Engineer",
                        "company_name": "SharedCo",
                        "candidate_required_location": "Paris",
                        "description": "<p>Duplicate posting.</p>",
                    }
                ]
            }
        )
    )
    failing_source = JobicyJobSource(
        http_client=_mock_client({"error": "upstream down"}, status_code=500)
    )

    profile = CandidateProfile(
        name="Alex",
        title="AI Engineer",
        years_experience=2,
        skills=["Python", "FastAPI"],
        contract_types=["CDI"],
    )
    aggregator = MultiSourceJobAggregator(
        sources=[dup_source, second_source, failing_source]
    )
    jobs = aggregator.fetch_jobs(profile=profile, limit=5)

    assert len(jobs) == 2
    assert jobs[0].title == "Python AI Engineer"
    assert aggregator.last_source_counts == {
        "arbeitnow": 2,
        "remotive": 1,
        "jobicy": 0,
    }
    assert len(aggregator.last_errors) == 1
    assert "jobicy:" in aggregator.last_errors[0]

    with pytest.raises(ValueError, match="Unknown job source"):
        MultiSourceJobAggregator.from_names(["arbeitnow", "unknown-board"])


def test_profile_relevance_score_uses_target_roles() -> None:
    """Stage-1 recall scoring should reward matches against profile.target_roles."""
    from job_match_agent.job_source import _profile_relevance_score
    from job_match_agent.models import JobOffer

    profile = CandidateProfile(
        name="Hadil",
        title="Engineer",
        target_roles=["AI Engineer", "Backend Developer"],
        years_experience=2,
        skills=["Python"],
    )
    matching_offer = JobOffer(
        id="role-hit",
        title="Backend Developer",
        company="Acme",
        description="Build APIs.",
    )
    unrelated_offer = JobOffer(
        id="role-miss",
        title="Sales Representative",
        company="Acme",
        description="Outbound sales.",
    )
    assert _profile_relevance_score(matching_offer, profile) > _profile_relevance_score(
        unrelated_offer, profile
    )
