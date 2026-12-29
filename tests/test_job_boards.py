"""Unit tests for candidate profile and job offer loaders."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from job_match_agent.models import CandidateProfile
from job_match_agent.services.job_boards import (
    ArbeitnowJobSource,
    HimalayasJobSource,
    JobicyJobSource,
    JsonJobSource,
    MultiSourceJobAggregator,
    ProfileLoader,
    RemoteOKJobSource,
    RemotiveJobSource,
)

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
    from job_match_agent.models import JobOffer
    from job_match_agent.services.text_matching import profile_relevance_score

    profile = CandidateProfile(
        name="John Doe",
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
    assert profile_relevance_score(matching_offer, profile) > profile_relevance_score(
        unrelated_offer, profile
    )


def test_stage1_word_boundaries_and_synonyms() -> None:
    """Short skills must not substring-match; synonyms must match cleanly."""
    from job_match_agent.models import JobOffer
    from job_match_agent.services.text_matching import profile_relevance_score

    profile = CandidateProfile(
        name="John Doe",
        title="AI Engineer",
        experience_level="Junior",
        years_experience=2,
        skills=["AI", "Go", "R", "GenAI", "LLMs"],
        contract_types=["CDI"],
    )
    false_positive_offer = JobOffer(
        id="fp-1",
        title="Office Manager",
        company="MailCo",
        location="Berlin",
        contract_type="Freelance",
        description="Good email training and HR coordination.",
    )
    assert profile_relevance_score(false_positive_offer, profile) == 0

    synonym_offer = JobOffer(
        id="syn-1",
        title="Permanent Junior Developer",
        company="GenCo",
        location="Paris",
        contract_type="Permanent",
        description=(
            "Build Generative AI apps using Large Language Models and Go services."
        ),
    )
    assert profile_relevance_score(synonym_offer, profile) > 0


def test_stage1_seniority_location_and_excluded_terms_penalties() -> None:
    """Junior Paris CDI should outrank Staff US-only and penalize dealbreakers."""
    from job_match_agent.models import JobOffer
    from job_match_agent.services.text_matching import profile_relevance_score

    profile = CandidateProfile(
        name="Camille",
        title="Python AI Engineer",
        target_roles=["AI Engineer"],
        experience_level="Junior",
        years_experience=1,
        skills=["Python", "Docker", "AWS"],
        contract_types=["CDI"],
        preferred_locations=["Paris"],
        mobility="Île-de-France",
        work_modes=["Hybrid"],
        excluded_terms=["unpaid", "sales"],
    )
    paris_junior = JobOffer(
        id="good-fit",
        title="Junior AI Engineer",
        company="ParisTech",
        location="Paris",
        work_mode="Hybrid",
        contract_type="CDI",
        experience_level="Junior",
        description="Python, Docker, and AWS services.",
    )
    staff_us_only = JobOffer(
        id="mismatch",
        title="Staff AI Engineer",
        company="USCorp",
        location="Remote (US only)",
        work_mode="Remote",
        contract_type="Full-time",
        experience_level="Staff",
        description="US only role. Python, Docker, and AWS services.",
    )
    dealbreaker_offer = JobOffer(
        id="bad-fit",
        title="Junior AI Engineer",
        company="ColdCall",
        location="Paris",
        work_mode="Hybrid",
        contract_type="CDI",
        experience_level="Junior",
        description="Unpaid role focused on outbound sales with Python and Docker.",
    )
    s_paris = profile_relevance_score(paris_junior, profile)
    s_staff = profile_relevance_score(staff_us_only, profile)
    s_dealbreaker = profile_relevance_score(dealbreaker_offer, profile)
    assert s_paris > s_staff
    assert s_dealbreaker < s_paris - 15


def test_multi_source_aggregator_fetches_concurrently_and_deterministically() -> None:
    """Multiple sources should run concurrently and preserve deterministic counts."""
    import threading

    from job_match_agent.models import JobOffer
    from job_match_agent.services.job_boards import BaseJobSource

    barrier = threading.Barrier(2, timeout=2.0)
    entered_lock = threading.Lock()
    entered_order: list[str] = []

    class _BarrierJobSource(BaseJobSource):
        def __init__(self, name: str, offer: JobOffer | None = None) -> None:
            super().__init__()
            self.source_name = name
            self._offer = offer

        def fetch_jobs(
            self,
            keyword: str | None = None,
            profile: CandidateProfile | None = None,
            limit: int = 5,
        ) -> list[JobOffer]:
            del keyword, profile, limit
            with entered_lock:
                entered_order.append(self.source_name)
            barrier.wait()
            if self._offer is None:
                raise ValueError("upstream timeout")
            return [self._offer]

    shared_offer = JobOffer(
        id="shared-1",
        title="AI Engineer",
        company="SharedCo",
        description="Python and LangGraph.",
        source="src_a",
    )
    dup_offer = JobOffer(
        id="dup-2",
        title="AI Engineer",
        company="SharedCo",
        description="Duplicate posting from src_b.",
        source="src_b",
    )
    aggregator = MultiSourceJobAggregator(
        sources=[
            _BarrierJobSource("src_a", shared_offer),
            _BarrierJobSource("src_b", dup_offer),
        ]
    )
    jobs = aggregator.fetch_jobs(limit=5)
    assert len(entered_order) == 2
    assert len(jobs) == 1
    assert jobs[0].source == "src_a"
    assert aggregator.last_source_counts == {"src_a": 1, "src_b": 1}
    assert aggregator.last_errors == []


def test_france_travail_job_source_oauth_caching_206_204_and_missing_creds() -> None:
    """FranceTravailJobSource should cache OAuth2 tokens and normalize FR payloads."""
    from job_match_agent.services.job_boards import FranceTravailJobSource

    unconfigured = FranceTravailJobSource(client_id="", client_secret="")
    assert not unconfigured.is_configured()
    assert "FRANCE_TRAVAIL_CLIENT_ID" in unconfigured.config_hint()
    with pytest.raises(ValueError, match="FRANCE_TRAVAIL_CLIENT_ID"):
        unconfigured.fetch_jobs(keyword="IA")

    token_calls = 0
    search_calls = 0
    seen_params: list[dict[str, str]] = []
    return_204 = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal token_calls, search_calls
        if request.method == "POST":
            token_calls += 1
            return httpx.Response(
                200, json={"access_token": "ft-demo-token", "expires_in": 1499}
            )
        search_calls += 1
        assert request.headers.get("Authorization") == "Bearer ft-demo-token"
        seen_params.append(dict(request.url.params))
        if return_204:
            return httpx.Response(204)
        return httpx.Response(
            206,
            json={
                "resultats": [
                    {
                        "id": "123ABCD",
                        "intitule": "Ingénieur IA / Python (H/F)",
                        "description": (
                            "<p>Développer des agents LLM en télétravail.</p>"
                        ),
                        "entreprise": {"nom": "HexaAI"},
                        "lieuTravail": {"libelle": "75 - Paris"},
                        "typeContrat": "CDI",
                        "natureContrat": "Contrat travail",
                        "experienceExigee": "D",
                        "secteurActiviteLibelle": "Informatique",
                        "competences": [{"libelle": "Python"}, {"libelle": "NLP"}],
                        "origineOffre": {
                            "urlOrigine": "https://example.fr/offres/123ABCD"
                        },
                    },
                    {
                        "id": "456EFGH",
                        "intitule": "Alternance Data Science",
                        "description": "Mission ML hybride à Lyon.",
                        "entreprise": {},
                        "lieuTravail": {"libelle": "69 - Lyon"},
                        "typeContrat": "CDD",
                        "natureContrat": "Contrat d'apprentissage",
                        "experienceExigee": "S",
                        "romeLibelle": "Data Science",
                        "competences": [],
                        "origineOffre": {},
                    },
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    source = FranceTravailJobSource(
        http_client=client,
        client_id="demo-id",
        client_secret="demo-secret",
    )
    assert source.is_configured()
    assert source.config_hint() == "ready (configured)"

    profile = CandidateProfile(
        name="John Doe",
        title="AI Engineer",
        target_roles=["AI Engineer"],
        experience_level="Junior",
        years_experience=1,
        skills=["Python", "NLP"],
        contract_types=["CDI", "Stage"],
        preferred_locations=["Paris"],
    )
    offers = source.fetch_jobs(profile=profile, limit=5)
    assert len(offers) == 2
    assert token_calls == 1
    assert search_calls == 1
    assert seen_params[0]["motsCles"] == "AI Engineer"
    assert seen_params[0]["typeContrat"] == "CDI"

    by_id = {offer.id: offer for offer in offers}
    cdi_offer = by_id["francetravail-123ABCD"]
    assert cdi_offer.company == "HexaAI"
    assert cdi_offer.location == "75 - Paris"
    assert cdi_offer.contract_type == "CDI"
    assert cdi_offer.experience_level == "Junior"
    assert cdi_offer.work_mode == "Remote"
    assert cdi_offer.required_skills == ["Python", "NLP"]
    assert cdi_offer.url == "https://example.fr/offres/123ABCD"
    assert cdi_offer.source == "francetravail"

    alt_offer = by_id["francetravail-456EFGH"]
    assert alt_offer.company == "Confidential (France Travail)"
    assert alt_offer.contract_type == "Alternance"
    assert alt_offer.experience_level == "Mid-Level"
    assert alt_offer.work_mode == "Hybrid"
    assert "456EFGH" in (alt_offer.url or "")

    # Second call reuses cached OAuth2 token and handles HTTP 204 cleanly
    return_204 = True
    assert source.fetch_jobs(keyword="rust", limit=5) == []
    assert token_calls == 1
    assert search_calls == 2


def test_adzuna_job_source_normalizes_fr_payload_and_checks_creds() -> None:
    """AdzunaJobSource should normalize FR/EU results and require app credentials."""
    from job_match_agent.services.job_boards import AdzunaJobSource

    unconfigured = AdzunaJobSource(app_id="", app_key="", country="fr")
    assert not unconfigured.is_configured()
    assert "ADZUNA_APP_ID" in unconfigured.config_hint()
    with pytest.raises(ValueError, match="ADZUNA_APP_ID"):
        unconfigured.fetch_jobs(keyword="python")

    seen_url: list[str] = []
    seen_params: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_url.append(str(request.url).split("?", 1)[0])
        seen_params.append(dict(request.url.params))
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": "998877",
                        "title": "<b>Développeur Python IA</b>",
                        "description": "<p>Poste CDI hybride à Paris.</p>",
                        "company": {"display_name": "ParisLab"},
                        "location": {"display_name": "Paris, Île-de-France"},
                        "contract_type": "permanent",
                        "category": {"label": "IT Jobs"},
                        "redirect_url": "https://www.adzuna.fr/land/ad/998877",
                    },
                    {
                        "id": "112233",
                        "title": "Data Analyst",
                        "description": "Mission CDD en télétravail.",
                        "company": {"display_name": "DataFR"},
                        "location": {"display_name": "Lyon"},
                        "contract_type": "contract",
                        "category": {"label": "Analytics"},
                        "redirect_url": "https://www.adzuna.fr/land/ad/112233",
                    },
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    source = AdzunaJobSource(
        http_client=client,
        app_id="adz-id",
        app_key="adz-key",
        country="fr",
    )
    assert source.is_configured()
    assert "country=fr" in source.config_hint()

    profile = CandidateProfile(
        name="John Doe",
        title="AI Engineer",
        target_roles=["Data Scientist"],
        experience_level="Junior",
        years_experience=1,
        skills=["Python"],
        contract_types=["CDI"],
        preferred_locations=["Remote", "Paris"],
    )
    offers = source.fetch_jobs(profile=profile, limit=5)
    assert seen_url[0] == "https://api.adzuna.com/v1/api/jobs/fr/search/1"
    assert seen_params[0]["what"] == "Data Scientist"
    assert seen_params[0]["where"] == "Paris"
    assert seen_params[0]["app_id"] == "adz-id"
    assert seen_params[0]["app_key"] == "adz-key"

    by_id = {offer.id: offer for offer in offers}
    cdi = by_id["adzuna-fr-998877"]
    assert cdi.title == "Développeur Python IA"
    assert "<b>" not in cdi.title
    assert cdi.company == "ParisLab"
    assert cdi.contract_type == "CDI"
    assert cdi.work_mode == "Hybrid"
    assert cdi.source == "adzuna"

    cdd = by_id["adzuna-fr-112233"]
    assert cdd.contract_type == "CDD"
    assert cdd.work_mode == "Remote"


def test_aggregator_auto_enables_configured_fr_eu_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """from_names(['all']) should include auth sources only when keys are set."""
    import job_match_agent.services.job_boards as js_module

    monkeypatch.setattr(js_module, "load_dotenv", lambda **kwargs: False)
    for var in (
        "FRANCE_TRAVAIL_CLIENT_ID",
        "FRANCE_TRAVAIL_CLIENT_SECRET",
        "ADZUNA_APP_ID",
        "ADZUNA_APP_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    zero_key_agg = MultiSourceJobAggregator.from_names(["all"])
    names_no_keys = [s.source_name for s in zero_key_agg.sources]
    assert len(names_no_keys) == 5
    assert "francetravail" not in names_no_keys
    assert "adzuna" not in names_no_keys

    # Explicit request without creds surfaces a clear setup warning
    explicit_ft = MultiSourceJobAggregator.from_names(["francetravail"])
    assert explicit_ft.fetch_jobs(keyword="python", limit=2) == []
    assert len(explicit_ft.last_errors) == 1
    assert "FRANCE_TRAVAIL_CLIENT_ID" in explicit_ft.last_errors[0]

    monkeypatch.setenv("FRANCE_TRAVAIL_CLIENT_ID", "ft-id")
    monkeypatch.setenv("FRANCE_TRAVAIL_CLIENT_SECRET", "ft-secret")
    monkeypatch.setenv("ADZUNA_APP_ID", "adz-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "adz-key")

    full_agg = MultiSourceJobAggregator.from_names(["all"])
    names_with_keys = [s.source_name for s in full_agg.sources]
    assert len(names_with_keys) == 7
    assert "francetravail" in names_with_keys
    assert "adzuna" in names_with_keys


def test_text_matching_empty_terms_unspecified_seniority_and_us_only_gating() -> None:
    """Verify empty-term guards, Unspecified seniority rank, and US-only penalty."""
    from job_match_agent.models import JobOffer
    from job_match_agent.services.text_matching import (
        contains_term,
        infer_offer_seniority_rank,
        matches_any_synonym,
        profile_relevance_score,
    )

    assert contains_term("Python", "") is False
    assert matches_any_synonym("Python", "   ") is False

    unspecified_offer = JobOffer(
        id="u-1",
        title="Software Engineer",
        company="Co",
        experience_level="Unspecified",
        description="Build apps.",
    )
    assert infer_offer_seniority_rank(unspecified_offer) is None

    us_only_offer = JobOffer(
        id="us-1",
        title="Python Engineer",
        company="USCo",
        location="Remote (US)",
        description="US only position building Python APIs.",
    )
    paris_profile = CandidateProfile(
        name="Alex",
        title="Python Engineer",
        years_experience=2,
        skills=["Python"],
        preferred_locations=["Paris"],
    )
    us_profile = CandidateProfile(
        name="Jordan",
        title="Python Engineer",
        years_experience=2,
        skills=["Python"],
        preferred_locations=["New York, US"],
    )
    assert profile_relevance_score(us_only_offer, paris_profile) < (
        profile_relevance_score(us_only_offer, us_profile)
    )
