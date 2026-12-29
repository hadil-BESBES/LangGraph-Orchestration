"""Unit tests for SingleOfferLoader and job-agent compare CLI flows."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from rich.console import Console

from job_match_agent.cli import JobAgentCLI
from job_match_agent.services.offer_loader import SingleOfferLoader

REPO_ROOT = Path(__file__).resolve().parent.parent


class _CompareFakeLLMClient:
    """Deterministic fake LLM client for compare tests."""

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        return json.dumps(
            {
                "score": 89,
                "matching_skills": ["Python", "FastAPI", "Pydantic", "Pytest"],
                "missing_skills": [],
                "criteria_alignment": (
                    "Strong match for Junior CDI AI Engineer role in Paris."
                ),
                "tailored_pitch": (
                    "Alex matches the stack and CDI contract requirements."
                ),
            }
        )


def test_single_offer_loader_from_text_and_file(tmp_path: Path) -> None:
    """SingleOfferLoader should load inline text, .txt files, and .json files."""
    loader = SingleOfferLoader()

    offer_from_text = loader.from_text(
        "Hiring Junior Python AI Engineer (CDI) in Paris.",
        title="AI Engineer",
        company="ParisTech",
        location="Paris",
        contract_type="CDI",
    )
    assert offer_from_text.title == "AI Engineer"
    assert offer_from_text.contract_type == "CDI"

    with pytest.raises(ValueError, match="cannot be empty"):
        loader.from_text("   ")

    txt_offer = loader.load_from_file(REPO_ROOT / "examples" / "sample_offer.txt")
    assert "Sample Offer" in txt_offer.title
    assert "NovaFlow AI" in txt_offer.description

    json_file = tmp_path / "offer.json"
    json_file.write_text(
        json.dumps(
            {
                "id": "ext-1",
                "title": "LLM Backend Engineer",
                "company": "VectorCo",
                "location": "Remote",
                "contract_type": "CDI",
                "description": "Build OpenAI-compatible AI agents in Python.",
            }
        ),
        encoding="utf-8",
    )
    json_offer = loader.load_from_file(json_file)
    assert json_offer.id == "ext-1"
    assert json_offer.company == "VectorCo"

    with pytest.raises(FileNotFoundError):
        loader.load_from_file(tmp_path / "does_not_exist.txt")


def test_single_offer_loader_from_url_json_ld_and_html_fallback() -> None:
    """SingleOfferLoader.load_from_url should parse JSON-LD and HTML fallback."""
    json_ld_html = """
    <html>
      <head>
        <title>Careers Page</title>
        <script type="application/ld+json">
        {
          "@context": "https://schema.org/",
          "@type": "JobPosting",
          "title": "Junior Python AI Engineer",
          "hiringOrganization": {"@type": "Organization", "name": "Lumiere AI"},
          "employmentType": "CDI",
          "jobLocation": {
            "@type": "Place",
            "address": {"addressLocality": "Paris", "addressCountry": "FR"}
          },
          "description": "<p>Join Lumiere AI to build Python &amp; FastAPI tools.</p>"
        }
        </script>
      </head>
      <body>ignored fallback body</body>
    </html>
    """
    client_ld = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, text=json_ld_html)
        )
    )
    offer_ld = SingleOfferLoader(http_client=client_ld).load_from_url(
        "https://example.com/jobs/1"
    )
    assert offer_ld.title == "Junior Python AI Engineer"
    assert offer_ld.company == "Lumiere AI"
    assert offer_ld.contract_type == "CDI"
    assert offer_ld.location == "Paris, FR"
    assert "Python & FastAPI" in offer_ld.description

    plain_html = """
    <html>
      <head><title>Python Backend Dev - Acme</title></head>
      <body>
        <script>console.log("ignore me");</script>
        <main><h1>Python Backend Dev</h1>
        <p>We are seeking a Python developer skilled in FastAPI and Pydantic.</p>
        </main>
      </body>
    </html>
    """
    client_plain = httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, text=plain_html))
    )
    offer_plain = SingleOfferLoader(http_client=client_plain).load_from_url(
        "https://example.com/jobs/2"
    )
    assert offer_plain.title == "Python Backend Dev - Acme"
    assert "ignore me" not in offer_plain.description
    assert "FastAPI and Pydantic" in offer_plain.description

    client_403 = httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(403, text="Forbidden"))
    )
    with pytest.raises(ValueError, match="--offer-file or --offer-text"):
        SingleOfferLoader(http_client=client_403).load_from_url(
            "https://example.com/gated"
        )

    with pytest.raises(ValueError, match="http://"):
        SingleOfferLoader().load_from_url("ftp://example.com/job")


def test_cli_compare_command_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """job-agent compare should support --offer-file, --offer-text, and --offer-url."""
    out_json = tmp_path / "compare.json"
    console = Console(record=True)
    cli = JobAgentCLI(llm_client=_CompareFakeLLMClient(), console=console)

    code_file = cli.run(
        [
            "compare",
            "--profile",
            str(REPO_ROOT / "examples" / "candidate_profile.json"),
            "--offer-file",
            str(REPO_ROOT / "examples" / "sample_offer.txt"),
            "--offer-title",
            "Junior AI Python Engineer",
            "--offer-company",
            "NovaFlow AI",
            "--output-json",
            str(out_json),
        ]
    )
    assert code_file == 0
    assert out_json.is_file()
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["score"] == 89
    assert saved["job"]["company"] == "NovaFlow AI"
    assert "Compatibility Report" in console.export_text()

    code_text = cli.run(
        [
            "compare",
            "--profile",
            str(REPO_ROOT / "examples" / "candidate_profile.json"),
            "--offer-text",
            "Looking for a Junior Python FastAPI engineer on a CDI contract.",
        ]
    )
    assert code_text == 0

    fake_url_offer = SingleOfferLoader().from_text(
        "External URL Python AI Engineer CDI role.",
        title="External AI Engineer",
        company="RemoteCorp",
    )
    monkeypatch.setattr(
        SingleOfferLoader,
        "load_from_url",
        lambda self, url, **kwargs: fake_url_offer,
    )
    code_url = cli.run(
        [
            "compare",
            "--profile",
            str(REPO_ROOT / "examples" / "candidate_profile.json"),
            "--offer-url",
            "https://example.com/jobs/external",
        ]
    )
    assert code_url == 0

    code_missing = cli.run(
        [
            "compare",
            "--profile",
            str(REPO_ROOT / "examples" / "candidate_profile.json"),
        ]
    )
    assert code_missing == 1


def test_single_offer_loader_graph_json_ld_telecommute_and_error_edges(
    tmp_path: Path,
) -> None:
    """SingleOfferLoader handles @graph TELECOMMUTE, list contracts, and errors."""
    graph_html = """
    <html>
      <head>
        <script type="application/ld+json">
        {
          "@context": "https://schema.org/",
          "@graph": [
            {"@type": "WebSite", "name": "Example"},
            {
              "@type": ["JobPosting"],
              "title": "Remote ML Engineer",
              "hiringOrganization": "GraphLabs",
              "employmentType": ["FULL_TIME", "CONTRACT"],
              "jobLocationType": "TELECOMMUTE",
              "description": "<p>Build ML systems and Python APIs remotely.</p>"
            }
          ]
        }
        </script>
      </head>
      <body>ignored</body>
    </html>
    """
    client_graph = httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, text=graph_html))
    )
    offer = SingleOfferLoader(http_client=client_graph).load_from_url(
        "https://example.com/jobs/graph"
    )
    assert offer.title == "Remote ML Engineer"
    assert offer.company == "GraphLabs"
    assert offer.location == "Remote"
    assert offer.contract_type == "FULL_TIME, CONTRACT"

    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("   \n", encoding="utf-8")
    with pytest.raises(ValueError, match="Job offer file is empty"):
        SingleOfferLoader().load_from_file(empty_file)

    client_tiny = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, text="<html><body>Too short</body></html>")
        )
    )
    with pytest.raises(ValueError, match="Could not extract enough job text"):
        SingleOfferLoader(http_client=client_tiny).load_from_url(
            "https://example.com/tiny"
        )

    with pytest.raises(
        ValueError, match="Provide offer_url, offer_file, or offer_text."
    ):
        SingleOfferLoader().load()
