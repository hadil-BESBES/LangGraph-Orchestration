"""Repository compliance and package smoke tests."""

from __future__ import annotations

import tomllib
from pathlib import Path

from job_match_agent import __version__
from job_match_agent.cli import JobAgentCLI

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_license_exists_and_is_mit() -> None:
    """Verify LICENSE exists, is non-empty, and uses the MIT license."""
    license_path = REPO_ROOT / "LICENSE"
    assert license_path.is_file()
    content = license_path.read_text(encoding="utf-8")
    assert "MIT License" in content
    assert "hadil-BESBES" in content


def test_readme_exists_is_english_and_centered() -> None:
    """Verify README.md exists in English with centered header and badges."""
    readme_path = REPO_ROOT / "README.md"
    assert readme_path.is_file()
    content = readme_path.read_text(encoding="utf-8")
    assert len(content.strip()) > 0
    assert '<div align="center">' in content
    assert "<h1>Job-Search-Agent</h1>" in content
    for section in (
        "## Key Features",
        "## Architecture Pipeline",
        "## Quick Start",
    ):
        assert section in content
    assert "img.shields.io/badge" in content


def test_precommit_config_includes_betterleaks() -> None:
    """Verify .pre-commit-config.yaml exists and enables betterleaks."""
    config_path = REPO_ROOT / ".pre-commit-config.yaml"
    assert config_path.is_file()
    content = config_path.read_text(encoding="utf-8")
    assert "betterleaks" in content


def test_pyproject_metadata_and_script_entrypoint() -> None:
    """Verify pyproject.toml declares package metadata and CLI/MCP entrypoints."""
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert pyproject_path.is_file()
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data["project"]
    assert project["name"] == "job-match-agent"
    assert project["scripts"]["job-agent"] == "job_match_agent.cli:main"
    assert project["scripts"]["job-agent-mcp"] == "job_match_agent.mcp_server:main"
    assert (REPO_ROOT / "mcp_server.py").is_file()


def test_package_version_and_cli_smoke() -> None:
    """Verify package version and smoke execution of JobAgentCLI."""
    assert __version__ == "0.1.0"
    assert JobAgentCLI().run([]) == 0


def test_github_actions_ci_workflow_exists() -> None:
    """Verify .github/workflows/ci.yml exists and runs repo-tests and unit-tests."""
    workflow_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    assert workflow_path.is_file()
    content = workflow_path.read_text(encoding="utf-8")
    for token in (
        "repo-tests",
        "unit-tests",
        "pytest",
        "run_quality.sh",
        "betterleaks",
    ):
        assert token in content
