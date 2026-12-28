"""Unit tests for JSON object extraction from LLM outputs."""

from __future__ import annotations

import json

import pytest

from job_match_agent.services.llm_client import LLMClientError, extract_json_object


def test_extract_json_object_plain_and_markdown_fenced() -> None:
    """extract_json_object should handle plain JSON and fenced markdown blocks."""
    plain = '{"score": 90, "matching_skills": ["Python"]}'
    assert json.loads(extract_json_object(plain))["score"] == 90

    fenced = (
        'Here is the analysis:\n```json\n{"score": 77, "tailored_pitch": "Fit."}\n```'
    )
    assert json.loads(extract_json_object(fenced))["score"] == 77


def test_extract_json_object_raises_on_non_json() -> None:
    """Non-JSON model output should raise LLMClientError."""
    with pytest.raises(LLMClientError):
        extract_json_object("Sorry, I cannot output JSON right now.")
