"""Unit tests for the OpenAICompatibleClient and JSON extraction."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from openai import BadRequestError

from job_match_agent.llm_client import (
    LLMClientError,
    OpenAICompatibleClient,
    extract_json_object,
)
from job_match_agent.models import LLMSettings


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


def test_openai_compatible_client_calls_chat_completions() -> None:
    """OpenAICompatibleClient should pass model, temperature, and messages."""
    fake_sdk = MagicMock()
    fake_sdk.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"score": 88, "matching_skills": ["Python"], '
                    '"missing_skills": [], "tailored_pitch": "Strong match."}'
                )
            )
        ]
    )

    settings = LLMSettings(
        base_url="http://localhost:11434/v1",
        api_key="ollama",
        model="gemma4:e4b",
        temperature=0.1,
    )
    client = OpenAICompatibleClient(settings=settings, client=fake_sdk)

    result = client.complete_json("system msg", "user msg")
    parsed = json.loads(result)
    assert parsed["score"] == 88

    fake_sdk.chat.completions.create.assert_called_once_with(
        model="gemma4:e4b",
        temperature=0.1,
        messages=[
            {"role": "system", "content": "system msg"},
            {"role": "user", "content": "user msg"},
        ],
        response_format={"type": "json_object"},
    )


def test_openai_compatible_client_retries_without_response_format() -> None:
    """Client should retry without response_format if endpoint rejects it."""
    fake_sdk = MagicMock()
    request = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")
    response = httpx.Response(400, request=request)
    err = BadRequestError(
        "response_format is not supported by this model",
        response=response,
        body=None,
    )
    ok_reply = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"score": 75, "matching_skills": [], '
                    '"missing_skills": [], "tailored_pitch": "Fallback worked."}'
                )
            )
        ]
    )
    fake_sdk.chat.completions.create.side_effect = [err, ok_reply]

    client = OpenAICompatibleClient(settings=LLMSettings(), client=fake_sdk)
    result = client.complete_json("sys", "usr")
    assert json.loads(result)["score"] == 75
    assert fake_sdk.chat.completions.create.call_count == 2
    assert "response_format" not in (
        fake_sdk.chat.completions.create.call_args_list[1].kwargs
    )


def test_openai_compatible_client_wraps_sdk_exceptions() -> None:
    """SDK or connection errors should be wrapped in LLMClientError."""
    fake_sdk = MagicMock()
    fake_sdk.chat.completions.create.side_effect = ConnectionError("Connection refused")

    client = OpenAICompatibleClient(settings=LLMSettings(), client=fake_sdk)
    with pytest.raises(LLMClientError, match="Failed to query OpenAI-compatible"):
        client.complete_json("sys", "usr")
