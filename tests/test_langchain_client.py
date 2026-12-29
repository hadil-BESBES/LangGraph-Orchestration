"""Unit tests for LangChainOpenAIClient and Ollama-safe JSON fallbacks."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from job_match_agent.config import LLMSettings
from job_match_agent.models import LLMJobEvaluation
from job_match_agent.services.llm_client import LangChainOpenAIClient, LLMClientError


def test_langchain_client_structured_invoke_happy_path() -> None:
    """structured_invoke should return the validated Pydantic model from json_mode."""
    expected = LLMJobEvaluation(
        score=89,
        matching_skills=["Python", "LangGraph"],
        missing_skills=[],
        criteria_alignment="Strong fit.",
        tailored_pitch="Solid LangGraph and Python experience.",
    )
    structured_runnable = MagicMock()
    structured_runnable.invoke.return_value = expected

    fake_chat = MagicMock()
    fake_chat.with_structured_output.return_value = structured_runnable

    client = LangChainOpenAIClient(settings=LLMSettings(), chat_model=fake_chat)
    result = client.structured_invoke(LLMJobEvaluation, "sys", "usr")

    assert result == expected
    fake_chat.with_structured_output.assert_called_once_with(
        LLMJobEvaluation,
        method="json_mode",
    )

    local_client = LangChainOpenAIClient(settings=LLMSettings())
    assert getattr(local_client._chat_model, "reasoning_effort", None) == "none"
    cloud_client = LangChainOpenAIClient(
        settings=LLMSettings(
            base_url="https://api.openai.com/v1",
            api_key="sk-test",
            model="gpt-4o-mini",
        )
    )
    assert getattr(cloud_client._chat_model, "reasoning_effort", None) is None


def test_langchain_client_structured_invoke_falls_back_to_raw_json() -> None:
    """structured_invoke should fall back to complete_json if json_mode fails."""
    structured_runnable = MagicMock()
    structured_runnable.invoke.side_effect = RuntimeError("json_mode unsupported")

    bound_runnable = MagicMock()
    bound_runnable.invoke.side_effect = RuntimeError("response_format unsupported")

    fake_chat = MagicMock()
    fake_chat.with_structured_output.return_value = structured_runnable
    fake_chat.bind.return_value = bound_runnable
    fake_chat.invoke.return_value = SimpleNamespace(
        content='```json\n{"score": 84, "matching_skills": ["Python"], '
        '"missing_skills": [], "criteria_alignment": "Good fit.", '
        '"tailored_pitch": "Experienced Python developer."}\n```'
    )

    client = LangChainOpenAIClient(settings=LLMSettings(), chat_model=fake_chat)
    result = client.structured_invoke(LLMJobEvaluation, "sys", "usr")

    assert result.score == 84
    assert result.matching_skills == ["Python"]
    fake_chat.invoke.assert_called_once()


def test_langchain_client_complete_json_falls_back_without_response_format() -> None:
    """complete_json should retry plain invoke when response_format is rejected."""
    bound_runnable = MagicMock()
    bound_runnable.invoke.side_effect = ValueError(
        "Bad request: response_format is not supported"
    )

    fake_chat = MagicMock()
    fake_chat.bind.return_value = bound_runnable
    fake_chat.invoke.return_value = SimpleNamespace(
        content=[{"type": "text", "text": '{"score": 71, "tailored_pitch": "Fit."}'}]
    )

    client = LangChainOpenAIClient(settings=LLMSettings(), chat_model=fake_chat)
    raw = client.complete_json("sys", "usr")

    assert json.loads(raw)["score"] == 71
    fake_chat.invoke.assert_called_once()


def test_langchain_client_wraps_connection_errors() -> None:
    """Connection or runtime failures should raise LLMClientError."""
    bound_runnable = MagicMock()
    bound_runnable.invoke.side_effect = ConnectionError("Ollama unreachable")

    fake_chat = MagicMock()
    fake_chat.bind.return_value = bound_runnable

    client = LangChainOpenAIClient(settings=LLMSettings(), chat_model=fake_chat)
    with pytest.raises(LLMClientError, match="Failed to query LangChain endpoint"):
        client.complete_json("sys", "usr")


def test_langchain_client_structured_invoke_dict_return_and_validation_error() -> None:
    """structured_invoke validates dict returns and wraps fallback schema errors."""
    dict_runnable = MagicMock()
    dict_runnable.invoke.return_value = {
        "score": 82,
        "matching_skills": ["Python"],
        "missing_skills": [],
        "criteria_alignment": "Strong.",
        "tailored_pitch": "Good Python background.",
    }
    chat_dict = MagicMock()
    chat_dict.with_structured_output.return_value = dict_runnable

    client_dict = LangChainOpenAIClient(settings=LLMSettings(), chat_model=chat_dict)
    parsed = client_dict.structured_invoke(LLMJobEvaluation, "sys", "usr")
    assert isinstance(parsed, LLMJobEvaluation)
    assert parsed.score == 82

    broken_structured = MagicMock()
    broken_structured.invoke.side_effect = RuntimeError("json_mode unsupported")
    invalid_bound = MagicMock()
    invalid_bound.invoke.return_value = SimpleNamespace(content='{"score": 500}')
    chat_bad = MagicMock()
    chat_bad.with_structured_output.return_value = broken_structured
    chat_bad.bind.return_value = invalid_bound

    client_bad = LangChainOpenAIClient(settings=LLMSettings(), chat_model=chat_bad)
    with pytest.raises(LLMClientError, match="did not match LLMJobEvaluation schema"):
        client_bad.structured_invoke(LLMJobEvaluation, "sys", "usr")
