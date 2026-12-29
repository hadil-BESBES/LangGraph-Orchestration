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


def test_extract_json_object_syntax_error_non_object_and_prose() -> None:
    """extract_json_object extracts from prose and rejects bad syntax or arrays."""
    assert json.loads(extract_json_object('Note: {"a": 1} done.')) == {"a": 1}

    with pytest.raises(LLMClientError, match="invalid JSON"):
        extract_json_object("{bad: json}")

    with pytest.raises(LLMClientError):
        extract_json_object("[1, 2]")


def test_extract_message_text_and_ollama_host_and_invoke_structured_error() -> None:
    """Verify message text extraction, Ollama URL detection, and schema errors."""
    from types import SimpleNamespace

    from job_match_agent.models import LLMJobEvaluation
    from job_match_agent.services.llm_client import (
        _extract_message_text,
        _is_local_ollama_endpoint,
        invoke_structured,
    )

    assert _extract_message_text("hello") == "hello"
    assert (
        _extract_message_text(SimpleNamespace(content=[{"text": "a"}, "b"])) == "a\nb"
    )
    with pytest.raises(LLMClientError, match="empty"):
        _extract_message_text("   ")
    with pytest.raises(LLMClientError, match="empty"):
        _extract_message_text(SimpleNamespace(content=[]))

    assert _is_local_ollama_endpoint("http://localhost:11434/v1") is True
    assert _is_local_ollama_endpoint("http://127.0.0.1:11434/v1") is True
    assert _is_local_ollama_endpoint("http://host.docker.internal:11434/v1") is True
    assert _is_local_ollama_endpoint("http://localhost:8000/v1") is False
    assert _is_local_ollama_endpoint("https://api.openai.com/v1") is False

    class _BadEvalClient:
        def complete_json(self, system_prompt: str, user_prompt: str) -> str:
            del system_prompt, user_prompt
            return '{"score": "not-an-int"}'

    with pytest.raises(LLMClientError, match="custom eval payload"):
        invoke_structured(
            _BadEvalClient(),
            LLMJobEvaluation,
            "sys",
            "usr",
            error_label="custom eval payload",
        )
