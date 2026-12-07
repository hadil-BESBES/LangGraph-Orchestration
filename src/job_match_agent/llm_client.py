"""OpenAI-compatible LLM client supporting local Ollama and cloud BYOK."""

from __future__ import annotations

import json
from typing import Protocol

from openai import BadRequestError, OpenAI

from job_match_agent.models import LLMSettings


class LLMClientError(RuntimeError):
    """Raised when an LLM request fails or returns invalid structured output."""


class SupportsJsonCompletion(Protocol):
    """Protocol for any LLM client capable of returning a JSON object string."""

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a JSON string response from system and user prompts."""


def extract_json_object(raw_text: str) -> str:
    """Extract and validate a JSON object string from raw model output."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise LLMClientError("Model response did not contain a JSON object.")

    candidate = text[start : end + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise LLMClientError(f"Model response contained invalid JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise LLMClientError("Model response JSON root must be an object.")

    return json.dumps(parsed)


class OpenAICompatibleClient:
    """Client wrapping the OpenAI SDK for local (Ollama) and cloud BYOK endpoints."""

    def __init__(self, settings: LLMSettings, client: OpenAI | None = None) -> None:
        """Initialize the client with runtime settings and an optional SDK instance."""
        self.settings = settings
        self._client = client or OpenAI(
            base_url=settings.base_url,
            api_key=settings.api_key,
            timeout=120.0,
        )

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        """Send a chat completion request and return a validated JSON object string."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            try:
                response = self._client.chat.completions.create(
                    model=self.settings.model,
                    temperature=self.settings.temperature,
                    messages=messages,
                    response_format={"type": "json_object"},
                )
            except BadRequestError as exc:
                if "response_format" not in str(exc).lower():
                    raise
                response = self._client.chat.completions.create(
                    model=self.settings.model,
                    temperature=self.settings.temperature,
                    messages=messages,
                )
        except Exception as exc:
            raise LLMClientError(
                f"Failed to query OpenAI-compatible endpoint "
                f"({self.settings.base_url}): {exc}"
            ) from exc

        choices = getattr(response, "choices", None)
        if not choices:
            raise LLMClientError("Model response contained no choices.")

        content = getattr(choices[0].message, "content", None)
        if not content or not isinstance(content, str):
            raise LLMClientError("Model response content was empty.")

        return extract_json_object(content)
