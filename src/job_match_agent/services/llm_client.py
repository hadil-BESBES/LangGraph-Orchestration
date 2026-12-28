"""OpenAI-compatible LLM client supporting local Ollama and cloud BYOK."""

from __future__ import annotations

import json
from typing import Protocol, TypeVar
from urllib.parse import urlparse

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError

from job_match_agent.config.llm_config import LLMSettings

TModel = TypeVar("TModel", bound=BaseModel)


class LLMClientError(RuntimeError):
    """Raised when an LLM request fails or returns invalid structured output."""


class SupportsJsonCompletion(Protocol):
    """Protocol for any LLM client capable of returning a JSON object string."""

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a JSON string response from system and user prompts.

        Args:
            system_prompt: System instructions constraining role and output format.
            user_prompt: User prompt payload to evaluate.

        Returns:
            A serialized JSON object string.
        """


_LOCAL_OLLAMA_HOSTS: frozenset[str] = frozenset(
    {"localhost", "127.0.0.1", "0.0.0.0", "host.docker.internal"}
)


def _is_local_ollama_endpoint(base_url: str) -> bool:
    """Return True when ``base_url`` targets a local Ollama HTTP endpoint.

    Args:
        base_url: OpenAI-compatible endpoint base URL.

    Returns:
        ``True`` if host is local and port is ``11434``, else ``False``.
    """
    parsed = urlparse(base_url)
    return parsed.hostname in _LOCAL_OLLAMA_HOSTS and parsed.port == 11434


def extract_json_object(raw_text: str) -> str:
    """Extract and validate a JSON object string from raw model output.

    Args:
        raw_text: Raw text returned by the LLM, optionally fenced in Markdown.

    Returns:
        A normalized JSON object string.

    Raises:
        LLMClientError: If no valid JSON object root can be extracted or parsed.
    """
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


def _extract_message_text(message: object) -> str:
    """Extract plain text from a LangChain message object or string response.

    Args:
        message: LangChain ``BaseMessage`` or raw string payload.

    Returns:
        Extracted non-empty response text.

    Raises:
        LLMClientError: If no textual content can be extracted.
    """
    if isinstance(message, str):
        text = message
    else:
        raw_content = getattr(message, "content", None)
        if isinstance(raw_content, str):
            text = raw_content
        elif isinstance(raw_content, list):
            parts = [
                str(block.get("text", "")) if isinstance(block, dict) else str(block)
                for block in raw_content
            ]
            text = "\n".join(part for part in parts if part)
        else:
            text = ""

    if not text.strip():
        raise LLMClientError("LangChain model response content was empty.")
    return text


class LangChainOpenAIClient:
    """LangChain ``ChatOpenAI`` client with Ollama-safe JSON and schema fallback.

    Attributes:
        settings (LLMSettings): Active endpoint configuration for LLM requests.
    """

    def __init__(
        self,
        settings: LLMSettings,
        chat_model: BaseChatModel | None = None,
    ) -> None:
        """Initialize the client with runtime settings and optional chat model.

        Args:
            settings: Validated endpoint and model configuration.
            chat_model: Optional pre-configured ``BaseChatModel`` for testing.
        """
        self.settings = settings
        if chat_model is not None:
            self._chat_model: BaseChatModel = chat_model
        elif _is_local_ollama_endpoint(settings.base_url):
            self._chat_model = ChatOpenAI(
                base_url=settings.base_url,
                api_key=settings.api_key,
                model=settings.model,
                temperature=settings.temperature,
                timeout=120.0,
                reasoning_effort="none",
            )
        else:
            self._chat_model = ChatOpenAI(
                base_url=settings.base_url,
                api_key=settings.api_key,
                model=settings.model,
                temperature=settings.temperature,
                timeout=120.0,
            )

    def _invoke_with_json_fallback(self, messages: list[BaseMessage]) -> object:
        """Invoke the chat model with ``json_object`` mode and plain fallback.

        Args:
            messages: Ordered LangChain system and user messages.

        Returns:
            Raw message returned by the underlying chat model.
        """
        try:
            return self._chat_model.bind(
                response_format={"type": "json_object"}
            ).invoke(messages)
        except Exception as exc:
            msg = str(exc).lower()
            if not any(
                token in msg
                for token in (
                    "response_format",
                    "json_object",
                    "unsupported",
                    "bad request",
                )
            ):
                raise
            return self._chat_model.invoke(messages)

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        """Send a chat request via LangChain and return a validated JSON string.

        Args:
            system_prompt: System prompt instructing the model to output JSON.
            user_prompt: User prompt containing the input payload.

        Returns:
            A normalized JSON object string extracted from the model response.

        Raises:
            LLMClientError: If invocation fails or output is not a JSON object.
        """
        messages: list[BaseMessage] = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        try:
            response = self._invoke_with_json_fallback(messages)
        except Exception as exc:
            raise LLMClientError(
                f"Failed to query LangChain endpoint "
                f"({self.settings.base_url}): {exc}"
            ) from exc

        text = _extract_message_text(response)
        return extract_json_object(text)

    def structured_invoke(
        self,
        schema: type[TModel],
        system_prompt: str,
        user_prompt: str,
    ) -> TModel:
        """Invoke ``with_structured_output`` with Ollama-safe JSON fallback.

        Args:
            schema: Target Pydantic v2 model class to validate against.
            system_prompt: System prompt instructing the model to output JSON.
            user_prompt: User prompt containing the input payload.

        Returns:
            Validated instance of ``schema``.

        Raises:
            LLMClientError: If both structured output and JSON fallback fail.
        """
        messages: list[BaseMessage] = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        try:
            structured_runnable = self._chat_model.with_structured_output(
                schema,
                method="json_mode",
            )
            parsed = structured_runnable.invoke(messages)
            if isinstance(parsed, schema):
                return parsed
            if isinstance(parsed, dict):
                return schema.model_validate(parsed)
        except Exception:
            pass

        raw_json = self.complete_json(system_prompt, user_prompt)
        try:
            return schema.model_validate_json(raw_json)
        except ValidationError as exc:
            raise LLMClientError(
                f"LLM output did not match {schema.__name__} schema: {exc}"
            ) from exc


def invoke_structured[TModel: BaseModel](
    llm_client: SupportsJsonCompletion,
    schema: type[TModel],
    system_prompt: str,
    user_prompt: str,
    *,
    error_label: str = "",
) -> TModel:
    """Invoke ``structured_invoke`` when available, falling back to JSON mode.

    Args:
        llm_client: Active LLM client implementing ``SupportsJsonCompletion``.
        schema: Target Pydantic v2 model class to validate against.
        system_prompt: System prompt instructing JSON output.
        user_prompt: User prompt containing the input payload.
        error_label: Optional label used in validation error messages.

    Returns:
        Validated instance of ``schema``.

    Raises:
        LLMClientError: If the model output violates ``schema``.
    """
    structured_fn = getattr(llm_client, "structured_invoke", None)
    if callable(structured_fn):
        return structured_fn(schema, system_prompt, user_prompt)

    raw_json = llm_client.complete_json(system_prompt, user_prompt)
    try:
        return schema.model_validate_json(raw_json)
    except ValidationError as exc:
        label = error_label or schema.__name__
        raise LLMClientError(f"LLM output did not match {label} schema: {exc}") from exc
