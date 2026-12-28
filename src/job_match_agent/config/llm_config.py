"""Per-agent LLM endpoint settings and agent specification schemas."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator

ExecutorAgentRole = Literal[
    "agent_discovery",
    "agent_matching",
    "agent_profile",
    "agent_cv",
    "agent_application",
]
AgentRole = Literal[
    "scoping_agent",
    "agent_discovery",
    "agent_matching",
    "agent_profile",
    "agent_cv",
    "agent_application",
]
ScopingAction = Literal["direct_reply", "clarify", "delegate"]
ExecutionMode = Literal["router", "react", "workflow"]


class LLMSettings(BaseModel):
    """Runtime settings for connecting to an OpenAI-compatible LLM endpoint.

    Attributes:
        base_url (str): Base URL of the OpenAI-compatible HTTP endpoint.
        api_key (str): API key or local placeholder token (for example, ``ollama``).
        model (str): Target model identifier served by the endpoint.
        temperature (float): Sampling temperature in the range ``[0.0, 2.0]``.
    """

    model_config = ConfigDict(str_strip_whitespace=True, frozen=True)

    base_url: str = Field(default="http://localhost:11434/v1", min_length=1)
    api_key: str = Field(default="ollama", min_length=1)
    model: str = Field(default="gemma4:e4b", min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        """Ensure base_url uses http:// or https://.

        Args:
            value: Raw base URL string to validate.

        Returns:
            The validated base URL string.

        Raises:
            ValueError: If ``value`` does not start with ``http://`` or ``https://``.
        """
        if not value.startswith(("http://", "https://")):
            raise ValueError("base_url must start with 'http://' or 'https://'")
        return value

    def masked_api_key(self) -> str:
        """Return a safe masked representation of the configured API key.

        Returns:
            A redacted key string safe for terminal display.
        """
        if self.api_key == "ollama":
            return "ollama"
        if len(self.api_key) <= 4:
            return "***"
        return f"{self.api_key[:3]}***"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> LLMSettings:
        """Load LLM settings from environment variables or a custom mapping.

        Args:
            env: Optional mapping of environment variable names to values. When
                omitted, loads ``.env`` and reads ``os.environ``.

        Returns:
            A validated ``LLMSettings`` instance populated from the environment.
        """
        if env is None:
            load_dotenv(override=False)
            source: Mapping[str, str] = os.environ
        else:
            source = env

        base_url = (
            source.get("LLM_BASE_URL")
            or source.get("OPENAI_BASE_URL")
            or "http://localhost:11434/v1"
        )
        api_key = source.get("LLM_API_KEY") or source.get("OPENAI_API_KEY") or "ollama"
        model = source.get("LLM_MODEL") or "gemma4:e4b"
        raw_temp = source.get("LLM_TEMPERATURE")
        temperature = float(raw_temp) if raw_temp else 0.2

        return cls(
            base_url=base_url,
            api_key=api_key,
            model=model,
            temperature=temperature,
        )


class AgentSpec(BaseModel):
    """Immutable specification defining one agent's scope, actions, and tools.

    Attributes:
        role (AgentRole): Canonical graph node identifier for the agent.
        display_name (str): Human-readable title displayed in CLI/docs.
        scope (str): Clear boundary of what the agent is responsible for.
        actions (tuple[str, ...]): Defined actions the agent is authorized to
            perform.
        allowed_tools (tuple[str, ...]): Hard-enforced allowlist of ``@tool``
            names bound to this agent (empty for ``scoping_agent``).
        recommended_tier (str): Suggested model capability tier for this role.
        execution_mode (ExecutionMode): Runtime graph pattern for this role
            (``router``, ``react``, or deterministic ``workflow``).
    """

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    role: AgentRole
    display_name: str = Field(min_length=1)
    scope: str = Field(min_length=1)
    actions: tuple[str, ...] = Field(default_factory=tuple)
    allowed_tools: tuple[str, ...] = Field(default_factory=tuple)
    recommended_tier: str = Field(default="")
    execution_mode: ExecutionMode = Field(default="react")


AGENT_LLM_ENV_PREFIXES: dict[AgentRole, str] = {
    "scoping_agent": "SCOPING_AGENT_LLM",
    "agent_discovery": "DISCOVERY_AGENT_LLM",
    "agent_matching": "MATCHING_AGENT_LLM",
    "agent_profile": "PROFILE_AGENT_LLM",
    "agent_cv": "CV_AGENT_LLM",
    "agent_application": "APPLICATION_AGENT_LLM",
}


class AgentLLMSettings(BaseModel):
    """Per-agent LLM endpoint, model, and API key configuration with inheritance.

    Attributes:
        default (LLMSettings): Global fallback configuration loaded from
            ``LLM_*`` environment variables.
        by_role (dict[AgentRole, LLMSettings]): Resolved ``LLMSettings`` per
            agent role, inheriting unset fields from ``default``.
    """

    model_config = ConfigDict(frozen=True)

    default: LLMSettings = Field(default_factory=LLMSettings)
    by_role: dict[AgentRole, LLMSettings] = Field(default_factory=dict)

    def for_role(self, role: AgentRole) -> LLMSettings:
        """Return resolved ``LLMSettings`` for the requested agent role.

        Args:
            role: Canonical agent role identifier.

        Returns:
            Role-specific ``LLMSettings`` when configured, else ``default``.
        """
        return self.by_role.get(role, self.default)

    def has_custom_override(self, role: AgentRole) -> bool:
        """Check whether an agent role differs from the global default settings.

        Args:
            role: Canonical agent role identifier.

        Returns:
            ``True`` if the role has custom base URL, key, model, or temperature.
        """
        return self.for_role(role) != self.default

    @classmethod
    def from_default(cls, settings: LLMSettings) -> AgentLLMSettings:
        """Build an ``AgentLLMSettings`` applying one config to every agent role.

        Args:
            settings: Shared ``LLMSettings`` used for ``default`` and all roles.

        Returns:
            A new ``AgentLLMSettings`` mapping every role to ``settings``.
        """
        return cls(
            default=settings,
            by_role={role: settings for role in AGENT_LLM_ENV_PREFIXES},
        )

    @classmethod
    def resolve(
        cls,
        *,
        settings: LLMSettings | None = None,
        agent_llm_settings: AgentLLMSettings | None = None,
    ) -> AgentLLMSettings:
        """Resolve explicit per-agent settings, shared settings, or env defaults.

        Args:
            settings: Optional shared ``LLMSettings`` fallback.
            agent_llm_settings: Optional pre-resolved ``AgentLLMSettings``.

        Returns:
            Validated ``AgentLLMSettings`` ready for per-role client wiring.
        """
        if agent_llm_settings is not None:
            return agent_llm_settings
        if settings is not None:
            return cls.from_default(settings)
        return cls.from_env()

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
    ) -> AgentLLMSettings:
        """Load global fallback and per-agent LLM overrides from environment.

        Args:
            env: Optional environment mapping for testing. When omitted, loads
                ``.env`` via ``load_dotenv`` and reads ``os.environ``.

        Returns:
            Validated ``AgentLLMSettings`` with field-level inheritance from
            ``default``.
        """
        if env is None:
            load_dotenv(override=False)
            source: Mapping[str, str] = os.environ
        else:
            source = env

        default = LLMSettings.from_env(env=source)
        by_role: dict[AgentRole, LLMSettings] = {}
        for role, prefix in AGENT_LLM_ENV_PREFIXES.items():
            raw_temp = source.get(f"{prefix}_TEMPERATURE")
            temperature = float(raw_temp) if raw_temp else default.temperature
            by_role[role] = LLMSettings(
                base_url=source.get(f"{prefix}_BASE_URL") or default.base_url,
                api_key=source.get(f"{prefix}_API_KEY") or default.api_key,
                model=source.get(f"{prefix}_MODEL") or default.model,
                temperature=temperature,
            )

        return cls(default=default, by_role=by_role)

    def with_global_override(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
    ) -> AgentLLMSettings:
        """Apply explicit CLI overrides uniformly across default and all roles.

        Args:
            base_url: Optional endpoint base URL override.
            api_key: Optional API key override.
            model: Optional model name override.
            temperature: Optional sampling temperature override.

        Returns:
            A new validated ``AgentLLMSettings`` containing applied overrides.
        """
        updates: dict[str, object] = {}
        if base_url is not None:
            updates["base_url"] = base_url
        if api_key is not None:
            updates["api_key"] = api_key
        if model is not None:
            updates["model"] = model
        if temperature is not None:
            updates["temperature"] = temperature
        if not updates:
            return self

        new_default = LLMSettings.model_validate(
            {**self.default.model_dump(), **updates}
        )
        new_by_role: dict[AgentRole, LLMSettings] = {
            role: LLMSettings.model_validate(
                {**self.for_role(role).model_dump(), **updates}
            )
            for role in AGENT_LLM_ENV_PREFIXES
        }
        return AgentLLMSettings(default=new_default, by_role=new_by_role)
