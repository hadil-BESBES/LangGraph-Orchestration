"""Offline unit tests for ReActAgent fallback, compaction, and guardrails."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from job_match_agent.agents.discovery_agent import build_discovery_agent
from job_match_agent.agents.react_agent import (
    _compact_messages_for_model,
    _compact_tool_payload,
    extract_tool_outputs,
    extract_turn_details,
)
from job_match_agent.config import LLMSettings
from job_match_agent.graph import build_agent_tools


class _StubLLM:
    """Minimal JSON completion stub for constructing agent tools."""

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        del system_prompt, user_prompt
        return "{}"


def test_react_agent_invoke_model_tool_unsupported_fallback_and_reraise() -> None:
    """ReActAgent falls back when tools are unsupported and re-raises other errors."""
    tools = build_agent_tools(llm_client=_StubLLM(), settings=LLMSettings())

    fallback_model = MagicMock()
    fallback_model.bind_tools.side_effect = RuntimeError("tool calling unsupported")
    fallback_model.invoke.return_value = AIMessage(content="Run via CLI.")

    discovery = build_discovery_agent(tools, fallback_model)
    trace = discovery.execute("Find Python roles")
    assert trace.reply == "Run via CLI."
    assert trace.tool_calls_made == []

    invoked_messages = fallback_model.invoke.call_args[0][0]
    assert isinstance(invoked_messages[0], SystemMessage)
    assert "Native tool calling is unavailable" in str(invoked_messages[0].content)
    assert "search_job_offers" in str(invoked_messages[0].content)

    failing_model = MagicMock()
    failing_model.bind_tools.side_effect = ConnectionError("network unreachable")

    failing_discovery = build_discovery_agent(tools, failing_model)
    with pytest.raises(ConnectionError, match="network unreachable"):
        failing_discovery.execute("Find Python roles")


def test_react_agent_execute_rejects_unauthorized_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ReActAgent.execute must raise ValueError on tool calls outside allowlist."""
    tools = build_agent_tools(llm_client=_StubLLM(), settings=LLMSettings())
    discovery = build_discovery_agent(tools, MagicMock())

    monkeypatch.setattr(
        discovery._graph,
        "invoke",
        lambda state: {
            "messages": [
                HumanMessage(content="x"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "draft_application",
                            "args": {},
                            "id": "bad_1",
                            "type": "tool_call",
                        }
                    ],
                ),
            ]
        },
    )

    with pytest.raises(
        ValueError, match="invoked unauthorized tools: draft_application"
    ):
        discovery.execute("x")


def test_compact_tool_payload_and_message_compaction_edges() -> None:
    """Compaction ignores non-matching payloads and trims only long offer text."""
    assert _compact_tool_payload(123) is None
    assert _compact_tool_payload("{bad") is None
    assert _compact_tool_payload("[1, 2]") is None
    assert _compact_tool_payload(json.dumps({"count": 0})) is None
    assert _compact_tool_payload(json.dumps({"offers": []})) is None
    assert (
        _compact_tool_payload(json.dumps({"offers": [{"description": "short"}]}))
        is None
    )

    long_desc = "A" * 240
    mixed_raw = json.dumps(
        {
            "count": 2,
            "offers": [
                "raw",
                {"id": "1", "description": long_desc},
            ],
        }
    )
    compacted_raw = _compact_tool_payload(mixed_raw)
    assert compacted_raw is not None
    parsed = json.loads(compacted_raw)
    assert parsed["offers"][0] == "raw"
    trimmed_desc = parsed["offers"][1]["description"]
    assert len(trimmed_desc) <= 183
    assert trimmed_desc.endswith("...")

    human_msg = HumanMessage(content="hi")
    short_tool_msg = ToolMessage(
        content=json.dumps({"offers": [{"description": "brief"}]}),
        tool_call_id="c1",
        name="search_job_offers",
    )
    long_tool_msg = ToolMessage(
        content=mixed_raw,
        tool_call_id="c2",
        name="search_job_offers",
    )
    result_msgs: list[Any] = _compact_messages_for_model(
        [human_msg, short_tool_msg, long_tool_msg]
    )
    assert result_msgs[0] is human_msg
    assert result_msgs[1] is short_tool_msg
    assert isinstance(result_msgs[2], ToolMessage)
    assert result_msgs[2].tool_call_id == "c2"
    assert result_msgs[2].name == "search_job_offers"
    assert json.loads(str(result_msgs[2].content))["offers"][1]["description"].endswith(
        "..."
    )


def test_extract_turn_details_and_tool_outputs_slice_after_last_human() -> None:
    """Turn extractors should slice strictly after the most recent HumanMessage."""
    messages = [
        HumanMessage(content="t1"),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "old_tool",
                    "args": {},
                    "id": "1",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(content='{"old": 1}', name="old_tool", tool_call_id="1"),
        AIMessage(content="old reply"),
        HumanMessage(content="t2"),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "new_tool",
                    "args": {},
                    "id": "2",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(content='{"ok": true}', name="new_tool", tool_call_id="2"),
        ToolMessage(content="not json", name="bad_json", tool_call_id="3"),
        ToolMessage(content="[1,2]", name="list_json", tool_call_id="4"),
        AIMessage(content="final reply"),
    ]

    reply, calls = extract_turn_details(messages)
    assert reply == "final reply"
    assert calls == ["new_tool"]
    assert extract_tool_outputs(messages) == [
        {"tool": "new_tool", "output": {"ok": True}}
    ]
