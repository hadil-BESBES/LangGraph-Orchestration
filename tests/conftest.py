"""Shared pytest configuration and opt-in gating for live LLM evals."""

from __future__ import annotations

import os
import re

import pytest

_NEGATED_EVAL_RE = re.compile(r"\bnot\s+\(?\s*eval\s*\)?", re.IGNORECASE)
_EVAL_TOKEN_RE = re.compile(r"\beval\b", re.IGNORECASE)
_SKIP_REASON = (
    "Opt-in live LLM evaluation (run with `uv run pytest -m eval` or `--run-eval`)."
)


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the ``--run-eval`` CLI option for live LLM benchmarks."""
    parser.addoption(
        "--run-eval",
        action="store_true",
        default=False,
        help="Run opt-in @pytest.mark.eval live LLM accuracy benchmarks.",
    )


def _is_eval_enabled(config: pytest.Config) -> bool:
    """Return True when the user explicitly opted in to live LLM evals."""
    if bool(config.getoption("--run-eval", default=False)):
        return True
    if os.environ.get("RUN_LLM_EVAL", "").strip().lower() in {"1", "true", "yes"}:
        return True
    markexpr = str(config.getoption("-m", default="") or "")
    if markexpr:
        cleaned = _NEGATED_EVAL_RE.sub("", markexpr)
        if _EVAL_TOKEN_RE.search(cleaned):
            return True
    return False


def pytest_collection_modifyitems(
    config: pytest.Config,
    items: list[pytest.Item],
) -> None:
    """Skip ``@pytest.mark.eval`` tests unless explicitly opted in."""
    if _is_eval_enabled(config):
        return
    skip_marker = pytest.mark.skip(reason=_SKIP_REASON)
    for item in items:
        if "eval" in item.keywords:
            item.add_marker(skip_marker)
