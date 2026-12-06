"""The startup check of the context window."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from strix.config import ContextSettings
from strix.interface import context_check


if TYPE_CHECKING:
    import pytest


def _settings(context: ContextSettings) -> Any:
    return SimpleNamespace(
        context=context, llm=SimpleNamespace(model="ollama/qwen:9b", api_base=None)
    )


def _served(monkeypatch: pytest.MonkeyPatch, window: int | None) -> None:
    monkeypatch.setattr(context_check, "served_window", lambda _model, _base: window)


def test_nothing_to_check_without_a_window(monkeypatch: pytest.MonkeyPatch) -> None:
    _served(monkeypatch, 4_096)
    settings = _settings(ContextSettings())
    assert context_check.check_context_window(settings) == []
    assert settings.context.window_tokens is None


def test_lowers_the_window_to_what_the_server_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    _served(monkeypatch, 32_768)
    settings = _settings(ContextSettings(window_tokens=81_920, tool_output_max_lines=50))
    warnings = context_check.check_context_window(settings)
    assert len(warnings) == 1
    assert "32768" in warnings[0]
    assert settings.context.window_tokens == 32_768
    # Budgets follow the new window; what the operator set stays.
    assert settings.context.compact_buffer_tokens == 4_096
    assert settings.context.tool_output_max_lines == 50


def test_a_larger_or_unknown_served_window_changes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for served in (131_072, None):
        _served(monkeypatch, served)
        settings = _settings(ContextSettings(window_tokens=32_768))
        assert context_check.check_context_window(settings) == []
        assert settings.context.window_tokens == 32_768


def test_warns_about_an_assumed_and_a_cramped_window(monkeypatch: pytest.MonkeyPatch) -> None:
    _served(monkeypatch, None)
    assumed = context_check.check_context_window(_settings(ContextSettings(profile="small")))
    assert len(assumed) == 1
    assert "STRIX_CONTEXT_WINDOW" in assumed[0]
    cramped = context_check.check_context_window(_settings(ContextSettings(window_tokens=16_384)))
    assert len(cramped) == 1
    assert "16384" in cramped[0]
