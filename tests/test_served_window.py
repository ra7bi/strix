"""Reading the loaded context size from Ollama and llama.cpp."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from strix.llm import served_window


if TYPE_CHECKING:
    import pytest


def _serve(monkeypatch: pytest.MonkeyPatch, pages: dict[str, Any]) -> list[str]:
    asked: list[str] = []

    def _get(url: str) -> Any:
        asked.append(url)
        if url not in pages:
            raise OSError("404")
        return pages[url]

    monkeypatch.setattr(served_window, "_get_json", _get)
    return asked


def test_ollama_reports_the_loaded_size_not_the_model_maximum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _serve(
        monkeypatch,
        {
            "http://localhost:11434/api/ps": {
                "models": [
                    {"name": "other:7b", "context_length": 131_072},
                    {"name": "qwen:9b", "model": "qwen:9b", "context_length": 4_096},
                ]
            }
        },
    )
    assert served_window.served_window("ollama/qwen:9b", None) == 4_096
    assert asked == ["http://localhost:11434/api/ps"]


def test_ollama_behind_the_openai_route_and_the_latest_tag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(
        monkeypatch,
        {"http://box:11434/api/ps": {"models": [{"name": "qwen:latest", "context_length": 8_192}]}},
    )
    assert served_window.served_window("openai/qwen", "http://box:11434/v1/") == 8_192


def test_llama_cpp_props(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(
        monkeypatch,
        {"http://box:8080/props": {"default_generation_settings": {"n_ctx": 16_384}}},
    )
    assert served_window.served_window("openai/local", "http://box:8080/v1") == 16_384


def test_unknown_when_nothing_answers_or_the_model_is_not_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, {"http://localhost:11434/api/ps": {"models": []}})
    assert served_window.served_window("ollama/qwen:9b", None) is None
    assert served_window.served_window("openai/local", "http://box:8080/v1") is None
    # A hosted model with no base URL is never probed.
    assert served_window.served_window("anthropic/claude", None) is None
