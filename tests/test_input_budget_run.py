"""The per-turn budget check against the real SDK run loop and ``_run_cycle``."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from agents import Agent, RunConfig, Runner, function_tool
from agents.items import ModelResponse
from agents.memory import SQLiteSession
from agents.models.interface import Model, ModelProvider
from agents.usage import Usage
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)

from strix.config import ContextSettings
from strix.config.models import _NonStreamingModel
from strix.core import execution
from strix.core.agents import AgentCoordinator
from strix.llm import compaction, context_budget, input_budget


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


@function_tool
def probe() -> str:
    """Return a long result."""
    return "r" * 800


class _ScriptedModel(Model):
    """Calls ``probe`` for ``tool_turns`` turns, then answers in text."""

    def __init__(self, tool_turns: int) -> None:
        self.tool_turns = tool_turns
        self.calls = 0
        self.inputs: list[list[Any]] = []

    async def get_response(
        self,
        _system_instructions: Any,
        input: Any,  # noqa: A002
        *_a: Any,
        **_k: Any,
    ) -> Any:
        self.calls += 1
        self.inputs.append(list(input) if isinstance(input, list) else [input])
        if self.calls <= self.tool_turns:
            output: list[Any] = [
                ResponseFunctionToolCall(
                    type="function_call",
                    call_id=f"call_{self.calls}",
                    name="probe",
                    arguments="{}",
                )
            ]
        else:
            output = [
                ResponseOutputMessage(
                    id="msg",
                    type="message",
                    role="assistant",
                    status="completed",
                    content=[ResponseOutputText(type="output_text", text="done", annotations=[])],
                )
            ]
        return ModelResponse(output=output, usage=Usage(), response_id=None)

    def stream_response(self, *_a: Any, **_k: Any) -> AsyncIterator[Any]:
        raise NotImplementedError


class _Provider(ModelProvider):
    def __init__(self, model: Model) -> None:
        self._model = _NonStreamingModel(model)

    def get_model(self, _model_name: str | None) -> Model:
        return self._model


def _use_context(monkeypatch: pytest.MonkeyPatch, context: ContextSettings) -> None:
    settings = SimpleNamespace(context=context)
    for module in (context_budget, input_budget, compaction):
        monkeypatch.setattr(module, "load_settings", lambda: settings)
    for module in (input_budget, compaction):
        monkeypatch.setattr(module, "count_tokens", lambda _m, t: len(t))
        monkeypatch.setattr(module, "output_limit", lambda _m: 0)


def _small_window() -> ContextSettings:
    # Sized in characters (see ``count_tokens`` above): room for ~5 probe turns.
    return ContextSettings(
        window_tokens=6_000,
        compact_buffer_tokens=1_000,
        keep_tokens=1_500,
        summary_max_tokens=500,
        stale_tool_results_after=0,
    )


async def test_sdk_run_stops_before_an_oversized_turn_and_keeps_the_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_context(monkeypatch, _small_window())
    model = _ScriptedModel(tool_turns=50)
    session = SQLiteSession("budget-test")
    run_config = input_budget.with_context_budget(
        RunConfig(model="tiny", model_provider=_Provider(model))
    )
    stream = Runner.run_streamed(
        Agent(name="a", instructions="sys", tools=[probe]),
        input="task",
        run_config=run_config,
        max_turns=60,
        session=session,
    )
    with pytest.raises(input_budget.ContextBudgetExceededError):
        async for _event in stream.stream_events():
            pass

    # It stopped early, and every finished turn is already in the session, so
    # compacting the session and replaying loses nothing.
    assert 3 <= model.calls < 12
    items = await session.get_items()
    outputs = [i for i in items if isinstance(i, dict) and i.get("type") == "function_call_output"]
    assert len(outputs) == model.calls
    session.close()


async def test_run_cycle_compacts_and_finishes(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_context(monkeypatch, _small_window())
    summaries: list[str] = []

    async def _fake_summarize(_model: str, prompt: str, *_a: Any, **_k: Any) -> str:
        summaries.append(prompt)
        return "## Objective\nkeep probing"

    monkeypatch.setattr(compaction, "_summarize", _fake_summarize)
    model = _ScriptedModel(tool_turns=30)
    session = SQLiteSession("budget-cycle")
    coordinator = AgentCoordinator()
    await coordinator.register("root", "strix", parent_id=None)

    result = await execution._run_cycle(
        Agent(name="a", instructions="sys", tools=[probe]),
        coordinator,
        "root",
        input_data="task",
        run_config=RunConfig(model="tiny", model_provider=_Provider(model)),
        context={},
        max_turns=100,
        session=session,
        interactive=False,
        event_sink=None,
        hooks=None,
    )

    assert result is not None
    assert cast("Any", result).final_output == "done"
    assert model.calls == 31
    # Far more compactions than the overflow-recovery limit, and none failed the run.
    assert len(summaries) > execution._MAX_COMPACTIONS_PER_CYCLE
    # No request ever exceeded the window.
    assert max(len(compaction._serialize_items(sent)) for sent in model.inputs) < 6_000
    items = await session.get_items()
    assert cast("dict[str, Any]", items[0])["content"].startswith("<conversation-checkpoint>")
    session.close()


async def test_run_cycle_stays_in_the_window_when_compaction_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A prompt that fills most of the window puts the request over budget
    while the session is still too short to summarise. The request must be cut
    to fit, not sent as it is for the rest of the cycle."""
    _use_context(monkeypatch, _small_window())
    summaries: list[str] = []

    async def _fake_summarize(_model: str, prompt: str, *_a: Any, **_k: Any) -> str:
        summaries.append(prompt)
        return "s" * 500

    monkeypatch.setattr(compaction, "_summarize", _fake_summarize)
    model = _ScriptedModel(tool_turns=12)
    session = SQLiteSession("budget-refused")
    coordinator = AgentCoordinator()
    await coordinator.register("root", "strix", parent_id=None)
    instructions = "i" * 3_600

    result = await execution._run_cycle(
        Agent(name="a", instructions=instructions, tools=[probe]),
        coordinator,
        "root",
        input_data="task",
        run_config=RunConfig(model="tiny", model_provider=_Provider(model)),
        context={},
        max_turns=100,
        session=session,
        interactive=False,
        event_sink=None,
        hooks=None,
    )

    assert cast("Any", result).final_output == "done"
    assert model.calls == 13
    largest = max(len(compaction._serialize_items(sent)) for sent in model.inputs)
    assert len(instructions) + largest < 6_000
    # Compaction is retried once the session has grown, not on every turn.
    assert 1 <= len(summaries) <= 6
    session.close()
