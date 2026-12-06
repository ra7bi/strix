"""Tests for the declared context window and the per-turn input budget."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from agents.run_config import CallModelData, ModelInputData, RunConfig

from strix.config import ContextSettings
from strix.llm import compaction, context_budget, input_budget


if TYPE_CHECKING:
    from collections.abc import Callable


def _call(call_id: str) -> dict[str, Any]:
    return {"type": "function_call", "call_id": call_id, "name": "exec_command", "arguments": "{}"}


def _output(call_id: str, text: str) -> dict[str, Any]:
    return {"type": "function_call_output", "call_id": call_id, "output": text}


def _tool_turns(n: int, text: str = "x" * 1000) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = [{"role": "user", "content": "task"}]
    for i in range(n):
        items += [_call(f"c{i}"), _output(f"c{i}", text)]
    return items


def test_default_settings_have_no_window() -> None:
    context = ContextSettings()
    assert context.window_tokens is None
    assert not context.small_profile
    assert context.compact_buffer_tokens == 20_000
    assert context.stale_tool_results_after == 0


def test_window_scales_unset_budgets() -> None:
    context = ContextSettings(window_tokens=32_768)
    assert context.small_profile
    assert context.fallback_context_tokens == 32_768
    assert context.compact_buffer_tokens == 4_096
    assert context.keep_tokens == 5_461
    assert context.tool_output_max_tokens == 2_730
    assert context.tool_output_max_bytes == 10_920
    assert context.stale_tool_results_after == 6


def test_window_keeps_explicit_budgets() -> None:
    context = ContextSettings(window_tokens=16_000, keep_tokens=3_000, tool_output_max_lines=50)
    assert context.keep_tokens == 3_000
    assert context.tool_output_max_lines == 50
    assert context.compact_buffer_tokens == 2_000


def test_large_window_is_not_small_profile() -> None:
    context = ContextSettings(window_tokens=128_000)
    assert not context.small_profile
    assert context.compact_buffer_tokens == 20_000
    assert context.fallback_context_tokens == 128_000


def test_caps_stop_growing_on_a_comfortable_window() -> None:
    context = ContextSettings(window_tokens=81_920)
    assert context.small_profile
    assert context.compact_buffer_tokens == 8_192
    assert context.keep_tokens == 8_000
    assert context.tool_output_max_tokens == 3_000


def test_profile_can_be_forced() -> None:
    assert ContextSettings(profile="small").small_profile
    assert ContextSettings(profile="SMALL").tool_output_max_lines == 300
    assert not ContextSettings(window_tokens=16_000, profile="full").small_profile


def _use_context(monkeypatch: pytest.MonkeyPatch, context: ContextSettings) -> None:
    settings = SimpleNamespace(context=context)
    monkeypatch.setattr(context_budget, "load_settings", lambda: settings)
    monkeypatch.setattr(input_budget, "load_settings", lambda: settings)


def test_declared_window_overrides_model_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_context(monkeypatch, ContextSettings(window_tokens=16_000))
    assert context_budget.context_window("gpt-4o") == 16_000
    assert context_budget.output_limit("gpt-4o") == 2_000


def test_elide_keeps_everything_until_a_full_step() -> None:
    items = _tool_turns(5)
    assert input_budget.elide_stale_tool_results(items, 3) is items
    assert input_budget.elide_stale_tool_results(items, 0) is items


def test_elide_stubs_old_results_in_steps() -> None:
    def stubbed(n: int) -> int:
        out = input_budget.elide_stale_tool_results(_tool_turns(n), 3)
        return sum(
            1
            for item in out
            if item.get("type") == "function_call_output" and item["output"].startswith("[older")
        )

    # The cut-off moves 3 at a time, so the prefix is stable in between.
    assert [stubbed(n) for n in (6, 7, 8, 9, 12)] == [3, 3, 3, 6, 9]


def test_elide_leaves_short_results_and_pairing_alone() -> None:
    items = _tool_turns(6, text="ok")
    out = input_budget.elide_stale_tool_results(items, 3)
    assert out == items
    long_items = _tool_turns(6)
    out = input_budget.elide_stale_tool_results(long_items, 3)
    assert [i.get("call_id") for i in out] == [i.get("call_id") for i in long_items]
    assert long_items[2]["output"] == "x" * 1000  # the session copy is untouched


def _filter(monkeypatch: pytest.MonkeyPatch, context: ContextSettings) -> Callable[..., Any]:
    _use_context(monkeypatch, context)
    monkeypatch.setattr(input_budget, "count_tokens", lambda _m, t: len(t))
    monkeypatch.setattr(input_budget, "output_limit", lambda _m: 0)
    run_config = input_budget.with_context_budget(RunConfig(model="ollama/tiny"))
    assert run_config.call_model_input_filter is not None
    return run_config.call_model_input_filter


def _data(items: list[Any], instructions: str = "sys") -> CallModelData[Any]:
    agent = SimpleNamespace(
        tools=[SimpleNamespace(name="t", description="d", params_json_schema={})]
    )
    return CallModelData(
        model_data=ModelInputData(input=items, instructions=instructions),
        agent=agent,  # type: ignore[arg-type]
        context=None,
    )


def test_filter_is_off_without_a_declared_window(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_context(monkeypatch, ContextSettings())
    run_config = RunConfig(model="ollama/tiny")
    assert input_budget.with_context_budget(run_config) is run_config


async def test_filter_passes_a_request_that_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    call_filter = _filter(monkeypatch, ContextSettings(window_tokens=32_768))
    items = _tool_turns(2)
    result = await call_filter(_data(items))
    assert result.input == items


async def test_filter_stops_a_request_that_does_not_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    call_filter = _filter(
        monkeypatch, ContextSettings(window_tokens=32_768, stale_tool_results_after=0)
    )
    with pytest.raises(input_budget.ContextBudgetExceededError):
        await call_filter(_data(_tool_turns(40)))


async def test_filter_measures_after_stubbing_stale_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 40 KB of results, but all except the newest few are stubbed before the
    # request is sized, so nothing needs compacting.
    call_filter = _filter(monkeypatch, ContextSettings(window_tokens=32_768))
    result = await call_filter(_data(_tool_turns(40)))
    assert sum(1 for i in result.input if str(i.get("output", "")).startswith("[older")) == 30


async def test_filter_does_not_loop_when_only_the_prompt_is_too_big(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # History is already at the post-compaction size; stopping again cannot help.
    call_filter = _filter(monkeypatch, ContextSettings(window_tokens=32_768))
    result = await call_filter(_data(_tool_turns(2), instructions="s" * 100_000))
    assert len(result.input) == 5


def _sent_size(result: ModelInputData, instructions: str) -> int:
    fixed = len(f"{instructions}\n{input_budget._tools_text(_data([]).agent)}")
    return fixed + len(compaction._serialize_items(list(result.input)))


async def test_filter_cuts_results_when_compaction_cannot_help(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Too few turns to summarise, yet the prompt leaves no room for them whole.
    context = ContextSettings(window_tokens=6_000, compact_buffer_tokens=1_000, keep_tokens=1_500,
                              summary_max_tokens=500, stale_tool_results_after=0)  # fmt: skip
    call_filter = _filter(monkeypatch, context)
    instructions = "s" * 3_600
    items = _tool_turns(2)
    result = await call_filter(_data(items, instructions=instructions))
    assert _sent_size(result, instructions) <= 5_000
    # Nothing is dropped: every call still has its result.
    assert [i.get("call_id") for i in result.input] == [i.get("call_id") for i in items]
    assert items[2]["output"] == "x" * 1000


async def test_filter_waits_for_growth_before_asking_for_another_compaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = ContextSettings(window_tokens=6_000, compact_buffer_tokens=1_000, keep_tokens=1_500,
                              summary_max_tokens=500, stale_tool_results_after=0)  # fmt: skip
    _use_context(monkeypatch, context)
    monkeypatch.setattr(input_budget, "count_tokens", lambda _m, t: len(t))
    monkeypatch.setattr(input_budget, "output_limit", lambda _m: 0)
    state = input_budget.BudgetState()
    call_filter = input_budget.with_context_budget(RunConfig(model="ollama/tiny"), state)
    call_filter = call_filter.call_model_input_filter
    assert call_filter is not None
    items = _tool_turns(8)
    with pytest.raises(input_budget.ContextBudgetExceededError):
        await call_filter(_data(items))

    state.defer_compaction(len(items))
    result = await call_filter(_data(items))
    assert _sent_size(result, "sys") <= 5_000

    grown = _tool_turns(8 + input_budget.COMPACT_RETRY_ITEMS)
    with pytest.raises(input_budget.ContextBudgetExceededError):
        await call_filter(_data(grown))


def test_stub_keeps_the_path_of_a_saved_result() -> None:
    saved = "head\n[... 9 lines (900 bytes) truncated — full output saved to /workspace/.tool-output/ab.txt in the sandbox ...]\n"  # noqa: E501
    items = _tool_turns(6, text=saved + "y" * 600)
    out = input_budget.elide_stale_tool_results(items, 3)
    assert "/workspace/.tool-output/ab.txt" in out[2]["output"]
    assert len(out[2]["output"]) < 250


def test_server_token_counts_tighten_the_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_context(monkeypatch, ContextSettings(window_tokens=32_768))
    state = input_budget.BudgetState(last_estimate=10_000)
    state.observe("ollama/tiny", 13_000)
    assert state.ratio == pytest.approx(1.3)
    # A lower count (a server reporting only uncached tokens) is not trusted at once.
    state.last_estimate = 10_000
    state.observe("ollama/tiny", 2_000)
    assert 1.0 < state.ratio < 1.3
    state.last_estimate = 10_000
    state.observe("ollama/tiny", 90_000)
    assert state.ratio == 2.0


def test_budget_state_lives_in_the_run_context() -> None:
    context: dict[str, Any] = {}
    assert input_budget.budget_state(context) is input_budget.budget_state(context)
    assert input_budget.budget_state(None) is not input_budget.budget_state(None)


def test_forced_small_profile_assumes_a_window() -> None:
    context = ContextSettings(profile="small")
    assert context.window_tokens == 32_768
    assert not context.window_declared
    assert ContextSettings(window_tokens=16_384).window_declared


async def test_filter_elides_and_chains_inner_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_context(monkeypatch, ContextSettings(window_tokens=32_768, stale_tool_results_after=2))
    monkeypatch.setattr(input_budget, "count_tokens", lambda _m, _t: 1)
    seen: list[Any] = []

    def inner(data: CallModelData[Any]) -> ModelInputData:
        seen.append(data.model_data.input)
        return data.model_data

    run_config = input_budget.with_context_budget(
        RunConfig(model="ollama/tiny", call_model_input_filter=inner)
    )
    assert run_config.call_model_input_filter is not None
    result = await run_config.call_model_input_filter(_data(_tool_turns(4)))
    assert result.input is seen[0]
    assert result.input[2]["output"].startswith("[older tool result removed")
    assert result.input[-1]["output"] == "x" * 1000
