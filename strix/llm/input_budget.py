"""Per-turn context budget for the model input.

Session compaction (:mod:`strix.llm.compaction`) runs between run cycles, but
one cycle is up to ``max_turns`` model calls and the history grows on every one
of them. Servers that truncate silently instead of returning an overflow error
(Ollama, llama.cpp) then drop the system prompt or the tool schemas without
Strix ever hearing about it. This filter runs before every model call: it stubs
out stale tool results and, when the request no longer fits the declared
window, stops the cycle so the session is compacted and the turn replayed.
"""

from __future__ import annotations

import inspect
import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from agents.exceptions import AgentsException

from strix.config import load_settings
from strix.llm.compaction import _serialize_items
from strix.llm.context_budget import context_window, count_tokens, output_limit


if TYPE_CHECKING:
    from agents.run_config import CallModelData, ModelInputData, RunConfig


logger = logging.getLogger(__name__)

_STALE_RESULT_STUB = (
    "[older tool result removed to save context ({chars} chars). "
    "Re-run the tool if you need it again.]"
)
# Results this short cost less than the stub is worth.
_STALE_MIN_CHARS = 400


class ContextBudgetExceededError(AgentsException):
    """The next request would not fit the declared context window."""


def _output_text(item: dict[str, Any]) -> str | None:
    output = item.get("output")
    return output if isinstance(output, str) else None


def elide_stale_tool_results(items: list[Any], keep_last: int) -> list[Any]:
    """Replace all but the newest tool results with a one-line stub.

    The cut-off moves in steps of ``keep_last`` rather than on every call, so
    the request prefix stays byte-identical between steps and a local server's
    prompt cache keeps hitting.
    """
    if keep_last <= 0:
        return items
    positions = [
        i
        for i, item in enumerate(items)
        if isinstance(item, dict) and item.get("type") == "function_call_output"
    ]
    stale_count = ((len(positions) - keep_last) // keep_last) * keep_last
    if stale_count <= 0:
        return items
    out = list(items)
    for i in positions[:stale_count]:
        text = _output_text(out[i])
        if text is None or len(text) < _STALE_MIN_CHARS:
            continue
        out[i] = {**out[i], "output": _STALE_RESULT_STUB.format(chars=len(text))}
    return out


def _tools_text(agent: Any) -> str:
    parts: list[str] = []
    for tool in getattr(agent, "tools", []) or []:
        name = getattr(tool, "name", "")
        description = getattr(tool, "description", "") or ""
        schema = getattr(tool, "params_json_schema", "") or ""
        parts.append(f"{name} {description} {schema}")
    return "\n".join(parts)


def request_budget(model: str) -> int:
    """Input tokens a request may use: the window less the output reserve."""
    context = load_settings().context
    reserve = max(context.compact_buffer_tokens, output_limit(model))
    return max(context.keep_tokens, context_window(model) - reserve)


def _over_budget(model: str, instructions: str, agent: Any, items: list[Any]) -> bool:
    context = load_settings().context
    history = count_tokens(model, _serialize_items(items))
    # Compaction leaves a summary plus ``keep_tokens`` of recent turns; below
    # that there is nothing left for it to remove, so stopping would only loop.
    if history <= context.keep_tokens + context.summary_max_tokens:
        return False
    fixed = count_tokens(model, f"{instructions}\n{_tools_text(agent)}")
    return fixed + history > request_budget(model)


def with_context_budget(run_config: RunConfig) -> RunConfig:
    """Chain the per-turn budget filter in front of any filter already set.

    A no-op unless ``STRIX_CONTEXT_WINDOW`` declares the window.
    """
    if load_settings().context.window_tokens is None:
        return run_config
    model = run_config.model if isinstance(run_config.model, str) else None
    if model is None:
        return run_config
    inner = run_config.call_model_input_filter

    async def _budget(data: CallModelData[Any]) -> ModelInputData:
        settings = load_settings().context
        model_data = data.model_data
        items = model_data.input
        if isinstance(items, list):
            if settings.auto_compact and _over_budget(
                model, model_data.instructions or "", data.agent, items
            ):
                raise ContextBudgetExceededError(
                    f"request would exceed the {context_window(model)}-token context window"
                )
            model_data = replace(
                model_data,
                input=elide_stale_tool_results(items, settings.stale_tool_results_after),
            )
        if inner is None:
            return model_data
        result = inner(replace(data, model_data=model_data))
        return await result if inspect.isawaitable(result) else result

    return replace(run_config, call_model_input_filter=_budget)
