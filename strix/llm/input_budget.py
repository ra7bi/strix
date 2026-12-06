"""Per-turn context budget for the model input.

Session compaction (:mod:`strix.llm.compaction`) runs between run cycles, but
one cycle is up to ``max_turns`` model calls and the history grows on every one
of them. Servers that truncate silently instead of returning an overflow error
(Ollama, llama.cpp) then drop the system prompt or the tool schemas without
Strix ever hearing about it. This filter runs before every model call: it stubs
out stale tool results and, when the request still does not fit the declared
window, either stops the cycle so the session is compacted and the turn
replayed, or — when compaction cannot help — shrinks the tool results in the
request itself. A request never leaves larger than the budget because a
compaction failed.
"""

from __future__ import annotations

import inspect
import logging
import re
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from agents.exceptions import AgentsException

from strix.config import load_settings
from strix.llm.compaction import (
    _MIN_ITEMS_TO_COMPACT,
    _fit_to_tokens,
    _serialize_item,
    _serialize_items,
)
from strix.llm.context_budget import context_window, count_tokens, output_limit


if TYPE_CHECKING:
    from agents.run_config import CallModelData, ModelInputData, RunConfig


logger = logging.getLogger(__name__)

BUDGET_STATE_KEY = "context_budget_state"

_STALE_RESULT_STUB = (
    "[older tool result removed to save context ({chars} chars). "
    "Re-run the tool if you need it again.]"
)
# A result that was spilled to the sandbox stays readable after it is removed.
_STALE_RESULT_STUB_SAVED = (
    "[older tool result removed to save context ({chars} chars). "
    "Full output is still at {path}; read the part you need with grep or sed -n.]"
)
_SAVED_PATH = re.compile(r"full output saved to (\S+)")
# Results this short cost less than the stub is worth.
_STALE_MIN_CHARS = 400
# Under pressure even short results go.
_PRESSURE_MIN_CHARS = 160
# What a result is cut down to, at most, when stubbing the older ones was not enough.
_MIN_RESULT_TOKENS = 128

# The local token count is an estimate of what the server's tokenizer and chat
# template produce, so the budget keeps a margin on top of the measured ratio.
_SAFETY = 0.9
_MAX_RATIO = 2.0
# After a budget compaction (done or impossible) the next one waits until the
# history has grown by this many items; the request is shrunk in between. This
# is what keeps a window that is too small from compacting on every turn.
COMPACT_RETRY_ITEMS = 4
# Above this share of the budget the prompt and tool schemas leave too little
# room to work in.
_FIXED_SHARE_WARN = 0.6


class ContextBudgetExceededError(AgentsException):
    """The next request would not fit the declared context window."""


@dataclass
class BudgetState:
    """Per-agent memory of the budget filter, kept in the run context."""

    # Server-reported prompt tokens over the local estimate, never below 1.
    ratio: float = 1.0
    last_estimate: int = 0
    # Item count from which a compaction may be requested again.
    compact_retry_at: int = 0
    warned: set[str] = field(default_factory=set)

    def defer_compaction(self, item_count: int) -> None:
        self.compact_retry_at = item_count + COMPACT_RETRY_ITEMS

    def observe(self, model: str, prompt_tokens: int) -> None:
        """Learn from the prompt size the server reported for the last request."""
        if prompt_tokens <= 0 or self.last_estimate <= 0:
            return
        seen = prompt_tokens / self.last_estimate
        # Rise at once, fall slowly: a server that reports only the uncached
        # part of a prompt must not talk the budget up.
        blended = seen if seen > self.ratio else 0.8 * self.ratio + 0.2 * seen
        self.ratio = min(_MAX_RATIO, max(1.0, blended))
        window = context_window(model)
        if prompt_tokens >= window * 0.98:
            self.warn_once(
                "window-edge",
                "the server counted %d prompt tokens against a %d-token window; it is "
                "probably dropping the start of the request. Lower STRIX_CONTEXT_WINDOW "
                "or raise the server's context size.",
                prompt_tokens,
                window,
            )

    def warn_once(self, key: str, message: str, *args: Any) -> None:
        if key not in self.warned:
            self.warned.add(key)
            logger.warning(message, *args)


def budget_state(context: Any) -> BudgetState:
    """The state stored in ``context`` (a fresh one when it cannot hold any)."""
    if not isinstance(context, dict):
        return BudgetState()
    state = context.get(BUDGET_STATE_KEY)
    if not isinstance(state, BudgetState):
        state = context[BUDGET_STATE_KEY] = BudgetState()
    return state


def _output_text(item: Any) -> str | None:
    if not isinstance(item, dict) or item.get("type") != "function_call_output":
        return None
    output = item.get("output")
    return output if isinstance(output, str) else None


def _stub(text: str) -> str:
    saved = _SAVED_PATH.search(text)
    if saved:
        return _STALE_RESULT_STUB_SAVED.format(chars=len(text), path=saved.group(1))
    return _STALE_RESULT_STUB.format(chars=len(text))


def elide_stale_tool_results(items: list[Any], keep_last: int) -> list[Any]:
    """Replace all but the newest tool results with a one-line stub.

    The cut-off moves in steps of ``keep_last`` rather than on every call, so
    the request prefix stays byte-identical between steps and a local server's
    prompt cache keeps hitting.
    """
    if keep_last <= 0:
        return items
    positions = [i for i, item in enumerate(items) if _output_text(item) is not None]
    stale_count = ((len(positions) - keep_last) // keep_last) * keep_last
    if stale_count <= 0:
        return items
    out = list(items)
    for i in positions[:stale_count]:
        text = _output_text(out[i]) or ""
        if len(text) < _STALE_MIN_CHARS:
            continue
        out[i] = {**out[i], "output": _stub(text)}
    return out


def shrink_to_fit(model: str, items: list[Any], room: int) -> list[Any]:
    """Cut tool results until the history fits ``room`` tokens.

    Used when compaction cannot bring the request under the budget. Older
    results are stubbed first, oldest first; if that is not enough the results
    that are left are cut to their head and tail. Items are never dropped, so
    every tool call keeps its result.
    """
    over = count_tokens(model, _serialize_items(items)) - room
    if over <= 0:
        return items
    out = list(items)
    positions = [i for i, item in enumerate(out) if _output_text(item) is not None]
    for i in positions[:-1]:
        if over <= 0:
            return out
        text = _output_text(out[i]) or ""
        if len(text) < _PRESSURE_MIN_CHARS or text.startswith("[older tool result removed"):
            continue
        before = count_tokens(model, _serialize_item(out[i]))
        out[i] = {**out[i], "output": _stub(text)}
        over -= before - count_tokens(model, _serialize_item(out[i]))
    for i in reversed(positions):
        if over <= 0:
            break
        text = _output_text(out[i]) or ""
        size = count_tokens(model, text)
        if size <= _MIN_RESULT_TOKENS:
            continue
        cut = _fit_to_tokens(model, text, max(_MIN_RESULT_TOKENS, size - over))
        over -= size - count_tokens(model, cut)
        out[i] = {**out[i], "output": cut}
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


def _fit(model: str, data: CallModelData[Any], items: list[Any], state: BudgetState) -> list[Any]:
    """The items to send: stale results stubbed, and the whole within budget.

    Raises :class:`ContextBudgetExceededError` when a compaction would help.
    """
    context = load_settings().context
    items = elide_stale_tool_results(items, context.stale_tool_results_after)
    instructions = data.model_data.instructions or ""
    fixed = count_tokens(model, f"{instructions}\n{_tools_text(data.agent)}")
    history = count_tokens(model, _serialize_items(items))
    # In local-estimate units, so it compares with ``fixed`` and ``history``.
    budget = int(request_budget(model) * _SAFETY / state.ratio)
    if fixed > budget * _FIXED_SHARE_WARN:
        state.warn_once(
            "fixed-share",
            "the system prompt and tool schemas take about %d of the %d tokens a request "
            "may use (window %d); little is left for the work itself. Serve the model "
            "with a larger context or give workers fewer skills.",
            fixed,
            budget,
            context_window(model),
        )
    room = budget - fixed
    if history > room:
        # Compaction leaves a summary plus ``keep_tokens`` of recent turns;
        # below that, or on a session too short to summarise, it removes nothing.
        compactable = (
            len(items) >= _MIN_ITEMS_TO_COMPACT
            and history > context.keep_tokens + context.summary_max_tokens
        )
        if context.auto_compact and compactable and len(items) >= state.compact_retry_at:
            raise ContextBudgetExceededError(
                f"request would exceed the {context_window(model)}-token context window"
            )
        items = shrink_to_fit(model, items, max(room, 0))
        history = count_tokens(model, _serialize_items(items))
        if history > room:
            state.warn_once(
                "does-not-fit",
                "a request of about %d tokens does not fit the %d-token budget even with "
                "tool results cut; the server may truncate it.",
                fixed + history,
                budget,
            )
    state.last_estimate = fixed + history
    return items


def with_context_budget(run_config: RunConfig, state: BudgetState | None = None) -> RunConfig:
    """Chain the per-turn budget filter in front of any filter already set.

    A no-op unless a context window is declared (``STRIX_CONTEXT_WINDOW``, or
    the one the forced small profile assumes).
    """
    if load_settings().context.window_tokens is None:
        return run_config
    model = run_config.model if isinstance(run_config.model, str) else None
    if model is None:
        return run_config
    inner = run_config.call_model_input_filter

    async def _budget(data: CallModelData[Any]) -> ModelInputData:
        model_data = data.model_data
        items = model_data.input
        if isinstance(items, list):
            current = state if state is not None else budget_state(data.context)
            model_data = replace(model_data, input=_fit(model, data, items, current))
        if inner is None:
            return model_data
        result = inner(replace(data, model_data=model_data))
        return await result if inspect.isawaitable(result) else result

    return replace(run_config, call_model_input_filter=_budget)
