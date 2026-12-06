"""Startup check of the declared context window against the model server."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from strix.config.settings import RECOMMENDED_MIN_CONTEXT_TOKENS, ContextSettings
from strix.llm.served_window import served_window


if TYPE_CHECKING:
    from strix.config.settings import Settings


logger = logging.getLogger(__name__)


def _with_window(context: ContextSettings, window: int) -> ContextSettings:
    """``context`` re-derived for ``window``, keeping what the operator set."""
    explicit = {name: getattr(context, name) for name in context.model_fields_set}
    explicit["window_tokens"] = window
    return ContextSettings(**explicit)


def check_context_window(settings: Settings) -> list[str]:
    """Reconcile the context window with what the server reports.

    Returns the warnings to show the operator. When the server has the model
    loaded with less context than declared, the settings are lowered to the
    served size: the server would otherwise drop what does not fit without an
    error. Does nothing when no window is in force.
    """
    context = settings.context
    declared = context.window_tokens
    if declared is None:
        return []
    warnings: list[str] = []
    if not context.window_declared:
        warnings.append(
            f"STRIX_CONTEXT_PROFILE=small is set without STRIX_CONTEXT_WINDOW; assuming a "
            f"{declared}-token window. Set STRIX_CONTEXT_WINDOW to the size the model is "
            "served with."
        )
    model = (settings.llm.model or "").strip()
    served = served_window(model, settings.llm.api_base) if model else None
    if served is None:
        logger.info("could not read the served context window; trusting %d", declared)
    elif served < declared:
        warnings.append(
            f"The server has {model} loaded with a {served}-token context, not the "
            f"{declared} that Strix was told. Using {served}; anything larger would be "
            "truncated without an error. Raise the server's context size (Ollama: "
            "OLLAMA_CONTEXT_LENGTH or num_ctx; llama.cpp: --ctx-size) to use more."
        )
        settings.context = _with_window(context, served)
        declared = served
    else:
        logger.info("served context window %d covers the declared %d", served, declared)
    if settings.context.small_profile and declared < RECOMMENDED_MIN_CONTEXT_TOKENS:
        warnings.append(
            f"A {declared}-token window leaves worker agents very little room after the "
            f"system prompt and tool schemas. {RECOMMENDED_MIN_CONTEXT_TOKENS} tokens or "
            "more is recommended; 32k works well."
        )
    return warnings
