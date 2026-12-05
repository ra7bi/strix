"""Strix application settings — pydantic-settings powered."""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
ApiType = Literal["responses", "chat_completions"]

DEFAULT_MAX_TURNS = 500

# At or below this declared window ``STRIX_CONTEXT_PROFILE=auto`` picks the small
# profile. Stock Strix spends ~50k tokens on the prompt and tool schemas alone.
SMALL_CONTEXT_MAX_TOKENS = 100_000

ContextProfile = Literal["auto", "small", "full"]


def _lowercase(value: object) -> object:
    """Enum-like env values are matched case-insensitively (``None`` is ``none``)."""
    return value.strip().lower() if isinstance(value, str) else value


_BASE_CONFIG = SettingsConfigDict(
    case_sensitive=False,
    populate_by_name=True,
    extra="ignore",
)


class LlmSettings(BaseSettings):
    model_config = _BASE_CONFIG

    model: str | None = Field(default=None, alias="STRIX_LLM")
    # Sub-agent models from lowest to highest effort, on the same connection as
    # ``STRIX_LLM``. An agent picks an effort level per sub-agent, never a model.
    effort_models: Annotated[list[str], NoDecode] = Field(
        default_factory=list, alias="STRIX_EFFORT_LLMS"
    )
    api_type: ApiType | None = Field(
        default=None,
        validation_alias=AliasChoices("STRIX_API_TYPE", "STRIX_FORCE_API"),
        description="Force 'responses' or 'chat_completions' API path",
    )
    api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("LLM_API_KEY", "OPENAI_API_KEY"),
        repr=False,
    )
    api_base: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "LLM_API_BASE",
            "OPENAI_API_BASE",
            "OPENAI_BASE_URL",
            "LITELLM_BASE_URL",
            "OLLAMA_API_BASE",
        ),
    )
    extra_headers: dict[str, str] | None = Field(
        default=None,
        alias="LLM_EXTRA_HEADERS",
        repr=False,
    )
    extra_body: dict[str, Any] | None = Field(
        default=None,
        alias="LLM_EXTRA_BODY",
        repr=False,
    )
    reasoning_effort: ReasoningEffort = Field(default="high", alias="STRIX_REASONING_EFFORT")
    input_cost_per_mtok: float | None = Field(
        default=None, ge=0, allow_inf_nan=False, alias="STRIX_LLM_INPUT_COST_PER_MTOK"
    )
    output_cost_per_mtok: float | None = Field(
        default=None, ge=0, allow_inf_nan=False, alias="STRIX_LLM_OUTPUT_COST_PER_MTOK"
    )
    cached_input_cost_per_mtok: float | None = Field(
        default=None, ge=0, allow_inf_nan=False, alias="STRIX_LLM_CACHED_INPUT_COST_PER_MTOK"
    )
    force_required_tool_choice: bool = Field(
        default=False,
        alias="STRIX_FORCE_REQUIRED_TOOL_CHOICE",
    )
    parallel_tool_calls: bool = Field(
        default=False,
        alias="STRIX_PARALLEL_TOOL_CALLS",
    )
    prompt_cache: bool = Field(
        default=True,
        alias="STRIX_PROMPT_CACHE",
    )
    # Providers cache prompts in fixed-size token blocks, so a fully cached prompt
    # can read back up to a block short. 128 covers the largest common size
    # (OpenAI; DeepSeek and GLM use 64, vLLM defaults to 16).
    cache_block_tokens: int = Field(default=128, ge=1, alias="STRIX_CACHE_BLOCK_TOKENS")
    openrouter_sticky_sessions: bool = Field(
        default=False,
        alias="STRIX_OPENROUTER_STICKY_SESSIONS",
    )
    # Opt-in: park the scan instead of failing it when the provider account
    # runs out of quota or credits.
    pause_on_provider_quota: bool = Field(
        default=False,
        alias="STRIX_PAUSE_ON_PROVIDER_QUOTA",
    )
    disable_streaming: bool = Field(
        default=False,
        alias="LLM_DISABLE_STREAMING",
    )
    timeout: int = Field(default=300, alias="LLM_TIMEOUT")
    preflight_timeout: int = Field(default=30, ge=1, alias="LLM_PREFLIGHT_TIMEOUT")
    stream_idle_timeout: int = Field(default=300, ge=0, alias="LLM_STREAM_IDLE_TIMEOUT")
    stream_first_event_timeout: int = Field(
        default=120, ge=0, alias="LLM_STREAM_FIRST_EVENT_TIMEOUT"
    )
    stream_total_timeout: int = Field(default=600, ge=0, alias="LLM_STREAM_TOTAL_TIMEOUT")
    max_tool_calls_per_turn: int = Field(
        default=32,
        ge=0,
        alias="LLM_MAX_TOOL_CALLS_PER_TURN",
    )

    @field_validator("api_type", "reasoning_effort", mode="before")
    @classmethod
    def _normalize_case(cls, value: object) -> object:
        return _lowercase(value)

    @field_validator("effort_models", mode="before")
    @classmethod
    def _split_effort_models(cls, value: object) -> object:
        """Accept a comma-separated list or a JSON array of model names."""
        if value is None:
            return []
        if isinstance(value, str):
            text = value.strip()
            value = json.loads(text) if text.startswith("[") else text.split(",")
        if isinstance(value, list):
            return [name.strip() for name in value if isinstance(name, str) and name.strip()]
        return value


class DedupeSettings(BaseSettings):
    model_config = _BASE_CONFIG

    model: str | None = Field(default=None, alias="STRIX_DEDUPE_MODEL")
    reasoning_effort: ReasoningEffort | None = Field(
        default=None,
        alias="STRIX_DEDUPE_REASONING_EFFORT",
    )
    api_key: str | None = Field(default=None, alias="DEDUPE_LLM_API_KEY", repr=False)
    api_base: str | None = Field(default=None, alias="DEDUPE_LLM_API_BASE")
    extra_headers: dict[str, str] | None = Field(
        default=None,
        alias="DEDUPE_LLM_EXTRA_HEADERS",
        repr=False,
    )
    extra_body: dict[str, Any] | None = Field(
        default=None,
        alias="DEDUPE_LLM_EXTRA_BODY",
        repr=False,
    )

    @field_validator("reasoning_effort", mode="before")
    @classmethod
    def _normalize_case(cls, value: object) -> object:
        return _lowercase(value)


class ActionApprovalSettings(BaseSettings):
    model_config = _BASE_CONFIG

    enabled: bool = Field(default=False, alias="STRIX_ACTION_APPROVALS")
    mode: Literal["auto", "ask"] = Field(default="ask", alias="STRIX_ACTION_APPROVAL_MODE")
    model: str | None = Field(default=None, alias="STRIX_ACTION_APPROVAL_MODEL")
    timeout_seconds: float = Field(
        default=300, gt=0, allow_inf_nan=False, alias="STRIX_ACTION_APPROVAL_TIMEOUT_SECONDS"
    )
    on_timeout: Literal["block", "allow"] = Field(
        default="block", alias="STRIX_ACTION_APPROVAL_ON_TIMEOUT"
    )
    api_key: str | None = Field(default=None, alias="ACTION_APPROVAL_API_KEY", repr=False)
    api_base: str | None = Field(default=None, alias="ACTION_APPROVAL_API_BASE")

    @field_validator("mode", "on_timeout", mode="before")
    @classmethod
    def _normalize_case(cls, value: object) -> object:
        return _lowercase(value)


class ContextSettings(BaseSettings):
    """Context-window management: per-tool-output caps and history compaction."""

    model_config = _BASE_CONFIG

    # Declared context window of the model actually being served. Set it for
    # local / small models: LiteLLM does not know how much context an Ollama or
    # llama.cpp server was started with, and such servers truncate silently
    # instead of returning an overflow error. Setting it turns on the
    # small-context profile (see ``small_profile``) and scales every other
    # budget in this class that was not set explicitly.
    window_tokens: int | None = Field(default=None, ge=2_048, alias="STRIX_CONTEXT_WINDOW")
    # ``small``: slim system prompt, role-based toolset, no inherited history,
    # tight tool-output caps. ``full``: stock behaviour. ``auto``: small when a
    # window of at most ``SMALL_CONTEXT_MAX_TOKENS`` is declared.
    profile: ContextProfile = Field(default="auto", alias="STRIX_CONTEXT_PROFILE")
    # Tool results older than this many tool calls are replaced by a one-line
    # stub in the model input (0 = keep all). Defaults on under the small profile.
    stale_tool_results_after: int = Field(default=0, ge=0, alias="STRIX_CONTEXT_STALE_TOOL_RESULTS")
    auto_compact: bool = Field(default=True, alias="STRIX_CONTEXT_AUTO_COMPACT")
    compact_buffer_tokens: int = Field(default=20_000, gt=0, alias="STRIX_CONTEXT_BUFFER_TOKENS")
    keep_tokens: int = Field(default=8_000, gt=0, alias="STRIX_CONTEXT_KEEP_TOKENS")
    fallback_context_tokens: int = Field(
        default=200_000, gt=0, alias="STRIX_CONTEXT_FALLBACK_TOKENS"
    )
    summary_max_tokens: int = Field(default=4_096, gt=0, alias="STRIX_CONTEXT_SUMMARY_TOKENS")
    tool_output_max_tokens: int = Field(default=8_000, gt=0, alias="STRIX_TOOL_OUTPUT_MAX_TOKENS")
    tool_output_max_lines: int = Field(default=2_000, gt=0, alias="STRIX_TOOL_OUTPUT_MAX_LINES")
    # Floor above the truncation-notice size so a preview always fits.
    tool_output_max_bytes: int = Field(
        default=50 * 1024, ge=1024, alias="STRIX_TOOL_OUTPUT_MAX_BYTES"
    )

    @property
    def small_profile(self) -> bool:
        """Whether the declared window is small enough to need the slim prompt,
        slim toolset and per-turn compaction."""
        if self.profile != "auto":
            return self.profile == "small"
        return self.window_tokens is not None and self.window_tokens <= SMALL_CONTEXT_MAX_TOKENS

    @field_validator("profile", mode="before")
    @classmethod
    def _normalize_case(cls, value: object) -> object:
        return _lowercase(value)

    @model_validator(mode="after")
    def _scale_to_window(self) -> ContextSettings:
        """Derive the budgets from ``window_tokens`` unless set explicitly.

        The stock defaults assume a 200k window; on a 16k model the 20k output
        reserve alone is larger than the whole context.
        """
        explicit = self.model_fields_set
        derived: dict[str, int] = {}
        if self.window_tokens is not None:
            derived["fallback_context_tokens"] = self.window_tokens
        if self.small_profile:
            # A small model also reasons worse over a long context, so the caps
            # stop growing once the window is comfortable.
            window = self.window_tokens or 32_768
            tool_tokens = min(3_000, max(512, window // 12))
            derived |= {
                "compact_buffer_tokens": min(8_192, max(1_024, window // 8)),
                "keep_tokens": min(8_000, max(1_024, window // 6)),
                "summary_max_tokens": max(512, min(4_096, window // 10)),
                "tool_output_max_tokens": tool_tokens,
                "tool_output_max_lines": 300,
                "tool_output_max_bytes": max(1_024, tool_tokens * 4),
                "stale_tool_results_after": 6,
            }
        for name, value in derived.items():
            if name not in explicit:
                object.__setattr__(self, name, value)
        return self


class RuntimeSettings(BaseSettings):
    model_config = _BASE_CONFIG

    image: str = Field(
        default="ghcr.io/usestrix/strix-sandbox:1.4.2",
        alias="STRIX_IMAGE",
    )
    backend: str = Field(default="docker", alias="STRIX_RUNTIME_BACKEND")
    # Max screenshot/image tool outputs kept live per agent context (0 = none).
    max_context_images: int = Field(default=3, ge=0, alias="STRIX_MAX_CONTEXT_IMAGES")
    # Run ``exec_command`` through the SDK's blocking one-shot exec instead of
    # the interactive PTY. Some sandbox/Docker setups (notably Docker Desktop)
    # yield a non-TTY command as "Process running …" with empty output almost
    # immediately and strand the real output in the PTY buffer, where a non-TTY
    # process can never read it back — so the agent sees no output at all and a
    # small model loops hunting for it. The one-shot path blocks to completion
    # and captures stdout/stderr reliably, at the cost of interactive
    # ``write_stdin`` sessions. ``None`` turns it on under the small-context
    # profile (set ``STRIX_DISABLE_PTY=false`` to keep the PTY there).
    disable_pty: bool | None = Field(default=None, alias="STRIX_DISABLE_PTY")


class TelemetrySettings(BaseSettings):
    model_config = _BASE_CONFIG

    enabled: bool = Field(default=True, alias="STRIX_TELEMETRY")
    run_record_timings: bool = Field(default=False, alias="STRIX_RUN_RECORD_TIMINGS")


WebSearchProvider = Literal["auto", "perplexity", "exa"]
ExaSearchType = Literal["auto", "fast", "instant", "deep-lite", "deep", "deep-reasoning"]


class IntegrationSettings(BaseSettings):
    model_config = _BASE_CONFIG

    perplexity_api_key: str | None = Field(
        default=None,
        alias="PERPLEXITY_API_KEY",
        repr=False,
    )
    exa_api_key: str | None = Field(
        default=None,
        alias="EXA_API_KEY",
        repr=False,
    )
    web_search_provider: WebSearchProvider = Field(
        default="auto",
        alias="STRIX_WEB_SEARCH_PROVIDER",
    )
    exa_search_type: ExaSearchType = Field(
        default="auto",
        alias="STRIX_EXA_SEARCH_TYPE",
    )
    exa_num_results: int = Field(
        default=5,
        ge=1,
        le=100,
        alias="STRIX_EXA_NUM_RESULTS",
    )
    postman_api_key: str | None = Field(
        default=None,
        alias="POSTMAN_API_KEY",
        repr=False,
    )


class ViewerSettings(BaseSettings):
    model_config = _BASE_CONFIG

    # Base URL of the Strix relay the local viewer proxies to for email
    # verification and encrypted report delivery. The browser never talks to
    # the relay directly; the local server is the only caller.
    app_url: str = Field(default="https://app.strix.ai", alias="STRIX_APP_URL")


class Settings(BaseSettings):
    model_config = _BASE_CONFIG

    llm: LlmSettings = Field(default_factory=LlmSettings)
    dedupe: DedupeSettings = Field(default_factory=DedupeSettings)
    action_approvals: ActionApprovalSettings = Field(default_factory=ActionApprovalSettings)
    runtime: RuntimeSettings = Field(default_factory=RuntimeSettings)
    context: ContextSettings = Field(default_factory=ContextSettings)
    telemetry: TelemetrySettings = Field(default_factory=TelemetrySettings)
    integrations: IntegrationSettings = Field(default_factory=IntegrationSettings)
    viewer: ViewerSettings = Field(default_factory=ViewerSettings)

    @property
    def pty_disabled(self) -> bool:
        """Whether ``exec_command`` should bypass the PTY for a blocking one-shot
        exec. Explicit ``STRIX_DISABLE_PTY`` wins; otherwise on under the small
        profile, where PTY output-capture races are fatal to a small model."""
        if self.runtime.disable_pty is not None:
            return self.runtime.disable_pty
        return self.context.small_profile
