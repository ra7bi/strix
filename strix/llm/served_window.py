"""Ask a local model server how much context it is actually serving.

``STRIX_CONTEXT_WINDOW`` is what the operator believes the server was started
with. Ollama and llama.cpp accept a larger request without an error and drop
the part that does not fit, so a wrong value fails silently. Both servers
report the real size: Ollama per loaded model on ``/api/ps`` (``/api/show``
gives the model's maximum, not what is loaded), llama.cpp on ``/props``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, cast

import requests


if TYPE_CHECKING:
    from collections.abc import Callable


logger = logging.getLogger(__name__)

_OLLAMA_PREFIXES = ("ollama_chat/", "ollama/")
_OLLAMA_DEFAULT_BASE = "http://localhost:11434"
_TIMEOUT_SECONDS = 3.0


def _get_json(url: str) -> dict[str, Any]:
    response = requests.get(url, timeout=_TIMEOUT_SECONDS)
    response.raise_for_status()
    payload: Any = response.json()
    return cast("dict[str, Any]", payload) if isinstance(payload, dict) else {}


def _server_root(api_base: str) -> str:
    root = api_base.rstrip("/")
    return root.removesuffix("/v1").rstrip("/")


def _positive_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _ollama_window(root: str, model_name: str) -> int | None:
    loaded: Any = _get_json(f"{root}/api/ps").get("models")
    if not isinstance(loaded, list):
        return None
    wanted = {model_name, f"{model_name}:latest"}
    for entry in loaded:
        if not isinstance(entry, dict):
            continue
        row = cast("dict[str, Any]", entry)
        if {row.get("name"), row.get("model")} & wanted:
            return _positive_int(row.get("context_length"))
    return None


def _llama_cpp_window(root: str) -> int | None:
    settings: Any = _get_json(f"{root}/props").get("default_generation_settings")
    if not isinstance(settings, dict):
        return None
    return _positive_int(cast("dict[str, Any]", settings).get("n_ctx"))


def served_window(model: str, api_base: str | None) -> int | None:
    """Context tokens the server has loaded ``model`` with, or ``None`` when it
    cannot be told (not a local server, model not loaded, endpoint missing).

    Call it after a request has gone to the model, so Ollama has it loaded.
    """
    ollama = model.startswith(_OLLAMA_PREFIXES)
    if not api_base and not ollama:
        return None
    root = _server_root(api_base or _OLLAMA_DEFAULT_BASE)
    model_name = model.split("/", 1)[1] if "/" in model else model
    probes: list[Callable[[], int | None]] = [lambda: _ollama_window(root, model_name)]
    if not ollama:
        probes.append(lambda: _llama_cpp_window(root))
    for probe in probes:
        try:
            window = probe()
        except Exception:  # noqa: BLE001 - any server may lack either endpoint.
            logger.debug("context window probe failed for %s", root, exc_info=True)
            continue
        if window:
            return window
    return None
