"""Toolset for the small-context profile (``ContextSettings.small_profile``).

Stock Strix hands every agent ~50 tools whose schemas cost ~24k tokens on every
request. A small model both cannot afford that and picks worse from a long
list, so each role keeps only the tools its job needs and every description is
cut to what is required to call the tool correctly.
"""

from __future__ import annotations

import copy
import dataclasses
import re
from typing import TYPE_CHECKING, Any

from agents.tool import FunctionTool


if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from agents.tool import Tool


# Base tools both roles keep.
_SHARED = frozenset(
    {
        "think",
        "load_skill",
        "create_note",
        "list_notes",
        "get_note",
        "get_threat_model",
        "list_reports",
    }
)
# The root organises: it spawns and tracks workers and closes the scan.
_ROOT_ONLY = frozenset(
    {
        # The plan is the root's; a worker has one task and no list to keep.
        "create_todo",
        "list_todos",
        "mark_todo_done",
        "create_agent",
        "wait_for_agents",
        "view_agent_graph",
        "send_message_to_agent",
        "stop_agent",
        "save_threat_model",
        "get_report",
        "list_coverage",
    }
)
# Workers test and report. They do not spawn further agents: a flat tree is
# all a small model can keep track of.
_WORKER_ONLY = frozenset(
    {
        "register_test_object",
        "record_coverage",
        "web_search",
        "list_requests",
        "view_request",
        "repeat_request",
        "update_vulnerability_report",
    }
)
_MCP = frozenset({"list_mcps", "search_mcp_tools", "get_mcp_tool_schema", "call_mcp"})

# Replacements for the descriptions that are long because they carry policy the
# full prompt repeats anyway. The parameter schema still documents each field.
_DESCRIPTIONS: dict[str, str] = {
    "create_vulnerability_report": (
        "File ONE proven vulnerability. Call it only with a working proof of concept. "
        "Fill every required field with concrete values copied from your evidence: exact "
        "URL/endpoint/parameter or file and line, the request or payload used, and what "
        "the response proved. Rate severity from the demonstrated impact only. A duplicate "
        "is rejected; do not resubmit it."
    ),
    "update_vulnerability_report": (
        "Replace fields of a report already on file (give its id, the changed fields and "
        "update_reason). Use it when new evidence changes a finding you filed."
    ),
    "finish_scan": (
        "End the whole scan. Root agent only, called exactly once, after every worker has "
        "finished and you have reviewed list_reports. Summarise what was tested, what was "
        "found and what was left open. Findings must already be filed as reports; "
        "mentioning them here does not report them."
    ),
    "agent_finish": (
        "End your task and send the result to your parent. Give a short factual summary: "
        "what you tested, what you found (with report ids), and open_items for anything "
        "unresolved. Findings must already be filed as reports."
    ),
    "save_threat_model": (
        "Save the scan's shared threat model for a target (replaces any earlier one). "
        "Keep it short: who the attacker is, what assets matter, the trust boundaries and "
        "the main entry points."
    ),
    "create_agent": (
        "Start a worker agent on ONE narrow task. The worker sees only `task`, not your "
        "history, so write the target URL or path, what is already known and what counts "
        "as success. Give 1-2 skills. It runs in the background; call wait_for_agents "
        "for its result."
    ),
    "wait_for_agents": (
        "Block until workers finish or message you, then return their reports. Call it "
        "once and react to the result; never repeat it in a loop."
    ),
    "record_coverage": (
        "Record one surface you tested and the outcome, including clean results, so the "
        "final report can say what was reviewed."
    ),
    "list_requests": (
        "List HTTP requests captured by the proxy, newest first. Filter to keep the "
        "result small, then read one with view_request."
    ),
    "web_search": "Search the web for current payloads, bypasses, CVE or product details.",
}

# Parameter docs where the first sentence alone drops what the model needs to
# produce a valid value. Applied to any tool that has a parameter of that name.
_PARAM_DESCRIPTIONS: dict[str, str] = {
    "cvss_breakdown": (
        "Object with exactly these 8 keys, each one uppercase letter: attack_vector "
        "(N/A/L/P), attack_complexity (L/H), privileges_required (N/L/H), "
        "user_interaction (N/R), scope (U/C), confidentiality (N/L/H), integrity "
        "(N/L/H), availability (N/L/H). Rate only what the proof demonstrated; use N "
        "for an impact you did not show."
    ),
    "confidence": (
        "One of: high (working PoC against the live target), medium (strong evidence "
        "you could not fully execute), low (plausible, with an unresolved gap)."
    ),
    "counterevidence": (
        "The strongest case AGAINST this finding and what you checked to rule it out "
        "(for example which validation, WAF or authorization check you looked for)."
    ),
    "severity_change_conditions": (
        "One sentence: what single piece of extra evidence would raise or lower the severity."
    ),
    # The stock text also carries the whole ``code_locations`` contract (~900 tokens).
    "http_exchange_ids": (
        "Ids of the captured proxy requests that prove the finding, exploit and baseline, "
        "copied from list_requests or view_request. Omit only when there is no captured "
        "HTTP evidence. Never invent ids."
    ),
    "code_locations": (
        "White-box findings only: list of objects with file, start_line, end_line and "
        "an optional snippet. Omit for black-box findings."
    ),
    "fix_verification": "Only when a code_locations entry carries fix_after; otherwise omit.",
    "confidence_rationale": "Required when confidence is not high: name the specific gap.",
}

_FIRST_PARAGRAPH = re.compile(r"\n\s*\n")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s")
_DESCRIPTION_MAX_CHARS = 320
_PARAM_MAX_CHARS = 160

# A parameter whose description carries a literal format the model must follow —
# a JSON-encoded string argument, a field list, an example, or an enum — must
# keep that description whole. Clipping it to the first sentence drops the
# contract (e.g. the required ``title`` key of each ``create_todo`` entry) and
# the model then emits calls that fail validation.
_STRUCTURAL_MARKERS = (
    "```",
    "json array",
    "json object",
    "fields:",
    "example:",
    "example:`",
    "example::",
    "e.g. ``[",
    "e.g. ``{",
    '[{"',
    '{"',
    "\n-",
    "\n*",
    "\n1.",
    "one of ",
    "required",
)


def _is_structural(description: str) -> bool:
    low = description.lower()
    return any(marker in low for marker in _STRUCTURAL_MARKERS)


def _clip(text: str, limit: int) -> str:
    """First paragraph, then whole sentences that fit ``limit``."""
    text = " ".join(_FIRST_PARAGRAPH.split(text.strip(), maxsplit=1)[0].split())
    if len(text) <= limit:
        return text
    kept = ""
    for sentence in _SENTENCE_END.split(text):
        if len(kept) + len(sentence) + 1 > limit:
            break
        kept = f"{kept} {sentence}".strip()
    return kept or text[:limit].rsplit(" ", 1)[0]


def _clip_schema(node: Any) -> Any:
    if isinstance(node, list):
        return [_clip_schema(child) for child in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key == "title":
            # Pydantic's auto-titles repeat the property name.
            continue
        if key == "description" and isinstance(value, str):
            out[key] = value if _is_structural(value) else _clip(value, _PARAM_MAX_CHARS)
        elif key == "properties" and isinstance(value, dict):
            # Property names are data, not schema keywords: keep them all.
            out[key] = {name: _clip_property(name, spec) for name, spec in value.items()}
        else:
            out[key] = _clip_schema(value)
    return out


def _clip_property(name: str, spec: Any) -> Any:
    clipped = _clip_schema(spec)
    override = _PARAM_DESCRIPTIONS.get(name)
    if override and isinstance(clipped, dict) and "description" in clipped:
        clipped["description"] = override
    return clipped


def compact_tool(tool: Tool) -> Tool:
    """A copy of ``tool`` with a short description and trimmed parameter docs.

    Names, types, enums and required lists are untouched, so the same calls
    validate.
    """
    if not isinstance(tool, FunctionTool):
        return tool
    description = _DESCRIPTIONS.get(tool.name) or _clip(
        tool.description or "", _DESCRIPTION_MAX_CHARS
    )
    schema = _clip_schema(copy.deepcopy(tool.params_json_schema))
    return dataclasses.replace(tool, description=description, params_json_schema=schema)


def select_small_tools(
    tools: Sequence[Tool],
    *,
    is_root: bool,
    base_names: Collection[str],
    keep: Collection[str] = (),
    mcp_available: bool = False,
) -> list[Tool]:
    """Drop the base tools this role does not need.

    Only tools named in ``base_names`` are filtered; registered extras and the
    lifecycle tool are kept as they are. ``keep`` names base tools to retain
    regardless (the configured report tool).
    """
    allowed = set(_SHARED) | set(keep) | (_ROOT_ONLY if is_root else _WORKER_ONLY)
    if not is_root:
        allowed.add("create_vulnerability_report")
    if mcp_available:
        allowed |= _MCP
    return [tool for tool in tools if tool.name not in base_names or tool.name in allowed]
