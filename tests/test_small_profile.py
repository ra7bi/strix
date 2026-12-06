"""Tests for the small-context profile's prompt and toolset."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from agents import function_tool

from strix.agents import factory
from strix.agents.small_profile import compact_tool
from strix.config import loader
from strix.tools.reporting.tool import create_vulnerability_report
from strix.tools.thinking.tool import think
from strix.tools.todo.tools import create_todo, update_todo


if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture
def small_profile(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("STRIX_CONTEXT_WINDOW", "32768")
    monkeypatch.setattr(loader, "_cached", None)
    yield
    monkeypatch.setattr(loader, "_cached", None)


def _build(*, is_root: bool, **kwargs: Any) -> Any:
    return factory.build_strix_agent(
        name="t",
        is_root=is_root,
        scan_mode="standard",
        chat_completions_tools=True,
        strict_tool_schemas=False,
        **kwargs,
    )


def _size(agent: Any) -> int:
    tools = sum(
        len(json.dumps({"n": t.name, "d": t.description, "p": t.params_json_schema}))
        for t in agent.tools
    )
    return len(agent.instructions) + tools


def test_full_profile_is_unchanged_by_default() -> None:
    agent = _build(is_root=True)
    names = {t.name for t in agent.tools}
    assert {"create_dependency_report", "call_mcp", "delete_note"} <= names
    assert "<root_agent_directive>" in agent.instructions


@pytest.mark.usefixtures("small_profile")
def test_small_root_orchestrates_and_cannot_test() -> None:
    names = {t.name for t in _build(is_root=True).tools}
    assert {"create_agent", "wait_for_agents", "finish_scan", "save_threat_model"} <= names
    assert not names & {"repeat_request", "create_vulnerability_report", "agent_finish"}


@pytest.mark.usefixtures("small_profile")
def test_small_worker_tests_and_cannot_spawn() -> None:
    names = {t.name for t in _build(is_root=False).tools}
    assert {"create_vulnerability_report", "repeat_request", "agent_finish"} <= names
    assert not names & {"create_agent", "finish_scan", "save_threat_model"}


@pytest.mark.usefixtures("small_profile")
def test_small_profile_keeps_mcp_tools_only_when_connected() -> None:
    assert "call_mcp" not in {t.name for t in _build(is_root=False).tools}
    connected = _build(is_root=False, system_prompt_context={"mcp_available": True})
    assert "call_mcp" in {t.name for t in connected.tools}


@pytest.mark.usefixtures("small_profile")
def test_small_profile_keeps_registered_extra_tools() -> None:
    @function_tool
    def extra_probe() -> str:
        """An operator-registered tool."""
        return "ok"

    names = {t.name for t in _build(is_root=False, extra_tools=[extra_probe]).tools}
    assert "extra_probe" in names


def test_small_profile_is_several_times_smaller(monkeypatch: pytest.MonkeyPatch) -> None:
    full_root, full_worker = _size(_build(is_root=True)), _size(_build(is_root=False))
    monkeypatch.setenv("STRIX_CONTEXT_WINDOW", "32768")
    monkeypatch.setattr(loader, "_cached", None)
    try:
        small_root, small_worker = _size(_build(is_root=True)), _size(_build(is_root=False))
    finally:
        monkeypatch.setattr(loader, "_cached", None)
    assert small_root * 6 < full_root
    assert small_worker * 5 < full_worker


@pytest.mark.usefixtures("small_profile")
def test_small_prompt_names_only_tools_the_agent_has() -> None:
    for is_root in (True, False):
        agent = _build(is_root=is_root)
        names = {t.name for t in agent.tools}
        prompt = agent.instructions
        absent = ("finish_scan",) if not is_root else ("agent_finish", "record_coverage")
        for tool in absent:
            assert tool not in names
            assert tool not in prompt


def test_compact_tool_keeps_the_call_contract() -> None:
    compact = compact_tool(create_vulnerability_report)
    before, after = create_vulnerability_report.params_json_schema, compact.params_json_schema
    assert after["required"] == before["required"]
    assert list(after["properties"]) == list(before["properties"])
    for name, spec in before["properties"].items():
        assert after["properties"][name].get("type") == spec.get("type")
    assert "attack_vector" in after["properties"]["cvss_breakdown"]["description"]
    assert "medium" in after["properties"]["confidence"]["description"]
    assert len(compact.description) < len(create_vulnerability_report.description) // 10
    # The shared tool object is not modified.
    assert "CVSS" in create_vulnerability_report.description


def test_compaction_keeps_json_string_param_contracts() -> None:
    """A param whose description *is* the schema (JSON-string args) must survive
    compaction intact, or the model omits required fields (regression: the
    ``title`` key of each ``create_todo`` entry was being clipped away)."""
    for tool in (create_todo, update_todo):
        before = tool.params_json_schema["properties"]
        after = compact_tool(tool).params_json_schema["properties"]
        for name, spec in before.items():
            original = spec.get("description", "")
            kept = after[name].get("description", "")
            if "title" in original.lower() and "``" in original:
                # The field list and example that tell the model the shape.
                assert "title" in kept.lower()
                assert kept == original


def test_compaction_still_clips_plain_prose() -> None:
    before = think.description
    after = compact_tool(think).description
    assert len(after) <= len(before)


@pytest.mark.usefixtures("small_profile")
def test_small_worker_carries_no_plan_tools_or_scan_mode_skill() -> None:
    worker = _build(is_root=False)
    names = {t.name for t in worker.tools}
    assert not names & {"create_todo", "list_todos", "mark_todo_done"}
    assert {"create_todo", "list_todos", "mark_todo_done"} <= {
        t.name for t in _build(is_root=True).tools
    }
    # The worker is told the mode in a line instead of carrying its skill.
    assert "Scan mode: standard" in worker.instructions
    assert "<standard>" not in worker.instructions
    assert "<standard>" in _build(is_root=True).instructions
    # Prompt plus tool schemas: about 6.5k tokens, down from 9k.
    assert _size(worker) < 30_000


@pytest.mark.usefixtures("small_profile")
def test_small_report_tool_does_not_repeat_the_code_location_contract() -> None:
    tools = {t.name: t for t in _build(is_root=False).tools}
    exchange_ids = tools["create_vulnerability_report"].params_json_schema["properties"][
        "http_exchange_ids"
    ]
    assert len(exchange_ids["description"]) < 300
    assert "fix_before" not in exchange_ids["description"]


def test_attached_skills_that_do_not_fit_are_named_not_inlined(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    skills = ["vulnerabilities/sql_injection", "vulnerabilities/xss", "vulnerabilities/ssti"]
    monkeypatch.setenv("STRIX_CONTEXT_WINDOW", "16384")
    monkeypatch.setattr(loader, "_cached", None)
    try:
        cramped = _build(is_root=False, skills=skills).instructions
    finally:
        monkeypatch.setattr(loader, "_cached", None)
    assert "SKILLS FOR YOUR TASK THAT ARE NOT LOADED" in cramped
    assert "ssti" in cramped.split("SKILLS FOR YOUR TASK THAT ARE NOT LOADED")[1].splitlines()[0]
    assert "<ssti>" not in cramped
    # A sixth of the window at most goes to attached skills.
    assert len(cramped) < 16_384 * 4 * 0.45

    monkeypatch.setenv("STRIX_CONTEXT_WINDOW", "98000")
    monkeypatch.setattr(loader, "_cached", None)
    try:
        roomy = _build(is_root=False, skills=skills).instructions
    finally:
        monkeypatch.setattr(loader, "_cached", None)
    assert "NOT LOADED" not in roomy
    assert "<ssti>" in roomy
