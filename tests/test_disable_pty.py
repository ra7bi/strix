"""The small-context profile bypasses the interactive PTY for ``exec_command``.

Some sandbox/Docker setups yield a non-TTY command as "Process running …" with
empty output almost immediately and strand the real output in the PTY buffer,
where a non-TTY process can never read it back. Reporting no PTY makes the SDK
shell tools use the blocking one-shot exec, which captures output reliably.
"""

from __future__ import annotations

from types import SimpleNamespace

from strix.config.settings import Settings
from strix.runtime import deferred_session


def test_pty_enabled_by_default_full_profile() -> None:
    assert Settings().pty_disabled is False


def test_pty_disabled_under_small_profile() -> None:
    s = Settings(context={"window_tokens": 81_920})  # type: ignore[arg-type]
    assert s.context.small_profile is True
    assert s.pty_disabled is True


def test_explicit_disable_pty_true_without_small_profile() -> None:
    s = Settings(runtime={"disable_pty": True})  # type: ignore[arg-type]
    assert s.context.small_profile is False
    assert s.pty_disabled is True


def test_explicit_disable_pty_false_overrides_small_profile() -> None:
    s = Settings(
        context={"window_tokens": 81_920},  # type: ignore[arg-type]
        runtime={"disable_pty": False},  # type: ignore[arg-type]
    )
    assert s.context.small_profile is True
    assert s.pty_disabled is False


def test_supports_pty_false_before_session_resolved() -> None:
    session = SimpleNamespace(_resolved=None)
    assert deferred_session.DeferredSandboxSession.supports_pty(session) is False  # type: ignore[arg-type]


def test_supports_pty_bypassed_when_disabled(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    resolved = SimpleNamespace(supports_pty=lambda: True)
    session = SimpleNamespace(_resolved=resolved)
    monkeypatch.setattr(
        deferred_session, "load_settings", lambda: Settings(runtime={"disable_pty": True})
    )
    assert deferred_session.DeferredSandboxSession.supports_pty(session) is False  # type: ignore[arg-type]


def test_supports_pty_delegates_when_enabled(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    resolved = SimpleNamespace(supports_pty=lambda: True)
    session = SimpleNamespace(_resolved=resolved)
    monkeypatch.setattr(
        deferred_session, "load_settings", lambda: Settings(runtime={"disable_pty": False})
    )
    assert deferred_session.DeferredSandboxSession.supports_pty(session) is True  # type: ignore[arg-type]
