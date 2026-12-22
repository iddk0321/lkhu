"""Keep every test away from the developer's real lkhu store, config, and daemon."""

from __future__ import annotations

import socket

import platformdirs
import pytest


@pytest.fixture(autouse=True)
def _isolated_user(tmp_path_factory, monkeypatch):
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("LKHU_CC_SETTINGS", str(home / ".claude" / "settings.json"))
    monkeypatch.setenv("LKHU_CLAUDE_CONFIG", str(home / "claude_desktop.json"))
    for kind in ("data", "config", "cache"):
        target = home / kind
        monkeypatch.setattr(
            platformdirs, f"user_{kind}_dir", lambda app, _t=target, **_: str(_t / app)
        )
    with socket.socket() as s:  # a port nothing listens on
        s.bind(("127.0.0.1", 0))
        monkeypatch.setenv("LKHU_DAEMON_PORT", str(s.getsockname()[1]))
