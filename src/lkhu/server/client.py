"""lkhu daemon HTTP client + auto-launch.

The daemon (``lkhu daemon``) exclusively owns the LkhuEngine, and the hooks, MCP server, and
CLI all connect to it through this client. This avoids the problem of multiple processes opening
SQLite/FAISS directly and having their indexes drift apart.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from lkhu.platform.process import spawn_detached, user_offset

__all__ = [
    "LkhuClient",
    "daemon_host",
    "daemon_port",
    "daemon_url",
    "ensure_daemon_running",
    "stop_daemon",
]

DEFAULT_BASE_PORT = 37700

# Raised whenever the daemon's endpoints change, so that a daemon left running across an upgrade
# is noticed and replaced.
API_VERSION = 2

_IMPORT_BATCH = 20  # records per request, so that no single request outlasts the timeout


def daemon_host() -> str:
    """Daemon host (local only)."""
    return os.environ.get("LKHU_DAEMON_HOST", "127.0.0.1")


def daemon_port() -> int:
    """Daemon port. ``LKHU_DAEMON_PORT`` takes priority; otherwise spread out per user."""
    env = os.environ.get("LKHU_DAEMON_PORT")
    return int(env) if env else DEFAULT_BASE_PORT + user_offset()


def daemon_url() -> str:
    """Daemon base URL."""
    return f"http://{daemon_host()}:{daemon_port()}"


class LkhuClient:
    """Thin HTTP client that connects to the daemon.

    Args:
        base_url: Daemon URL (defaults to automatic environment-based resolution).
        timeout: Request timeout in seconds.
    """

    def __init__(self, base_url: str | None = None, timeout: float = 30.0):
        self.base_url = (base_url or daemon_url()).rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(self.base_url + path, data=data, method=method)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            payload = resp.read().decode("utf-8")
        return json.loads(payload) if payload else None

    # ----- daemon control -----

    def health(self) -> bool:
        """Check whether the daemon is responsive."""
        try:
            return bool(self._request("GET", "/health").get("ok", False))
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def is_current(self) -> bool:
        """Whether the running daemon speaks this client's API (False if none is running)."""
        try:
            return bool(self._request("GET", "/health").get("api") == API_VERSION)
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def shutdown(self) -> None:
        """Ask the daemon to save its state and exit."""
        self._request("POST", "/shutdown", {})

    # ----- operations -----

    def recall(self, query: str, k: int | None = None) -> dict[str, Any]:
        """Search on request."""
        result: dict[str, Any] = self._request("POST", "/recall", {"query": query, "k": k})
        return result

    def associate(self, prompt: str, session_id: str = "", k: int = 3) -> dict[str, Any]:
        """What a prompt brings to mind (skips weak matches and what the session holds)."""
        body = {"prompt": prompt, "session_id": session_id, "k": k}
        result: dict[str, Any] = self._request("POST", "/associate", body)
        return result

    def wake(self, session_id: str = "", n: int = 6) -> dict[str, Any]:
        """What to have in mind when a session starts."""
        result: dict[str, Any] = self._request("POST", "/wake", {"session_id": session_id, "n": n})
        return result

    def remember(self, content: str, kind: str = "fact", session_id: str = "") -> dict[str, Any]:
        """Store an explicit memory."""
        body = {"content": content, "kind": kind, "session_id": session_id}
        result: dict[str, Any] = self._request("POST", "/remember", body)
        return result

    def observe(
        self, content: str, session_id: str = "", strength: float | None = None
    ) -> dict[str, Any]:
        """Store a conversation turn."""
        body = {"content": content, "session_id": session_id, "strength": strength}
        result: dict[str, Any] = self._request("POST", "/observe", body)
        return result

    def recent(self, n: int = 10) -> list[dict[str, Any]]:
        """The memories closest to the surface, with metadata."""
        memories: list[dict[str, Any]] = self._request("POST", "/recent", {"n": n})["memories"]
        return memories

    def forget(self, query: str, confirm: bool = False) -> dict[str, Any]:
        """Archive (or, without confirm, preview) the memories matching the query."""
        result: dict[str, Any] = self._request(
            "POST", "/forget", {"query": query, "confirm": confirm}
        )
        return result

    def status(self) -> dict[str, Any]:
        """System statistics."""
        result: dict[str, Any] = self._request("GET", "/status")
        return result

    def dashboard_stats(self) -> dict[str, Any]:
        """Dashboard aggregation."""
        result: dict[str, Any] = self._request("GET", "/api/stats")
        return result

    def memories(self, include_archived: bool = False) -> list[dict[str, Any]]:
        """Every memory, with metadata."""
        flag = 1 if include_archived else 0
        memories: list[dict[str, Any]] = self._request("GET", f"/api/memories?archived={flag}")[
            "memories"
        ]
        return memories

    def recall_session(self, session_id: str) -> str:
        """The full audit of a session."""
        return str(self._request("POST", "/recall_session", {"session_id": session_id})["text"])

    def export(self, out_path: str) -> dict[str, Any]:
        """Export the audit as JSONL. A relative path means relative to *this* process."""
        absolute = str(Path(out_path).expanduser().resolve())
        result: dict[str, Any] = self._request("POST", "/export", {"out_path": absolute})
        return result

    def import_records(self, records: list[dict[str, Any]]) -> int:
        """Rebuild memories from exported audit records. Returns the number added."""
        return sum(
            int(
                self._request("POST", "/import", {"records": records[i : i + _IMPORT_BATCH]})[
                    "imported"
                ]
            )
            for i in range(0, len(records), _IMPORT_BATCH)
        )


def _wait(condition: Any, timeout: float) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(0.3)
    return False


def ensure_daemon_running(timeout: float = 20.0) -> bool:
    """Check whether the daemon is up, and launch it in the background if not.

    A daemon left over from another version is stopped and replaced.

    Args:
        timeout: Maximum time in seconds to wait for a response after launch.

    Returns:
        True if a daemon of this version is responsive.
    """
    client = LkhuClient()
    if client.is_current():
        return True
    if not stop_daemon():
        return False
    spawn_detached(["daemon"], log_path=os.environ.get("LKHU_DAEMON_LOG"))
    return _wait(client.is_current, timeout)


def stop_daemon(timeout: float = 15.0) -> bool:
    """Stop the daemon if it is running, so that its store can be opened exclusively.

    Returns:
        True if no daemon is running afterwards.
    """
    client = LkhuClient()
    if not client.health():
        return True
    try:
        client.shutdown()
    except (urllib.error.URLError, OSError, ValueError):
        return False  # e.g. a daemon from an older version without this endpoint
    return _wait(lambda: not client.health(), timeout)
