"""Claude Code hook handlers — automatic recall/save (0 LLM calls).

Each handler takes (input dict, daemon client) and returns a hook output dict (for testability).
What goes into the conversation is always the *decoded* scent, never the stored full texts.

Hook output convention (Claude Code):
    - Context injection: {"hookSpecificOutput": {"hookEventName": ..., "additionalContext": "..."}}
    - Otherwise:         {"continue": True, "suppressOutput": True}
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from lkhu.core.noise import clean_prompt, clean_reply, worth_saving
from lkhu.server.client import LkhuClient

__all__ = ["handle_session_start", "handle_user_prompt", "handle_stop", "dispatch", "PASS"]

PASS: dict[str, Any] = {"continue": True, "suppressOutput": True}

_WAKE_N = 6  # memories brought to mind at session start
_PROMPT_K = 3  # memories a prompt may bring to mind
_REPLY_MAX = 280  # max length of an assistant reply to save
_REPLY_STRENGTH = 0.6  # replies are saved weak, so decay clears them up if unused


def _inject(event: str, title: str, text: str) -> dict[str, Any]:
    """Build an additionalContext injection (pass through if there is nothing to say)."""
    lines = [f"- {line}" for line in text.splitlines() if line.strip()]
    if not lines:
        return PASS
    # The "(lkhu)" heading is what core.noise strips again, so injections are never re-saved.
    context = "\n".join([f"## {title} (lkhu)", *lines])
    return {
        "hookSpecificOutput": {"hookEventName": event, "additionalContext": context},
        "suppressOutput": True,
    }


def handle_session_start(data: dict[str, Any], client: LkhuClient) -> dict[str, Any]:
    """At session start (or after clear/compact), bring the memories near the surface to mind."""
    result = client.wake(session_id=data.get("session_id", ""), n=_WAKE_N)
    return _inject("SessionStart", "Remembered from previous sessions", result["text"])


def handle_user_prompt(data: dict[str, Any], client: LkhuClient) -> dict[str, Any]:
    """Inject what the prompt brings to mind, then save the prompt.

    An acknowledgement ("ok", "ㅇㅇ") is neither: it carries nothing to associate with.
    """
    prompt = clean_prompt(data.get("prompt") or "")
    if not worth_saving(prompt):
        return PASS
    session_id = data.get("session_id", "")
    result = client.associate(prompt, session_id=session_id, k=_PROMPT_K)
    client.observe(prompt, session_id=session_id)
    return _inject("UserPromptSubmit", "Related memories", result["text"])


def _extract_text(message: Any) -> str:
    """Extract text from a transcript message (string or list of blocks)."""
    if isinstance(message, str):
        return message
    content = message.get("content", "") if isinstance(message, dict) else ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
        ]
        return " ".join(p for p in parts if p)
    return ""


def _last_reply(transcript: Path) -> str:
    """The last assistant message in a transcript (JSONL)."""
    for line in reversed(transcript.read_text("utf-8").splitlines()):
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(entry, dict) and entry.get("type") == "assistant":
            return _extract_text(entry.get("message", {}))
    return ""


def handle_stop(data: dict[str, Any], client: LkhuClient) -> dict[str, Any]:
    """When Claude stops, save the prose of its last reply at low strength (no code dumps)."""
    transcript_path = data.get("transcript_path")
    if transcript_path and Path(transcript_path).exists():
        prose = clean_reply(_last_reply(Path(transcript_path)))
        if worth_saving(prose):
            client.observe(
                prose[:_REPLY_MAX],
                session_id=data.get("session_id", ""),
                strength=_REPLY_STRENGTH,
            )
    return PASS


_HANDLERS: dict[str, Callable[[dict[str, Any], LkhuClient], dict[str, Any]]] = {
    "session-start": handle_session_start,
    "user-prompt": handle_user_prompt,
    "stop": handle_stop,
}


def dispatch(event: str, data: dict[str, Any], client: LkhuClient) -> dict[str, Any]:
    """Call the handler by event name (unsupported events pass through)."""
    handler = _HANDLERS.get(event)
    return handler(data, client) if handler else PASS
