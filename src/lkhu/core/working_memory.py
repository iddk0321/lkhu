"""WorkingMemory — what one session is already holding in mind. Design doc §2.1, §4.

Corresponds to prefrontal working memory. For each running session it remembers which memories
are already in front of Claude: what was just said, and what was already recalled. Recall skips
those, so the same line is never paid for twice in one conversation.

It is volatile: at most ~50 items per session, and an idle session is forgotten.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Iterable

__all__ = ["WorkingMemory", "WorkingMemories"]


class WorkingMemory:
    """Bounded RAM buffer of the memory ids one session currently holds.

    Args:
        max_turns: Maximum number of items held at once (default 50).
    """

    def __init__(self, max_turns: int = 50):
        self.max_turns = max_turns
        self._held: OrderedDict[str, None] = OrderedDict()
        self._last_activity: float | None = None

    def hold(self, memory_ids: Iterable[str], at: float | None = None) -> None:
        """Bring memories to mind (the oldest are pushed out on overflow).

        Args:
            memory_ids: Ids now visible in the conversation.
            at: Activity time in epoch seconds (default now).
        """
        for mid in memory_ids:
            self._held.pop(mid, None)
            self._held[mid] = None
        while len(self._held) > self.max_turns:
            self._held.popitem(last=False)
        self._last_activity = at if at is not None else time.time()

    @property
    def held(self) -> list[str]:
        """Held memory ids (oldest → newest)."""
        return list(self._held)

    def is_idle(self, idle_minutes: float, now: float | None = None) -> bool:
        """Whether at least ``idle_minutes`` passed since the last activity."""
        if self._last_activity is None:
            return False
        now = now if now is not None else time.time()
        return (now - self._last_activity) >= idle_minutes * 60

    def clear(self) -> None:
        """Empty the buffer."""
        self._held.clear()
        self._last_activity = None

    def __len__(self) -> int:
        return len(self._held)


class WorkingMemories:
    """One :class:`WorkingMemory` per running session (thread-safe).

    Args:
        max_turns: Buffer size per session.
        idle_minutes: A session idle for this long is forgotten.
    """

    def __init__(self, max_turns: int = 50, idle_minutes: float = 30):
        self.max_turns = max_turns
        self.idle_minutes = idle_minutes
        self._sessions: dict[str, WorkingMemory] = {}
        self._lock = threading.Lock()

    def hold(self, session_id: str, memory_ids: Iterable[str]) -> None:
        """Record that these memories are now visible in the session (no-op without an id)."""
        if not session_id:
            return
        with self._lock:
            self._drop_idle()
            wm = self._sessions.setdefault(session_id, WorkingMemory(self.max_turns))
            wm.hold(memory_ids)

    def held(self, session_id: str) -> set[str]:
        """Ids the session already holds (empty for an unknown or idle session)."""
        with self._lock:
            self._drop_idle()
            wm = self._sessions.get(session_id)
            return set(wm.held) if wm else set()

    def clear(self, session_id: str) -> None:
        """Forget one session (its context was cleared or compacted)."""
        with self._lock:
            self._sessions.pop(session_id, None)

    def __len__(self) -> int:
        with self._lock:
            self._drop_idle()
            return len(self._sessions)

    def _drop_idle(self) -> None:
        for sid in [s for s, wm in self._sessions.items() if wm.is_idle(self.idle_minutes)]:
            del self._sessions[sid]
