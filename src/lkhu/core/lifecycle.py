"""Lifecycle — the nightly and weekly work of the memory. Design doc §2.1, §5.4, §7.4–7.6.

Night: forget a little (decay), consolidate the day's sessions, take a snapshot.
Week:  wash (glymphatic cleanse), take a snapshot.

It records when each job last ran, so a machine that was asleep at 03:00 catches up later, and
decay covers the days that really passed. Zero LLM calls.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from lkhu.core.backup import BackupManager
from lkhu.core.consolidator import Consolidator
from lkhu.core.decay import DecayEngine
from lkhu.core.glymphatic import GlymphaticCleaner

if TYPE_CHECKING:
    from lkhu.core.long_term import LongTermVault
    from lkhu.core.short_term import ShortTermBundle
    from lkhu.platform.paths import LkhuPaths

__all__ = ["Lifecycle"]

_DAILY_MIN_HOURS = 20.0  # a run this recent already covers today
_WEEKLY_MIN_HOURS = 24.0 * 7 + 12  # catch-up only once the scheduled weekly run was missed
_CONSOLIDATION_DAYS = 2.0
# A long absence is not a year of forgetting: catch-up decay stops here, so coming back from a
# break never finds the whole memory faded below the cleanse threshold.
_MAX_CATCH_UP_DAYS = 30.0


class Lifecycle:
    """Runs the scheduled jobs over one store.

    Args:
        vault: Long-term store.
        short_term: Short-term accumulated scent.
        paths: Data locations.
        config: Full lkhu config.
    """

    def __init__(
        self,
        vault: LongTermVault,
        short_term: ShortTermBundle,
        paths: LkhuPaths,
        config: dict[str, Any],
    ):
        self.short_term = short_term
        self.paths = paths
        lt, st = config["long_term"], config["short_term"]
        clean, backup = config["cleansing"], config.get("backup", {})
        self.decay = DecayEngine(
            vault=vault,
            short_term=short_term,
            daily_rate=lt.get("daily_decay", 0.99),
            short_daily=st.get("daily_decay", 0.7),
        )
        self.consolidator = Consolidator(
            vault=vault,
            min_session_size=config["consolidation"].get("min_session_size", 3),
        )
        self.cleaner = GlymphaticCleaner(
            vault=vault,
            duplicate_threshold=clean.get("duplicate_threshold", 0.95),
            weak_strength=clean.get("weak_strength", 0.1),
            weak_min_age_days=clean.get("weak_min_age_days", 30),
        )
        self.backups = BackupManager(
            paths,
            retention={
                tier: int(backup[f"{tier}_retention"])
                for tier in ("daily", "weekly", "monthly")
                if f"{tier}_retention" in backup
            },
        )
        self._lock = threading.Lock()  # the cron thread and the start-up catch-up may overlap

    # ----- jobs -----

    def run_daily(self) -> dict[str, Any]:
        """Nightly job: decay, consolidation, daily snapshot."""
        with self._lock:
            return self._daily()

    def run_weekly(self) -> dict[str, int]:
        """Weekly job: glymphatic cleanse, weekly snapshot."""
        with self._lock:
            return self._weekly()

    def run_due(self) -> dict[str, Any]:
        """Run whatever is overdue. Does nothing when everything is up to date.

        Returns:
            The reports of the jobs that ran, keyed ``daily`` / ``weekly``.
        """
        with self._lock:
            ran: dict[str, Any] = {}
            daily_hours = self._hours_since("last_daily")
            if daily_hours is None or daily_hours >= _DAILY_MIN_HOURS:
                ran["daily"] = self._daily()
            weekly_hours = self._hours_since("last_weekly")
            if weekly_hours is None:
                self._stamp("last_weekly")  # a brand-new store has nothing to wash yet
            elif weekly_hours >= _WEEKLY_MIN_HOURS:
                ran["weekly"] = self._weekly()
            return ran

    def _daily(self) -> dict[str, Any]:
        hours = self._hours_since("last_daily")
        elapsed = 1.0 if hours is None else hours / 24.0
        decay = self.decay.run_daily(days=min(elapsed, _MAX_CATCH_UP_DAYS))
        # Stamped right after decay: if a later step fails, a retry must not decay twice.
        self._stamp("last_daily")
        self.short_term.save(self.paths.short_term_path)
        # Look back over the whole gap, so sessions from before a long sleep are not skipped.
        created = self.consolidator.consolidate(days=max(_CONSOLIDATION_DAYS, elapsed + 1.0))
        self.backups.snapshot("daily")
        self.backups.ensure_monthly()
        return {"decay": decay, "consolidated": len(created)}

    def _weekly(self) -> dict[str, int]:
        self.backups.snapshot("weekly")  # before the wash, so it can be undone
        report = self.cleaner.cleanse()
        self._stamp("last_weekly")
        return report

    # ----- run times -----

    def _load_state(self) -> dict[str, str]:
        try:
            state = json.loads(self.paths.lifecycle_state_path.read_text("utf-8"))
        except (ValueError, OSError):
            return {}
        return state if isinstance(state, dict) else {}

    def _stamp(self, key: str) -> None:
        state = self._load_state()
        state[key] = datetime.now(UTC).isoformat()
        path = self.paths.lifecycle_state_path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(state), "utf-8")
        os.replace(tmp, path)  # atomic — a crash mid-write can't corrupt the state

    def _hours_since(self, key: str) -> float | None:
        """Hours since the job last ran (None if it never did)."""
        try:
            last = datetime.fromisoformat(self._load_state()[key])
        except (KeyError, ValueError, TypeError):
            return None
        if last.tzinfo is None:
            last = last.replace(tzinfo=UTC)
        return max(0.0, (datetime.now(UTC) - last).total_seconds() / 3600.0)
