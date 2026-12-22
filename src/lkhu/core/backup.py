"""BackupManager — rotating snapshots of the whole store. Design doc §10.2, §14.1 (backup).

A snapshot is one directory holding the codebook, the database, and the short-term scent. Daily,
weekly, and monthly snapshots are kept in separate directories with separate retention.
"""

from __future__ import annotations

import re
import shutil
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lkhu.platform.paths import LkhuPaths

__all__ = ["BackupManager"]

_STAMP_RE = re.compile(r"^\d{8}-\d{6}$")


class BackupManager:
    """Creates and rotates snapshots.

    Args:
        paths: Data locations.
        retention: Snapshots kept per tier (``daily`` / ``weekly`` / ``monthly``); -1 keeps all.
    """

    def __init__(self, paths: LkhuPaths, retention: dict[str, int] | None = None):
        self.paths = paths
        self.retention = {
            "daily": 30,
            "weekly": 12,
            "monthly": -1,
            "manual": -1,
            **(retention or {}),
        }

    def snapshot(self, tier: str = "daily", now: datetime | None = None) -> Path:
        """Write one snapshot and drop the ones past retention.

        Args:
            tier: ``daily``, ``weekly``, ``monthly``, or ``manual``.
            now: Snapshot time (default now).

        Returns:
            The snapshot directory.
        """
        stamp = (now or datetime.now(UTC)).strftime("%Y%m%d-%H%M%S")
        dest = self.paths.backups_dir / tier / stamp
        dest.mkdir(parents=True, exist_ok=True)
        codebook = self.paths.codebook_path
        meta = codebook.with_name(codebook.name + ".meta.json")
        for src in (codebook, meta, self.paths.short_term_path):
            if src.exists():
                shutil.copy2(src, dest / src.name)
        if self.paths.db_path.exists():
            # SQLite's own backup API: a plain file copy could catch a write halfway through.
            with (
                closing(sqlite3.connect(self.paths.db_path)) as src_db,
                closing(sqlite3.connect(dest / self.paths.db_path.name)) as dest_db,
            ):
                src_db.backup(dest_db)
        self._rotate(tier)
        return dest

    def snapshots(self, tier: str) -> list[Path]:
        """Existing snapshots of a tier (oldest → newest)."""
        root = self.paths.backups_dir / tier
        if not root.is_dir():
            return []
        return sorted(p for p in root.iterdir() if p.is_dir() and _STAMP_RE.match(p.name))

    def ensure_monthly(self, now: datetime | None = None) -> Path | None:
        """Write this month's snapshot unless there already is one."""
        now = now or datetime.now(UTC)
        if any(p.name.startswith(now.strftime("%Y%m")) for p in self.snapshots("monthly")):
            return None
        return self.snapshot("monthly", now=now)

    def _rotate(self, tier: str) -> None:
        keep = self.retention[tier]
        if keep < 0:
            return
        existing = self.snapshots(tier)
        for old in existing[: max(0, len(existing) - max(1, keep))]:
            shutil.rmtree(old, ignore_errors=True)
