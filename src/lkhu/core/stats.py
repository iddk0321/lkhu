"""Read-only statistics over the store, for ``lkhu status`` and the dashboard."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from typing import Any

from lkhu.core.memory import Memory

__all__ = ["dashboard_stats", "memory_row"]

_STRENGTH_BUCKETS = [
    (0.2, "0–0.2 (near extinction)"),
    (0.5, "0.2–0.5 (weak)"),
    (1.0, "0.5–1.0 (normal)"),
    (float("inf"), "1.0–1.5 (strong)"),
]
_AGE_BUCKETS = [
    (1, "today"),
    (7, "this week"),
    (30, "within a month"),
    (float("inf"), "over a month"),
]


def _bucket(value: float, buckets: list[tuple[float, str]]) -> str:
    return next(label for upper, label in buckets if value < upper)


def _age_days(created_at: str, now: datetime) -> int:
    try:
        return (now - datetime.fromisoformat(created_at)).days
    except (ValueError, TypeError):
        return 0


def memory_row(m: Memory) -> dict[str, Any]:
    """One memory with all its metadata, without the scent."""
    return {
        "id": m.id,
        "audit_text": m.audit_text,
        "strength": round(m.strength, 3),
        "kind": m.kind,
        "label": m.label,
        "created_at": m.created_at,
        "last_accessed_at": m.last_accessed_at,
        "access_count": m.access_count,
        "session_id": m.session_id,
        "archived": m.archived,
        "source_ids": m.source_ids,
    }


def dashboard_stats(memories: list[Memory], config: dict[str, Any]) -> dict[str, Any]:
    """Aggregate kind/strength/age distributions, consolidation status, and lifecycle settings.

    Args:
        memories: Every memory, archived included.
        config: Full lkhu config.
    """
    active = [m for m in memories if not m.archived]
    now = datetime.now(UTC)
    strengths = Counter(_bucket(m.strength, _STRENGTH_BUCKETS) for m in active)
    ages = Counter(_bucket(_age_days(m.created_at, now), _AGE_BUCKETS) for m in active)
    summaries = [m for m in active if m.kind == "summary"]
    lt, clean = config["long_term"], config["cleansing"]
    return {
        "total_active": len(active),
        "total_archived": len(memories) - len(active),
        "kinds": dict(Counter(m.kind for m in active)),
        "strength_buckets": {label: strengths[label] for _, label in _STRENGTH_BUCKETS},
        "age_buckets": {label: ages[label] for _, label in _AGE_BUCKETS},
        "summaries": len(summaries),
        "consolidated_sources": sum(len(m.source_ids) for m in summaries),
        "lifecycle": {
            "daily_decay": lt["daily_decay"],
            "recall_boost": lt["recall_boost"],
            "max_strength": lt["max_strength"],
            "consolidation_cron": config["consolidation"]["schedule_cron"],
            "min_session_size": config["consolidation"]["min_session_size"],
            "cleansing_cron": clean["schedule_cron"],
            "weak_strength": clean["weak_strength"],
            "weak_min_age_days": clean["weak_min_age_days"],
            "duplicate_threshold": clean["duplicate_threshold"],
        },
    }
