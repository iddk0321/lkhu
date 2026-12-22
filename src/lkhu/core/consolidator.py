"""Consolidator — nightly consolidation (short-term → long-term). Design doc §2.1(2), §7.4.

Corresponds to hippocampal-cortical consolidation. Bundles the scents of a single session into
one 'summary' scent via a strength-weighted sum.
★ Key point: just add them up. Zero LLM calls.

The summary also needs words, because its text is what a later session reads. Those come from the
session itself: the members whose scents lie closest to the summary scent say best what the
session was about.
"""

from __future__ import annotations

from lkhu.core import vsa
from lkhu.core.long_term import LongTermVault
from lkhu.core.memory import Memory, clip

__all__ = ["Consolidator", "by_centrality"]

# Source kinds eligible for consolidation
_SOURCE_KINDS = {"turn", "explicit", "merged"}

_GIST_MAX_LEN = 140  # stays under the decoder's Tier 1 line limit
_GIST_MEMBERS = 2


def by_centrality(sources: list[Memory]) -> tuple[Memory, ...]:
    """Order members by how central they are to their session (closest to the bundle first)."""
    center = vsa.bundle([m.vector * m.strength for m in sources])
    return tuple(sorted(sources, key=lambda m: -vsa.cosine(m.vector, center)))


def _gist(sources: list[Memory]) -> str:
    """Words for the summary: its most central members, clipped to one line."""
    texts = list(dict.fromkeys(m.audit_text for m in by_centrality(sources) if m.audit_text))
    top = texts[:_GIST_MEMBERS]
    if not top:
        return ""
    share = (_GIST_MAX_LEN - 3 * (len(top) - 1)) // len(top)
    return " / ".join(clip(t, share) for t in top)


class Consolidator:
    """Per-session scent weighted-sum consolidation.

    Args:
        vault: Long-term store.
        min_session_size: Minimum session size to consolidate (default 3).
        summary_strength: Summary scent strength (default 1.2, slightly stronger).
    """

    def __init__(
        self,
        vault: LongTermVault,
        min_session_size: int = 3,
        summary_strength: float = 1.2,
    ):
        self.vault = vault
        self.min_session_size = min_session_size
        self.summary_strength = summary_strength

    def consolidate(self, days: float = 2) -> list[Memory]:
        """Consolidate recent sessions.

        A session that kept going after its last consolidation is consolidated again, and the new
        summary replaces the old one. An unchanged session is left alone.

        Args:
            days: Number of recent days to consider.

        Returns:
            The generated summaries.
        """
        created: list[Memory] = []
        for session_id in self.vault.recent_sessions(days):
            members = self.vault.by_session(session_id)
            sources = [m for m in members if m.kind in _SOURCE_KINDS]
            if len(sources) < self.min_session_size:
                continue
            old = [m for m in members if m.kind == "summary"]
            covered = {sid for m in old for sid in m.source_ids}
            if old and all(m.id in covered or covered & set(m.source_ids) for m in sources):
                continue

            summary = Memory.make(
                vector=vsa.bundle([m.vector * m.strength for m in sources]),
                kind="summary",
                strength=self.summary_strength,
                session_id=session_id,
                audit_text=_gist(sources),
                source_ids=[m.id for m in sources],
            )
            self.vault.insert(summary)
            self.vault.archive([m.id for m in old])
            created.append(summary)
        return created
