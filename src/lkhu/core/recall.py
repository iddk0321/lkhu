"""RecallEngine — search + rerank + Hebbian update + composite scent. Design doc §7.2.

The first stage of token savings. FAISS quickly finds K×3 candidates, reranks them by
(similarity, strength, recency), reinforces the strength of recalled memories (Hebbian),
and builds a composite scent via a weighted sum. Zero LLM calls.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field
from datetime import UTC, datetime

import numpy as np

from lkhu.core import vsa
from lkhu.core.encoder import Encoder
from lkhu.core.long_term import LongTermVault
from lkhu.core.memory import Memory, repeats

__all__ = ["RecallEngine", "RecallResult", "recency_score"]

_RECENCY_HALFLIFE_DAYS = 7.0


def recency_score(last_accessed_at: str, now: float | None = None) -> float:
    """Recency score (0~1]. Closer to 1 the more recent, decaying exponentially.

    Args:
        last_accessed_at: ISO timestamp.
        now: Reference time (epoch seconds). Defaults to now.

    Returns:
        A score of the form ``0.5 ** (age_days / halflife)``.
    """
    now = now if now is not None else datetime.now(UTC).timestamp()
    try:
        ts = datetime.fromisoformat(last_accessed_at).timestamp()
    except (ValueError, TypeError):
        return 0.0
    age_days = max(0.0, (now - ts) / 86400.0)
    return float(0.5 ** (age_days / _RECENCY_HALFLIFE_DAYS))


@dataclass
class RecallResult:
    """Recall result.

    Attributes:
        composite: Weighted-sum composite scent of recalled memories (normalized).
        memories: Reranked top memories (descending by score).
        scores: Rerank score of each memory (same ordering as memories).
        similarities: Raw cosine to the query of each memory (same ordering as memories).
    """

    composite: np.ndarray
    memories: list[Memory] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    similarities: list[float] = field(default_factory=list)


@dataclass
class _Scored:
    memory: Memory
    score: float
    similarity: float


class RecallEngine:
    """Search, rerank, strength-update, and synthesis engine.

    Args:
        vault: Long-term vault.
        encoder: Query encoder.
        sim_weight/strength_weight/recency_weight: Rerank weights (default 0.6/0.2/0.2).
        candidate_multiplier: Candidate multiplier (default 3 → K×3 candidates).
        recall_boost: Strength multiplier on recall (default 1.05).
        max_strength: Strength cap (default 1.5).
        reinforce_sim_threshold: Only memories whose query similarity reaches this value count as
            genuinely recalled (default 0.0 = every returned memory). Genuine hits get stronger
            and fresher. Filler that merely ranked top-k as the least-bad match only has its
            access counted, which breaks the rich-get-richer loop that would otherwise pin
            frequently returned noise at the top.
        min_similarity: Default floor below which candidates are dropped (0.0 = off).
    """

    def __init__(
        self,
        vault: LongTermVault,
        encoder: Encoder,
        sim_weight: float = 0.6,
        strength_weight: float = 0.2,
        recency_weight: float = 0.2,
        candidate_multiplier: int = 3,
        recall_boost: float = 1.05,
        max_strength: float = 1.5,
        reinforce_sim_threshold: float = 0.0,
        min_similarity: float = 0.0,
    ):
        self.vault = vault
        self.encoder = encoder
        self.sim_weight = sim_weight
        self.strength_weight = strength_weight
        self.recency_weight = recency_weight
        self.candidate_multiplier = candidate_multiplier
        self.recall_boost = recall_boost
        self.max_strength = max_strength
        self.reinforce_sim_threshold = reinforce_sim_threshold
        self.min_similarity = min_similarity

    def recall(
        self,
        query: str | np.ndarray,
        k: int = 5,
        reinforce: bool = True,
        exclude: Collection[str] = (),
        min_similarity: float | None = None,
    ) -> RecallResult:
        """Recall the top-k memories relevant to the query and build a composite scent.

        Args:
            query: Natural language, or a ready-made scent.
            k: Number of memories to return.
            reinforce: Apply the Hebbian update to the returned memories. Set ``False`` for
                reads that are not acts of remembering (evaluation, previews).
            exclude: Memory ids to skip (already in the session's working memory).
            min_similarity: Similarity floor for this call (default: the engine's).

        Returns:
            ``RecallResult``.
        """
        q = self.encoder.encode(query) if isinstance(query, str) else query
        floor = self.min_similarity if min_similarity is None else min_similarity
        top = self._select(self._rank(q, k, exclude, floor), k)
        if not top:
            return RecallResult(composite=np.zeros(self.encoder.dim, dtype=np.float32))
        if reinforce:
            self._reinforce(top)
        return RecallResult(
            composite=vsa.bundle([s.memory.vector * s.score for s in top]),
            memories=[s.memory for s in top],
            scores=[s.score for s in top],
            similarities=[s.similarity for s in top],
        )

    def _rank(self, q: np.ndarray, k: int, exclude: Collection[str], floor: float) -> list[_Scored]:
        """Fetch candidates and order them by modulated similarity.

        Similarity is the primary, query-conditional signal. Strength and recency are
        MULTIPLICATIVE modulators, not additive bonuses, so a globally strong but off-topic
        memory cannot outrank a clearly more similar one.
        """
        now = datetime.now(UTC).timestamp()
        ranked: list[_Scored] = []
        candidates = self.vault.faiss_search(q, k=k * self.candidate_multiplier + len(exclude))
        for mem, sim in candidates:
            if mem.id in exclude or (floor > 0.0 and sim < floor):
                continue
            strength = mem.strength / self.max_strength if self.max_strength else 0.0
            modulator = (
                self.sim_weight
                + self.strength_weight * strength
                + self.recency_weight * recency_score(mem.last_accessed_at, now=now)
            )
            ranked.append(_Scored(mem, sim * modulator, sim))
        ranked.sort(key=lambda s: -s.score)
        return ranked

    @staticmethod
    def _select(ranked: list[_Scored], k: int) -> list[_Scored]:
        """Take the top k, not spending a slot on something a better match already says."""
        top: list[_Scored] = []
        for s in ranked:
            if len(top) == k:
                break
            if not any(repeats(s.memory, t.memory) for t in top):
                top.append(s)
        return top

    def _reinforce(self, top: list[_Scored]) -> None:
        """Hebbian update: every result is counted, only genuine hits grow stronger and fresher."""
        genuine = [s.memory for s in top if s.similarity >= self.reinforce_sim_threshold]
        filler = [s.memory for s in top if s.similarity < self.reinforce_sim_threshold]
        self.vault.reinforce(genuine, self.recall_boost, self.max_strength)
        self.vault.count_access(filler)
