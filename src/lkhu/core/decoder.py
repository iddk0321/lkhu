"""3-Tier Decoder — scent to natural language. Design doc §7.3. The crux of token savings.

    Tier 1: every recalled memory is short — show each one as a line     (LLM 0)
    Tier 2: something is long — probe the composite scent with key
            scents and show the facts found, above the excerpt            (LLM 0)
    Tier 3: no facts found — LLM summary if one is injected, otherwise
            the excerpt alone                                             (LLM 0 by default)

Whatever the tier, the output is bounded. The full ``audit_text`` never goes to the reader.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from lkhu.core import vsa
from lkhu.core.codebook import Codebook
from lkhu.core.encoder import Embedder, extract_kv
from lkhu.core.memory import Memory, clip
from lkhu.core.metrics import estimate_tokens
from lkhu.core.recall import RecallResult

__all__ = ["Decoder", "DecodeOutput", "AuditVocab", "format_kv"]

# Keys probed in Tier 2: exactly the ones the encoder can bind (see ``extract_kv``).
DEFAULT_TOP_KEYS = ["K_FILE", "K_LANGUAGE"]

_LINE_TOKENS = 40  # the shortest excerpt of one memory that still reads as a sentence

# Tier 3 LLM signature: (memories, max_tokens) -> summary string
LLMFunc = Callable[[list[Memory], int], str]


def format_kv(extracted: dict[str, str]) -> str:
    """Format a key-value dict as ``key=value, key=value``."""
    return ", ".join(f"{k}={v}" for k, v in extracted.items())


@dataclass
class DecodeOutput:
    """Result of decoding.

    Attributes:
        text: Natural language output.
        tier: Tier used (1/2/3).
        llm_used: Whether an LLM was actually called in Tier 3.
    """

    text: str
    tier: int
    llm_used: bool = False


class AuditVocab:
    """Value dictionary (cleanup memory) that unbind-probe results are matched against.

    Args:
        embedder: Embedder for value phrases.
    """

    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self._entries: dict[str, np.ndarray] = {}

    def add(self, text: str) -> None:
        """Add a single value phrase to the dictionary."""
        text = text.strip()
        if text and text not in self._entries:
            self._entries[text] = vsa.normalize(self.embedder.embed(text))

    def add_from_memories(self, memories: list[Memory]) -> None:
        """Fill the dictionary with the values extractable from the memories' audit_text."""
        for m in memories:
            for _key, value in extract_kv(m.audit_text):
                self.add(value)

    def nearest(self, probe: np.ndarray, threshold: float) -> tuple[str, float] | None:
        """Return the entry nearest to the probe (None if below threshold)."""
        best: tuple[str, float] | None = None
        for text, vec in self._entries.items():
            sim = vsa.cosine(probe, vec)
            if sim >= threshold and (best is None or sim > best[1]):
                best = (text, sim)
        return best


class Decoder:
    """3-tier decoder.

    Args:
        codebook: Key scent dictionary.
        embedder: Embedder for building the value dictionary.
        top_keys: Keys to probe in Tier 2.
        tier1_audit_max_len: Longest line shown for one memory (default 150 characters).
        tier2_threshold: Probe match threshold. A stored fact carries at most
            ``0.4 / sqrt(0.6² + 0.4²) ≈ 0.55`` of a scent and unrelated keys land near 0, so this
            must sit well below 0.55 (default 0.25).
        tier3_max_tokens: Token cap for Tier 3 (default 80, see ``excerpt``).
        llm: Tier 3 LLM function (a non-LLM excerpt is used if absent).
    """

    def __init__(
        self,
        codebook: Codebook,
        embedder: Embedder,
        top_keys: list[str] | None = None,
        tier1_audit_max_len: int = 150,
        tier2_threshold: float = 0.25,
        tier3_max_tokens: int = 80,
        llm: LLMFunc | None = None,
    ):
        self.codebook = codebook
        self.embedder = embedder
        self.top_keys = top_keys if top_keys is not None else DEFAULT_TOP_KEYS
        self.tier1_audit_max_len = tier1_audit_max_len
        self.tier2_threshold = tier2_threshold
        self.tier3_max_tokens = tier3_max_tokens
        self.llm = llm
        self.counts: dict[int, int] = {1: 0, 2: 0, 3: 0}
        self.llm_tokens_used = 0
        self.tokens_full = 0  # what passing the full texts would have cost
        self.tokens_out = 0  # what the decoded text actually cost

    @property
    def total_decodes(self) -> int:
        return sum(self.counts.values())

    @property
    def tier3_ratio(self) -> float:
        """Share of decodes that fell through to Tier 3 (0 when nothing was decoded)."""
        total = self.total_decodes
        return self.counts[3] / total if total else 0.0

    def decode(self, result: RecallResult, vocab: AuditVocab | None = None) -> DecodeOutput:
        """Decode a composite scent and its memories into natural language.

        Args:
            result: Recall result.
            vocab: Tier 2 value dictionary (built from the memories if absent).

        Returns:
            ``DecodeOutput``.
        """
        if not result.memories:
            return DecodeOutput(text="", tier=1)
        out = self._decode(result, vocab)
        self.counts[out.tier] += 1
        self.tokens_full += sum(estimate_tokens(m.audit_text) for m in result.memories)
        self.tokens_out += estimate_tokens(out.text)
        return out

    def _decode(self, result: RecallResult, vocab: AuditVocab | None) -> DecodeOutput:
        memories = result.memories

        # ----- Tier 1: every memory already fits on a line -----
        if all(0 < len(m.audit_text) < self.tier1_audit_max_len for m in memories):
            return DecodeOutput(text="\n".join(m.line() for m in memories), tier=1)

        # ----- Tier 2: probe the composite scent with key scents -----
        if vocab is None:
            vocab = AuditVocab(self.embedder)
            vocab.add_from_memories(memories)
        facts: dict[str, str] = {}
        for key in self.top_keys:
            if key in self.codebook:
                probe = vsa.unbind(result.composite, self.codebook[key])
                match = vocab.nearest(probe, self.tier2_threshold)
                if match:
                    facts[key.removeprefix("K_")] = match[0]
        if len(facts) >= 2:
            # Facts alone lose what the memories were about, so the excerpt goes with them.
            return DecodeOutput(
                text=f"{format_kv(facts)}\n{self.excerpt(memories)}".rstrip(), tier=2
            )

        # ----- Tier 3: LLM if injected, otherwise an excerpt -----
        if self.llm is not None:
            text = self.llm(memories, self.tier3_max_tokens)
            self.llm_tokens_used += estimate_tokens(text)
            return DecodeOutput(text=text, tier=3, llm_used=True)
        return DecodeOutput(text=self.excerpt(memories), tier=3)

    def stats(self) -> dict[str, float | int]:
        """Decoding stats: per-tier counts, Tier 3 ratio, and estimated token savings."""
        return {
            "tier1": self.counts[1],
            "tier2": self.counts[2],
            "tier3": self.counts[3],
            "total": self.total_decodes,
            "tier3_ratio": round(self.tier3_ratio, 4),
            "llm_tokens_used": self.llm_tokens_used,
            "tokens_out": self.tokens_out,
            "tokens_saved": max(0, self.tokens_full - self.tokens_out),
        }

    def excerpt(self, memories: list[Memory]) -> str:
        """One line per memory, each cut to an equal share of the token budget.

        The budget is the Tier 3 cap, raised when needed so that every memory still gets a line
        worth reading.
        """
        share = max(self.tier3_max_tokens // max(1, len(memories)), _LINE_TOKENS)
        return "\n".join(filter(None, (self._fit(m, share) for m in memories)))

    def _fit(self, memory: Memory, max_tokens: int) -> str:
        line = memory.line(self.tier1_audit_max_len)
        while (cost := estimate_tokens(line)) > max_tokens:
            line = clip(line, max(1, min(len(line) - 1, len(line) * max_tokens // cost)))
        return line
