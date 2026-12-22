"""Token usage estimate. Design doc §7.3 (exposed in ``lkhu status``).

A lightweight estimate, not an exact tokenizer. Its job is to show how much natural language the
decoder kept out of the context window.
"""

from __future__ import annotations

__all__ = ["estimate_tokens"]


def estimate_tokens(text: str) -> int:
    """Estimate the token count of a string.

    ASCII runs at about 4 characters per token. Other scripts (Hangul, CJK, …) are counted at one
    token per character, since the 4-character rule badly undercounts them.
    """
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ch.isascii())
    return max(1, ascii_chars // 4 + (len(text) - ascii_chars), len(text.split()))
