"""Noise filter — decides what is worth remembering. Pure text rules, zero LLM calls.

Everything here is language-agnostic: there is no per-language keyword list.
"""

from __future__ import annotations

import re

__all__ = ["clean_prompt", "clean_reply", "strip_noise", "is_trivial", "is_noise", "worth_saving"]

_MIN_CHARS = 8  # shorter than this is an acknowledgement, not a memory

# System-injected blocks, never worth remembering.
_SYSTEM_BLOCK_RE = re.compile(
    r"<(system-reminder|task-notification|command-name|command-message|command-args|"
    r"local-command-stdout)>.*?</\1>",
    re.DOTALL,
)
# Memory context injected by lkhu itself (re-saving it would loop).
_LKHU_CONTEXT_RE = re.compile(r"#{1,6}[^\n]*\(lkhu\)\n(?:[-*][^\n]*\n?)*")
_PRIVATE_RE = re.compile(r"<private>.*?</private>", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_URL_ONLY_RE = re.compile(r"^\s*<?https?://\S+>?\s*$")
_WORD_RE = re.compile(r"[^\W\d_]{3,}", re.UNICODE)  # a run of ≥3 letters in any script


def strip_noise(text: str) -> str:
    """Remove private regions, system blocks, and context injected by lkhu."""
    text = _PRIVATE_RE.sub(" ", text)
    text = _SYSTEM_BLOCK_RE.sub(" ", text)
    return _LKHU_CONTEXT_RE.sub(" ", text)


def clean_prompt(text: str) -> str:
    """Clean a user prompt: strip noise and normalize whitespace."""
    return " ".join(strip_noise(text).split())


def clean_reply(text: str) -> str:
    """Clean an assistant reply: like a prompt, but code and tool dumps go too."""
    return " ".join(_CODE_FENCE_RE.sub(" ", strip_noise(text)).split())


def is_trivial(text: str) -> bool:
    """Whether the text is too short to be worth saving."""
    return len(text.strip()) < _MIN_CHARS


def is_noise(text: str) -> bool:
    """Whether the text is structural junk: empty, a bare URL, or mostly symbols.

    Anything containing a real word (≥3 letters in any script) is kept, so symbol-dense but
    meaningful prose is not dropped.
    """
    t = text.strip()
    if not t or _URL_ONLY_RE.match(t):
        return True
    if _WORD_RE.search(t):
        return False
    return sum(1 for ch in t if ch.isalnum()) / len(t) < 0.5


def worth_saving(text: str) -> bool:
    """The save gate: neither trivial nor noise."""
    return not is_trivial(text) and not is_noise(text)
