"""Background process launching, with the per-OS differences absorbed. Design doc §5.3."""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Any

__all__ = ["spawn_detached", "user_offset"]

# Windows process creation flags: DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
_WINDOWS_DETACHED = 0x00000008 | 0x00000200


def spawn_detached(args: list[str], log_path: str | None = None) -> None:
    """Run ``python -m lkhu <args>`` in the background, outliving this process.

    Args:
        args: Arguments for the lkhu CLI.
        log_path: File that receives stdout/stderr (discarded if None).
    """
    kwargs: dict[str, Any] = {"stdin": subprocess.DEVNULL}
    if os.name == "posix":
        kwargs["start_new_session"] = True
    else:
        kwargs["creationflags"] = _WINDOWS_DETACHED
    command = [sys.executable, "-m", "lkhu", *args]
    if log_path:
        with open(log_path, "ab") as log:
            subprocess.Popen(command, stdout=log, stderr=log, **kwargs)
    else:
        subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kwargs)


def user_offset() -> int:
    """A small per-user number, so that users sharing a machine get different ports."""
    getuid = getattr(os, "getuid", None)  # absent on Windows
    return int(getuid()) % 100 if getuid else 0
