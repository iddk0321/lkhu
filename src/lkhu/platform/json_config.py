"""Safe editing of JSON config files that belong to another application (Claude)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

__all__ = ["read_json", "write_json"]


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object ({} if the file is absent or empty).

    Raises:
        ValueError: The file is not a JSON object. Callers that write must not swallow this:
            treating a file with a typo as empty would wipe the user's other settings.
    """
    try:
        text = path.read_text("utf-8")
    except FileNotFoundError:
        return {}
    if not text.strip():
        return {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"{path} is not valid JSON ({e}). Fix it first; it was not changed."
        ) from e
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a JSON object. It was not changed.")
    return data


def write_json(path: Path, data: dict[str, Any]) -> None:
    """Write a JSON object atomically."""
    path = path.resolve()  # follow a symlinked config instead of replacing the link
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".lkhu-tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")
    os.replace(tmp, path)
