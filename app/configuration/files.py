"""Atomic JSON persistence shared by the model and prompt registries."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


def write_json(path: str | Path, value: Any) -> None:
    """Write UTF-8 JSON atomically, retaining the old file on write failure."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(value, ensure_ascii=False, indent=2))
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
