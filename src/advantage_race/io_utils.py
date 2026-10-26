from __future__ import annotations

import os
import uuid
from pathlib import Path

PART_SUFFIX = ".part"


def part_path(destination: Path) -> Path:
    return destination.with_name(f"{destination.name}.{os.getpid()}.{uuid.uuid4().hex}{PART_SUFFIX}")


def remove_stale_parts(directory: Path, pattern: str = f"*{PART_SUFFIX}") -> None:
    for stale in directory.glob(pattern):
        if stale.name.endswith(PART_SUFFIX):
            stale.unlink(missing_ok=True)


def write_bytes_atomic(destination: Path, data: bytes) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = part_path(destination)
    partial.write_bytes(data)
    partial.replace(destination)


def write_text_atomic(destination: Path, text: str) -> None:
    write_bytes_atomic(destination, text.encode())
