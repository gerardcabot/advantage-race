from __future__ import annotations

from pathlib import Path

PART_SUFFIX = ".part"


def part_path(destination: Path) -> Path:
    return destination.with_suffix(destination.suffix + PART_SUFFIX)


def write_bytes_atomic(destination: Path, data: bytes) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = part_path(destination)
    partial.write_bytes(data)
    partial.replace(destination)


def write_text_atomic(destination: Path, text: str) -> None:
    write_bytes_atomic(destination, text.encode())
