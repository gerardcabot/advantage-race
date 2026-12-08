from __future__ import annotations

import os
import time
from pathlib import Path


def finish(markers: str, name: str, seconds: float) -> dict[str, object]:
    time.sleep(seconds)
    Path(markers, name).write_text(name)
    return {"name": name}


def crash(markers: str, name: str, seconds: float) -> dict[str, object]:
    time.sleep(seconds)
    raise RuntimeError(f"task {name} crashed")


def process(name: str) -> dict[str, object]:
    return {"name": name, "pid": os.getpid()}


def string_hash(name: str) -> dict[str, object]:
    return {"name": name, "hash": hash(name)}
