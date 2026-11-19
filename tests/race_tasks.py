from __future__ import annotations

import time
from pathlib import Path


def finish(markers: str, name: str, seconds: float) -> dict[str, object]:
    time.sleep(seconds)
    Path(markers, name).write_text(name)
    return {"name": name}


def crash(markers: str, name: str, seconds: float) -> dict[str, object]:
    time.sleep(seconds)
    raise RuntimeError(f"task {name} crashed")
