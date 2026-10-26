from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from advantage_race.paths import GamePaths

REPO_RAW_BASE = "https://raw.githubusercontent.com/SkillCorner/opendata-basketball/main"
LFS_MEDIA_BASE = "https://media.githubusercontent.com/media/SkillCorner/opendata-basketball/main"
MATCHES_INDEX = "data/matches.json"
HASH_CHUNK_BYTES = 1 << 20
LFS_SPEC_HEADER = b"version https://git-lfs.github.com/spec/v1"

_POINTER_OID = re.compile(r"^oid sha256:([0-9a-f]{64})$", re.MULTILINE)
_POINTER_SIZE = re.compile(r"^size (\d+)$", re.MULTILINE)


class ChecksumError(RuntimeError):
    pass


@dataclass(frozen=True)
class LfsPointer:
    oid: str
    size: int


def parse_lfs_pointer(text: str) -> LfsPointer:
    oid = _POINTER_OID.search(text)
    size = _POINTER_SIZE.search(text)
    if oid is None or size is None:
        raise ValueError("not a git-lfs pointer file")
    return LfsPointer(oid=oid.group(1), size=int(size.group(1)))


def is_lfs_pointer_file(path: Path) -> bool:
    with path.open("rb") as handle:
        return handle.read(len(LFS_SPEC_HEADER)) == LFS_SPEC_HEADER


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def matches_pointer(path: Path, pointer: LfsPointer) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == pointer.size
        and sha256_of(path) == pointer.oid
    )


class Transport(Protocol):
    def read_bytes(self, url: str) -> bytes: ...

    def download(self, url: str, destination: Path) -> None: ...


class HttpTransport:
    def read_bytes(self, url: str) -> bytes:
        with urllib.request.urlopen(url) as response:
            return response.read()

    def download(self, url: str, destination: Path) -> None:
        with urllib.request.urlopen(url) as response, destination.open("wb") as handle:
            shutil.copyfileobj(response, handle, HASH_CHUNK_BYTES)


def list_game_ids(transport: Transport | None = None, clone_dir: Path | None = None) -> list[int]:
    if clone_dir is not None:
        raw = (clone_dir / MATCHES_INDEX).read_bytes()
    else:
        raw = (transport or HttpTransport()).read_bytes(f"{REPO_RAW_BASE}/{MATCHES_INDEX}")
    return sorted(int(match["id"]) for match in json.loads(raw))


def _match_file_name(game_id: int, suffix: str) -> str:
    return f"{game_id}_{suffix}"


def _repo_match_path(game_id: int, suffix: str) -> str:
    return f"data/matches/{game_id}/{_match_file_name(game_id, suffix)}"


def _fetch_small_file(
    game_id: int,
    suffix: str,
    destination: Path,
    clone_dir: Path | None,
    transport: Transport,
) -> None:
    if destination.is_file() and destination.stat().st_size > 0:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    relative = _repo_match_path(game_id, suffix)
    if clone_dir is not None:
        shutil.copyfile(clone_dir / relative, destination)
    else:
        destination.write_bytes(transport.read_bytes(f"{REPO_RAW_BASE}/{relative}"))


def _read_pointer(
    game_id: int, paths: GamePaths, clone_dir: Path | None, transport: Transport
) -> LfsPointer:
    if paths.tracking_pointer.is_file():
        return parse_lfs_pointer(paths.tracking_pointer.read_text())
    relative = _repo_match_path(game_id, "tracking_data.jsonl.gz")
    text: str | None = None
    if clone_dir is not None:
        candidate = clone_dir / relative
        if is_lfs_pointer_file(candidate):
            text = candidate.read_text()
    if text is None:
        text = transport.read_bytes(f"{REPO_RAW_BASE}/{relative}").decode()
    pointer = parse_lfs_pointer(text)
    paths.tracking_pointer.parent.mkdir(parents=True, exist_ok=True)
    paths.tracking_pointer.write_text(text)
    return pointer


def _seed_candidates(seed_dir: Path, game_id: int) -> list[Path]:
    return [
        seed_dir / f"{game_id}.jsonl.gz",
        seed_dir / _match_file_name(game_id, "tracking_data.jsonl.gz"),
    ]


def _link_or_copy(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        partial = destination.with_suffix(destination.suffix + ".part")
        shutil.copyfile(source, partial)
        partial.replace(destination)


def _fetch_tracking(
    game_id: int,
    paths: GamePaths,
    pointer: LfsPointer,
    seed_dir: Path | None,
    transport: Transport,
) -> None:
    if matches_pointer(paths.tracking, pointer):
        return
    paths.tracking.parent.mkdir(parents=True, exist_ok=True)
    if seed_dir is not None:
        for candidate in _seed_candidates(seed_dir, game_id):
            if matches_pointer(candidate, pointer):
                _link_or_copy(candidate, paths.tracking)
                return
    partial = paths.tracking.with_suffix(paths.tracking.suffix + ".part")
    transport.download(f"{LFS_MEDIA_BASE}/{_repo_match_path(game_id, 'tracking_data.jsonl.gz')}", partial)
    if not matches_pointer(partial, pointer):
        partial.unlink(missing_ok=True)
        raise ChecksumError(
            f"game {game_id}: downloaded tracking does not match LFS pointer oid {pointer.oid}"
        )
    partial.replace(paths.tracking)


def acquire_games(
    game_ids: Sequence[int],
    cache_dir: Path,
    clone_dir: Path | None = None,
    seed_dir: Path | None = None,
    transport: Transport | None = None,
) -> dict[int, GamePaths]:
    active_transport = transport or HttpTransport()
    acquired: dict[int, GamePaths] = {}
    for game_id in game_ids:
        paths = GamePaths(cache_dir, game_id)
        _fetch_small_file(game_id, "dynamic_events.json", paths.events, clone_dir, active_transport)
        _fetch_small_file(game_id, "game_data.json", paths.game_data, clone_dir, active_transport)
        pointer = _read_pointer(game_id, paths, clone_dir, active_transport)
        _fetch_tracking(game_id, paths, pointer, seed_dir, active_transport)
        acquired[game_id] = paths
    return acquired
