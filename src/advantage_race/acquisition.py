from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypeVar

from advantage_race.aliases import parse_player_aliases
from advantage_race.io_utils import part_path, write_bytes_atomic, write_text_atomic
from advantage_race.paths import GamePaths

DATASET_REPO = "SkillCorner/opendata-basketball"
DATASET_COMMIT = "4bbed2e35e8fdd2cf083e8c8b280b3e5381a2c66"
REPO_RAW_BASE = f"https://raw.githubusercontent.com/{DATASET_REPO}/{DATASET_COMMIT}"
LFS_MEDIA_BASE = f"https://media.githubusercontent.com/media/{DATASET_REPO}/{DATASET_COMMIT}"
MATCHES_INDEX = "data/matches.json"
ALIASES_FILE = "data/player_id_aliases.csv"
HASH_CHUNK_BYTES = 1 << 20
LFS_SPEC_HEADER = b"version https://git-lfs.github.com/spec/v1"
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BACKOFF_S = 2.0
RETRYABLE_HTTP_STATUS = frozenset({429, 500, 502, 503, 504})

_POINTER_OID = re.compile(r"^oid sha256:([0-9a-f]{64})$", re.MULTILINE)
_POINTER_SIZE = re.compile(r"^size (\d+)$", re.MULTILINE)

T = TypeVar("T")


class ChecksumError(RuntimeError):
    pass


class DownloadError(RuntimeError):
    pass


class CommitMismatchError(RuntimeError):
    pass


@dataclass(frozen=True)
class LfsPointer:
    oid: str
    size: int


@dataclass(frozen=True)
class NetworkPolicy:
    timeout_s: float = DEFAULT_TIMEOUT_S
    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    backoff_s: float = DEFAULT_BACKOFF_S


def parse_lfs_pointer(text: str) -> LfsPointer:
    oid = _POINTER_OID.search(text)
    size = _POINTER_SIZE.search(text)
    if oid is None or size is None:
        raise ValueError("not a git-lfs pointer file")
    return LfsPointer(oid=oid.group(1), size=int(size.group(1)))


def is_lfs_pointer_file(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as handle:
        return handle.read(len(LFS_SPEC_HEADER)) == LFS_SPEC_HEADER


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def matches_pointer(path: Path, pointer: LfsPointer) -> bool:
    return path.is_file() and path.stat().st_size == pointer.size and sha256_of(path) == pointer.oid


def _marker_for(path: Path, pointer: LfsPointer) -> dict[str, object]:
    return {"oid": pointer.oid, "size": pointer.size, "mtime_ns": path.stat().st_mtime_ns}


def _read_marker(marker_path: Path) -> object:
    try:
        return json.loads(marker_path.read_text())
    except (OSError, ValueError):
        return None


def is_verified(paths: GamePaths, pointer: LfsPointer) -> bool:
    tracking = paths.tracking
    if not tracking.is_file() or tracking.stat().st_size != pointer.size:
        return False
    if _read_marker(paths.tracking_verified) == _marker_for(tracking, pointer):
        return True
    if sha256_of(tracking) != pointer.oid:
        return False
    record_verified(paths, pointer)
    return True


def record_verified(paths: GamePaths, pointer: LfsPointer) -> None:
    write_text_atomic(paths.tracking_verified, json.dumps(_marker_for(paths.tracking, pointer)))


class Transport(Protocol):
    def read_bytes(self, url: str) -> bytes: ...

    def download(self, url: str, destination: Path) -> None: ...


class HttpTransport:
    def __init__(
        self,
        policy: NetworkPolicy | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.policy = policy or NetworkPolicy()
        self.sleep = sleep

    def _attempt(self, operation: Callable[[], T], url: str) -> T:
        last_error: Exception | None = None
        for attempt in range(1, self.policy.max_attempts + 1):
            try:
                return operation()
            except urllib.error.HTTPError as error:
                if error.code not in RETRYABLE_HTTP_STATUS:
                    raise
                last_error = error
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                last_error = error
            if attempt < self.policy.max_attempts:
                self.sleep(self.policy.backoff_s * 2 ** (attempt - 1))
        raise DownloadError(f"{url}: failed after {self.policy.max_attempts} attempts") from last_error

    def read_bytes(self, url: str) -> bytes:
        def operation() -> bytes:
            with urllib.request.urlopen(url, timeout=self.policy.timeout_s) as response:
                data: bytes = response.read()
            return data

        return self._attempt(operation, url)

    def download(self, url: str, destination: Path) -> None:
        def operation() -> None:
            with urllib.request.urlopen(url, timeout=self.policy.timeout_s) as response, destination.open("wb") as handle:
                shutil.copyfileobj(response, handle, HASH_CHUNK_BYTES)

        self._attempt(operation, url)


def verify_clone_commit(clone_dir: Path) -> None:
    if not (clone_dir / ".git").exists():
        return
    result = subprocess.run(
        ["git", "-C", str(clone_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    head = result.stdout.strip()
    if head != DATASET_COMMIT:
        raise CommitMismatchError(f"clone {clone_dir} is at {head}, pipeline is pinned to {DATASET_COMMIT}")


def _parse_json(data: bytes, label: str) -> None:
    try:
        json.loads(data)
    except ValueError as error:
        raise ValueError(f"{label}: content is not valid JSON") from error


def list_game_ids(transport: Transport | None = None, clone_dir: Path | None = None) -> list[int]:
    if clone_dir is not None:
        raw = (clone_dir / MATCHES_INDEX).read_bytes()
    else:
        raw = (transport or HttpTransport()).read_bytes(f"{REPO_RAW_BASE}/{MATCHES_INDEX}")
    _parse_json(raw, MATCHES_INDEX)
    return sorted(int(match["id"]) for match in json.loads(raw))


def _match_file_name(game_id: int, suffix: str) -> str:
    return f"{game_id}_{suffix}"


def _repo_match_path(game_id: int, suffix: str) -> str:
    return f"data/matches/{game_id}/{_match_file_name(game_id, suffix)}"


def _source_bytes(relative: str, clone_dir: Path | None, transport: Transport) -> bytes:
    if clone_dir is not None:
        return (clone_dir / relative).read_bytes()
    return transport.read_bytes(f"{REPO_RAW_BASE}/{relative}")


def _is_valid_json_file(path: Path) -> bool:
    try:
        json.loads(path.read_bytes())
    except (OSError, ValueError):
        return False
    return True


def _fetch_small_file(
    game_id: int,
    suffix: str,
    destination: Path,
    clone_dir: Path | None,
    transport: Transport,
) -> None:
    if _is_valid_json_file(destination):
        return
    relative = _repo_match_path(game_id, suffix)
    data = _source_bytes(relative, clone_dir, transport)
    _parse_json(data, relative)
    write_bytes_atomic(destination, data)


def _fetch_aliases(paths: GamePaths, clone_dir: Path | None, transport: Transport) -> None:
    if paths.aliases.is_file():
        try:
            parse_player_aliases(paths.aliases.read_text())
            return
        except ValueError:
            pass
    data = _source_bytes(ALIASES_FILE, clone_dir, transport)
    parse_player_aliases(data.decode())
    write_bytes_atomic(paths.aliases, data)


def _read_pointer(game_id: int, paths: GamePaths, clone_dir: Path | None, transport: Transport) -> LfsPointer:
    if paths.tracking_pointer.is_file():
        try:
            return parse_lfs_pointer(paths.tracking_pointer.read_text())
        except ValueError:
            pass
    relative = _repo_match_path(game_id, "tracking_data.jsonl.gz")
    text: str | None = None
    if clone_dir is not None and is_lfs_pointer_file(clone_dir / relative):
        text = (clone_dir / relative).read_text()
    if text is None:
        text = transport.read_bytes(f"{REPO_RAW_BASE}/{relative}").decode()
    pointer = parse_lfs_pointer(text)
    write_text_atomic(paths.tracking_pointer, text)
    return pointer


def _seed_candidates(seed_dir: Path, game_id: int) -> list[Path]:
    return [
        seed_dir / f"{game_id}.jsonl.gz",
        seed_dir / _match_file_name(game_id, "tracking_data.jsonl.gz"),
    ]


def _link_or_copy(source: Path, destination: Path) -> None:
    destination.unlink(missing_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        partial = part_path(destination)
        shutil.copyfile(source, partial)
        partial.replace(destination)


def _local_sources(game_id: int, clone_dir: Path | None, seed_dir: Path | None) -> list[Path]:
    sources: list[Path] = []
    if seed_dir is not None:
        sources.extend(_seed_candidates(seed_dir, game_id))
    if clone_dir is not None:
        sources.append(clone_dir / _repo_match_path(game_id, "tracking_data.jsonl.gz"))
    return sources


def _fetch_tracking(
    game_id: int,
    paths: GamePaths,
    pointer: LfsPointer,
    clone_dir: Path | None,
    seed_dir: Path | None,
    transport: Transport,
) -> None:
    if is_verified(paths, pointer):
        return
    paths.tracking.parent.mkdir(parents=True, exist_ok=True)
    for candidate in _local_sources(game_id, clone_dir, seed_dir):
        if candidate.is_file() and matches_pointer(candidate, pointer):
            _link_or_copy(candidate, paths.tracking)
            record_verified(paths, pointer)
            return
    partial = part_path(paths.tracking)
    transport.download(f"{LFS_MEDIA_BASE}/{_repo_match_path(game_id, 'tracking_data.jsonl.gz')}", partial)
    if not matches_pointer(partial, pointer):
        partial.unlink(missing_ok=True)
        raise ChecksumError(f"game {game_id}: downloaded tracking does not match LFS pointer oid {pointer.oid}")
    partial.replace(paths.tracking)
    record_verified(paths, pointer)


def acquire_games(
    game_ids: Sequence[int],
    cache_dir: Path,
    clone_dir: Path | None = None,
    seed_dir: Path | None = None,
    transport: Transport | None = None,
) -> dict[int, GamePaths]:
    active_transport = transport or HttpTransport()
    if clone_dir is not None:
        verify_clone_commit(clone_dir)
    acquired: dict[int, GamePaths] = {}
    for game_id in game_ids:
        paths = GamePaths(cache_dir, game_id)
        _fetch_aliases(paths, clone_dir, active_transport)
        _fetch_small_file(game_id, "dynamic_events.json", paths.events, clone_dir, active_transport)
        _fetch_small_file(game_id, "game_data.json", paths.game_data, clone_dir, active_transport)
        pointer = _read_pointer(game_id, paths, clone_dir, active_transport)
        _fetch_tracking(game_id, paths, pointer, clone_dir, seed_dir, active_transport)
        acquired[game_id] = paths
    return acquired
