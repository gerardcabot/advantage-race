from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from advantage_race.acquisition import (
    LFS_MEDIA_BASE,
    REPO_RAW_BASE,
    ChecksumError,
    acquire_games,
    list_game_ids,
    parse_lfs_pointer,
)
from advantage_race.paths import GamePaths
from tests.conftest import pointer_text

GAME = 7


class FakeTransport:
    def __init__(self, tracking: bytes, pointer: str, corrupt: bool = False) -> None:
        self.tracking = tracking
        self.pointer = pointer
        self.corrupt = corrupt
        self.downloads: list[str] = []
        self.reads: list[str] = []

    def read_bytes(self, url: str) -> bytes:
        self.reads.append(url)
        if url.endswith("tracking_data.jsonl.gz"):
            return self.pointer.encode()
        if url.endswith("matches.json"):
            return json.dumps([{"id": 5}, {"id": 3}]).encode()
        return b"{}"

    def download(self, url: str, destination: Path) -> None:
        self.downloads.append(url)
        destination.write_bytes(b"corrupt" if self.corrupt else self.tracking)


@pytest.fixture
def tracking_bytes() -> bytes:
    return gzip.compress(b'{"frameIdx": 0}\n')


def test_parse_lfs_pointer_reads_oid_and_size() -> None:
    pointer = parse_lfs_pointer(pointer_text(b"abc"))
    assert pointer.size == 3
    assert len(pointer.oid) == 64


def test_parse_lfs_pointer_rejects_other_text() -> None:
    with pytest.raises(ValueError):
        parse_lfs_pointer("hello")


def test_list_game_ids_sorted(tmp_path: Path, tracking_bytes: bytes) -> None:
    transport = FakeTransport(tracking_bytes, pointer_text(tracking_bytes))
    assert list_game_ids(transport) == [3, 5]
    assert transport.reads == [f"{REPO_RAW_BASE}/data/matches.json"]


def test_download_verifies_and_is_idempotent(tmp_path: Path, tracking_bytes: bytes) -> None:
    transport = FakeTransport(tracking_bytes, pointer_text(tracking_bytes))
    acquired = acquire_games([GAME], tmp_path, transport=transport)
    assert acquired[GAME].tracking.read_bytes() == tracking_bytes
    assert transport.downloads == [f"{LFS_MEDIA_BASE}/data/matches/{GAME}/{GAME}_tracking_data.jsonl.gz"]
    acquire_games([GAME], tmp_path, transport=transport)
    assert len(transport.downloads) == 1


def test_checksum_mismatch_raises_and_leaves_no_file(tmp_path: Path, tracking_bytes: bytes) -> None:
    transport = FakeTransport(tracking_bytes, pointer_text(tracking_bytes), corrupt=True)
    with pytest.raises(ChecksumError):
        acquire_games([GAME], tmp_path, transport=transport)
    paths = GamePaths(tmp_path, GAME)
    assert not paths.tracking.exists()
    assert not paths.tracking.with_suffix(".gz.part").exists()


def test_seed_dir_avoids_download(tmp_path: Path, tracking_bytes: bytes) -> None:
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / f"{GAME}.jsonl.gz").write_bytes(tracking_bytes)
    transport = FakeTransport(tracking_bytes, pointer_text(tracking_bytes))
    acquired = acquire_games([GAME], tmp_path / "cache", seed_dir=seed, transport=transport)
    assert transport.downloads == []
    assert acquired[GAME].tracking.read_bytes() == tracking_bytes


def test_bad_seed_falls_back_to_download(tmp_path: Path, tracking_bytes: bytes) -> None:
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / f"{GAME}.jsonl.gz").write_bytes(b"wrong")
    transport = FakeTransport(tracking_bytes, pointer_text(tracking_bytes))
    acquire_games([GAME], tmp_path / "cache", seed_dir=seed, transport=transport)
    assert len(transport.downloads) == 1


def test_clone_dir_supplies_small_files_and_pointer(tmp_path: Path, tracking_bytes: bytes) -> None:
    clone = tmp_path / "clone"
    match_dir = clone / "data" / "matches" / str(GAME)
    match_dir.mkdir(parents=True)
    (match_dir / f"{GAME}_dynamic_events.json").write_text('{"shots": []}')
    (match_dir / f"{GAME}_game_data.json").write_text("{}")
    (match_dir / f"{GAME}_tracking_data.jsonl.gz").write_text(pointer_text(tracking_bytes))
    transport = FakeTransport(tracking_bytes, "unused")
    acquired = acquire_games([GAME], tmp_path / "cache", clone_dir=clone, transport=transport)
    assert acquired[GAME].events.read_text() == '{"shots": []}'
    assert transport.reads == []
    assert acquired[GAME].tracking.read_bytes() == tracking_bytes


def test_clone_dir_with_real_tracking_file_uses_remote_pointer(tmp_path: Path, tracking_bytes: bytes) -> None:
    clone = tmp_path / "clone"
    match_dir = clone / "data" / "matches" / str(GAME)
    match_dir.mkdir(parents=True)
    for name in ("dynamic_events.json", "game_data.json"):
        (match_dir / f"{GAME}_{name}").write_text("{}")
    (match_dir / f"{GAME}_tracking_data.jsonl.gz").write_bytes(tracking_bytes)
    transport = FakeTransport(tracking_bytes, pointer_text(tracking_bytes))
    acquire_games([GAME], tmp_path / "cache", clone_dir=clone, transport=transport)
    assert len(transport.reads) == 1
