from __future__ import annotations

import gzip
import io
import json
import subprocess
import urllib.error
from pathlib import Path

import pytest

from advantage_race import acquisition
from advantage_race.acquisition import (
    ALIASES_FILE,
    DATASET_COMMIT,
    LFS_MEDIA_BASE,
    REPO_RAW_BASE,
    ChecksumError,
    CommitMismatchError,
    DownloadError,
    HttpTransport,
    NetworkPolicy,
    acquire_games,
    list_game_ids,
    parse_lfs_pointer,
    verify_clone_commit,
)
from advantage_race.paths import GamePaths
from tests.conftest import ALIAS_TABLE, pointer_text

GAME = 7


class FakeTransport:
    def __init__(self, tracking: bytes, pointer: str, corrupt: bool = False, events: bytes = b"{}") -> None:
        self.tracking = tracking
        self.pointer = pointer
        self.corrupt = corrupt
        self.events = events
        self.downloads: list[str] = []
        self.reads: list[str] = []

    def read_bytes(self, url: str) -> bytes:
        self.reads.append(url)
        if url.endswith("tracking_data.jsonl.gz"):
            return self.pointer.encode()
        if url.endswith("matches.json"):
            return json.dumps([{"id": 5}, {"id": 3}]).encode()
        if url.endswith(ALIASES_FILE):
            return ALIAS_TABLE.encode()
        if url.endswith("dynamic_events.json"):
            return self.events
        return b"{}"

    def download(self, url: str, destination: Path) -> None:
        self.downloads.append(url)
        destination.write_bytes(b"corrupt" if self.corrupt else self.tracking)


@pytest.fixture
def tracking_bytes() -> bytes:
    return gzip.compress(b'{"frameIdx": 0}\n')


def make_clone(root: Path, tracking_content: bytes | str) -> Path:
    clone = root / "clone"
    match_dir = clone / "data" / "matches" / str(GAME)
    match_dir.mkdir(parents=True)
    (match_dir / f"{GAME}_dynamic_events.json").write_text('{"shots": []}')
    (match_dir / f"{GAME}_game_data.json").write_text("{}")
    (clone / ALIASES_FILE).write_text(ALIAS_TABLE)
    target = match_dir / f"{GAME}_tracking_data.jsonl.gz"
    if isinstance(tracking_content, str):
        target.write_text(tracking_content)
    else:
        target.write_bytes(tracking_content)
    return clone


def test_urls_are_pinned_to_the_dataset_commit() -> None:
    assert len(DATASET_COMMIT) == 40 and set(DATASET_COMMIT) <= set("0123456789abcdef")
    assert REPO_RAW_BASE.endswith(DATASET_COMMIT)
    assert LFS_MEDIA_BASE.endswith(DATASET_COMMIT)


def test_parse_lfs_pointer_reads_oid_and_size() -> None:
    pointer = parse_lfs_pointer(pointer_text(b"abc"))
    assert pointer.size == 3
    assert len(pointer.oid) == 64


def test_parse_lfs_pointer_rejects_other_text() -> None:
    with pytest.raises(ValueError):
        parse_lfs_pointer("hello")


def test_list_game_ids_sorted(tracking_bytes: bytes) -> None:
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
    assert acquired[GAME].aliases.read_text() == ALIAS_TABLE


def test_verified_cache_is_not_rehashed(tmp_path: Path, tracking_bytes: bytes, monkeypatch: pytest.MonkeyPatch) -> None:
    transport = FakeTransport(tracking_bytes, pointer_text(tracking_bytes))
    acquire_games([GAME], tmp_path, transport=transport)
    calls: list[Path] = []
    original = acquisition.sha256_of
    monkeypatch.setattr(acquisition, "sha256_of", lambda path: calls.append(path) or original(path))
    acquire_games([GAME], tmp_path, transport=transport)
    assert calls == []


def test_modified_file_with_same_size_is_rehashed_and_replaced(tmp_path: Path, tracking_bytes: bytes) -> None:
    transport = FakeTransport(tracking_bytes, pointer_text(tracking_bytes))
    acquired = acquire_games([GAME], tmp_path, transport=transport)
    tampered = bytes(len(tracking_bytes))
    acquired[GAME].tracking.write_bytes(tampered)
    acquire_games([GAME], tmp_path, transport=transport)
    assert acquired[GAME].tracking.read_bytes() == tracking_bytes
    assert len(transport.downloads) == 2


def test_size_mismatch_never_hashes(tmp_path: Path, tracking_bytes: bytes, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = GamePaths(tmp_path, GAME)
    paths.tracking.parent.mkdir(parents=True)
    paths.tracking.write_bytes(b"short")
    pointer = parse_lfs_pointer(pointer_text(tracking_bytes))
    monkeypatch.setattr(acquisition, "sha256_of", lambda path: pytest.fail("hashed a file whose size already mismatches"))
    assert not acquisition.is_verified(paths, pointer)


def test_checksum_mismatch_raises_and_leaves_no_file(tmp_path: Path, tracking_bytes: bytes) -> None:
    transport = FakeTransport(tracking_bytes, pointer_text(tracking_bytes), corrupt=True)
    with pytest.raises(ChecksumError):
        acquire_games([GAME], tmp_path, transport=transport)
    paths = GamePaths(tmp_path, GAME)
    assert not paths.tracking.exists()
    assert not paths.tracking.with_suffix(".gz.part").exists()
    assert not paths.tracking_verified.exists()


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
    clone = make_clone(tmp_path, pointer_text(tracking_bytes))
    transport = FakeTransport(tracking_bytes, "unused")
    acquired = acquire_games([GAME], tmp_path / "cache", clone_dir=clone, transport=transport)
    assert acquired[GAME].events.read_text() == '{"shots": []}'
    assert transport.reads == []
    assert acquired[GAME].tracking.read_bytes() == tracking_bytes


def test_clone_real_tracking_file_is_used_without_download(tmp_path: Path, tracking_bytes: bytes) -> None:
    clone = make_clone(tmp_path, tracking_bytes)
    transport = FakeTransport(tracking_bytes, pointer_text(tracking_bytes))
    acquired = acquire_games([GAME], tmp_path / "cache", clone_dir=clone, transport=transport)
    assert transport.downloads == []
    assert len(transport.reads) == 1
    assert acquired[GAME].tracking.read_bytes() == tracking_bytes


def test_clone_real_tracking_file_that_mismatches_pointer_is_downloaded(tmp_path: Path, tracking_bytes: bytes) -> None:
    clone = make_clone(tmp_path, b"stale")
    transport = FakeTransport(tracking_bytes, pointer_text(tracking_bytes))
    acquired = acquire_games([GAME], tmp_path / "cache", clone_dir=clone, transport=transport)
    assert len(transport.downloads) == 1
    assert acquired[GAME].tracking.read_bytes() == tracking_bytes


def test_invalid_json_small_file_is_rejected_and_not_written(tmp_path: Path, tracking_bytes: bytes) -> None:
    transport = FakeTransport(tracking_bytes, pointer_text(tracking_bytes), events=b"<html>rate limited")
    with pytest.raises(ValueError, match="not valid JSON"):
        acquire_games([GAME], tmp_path, transport=transport)
    assert not GamePaths(tmp_path, GAME).events.exists()
    assert not GamePaths(tmp_path, GAME).events.with_suffix(".json.part").exists()


def test_truncated_cached_small_file_is_refetched(tmp_path: Path, tracking_bytes: bytes) -> None:
    transport = FakeTransport(tracking_bytes, pointer_text(tracking_bytes))
    acquired = acquire_games([GAME], tmp_path, transport=transport)
    acquired[GAME].game_data.write_text('{"half')
    acquire_games([GAME], tmp_path, transport=transport)
    assert json.loads(acquired[GAME].game_data.read_text()) == {}


def test_commit_mismatch_in_clone_is_rejected(tmp_path: Path) -> None:
    clone = tmp_path / "git_clone"
    clone.mkdir()
    subprocess.run(["git", "init", "-q", str(clone)], check=True)
    subprocess.run(
        ["git", "-C", str(clone), "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "--allow-empty", "-m", "x"],
        check=True,
    )
    with pytest.raises(CommitMismatchError):
        verify_clone_commit(clone)


class FlakyResponse(io.BytesIO):
    def __enter__(self) -> FlakyResponse:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def patch_urlopen(monkeypatch: pytest.MonkeyPatch, outcomes: list[Exception | bytes]) -> list[float]:
    timeouts: list[float] = []

    def fake(url: str, timeout: float) -> FlakyResponse:
        timeouts.append(timeout)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return FlakyResponse(outcome)

    monkeypatch.setattr(acquisition.urllib.request, "urlopen", fake)
    return timeouts


def test_http_transport_retries_transient_errors_with_exponential_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    timeouts = patch_urlopen(monkeypatch, [urllib.error.URLError("reset"), TimeoutError(), b"ok"])
    sleeps: list[float] = []
    transport = HttpTransport(NetworkPolicy(timeout_s=5.0, max_attempts=3, backoff_s=1.5), sleep=sleeps.append)
    assert transport.read_bytes("https://example.invalid/x") == b"ok"
    assert timeouts == [5.0, 5.0, 5.0]
    assert sleeps == [1.5, 3.0]


def test_http_transport_gives_up_after_max_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_urlopen(monkeypatch, [urllib.error.URLError("down")] * 2)
    transport = HttpTransport(NetworkPolicy(max_attempts=2), sleep=lambda seconds: None)
    with pytest.raises(DownloadError):
        transport.read_bytes("https://example.invalid/x")


def test_http_transport_does_not_retry_client_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    error = urllib.error.HTTPError("https://example.invalid/x", 404, "nf", None, None)
    outcomes: list[Exception | bytes] = [error, b"never"]
    patch_urlopen(monkeypatch, outcomes)
    with pytest.raises(urllib.error.HTTPError):
        HttpTransport(sleep=lambda seconds: None).read_bytes("https://example.invalid/x")
    assert outcomes == [b"never"]
