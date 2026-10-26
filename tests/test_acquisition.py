from __future__ import annotations

import email.message
import gzip
import http.client
import io
import json
import subprocess
import urllib.error
from datetime import UTC, datetime
from pathlib import Path

import pytest

from advantage_race import acquisition
from advantage_race.acquisition import (
    ALIASES_FILE,
    DATASET_COMMIT,
    LFS_MEDIA_BASE,
    REPO_RAW_BASE,
    ChecksumError,
    CloneDirtyError,
    CommitMismatchError,
    DownloadError,
    GitUnavailableError,
    HttpTransport,
    NetworkPolicy,
    RetryPolicy,
    acquire_games,
    list_game_ids,
    parse_lfs_pointer,
    parse_retry_after,
    verify_clone_commit,
)
from advantage_race.io_utils import part_path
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
    assert not list(paths.raw_dir.glob("*.part"))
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
    assert not list(GamePaths(tmp_path, GAME).raw_dir.glob("*.part"))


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


def init_git_clone(path: Path) -> None:
    path.mkdir()
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    (path / "data").mkdir()
    (path / "data" / "file.json").write_text("{}")
    subprocess.run(["git", "-C", str(path), "add", "."], check=True)
    subprocess.run(["git", "-C", str(path), *identity, "commit", "-q", "-m", "x"], check=True)


def test_clone_with_modified_data_files_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clone = tmp_path / "git_clone"
    init_git_clone(clone)
    head = subprocess.run(["git", "-C", str(clone), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    monkeypatch.setattr(acquisition, "DATASET_COMMIT", head)
    verify_clone_commit(clone)
    (clone / "data" / "file.json").write_text('{"edited": true}')
    with pytest.raises(CloneDirtyError):
        verify_clone_commit(clone)


def test_clone_check_reports_missing_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / ".git").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "no_such_bin"))
    with pytest.raises(GitUnavailableError, match="git executable not found"):
        verify_clone_commit(tmp_path)


def test_stale_part_files_are_removed_and_part_names_are_unique(tmp_path: Path, tracking_bytes: bytes) -> None:
    paths = GamePaths(tmp_path, GAME)
    paths.raw_dir.mkdir(parents=True)
    stale = paths.raw_dir / f"{GAME}_tracking_data.jsonl.gz.1.deadbeef.part"
    stale.write_bytes(b"x")
    transport = FakeTransport(tracking_bytes, pointer_text(tracking_bytes))
    acquire_games([GAME], tmp_path, transport=transport)
    assert not stale.exists()
    assert part_path(paths.tracking) != part_path(paths.tracking)


def test_copy_from_local_source_creates_independent_file(tmp_path: Path, tracking_bytes: bytes) -> None:
    seed = tmp_path / "seed"
    seed.mkdir()
    source = seed / f"{GAME}.jsonl.gz"
    source.write_bytes(tracking_bytes)
    transport = FakeTransport(tracking_bytes, pointer_text(tracking_bytes))
    acquired = acquire_games([GAME], tmp_path / "cache", seed_dir=seed, transport=transport)
    assert not acquired[GAME].tracking.samefile(source)
    assert not list(acquired[GAME].raw_dir.glob("*.part"))


class FlakyResponse(io.BytesIO):
    def __enter__(self) -> FlakyResponse:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def patch_urlopen(monkeypatch: pytest.MonkeyPatch, outcomes: list[Exception | bytes]) -> list[float | None]:
    timeouts: list[float | None] = []

    def fake(url: str, timeout: float | None = None) -> FlakyResponse:
        timeouts.append(timeout)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return FlakyResponse(outcome)

    monkeypatch.setattr(acquisition.urllib.request, "urlopen", fake)
    return timeouts


def http_error(code: int, retry_after: str | None = None) -> urllib.error.HTTPError:
    headers = email.message.Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError("https://example.invalid/x", code, "status", headers, None)


def test_http_transport_retries_transient_errors_with_constant_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    timeouts = patch_urlopen(monkeypatch, [urllib.error.URLError("reset"), TimeoutError(), b"ok"])
    sleeps: list[float] = []
    transport = HttpTransport(NetworkPolicy(timeout_s=5.0, retry=RetryPolicy(max_attempts=3, backoff_s=1.5)), sleep=sleeps.append)
    assert transport.read_bytes("https://example.invalid/x") == b"ok"
    assert timeouts == [5.0, 5.0, 5.0]
    assert sleeps == [1.5, 1.5]


def test_http_transport_defaults_to_single_attempt_without_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    timeouts = patch_urlopen(monkeypatch, [urllib.error.URLError("down"), b"never"])
    with pytest.raises(DownloadError):
        HttpTransport(sleep=lambda seconds: pytest.fail("slept")).read_bytes("https://example.invalid/x")
    assert timeouts == [None]


def test_http_transport_gives_up_after_max_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_urlopen(monkeypatch, [urllib.error.URLError("down")] * 2)
    transport = HttpTransport(NetworkPolicy(retry=RetryPolicy(2, 0.0)), sleep=lambda seconds: None)
    with pytest.raises(DownloadError):
        transport.read_bytes("https://example.invalid/x")


def test_http_transport_retries_incomplete_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_urlopen(monkeypatch, [http.client.IncompleteRead(b"par"), http.client.BadStatusLine("x"), b"ok"])
    transport = HttpTransport(NetworkPolicy(retry=RetryPolicy(3, 0.0)), sleep=lambda seconds: None)
    assert transport.read_bytes("https://example.invalid/x") == b"ok"


@pytest.mark.parametrize("code", [429, 503])
def test_http_transport_honours_retry_after_seconds(monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    patch_urlopen(monkeypatch, [http_error(code, "120"), b"ok"])
    sleeps: list[float] = []
    transport = HttpTransport(NetworkPolicy(retry=RetryPolicy(2, 1.0)), sleep=sleeps.append)
    assert transport.read_bytes("https://example.invalid/x") == b"ok"
    assert sleeps == [120.0]


def test_http_transport_falls_back_to_backoff_without_retry_after(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_urlopen(monkeypatch, [http_error(503), http_error(408, "99"), b"ok"])
    sleeps: list[float] = []
    transport = HttpTransport(NetworkPolicy(retry=RetryPolicy(3, 1.0)), sleep=sleeps.append)
    assert transport.read_bytes("https://example.invalid/x") == b"ok"
    assert sleeps == [1.0, 1.0]


@pytest.mark.parametrize("code", [404, 500, 502, 504])
def test_http_transport_does_not_retry_other_statuses(monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    outcomes: list[Exception | bytes] = [http_error(code), b"never"]
    patch_urlopen(monkeypatch, outcomes)
    with pytest.raises(urllib.error.HTTPError):
        HttpTransport(NetworkPolicy(retry=RetryPolicy(3, 0.0)), sleep=lambda seconds: None).read_bytes("https://example.invalid/x")
    assert outcomes == [b"never"]


def test_parse_retry_after_accepts_seconds_and_http_date() -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    assert parse_retry_after("120", now) == 120.0
    assert parse_retry_after("Thu, 01 Jan 2026 00:02:00 GMT", now) == 120.0
    assert parse_retry_after("Wed, 31 Dec 2025 23:00:00 GMT", now) == 0.0
    assert parse_retry_after("soon", now) is None
    assert parse_retry_after("-5", now) is None


def test_retry_policy_rejects_nonsense() -> None:
    with pytest.raises(ValueError):
        RetryPolicy(0, 1.0)
