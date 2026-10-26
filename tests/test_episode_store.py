from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import advantage_race.episode_store as store
from advantage_race.episodes import GameEpisodes, build_game_episodes
from advantage_race.paths import GamePaths
from tests.conftest import game_data, pointer_text
from tests.episode_fixtures import synthetic_context


def prepared_paths(tmp_path: Path) -> GamePaths:
    paths = GamePaths(tmp_path, 1)
    paths.raw_dir.mkdir(parents=True)
    paths.events.write_text("{}")
    paths.tracking_pointer.write_text(pointer_text(b"tracking"))
    return paths


def test_episodes_are_cached_and_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = prepared_paths(tmp_path)
    monkeypatch.setattr(store, "game_context", lambda *_: synthetic_context())
    first = store.load_game_episodes(paths, game_data(), {})
    assert len(first.episodes) == 1

    def fail(*_: object) -> GameEpisodes:
        raise AssertionError("cache was not used")

    monkeypatch.setattr(store, "build_game_episodes", fail)
    second = store.load_game_episodes(paths, game_data(), {})
    assert second.episodes["episode_id"].tolist() == first.episodes["episode_id"].tolist()
    assert pd.Series(second.offsets).equals(pd.Series(first.offsets))
    assert len(second.panel) == len(first.panel)


def test_corrupt_cache_is_rebuilt_and_event_change_changes_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = prepared_paths(tmp_path)
    monkeypatch.setattr(store, "game_context", lambda *_: synthetic_context())
    store.load_game_episodes(paths, game_data(), {})
    key = store.episodes_key(paths, game_data(), "radial")
    paths.episodes("panel", key).write_bytes(b"not parquet")
    calls: list[int] = []

    def counted(context: object) -> GameEpisodes:
        calls.append(1)
        return build_game_episodes(synthetic_context())

    monkeypatch.setattr(store, "build_game_episodes", counted)
    rebuilt = store.load_game_episodes(paths, game_data(), {})
    assert calls == [1] and len(rebuilt.episodes) == 1
    paths.events.write_text('{"changed": []}')
    assert store.episodes_key(paths, game_data(), "radial") != key
    store.load_game_episodes(paths, game_data(), {})
    assert calls == [1, 1]
    assert len(list(paths.episodes_dir.glob("episodes_*.parquet"))) == 1
