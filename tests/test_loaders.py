from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from advantage_race.loaders import SCHEMA_VERSION, cache_key, load_events, load_game_data, load_tracking, parse_tracking
from advantage_race.paths import GamePaths
from tests.conftest import (
    AWAY_PLAYERS,
    GAME_ID,
    HOME_PLAYERS,
    frames_for_two_periods,
    game_data,
    pointer_text,
    write_aliases,
    write_jsonl_gz,
)

ALIASED_PLAYER = 999101


def build_paths(tmp_path: Path, frames: list[dict[str, object]]) -> GamePaths:
    paths = GamePaths(tmp_path, GAME_ID)
    write_jsonl_gz(paths.tracking, frames)
    paths.tracking_pointer.write_text(pointer_text(paths.tracking.read_bytes()))
    paths.game_data.write_text(json.dumps(game_data()))
    write_aliases(tmp_path)
    return paths


def test_parse_tracking_long_format(tmp_path: Path, synthetic_frames: list[dict[str, object]]) -> None:
    paths = build_paths(tmp_path, synthetic_frames)
    tracking = parse_tracking(paths.tracking, game_data())
    assert len(tracking.frames) == len(synthetic_frames)
    assert len(tracking.players) == 5 * 4
    assert set(tracking.players["side"].astype(str)) == {"home", "away"}
    assert {"x", "y", "speed", "isDetected", "predError"} <= set(tracking.players.columns)
    assert {"ball_x", "ball_y", "ball_z"} <= set(tracking.frames.columns)


def test_dead_frames_have_no_players_and_nan_ball(tmp_path: Path, synthetic_frames: list[dict[str, object]]) -> None:
    tracking = parse_tracking(build_paths(tmp_path, synthetic_frames).tracking, game_data())
    dead = tracking.frames[tracking.frames["frameIdx"] == 0].iloc[0]
    assert np.isnan(dead["ball_x"]) and np.isnan(dead["shotClock"])
    assert 0 not in set(tracking.players["frameIdx"])


def test_frame_idx_is_preserved_not_row_index(tmp_path: Path, synthetic_frames: list[dict[str, object]]) -> None:
    tracking = parse_tracking(build_paths(tmp_path, synthetic_frames).tracking, game_data())
    assert tracking.frames["frameIdx"].tolist() == [0, 10, 20, 30, 40, 50]
    row = tracking.players[(tracking.players["frameIdx"] == 20) & (tracking.players["playerId"] == 101)].iloc[0]
    assert (row["x"], row["y"]) == (-25.0, -8.0)


def test_load_tracking_writes_and_reuses_parquet(tmp_path: Path, synthetic_frames: list[dict[str, object]]) -> None:
    paths = build_paths(tmp_path, synthetic_frames)
    first = load_tracking(paths)
    assert len(list(paths.parquet_dir.glob("*.parquet"))) == 2
    assert not list(paths.parquet_dir.glob("*.part"))
    paths.tracking.unlink()
    second = load_tracking(paths)
    assert first.players.equals(second.players)
    assert first.frames.equals(second.frames)


def test_cache_key_changes_with_oid_and_game_data() -> None:
    base = cache_key("a" * 64, game_data())
    assert cache_key("b" * 64, game_data()) != base
    other = game_data()
    other["homeTeam"] = {"teamId": 77, "teamName": "H", "players": []}
    assert cache_key("a" * 64, other) != base
    assert f"_v{SCHEMA_VERSION}_" in base


SCHEMAS_BY_VERSION = {
    1: {
        "frames": {
            "frameIdx": "int64",
            "wallClock": "int64",
            "period": "int64",
            "gameClock": "float64",
            "shotClock": "float64",
            "gameClockStopped": "bool",
            "ball_x": "float64",
            "ball_y": "float64",
            "ball_z": "float64",
            "ball_speed": "float64",
            "ball_isDetected": "float64",
            "ball_predError": "float64",
            "n_home": "int8",
            "n_away": "int8",
        },
        "players": {
            "frameIdx": "int32",
            "period": "int8",
            "teamId": "int32",
            "side": "category",
            "playerId": "int64",
            "x": "float64",
            "y": "float64",
            "speed": "float32",
            "isDetected": "bool",
            "predError": "float32",
        },
    },
}


def test_parsed_schema_matches_the_declared_schema_version(tmp_path: Path, synthetic_frames: list[dict[str, object]]) -> None:
    tracking = parse_tracking(build_paths(tmp_path, synthetic_frames).tracking, game_data())
    observed = {
        "frames": {name: str(dtype) for name, dtype in tracking.frames.dtypes.items()},
        "players": {name: str(dtype) for name, dtype in tracking.players.dtypes.items()},
    }
    assert SCHEMAS_BY_VERSION[SCHEMA_VERSION] == observed


def test_stale_part_and_old_key_files_are_removed_after_rebuild(tmp_path: Path, synthetic_frames: list[dict[str, object]]) -> None:
    paths = build_paths(tmp_path, synthetic_frames)
    paths.parquet_dir.mkdir(parents=True)
    leftovers = [
        paths.parquet_dir / "frames_old.parquet",
        paths.parquet_dir / "frames_old.parquet.123.abc.part",
    ]
    for leftover in leftovers:
        leftover.write_bytes(b"x")
    load_tracking(paths)
    assert not any(leftover.exists() for leftover in leftovers)
    assert len(list(paths.parquet_dir.iterdir())) == 2


def test_changed_game_data_does_not_reuse_stale_cache(tmp_path: Path, synthetic_frames: list[dict[str, object]]) -> None:
    paths = build_paths(tmp_path, synthetic_frames)
    load_tracking(paths)
    swapped = game_data()
    swapped["homeTeam"], swapped["awayTeam"] = swapped["awayTeam"], swapped["homeTeam"]
    reloaded = load_tracking(paths, swapped)
    home_rows = reloaded.players[reloaded.players["playerId"].isin(HOME_PLAYERS)]
    assert set(home_rows["side"].astype(str)) == {"home"}
    assert set(home_rows["teamId"]) == {swapped["homeTeam"]["teamId"]}
    assert len(list(paths.parquet_dir.glob("*.parquet"))) == 2


def test_corrupt_parquet_is_detected_and_rebuilt(tmp_path: Path, synthetic_frames: list[dict[str, object]]) -> None:
    paths = build_paths(tmp_path, synthetic_frames)
    first = load_tracking(paths)
    victim = next(paths.parquet_dir.glob("players_*.parquet"))
    victim.write_bytes(b"not a parquet file")
    rebuilt = load_tracking(paths)
    assert rebuilt.players.equals(first.players)
    assert pd.read_parquet(victim).equals(first.players)


def test_load_events_returns_dataframe_per_family(tmp_path: Path) -> None:
    paths = GamePaths(tmp_path, GAME_ID)
    paths.raw_dir.mkdir(parents=True)
    write_aliases(tmp_path)
    paths.events.write_text(json.dumps({"shots": [{"id": "a", "location": [1.0, 2.0]}], "passes": []}))
    events = load_events(paths)
    assert set(events) == {"shots", "passes"}
    assert len(events["shots"]) == 1 and events["passes"].empty


def test_player_aliases_are_canonical_in_events_tracking_and_game_data(tmp_path: Path) -> None:
    frames = [
        {
            **frame,
            "homePlayers": [
                {**player, "playerId": ALIASED_PLAYER if player["playerId"] == HOME_PLAYERS[0] else player["playerId"]}
                for player in frame["homePlayers"]
            ],
        }
        for frame in frames_for_two_periods()
    ]
    paths = build_paths(tmp_path, frames)
    raw_game_data = game_data()
    raw_game_data["homeTeam"]["players"] = [{"playerId": ALIASED_PLAYER}, {"playerId": AWAY_PLAYERS[0]}]
    paths.game_data.write_text(json.dumps(raw_game_data))
    paths.events.write_text(
        json.dumps(
            {
                "shots": [{"id": "a", "shooterId": ALIASED_PLAYER, "passerId": None, "closestDefId": AWAY_PLAYERS[0]}],
                "possessions": [{"id": "p", "offPlayerIds": [ALIASED_PLAYER, HOME_PLAYERS[1]], "defPlayerIds": []}],
            }
        )
    )
    events = load_events(paths)
    assert events["shots"]["shooterId"].tolist() == [HOME_PLAYERS[0]]
    assert events["shots"]["closestDefId"].tolist() == [AWAY_PLAYERS[0]]
    assert events["shots"]["passerId"].isna().all()
    assert events["possessions"]["offPlayerIds"].iloc[0] == [HOME_PLAYERS[0], HOME_PLAYERS[1]]
    tracking = load_tracking(paths)
    assert ALIASED_PLAYER not in set(tracking.players["playerId"])
    assert HOME_PLAYERS[0] in set(tracking.players["playerId"])
    assert [player["playerId"] for player in load_game_data(paths)["homeTeam"]["players"]] == [HOME_PLAYERS[0], AWAY_PLAYERS[0]]


def test_missing_alias_table_is_loud(tmp_path: Path) -> None:
    paths = GamePaths(tmp_path, GAME_ID)
    paths.raw_dir.mkdir(parents=True)
    paths.events.write_text(json.dumps({"shots": []}))
    with pytest.raises(FileNotFoundError):
        load_events(paths)
