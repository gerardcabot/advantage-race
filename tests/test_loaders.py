from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from advantage_race.loaders import expand_xy, load_events, load_tracking, parse_tracking
from advantage_race.paths import GamePaths
from tests.conftest import GAME_ID, game_data, pointer_text, write_jsonl_gz


def build_paths(tmp_path: Path, frames: list[dict[str, object]]) -> GamePaths:
    paths = GamePaths(tmp_path, GAME_ID)
    write_jsonl_gz(paths.tracking, frames)
    paths.tracking_pointer.write_text(pointer_text(paths.tracking.read_bytes()))
    paths.game_data.write_text(json.dumps(game_data()))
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
    paths.tracking.unlink()
    second = load_tracking(paths)
    assert first.players.equals(second.players)
    assert first.frames.equals(second.frames)


def test_load_events_returns_dataframe_per_family(tmp_path: Path) -> None:
    paths = GamePaths(tmp_path, GAME_ID)
    paths.raw_dir.mkdir(parents=True)
    paths.events.write_text(json.dumps({"shots": [{"id": "a", "location": [1.0, 2.0]}], "passes": []}))
    events = load_events(paths)
    assert set(events) == {"shots", "passes"}
    assert len(events["shots"]) == 1 and events["passes"].empty


def test_expand_xy_handles_missing_location() -> None:
    frame = pd.DataFrame({"location": [[1.0, 2.0], None]})
    expanded = expand_xy(frame, "location")
    assert expanded["location_x"].iloc[0] == 1.0
    assert np.isnan(expanded["location_y"].iloc[1])
