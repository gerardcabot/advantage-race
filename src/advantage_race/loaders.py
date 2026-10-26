from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from advantage_race.acquisition import parse_lfs_pointer
from advantage_race.paths import GamePaths

FRAME_COLUMNS = [
    "frameIdx",
    "wallClock",
    "period",
    "gameClock",
    "shotClock",
    "gameClockStopped",
    "ball_x",
    "ball_y",
    "ball_z",
    "ball_speed",
    "ball_isDetected",
    "ball_predError",
    "n_home",
    "n_away",
]
PLAYER_COLUMNS = [
    "frameIdx",
    "period",
    "teamId",
    "side",
    "playerId",
    "x",
    "y",
    "speed",
    "isDetected",
    "predError",
]
PARQUET_COMPRESSION = "zstd"
HOME = "home"
AWAY = "away"


@dataclass(frozen=True)
class TrackingData:
    frames: pd.DataFrame
    players: pd.DataFrame


def load_game_data(paths: GamePaths) -> dict[str, Any]:
    return json.loads(paths.game_data.read_text())


def load_events(paths: GamePaths) -> dict[str, pd.DataFrame]:
    raw = json.loads(paths.events.read_text())
    return {family: pd.DataFrame(records) for family, records in raw.items()}


def expand_xy(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    coordinates = frame[column].map(lambda value: value if isinstance(value, list) else [np.nan, np.nan])
    expanded = pd.DataFrame(coordinates.tolist(), index=frame.index, columns=[f"{column}_x", f"{column}_y"])
    return frame.join(expanded)


def team_ids(game_data: dict[str, Any]) -> dict[str, int]:
    return {HOME: int(game_data["homeTeam"]["teamId"]), AWAY: int(game_data["awayTeam"]["teamId"])}


def parse_tracking(path: Path, game_data: dict[str, Any]) -> TrackingData:
    teams = team_ids(game_data)
    frame_rows: list[tuple[Any, ...]] = []
    player_rows: list[tuple[Any, ...]] = []
    nan = float("nan")
    with gzip.open(path, "rt") as handle:
        for line in handle:
            record = json.loads(line)
            ball = record.get("ball") or {}
            ball_xyz = ball.get("xyz") or (nan, nan, nan)
            home = record["homePlayers"]
            away = record["awayPlayers"]
            frame_idx = record["frameIdx"]
            period = record["period"]
            frame_rows.append(
                (
                    frame_idx,
                    record["wallClock"],
                    period,
                    record["gameClock"],
                    record["shotClock"] if record["shotClock"] is not None else nan,
                    record["gameClockStopped"],
                    ball_xyz[0],
                    ball_xyz[1],
                    ball_xyz[2],
                    ball.get("speed", nan),
                    ball.get("isDetected", nan),
                    ball.get("predError", nan),
                    len(home),
                    len(away),
                )
            )
            for side, roster in ((HOME, home), (AWAY, away)):
                for player in roster:
                    xyz = player["xyz"]
                    player_rows.append(
                        (
                            frame_idx,
                            period,
                            teams[side],
                            side,
                            player["playerId"],
                            xyz[0],
                            xyz[1],
                            player["speed"],
                            player["isDetected"],
                            player["predError"],
                        )
                    )
    frames = pd.DataFrame(frame_rows, columns=FRAME_COLUMNS)
    players = pd.DataFrame(player_rows, columns=PLAYER_COLUMNS)
    frames = frames.astype({"gameClockStopped": bool, "n_home": "int8", "n_away": "int8"})
    players = players.astype(
        {
            "isDetected": bool,
            "side": "category",
            "playerId": "int64",
            "speed": "float32",
            "predError": "float32",
            "frameIdx": "int32",
            "period": "int8",
            "teamId": "int32",
        }
    )
    return TrackingData(frames=frames, players=players)


def _tracking_oid(paths: GamePaths) -> str:
    return parse_lfs_pointer(paths.tracking_pointer.read_text()).oid


def load_tracking(paths: GamePaths, game_data: dict[str, Any] | None = None) -> TrackingData:
    oid = _tracking_oid(paths)
    frames_path = paths.parquet("frames", oid)
    players_path = paths.parquet("players", oid)
    if frames_path.is_file() and players_path.is_file():
        return TrackingData(pd.read_parquet(frames_path), pd.read_parquet(players_path))
    tracking = parse_tracking(paths.tracking, game_data or load_game_data(paths))
    paths.parquet_dir.mkdir(parents=True, exist_ok=True)
    tracking.frames.to_parquet(frames_path, index=False, compression=PARQUET_COMPRESSION)
    tracking.players.to_parquet(players_path, index=False, compression=PARQUET_COMPRESSION)
    return tracking
