from __future__ import annotations

import gzip
import hashlib
import inspect
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa

from advantage_race.acquisition import parse_lfs_pointer
from advantage_race.aliases import canonical_id, canonicalize_events, canonicalize_series, load_player_aliases
from advantage_race.io_utils import part_path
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
FRAME_DTYPES = {"gameClockStopped": bool, "n_home": "int8", "n_away": "int8"}
PLAYER_DTYPES = {
    "isDetected": bool,
    "side": "category",
    "playerId": "int64",
    "speed": "float32",
    "predError": "float32",
    "frameIdx": "int32",
    "period": "int8",
    "teamId": "int32",
}
PARQUET_COMPRESSION = "zstd"
CACHE_KEY_HEX_CHARS = 16
HOME = "home"
AWAY = "away"


@dataclass(frozen=True)
class TrackingData:
    frames: pd.DataFrame
    players: pd.DataFrame


def load_game_data(paths: GamePaths, aliases: Mapping[int, int] | None = None) -> dict[str, Any]:
    game_data: dict[str, Any] = json.loads(paths.game_data.read_text())
    mapping = load_player_aliases(paths) if aliases is None else aliases
    for team in ("homeTeam", "awayTeam"):
        for player in game_data[team]["players"]:
            player["playerId"] = canonical_id(int(player["playerId"]), mapping)
    return game_data


def load_events(paths: GamePaths, aliases: Mapping[int, int] | None = None) -> dict[str, pd.DataFrame]:
    raw = json.loads(paths.events.read_text())
    events = {family: pd.DataFrame(records) for family, records in raw.items()}
    return canonicalize_events(events, load_player_aliases(paths) if aliases is None else aliases)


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
    frames = frames.astype(FRAME_DTYPES)
    players = players.astype(PLAYER_DTYPES)
    return TrackingData(frames=frames, players=players)


def schema_version() -> str:
    spec = json.dumps(
        {
            "frames": FRAME_COLUMNS,
            "players": PLAYER_COLUMNS,
            "frame_dtypes": {name: str(dtype) for name, dtype in FRAME_DTYPES.items()},
            "player_dtypes": {name: str(dtype) for name, dtype in PLAYER_DTYPES.items()},
            "compression": PARQUET_COMPRESSION,
            "parser": inspect.getsource(parse_tracking),
        },
        sort_keys=True,
    )
    return hashlib.sha256(spec.encode()).hexdigest()[:CACHE_KEY_HEX_CHARS]


def game_data_identity(game_data: dict[str, Any]) -> str:
    teams = json.dumps(team_ids(game_data), sort_keys=True)
    return hashlib.sha256(teams.encode()).hexdigest()[:CACHE_KEY_HEX_CHARS]


def cache_key(oid: str, game_data: dict[str, Any]) -> str:
    return f"{oid[:CACHE_KEY_HEX_CHARS]}_{schema_version()}_{game_data_identity(game_data)}"


def _read_cached(frames_path: Path, players_path: Path) -> TrackingData | None:
    if not (frames_path.is_file() and players_path.is_file()):
        return None
    try:
        frames = pd.read_parquet(frames_path)
        players = pd.read_parquet(players_path)
    except (OSError, ValueError, pa.ArrowException):
        frames_path.unlink(missing_ok=True)
        players_path.unlink(missing_ok=True)
        return None
    if list(frames.columns) != FRAME_COLUMNS or list(players.columns) != PLAYER_COLUMNS:
        frames_path.unlink(missing_ok=True)
        players_path.unlink(missing_ok=True)
        return None
    return TrackingData(frames, players)


def _write_parquet_atomic(table: pd.DataFrame, destination: Path) -> None:
    partial = part_path(destination)
    table.to_parquet(partial, index=False, compression=PARQUET_COMPRESSION)
    partial.replace(destination)


def _canonical_tracking(tracking: TrackingData, aliases: Mapping[int, int]) -> TrackingData:
    players = tracking.players.assign(playerId=canonicalize_series(tracking.players["playerId"], aliases))
    return TrackingData(tracking.frames, players)


def load_tracking(
    paths: GamePaths,
    game_data: dict[str, Any] | None = None,
    aliases: Mapping[int, int] | None = None,
) -> TrackingData:
    mapping = load_player_aliases(paths) if aliases is None else aliases
    source_game_data = game_data if game_data is not None else json.loads(paths.game_data.read_text())
    oid = parse_lfs_pointer(paths.tracking_pointer.read_text()).oid
    key = cache_key(oid, source_game_data)
    frames_path = paths.parquet("frames", key)
    players_path = paths.parquet("players", key)
    cached = _read_cached(frames_path, players_path)
    if cached is not None:
        return _canonical_tracking(cached, mapping)
    tracking = parse_tracking(paths.tracking, source_game_data)
    paths.parquet_dir.mkdir(parents=True, exist_ok=True)
    _write_parquet_atomic(tracking.frames, frames_path)
    _write_parquet_atomic(tracking.players, players_path)
    for stale in paths.parquet_dir.glob("*.parquet"):
        if stale not in (frames_path, players_path):
            stale.unlink()
    return _canonical_tracking(tracking, mapping)
