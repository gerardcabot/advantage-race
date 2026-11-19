from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa

from advantage_race.acquisition import parse_lfs_pointer
from advantage_race.episodes import GameContext, GameEpisodes, build_game_episodes
from advantage_race.io_utils import part_path, write_text_atomic
from advantage_race.loaders import PARQUET_COMPRESSION, cache_key, load_events, load_game_data, load_tracking, team_ids
from advantage_race.orientation import estimate_attacking_directions, estimate_hoop
from advantage_race.paths import GamePaths
from advantage_race.smoothing import DEFAULT_PRED_ERROR_READING, PredErrorReading, load_smoothed_tracking, smoothed_key

EPISODES_VERSION = 7
EPISODE_TABLES = ("episodes", "panel", "exclusions")


def events_identity(paths: GamePaths) -> str:
    return hashlib.sha256(paths.events.read_bytes()).hexdigest()[:16]


def game_context(
    paths: GamePaths,
    game_data: dict[str, Any] | None = None,
    aliases: Mapping[int, int] | None = None,
    reading: PredErrorReading = DEFAULT_PRED_ERROR_READING,
) -> GameContext:
    source_game_data = game_data if game_data is not None else load_game_data(paths, aliases)
    tracking = load_tracking(paths, source_game_data, aliases)
    smoothed = load_smoothed_tracking(paths, source_game_data, aliases, reading)
    events = load_events(paths, aliases)
    shots = events["shots"]
    return GameContext(
        game_id=paths.game_id,
        events=events,
        frames=tracking.frames,
        players=smoothed.players,
        runs=smoothed.runs,
        frame_rate=smoothed.frame_rate,
        directions=estimate_attacking_directions(shots, tracking.players),
        hoop=estimate_hoop(shots),
        home_team_id=team_ids(source_game_data)["home"],
    )


def episodes_key(paths: GamePaths, game_data: dict[str, Any], reading: PredErrorReading) -> str:
    tracking_key = cache_key(parse_lfs_pointer(paths.tracking_pointer.read_text()).oid, game_data)
    return f"{smoothed_key(tracking_key, reading)}_e{EPISODES_VERSION}_{events_identity(paths)}"


def _read(paths: dict[str, Path], meta_path: Path) -> GameEpisodes | None:
    every = (*paths.values(), meta_path)
    if not all(path.is_file() for path in every):
        return None
    try:
        tables = {name: pd.read_parquet(path) for name, path in paths.items()}
        meta = json.loads(meta_path.read_text())
        offsets = {name: float(value) for name, value in meta["offsets"].items()}
        guarding = {name: float(value) for name, value in meta["guarding"].items()}
    except (OSError, ValueError, KeyError, TypeError, pa.ArrowException):
        for path in every:
            path.unlink(missing_ok=True)
        return None
    return GameEpisodes(tables["episodes"], tables["panel"], tables["exclusions"], offsets, guarding)


def _write(table: pd.DataFrame, destination: Path) -> None:
    partial = part_path(destination)
    table.to_parquet(partial, index=False, compression=PARQUET_COMPRESSION)
    partial.replace(destination)


def load_game_episodes(
    paths: GamePaths,
    game_data: dict[str, Any] | None = None,
    aliases: Mapping[int, int] | None = None,
    reading: PredErrorReading = DEFAULT_PRED_ERROR_READING,
) -> GameEpisodes:
    source_game_data = game_data if game_data is not None else load_game_data(paths, aliases)
    key = episodes_key(paths, source_game_data, reading)
    table_paths = {name: paths.episodes(name, key) for name in EPISODE_TABLES}
    meta_path = paths.episodes_meta(key)
    cached = _read(table_paths, meta_path)
    if cached is not None:
        return cached
    result = build_game_episodes(game_context(paths, source_game_data, aliases, reading))
    paths.episodes_dir.mkdir(parents=True, exist_ok=True)
    _write(result.episodes, table_paths["episodes"])
    _write(result.panel, table_paths["panel"])
    _write(result.exclusions, table_paths["exclusions"])
    write_text_atomic(meta_path, json.dumps({"offsets": result.offsets, "guarding": result.guarding}))
    keep = {*table_paths.values(), meta_path}
    for stale in paths.episodes_dir.iterdir():
        if stale not in keep:
            stale.unlink(missing_ok=True)
    return result
