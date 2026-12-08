from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import advantage_race
from advantage_race.acquisition import MATCHES_INDEX, REPO_RAW_BASE, HttpTransport, Transport, acquire_games, parse_lfs_pointer
from advantage_race.aliases import canonicalize_series, load_player_aliases
from advantage_race.closing_data import ASSIGNED_AT_CATCH, CLOSEST, trajectories
from advantage_race.episode_store import EPISODE_TABLES, episodes_key, load_game_episodes
from advantage_race.io_utils import write_bytes_atomic
from advantage_race.loaders import cache_key, load_game_data
from advantage_race.paths import DEFAULT_CACHE_DIR, GamePaths
from advantage_race.smoothing import DEFAULT_PRED_ERROR_READING, smoothed_key

STAGE_PREFIX = "stage: "
DISPLAY_PAD_S = 1.0
SECONDS_PER_MINUTE = 60
PLAYER_POSITION_COLUMNS = ["frameIdx", "teamId", "playerId", "x", "y"]
BALL_COLUMNS = ["frameIdx", "wallClock", "ball_x", "ball_y", "ball_z"]


@dataclass(frozen=True)
class Match:
    game_id: int
    date: str
    home: str
    away: str
    home_score: int | None
    away_score: int | None

    @property
    def label(self) -> str:
        score = "" if self.home_score is None or self.away_score is None else f" {self.home_score}-{self.away_score}"
        return f"{self.date[:10]} {self.home} vs {self.away}{score}"


def parse_matches(raw: bytes) -> list[Match]:
    matches = [
        Match(
            game_id=int(match["id"]),
            date=str(match.get("date_time", "")),
            home=str(match["home_team"]["name"]),
            away=str(match["away_team"]["name"]),
            home_score=match.get("home_score"),
            away_score=match.get("away_score"),
        )
        for match in json.loads(raw)
    ]
    return sorted(matches, key=lambda match: (match.date, match.game_id))


def matches_path(cache_dir: Path) -> Path:
    return cache_dir / "raw" / "matches.json"


def load_matches(cache_dir: Path, transport: Transport) -> list[Match]:
    path = matches_path(cache_dir)
    if path.is_file():
        try:
            return parse_matches(path.read_bytes())
        except (ValueError, KeyError, TypeError):
            path.unlink(missing_ok=True)
    raw = transport.read_bytes(f"{REPO_RAW_BASE}/{MATCHES_INDEX}")
    matches = parse_matches(raw)
    write_bytes_atomic(path, raw)
    return matches


def _keys(paths: GamePaths) -> tuple[str, str, str]:
    game_data = load_game_data(paths)
    tracking_key = cache_key(parse_lfs_pointer(paths.tracking_pointer.read_text()).oid, game_data)
    return (
        tracking_key,
        smoothed_key(tracking_key, DEFAULT_PRED_ERROR_READING),
        episodes_key(paths, game_data, DEFAULT_PRED_ERROR_READING),
    )


def game_ready(cache_dir: Path, game_id: int) -> bool:
    paths = GamePaths(cache_dir, game_id)
    required = (paths.game_data, paths.events, paths.tracking_pointer, paths.tracking_verified, paths.aliases)
    if not all(path.is_file() for path in required):
        return False
    tracking_key, smoothing_key, episode_key = _keys(paths)
    built = (
        paths.parquet("frames", tracking_key),
        paths.smoothed("players", smoothing_key),
        paths.episodes_meta(episode_key),
        *(paths.episodes(table, episode_key) for table in EPISODE_TABLES),
    )
    return all(path.is_file() for path in built)


def prepare_game(cache_dir: Path, game_id: int, transport: Transport, progress: Callable[[str], None]) -> None:
    progress("download")
    acquire_games([game_id], cache_dir, transport=transport)
    progress("build")
    paths = GamePaths(cache_dir, game_id)
    aliases = load_player_aliases(paths)
    load_game_episodes(paths, load_game_data(paths, aliases), aliases)
    progress("done")


def prepare_command(cache_dir: Path, game_id: int) -> list[str]:
    return [sys.executable, "-m", "advantage_race.viewer_data", "--cache-dir", str(cache_dir), "--game", str(game_id)]


def prepare_environment(environment: Mapping[str, str]) -> dict[str, str]:
    package_root = str(Path(advantage_race.__file__).resolve().parents[1])
    existing = environment.get("PYTHONPATH")
    return {**environment, "PYTHONPATH": package_root if not existing else os.pathsep.join([package_root, existing])}


def stage_of(line: str) -> str | None:
    return line.strip().removeprefix(STAGE_PREFIX) if line.startswith(STAGE_PREFIX) else None


def player_names(game_data: Mapping[str, Any]) -> dict[int, str]:
    names = {}
    for team in ("homeTeam", "awayTeam"):
        for player in game_data[team]["players"]:
            names[int(player["playerId"])] = (
                f"#{player.get('jersey', '?')} {player.get('firstName', '')} {player.get('lastName', '')}".strip()
            )
    return names


def team_names(game_data: Mapping[str, Any]) -> dict[int, str]:
    return {int(game_data[team]["teamId"]): str(game_data[team]["teamName"]) for team in ("homeTeam", "awayTeam")}


def clock_label(period: int, game_clock: float) -> str:
    if not np.isfinite(game_clock):
        return f"P{period}"
    minutes, seconds = divmod(int(game_clock), SECONDS_PER_MINUTE)
    return f"P{period} {minutes}:{seconds:02d}"


def decision_label(risk: object, end_type: object) -> str:
    if not isinstance(risk, str):
        return "unknown"
    if isinstance(end_type, str) and end_type != risk and not (risk == "shoot" and end_type == "shot"):
        return f"{risk} ({end_type.replace('_', ' ')})"
    return risk


def _name(names: Mapping[int, str], value: object) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "none"
    return names.get(int(value), str(int(value)))


def episode_table(episodes: pd.DataFrame, players: Mapping[int, str], teams: Mapping[int, str]) -> pd.DataFrame:
    if episodes.empty:
        return pd.DataFrame(columns=["episode_id", "label"])
    table = pd.DataFrame(
        {
            "episode_id": episodes["episode_id"].astype(str).to_numpy(),
            "period": episodes["period"].astype(int).to_numpy(),
            "game_clock": episodes["game_clock"].astype(float).to_numpy(),
            "offense_team_id": episodes["offTeamId"].astype(int).to_numpy(),
            "defense_team_id": episodes["defTeamId"].astype(int).to_numpy(),
            "receiver_id": episodes["receiverId"].astype(int).to_numpy(),
            "passer_id": episodes["passerId"].to_numpy(),
            "assigned_defender_id": episodes["assigned_defenderId"].to_numpy(),
            "closest_defender_id": episodes["closest_defenderId"].to_numpy(),
            "risk": episodes["risk"].to_numpy(),
            "end_type": episodes["end_type"].to_numpy(),
            "decided_before_catch": episodes["decided_before_catch"].astype(bool).to_numpy(),
            "duration_s": episodes["duration_s"].astype(float).to_numpy(),
            "catch_frame": episodes["catch_frame"].astype(float).to_numpy(),
            "end_frame": episodes["end_frame"].astype(float).to_numpy(),
            "pass_release_frame": episodes["pass_release_frame"].astype(float).to_numpy(),
            "closest_distance_at_catch": episodes["closest_distance"].astype(float).to_numpy(),
            "zone": episodes["catch_region"].astype(str).to_numpy(),
            "possession_points_after_catch": episodes["possession_points_after_catch"].to_numpy(),
        }
    )
    table["offense"] = [teams.get(team, str(team)) for team in table["offense_team_id"]]
    table["receiver"] = [_name(players, value) for value in table["receiver_id"]]
    table["passer"] = [_name(players, value) for value in table["passer_id"]]
    table["assigned_defender"] = [_name(players, value) for value in table["assigned_defender_id"]]
    table["closest_defender"] = [_name(players, value) for value in table["closest_defender_id"]]
    table["decision"] = [decision_label(risk, end) for risk, end in zip(table["risk"], table["end_type"], strict=True)]
    table["clock"] = [clock_label(period, clock) for period, clock in zip(table["period"], table["game_clock"], strict=True)]
    table = table.sort_values(["period", "game_clock", "catch_frame"], ascending=[True, False, True]).reset_index(drop=True)
    table["label"] = [
        f"{clock} {receiver} ({offense}) - {decision}, {duration:.1f} s"
        for clock, receiver, offense, decision, duration in zip(
            table["clock"], table["receiver"], table["offense"], table["decision"], table["duration_s"], strict=True
        )
    ]
    return table


def gap_rows(episodes: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    closest = trajectories(episodes, panel, CLOSEST)[["episode_id", "row", "time_s", "gap", "sigma", "defenderId", "event"]]
    assigned = trajectories(episodes, panel, ASSIGNED_AT_CATCH)[["episode_id", "row", "gap", "sigma"]]
    assigned = assigned.rename(columns={"gap": "assigned_gap", "sigma": "assigned_sigma"})
    return closest.merge(assigned, on=["episode_id", "row"], how="left").sort_values(["episode_id", "row"]).reset_index(drop=True)


def filter_episodes(
    table: pd.DataFrame,
    offense: str | None = None,
    receiver: str | None = None,
    decisions: Sequence[str] | None = None,
    at_risk_only: bool = False,
) -> pd.DataFrame:
    keep = pd.Series(True, index=table.index)
    if offense is not None:
        keep &= table["offense"].eq(offense)
    if receiver is not None:
        keep &= table["receiver"].eq(receiver)
    if decisions:
        keep &= table["risk"].isin(list(decisions))
    if at_risk_only:
        keep &= ~table["decided_before_catch"]
    return table[keep].reset_index(drop=True)


@dataclass(frozen=True)
class GameView:
    game_id: int
    cache_dir: Path
    episodes_key: str
    tracking_key: str
    smoothing_key: str
    frame_rate: float
    episodes: pd.DataFrame
    gaps: pd.DataFrame
    players: dict[int, str]
    teams: dict[int, str]
    player_teams: dict[int, int]

    @property
    def paths(self) -> GamePaths:
        return GamePaths(self.cache_dir, self.game_id)


def load_game_view(cache_dir: Path, game_id: int) -> GameView:
    paths = GamePaths(cache_dir, game_id)
    aliases = load_player_aliases(paths)
    game_data = load_game_data(paths, aliases)
    result = load_game_episodes(paths, game_data, aliases)
    tracking_key, smoothing_key, episode_key = _keys(paths)
    meta = json.loads(paths.smoothed_meta(smoothing_key).read_text())
    players = player_names(game_data)
    player_teams = {
        int(player["playerId"]): int(game_data[team]["teamId"])
        for team in ("homeTeam", "awayTeam")
        for player in game_data[team]["players"]
    }
    return GameView(
        game_id=game_id,
        cache_dir=cache_dir,
        episodes_key=episode_key,
        tracking_key=tracking_key,
        smoothing_key=smoothing_key,
        frame_rate=float(meta["frame_rate"]),
        episodes=episode_table(result.episodes, players, team_names(game_data)),
        gaps=gap_rows(result.episodes, result.panel),
        players=players,
        teams=team_names(game_data),
        player_teams=player_teams,
    )


def frame_window(episode: Mapping[str, Any], frame_rate: float, pad_s: float = DISPLAY_PAD_S) -> tuple[int, int]:
    catch = float(episode["catch_frame"])
    release = float(episode["pass_release_frame"])
    end = float(episode["end_frame"])
    start = release if np.isfinite(release) and release < catch else catch
    stop = end if np.isfinite(end) and end > catch else catch
    pad = int(round(pad_s * frame_rate))
    return int(start) - pad, int(stop) + pad


def episode_positions(view: GameView, start_frame: int, end_frame: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    paths = view.paths
    window = [("frameIdx", ">=", start_frame), ("frameIdx", "<=", end_frame)]
    players = pd.read_parquet(paths.smoothed("players", view.smoothing_key), columns=PLAYER_POSITION_COLUMNS, filters=window)
    players = players.assign(playerId=canonicalize_series(players["playerId"], load_player_aliases(paths)))
    ball = pd.read_parquet(paths.parquet("frames", view.tracking_key), columns=BALL_COLUMNS, filters=window)
    return players.sort_values(["frameIdx", "playerId"]).reset_index(drop=True), ball.sort_values("frameIdx").reset_index(drop=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="advantage_race.viewer_data")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--game", type=int, required=True)
    arguments = parser.parse_args(argv)
    prepare_game(arguments.cache_dir, arguments.game, HttpTransport(), lambda stage: print(f"{STAGE_PREFIX}{stage}", flush=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
