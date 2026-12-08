from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from advantage_race.cards_reliability import percentile

OFFENCE_METRICS = ("P1", "P2", "P3a", "P3b", "P3c", "P3d", "P3e", "P6")
DEFENCE_METRICS = ("D1", "gap_allowed_ft")
WITHIN_GAME_LABEL = "variation within this game, not the team's level over a season"


def team_frame(values: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    frames = []
    for metric, frame in values.items():
        frames.append(frame[["team", "game", "possession", "y"]].assign(metric=metric))
    return pd.concat(frames, ignore_index=True)


def possession_bootstrap(frame: pd.DataFrame, rng: np.random.Generator, resamples: int) -> dict[str, Any]:
    sums = frame.groupby("possession")["y"].agg(["sum", "size"])
    total, count = sums["sum"].to_numpy(dtype=float), sums["size"].to_numpy(dtype=float)
    picks = rng.integers(0, len(sums), (resamples, len(sums)))
    boot = total[picks].sum(axis=1) / count[picks].sum(axis=1)
    return {"mean": float(total.sum() / count.sum()), "interval": percentile(boot), "boot": boot}


def team_game_rows(
    values: Mapping[str, pd.DataFrame],
    names: Mapping[int, str],
    opponents: Mapping[tuple[int, int], int],
    rng: np.random.Generator,
    resamples: int,
) -> tuple[list[dict[str, Any]], dict[tuple[int, int, str], np.ndarray]]:
    frame = team_frame(values)
    rows: list[dict[str, Any]] = []
    boots: dict[tuple[int, int, str], np.ndarray] = {}
    offence = values["P1"]
    for (team, game), part in frame.groupby(["team", "game"], sort=True):
        team, game = int(team), int(game)
        catches = offence[(offence["team"] == team) & (offence["game"] == game)]
        row: dict[str, Any] = {
            "team": team,
            "team_name": names.get(team, str(team)),
            "game": game,
            "opponent": opponents.get((team, game)),
            "opponent_name": names.get(opponents.get((team, game), -1), None),
            "catches": int(len(catches)),
            "possessions_with_a_catch": int(catches["possession"].nunique()),
            "label": WITHIN_GAME_LABEL,
            "metrics": {},
        }
        for metric, chunk in part.groupby("metric"):
            result = possession_bootstrap(chunk, rng, resamples)
            boots[(team, game, str(metric))] = result.pop("boot")
            row["metrics"][str(metric)] = result
        rows.append(row)
    return rows, boots


def two_game_differences(rows: Sequence[Mapping[str, Any]], boots: Mapping[tuple[int, int, str], np.ndarray]) -> list[dict[str, Any]]:
    by_team: dict[int, list[Mapping[str, Any]]] = {}
    for row in rows:
        by_team.setdefault(int(row["team"]), []).append(row)
    result = []
    for team, games in sorted(by_team.items()):
        if len(games) != 2:
            continue
        first, second = sorted(games, key=lambda item: item["game"])
        metrics = {}
        for metric in sorted(set(first["metrics"]) & set(second["metrics"])):
            a, b = boots[(team, first["game"], metric)], boots[(team, second["game"], metric)]
            metrics[metric] = {
                "difference": second["metrics"][metric]["mean"] - first["metrics"][metric]["mean"],
                "interval": percentile(b - a),
            }
        result.append({"team": team, "games": [first["game"], second["game"]], "second_minus_first": metrics})
    return result


def pooled_teams(
    values: Mapping[str, pd.DataFrame], names: Mapping[int, str], rng: np.random.Generator, resamples: int
) -> list[dict[str, Any]]:
    frame = team_frame(values)
    rows = []
    for team, part in frame.groupby("team", sort=True):
        games = sorted(int(game) for game in part["game"].unique())
        metrics = {}
        for metric, chunk in part.groupby("metric"):
            draws = []
            stats = []
            for _, game_part in chunk.groupby("game"):
                result = possession_bootstrap(game_part, rng, resamples)
                sums = game_part["y"].agg(["sum", "size"])
                stats.append((float(sums["sum"]), float(sums["size"])))
                draws.append(result["boot"] * float(sums["size"]))
            total = sum(item[0] for item in stats)
            count = sum(item[1] for item in stats)
            metrics[str(metric)] = {"mean": total / count, "interval": percentile(np.sum(draws, axis=0) / count)}
        rows.append({"team": int(team), "team_name": names.get(int(team), str(team)), "games": games, "metrics": metrics})
    return rows


def league_line(rows: Sequence[Mapping[str, Any]], rng: np.random.Generator, resamples: int) -> dict[str, Any]:
    games = sorted({int(row["game"]) for row in rows})
    position = {game: index for index, game in enumerate(games)}
    metrics = sorted({metric for row in rows for metric in row["metrics"]})
    result = {}
    for metric in metrics:
        values = [(position[int(row["game"])], row["metrics"][metric]["mean"]) for row in rows if metric in row["metrics"]]
        game_index = np.array([item[0] for item in values])
        means = np.array([item[1] for item in values], dtype=float)
        draws = rng.integers(0, len(games), (resamples, len(games)))
        boot = np.array([np.mean(np.concatenate([means[game_index == game] for game in draw])) for draw in draws])
        result[metric] = {"mean": float(np.mean(means)), "interval": percentile(boot), "team_games": int(len(means))}
    return {"metrics": result, "label": "mean over all team-games; game-cluster bootstrap interval"}


def team_summary(
    values: Mapping[str, pd.DataFrame],
    names: Mapping[int, str],
    opponents: Mapping[tuple[int, int], int],
    rng: np.random.Generator,
    resamples: int,
) -> dict[str, Any]:
    rows, boots = team_game_rows(values, names, opponents, rng, resamples)
    return {
        "team_games": rows,
        "teams": pooled_teams(values, names, rng, resamples),
        "two_game_teams": two_game_differences(rows, boots),
        "league": league_line(rows, rng, resamples),
        "descriptive": True,
        "not_done": "team shrinkage, team ranking, team style labels (design §9)",
        "resamples": resamples,
    }
