from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t

from advantage_race.closing_model import COVERAGE
from advantage_race.value_label import THREE_POINTS, percentile_interval

POSSESSION = "possession"
CHANCE = "chance"
HORIZONS = (POSSESSION, CHANCE)
DELIVERED_HORIZON = "possession"
POINT_VALUES = ("three", "two")
OUTCOMES = ("miss", "made")
RHO_POPULATION = "episode shots"


@dataclass(frozen=True)
class Rho:
    miss: float
    made: float

    def without_made(self) -> Rho:
        return Rho(self.miss, 0.0)


def check_horizon(horizon: str) -> str:
    if horizon not in HORIZONS:
        raise ValueError(f"horizon must be one of {HORIZONS}")
    return horizon


def _cell(frame: pd.DataFrame, three: bool, made: bool) -> pd.DataFrame:
    return frame[(frame["three"].astype(bool) == three) & (frame["made"].astype(bool) == made)]


def _mean(values: pd.Series) -> float:
    return float(values.mean()) if len(values) else float("nan")


def rho_cells(frame: pd.DataFrame) -> dict[str, dict[str, dict[str, float | int]]]:
    cells: dict[str, dict[str, dict[str, float | int]]] = {}
    for name in POINT_VALUES:
        cells[name] = {}
        for outcome in OUTCOMES:
            part = _cell(frame, name == "three", outcome == "made")
            cells[name][outcome] = {
                "rho": _mean(part["later_points"]),
                "episodes": int(len(part)),
                "continuing": int(part["continuing"].sum()),
            }
    return cells


def rho_of(cells: Mapping[str, Mapping[str, Mapping[str, float | int]]], name: str) -> Rho:
    return Rho(float(cells[name]["miss"]["rho"]), float(cells[name]["made"]["rho"]))


def pooled_constant(frame: pd.DataFrame) -> float:
    return _mean(frame["later_points"])


def shot_continuation(p_made: np.ndarray | float, rho: Rho, horizon: str) -> np.ndarray | float:
    probability = np.asarray(p_made, dtype=float)
    if check_horizon(horizon) == CHANCE:
        return np.zeros_like(probability)
    return (1 - probability) * rho.miss + probability * rho.made


def value_h(v_pts: np.ndarray | float, p_made: np.ndarray | float, rho: Rho, horizon: str) -> np.ndarray | float:
    return np.asarray(v_pts, dtype=float) + shot_continuation(p_made, rho, horizon)


def factor(rho: Rho) -> float:
    return (THREE_POINTS - rho.miss + rho.made) / THREE_POINTS


def contrast_points_h(p_unc: float | np.ndarray, p_con: float | np.ndarray, rho: Rho, horizon: str) -> float | np.ndarray:
    scale = THREE_POINTS * factor(rho) if check_horizon(horizon) == POSSESSION else THREE_POINTS
    return scale * (np.asarray(p_unc) - np.asarray(p_con))


def made_share_of_fouled_twos(shots: pd.DataFrame) -> float:
    fouled = shots[~shots["three"].astype(bool) & shots["fouled"].astype(bool)]
    return _mean(fouled["outcome"].astype(float))


def made_share_of_fouled_twos_leave_one_game_out(shots: pd.DataFrame) -> dict[int, float]:
    return {int(game): made_share_of_fouled_twos(shots[shots["gameId"] != game]) for game in np.sort(shots["gameId"].unique())}


def fouled_split(frame: pd.DataFrame, a_two: float) -> dict[str, float]:
    missed = _cell(frame, False, False)
    fouled = missed["fouled"].astype(bool)
    return {
        "rho_umiss": _mean(missed.loc[~fouled, "later_points"]),
        "rho_fmiss": _mean(missed.loc[fouled, "later_points"]),
        "a_two": float(a_two),
        "unfouled_misses": int((~fouled).sum()),
        "fouled_misses": int(fouled.sum()),
    }


def shot_continuation_fouled(
    p_made: np.ndarray | float, p_fouled: np.ndarray | float, split: Mapping[str, float], rho_made: float
) -> np.ndarray | float:
    fouled_miss = np.asarray(p_fouled, dtype=float) * (1 - split["a_two"])
    made = np.asarray(p_made, dtype=float)
    return (1 - made - fouled_miss) * split["rho_umiss"] + fouled_miss * split["rho_fmiss"] + made * rho_made


def rho_row(frame: pd.DataFrame, a_two: float | None = None) -> dict[str, float]:
    cells = rho_cells(frame)
    row = {f"{name}_{outcome}": float(cells[name][outcome]["rho"]) for name in POINT_VALUES for outcome in OUTCOMES}
    row["pooled"] = pooled_constant(frame)
    for name in POINT_VALUES:
        row[f"{name}_constant"] = _mean(frame.loc[frame["three"].astype(bool) == (name == "three"), "later_points"])
    split = fouled_split(frame, float("nan") if a_two is None else a_two)
    return {**row, "two_umiss": split["rho_umiss"], "two_fmiss": split["rho_fmiss"]}


def _by_game(frame: pd.DataFrame) -> dict[Any, pd.DataFrame]:
    return {game: part for game, part in frame.groupby("gameId")}


def bootstrap_rho(frame: pd.DataFrame, game_resamples: np.ndarray) -> pd.DataFrame:
    by_game = _by_game(frame)
    rows = [rho_row(pd.concat([by_game[game] for game in games if game in by_game])) for games in game_resamples]
    return pd.DataFrame(rows).fillna({"three_made": 0.0, "two_made": 0.0})


def leave_one_game_out(frame: pd.DataFrame) -> dict[int, dict[str, float]]:
    return {int(game): rho_row(frame[frame["gameId"] != game]) for game in np.sort(frame["gameId"].unique())}


def t_interval(values: np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    mean = float(array.mean())
    half = (
        float(t.ppf(1 - (1 - COVERAGE) / 2, len(array) - 1) * array.std(ddof=1) / np.sqrt(len(array))) if len(array) > 1 else float("nan")
    )
    return {"mean": mean, "low": mean - half, "high": mean + half, "games": int(len(array))}


def _mse(realised: np.ndarray, predicted: np.ndarray | float) -> float:
    return float(np.mean((realised - predicted) ** 2)) if len(realised) else float("nan")


def _validation(
    frame: pd.DataFrame, predictions: Mapping[str, pd.Series], extra: Mapping[int, Mapping[str, float]] | None = None
) -> dict[str, Any]:
    per_game: dict[str, dict[str, float]] = {}
    others = [name for name in predictions if name != "r"]
    for game, part in frame.groupby("gameId"):
        realised = part["later_points"].to_numpy(dtype=float)
        row = {f"mse_{name}": _mse(realised, values.loc[part.index].to_numpy(dtype=float)) for name, values in predictions.items()}
        for name in others:
            row[f"r_minus_{name}"] = row["mse_r"] - row[f"mse_{name}"]
        for value, three in (("three", True), ("two", False)):
            subset = part[part["three"].astype(bool) == three]
            for name, values in predictions.items():
                row[f"mse_{name}_{value}"] = _mse(
                    subset["later_points"].to_numpy(dtype=float), values.loc[subset.index].to_numpy(dtype=float)
                )
        if extra is not None:
            row.update(extra[int(game)])
        per_game[str(int(game))] = row
    against = {name: t_interval(np.array([row[f"r_minus_{name}"] for row in per_game.values()])) for name in others}
    return {"per_game": per_game, "against": against, "gated": False}


def _held_out_constants(frame: pd.DataFrame) -> pd.DataFrame:
    held = leave_one_game_out(frame)
    return pd.DataFrame([held[int(game)] for game in frame["gameId"]], index=frame.index)


def validate_constants(frame: pd.DataFrame) -> dict[str, Any]:
    constants = _held_out_constants(frame)
    three = frame["three"].astype(bool)
    made = frame["made"].astype(bool)
    rho_miss = constants["three_miss"].where(three, constants["two_miss"])
    rho_made = constants["three_made"].where(three, constants["two_made"]).fillna(0.0)
    predictions = {"r": rho_made.where(made, rho_miss), "pooled": constants["pooled"], "zero": pd.Series(0.0, index=frame.index)}
    extra: dict[int, dict[str, float]] = {}
    for game, part in frame.groupby("gameId"):
        missed = part[~part["made"].astype(bool)]
        row = {}
        for name, flag in (("three", True), ("two", False)):
            subset = missed[missed["three"].astype(bool) == flag]
            held = float(constants.loc[part.index[0], f"{name}_miss"])
            row[f"realised_minus_rho_miss_{name}"] = _mean(subset["later_points"]) - held
        extra[int(game)] = row
    return _validation(frame, predictions, extra)


def validate_predictive(frame: pd.DataFrame, p_made: pd.Series) -> dict[str, Any]:
    constants = _held_out_constants(frame)
    three = frame["three"].astype(bool)
    probability = pd.Series(p_made.reindex(frame["episode_id"]).to_numpy(dtype=float), index=frame.index)
    rho_miss = constants["three_miss"].where(three, constants["two_miss"])
    rho_made = constants["three_made"].where(three, constants["two_made"]).fillna(0.0)
    predictions = {
        "r": (1 - probability) * rho_miss + probability * rho_made,
        "pooled": constants["pooled"],
        "by_point_value": constants["three_constant"].where(three, constants["two_constant"]),
        "zero": pd.Series(0.0, index=frame.index),
    }
    return _validation(frame[probability.notna()], predictions)


def _ols_slope(part: pd.DataFrame) -> float:
    x = np.log1p(part["gap"].to_numpy(dtype=float))
    y = part["later_points"].to_numpy(dtype=float)
    centred = x - x.mean()
    return float((centred * (y - y.mean())).sum() / (centred**2).sum()) if len(x) > 1 and np.ptp(x) > 0 else float("nan")


def slope_check(frame: pd.DataFrame, game_resamples: np.ndarray) -> dict[str, dict[str, float]]:
    result = {}
    for name, flag in (("three", True), ("two", False)):
        part = frame[(frame["three"].astype(bool) == flag) & ~frame["made"].astype(bool) & frame["gap"].notna()]
        by_game = _by_game(part)
        draws = [_ols_slope(pd.concat([by_game[game] for game in games if game in by_game])) for games in game_resamples]
        result[name] = {"slope": _ols_slope(part), "n": int(len(part)), **percentile_interval(np.array(draws)), "gated": False}
    return result
