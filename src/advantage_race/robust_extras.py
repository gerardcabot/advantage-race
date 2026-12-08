from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from advantage_race import race_bias
from advantage_race.closing_model import ClosingArrays
from advantage_race.race_data import ANTICIPATION_LEAD_QUANTILE, keyframes, shot_leads_s

LAMBDA_MAX_SEEDS = 100
BRACKET_GROWTH = 2.0
BRACKET_START = 1.0
JUMP_HORIZONS = (1, 2, 3, 4, 5)
EXTRAPOLATION_HISTORY = 2
LAG_RESAMPLES = 999


def offset_variance(data: race_bias.Positions, scale: float, seeds: Sequence[int], step_s: float, base: np.ndarray) -> float:
    values = []
    for seed in seeds:
        unit = race_bias.structure_process("offset", 0.0, data, race_bias.innovations(data, seed))
        values.append(race_bias.error_rate_change_variance(data, scale * unit, step_s, base))
    return float(np.mean(values))


def lambda_max(data: race_bias.Positions, target: float, step_s: float, seeds: Sequence[int]) -> dict[str, float]:
    base = race_bias.pair_values(data, race_bias.unperturbed(data))["approach_speed"].to_numpy(dtype=float)

    def excess(scale: float) -> float:
        return offset_variance(data, scale, seeds, step_s, base) - target

    high = BRACKET_START
    evaluations = 0
    while excess(high) < 0:
        high *= BRACKET_GROWTH
        evaluations += 1
        if not np.isfinite(high) or evaluations > np.finfo(float).maxexp:
            raise ValueError("the offset variance never reaches the observed rate-change variance")
    root = float(brentq(excess, 0.0, high, xtol=race_bias.ROOT_XTOL, rtol=race_bias.ROOT_RTOL))
    return {
        "lambda_max": root,
        "target": float(target),
        "seeds": len(seeds),
        "variance_at_documented_scale": offset_variance(data, 1.0, seeds, step_s, base),
        "bracket_high": high,
    }


def segment_keyframes(series: str, group: pd.DataFrame, times: np.ndarray, x: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    frames = group["frameIdx"].to_numpy(dtype=float)
    nearest = np.abs(frames[None, :] - np.asarray(times, dtype=float)[:, None]).argmin(axis=1)
    return pd.DataFrame(
        {
            "series": series,
            "player": group["playerId"].iloc[0],
            "keyframe": np.arange(len(times)),
            "x": np.asarray(x, dtype=float),
            "y": np.asarray(y, dtype=float),
            "detected": group["isDetected"].astype("boolean").fillna(False).to_numpy(dtype=bool)[nearest],
            "sigma": group["sigma"].to_numpy(dtype=float)[nearest],
        }
    )


def redetection_jump(table: pd.DataFrame, horizons: Sequence[int] = JUMP_HORIZONS) -> list[dict[str, float]]:
    ordered = table.sort_values(["series", "keyframe"]).reset_index(drop=True)
    grouped = ordered.groupby("series")
    previous = grouped["detected"].shift(1)
    switch = previous.eq(False) & ordered["detected"].eq(True)
    switching = ordered["player"].isin(set(ordered.loc[switch, "player"]))
    baseline = previous.eq(True) & ordered["detected"].eq(True) & switching
    rows = []
    for horizon in horizons:
        residuals: dict[str, list[np.ndarray]] = {"switch": [], "baseline": []}
        for axis in ("x", "y"):
            last = grouped[axis].shift(1)
            before = grouped[axis].shift(2)
            later = grouped[axis].shift(-(horizon - 1))
            predicted = last + horizon * (last - before)
            residual = (later - predicted).to_numpy(dtype=float)
            same_series = grouped["keyframe"].shift(-(horizon - 1)).sub(ordered["keyframe"]).eq(horizon - 1).to_numpy()
            history = grouped["keyframe"].shift(EXTRAPOLATION_HISTORY).notna().to_numpy()
            valid = np.isfinite(residual) & same_series & history
            residuals["switch"].append(residual[valid & switch.to_numpy()])
            residuals["baseline"].append(residual[valid & baseline.to_numpy()])
        switch_values = np.concatenate(residuals["switch"])
        baseline_values = np.concatenate(residuals["baseline"])
        switch_variance = float(np.var(switch_values, ddof=1)) if len(switch_values) > 1 else float("nan")
        baseline_variance = float(np.var(baseline_values, ddof=1)) if len(baseline_values) > 1 else float("nan")
        difference = switch_variance - baseline_variance
        rows.append(
            {
                "horizon": int(horizon),
                "switches": int(len(switch_values) // 2),
                "baseline_keyframes": int(len(baseline_values) // 2),
                "var_switch_ft2": switch_variance,
                "var_baseline_ft2": baseline_variance,
                "sd_jump_ft": float(np.sqrt(difference)) if difference > 0 else 0.0,
            }
        )
    return rows


def extrapolated_sigma(table: pd.DataFrame) -> float:
    return (
        float(np.median(table.loc[~table["detected"].astype(bool), "sigma"])) if (~table["detected"].astype(bool)).any() else float("nan")
    )


def bootstrap_lags(episodes: pd.DataFrame, step_s: float, resamples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    games = np.asarray(sorted(episodes["gameId"].unique()))
    by_game = {game: shot_leads_s(episodes[episodes["gameId"].eq(game)]) for game in games}
    lags = np.empty(resamples, dtype=int)
    for draw in range(resamples):
        chosen = rng.choice(games, size=len(games), replace=True)
        leads = np.concatenate([by_game[game] for game in chosen])
        lags[draw] = int(keyframes(np.array([np.quantile(leads, ANTICIPATION_LEAD_QUANTILE)]), step_s)[0])
    return lags


def masked_keyframes(arrays: ClosingArrays, extrapolated: np.ndarray) -> ClosingArrays:
    return replace(arrays, observed=arrays.observed & ~extrapolated)


def select_catches(arrays: ClosingArrays, keep: np.ndarray) -> ClosingArrays:
    keep = np.asarray(keep, dtype=bool)
    width = int(arrays.at_risk[keep].sum(axis=1).max())
    return replace(
        arrays,
        gap=arrays.gap[keep, :width],
        sigma=arrays.sigma[keep, :width],
        observed=arrays.observed[keep, :width],
        at_risk=arrays.at_risk[keep, :width],
        event=arrays.event[keep, :width],
        covariates=arrays.covariates[keep],
        approach_speed=arrays.approach_speed[keep],
        game=arrays.game[keep],
        zone=arrays.zone[keep],
        preceding=arrays.preceding[keep],
        receiver=arrays.receiver[keep],
        defender=arrays.defender[keep],
    )


def extrapolated_cells(table: pd.DataFrame, person_rows: pd.DataFrame, panel: pd.DataFrame, shape: tuple[int, int]) -> np.ndarray:
    order = {episode: position for position, episode in enumerate(table["episode_id"])}
    flags = panel[["episode_id", "knot", "defenderId", "receiver_detected", "defender_detected"]].drop_duplicates(
        ["episode_id", "knot", "defenderId"]
    )
    merged = person_rows[["episode_id", "knot", "row", "defenderId"]].merge(flags, on=["episode_id", "knot", "defenderId"], how="left")
    receiver = merged["receiver_detected"].astype("boolean").fillna(True).to_numpy(dtype=bool)
    defender = merged["defender_detected"].astype("boolean").fillna(True).to_numpy(dtype=bool)
    present = merged["episode_id"].isin(order).to_numpy() & (merged["row"].to_numpy() < shape[1])
    mask = np.zeros(shape, dtype=bool)
    episode_index = merged.loc[present, "episode_id"].map(order).to_numpy()
    mask[episode_index, merged.loc[present, "row"].to_numpy()] = ~(receiver & defender)[present]
    return mask


def lag_interval(lags: np.ndarray, coverage: float) -> dict[str, Any]:
    tail = (1 - coverage) / 2
    low, high = np.quantile(np.asarray(lags, dtype=np.int64), [tail, 1 - tail], method="inverted_cdf")
    return {"interval": [int(low), int(high)], "lags": list(range(int(low), int(high) + 1)), "resamples": int(len(lags))}
