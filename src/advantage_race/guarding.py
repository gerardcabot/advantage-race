from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

GUARDING_PARAMETERS = 2
HALF_COURT_PLAYERS = 10
HOOP_ORIGIN = (0.0, 0.0)
POSITION_PAIRS = (("defender_x", "defender_y"), ("offender_x", "offender_y"), ("ball_x", "ball_y"))


@dataclass(frozen=True)
class GuardingWeights:
    offender: float
    ball: float
    hoop: float
    n: int

    def as_dict(self) -> dict[str, float]:
        return {"offender": self.offender, "ball": self.ball, "hoop": self.hoop, "n": float(self.n)}


UNFITTED = GuardingWeights(np.nan, np.nan, np.nan, 0)


def fit_guarding_weights(samples: pd.DataFrame, hoop: tuple[float, float]) -> GuardingWeights:
    hx, hy = hoop
    target = np.concatenate([samples["defender_x"].to_numpy(float) - hx, samples["defender_y"].to_numpy(float) - hy])
    offender = np.concatenate([samples["offender_x"].to_numpy(float) - hx, samples["offender_y"].to_numpy(float) - hy])
    ball = np.concatenate([samples["ball_x"].to_numpy(float) - hx, samples["ball_y"].to_numpy(float) - hy])
    design = np.column_stack([offender, ball])
    keep = np.isfinite(target) & np.isfinite(design).all(axis=1)
    if keep.sum() <= GUARDING_PARAMETERS or np.linalg.matrix_rank(design[keep]) < GUARDING_PARAMETERS:
        return UNFITTED
    coefficients, *_ = np.linalg.lstsq(design[keep], target[keep], rcond=None)
    gamma_offender, gamma_ball = (float(value) for value in coefficients)
    return GuardingWeights(gamma_offender, gamma_ball, 1.0 - gamma_offender - gamma_ball, int(keep.sum() // 2))


def canonical_position(
    weights: GuardingWeights,
    offender_x: np.ndarray,
    offender_y: np.ndarray,
    ball_x: np.ndarray,
    ball_y: np.ndarray,
    hoop: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    x = weights.offender * np.asarray(offender_x, float) + weights.ball * np.asarray(ball_x, float) + weights.hoop * hoop[0]
    y = weights.offender * np.asarray(offender_y, float) + weights.ball * np.asarray(ball_y, float) + weights.hoop * hoop[1]
    return x, y


def hoop_centred(samples: pd.DataFrame, hoop: tuple[float, float]) -> pd.DataFrame:
    centred = samples.copy()
    for x_column, y_column in POSITION_PAIRS:
        centred[x_column] = centred[x_column].astype(float) - hoop[0]
        centred[y_column] = centred[y_column].astype(float) - hoop[1]
    return centred


def _expand(intervals: pd.DataFrame) -> pd.DataFrame:
    lengths = (intervals["endFrame"] - intervals["startFrame"] + 1).clip(lower=0).to_numpy(int)
    repeated = intervals.loc[intervals.index.repeat(lengths)]
    offsets = np.concatenate([np.arange(length) for length in lengths]) if len(lengths) else np.empty(0, dtype=int)
    return repeated.assign(frameIdx=repeated["startFrame"].to_numpy(int) + offsets).reset_index(drop=True)


def guarding_samples(
    matchups: pd.DataFrame,
    chances: pd.DataFrame,
    players: pd.DataFrame,
    frames: pd.DataFrame,
    signs: dict[tuple[int, int], float],
) -> pd.DataFrame:
    columns = ["frameIdx", "defender_x", "defender_y", "offender_x", "offender_y", "ball_x", "ball_y"]
    if matchups.empty or chances.empty:
        return pd.DataFrame(columns=columns)
    teams = chances.set_index("id")["offTeamId"]
    intervals = matchups.assign(offTeamId=matchups["chanceId"].map(teams)).dropna(subset=["offTeamId", "startFrame", "endFrame"])
    expanded = _expand(intervals[["defPlayerId", "offPlayerId", "offTeamId", "period", "startFrame", "endFrame"]])
    if expanded.empty:
        return pd.DataFrame(columns=columns)
    single = expanded.groupby(["frameIdx", "defPlayerId"])["offPlayerId"].transform("size") == 1
    expanded = expanded[single]
    expanded = expanded.assign(
        sign=[signs.get((int(p), int(t)), np.nan) for p, t in zip(expanded["period"], expanded["offTeamId"], strict=True)]
    )
    occupancy = players.groupby("frameIdx")["x"].agg(["count", "min", "max"])
    located = expanded.join(occupancy, on="frameIdx")
    all_in_half = (located["count"] == HALF_COURT_PLAYERS) & (
        ((located["sign"] > 0) & (located["max"] < 0)) | ((located["sign"] < 0) & (located["min"] > 0))
    )
    located = located[all_in_half]
    positions = players.set_index(["frameIdx", "playerId"])[["x", "y"]]
    defender = positions.reindex(pd.MultiIndex.from_arrays([located["frameIdx"], located["defPlayerId"].astype(int)])).to_numpy()
    offender = positions.reindex(pd.MultiIndex.from_arrays([located["frameIdx"], located["offPlayerId"].astype(int)])).to_numpy()
    ball = frames.set_index("frameIdx")[["ball_x", "ball_y"]].reindex(located["frameIdx"]).to_numpy()
    sign = located["sign"].to_numpy(float)
    return pd.DataFrame(
        {
            "frameIdx": located["frameIdx"].to_numpy(),
            "defender_x": defender[:, 0] * sign,
            "defender_y": defender[:, 1] * sign,
            "offender_x": offender[:, 0] * sign,
            "offender_y": offender[:, 1] * sign,
            "ball_x": ball[:, 0] * sign,
            "ball_y": ball[:, 1] * sign,
        }
    )
