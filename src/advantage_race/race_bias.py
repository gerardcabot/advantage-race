from __future__ import annotations

import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

from advantage_race.closing_model import COVERAGE
from advantage_race.geometry import pair_geometry

Structure = Literal["offset", "ornstein_uhlenbeck", "squared_exponential"]
STRUCTURES: tuple[Structure, ...] = ("offset", "ornstein_uhlenbeck", "squared_exponential")
CALIBRATION_SEED = 0
AXES = ("x", "y")
WHITE_SECOND_DIFFERENCE = 6.0
ROOT_XTOL = float(inspect.signature(brentq).parameters["xtol"].default)
ROOT_RTOL = float(inspect.signature(brentq).parameters["rtol"].default)
BISECTION_STEPS = int(np.finfo(float).nmant) + 1
SIGMA_QUANTILES = (0.25, 0.5, 0.75)


@dataclass(frozen=True)
class Positions:
    episode: np.ndarray
    row: np.ndarray
    defender: np.ndarray
    receiver_xy: np.ndarray
    receiver_v: np.ndarray
    receiver_sigma: np.ndarray
    defender_xy: np.ndarray
    defender_v: np.ndarray
    defender_sigma: np.ndarray
    receiver_series: np.ndarray
    defender_series: np.ndarray
    series_sigma: np.ndarray
    series_length: np.ndarray
    n_series: int
    length: int
    key: pd.DataFrame


def positions(pairs: pd.DataFrame) -> Positions:
    ordered = pairs.sort_values(["episode_id", "row", "defenderId"]).reset_index(drop=True)
    episode_codes, _ = pd.factorize(ordered["episode_id"].astype(str), sort=True)
    defender_codes = ordered.groupby(["episode_id", "defenderId"], sort=True).ngroup().to_numpy()
    n_receivers = int(episode_codes.max()) + 1
    n_series = n_receivers + int(defender_codes.max()) + 1
    receiver_rows = ordered.assign(series=episode_codes).drop_duplicates(["series", "row"])
    defender_rows = ordered.assign(series=n_receivers + defender_codes)
    series_sigma = np.zeros(n_series)
    series_length = np.zeros(n_series, dtype=int)
    for frame, column in ((receiver_rows, "receiver_sigma"), (defender_rows, "defender_sigma")):
        grouped = frame.groupby("series")
        median = grouped[column].median()
        last = grouped["row"].max()
        series_sigma[median.index.to_numpy()] = median.to_numpy(dtype=float)
        series_length[last.index.to_numpy()] = last.to_numpy(dtype=int) + 2
    return Positions(
        episode=episode_codes,
        row=ordered["row"].to_numpy(dtype=int),
        defender=ordered["defenderId"].to_numpy(),
        receiver_xy=ordered[["receiver_x", "receiver_y"]].to_numpy(dtype=float),
        receiver_v=ordered[["receiver_vx", "receiver_vy"]].to_numpy(dtype=float),
        receiver_sigma=ordered["receiver_sigma"].to_numpy(dtype=float),
        defender_xy=ordered[["defender_x", "defender_y"]].to_numpy(dtype=float),
        defender_v=ordered[["defender_vx", "defender_vy"]].to_numpy(dtype=float),
        defender_sigma=ordered["defender_sigma"].to_numpy(dtype=float),
        receiver_series=episode_codes,
        defender_series=n_receivers + defender_codes,
        series_sigma=series_sigma,
        series_length=series_length,
        n_series=n_series,
        length=int(series_length.max()),
        key=ordered[["episode_id", "row", "defenderId", "closest"]],
    )


def second_difference_variance(structure: Structure, correlation: np.ndarray) -> np.ndarray:
    lag_one = np.asarray(correlation, dtype=float)
    if structure == "squared_exponential":
        return WHITE_SECOND_DIFFERENCE - 8 * lag_one + 2 * lag_one**4
    return WHITE_SECOND_DIFFERENCE - 8 * lag_one + 2 * lag_one**2


def lag_one_correlation(structure: Structure, roughness: float, sigma: np.ndarray) -> np.ndarray:
    sigma = np.asarray(sigma, dtype=float)
    if structure == "offset" or roughness <= 0:
        return np.ones_like(sigma)
    share = np.divide(roughness, np.square(sigma), out=np.full(sigma.shape, np.inf), where=sigma > 0)
    target = np.minimum(share, WHITE_SECOND_DIFFERENCE)
    if structure == "ornstein_uhlenbeck":
        return 2 - np.sqrt(1 + target / 2)
    if structure == "squared_exponential":
        low = np.zeros_like(target)
        high = np.ones_like(target)
        for _ in range(BISECTION_STEPS):
            middle = (low + high) / 2
            above = second_difference_variance(structure, middle) > target
            low = np.where(above, middle, low)
            high = np.where(above, high, middle)
        return (low + high) / 2
    raise ValueError(f"unknown structure {structure!r}; expected one of {STRUCTURES}")


def correlation_scale_s(structure: Structure, correlation: np.ndarray, step_s: float) -> np.ndarray:
    lag_one = np.asarray(correlation, dtype=float)
    with np.errstate(divide="ignore"):
        log_correlation = np.log(lag_one)
    if structure == "ornstein_uhlenbeck":
        return np.divide(-step_s, log_correlation, out=np.full(lag_one.shape, np.inf), where=log_correlation < 0)
    if structure == "squared_exponential":
        return np.divide(step_s, np.sqrt(-2 * log_correlation), out=np.full(lag_one.shape, np.inf), where=log_correlation < 0)
    return np.full(lag_one.shape, np.inf)


def unit_process(structure: Structure, correlation: np.ndarray, innovations: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    if structure == "offset":
        return np.repeat(innovations[..., :1], innovations.shape[-1], axis=-1)
    lag_one = np.asarray(correlation, dtype=float)
    if structure == "ornstein_uhlenbeck":
        values = np.empty_like(innovations)
        values[..., 0] = innovations[..., 0]
        scale = np.sqrt(1 - lag_one**2)
        for position in range(1, innovations.shape[-1]):
            values[..., position] = lag_one * values[..., position - 1] + scale * innovations[..., position]
        return values
    if structure == "squared_exponential":
        values = np.zeros_like(innovations)
        lengths = np.asarray(lengths, dtype=int)
        for size in np.unique(lengths):
            series = np.flatnonzero(lengths == size)
            lags = np.square(np.subtract.outer(np.arange(size), np.arange(size)))
            covariance = np.power(lag_one[series][:, None, None], lags[None, :, :])
            eigenvalues, vectors = np.linalg.eigh(covariance)
            root = np.einsum("sik,sk,sjk->sij", vectors, np.sqrt(np.clip(eigenvalues, 0.0, None)), vectors)
            values[..., series, :size] = np.einsum("sij,...sj->...si", root, innovations[..., series, :size])
        return values
    raise ValueError(f"unknown structure {structure!r}; expected one of {STRUCTURES}")


def structure_process(structure: Structure, roughness: float, data: Positions, innovations: np.ndarray) -> np.ndarray:
    return unit_process(structure, lag_one_correlation(structure, roughness, data.series_sigma), innovations, data.series_length)


def innovations(data: Positions, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(len(AXES), data.n_series, data.length))


@dataclass(frozen=True)
class Perturbed:
    receiver_xy: np.ndarray
    receiver_v: np.ndarray
    defender_xy: np.ndarray
    defender_v: np.ndarray


def perturb(data: Positions, process: np.ndarray, step_s: float) -> Perturbed:
    def shifted(series: np.ndarray, xy: np.ndarray, velocity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scale = data.series_sigma[series][:, None]
        now = np.stack([process[axis, series, data.row + 1] for axis in range(len(AXES))], axis=1) * scale
        earlier = np.stack([process[axis, series, data.row] for axis in range(len(AXES))], axis=1) * scale
        return xy + now, velocity + (now - earlier) / step_s

    receiver_xy, receiver_v = shifted(data.receiver_series, data.receiver_xy, data.receiver_v)
    defender_xy, defender_v = shifted(data.defender_series, data.defender_xy, data.defender_v)
    return Perturbed(receiver_xy, receiver_v, defender_xy, defender_v)


def unperturbed(data: Positions) -> Perturbed:
    return Perturbed(data.receiver_xy, data.receiver_v, data.defender_xy, data.defender_v)


def pair_values(data: Positions, perturbed: Perturbed) -> pd.DataFrame:
    geometry = pair_geometry(
        (
            perturbed.receiver_xy[:, 0],
            perturbed.receiver_xy[:, 1],
            perturbed.receiver_v[:, 0],
            perturbed.receiver_v[:, 1],
            data.receiver_sigma,
        ),
        (
            perturbed.defender_xy[:, 0],
            perturbed.defender_xy[:, 1],
            perturbed.defender_v[:, 0],
            perturbed.defender_v[:, 1],
            data.defender_sigma,
        ),
        (0.0, 0.0),
    )
    distance = geometry.distance
    unit = (perturbed.defender_xy - perturbed.receiver_xy) / np.where(distance > 0, distance, np.nan)[:, None]
    return data.key.assign(
        distance=distance,
        approach_speed=geometry.approach_speed,
        defender_part=-(unit * perturbed.defender_v).sum(axis=1),
        receiver_part=(unit * perturbed.receiver_v).sum(axis=1),
    )


def closest_rows(values: pd.DataFrame) -> pd.DataFrame:
    finite = values[np.isfinite(values["distance"].to_numpy(dtype=float))]
    best = finite.loc[finite.groupby(["episode_id", "row"])["distance"].idxmin()]
    return best.rename(columns={"distance": "gap"}).reset_index(drop=True)


def perturbed_rows(rows: pd.DataFrame, data: Positions, process: np.ndarray, step_s: float) -> pd.DataFrame:
    closest = closest_rows(pair_values(data, perturb(data, process, step_s)))
    replaced = closest.set_index(["episode_id", "row"])[["gap", "approach_speed", "defender_part", "receiver_part", "defenderId"]]
    keyed = rows.set_index(["episode_id", "row"])
    updated = keyed.drop(columns=list(replaced.columns)).join(replaced, how="left")
    return updated.reset_index()


def error_rate_change_variance(data: Positions, process: np.ndarray, step_s: float, base: np.ndarray | None = None) -> float:
    reference = pair_values(data, unperturbed(data))["approach_speed"].to_numpy(dtype=float) if base is None else base
    noisy = pair_values(data, perturb(data, process, step_s))
    frame = data.key.assign(error=noisy["approach_speed"].to_numpy(dtype=float) - reference)
    true_closest = frame[frame["closest"].eq(True)].sort_values(["episode_id", "row"])
    grouped = true_closest.groupby("episode_id")
    same = grouped["defenderId"].shift().eq(true_closest["defenderId"]) & grouped["row"].shift().eq(true_closest["row"] - 1)
    change = true_closest["error"] - grouped["error"].shift()
    valid = same & change.notna()
    return float(change[valid].var())


def roughness_bracket(data: Positions) -> tuple[float, float]:
    return 0.0, WHITE_SECOND_DIFFERENCE * float(np.max(np.square(data.series_sigma)))


def calibrate(structure: Structure, data: Positions, target: float, step_s: float, seed: int = CALIBRATION_SEED) -> float:
    if structure == "offset":
        return 0.0
    noise = innovations(data, seed)
    base = pair_values(data, unperturbed(data))["approach_speed"].to_numpy(dtype=float)

    def excess(roughness: float) -> float:
        return error_rate_change_variance(data, structure_process(structure, roughness, data, noise), step_s, base) - target

    low, high = roughness_bracket(data)
    if not excess(low) < 0 < excess(high):
        return float("nan")
    return float(brentq(excess, low, high, xtol=ROOT_XTOL, rtol=ROOT_RTOL))


def implied_scales(structure: Structure, roughness: float, data: Positions, step_s: float) -> dict[str, float]:
    quantiles = np.quantile(data.series_sigma[data.series_sigma > 0], SIGMA_QUANTILES)
    scales = correlation_scale_s(structure, lag_one_correlation(structure, roughness, quantiles), step_s)
    return {f"sigma_q{quantile:g}": float(value) for quantile, value in zip(SIGMA_QUANTILES, quantiles, strict=True)} | {
        f"scale_s_at_sigma_q{quantile:g}": float(value) for quantile, value in zip(SIGMA_QUANTILES, scales, strict=True)
    }


def shift_summary(unperturbed_values: np.ndarray, perturbed_values: np.ndarray) -> dict[str, float]:
    difference = np.asarray(perturbed_values, dtype=float) - np.asarray(unperturbed_values, dtype=float)
    finite = difference[np.isfinite(difference)]
    if not len(finite):
        return {"mean_shift": float("nan"), "mc_se": float("nan"), "replicates": 0}
    base_mean = float(np.nanmean(unperturbed_values))
    return {
        "mean_shift": float(finite.mean()),
        "mc_se": float(finite.std(ddof=1) / np.sqrt(len(finite))) if len(finite) > 1 else float("nan"),
        "mean_unperturbed": base_mean,
        "mean_perturbed": float(np.nanmean(perturbed_values)),
        "ratio_of_means": float(np.nanmean(perturbed_values) / base_mean) if base_mean != 0 else float("nan"),
        "replicates": int(len(finite)),
    }


def structure_disagreement(shifts: Mapping[str, Mapping[str, float]]) -> list[dict[str, Any]]:
    threshold = float(norm.ppf(1 - (1 - COVERAGE) / 2))
    flagged = []
    names = sorted(shifts)
    for first_position, first in enumerate(names):
        for second in names[first_position + 1 :]:
            left, right = shifts[first], shifts[second]
            se = float(np.hypot(left["mc_se"], right["mc_se"]))
            difference = left["mean_shift"] - right["mean_shift"]
            if np.isfinite(se) and se > 0 and abs(difference) > threshold * se:
                flagged.append({"structures": [first, second], "difference": float(difference), "se": se, "z": float(difference / se)})
    return flagged
