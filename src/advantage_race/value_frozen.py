from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from advantage_race.closing_model import COVERAGE
from advantage_race.race_map import MAX_NEWTON_STEPS
from advantage_race.race_simulation import gate_rule
from advantage_race.value_numeric import NUMERICAL_TOLERANCE

QUANTILE_RANGE = (0.05, 0.95)
MODELS = ("M0", "M1", "M2")
COMPARISONS = {"M2_minus_M0": ("M2", "M0"), "M2_minus_M1": ("M2", "M1"), "M1_minus_M0": ("M1", "M0")}
NO_PLATEAU = "no gap separates contested from open shots"
TIE_RULE = "smallest maximiser (arbitrary convention)"
INTERVAL = ((1 - COVERAGE) / 2, 1 - (1 - COVERAGE) / 2)


@dataclass(frozen=True)
class LogisticFit:
    coefficients: np.ndarray
    converged: bool
    iterations: int
    log_likelihood: float


@dataclass(frozen=True)
class Profile:
    candidates: np.ndarray
    log_likelihood: np.ndarray
    skipped: int
    maximiser: float
    fit: LogisticFit
    at_end: bool


def log_likelihood(matrix: np.ndarray, outcome: np.ndarray, coefficients: np.ndarray) -> float:
    eta = matrix @ coefficients
    return float(outcome @ eta - np.logaddexp(0.0, eta).sum())


def fit_logistic(matrix: np.ndarray, outcome: np.ndarray, start: np.ndarray | None = None) -> LogisticFit:
    coefficients = np.zeros(matrix.shape[1]) if start is None else start.astype(float).copy()
    for iteration in range(1, MAX_NEWTON_STEPS + 1):
        probability = 1.0 / (1.0 + np.exp(-(matrix @ coefficients)))
        curvature = probability * (1.0 - probability)
        hessian = matrix.T @ (matrix * curvature[:, None])
        try:
            step = np.linalg.solve(hessian, matrix.T @ (outcome - probability))
        except np.linalg.LinAlgError:
            return LogisticFit(coefficients, False, iteration, float("nan"))
        coefficients = coefficients + step
        if not np.all(np.isfinite(coefficients)):
            return LogisticFit(coefficients, False, iteration, float("nan"))
        if np.max(np.abs(step)) < NUMERICAL_TOLERANCE:
            return LogisticFit(coefficients, True, iteration, log_likelihood(matrix, outcome, coefficients))
    return LogisticFit(coefficients, False, MAX_NEWTON_STEPS, float("nan"))


def design(frame: pd.DataFrame, model: str, threshold: float | None = None) -> np.ndarray:
    gap = frame["gap"].to_numpy(dtype=float)
    columns = [np.ones(len(frame)), np.log(frame["hoop_distance"].to_numpy(dtype=float)), frame["three"].to_numpy(dtype=float)]
    if model == "M1":
        columns.append(np.log1p(gap))
    elif model == "M2":
        if threshold is None:
            raise ValueError("M2 needs a plateau gap")
        columns.append(np.minimum(gap, threshold))
    elif model != "M0":
        raise ValueError(f"unknown frozen model {model}")
    return np.column_stack(columns)


def candidates(gap: np.ndarray) -> np.ndarray:
    low, high = np.quantile(gap, QUANTILE_RANGE)
    return np.unique(gap[(gap >= low) & (gap <= high)])


def profile(frame: pd.DataFrame) -> Profile:
    outcome = frame["outcome"].to_numpy(dtype=float)
    grid = candidates(frame["gap"].to_numpy(dtype=float))
    start = np.append(fit_logistic(design(frame, "M0"), outcome).coefficients, 0.0)
    start = start if np.all(np.isfinite(start)) else None
    values = np.full(len(grid), np.nan)
    fits: list[LogisticFit] = []
    for index, threshold in enumerate(grid):
        fit = fit_logistic(design(frame, "M2", float(threshold)), outcome, start)
        fits.append(fit)
        if fit.converged:
            values[index] = fit.log_likelihood
    if np.all(np.isnan(values)):
        raise RuntimeError("no candidate plateau gap gave a converged fit")
    best = int(np.flatnonzero(values == np.nanmax(values))[0])
    return Profile(grid, values, int(np.isnan(values).sum()), float(grid[best]), fits[best], best in (0, len(grid) - 1))


def folds(frame: pd.DataFrame) -> Iterator[tuple[Any, pd.DataFrame, pd.DataFrame]]:
    for game in sorted(frame["gameId"].unique()):
        held_out = frame["gameId"] == game
        yield game, frame[~held_out], frame[held_out]


def held_out_score(fit: LogisticFit, matrix: np.ndarray, outcome: np.ndarray) -> float:
    return log_likelihood(matrix, outcome, fit.coefficients)


def fold_scores(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    outcome = train["outcome"].to_numpy(dtype=float)
    held_out = test["outcome"].to_numpy(dtype=float)
    plateau = profile(train)
    fits = {"M0": fit_logistic(design(train, "M0"), outcome), "M1": fit_logistic(design(train, "M1"), outcome), "M2": plateau.fit}
    scores = {name: held_out_score(fit, design(test, name, plateau.maximiser), held_out) for name, fit in fits.items()}
    converged = all(fit.converged for fit in fits.values())
    return {"scores": scores, "maximiser": plateau.maximiser, "skipped": plateau.skipped, "at_end": plateau.at_end, "converged": converged}


def interval(values: np.ndarray) -> list[float]:
    return [float(value) for value in np.nanquantile(values, INTERVAL)] if len(values) else [float("nan"), float("nan")]


def estimate(frame: pd.DataFrame) -> dict[str, Any]:
    outcome = frame["outcome"].to_numpy(dtype=float)
    per_fold = {game: fold_scores(train, test) for game, train, test in folds(frame)}
    comparisons = {
        name: gate_rule({game: item["scores"][model] - item["scores"][reference] for game, item in per_fold.items()})
        for name, (model, reference) in COMPARISONS.items()
    }
    full = profile(frame)
    smooth = fit_logistic(design(frame, "M1"), outcome)
    exists = bool(comparisons["M2_minus_M0"]["passed"] and comparisons["M2_minus_M1"]["passed"])
    return {
        "shots": int(len(frame)),
        "games": int(frame["gameId"].nunique()),
        "comparisons": comparisons,
        "fold_maximisers": {str(game): item["maximiser"] for game, item in per_fold.items()},
        "fold_skipped": {str(game): item["skipped"] for game, item in per_fold.items()},
        "folds_converged": bool(all(item["converged"] for item in per_fold.values())),
        "exists": exists,
        "statement": "G*_ACB exists" if exists else NO_PLATEAU,
        "maximiser": full.maximiser,
        "maximiser_at_end": full.at_end,
        "tie_rule": TIE_RULE,
        "skipped": full.skipped,
        "gamma": float(full.fit.coefficients[-1]),
        "phi": float(smooth.coefficients[-1]),
        "coefficients": {"M2": full.fit.coefficients.tolist(), "M1": smooth.coefficients.tolist()},
        "profile": {"candidates": full.candidates.tolist(), "log_likelihood": full.log_likelihood.tolist()},
        "range": [float(full.candidates[0]), float(full.candidates[-1])],
    }


def resampled(frame: pd.DataFrame, games: np.ndarray) -> pd.DataFrame:
    by_game = {game: rows for game, rows in frame.groupby("gameId")}
    return pd.concat([by_game[game] for game in games], ignore_index=True)


def bootstrap(frame: pd.DataFrame, resamples: np.ndarray) -> dict[str, Any]:
    maximiser, gamma, phi, at_end, skipped, rows = [], [], [], [], [], []
    for games in resamples:
        sample = resampled(frame, games)
        rows.append(int(len(sample)))
        try:
            result = profile(sample)
        except RuntimeError:
            maximiser.append(float("nan"))
            gamma.append(float("nan"))
            phi.append(float("nan"))
            at_end.append(False)
            skipped.append(-1)
            continue
        smooth = fit_logistic(design(sample, "M1"), sample["outcome"].to_numpy(dtype=float))
        maximiser.append(result.maximiser)
        gamma.append(float(result.fit.coefficients[-1]))
        phi.append(float(smooth.coefficients[-1]) if smooth.converged else float("nan"))
        at_end.append(bool(result.at_end))
        skipped.append(result.skipped)
    search = candidates(frame["gap"].to_numpy(dtype=float))
    limits = interval(np.array(maximiser))
    return {
        "resamples": int(len(resamples)),
        "rows": rows,
        "maximiser": maximiser,
        "gamma": gamma,
        "phi": phi,
        "at_end": at_end,
        "skipped": skipped,
        "range": [float(search[0]), float(search[-1])],
        "maximiser_interval": limits,
        "gamma_interval": interval(np.array(gamma)),
        "phi_interval": interval(np.array(phi)),
        "at_end_share": float(np.mean(at_end)) if at_end else float("nan"),
        "interval_covers_search_range": bool(limits[0] <= search[0] and limits[1] >= search[-1]),
        "failed_resamples": int(np.isnan(maximiser).sum()),
    }


def frozen_job(frame: pd.DataFrame, resamples: np.ndarray | None = None) -> dict[str, Any]:
    result = estimate(frame)
    if resamples is not None:
        result["bootstrap"] = bootstrap(frame, resamples)
    return result


HELD_OUT_MODELS = ("M0", "M1")


def held_out_job(frame: pd.DataFrame) -> dict[str, Any]:
    predictions: dict[str, dict[str, float]] = {model: {} for model in HELD_OUT_MODELS}
    converged = True
    for _, train, test in folds(frame):
        outcome = train["outcome"].to_numpy(dtype=float)
        for model in HELD_OUT_MODELS:
            fit = fit_logistic(design(train, model), outcome)
            converged = converged and fit.converged
            probability = 1.0 / (1.0 + np.exp(-(design(test, model) @ fit.coefficients)))
            predictions[model].update({str(key): float(value) for key, value in zip(test["id"], probability, strict=True)})
    return {"predictions": predictions, "converged": bool(converged), "shots": int(len(frame))}


def bootstrap_job(frame: pd.DataFrame, resamples: np.ndarray) -> dict[str, Any]:
    return bootstrap(frame, resamples)


def single_value_profile_job(frame: pd.DataFrame) -> dict[str, Any]:
    outcome = frame["outcome"].to_numpy(dtype=float)
    gap = frame["gap"].to_numpy(dtype=float)
    base = np.column_stack([np.ones(len(frame)), np.log(frame["hoop_distance"].to_numpy(dtype=float))])
    grid = candidates(gap)
    values = np.full(len(grid), np.nan)
    slopes = np.full(len(grid), np.nan)
    for index, threshold in enumerate(grid):
        fit = fit_logistic(np.column_stack([base, np.minimum(gap, threshold)]), outcome)
        if fit.converged:
            values[index] = fit.log_likelihood
            slopes[index] = float(fit.coefficients[-1])
    result: dict[str, Any] = {
        "shots": int(len(frame)),
        "appendix_only": True,
        "note": "one point value: the point-value column of the frozen models is constant and is left out; no rule is applied",
        "skipped": int(np.isnan(values).sum()),
        "profile": {"candidates": grid.tolist(), "log_likelihood": values.tolist()},
    }
    if np.all(np.isnan(values)):
        return {**result, "maximiser": None, "gamma": None, "maximiser_at_end": None}
    best = int(np.flatnonzero(values == np.nanmax(values))[0])
    return {**result, "maximiser": float(grid[best]), "gamma": float(slopes[best]), "maximiser_at_end": best in (0, len(grid) - 1)}
