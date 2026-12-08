from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import comb
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from advantage_race.closing_model import COVERAGE, SamplerSettings
from advantage_race.race_data import THRESHOLDS_FT
from advantage_race.value_data import PLAYER_FOLDS
from advantage_race.value_label import (
    agreement,
    bootstrap_contrast,
    conditional_ml,
    conditional_tables,
    contrast_folds,
    excludes_zero,
    fit_contrast_nuts,
    gate_from_differences,
    mantel_haenszel,
    percentile_interval,
    player_log_probability,
    plug_in_fold_difference,
    quadrature_fold_difference,
    quadrature_posterior,
    random_intercept_ml,
    uncontested_share,
    with_attempts,
)
from advantage_race.value_mapping import GapMapping, isotonic_probability, label_slope, mapping_from_row
from advantage_race.value_numeric import NUMERICAL_TOLERANCE, expit
from advantage_race.value_nuts import LOWER, UPPER, diagnostics_summary

SIMULATION_SHOOTER_SD = 0.153
CORRELATION_GRID = (-0.5, 0.0, 0.5)
LABEL_EFFECT_GRID = (-0.1, 0.0, 0.1)
PLATEAUS_FT = THRESHOLDS_FT
HALF = 0.5
NORMAL_MULTIPLIER = float(norm.ppf(1 - (1 - COVERAGE) / 2))
POINT_QUANTILES = (0.05, 0.5, 0.95)
ENGINE_CHECK_TABLES = 200
ENGINE_CHECK_LARGEST_CELL = 12


@dataclass(frozen=True)
class SeasonStructure:
    players: np.ndarray
    n_1: np.ndarray
    n_0: np.ndarray
    fold: np.ndarray
    share: np.ndarray


@dataclass(frozen=True)
class ContrastTruth:
    contrast: float
    correlation: float
    omega: float
    intercept: float
    shooter_sd: float


@dataclass(frozen=True)
class ScenarioTruth:
    family: str
    name: str
    phi: float
    psi: float
    plateau_ft: float | None
    per_foot: float


@dataclass(frozen=True)
class ScenarioWorld:
    x_open: np.ndarray
    weight_open: np.ndarray
    x_contested: np.ndarray
    weight_contested: np.ndarray
    sample_x: np.ndarray
    points_x: np.ndarray
    mapping: GapMapping
    draws: pd.DataFrame


def season_structure(cells: pd.DataFrame) -> SeasonStructure:
    kept = with_attempts(cells).sort_index()
    n_1 = kept["n_1"].to_numpy(dtype=np.int64)
    n_0 = kept["n_0"].to_numpy(dtype=np.int64)
    return SeasonStructure(kept.index.to_numpy(), n_1, n_0, np.arange(len(kept)) % PLAYER_FOLDS, n_1 / (n_1 + n_0))


def _cells(structure: SeasonStructure, y_1: np.ndarray, y_0: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame(
        {"n_1": structure.n_1, "y_1": y_1, "n_0": structure.n_0, "y_0": y_0}, index=pd.Index(structure.players, name="player_id")
    )
    return frame.astype(np.int64)


def simulate_contrast_cells(structure: SeasonStructure, truth: ContrastTruth, rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray]:
    standardised = (structure.share - structure.share.mean()) / structure.share.std()
    noise = rng.normal(size=len(standardised))
    skill = truth.shooter_sd * (truth.correlation * standardised + np.sqrt(1 - truth.correlation**2) * noise)
    contrast = truth.contrast + truth.omega * rng.normal(size=len(standardised))
    y_1 = rng.binomial(structure.n_1, expit(truth.intercept + contrast + skill))
    y_0 = rng.binomial(structure.n_0, expit(truth.intercept + skill))
    return _cells(structure, y_1, y_0), skill


def pooled_log_odds_ratio(cells: pd.DataFrame) -> float:
    made_1, made_0 = float(cells["y_1"].sum()), float(cells["y_0"].sum())
    return float(np.log(made_1 / (cells["n_1"].sum() - made_1)) - np.log(made_0 / (cells["n_0"].sum() - made_0)))


def _gates(cells: pd.DataFrame) -> dict[str, Any]:
    exact: dict[int, float] = {}
    plug_in: dict[int, float] = {}
    for index, fold in contrast_folds(cells).items():
        train, test = conditional_tables(fold.train), conditional_tables(fold.test)
        exact[index] = quadrature_fold_difference(train, test)
        plug_in[index] = plug_in_fold_difference(train, test)
    gate = gate_from_differences(exact)
    secondary = gate_from_differences(plug_in)
    return {
        "gate_passed": bool(gate["passed"]),
        "fold_sum": float(gate["difference"]),
        "fold_se": float(gate["se"]),
        "plug_in_gate_passed": bool(secondary["passed"]),
        "plug_in_fold_sum": float(secondary["difference"]),
    }


def _player_resamples(players: np.ndarray, resamples: int, rng: np.random.Generator) -> list[np.ndarray]:
    return [rng.choice(players, len(players)) for _ in range(resamples)]


def estimator_seed(structure: SeasonStructure, truth: ContrastTruth, seed: int, resamples: int, estimators: bool) -> dict[str, Any]:
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    cells, _ = simulate_contrast_cells(structure, truth, rng)
    estimate = conditional_ml(conditional_tables(cells))
    result: dict[str, Any] = {
        "seed": seed,
        "contrast": truth.contrast,
        "correlation": truth.correlation,
        "omega": truth.omega,
        "conditional_ml": estimate.delta,
        "converged": estimate.converged,
        "mantel_haenszel": mantel_haenszel(cells),
        "pooled": pooled_log_odds_ratio(cells),
        **_gates(cells),
    }
    if estimators:
        result["random_intercept"] = random_intercept_ml(cells)["delta"]
        result["between_within"] = random_intercept_ml(cells, uncontested_share(cells).to_numpy(dtype=float))["delta"]
    if resamples:
        draws = bootstrap_contrast(cells, _player_resamples(structure.players, resamples, rng))
        interval = percentile_interval(draws["delta"].to_numpy())
        result["interval"] = interval
        result["interval_excludes_zero"] = excludes_zero(interval)
    return result


def nuts_agreement_seed(structure: SeasonStructure, truth: ContrastTruth, seed: int, settings: SamplerSettings) -> dict[str, Any]:
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    cells, _ = simulate_contrast_cells(structure, truth, rng)
    tables = conditional_tables(cells)
    fit = fit_contrast_nuts(tables, settings)
    return {
        "seed": seed,
        "contrast": truth.contrast,
        "diagnostics": diagnostics_summary(fit),
        **agreement(fit, quadrature_posterior(tables)),
    }


def _bias(values: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    error = values - truth
    return {"bias": float(error.mean()), "monte_carlo_se": float(error.std(ddof=1) / np.sqrt(len(error))), "sd": float(values.std(ddof=1))}


def correlation_summary(frame: pd.DataFrame) -> dict[str, Any]:
    reference = frame[frame["contrast"] == frame["contrast"].max()]
    low, high = min(CORRELATION_GRID), max(CORRELATION_GRID)
    summary: dict[str, Any] = {}
    for name in ("conditional_ml", "random_intercept", "between_within", "mantel_haenszel", "pooled"):
        if name not in frame.columns:
            continue
        by_grid = {
            f"{contrast:g}|{correlation:g}": _bias(part[name].to_numpy(), part["contrast"].to_numpy())
            for (contrast, correlation), part in frame.groupby(["contrast", "correlation"])
        }
        first = _bias(reference.loc[reference["correlation"] == low, name].to_numpy(), reference["contrast"].max())
        last = _bias(reference.loc[reference["correlation"] == high, name].to_numpy(), reference["contrast"].max())
        difference = last["bias"] - first["bias"]
        se = float(np.hypot(first["monte_carlo_se"], last["monte_carlo_se"]))
        summary[name] = {"by_grid": by_grid, "difference": difference, "se": se, "passes": bool(abs(difference) <= NORMAL_MULTIPLIER * se)}
    summary["condition_contrast"] = float(frame["contrast"].max())
    summary["condition_label"] = "one condition, computed at the reference contrast only (the largest contrast of the grid)"
    if "between_within" in frame.columns:
        summary["between_within_tolerance"] = float(np.quantile(np.abs(frame["between_within"] - frame["conditional_ml"]), UPPER))
    return summary


def rate_summary(items: list[Mapping[str, Any]]) -> dict[str, Any]:
    frame = pd.DataFrame([{key: value for key, value in item.items() if not isinstance(value, dict | list)} for item in items])
    result: dict[str, Any] = {"seeds": int(len(frame))}
    for key in ("gate_passed", "plug_in_gate_passed", "interval_excludes_zero", "average_inside", "average_below", "average_above"):
        if key in frame.columns:
            result[key] = int(frame[key].sum())
            result[f"{key}_rate"] = float(frame[key].mean())
    for key in ("conditional_ml", "fold_sum", "label_sufficient_average", "gap_only", "true_average_slope"):
        if key in frame.columns:
            result[f"mean_{key}"] = float(frame[key].mean())
            result[f"sd_{key}"] = float(frame[key].std(ddof=1)) if len(frame) > 1 else float("nan")
    if items and "points_inside" in items[0]:
        result["points_inside_rate"] = np.mean([item["points_inside"] for item in items], axis=0).tolist()
    return result


def scenario_truths(per_log_unit: float, per_foot: float) -> list[ScenarioTruth]:
    truths = []
    sizes = (("no_gap_effect", 0.0), ("half_reference", HALF * per_log_unit), ("reference", per_log_unit))
    negative, zero, positive = LABEL_EFFECT_GRID
    for name, phi in sizes:
        for psi in (zero, negative):
            truths.append(ScenarioTruth("inside", name, phi, psi, None, per_foot))
    for name, phi in (sizes[0], sizes[2]):
        truths.append(ScenarioTruth("outside_psi_positive", name, phi, positive, None, per_foot))
    for psi in (zero, negative):
        truths.append(ScenarioTruth("outside_phi_negative", "minus_half_reference", -HALF * per_log_unit, psi, None, per_foot))
    for plateau in PLATEAUS_FT:
        truths.append(ScenarioTruth("outside_plateau", f"plateau_{plateau:g}", 0.0, zero, plateau, per_foot))
    truths.append(ScenarioTruth("outside_plateau", f"plateau_{max(PLATEAUS_FT):g}", 0.0, negative, max(PLATEAUS_FT), per_foot))
    return truths


def truth_effect(truth: ScenarioTruth, x: np.ndarray) -> np.ndarray:
    if truth.plateau_ft is None:
        return truth.phi * np.asarray(x, dtype=float)
    return truth.per_foot * np.minimum(np.expm1(x), truth.plateau_ft)


def truth_derivative(truth: ScenarioTruth, x: np.ndarray) -> np.ndarray:
    if truth.plateau_ft is None:
        return np.full(np.shape(x), truth.phi, dtype=float)
    return truth.per_foot * np.exp(x) * (np.expm1(x) < truth.plateau_ft)


def scenario_world(
    frame: pd.DataFrame, mapping: GapMapping, draws: pd.DataFrame, pools: tuple[pd.DataFrame, pd.DataFrame] | None = None
) -> ScenarioWorld:
    x = np.log1p(frame["gap"].to_numpy(dtype=float))
    contested = frame["contested"].to_numpy(dtype=bool)
    if pools is None:
        x_open, x_contested = x[~contested], x[contested]
        weight_open, weight_contested = np.full(len(x_open), 1 / len(x_open)), np.full(len(x_contested), 1 / len(x_contested))
    else:
        x_open, weight_open = pools[0]["x"].to_numpy(), pools[0]["weight"].to_numpy()
        x_contested, weight_contested = pools[1]["x"].to_numpy(), pools[1]["weight"].to_numpy()
    points = np.log1p(np.quantile(frame["gap"].to_numpy(dtype=float), POINT_QUANTILES))
    return ScenarioWorld(x_open, weight_open, x_contested, weight_contested, x, points, mapping, draws.reset_index(drop=True))


def isotonic_gap_pools(frame: pd.DataFrame, isotonic: Mapping[str, np.ndarray]) -> tuple[pd.DataFrame, pd.DataFrame]:
    x = np.log1p(frame["gap"].to_numpy(dtype=float))
    probability = isotonic_probability(isotonic, x)
    return (
        pd.DataFrame({"x": x, "weight": (1 - probability) / (1 - probability).sum()}),
        pd.DataFrame({"x": x, "weight": probability / probability.sum()}),
    )


def between_group_variance(values: np.ndarray, groups: np.ndarray) -> float:
    frame = pd.DataFrame({"value": values, "group": groups})
    stats = frame.groupby("group")["value"].agg(["mean", "var", "size"])
    stats = stats[stats["size"] > 1]
    return float(max(stats["mean"].var(ddof=1) - (stats["var"] / stats["size"]).mean(), 0.0))


def _draw_cell(
    counts: np.ndarray,
    pool: np.ndarray,
    weights: np.ndarray,
    shift: np.ndarray,
    skill: np.ndarray,
    base: float,
    truth: ScenarioTruth,
    centre: float,
    rng: np.random.Generator,
) -> np.ndarray:
    player = np.repeat(np.arange(len(counts)), counts)
    x = rng.choice(pool, len(player), p=weights) + shift[player]
    made = rng.random(len(player)) < expit(base + truth_effect(truth, x) - centre + skill[player])
    return np.bincount(player, weights=made, minlength=len(counts)).astype(np.int64)


def scenario_seed(
    structure: SeasonStructure,
    world: ScenarioWorld,
    truth: ScenarioTruth,
    intercept: float,
    shooter_sd: float,
    seed: int,
    player_gap_sd: float = 0.0,
    label_shift_sd: tuple[float, float] = (0.0, 0.0),
) -> dict[str, Any]:
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    skill = rng.normal(0.0, shooter_sd, len(structure.players))
    centre = float(truth_effect(truth, world.sample_x).mean())
    shifts = [
        rng.normal(0.0, player_gap_sd, len(skill)) + rng.normal(0.0, sd) if (player_gap_sd or sd) else np.zeros(len(skill))
        for sd in label_shift_sd
    ]
    y_1 = _draw_cell(structure.n_1, world.x_open, world.weight_open, shifts[0], skill, intercept, truth, centre, rng)
    y_0 = _draw_cell(structure.n_0, world.x_contested, world.weight_contested, shifts[1], skill, intercept + truth.psi, truth, centre, rng)
    cells = _cells(structure, y_1, y_0)
    estimate = conditional_ml(conditional_tables(cells))
    draws = bootstrap_contrast(cells, _player_resamples(structure.players, len(world.draws), rng))["delta"].to_numpy()
    interval = percentile_interval(draws)
    mappings = [mapping_from_row(row) for row in world.draws.to_dict("records")]
    true_label_slope = label_slope(world.mapping, world.sample_x)
    true_average = float((truth_derivative(truth, world.sample_x) - truth.psi * true_label_slope).mean())
    true_points = truth_derivative(truth, world.points_x) - truth.psi * label_slope(world.mapping, world.points_x)
    lower = draws * np.array([label_slope(mapping, world.sample_x).mean() for mapping in mappings])
    upper = draws / np.array([mapping.delta for mapping in mappings])
    upper_limit = float(np.nanquantile(upper, UPPER))
    lower_limit = float(np.nanquantile(lower, LOWER))
    points_inside = []
    for index, x in enumerate(world.points_x):
        at_point = draws * np.array([label_slope(mapping, np.array([x]))[0] for mapping in mappings])
        points_inside.append(bool(np.nanquantile(at_point, LOWER) <= true_points[index] <= upper_limit))
    return {
        "seed": seed,
        "family": truth.family,
        "truth": truth.name,
        "psi": truth.psi,
        "conditional_ml": estimate.delta,
        **_gates(cells),
        "interval": interval,
        "interval_excludes_zero": excludes_zero(interval),
        "true_average_slope": true_average,
        "label_sufficient_average": float(estimate.delta * true_label_slope.mean()),
        "gap_only": float(estimate.delta / world.mapping.delta),
        "average_inside": bool(lower_limit <= true_average <= upper_limit),
        "average_below": bool(true_average < lower_limit),
        "average_above": bool(true_average > upper_limit),
        "true_points": true_points.tolist(),
        "points_inside": points_inside,
    }


def _enumerated(n_1: int, y_1: int, n_0: int, y_0: int, delta: float) -> float:
    total = y_1 + y_0
    weights = {k: comb(n_1, k) * comb(n_0, total - k) * np.exp(k * delta) for k in range(max(0, total - n_0), min(n_1, total) + 1)}
    return float(np.log(weights[y_1] / sum(weights.values())))


def engine_checks(rng: np.random.Generator) -> dict[str, Any]:
    n_1 = rng.integers(0, ENGINE_CHECK_LARGEST_CELL, ENGINE_CHECK_TABLES)
    n_0 = rng.integers(0, ENGINE_CHECK_LARGEST_CELL, ENGINE_CHECK_TABLES)
    cells = pd.DataFrame({"n_1": n_1, "y_1": rng.binomial(n_1, HALF), "n_0": n_0, "y_0": rng.binomial(n_0, HALF)})
    delta = float(rng.normal())
    got = player_log_probability(conditional_tables(cells), np.array([delta]))[0]
    expected = np.array([_enumerated(*row, delta) for row in cells.to_numpy()])
    difference = float(np.abs(got - expected).max())
    return {
        "tables": ENGINE_CHECK_TABLES,
        "max_abs_difference": difference,
        "conditional_equals_enumeration": bool(difference < NUMERICAL_TOLERANCE),
    }
