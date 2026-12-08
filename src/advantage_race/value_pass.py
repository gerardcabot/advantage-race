from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from advantage_race.race_map import fit_race_map, map_params
from advantage_race.race_model import ModelShape, RaceDesign, log_probabilities
from advantage_race.race_simulation import calibration_threshold, gate_rule
from advantage_race.value_drive import CHANCE, POSSESSION, leave_one_game_out, mean_resamples
from advantage_race.value_nuts import interval

POINT_COLUMNS = {POSSESSION: "possession_points_after_catch", CHANCE: "chance_points_after_catch"}
PV0 = "PV0"
PV1 = "PV1"
PV2 = "PV2"
MODELS = (PV0, PV1, PV2)
MODEL_COLUMNS: dict[str, tuple[str, ...]] = {
    PV0: (),
    PV1: ("shot_clock", "shot_clock_missing"),
    PV2: ("shot_clock", "shot_clock_missing", "log1p_next_gap", "log_next_hoop_distance", "next_missing"),
}
CONTINUOUS = ("shot_clock", "log1p_next_gap", "log_next_hoop_distance")
COMPARISONS = ((PV1, PV0), (PV2, PV1))
CONSTANT_LABEL = "constant by declaration"
NULL_BY_POSSESSION = "possession"
NULL_BY_EPISODE = "episode"
NULL_UNITS = (NULL_BY_POSSESSION, NULL_BY_EPISODE)
STATE_DEPENDENT = "a state-dependent pass value is supported by the ten games"
NOT_CALIBRATED = "rule not calibrated"
POPULATION = "pass-decision catch episodes of the ten games"
LIMITS = (
    "passes are chosen, so the value is not what a shooter would have obtained by passing",
    "a constant cannot rank passes",
    "ten games",
    "episodes of one possession share an outcome; the per-game bootstrap covers this dependence",
)

Categories = tuple[tuple[float, ...], ...]


def point_column(horizon: str) -> str:
    if horizon not in POINT_COLUMNS:
        raise ValueError(f"horizon must be one of {tuple(POINT_COLUMNS)}, not {horizon!r}")
    return POINT_COLUMNS[horizon]


def pass_value(passes: pd.DataFrame, horizon: str, order: Sequence[object], resamples: np.ndarray) -> dict[str, Any]:
    values = passes[point_column(horizon)].to_numpy(dtype=float)
    games = passes["gameId"].to_numpy()
    draws = mean_resamples(values, games, order, resamples)
    observed, counts = np.unique(values, return_counts=True)
    return {
        "horizon": horizon,
        "label": CONSTANT_LABEL,
        "causal": False,
        "population": POPULATION,
        "limits": list(LIMITS),
        "episodes": int(len(values)),
        "estimate": float(values.mean()),
        "interval": interval(draws),
        "resamples": draws,
        "distribution": {f"{value:g}": int(count) for value, count in zip(observed, counts, strict=True)},
        "leave_one_game_out": leave_one_game_out(values, games, order),
    }


def horizon_difference(passes: pd.DataFrame, order: Sequence[object], resamples: np.ndarray) -> dict[str, Any]:
    values = (passes[point_column(POSSESSION)] - passes[point_column(CHANCE)]).to_numpy(dtype=float)
    draws = mean_resamples(values, passes["gameId"].to_numpy(), order, resamples)
    return {
        "quantity": "PV0-possession minus PV0-chance",
        "estimate": float(values.mean()),
        "interval": interval(draws),
        "resamples": draws,
    }


def coefficients_per_category(model: str = PV2) -> int:
    return 1 + len(MODEL_COLUMNS[model])


def merge_categories(points: np.ndarray, minimum: int) -> Categories:
    observed, counts = np.unique(np.asarray(points, dtype=float), return_counts=True)
    groups = [[float(value)] for value in observed]
    sizes = [int(count) for count in counts]
    while len(groups) > 1:
        rare = [index for index, size in enumerate(sizes) if size < minimum]
        if not rare:
            break
        index = rare[-1]
        target = index - 1 if index > 0 else 1
        low, high = sorted((index, target))
        groups[low] = groups[low] + groups[high]
        sizes[low] = sizes[low] + sizes[high]
        del groups[high], sizes[high]
    return tuple(tuple(group) for group in groups)


def category_codes(points: np.ndarray, categories: Categories) -> np.ndarray:
    lookup = {value: index for index, group in enumerate(categories) for value in group}
    highest = len(categories) - 1
    return np.array([lookup.get(float(value), highest if value > categories[-1][-1] else 0) for value in points], dtype=np.int32)


def category_label(group: Sequence[float]) -> str:
    return "+".join(f"{value:g}" for value in group)


@dataclass(frozen=True)
class PassScaling:
    means: dict[str, float]
    scales: dict[str, float]


def raw_columns(passes: pd.DataFrame) -> pd.DataFrame:
    missing_next = passes["next_missing"].to_numpy(dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = np.where(missing_next, np.nan, np.log1p(passes["next_gap"].to_numpy(dtype=float)))
        hoop = np.where(missing_next, np.nan, np.log(passes["next_hoop_distance"].to_numpy(dtype=float)))
    return pd.DataFrame(
        {
            "shot_clock": passes["shot_clock"].to_numpy(dtype=float),
            "shot_clock_missing": passes["shot_clock"].isna().to_numpy(dtype=float),
            "log1p_next_gap": gap,
            "log_next_hoop_distance": hoop,
            "next_missing": missing_next.astype(float),
        }
    )


def fit_scaling(passes: pd.DataFrame) -> PassScaling:
    raw = raw_columns(passes)
    return PassScaling(
        {name: float(raw[name].mean()) for name in CONTINUOUS},
        {name: float(raw[name].std(ddof=1)) for name in CONTINUOUS},
    )


def design_matrix(passes: pd.DataFrame, model: str, scaling: PassScaling) -> np.ndarray:
    raw = raw_columns(passes)
    columns = []
    for name in MODEL_COLUMNS[model]:
        values = raw[name].to_numpy(dtype=float)
        if name in CONTINUOUS:
            values = np.nan_to_num((values - scaling.means[name]) / scaling.scales[name], nan=0.0)
        columns.append(values)
    return np.column_stack(columns) if columns else np.zeros((len(passes), 0))


def pass_design(passes: pd.DataFrame, horizon: str, model: str, scaling: PassScaling, categories: Categories) -> RaceDesign:
    count = len(passes)
    return RaceDesign(
        cause=category_codes(passes[point_column(horizon)].to_numpy(dtype=float), categories),
        row=np.zeros(count, dtype=np.int32),
        episode=np.arange(count, dtype=np.int32),
        fixed=design_matrix(passes, model, scaling),
        groups={},
        columns=MODEL_COLUMNS[model],
        smooth=(),
        causes=tuple(category_label(group) for group in categories[1:]),
        levels={},
        episode_ids=tuple(str(value) for value in passes["episode_id"]),
        row_games=passes["gameId"].to_numpy(),
        n_rows=1,
        step_s=float("nan"),
    )


def pass_shape(design: RaceDesign) -> ModelShape:
    counts = np.bincount(design.cause, minlength=design.n_causes + 1).astype(float)
    if (counts == 0).any():
        raise ValueError(f"a category has no training episode: {counts.astype(int).tolist()}")
    return ModelShape(
        n_causes=design.n_causes,
        n_fixed=design.fixed.shape[1],
        smooth=(),
        sizes=(),
        n_rows=1,
        step_s=float("nan"),
        centres=tuple(float(value) for value in np.log(counts[1:] / counts[0])),
        walk_scale=float("nan"),
        group_names=(),
    )


def category_values(points: np.ndarray, categories: Categories) -> np.ndarray:
    codes = category_codes(points, categories)
    return np.array(
        [float(np.mean(points[codes == index])) if (codes == index).any() else float("nan") for index in range(len(categories))]
    )


@dataclass(frozen=True)
class PassFit:
    model: str
    horizon: str
    categories: Categories
    scaling: PassScaling
    coefficients: np.ndarray
    values: np.ndarray
    converged: bool
    failure: str | None

    def probabilities(self, passes: pd.DataFrame) -> np.ndarray:
        matrix = np.column_stack([np.ones(len(passes)), design_matrix(passes, self.model, self.scaling)])
        eta = np.column_stack([np.zeros(len(passes)), matrix @ self.coefficients.T])
        eta = eta - eta.max(axis=1, keepdims=True)
        weights = np.exp(eta)
        return weights / weights.sum(axis=1, keepdims=True)

    def expected_points(self, passes: pd.DataFrame) -> np.ndarray:
        return self.probabilities(passes) @ self.values


def fit_pass_model(train: pd.DataFrame, horizon: str, model: str, categories: Categories) -> tuple[PassFit, RaceDesign, ModelShape, Any]:
    scaling = fit_scaling(train)
    design = pass_design(train, horizon, model, scaling, categories)
    shape = pass_shape(design)
    fit = fit_race_map(design, shape)
    values = category_values(train[point_column(horizon)].to_numpy(dtype=float), categories)
    return PassFit(model, horizon, categories, scaling, fit.coefficients, values, fit.converged, fit.failure), design, shape, fit


def held_out_log_scores(train: pd.DataFrame, test: pd.DataFrame, horizon: str, model: str, categories: Categories) -> dict[str, Any]:
    try:
        fitted, design, shape, fit = fit_pass_model(train, horizon, model, categories)
    except ValueError as error:
        return {"model": model, "converged": False, "failure": str(error), "elpd": float("nan")}
    if not fit.converged:
        return {"model": model, "converged": False, "failure": fit.failure, "elpd": float("nan")}
    held_out = pass_design(test, horizon, model, fitted.scaling, categories)
    log_probability = log_probabilities(map_params(fit, design, shape), held_out)[0]
    scores = np.take_along_axis(log_probability, held_out.cause[:, None].astype(int), axis=1)[:, 0]
    return {
        "model": model,
        "converged": True,
        "failure": None,
        "elpd": float(scores.sum()),
        "per_episode": scores.tolist(),
        "expected_points": fitted.expected_points(test).tolist(),
        "laml": fit.laml,
        "outer_iterations": fit.outer_iterations,
    }


@dataclass(frozen=True)
class PassFoldJob:
    passes: pd.DataFrame
    game: object
    horizon: str
    categories: Categories
    models: tuple[str, ...] = MODELS


def pass_fold_job(job: PassFoldJob) -> dict[str, Any]:
    held = (job.passes["gameId"] == job.game).to_numpy()
    train = job.passes[~held].reset_index(drop=True)
    test = job.passes[held].reset_index(drop=True)
    return {
        "game": str(job.game),
        "horizon": job.horizon,
        "categories": [list(group) for group in job.categories],
        "train_episodes": int(len(train)),
        "episode_ids": [str(value) for value in test["episode_id"]],
        "realised_points": test[point_column(job.horizon)].astype(float).tolist(),
        "models": {model: held_out_log_scores(train, test, job.horizon, model, job.categories) for model in job.models},
    }


def pass_comparisons(folds: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for model, reference in COMPARISONS:
        converged = all(fold["models"][name]["converged"] for fold in folds for name in (model, reference))
        differences = {fold["game"]: fold["models"][model]["elpd"] - fold["models"][reference]["elpd"] for fold in folds}
        result[f"{model}_vs_{reference}"] = {**gate_rule(differences), "converged": bool(converged), "folds": "games"}
    return result


def pass_statement(
    comparisons: Mapping[str, Mapping[str, Any]], null_passes: Mapping[str, int] | None, null_seeds: int | None
) -> dict[str, Any]:
    if null_passes is not None and null_seeds is not None:
        threshold = calibration_threshold(null_seeds)
        if any(count >= threshold for count in null_passes.values()):
            return {"outcome": NOT_CALIBRATED, "sentence": None, "deliver_pv2": False}
    converged = all(item["converged"] for item in comparisons.values())
    supported = converged and any(item["passed"] for item in comparisons.values())
    return {
        "outcome": "supported" if supported else "not supported",
        "sentence": STATE_DEPENDENT if supported else None,
        "deliver_pv2": supported,
    }


def regression_line(predicted: np.ndarray, realised: np.ndarray) -> tuple[float, float]:
    centred = predicted - predicted.mean()
    slope = float((centred * (realised - realised.mean())).sum() / np.square(centred).sum())
    return float(realised.mean() - slope * predicted.mean()), slope


def calibration(folds: Sequence[Mapping[str, Any]], order: Sequence[object], resamples: np.ndarray, model: str = PV2) -> dict[str, Any]:
    by_game = {fold["game"]: fold for fold in folds if fold["models"][model]["converged"]}
    predicted = {game: np.asarray(fold["models"][model]["expected_points"], dtype=float) for game, fold in by_game.items()}
    realised = {game: np.asarray(fold["realised_points"], dtype=float) for game, fold in by_game.items()}
    names = [str(game) for game in order if str(game) in by_game]
    intercept, slope = regression_line(
        np.concatenate([predicted[name] for name in names]), np.concatenate([realised[name] for name in names])
    )
    draws = []
    for chosen in resamples:
        picked = [str(order[index]) for index in chosen if str(order[index]) in by_game]
        draws.append(
            regression_line(np.concatenate([predicted[name] for name in picked]), np.concatenate([realised[name] for name in picked]))
        )
    values = np.array(draws)
    return {
        "model": model,
        "games": len(names),
        "intercept": intercept,
        "slope": slope,
        "intercept_interval": interval(values[:, 0]),
        "slope_interval": interval(values[:, 1]),
    }


def fitted_function(passes: pd.DataFrame, horizon: str, categories: Categories, model: str = PV2) -> dict[str, Any]:
    fitted, _, _, fit = fit_pass_model(passes, horizon, model, categories)
    return {
        "model": model,
        "horizon": horizon,
        "converged": fitted.converged,
        "failure": fitted.failure,
        "categories": [list(group) for group in categories],
        "category_values": fitted.values.tolist(),
        "columns": ["intercept", *MODEL_COLUMNS[model]],
        "coefficients": fitted.coefficients.tolist(),
        "scaling": {"means": fitted.scaling.means, "scales": fitted.scaling.scales},
        "fitted_expected_points": fitted.expected_points(passes).tolist(),
        "laml": fit.laml,
    }


@dataclass(frozen=True)
class NullSimulationJob:
    passes: pd.DataFrame
    horizon: str
    categories: Categories
    seed: np.random.SeedSequence
    unit: str


def simulated_points(passes: pd.DataFrame, horizon: str, unit: str, rng: np.random.Generator) -> np.ndarray:
    points = passes[point_column(horizon)].to_numpy(dtype=float)
    if unit == NULL_BY_EPISODE:
        return rng.choice(points, size=len(points), replace=True)
    if unit != NULL_BY_POSSESSION:
        raise ValueError(f"unit must be one of {NULL_UNITS}, not {unit!r}")
    if passes["possessionId"].isna().any():
        raise ValueError("every pass episode needs a possession to draw the null outcome by possession")
    possession = passes.groupby(["gameId", "possessionId"], sort=False).ngroup().to_numpy()
    return rng.choice(points, size=int(possession.max()) + 1, replace=True)[possession]


def null_simulation_job(job: NullSimulationJob) -> dict[str, Any]:
    rng = np.random.default_rng(job.seed)
    simulated = job.passes.copy()
    simulated[point_column(job.horizon)] = simulated_points(job.passes, job.horizon, job.unit, rng)
    folds = [pass_fold_job(PassFoldJob(simulated, game, job.horizon, job.categories)) for game in sorted(simulated["gameId"].unique())]
    comparisons = pass_comparisons(folds)
    return {
        "horizon": job.horizon,
        "unit": job.unit,
        "passed": {name: bool(item["passed"] and item["converged"]) for name, item in comparisons.items()},
        "difference": {name: float(item["difference"]) for name, item in comparisons.items()},
        "converged": {name: bool(item["converged"]) for name, item in comparisons.items()},
    }


def null_summary(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    names = sorted(items[0]["passed"]) if items else []
    return {
        "unit": items[0]["unit"] if items else None,
        "seeds": len(items),
        "calibration_threshold": calibration_threshold(len(items)),
        "passes": {name: int(sum(bool(item["passed"][name]) for item in items)) for name in names},
        "not_converged": {name: int(sum(not item["converged"][name] for item in items)) for name in names},
    }
