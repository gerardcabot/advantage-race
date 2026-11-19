from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from advantage_race.race_data import CAUSES, RECOVERED
from advantage_race.race_model import (
    DRAW_CHUNK,
    Params,
    RaceDesign,
    RaceScaling,
    grid_design,
    hazards,
    n_param_draws,
    population_codes,
    subset_params,
    unseen_code,
)

GAP_QUANTILES = (0.25, 0.5, 0.75)
SURFACE_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
PATH_QUANTILES = (0.25, 0.5, 0.75)
INTERVAL = (0.025, 0.5, 0.975)


def standardised(scaling: RaceScaling, name: str, value: float) -> float:
    if name in scaling.scales:
        return (value - scaling.means[name]) / scaling.scales[name]
    return value


def context_vector(columns: Sequence[str], scaling: RaceScaling, raw: Mapping[str, float]) -> np.ndarray:
    vector = np.zeros(len(columns))
    for position, name in enumerate(columns):
        if name in raw:
            vector[position] = standardised(scaling, name, raw[name])
    return vector


def hazard_draws(params: Params, template: RaceDesign, fixed: np.ndarray, groups: Mapping[str, int] | None = None) -> np.ndarray:
    n = len(fixed)
    codes = population_codes(template.levels, n, groups)
    design = grid_design(template, fixed, np.arange(n), codes)
    pieces = []
    for low in range(0, n_param_draws(params), DRAW_CHUNK):
        chunk = subset_params(params, np.arange(low, min(low + DRAW_CHUNK, n_param_draws(params))))
        pieces.append(hazards(chunk, design))
    return np.concatenate(pieces, axis=0)


def competing_curves(hazard: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    total = hazard.sum(axis=-1)
    survival = np.cumprod(1 - total, axis=-1)
    before = np.concatenate([np.ones((*survival.shape[:-1], 1)), survival[..., :-1]], axis=-1)
    incidence = np.cumsum(before[..., None] * hazard, axis=-2)
    return survival, incidence


def from_catch(time_zero: np.ndarray, survival: np.ndarray, incidence: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    undecided = 1 - time_zero.sum(axis=-1)
    return time_zero[:, None, :] + undecided[:, None, None] * incidence, undecided[:, None] * survival


@dataclass(frozen=True)
class IllnessDeath:
    open: np.ndarray
    contested: np.ndarray
    decided_open: np.ndarray
    decided_contested: np.ndarray
    recovered: np.ndarray


def illness_death(open_hazard: np.ndarray, contested_hazard: np.ndarray, start_open: float | np.ndarray) -> IllnessDeath:
    n_draws, n_rows, n_open = open_hazard.shape
    n_causes = contested_hazard.shape[2]
    if n_open != n_causes + 1:
        raise ValueError("the open state needs one hazard per decision cause plus recovered")
    start = np.broadcast_to(np.asarray(start_open, dtype=float), (n_draws,))
    open_state = np.empty((n_draws, n_rows + 1))
    contested_state = np.empty((n_draws, n_rows + 1))
    decided_open = np.zeros((n_draws, n_rows + 1, n_causes))
    decided_contested = np.zeros((n_draws, n_rows + 1, n_causes))
    recovered = np.zeros((n_draws, n_rows + 1))
    open_state[:, 0] = start
    contested_state[:, 0] = 1 - start
    for row in range(n_rows):
        moved = open_state[:, row] * open_hazard[:, row, n_causes]
        decided_open[:, row + 1] = decided_open[:, row] + open_state[:, row, None] * open_hazard[:, row, :n_causes]
        decided_contested[:, row + 1] = decided_contested[:, row] + contested_state[:, row, None] * contested_hazard[:, row]
        recovered[:, row + 1] = recovered[:, row] + moved
        open_state[:, row + 1] = open_state[:, row] * (1 - open_hazard[:, row].sum(axis=1))
        contested_state[:, row + 1] = contested_state[:, row] * (1 - contested_hazard[:, row].sum(axis=1)) + moved
    return IllnessDeath(open_state, contested_state, decided_open, decided_contested, recovered)


def summarise(values: np.ndarray) -> dict[str, list[float]]:
    low, mid, high = np.quantile(values, INTERVAL, axis=0)
    return {"low": low.tolist(), "median": mid.tolist(), "high": high.tolist()}


def empirical_hazards(rows: pd.DataFrame, causes: Sequence[str], n_rows: int) -> np.ndarray:
    at_risk = rows.groupby("row").size().reindex(range(n_rows), fill_value=0).to_numpy(dtype=float)
    result = np.zeros((n_rows, len(causes)))
    for position, cause in enumerate(causes):
        events = rows[rows["cause"].eq(cause)].groupby("row").size().reindex(range(n_rows), fill_value=0).to_numpy(dtype=float)
        result[:, position] = np.divide(events, at_risk, out=np.zeros(n_rows), where=at_risk > 0)
    return result


def aalen_johansen(
    open_rows: pd.DataFrame, contested_rows: pd.DataFrame, causes: Sequence[str], n_rows: int, start_open: float
) -> IllnessDeath:
    open_hazard = empirical_hazards(open_rows, (*causes, RECOVERED), n_rows)[None]
    contested_hazard = empirical_hazards(contested_rows, causes, n_rows)[None]
    return illness_death(open_hazard, contested_hazard, start_open)


def stacked_states(states: IllnessDeath) -> np.ndarray:
    return np.concatenate(
        [
            states.open[:, :, None],
            states.contested[:, :, None],
            states.recovered[:, :, None],
            states.decided_open,
            states.decided_contested,
        ],
        axis=2,
    )


def gap_quantiles(table: pd.DataFrame) -> dict[float, float]:
    first = table["first_gap"].dropna()
    return {quantile: float(first.quantile(quantile)) for quantile in GAP_QUANTILES}


def path_quantiles(rows: pd.DataFrame, horizon: int) -> dict[float, dict[str, np.ndarray]]:
    early = rows[rows["row"].le(horizon)]
    grouped = early.groupby("row")
    result = {}
    for quantile in PATH_QUANTILES:
        result[quantile] = {
            "gap": grouped["gap"].quantile(quantile).reindex(range(horizon + 1)).ffill().to_numpy(dtype=float),
            "approach_speed": grouped["approach_speed"].quantile(quantile).reindex(range(horizon + 1)).ffill().to_numpy(dtype=float),
        }
    return result


def surface_points(rows: pd.DataFrame) -> dict[str, list[float]]:
    return {
        "gap": [float(value) for value in rows["gap"].quantile(SURFACE_QUANTILES)],
        "approach_speed": [float(value) for value in rows["approach_speed"].quantile(SURFACE_QUANTILES)],
    }


@dataclass(frozen=True)
class Bundle:
    params: Params
    scaling: RaceScaling
    template: RaceDesign


@dataclass(frozen=True)
class Context:
    name: str
    zone: str | None
    gap_ft: float


def template_design(
    columns: Sequence[str],
    causes: Sequence[str],
    levels: Mapping[str, tuple[object, ...]],
    n_rows: int,
    step_s: float,
    groups: Sequence[str],
) -> RaceDesign:
    return RaceDesign(
        cause=np.zeros(0, dtype=np.int32),
        row=np.zeros(0, dtype=np.int32),
        episode=np.zeros(0, dtype=np.int32),
        fixed=np.zeros((0, len(columns))),
        groups={group: np.zeros(0, dtype=np.int32) for group in groups},
        columns=tuple(columns),
        smooth=(),
        causes=tuple(causes),
        levels=dict(levels),
        episode_ids=(),
        row_games=np.zeros(0, dtype=object),
        n_rows=n_rows,
        step_s=step_s,
    )


def context_codes(bundle: Bundle, context: Context) -> dict[str, int]:
    codes = {"game": unseen_code(bundle.template.levels, "game")}
    if context.zone is not None:
        zones = bundle.template.levels["zone"]
        codes["zone"] = zones.index(context.zone) if context.zone in zones else unseen_code(bundle.template.levels, "zone")
    return {group: code for group, code in codes.items() if group in bundle.template.groups}


def matched(bundles: Sequence[Bundle]) -> list[Bundle]:
    draws = min(n_param_draws(bundle.params) for bundle in bundles)
    chosen = []
    for bundle in bundles:
        total = n_param_draws(bundle.params)
        indices = np.unique(np.linspace(0, total - 1, draws).round().astype(int)) if total > draws else np.arange(total)
        chosen.append(Bundle(subset_params(bundle.params, indices), bundle.scaling, bundle.template))
    return chosen


def constant_rows(bundle: Bundle, raw: Mapping[str, float], n: int, extra: Mapping[str, float] | None = None) -> np.ndarray:
    vector = context_vector(bundle.template.columns, bundle.scaling, {**raw, **(extra or {})})
    return np.repeat(vector[None, :], n, axis=0)


def catch_values(gap_ft: float) -> dict[str, float]:
    return {"log1p_first_gap": float(np.log1p(gap_ft))}


def aligned(values: np.ndarray, causes: Sequence[str], target: Sequence[str]) -> np.ndarray:
    result = np.zeros((*values.shape[:-1], len(target)))
    for position, cause in enumerate(target):
        if cause in causes:
            result[..., position] = values[..., list(causes).index(cause)]
    return result


def from_catch_curves(time_zero: Bundle, model_b: Bundle, context: Context, horizon: int) -> np.ndarray:
    time_zero, model_b = matched([time_zero, model_b])
    raw = catch_values(context.gap_ft)
    p0 = hazard_draws(time_zero.params, time_zero.template, constant_rows(time_zero, raw, 1), context_codes(time_zero, context))[:, 0, :]
    p0 = aligned(p0, time_zero.template.causes, CAUSES)
    hazard = hazard_draws(model_b.params, model_b.template, constant_rows(model_b, raw, horizon + 1), context_codes(model_b, context))
    survival, incidence = competing_curves(aligned(hazard, model_b.template.causes, CAUSES))
    probability, still = from_catch(p0, survival, incidence)
    return np.concatenate([probability, still[:, :, None]], axis=2)


def first_event_curves(
    time_zero: Bundle, open_model: Bundle, contested_model: Bundle, context: Context, threshold: float, horizon: int
) -> np.ndarray:
    time_zero, open_model, contested_model = matched([time_zero, open_model, contested_model])
    raw = catch_values(context.gap_ft)
    start_open = context.gap_ft > threshold
    p0 = hazard_draws(time_zero.params, time_zero.template, constant_rows(time_zero, raw, 1), context_codes(time_zero, context))[:, 0, :]
    open_hazard = hazard_draws(
        open_model.params, open_model.template, constant_rows(open_model, raw, horizon + 1), context_codes(open_model, context)
    )
    entry = {"contested_from_catch": 0.0 if start_open else 1.0}
    contested_hazard = hazard_draws(
        contested_model.params,
        contested_model.template,
        constant_rows(contested_model, raw, horizon + 1, entry),
        context_codes(contested_model, context),
    )
    open_hazard = aligned(open_hazard, open_model.template.causes, (*CAUSES, RECOVERED))
    contested_hazard = aligned(contested_hazard, contested_model.template.causes, CAUSES)
    states = illness_death(open_hazard, contested_hazard, 1.0 if start_open else 0.0)
    scale = (1 - p0.sum(axis=1))[:, None]
    return np.concatenate(
        [
            (states.open * scale)[:, 1:, None],
            (states.contested * scale)[:, 1:, None],
            (states.recovered * scale)[:, 1:, None],
            states.decided_open[:, 1:] * scale[:, :, None],
            states.decided_contested[:, 1:] * scale[:, :, None],
        ],
        axis=2,
    )


def first_event_labels(causes: Sequence[str]) -> list[str]:
    return ["open", "contested", "recovered", *(f"{cause}_from_open" for cause in causes), *(f"{cause}_after_recovery" for cause in causes)]


def surface_curves(
    model_a: Bundle, points: Mapping[str, Sequence[float]], rows: Sequence[int]
) -> tuple[np.ndarray, list[dict[str, float]]]:
    grid = []
    for row in rows:
        for gap in points["gap"]:
            for speed in points["approach_speed"]:
                grid.append({"row": int(row), "gap_ft": float(gap), "closing_speed_ft_s": float(speed)})
    fixed = np.stack(
        [
            context_vector(
                model_a.template.columns,
                model_a.scaling,
                {"log1p_gap": np.log1p(point["gap_ft"]), "closing_speed": point["closing_speed_ft_s"]},
            )
            for point in grid
        ]
    )
    codes = population_codes(model_a.template.levels, len(grid), {"game": unseen_code(model_a.template.levels, "game")})
    design = grid_design(model_a.template, fixed, np.array([point["row"] for point in grid]), codes)
    values = np.concatenate(
        [
            hazards(subset_params(model_a.params, np.arange(low, min(low + DRAW_CHUNK, n_param_draws(model_a.params)))), design)
            for low in range(0, n_param_draws(model_a.params), DRAW_CHUNK)
        ],
        axis=0,
    )
    return values, grid


def conditional_curves(model_a: Bundle, path: Mapping[str, np.ndarray]) -> np.ndarray:
    n = len(path["gap"])
    fixed = np.stack(
        [
            context_vector(
                model_a.template.columns,
                model_a.scaling,
                {"log1p_gap": np.log1p(path["gap"][row]), "closing_speed": path["approach_speed"][row]},
            )
            for row in range(n)
        ]
    )
    codes = population_codes(model_a.template.levels, n, {"game": unseen_code(model_a.template.levels, "game")})
    design = grid_design(model_a.template, fixed, np.arange(n), codes)
    values = np.concatenate(
        [
            hazards(subset_params(model_a.params, np.arange(low, min(low + DRAW_CHUNK, n_param_draws(model_a.params)))), design)
            for low in range(0, n_param_draws(model_a.params), DRAW_CHUNK)
        ],
        axis=0,
    )
    survival, incidence = competing_curves(values)
    return np.concatenate([incidence, survival[:, :, None]], axis=2)


def open_population_average(bundle: Bundle, catch_designs: RaceDesign, n_catches: int, horizon: int) -> np.ndarray:
    pieces = []
    for low in range(0, n_param_draws(bundle.params), DRAW_CHUNK):
        chunk = subset_params(bundle.params, np.arange(low, min(low + DRAW_CHUNK, n_param_draws(bundle.params))))
        values = hazards(chunk, catch_designs).reshape(-1, n_catches, horizon + 1, catch_designs.n_causes)
        survival, incidence = competing_curves(values)
        pieces.append(np.concatenate([survival[..., None], incidence], axis=3).mean(axis=1))
    return np.concatenate(pieces, axis=0)


def empirical_open_curves(open_rows: pd.DataFrame, causes: Sequence[str], horizon: int) -> np.ndarray:
    hazard = empirical_hazards(open_rows, causes, horizon + 1)[None]
    survival, incidence = competing_curves(hazard)
    return np.concatenate([survival[..., None], incidence], axis=2)[0]


def agreement(model: np.ndarray, empirical: np.ndarray) -> dict[str, float]:
    low, high = np.quantile(model, [INTERVAL[0], INTERVAL[2]], axis=0)
    inside = (empirical >= low) & (empirical <= high)
    return {
        "inside_share": float(inside.mean()),
        "max_abs_difference": float(np.max(np.abs(np.median(model, axis=0) - empirical))),
    }


def illness_death_population_average(
    open_model: Bundle, contested_model: Bundle, open_grid: RaceDesign, contested_grid: RaceDesign, start_open: np.ndarray, horizon: int
) -> np.ndarray:
    open_model, contested_model = matched([open_model, contested_model])
    n_catches = len(start_open)
    total = n_param_draws(open_model.params)
    pieces = []
    for low in range(0, total, DRAW_CHUNK):
        indices = np.arange(low, min(low + DRAW_CHUNK, total))
        n = len(indices)
        open_hazard = aligned(
            hazards(subset_params(open_model.params, indices), open_grid), open_model.template.causes, (*CAUSES, RECOVERED)
        )
        contested_hazard = aligned(
            hazards(subset_params(contested_model.params, indices), contested_grid), contested_model.template.causes, CAUSES
        )
        states = illness_death(
            open_hazard.reshape(n * n_catches, horizon + 1, -1),
            contested_hazard.reshape(n * n_catches, horizon + 1, -1),
            np.tile(np.asarray(start_open, dtype=float), n),
        )
        values = stacked_states(states)
        pieces.append(values.reshape(n, n_catches, *values.shape[1:]).mean(axis=1))
    return np.concatenate(pieces, axis=0)


def labelled_agreement(model: np.ndarray, empirical: np.ndarray, labels: Sequence[str]) -> dict[str, object]:
    low, high = np.quantile(model, [INTERVAL[0], INTERVAL[2]], axis=0)
    inside = (empirical >= low) & (empirical <= high)
    return {
        **agreement(model, empirical),
        "by_quantity": {label: float(inside[:, position].mean()) for position, label in enumerate(labels)},
    }
