from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binom, t

from advantage_race.closing_model import COVERAGE
from advantage_race.closing_report import SMALL_ELPD_DIFFERENCE
from advantage_race.race_data import CAUSES, NONE, SHOOT
from advantage_race.race_map import MapFit, fit_race_map, map_params, new_game_params, zero_sum_basis
from advantage_race.race_model import (
    GROUPS,
    MODEL_A,
    Params,
    RaceDesign,
    RaceScaling,
    RaceSpec,
    build_design,
    fit_causes,
    fit_levels,
    fit_scaling,
    held_out_score,
    logits,
    model_shape,
)

NOMINAL_FALSE_PASS = (1 - COVERAGE) / 2
FAMILY_RATE = 1 - COVERAGE
REFERENCE_EFFECT = -0.146
COEFFICIENT_GRID = (0.0, -REFERENCE_EFFECT, REFERENCE_EFFECT)


@dataclass(frozen=True)
class Truth:
    spec: RaceSpec
    scaling: RaceScaling
    levels: dict[str, tuple[object, ...]]
    causes: tuple[str, ...]
    n_rows: int
    step_s: float
    params: Params


@dataclass(frozen=True)
class Fold:
    game: object
    train_rows: pd.DataFrame
    train_table: pd.DataFrame
    test_rows: pd.DataFrame
    test_table: pd.DataFrame


def canonical(rows: pd.DataFrame) -> pd.DataFrame:
    ordered = rows.assign(_key=rows["episode_id"].astype(str)).sort_values(["_key", "row"], kind="stable")
    return ordered.drop(columns="_key").reset_index(drop=True)


def t_multiplier(n_games: int) -> float:
    return float(t.ppf(1 - NOMINAL_FALSE_PASS, n_games - 1))


def calibration_threshold(n_seeds: int, rate: float = NOMINAL_FALSE_PASS, family: float = FAMILY_RATE) -> int:
    for count in range(n_seeds + 1):
        if binom.sf(count - 1, n_seeds, rate) <= family:
            return count
    return n_seeds + 1


def gate_rule(per_game: Mapping[object, float]) -> dict[str, Any]:
    differences = np.array([per_game[game] for game in sorted(per_game)], dtype=float)
    n_games = len(differences)
    delta = float(differences.sum())
    se = float(np.sqrt(n_games * differences.var(ddof=1))) if n_games > 1 else float("nan")
    multiplier = t_multiplier(n_games) if n_games > 1 else float("nan")
    return {
        "difference": delta,
        "se": se,
        "t_multiplier": multiplier,
        "small_difference": SMALL_ELPD_DIFFERENCE,
        "games": n_games,
        "games_won": int((differences > 0).sum()),
        "per_game": {str(game): float(per_game[game]) for game in sorted(per_game)},
        "passed": bool(delta > SMALL_ELPD_DIFFERENCE and delta > multiplier * se),
    }


def fold_setup(
    train_rows: pd.DataFrame, train_table: pd.DataFrame, candidates: Sequence[str], step_s: float
) -> tuple[RaceScaling, dict[str, tuple[object, ...]], tuple[str, ...], int]:
    scaling = fit_scaling(train_rows, train_table, step_s)
    return scaling, fit_levels(train_table), fit_causes(train_rows, candidates), int(train_rows["row"].max()) + 1


def fold_designs(fold: Fold, spec: RaceSpec, candidates: Sequence[str], step_s: float) -> tuple[RaceDesign, RaceDesign, RaceScaling]:
    scaling, levels, causes, n_rows = fold_setup(fold.train_rows, fold.train_table, candidates, step_s)
    train = build_design(fold.train_rows, fold.train_table, spec, scaling, levels, causes, n_rows, step_s)
    test = build_design(fold.test_rows, fold.test_table, spec, scaling, levels, causes, n_rows, step_s)
    return train, test, scaling


def split_folds(rows: pd.DataFrame, table: pd.DataFrame) -> list[Fold]:
    folds = []
    for game in sorted(table["game_id"].unique()):
        folds.append(
            Fold(
                game,
                rows[rows["game_id"].ne(game)].reset_index(drop=True),
                table[table["game_id"].ne(game)].reset_index(drop=True),
                rows[rows["game_id"].eq(game)].reset_index(drop=True),
                table[table["game_id"].eq(game)].reset_index(drop=True),
            )
        )
    return folds


def map_fold_score(fold: Fold, spec: RaceSpec, candidates: Sequence[str], step_s: float, n_draws: int, seed: int) -> dict[str, Any]:
    try:
        train, test, scaling = fold_designs(fold, spec, candidates, step_s)
        shape = model_shape(train, scaling.time_unit_s)
    except ValueError as error:
        return {"game": str(fold.game), "model": spec.name, "converged": False, "failure": str(error), "elpd": float("nan")}
    fit = fit_race_map(train, shape)
    if not fit.converged:
        return {"game": str(fold.game), "model": spec.name, "converged": False, "failure": fit.failure, "elpd": float("nan")}
    params = new_game_params(map_params(fit, train, shape), n_draws, seed)
    score = held_out_score(params, test)
    return {
        "game": str(fold.game),
        "model": spec.name,
        "converged": True,
        "failure": None,
        "elpd": float(score.log_density.sum()),
        "elpd_mcse": float(np.sqrt(np.sum(np.square(score.mcse)))),
        "episode_ids": list(test.episode_ids),
        "per_episode": score.log_density.tolist(),
        "runtime_s": fit.runtime_s,
        "outer_iterations": fit.outer_iterations,
        "max_laml_decrease": fit.max_laml_decrease,
    }


def paired(scores: Sequence[Mapping[str, Any]], model: str, reference: str) -> dict[str, Any]:
    table = {(str(row["game"]), row["model"]): row for row in scores}
    games = sorted({game for game, _ in table})
    if not games or any((game, name) not in table for game in games for name in (model, reference)):
        return {"model": model, "reference": reference, "available": False, "converged": False, "passed": False}
    converged = all(table[(game, name)]["converged"] for game in games for name in (model, reference))
    per_game = {game: table[(game, model)]["elpd"] - table[(game, reference)]["elpd"] for game in games}
    if not all(np.isfinite(value) for value in per_game.values()):
        return {"model": model, "reference": reference, "converged": False, "passed": False}
    rule = gate_rule(per_game)
    return {
        "model": model,
        "reference": reference,
        **rule,
        "converged": converged,
        "rule_holds": rule["passed"],
        "passed": bool(converged and rule["passed"]),
    }


def truth_from_map(
    rows: pd.DataFrame, table: pd.DataFrame, spec: RaceSpec, candidates: Sequence[str], step_s: float
) -> tuple[Truth, MapFit]:
    scaling, levels, causes, n_rows = fold_setup(rows, table, candidates, step_s)
    design = build_design(rows, table, spec, scaling, levels, causes, n_rows, step_s)
    shape = model_shape(design, scaling.time_unit_s)
    fit = fit_race_map(design, shape)
    if not fit.converged:
        raise RuntimeError(f"the MAP truth fit of {spec.name} failed: {fit.failure}")
    return Truth(spec, scaling, levels, causes, n_rows, step_s, map_params(fit, design, shape)), fit


def truth_logits(rows: pd.DataFrame, table: pd.DataFrame, truth: Truth) -> tuple[pd.DataFrame, np.ndarray]:
    ordered = canonical(rows)
    design = build_design(
        ordered.assign(cause=NONE), table, truth.spec, truth.scaling, truth.levels, truth.causes, truth.n_rows, truth.step_s
    )
    if not np.array_equal(design.row, ordered["row"].to_numpy()):
        raise ValueError("design order differs from the canonical row order")
    return ordered, logits(truth.params, design)[0]


def race_columns(rows: pd.DataFrame, scaling: RaceScaling) -> tuple[np.ndarray, np.ndarray]:
    gap = (np.log1p(rows["gap"].to_numpy(dtype=float)) - scaling.means["log1p_gap"]) / scaling.scales["log1p_gap"]
    rate = (rows["approach_speed"].to_numpy(dtype=float) - scaling.means["closing_speed"]) / scaling.scales["closing_speed"]
    return np.nan_to_num(gap), np.nan_to_num(rate)


def draw_causes(eta: np.ndarray, episode: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    probability = np.exp(eta - eta.max(axis=1, keepdims=True))
    probability /= probability.sum(axis=1, keepdims=True)
    draws = (rng.random(len(eta))[:, None] > np.cumsum(probability, axis=1)).sum(axis=1)
    draws = np.minimum(draws, eta.shape[1] - 1)
    event_position = np.where(draws > 0, np.arange(len(draws)), len(draws))
    first = pd.Series(event_position).groupby(episode).transform("min").to_numpy()
    keep = np.arange(len(draws)) <= first
    return draws, keep


def simulate_outcomes(
    rows: pd.DataFrame,
    table: pd.DataFrame,
    truth: Truth,
    rng: np.random.Generator,
    gap_effect: float = 0.0,
    rate_effect: float = 0.0,
) -> pd.DataFrame:
    ordered, eta = truth_logits(rows, table, truth)
    if gap_effect or rate_effect:
        gap, rate = race_columns(ordered, truth.scaling)
        eta = eta.copy()
        eta[:, 1:] += gap_effect * gap[:, None] + rate_effect * rate[:, None]
    draws, keep = draw_causes(eta, ordered["episode_id"].astype(str).to_numpy(), rng)
    labels = np.array([NONE, *truth.causes], dtype=object)
    simulated = ordered.assign(cause=labels[draws])
    return simulated[keep].reset_index(drop=True)


def outcome_counts(rows: pd.DataFrame) -> dict[str, int]:
    last = rows.groupby("episode_id").tail(1)
    counts = last["cause"].value_counts().to_dict()
    return {
        "catches": int(len(last)),
        "events": int(last["cause"].isin(CAUSES).sum()),
        **{str(key): int(value) for key, value in counts.items()},
    }


def event_aligned_excess(rows: pd.DataFrame, causes: Sequence[str], max_lead: int) -> dict[str, np.ndarray]:
    ordered = canonical(rows)
    excess: dict[str, np.ndarray] = {}
    for part in ("defender_part", "receiver_part"):
        values = ordered[part].to_numpy(dtype=float)
        row_mean = ordered.groupby("row")[part].transform("mean").to_numpy(dtype=float)
        deviation = values - row_mean
        table = np.zeros((len(causes), max_lead))
        decision_positions = {cause: np.flatnonzero(ordered["cause"].eq(cause).to_numpy()) for cause in causes}
        rows_index = ordered["row"].to_numpy()
        for position, cause in enumerate(causes):
            decided = decision_positions[cause]
            for lead in range(max_lead):
                usable = decided[rows_index[decided] >= lead]
                shifted = deviation[usable - lead]
                finite = shifted[np.isfinite(shifted)]
                table[position, lead] = float(finite.mean()) if len(finite) else 0.0
        excess[part] = table
    return excess


@dataclass(frozen=True)
class Anticipated:
    primary: pd.DataFrame
    commit: pd.DataFrame
    clipped_gaps: int


def anticipate(
    simulated: pd.DataFrame,
    excess: Mapping[str, np.ndarray],
    causes: Sequence[str],
    leads: np.ndarray,
    step_s: float,
    rng: np.random.Generator,
) -> Anticipated:
    ordered = canonical(simulated)
    episode = ordered["episode_id"].astype(str).to_numpy()
    rows_index = ordered["row"].to_numpy()
    cause = ordered["cause"].to_numpy()
    defender = ordered["defender_part"].to_numpy(dtype=float).copy()
    receiver = ordered["receiver_part"].to_numpy(dtype=float).copy()
    gap = ordered["gap"].to_numpy(dtype=float).copy()
    commit_row: dict[str, int] = {}
    index = {name: position for position, name in enumerate(causes)}
    for position in np.flatnonzero(np.isin(cause, list(causes))):
        window = int(rng.choice(leads))
        k = index[cause[position]]
        span = min(window, int(rows_index[position]) + 1)
        lead = np.arange(span)
        defender_shift = excess["defender_part"][k, lead]
        receiver_shift = excess["receiver_part"][k, lead]
        defender[position - lead] += defender_shift
        receiver[position - lead] += receiver_shift
        gap[position - span + 1 : position + 1] -= step_s * np.cumsum((defender_shift + receiver_shift)[::-1])
        if cause[position] == SHOOT:
            commit_row[episode[position]] = int(rows_index[position]) - max(window, 1) + 1
    clipped = int((gap < 0).sum())
    primary = ordered.assign(defender_part=defender, receiver_part=receiver, approach_speed=defender + receiver, gap=np.maximum(gap, 0.0))
    limit = pd.Series(episode).map(pd.Series(commit_row, dtype=float)).to_numpy(dtype=float)
    shot_catch = np.isfinite(limit)
    keep = ~shot_catch | (rows_index <= limit)
    commit = primary[keep].copy()
    at_limit = shot_catch[keep] & (commit["row"].to_numpy() == limit[keep])
    commit["cause"] = np.where(at_limit, SHOOT, np.where(shot_catch[keep], NONE, commit["cause"].to_numpy())).astype(object)
    decided_before = {name for name, row in commit_row.items() if row < 0}
    commit = commit[~commit["episode_id"].astype(str).isin(decided_before)].reset_index(drop=True)
    return Anticipated(primary.reset_index(drop=True), commit, clipped)


def pooled_baseline(rows: pd.DataFrame, causes: Sequence[str], n_rows: int) -> np.ndarray:
    at_row = rows.groupby("row")
    none_counts = at_row["cause"].apply(lambda values: int((~values.isin(causes)).sum())).reindex(range(n_rows), fill_value=0)
    baseline = np.zeros((len(causes), n_rows))
    for position, cause in enumerate(causes):
        events = at_row["cause"].apply(lambda values, name=cause: int(values.eq(name).sum())).reindex(range(n_rows), fill_value=0)
        runs: list[list[int]] = []
        current: list[int] = []
        for row in range(n_rows):
            current.append(row)
            if events.iloc[current].sum() > 0 and none_counts.iloc[current].sum() > 0:
                runs.append(current)
                current = []
        if current:
            if runs:
                runs[-1].extend(current)
            else:
                runs.append(current)
        for run in runs:
            event_total = float(events.iloc[run].sum())
            none_total = float(none_counts.iloc[run].sum())
            baseline[position, run] = np.log(event_total / none_total)
    return baseline


def moment_group_sd(rows: pd.DataFrame, table: pd.DataFrame, causes: Sequence[str], column: str) -> np.ndarray:
    level = rows["episode_id"].map(table.set_index("episode_id")[column])
    sds = np.zeros(len(causes))
    for position, cause in enumerate(causes):
        events = rows["cause"].eq(cause).groupby(level).sum()
        none = (~rows["cause"].isin(causes)).groupby(level).sum()
        usable = (events >= 1) & (none >= 1)
        if usable.sum() < 2:
            continue
        log_ratio = np.log(events[usable].to_numpy(dtype=float) / none[usable].to_numpy(dtype=float))
        sampling = np.mean(1 / events[usable].to_numpy(dtype=float) + 1 / none[usable].to_numpy(dtype=float))
        sds[position] = float(np.sqrt(max(0.0, np.var(log_ratio, ddof=1) - sampling)))
    return sds


@dataclass(frozen=True)
class RecoveryTruth:
    baseline: np.ndarray
    coefficients: np.ndarray
    group_sd: dict[str, np.ndarray]


def recovery_truth(rows: pd.DataFrame, table: pd.DataFrame, causes: Sequence[str], n_rows: int, n_fixed: int) -> RecoveryTruth:
    grid = np.array([COEFFICIENT_GRID[position % len(COEFFICIENT_GRID)] for position in range(len(causes) * n_fixed)])
    return RecoveryTruth(
        baseline=pooled_baseline(rows, causes, n_rows),
        coefficients=grid.reshape(len(causes), n_fixed),
        group_sd={
            group: moment_group_sd(rows, table, causes, column)
            for group, column in (("zone", "zone"), ("preceding", "preceding_action"), ("game", "game_id"))
        },
    )


def recovery_params(truth: RecoveryTruth, levels: Mapping[str, tuple[object, ...]], rng: np.random.Generator) -> Params:
    n_causes = truth.coefficients.shape[0]
    params: Params = {"baseline": truth.baseline[None], "coefficients": truth.coefficients[None]}
    for group in GROUPS:
        size = len(levels[group])
        basis = zero_sum_basis(size)
        draws = rng.normal(size=(n_causes, size)) * truth.group_sd[group][:, None]
        seen = draws @ basis @ basis.T if size >= 2 else np.zeros((n_causes, size))
        params[group] = np.concatenate([seen, np.zeros((n_causes, 2))], axis=1)[None]
        params[f"{group}_sd"] = truth.group_sd[group][None]
    return params


def simulate_recovery(
    rows: pd.DataFrame, table: pd.DataFrame, truth: RecoveryTruth, seed: int, causes: Sequence[str], step_s: float
) -> tuple[pd.DataFrame, Params, Truth]:
    rng = np.random.default_rng(seed)
    scaling, levels, _, n_rows = fold_setup(rows, table, causes, step_s)
    params = recovery_params(truth, levels, rng)
    model_truth = Truth(MODEL_A, scaling, levels, tuple(causes), n_rows, step_s, params)
    return simulate_outcomes(rows, table, model_truth, rng), params, model_truth
