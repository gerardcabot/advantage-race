from __future__ import annotations

import ast
import hashlib
import io
import json
import multiprocessing
import os
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp

from advantage_race import race_bias, race_model, race_outputs, race_simulation
from advantage_race.closing_data import ASSIGNED_AT_CATCH, CLOSEST, FRANKS
from advantage_race.closing_model import COVERAGE, Check, Diagnostics, SamplerSettings, interval, prior_sensitivity
from advantage_race.closing_report import GameTables, _digest, _initialise_worker, _jsonable, concatenate, held_out_games
from advantage_race.closing_report import code_digest as closing_code_digest
from advantage_race.episodes import CENSORED, DRIVE
from advantage_race.io_utils import remove_stale_parts, write_bytes_atomic, write_text_atomic
from advantage_race.race_bias import STRUCTURES
from advantage_race.race_data import (
    ACTION,
    CAUSES,
    COMMIT,
    FIRST_EVENT_CAUSES,
    NONE,
    PRIMARY,
    RECOVERED,
    THRESHOLDS_FT,
    carry_forward,
    catch_table,
    checked_lag,
    first_event_rows,
    fold_horizon,
    keyframes,
    person_period,
    position_rows,
    rate_change_variance,
    recode,
    row_step,
    shot_leads_s,
    time_zero_table,
    with_measured_start,
)
from advantage_race.race_map import LAML_TOLERANCE, fit_race_map, fixed_standard_errors, map_params, new_game_params
from advantage_race.race_model import (
    FIRST_TRANSITION,
    MODEL_A,
    MODEL_A_SPLINE,
    MODEL_A_SPLIT,
    MODEL_B,
    MODEL_B_REC,
    MODEL_B_STAR,
    NULL_MODEL,
    SECOND_TRANSITION,
    SECOND_TRANSITION_TIME,
    TIME_ZERO_MODEL,
    ModelShape,
    Params,
    RaceDesign,
    RaceFit,
    RaceScaling,
    RaceSpec,
    build_design,
    fit_causes,
    fit_race_nuts,
    hazards,
    held_out_score,
    lagged_a,
    log_prior,
    model_shape,
    nuts_params,
    subset_params,
    thinned_indices,
)
from advantage_race.race_simulation import (
    REFERENCE_EFFECT,
    Anticipated,
    Fold,
    Truth,
    anticipate,
    calibration_threshold,
    event_aligned_excess,
    fold_designs,
    fold_setup,
    map_fold_score,
    outcome_counts,
    paired,
    recovery_truth,
    simulate_outcomes,
    simulate_recovery,
    split_folds,
    truth_from_map,
)

RACE_VERSION = 1
DRAWS_FORMAT = 1
STAGES = ("simulations", "gate", "label", "first_event", "sensitivity", "bootstrap", "bias")
SIMULATION_SEEDS = 100
NUTS_SEEDS = 3
BOOTSTRAP_RESAMPLES = 999
BIAS_REPLICATES = 100
MAP_THREADS = 2
NUTS_CORES_PER_FIT = 6
NULL_PROCESS = "null"
POWER_PROCESSES = {"power_gap": (REFERENCE_EFFECT, 0.0), "power_rate": (0.0, REFERENCE_EFFECT)}
ANTICIPATION = "anticipation"
BLAS_THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
INTEGRATION_PROCESSES = (NULL_PROCESS, "power_gap")


@dataclass(frozen=True)
class DataVariant:
    name: str
    definition: str = PRIMARY
    gap: str = CLOSEST
    recode: str = "primary"
    transition: str | None = None
    threshold: float | None = None
    from_row: int = 0
    time_zero: bool = False

    @property
    def candidates(self) -> tuple[str, ...]:
        return FIRST_EVENT_CAUSES if self.transition == "open" else CAUSES


PRIMARY_DATA = DataVariant("primary")
COMMIT_DATA = DataVariant("commit", definition=COMMIT)
TIME_ZERO_DATA = DataVariant("time_zero", time_zero=True)
TIME_ZERO_COMMIT_DATA = DataVariant("time_zero_commit", definition=COMMIT, time_zero=True)


def open_data(threshold: float) -> DataVariant:
    return DataVariant(f"open_{threshold:g}", transition="open", threshold=threshold)


def contested_data(threshold: float) -> DataVariant:
    return DataVariant(f"contested_{threshold:g}", transition="contested", threshold=threshold)


@dataclass(frozen=True)
class RaceConfig:
    settings: SamplerSettings
    workers: int
    map_workers: int
    stages: tuple[str, ...] = STAGES
    simulation_seeds: int = SIMULATION_SEEDS
    nuts_seeds: int = NUTS_SEEDS
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES
    bias_replicates: int = BIAS_REPLICATES
    thresholds: tuple[float, ...] = THRESHOLDS_FT

    @property
    def score_draws(self) -> int:
        return self.settings.chains * self.settings.draws


PACKAGE = Path(__file__).parent


def imported_modules(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module == PACKAGE.name:
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(f"{PACKAGE.name}."):
            names.add(node.module.split(".")[1])
        elif isinstance(node, ast.Import):
            names.update(alias.name.split(".")[1] for alias in node.names if alias.name.startswith(f"{PACKAGE.name}."))
    return {name for name in names if (PACKAGE / f"{name}.py").is_file()}


def source_files() -> tuple[Path, ...]:
    found: set[str] = set()
    pending = [Path(__file__).stem]
    while pending:
        name = pending.pop()
        if name in found:
            continue
        found.add(name)
        pending.extend(imported_modules(PACKAGE / f"{name}.py") - found)
    return tuple(PACKAGE / f"{name}.py" for name in sorted(found))


def code_digest() -> str:
    return hashlib.sha256(b"".join(path.read_bytes() for path in source_files())).hexdigest()[:16]


def variant_frames(episodes: pd.DataFrame, panel: pd.DataFrame, variant: DataVariant) -> tuple[pd.DataFrame, pd.DataFrame]:
    if variant.time_zero:
        moved = person_period(episodes, panel) if variant.from_row else None
        table = time_zero_table(episodes, panel, variant.definition, moved)
        return table, table
    rows = person_period(episodes, panel, variant.gap, variant.definition)
    if variant.gap != CLOSEST:
        rows = with_measured_start(rows)
    rows = recode(rows, episodes, variant.recode)
    table = catch_table(episodes, rows)
    if variant.from_row:
        rows = rows[rows["row"].ge(variant.from_row)].reset_index(drop=True)
    if variant.transition is not None:
        open_rows, contested = first_event_rows(rows, float(variant.threshold))
        rows = open_rows if variant.transition == "open" else contested
    table = table[table["episode_id"].isin(rows["episode_id"])].reset_index(drop=True)
    return rows, table


@dataclass(frozen=True)
class RaceData:
    games: tuple[GameTables, ...]
    held_out: Mapping[int, GameTables]
    episodes: pd.DataFrame
    panel: pd.DataFrame
    step_s: float
    cache: dict[tuple[str, str], Any] = field(default_factory=dict)

    def frames(self, variant: DataVariant) -> tuple[pd.DataFrame, pd.DataFrame]:
        key = ("frames", variant.name)
        if key not in self.cache:
            self.cache[key] = variant_frames(self.episodes, self.panel, variant)
        return self.cache[key]

    def folds(self, variant: DataVariant) -> list[Fold]:
        key = ("folds", variant.name)
        if key not in self.cache:
            self.cache[key] = self._folds(variant)
        return self.cache[key]

    def _folds(self, variant: DataVariant) -> list[Fold]:
        folds = []
        for game in self.games:
            train_episodes, train_panel = concatenate([other for other in self.games if other.game_id != game.game_id])
            target = self.held_out[game.game_id]
            train_rows, train_table = variant_frames(train_episodes, train_panel, variant)
            test_rows, test_table = variant_frames(target.episodes, target.panel, variant)
            folds.append(Fold(game.game_id, train_rows, train_table, test_rows, test_table))
        return folds


def load_race_data(cache_dir: Path, games: Sequence[GameTables], aliases: Mapping[int, int]) -> RaceData:
    episodes, panel = concatenate(games)
    rows = person_period(episodes, panel)
    return RaceData(tuple(games), held_out_games(cache_dir, games, aliases), episodes, panel, row_step(rows))


@dataclass(frozen=True)
class FitJob:
    variant: str
    spec: RaceSpec
    train_rows: pd.DataFrame
    train_table: pd.DataFrame
    candidates: tuple[str, ...]
    step_s: float
    settings: SamplerSettings
    test_rows: pd.DataFrame | None = None
    test_table: pd.DataFrame | None = None
    game: object | None = None
    draws: Path | None = None
    hazards: Path | None = None
    score_draws: int = 0


def coefficient_table(values: np.ndarray, design: RaceDesign) -> list[dict[str, Any]]:
    rows = []
    for cause_position, cause in enumerate(design.causes):
        for column_position, column in enumerate(design.columns):
            low, mid, high = interval(values[:, cause_position, column_position], COVERAGE)
            rows.append({"cause": cause, "column": column, "low": low, "median": mid, "high": high})
    return rows


def sd_table(params: Params, design: RaceDesign, names: Sequence[str]) -> list[dict[str, Any]]:
    rows = []
    for name in names:
        if name not in params:
            continue
        for cause_position, cause in enumerate(design.causes):
            low, mid, high = interval(params[name][:, cause_position], COVERAGE)
            rows.append({"sd": name, "cause": cause, "low": low, "median": mid, "high": high})
    return rows


def write_draws(destination: Path, fit: RaceFit, design: RaceDesign, scaling: RaceScaling, spec: RaceSpec) -> None:
    arrays = {f"sample/{name}": np.asarray(values, dtype=np.float32) for name, values in fit.samples.items()}
    metadata = _jsonable(
        {
            "format": DRAWS_FORMAT,
            "spec": asdict(spec),
            "shape": asdict(fit.shape),
            "scaling": asdict(scaling),
            "levels": {name: list(values) for name, values in design.levels.items()},
            "causes": list(design.causes),
            "columns": list(design.columns),
            "diagnostics": asdict(fit.diagnostics),
            "n_chains": fit.n_chains,
        }
    )
    arrays["metadata"] = np.array(json.dumps(metadata, default=str))
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    write_bytes_atomic(destination, buffer.getvalue())


@dataclass(frozen=True)
class StoredFit:
    fit: RaceFit
    spec: RaceSpec
    scaling: RaceScaling
    levels: dict[str, tuple[object, ...]]
    causes: tuple[str, ...]
    columns: tuple[str, ...]


def read_draws(source: Path) -> StoredFit:
    with np.load(source, allow_pickle=False) as stored:
        content = {name: stored[name] for name in stored.files}
    metadata = json.loads(str(content["metadata"]))
    shape_payload = metadata["shape"]
    shape = ModelShape(
        **{
            **shape_payload,
            "smooth": tuple(shape_payload["smooth"]),
            "sizes": tuple(shape_payload["sizes"]),
            "centres": tuple(shape_payload["centres"]),
            "group_names": tuple(shape_payload["group_names"]),
        }
    )
    diagnostics_payload = metadata["diagnostics"]
    diagnostics = Diagnostics(
        **{
            **diagnostics_payload,
            "chain_potential_energy": tuple(diagnostics_payload["chain_potential_energy"]),
            "history": tuple(Check(**check) for check in diagnostics_payload["history"]),
        }
    )
    samples = {name.removeprefix("sample/"): values.astype(np.float64) for name, values in content.items() if name.startswith("sample/")}
    scaling_payload = metadata["scaling"]
    return StoredFit(
        fit=RaceFit(samples, diagnostics, shape, metadata["n_chains"]),
        spec=RaceSpec(**metadata["spec"]),
        scaling=RaceScaling(
            scaling_payload["means"], scaling_payload["scales"], tuple(scaling_payload["knots"]), scaling_payload["time_unit_s"]
        ),
        levels={name: tuple(values) for name, values in metadata["levels"].items()},
        causes=tuple(metadata["causes"]),
        columns=tuple(metadata["columns"]),
    )


def write_hazards(destination: Path, params: Params, design: RaceDesign) -> None:
    values = np.concatenate(
        [
            hazards(subset_params(params, np.arange(low, min(low + race_model.DRAW_CHUNK, len(params["baseline"])))), design).astype(
                np.float32
            )
            for low in range(0, len(params["baseline"]), race_model.DRAW_CHUNK)
        ],
        axis=0,
    )
    arrays = {
        "hazards": values,
        "episode_id": np.array([design.episode_ids[index] for index in design.episode], dtype=str),
        "row": design.row.astype(np.int64),
        "causes": np.array(design.causes, dtype=str),
    }
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    write_bytes_atomic(destination, buffer.getvalue())


def clamped_rows(test_rows: pd.DataFrame, n_rows: int) -> int:
    return int(test_rows["row"].ge(n_rows).sum())


def _nuts_job(job: FitJob) -> dict[str, Any]:
    scaling, levels, causes, n_rows = fold_setup(job.train_rows, job.train_table, job.candidates, job.step_s)
    design = build_design(job.train_rows, job.train_table, job.spec, scaling, levels, causes, n_rows, job.step_s)
    shape = model_shape(design, scaling.time_unit_s)
    fit = fit_race_nuts(design, shape, job.settings)
    params = nuts_params(fit)
    result: dict[str, Any] = {
        "kind": "nuts",
        "variant": job.variant,
        "model": job.spec.name,
        "game": None if job.game is None else str(job.game),
        "causes": list(causes),
        "columns": list(design.columns),
        "n_rows": n_rows,
        "events": int((design.cause > 0).sum()),
        "catches": design.n_episodes,
        "person_periods": len(design.row),
        "diagnostics": {**asdict(fit.diagnostics), "passed": fit.diagnostics.passed},
        "coefficients": coefficient_table(params["coefficients"], design),
        "sds": sd_table(params, design, ("zone_sd", "preceding_sd", "game_sd")),
    }
    if "walk_sd" in fit.samples:
        result["walk_sd"] = [
            dict(zip(("low", "median", "high"), interval(fit.samples["walk_sd"][:, k], COVERAGE), strict=True))
            for k in range(shape.n_causes)
        ]
    if job.test_rows is not None and job.test_table is not None:
        test = build_design(job.test_rows, job.test_table, job.spec, scaling, levels, causes, n_rows, job.step_s)
        score = held_out_score(params, test)
        result.update(
            {
                "elpd": float(score.log_density.sum()),
                "elpd_mcse": float(np.sqrt(np.sum(np.square(score.mcse)))),
                "episode_ids": list(test.episode_ids),
                "per_episode": score.log_density.tolist(),
                "clamped_rows": clamped_rows(job.test_rows, n_rows),
            }
        )
        result["secondary"] = secondary_metrics(params, test)
        thinned = subset_params(params, thinned_indices(fit, job.settings))
        if job.hazards is not None:
            write_hazards(job.hazards, thinned, test)
            result["hazards_file"] = str(job.hazards)
        if RECOVERED in causes:
            result["open_check"] = open_check(job, thinned, scaling, levels, causes, n_rows)
    if job.draws is not None:
        write_draws(job.draws, fit, design, scaling, job.spec)
        result["draws_file"] = str(job.draws)
        result["prior_sensitivity"] = prior_sensitivity(
            log_prior(fit), {f"{row['cause']}:{row['column']}": params["coefficients"][:, k, c] for k, c, row in _coefficient_index(design)}
        )
    return _jsonable(result)


def _coefficient_index(design: RaceDesign) -> Iterator[tuple[int, int, dict[str, str]]]:
    for k, cause in enumerate(design.causes):
        for c, column in enumerate(design.columns):
            if column in race_model.RACE_COLUMNS or column in ("defender_part", "receiver_part", "contested_from_catch"):
                yield k, c, {"cause": cause, "column": column}


def _map_job(job: FitJob) -> dict[str, Any]:
    scaling, levels, causes, n_rows = fold_setup(job.train_rows, job.train_table, job.candidates, job.step_s)
    design = build_design(job.train_rows, job.train_table, job.spec, scaling, levels, causes, n_rows, job.step_s)
    shape = model_shape(design, scaling.time_unit_s)
    fit = fit_race_map(design, shape)
    result: dict[str, Any] = {
        "kind": "map",
        "variant": job.variant,
        "model": job.spec.name,
        "game": None if job.game is None else str(job.game),
        "causes": list(causes),
        "columns": list(design.columns),
        "converged": fit.converged,
        "failure": fit.failure,
        "outer_iterations": fit.outer_iterations,
        "newton_steps": fit.newton_steps,
        "max_laml_decrease": fit.max_laml_decrease,
        "runtime_s": fit.runtime_s,
    }
    if not fit.converged:
        return _jsonable(result)
    params = map_params(fit, design, shape)
    errors = fixed_standard_errors(fit, shape)
    result["coefficients"] = [
        {"cause": cause, "column": column, "estimate": float(params["coefficients"][0, k, c]), "se": float(errors[k, c])}
        for k, cause in enumerate(design.causes)
        for c, column in enumerate(design.columns)
    ]
    result["sds"] = {group: params[f"{group}_sd"][0].tolist() for group in shape.group_names}
    if job.test_rows is None:
        result.update(
            {
                "params": _params_payload(params),
                "scaling": asdict(scaling),
                "levels": {name: list(values) for name, values in levels.items()},
                "n_rows": n_rows,
                "group_names": list(shape.group_names),
            }
        )
    if job.test_rows is not None and job.test_table is not None:
        test = build_design(job.test_rows, job.test_table, job.spec, scaling, levels, causes, n_rows, job.step_s)
        score = held_out_score(new_game_params(params, job.score_draws, job.settings.seed), test)
        result.update(
            {
                "elpd": float(score.log_density.sum()),
                "elpd_mcse": float(np.sqrt(np.sum(np.square(score.mcse)))),
                "episode_ids": list(test.episode_ids),
                "per_episode": score.log_density.tolist(),
                "clamped_rows": clamped_rows(job.test_rows, n_rows),
            }
        )
    return _jsonable(result)


@dataclass(frozen=True)
class SimulationJob:
    process: str
    seed: int
    rows: pd.DataFrame
    table: pd.DataFrame
    truth: Truth
    step_s: float
    score_draws: int
    excess: dict[str, np.ndarray] = field(default_factory=dict)
    leads: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    lag: int = 0


def _map_runner(step_s: float, n_draws: int, seed: int) -> Callable[[Sequence[Fold], Sequence[RaceSpec]], list[dict[str, Any]]]:
    def run(folds: Sequence[Fold], specs: Sequence[RaceSpec]) -> list[dict[str, Any]]:
        return [map_fold_score(fold, spec, CAUSES, step_s, n_draws, seed) for fold in folds for spec in specs]

    return run


def _light(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{key: value for key, value in row.items() if key not in ("episode_ids", "per_episode")} for row in rows]


def refresh_table(table: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    first = rows[rows["row"].eq(0)].set_index("episode_id")
    indexed = table.set_index("episode_id")
    kept = indexed.loc[indexed.index.intersection(first.index)].copy()
    kept["first_gap"] = first.loc[kept.index, "gap"].to_numpy(dtype=float)
    kept["log1p_first_gap"] = np.log1p(kept["first_gap"].to_numpy(dtype=float))
    kept["approach_speed_at_catch"] = first.loc[kept.index, "approach_speed"].to_numpy(dtype=float)
    kept["defender_part_at_catch"] = first.loc[kept.index, "defender_part"].to_numpy(dtype=float)
    if "defenderId" in kept and "defenderId" in first:
        kept["defenderId"] = first.loc[kept.index, "defenderId"].to_numpy()
    return kept.reset_index()


@dataclass(frozen=True)
class AnticipationData:
    rows: pd.DataFrame
    table: pd.DataFrame
    commit_rows: pd.DataFrame
    commit_table: pd.DataFrame


def anticipation_data(anticipated: Anticipated, table: pd.DataFrame) -> AnticipationData:
    return AnticipationData(
        anticipated.primary, refresh_table(table, anticipated.primary), anticipated.commit, refresh_table(table, anticipated.commit)
    )


def simulated_rows(job: SimulationJob) -> pd.DataFrame:
    rng = np.random.default_rng([job.seed, sum(map(ord, job.process))])
    gap_effect, rate_effect = POWER_PROCESSES.get(job.process, (0.0, 0.0))
    return simulate_outcomes(job.rows, job.table, job.truth, rng, gap_effect, rate_effect)


def _simulation_job(job: SimulationJob) -> dict[str, Any]:
    run = _map_runner(job.step_s, job.score_draws, job.seed)
    if job.process == ANTICIPATION:
        rng = np.random.default_rng([job.seed, sum(map(ord, job.process))])
        simulated = simulate_outcomes(job.rows, job.table, job.truth, rng)
        anticipated = anticipate(simulated, job.excess, job.truth.causes, job.leads, job.step_s, rng)
        frames = anticipation_data(anticipated, job.table)
        lagged = lagged_a(job.lag)
        primary = run(split_folds(frames.rows, frames.table), (MODEL_A, MODEL_B, lagged))
        commit = run(split_folds(frames.commit_rows, frames.commit_table), (MODEL_A, MODEL_B))
        gate = paired(primary, MODEL_A.name, MODEL_B.name)
        lag = paired(primary, lagged.name, MODEL_B.name)
        commit_comparison = paired(commit, MODEL_A.name, MODEL_B.name)
        label = bool(gate["passed"] and lag["passed"] and commit_comparison["passed"])
        failed = not (gate["converged"] and lag["converged"] and commit_comparison["converged"])
        return _jsonable(
            {
                "process": job.process,
                "seed": job.seed,
                "counts": outcome_counts(anticipated.primary),
                "commit_counts": outcome_counts(anticipated.commit),
                "clipped_gaps": anticipated.clipped_gaps,
                "gate": gate,
                "lag": lag,
                "commit": commit_comparison,
                "label": label,
                "failed": failed,
                "scores": _light(primary + commit),
            }
        )
    simulated = simulated_rows(job)
    scores = run(split_folds(simulated, job.table), (MODEL_A, MODEL_B))
    comparison = paired(scores, MODEL_A.name, MODEL_B.name)
    return _jsonable(
        {
            "process": job.process,
            "seed": job.seed,
            "counts": outcome_counts(simulated),
            "gate": comparison,
            "failed": not comparison["converged"],
            "scores": _light(scores),
        }
    )


@dataclass(frozen=True)
class RecoveryJob:
    seed: int
    rows: pd.DataFrame
    table: pd.DataFrame
    step_s: float
    engine: str
    settings: SamplerSettings


def _recovery_job(job: RecoveryJob) -> dict[str, Any]:
    scaling, levels, causes, n_rows = fold_setup(job.rows, job.table, CAUSES, job.step_s)
    truth = recovery_truth(job.rows, job.table, causes, n_rows, len(MODEL_A.columns()))
    simulated, params, _ = simulate_recovery(job.rows, job.table, truth, job.seed, causes, job.step_s)
    simulated_causes = fit_causes(simulated, CAUSES)
    if simulated_causes != causes:
        return {
            "seed": job.seed,
            "engine": job.engine,
            "converged": False,
            "failure": f"simulated causes {simulated_causes} differ from {causes}",
        }
    simulated_scaled = build_design(simulated, job.table, MODEL_A, scaling, levels, causes, n_rows, job.step_s)
    shape = model_shape(simulated_scaled, scaling.time_unit_s)
    result: dict[str, Any] = {
        "seed": job.seed,
        "engine": job.engine,
        "counts": outcome_counts(simulated),
        "truth": params["coefficients"][0].tolist(),
    }
    if job.engine == "map":
        fit = fit_race_map(simulated_scaled, shape)
        result.update({"converged": fit.converged, "failure": fit.failure, "max_laml_decrease": fit.max_laml_decrease})
        if fit.converged:
            result["estimate"] = map_params(fit, simulated_scaled, shape)["coefficients"][0].tolist()
            result["se"] = fixed_standard_errors(fit, shape).tolist()
        return _jsonable(result)
    fit = fit_race_nuts(simulated_scaled, shape, job.settings)
    draws = nuts_params(fit)["coefficients"]
    m = draws.shape[1] * draws.shape[2]
    bonferroni = 1 - (1 - COVERAGE) / m
    low = np.quantile(draws, (1 - bonferroni) / 2, axis=0)
    high = np.quantile(draws, 1 - (1 - bonferroni) / 2, axis=0)
    truth_values = params["coefficients"][0]
    result.update(
        {
            "converged": fit.diagnostics.passed,
            "diagnostics": asdict(fit.diagnostics),
            "covered": ((low <= truth_values) & (truth_values <= high)).tolist(),
            "all_covered": bool(((low <= truth_values) & (truth_values <= high)).all()),
            "bonferroni_level": bonferroni,
        }
    )
    return _jsonable(result)


@dataclass(frozen=True)
class SimulationNutsJob:
    process: str
    seed: int
    game: object
    spec: RaceSpec
    rows: pd.DataFrame
    table: pd.DataFrame
    truth: Truth
    step_s: float
    settings: SamplerSettings


def _simulation_nuts_job(job: SimulationNutsJob) -> dict[str, Any]:
    simulated = simulated_rows(SimulationJob(job.process, job.seed, job.rows, job.table, job.truth, job.step_s, 0))
    fold = next(fold for fold in split_folds(simulated, job.table) if fold.game == job.game)
    train, test, scaling = fold_designs(fold, job.spec, CAUSES, job.step_s)
    fit = fit_race_nuts(train, model_shape(train, scaling.time_unit_s), job.settings)
    score = held_out_score(nuts_params(fit), test)
    return _jsonable(
        {
            "process": job.process,
            "seed": job.seed,
            "game": str(job.game),
            "model": job.spec.name,
            "converged": fit.diagnostics.passed,
            "elpd": float(score.log_density.sum()),
            "diagnostics": asdict(fit.diagnostics),
        }
    )


Pending = dict[tuple[Any, ...], tuple[Callable[..., dict[str, Any]], tuple[Any, ...], Path, str]]


@contextmanager
def limited_threads(threads: int) -> Iterator[None]:
    saved = {name: os.environ.get(name) for name in BLAS_THREAD_VARIABLES}
    os.environ.update({name: str(threads) for name in BLAS_THREAD_VARIABLES})
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


class TaskFailure(RuntimeError):
    def __init__(self, failures: Mapping[tuple[Any, ...], str]) -> None:
        self.failures = dict(failures)
        listed = "; ".join(f"{' '.join(map(str, label))}: {error}" for label, error in self.failures.items())
        super().__init__(f"{len(self.failures)} task(s) failed, no further task was started, finished tasks are cached: {listed}")


def run_tasks(pending: Pending, config: RaceConfig, progress: Callable[[str], None]) -> dict[tuple[Any, ...], dict[str, Any]]:
    results: dict[tuple[Any, ...], dict[str, Any]] = {}
    to_run: dict[tuple[Any, ...], tuple[Callable[..., dict[str, Any]], tuple[Any, ...], Path, str]] = {}
    for label, (function, arguments, path, engine) in pending.items():
        if path.is_file():
            results[label] = json.loads(path.read_text())
        else:
            to_run[label] = (function, arguments, path, engine)
    progress(f"tasks: {len(results)} cached, {len(to_run)} to run")
    failures: dict[tuple[Any, ...], str] = {}
    for engine, workers in (("nuts", config.workers), ("map", config.map_workers)):
        selected = {label: task for label, task in to_run.items() if task[3] == engine}
        if not selected or failures:
            continue
        context = multiprocessing.get_context("spawn")
        with limited_threads(MAP_THREADS) if engine == "map" else _nothing():
            with ProcessPoolExecutor(
                workers, mp_context=context, initializer=_initialise_worker, initargs=(config.settings.chains,)
            ) as pool:
                futures: dict[Future[dict[str, Any]], tuple[Any, ...]] = {
                    pool.submit(function, *arguments): label for label, (function, arguments, _, _) in selected.items()
                }
                for future in as_completed(futures):
                    label = futures[future]
                    if future.cancelled():
                        continue
                    try:
                        item = {**future.result(), "written_at_unix_s": time.time()}
                    except Exception as error:
                        failures[label] = repr(error)
                        progress(f"{' '.join(map(str, label))}: failed with {error!r}; no further task is started")
                        for other in futures:
                            other.cancel()
                        continue
                    results[label] = item
                    write_text_atomic(selected[label][2], json.dumps(item, default=str))
                    progress(progress_line(label, item))
    if failures:
        raise TaskFailure(failures)
    return {label: results[label] for label in pending}


@contextmanager
def _nothing() -> Iterator[None]:
    yield


def progress_line(label: tuple[Any, ...], item: Mapping[str, Any]) -> str:
    text = " ".join(str(part) for part in label)
    if "diagnostics" in item and isinstance(item["diagnostics"], Mapping):
        diagnostics = item["diagnostics"]
        text += (
            f": outcome={diagnostics['outcome']} rhat={diagnostics['max_rhat']:.4f} ess_bulk={diagnostics['min_ess_bulk']:.0f} "
            f"ess_tail={diagnostics['min_ess_tail']:.0f} div={diagnostics['divergences']} draws/chain={diagnostics['draws_per_chain']} "
            f"target={diagnostics['target_accept']} runtime_s={diagnostics['runtime_s']:.0f}"
        )
    if "elpd" in item:
        text += f" elpd={item['elpd']:.1f}"
    if "gate" in item:
        text += f" gate_passed={item['gate'].get('passed')}"
    if "converged" in item:
        text += f" converged={item['converged']}"
    return text


@dataclass(frozen=True)
class Run:
    cache_dir: Path
    data: RaceData
    config: RaceConfig
    code: str = field(default_factory=lambda: code_digest())

    def identity(self) -> dict[str, Any]:
        return {
            "version": RACE_VERSION,
            "code": self.code,
            "games": [game.key for game in self.data.games],
            "settings": asdict(self.config.settings),
        }

    def outputs_identity(self) -> dict[str, Any]:
        return {**self.identity(), "thresholds": list(self.config.thresholds)}

    def path(self, kind: str, key: object, suffix: str = "json") -> Path:
        directory = {"json": "tasks", "npz": "draws"}[suffix]
        return self.cache_dir / "race" / directory / f"{kind}_{_digest({**self.identity(), 'kind': kind, 'key': key})}.{suffix}"

    def output(self, kind: str) -> Path:
        return self.cache_dir / "race" / f"{kind}_{_digest(self.outputs_identity())}.json"

    def relative(self, path: Path) -> str:
        return str(path.relative_to(self.cache_dir)) if path.is_relative_to(self.cache_dir) else str(path)

    def draws_path(self, variant: DataVariant, spec: RaceSpec) -> Path:
        return self.path("draws", [variant.name, spec.name, "full", "nuts"], "npz")

    def fit(self, variant: DataVariant, spec: RaceSpec, engine: str, write_draws_file: bool = False) -> Pending:
        rows, table = self.data.frames(variant)
        key = (variant.name, spec.name, "full")
        draws = self.draws_path(variant, spec) if write_draws_file and engine == "nuts" else None
        job = FitJob(variant.name, spec, rows, table, variant.candidates, self.data.step_s, self.config.settings, draws=draws)
        function = _nuts_job if engine == "nuts" else _map_job
        return {(engine, *key): (function, (job,), self.path(engine, [*key, asdict(spec)]), engine)}

    def logo(self, variant: DataVariant, specs: Sequence[RaceSpec], engine: str, hazards_for: Sequence[str] = ()) -> Pending:
        pending: Pending = {}
        folds = self.data.folds(variant)
        for fold in folds:
            for spec in specs:
                key = (variant.name, spec.name, str(fold.game))
                hazard_file = self.path("hazards", [*key, engine], "npz") if spec.name in hazards_for and engine == "nuts" else None
                job = FitJob(
                    variant.name,
                    spec,
                    fold.train_rows,
                    fold.train_table,
                    variant.candidates,
                    self.data.step_s,
                    self.config.settings,
                    fold.test_rows,
                    fold.test_table,
                    fold.game,
                    hazards=hazard_file,
                    score_draws=self.config.score_draws,
                )
                function = _nuts_job if engine == "nuts" else _map_job
                pending[(engine, *key)] = (function, (job,), self.path(engine, [*key, asdict(spec)]), engine)
        return pending


def _scores(results: Mapping[tuple[Any, ...], Mapping[str, Any]], engine: str, variant: str) -> list[dict[str, Any]]:
    rows = []
    for label, item in results.items():
        if label[0] == engine and label[1] == variant and label[3] != "full":
            converged = item["diagnostics"]["passed"] if engine == "nuts" else item["converged"]
            rows.append({**item, "game": label[3], "model": label[2], "converged": bool(converged)})
    return rows


def comparison(
    results: Mapping[tuple[Any, ...], Mapping[str, Any]], engine: str, variant: str, model: str, reference: str
) -> dict[str, Any]:
    return {"available": True, **paired(_scores(results, engine, variant), model, reference)}


def fits_converged(results: Mapping[tuple[Any, ...], Mapping[str, Any]], variant: str, models: Sequence[str]) -> bool:
    entries = [item for label, item in results.items() if label[0] == "nuts" and label[1] == variant and label[2] in models]
    return bool(entries) and all(item["diagnostics"]["passed"] for item in entries)


def gate_fits_converged(results: Mapping[tuple[Any, ...], Mapping[str, Any]], n_games: int) -> bool:
    models = (MODEL_A.name, MODEL_B.name)
    entries = [item for label, item in results.items() if label[0] == "nuts" and label[1] == PRIMARY_DATA.name and label[2] in models]
    return len(entries) == len(models) * (n_games + 1) and all(item["diagnostics"]["passed"] for item in entries)


def failed_nuts_fits(results: Mapping[tuple[Any, ...], Mapping[str, Any]], variant: str, models: Sequence[str]) -> list[str]:
    return sorted(
        " ".join(map(str, label[1:]))
        for label, item in results.items()
        if label[0] == "nuts" and label[1] == variant and label[2] in models and not item["diagnostics"]["passed"]
    )


def null_summary(items: Sequence[Mapping[str, Any]], seeds: int) -> dict[str, Any]:
    passes = sum(bool(item["gate"]["passed"]) for item in items)
    failed = sum(bool(item["failed"]) for item in items)
    threshold = calibration_threshold(seeds)
    return {
        "seeds": len(items),
        "passes": passes,
        "failed_seeds_counted_as_passes": failed,
        "count": passes + failed,
        "threshold": threshold,
        "calibrated": bool(passes + failed < threshold),
        "events_mean": float(np.mean([item["counts"]["events"] for item in items])) if items else float("nan"),
    }


def power_summary(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    passes = sum(bool(item["gate"]["passed"]) for item in items)
    n = len(items)
    rate = passes / n if n else float("nan")
    return {
        "seeds": n,
        "passes": passes,
        "failed_seeds": sum(bool(item["failed"]) for item in items),
        "rate": rate,
        "mc_se": float(np.sqrt(rate * (1 - rate) / n)) if n else float("nan"),
        "events_mean": float(np.mean([item["counts"]["events"] for item in items])) if items else float("nan"),
    }


def anticipation_summary(items: Sequence[Mapping[str, Any]], seeds: int) -> dict[str, Any]:
    threshold = calibration_threshold(seeds)
    label = sum(bool(item["label"]) or bool(item["failed"]) for item in items)
    return {
        "seeds": len(items),
        "gate_passes": sum(bool(item["gate"]["passed"]) for item in items),
        "lag_passes": sum(bool(item["lag"]["passed"]) for item in items),
        "commit_passes": sum(bool(item["commit"]["passed"]) for item in items),
        "label_awarded": sum(bool(item["label"]) for item in items),
        "failed_seeds_counted_as_label": sum(bool(item["failed"]) for item in items),
        "count": label,
        "threshold": threshold,
        "label_excluded": bool(label >= threshold),
        "clipped_gaps": int(sum(item["clipped_gaps"] for item in items)),
    }


def laml_beyond_tolerance(items: Sequence[Mapping[str, Any]]) -> int:
    return sum(float(item.get("max_laml_decrease") or 0.0) > LAML_TOLERANCE for item in items)


def recovery_summary(
    map_items: Sequence[Mapping[str, Any]], nuts_items: Sequence[Mapping[str, Any]], columns: Sequence[str]
) -> dict[str, Any]:
    usable = [item for item in map_items if item.get("converged")]
    failed = len(map_items) - len(usable)
    result: dict[str, Any] = {
        "seeds": len(map_items),
        "converged": len(usable),
        "failed_seeds": failed,
        "max_laml_decrease": max((item.get("max_laml_decrease", 0.0) for item in usable), default=0.0),
        "laml_decrease_beyond_tolerance": laml_beyond_tolerance(map_items),
        "nuts": [{"seed": item["seed"], "converged": item.get("converged"), "all_covered": item.get("all_covered")} for item in nuts_items],
    }
    if len(usable) < 2:
        return {**result, "unbiased": False, "tests": []}
    estimate = np.array([item["estimate"] for item in usable])
    truth = np.array([item["truth"] for item in usable])
    se = np.array([item["se"] for item in usable])
    standardised = (estimate - truth) / se
    n_tests = standardised.shape[1] * standardised.shape[2]
    tests = []
    for cause in range(standardised.shape[1]):
        for column in range(standardised.shape[2]):
            statistic = ttest_1samp(standardised[:, cause, column], 0.0)
            tests.append(
                {
                    "cause": cause,
                    "column": columns[column],
                    "mean_standardised_error": float(standardised[:, cause, column].mean()),
                    "p_value": float(statistic.pvalue),
                    "rejected": bool(statistic.pvalue < (1 - COVERAGE) / n_tests),
                }
            )
    result.update({"unbiased": failed == 0 and not any(test["rejected"] for test in tests), "tests": tests})
    return result


def integration_summary(
    map_items: Mapping[tuple[str, int], Mapping[str, Any]], nuts_items: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    rows = []
    for (process, seed), item in sorted(map_items.items()):
        entries = [entry for entry in nuts_items if entry["process"] == process and entry["seed"] == seed]
        nuts = paired(entries, MODEL_A.name, MODEL_B.name)
        converged = bool(nuts.get("converged"))
        map_converged = bool(item["gate"].get("converged"))
        map_difference = item["gate"].get("difference", float("nan"))
        nuts_difference = nuts.get("difference", float("nan")) if converged else float("nan")
        rows.append(
            {
                "process": process,
                "seed": seed,
                "map_difference": map_difference,
                "nuts_difference": nuts_difference,
                "nuts_converged": converged,
                "map_converged": map_converged,
                "agree": bool(
                    converged and map_converged and abs(nuts_difference - map_difference) < race_simulation.SMALL_ELPD_DIFFERENCE
                ),
            }
        )
    return rows


def gate_outcome(nuts_converged: bool, null: Mapping[str, Any], v4: bool, nuts: Mapping[str, Any]) -> str:
    if not nuts_converged:
        return "inconclusive (convergence)"
    if not null["calibrated"] or not v4:
        return "inconclusive (rule not calibrated)"
    return "pass" if nuts["passed"] else "fail"


def race_label(
    outcome: str, v4: bool, anticipation: Mapping[str, Any], commit: Mapping[str, Any], lag: Mapping[str, Any], label_fits: bool
) -> str:
    if outcome != "pass":
        return "not applicable (the gate did not pass)"
    if not v4:
        return "predictive; label not awarded (V4 failed)"
    if anticipation["label_excluded"]:
        return "predictive; anticipation not excluded by the lag rule"
    if label_fits and commit.get("passed") and lag.get("passed"):
        return "race signal"
    return "predictive; compatible with anticipation"


def protocol_table(results: Mapping[tuple[Any, ...], Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for label, item in sorted(results.items(), key=lambda entry: [str(part) for part in entry[0]]):
        if label[0] != "nuts" or "diagnostics" not in item:
            continue
        diagnostics = item["diagnostics"]
        history = diagnostics["history"]
        rows.append(
            {
                "fit": " ".join(str(part) for part in label[1:]),
                "outcome": diagnostics["outcome"],
                "seed": diagnostics["seed"],
                "target_accept": diagnostics["target_accept"],
                "draws_per_chain": diagnostics["draws_per_chain"],
                "max_rhat": diagnostics["max_rhat"],
                "min_ess_bulk": diagnostics["min_ess_bulk"],
                "min_ess_tail": diagnostics["min_ess_tail"],
                "divergences": diagnostics["divergences"],
                "extensions": sum(check["action"] == "extend" for check in history),
                "restarts": sum(check["action"] == "raise_target" for check in history),
                "runtime_s": diagnostics["runtime_s"],
            }
        )
    return rows


def agreement_v1(results: Mapping[tuple[Any, ...], Mapping[str, Any]], variant: str, models: Sequence[str]) -> dict[str, Any]:
    checks = []
    for label, item in results.items():
        if label[0] != "nuts" or label[1] != variant or label[2] not in models:
            continue
        other = results.get(("map", *label[1:]))
        if other is None or not other.get("converged"):
            checks.append({"fit": " ".join(map(str, label[1:])), "available": False, "inside_share": float("nan")})
            continue
        estimates = {(row["cause"], row["column"]): row["estimate"] for row in other["coefficients"]}
        inside = [row["low"] <= estimates[(row["cause"], row["column"])] <= row["high"] for row in item["coefficients"]]
        checks.append(
            {
                "fit": " ".join(map(str, label[1:])),
                "available": True,
                "inside_share": float(np.mean(inside)),
                "all_inside": bool(all(inside)),
            }
        )
    return {"checks": checks, "passed": bool(checks) and all(check.get("all_inside", False) for check in checks)}


def catch_grid(table: pd.DataFrame, horizon: int, step_s: float, extra: Mapping[str, pd.Series] | None = None) -> pd.DataFrame:
    n = horizon + 1
    ids = np.repeat(table["episode_id"].to_numpy(), n)
    frame = pd.DataFrame(
        {
            "episode_id": ids,
            "game_id": np.repeat(table["game_id"].to_numpy(), n),
            "row": np.tile(np.arange(n), len(table)),
            "time_s": np.tile(np.arange(n) * step_s, len(table)),
            "gap": np.repeat(table["first_gap"].to_numpy(dtype=float), n),
            "cause": NONE,
        }
    )
    for name in ("approach_speed", "defender_part", "receiver_part", "receiver_speed", "receiver_hoopward_speed"):
        frame[name] = np.nan
    for name, values in (extra or {}).items():
        frame[name] = np.repeat(values.to_numpy(dtype=float), n)
    return frame


def check_horizon(train_rows: pd.DataFrame, test_rows: pd.DataFrame, causes: Sequence[str]) -> int:
    return min(fold_horizon(train_rows, tuple(causes)), int(test_rows["row"].max()))


def open_check(
    job: FitJob, params: Params, scaling: RaceScaling, levels: Mapping[str, tuple[object, ...]], causes: Sequence[str], n_rows: int
) -> dict[str, Any]:
    try:
        horizon = check_horizon(job.train_rows, job.test_rows, causes)
    except ValueError as error:
        return {"failure": str(error)}
    starts = job.test_rows[job.test_rows["row"].eq(0)]["episode_id"]
    table = job.test_table[job.test_table["episode_id"].isin(starts)].reset_index(drop=True)
    grid = build_design(catch_grid(table, horizon, job.step_s), table, job.spec, scaling, levels, causes, n_rows, job.step_s)
    bundle = race_outputs.Bundle(params, scaling, grid)
    model = race_outputs.open_population_average(bundle, grid, len(table), horizon)
    empirical = race_outputs.empirical_open_curves(job.test_rows, causes, horizon)
    return {"horizon": horizon, "catches": len(table), **race_outputs.agreement(model, empirical)}


def secondary_metrics(params: Params, design: RaceDesign) -> dict[str, Any]:
    pieces_brier = []
    pieces_lpd = []
    total_draws = len(params["baseline"])
    probability_sum = np.zeros((len(design.row), design.n_causes + 1))
    for low in range(0, total_draws, race_model.DRAW_CHUNK):
        chunk = subset_params(params, np.arange(low, min(low + race_model.DRAW_CHUNK, total_draws)))
        probability_sum += np.exp(race_model.log_probabilities(chunk, design)).sum(axis=0)
    mean_probability = probability_sum / total_draws
    outcome = np.zeros_like(mean_probability)
    outcome[np.arange(len(design.cause)), design.cause] = 1.0
    pieces_brier.append(np.square(mean_probability - outcome).sum(axis=1))
    pieces_lpd.append(np.log(mean_probability[np.arange(len(design.cause)), design.cause]))
    brier = np.concatenate(pieces_brier)
    lpd = np.concatenate(pieces_lpd)
    labels = np.array([NONE, *design.causes], dtype=object)[design.cause]
    return {
        "brier_sum": float(brier.sum()),
        "rows": int(len(brier)),
        "row_lpd_by_outcome": {str(label): float(lpd[labels == label].sum()) for label in np.unique(labels)},
    }


def _params_payload(params: Params) -> dict[str, Any]:
    return {name: np.asarray(values).tolist() for name, values in params.items()}


def _params_from(payload: Mapping[str, Any]) -> Params:
    return {name: np.asarray(values, dtype=float) for name, values in payload.items()}


def _scaling_from(payload: Mapping[str, Any]) -> RaceScaling:
    return RaceScaling(dict(payload["means"]), dict(payload["scales"]), tuple(payload["knots"]), float(payload["time_unit_s"]))


def _levels_from(payload: Mapping[str, Sequence[object]]) -> dict[str, tuple[object, ...]]:
    return {name: tuple(values) for name, values in payload.items()}


def truth(run: Run, spec: RaceSpec, progress: Callable[[str], None]) -> Truth:
    path = run.path("truth", spec.name)
    if path.is_file():
        payload = json.loads(path.read_text())
    else:
        rows, table = run.data.frames(PRIMARY_DATA)
        fitted, fit = truth_from_map(rows, table, spec, CAUSES, run.data.step_s)
        payload = _jsonable(
            {
                "spec": asdict(spec),
                "scaling": asdict(fitted.scaling),
                "levels": {name: list(values) for name, values in fitted.levels.items()},
                "causes": list(fitted.causes),
                "n_rows": fitted.n_rows,
                "step_s": fitted.step_s,
                "params": _params_payload(fitted.params),
                "fit": {
                    "outer_iterations": fit.outer_iterations,
                    "newton_steps": fit.newton_steps,
                    "max_laml_decrease": fit.max_laml_decrease,
                    "runtime_s": fit.runtime_s,
                },
            }
        )
        write_text_atomic(path, json.dumps(payload))
        progress(f"truth {spec.name}: MAP fit on the real data, {fit.outer_iterations} outer iterations, {fit.runtime_s:.0f} s")
    return Truth(
        RaceSpec(**payload["spec"]),
        _scaling_from(payload["scaling"]),
        _levels_from(payload["levels"]),
        tuple(payload["causes"]),
        int(payload["n_rows"]),
        float(payload["step_s"]),
        _params_from(payload["params"]),
    )


def simulations_path(run: Run) -> Path:
    counts = {"seeds": run.config.simulation_seeds, "nuts_seeds": run.config.nuts_seeds}
    return run.cache_dir / "race" / f"simulations_{_digest({**run.identity(), **counts})}.json"


def simulation_stage(run: Run, progress: Callable[[str], None]) -> dict[str, Any]:
    destination = simulations_path(run)
    if destination.is_file():
        return json.loads(destination.read_text())
    rows, table = run.data.frames(PRIMARY_DATA)
    step = run.data.step_s
    truth_b = truth(run, MODEL_B, progress)
    leads = keyframes(shot_leads_s(run.data.episodes), step)
    lag = checked_lag(run.data.episodes, step)
    excess = event_aligned_excess(rows, truth_b.causes, int(leads.max()))
    pending: Pending = {}
    config = run.config
    for seed in range(config.simulation_seeds):
        for process in (NULL_PROCESS, *POWER_PROCESSES, ANTICIPATION):
            job = SimulationJob(process, seed, rows, table, truth_b, step, config.score_draws, excess, leads, lag)
            pending[("simulation", process, seed)] = (_simulation_job, (job,), run.path("simulation", [process, seed]), "map")
        recovery = RecoveryJob(seed, rows, table, step, "map", config.settings)
        pending[("recovery", "map", seed)] = (_recovery_job, (recovery,), run.path("recovery", ["map", seed]), "map")
    games = sorted(table["game_id"].unique())
    for seed in range(config.nuts_seeds):
        recovery = RecoveryJob(seed, rows, table, step, "nuts", config.settings)
        pending[("recovery", "nuts", seed)] = (_recovery_job, (recovery,), run.path("recovery", ["nuts", seed]), "nuts")
        for process in INTEGRATION_PROCESSES:
            for game in games:
                for spec in (MODEL_A, MODEL_B):
                    job = SimulationNutsJob(process, seed, game, spec, rows, table, truth_b, step, config.settings)
                    key = ("simulation_nuts", process, seed, str(game), spec.name)
                    pending[key] = (_simulation_nuts_job, (job,), run.path("simulation_nuts", list(key[1:])), "nuts")
    progress("stage simulations: null, power, anticipation and recovery (MAP), recovery coverage and integration seeds (NUTS)")
    results = run_tasks(pending, config, progress)
    by_process = {
        process: [results[("simulation", process, seed)] for seed in range(config.simulation_seeds)]
        for process in (NULL_PROCESS, *POWER_PROCESSES, ANTICIPATION)
    }
    recovery_map = [results[("recovery", "map", seed)] for seed in range(config.simulation_seeds)]
    recovery_nuts = [results[("recovery", "nuts", seed)] for seed in range(config.nuts_seeds)]
    integration_map = {
        (process, seed): results[("simulation", process, seed)] for process in INTEGRATION_PROCESSES for seed in range(config.nuts_seeds)
    }
    integration_nuts = [item for label, item in results.items() if label[0] == "simulation_nuts"]
    recovery = recovery_summary(recovery_map, recovery_nuts, MODEL_A.columns())
    integration = integration_summary(integration_map, integration_nuts)
    simulation_scores = [score for items in by_process.values() for item in items for score in item["scores"]]
    v4 = bool(recovery["unbiased"] and integration and all(row["agree"] for row in integration))
    summary = _jsonable(
        {
            "frozen_at_unix_s": time.time(),
            "code": run.code,
            "seeds": config.simulation_seeds,
            "nuts_seeds": config.nuts_seeds,
            "preregistered_counts": config.simulation_seeds == SIMULATION_SEEDS and config.nuts_seeds == NUTS_SEEDS,
            "lag_keyframes": lag,
            "shot_leads_keyframes": {str(value): int(count) for value, count in zip(*np.unique(leads, return_counts=True), strict=True)},
            "excess": {name: values.tolist() for name, values in excess.items()},
            "truth_b_causes": list(truth_b.causes),
            "null": null_summary(by_process[NULL_PROCESS], config.simulation_seeds),
            "power": {process: power_summary(by_process[process]) for process in POWER_PROCESSES},
            "anticipation": anticipation_summary(by_process[ANTICIPATION], config.simulation_seeds),
            "recovery": recovery,
            "integration": integration,
            "v4": {
                "passed": v4,
                "map_unbiased": recovery["unbiased"],
                "integration_agree": bool(integration and all(row["agree"] for row in integration)),
            },
            "map_laml": {
                "tolerance": LAML_TOLERANCE,
                "fits": len(simulation_scores) + len(recovery_map),
                "decrease_beyond_tolerance": laml_beyond_tolerance(simulation_scores) + laml_beyond_tolerance(recovery_map),
            },
            "per_seed": {
                process: [
                    {key: item[key] for key in ("seed", "counts", "failed")}
                    | {"difference": item["gate"].get("difference"), "passed": item["gate"].get("passed")}
                    for item in items
                ]
                for process, items in by_process.items()
            },
        }
    )
    write_text_atomic(destination, json.dumps(summary, indent=1, default=str))
    progress(f"simulations frozen: {destination}")
    return summary


def gate_pending(run: Run) -> Pending:
    pending: Pending = {}
    for engine in ("nuts", "map"):
        for spec in (MODEL_A, MODEL_B):
            pending.update(run.fit(PRIMARY_DATA, spec, engine, True))
        pending.update(run.logo(PRIMARY_DATA, (MODEL_A, MODEL_B), engine, (MODEL_A.name, MODEL_B.name)))
    pending.update(run.logo(PRIMARY_DATA, (NULL_MODEL,), "nuts"))
    return pending


def label_pending(run: Run, lag: int) -> Pending:
    pending: Pending = {}
    lagged = lagged_a(lag)
    for engine in ("nuts", "map"):
        for spec in (MODEL_A, MODEL_B):
            pending.update(run.fit(COMMIT_DATA, spec, engine))
        pending.update(run.logo(COMMIT_DATA, (MODEL_A, MODEL_B), engine))
        pending.update(run.fit(PRIMARY_DATA, lagged, engine))
        pending.update(run.logo(PRIMARY_DATA, (lagged,), engine))
    for spec in (MODEL_B_STAR, MODEL_B_REC):
        pending.update(run.fit(PRIMARY_DATA, spec, "nuts"))
        pending.update(run.logo(PRIMARY_DATA, (spec,), "nuts"))
    return pending


def first_event_pending(run: Run) -> Pending:
    pending: Pending = {}
    for engine in ("nuts", "map"):
        pending.update(run.fit(TIME_ZERO_DATA, TIME_ZERO_MODEL, engine, True))
        for threshold in run.config.thresholds:
            pending.update(run.fit(open_data(threshold), FIRST_TRANSITION, engine, True))
            pending.update(run.fit(contested_data(threshold), SECOND_TRANSITION, engine, True))
    pending.update(run.logo(TIME_ZERO_DATA, (TIME_ZERO_MODEL,), "nuts"))
    for threshold in run.config.thresholds:
        pending.update(run.logo(open_data(threshold), (FIRST_TRANSITION, NULL_MODEL), "nuts"))
    return pending


ASSIGNED_DATA = DataVariant("assigned", gap=ASSIGNED_AT_CATCH)
SENSITIVITY_FULL = (
    (PRIMARY_DATA, MODEL_A_SPLIT),
    (PRIMARY_DATA, lagged_a(1)),
    (PRIMARY_DATA, lagged_a(2)),
    (DataVariant("franks", gap=FRANKS), MODEL_A),
    (DataVariant("action", definition=ACTION), MODEL_A),
    (DataVariant("touch_end_censored", recode="touch_end_censored"), MODEL_A),
    (DataVariant("censored_as_other", recode="censored_as_other"), MODEL_A),
    (PRIMARY_DATA, MODEL_A_SPLINE),
    (DataVariant("time_zero_row0", time_zero=True, from_row=1), TIME_ZERO_MODEL),
    (DataVariant("from_row1", from_row=1), MODEL_B),
)


def sensitivity_pending(run: Run) -> Pending:
    pending: Pending = {}
    for variant, spec in SENSITIVITY_FULL:
        pending.update(run.fit(variant, spec, "nuts"))
    for threshold in run.config.thresholds:
        pending.update(run.fit(contested_data(threshold), SECOND_TRANSITION_TIME, "nuts"))
    for spec in (MODEL_A, MODEL_B):
        pending.update(run.fit(ASSIGNED_DATA, spec, "nuts"))
    pending.update(run.logo(ASSIGNED_DATA, (MODEL_A, MODEL_B), "nuts"))
    return pending


def bundle_from_draws(path: Path, step_s: float) -> race_outputs.Bundle:
    stored = read_draws(path)
    template = race_outputs.template_design(
        stored.columns, stored.causes, stored.levels, stored.fit.shape.n_rows, step_s, stored.fit.shape.group_names
    )
    return race_outputs.Bundle(nuts_params(stored.fit), stored.scaling, template)


def bundle_from_map(item: Mapping[str, Any], step_s: float) -> race_outputs.Bundle:
    levels = _levels_from(item["levels"])
    template = race_outputs.template_design(
        item["columns"], item["causes"], levels, int(item["n_rows"]), step_s, tuple(item["group_names"])
    )
    return race_outputs.Bundle(_params_from(item["params"]), _scaling_from(item["scaling"]), template)


@dataclass(frozen=True)
class CurveSpec:
    contexts: tuple[race_outputs.Context, ...]
    thresholds: tuple[float, ...]
    horizon: int
    surface: dict[str, list[float]]
    surface_rows: tuple[int, ...]
    paths: dict[str, dict[str, list[float]]]


def curve_spec(rows: pd.DataFrame, table: pd.DataFrame, thresholds: Sequence[float]) -> CurveSpec:
    horizon = fold_horizon(rows, CAUSES)
    levels = race_model.fit_levels(table)
    quantiles = race_outputs.gap_quantiles(table)
    contexts = []
    for zone in (None, *(str(level) for level in levels["zone"])):
        for quantile, gap in quantiles.items():
            contexts.append(race_outputs.Context(f"{zone or 'population'}|q{quantile:g}", zone, gap))
    paths = {
        f"q{quantile:g}": {name: values.tolist() for name, values in path.items()}
        for quantile, path in race_outputs.path_quantiles(rows, horizon).items()
    }
    return CurveSpec(tuple(contexts), tuple(thresholds), horizon, race_outputs.surface_points(rows), tuple(range(horizon + 1)), paths)


def curve_arrays(bundles: Mapping[str, race_outputs.Bundle], spec: CurveSpec) -> Iterator[tuple[str, np.ndarray]]:
    if "time_zero" in bundles and "B" in bundles:
        for context in spec.contexts:
            yield f"from_catch|{context.name}", race_outputs.from_catch_curves(bundles["time_zero"], bundles["B"], context, spec.horizon)
    for threshold in spec.thresholds:
        names = (f"open_{threshold:g}", f"contested_{threshold:g}")
        if "time_zero" in bundles and all(name in bundles for name in names):
            for context in spec.contexts:
                yield (
                    f"first_event|{threshold:g}|{context.name}",
                    race_outputs.first_event_curves(
                        bundles["time_zero"], bundles[names[0]], bundles[names[1]], context, threshold, spec.horizon
                    ),
                )
    if "A" in bundles:
        values, _ = race_outputs.surface_curves(bundles["A"], spec.surface, spec.surface_rows)
        yield "surface", values
        for name, path in spec.paths.items():
            yield (
                f"conditional|{name}",
                race_outputs.conditional_curves(bundles["A"], {key: np.asarray(value) for key, value in path.items()}),
            )


def _resampled(frame: pd.DataFrame, chosen: Sequence[object]) -> pd.DataFrame:
    parts = []
    for copy, game in enumerate(chosen):
        part = frame[frame["game_id"].eq(game)]
        parts.append(part.assign(game_id=f"{game}#{copy}", episode_id=part["episode_id"].astype(str) + f"#{copy}"))
    return pd.concat(parts, ignore_index=True)


@dataclass(frozen=True)
class BootstrapJob:
    index: int
    rows: pd.DataFrame
    table: pd.DataFrame
    time_zero: pd.DataFrame
    curves: CurveSpec
    step_s: float
    destination: Path


def map_bundle(
    rows: pd.DataFrame, table: pd.DataFrame, spec: RaceSpec, candidates: Sequence[str], step_s: float
) -> race_outputs.Bundle | str:
    scaling, levels, causes, n_rows = fold_setup(rows, table, candidates, step_s)
    design = build_design(rows, table, spec, scaling, levels, causes, n_rows, step_s)
    shape = model_shape(design, scaling.time_unit_s)
    fit = fit_race_map(design, shape)
    if not fit.converged:
        return str(fit.failure)
    template = race_outputs.template_design(design.columns, causes, levels, n_rows, step_s, shape.group_names)
    return race_outputs.Bundle(map_params(fit, design, shape), scaling, template)


def map_bundles(
    rows: pd.DataFrame, table: pd.DataFrame, time_zero: pd.DataFrame, thresholds: Sequence[float], step_s: float
) -> tuple[dict[str, race_outputs.Bundle], dict[str, str]]:
    plan: dict[str, tuple[RaceSpec, pd.DataFrame, pd.DataFrame, tuple[str, ...]]] = {
        "time_zero": (TIME_ZERO_MODEL, time_zero, time_zero, CAUSES),
        "B": (MODEL_B, rows, table, CAUSES),
        "A": (MODEL_A, rows, table, CAUSES),
    }
    for threshold in thresholds:
        open_rows, contested = first_event_rows(rows, threshold)
        plan[f"open_{threshold:g}"] = (
            FIRST_TRANSITION,
            open_rows,
            table[table["episode_id"].isin(open_rows["episode_id"])],
            FIRST_EVENT_CAUSES,
        )
        plan[f"contested_{threshold:g}"] = (SECOND_TRANSITION, contested, table[table["episode_id"].isin(contested["episode_id"])], CAUSES)
    bundles: dict[str, race_outputs.Bundle] = {}
    failures: dict[str, str] = {}
    for name, (spec, frame, catch, candidates) in plan.items():
        fitted = map_bundle(frame, catch, spec, candidates, step_s)
        if isinstance(fitted, str):
            failures[name] = fitted
        else:
            bundles[name] = fitted
    return bundles, failures


def _bootstrap_job(job: BootstrapJob) -> dict[str, Any]:
    rng = np.random.default_rng([job.index, len(job.table)])
    games = sorted(job.table["game_id"].unique())
    chosen = [games[position] for position in rng.integers(0, len(games), len(games))]
    rows = _resampled(job.rows, chosen)
    table = _resampled(job.table, chosen)
    time_zero = _resampled(job.time_zero, chosen)
    bundles, failures = map_bundles(rows, table, time_zero, job.curves.thresholds, job.step_s)
    arrays = {key: values[0].astype(np.float32) for key, values in curve_arrays(bundles, job.curves)}
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    write_bytes_atomic(job.destination, buffer.getvalue())
    return _jsonable({"index": job.index, "games": [str(game) for game in chosen], "failures": failures, "file": str(job.destination)})


@dataclass(frozen=True)
class BiasJob:
    replicate: int
    structure: str | None
    roughness: float
    rows: pd.DataFrame
    table: pd.DataFrame
    pairs: pd.DataFrame
    truth: Truth
    thresholds: tuple[float, ...]
    step_s: float
    score_draws: int


@dataclass(frozen=True)
class BiasData:
    rows: pd.DataFrame
    table: pd.DataFrame
    realised_rate_change_variance: float | None


def bias_data(job: BiasJob) -> BiasData:
    rng = np.random.default_rng([job.replicate, len(job.rows)])
    simulated = simulate_outcomes(job.rows, job.table, job.truth, rng)
    if job.structure is None:
        return BiasData(simulated, job.table, None)
    data = race_bias.positions(job.pairs)
    index = STRUCTURES.index(job.structure)
    structure = STRUCTURES[index]
    noise = np.random.default_rng([job.replicate, index]).normal(size=(len(race_bias.AXES), data.n_series, data.length))
    process = race_bias.structure_process(structure, job.roughness, data, noise)
    perturbed = carry_forward(race_bias.perturbed_rows(job.rows, data, process, job.step_s))
    rows = carry_forward(
        simulated[["episode_id", "row", "cause"]].merge(perturbed.drop(columns="cause"), on=["episode_id", "row"], how="left")
    )
    return BiasData(rows, refresh_table(job.table, rows), race_bias.error_rate_change_variance(data, process, job.step_s))


def _bias_job(job: BiasJob) -> dict[str, Any]:
    prepared = bias_data(job)
    rows, table = prepared.rows, prepared.table
    result: dict[str, Any] = {
        "replicate": job.replicate,
        "structure": job.structure or "unperturbed",
        "counts": outcome_counts(rows),
        "realised_rate_change_variance": prepared.realised_rate_change_variance,
    }
    full = map_bundle(rows, table, MODEL_A, CAUSES, job.step_s)
    if isinstance(full, str):
        result["failure"] = full
        return _jsonable(result)
    columns = full.template.columns
    result["race_coefficients"] = {
        f"{cause}:{column}": float(full.params["coefficients"][0, k, columns.index(column)])
        for k, cause in enumerate(full.template.causes)
        for column in race_model.RACE_COLUMNS
    }
    scores = [
        map_fold_score(fold, spec, CAUSES, job.step_s, job.score_draws, job.replicate)
        for fold in split_folds(rows, table)
        for spec in (MODEL_A, MODEL_B)
    ]
    result["logo"] = {key: value for key, value in paired(scores, MODEL_A.name, MODEL_B.name).items() if key != "per_game"}
    first_events = {}
    for threshold in job.thresholds:
        open_rows, _ = first_event_rows(rows, threshold)
        opened = open_rows["episode_id"].nunique()
        recovered = int(open_rows["cause"].eq(RECOVERED).sum())
        entry: dict[str, Any] = {
            "open_catches": int(opened),
            "recovered": recovered,
            "recovered_share": recovered / opened if opened else float("nan"),
        }
        catch = table[table["episode_id"].isin(open_rows["episode_id"])].reset_index(drop=True)
        fitted = map_bundle(open_rows, catch, FIRST_TRANSITION, FIRST_EVENT_CAUSES, job.step_s)
        if isinstance(fitted, str):
            entry["failure"] = fitted
        else:
            horizon = fold_horizon(rows, CAUSES)
            grid = build_design(
                catch_grid(catch, horizon, job.step_s),
                catch,
                FIRST_TRANSITION,
                fitted.scaling,
                fitted.template.levels,
                fitted.template.causes,
                fitted.template.n_rows,
                job.step_s,
            )
            average = race_outputs.open_population_average(fitted, grid, len(catch), horizon)
            entry["recovered_cif_at_horizon"] = float(average[0, -1, 1 + fitted.template.causes.index(RECOVERED)])
        first_events[f"{threshold:g}"] = entry
    result["first_event"] = first_events
    return _jsonable(result)


def collect(pending: Pending) -> dict[tuple[Any, ...], dict[str, Any]]:
    return {label: json.loads(path.read_text()) for label, (_, _, path, _) in pending.items() if path.is_file()}


def first_event_counts(rows: pd.DataFrame, threshold: float) -> dict[str, int]:
    open_rows, contested = first_event_rows(rows, threshold)
    first = open_rows.groupby("episode_id").tail(1)["cause"]
    after = contested[contested["contested_from_catch"].eq(0.0)]
    return {
        "contested_at_first_keyframe": int(contested[contested["contested_from_catch"].eq(1.0)]["episode_id"].nunique()),
        "open_catches": int(open_rows["episode_id"].nunique()),
        "recovered_first": int(first.eq(RECOVERED).sum()),
        "decided_first": int(first.isin(CAUSES).sum()),
        "censored_first": int(first.eq(CENSORED).sum()),
        "decisions_after_recovery": int(after["cause"].isin(CAUSES).sum()),
        "drives_after_recovery": int(after["cause"].eq(DRIVE).sum()),
        "open_rows": len(open_rows),
        "contested_rows": len(contested),
    }


def time_zero_counts(table: pd.DataFrame) -> dict[str, int]:
    return {str(key): int(value) for key, value in table["cause"].value_counts().sort_index().items()}


def data_summary(data: RaceData, rows: pd.DataFrame, table: pd.DataFrame, thresholds: Sequence[float]) -> dict[str, Any]:
    last = rows.groupby("episode_id").tail(1)
    censored = last[last["cause"].eq(CENSORED)]
    time_zero, _ = data.frames(TIME_ZERO_DATA)
    commit_zero, _ = data.frames(TIME_ZERO_COMMIT_DATA)
    return {
        "games": len(data.games),
        "censored": int(len(censored)),
        "tracking_ended_censored": int(len(censored) - censored["dead_ball_censored"].sum()),
        "time_zero_catches": int(len(time_zero)),
        "time_zero": time_zero_counts(time_zero),
        "time_zero_commit": time_zero_counts(commit_zero),
        "first_events": {f"{threshold:g}": first_event_counts(rows, threshold) for threshold in thresholds},
        "catches": int(len(data.episodes)),
        "decided_before_catch": int(data.episodes["decided_before_catch"].sum()),
        "at_risk_catches": int(rows["episode_id"].nunique()),
        "person_periods": int(len(rows)),
        "terminal": {str(key): int(value) for key, value in last["cause"].value_counts().items()},
        "row0_events": {str(key): int(value) for key, value in rows[rows["row"].eq(0)]["cause"].value_counts().items()},
        "dead_ball_censored": int(last["dead_ball_censored"].sum()),
        "step_s": data.step_s,
        "horizon": fold_horizon(rows, CAUSES),
        "lag_keyframes": checked_lag(data.episodes, data.step_s),
        "rate_change_variance": rate_change_variance(rows),
        "shot_clock_missing_share": float(table["shot_clock_missing"].mean()),
        "missing_closing_speed_rows": int(rows["approach_speed"].isna().sum()),
        "zones": {str(key): int(value) for key, value in table["zone"].value_counts().items()},
    }


def nuts_comparisons(results: Mapping[tuple[Any, ...], Mapping[str, Any]], engine: str, lag: int) -> dict[str, Any]:
    lagged = lagged_a(lag).name
    entries = {
        "gate": comparison(results, engine, PRIMARY_DATA.name, MODEL_A.name, MODEL_B.name),
        "commit": comparison(results, engine, COMMIT_DATA.name, MODEL_A.name, MODEL_B.name),
        "lag": comparison(results, engine, PRIMARY_DATA.name, lagged, MODEL_B.name),
    }
    if engine == "nuts":
        entries.update(
            {
                "a_vs_b_rec": comparison(results, engine, PRIMARY_DATA.name, MODEL_A.name, MODEL_B_REC.name),
                "a_vs_b_star": comparison(results, engine, PRIMARY_DATA.name, MODEL_A.name, MODEL_B_STAR.name),
                "b_vs_null": comparison(results, engine, PRIMARY_DATA.name, MODEL_B.name, NULL_MODEL.name),
                "a_vs_null": comparison(results, engine, PRIMARY_DATA.name, MODEL_A.name, NULL_MODEL.name),
                "assigned": comparison(results, engine, ASSIGNED_DATA.name, MODEL_A.name, MODEL_B.name),
            }
        )
    return entries


def per_cause_decomposition(
    results: Mapping[tuple[Any, ...], Mapping[str, Any]], variant: str, model: str, reference: str
) -> dict[str, float]:
    totals: dict[str, float] = {}
    for label, item in results.items():
        if label[0] != "nuts" or label[1] != variant or label[3] == "full" or "secondary" not in item:
            continue
        sign = 1.0 if label[2] == model else -1.0 if label[2] == reference else 0.0
        for cause, value in item["secondary"]["row_lpd_by_outcome"].items():
            totals[cause] = totals.get(cause, 0.0) + sign * value
    return totals


def brier_totals(results: Mapping[tuple[Any, ...], Mapping[str, Any]], variant: str) -> dict[str, float]:
    totals: dict[str, float] = {}
    for label, item in results.items():
        if label[0] == "nuts" and label[1] == variant and label[3] != "full" and "secondary" in item:
            totals[label[2]] = totals.get(label[2], 0.0) + item["secondary"]["brier_sum"]
    return totals


def excluded_catch_difference(results: Mapping[tuple[Any, ...], Mapping[str, Any]], included: set[str]) -> dict[str, Any]:
    per_game: dict[str, float] = {}
    for label, item in results.items():
        if label[0] != "nuts" or label[1] != PRIMARY_DATA.name or label[3] == "full" or label[2] not in (MODEL_A.name, MODEL_B.name):
            continue
        sign = 1.0 if label[2] == MODEL_A.name else -1.0
        values = [value for episode, value in zip(item["episode_ids"], item["per_episode"], strict=True) if episode not in included]
        per_game[label[3]] = per_game.get(label[3], 0.0) + sign * float(np.sum(values))
    return {"difference": float(sum(per_game.values())), "per_game": per_game, "games": len(per_game)}


def summarise_curves(arrays: Iterator[tuple[str, np.ndarray]]) -> dict[str, dict[str, Any]]:
    return {key: race_outputs.summarise(values) for key, values in arrays}


def curve_bundles(key: str) -> tuple[str, ...]:
    kind = key.split("|")[0]
    if kind == "from_catch":
        return ("time_zero", "B")
    if kind == "first_event":
        threshold = key.split("|")[1]
        return ("time_zero", f"open_{threshold}", f"contested_{threshold}")
    return ("A",)


def bundle_sources(thresholds: Sequence[float]) -> dict[str, tuple[DataVariant, RaceSpec]]:
    names = {"time_zero": (TIME_ZERO_DATA, TIME_ZERO_MODEL), "B": (PRIMARY_DATA, MODEL_B), "A": (PRIMARY_DATA, MODEL_A)}
    for threshold in thresholds:
        names[f"open_{threshold:g}"] = (open_data(threshold), FIRST_TRANSITION)
        names[f"contested_{threshold:g}"] = (contested_data(threshold), SECOND_TRANSITION)
    return names


def v2_rows(nuts_curves: Mapping[str, Mapping[str, Sequence[float]]], map_curves: Mapping[str, Sequence[float]]) -> list[dict[str, Any]]:
    rows = []
    for key, point in map_curves.items():
        if key not in nuts_curves:
            continue
        value = np.asarray(point)
        inside = (value >= np.asarray(nuts_curves[key]["low"])) & (value <= np.asarray(nuts_curves[key]["high"]))
        rows.append({"key": key, "inside_share": float(inside.mean()), "all_inside": bool(inside.all())})
    return rows


def thinned_bundle(
    bundle: race_outputs.Bundle,
    results: Mapping[tuple[Any, ...], Mapping[str, Any]],
    key: tuple[DataVariant, RaceSpec],
    settings: SamplerSettings,
) -> race_outputs.Bundle:
    indices = _evenly(len(bundle.params["baseline"]), min(_thinned_count(results, key), settings.chains * settings.draws))
    return race_outputs.Bundle(subset_params(bundle.params, indices), bundle.scaling, bundle.template)


def outputs(
    run: Run, results: Mapping[tuple[Any, ...], Mapping[str, Any]], spec: CurveSpec, progress: Callable[[str], None]
) -> dict[str, Any]:
    names = bundle_sources(spec.thresholds)
    nuts_bundles = {}
    map_bundle_set = {}
    failed = []
    for name, (variant, model) in names.items():
        nuts_item = results.get(("nuts", variant.name, model.name, "full"))
        if nuts_item is not None:
            draws = run.draws_path(variant, model)
            if not draws.is_file():
                raise FileNotFoundError(f"the NUTS fit {variant.name} {model.name} is cached but its draws file {draws} is missing")
            nuts_bundles[name] = bundle_from_draws(draws, run.data.step_s)
            if not nuts_item["diagnostics"]["passed"]:
                failed.append(name)
        map_item = results.get(("map", variant.name, model.name, "full"))
        if map_item is not None and map_item.get("converged"):
            map_bundle_set[name] = bundle_from_map(map_item, run.data.step_s)
    progress(f"outputs: NUTS curves from {sorted(nuts_bundles)}, MAP points from {sorted(map_bundle_set)}")
    thinned = {
        name: thinned_bundle(bundle, results, names[name], run.config.settings)
        for name, bundle in nuts_bundles.items()
        if name.startswith(("open_", "contested_"))
    }
    checks = in_sample_first_event_checks(run, thinned, spec.thresholds, spec.horizon)
    nuts_curves = summarise_curves(curve_arrays(nuts_bundles, spec))
    map_curves = {key: values[0].tolist() for key, values in curve_arrays(map_bundle_set, spec)}
    v2 = v2_rows(nuts_curves, map_curves)
    destination = run.output("curves")
    write_text_atomic(destination, json.dumps(_jsonable({"spec": asdict(spec), "nuts": nuts_curves, "map": map_curves}), default=str))
    hazard_files = {}
    for name in ("A", "B"):
        if name in nuts_bundles:
            variant, model = names[name]
            stored = read_draws(run.draws_path(variant, model))
            rows, table = run.data.frames(variant)
            design = build_design(
                rows, table, model, stored.scaling, stored.levels, stored.causes, stored.fit.shape.n_rows, run.data.step_s
            )
            target = run.path("full_hazards", [name], "npz")
            if not target.is_file():
                write_hazards(target, subset_params(nuts_params(stored.fit), thinned_indices(stored.fit, run.config.settings)), design)
            hazard_files[name] = run.relative(target)
    from_failed = sorted(key for key in nuts_curves if set(curve_bundles(key)) & set(failed))
    return {
        "curves_file": run.relative(destination),
        "keys": sorted(nuts_curves),
        "failed_fits": sorted(failed),
        "curves_from_failed_fits": from_failed,
        "population_median": {key: nuts_curves[key] for key in nuts_curves if "population|q0.5" in key},
        "map_population_median": {key: map_curves[key] for key in map_curves if "population|q0.5" in key},
        "in_sample_aalen_johansen": checks,
        "v2": {
            "checks": len(v2),
            "all_inside": bool(v2) and all(row["all_inside"] for row in v2),
            "passed": bool(v2) and all(row["all_inside"] for row in v2),
            "rows": v2,
        },
        "hazard_files": hazard_files,
        "held_out_hazard_files": held_out_hazard_files(run, results),
        "spec": {
            "horizon": spec.horizon,
            "contexts": [asdict(context) for context in spec.contexts],
            "surface": spec.surface,
            "thresholds": list(spec.thresholds),
        },
    }


def held_out_hazard_files(run: Run, results: Mapping[tuple[Any, ...], Mapping[str, Any]]) -> dict[str, str]:
    files = {}
    for label, item in results.items():
        if "hazards_file" not in item:
            continue
        path = run.path("hazards", [*label[1:], "nuts"], "npz")
        if not path.is_file():
            raise FileNotFoundError(f"the held-out fit {' '.join(map(str, label))} is cached but its hazard file {path} is missing")
        files[" ".join(map(str, label[1:]))] = run.relative(path)
    return files


def _evenly(total: int, count: int) -> np.ndarray:
    if count <= 0 or count >= total:
        return np.arange(total)
    return np.unique(np.linspace(0, total - 1, count).round().astype(int))


def _thinned_count(results: Mapping[tuple[Any, ...], Mapping[str, Any]], key: tuple[DataVariant, RaceSpec]) -> int:
    value = float(results[("nuts", key[0].name, key[1].name, "full")]["diagnostics"]["min_ess_bulk"])
    return max(1, int(np.floor(value))) if np.isfinite(value) else 0


def written_before(results: Mapping[tuple[Any, ...], Mapping[str, Any]], frozen_at: float | None) -> list[str]:
    if frozen_at is None:
        return []
    return sorted(
        " ".join(map(str, label)) for label, item in results.items() if not float(item.get("written_at_unix_s", float("-inf"))) >= frozen_at
    )


def bootstrap_stage(
    run: Run, spec: CurveSpec, progress: Callable[[str], None], execute: bool, frozen_at: float | None = None
) -> dict[str, Any]:
    rows, table = run.data.frames(PRIMARY_DATA)
    time_zero, _ = run.data.frames(TIME_ZERO_DATA)
    curves_key = _digest(asdict(spec))
    pending: Pending = {}
    destinations = {}
    for index in range(run.config.bootstrap_resamples):
        destination = run.path("bootstrap_curves", [index, curves_key], "npz")
        destinations[("bootstrap", index)] = destination
        job = BootstrapJob(index, rows, table, time_zero, spec, run.data.step_s, destination)
        pending[("bootstrap", index)] = (_bootstrap_job, (job,), run.path("bootstrap", [index, curves_key]), "map")
    if execute:
        progress("stage bootstrap: per-game pairs-cluster bootstrap on the MAP engine")
        results = run_tasks(pending, run.config, progress)
    else:
        results = collect(pending)
    if not results:
        return {"resamples": 0}
    stacked: dict[str, list[np.ndarray]] = {}
    failures = 0
    for label, item in results.items():
        failures += bool(item["failures"])
        path = destinations[label]
        if not path.is_file():
            raise FileNotFoundError(f"bootstrap resample {label[1]} is cached but its curves file {path} is missing")
        with np.load(path) as stored:
            for key in stored.files:
                stacked.setdefault(key, []).append(stored[key])
    intervals = {}
    for key, values in stacked.items():
        low, high = np.quantile(np.stack(values), [race_outputs.INTERVAL[0], race_outputs.INTERVAL[2]], axis=0)
        intervals[key] = {"low": low.tolist(), "high": high.tolist(), "resamples": len(values)}
    destination = run.output("bootstrap")
    write_text_atomic(destination, json.dumps(_jsonable(intervals)))
    return {
        "resamples": len(results),
        "requested": run.config.bootstrap_resamples,
        "preregistered": run.config.bootstrap_resamples == BOOTSTRAP_RESAMPLES,
        "resamples_with_a_failed_fit": failures,
        "resamples_by_curve": {key: len(values) for key, values in stacked.items()},
        "intervals_file": run.relative(destination),
        "population_median": {key: value for key, value in intervals.items() if "population|q0.5" in key},
        "written_before_freeze": written_before(results, frozen_at),
    }


def bias_calibration(rows: pd.DataFrame, pairs: pd.DataFrame, step_s: float) -> dict[str, Any]:
    data = race_bias.positions(pairs)
    target = rate_change_variance(rows)
    roughness = {structure: race_bias.calibrate(structure, data, target, step_s) for structure in STRUCTURES}
    return {
        "target": target,
        "roughness_ft2": roughness,
        "calibrated": {structure: bool(np.isfinite(value)) for structure, value in roughness.items()},
        "implied_scales": {
            structure: race_bias.implied_scales(structure, value, data, step_s)
            for structure, value in roughness.items()
            if structure != "offset" and np.isfinite(value)
        },
    }


def bias_failed(item: Mapping[str, Any]) -> bool:
    first_events = item.get("first_event", {}).values()
    return "failure" in item or not item.get("logo", {}).get("converged", False) or any("failure" in entry for entry in first_events)


def bias_stage(run: Run, progress: Callable[[str], None], execute: bool, frozen_at: float | None = None) -> dict[str, Any]:
    rows, table = run.data.frames(PRIMARY_DATA)
    scales_path = run.path("bias_scales", "calibration")
    if not execute and not scales_path.is_file():
        return {"replicates": 0}
    pairs = position_rows(run.data.panel, rows)
    if scales_path.is_file():
        scales = json.loads(scales_path.read_text())
    else:
        scales = _jsonable(bias_calibration(rows, pairs, run.data.step_s))
        write_text_atomic(scales_path, json.dumps(scales))
        progress(f"bias calibration: {scales}")
    structures = tuple(structure for structure in STRUCTURES if scales["calibrated"][structure])
    truth_a = truth(run, MODEL_A, progress)
    pending: Pending = {}
    thresholds = list(run.config.thresholds)
    for replicate in range(run.config.bias_replicates):
        for structure in (None, *structures):
            roughness = float(scales["roughness_ft2"][structure]) if structure is not None else float("nan")
            job = BiasJob(
                replicate, structure, roughness, rows, table, pairs, truth_a, run.config.thresholds, run.data.step_s, run.config.score_draws
            )
            pending[("bias", replicate, structure or "unperturbed")] = (
                _bias_job,
                (job,),
                run.path("bias", [replicate, structure or "unperturbed", thresholds]),
                "map",
            )
    if execute:
        progress("stage bias: forward-simulation measurement-error bias analysis on the MAP engine")
        results = run_tasks(pending, run.config, progress)
    else:
        results = collect(pending)
    if not results:
        return {"replicates": 0, "scales": scales}
    by_structure: dict[str, dict[int, Mapping[str, Any]]] = {}
    for (_, replicate, structure), item in results.items():
        by_structure.setdefault(structure, {})[replicate] = item
    base = by_structure.get("unperturbed", {})
    quantities = sorted({key for item in base.values() for key in item.get("race_coefficients", {})})
    shifts: dict[str, dict[str, Any]] = {}
    realised: dict[str, dict[str, float]] = {}
    for structure in structures:
        items = by_structure.get(structure, {})
        values = np.array([float(item["realised_rate_change_variance"]) for item in items.values()])
        realised[structure] = {
            "replicates": int(len(values)),
            "mean": float(values.mean()) if len(values) else float("nan"),
            "sd": float(values.std(ddof=1)) if len(values) > 1 else float("nan"),
        }
        common = sorted(set(items) & set(base))
        entry: dict[str, Any] = {}
        for quantity in quantities:
            entry[quantity] = race_bias.shift_summary(
                np.array([base[r].get("race_coefficients", {}).get(quantity, np.nan) for r in common]),
                np.array([items[r].get("race_coefficients", {}).get(quantity, np.nan) for r in common]),
            )
        entry["logo_difference"] = race_bias.shift_summary(
            np.array([base[r].get("logo", {}).get("difference", np.nan) for r in common]),
            np.array([items[r].get("logo", {}).get("difference", np.nan) for r in common]),
        )
        for threshold in run.config.thresholds:
            for name in ("recovered_share", "recovered_cif_at_horizon"):
                entry[f"{name}@{threshold:g}"] = race_bias.shift_summary(
                    np.array([base[r].get("first_event", {}).get(f"{threshold:g}", {}).get(name, np.nan) for r in common]),
                    np.array([items[r].get("first_event", {}).get(f"{threshold:g}", {}).get(name, np.nan) for r in common]),
                )
        shifts[structure] = entry
    flagged = {}
    for quantity in (*quantities, "logo_difference"):
        found = race_bias.structure_disagreement(
            {structure: shifts[structure][quantity] for structure in structures if quantity in shifts[structure]}
        )
        if found:
            flagged[quantity] = found
    return {
        "replicates": run.config.bias_replicates,
        "preregistered": run.config.bias_replicates == BIAS_REPLICATES,
        "scales": scales,
        "structures": list(structures),
        "not_calibrated": [structure for structure in STRUCTURES if structure not in structures],
        "realised_rate_change_variance": realised,
        "completed": {structure: len(items) for structure, items in by_structure.items()},
        "failed": {structure: sum(bias_failed(item) for item in items.values()) for structure, items in by_structure.items()},
        "shifts": shifts,
        "structures_disagree": flagged,
        "written_before_freeze": written_before(results, frozen_at),
    }


def map_validation(agreement: Mapping[str, Any]) -> dict[str, Any]:
    checks = {
        "V1": bool(agreement.get("v1", {}).get(PRIMARY_DATA.name, {}).get("passed")),
        "V2": bool(agreement.get("v2", {}).get("passed")),
        "V3": bool(agreement.get("v3", {}).get("passed")),
    }
    failed = [name for name, passed in checks.items() if not passed]
    return {"validated": not failed, "failed": failed}


def real_map_laml(results: Mapping[tuple[Any, ...], Mapping[str, Any]]) -> dict[str, Any]:
    entries = [item for label, item in results.items() if label[0] == "map"]
    return {"tolerance": LAML_TOLERANCE, "fits": len(entries), "decrease_beyond_tolerance": laml_beyond_tolerance(entries)}


def clamped_summary(results: Mapping[tuple[Any, ...], Mapping[str, Any]]) -> dict[str, int]:
    return {
        " ".join(map(str, label)): int(item["clamped_rows"])
        for label, item in sorted(results.items(), key=lambda entry: str(entry[0]))
        if item.get("clamped_rows")
    }


def race(cache_dir: Path, data: RaceData, config: RaceConfig, progress: Callable[[str], None]) -> dict[str, Any]:
    started = time.perf_counter()
    run = Run(cache_dir, data, config)
    for directory in (cache_dir / "race", cache_dir / "race" / "tasks", cache_dir / "race" / "draws"):
        remove_stale_parts(directory)
    rows, table = data.frames(PRIMARY_DATA)
    progress(f"data: catches={rows['episode_id'].nunique()} rows={len(rows)} step_s={data.step_s}")
    lag = checked_lag(data.episodes, data.step_s)
    later = set(config.stages) - {"simulations"}
    if "simulations" in config.stages:
        simulations = simulation_stage(run, progress)
    elif simulations_path(run).is_file():
        simulations = json.loads(simulations_path(run).read_text())
    elif later:
        raise RuntimeError("the pre-registered simulations must be run (and frozen) before any real-data stage")
    else:
        simulations = {}
    frozen_at = simulations.get("frozen_at_unix_s")
    builders: dict[str, Callable[[], Pending]] = {
        "gate": lambda: gate_pending(run),
        "label": lambda: label_pending(run, lag),
        "first_event": lambda: first_event_pending(run),
        "sensitivity": lambda: sensitivity_pending(run),
    }
    results: dict[tuple[Any, ...], dict[str, Any]] = {}
    for stage, builder in builders.items():
        pending = builder()
        if stage in config.stages:
            progress(f"stage {stage}")
            results.update(run_tasks(pending, config, progress))
        else:
            results.update(collect(pending))
    spec = curve_spec(rows, table, config.thresholds)
    summary: dict[str, Any] = {
        "version": RACE_VERSION,
        "code": run.code,
        "closing_code": closing_code_digest(),
        "source_files": [path.name for path in source_files()],
        "config": asdict(config),
        "data": data_summary(data, rows, table, config.thresholds),
        "simulations": simulations,
        "agreement": {"map_engine": {"validated": False, "failed": ["not evaluated"]}},
    }
    if results:
        nuts = nuts_comparisons(results, "nuts", lag)
        mapped = nuts_comparisons(results, "map", lag)
        gate_converged = gate_fits_converged(results, len(data.games))
        v4 = bool(simulations.get("v4", {}).get("passed", False))
        outcome = gate_outcome(gate_converged, simulations.get("null", {"calibrated": False}), v4, nuts["gate"])
        label_fits = fits_converged(results, COMMIT_DATA.name, (MODEL_A.name, MODEL_B.name)) and fits_converged(
            results, PRIMARY_DATA.name, (lagged_a(lag).name,)
        )
        v3_difference = abs(nuts["gate"].get("difference", np.nan) - mapped["gate"].get("difference", np.nan))
        map_outcome = "pass" if mapped["gate"].get("passed") else "fail"
        before_freeze = written_before(results, frozen_at)
        summary["gate"] = {
            "outcome": outcome,
            "preregistered": {
                "simulation_counts": bool(simulations.get("preregistered_counts")),
                "real_data_tasks_written_before_the_simulations_were_frozen": before_freeze,
                "holds": bool(simulations.get("preregistered_counts")) and not before_freeze,
            },
            "nuts_fits_converged": gate_converged,
            "gate_fits": 2 * (len(data.games) + 1),
            "nuts": nuts,
            "map": mapped,
            "label": race_label(
                outcome, v4, simulations.get("anticipation", {"label_excluded": True}), nuts["commit"], nuts["lag"], label_fits
            ),
            "label_fits_converged": label_fits,
            "power_at_reference": simulations.get("power", {}),
            "per_cause_decomposition": per_cause_decomposition(results, PRIMARY_DATA.name, MODEL_A.name, MODEL_B.name),
            "brier_sums": brier_totals(results, PRIMARY_DATA.name),
            "catch_level_se": catch_level_se(results),
            "relative_improvement_over_null": relative_improvements(results, PRIMARY_DATA.name, (MODEL_A.name, MODEL_B.name)),
            "metrics_from_failed_fits": failed_nuts_fits(results, PRIMARY_DATA.name, (MODEL_A.name, MODEL_B.name, NULL_MODEL.name)),
        }
        summary["gate"]["statements"] = comparator_statements(outcome, nuts)
        assigned_rows, _ = data.frames(ASSIGNED_DATA)
        summary["gate"]["assigned_excluded_catches"] = excluded_catch_difference(results, set(assigned_rows["episode_id"].astype(str)))
        summary["agreement"] = {
            "v1": {variant: agreement_v1(results, variant, (MODEL_A.name, MODEL_B.name)) for variant in (PRIMARY_DATA.name,)},
            "v3": {
                "nuts_difference": nuts["gate"].get("difference"),
                "map_difference": mapped["gate"].get("difference"),
                "absolute_difference": v3_difference,
                "passed": bool(
                    v3_difference < race_simulation.SMALL_ELPD_DIFFERENCE
                    and (not gate_converged or map_outcome == ("pass" if nuts["gate"].get("passed") else "fail"))
                ),
            },
            "v4": simulations.get("v4"),
        }
        summary["fits"] = {" ".join(map(str, label[1:])): _fit_entry(item) for label, item in results.items() if label[3] == "full"}
        summary["first_event_logo"] = first_event_logo(results, config.thresholds)
        summary["protocol"] = protocol_table(results)
        summary["clamped_held_out_rows"] = clamped_summary(results)
        summary["map_laml"] = real_map_laml(results)
        summary["outputs"] = outputs(run, results, spec, progress)
        summary["agreement"]["v2"] = summary["outputs"]["v2"]
        summary["agreement"]["map_engine"] = map_validation(summary["agreement"])
    summary["bootstrap"] = bootstrap_stage(run, spec, progress, "bootstrap" in config.stages, frozen_at)
    summary["bias"] = bias_stage(run, progress, "bias" in config.stages, frozen_at)
    summary["runtime_s"] = time.perf_counter() - started
    destination = run.output("race_summary")
    summary["summary_file"] = run.relative(destination)
    result = _jsonable(summary)
    write_text_atomic(destination, json.dumps(result, indent=1, default=str))
    return result


def catch_level_se(results: Mapping[tuple[Any, ...], Mapping[str, Any]]) -> dict[str, float]:
    per_catch: dict[str, dict[str, float]] = {}
    for label, item in results.items():
        if label[0] == "nuts" and label[1] == PRIMARY_DATA.name and label[3] != "full" and label[2] in (MODEL_A.name, MODEL_B.name):
            for episode, value in zip(item["episode_ids"], item["per_episode"], strict=True):
                per_catch.setdefault(episode, {})[label[2]] = value
    differences = np.array([entry[MODEL_A.name] - entry[MODEL_B.name] for entry in per_catch.values() if len(entry) == 2])
    if len(differences) < 2:
        return {"catches": int(len(differences)), "se": float("nan")}
    return {
        "catches": int(len(differences)),
        "difference": float(differences.sum()),
        "se": float(np.sqrt(len(differences) * differences.var(ddof=1))),
    }


def comparator_statements(outcome: str, nuts: Mapping[str, Mapping[str, Any]]) -> list[str]:
    statements = []
    receiver = nuts["a_vs_b_rec"]
    if receiver.get("converged") and receiver.get("difference", np.inf) <= 0:
        statements.append("B_rec scores at least as well as A: the receiver's own kinematics predict as well as the race covariates")
    average = nuts["a_vs_b_star"]
    if outcome == "pass" and average.get("converged") and not average.get("passed"):
        statements.append("A beats B but not B*: the gain is the average closing over time, not the observed race")
    return statements


def bundle_grid(
    bundle: race_outputs.Bundle,
    spec: RaceSpec,
    catch: pd.DataFrame,
    horizon: int,
    step_s: float,
    extra: Mapping[str, pd.Series] | None = None,
) -> RaceDesign:
    return build_design(
        catch_grid(catch, horizon, step_s, extra),
        catch,
        spec,
        bundle.scaling,
        bundle.template.levels,
        bundle.template.causes,
        bundle.template.n_rows,
        step_s,
    )


def illness_death_check(
    open_model: race_outputs.Bundle,
    contested_model: race_outputs.Bundle,
    rows: pd.DataFrame,
    table: pd.DataFrame,
    threshold: float,
    horizon: int,
    step_s: float,
) -> dict[str, Any]:
    catch = table.sort_values("episode_id", key=lambda values: values.astype(str)).reset_index(drop=True)
    contested_from_catch = catch["first_gap"].le(threshold).astype(float)
    open_grid = bundle_grid(open_model, FIRST_TRANSITION, catch, horizon, step_s)
    contested_grid = bundle_grid(contested_model, SECOND_TRANSITION, catch, horizon, step_s, {"contested_from_catch": contested_from_catch})
    start_open = 1.0 - contested_from_catch.to_numpy()
    model = race_outputs.illness_death_population_average(open_model, contested_model, open_grid, contested_grid, start_open, horizon)
    open_rows, contested = first_event_rows(rows[rows["episode_id"].isin(catch["episode_id"])], threshold)
    states = race_outputs.aalen_johansen(open_rows, contested, CAUSES, horizon + 1, float(start_open.mean()))
    empirical = race_outputs.stacked_states(states)[0]
    return race_outputs.labelled_agreement(model, empirical, race_outputs.first_event_labels(CAUSES))


def in_sample_first_event_checks(
    run: Run, bundles: Mapping[str, race_outputs.Bundle], thresholds: Sequence[float], horizon: int
) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    primary_rows, primary_table = run.data.frames(PRIMARY_DATA)
    for threshold in thresholds:
        name = f"open_{threshold:g}"
        if name not in bundles:
            continue
        rows, table = run.data.frames(open_data(threshold))
        bundle = bundles[name]
        entry: dict[str, Any] = {}
        groups = [("pooled", table)] + [(str(game), table[table["game_id"].eq(game)]) for game in sorted(table["game_id"].unique())]
        for label, catch in groups:
            catch = catch.reset_index(drop=True)
            grid = bundle_grid(bundle, FIRST_TRANSITION, catch, horizon, run.data.step_s)
            model = race_outputs.open_population_average(bundle, grid, len(catch), horizon)
            empirical = race_outputs.empirical_open_curves(
                rows[rows["episode_id"].isin(catch["episode_id"])], bundle.template.causes, horizon
            )
            entry[label] = race_outputs.agreement(model, empirical)
        contested_name = f"contested_{threshold:g}"
        illness = {}
        if contested_name in bundles:
            groups = [("pooled", primary_table)] + [
                (str(game), primary_table[primary_table["game_id"].eq(game)]) for game in sorted(primary_table["game_id"].unique())
            ]
            for label, catch in groups:
                illness[label] = illness_death_check(
                    bundle, bundles[contested_name], primary_rows, catch, threshold, horizon, run.data.step_s
                )
        checks[f"{threshold:g}"] = {"open": entry, "illness_death": illness}
    return checks


def relative_improvements(results: Mapping[tuple[Any, ...], Mapping[str, Any]], variant: str, models: Sequence[str]) -> dict[str, float]:
    totals: dict[str, float] = {}
    for label, item in results.items():
        if label[0] == "nuts" and label[1] == variant and label[3] != "full" and "elpd" in item:
            totals[label[2]] = totals.get(label[2], 0.0) + item["elpd"]
    null = totals.get(NULL_MODEL.name)
    if not null:
        return {}
    return {model: (totals[model] - null) / abs(null) for model in models if model in totals}


def first_event_logo(results: Mapping[tuple[Any, ...], Mapping[str, Any]], thresholds: Sequence[float]) -> dict[str, Any]:
    entries = {}
    for threshold in thresholds:
        variant = open_data(threshold).name
        entry = comparison(results, "nuts", variant, FIRST_TRANSITION.name, NULL_MODEL.name)
        null_total = sum(
            item.get("elpd", 0.0)
            for label, item in results.items()
            if label[:3] == ("nuts", variant, NULL_MODEL.name) and label[3] != "full"
        )
        checks = [
            item["open_check"]
            for label, item in results.items()
            if label[:3] == ("nuts", variant, FIRST_TRANSITION.name) and "open_check" in item
        ]
        entries[f"{threshold:g}"] = {
            "comparison": entry,
            "relative_improvement": float(entry.get("difference", np.nan) / abs(null_total)) if null_total else float("nan"),
            "held_out_aalen_johansen": checks,
        }
    return entries


def _fit_entry(item: Mapping[str, Any]) -> dict[str, Any]:
    keys = ("kind", "variant", "model", "causes", "columns", "events", "catches", "person_periods", "converged", "failure", "draws_file")
    entry = {key: item[key] for key in keys if key in item}
    if "diagnostics" in item:
        entry["diagnostics"] = {key: value for key, value in item["diagnostics"].items() if key != "history"}
        entry["checks"] = len(item["diagnostics"]["history"])
    for key in ("coefficients", "sds", "walk_sd", "prior_sensitivity"):
        if key in item:
            entry[key] = item[key]
    return entry
