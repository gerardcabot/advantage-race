from __future__ import annotations

import ast
import hashlib
import json
import multiprocessing
import os
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp

from advantage_race import value_continuation, value_drive, value_frozen, value_mapping, value_pass, value_shots, value_simulation
from advantage_race.closing_model import COVERAGE, SamplerSettings
from advantage_race.closing_report import _digest, _initialise_worker
from advantage_race.closing_report import code_digest as closing_code_digest
from advantage_race.io_utils import remove_stale_parts, write_text_atomic
from advantage_race.race_report import MAP_THREADS, TaskFailure, limited_threads
from advantage_race.race_report import code_digest as race_code_digest
from advantage_race.race_simulation import SMALL_ELPD_DIFFERENCE, calibration_threshold, gate_rule
from advantage_race.value_continuation import DELIVERED_HORIZON, HORIZONS, Rho
from advantage_race.value_data import (
    DRIVE,
    SCORING_DEFINITIONS,
    CellTable,
    ValueData,
    catch_and_shoot_cells,
    cell_counts,
    drive_totals,
    label_cells,
    release_positions,
)
from advantage_race.value_label import (
    BLOCK_IMPUTATIONS,
    EVIDENCE,
    HEADLINE,
    OPPOSITE_SIGN_NOTE,
    agreement,
    block_sensitivity,
    bootstrap_contrast,
    classify,
    conditional_ml,
    conditional_tables,
    contested_rates,
    contrast_folds,
    contrast_points,
    draws_fold_difference,
    excludes_zero,
    fit_between_within,
    fit_contrast_nuts,
    fit_random_intercept,
    fit_varying_contrast,
    fold_gate,
    gate_from_differences,
    headline,
    interval_calibration_threshold,
    mantel_haenszel,
    percentile_interval,
    player_effects,
    player_weighted_points,
    plug_in_fold_difference,
    pooled_contested_rate,
    quadrature_fold_difference,
    quadrature_posterior,
    raw_pooled_difference,
    sentence,
    uncontested_rate,
    with_attempts,
)
from advantage_race.value_mapping import GAP_ONLY, LABEL_SUFFICIENT, SCENARIOS, GapMapping
from advantage_race.value_numeric import expit, logit
from advantage_race.value_nuts import LOWER, UPPER, diagnostics_summary, interval
from advantage_race.value_simulation import CORRELATION_GRID, HALF, SIMULATION_SHOOTER_SD, ContrastTruth

VALUE_VERSION = 1
STAGES = ("truths", "simulations", "label", "frozen", "tracking", "drive", "pass", "bias")
REAL_STAGES = tuple(stage for stage in STAGES if stage not in ("truths", "simulations"))
SIMULATION_SEEDS = 100
NUTS_SEEDS = 3
BOOTSTRAP_RESAMPLES = 999
BIAS_REPLICATES = 100
COVERAGE_RESAMPLES = 199
NUTS_WORKERS = 2
NUTS_TASKS_PER_WORKER = 1
TASKS_PER_WORKER = {"nuts": NUTS_TASKS_PER_WORKER, "map": None}
WORKER_HASH_SEED = "0"
STREAMS = ("players", "games", "blocks", "pairing", "map_refit", "bias", "simulations")
RELEASE = "release"
GATHER = "gather"
MOMENTS = (RELEASE, GATHER)
GAP_COLUMNS = {RELEASE: "gap", GATHER: "gather_gap"}
DETECTED = "detected by the tracking-only rule"
NOT_DETECTED = "not detected by the tracking-only rule"
INCONCLUSIVE_CONVERGENCE = "inconclusive (convergence)"
INCONCLUSIVE_CALIBRATION = "inconclusive (rule not calibrated)"
RULE_NAME = "tracking-only detection"
FOLD_MODELS = (("V1", "all"), ("B0", "all"), ("V1c", "all"), ("V1n", "all"), ("B0n", "all"), ("V1L", "all"), ("F1", "all"), ("F0", "all"))
GATHER_MODELS = (("V1g", GATHER), ("B0g", GATHER))
SENSITIVITY_FITS = (
    ("S1_spline", "all"),
    ("S2_linear_feet", "all"),
    ("S4_no_aggregates", "all"),
    ("S5_no_shooter", "all"),
    ("S6_one_shooter_effect", "all"),
    ("S7_shot_clock", "all"),
    ("S8_closing_speed", "all"),
    ("S9_provider_distance", "all"),
    ("V1", "S10_no_heaves"),
    ("V1", "S10_no_blocked"),
    ("V1", "S10_no_tips_lobs"),
    ("V1", "S11_jump_shots"),
    ("V1", "S12_episode_decisions"),
    ("V1", "S13_box_score"),
    ("V1", "S16_detected"),
)
TRACKING_SCENARIOS = (
    ("aggregate_gap_shift", 0.0),
    ("skill_gap_correlation", -0.5),
    ("skill_gap_correlation", 0.5),
    ("location_mix_shift", 0.0),
)
SIZES = {"null": 0.0, "half": HALF, "reference": 1.0}
DRIVE_AND_PASS_STREAMS = 5 + len(value_pass.NULL_UNITS) * len(HORIZONS)
PASS_NULL_GROUPS = {value_pass.NULL_BY_POSSESSION: "pass", value_pass.NULL_BY_EPISODE: "pass_iid"}
PASS_NULL_SECTIONS = {"pass": "pass", "pass_iid": "pass_episode_iid"}
NBA_REFERENCE = 'Franks et al.: "around 5 or 6 feet depending on the region"'
BENCHMARK_LABEL = "selected on outcome: direct picks only, the rows are selected on what followed the pick"
POPULATION_LABEL = "ACB 2025-26 threes outside the ten games, box-score attempts"
SYNTHETIC_POPULATION_LABEL = "generated players of a synthetic data set (no real data)"
ASSUMPTIONS_LABEL = (
    "the season cells are built from the event table's contested flag (documented, not verified)",
    "the within-label gap distribution and the label model of the ten games hold for the season",
    "the label is assigned by the same rule all season",
    "the continuation constants of the ten games' episode threes hold for the season's threes",
)
BIAS_APPLICATIONS = (f"mapping_{RELEASE}", "V1", f"mapping_{GATHER}", "M2", *(f"PV2_{horizon}" for horizon in HORIZONS))
PASS_RECEIVER_COVARIATES = ("log1p_next_gap", "log_next_hoop_distance")
V1_ADJUSTMENT_COVARIATES = ("dribbled", "log_hoop")
V1_ADJUSTMENT_LABEL = (
    "the contrast minus V1's fitted dribble and hoop-distance coefficients (posterior means) times the ten-game differences "
    "of those covariates between uncontested and contested box-score threes; point value only"
)
COMPANION_FOLDS_LABEL = "fitted on the ten player folds as the compute table lists; the design defines no rule or score on these fits"
COVERAGE_LABEL = "share of simulated seeds whose bootstrap interval of the maximiser contains the true plateau gap"
COVERAGE_NOT_MEASURED = "not measured: G*_ACB does not exist"
VALUE_SLOPE_LABEL = (
    "mean over the model's own shots of the derivative of V_FG in the gap at each shot's covariates, average shooter, by point value; "
    "points per foot; predictive, not causal"
)
M2_BIAS_NOT_APPLIED = "not applied: G*_ACB does not exist"
M2_BIAS_NOT_AVAILABLE = "not applied: the frozen estimator was not run"
MAPPING_CURVES_NOT_COMPUTED = "not computed: the label stage was not run"
BIAS_KEYFRAMES = {
    "V1": "release keyframe",
    "M2": "release keyframe",
    f"mapping_{RELEASE}": "release keyframe",
    f"mapping_{GATHER}": "gather keyframe (positions of the six players at the gather frame taken as truth)",
    "PV2": "catch keyframe of the next catch episode (receiver and defenders; both receiver covariates recomputed from one error draw)",
}
Task = tuple[Callable[..., dict[str, Any]], tuple[Any, ...], Path, str]
Pending = dict[tuple[Any, ...], Task]
Results = dict[tuple[Any, ...], dict[str, Any]]
Progress = Callable[[str], None]


@dataclass(frozen=True)
class ValueConfig:
    settings: SamplerSettings
    workers: int
    map_workers: int
    stages: tuple[str, ...] = STAGES
    simulation_seeds: int = SIMULATION_SEEDS
    nuts_seeds: int = NUTS_SEEDS
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES
    bias_replicates: int = BIAS_REPLICATES
    block_imputations: int = BLOCK_IMPUTATIONS
    map_refit_resamples: int = value_drive.MAP_REFIT_RESAMPLES
    coverage_resamples: int = COVERAGE_RESAMPLES
    preregistered_settings: bool = False

    @property
    def preregistered_counts(self) -> bool:
        return (
            self.simulation_seeds == SIMULATION_SEEDS
            and self.nuts_seeds == NUTS_SEEDS
            and self.bootstrap_resamples == BOOTSTRAP_RESAMPLES
            and self.bias_replicates == BIAS_REPLICATES
            and self.block_imputations == BLOCK_IMPUTATIONS
            and self.map_refit_resamples == value_drive.MAP_REFIT_RESAMPLES
            and self.coverage_resamples == COVERAGE_RESAMPLES
        )

    def counts(self) -> dict[str, int]:
        return {name: value for name, value in asdict(self).items() if type(value) is int and name not in ("workers", "map_workers")}


def preregistration(counts: bool, simulation_counts: bool, settings: bool, before: bool) -> dict[str, Any]:
    return {
        "counts": counts and simulation_counts,
        "settings": settings,
        "real_data_tasks_written_before_the_simulations_were_frozen": before,
        "holds": counts and simulation_counts and settings and not before,
    }


def season_digest(season: Mapping[str, pd.DataFrame]) -> str:
    digest = hashlib.sha256()
    for name in sorted(season):
        frame = season[name]
        digest.update(json.dumps([name, [str(column) for column in frame.columns]]).encode())
        digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return digest.hexdigest()


PACKAGE = Path(__file__).parent
DIGEST_ROOTS = ("value_outputs",)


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
    pending = [Path(__file__).stem, *DIGEST_ROOTS]
    while pending:
        name = pending.pop()
        if name in found:
            continue
        found.add(name)
        pending.extend(imported_modules(PACKAGE / f"{name}.py") - found)
    return tuple(PACKAGE / f"{name}.py" for name in sorted(found))


def code_digest() -> str:
    return hashlib.sha256(b"".join(path.read_bytes() for path in source_files())).hexdigest()[:16]


def jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, pd.DataFrame):
        return jsonable(value.to_dict("list"))
    if isinstance(value, pd.Series):
        return jsonable(value.to_dict())
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, list | tuple | set | frozenset):
        return [jsonable(item) for item in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating | float):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "__dataclass_fields__"):
        return jsonable(asdict(value))
    return value


@dataclass(frozen=True)
class Streams:
    players: np.random.SeedSequence
    games: np.random.SeedSequence
    blocks: np.random.SeedSequence
    pairing: np.random.SeedSequence
    map_refit: np.random.SeedSequence
    bias: np.random.SeedSequence
    simulations: np.random.SeedSequence


def children(sequence: np.random.SeedSequence, count: int) -> list[np.random.SeedSequence]:
    return [np.random.SeedSequence(sequence.entropy, spawn_key=(*sequence.spawn_key, index)) for index in range(count)]


def streams(seed: int) -> Streams:
    return Streams(*children(np.random.SeedSequence(seed), len(STREAMS)))


def simulation_streams(chosen: Streams, count: int) -> list[np.random.SeedSequence]:
    return children(chosen.simulations, count)


def simulation_seeds(chosen: Streams, count: int) -> list[int]:
    return [int(child.generate_state(1)[0]) for child in simulation_streams(chosen, count)]


@dataclass(frozen=True)
class Resamples:
    players: np.ndarray
    player_index: np.ndarray
    games: np.ndarray
    game_index: np.ndarray

    @property
    def player_ids(self) -> list[np.ndarray]:
        return [self.players[chosen] for chosen in self.player_index]

    @property
    def game_ids(self) -> np.ndarray:
        return self.games[self.game_index]

    def aligned(self, cells: pd.DataFrame) -> pd.DataFrame:
        return cells.reindex(self.players).fillna(0.0)


def resamples(data: ValueData, chosen: Streams, count: int) -> Resamples:
    players = np.array(sorted(set().union(*(set(int(player) for player in table.index) for table in data.season.values()))), dtype=np.int64)
    games = np.sort(data.population["gameId"].unique())
    player_index = np.random.default_rng(chosen.players).integers(0, len(players), (count, len(players)))
    game_index = np.random.default_rng(chosen.games).integers(0, len(games), (count, len(games)))
    return Resamples(players, player_index, games, game_index)


@dataclass(frozen=True)
class Inputs:
    shots: pd.DataFrame
    positions: pd.DataFrame
    three: CellTable
    two: CellTable
    catch_and_shoot: CellTable
    aggregates: value_shots.Aggregates
    drive: dict[str, CellTable]
    drive_fouls: CellTable
    frames: dict[str, pd.DataFrame]
    resamples: Resamples
    streams: Streams
    reference: dict[str, dict[str, float]]
    made_share: dict[str, float]
    episode_drive: np.ndarray

    @property
    def games(self) -> list[Any]:
        return list(self.resamples.games)


def made_shares(shots: pd.DataFrame) -> dict[str, float]:
    three = shots["three"].astype(bool)
    made = shots["outcome"].astype(float)
    return {"three": float(made[three].mean()), "two": float(made[~three].mean())}


def episode_drives(data: ValueData, episodes: pd.DataFrame) -> np.ndarray:
    touches = episodes.loc[episodes["risk"] == DRIVE, ["gameId", "touchId"]].dropna()
    keys = set(zip(touches["gameId"], touches["touchId"], strict=True))
    return np.array([(game, touch) in keys for game, touch in zip(data.drives["gameId"], data.drives["touchId"], strict=True)], dtype=bool)


def without_failing_players(table: CellTable, dropped: Mapping[int, tuple[str, ...]]) -> CellTable:
    return CellTable(table.cells.drop(index=[player for player in dropped if player in table.cells.index]), dict(dropped))


def prepare(data: ValueData, episodes: pd.DataFrame, config: ValueConfig) -> Inputs:
    population = data.population.reset_index(drop=True)
    season = data.season["shots"]
    chosen = streams(config.settings.seed)
    shares = made_shares(data.shots)
    aggregates = value_shots.aggregate_cells(season, data.shots, data.appearances)
    return Inputs(
        shots=population.drop(columns=["positions"]),
        positions=release_positions(population),
        three=without_failing_players(label_cells(season, data.shots, "three", data.appearances), aggregates.dropped),
        two=without_failing_players(label_cells(season, data.shots, "two", data.appearances), aggregates.dropped),
        catch_and_shoot=catch_and_shoot_cells(season, data.shots, data.appearances),
        aggregates=aggregates,
        drive={name: drive_totals(data.season["drives"], data.drives, name, appearances=data.appearances) for name in SCORING_DEFINITIONS},
        drive_fouls=drive_totals(data.season["drives"], data.drives, check_fouls=True, appearances=data.appearances),
        frames={moment: value_mapping.mapping_frame(population, column) for moment, column in GAP_COLUMNS.items()},
        resamples=resamples(data, chosen, config.bootstrap_resamples),
        streams=chosen,
        reference=value_mapping.reference_slopes(shares["three"], shares["two"]),
        made_share=shares,
        episode_drive=episode_drives(data, episodes),
    )


def counts(data: ValueData, inputs: Inputs) -> dict[str, Any]:
    three = cell_counts(inputs.three.cells)
    gather = inputs.frames[GATHER]
    return {
        "shot_events": int(len(data.shots)),
        "tracked_shots": int(len(inputs.shots)),
        "season_threes": three,
        "labelled_box_threes": int(len(inputs.frames[RELEASE])),
        "gather_threes": int(len(gather)),
        "gather_threes_contested": int(gather["contested"].sum()),
        "gather_threes_uncontested": int((~gather["contested"]).sum()),
        "shot_episodes": int(len(data.shot_episodes)),
        "ten_game_drives": int(len(data.drives)),
        "season_drives": int(data.season["drives"]["total_drives"].sum()),
        "pass_episodes": int(len(data.passes)),
        "aggregate_rows": int(len(inputs.aggregates.cells)),
        "dropped_players": {
            "three": inputs.three.dropped,
            "two": inputs.two.dropped,
            "catch_and_shoot": inputs.catch_and_shoot.dropped,
            "aggregates": inputs.aggregates.dropped,
            **{f"drive_{name}": table.dropped for name, table in inputs.drive.items()},
            "drive_fouls": inputs.drive_fouls.dropped,
        },
        "total_rows": data.total_rows,
    }


@dataclass(frozen=True)
class Run:
    cache_dir: Path
    data: ValueData
    config: ValueConfig
    inputs: Inputs
    code: str = field(default_factory=lambda: code_digest())

    @cached_property
    def season(self) -> str:
        return season_digest(self.data.season)

    def identity(self) -> dict[str, Any]:
        return {
            "version": VALUE_VERSION,
            "code": self.code,
            "games": list(self.data.keys),
            "season": self.season,
            "settings": asdict(self.config.settings),
        }

    def path(self, kind: str, key: object, suffix: str = "json") -> Path:
        directory = {"json": "tasks", "npz": "draws"}[suffix]
        return self.cache_dir / "value" / directory / f"{kind}_{_digest({**self.identity(), 'kind': kind, 'key': key})}.{suffix}"

    def output(self, kind: str) -> Path:
        return self.cache_dir / "value" / f"{kind}_{_digest({**self.identity(), **self.config.counts()})}.json"

    def task(self, engine: str, function: Callable[..., dict[str, Any]], arguments: tuple[Any, ...], *label: Any) -> Pending:
        key = [str(part) for part in label]
        if engine == "map" or label[0] in ("simulation", "bias"):
            key.append(self.config.counts())
        return {(engine, *label): (function, arguments, self.path(engine, key), engine)}


@contextmanager
def fixed_hash_seed(seed: str) -> Iterator[None]:
    saved = os.environ.get("PYTHONHASHSEED")
    os.environ["PYTHONHASHSEED"] = seed
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop("PYTHONHASHSEED", None)
        else:
            os.environ["PYTHONHASHSEED"] = saved


def run_tasks(pending: Pending, config: ValueConfig, progress: Progress) -> Results:
    results: Results = {}
    to_run: Pending = {}
    for label, task in pending.items():
        if task[2].is_file():
            results[label] = json.loads(task[2].read_text())
        else:
            to_run[label] = task
    progress(f"tasks: {len(results)} cached, {len(to_run)} to run")
    failures: dict[tuple[Any, ...], str] = {}
    for engine, workers in (("nuts", config.workers), ("map", config.map_workers)):
        selected = {label: task for label, task in to_run.items() if task[3] == engine}
        if not selected or failures:
            continue
        context = multiprocessing.get_context("spawn")
        with (
            limited_threads(MAP_THREADS),
            fixed_hash_seed(WORKER_HASH_SEED),
            ProcessPoolExecutor(
                workers,
                mp_context=context,
                initializer=_initialise_worker,
                initargs=(config.settings.chains,),
                max_tasks_per_child=TASKS_PER_WORKER[engine],
            ) as pool,
        ):
            futures: dict[Future[dict[str, Any]], tuple[Any, ...]] = {
                pool.submit(function, *arguments): label for label, (function, arguments, _, _) in selected.items()
            }
            for future in as_completed(futures):
                label = futures[future]
                if future.cancelled():
                    continue
                try:
                    item = {**jsonable(future.result()), "written_at_unix_s": time.time()}
                except Exception as error:
                    failures[label] = repr(error)
                    progress(f"{' '.join(map(str, label))}: failed with {error!r}; no further task is started")
                    for other in futures:
                        other.cancel()
                    continue
                results[label] = item
                write_text_atomic(selected[label][2], json.dumps(item))
                progress(progress_line(label, item))
    if failures:
        raise TaskFailure(failures)
    return {label: results[label] for label in pending}


def collect(pending: Pending) -> Results:
    return {label: json.loads(task[2].read_text()) for label, task in pending.items() if task[2].is_file()}


def complete(pending: Pending, results: Results) -> bool:
    return all(label in results for label in pending)


def progress_line(label: tuple[Any, ...], item: Mapping[str, Any]) -> str:
    text = " ".join(str(part) for part in label)
    diagnostics = item.get("diagnostics")
    if isinstance(diagnostics, Mapping):
        rhat = diagnostics["max_rhat"]
        shown = "not available" if rhat is None else f"{rhat:.4f}"
        text += f": outcome={diagnostics['outcome']} rhat={shown} runtime_s={diagnostics['runtime_s']:.0f}"
    if "converged" in item:
        text += f" converged={item['converged']}"
    return text


def passed(item: Mapping[str, Any]) -> bool:
    return bool(item["diagnostics"]["passed"])


def summary_of(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if not len(array):
        return {"mean": float("nan"), "monte_carlo_se": float("nan"), "n": 0}
    spread = float(array.std(ddof=1) / np.sqrt(len(array))) if len(array) > 1 else float("nan")
    return {"mean": float(array.mean()), "monte_carlo_se": spread, "n": int(len(array))}


def _contrast_job(cells: pd.DataFrame, settings: SamplerSettings, fold: int | None, varying: bool) -> dict[str, Any]:
    kept = with_attempts(cells)
    if fold is None:
        tables = conditional_tables(kept)
        fit = fit_varying_contrast(tables, settings) if varying else fit_contrast_nuts(tables, settings)
        draws = np.asarray(fit.samples["delta"], dtype=float)
        result: dict[str, Any] = {"fold": None, "diagnostics": diagnostics_summary(fit), "delta": interval(draws), "draws": draws}
        if varying:
            result["omega"] = interval(np.asarray(fit.samples["omega"], dtype=float))
        else:
            posterior = quadrature_posterior(tables)
            result["quadrature"] = asdict(posterior)
            result["agreement"] = agreement(fit, posterior)
        return result
    part = contrast_folds(kept)[fold]
    if varying:
        fit = fit_varying_contrast(conditional_tables(part.train), settings)
        return {
            "fold": fold,
            "diagnostics": diagnostics_summary(fit),
            "delta": interval(np.asarray(fit.samples["delta"], dtype=float)),
            "omega": interval(np.asarray(fit.samples["omega"], dtype=float)),
            "training_players": int(len(part.train)),
            "held_out_players": int(len(part.test)),
        }
    fit = fit_contrast_nuts(conditional_tables(part.train), settings)
    draws = np.asarray(fit.samples["delta"], dtype=float)
    return {
        "fold": fold,
        "diagnostics": diagnostics_summary(fit),
        "delta": interval(draws),
        "difference": draws_fold_difference(draws, conditional_tables(part.test)),
        "players": int(len(part.test)),
    }


def _companion_job(cells: pd.DataFrame, settings: SamplerSettings, between_within: bool, fold: int | None = None) -> dict[str, Any]:
    part = None if fold is None else contrast_folds(cells)[fold]
    train = cells if part is None else part.train
    fit = fit_between_within(train, settings) if between_within else fit_random_intercept(train, settings)
    result: dict[str, Any] = {
        "model": "LC-m" if between_within else "LC-ri",
        "fold": fold,
        "diagnostics": diagnostics_summary(fit),
        **{name: interval(np.asarray(fit.samples[name], dtype=float)) for name in ("delta", "kappa", "tau", "beta") if name in fit.samples},
    }
    if part is not None:
        return {**result, "training_players": int(len(part.train)), "held_out_players": int(len(part.test))}
    if between_within:
        rates = contested_rates(fit, cells)
        effects = player_effects(fit, cells)
        result["contested_rates"] = {str(int(player)): float(value) for player, value in rates.items()}
        result["player_effects"] = {
            "player_id": [int(player) for player in effects.index],
            **{name: effects[name].tolist() for name in effects.columns},
        }
    return result


def _tracking_agreement_job(
    frame: pd.DataFrame, aggregates: value_shots.Aggregates, truth: value_shots.Truth, seed: int, settings: SamplerSettings
) -> dict[str, Any]:
    simulated, cells = value_shots.simulate(value_shots.select(frame, "all", truth.spec), aggregates, truth, np.random.default_rng(seed))
    sampled = value_shots.nuts_job(simulated, truth.spec, settings, cells)
    mapped = value_shots.map_job(simulated, truth.spec, cells)
    names = value_shots.gap_names(truth.spec)
    return {
        "seed": seed,
        "diagnostics": sampled["diagnostics"],
        "converged": sampled["converged"],
        "nuts": {name: sampled["coefficients"][name] for name in names},
        "map": {name: mapped["coefficients"][name] for name in names},
        "map_standard_error": {name: mapped["standard_errors"][name] for name in names},
        "truth": {name: truth.coefficients[name] for name in names},
    }


def moved_gap(frame: pd.DataFrame, moved: pd.Series, key: str = "id", column: str = "gap") -> np.ndarray:
    values = moved.reindex(frame[key]).to_numpy(dtype=float)
    return np.where(np.isfinite(values), values, frame[column].to_numpy(dtype=float))


def _mapping_bias_job(frame: pd.DataFrame, positions: pd.DataFrame, seed: int) -> dict[str, Any]:
    moved = value_shots.perturbed_gap(positions, np.random.default_rng(seed))
    perturbed = frame.assign(gap=moved_gap(frame, moved))
    result = {}
    for name, part in (("unperturbed", frame), ("perturbed", perturbed)):
        mapping = value_mapping.fit_mapping(part.drop(columns=["id"]))
        result[name] = {
            "delta": mapping.delta,
            "slope": mapping.slope,
            "intercept": mapping.intercept,
            "converged": mapping.converged,
            "mapping": asdict(mapping),
        }
    return {"seed": seed, "moved_shots": int(frame["id"].isin(moved.index).sum()), **result}


def _frozen_bias_job(
    frame: pd.DataFrame, positions: pd.DataFrame, coefficients: Sequence[float], threshold: float, seed: int
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    probability = expit(value_frozen.design(frame, "M2", threshold) @ np.asarray(coefficients, dtype=float))
    simulated = frame.assign(outcome=(rng.random(len(frame)) < probability).astype(float))
    moved = value_shots.perturbed_gap(positions, rng)
    perturbed = simulated.assign(gap=moved_gap(simulated, moved))
    result: dict[str, Any] = {"seed": seed, "moved_shots": int(simulated["id"].isin(moved.index).sum())}
    for name, part in (("unperturbed", simulated), ("perturbed", perturbed)):
        fit = value_frozen.profile(part)
        result[name] = {"maximiser": fit.maximiser, "gamma": float(fit.fit.coefficients[-1]), "at_end": bool(fit.at_end)}
    return result


def _pass_fit(passes: pd.DataFrame, horizon: str, categories: value_pass.Categories) -> dict[str, Any]:
    try:
        fitted = value_pass.fit_pass_model(passes, horizon, value_pass.PV2, categories)[0]
    except ValueError as error:
        return {"converged": False, "failure": str(error), "coefficients": None, "difference": float("nan"), "passed": False}
    games = sorted(passes["gameId"].unique())
    folds = [value_pass.pass_fold_job(value_pass.PassFoldJob(passes, game, horizon, categories)) for game in games]
    comparison = value_pass.pass_comparisons(folds)[f"{value_pass.PV2}_vs_{value_pass.PV1}"]
    columns = ["intercept", *value_pass.MODEL_COLUMNS[value_pass.PV2]]
    return {
        "converged": bool(fitted.converged and comparison["converged"]),
        "failure": fitted.failure,
        "coefficients": {name: fitted.coefficients[:, columns.index(name)].tolist() for name in PASS_RECEIVER_COVARIATES},
        "difference": float(comparison["difference"]),
        "passed": bool(comparison["passed"] and comparison["converged"]),
    }


def _pass_bias_job(
    passes: pd.DataFrame, positions: pd.DataFrame, horizon: str, categories: value_pass.Categories, seed: int
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    column = value_pass.point_column(horizon)
    points = passes[column].to_numpy(dtype=float)
    codes = value_pass.category_codes(points, categories)
    truth = value_pass.fit_pass_model(passes, horizon, value_pass.PV2, categories)[0]
    cumulative = truth.probabilities(passes).cumsum(axis=1)
    drawn = np.minimum((rng.random(len(passes))[:, None] > cumulative).sum(axis=1), len(categories) - 1)
    values = np.empty(len(passes))
    for index in range(len(categories)):
        chosen = drawn == index
        values[chosen] = rng.choice(points[codes == index], int(chosen.sum()))
    simulated = passes.assign(**{column: values})
    moved = value_shots.perturbed_positions(positions, rng)
    perturbed = simulated.assign(
        next_gap=moved_gap(simulated, value_shots.closest_gap(moved), "episode_id", "next_gap"),
        next_hoop_distance=moved_gap(simulated, value_shots.shooter_hoop_distance(moved), "episode_id", "next_hoop_distance"),
    )
    return {
        "seed": seed,
        "horizon": horizon,
        "moved_passes": int(simulated["episode_id"].isin(positions["id"]).sum()),
        "unperturbed": _pass_fit(simulated, horizon, categories),
        "perturbed": _pass_fit(perturbed, horizon, categories),
    }


def reference_contrast(inputs: Inputs, moment: str = RELEASE) -> float:
    return value_mapping.reference_contrast(inputs.reference, value_mapping.fit_mapping(inputs.frames[moment]))


def truths_pending(run: Run) -> Pending:
    inputs = run.inputs
    pending: Pending = {}
    for model, population in (("B0", "all"), ("B0", "S12_episode_decisions"), ("B0g", GATHER)):
        pending.update(
            run.task("map", value_shots.map_job, (inputs.shots, model, inputs.aggregates, None, population), "truth", model, population)
        )
    job = value_drive.RateJob("DV0", inputs.drive["primary"].cells, "s", False, run.config.settings)
    pending.update(run.task("nuts", value_drive.rate_job, (job,), "truth", "DV0"))
    return pending


def tracking_truth(run: Run, truths: Results, model: str, population: str, size: float) -> value_shots.Truth:
    base = {"V1": "B0", "V1g": "B0g"}[model]
    slopes = {f"phi_{name}": size * run.inputs.reference[name]["per_log_unit"] for name in ("two", "three")}
    return value_shots.truth_from_map(truths[("map", "truth", base, population)], value_shots.SPECS[model], slopes)


def label_configurations(inputs: Inputs, resampled: int) -> dict[str, tuple[ContrastTruth, int, bool]]:
    reference = reference_contrast(inputs)
    intercept = float(logit(inputs.made_share["three"]))

    def truth(contrast: float, correlation: float = 0.0, omega: float = 0.0) -> ContrastTruth:
        return ContrastTruth(contrast, correlation, omega, intercept, SIMULATION_SHOOTER_SD)

    configurations: dict[str, tuple[ContrastTruth, int, bool]] = {
        "null": (truth(0.0), resampled, True),
        "half": (truth(HALF * reference), resampled, False),
        "reference": (truth(reference), resampled, True),
        "negative_reference": (truth(-reference), 0, False),
        "varying_contrast": (truth(reference, omega=HALF * reference), 0, False),
    }
    for correlation in CORRELATION_GRID:
        if correlation != 0.0:
            configurations[f"null_correlation_{correlation:g}"] = (truth(0.0, correlation), 0, True)
            configurations[f"reference_correlation_{correlation:g}"] = (truth(reference, correlation), 0, True)
    return configurations


def scenario_worlds(inputs: Inputs) -> dict[str, dict[str, Any]]:
    worlds: dict[str, dict[str, Any]] = {}
    for moment, frame in inputs.frames.items():
        mapping = value_mapping.fit_mapping(frame)
        draws = value_mapping.bootstrap_mapping(frame, inputs.resamples.game_ids)
        x = np.log1p(frame["gap"].to_numpy(dtype=float))
        contested = frame["contested"].to_numpy(dtype=bool)
        games = frame["gameId"].to_numpy()
        shooters = inputs.shots.loc[frame.index, "shooterId"].to_numpy()
        isotonic = value_mapping.isotonic_label_model(frame)
        worlds[moment] = {
            "plain": value_simulation.scenario_world(frame, mapping, draws),
            "isotonic": value_simulation.scenario_world(frame, mapping, draws, value_simulation.isotonic_gap_pools(frame, isotonic)),
            "player_gap_sd": float(
                np.sqrt(np.mean([value_simulation.between_group_variance(x[mask], shooters[mask]) for mask in (~contested, contested)]))
            ),
            "label_shift_sd": tuple(
                float(np.sqrt(value_simulation.between_group_variance(x[mask], games[mask]))) for mask in (~contested, contested)
            ),
        }
    return worlds


def pass_null_streams(spawned: Sequence[np.random.SeedSequence]) -> dict[tuple[str, str], np.random.SeedSequence]:
    return {
        (unit, horizon): spawned[5 + order * len(HORIZONS) + index]
        for order, unit in enumerate((value_pass.NULL_BY_EPISODE, value_pass.NULL_BY_POSSESSION))
        for index, horizon in enumerate(HORIZONS)
    }


def simulations_pending(run: Run, truths: Results) -> Pending:
    inputs, config = run.inputs, run.config
    pending: Pending = {}
    structure = value_simulation.season_structure(inputs.three.cells)
    configurations = label_configurations(inputs, config.bootstrap_resamples)
    intercept = float(logit(inputs.made_share["three"]))
    worlds = scenario_worlds(inputs)
    scenario_truths = value_simulation.scenario_truths(inputs.reference["three"]["per_log_unit"], inputs.reference["three"]["per_foot"])
    reference_truth = next(
        truth for truth in scenario_truths if truth.family == "inside" and truth.name == "reference" and truth.psi == 0.0
    )
    drive_cells = inputs.drive["primary"].cells
    alpha = float(truths[("nuts", "truth", "DV0")]["alpha"]["mean"])
    drivers = run.data.drives["ballhandlerId"].astype(int).to_numpy()
    drive_games = run.data.drives["gameId"].to_numpy()
    covariates = value_drive.origin_covariates(drive_cells, run.data.season["picks"], run.data.season["shots"])
    reference_tau, half_tau = value_drive.tau_grid()
    plateau_slopes = {name: inputs.reference[name]["per_foot"] for name in ("two", "three")}
    sequences = simulation_streams(inputs.streams, config.simulation_seeds)
    numbers = simulation_seeds(inputs.streams, config.simulation_seeds)
    for seed in range(config.simulation_seeds):
        number = numbers[seed]
        for name, (truth, resampled, estimators) in configurations.items():
            arguments = (structure, truth, number, resampled, estimators)
            pending.update(run.task("map", value_simulation.estimator_seed, arguments, "simulation", "label", name, seed))
        for moment, world in worlds.items():
            for truth in scenario_truths:
                arguments = (structure, world["plain"], truth, intercept, SIMULATION_SHOOTER_SD, number)
                label = f"{truth.family}|{truth.name}|{truth.psi:g}"
                pending.update(run.task("map", value_simulation.scenario_seed, arguments, "simulation", "scenario", moment, label, seed))
            variants = {
                "player_gap_mix": (world["plain"], world["player_gap_sd"], (0.0, 0.0)),
                "isotonic_label_model": (world["isotonic"], 0.0, (0.0, 0.0)),
                "transport": (world["plain"], 0.0, world["label_shift_sd"]),
            }
            for name, (chosen, gap_sd, shift) in variants.items():
                arguments = (structure, chosen, reference_truth, intercept, SIMULATION_SHOOTER_SD, number, gap_sd, shift)
                pending.update(run.task("map", value_simulation.scenario_seed, arguments, "simulation", "scenario", moment, name, seed))
        for size, factor in SIZES.items():
            for model, population in (("V1", "all"), ("V1", "S12_episode_decisions"), ("V1g", GATHER)):
                truth = tracking_truth(run, truths, model, population, factor)
                frozen = model == "V1" and population == "all"
                arguments = (inputs.shots, inputs.aggregates, truth, number, "plain", 0.0, population, model, True, frozen)
                pending.update(
                    run.task("map", value_shots.simulation_job, arguments, "simulation", "tracking", model, population, size, seed)
                )
        full_truth = tracking_truth(run, truths, "V1", "all", 1.0)
        for scenario, correlation in TRACKING_SCENARIOS:
            arguments = (inputs.shots, inputs.aggregates, full_truth, number, scenario, correlation, "all", "V1", False, False)
            label = f"{scenario}|{correlation:g}"
            pending.update(run.task("map", value_shots.simulation_job, arguments, "simulation", "tracking", "aggregates", label, seed))
        for plateau in value_simulation.PLATEAUS_FT:
            truth = value_shots.with_plateau(full_truth, plateau, plateau_slopes)
            arguments = (inputs.shots, inputs.aggregates, truth, number, "plain", 0.0, "all", "V1", False, True)
            pending.update(
                run.task("map", value_shots.simulation_job, arguments, "simulation", "tracking", "plateau", f"{plateau:g}", seed)
            )
        spawned = children(sequences[seed], DRIVE_AND_PASS_STREAMS)
        for index, (kind, tau) in enumerate((("null", 0.0), ("heterogeneous", reference_tau), ("heterogeneous", half_tau))):
            job = value_drive.SimulationJob(kind, drive_cells, drivers, drive_games, alpha, tau, spawned[index])
            pending.update(run.task("map", value_drive.simulation_job, (job,), "simulation", "drive", kind, f"{tau:.6f}", seed))
        for index, kind in enumerate(value_drive.ORIGIN_KINDS):
            origin = value_drive.OriginSimulationJob(kind, drive_cells, covariates, alpha, reference_tau, reference_tau, spawned[3 + index])
            pending.update(run.task("map", value_drive.origin_simulation_job, (origin,), "simulation", "drive_origin", kind, seed))
        for (unit, horizon), stream in pass_null_streams(spawned).items():
            null = value_pass.NullSimulationJob(run.data.passes, horizon, pass_categories(run.data.passes, horizon), stream, unit)
            pending.update(run.task("map", value_pass.null_simulation_job, (null,), "simulation", PASS_NULL_GROUPS[unit], horizon, seed))
    agreement = simulation_seeds(inputs.streams, config.nuts_seeds)
    for seed in range(config.nuts_seeds):
        for name in ("null", "reference", "negative_reference"):
            arguments = (structure, configurations[name][0], agreement[seed], config.settings)
            pending.update(run.task("nuts", value_simulation.nuts_agreement_seed, arguments, "simulation", "label_nuts", name, seed))
        arguments = (inputs.shots, inputs.aggregates, full_truth, agreement[seed], config.settings)
        pending.update(run.task("nuts", _tracking_agreement_job, arguments, "simulation", "tracking_nuts", seed))
    return pending


def pass_categories(passes: pd.DataFrame, horizon: str) -> value_pass.Categories:
    points = passes[value_pass.point_column(horizon)].to_numpy(dtype=float)
    return value_pass.merge_categories(points, value_pass.coefficients_per_category())


def grouped(results: Results, *prefix: Any) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for label, item in results.items():
        if label[1 : 1 + len(prefix)] == prefix:
            groups.setdefault(label[1 + len(prefix) : -1], []).append(item)
    return groups


def tracking_summary(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"seeds": len(items), "converged": int(sum(bool(item["converged"]) for item in items))}
    names = sorted(items[0]["phi_per_log_unit"])
    result["bias_per_log_unit"] = {}
    for name in names:
        errors = [item["phi_per_log_unit"][name] - item["true_phi_per_log_unit"][name] for item in items if item["converged"]]
        entry = summary_of(errors)
        entry["true_value"] = float(items[0]["true_phi_per_log_unit"][name])
        entry["exceeds_monte_carlo_error"] = bool(abs(entry["mean"]) > value_simulation.NORMAL_MULTIPLIER * entry["monte_carlo_se"])
        result["bias_per_log_unit"][name] = entry
    with_slopes = [item for item in items if item["converged"] and "dv_dd" in item]
    if with_slopes:
        result["bias_dv_dd"] = {}
        for name in sorted(with_slopes[0]["dv_dd"]):
            entry = summary_of([float(item["dv_dd"][name]) - float(item["true_dv_dd"][name]) for item in with_slopes])
            entry["exceeds_monte_carlo_error"] = bool(abs(entry["mean"]) > value_simulation.NORMAL_MULTIPLIER * entry["monte_carlo_se"])
            result["bias_dv_dd"][name] = entry
    gates = [item["gate"] for item in items if "gate" in item]
    if gates:
        converged_gates = [gate for gate in gates if gate["converged"]]
        result["gate_passes"] = int(sum(bool(gate["passed"]) for gate in converged_gates))
        result["gate_seeds"] = len(converged_gates)
        result["gate_not_converged"] = len(gates) - len(converged_gates)
        result["calibration_threshold"] = calibration_threshold(len(converged_gates))
    frozen = [item["frozen"] for item in items if "frozen" in item]
    if frozen:
        maximisers = np.array([item["maximiser"] for item in frozen], dtype=float)
        result["frozen"] = {
            "declared": int(sum(bool(item["exists"]) for item in frozen)),
            "maximiser_median": float(np.nanmedian(maximisers)),
            "maximiser_range": [float(value) for value in np.nanquantile(maximisers, [0.05, 0.95])],
            "gate_passes": {name: int(sum(bool(item["gates"][name]) for item in frozen)) for name in frozen[0]["gates"]},
            "calibration_threshold": calibration_threshold(len(frozen)),
        }
    return result


def origin_summary(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "seeds": len(items),
        "true_effect": float(items[0]["true_effect"]),
        "gamma_closeout_share": summary_of([item["gamma_closeout_share"] for item in items]),
    }


def pass_nulls(results: Results) -> dict[str, dict[str, Any]]:
    return {
        section: {key[0]: value_pass.null_summary(items) for key, items in grouped(results, "simulation", group).items()}
        for group, section in PASS_NULL_SECTIONS.items()
    }


def simulations_summary(run: Run, results: Results) -> dict[str, Any]:
    label = {key[0]: items for key, items in grouped(results, "simulation", "label").items()}
    frame = pd.DataFrame(
        [{key: value for key, value in item.items() if not isinstance(value, dict | list)} for items in label.values() for item in items]
    )
    if "random_intercept" in frame.columns:
        frame = frame[frame["random_intercept"].notna()]
    scenarios: dict[str, dict[str, Any]] = {}
    for (moment, name), items in grouped(results, "simulation", "scenario").items():
        scenarios.setdefault(moment, {})[name] = value_simulation.rate_summary(items)
    tracking = {"|".join(map(str, key)): tracking_summary(items) for key, items in grouped(results, "simulation", "tracking").items()}
    drive = {f"{key[0]}|{key[1]}": value_drive.simulation_summary(items) for key, items in grouped(results, "simulation", "drive").items()}
    origin = {key[0]: origin_summary(items) for key, items in grouped(results, "simulation", "drive_origin").items()}
    seeds = run.config.simulation_seeds
    return {
        "seeds": seeds,
        "preregistered_counts": run.config.preregistered_counts,
        "reference_contrast": reference_contrast(run.inputs),
        "reference_slopes": run.inputs.reference,
        "drive_tau_grid": list(value_drive.tau_grid()),
        "drive_tau_recomputed_on_net_cells": value_drive.reference_tau(run.inputs.drive["primary"].cells),
        "drive_origin_effect": {
            "value": value_drive.tau_grid()[0],
            "source": "the reference heterogeneity of the drive grid; the design gives no effect size",
        },
        "calibration_threshold": calibration_threshold(seeds),
        "interval_calibration_threshold": interval_calibration_threshold(seeds),
        "label": {name: value_simulation.rate_summary(items) for name, items in label.items()},
        "label_correlation": value_simulation.correlation_summary(frame) if "correlation" in frame.columns else {},
        "label_nuts_agreement": {"|".join(map(str, key)): items for key, items in grouped(results, "simulation", "label_nuts").items()},
        "scenarios": scenarios,
        "tracking": tracking,
        "engine_validation": {
            "E4": recovery_validation(
                {
                    "|".join(map(str, key)): items
                    for key, items in grouped(results, "simulation", "tracking").items()
                    if "|".join(map(str, key)) in RECOVERY_CONFIGURATIONS
                }
            )
        },
        "tracking_nuts_agreement": [item for label_, item in results.items() if label_[2] == "tracking_nuts"],
        "drive": drive,
        "drive_origin": origin,
        **pass_nulls(results),
        "engine_checks": value_simulation.engine_checks(np.random.default_rng(simulation_streams(run.inputs.streams, seeds + 1)[-1])),
        "nuts_seeds_note": "NUTS on the agreement seeds is an engine-agreement check; coverage is not measured and none is claimed",
    }


def simulations_path(run: Run) -> Path:
    return run.output("simulations")


def simulation_stage(run: Run, truths: Results, progress: Progress) -> dict[str, Any]:
    destination = simulations_path(run)
    if destination.is_file():
        return json.loads(destination.read_text())
    progress("stage simulations")
    results = run_tasks(simulations_pending(run, truths), run.config, progress)
    summary = jsonable({**simulations_summary(run, results), "frozen_at_unix_s": time.time()})
    write_text_atomic(destination, json.dumps(summary))
    progress(f"simulations frozen: {destination}")
    return summary


def label_pending(run: Run) -> Pending:
    inputs, settings = run.inputs, run.config.settings
    pending: Pending = {}
    pending.update(run.task("nuts", _contrast_job, (inputs.three.cells, settings, None, False), "LC", "full"))
    for fold in range(len(contrast_folds(inputs.three.cells))):
        pending.update(run.task("nuts", _contrast_job, (inputs.three.cells, settings, fold, False), "LC", fold))
    pending.update(run.task("nuts", _contrast_job, (inputs.three.cells, settings, None, True), "LC-r", "full"))
    pending.update(run.task("nuts", _companion_job, (inputs.three.cells, settings, True), "LC-m", "full"))
    pending.update(run.task("nuts", _companion_job, (inputs.three.cells, settings, False), "LC-ri", "full"))
    pending.update(run.task("nuts", _contrast_job, (inputs.two.cells, settings, None, False), "LC-two", "full"))
    for fold in range(len(contrast_folds(inputs.three.cells))):
        pending.update(run.task("nuts", _contrast_job, (inputs.three.cells, settings, fold, True), "LC-r", fold))
        pending.update(run.task("nuts", _companion_job, (inputs.three.cells, settings, True, fold), "LC-m", fold))
        pending.update(run.task("nuts", _companion_job, (inputs.three.cells, settings, False, fold), "LC-ri", fold))
    return pending


def rate(summary: Mapping[str, Any], key: str) -> float:
    return float(summary.get(f"{key}_rate", float("nan")))


def percent(value: float) -> str:
    return f"{100 * value:.0f}" if np.isfinite(value) else "not available"


def mapping_section(inputs: Inputs, moment: str, shots: pd.DataFrame) -> dict[str, Any]:
    frame = inputs.frames[moment]
    mapping = value_mapping.fit_mapping(frame)
    x = np.log1p(frame["gap"].to_numpy(dtype=float))
    draws = value_mapping.bootstrap_mapping(frame, inputs.resamples.game_ids)
    isotonic = value_mapping.isotonic_label_model(frame)
    column = GAP_COLUMNS[moment]
    detected = shots["shooter_detected"].eq(True) & shots["defender_detected"].eq(True)
    variants = {"detected_only": value_mapping.fit_mapping(value_mapping.mapping_frame(shots, column, detected))}
    if moment == RELEASE:
        variants["provider_distance"] = value_mapping.fit_mapping(value_mapping.mapping_frame(shots, "closestDefDist"))
    contested = frame["contested"].to_numpy(dtype=bool)
    gaps = frame["gap"].to_numpy(dtype=float)
    return {
        "moment": moment,
        "mapping": asdict(mapping),
        "condition": value_mapping.working_model_condition(mapping, x),
        "resamples_with_condition_above_one": int((draws["condition_max"] > 1).sum()),
        "draws": draws,
        "leave_one_game_out": {str(game): asdict(item) for game, item in value_mapping.leave_one_game_out(frame).items()},
        "isotonic": {"secant_slopes": value_mapping.secant_slopes(frame, mapping, isotonic)},
        "variants": {name: asdict(item) for name, item in variants.items()},
        "gap_distribution": {
            name: [float(value) for value in np.quantile(gaps[mask], value_mapping.CURVE_QUANTILES)]
            for name, mask in (("uncontested", ~contested), ("contested", contested))
        },
        "curve_gaps": value_mapping.curve_gaps(frame),
        "contested_probability_at_curve_gaps": value_mapping.contested_probability(mapping, np.log1p(value_mapping.curve_gaps(frame))),
    }


def curve_intervals(
    scenario: str,
    moment: Mapping[str, Any],
    contrast: pd.DataFrame,
    rho: pd.DataFrame,
    estimate: tuple[float, float],
    point_rho: Rho,
    horizon: str,
) -> dict[str, Any]:
    gaps = np.asarray(moment["curve_gaps"], dtype=float)
    mapping = GapMapping(**{**moment["mapping"], "support": tuple(moment["mapping"]["support"])})
    pair = None if horizon == value_continuation.CHANCE else (point_rho.miss, point_rho.made)
    point = value_mapping.scenario_curve(scenario, mapping, estimate[0], estimate[1], gaps, pair)
    stacked: dict[str, list[np.ndarray]] = {name: [] for name in ("value_fg", "slope_fg", "value_h_fg", "slope_h_fg")}
    rows = moment["draws"].to_dict("records")
    for index, row in enumerate(rows):
        delta, p_con = float(contrast["delta"].iloc[index]), float(contrast["p_con"].iloc[index])
        if not (np.isfinite(delta) and np.isfinite(p_con) and np.isfinite(row["delta"])):
            continue
        resampled_pair = None if pair is None else (float(rho["three_miss"].iloc[index]), float(rho["three_made"].iloc[index]))
        curve = value_mapping.scenario_curve(scenario, value_mapping.mapping_from_row(row), delta, p_con, gaps, resampled_pair)
        for name, values in stacked.items():
            values.append(np.asarray(curve[name], dtype=float))
    result = {key: value for key, value in point.items() if key not in stacked}
    for name, values in stacked.items():
        low, high = np.nanquantile(np.array(values), [LOWER, UPPER], axis=0)
        result[name] = {"estimate": point[name], "low": low, "high": high}
    return {**result, "horizon": horizon, "support_ft": list(mapping.support), "resamples": len(stacked["value_fg"])}


def continuation_section(run: Run) -> dict[str, Any]:
    episodes = run.data.shot_episodes
    shots = run.inputs.shots
    cells = value_continuation.rho_cells(episodes)
    a_two = value_continuation.made_share_of_fouled_twos(shots)
    a_two_held_out = value_continuation.made_share_of_fouled_twos_leave_one_game_out(shots)
    draws = value_continuation.bootstrap_rho(episodes, run.inputs.resamples.game_ids)
    rho = value_continuation.rho_of(cells, "three")
    return {
        "horizon": DELIVERED_HORIZON,
        "rho_population": value_continuation.RHO_POPULATION,
        "cells": cells,
        "rho_made_interval": None,
        "miss_intervals": {name: percentile_interval(draws[f"{name}_miss"].to_numpy()) for name in value_continuation.POINT_VALUES},
        "pooled_constant": value_continuation.pooled_constant(episodes),
        "fouled_split": value_continuation.fouled_split(episodes, a_two),
        "factor": value_continuation.factor(rho),
        "factor_r0": value_continuation.factor(Rho(rho.miss, 0.0)),
        "draws": draws,
        "leave_one_game_out": {
            str(game): {**row, "a_two": a_two_held_out.get(game, float("nan"))}
            for game, row in value_continuation.leave_one_game_out(episodes).items()
        },
        "validation_constants": value_continuation.validate_constants(episodes),
        "validation_predictive": None,
        "slope_check": value_continuation.slope_check(episodes, run.inputs.resamples.game_ids),
    }


def label_section(run: Run, results: Results, simulations: Mapping[str, Any], continuation: Mapping[str, Any]) -> dict[str, Any]:
    inputs = run.inputs
    cells = inputs.three.cells
    tables = conditional_tables(with_attempts(cells))
    estimate = conditional_ml(tables)
    full = results[("nuts", "LC", "full")]
    folds = {fold: results[("nuts", "LC", fold)] for fold in range(len(contrast_folds(cells)))}
    converged = passed(full) and all(passed(item) for item in folds.values())
    gate = gate_from_differences({fold: float(item["difference"]) for fold, item in folds.items()})
    contrast = bootstrap_contrast(cells, inputs.resamples.player_ids)
    limits = percentile_interval(contrast["delta"].to_numpy())
    null = simulations["label"]["null"]
    seeds = int(null["seeds"])
    evidence = classify(bool(gate["passed"]), excludes_zero(limits), converged, int(null["gate_passed"]), seeds)
    p_con = pooled_contested_rate(cells)
    p_unc = float(uncontested_rate(estimate.delta, p_con))
    rho_draws = continuation["draws"]
    cells_rho = continuation["cells"]
    rho = value_continuation.rho_of(cells_rho, "three")
    resampled_unc = uncontested_rate(contrast["delta"].to_numpy(), contrast["p_con"].to_numpy())
    paired = {
        name: (value_continuation.THREE_POINTS - rho_draws["three_miss"].to_numpy() + made) * (resampled_unc - contrast["p_con"].to_numpy())
        for name, made in (("primary", rho_draws["three_made"].to_numpy()), ("r0", 0.0))
    }
    points_h = float(value_continuation.contrast_points_h(p_unc, p_con, rho, DELIVERED_HORIZON))
    points = float(contrast_points(estimate.delta, p_con))
    null_interval = int(null.get("interval_excludes_zero", 0))
    uncalibrated = (null_interval, seeds) if null_interval >= interval_calibration_threshold(seeds) else None
    numbers = {
        "delta": estimate.delta,
        "low": limits["low"],
        "high": limits["high"],
        "points": points_h,
        "points_chance": points,
        "power_half": percent(rate(simulations["label"]["half"], "gate_passed")),
        "power_full": percent(rate(simulations["label"]["reference"], "gate_passed")),
        "null_interval": percent(rate(null, "interval_excludes_zero")),
        "interval_power_half": percent(rate(simulations["label"]["half"], "interval_excludes_zero")),
    }
    population = SYNTHETIC_POPULATION_LABEL if run.data.synthetic else POPULATION_LABEL
    section: dict[str, Any] = {
        "evidence": evidence,
        "sentence": sentence(evidence, numbers, uncalibrated),
        "headline": headline(evidence, estimate.delta),
        "points_quantity": HEADLINE,
        "horizon": DELIVERED_HORIZON,
        "causal": False,
        "assumptions": list(ASSUMPTIONS_LABEL),
        "population": f"{population}, {cell_counts(cells)['both_cells']} players",
        "opposite_sign": OPPOSITE_SIGN_NOTE if evidence == "confirmed" and estimate.delta < 0 else None,
        "cells": cell_counts(cells),
        "dropped_players": inputs.three.dropped,
        "conditional_ml": asdict(estimate),
        "interval": limits,
        "interval_excludes_zero": excludes_zero(limits),
        "interval_uncalibrated": None if uncalibrated is None else {"count": uncalibrated[0], "seeds": uncalibrated[1]},
        "mantel_haenszel": mantel_haenszel(cells),
        "raw_pooled_difference": {"value": raw_pooled_difference(cells), "label": "not within player"},
        "posterior": {
            "nuts": full["delta"],
            "quadrature": full["quadrature"],
            "agreement": full["agreement"],
            "diagnostics": full["diagnostics"],
        },
        "posterior_draws": full["draws"],
        "gate": {
            "nuts": gate,
            "converged": converged,
            "fold_diagnostics": {str(fold): item["diagnostics"] for fold, item in folds.items()},
        },
        "secondary_engine": {"plug_in_gate": fold_gate(cells, plug_in_fold_difference)},
        "p_con": p_con,
        "p_unc": p_unc,
        "delta_pts": {"estimate": points, **percentile_interval(contrast["delta_pts"].to_numpy()), "horizon": value_continuation.CHANCE},
        "delta_pts_conditional_on_p_con": {
            **percentile_interval(np.asarray(contrast_points(np.asarray(full["draws"], dtype=float), p_con))),
            "label": "conditional on p_con",
        },
        "delta_pts_h": {"estimate": points_h, **percentile_interval(paired["primary"]), "horizon": DELIVERED_HORIZON},
        "delta_pts_h_r0": {
            "estimate": float(value_continuation.contrast_points_h(p_unc, p_con, Rho(rho.miss, 0.0), DELIVERED_HORIZON)),
            **percentile_interval(paired["r0"]),
        },
        "bootstrap": {**{name: contrast[name].to_numpy() for name in contrast.columns}, "delta_pts_h": paired["primary"]},
        "rho_three_resamples": {name: rho_draws[f"three_{name}"].to_numpy() for name in ("miss", "made")},
    }
    if not full["agreement"]["agrees"]:
        section["gate"]["quadrature"] = fold_gate(cells, quadrature_fold_difference)
        section["posterior"]["printed"] = "quadrature"
    section.update(label_companions(run, results, simulations, estimate.delta, contrast, rho_draws, rho))
    return section


def label_companions(
    run: Run, results: Results, simulations: Mapping[str, Any], delta: float, contrast: pd.DataFrame, rho_draws: pd.DataFrame, rho: Rho
) -> dict[str, Any]:
    inputs = run.inputs
    cells = inputs.three.cells
    shots = inputs.shots
    between, plain, varying = (results[("nuts", name, "full")] for name in ("LC-m", "LC-ri", "LC-r"))
    section: dict[str, Any] = {}
    folds = {name: companion_folds(results, name, len(contrast_folds(cells))) for name in ("LC-m", "LC-ri", "LC-r")}
    tolerance = simulations.get("label_correlation", {}).get("between_within_tolerance")
    section["between_within"] = {
        "failed": not passed(between),
        **{key: between[key] for key in ("diagnostics", "delta", "kappa", "tau", "beta")},
        "difference_from_conditional_ml": float(between["delta"]["mean"]) - delta,
        "tolerance": tolerance,
        "disagrees": between_within_disagrees(between, delta, tolerance),
        "folds": folds["LC-m"],
    }
    section["random_intercept"] = {
        "failed": not passed(plain),
        **{key: plain[key] for key in ("diagnostics", "delta", "kappa", "tau")},
        "between_player_leak": float(plain["delta"]["mean"]) - delta,
        "folds": folds["LC-ri"],
    }
    section["varying_contrast"] = {
        "failed": not passed(varying),
        **{key: varying[key] for key in ("diagnostics", "delta", "omega")},
        "folds": folds["LC-r"],
    }
    section["companion_folds_label"] = COMPANION_FOLDS_LABEL
    if passed(between):
        rates = pd.Series({int(player): value for player, value in between["contested_rates"].items()})
        weighted = np.asarray(player_weighted_points(contrast["delta"].to_numpy(), rates, cells), dtype=float)
        section["player_weighted"] = weighted_points(float(player_weighted_points(delta, rates, cells)), weighted, rho, rho_draws)
        section["player_effects"] = between["player_effects"]
    else:
        section["player_weighted"] = None
    section["catch_and_shoot"] = catch_and_shoot_adjustment(inputs, shots, delta, contrast)
    section["blocks"] = block_sensitivity(
        cells,
        run.data.season["shots"]["cl_blocked_attempts"],
        run.data.shots,
        np.random.default_rng(inputs.streams.blocks),
        run.config.block_imputations,
    )
    two_cells = inputs.two.cells
    two = conditional_ml(conditional_tables(with_attempts(two_cells)))
    two_draws = bootstrap_contrast(two_cells, inputs.resamples.player_ids)
    two_fit = results[("nuts", "LC-two", "full")]
    section["twos"] = {
        "label": "not mapped and not passed to step 7",
        "conditional_ml": asdict(two),
        "interval": percentile_interval(two_draws["delta"].to_numpy()),
        "posterior": {"nuts": two_fit["delta"], "quadrature": two_fit["quadrature"], "diagnostics": two_fit["diagnostics"]},
        "cells": cell_counts(two_cells),
    }
    return section


def between_within_disagrees(between: Mapping[str, Any], delta: float, tolerance: float | None) -> bool | None:
    return None if tolerance is None else bool(abs(float(between["delta"]["mean"]) - delta) > float(tolerance))


def weighted_points(estimate: float, weighted: np.ndarray, rho: Rho, rho_draws: pd.DataFrame) -> dict[str, Any]:
    points = value_continuation.THREE_POINTS
    factor = (points - rho_draws["three_miss"].to_numpy() + rho_draws["three_made"].to_numpy()) / points
    return {
        "delta_pts": {"estimate": estimate, **percentile_interval(weighted)},
        "delta_pts_h": {"estimate": estimate * value_continuation.factor(rho), **percentile_interval(weighted * factor)},
        "label": "the players' contested rates are held at their full-data posterior means in every resample",
        "bootstrap": {"delta_pts": weighted, "delta_pts_h": weighted * factor},
    }


def companion_folds(results: Results, name: str, count: int) -> dict[str, dict[str, Any]]:
    table = {}
    for fold in range(count):
        item = results[("nuts", name, fold)]
        table[str(fold)] = {
            "failed": not passed(item),
            "delta": item["delta"],
            "training_players": item["training_players"],
            "held_out_players": item["held_out_players"],
            "outcome": item["diagnostics"]["outcome"],
        }
    return table


def covariate_adjusted_contrast(shots: pd.DataFrame, delta: float, item: Mapping[str, Any]) -> dict[str, Any]:
    labelled = shots[shots["three"].astype(bool) & shots["box"].astype(bool) & shots["contested"].notna()]
    contested = labelled["contested"].astype(bool).to_numpy()
    spec = value_shots.resolve_spec(item["spec"])
    columns = value_shots.shot_columns(labelled, spec, value_shots.scaling_from(item["scaling"]))
    differences = {name: float(columns[name][~contested].mean() - columns[name][contested].mean()) for name in V1_ADJUSTMENT_COVARIATES}
    coefficients = {name: float(item["coefficients"][name]["mean"]) for name in V1_ADJUSTMENT_COVARIATES}
    return {
        "estimate": float(delta - sum(coefficients[name] * differences[name] for name in V1_ADJUSTMENT_COVARIATES)),
        "coefficients": coefficients,
        "differences": differences,
        "shots": int(len(labelled)),
        "label": V1_ADJUSTMENT_LABEL,
    }


CHANG_CATCH_AND_SHOOT_EFG_MARGIN = 0.044


def published_catch_and_shoot_comparison(made_share: float, share_difference: float, reference: float) -> dict[str, float]:
    per_shot = CHANG_CATCH_AND_SHOOT_EFG_MARGIN / value_mapping.EFG_PER_FG["three"] / (made_share * (1 - made_share))
    return {
        "efg_margin": CHANG_CATCH_AND_SHOOT_EFG_MARGIN,
        "logit": per_shot * share_difference,
        "share_of_reference_contrast": per_shot * share_difference / reference,
    }


def catch_and_shoot_adjustment(inputs: Inputs, shots: pd.DataFrame, delta: float, contrast: pd.DataFrame) -> dict[str, Any]:
    cells = inputs.catch_and_shoot.cells
    gamma = conditional_ml(conditional_tables(with_attempts(cells)))
    gamma_draws = bootstrap_contrast(cells, inputs.resamples.player_ids)["delta"].to_numpy()
    labelled = shots[shots["three"].astype(bool) & shots["box"].astype(bool) & shots["contested"].notna() & shots["catchAndShoot"].notna()]

    def share_difference(part: pd.DataFrame) -> float:
        contested = part["contested"].astype(bool)
        catch = part["catchAndShoot"].astype(float)
        return float(catch[~contested].mean() - catch[contested].mean())

    by_game = {game: part for game, part in labelled.groupby("gameId")}
    shares = np.array(
        [share_difference(pd.concat([by_game[game] for game in games if game in by_game])) for games in inputs.resamples.game_ids]
    )
    difference = share_difference(labelled)
    adjusted = contrast["delta"].to_numpy() - gamma_draws * shares
    chang = value_mapping.CHANG_EFG_GRADIENT_PER_FOOT
    contested = shots["contested"].astype("boolean")
    covariates = {
        name: {
            "shot_clock": float(shots.loc[(contested == flag).fillna(False) & shots["three"].astype(bool), "shotClock"].mean()),
            "transition": float(
                shots.loc[(contested == flag).fillna(False) & shots["three"].astype(bool), "transition"].astype(float).mean()
            ),
        }
        for name, flag in (("contested", True), ("uncontested", False))
    }
    return {
        "gamma": asdict(gamma),
        "cells": cell_counts(cells),
        "share_difference": difference,
        "adjusted": {"estimate": delta - gamma.delta * difference, **percentile_interval(adjusted)},
        "published_gradients_per_foot": chang,
        "published_comparison": published_catch_and_shoot_comparison(inputs.made_share["three"], difference, reference_contrast(inputs)),
        "covariates_by_label": covariates,
    }


def primary_section(run: Run, label: Mapping[str, Any], continuation: Mapping[str, Any]) -> dict[str, Any]:
    inputs = run.inputs
    contrast = pd.DataFrame({name: label["bootstrap"][name] for name in ("delta", "p_con")})
    rho_draws = continuation["draws"]
    rho = value_continuation.rho_of(continuation["cells"], "three")
    estimate = (float(label["conditional_ml"]["delta"]), float(label["p_con"]))
    moments = {moment: mapping_section(inputs, moment, inputs.shots) for moment in MOMENTS}
    curves = {
        moment: {
            scenario: {horizon: curve_intervals(scenario, section, contrast, rho_draws, estimate, rho, horizon) for horizon in HORIZONS}
            for scenario in SCENARIOS
        }
        for moment, section in moments.items()
    }
    positive = bool(label["interval_excludes_zero"]) and estimate[0] > 0
    return {
        "moments": moments,
        "curves": curves,
        "working_model_sentence_allowed": positive,
        "one_number_per_shot": {"scenario": LABEL_SUFFICIENT, "name": "the label-sufficient scenario", "beside": GAP_ONLY},
        "scores": scenario_scores(inputs, moments, estimate),
    }


def scored_threes(shots: pd.DataFrame, moment: str) -> pd.DataFrame:
    box = shots[shots["three"].astype(bool) & shots["box"].astype(bool) & shots[GAP_COLUMNS[moment]].notna()]
    return box[box["contested"].notna()] if moment == GATHER else box


def scenario_scores(inputs: Inputs, moments: Mapping[str, Mapping[str, Any]], estimate: tuple[float, float]) -> dict[str, Any]:
    scores: dict[str, Any] = {}
    for moment, section in moments.items():
        column = GAP_COLUMNS[moment]
        part = scored_threes(inputs.shots, moment)
        mapping = GapMapping(**{**section["mapping"], "support": tuple(section["mapping"]["support"])})
        scores[moment] = {}
        for scenario in SCENARIOS:
            curve = value_mapping.scenario_curve(scenario, mapping, estimate[0], estimate[1], part[column].to_numpy(dtype=float), None)
            scores[moment][scenario] = value_mapping.score_curve(np.asarray(curve["probability"]), part["outcome"].to_numpy(dtype=float))
    return scores


def frozen_pending(run: Run) -> Pending:
    shots = run.inputs.shots.assign(outcome=run.inputs.shots["outcome"].astype(float))
    three = shots["three"].astype(bool)
    detected = shots["shooter_detected"].eq(True) & shots["defender_detected"].eq(True)
    pending = run.task("map", value_frozen.frozen_job, (shots, run.inputs.resamples.game_ids), "frozen", "all")
    pending.update(run.task("map", value_frozen.frozen_job, (shots[detected].reset_index(drop=True), None), "frozen", "S16_detected"))
    for name, mask in (("S15_twos", ~three), ("S15_threes", three)):
        pending.update(run.task("map", value_frozen.single_value_profile_job, (shots[mask].reset_index(drop=True),), "frozen", name))
    pending.update(run.task("map", value_frozen.held_out_job, (shots,), "frozen", "held_out"))
    return pending


def frozen_followups(run: Run, results: Results, truths: Results) -> Pending:
    main = results.get(("map", "frozen", "all"))
    if main is None or not main["exists"]:
        return {}
    inputs, config = run.inputs, run.config
    full_truth = tracking_truth(run, truths, "V1", "all", 1.0)
    slopes = {name: inputs.reference[name]["per_foot"] for name in ("two", "three")}
    pending: Pending = {}
    for plateau in value_simulation.PLATEAUS_FT:
        truth = value_shots.with_plateau(full_truth, plateau, slopes)
        for seed, number in enumerate(simulation_seeds(inputs.streams, config.simulation_seeds)):
            arguments = (inputs.shots, inputs.aggregates, truth, number, config.coverage_resamples)
            pending.update(run.task("map", value_shots.coverage_job, arguments, "frozen", "coverage", f"{plateau:g}", seed))
    return pending


def coverage_summary(results: Results) -> dict[str, Any] | None:
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for label, item in results.items():
        if label[:3] == ("map", "frozen", "coverage"):
            groups.setdefault(f"{float(item['plateau']):g}", []).append(item)
    if not groups:
        return None
    return {
        name: {
            "seeds": len(items),
            "resamples": int(items[0]["resamples"]),
            "covered": int(sum(bool(item["covered"]) for item in items)),
            "coverage": float(np.mean([bool(item["covered"]) for item in items])),
            "failed_resamples": int(sum(int(item["failed_resamples"]) for item in items)),
        }
        for name, items in groups.items()
    }


def frozen_section(results: Results, simulations: Mapping[str, Any]) -> dict[str, Any]:
    main = results[("map", "frozen", "all")]
    null = simulations["tracking"].get("V1|all|null", {}).get("frozen", {})
    return {
        **main,
        "fed_back_to_step_5": False,
        "nba_reference": NBA_REFERENCE,
        "null_false_declarations": null,
        "power": {name: simulations["tracking"].get(f"V1|all|{name}", {}).get("frozen", {}) for name in ("half", "reference")},
        "plateau_simulations": {
            key: value.get("frozen", {}) for key, value in simulations["tracking"].items() if key.startswith("plateau")
        },
        "appendix": {name: results[("map", "frozen", name)] for name in ("S15_twos", "S15_threes", "S16_detected")},
        "interval_caveat": "the profile maximiser is a non-regular estimate; its interval has no measured coverage unless G*_ACB exists",
        "interval_coverage": coverage_summary(results),
        "interval_coverage_label": COVERAGE_LABEL if main["exists"] else COVERAGE_NOT_MEASURED,
    }


def tracking_pending(run: Run, frozen: Mapping[str, Any] | None) -> Pending:
    inputs, settings = run.inputs, run.config.settings
    shots, aggregates = inputs.shots, inputs.aggregates
    pending: Pending = {}
    models: list[tuple[Any, str, str]] = [(name, name, population) for name, population in (*FOLD_MODELS, *GATHER_MODELS)]
    for spec, name, population in models:
        arguments = (shots, spec, settings, aggregates, None, population, name == "V1")
        pending.update(run.task("nuts", value_shots.nuts_job, arguments, "tracking", name, population, "full"))
        for game in inputs.games:
            arguments = (shots, spec, settings, aggregates, game, population, False, name == "F1")
            pending.update(run.task("nuts", value_shots.nuts_job, arguments, "tracking", name, population, game))
    if frozen is not None and frozen["exists"]:
        full = value_shots.v2_spec(float(frozen["maximiser"]))
        pending.update(
            run.task("nuts", value_shots.nuts_job, (shots, full, settings, aggregates, None, "all", False), "tracking", "V2", "all", "full")
        )
        for game in inputs.games:
            spec = value_shots.v2_spec(float(frozen["fold_maximisers"][str(game)]))
            arguments = (shots, spec, settings, aggregates, game, "all", False)
            pending.update(run.task("nuts", value_shots.nuts_job, arguments, "tracking", "V2", "all", game))
    for name, population in SENSITIVITY_FITS:
        arguments = (shots, name, settings, aggregates, None, population, False)
        pending.update(run.task("nuts", value_shots.nuts_job, arguments, "tracking", name, population, "full"))
    pending.update(run.task("nuts", value_shots.distillation_job, (shots, settings), "tracking", "SQ-d"))
    pending.update(
        run.task("nuts", value_shots.free_throw_job, (run.data.season["shots"], run.data.free_throws, settings), "tracking", "free_throws")
    )
    for name in ENGINE_MODELS:
        pending.update(run.task("map", value_shots.map_job, (shots, name, aggregates), "tracking", "engine", name, "full"))
    for name in ("V1", "B0"):
        for game in inputs.games:
            pending.update(run.task("map", value_shots.map_job, (shots, name, aggregates, game), "tracking", "engine", name, game))
    for index, games in enumerate(inputs.resamples.game_ids):
        arguments = (shots, ("V1", "F1"), [game for game in games], aggregates)
        pending.update(run.task("map", value_shots.bootstrap_job, arguments, "tracking", "bootstrap", index))
    return pending


def fold_items(results: Results, name: str, population: str, games: Sequence[Any]) -> list[dict[str, Any]]:
    return [results[("nuts", "tracking", name, population, game)] for game in games]


def location_only_comparison(
    baseline: Mapping[str, float], literal: Mapping[str, Mapping[str, float]], shots: pd.DataFrame
) -> dict[str, Any]:
    shared = [key for key in baseline if key in literal["M0"]]
    hierarchical, location_only = log_scores(baseline, shots, shared), log_scores(literal["M0"], shots, shared)
    return {
        **gate_rule({game: hierarchical[game] - location_only[game] for game in hierarchical}),
        "label": "reported, not in a rule; L0 is the frozen M0 fitted without the held-out game",
        "shots": len(shared),
    }


def calibration_sources(
    predictions: Mapping[str, float],
    baseline: Mapping[str, float],
    literal: Mapping[str, Mapping[str, float]],
    benchmark: Mapping[str, Any],
) -> tuple[tuple[str, Mapping[str, float]], ...]:
    return (
        ("V1", predictions),
        ("B0", baseline),
        ("M1", literal["M1"]),
        ("SQ-b", benchmark["predictions"]),
        ("raw_score", benchmark["raw_score"]),
    )


def tracking_outcome(converged: bool, null: Mapping[str, Any], gate_passed: bool, simulations_used: bool = True) -> str:
    if not converged:
        return INCONCLUSIVE_CONVERGENCE
    if simulations_used and int(null.get("gate_passes", 0)) >= int(null.get("calibration_threshold", calibration_threshold(1))):
        return INCONCLUSIVE_CALIBRATION
    return DETECTED if gate_passed else NOT_DETECTED


def log_scores(predictions: Mapping[str, float], shots: pd.DataFrame, ids: Sequence[str] | None = None) -> dict[str, float]:
    table = shots.set_index(shots["id"].astype(str))
    wanted = None if ids is None else set(ids)
    kept = [key for key in predictions if key in table.index and (wanted is None or key in wanted)]
    probability = np.array([predictions[key] for key in kept], dtype=float)
    outcome = table.loc[kept, "outcome"].to_numpy(dtype=bool)
    terms = pd.Series(np.where(outcome, np.log(probability), np.log1p(-probability)))
    return {str(game): float(value) for game, value in terms.groupby(table.loc[kept, "gameId"].to_numpy()).sum().items()}


def slope_draws(item: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    names = list(item["names"])
    draws = np.asarray(item["fixed_draws"], dtype=float)
    gap_sd = float(item["scaling"]["moments"]["gap"][1])
    result = {}
    for name in names:
        if name.startswith("phi"):
            values = draws[:, names.index(name)] / gap_sd
            result[name] = {**interval(values), "probability_positive": float((values > 0).mean())}
    return result


def value_slopes(shots: pd.DataFrame, full: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, dict[str, float]]]:
    populations = dict((*FOLD_MODELS, *GATHER_MODELS))
    result = {}
    for name, item in full.items():
        spec = value_shots.resolve_spec(item["spec"])
        if spec.gap == "none" or spec.outcome != "outcome":
            continue
        frame = value_shots.select(shots, populations.get(name, "all"), spec)
        draws = np.asarray(item["fixed_draws"], dtype=float)
        coefficients = {column: draws[:, index] for index, column in enumerate(item["names"])}
        slopes = value_shots.average_value_slope(frame, spec, value_shots.scaling_from(item["scaling"]), coefficients)
        result[name] = {
            value: {**interval(np.asarray(values, dtype=float)), "probability_positive": float((np.asarray(values) > 0).mean())}
            for value, values in slopes.items()
        }
    return result


def curve_context(shots: pd.DataFrame) -> dict[str, dict[str, Any]]:
    context = {}
    for name, three in (("two", False), ("three", True)):
        part = shots[shots["three"].astype(bool) == three]
        dribbled = value_shots.dribbled_values(part)
        context[name] = {
            "shots": int(len(part)),
            "gaps": [float(value) for value in np.quantile(part["gap"].to_numpy(dtype=float), value_mapping.CURVE_QUANTILES)],
            "hoop_distance": float(part["hoop_distance"].mean()),
            "dribbled": float(np.nanmean(dribbled)),
            "family": str(part["family"].mode().iloc[0]),
        }
    return context


def bootstrap_slopes(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    values: dict[str, list[float]] = {}
    failed = 0
    for item in items:
        fit = item["fits"]["V1"]
        if not fit["converged"]:
            failed += 1
            continue
        gap_sd = float(fit["scaling"]["moments"]["gap"][1])
        for name, value in fit["coefficients"].items():
            if name.startswith("phi"):
                values.setdefault(name, []).append(float(value) / gap_sd)
    return {
        "resamples": len(items),
        "failed": failed,
        "slopes_per_log_unit": {name: percentile_interval(np.array(draws)) for name, draws in values.items()},
        "caveats": ["ten clusters", "percentile intervals without refinement", "aggregate rows are not resampled"],
    }


CURVE_QUANTITIES = ("p_made", "p_fouled", "v_fg", "v_pts", "v_h", "dv_fg_dd", "dv_pts_dd", "dv_h_dd")
TRACKING_CURVE_LABEL = (
    "average shooter; gaps, hoop distance, dribble share and shot family as in the curve context; estimate: mean over the posterior "
    "draws of V1 and F1 with the ten games' m_FT and rho; interval: percentile interval over the per-game resamples, each with the "
    "MAP fits, m_FT and rho of the same resample; dV_h/dd = dV_pts/dd + (rho_made - rho_miss) dP(made)/dd"
)


def curve_values(
    context: Mapping[str, Any],
    three: bool,
    made: tuple[value_shots.ShotSpec, value_shots.Scaling, Mapping[str, Any]],
    fouled: tuple[value_shots.ShotSpec, value_shots.Scaling, Mapping[str, Any]],
    m_ft: Mapping[str, float],
    rho: Rho,
) -> dict[str, np.ndarray]:
    gaps = np.asarray(context["gaps"], dtype=float)
    family = None if context.get("family") is None else [str(context["family"])] * len(gaps)
    value = value_shots.shot_value(
        *made, gaps, float(context["hoop_distance"]), three, float(context["dribbled"]), family, 0.0, fouled, m_ft
    )
    points = value_shots.POINTS["three" if three else "two"]
    result = {key: np.asarray(value[key], dtype=float) for key in ("p_made", "p_fouled", "v_fg", "v_pts", "dv_fg_dd", "dv_pts_dd")}
    result["v_h"] = np.asarray(value_continuation.value_h(result["v_pts"], result["p_made"], rho, DELIVERED_HORIZON), dtype=float)
    continuing = (rho.made - rho.miss) if DELIVERED_HORIZON == value_continuation.POSSESSION else 0.0
    result["dv_h_dd"] = result["dv_pts_dd"] + continuing * result["dv_fg_dd"] / points
    return result


def draws_of(item: Mapping[str, Any], count: int) -> tuple[value_shots.ShotSpec, value_shots.Scaling, dict[str, np.ndarray]]:
    draws = np.asarray(item["fixed_draws"], dtype=float)[:count]
    coefficients = {name: draws[:, index] for index, name in enumerate(item["names"])}
    return value_shots.resolve_spec(item["spec"]), value_shots.scaling_from(item["scaling"]), coefficients


def fit_of(item: Mapping[str, Any]) -> tuple[value_shots.ShotSpec, value_shots.Scaling, Mapping[str, Any]]:
    return value_shots.resolve_spec(item["spec"]), value_shots.scaling_from(item["scaling"]), item["coefficients"]


def tracking_curves(
    context: Mapping[str, Mapping[str, Any]],
    full: Mapping[str, Mapping[str, Any]],
    constants: Mapping[str, Mapping[str, Any]],
    cells: Mapping[str, Mapping[str, Mapping[str, Any]]],
    bootstrap: Sequence[Mapping[str, Any]],
    rho_draws: pd.DataFrame,
) -> dict[str, Any]:
    kept = [index for index, item in enumerate(bootstrap) if all(item["fits"][name]["converged"] for name in ("V1", "F1"))]
    result: dict[str, Any] = {
        "label": TRACKING_CURVE_LABEL,
        "horizon": DELIVERED_HORIZON,
        "rho_population": value_continuation.RHO_POPULATION,
        "causal": False,
        "resamples": len(bootstrap),
        "failed": len(bootstrap) - len(kept),
        "caveats": [
            "ten clusters",
            "percentile intervals without refinement",
            "aggregate rows are not resampled",
            POINT_OUTSIDE_INTERVAL_NOTE,
        ],
    }
    m_ft = {name: float(constants[name]["m_ft"]) for name in value_shots.POINT_VALUES}
    result["m_ft_undefined"] = {
        name: int(sum(not np.isfinite(_number(bootstrap[index]["free_throws"][name]["m_ft"])) for index in kept))
        for name in value_shots.POINT_VALUES
    }
    paired = min(len(full[name]["fixed_draws"]) for name in ("V1", "F1"))
    for name in value_shots.POINT_VALUES:
        three = name == "three"
        rho = Rho(float(cells[name]["miss"]["rho"]), float(np.nan_to_num(_number(cells[name]["made"]["rho"]))))
        estimate = curve_values(context[name], three, draws_of(full["V1"], paired), draws_of(full["F1"], paired), m_ft, rho)
        resampled = []
        for index in kept:
            item = bootstrap[index]
            sample_rho = Rho(float(rho_draws[f"{name}_miss"].iloc[index]), float(np.nan_to_num(rho_draws[f"{name}_made"].iloc[index])))
            sample_m_ft = {value: _number(item["free_throws"][value]["m_ft"]) for value in value_shots.POINT_VALUES}
            resampled.append(
                curve_values(context[name], three, fit_of(item["fits"]["V1"]), fit_of(item["fits"]["F1"]), sample_m_ft, sample_rho)
            )
        curve: dict[str, Any] = {key: context[name].get(key) for key in ("gaps", "hoop_distance", "dribbled", "family")}
        for quantity in CURVE_QUANTITIES:
            values = np.asarray(estimate[quantity], dtype=float)
            point = values.mean(axis=0) if values.ndim > 1 else values
            curve[quantity] = {"estimate": point.tolist()}
            if resampled:
                low, high = np.nanquantile(np.array([item[quantity] for item in resampled]), value_shots.INTERVAL, axis=0)
                curve[quantity].update({"low": low.tolist(), "high": high.tolist()})
        result[name] = curve
    return result


def _number(value: Any) -> float:
    return float("nan") if value is None else float(value)


ENGINE_NOT_VALIDATED = "bootstrap intervals from an engine that did not validate"
POINT_OUTSIDE_INTERVAL_NOTE = (
    "the estimate is a NUTS posterior mean and the interval a MAP bootstrap, so an estimate can fall outside its interval (D84)"
)
SIMULATIONS_NOT_USED = "MAP simulation results are not used: the MAP engine was not unbiased on the recovery simulation (E4 failed)"
ENGINE_MODELS = ("V1", "F1")
ENGINE_CURVES = {"V1": "v_fg", "F1": "p_made"}
RECOVERY_CONFIGURATIONS = tuple(f"V1|all|{size}" for size in SIZES)
RECOVERY_TEST = (
    "two-sided t-test of the error standardised by the Laplace se on the converged MAP fits, Bonferroni at family 0.05 over every "
    "coefficient of every recovery truth; MAP fits that did not converge are excluded and counted, and a truth left with fewer than "
    "two converged fits fails E4 (D79)"
)


def engine_curve(item: Mapping[str, Any], coefficients: Mapping[str, Any], context: Mapping[str, Any], three: bool) -> np.ndarray:
    spec = value_shots.resolve_spec(item["spec"])
    gaps = np.asarray(context["gaps"], dtype=float)
    family = None if context.get("family") is None or not spec.family else [str(context["family"])] * len(gaps)
    value = value_shots.shot_value(
        spec,
        value_shots.scaling_from(item["scaling"]),
        coefficients,
        gaps,
        float(context["hoop_distance"]),
        three,
        float(context["dribbled"]),
        family,
    )
    return np.asarray(value[ENGINE_CURVES[spec.name]], dtype=float)


def engine_validation(
    context: Mapping[str, Mapping[str, Any]],
    nuts: Mapping[str, Mapping[str, Any]],
    mapped: Mapping[str, Mapping[str, Any]],
    nuts_gate: Mapping[str, Any],
    map_gate: Mapping[str, Any],
) -> dict[str, Any]:
    converged = all(bool(mapped[name]["converged"]) for name in ENGINE_MODELS)
    coefficients_outside: list[str] = []
    curves_outside: list[str] = []
    points = 0
    for name in ENGINE_MODELS:
        sampled, fitted = nuts[name], mapped[name]
        for column, limits in sampled["coefficients"].items():
            estimate = float(fitted["coefficients"][column])
            if not float(limits["low"]) <= estimate <= float(limits["high"]):
                coefficients_outside.append(f"{name} {column}")
        draws = np.asarray(sampled["fixed_draws"], dtype=float)
        by_draw = {column: draws[:, index] for index, column in enumerate(sampled["names"])}
        for value in value_shots.POINT_VALUES:
            low, high = np.quantile(engine_curve(sampled, by_draw, context[value], value == "three"), value_shots.INTERVAL, axis=0)
            curve = engine_curve(fitted, fitted["coefficients"], context[value], value == "three")
            for index, gap in enumerate(context[value]["gaps"]):
                points += 1
                if not low[index] <= curve[index] <= high[index]:
                    curves_outside.append(f"{name} {value} gap {float(gap):g}")
    difference = abs(float(nuts_gate["difference"]) - float(map_gate["difference"]))
    same = bool(nuts_gate["passed"]) == bool(map_gate["passed"])
    checks = {
        "E1": {"passed": converged and not coefficients_outside, "outside": coefficients_outside},
        "E2": {"passed": converged and not curves_outside, "outside": curves_outside, "points": points},
        "E3": {
            "passed": bool(difference < SMALL_ELPD_DIFFERENCE and same),
            "nuts_difference": float(nuts_gate["difference"]),
            "map_difference": float(map_gate["difference"]),
            "absolute_difference": difference,
            "same_outcome": same,
        },
    }
    validated = all(check["passed"] for check in checks.values())
    return {**checks, "map_converged": converged, "validated": validated, "label": None if validated else ENGINE_NOT_VALIDATED}


def recovery_validation(configurations: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    usable = {name: [item for item in items if item["converged"]] for name, items in configurations.items()}
    failed = sum(len(items) - len(usable[name]) for name, items in configurations.items())
    columns = [(name, column) for name, items in usable.items() if len(items) > 1 for column in sorted(items[0]["phi_per_log_unit"])]
    tests = []
    for name, column in columns:
        standardised = np.array(
            [
                (item["phi_per_log_unit"][column] - item["true_phi_per_log_unit"][column]) / item["phi_standard_error_per_log_unit"][column]
                for item in usable[name]
            ],
            dtype=float,
        )
        p_value = float(ttest_1samp(standardised, 0.0).pvalue)
        tests.append(
            {
                "configuration": name,
                "coefficient": column,
                "mean_standardised_error": float(standardised.mean()),
                "p_value": p_value,
                "rejected": bool(p_value < (1 - COVERAGE) / len(columns)),
            }
        )
    tested = {test["configuration"] for test in tests}
    return {
        "passed": bool(tests) and tested == set(configurations) and not any(test["rejected"] for test in tests),
        "failed_seeds": int(failed),
        "seeds": {name: len(items) for name, items in configurations.items()},
        "not_converged": {name: len(items) - len(usable[name]) for name, items in configurations.items()},
        "family_size": len(columns),
        "tests": tests,
        "test": RECOVERY_TEST,
    }


def simulations_note(simulations: Mapping[str, Any]) -> str | None:
    return None if simulations.get("engine_validation", {}).get("E4", {}).get("passed", True) else SIMULATIONS_NOT_USED


def free_throw_constant_folds(shots: pd.DataFrame, fouled: Mapping[Any, Mapping[str, float]]) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {moment: {} for moment in MOMENTS}
    keys = shots["id"].astype(str)
    labelled = shots["three"].astype(bool) & shots["box"].astype(bool) & shots["contested"].notna()
    for game, predictions in fouled.items():
        others = shots["gameId"] != game
        m_ft = float(value_shots.free_throw_constants(shots[others])["three"]["m_ft"])
        for moment in MOMENTS:
            rows = labelled & others & shots[GAP_COLUMNS[moment]].notna()
            probability = keys[rows].map(predictions).to_numpy(dtype=float)
            result[moment][str(game)] = float(probability.mean() * m_ft) if len(probability) else float("nan")
    return result


def predictions_table(run: Run, results: Results, primary: Mapping[str, Any] | None, label: Mapping[str, Any] | None) -> pd.DataFrame:
    inputs = run.inputs
    shots = inputs.shots
    made: dict[str, float] = {}
    fouled: dict[str, float] = {}
    for game in inputs.games:
        made.update(results[("nuts", "tracking", "V1", "all", game)]["predictions"])
        fouled.update(results[("nuts", "tracking", "F1", "all", game)]["predictions"])
    table = shots[["id", "gameId", "episode_id", "three", "box", "contested", "gap", "gather_gap"]].copy()
    keys = table["id"].astype(str)
    table["p_made"] = keys.map(made).to_numpy(dtype=float)
    table["p_fouled"] = keys.map(fouled).to_numpy(dtype=float)
    points = np.where(table["three"].astype(bool), value_shots.POINTS["three"], value_shots.POINTS["two"])
    table["v_fg"] = points * table["p_made"]
    rho_loo = value_continuation.leave_one_game_out(run.data.shot_episodes)
    m_ft = np.empty(len(table))
    later = np.empty(len(table))
    for game in inputs.games:
        rows = (table["gameId"] == game).to_numpy()
        constants = value_shots.free_throw_constants(shots[shots["gameId"] != game])
        three = table.loc[rows, "three"].astype(bool).to_numpy()
        m_ft[rows] = np.where(three, constants["three"]["m_ft"], constants["two"]["m_ft"])
        row = rho_loo[int(game)]
        probability = table.loc[rows, "p_made"].to_numpy(dtype=float)
        miss = np.where(three, row["three_miss"], row["two_miss"])
        scored = np.nan_to_num(np.where(three, row["three_made"], row["two_made"]))
        later[rows] = (1 - probability) * miss + probability * scored
    table["v_pts"] = table["v_fg"] + table["p_fouled"] * m_ft
    table["v_h"] = table["v_pts"] + (later if DELIVERED_HORIZON == value_continuation.POSSESSION else 0.0)
    table["horizon"] = DELIVERED_HORIZON
    table["rho_population"] = value_continuation.RHO_POPULATION
    if primary is not None and label is not None:
        estimate = (float(label["conditional_ml"]["delta"]), float(label["p_con"]))
        for moment in MOMENTS:
            column = GAP_COLUMNS[moment]
            loo = primary["moments"][moment]["leave_one_game_out"]
            for scenario in SCENARIOS:
                values = np.full(len(table), np.nan)
                with_later = np.full(len(table), np.nan)
                for game in inputs.games:
                    rows = ((table["gameId"] == game) & table["three"].astype(bool) & table[column].notna()).to_numpy()
                    if not rows.any() or str(game) not in loo:
                        continue
                    mapping = GapMapping(**{**loo[str(game)], "support": tuple(loo[str(game)]["support"])})
                    row = rho_loo[int(game)]
                    pair = (float(row["three_miss"]), float(np.nan_to_num(row["three_made"])))
                    curve = value_mapping.scenario_curve(scenario, mapping, *estimate, table.loc[rows, column].to_numpy(dtype=float), pair)
                    values[rows] = curve["value_fg"]
                    with_later[rows] = curve["value_h_fg"]
                table[f"{scenario}_{moment}_v_fg"] = values
                table[f"{scenario}_{moment}_v_h_fg"] = with_later
    return table


AGGREGATE_SIMULATIONS = "aggregates|"


def aggregate_bias(tracking: Mapping[str, Mapping[str, Any]]) -> list[str]:
    stated = []
    for key, item in tracking.items():
        if not key.startswith(AGGREGATE_SIMULATIONS):
            continue
        name = key.removeprefix(AGGREGATE_SIMULATIONS)
        stated.extend(
            f"{name}: {column}" for column, entry in item.get("bias_per_log_unit", {}).items() if entry["exceeds_monte_carlo_error"]
        )
        stated.extend(
            f"{name}: dV/dd {column}" for column, entry in item.get("bias_dv_dd", {}).items() if entry["exceeds_monte_carlo_error"]
        )
    return stated


def gap_support(shots: pd.DataFrame) -> dict[str, list[float]]:
    three = shots["three"].astype(bool)
    return {
        name: [float(shots.loc[mask, "gap"].min()), float(shots.loc[mask, "gap"].max())]
        for name, mask in (("two", ~three), ("three", three))
    }


def tracking_section(
    run: Run, results: Results, simulations: Mapping[str, Any], frozen: Mapping[str, Any], continuation: Mapping[str, Any]
) -> dict[str, Any]:
    inputs = run.inputs
    games = inputs.games
    shots = inputs.shots
    folds = {name: fold_items(results, name, population, games) for name, population in (*FOLD_MODELS, *GATHER_MODELS)}
    full = {name: results[("nuts", "tracking", name, population, "full")] for name, population in (*FOLD_MODELS, *GATHER_MODELS)}
    comparisons = {
        f"{name}_minus_{value_shots.BASELINES[name]}": value_shots.paired_gate(folds[name], folds[value_shots.BASELINES[name]])
        for name in ("V1", "V1c", "V1n", "V1L", "V1g", "F1")
    }
    if ("nuts", "tracking", "V2", "all", "full") in results:
        v2 = fold_items(results, "V2", "all", games)
        comparisons["V2_minus_V1"] = value_shots.paired_gate(v2, folds["V1"])
        full["V2"] = results[("nuts", "tracking", "V2", "all", "full")]
    converged = all(bool(item["converged"]) for item in (full["V1"], full["B0"], *folds["V1"], *folds["B0"]))
    null = simulations["tracking"].get("V1|all|null", {})
    benchmark = value_shots.score_benchmark(shots)
    predictions: dict[str, float] = {}
    baseline: dict[str, float] = {}
    for item in folds["V1"]:
        predictions.update(item["predictions"])
    for item in folds["B0"]:
        baseline.update(item["predictions"])
    scored = list(benchmark["predictions"])
    own = log_scores(predictions, shots, scored)
    comparisons["V1_minus_SQ-b"] = {
        **gate_rule({game: own[game] - benchmark["elpd_per_game"][game] for game in own}),
        "label": benchmark["caveat"],
        "shots": benchmark["n"],
    }
    literal = results[("map", "frozen", "held_out")]["predictions"]
    comparisons["B0_minus_L0"] = location_only_comparison(baseline, literal, shots)
    order = shots.set_index(shots["id"].astype(str))
    calibrations = {}
    for name, values in calibration_sources(predictions, baseline, literal, benchmark):
        keys = [key for key in values if key in order.index]
        calibrations[name] = value_shots.calibration(
            np.array([values[key] for key in keys], dtype=float),
            order.loc[keys, "outcome"].to_numpy(dtype=float),
            order.loc[keys, "gameId"].to_numpy(),
            inputs.resamples.game_ids,
        )
    bootstrap = [results[("map", "tracking", "bootstrap", index)] for index in range(len(inputs.resamples.game_index))]
    dropped = bool(inputs.aggregates.dropped)
    map_folds = {name: [results[("map", "tracking", "engine", name, game)] for game in games] for name in ("V1", "B0")}
    map_converged = all(bool(item["converged"]) for items in map_folds.values() for item in items)
    engine = engine_validation(
        curve_context(shots),
        full,
        {name: results[("map", "tracking", "engine", name, "full")] for name in ENGINE_MODELS},
        comparisons["V1_minus_B0"],
        value_shots.paired_gate(map_folds["V1"], map_folds["B0"]) if map_converged else {"difference": float("nan"), "passed": None},
    )
    note = simulations_note(simulations)
    biased = aggregate_bias(simulations["tracking"]) if note is None else []
    return {
        "rule": RULE_NAME,
        "outcome": tracking_outcome(converged, null, bool(comparisons["V1_minus_B0"]["passed"]), note is None),
        "converged": converged,
        "comparisons": comparisons,
        "engine_validation": engine,
        "simulations_note": note,
        "null": null if note is None else {},
        "power": {key: value for key, value in simulations["tracking"].items() if not key.endswith("|null")} if note is None else {},
        "slopes": {name: slope_draws(item) for name, item in full.items()},
        "value_slopes": value_slopes(shots, full),
        "value_slopes_label": VALUE_SLOPE_LABEL,
        "curve_context": curve_context(shots),
        "curves": tracking_curves(
            curve_context(shots), full, value_shots.free_throw_constants(shots), continuation["cells"], bootstrap, continuation["draws"]
        ),
        "gap_support": gap_support(shots),
        "gap_support_label": "smallest and largest release gap of the ten games' shots of the point value",
        "coefficients": {name: item["coefficients"] for name, item in full.items()},
        "diagnostics": {name: item["diagnostics"] for name, item in full.items()},
        "prior_sensitivity": full["V1"].get("prior_sensitivity"),
        "bootstrap": {**bootstrap_slopes(bootstrap), "engine_label": engine["label"]},
        "free_throw_constants": value_shots.free_throw_constants(shots),
        "free_throw_constants_leave_one_game_out": {
            str(game): value_shots.free_throw_constants(shots[shots["gameId"] != game]) for game in games
        },
        "free_throw_constant_leave_one_game_out": free_throw_constant_folds(
            shots, {game: item["training_predictions"] for game, item in zip(games, folds["F1"], strict=True)}
        ),
        "free_throw_model": results[("nuts", "tracking", "free_throws")],
        "benchmark": {key: value for key, value in benchmark.items() if key not in ("predictions", "raw_score")},
        "distillation": results[("nuts", "tracking", "SQ-d")],
        "calibration": calibrations,
        "sensitivities": {
            f"{name}|{population}": {
                "converged": results[("nuts", "tracking", name, population, "full")]["converged"],
                "slopes": slope_draws(results[("nuts", "tracking", name, population, "full")]),
            }
            for name, population in SENSITIVITY_FITS
        },
        "aggregates_dropped_players": inputs.aggregates.dropped,
        "aggregate_bias_beyond_monte_carlo_error": biased,
        "show_without_aggregates": bool(dropped or biased or note is not None),
        "form_passed_on": "V2" if frozen["exists"] else "V1",
        "causal": False,
        "twos_label": "for twos this is the only outcome-based estimate; low power",
        "shooter_effects": full["V1"].get("shooter_effects"),
        "draws": {
            name: {key: full[name][key] for key in ("names", "fixed_draws", "sd_draws", "scaling", "spec")}
            for name in ("V1", "F1", "V2")
            if name in full
        },
    }


def drive_pending(run: Run) -> Pending:
    inputs, settings = run.inputs, run.config.settings
    pending: Pending = {}
    folds = range(value_drive.PLAYER_FOLDS)
    covariates = value_drive.origin_covariates(inputs.drive["primary"].cells, run.data.season["picks"], run.data.season["shots"])
    for definition, table in inputs.drive.items():
        for model, hierarchical in (("DV1", True), ("DV0", False)):
            name = model if definition == "primary" else f"{model}-{definition}"
            draws = run.path("draws", [name, "full"], "npz") if hierarchical else None
            job = value_drive.RateJob(name, table.cells, "s", hierarchical, settings, draws_path=draws)
            pending.update(run.task("nuts", value_drive.rate_job, (job,), "drive", name, "full"))
            for fold in folds:
                job = value_drive.RateJob(name, table.cells, "s", hierarchical, settings, fold=fold)
                pending.update(run.task("nuts", value_drive.rate_job, (job,), "drive", name, fold))
    primary = inputs.drive["primary"].cells
    job = value_drive.RateJob("DV-c", primary, "s", True, settings, covariates, draws_path=run.path("draws", ["DV-c", "full"], "npz"))
    pending.update(run.task("nuts", value_drive.rate_job, (job,), "drive", "DV-c", "full"))
    for fold in folds:
        job = value_drive.RateJob("DV-c", primary, "s", True, settings, covariates, fold=fold)
        pending.update(run.task("nuts", value_drive.rate_job, (job,), "drive", "DV-c", fold))
    season_cells = primary.assign(n=primary["season_drives"])
    for name, cells, count in (
        ("DV-f", inputs.drive_fouls.cells, "fouls"),
        ("turnover", season_cells, "turnover"),
        ("kickout", season_cells, "kickout"),
    ):
        job = value_drive.RateJob(name, cells, count, True, settings, draws_path=run.path("draws", [name, "full"], "npz"))
        pending.update(run.task("nuts", value_drive.rate_job, (job,), "drive", name, "full"))
    normal = value_drive.NormalJob(primary, settings, run.path("draws", ["DV-n", "full"], "npz"))
    pending.update(run.task("nuts", value_drive.normal_job, (normal,), "drive", "DV-n", "full"))
    return pending


def stored_draws(run: Run, name: str) -> value_drive.RateDraws:
    return value_drive.read_rate_draws(run.path("draws", [name, "full"], "npz"))


def theta_means(
    cells: pd.DataFrame, draws: value_drive.RateDraws, ratios: Mapping[str, float], rng: np.random.Generator
) -> dict[int, float]:
    players = [int(player) for player in cells.index]
    rates = value_drive.player_rates(draws, players, rng).mean(axis=0)
    return {player: float(value * ratios["w"] + ratios["f"]) for player, value in zip(players, rates, strict=True)}


def drive_followups(run: Run, results: Results) -> Pending:
    inputs = run.inputs
    cells = inputs.drive["primary"].cells
    fitted = cells[cells["n"] > 0]
    refit, pairing, chosen_stream = children(inputs.streams.map_refit, 3)
    draws = stored_draws(run, "DV1")
    rng = np.random.default_rng(pairing)
    ratios = value_drive.ratio_resamples(inputs.resamples.aligned(cells), inputs.resamples.player_index)
    pairs = np.random.default_rng(inputs.streams.pairing).integers(0, len(inputs.resamples.player_index), draws.n_draws)
    rates = value_drive.player_rates(draws, [int(player) for player in cells.index], rng)
    theta = value_drive.theta_draws(rates, ratios, pairs)
    average = value_drive.theta_draws(value_drive.average_rate(draws), ratios, pairs)
    chosen = np.random.default_rng(chosen_stream).integers(0, len(fitted), (run.config.map_refit_resamples, len(fitted)))
    job = value_drive.MapRefitJob(cells, chosen, refit, theta, average)
    pending = run.task("map", value_drive.map_refit_job, (job,), "drive", "map_refit")
    tau = float(results[("nuts", "drive", "DV1", "full")]["tau"]["median"])
    alpha = float(results[("nuts", "drive", "DV1", "full")]["alpha"]["mean"])
    drivers = run.data.drives["ballhandlerId"].astype(int).to_numpy()
    games = run.data.drives["gameId"].to_numpy()
    for seed, sequence in enumerate(simulation_streams(inputs.streams, run.config.simulation_seeds)):
        child = children(sequence, DRIVE_AND_PASS_STREAMS + 1)[-1]
        simulation = value_drive.SimulationJob("heterogeneous", cells, drivers, games, alpha, tau, child)
        pending.update(run.task("map", value_drive.simulation_job, (simulation,), "drive", "post_fit", seed))
    return pending


def drive_section(run: Run, results: Results, simulations: Mapping[str, Any]) -> dict[str, Any]:
    inputs = run.inputs
    resampled = inputs.resamples
    drives = run.data.drives
    cells = inputs.drive["primary"].cells
    order = inputs.games
    ratios = value_drive.league_ratios(cells)
    ratio_draws = value_drive.ratio_resamples(resampled.aligned(cells), resampled.player_index)
    draws = stored_draws(run, "DV1")
    rng = np.random.default_rng(inputs.streams.pairing)
    pair_players = rng.integers(0, len(resampled.player_index), draws.n_draws)
    pair_games = rng.integers(0, len(resampled.game_index), draws.n_draws)
    continuation = {horizon: value_drive.continuation(drives, horizon, order, resampled.game_index) for horizon in HORIZONS}
    from_league = {
        horizon: value_drive.continuation_from_league(
            drives, horizon, order, resampled.game_index, resampled.aligned(cells), resampled.player_index
        )
        for horizon in HORIZONS
    }
    episode_only = {
        horizon: value_drive.continuation(drives[inputs.episode_drive], horizon, order, resampled.game_index) for horizon in HORIZONS
    }
    tables = {
        horizon: value_drive.player_table(
            cells,
            draws,
            ratio_draws,
            continuation[horizon]["resamples"],
            pair_players,
            pair_games,
            horizon,
            rng,
            run.path("draws", ["DV1", "theta", horizon], "npz"),
        )
        for horizon in HORIZONS
    }
    full = results[("nuts", "drive", "DV1", "full")]
    folds = range(value_drive.PLAYER_FOLDS)
    null = next((value for key, value in simulations["drive"].items() if key.startswith("null")), {})
    rules = {}
    primary_theta = theta_means(cells, draws, ratios, rng)
    for definition, table in inputs.drive.items():
        suffix = "" if definition == "primary" else f"-{definition}"
        model = [results[("nuts", "drive", f"DV1{suffix}", fold)] for fold in folds]
        reference = [results[("nuts", "drive", f"DV0{suffix}", fold)] for fold in folds]
        comparison = value_drive.fold_comparison(model, reference)
        fit = results[("nuts", "drive", f"DV1{suffix}", "full")]
        converged = bool(comparison["converged"]) and passed(fit)
        outcome = value_drive.season_rule_outcome(converged, null.get("season_rule_passes"), null.get("seeds"), bool(comparison["passed"]))
        own_draws = stored_draws(run, f"DV1{suffix}")
        check = value_drive.ten_game_check(value_drive.ten_game_predictions(drives, table.cells, own_draws, definition, rng))
        rules[definition] = {
            "season": {**comparison, "outcome": outcome, "sentence": value_drive.season_rule_sentence(outcome)},
            "ten_games": check,
            "tau": fit["tau"],
            "alpha": fit["alpha"],
            "diagnostics": fit["diagnostics"],
            "dropped_players": table.dropped,
            "largest_change_in_theta": value_drive.largest_change(
                primary_theta, theta_means(table.cells, own_draws, value_drive.league_ratios(table.cells), rng)
            ),
        }
    fouls = stored_draws(run, "DV-f")
    foul_cells = inputs.drive_fouls.cells
    players = [int(player) for player in foul_cells.index]
    foul_ratios = value_drive.ratio_resamples(resampled.aligned(foul_cells), resampled.player_index)
    foul_count = min(draws.n_draws, fouls.n_draws)
    foul_theta = value_drive.foul_theta_draws(
        value_drive.player_rates(draws, players, rng)[:foul_count],
        value_drive.player_rates(fouls, players, rng)[:foul_count],
        foul_ratios,
        pair_players[:foul_count],
    )
    normal = results[("nuts", "drive", "DV-n", "full")]
    normal_theta = {int(row["player_id"]): float(row["theta"]["mean"]) for row in normal["players"]}
    origin_folds = [results[("nuts", "drive", "DV-c", fold)] for fold in folds]
    primary_folds = [results[("nuts", "drive", "DV1", fold)] for fold in folds]
    section: dict[str, Any] = {
        "causal": False,
        "origin_adjusted": False,
        "population": value_drive.POPULATION,
        "horizon": DELIVERED_HORIZON,
        "league_ratios": {**ratios, "intervals": {name: percentile_interval(values) for name, values in ratio_draws.items()}},
        "ratio_resamples": ratio_draws,
        "alpha": full["alpha"],
        "tau": full["tau"],
        "tau_draws": full["tau_draws"],
        "diagnostics": full["diagnostics"],
        "continuation": {
            "rebuild": continuation,
            "ten_game_mean_minus_league_theta": from_league,
            "drive_decision_catch_episodes": episode_only,
        },
        "players": tables,
        "theta_draws_file": {horizon: run.path("draws", ["DV1", "theta", horizon], "npz") for horizon in HORIZONS},
        "pairing": {"players": pair_players, "games": pair_games},
        "rules": rules,
        "power": {key: value for key, value in simulations["drive"].items() if not key.startswith("null")},
        "null": null,
        "normal": {
            **{key: normal[key] for key in ("diagnostics", "mu", "tau", "sigma", "prior_scales")},
            "players": normal["players"],
            "rank_agreement": value_drive.rank_agreement(primary_theta, normal_theta),
        },
        "fouls": {
            "diagnostics": results[("nuts", "drive", "DV-f", "full")]["diagnostics"],
            "tau": results[("nuts", "drive", "DV-f", "full")]["tau"],
            "players": [{"player_id": player, "theta": interval(foul_theta[:, column])} for column, player in enumerate(players)],
            "dropped_players": inputs.drive_fouls.dropped,
        },
        "origin_between_players": {
            "label": "a between-player association, not the value of a closeout drive",
            "gamma": results[("nuts", "drive", "DV-c", "full")]["gamma"],
            "diagnostics": results[("nuts", "drive", "DV-c", "full")]["diagnostics"],
            "against_primary": value_drive.fold_comparison(origin_folds, primary_folds),
            "simulation": simulations.get("drive_origin", {}),
        },
        "origin_ten_games": {
            horizon: value_drive.origin_differences(drives, horizon, order, resampled.game_index, inputs.episode_drive)
            for horizon in HORIZONS
        },
        "end_types": {
            "ten_games": {horizon: value_drive.end_type_points(drives, horizon) for horizon in HORIZONS},
            "shares": {
                name: {key: results[("nuts", "drive", name, "full")][key] for key in ("alpha", "tau", "diagnostics")}
                for name in ("turnover", "kickout")
            },
            "draws_files": {name: run.path("draws", [name, "full"], "npz") for name in ("turnover", "kickout")},
        },
    }
    if ("map", "drive", "map_refit") in results:
        section["interval_check"] = results[("map", "drive", "map_refit")]
        repeated = [item for label, item in results.items() if label[:3] == ("map", "drive", "post_fit")]
        section["post_fit_description"] = {
            "label": "a post-fit description at the fitted posterior median of tau_d, not a pre-registered power",
            **value_drive.simulation_summary(repeated),
        }
    return section


def pass_pending(run: Run) -> Pending:
    pending: Pending = {}
    for horizon in HORIZONS:
        categories = pass_categories(run.data.passes, horizon)
        for game in run.inputs.games:
            job = value_pass.PassFoldJob(run.data.passes, game, horizon, categories)
            pending.update(run.task("map", value_pass.pass_fold_job, (job,), "pass", horizon, game))
    return pending


def pass_section(run: Run, results: Results, simulations: Mapping[str, Any]) -> dict[str, Any]:
    passes = run.data.passes
    resampled = run.inputs.resamples
    order = run.inputs.games
    section: dict[str, Any] = {"horizon": DELIVERED_HORIZON, "delivered": f"PV0-{DELIVERED_HORIZON}", "causal": False}
    for horizon in HORIZONS:
        folds = [results[("map", "pass", horizon, game)] for game in order]
        categories = pass_categories(passes, horizon)
        comparisons = value_pass.pass_comparisons(folds)
        null = simulations["pass"].get(horizon)
        statement = value_pass.pass_statement(
            comparisons, None if null is None else null["passes"], None if null is None else null["seeds"]
        )
        converged = all(fold["models"][value_pass.PV2]["converged"] for fold in folds)
        section[horizon] = {
            "pv0": value_pass.pass_value(passes, horizon, order, resampled.game_index),
            "categories": [list(group) for group in categories],
            "coefficients_per_category": value_pass.coefficients_per_category(),
            "comparisons": comparisons,
            "null": null,
            "null_episode_iid": simulations.get("pass_episode_iid", {}).get(horizon),
            "statement": statement,
            "calibration": value_pass.calibration(folds, order, resampled.game_index) if converged else None,
            "fitted_function": value_pass.fitted_function(passes, horizon, categories),
        }
    section["horizon_difference"] = value_pass.horizon_difference(passes, order, resampled.game_index)
    return section


def mapping_bias_frame(inputs: Inputs, moment: str) -> pd.DataFrame:
    frame = inputs.frames[moment]
    return frame.assign(id=inputs.shots.loc[frame.index, "id"].to_numpy())


def bias_seeds(run: Run) -> list[np.ndarray]:
    return [child.generate_state(len(BIAS_APPLICATIONS)) for child in children(run.inputs.streams.bias, run.config.bias_replicates)]


def bias_seed(states: np.ndarray, application: str) -> int:
    return int(states[BIAS_APPLICATIONS.index(application)])


def bias_pending(run: Run) -> Pending:
    inputs = run.inputs
    pending = run.task("map", value_shots.map_job, (inputs.shots, "V1", inputs.aggregates), "bias", "V1", "fit")
    frames = {
        RELEASE: (mapping_bias_frame(inputs, RELEASE), inputs.positions),
        GATHER: (mapping_bias_frame(inputs, GATHER), run.data.gather_positions),
    }
    passes = run.data.passes
    for index, states in enumerate(bias_seeds(run)):
        for moment, (frame, positions) in frames.items():
            seed = bias_seed(states, f"mapping_{moment}")
            pending.update(run.task("map", _mapping_bias_job, (frame, positions, seed), "bias", "mapping", moment, index))
        for horizon in HORIZONS:
            arguments = (passes, run.data.pass_positions, horizon, pass_categories(passes, horizon), bias_seed(states, f"PV2_{horizon}"))
            pending.update(run.task("map", _pass_bias_job, arguments, "bias", "PV2", horizon, index))
    return pending


def bias_followups(run: Run, results: Results) -> Pending:
    inputs = run.inputs
    truth = value_shots.truth_from_map(results[("map", "bias", "V1", "fit")], value_shots.V1)
    frozen = results.get(("map", "frozen", "all"))
    pending: Pending = {}
    for index, states in enumerate(bias_seeds(run)):
        seed = bias_seed(states, "V1")
        arguments = (value_shots.select(inputs.shots, "all", value_shots.V1), inputs.positions, inputs.aggregates, truth, seed, 1.0, True)
        pending.update(run.task("map", value_shots.bias_job, arguments, "bias", "V1", index))
        if frozen is not None and frozen["exists"]:
            shots = inputs.shots.assign(outcome=inputs.shots["outcome"].astype(float))
            arguments = (shots, inputs.positions, frozen["coefficients"]["M2"], float(frozen["maximiser"]), bias_seed(states, "M2"))
            pending.update(run.task("map", _frozen_bias_job, arguments, "bias", "M2", index))
    return pending


def shifts_of(items: Sequence[Mapping[str, Any]], name: str) -> dict[str, Any]:
    return summary_of([float(item["perturbed"][name]) - float(item["unperturbed"][name]) for item in items])


def pass_bias_summary(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    usable = [item for item in items if item["unperturbed"]["converged"] and item["perturbed"]["converged"]]
    shifts: dict[str, list[dict[str, Any]]] = {}
    for name in PASS_RECEIVER_COVARIATES:
        width = len(usable[0]["unperturbed"]["coefficients"][name]) if usable else 0
        shifts[name] = [
            summary_of(
                [
                    float(item["perturbed"]["coefficients"][name][index]) - float(item["unperturbed"]["coefficients"][name][index])
                    for item in usable
                ]
            )
            for index in range(width)
        ]
    return {
        "replicates": len(items),
        "not_converged": len(items) - len(usable),
        "coefficient_shift_by_category": shifts,
        "held_out_difference_shift": shifts_of(usable, "difference"),
        "gate_passes": {name: int(sum(bool(item[name]["passed"]) for item in usable)) for name in ("unperturbed", "perturbed")},
    }


@dataclass(frozen=True)
class MappingCurveInputs:
    estimate: tuple[float, float]
    rho: tuple[float, float] | None
    gaps: Mapping[str, np.ndarray]


def mapping_curve_inputs(label: Mapping[str, Any], primary: Mapping[str, Any], continuation: Mapping[str, Any]) -> MappingCurveInputs:
    rho = value_continuation.rho_of(continuation["cells"], "three")
    return MappingCurveInputs(
        estimate=(float(label["conditional_ml"]["delta"]), float(label["p_con"])),
        rho=None if DELIVERED_HORIZON == value_continuation.CHANCE else (rho.miss, rho.made),
        gaps={moment: np.asarray(section["curve_gaps"], dtype=float) for moment, section in primary["moments"].items()},
    )


def stored_mapping(entry: Mapping[str, Any]) -> GapMapping:
    return GapMapping(**{**entry["mapping"], "support": tuple(entry["mapping"]["support"])})


def converged_mappings(items: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [item for item in items if item["unperturbed"]["converged"] and item["perturbed"]["converged"]]


def mapping_curve_shifts(items: Sequence[Mapping[str, Any]], gaps: np.ndarray, inputs: MappingCurveInputs) -> dict[str, Any]:
    result: dict[str, Any] = {"gap_ft": gaps.tolist(), "horizon": DELIVERED_HORIZON}
    for scenario in SCENARIOS:
        shifts: dict[str, list[np.ndarray]] = {"value_h_fg": [], "slope_h_fg": []}
        for item in items:
            moved, base = (
                value_mapping.scenario_curve(scenario, stored_mapping(item[name]), *inputs.estimate, gaps, inputs.rho)
                for name in ("perturbed", "unperturbed")
            )
            for quantity, values in shifts.items():
                values.append(np.asarray(moved[quantity], dtype=float) - np.asarray(base[quantity], dtype=float))
        result[scenario] = {
            quantity: [summary_of([float(shift[index]) for shift in values]) for index in range(len(gaps))]
            for quantity, values in shifts.items()
        }
    return result


def bias_section(results: Results, frozen: Mapping[str, Any] | None, curves: MappingCurveInputs | None = None) -> dict[str, Any]:
    tracking = [item for label, item in results.items() if label[:3] == ("map", "bias", "V1") and label[3] != "fit"]
    plateau = [item for label, item in results.items() if label[:3] == ("map", "bias", "M2")]
    mappings = {moment: [item for label, item in results.items() if label[:4] == ("map", "bias", "mapping", moment)] for moment in MOMENTS}
    shifts: dict[str, list[float]] = {}
    value_shifts: dict[str, list[float]] = {}
    gates = {"unperturbed": 0, "perturbed": 0}
    differences: list[float] = []
    fitted = [item for item in tracking if item["unperturbed"]["converged"] and item["perturbed"]["converged"]]
    gated = [item for item in tracking if item["unperturbed"]["gate"]["converged"] and item["perturbed"]["gate"]["converged"]]
    for item in fitted:
        for name, value in item["perturbed"]["phi_per_log_unit"].items():
            shifts.setdefault(name, []).append(float(value) - float(item["unperturbed"]["phi_per_log_unit"][name]))
        for name, value in item["perturbed"]["dv_dd"].items():
            value_shifts.setdefault(name, []).append(float(value) - float(item["unperturbed"]["dv_dd"][name]))
    for item in gated:
        for name in gates:
            gates[name] += int(bool(item[name]["gate"]["passed"]))
        differences.append(float(item["perturbed"]["gate"]["difference"]) - float(item["unperturbed"]["gate"]["difference"]))
    if frozen is not None and frozen["exists"]:
        m2: dict[str, Any] = {
            "applied": True,
            "replicates": len(plateau),
            "maximiser_shift_ft": shifts_of(plateau, "maximiser"),
            "gamma_shift": shifts_of(plateau, "gamma"),
        }
    else:
        m2 = {"applied": False, "reason": M2_BIAS_NOT_APPLIED if frozen is not None else M2_BIAS_NOT_AVAILABLE}
    return {
        "range": "unperturbed to the full documented sigma",
        "bounds_not_corrects": True,
        "replicates": len(tracking),
        "V1": {
            "slope_shift_per_log_unit": {name: summary_of(values) for name, values in shifts.items()},
            "value_slope_shift": {name: summary_of(values) for name, values in value_shifts.items()},
            "gate_passes": gates,
            "held_out_difference_shift": summary_of(differences),
            "fit_not_converged": len(tracking) - len(fitted),
            "gate_not_converged": len(tracking) - len(gated),
        },
        "M2": m2,
        "mapping": {
            moment: {name: shifts_of(converged_mappings(mappings[moment]), name) for name in ("delta", "slope")} for moment in MOMENTS
        },
        "mapping_not_converged": {moment: len(mappings[moment]) - len(converged_mappings(mappings[moment])) for moment in MOMENTS},
        "mapping_curves": (
            {
                moment: mapping_curve_shifts(converged_mappings(mappings[moment]), curves.gaps[moment], curves)
                for moment in MOMENTS
                if moment in curves.gaps
            }
            if curves is not None
            else MAPPING_CURVES_NOT_COMPUTED
        ),
        "PV2": {
            horizon: pass_bias_summary([item for label, item in results.items() if label[:4] == ("map", "bias", "PV2", horizon)])
            for horizon in HORIZONS
            if any(label[:4] == ("map", "bias", "PV2", horizon) for label in results)
        },
        "keyframes": BIAS_KEYFRAMES,
        "not_covered": ["an error common to shooter and defender cancels in d", "errors correlated between shots"],
    }


def benchmark_row(data: ValueData) -> dict[str, Any]:
    picks = data.season["picks"]
    total = float(picks["handler_total_picks"].sum())
    return {
        "quantity": "league points per direct pick as handler",
        "value": float(picks["handler_points"].sum()) / total if total > 0 else float("nan"),
        "picks": int(total),
        "label": BENCHMARK_LABEL,
    }


COHERENCE_OPTIONS = ("shot", "drive", "pass")
SHOT_POINT_COLUMNS = {value_continuation.POSSESSION: ("possession_points", "v_h"), value_continuation.CHANCE: ("chance_points", "v_pts")}


def coherence_variant(run: Run, sections: Mapping[str, Any], horizon: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    if "predictions" in sections:
        table = sections["predictions"]
        realised, model = SHOT_POINT_COLUMNS[horizon]
        episodes = run.data.shot_episodes.set_index("episode_id")
        shots = table[table["episode_id"].notna()].set_index("episode_id")
        shared = episodes.index.intersection(shots.index)
        result["shot"] = per_game_gap(
            episodes.loc[shared, realised].to_numpy(dtype=float),
            shots.loc[shared, model].to_numpy(dtype=float),
            episodes.loc[shared, "gameId"].to_numpy(),
        )
    if "drive" in sections:
        drives = run.data.drives[run.inputs.episode_drive]
        column = value_drive.horizon_column(horizon)
        players = {int(row["player_id"]): float(row["theta"]["mean"]) for row in sections["drive"]["players"][horizon]["players"]}
        average = float(sections["drive"]["players"][horizon]["average_player"]["theta"]["mean"])
        loo = sections["drive"]["continuation"]["rebuild"][horizon]["leave_one_game_out"]
        theta = np.array([players.get(int(player), average) for player in drives["ballhandlerId"]])
        held_out = np.array([float(loo[game] if game in loo else loo[str(game)]) for game in drives["gameId"]])
        result["drive"] = per_game_gap(drives[column].to_numpy(dtype=float), theta + held_out, drives["gameId"].to_numpy())
    if "pass" in sections:
        passes = run.data.passes
        loo = sections["pass"][horizon]["pv0"]["leave_one_game_out"]
        held_out = np.array([float(loo[game] if game in loo else loo[str(game)]) for game in passes["gameId"]])
        column = value_pass.point_column(horizon)
        result["pass"] = per_game_gap(passes[column].to_numpy(dtype=float), held_out, passes["gameId"].to_numpy())
    return result


def coherence(run: Run, sections: Mapping[str, Any]) -> dict[str, Any]:
    check = next(horizon for horizon in HORIZONS if horizon != DELIVERED_HORIZON)
    return {
        "horizon": DELIVERED_HORIZON,
        "games": [str(game) for game in run.inputs.games],
        **coherence_variant(run, sections, DELIVERED_HORIZON),
        "check": {"horizon": check, **coherence_variant(run, sections, check)},
    }


def per_game_gap(realised: np.ndarray, model: np.ndarray, games: np.ndarray) -> dict[str, Any]:
    kept = np.isfinite(realised) & np.isfinite(model)
    frame = pd.DataFrame({"realised": realised[kept], "model": model[kept], "game": games[kept]})
    means = frame.groupby("game")[["realised", "model"]].mean()
    differences = (means["realised"] - means["model"]).to_numpy()
    return {
        "episodes": int(kept.sum()),
        "realised_mean": float(frame["realised"].mean()),
        "model_mean": float(frame["model"].mean()),
        "per_game_difference": {str(game): float(value) for game, value in (means["realised"] - means["model"]).items()},
        **value_continuation.t_interval(differences),
    }


def consistency(run: Run, sections: Mapping[str, Any]) -> dict[str, Any]:
    shots = run.inputs.shots
    labelled = shots[shots["three"].astype(bool) & shots["box"].astype(bool) & shots["contested"].notna()]
    result: dict[str, Any] = {"overrides_primary": False}
    for name, part in (("with_blocked", labelled), ("without_blocked", labelled[~labelled["blocked"].astype(bool)])):
        contested = part["contested"].astype(bool)
        made = part["outcome"].astype(float)
        result[f"ten_game_contrast_{name}"] = {
            "shots": int(len(part)),
            "difference_in_make_rate": float(made[~contested].mean() - made[contested].mean()),
        }
    if "predictions" in sections:
        table = sections["predictions"].set_index("id")
        predicted = table["p_made"].reindex(labelled["id"]).to_numpy(dtype=float)
        contested = labelled["contested"].astype(bool).to_numpy()
        result["held_out_implied_contrast"] = float(np.nanmean(predicted[~contested]) - np.nanmean(predicted[contested]))
    if "tracking" in sections and "label" in sections:
        mapping = value_mapping.fit_mapping(run.inputs.frames[RELEASE])
        delta = float(sections["label"]["conditional_ml"]["delta"])
        slopes = sections["tracking"]["slopes"]
        result["phi_three"] = slopes["V1"].get("phi_three")
        result["scenario_logit_slopes"] = {
            LABEL_SUFFICIENT: float(
                delta * value_mapping.label_slope(mapping, np.log1p(run.inputs.frames[RELEASE]["gap"].to_numpy())).mean()
            ),
            GAP_ONLY: float(delta / mapping.delta),
        }
        within = slopes["V1L"].get("phi_three")
        if within is not None:
            x = np.log1p(value_mapping.curve_gaps(run.inputs.frames[RELEASE]))
            result["working_model"] = value_mapping.working_model_estimates(float(within["mean"]), delta, mapping, x)
            result["direct_label_coefficients"] = {
                name: value for name, value in sections["tracking"]["coefficients"]["V1L"].items() if name.startswith("psi")
            }
    return result


def written_before(results: Results, frozen_at: float | None) -> bool:
    if frozen_at is None:
        return True
    return any(float(item.get("written_at_unix_s", frozen_at)) < frozen_at for label, item in results.items() if label[1] != "truth")


def value(cache_dir: Path, data: ValueData, episodes: pd.DataFrame, config: ValueConfig, progress: Progress) -> dict[str, Any]:
    started = time.perf_counter()
    inputs = prepare(data, episodes, config)
    run = Run(cache_dir, data, config, inputs)
    for directory in (cache_dir / "value", cache_dir / "value" / "tasks", cache_dir / "value" / "draws"):
        directory.mkdir(parents=True, exist_ok=True)
        remove_stale_parts(directory)
    summary: dict[str, Any] = {
        "version": VALUE_VERSION,
        "code": run.code,
        "race_code": race_code_digest(),
        "closing_code": closing_code_digest(),
        "source_files": [path.name for path in source_files()],
        "config": asdict(config),
        "preregistered_counts": config.preregistered_counts,
        "horizon": DELIVERED_HORIZON,
        "synthetic": data.synthetic,
        "data": counts(data, inputs),
        "benchmark": benchmark_row(data),
    }
    progress(f"data: {json.dumps(jsonable({key: value for key, value in summary['data'].items() if key != 'dropped_players'}))}")
    stages = set(config.stages)
    pending = truths_pending(run)
    if "truths" in stages:
        progress("stage truths")
    truths = run_tasks(pending, config, progress) if "truths" in stages else collect(pending)
    later = stages & set(REAL_STAGES)
    if "simulations" in stages:
        if not complete(pending, truths):
            raise RuntimeError("the simulations need the three permitted null-truth fits: run the stage 'truths' first")
        simulations = simulation_stage(run, truths, progress)
    elif simulations_path(run).is_file():
        simulations = json.loads(simulations_path(run).read_text())
    elif later:
        raise RuntimeError("the pre-registered simulations must be run (and frozen) before any real-data stage")
    else:
        simulations = {}
    summary["simulations"] = simulations
    results: Results = {}
    sections: dict[str, Any] = {}

    def stage(name: str, tasks: Pending) -> bool:
        if name in stages:
            progress(f"stage {name}")
            results.update(run_tasks(tasks, config, progress))
        else:
            results.update(collect(tasks))
        return complete(tasks, results)

    if simulations:
        continuation = continuation_section(run)
        sections["continuation"] = continuation
        if stage("label", label_pending(run)):
            sections["label"] = label_section(run, results, simulations, continuation)
            sections["primary"] = primary_section(run, sections["label"], continuation)
        frozen_done = stage("frozen", frozen_pending(run)) and stage("frozen", frozen_followups(run, results, truths))
        if frozen_done:
            sections["frozen"] = frozen_section(results, simulations)
        if stage("tracking", tracking_pending(run, sections.get("frozen"))) and frozen_done:
            sections["tracking"] = tracking_section(run, results, simulations, sections["frozen"], continuation)
            sections["predictions"] = predictions_table(run, results, sections.get("primary"), sections.get("label"))
            if "label" in sections:
                sections["label"]["catch_and_shoot"]["v1_covariates"] = covariate_adjusted_contrast(
                    inputs.shots, float(sections["label"]["conditional_ml"]["delta"]), results[("nuts", "tracking", "V1", "all", "full")]
                )
            held_out = sections["predictions"].dropna(subset=["episode_id"]).set_index("episode_id")["p_made"]
            continuation["validation_predictive"] = value_continuation.validate_predictive(data.shot_episodes, held_out)
        if stage("drive", drive_pending(run)) and stage("drive", drive_followups(run, results)):
            sections["drive"] = drive_section(run, results, simulations)
        if stage("pass", pass_pending(run)):
            sections["pass"] = pass_section(run, results, simulations)
        if stage("bias", bias_pending(run)) and stage("bias", bias_followups(run, results)):
            curves = mapping_curve_inputs(sections["label"], sections["primary"], continuation) if "primary" in sections else None
            sections["bias"] = bias_section(results, results.get(("map", "frozen", "all")), curves)
        sections["coherence"] = coherence(run, sections)
        sections["consistency"] = consistency(run, sections)
    frozen_at = simulations.get("frozen_at_unix_s")
    before = written_before(results, frozen_at)
    summary["preregistered"] = preregistration(
        config.preregistered_counts, bool(simulations.get("preregistered_counts", False)), config.preregistered_settings, before
    )
    summary["evidence_values"] = list(EVIDENCE)
    summary.update(sections)
    summary["runtime_s"] = time.perf_counter() - started
    result = jsonable(summary)
    write_text_atomic(run.output("summary"), json.dumps(result))
    result["summary_file"] = str(run.output("summary"))
    return result
