from __future__ import annotations

import hashlib
import io
import json
import multiprocessing
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpyro
import pandas as pd
from scipy.stats import norm

from advantage_race import closing_data, closing_model
from advantage_race.closing_data import (
    ASSIGNED_AT_CATCH,
    CLOSEST,
    COVARIATES,
    FRANKS,
    Standardisation,
    episode_table,
    fit_standardisation,
    gap_definition_evidence,
    to_arrays,
    trajectories,
)
from advantage_race.closing_model import (
    COVERAGE,
    HALF,
    PER_EPISODE_SITES,
    Check,
    ClosingArrays,
    ClosingFit,
    Diagnostics,
    ModelSpec,
    PriorScales,
    SamplerSettings,
    Shape,
    ShapeGrid,
    base_log_prior,
    chain_diagnostics,
    context_draws,
    diagnostics_pass,
    exponential_least_squares,
    fit_closing_model,
    global_samples,
    group_effects,
    held_out_log_score,
    interval,
    masked_mean,
    posterior_replicates,
    prior_scales,
    prior_sensitivity,
    stratum_of,
    thinned,
)
from advantage_race.episode_store import episodes_key, game_context, load_game_episodes
from advantage_race.episodes import build_game_episodes, fit_episode_parameters
from advantage_race.io_utils import write_bytes_atomic, write_text_atomic
from advantage_race.loaders import PARQUET_COMPRESSION, load_game_data
from advantage_race.paths import GamePaths
from advantage_race.smoothing import DEFAULT_PRED_ERROR_READING

CLOSING_VERSION = 3
OPENNESS_QUANTILES = (0.25, 0.5, 0.75)
LENGTH_STRATA_QUANTILES = (0.0, 0.25, 0.5, 0.75, 1.0)
ALTERNATIVE_GAPS = (ASSIGNED_AT_CATCH, FRANKS)
LOGO_GROUPS = ("game", "zone", "preceding")
REPORTED_QUANTITIES = ("half_life_s", "attractor_ft", "amplitude_ft", "initial_velocity_ft_s")
SMALL_ELPD_DIFFERENCE = 4.0
APPROACH_SPEED = "approach_speed_at_catch"
LEVEL_COLUMNS = {"game": "game_id", "zone": "zone", "preceding": "preceding_action"}
DRAWS_FORMAT = 1


@dataclass(frozen=True)
class GameTables:
    game_id: int
    episodes: pd.DataFrame
    panel: pd.DataFrame
    key: str


@dataclass(frozen=True)
class Prepared:
    table: pd.DataFrame
    rows: pd.DataFrame
    arrays: ClosingArrays
    standardisation: Standardisation


@dataclass(frozen=True)
class ClosingConfig:
    gap: str
    settings: SamplerSettings
    shapes: tuple[Shape, ...]
    logo_workers: int
    run_logo: bool
    run_sensitivity: bool


@dataclass(frozen=True)
class PosteriorDraws:
    fit: ClosingFit
    latents: dict[str, np.ndarray]
    latent_draw_index: np.ndarray
    episode_ids: tuple[str, ...]
    standardisation: Standardisation
    covariates: tuple[str, ...]


FitTask = tuple[Prepared, ModelSpec, SamplerSettings, bool, Path]
LogoTask = tuple[ClosingArrays, ClosingArrays, ModelSpec, SamplerSettings]
Pending = dict[tuple[str, object], tuple[Callable[..., dict[str, Any]], tuple[Any, ...], Path, tuple[Path, ...]]]


def model_name(spec: ModelSpec) -> str:
    parts = [spec.shape]
    if spec.structure != "full":
        parts.append(spec.structure)
    if spec.dropout != "shared":
        parts.append(spec.dropout)
    return "_".join(parts)


def source_files() -> tuple[Path, ...]:
    return (Path(closing_data.__file__), Path(closing_model.__file__), Path(__file__))


def code_digest() -> str:
    return hashlib.sha256(b"".join(path.read_bytes() for path in source_files())).hexdigest()[:16]


def load_games(cache_dir: Path, game_ids: Sequence[int], aliases: Mapping[int, int]) -> list[GameTables]:
    games = []
    for game_id in game_ids:
        paths = GamePaths(cache_dir, game_id)
        game_data = load_game_data(paths, aliases)
        result = load_game_episodes(paths, game_data, aliases)
        key = episodes_key(paths, game_data, DEFAULT_PRED_ERROR_READING)
        games.append(GameTables(game_id, result.episodes, result.panel, key))
    return games


def _digest(payload: object) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _logo_paths(cache_dir: Path, game: GameTables, games: Sequence[GameTables]) -> dict[str, Path]:
    others = sorted(other.key for other in games if other.game_id != game.game_id)
    key = _digest({"version": CLOSING_VERSION, "game": game.key, "others": others})
    directory = cache_dir / "closing" / "logo"
    return {name: directory / f"{game.game_id}_{name}_{key}.parquet" for name in ("episodes", "panel")}


def _write_parquet(table: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".part")
    table.to_parquet(partial, index=False, compression=PARQUET_COMPRESSION)
    partial.replace(destination)


def held_out_games(cache_dir: Path, games: Sequence[GameTables], aliases: Mapping[int, int]) -> dict[int, GameTables]:
    paths = {game.game_id: _logo_paths(cache_dir, game, games) for game in games}
    if all(path.is_file() for entry in paths.values() for path in entry.values()):
        return {
            game.game_id: GameTables(
                game.game_id, pd.read_parquet(paths[game.game_id]["episodes"]), pd.read_parquet(paths[game.game_id]["panel"]), game.key
            )
            for game in games
        }
    samples = {}
    for game in games:
        built = build_game_episodes(game_context(GamePaths(cache_dir, game.game_id), aliases=aliases))
        samples[game.game_id] = built.samples
    rebuilt: dict[int, GameTables] = {}
    for game in games:
        parameters = fit_episode_parameters([samples[other.game_id] for other in games if other.game_id != game.game_id])
        result = build_game_episodes(game_context(GamePaths(cache_dir, game.game_id), aliases=aliases), parameters)
        _write_parquet(result.episodes, paths[game.game_id]["episodes"])
        _write_parquet(result.panel, paths[game.game_id]["panel"])
        rebuilt[game.game_id] = GameTables(game.game_id, result.episodes, result.panel, game.key)
    return rebuilt


def concatenate(games: Sequence[GameTables]) -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.concat([game.episodes for game in games], ignore_index=True), pd.concat([game.panel for game in games], ignore_index=True)


def prepare(episodes: pd.DataFrame, panel: pd.DataFrame, gap: str, reference: Prepared | None = None) -> Prepared:
    rows = trajectories(episodes, panel, gap)
    measured = rows.groupby("episode_id")["gap"].apply(lambda values: bool(np.isfinite(values).any()))
    rows = rows[rows["episode_id"].map(measured)]
    table = episode_table(episodes, rows)
    standardisation = reference.standardisation if reference is not None else fit_standardisation(table)
    levels = reference.arrays.levels if reference is not None else None
    return Prepared(table, rows, to_arrays(table, rows, standardisation, levels), standardisation)


def _scalar_sites(fit: ClosingFit) -> list[str]:
    return [name for name, values in fit.samples.items() if values.ndim == 1]


def parameter_summary(fit: ClosingFit, coverage: float) -> dict[str, tuple[float, float, float]]:
    return {name: interval(fit.samples[name], coverage) for name in _scalar_sites(fit)}


def variance_components(fit: ClosingFit, coverage: float) -> pd.DataFrame:
    rows = []
    for target in fit.spec.targets:
        levels = (*fit.spec.target_groups(target), "episode") if f"{target}_episode_sd" in fit.samples else fit.spec.target_groups(target)
        for group in levels:
            low, mid, high = interval(fit.samples[f"{target}_{group}_sd"], coverage)
            rows.append({"target": target, "level": group, "sd_low": low, "sd_median": mid, "sd_high": high})
    return pd.DataFrame(rows)


def _grid(fit: ClosingFit) -> np.ndarray:
    return fit.step_s * np.arange(fit.n_rows)


def _context_row(fit: ClosingFit, groups: Mapping[str, int], openness: float, coverage: float) -> dict[str, float]:
    draws = context_draws(fit, groups, openness, _grid(fit))
    row: dict[str, float] = {
        "start_gap_ft": fit.priors.gap_center + openness * fit.priors.gap_scale,
        "amplitude_positive_probability": float(np.mean(draws["amplitude_ft"] > 0)),
        "half_life_defined_probability": float(np.mean(np.isfinite(draws["half_life_s"]))),
    }
    for name, values in draws.items():
        low, mid, high = interval(values, coverage)
        row.update({f"{name}_low": low, f"{name}_median": mid, f"{name}_high": high})
        row.update({f"{name}_{key}": value for key, value in chain_diagnostics(values, fit.n_chains).items()})
    return row


def typical_context(fit: ClosingFit, coverage: float) -> dict[str, float]:
    return _context_row(fit, {}, 0.0, coverage)


def derived_diagnostics_pass(row: Mapping[str, float]) -> bool:
    names = [name for name in REPORTED_QUANTITIES if f"{name}_rhat" in row]
    return all(diagnostics_pass({key: row[f"{name}_{key}"] for key in ("rhat", "ess_bulk", "ess_tail")}) for name in names)


def openness_points(prepared: Prepared, fit: ClosingFit) -> dict[float, float]:
    first = prepared.table["first_gap"].dropna()
    return {quantile: float((first.quantile(quantile) - fit.priors.gap_center) / fit.priors.gap_scale) for quantile in OPENNESS_QUANTILES}


def court_map(fit: ClosingFit, prepared: Prepared, coverage: float) -> pd.DataFrame:
    counts = prepared.table["zone"].value_counts()
    rows = []
    for level, zone in enumerate(fit.levels["zone"]):
        for quantile, openness in openness_points(prepared, fit).items():
            row = {"zone": zone, "n_episodes": int(counts.get(zone, 0)), "openness_quantile": quantile}
            row.update(_context_row(fit, {"zone": level}, openness, coverage))
            rows.append(row)
    return pd.DataFrame(rows)


def preceding_table(fit: ClosingFit, prepared: Prepared, coverage: float) -> pd.DataFrame:
    counts = prepared.table["preceding_action"].value_counts()
    rows = []
    for level, action in enumerate(fit.levels["preceding"]):
        row = {"preceding_action": action, "n_episodes": int(counts.get(action, 0))}
        row.update(_context_row(fit, {"preceding": level}, 0.0, coverage))
        rows.append(row)
    return pd.DataFrame(rows)


def group_effect_table(fit: ClosingFit, prepared: Prepared, coverage: float) -> pd.DataFrame:
    samples = group_effects(fit)
    rows = []
    for target in fit.spec.targets:
        for group in fit.spec.target_groups(target):
            counts = prepared.table[LEVEL_COLUMNS[group]].value_counts()
            effects = samples[f"{target}_{group}_effect"]
            for level, name in enumerate(fit.levels[group]):
                values = np.exp(effects[:, level]) if target == "log_tau" else effects[:, level]
                low, mid, high = interval(values, coverage)
                rows.append(
                    {
                        "target": target,
                        "scale": "time_constant_ratio" if target == "log_tau" else "shift",
                        "group": group,
                        "level": name,
                        "n_episodes": int(counts.get(name, 0)),
                        "low": low,
                        "median": mid,
                        "high": high,
                        "excludes_null": bool(low > 1 or high < 1) if target == "log_tau" else bool(low > 0 or high < 0),
                    }
                )
    return pd.DataFrame(rows)


def covariate_effects(fit: ClosingFit, coverage: float) -> pd.DataFrame:
    velocity = {COVARIATES[column]: position for position, column in enumerate(fit.spec.velocity_columns(fit.samples["b_beta"].shape[1]))}
    rows = []
    for position, name in enumerate(COVARIATES):
        row: dict[str, object] = {"covariate": name}
        effects = {
            "half_life_ratio": np.exp(fit.samples["log_tau_beta"][:, position]),
            "attractor_shift_ft": fit.samples["c_beta"][:, position],
            "start_shift_ft": fit.samples["b_beta"][:, position],
            "hazard_log_odds": fit.samples["hazard_beta"][:, position],
        }
        if "v_beta" in fit.samples and name in velocity:
            effects["initial_velocity_shift_ft_s"] = fit.samples["v_beta"][:, velocity[name]]
        for label, values in effects.items():
            low, mid, high = interval(values, coverage)
            row.update({f"{label}_low": low, f"{label}_median": mid, f"{label}_high": high})
        rows.append(row)
    return pd.DataFrame(rows)


def velocity_per_approach_speed(fit: ClosingFit, standardisation: Standardisation, coverage: float) -> tuple[float, float, float] | None:
    if "v_beta" not in fit.samples:
        return None
    columns = fit.spec.velocity_columns(fit.samples["b_beta"].shape[1])
    column = COVARIATES.index(APPROACH_SPEED)
    if column not in columns:
        return None
    return interval(fit.samples["v_beta"][:, columns.index(column)] / standardisation.scales[APPROACH_SPEED], coverage)


def damping_ratio(fit: ClosingFit, coverage: float) -> tuple[float, float, float] | None:
    if "log_damping" not in fit.samples:
        return None
    return interval(np.exp(fit.samples["log_damping"]), coverage)


def _half_life_from_tau(tau: float) -> float:
    return tau * float(np.log(2))


def observed_change(arrays: ClosingArrays) -> np.ndarray:
    return np.where(arrays.observed, arrays.gap - arrays.gap[:, :1], np.nan)


def replicate_draws(fit: ClosingFit) -> int:
    return max(1, int(np.floor(fit.diagnostics.min_ess_bulk)))


def length_edges(arrays: ClosingArrays) -> np.ndarray:
    edges = np.unique(np.quantile(arrays.at_risk.sum(axis=1), LENGTH_STRATA_QUANTILES))
    edges[0] = 0
    return edges


def pattern_strata(pattern: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for stratum, cells in pattern.groupby("stratum", sort=False):
        above = cells["observed_change_ft"] > cells["replicate_high"]
        below = cells["observed_change_ft"] < cells["replicate_low"]
        excess = np.maximum(cells["observed_change_ft"] - cells["replicate_high"], cells["replicate_low"] - cells["observed_change_ft"])
        worst = excess.idxmax()
        rows.append(
            {
                "stratum": stratum,
                "cells": len(cells),
                "inside": int(cells["inside"].sum()),
                "observed_above_interval": int(above.sum()),
                "observed_below_interval": int(below.sum()),
                "worst_time_s": float(cells.loc[worst, "time_s"]),
                "worst_observed_ft": float(cells.loc[worst, "observed_change_ft"]),
                "worst_replicate_low": float(cells.loc[worst, "replicate_low"]),
                "worst_replicate_high": float(cells.loc[worst, "replicate_high"]),
                "worst_excess_ft": float(max(excess.max(), 0.0)),
            }
        )
    return pd.DataFrame(rows)


def dropout_analysis(fit: ClosingFit, prepared: Prepared, coverage: float, seed: int) -> dict[str, Any]:
    arrays = prepared.arrays
    change = observed_change(arrays)
    counts = arrays.observed.sum(axis=0)
    naive_curve = masked_mean(np.nan_to_num(change), arrays.observed, 0)
    naive = exponential_least_squares(arrays.time_s, naive_curve, counts.astype(float))
    lengths = arrays.at_risk.sum(axis=1)
    edges = length_edges(arrays)
    replicates = posterior_replicates(fit, arrays, arrays.n_rows, seed, edges, replicate_draws(fit))
    strata = stratum_of(lengths, edges)
    pattern_rows = []
    for stratum in range(len(edges) - 1):
        members = strata == stratum
        observed_mean = masked_mean(np.nan_to_num(change[members]), arrays.observed[members], 0)
        for row in np.flatnonzero(np.isfinite(observed_mean))[1:]:
            low, mid, high = interval(replicates.stratum_change[:, stratum, row], coverage)
            pattern_rows.append(
                {
                    "stratum": f"({edges[stratum]:g}, {edges[stratum + 1]:g}] rows",
                    "time_s": float(arrays.time_s[row]),
                    "n_episodes": int(arrays.observed[members, row].sum()),
                    "observed_change_ft": float(observed_mean[row]),
                    "replicate_low": low,
                    "replicate_median": mid,
                    "replicate_high": high,
                    "inside": bool(low <= observed_mean[row] <= high),
                }
            )
    pattern = pd.DataFrame(pattern_rows)
    early = pattern["time_s"] <= arrays.time_s[int(np.median(lengths)) - 1]
    naive_fits = [
        exponential_least_squares(arrays.time_s, curve, weights)
        for curve, weights in zip(replicates.naive_change, replicates.at_risk_count, strict=True)
    ]
    truth_fits = [exponential_least_squares(arrays.time_s, curve) for curve in replicates.immortal_change]
    usable = np.array([naive.converged and truth.converged for naive, truth in zip(naive_fits, truth_fits, strict=True)])
    amplitude_ratio = np.array([naive.amplitude / truth.amplitude for naive, truth in zip(naive_fits, truth_fits, strict=True)])
    tau_ratio = np.array([naive.tau / truth.tau for naive, truth in zip(naive_fits, truth_fits, strict=True)])
    survival_low, survival_mid, survival_high = (
        np.quantile(replicates.at_risk_count / arrays.n_episodes, quantile, axis=0)
        for quantile in ((1 - coverage) / 2, HALF, (1 + coverage) / 2)
    )
    observed_survival = arrays.at_risk.sum(axis=0) / arrays.n_episodes
    survival_inside = (observed_survival >= survival_low) & (observed_survival <= survival_high)
    return {
        "replicate_draws": int(replicates.lengths.shape[0]),
        "naive_observed": {
            "amplitude_ft": naive.amplitude,
            "tau_s": naive.tau,
            "half_life_s": _half_life_from_tau(naive.tau),
            "converged": naive.converged,
        },
        "immortal_population": {
            "amplitude_ft": interval(np.array([truth.amplitude for truth in truth_fits])[usable], coverage),
            "half_life_s": interval(np.array([_half_life_from_tau(truth.tau) for truth in truth_fits])[usable], coverage),
        },
        "naive_over_truth_in_replicates": {
            "amplitude_ratio": interval(amplitude_ratio[usable], coverage),
            "tau_ratio": interval(tau_ratio[usable], coverage),
            "failed_fits": int((~usable).sum()),
        },
        "pattern_mixture_inside_share": float(pattern["inside"].mean()),
        "pattern_mixture_inside_share_to_median_length": float(pattern.loc[early, "inside"].mean()),
        "pattern_mixture": pattern,
        "pattern_strata": pattern_strata(pattern),
        "survival_inside_share": float(np.mean(survival_inside[observed_survival > 0])),
        "survival": pd.DataFrame(
            {
                "time_s": arrays.time_s,
                "observed": observed_survival,
                "replicate_low": survival_low,
                "replicate_median": survival_mid,
                "replicate_high": survival_high,
            }
        ),
        "length_edges": edges.tolist(),
    }


def sensitivity_to_priors(fit: ClosingFit, n_covariates: int) -> dict[str, dict[str, float]]:
    draws = context_draws(fit, {}, 0.0, _grid(fit))
    quantities = {name: values for name, values in draws.items() if name in REPORTED_QUANTITIES}
    for name in ("hazard_gap", "drift_sd", "log_tau_openness", "c_openness", "log_damping"):
        if name in fit.samples:
            quantities[name] = fit.samples[name]
    return prior_sensitivity(base_log_prior(fit, n_covariates), quantities)


def posterior_correlations(fit: ClosingFit) -> dict[str, float]:
    pairs = [("drift_sd", "log_tau_episode_sd"), ("drift_sd", "c_episode_sd")]
    if "v_zone_sd" in fit.samples:
        pairs.append(("drift_sd", "v_zone_sd"))
    if "log_damping" in fit.samples:
        pairs.extend([("log_damping", "log_tau_intercept"), ("log_damping", "v_intercept")])
    return {f"{left}~{right}": float(np.corrcoef(fit.samples[left], fit.samples[right])[0, 1]) for left, right in pairs}


def decision_gap_reliability(fit: ClosingFit, prepared: Prepared) -> dict[str, float]:
    arrays = prepared.arrays
    drift = float(np.median(fit.samples["drift_sd"]))
    variance = np.zeros(arrays.n_episodes)
    filtered = np.zeros(arrays.gap.shape)
    for row in range(arrays.n_rows):
        total = variance + np.square(arrays.sigma[:, row])
        gain = np.where(arrays.observed[:, row], variance / total, 0.0)
        variance = variance * (1 - gain)
        filtered[:, row] = variance
        variance = variance + drift**2 * arrays.step_s
    cells = arrays.at_risk & arrays.observed
    gap_variance = float(np.var(arrays.gap[cells]))
    deviation_error = float(np.mean(filtered[cells]))
    measurement_error = float(np.mean(np.square(arrays.sigma[cells])))
    return {
        "observed_gap_variance": gap_variance,
        "mean_measurement_variance": measurement_error,
        "reliability_observed_gap": 1 - measurement_error / gap_variance,
        "mean_filtered_deviation_variance_without_velocity": deviation_error,
        "reliability_filtered_deviation_without_velocity": 1 - deviation_error / gap_variance,
    }


def fit_summary(fit: ClosingFit, prepared: Prepared) -> dict[str, Any]:
    typical = typical_context(fit, COVERAGE)
    return {
        "spec": asdict(fit.spec),
        "priors": asdict(fit.priors),
        "diagnostics": {
            **asdict(fit.diagnostics),
            "passed": fit.diagnostics.passed,
            "ess_bulk_per_second": fit.diagnostics.ess_bulk_per_second,
        },
        "derived_diagnostics_passed": derived_diagnostics_pass(typical),
        "parameters": parameter_summary(fit, COVERAGE),
        "typical": typical,
        "velocity_per_approach_speed": velocity_per_approach_speed(fit, prepared.standardisation, COVERAGE),
        "damping_ratio": damping_ratio(fit, COVERAGE),
        "n_episodes": prepared.arrays.n_episodes,
        "n_observations": int(prepared.arrays.observed.sum()),
    }


def detailed_summary(fit: ClosingFit, prepared: Prepared, seed: int) -> dict[str, Any]:
    summary = fit_summary(fit, prepared)
    summary["court_map"] = court_map(fit, prepared, COVERAGE)
    summary["dropout"] = dropout_analysis(fit, prepared, COVERAGE, seed)
    summary["variance_components"] = variance_components(fit, COVERAGE)
    summary["group_effects"] = group_effect_table(fit, prepared, COVERAGE)
    summary["preceding_action"] = preceding_table(fit, prepared, COVERAGE)
    summary["covariate_effects"] = covariate_effects(fit, COVERAGE)
    summary["openness_points"] = openness_points(prepared, fit)
    summary["prior_sensitivity"] = sensitivity_to_priors(fit, prepared.arrays.covariates.shape[1])
    summary["posterior_correlations"] = posterior_correlations(fit)
    summary["decision_gap_reliability"] = decision_gap_reliability(fit, prepared)
    summary["new_game_typical"] = new_game_context(fit, COVERAGE)
    summary["court_map_derived_diagnostics_passed"] = bool(
        all(derived_diagnostics_pass(row) for row in summary["court_map"].to_dict(orient="records"))
    )
    return summary


def new_game_context(fit: ClosingFit, coverage: float) -> dict[str, float]:
    unseen = len(fit.levels["game"])
    return _context_row(fit, {"game": unseen}, 0.0, coverage)


def _draws_metadata(fit: ClosingFit, prepared: Prepared) -> dict[str, Any]:
    return _jsonable(
        {
            "format": DRAWS_FORMAT,
            "spec": asdict(fit.spec),
            "priors": asdict(fit.priors),
            "diagnostics": asdict(fit.diagnostics),
            "levels": {name: list(values) for name, values in fit.levels.items()},
            "step_s": fit.step_s,
            "n_rows": fit.n_rows,
            "n_chains": fit.n_chains,
            "standardisation": asdict(prepared.standardisation),
            "covariates": list(COVARIATES),
        }
    )


def write_posterior_draws(destination: Path, fit: ClosingFit, prepared: Prepared) -> None:
    indices = thinned(fit, replicate_draws(fit))
    arrays: dict[str, np.ndarray] = {f"global/{name}": values.astype(np.float32) for name, values in global_samples(fit).items()}
    arrays.update({f"latent/{name}": fit.samples[name][indices].astype(np.float32) for name in PER_EPISODE_SITES})
    arrays["latent_draw_index"] = indices.astype(np.int64)
    arrays["episode_id"] = np.array(prepared.table["episode_id"].astype(str).tolist(), dtype=str)
    arrays["shape_grid_s"] = np.asarray(fit.shape_grid.times_s, dtype=np.float64)
    arrays["metadata"] = np.array(json.dumps(_draws_metadata(fit, prepared), default=str))
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    write_bytes_atomic(destination, buffer.getvalue())


def _spec_from(payload: Mapping[str, Any]) -> ModelSpec:
    return ModelSpec(
        shape=payload["shape"],
        dropout=payload["dropout"],
        structure=payload["structure"],
        groups=tuple(payload["groups"]),
        centred_groups=tuple(tuple(pair) for pair in payload["centred_groups"]),
    )


def _diagnostics_from(payload: Mapping[str, Any]) -> Diagnostics:
    return Diagnostics(
        **{
            **payload,
            "chain_potential_energy": tuple(payload["chain_potential_energy"]),
            "history": tuple(Check(**check) for check in payload["history"]),
        }
    )


def read_posterior_draws(source: Path) -> PosteriorDraws:
    with np.load(source, allow_pickle=False) as stored:
        content = {name: stored[name] for name in stored.files}
    metadata = json.loads(str(content["metadata"]))
    samples = {name.removeprefix("global/"): values for name, values in content.items() if name.startswith("global/")}
    fit = ClosingFit(
        spec=_spec_from(metadata["spec"]),
        priors=PriorScales(**metadata["priors"]),
        samples=samples,
        diagnostics=_diagnostics_from(metadata["diagnostics"]),
        levels={name: tuple(values) for name, values in metadata["levels"].items()},
        step_s=metadata["step_s"],
        n_rows=metadata["n_rows"],
        n_chains=metadata["n_chains"],
        shape_grid=ShapeGrid(content["shape_grid_s"]),
    )
    return PosteriorDraws(
        fit=fit,
        latents={name.removeprefix("latent/"): values for name, values in content.items() if name.startswith("latent/")},
        latent_draw_index=content["latent_draw_index"],
        episode_ids=tuple(str(value) for value in content["episode_id"]),
        standardisation=Standardisation(**metadata["standardisation"]),
        covariates=tuple(metadata["covariates"]),
    )


def _initialise_worker(chains: int) -> None:
    numpyro.set_host_device_count(chains)


def _fit_task(task: FitTask) -> dict[str, Any]:
    prepared, spec, settings, detailed, draws = task
    fit = fit_closing_model(prepared.arrays, spec, settings)
    write_posterior_draws(draws, fit, prepared)
    summary = detailed_summary(fit, prepared, settings.seed) if detailed else fit_summary(fit, prepared)
    return _jsonable(summary)


def _logo_task(task: LogoTask, key: tuple[int, str]) -> dict[str, Any]:
    training, testing, spec, settings = task
    fit = fit_closing_model(training, spec, settings)
    score = held_out_log_score(fit, testing, settings.seed)
    return _jsonable(logo_row(key, score.log_density, score.mcse, fit.diagnostics))


def logo_spec(spec: ModelSpec) -> ModelSpec:
    return replace(spec, groups=LOGO_GROUPS)


def logo_task_table(
    games: Sequence[GameTables], held_out: Mapping[int, GameTables], config: ClosingConfig, specs: Sequence[ModelSpec]
) -> dict[tuple[int, str], LogoTask]:
    tasks = {}
    for game in games:
        training = prepare(*concatenate([other for other in games if other.game_id != game.game_id]), config.gap)
        target = held_out[game.game_id]
        testing = prepare(target.episodes, target.panel, config.gap, training)
        for spec in specs:
            tasks[(game.game_id, model_name(spec))] = (training.arrays, testing.arrays, logo_spec(spec), config.settings)
    return tasks


def logo_row(key: tuple[int, str], per_episode: np.ndarray, mcse: np.ndarray, diagnostics: Diagnostics) -> dict[str, Any]:
    return {
        "game_id": key[0],
        "model": key[1],
        "elpd": float(per_episode.sum()),
        "elpd_mcse": float(np.sqrt(np.sum(np.square(mcse)))),
        "n_episodes": int(len(per_episode)),
        "elpd_per_episode_sd": float(np.std(per_episode, ddof=1)),
        "diagnostics_passed": diagnostics.passed,
        **{f"diagnostic_{name}": value for name, value in asdict(diagnostics).items()},
    }


def logo_summary(scores: pd.DataFrame) -> pd.DataFrame:
    table = scores.pivot_table(index="game_id", columns="model", values="elpd")
    mcse = scores.pivot_table(index="game_id", columns="model", values="elpd_mcse")
    converged = scores.pivot_table(index="game_id", columns="model", values="diagnostics_passed", aggfunc="all")
    best = table.sum().idxmax()
    n_games = len(table)
    rows = []
    for model in table.columns:
        difference = table[model] - table[best]
        rows.append(
            {
                "model": model,
                "elpd": float(table[model].sum()),
                "elpd_mcse": float(np.sqrt(np.sum(np.square(mcse[model])))),
                "elpd_difference": float(difference.sum()),
                "difference_se": float(np.sqrt(n_games * difference.var(ddof=1))) if model != best else 0.0,
                "games_better_than_best": int((difference > 0).sum()),
                "folds_converged": int(converged[model].sum()),
                "folds": int(converged[model].count()),
            }
        )
    return pd.DataFrame(rows).sort_values("elpd", ascending=False)


def paired_difference(scores: pd.DataFrame, model: str, reference: str) -> dict[str, float]:
    table = scores.pivot_table(index="game_id", columns="model", values="elpd")
    difference = table[model] - table[reference]
    return {
        "model": model,
        "reference": reference,
        "difference": float(difference.sum()),
        "se": float(np.sqrt(len(difference) * difference.var(ddof=1))),
        "games_better": int((difference > 0).sum()),
        "games": int(len(difference)),
        "min_game_difference": float(difference.min()),
        "max_game_difference": float(difference.max()),
    }


def _fit_converged(item: Mapping[str, Any]) -> bool:
    return bool(item["diagnostics"]["passed"] and item["derived_diagnostics_passed"])


def _folds_converged(summary: pd.DataFrame | None, model: str) -> bool:
    if summary is None:
        return True
    table = summary.set_index("model")
    return bool(model in table.index and table.loc[model, "folds_converged"] == table.loc[model, "folds"])


def select_primary(summary: pd.DataFrame | None, full_fits: Mapping[str, Mapping[str, Any]], shapes: Sequence[str]) -> dict[str, Any]:
    converged = [shape for shape in shapes if _fit_converged(full_fits[shape])]
    if summary is None:
        candidates = converged or list(shapes)
        return {"model": candidates[0], "rule": "first converged shape (no leave-one-game-out run)", "eligible": converged}
    table = summary.set_index("model")
    eligible = [shape for shape in converged if _folds_converged(summary, shape)]
    pool = eligible or [shape for shape in shapes if shape in table.index]
    chosen = max(pool, key=lambda shape: table.loc[shape, "elpd"])
    return {
        "model": chosen,
        "rule": "highest leave-one-game-out elpd among shapes whose every fit converged",
        "eligible": eligible,
        "rule_satisfied": bool(eligible),
        "best_by_elpd": str(table["elpd"].idxmax()),
    }


def select_structure(
    scores: pd.DataFrame | None, logo: pd.DataFrame | None, full_fits: Mapping[str, Mapping[str, Any]], shape: str
) -> dict[str, Any]:
    full_name = model_name(ModelSpec(shape=shape))
    reduced_name = model_name(ModelSpec(shape=shape, structure="reduced"))
    full_ok = _fit_converged(full_fits[full_name]) and _folds_converged(logo, full_name)
    reduced_ok = _fit_converged(full_fits[reduced_name]) and _folds_converged(logo, reduced_name)
    threshold = float(norm.ppf(1 - (1 - COVERAGE) / 2))
    selection: dict[str, Any] = {
        "full_converged": full_ok,
        "reduced_converged": reduced_ok,
        "small_difference": SMALL_ELPD_DIFFERENCE,
        "se_multiplier": threshold,
    }
    if scores is None:
        chosen = "reduced" if reduced_ok and not full_ok else "full"
        return {**selection, "structure": chosen, "rule": "no leave-one-game-out run: full unless only the reduced fit converged"}
    comparison = paired_difference(scores, reduced_name, full_name)
    better = comparison["difference"] > SMALL_ELPD_DIFFERENCE and comparison["difference"] > threshold * comparison["se"]
    if full_ok and reduced_ok:
        chosen = "reduced" if better else "full"
    else:
        chosen = "reduced" if reduced_ok and not full_ok else "full"
    return {
        **selection,
        "structure": chosen,
        "comparison": comparison,
        "reduced_clearly_better": bool(better),
        "rule": "full unless the reduced specification converges and beats it out of sample by more than 4 and by more than z_0.975 se, "
        "or only the reduced specification converges",
    }


def measurement_band(median_sigma: float, coverage: float) -> float:
    return float(np.sqrt(2) * norm.ppf(1 - (1 - coverage) / 2) * median_sigma)


def gate_verdict(primary: Mapping[str, Any], median_sigma: float, logo_converged: bool | None) -> dict[str, Any]:
    typical = primary["typical"]
    band = measurement_band(median_sigma, COVERAGE)
    checks = {
        "primary_converged": bool(primary["diagnostics"]["passed"]),
        "reported_quantities_converged": bool(primary["derived_diagnostics_passed"]),
        "amplitude_lower_bound_exceeds_measurement_band": bool(typical["amplitude_ft_low"] > band),
    }
    if logo_converged is not None:
        checks["leave_one_game_out_fits_converged"] = logo_converged
    return {"checks": checks, "passed": all(checks.values()), "median_measurement_sd_ft": median_sigma, "measurement_band_ft": band}


def _jsonable(value: Any) -> Any:
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def fit_identity(games: Sequence[GameTables], config: ClosingConfig) -> dict[str, Any]:
    return {
        "version": CLOSING_VERSION,
        "code": code_digest(),
        "games": [game.key for game in games],
        "gap": config.gap,
        "settings": asdict(config.settings),
    }


def run_identity(games: Sequence[GameTables], config: ClosingConfig) -> dict[str, Any]:
    return {
        **fit_identity(games, config),
        "shapes": list(config.shapes),
        "run_logo": config.run_logo,
        "run_sensitivity": config.run_sensitivity,
    }


def summary_path(cache_dir: Path, games: Sequence[GameTables], config: ClosingConfig) -> Path:
    return cache_dir / "closing" / f"closing_curve_{config.gap}_{_digest(run_identity(games, config))}.json"


def _task_identity(games: Sequence[GameTables], config: ClosingConfig, kind: str, key: object, spec: ModelSpec) -> str:
    return _digest({**fit_identity(games, config), "kind": kind, "key": key, "spec": asdict(spec)})


def checkpoint_path(cache_dir: Path, games: Sequence[GameTables], config: ClosingConfig, kind: str, key: object, spec: ModelSpec) -> Path:
    return cache_dir / "closing" / "tasks" / f"{kind}_{_task_identity(games, config, kind, key, spec)}.json"


def draws_path(cache_dir: Path, games: Sequence[GameTables], config: ClosingConfig, key: str, spec: ModelSpec) -> Path:
    return cache_dir / "closing" / "draws" / f"{key}_{_task_identity(games, config, 'fit', key, spec)}.npz"


def _run_tasks(pending: Pending, config: ClosingConfig, progress: Callable[[str], None]) -> dict[tuple[str, object], dict[str, Any]]:
    results: dict[tuple[str, object], dict[str, Any]] = {}
    to_run = {}
    for label, (function, arguments, path, outputs) in pending.items():
        if path.is_file() and all(output.is_file() for output in outputs):
            results[label] = json.loads(path.read_text())
        else:
            to_run[label] = (function, arguments, path)
    progress(f"tasks: {len(results)} cached, {len(to_run)} to run")
    if not to_run:
        return results
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        config.logo_workers, mp_context=context, initializer=_initialise_worker, initargs=(config.settings.chains,)
    ) as pool:
        futures: dict[Future[dict[str, Any]], tuple[str, object]] = {
            pool.submit(function, *arguments): label for label, (function, arguments, _) in to_run.items()
        }
        for future in as_completed(futures):
            label = futures[future]
            results[label] = future.result()
            write_text_atomic(to_run[label][2], json.dumps(results[label], default=str))
            progress(_progress_line(label, results[label]))
    return results


def _progress_line(label: tuple[str, object], item: Mapping[str, Any]) -> str:
    if label[0] == "fit":
        diagnostics = item["diagnostics"]
        return (
            f"fit {label[1]}: outcome={diagnostics['outcome']} rhat={diagnostics['max_rhat']:.4f} "
            f"ess_bulk={diagnostics['min_ess_bulk']:.0f} ess_tail={diagnostics['min_ess_tail']:.0f} div={diagnostics['divergences']} "
            f"draws/chain={diagnostics['draws_per_chain']} target={diagnostics['target_accept']} checks={len(diagnostics['history'])} "
            f"runtime_s={diagnostics['runtime_s']:.0f}"
        )
    return (
        f"logo game={item['game_id']} model={item['model']} elpd={item['elpd']:.1f} outcome={item['diagnostic_outcome']} "
        f"rhat={item['diagnostic_max_rhat']:.3f} ess={item['diagnostic_min_ess_bulk']:.0f} "
        f"draws/chain={item['diagnostic_draws_per_chain']} "
        f"checks={len(item['diagnostic_history'])} runtime_s={item['diagnostic_runtime_s']:.0f}"
    )


@dataclass(frozen=True)
class _Run:
    cache_dir: Path
    games: Sequence[GameTables]
    config: ClosingConfig
    held_out: Mapping[int, GameTables]

    def fit(self, prepared: Prepared, spec: ModelSpec, label: str, detailed: bool) -> Pending:
        checkpoint = checkpoint_path(self.cache_dir, self.games, self.config, "fit", label, spec)
        draws = draws_path(self.cache_dir, self.games, self.config, label, spec)
        task: FitTask = (prepared, spec, self.config.settings, detailed, draws)
        return {("fit", label): (_fit_task, (task,), checkpoint, (draws,))}

    def logo(self, specs: Sequence[ModelSpec]) -> Pending:
        if not self.config.run_logo:
            return {}
        pending: Pending = {}
        for key, logo_task in logo_task_table(self.games, self.held_out, self.config, specs).items():
            checkpoint = checkpoint_path(self.cache_dir, self.games, self.config, "logo", list(key), logo_task[2])
            pending[("logo", key)] = (_logo_task, (logo_task, key), checkpoint, ())
        return pending

    def draws_file(self, spec: ModelSpec, label: str) -> str:
        return str(draws_path(self.cache_dir, self.games, self.config, label, spec).relative_to(self.cache_dir))


def _fits(results: Mapping[tuple[str, object], dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(label[1]): item for label, item in results.items() if label[0] == "fit"}


def _scores(results: Mapping[tuple[str, object], dict[str, Any]]) -> pd.DataFrame | None:
    rows = [item for label, item in results.items() if label[0] == "logo"]
    return pd.DataFrame(rows).sort_values(["game_id", "model"]).reset_index(drop=True) if rows else None


def protocol_summary(fits: Mapping[str, Mapping[str, Any]], scores: pd.DataFrame | None) -> dict[str, Any]:
    entries = [{"fit": f"full {name}", **item["diagnostics"]} for name, item in fits.items()]
    if scores is not None:
        for row in scores.to_dict(orient="records"):
            entries.append(
                {
                    "fit": f"held-out {row['game_id']} {row['model']}",
                    **{key.removeprefix("diagnostic_"): value for key, value in row.items() if key.startswith("diagnostic_")},
                }
            )
    table = pd.DataFrame(
        [
            {
                "fit": entry["fit"],
                "outcome": entry["outcome"],
                "seed": entry["seed"],
                "max_draws": entry["max_draws"],
                "target_accept": entry["target_accept"],
                "draws_per_chain": entry["draws_per_chain"],
                "max_rhat": entry["max_rhat"],
                "min_ess_bulk": entry["min_ess_bulk"],
                "min_ess_tail": entry["min_ess_tail"],
                "divergences": entry["divergences"],
                "checks": len(entry["history"]),
                "extensions": sum(check["action"] == "extend" for check in entry["history"]),
                "restarts": sum(check["action"] == "raise_target" for check in entry["history"]),
                "runtime_s": entry["runtime_s"],
                "history": entry["history"],
            }
            for entry in entries
        ]
    )
    return {
        "fits": int(len(table)),
        "accepted": int((table["outcome"] == "accept").sum()),
        "failed": int((table["outcome"] != "accept").sum()),
        "extended": int((table["extensions"] > 0).sum()),
        "restarted": int((table["restarts"] > 0).sum()),
        "table": table,
    }


def closing_curve(
    cache_dir: Path,
    games: Sequence[GameTables],
    aliases: Mapping[int, int],
    config: ClosingConfig,
    progress: Callable[[str], None],
) -> dict[str, Any]:
    destination = summary_path(cache_dir, games, config)
    if destination.is_file():
        return json.loads(destination.read_text())
    started = time.perf_counter()
    episodes, panel = concatenate(games)
    prepared = {config.gap: prepare(episodes, panel, config.gap)}
    primary_prepared = prepared[config.gap]
    arrays = primary_prepared.arrays
    progress(f"data: episodes={arrays.n_episodes} observations={int(arrays.observed.sum())} decisions={int(arrays.event.sum())}")
    run = _Run(cache_dir, games, config, held_out_games(cache_dir, games, aliases) if config.run_logo else {})
    shape_specs = [ModelSpec(shape=shape) for shape in config.shapes]
    stage_one: Pending = {}
    for spec in shape_specs:
        stage_one.update(run.fit(primary_prepared, spec, model_name(spec), True))
    stage_one.update(run.logo(shape_specs))
    progress("stage 1: every family, full specification")
    results = _run_tasks(stage_one, config, progress)
    shape_scores = _scores(results)
    shape_logo = logo_summary(shape_scores) if shape_scores is not None else None
    selection = select_primary(shape_logo, _fits(results), list(config.shapes))
    progress(f"selected family: {selection}")
    reduced_spec = ModelSpec(shape=selection["model"], structure="reduced")
    stage_structure = run.fit(primary_prepared, reduced_spec, model_name(reduced_spec), True)
    stage_structure.update(run.logo([reduced_spec]))
    progress("stage 2: reduced specification of the selected family")
    results.update(_run_tasks(stage_structure, config, progress))
    scores = _scores(results)
    logo = logo_summary(scores) if scores is not None else None
    structure = select_structure(scores, logo, _fits(results), selection["model"])
    progress(f"selected specification: {structure}")
    primary_spec = ModelSpec(shape=selection["model"], structure=structure["structure"])
    alternative_spec = replace(primary_spec, structure="reduced" if primary_spec.structure == "full" else "full")
    stage_three: Pending = {}
    if config.run_sensitivity:
        mar_spec = replace(primary_spec, dropout="mar")
        stage_three.update(run.fit(primary_prepared, mar_spec, model_name(mar_spec), False))
        stage_three.update(run.logo([mar_spec]))
        for gap in (CLOSEST, *ALTERNATIVE_GAPS):
            if gap != config.gap:
                prepared[gap] = prepare(episodes, panel, gap)
                stage_three.update(run.fit(prepared[gap], primary_spec, f"gap_{gap}_{model_name(primary_spec)}", False))
    progress("stage 3: sensitivity fits of the primary")
    results.update(_run_tasks(stage_three, config, progress))
    fits = _fits(results)
    scores = _scores(results)
    primary_name = model_name(primary_spec)
    primary = fits[primary_name]
    labels = {*(model_name(spec) for spec in shape_specs), model_name(reduced_spec)}
    summary: dict[str, Any] = {
        "version": CLOSING_VERSION,
        "code": code_digest(),
        "gap": config.gap,
        "config": asdict(config),
        "coverage": COVERAGE,
        "data": {
            "episodes": arrays.n_episodes,
            "observations": int(arrays.observed.sum()),
            "decisions": int(arrays.event.sum()),
            "censored": int(arrays.n_episodes - arrays.event.sum()),
            "dead_ball_censored": int(primary_prepared.rows.groupby("episode_id")["dead_ball_censored"].first().sum()),
            "max_rows": int(arrays.n_rows),
            "step_s": float(arrays.step_s),
            "decided_before_catch_excluded": int(episodes["decided_before_catch"].sum()),
            "median_rows": float(np.median(arrays.at_risk.sum(axis=1))),
            "median_measurement_sd_ft": float(np.median(arrays.sigma[arrays.observed])),
            "missing_covariates": {name: int(primary_prepared.table[name].isna().sum()) for name in COVARIATES},
            "gap_evidence": gap_definition_evidence(episodes, panel),
            "prior_scales": asdict(prior_scales(arrays)),
            "receivers_in_one_game_share": float(primary_prepared.table.groupby("receiverId")["game_id"].nunique().eq(1).mean()),
            "passer_drove_by_preceding_action": pd.crosstab(
                primary_prepared.table["preceding_action"], primary_prepared.table["passer_drove"]
            )
            .rename(columns=str)
            .reset_index(),
        },
        "selection": selection,
        "structure_selection": structure,
        "primary_model": primary_name,
        "primary": primary,
        "alternative_structure_model": model_name(alternative_spec),
        "alternative_structure": fits[model_name(alternative_spec)],
        "shapes": {
            name: fits[name]
            for name in (model_name(spec) for spec in shape_specs)
            if name not in (primary_name, model_name(alternative_spec))
        },
        "sensitivity": {name: item for name, item in fits.items() if name not in labels},
        "draws": {
            name: run.draws_file(spec, name) for name, spec in _fitted_specs(shape_specs, reduced_spec, primary_spec, config).items()
        },
    }
    logo_converged = None
    if scores is not None:
        summary["logo_scores"] = scores
        summary["logo"] = logo_summary(scores)
        logo_converged = bool(scores.loc[scores["model"] == primary_name, "diagnostics_passed"].all())
        mar_name = model_name(replace(primary_spec, dropout="mar"))
        if mar_name in set(scores["model"]):
            summary["mar_comparison"] = paired_difference(scores, mar_name, primary_name)
        velocity_families = [name for name in ("free_damping", "second_order") if name in set(scores["model"])]
        if len(velocity_families) == 2:
            summary["damping_comparison"] = paired_difference(scores, *velocity_families)
    summary["protocol"] = protocol_summary(fits, scores)
    summary["gate"] = gate_verdict(primary, summary["data"]["median_measurement_sd_ft"], logo_converged)
    mar = summary["sensitivity"].get(model_name(replace(primary_spec, dropout="mar")))
    if mar is not None:
        summary["gate"]["shared_minus_mar"] = {
            name: primary["typical"][f"{name}_median"] - mar["typical"][f"{name}_median"]
            for name in REPORTED_QUANTITIES
            if f"{name}_median" in primary["typical"]
        }
    summary["runtime_s"] = time.perf_counter() - started
    result = _jsonable(summary)
    write_text_atomic(destination, json.dumps(result, indent=1, default=str))
    return result


def _fitted_specs(
    shape_specs: Sequence[ModelSpec], reduced_spec: ModelSpec, primary_spec: ModelSpec, config: ClosingConfig
) -> dict[str, ModelSpec]:
    specs = {model_name(spec): spec for spec in (*shape_specs, reduced_spec)}
    if config.run_sensitivity:
        mar_spec = replace(primary_spec, dropout="mar")
        specs[model_name(mar_spec)] = mar_spec
        for gap in (CLOSEST, *ALTERNATIVE_GAPS):
            if gap != config.gap:
                specs[f"gap_{gap}_{model_name(primary_spec)}"] = primary_spec
    return specs


def _fmt(values: Sequence[float] | None, digits: int = 2) -> str:
    if values is None:
        return "n/a"
    low, mid, high = values
    return f"{mid:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def _row_interval(row: Mapping[str, float], name: str, digits: int = 2) -> str:
    return _fmt((row[f"{name}_low"], row[f"{name}_median"], row[f"{name}_high"]), digits)


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return lines


def _typical_cells(item: Mapping[str, Any], digits: int = 2) -> list[str]:
    typical = item["typical"]
    return [_row_interval(typical, name, digits) if f"{name}_median" in typical else "n/a" for name in REPORTED_QUANTITIES]


def _diagnostic_cells(item: Mapping[str, Any]) -> list[str]:
    diagnostics = item["diagnostics"]
    return [
        diagnostics["outcome"],
        f"{diagnostics['max_rhat']:.4f}",
        f"{diagnostics['min_ess_bulk']:.0f}",
        f"{diagnostics['min_ess_tail']:.0f}",
        str(diagnostics["divergences"]),
        str(diagnostics["draws_per_chain"]),
        str(diagnostics["target_accept"]),
        str(item["derived_diagnostics_passed"]),
    ]


TYPICAL_HEADER = ("half-life s", "attractor ft", "amplitude ft", "initial velocity ft/s")
DIAGNOSTIC_HEADER = ("outcome", "max R-hat", "min bulk-ESS", "min tail-ESS", "divergences", "draws/chain", "target", "derived pass")


def _fits_section(summary: Mapping[str, Any]) -> list[str]:
    named = {
        f"primary {summary['primary_model']}": summary["primary"],
        f"alternative structure {summary['alternative_structure_model']}": summary["alternative_structure"],
        **{f"family {name}": item for name, item in summary.get("shapes", {}).items()},
        **{f"sensitivity {name}": item for name, item in summary.get("sensitivity", {}).items()},
    }
    rows = [[label, *_typical_cells(item), *_diagnostic_cells(item)] for label, item in named.items()]
    return _table(("fit", *TYPICAL_HEADER, *DIAGNOSTIC_HEADER), rows)


def _protocol_section(summary: Mapping[str, Any]) -> list[str]:
    protocol = summary["protocol"]
    lines = [
        f"fits={protocol['fits']} accepted={protocol['accepted']} failed={protocol['failed']} "
        f"extended={protocol['extended']} restarted at a higher target={protocol['restarted']}",
        "",
    ]
    rows = [
        [
            row["fit"],
            row["outcome"],
            row["seed"],
            row["max_draws"],
            row["target_accept"],
            row["draws_per_chain"],
            f"{row['max_rhat']:.4f}",
            f"{row['min_ess_bulk']:.0f}",
            f"{row['min_ess_tail']:.0f}",
            row["divergences"],
            row["extensions"],
            row["restarts"],
            f"{row['runtime_s']:.0f}",
        ]
        for row in protocol["table"]
    ]
    header = (
        "fit",
        "outcome",
        "seed",
        "budget",
        "target",
        "draws/chain",
        "max R-hat",
        "bulk-ESS",
        "tail-ESS",
        "div",
        "extensions",
        "restarts",
        "runtime s",
    )
    lines.extend(_table(header, rows))
    return lines


def _logo_section(summary: Mapping[str, Any]) -> list[str]:
    if "logo" not in summary:
        return ["no leave-one-game-out run"]
    rows = [
        [
            row["model"],
            f"{row['elpd']:.1f}",
            f"{row['elpd_mcse']:.2f}",
            f"{row['elpd_difference']:.1f}",
            f"{row['difference_se']:.1f}",
            row["games_better_than_best"],
            f"{row['folds_converged']}/{row['folds']}",
        ]
        for row in summary["logo"]
    ]
    lines = _table(("model", "elpd", "mcse", "difference to best", "se", "games better than best", "folds converged"), rows)
    for key in ("damping_comparison", "mar_comparison"):
        if key in summary:
            lines.extend(["", f"{key}: {_comparison_text(summary[key])}"])
    if "comparison" in summary["structure_selection"]:
        lines.extend(["", f"structure comparison: {_comparison_text(summary['structure_selection']['comparison'])}"])
    return lines


def _comparison_text(comparison: Mapping[str, Any]) -> str:
    return (
        f"{comparison['model']} minus {comparison['reference']} = {comparison['difference']:.1f} (se {comparison['se']:.1f}), "
        f"better in {comparison['games_better']} of {comparison['games']} games, per game "
        f"{comparison['min_game_difference']:.1f} to {comparison['max_game_difference']:.1f}"
    )


def _effects_section(item: Mapping[str, Any], label: str) -> list[str]:
    lines = [f"### {label}", ""]
    rows = [
        [row["target"], row["level"], f"{row['sd_median']:.3f} [{row['sd_low']:.3f}, {row['sd_high']:.3f}]"]
        for row in item["variance_components"]
    ]
    lines.extend(_table(("target", "level", "sd"), rows))
    lines.append("")
    rows = [
        [row["target"], row["scale"], row["group"], row["level"], row["n_episodes"], _fmt((row["low"], row["median"], row["high"]), 3)]
        for row in item.get("group_effects", [])
        if row["target"] in ("log_tau", "v")
    ]
    if rows:
        lines.extend(_table(("target", "scale", "group", "level", "catches", "effect"), rows))
        lines.append("")
    covariate_rows = []
    for row in item["covariate_effects"]:
        velocity = _row_interval(row, "initial_velocity_shift_ft_s") if "initial_velocity_shift_ft_s_median" in row else "n/a"
        covariate_rows.append(
            [
                row["covariate"],
                _row_interval(row, "half_life_ratio"),
                _row_interval(row, "attractor_shift_ft"),
                velocity,
                _row_interval(row, "hazard_log_odds"),
            ]
        )
    lines.extend(
        _table(
            ("covariate (per sd; binary present vs absent)", "time-constant ratio", "attractor ft", "v ft/s", "hazard log-odds"),
            covariate_rows,
        )
    )
    lines.extend(
        [
            "",
            f"initial gap velocity per ft/s of measured approach speed: {_fmt(item.get('velocity_per_approach_speed'), 3)} (physics: -1)",
            f"damping ratio: {_fmt(item.get('damping_ratio'), 3)}",
            f"new game typical: half-life {_row_interval(item['new_game_typical'], 'half_life_s')} s, "
            f"attractor {_row_interval(item['new_game_typical'], 'attractor_ft')} ft",
            "parameters: "
            + ", ".join(
                f"{name}={_fmt(item['parameters'][name], 3)}"
                for name in (
                    "hazard_gap",
                    "drift_sd",
                    "log_tau_openness",
                    "c_openness",
                    "v_openness",
                    "log_damping",
                    "log_shape",
                    "shape_sd",
                )
                if name in item["parameters"]
            ),
            f"posterior correlations: {json.dumps(item['posterior_correlations'])}",
            "prior sensitivity (D_CJS): "
            + ", ".join(f"{key}={value['sensitivity']:.3f}" for key, value in item["prior_sensitivity"].items()),
            f"decision gap reliability: {json.dumps(item['decision_gap_reliability'])}",
            "",
        ]
    )
    return lines


def _court_section(item: Mapping[str, Any]) -> list[str]:
    rows = [
        [
            row["zone"],
            row["n_episodes"],
            f"{row['openness_quantile']:.2f}",
            f"{row['start_gap_ft']:.1f}",
            _row_interval(row, "half_life_s"),
            f"{row['half_life_defined_probability']:.3f}",
            _row_interval(row, "attractor_ft"),
            _row_interval(row, "initial_velocity_ft_s") if "initial_velocity_ft_s_median" in row else "n/a",
        ]
        for row in item["court_map"]
    ]
    lines = _table(("zone", "catches", "openness q", "start ft", "half-life s", "P(half-life defined)", "attractor ft", "v ft/s"), rows)
    lines.append("")
    rows = [
        [row["preceding_action"], row["n_episodes"], _row_interval(row, "half_life_s"), _row_interval(row, "attractor_ft")]
        for row in item["preceding_action"]
    ]
    lines.extend(_table(("preceding action", "catches", "half-life s", "attractor ft"), rows))
    return lines


def _ppc_section(summary: Mapping[str, Any]) -> list[str]:
    families = {summary["primary_model"]: summary["primary"], summary["alternative_structure_model"]: summary["alternative_structure"]}
    families.update(summary.get("shapes", {}))
    rows = []
    for name, item in families.items():
        dropout = item["dropout"]
        rows.append(
            [
                name,
                f"{dropout['pattern_mixture_inside_share']:.3f}",
                f"{dropout['pattern_mixture_inside_share_to_median_length']:.3f}",
                f"{dropout['survival_inside_share']:.3f}",
                f"{dropout['naive_observed']['amplitude_ft']:.2f} / {dropout['naive_observed']['half_life_s']:.2f}",
                f"{_fmt(dropout['immortal_population']['amplitude_ft'])} / {_fmt(dropout['immortal_population']['half_life_s'])}",
                f"{_fmt(dropout['naive_over_truth_in_replicates']['amplitude_ratio'])} / "
                f"{_fmt(dropout['naive_over_truth_in_replicates']['tau_ratio'])}",
                dropout["replicate_draws"],
            ]
        )
    header = (
        "model",
        "cells inside",
        "inside to median length",
        "at-risk inside",
        "naive amplitude / half-life",
        "immortal amplitude / half-life",
        "naive/immortal amplitude / tau",
        "replicates",
    )
    lines = _table(header, rows)
    lines.extend(["", f"strata of the primary ({summary['primary_model']}):", ""])
    strata_rows = [
        [
            row["stratum"],
            row["cells"],
            row["inside"],
            row["observed_above_interval"],
            row["observed_below_interval"],
            f"{row['worst_time_s']:.1f}",
            f"{row['worst_observed_ft']:.2f} vs [{row['worst_replicate_low']:.2f}, {row['worst_replicate_high']:.2f}]",
        ]
        for row in summary["primary"]["dropout"]["pattern_strata"]
    ]
    lines.extend(
        _table(
            ("stratum", "cells", "inside", "observed above (slower closing)", "observed below (faster closing)", "worst s", "worst cell"),
            strata_rows,
        )
    )
    lines.append("")
    cell_rows = [
        [
            row["stratum"],
            f"{row['time_s']:.1f}",
            row["n_episodes"],
            f"{row['observed_change_ft']:.2f}",
            f"{row['replicate_median']:.2f} [{row['replicate_low']:.2f}, {row['replicate_high']:.2f}]",
            row["inside"],
        ]
        for row in summary["primary"]["dropout"]["pattern_mixture"]
    ]
    lines.extend(_table(("stratum", "time s", "catches", "observed change ft", "replicate", "inside"), cell_rows))
    return lines


def results_markdown(summary: Mapping[str, Any]) -> str:
    data = summary["data"]
    lines = [
        "# Step 4 results: defender closing curve",
        "",
        "Generated by `advantage-race closing-curve` from the cached run summary; do not edit by hand.",
        f"Code digest `{summary['code']}`, closing version {summary['version']}, gap `{summary['gap']}`, "
        f"central {summary['coverage']:.0%} intervals. Sampler: {json.dumps(summary['config']['settings'])}. "
        f"Families: {', '.join(summary['config']['shapes'])}. Pipeline wall time {summary.get('runtime_s', float('nan')):.0f} s "
        "(of this invocation; cached fits are not re-timed, their own runtimes are in the protocol table).",
        "",
        "## Data",
        "",
        f"episodes={data['episodes']} observations={data['observations']} decisions={data['decisions']} censored={data['censored']} "
        f"dead_ball_censored={data['dead_ball_censored']} max_rows={data['max_rows']} median_rows={data['median_rows']:g} "
        f"step_s={data['step_s']:.3f} decided_before_catch_excluded={data['decided_before_catch_excluded']} "
        f"median_sigma_ft={data['median_measurement_sd_ft']:.3f}",
        f"missing covariates: {json.dumps(data['missing_covariates'])}",
        "gap evidence: " + ", ".join(f"{key}={value:.3f}" for key, value in data["gap_evidence"].items()),
        f"passer_drove by preceding action: {json.dumps(data['passer_drove_by_preceding_action'])}",
        "",
        "## Selection",
        "",
        f"family rule: {json.dumps(summary['selection'])}",
        f"structure rule: {json.dumps({key: value for key, value in summary['structure_selection'].items() if key != 'comparison'})}",
        f"primary: `{summary['primary_model']}`",
        "",
        "## Leave-one-game-out",
        "",
        *_logo_section(summary),
        "",
        "## Typical catch and convergence of every full-data fit",
        "",
        *_fits_section(summary),
        "",
        "## Primary and alternative structure",
        "",
        *_effects_section(summary["primary"], f"primary {summary['primary_model']}"),
        *_effects_section(summary["alternative_structure"], f"alternative structure {summary['alternative_structure_model']}"),
    ]
    for name, item in summary.get("shapes", {}).items():
        if item.get("damping_ratio") is not None or item.get("velocity_per_approach_speed") is not None:
            lines.extend(
                [
                    f"family {name}: initial gap velocity per ft/s of approach speed {_fmt(item.get('velocity_per_approach_speed'), 3)}, "
                    f"damping ratio {_fmt(item.get('damping_ratio'), 3)}",
                    "",
                ]
            )
    lines.extend(
        [
            "## Court map and preceding action (primary)",
            "",
            *_court_section(summary["primary"]),
            "",
            "## Posterior predictive check by eventual length",
            "",
            *_ppc_section(summary),
            "",
            "## Gate",
            "",
            f"{json.dumps(summary['gate'])}",
            "",
            "## Posterior draws (cache-relative paths)",
            "",
            *(f"- `{name}`: `{path}`" for name, path in summary["draws"].items()),
            "",
            "## Convergence protocol",
            "",
            *_protocol_section(summary),
            "",
        ]
    )
    return "\n".join(lines)
