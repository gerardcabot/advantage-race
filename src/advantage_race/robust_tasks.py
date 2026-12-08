from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Callable, Mapping
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from advantage_race import closing_report, robust_extras, robust_model
from advantage_race.closing_data import CLOSEST
from advantage_race.closing_model import (
    COVERAGE,
    PER_EPISODE_SITES,
    SHAPES,
    ClosingArrays,
    ClosingFit,
    ModelSpec,
    PriorScales,
    SamplerSettings,
    base_log_prior,
    context_draws,
    fit_closing_model,
    global_samples,
    group_effects,
    held_out_log_score,
    prior_scales,
    prior_sensitivity,
    simulate_dataset,
    thinned,
)
from advantage_race.closing_report import (
    ClosingConfig,
    Prepared,
    _jsonable,
    court_map,
    derived_diagnostics_pass,
    new_game_context,
    parameter_summary,
    typical_context,
    variance_components,
)
from advantage_race.io_utils import write_bytes_atomic
from advantage_race.robust_model import CatchScales, ErrorModel, ErrorTruth, RobustFit, catch_sigma, fit_catch_scales

CURVE_QUANTITIES = ("amplitude_ft", "half_life_s", "attractor_ft")
LONG_CATCH_S = 2.0
ENVIRONMENT_ERRORS = (MemoryError, BrokenProcessPool)
PRIMARY_SHAPE = "free_shape"
VELOCITY_SHAPE = "second_order"
SYNTHETIC_GAMES = 3
SYNTHETIC_EPISODES = 90
SYNTHETIC_ROWS = 10
SYNTHETIC_STEP_S = 0.1
SYNTHETIC_EXTRAPOLATED_QUANTILE = 0.9
SYNTHETIC_KEPT_SHARE = 0.8
SYNTHETIC_TRUTH = {
    "b": 7.0,
    "b_sd": 3.0,
    "c": 5.0,
    "c_sd": 1.0,
    "log_tau": float(np.log(1.4)),
    "log_tau_sd": 0.5,
    "log_tau_game_sd": 0.1,
    "drift_sd": 0.9,
    "sigma_low": 0.3,
    "sigma_high": 0.6,
    "hazard": -2.0,
    "association": -1.0,
}
PACKAGE = Path(__file__).parent
MODEL_MODULES = ("robust_model.py", "robust_tasks.py", "robust_extras.py", "robust_real.py", "robust_t5.py")

R0 = ErrorModel()
R1_0 = ErrorModel(white="free")
R1 = ErrorModel(white="free", heteroscedastic=True)
R2 = ErrorModel(white="free", persistent="free", heteroscedastic=True)
R2_WITHOUT_GAMMA = ErrorModel(white="free", persistent="free")


def r3(scale: float) -> ErrorModel:
    return ErrorModel(white="free", persistent="fixed", persistent_value=scale, heteroscedastic=True)


def error_models(lambda_max: float) -> dict[str, ErrorModel]:
    return {"R1_0": R1_0, "R1": R1, "R2": R2, "R3": r3(robust_model.DOCUMENTED_SCALE), "R3+": r3(lambda_max)}


@dataclass(frozen=True)
class Variant:
    arrays: ClosingArrays
    scales: CatchScales
    priors: PriorScales | None = None


@dataclass
class RobustData:
    mode: str
    keys: tuple[str, ...]
    full: Variant
    folds: dict[int, tuple[Variant, Variant]]
    median_sigma: float
    prepared: Prepared | None = None
    variants: dict[str, Variant] = field(default_factory=dict)
    r0_fit: ClosingFit | None = None
    r0_logo: dict[int, dict[str, Any]] = field(default_factory=dict)
    lambda_inputs: Callable[[], dict[str, Any]] | None = None
    redetection_inputs: Callable[[], pd.DataFrame] | None = None
    t5_runner: Callable[[str, Callable[[str], None], bool], dict[str, Any]] | None = None


def masked_variant(arrays: ClosingArrays, flagged: np.ndarray, scales: CatchScales) -> Variant:
    return Variant(robust_extras.masked_keyframes(arrays, flagged), scales, prior_scales(arrays))


def fold_variants(train: ClosingArrays, test: ClosingArrays) -> tuple[Variant, Variant]:
    scales = fit_catch_scales(train)
    return Variant(train, scales), Variant(test, scales.with_sigma(catch_sigma(test)))


def synthetic_data(seed: int) -> RobustData:
    arrays, _ = simulate_dataset(SYNTHETIC_EPISODES, SYNTHETIC_ROWS, SYNTHETIC_STEP_S, SYNTHETIC_TRUTH, seed, SYNTHETIC_GAMES)
    full = Variant(arrays, fit_catch_scales(arrays))
    folds = {}
    for game in range(SYNTHETIC_GAMES):
        held = arrays.game == game
        if held.any() and (~held).any():
            folds[game] = fold_variants(robust_extras.select_catches(arrays, ~held), robust_extras.select_catches(arrays, held))
    rng = np.random.default_rng(seed)
    extrapolated = arrays.sigma > np.quantile(arrays.sigma[arrays.observed], SYNTHETIC_EXTRAPOLATED_QUANTILE)
    extrapolated[:, 0] = False
    drop = ~(extrapolated & arrays.at_risk).any(axis=1)
    variants = {
        "T4-a": Variant(robust_extras.select_catches(arrays, rng.random(arrays.n_episodes) < SYNTHETIC_KEPT_SHARE), full.scales),
        "T4-b": Variant(robust_extras.select_catches(arrays, np.arange(arrays.n_episodes) >= 1), full.scales),
        "T4-c-drop": Variant(robust_extras.select_catches(arrays, drop), full.scales),
    }
    variants = {name: Variant(variant.arrays, fit_catch_scales(variant.arrays)) for name, variant in variants.items()}
    variants["T4-c"] = masked_variant(arrays, extrapolated, full.scales)
    return RobustData(
        "synthetic",
        (f"synthetic-{seed}",),
        full,
        folds,
        float(np.median(arrays.sigma[arrays.observed])),
        variants=variants,
        lambda_inputs=lambda: synthetic_lambda_inputs(seed),
        redetection_inputs=lambda: synthetic_keyframes(seed),
    )


def synthetic_lambda_inputs(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_episodes, n_rows, n_defenders = 30, 6, 2
    records = []
    for episode in range(n_episodes):
        receiver = rng.normal(0.0, 5.0, 2) + np.cumsum(rng.normal(0.0, 0.3, (n_rows, 2)), axis=0)
        defenders = [receiver + rng.normal(0.0, 4.0, 2) + np.cumsum(rng.normal(0.0, 0.3, (n_rows, 2)), axis=0) for _ in range(n_defenders)]
        distances = np.stack([np.linalg.norm(defender - receiver, axis=1) for defender in defenders])
        for row in range(n_rows):
            closest = int(np.argmin(distances[:, row]))
            for index, defender in enumerate(defenders):
                velocity = (defender[min(row + 1, n_rows - 1)] - defender[max(row - 1, 0)]) / (2 * SYNTHETIC_STEP_S)
                receiver_velocity = (receiver[min(row + 1, n_rows - 1)] - receiver[max(row - 1, 0)]) / (2 * SYNTHETIC_STEP_S)
                records.append(
                    {
                        "episode_id": f"e{episode}",
                        "row": row,
                        "defenderId": index,
                        "closest": index == closest,
                        "receiver_x": receiver[row, 0],
                        "receiver_y": receiver[row, 1],
                        "receiver_vx": receiver_velocity[0],
                        "receiver_vy": receiver_velocity[1],
                        "receiver_sigma": 0.3,
                        "defender_x": defender[row, 0],
                        "defender_y": defender[row, 1],
                        "defender_vx": velocity[0],
                        "defender_vy": velocity[1],
                        "defender_sigma": 0.3,
                    }
                )
    pairs = pd.DataFrame(records)
    data = robust_extras.race_bias.positions(pairs)
    values = robust_extras.race_bias.pair_values(data, robust_extras.race_bias.unperturbed(data))
    rows = values[values["closest"].eq(True)][["episode_id", "row", "defenderId", "approach_speed"]]
    from advantage_race.race_data import rate_change_variance

    return {"data": data, "target": rate_change_variance(rows), "step_s": SYNTHETIC_STEP_S}


def synthetic_keyframes(seed: int, jump_sd: float = 0.5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    for series in range(60):
        n = 40
        velocity = rng.normal(0.0, 0.5, 2)
        path = np.cumsum(np.vstack([velocity] * n) * 0.1 + rng.normal(0.0, 0.02, (n, 2)), axis=0)
        detected = np.ones(n, dtype=bool)
        start = int(rng.integers(5, 20))
        detected[start : start + 5] = False
        path[start + 5 :] += rng.normal(0.0, jump_sd, 2)
        frames.append(
            pd.DataFrame(
                {
                    "series": series,
                    "player": series,
                    "keyframe": np.arange(n),
                    "x": path[:, 0],
                    "y": path[:, 1],
                    "detected": detected,
                    "sigma": 0.5,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


@dataclass(frozen=True)
class FitTask:
    label: str
    arrays: ClosingArrays
    scales: CatchScales
    spec: ModelSpec
    error: ErrorModel
    lambda_max: float
    settings: SamplerSettings
    detailed: bool
    draws: Path | None
    prepared: Prepared | None = None
    priors: PriorScales | None = None


@dataclass(frozen=True)
class LogoTask:
    label: str
    game: int
    train: Variant
    test: Variant
    spec: ModelSpec
    error: ErrorModel
    lambda_max: float
    settings: SamplerSettings


@dataclass(frozen=True)
class SimulationTask:
    label: str
    seed: int
    truth_params: dict[str, np.ndarray]
    truth_priors: PriorScales
    data: Variant
    spec: ModelSpec
    truth: ErrorTruth
    filter_error: tuple[float, float]
    fitted_with: ErrorModel
    lambda_max: float
    settings: SamplerSettings


def fit_any(
    arrays: ClosingArrays,
    scales: CatchScales,
    spec: ModelSpec,
    error: ErrorModel,
    lambda_max: float,
    settings: SamplerSettings,
    priors: PriorScales | None = None,
) -> RobustFit:
    if error == R0:
        fit = fit_closing_model(arrays, spec, settings, priors)
        return RobustFit(robust_model.with_error_constants(fit, error), error, lambda_max, scales)
    return robust_model.fit_robust_model(arrays, spec, error, lambda_max, settings, scales, priors)


def typical_draws(fit: ClosingFit) -> dict[str, np.ndarray]:
    return context_draws(fit, {}, 0.0, fit.step_s * np.arange(fit.n_rows))


def curve_draws(fit: ClosingFit) -> dict[str, np.ndarray]:
    return {name: values for name, values in typical_draws(fit).items() if name in CURVE_QUANTITIES}


def fit_row(robust: RobustFit, arrays: ClosingArrays, detailed: bool, prepared: Prepared | None) -> dict[str, Any]:
    fit = robust.fit
    typical = typical_context(fit, COVERAGE)
    row: dict[str, Any] = {
        "spec": asdict(fit.spec),
        "error": robust.error.describe(),
        "lambda_max": robust.lambda_max,
        "diagnostics": {**asdict(fit.diagnostics), "passed": fit.diagnostics.passed},
        "derived_diagnostics_passed": derived_diagnostics_pass(typical),
        "parameters": parameter_summary(fit, COVERAGE),
        "typical": typical,
        "new_game": new_game_context(fit, COVERAGE),
        "reliability": robust_model.gap_reliability(fit, robust.error, arrays, robust.scales),
        "n_episodes": arrays.n_episodes,
        "long_catch_share": float(np.mean(arrays.at_risk.sum(axis=1) * arrays.step_s > LONG_CATCH_S)),
    }
    if detailed:
        row["variance_components"] = variance_components(fit, COVERAGE)
        quantities = curve_draws(fit)
        scale_sites = {
            name: fit.samples[name] for name in robust_model.ERROR_SITES if name in fit.samples and np.ptp(fit.samples[name]) > 0
        }
        log_prior = base_log_prior(fit, arrays.covariates.shape[1]) + robust_model.error_log_prior(robust)
        row["prior_sensitivity"] = prior_sensitivity(log_prior, {**quantities, **scale_sites})
        if prepared is not None:
            row["court_map"] = court_map(fit, prepared, COVERAGE)
    return _jsonable(row)


def write_draws(destination: Path, robust: RobustFit, arrays: ClosingArrays) -> None:
    fit = robust.fit
    indices = thinned(fit, closing_report.replicate_draws(fit))
    stored: dict[str, np.ndarray] = {f"global/{name}": values.astype(np.float32) for name, values in global_samples(fit).items()}
    stored.update({f"latent/{name}": fit.samples[name][indices].astype(np.float32) for name in PER_EPISODE_SITES if name in fit.samples})
    stored["latent_draw_index"] = indices.astype(np.int64)
    stored["catch_sigma"] = robust.scales.catch_sigma.astype(np.float64)
    stored.update({f"typical/{name}": values.astype(np.float64) for name, values in curve_draws(fit).items()})
    stored["shape_grid_s"] = np.asarray(fit.shape_grid.times_s, dtype=np.float64)
    metadata = {
        "format": closing_report.DRAWS_FORMAT,
        "spec": asdict(fit.spec),
        "priors": asdict(fit.priors),
        "diagnostics": asdict(fit.diagnostics),
        "levels": {name: list(values) for name, values in fit.levels.items()},
        "step_s": fit.step_s,
        "n_rows": fit.n_rows,
        "n_chains": fit.n_chains,
        "error": robust.error.describe(),
        "lambda_max": robust.lambda_max,
        "catch_log_center": robust.scales.log_center,
        "catch_log_scale": robust.scales.log_scale,
        "n_episodes": arrays.n_episodes,
    }
    stored["metadata"] = np.array(json.dumps(_jsonable(metadata), default=str))
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **stored)
    write_bytes_atomic(destination, buffer.getvalue())


def failed_row(error: Exception) -> dict[str, Any]:
    return {
        "failed": True,
        "error": repr(error),
        "diagnostics": {"passed": False, "outcome": "exception", "error": repr(error)},
        "derived_diagnostics_passed": False,
    }


def run_fit_task(task: FitTask) -> dict[str, Any]:
    try:
        return fit_task_row(task)
    except ENVIRONMENT_ERRORS:
        raise
    except Exception as error:
        return {"label": task.label, **failed_row(error)}


def fit_task_row(task: FitTask) -> dict[str, Any]:
    robust = fit_any(task.arrays, task.scales, task.spec, task.error, task.lambda_max, task.settings, task.priors)
    if task.draws is not None:
        write_draws(task.draws, robust, task.arrays)
    return {"label": task.label, **fit_row(robust, task.arrays, task.detailed, task.prepared)}


def fold_summary(fit: ClosingFit) -> dict[str, float]:
    typical = typical_context(fit, COVERAGE)
    return {key: value for key, value in typical.items() if key.split("_")[0] in ("half", "amplitude", "attractor")}


def run_logo_task(task: LogoTask) -> dict[str, Any]:
    try:
        return logo_task_row(task)
    except ENVIRONMENT_ERRORS:
        raise
    except Exception as error:
        return {"label": task.label, "game_id": task.game, "elpd": float("nan"), "typical": {}, **failed_row(error)}


def logo_task_row(task: LogoTask) -> dict[str, Any]:
    robust = fit_any(task.train.arrays, task.train.scales, task.spec, task.error, task.lambda_max, task.settings, task.train.priors)
    if task.error == R0:
        score = held_out_log_score(robust.fit, task.test.arrays, task.settings.seed)
        log_density, mcse = score.log_density, score.mcse
    else:
        robust_score = robust_model.robust_held_out_log_score(robust, task.test.arrays, task.test.scales, task.settings.seed)
        log_density, mcse = robust_score.log_density, robust_score.mcse
    return _jsonable(
        {
            "label": task.label,
            "game_id": task.game,
            "elpd": float(log_density.sum()),
            "elpd_mcse": float(np.sqrt(np.sum(np.square(mcse)))),
            "n_episodes": int(len(log_density)),
            "diagnostics": {**asdict(robust.fit.diagnostics), "passed": robust.fit.diagnostics.passed},
            "typical": fold_summary(robust.fit),
        }
    )


def truth_typical(
    params: Mapping[str, np.ndarray], spec: ModelSpec, truth_priors: PriorScales, center: float, times_s: np.ndarray
) -> dict[str, float]:
    samples = {name: np.asarray(value)[None] for name, value in params.items()}
    step_s = float(times_s[1] - times_s[0])
    fit = ClosingFit(spec, truth_priors, samples, None, {}, step_s, len(times_s), 1, robust_model.ShapeGrid(times_s))
    openness = (center - truth_priors.gap_center) / truth_priors.gap_scale
    draws = context_draws(fit, {}, float(openness), times_s)
    return {name: float(values[0]) for name, values in draws.items() if name in CURVE_QUANTITIES}


def run_simulation_task(task: SimulationTask) -> dict[str, Any]:
    try:
        return simulation_task_row(task)
    except ENVIRONMENT_ERRORS:
        raise
    except Exception as error:
        return {"label": task.label, "seed": task.seed, "converged": False, "lambda_draws": [], **failed_row(error)}


def simulation_task_row(task: SimulationTask) -> dict[str, Any]:
    simulated = robust_model.simulate_catches(
        task.truth_params,
        task.spec,
        task.truth_priors,
        robust_model.ShapeGrid(task.data.arrays.time_s),
        task.data.arrays,
        task.data.scales,
        task.truth,
        task.filter_error,
        task.seed,
    )
    arrays = simulated.arrays
    truth = truth_typical(task.truth_params, task.spec, task.truth_priors, prior_scales(arrays).gap_center, arrays.time_s)
    robust = fit_any(arrays, task.data.scales, task.spec, task.fitted_with, task.lambda_max, task.settings)
    fit = robust.fit
    typical = typical_context(fit, COVERAGE)
    median_sigma = float(np.median(arrays.sigma[arrays.observed]))
    return _jsonable(
        {
            "label": task.label,
            "seed": task.seed,
            "converged": bool(fit.diagnostics.passed),
            "diagnostics": {**asdict(fit.diagnostics), "passed": fit.diagnostics.passed},
            "lambda_draws": np.asarray(fit.samples[robust_model.LAMBDA_SITE], dtype=float).tolist(),
            "kappa_median": float(np.median(fit.samples[robust_model.KAPPA_SITE])),
            "typical": typical,
            "truth": truth,
            "truth_kappa": task.truth.kappa,
            "median_sigma_ft": median_sigma,
        }
    )


def posterior_medians(draws: Mapping[str, np.ndarray], spec: ModelSpec) -> dict[str, np.ndarray]:
    fit = ClosingFit(spec, None, dict(draws), None, {}, 0.0, 0, 1, None)
    return {name: np.median(values, axis=0) for name, values in group_effects(fit).items()}


def step4_config(settings: SamplerSettings, workers: int) -> ClosingConfig:
    return ClosingConfig(gap=CLOSEST, settings=settings, shapes=SHAPES, logo_workers=workers, run_logo=True, run_sensitivity=True)


def model_source_files() -> tuple[Path, ...]:
    return tuple(sorted(path for path in PACKAGE.glob("robust_*.py") if path.name in MODEL_MODULES))


def model_digest() -> str:
    return hashlib.sha256(b"".join(path.read_bytes() for path in model_source_files())).hexdigest()[:16]
