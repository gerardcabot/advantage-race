from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Literal

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro import handlers
from numpyro.infer import MCMC, NUTS, SVI, Trace_ELBO, init_to_median
from numpyro.infer.autoguide import AutoNormal
from numpyro.infer.util import unconstrain_fn
from numpyro.optim import Adam
from scipy.optimize import curve_fit
from scipy.stats import norm

from advantage_race.closing_data import COVARIATES, REDUCED_VELOCITY_COVARIATES, ClosingArrays

Shape = Literal["exponential", "second_order", "free_damping", "weibull", "free_shape"]
Dropout = Literal["shared", "mar"]
Structure = Literal["full", "reduced"]
ChainMethod = Literal["parallel", "sequential", "vectorized"]
Action = Literal["accept", "extend", "raise_target", "fail_budget", "fail_divergent"]
SHAPES: tuple[Shape, ...] = ("exponential", "second_order", "free_damping", "weibull", "free_shape")
VELOCITY_SHAPES: tuple[Shape, ...] = ("second_order", "free_damping")
GROUPS = ("game", "zone", "preceding", "receiver", "defender")
MODEL_GROUPS = ("game", "zone", "preceding")
TARGET_GROUPS: dict[Structure, dict[str, tuple[str, ...]]] = {
    "full": {"b": ("zone",), "c": ("game", "zone", "preceding"), "log_tau": ("game", "zone", "preceding"), "v": ("zone",)},
    "reduced": {"b": ("zone",), "c": ("game", "zone", "preceding"), "log_tau": (), "v": ()},
}
CENTRED_GROUPS = (("b", "zone"), ("c", "zone"))
COVERAGE = 0.95
GELMAN_LOG_SCALE_EFFECT_BOUND = 10.0
RHAT_THRESHOLD = 1.01
ESS_THRESHOLD = 400.0
TAIL_ESS_QUANTILES = (0.05, 0.95)
POWER_SCALING_STEP = 0.01
POWER_SCALING_THRESHOLD = 0.05
HALF = 0.5
START_SITE = "b_start"
EPISODE_NOISE_SITE = "episode_z"
PER_EPISODE_SITES = (START_SITE, EPISODE_NOISE_SITE)
BATCH_DRAWS = 16
INITIAL_FIT_STEPS = 3000
INITIAL_FIT_LEARNING_RATE = 0.01
DAMPING_SERIES_TERMS = 8


@dataclass(frozen=True)
class ModelSpec:
    shape: Shape = "second_order"
    dropout: Dropout = "shared"
    structure: Structure = "full"
    groups: tuple[str, ...] = MODEL_GROUPS
    centred_groups: tuple[tuple[str, str], ...] = CENTRED_GROUPS

    @property
    def dynamics(self) -> tuple[str, ...]:
        return ("c", "log_tau")

    @property
    def targets(self) -> tuple[str, ...]:
        return ("b", *self.dynamics, "v") if self.shape in VELOCITY_SHAPES else ("b", *self.dynamics)

    def target_groups(self, target: str) -> tuple[str, ...]:
        return tuple(group for group in self.groups if group in TARGET_GROUPS[self.structure][target])

    def velocity_columns(self, n_covariates: int) -> tuple[int, ...]:
        if self.structure == "full":
            return tuple(range(n_covariates))
        return tuple(position for position, name in enumerate(COVARIATES[:n_covariates]) if name in REDUCED_VELOCITY_COVARIATES)


@dataclass(frozen=True)
class PriorScales:
    gap_center: float
    gap_scale: float
    velocity_center: float
    velocity_scale: float
    log_time_center: float
    log_time_scale: float
    time_scale_s: float
    hazard_center: float
    log_scale: float = GELMAN_LOG_SCALE_EFFECT_BOUND / float(norm.ppf(1 - (1 - COVERAGE) / 2))

    @property
    def walk_scale(self) -> float:
        return self.log_scale / math.sqrt(self.time_scale_s)

    @property
    def rate_walk_scale(self) -> float:
        return self.log_time_scale / math.sqrt(self.time_scale_s)

    @property
    def drift_scale(self) -> float:
        return self.gap_scale / math.sqrt(self.time_scale_s)


@dataclass(frozen=True)
class SamplerSettings:
    chains: int
    warmup: int
    draws: int
    seed: int
    target_accept: float
    max_draws: int
    max_target_accept: float
    chain_method: ChainMethod = "parallel"
    initial_fit_steps: int = INITIAL_FIT_STEPS


@dataclass(frozen=True)
class Check:
    target_accept: float
    draws_per_chain: int
    max_rhat: float
    min_ess_bulk: float
    min_ess_tail: float
    divergences: int
    elapsed_s: float
    action: Action


@dataclass(frozen=True)
class Diagnostics:
    max_rhat: float
    min_ess_bulk: float
    min_ess_tail: float
    divergences: int
    worst_rhat_site: str
    worst_ess_site: str
    runtime_s: float
    mean_leapfrog_steps: float
    draws_per_chain: int
    target_accept: float
    chain_potential_energy: tuple[float, ...]
    seed: int
    max_draws: int
    outcome: Action
    history: tuple[Check, ...]

    @property
    def passed(self) -> bool:
        return (
            self.max_rhat < RHAT_THRESHOLD
            and self.min_ess_bulk > ESS_THRESHOLD
            and self.min_ess_tail > ESS_THRESHOLD
            and self.divergences == 0
        )

    @property
    def ess_bulk_per_second(self) -> float:
        return self.min_ess_bulk / self.runtime_s


@dataclass(frozen=True)
class ShapeGrid:
    times_s: np.ndarray


@dataclass(frozen=True)
class ClosingFit:
    spec: ModelSpec
    priors: PriorScales
    samples: dict[str, np.ndarray]
    diagnostics: Diagnostics
    levels: dict[str, tuple[object, ...]]
    step_s: float
    n_rows: int
    n_chains: int
    shape_grid: ShapeGrid

    @property
    def n_draws(self) -> int:
        return len(self.samples["b_intercept"])


def prior_scales(arrays: ClosingArrays) -> PriorScales:
    first = arrays.gap[:, 0][arrays.observed[:, 0]]
    durations = arrays.step_s * arrays.at_risk.sum(axis=1)
    rate = arrays.event[arrays.at_risk].mean()
    finite = -arrays.approach_speed[np.isfinite(arrays.approach_speed)]
    return PriorScales(
        gap_center=float(np.mean(first)),
        gap_scale=float(np.std(first, ddof=1)),
        velocity_center=float(np.mean(finite)),
        velocity_scale=float(np.std(finite, ddof=1)),
        log_time_center=float(np.log(np.median(durations))),
        log_time_scale=float(np.std(np.log(durations), ddof=1)),
        time_scale_s=float(np.std(durations, ddof=1)),
        hazard_center=float(np.log(rate / (1 - rate))),
    )


def shape_grid(arrays: ClosingArrays) -> ShapeGrid:
    return ShapeGrid(times_s=arrays.time_s)


def pack_lanes(lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    width = int(lengths.max())
    lane = np.empty(len(lengths), dtype=int)
    offset = np.empty(len(lengths), dtype=int)
    used: list[int] = []
    for episode in np.argsort(-lengths, kind="stable"):
        length = int(lengths[episode])
        target = next((position for position, filled in enumerate(used) if filled + length <= width), len(used))
        if target == len(used):
            used.append(0)
        lane[episode] = target
        offset[episode] = used[target]
        used[target] += length
    return lane, offset, len(used)


def _group_data(arrays: ClosingArrays) -> dict[str, jnp.ndarray]:
    return {
        "covariates": jnp.asarray(arrays.covariates),
        "game": jnp.asarray(arrays.game),
        "zone": jnp.asarray(arrays.zone),
        "preceding": jnp.asarray(arrays.preceding),
        "receiver": jnp.asarray(arrays.receiver),
        "defender": jnp.asarray(arrays.defender),
    }


def model_data(arrays: ClosingArrays) -> dict[str, object]:
    lengths = arrays.at_risk.sum(axis=1)
    if not np.array_equal(arrays.at_risk, np.arange(arrays.n_rows)[None, :] < lengths[:, None]):
        raise ValueError("at-risk rows must be a prefix of each episode's rows")
    episode, row = np.nonzero(arrays.at_risk)
    n_cells = len(episode)
    lane, offset, n_lanes = pack_lanes(lengths)
    width = int(lengths.max())
    slot = lane[episode] * width + offset[episode] + row
    cells = np.full(n_lanes * width, n_cells)
    cells[slot] = np.arange(n_cells)
    reset = np.zeros(n_lanes * width, dtype=bool)
    reset[slot[row == 0]] = True
    return {
        "gap": jnp.asarray(arrays.gap[episode, row]),
        "sigma": jnp.asarray(arrays.sigma[episode, row]),
        "observed": jnp.asarray(arrays.observed[episode, row]),
        "event": jnp.asarray(arrays.event[episode, row]),
        "episode": jnp.asarray(episode),
        "row": jnp.asarray(row),
        "time": jnp.asarray(arrays.step_s * row),
        "step": float(arrays.step_s),
        "n_rows": int(arrays.n_rows),
        "lane_cells": jnp.asarray(cells.reshape(n_lanes, width)),
        "lane_reset": jnp.asarray(reset.reshape(n_lanes, width)),
        "cell_slot": jnp.asarray(slot),
        **_group_data(arrays),
    }


def dense_data(arrays: ClosingArrays) -> dict[str, object]:
    return {
        "row": jnp.arange(arrays.n_rows)[None, :],
        "time": jnp.asarray(arrays.time_s)[None, :],
        "step": float(arrays.step_s),
        **_group_data(arrays),
    }


def _per_cell(values: jnp.ndarray, data: Mapping[str, object]) -> jnp.ndarray:
    if "episode" in data:
        return values[data["episode"]]
    return values[..., None]


def _target_center(target: str, priors: PriorScales) -> float:
    return {"b": priors.gap_center, "c": priors.gap_center, "log_tau": priors.log_time_center, "v": priors.velocity_center}[target]


def _target_scale(target: str, priors: PriorScales) -> float:
    return {"b": priors.gap_scale, "c": priors.gap_scale, "log_tau": priors.log_time_scale, "v": priors.velocity_scale}[target]


def top_level_priors(spec: ModelSpec, priors: PriorScales, n_covariates: int) -> dict[str, dist.Distribution]:
    sites: dict[str, dist.Distribution] = {}
    for target in spec.targets:
        scale = _target_scale(target, priors)
        width = len(spec.velocity_columns(n_covariates)) if target == "v" else n_covariates
        sites[f"{target}_intercept"] = dist.Normal(_target_center(target, priors), scale)
        sites[f"{target}_beta"] = dist.Normal(0.0, scale).expand([width]).to_event(1)
        if target != "v":
            sites[f"{target}_episode_sd"] = dist.HalfNormal(scale)
        for group in spec.target_groups(target):
            sites[f"{target}_{group}_sd"] = dist.HalfNormal(scale)
        if target != "b":
            sites[f"{target}_openness"] = dist.Normal(0.0, scale)
    if spec.shape == "weibull":
        sites["log_shape"] = dist.Normal(0.0, priors.log_scale)
    if spec.shape == "free_damping":
        sites["log_damping"] = dist.Normal(0.0, priors.log_scale)
    if spec.shape == "free_shape":
        sites["shape_sd"] = dist.HalfNormal(priors.rate_walk_scale)
    sites["drift_sd"] = dist.HalfNormal(priors.drift_scale)
    sites["hazard_intercept"] = dist.Normal(priors.hazard_center, priors.log_scale)
    sites["hazard_sd"] = dist.HalfNormal(priors.walk_scale)
    sites["hazard_beta"] = dist.Normal(0.0, priors.log_scale).expand([n_covariates]).to_event(1)
    sites["hazard_gap"] = dist.Normal(0.0, priors.log_scale)
    return sites


def _walk(params: Mapping[str, jnp.ndarray], intercept: jnp.ndarray | float, increments: str, scale: str, step: float) -> jnp.ndarray:
    return intercept + jnp.concatenate([jnp.zeros(1), jnp.cumsum(params[increments] * params[scale] * math.sqrt(step))])


def integrated_rate(params: Mapping[str, jnp.ndarray], grid: ShapeGrid, times_s: jnp.ndarray) -> jnp.ndarray:
    step = float(grid.times_s[1] - grid.times_s[0])
    rate = jnp.exp(_walk(params, 0.0, "shape_increments", "shape_sd", step))
    grid_times = jnp.asarray(grid.times_s)
    cumulative = jnp.concatenate([jnp.zeros(1), jnp.cumsum(step * (rate[1:] + rate[:-1]) / 2)])
    beyond = cumulative[-1] + rate[-1] * (times_s - grid_times[-1])
    return jnp.where(times_s <= grid_times[-1], jnp.interp(times_s, grid_times, cumulative), beyond)


def decay(params: Mapping[str, jnp.ndarray], spec: ModelSpec, grid: ShapeGrid, time_s: jnp.ndarray, log_tau: jnp.ndarray) -> jnp.ndarray:
    scaled = time_s * jnp.exp(-log_tau)
    if spec.shape == "weibull":
        positive = scaled > 0
        safe = jnp.where(positive, scaled, 1.0)
        return jnp.where(positive, jnp.exp(-jnp.exp(jnp.exp(params["log_shape"]) * jnp.log(safe))), 1.0)
    if spec.shape == "free_shape":
        return jnp.exp(-integrated_rate(params, grid, time_s) * jnp.exp(-log_tau))
    return jnp.exp(-scaled)


def damped_response(log_damping: jnp.ndarray, x: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    zeta = jnp.exp(log_damping)
    s = jnp.square(zeta) - 1
    u = s * jnp.square(x)
    small = jnp.abs(u) < 1
    near = jnp.where(small, u, 0.0)
    even = sum(near**k / float(math.factorial(2 * k)) for k in range(DAMPING_SERIES_TERMS))
    odd = sum(near**k / float(math.factorial(2 * k + 1)) for k in range(DAMPING_SERIES_TERMS))
    envelope = jnp.exp(-zeta * x)
    over = ~small & (s > 0)
    under = ~small & (s <= 0)
    root = jnp.sqrt(jnp.where(over, s, 1.0))
    slow = jnp.exp(-x / (zeta + root))
    fast = jnp.exp(-(zeta + root) * x)
    frequency = jnp.sqrt(jnp.where(under, -s, 1.0))
    level = jnp.where(small, envelope * even, jnp.where(over, (slow + fast) / 2, envelope * jnp.cos(frequency * x)))
    slope = jnp.where(small, envelope * x * odd, jnp.where(over, (slow - fast) / (2 * root), envelope * jnp.sin(frequency * x) / frequency))
    return level, slope


def velocity_response(
    params: Mapping[str, jnp.ndarray], spec: ModelSpec, x: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray | float]:
    if spec.shape == "free_damping":
        level, slope = damped_response(params["log_damping"], x)
        return level, slope, jnp.exp(params["log_damping"])
    envelope = jnp.exp(-x)
    return envelope, x * envelope, 1.0


def curve(
    params: Mapping[str, jnp.ndarray], spec: ModelSpec, grid: ShapeGrid, time_s: jnp.ndarray, values: Mapping[str, jnp.ndarray]
) -> jnp.ndarray:
    start = values["b"]
    attractor = values["c"]
    if spec.shape in VELOCITY_SHAPES:
        tau = jnp.exp(values["log_tau"])
        level, slope, zeta = velocity_response(params, spec, time_s / tau)
        return attractor + (start - attractor) * (level + zeta * slope) + values["v"] * tau * slope
    return attractor + (start - attractor) * decay(params, spec, grid, time_s, values["log_tau"])


def _linear(params: Mapping[str, jnp.ndarray], spec: ModelSpec, data: Mapping[str, object], target: str) -> jnp.ndarray:
    covariates = data["covariates"]
    if target == "v":
        covariates = covariates[:, np.asarray(spec.velocity_columns(covariates.shape[1]), dtype=int)]
    linear = params[f"{target}_intercept"] + covariates @ params[f"{target}_beta"]
    for group in spec.target_groups(target):
        linear = linear + params[f"{target}_{group}_effect"][data[group]]
    return linear


def start_mean(params: Mapping[str, jnp.ndarray], spec: ModelSpec, data: Mapping[str, object]) -> jnp.ndarray:
    return _linear(params, spec, data, "b")


def episode_values(
    params: Mapping[str, jnp.ndarray],
    spec: ModelSpec,
    priors: PriorScales,
    data: Mapping[str, object],
    start: jnp.ndarray,
    noise: jnp.ndarray,
) -> dict[str, jnp.ndarray]:
    openness = (start - priors.gap_center) / priors.gap_scale
    values = {"b": start, "openness": openness}
    for position, target in enumerate(spec.dynamics):
        values[target] = (
            _linear(params, spec, data, target) + params[f"{target}_openness"] * openness + params[f"{target}_episode_sd"] * noise[position]
        )
    if "v" in spec.targets:
        values["v"] = _linear(params, spec, data, "v") + params["v_openness"] * openness
    return values


def velocity_loading(params: Mapping[str, jnp.ndarray], spec: ModelSpec, time_s: jnp.ndarray, log_tau: jnp.ndarray) -> jnp.ndarray:
    if spec.shape not in VELOCITY_SHAPES:
        return jnp.zeros(jnp.broadcast_shapes(jnp.shape(time_s), jnp.shape(log_tau)))
    tau = jnp.exp(log_tau)
    _, slope, _ = velocity_response(params, spec, time_s / tau)
    return tau * slope


def velocity_variance(params: Mapping[str, jnp.ndarray], spec: ModelSpec) -> jnp.ndarray:
    return jnp.square(params["v_episode_sd"]) if "v_episode_sd" in params else jnp.zeros(())


@dataclass(frozen=True)
class LatentInputs:
    residual: jnp.ndarray
    loading: jnp.ndarray
    velocity_mean: jnp.ndarray
    base: jnp.ndarray


def latent_inputs(
    params: Mapping[str, jnp.ndarray],
    spec: ModelSpec,
    grid: ShapeGrid,
    data: Mapping[str, object],
    values: Mapping[str, jnp.ndarray],
    gap: jnp.ndarray,
) -> LatentInputs:
    per_cell = {name: _per_cell(value, data) for name, value in values.items()}
    without_velocity = {**per_cell, "v": jnp.zeros_like(per_cell["b"])} if "v" in per_cell else per_cell
    base = curve(params, spec, grid, data["time"], without_velocity)
    loading = velocity_loading(params, spec, data["time"], per_cell["log_tau"])
    velocity_mean = per_cell["v"] if "v" in per_cell else jnp.zeros_like(base)
    return LatentInputs(gap - base, loading, jnp.broadcast_to(velocity_mean, base.shape), base)


def mean_gap(
    params: Mapping[str, jnp.ndarray], spec: ModelSpec, grid: ShapeGrid, data: Mapping[str, object], values: Mapping[str, jnp.ndarray]
) -> jnp.ndarray:
    per_cell = {name: _per_cell(value, data) for name, value in values.items()}
    return curve(params, spec, grid, data["time"], per_cell)


def kalman_filter(
    residual: jnp.ndarray,
    sigma: jnp.ndarray,
    observed: jnp.ndarray,
    reset: jnp.ndarray,
    loading: jnp.ndarray,
    velocity_mean: jnp.ndarray,
    velocity_var: jnp.ndarray,
    innovation_variance: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    def step(
        carry: tuple[jnp.ndarray, ...], inputs: tuple[jnp.ndarray, ...]
    ) -> tuple[tuple[jnp.ndarray, ...], tuple[jnp.ndarray, jnp.ndarray]]:
        deviation, velocity, var_uu, var_uv, var_vv = carry
        value, noise, mask, start, load, prior_velocity = inputs
        deviation = jnp.where(start, 0.0, deviation)
        velocity = jnp.where(start, prior_velocity, velocity)
        var_uu = jnp.where(start, 0.0, var_uu)
        var_uv = jnp.where(start, 0.0, var_uv)
        var_vv = jnp.where(start, velocity_var, var_vv)
        cross_u = var_uu + load * var_uv
        cross_v = var_uv + load * var_vv
        total = cross_u + load * cross_v + jnp.square(noise)
        error = value - deviation - load * velocity
        log_density = -0.5 * (jnp.log(2 * jnp.pi * total) + jnp.square(error) / total)
        deviation = jnp.where(mask, deviation + cross_u / total * error, deviation)
        velocity = jnp.where(mask, velocity + cross_v / total * error, velocity)
        var_uu = jnp.where(mask, var_uu - cross_u * cross_u / total, var_uu)
        var_uv = jnp.where(mask, var_uv - cross_u * cross_v / total, var_uv)
        var_vv = jnp.where(mask, var_vv - cross_v * cross_v / total, var_vv)
        filtered = deviation + load * velocity
        return (deviation, velocity, var_uu + innovation_variance, var_uv, var_vv), (jnp.where(mask, log_density, 0.0), filtered)

    zeros = jnp.zeros(residual.shape[0])
    initial = (zeros, zeros, zeros, zeros, zeros)
    _, (terms, filtered) = jax.lax.scan(step, initial, (residual.T, sigma.T, observed.T, reset.T, loading.T, velocity_mean.T))
    return terms.T, filtered.T


def packed_kalman(
    data: Mapping[str, object], inputs: LatentInputs, velocity_var: jnp.ndarray, innovation_variance: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray]:
    cells = data["lane_cells"]

    def lanes(values: jnp.ndarray, fill: float) -> jnp.ndarray:
        return jnp.concatenate([values, jnp.full(1, fill, dtype=values.dtype)])[cells]

    terms, filtered = kalman_filter(
        lanes(inputs.residual, 0.0),
        lanes(data["sigma"], 1.0),
        lanes(data["observed"], False),
        data["lane_reset"],
        lanes(inputs.loading, 0.0),
        lanes(inputs.velocity_mean, 0.0),
        velocity_var,
        innovation_variance,
    )
    slot = data["cell_slot"]
    return terms.reshape(-1)[slot], filtered.reshape(-1)[slot]


def dense_reset(shape: tuple[int, int]) -> jnp.ndarray:
    return jnp.zeros(shape, dtype=bool).at[:, 0].set(True)


def decision_gap(spec: ModelSpec, latent: jnp.ndarray, gap: jnp.ndarray, observed: jnp.ndarray) -> jnp.ndarray:
    if spec.dropout == "mar":
        return jnp.where(observed, gap, latent)
    return latent


def hazard_logit(params: Mapping[str, jnp.ndarray], priors: PriorScales, data: Mapping[str, object], decision: jnp.ndarray) -> jnp.ndarray:
    baseline = jnp.take(_walk(params, params["hazard_intercept"], "hazard_increments", "hazard_sd", data["step"]), data["row"], mode="clip")
    linear = baseline + _per_cell(data["covariates"] @ params["hazard_beta"], data)
    return linear + params["hazard_gap"] * (decision - priors.gap_center) / priors.gap_scale


def hazard_terms(logit: jnp.ndarray, event: jnp.ndarray) -> jnp.ndarray:
    return jnp.where(event, jax.nn.log_sigmoid(logit), jax.nn.log_sigmoid(-logit))


def group_sizes(levels: Mapping[str, tuple[object, ...]]) -> dict[str, int]:
    return {group: len(levels[group]) + 1 for group in GROUPS}


def closing_model(
    data: Mapping[str, object], spec: ModelSpec, priors: PriorScales, grid: ShapeGrid, sizes: Mapping[str, int], n_covariates: int
) -> None:
    n_episodes = data["covariates"].shape[0]
    n_rows = data["n_rows"]
    params: dict[str, jnp.ndarray] = {
        name: numpyro.sample(name, prior) for name, prior in top_level_priors(spec, priors, n_covariates).items()
    }
    for target in spec.targets:
        for group in spec.target_groups(target):
            sd = params[f"{target}_{group}_sd"]
            if (target, group) in spec.centred_groups:
                seen = numpyro.sample(f"{target}_{group}_esum", dist.ZeroSumNormal(sd, event_shape=(sizes[group] - 1,)))
                unseen = numpyro.sample(f"{target}_{group}_enew", dist.Normal(0.0, sd))
                params[f"{target}_{group}_effect"] = jnp.concatenate([seen, unseen[None], jnp.zeros(1)])
            else:
                seen = numpyro.sample(f"{target}_{group}_zsum", dist.ZeroSumNormal(1.0, event_shape=(sizes[group] - 1,)))
                unseen = numpyro.sample(f"{target}_{group}_znew", dist.Normal(0.0, 1.0))
                params[f"{target}_{group}_effect"] = sd * jnp.concatenate([seen, unseen[None], jnp.zeros(1)])
    if spec.shape == "free_shape":
        params["shape_increments"] = numpyro.sample("shape_increments", dist.Normal(0.0, 1.0).expand([n_rows - 1]).to_event(1))
    params["hazard_increments"] = numpyro.sample("hazard_increments", dist.Normal(0.0, 1.0).expand([n_rows - 1]).to_event(1))
    start = numpyro.sample(START_SITE, dist.Normal(start_mean(params, spec, data), params["b_episode_sd"]).to_event(1))
    noise = numpyro.sample(EPISODE_NOISE_SITE, dist.Normal(0.0, 1.0).expand([len(spec.dynamics), n_episodes]).to_event(2))
    values = episode_values(params, spec, priors, data, start, noise)
    inputs = latent_inputs(params, spec, grid, data, values, data["gap"])
    terms, filtered = packed_kalman(data, inputs, velocity_variance(params, spec), jnp.square(params["drift_sd"]) * data["step"])
    numpyro.factor("longitudinal", terms.sum())
    logit = hazard_logit(params, priors, data, decision_gap(spec, inputs.base + filtered, data["gap"], data["observed"]))
    numpyro.factor("dropout", hazard_terms(logit, data["event"]).sum())


def _site_columns(grouped: Mapping[str, np.ndarray]) -> tuple[list[str], np.ndarray]:
    names: list[str] = []
    columns: list[np.ndarray] = []
    for name, values in grouped.items():
        flat = values.reshape(values.shape[0], values.shape[1], -1)
        for index in range(flat.shape[2]):
            if np.ptp(flat[:, :, index]) > 0:
                names.append(f"{name}[{index}]")
                columns.append(flat[:, :, index])
    return names, np.stack(columns, axis=-1)


def _diagnostics(
    grouped: Mapping[str, np.ndarray],
    divergences: int,
    runtime_s: float,
    steps: float,
    target_accept: float,
    energy: np.ndarray,
    settings: SamplerSettings,
) -> Diagnostics:
    names, stacked = _site_columns(grouped)
    rhat = np.atleast_1d(np.asarray(az.rhat(stacked, method="rank")))
    bulk = np.atleast_1d(np.asarray(az.ess(stacked, method="bulk")))
    tail = np.atleast_1d(np.asarray(az.ess(stacked, method="tail", prob=TAIL_ESS_QUANTILES)))
    return Diagnostics(
        max_rhat=float(rhat.max()),
        min_ess_bulk=float(bulk.min()),
        min_ess_tail=float(tail.min()),
        divergences=divergences,
        worst_rhat_site=names[int(rhat.argmax())],
        worst_ess_site=names[int(bulk.argmin())],
        runtime_s=runtime_s,
        mean_leapfrog_steps=steps,
        draws_per_chain=int(stacked.shape[1]),
        target_accept=target_accept,
        chain_potential_energy=tuple(float(value) for value in energy),
        seed=settings.seed,
        max_draws=settings.max_draws,
        outcome="extend",
        history=(),
    )


def extension_draws(diagnostics: Diagnostics) -> int:
    current = diagnostics.draws_per_chain
    if diagnostics.min_ess_bulk > ESS_THRESHOLD and diagnostics.min_ess_tail > ESS_THRESHOLD:
        return current
    worst = max(min(diagnostics.min_ess_bulk, diagnostics.min_ess_tail), 1.0)
    return max(math.ceil(current * ESS_THRESHOLD / worst) - current, 1)


def next_action(diagnostics: Diagnostics, settings: SamplerSettings) -> Action:
    if diagnostics.divergences > 0:
        return "raise_target" if raised_target(diagnostics.target_accept) <= settings.max_target_accept else "fail_divergent"
    if diagnostics.passed:
        return "accept"
    if diagnostics.draws_per_chain >= settings.max_draws:
        return "fail_budget"
    return "extend"


def extension_size(diagnostics: Diagnostics, settings: SamplerSettings) -> int:
    return min(extension_draws(diagnostics), settings.max_draws - diagnostics.draws_per_chain)


def _check(diagnostics: Diagnostics, action: Action) -> Check:
    return Check(
        target_accept=diagnostics.target_accept,
        draws_per_chain=diagnostics.draws_per_chain,
        max_rhat=diagnostics.max_rhat,
        min_ess_bulk=diagnostics.min_ess_bulk,
        min_ess_tail=diagnostics.min_ess_tail,
        divergences=diagnostics.divergences,
        elapsed_s=diagnostics.runtime_s,
        action=action,
    )


def initial_values(arguments: tuple[object, ...], settings: SamplerSettings) -> dict[str, jnp.ndarray]:
    guide = AutoNormal(closing_model, init_loc_fn=init_to_median)
    svi = SVI(closing_model, guide, Adam(INITIAL_FIT_LEARNING_RATE), Trace_ELBO())
    fit_key, draw_key = jax.random.split(jax.random.PRNGKey(settings.seed))
    result = svi.run(fit_key, settings.initial_fit_steps, *arguments, progress_bar=False)
    starts = []
    for key in jax.random.split(draw_key, settings.chains):
        with handlers.seed(rng_seed=key), handlers.substitute(data=result.params):
            values = guide(*arguments)
        starts.append(unconstrain_fn(closing_model, arguments, {}, values))
    if settings.chains == 1:
        return starts[0]
    return {name: jnp.stack([start[name] for start in starts]) for name in starts[0]}


def raised_target(target_accept: float) -> float:
    return 1 - (1 - target_accept) / 2


def _sample(
    arguments: tuple[object, ...], settings: SamplerSettings, target_accept: float, started: float, history: list[Check]
) -> tuple[dict[str, np.ndarray], Diagnostics]:
    spec = arguments[1]
    n_covariates = arguments[5]
    dense = tuple(top_level_priors(spec, arguments[2], n_covariates))
    mcmc = MCMC(
        NUTS(closing_model, target_accept_prob=target_accept, dense_mass=[dense]),
        num_warmup=settings.warmup,
        num_samples=settings.draws,
        num_chains=settings.chains,
        chain_method=settings.chain_method,
        progress_bar=False,
    )
    mcmc.run(
        jax.random.PRNGKey(settings.seed),
        *arguments,
        init_params=initial_values(arguments, settings),
        extra_fields=("diverging", "num_steps", "potential_energy"),
    )
    batches = [mcmc.get_samples(group_by_chain=True)]
    extras = [mcmc.get_extra_fields(group_by_chain=True)]
    while True:
        grouped = {name: np.concatenate([np.asarray(batch[name]) for batch in batches], axis=1) for name in batches[0]}
        divergences = int(sum(np.asarray(extra["diverging"]).sum() for extra in extras))
        steps = float(np.mean(np.concatenate([np.asarray(extra["num_steps"]).ravel() for extra in extras])))
        diagnostic_sites = {name: values for name, values in grouped.items() if name not in PER_EPISODE_SITES}
        energy = np.concatenate([np.asarray(extra["potential_energy"]) for extra in extras], axis=1).mean(axis=1)
        diagnostics = _diagnostics(diagnostic_sites, divergences, time.perf_counter() - started, steps, target_accept, energy, settings)
        action = next_action(diagnostics, settings)
        history.append(_check(diagnostics, action))
        if action != "extend":
            return grouped, replace(diagnostics, outcome=action)
        mcmc.post_warmup_state = mcmc.last_state
        mcmc.num_samples = extension_size(diagnostics, settings)
        mcmc.run(mcmc.post_warmup_state.rng_key, *arguments, extra_fields=("diverging", "num_steps", "potential_energy"))
        batches.append(mcmc.get_samples(group_by_chain=True))
        extras.append(mcmc.get_extra_fields(group_by_chain=True))


def fit_closing_model(arrays: ClosingArrays, spec: ModelSpec, settings: SamplerSettings, priors: PriorScales | None = None) -> ClosingFit:
    chosen = priors or prior_scales(arrays)
    grid = shape_grid(arrays)
    arguments = (model_data(arrays), spec, chosen, grid, group_sizes(arrays.levels), arrays.covariates.shape[1])
    started = time.perf_counter()
    target_accept = settings.target_accept
    history: list[Check] = []
    grouped, diagnostics = _sample(arguments, settings, target_accept, started, history)
    while diagnostics.outcome == "raise_target":
        target_accept = raised_target(target_accept)
        grouped, diagnostics = _sample(arguments, settings, target_accept, started, history)
    diagnostics = replace(diagnostics, history=tuple(history))
    return ClosingFit(
        spec=spec,
        priors=chosen,
        samples={name: values.reshape(values.shape[0] * values.shape[1], *values.shape[2:]) for name, values in grouped.items()},
        diagnostics=diagnostics,
        levels=arrays.levels,
        step_s=arrays.step_s,
        n_rows=arrays.n_rows,
        n_chains=settings.chains,
        shape_grid=grid,
    )


def global_samples(fit: ClosingFit) -> dict[str, np.ndarray]:
    return {name: values for name, values in fit.samples.items() if name not in PER_EPISODE_SITES}


def group_effects(fit: ClosingFit) -> dict[str, np.ndarray]:
    samples = dict(global_samples(fit))
    for target in fit.spec.targets:
        for group in fit.spec.target_groups(target):
            if (target, group) in fit.spec.centred_groups:
                seen = samples[f"{target}_{group}_esum"]
                unseen = samples[f"{target}_{group}_enew"][:, None]
                samples[f"{target}_{group}_effect"] = np.concatenate([seen, unseen, np.zeros_like(unseen)], axis=1)
            else:
                seen = samples[f"{target}_{group}_zsum"]
                unseen = samples[f"{target}_{group}_znew"][:, None]
                scale = samples[f"{target}_{group}_sd"][:, None]
                samples[f"{target}_{group}_effect"] = scale * np.concatenate([seen, unseen, np.zeros_like(unseen)], axis=1)
    return samples


def thinned(fit: ClosingFit, n_draws: int | None) -> np.ndarray:
    if n_draws is None or n_draws >= fit.n_draws:
        return np.arange(fit.n_draws)
    return np.unique(np.linspace(0, fit.n_draws - 1, n_draws).round().astype(int))


def _subset(samples: Mapping[str, np.ndarray], indices: np.ndarray) -> dict[str, jnp.ndarray]:
    return {name: jnp.asarray(values[indices]) for name, values in samples.items()}


def _chunked(function: Callable[..., jnp.ndarray], arguments: tuple[dict[str, np.ndarray], ...], n_draws: int, size: int) -> np.ndarray:
    pieces = []
    for low in range(0, n_draws, size):
        indices = np.arange(low, min(low + size, n_draws))
        pieces.append(np.asarray(function(*(_subset(argument, indices) for argument in arguments))))
    return np.concatenate(pieces, axis=0)


@dataclass(frozen=True)
class HeldOutScore:
    log_density: np.ndarray
    mcse: np.ndarray


def held_out_log_score(fit: ClosingFit, arrays: ClosingArrays, seed: int) -> HeldOutScore:
    data = dense_data(arrays)
    gap = jnp.asarray(arrays.gap)
    sigma = jnp.asarray(arrays.sigma)
    observed = jnp.asarray(arrays.observed)
    at_risk = jnp.asarray(arrays.at_risk)
    event = jnp.asarray(arrays.event)
    reset = dense_reset(arrays.gap.shape)
    first_sigma = jnp.asarray(np.where(arrays.observed[:, 0], arrays.sigma[:, 0], np.inf))
    first_gap = jnp.asarray(np.where(arrays.observed[:, 0], arrays.gap[:, 0], 0.0))
    samples = group_effects(fit)
    keys = {"key": np.asarray(jax.random.split(jax.random.PRNGKey(seed), fit.n_draws))}

    def one(params: dict[str, jnp.ndarray], key: dict[str, jnp.ndarray]) -> jnp.ndarray:
        prior_mean = start_mean(params, fit.spec, data)
        prior_sd = params["b_episode_sd"]
        precision = 1 / jnp.square(prior_sd) + 1 / jnp.square(first_sigma)
        proposal_sd = 1 / jnp.sqrt(precision)
        proposal_mean = (prior_mean / jnp.square(prior_sd) + first_gap / jnp.square(first_sigma)) / precision
        noise = jax.random.normal(key["key"], (len(fit.spec.dynamics) + 1, arrays.n_episodes))
        start = proposal_mean + proposal_sd * noise[0]
        values = episode_values(params, fit.spec, fit.priors, data, start, noise[1:])
        inputs = latent_inputs(params, fit.spec, fit.shape_grid, data, values, gap)
        terms, filtered = kalman_filter(
            jnp.where(observed, inputs.residual, 0.0),
            sigma,
            observed,
            reset,
            inputs.loading,
            inputs.velocity_mean,
            velocity_variance(params, fit.spec),
            jnp.square(params["drift_sd"]) * arrays.step_s,
        )
        logit = hazard_logit(params, fit.priors, data, decision_gap(fit.spec, inputs.base + filtered, gap, observed))
        hazard = jnp.where(at_risk, hazard_terms(logit, event), 0.0).sum(axis=1)
        weight = dist.Normal(prior_mean, prior_sd).log_prob(start) - dist.Normal(proposal_mean, proposal_sd).log_prob(start)
        return terms.sum(axis=1) + hazard + weight

    batched = jax.jit(jax.vmap(one))
    terms = _chunked(batched, (samples, keys), fit.n_draws, BATCH_DRAWS)
    log_mean = jax.scipy.special.logsumexp(terms, axis=0) - np.log(fit.n_draws)
    log_square = jax.scipy.special.logsumexp(2 * terms, axis=0) - np.log(fit.n_draws)
    relative_variance = np.maximum(np.expm1(np.asarray(log_square) - 2 * np.asarray(log_mean)), 0.0)
    return HeldOutScore(np.asarray(log_mean), np.sqrt(relative_variance / fit.n_draws))


@dataclass(frozen=True)
class Replicates:
    lengths: np.ndarray
    at_risk_count: np.ndarray
    naive_change: np.ndarray
    immortal_change: np.ndarray
    stratum_change: np.ndarray


def _grid_arrays(arrays: ClosingArrays, n_rows: int) -> ClosingArrays:
    shape = (arrays.n_episodes, n_rows)
    return replace(
        arrays,
        gap=np.zeros(shape),
        sigma=np.ones(shape),
        observed=np.zeros(shape, dtype=bool),
        at_risk=np.zeros(shape, dtype=bool),
        event=np.zeros(shape, dtype=bool),
    )


def _replicate_sigma(arrays: ClosingArrays, n_rows: int) -> np.ndarray:
    episode_sigma = np.nanmean(np.where(arrays.observed, arrays.sigma, np.nan), axis=1)
    sigma = np.repeat(episode_sigma[:, None], n_rows, axis=1)
    width = min(n_rows, arrays.n_rows)
    sigma[:, :width] = np.where(arrays.observed[:, :width], arrays.sigma[:, :width], sigma[:, :width])
    return sigma


def masked_mean(values: np.ndarray, mask: np.ndarray, axis: int) -> np.ndarray:
    count = mask.sum(axis=axis)
    total = np.where(mask, values, 0.0).sum(axis=axis)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def stratum_of(lengths: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.clip(np.searchsorted(edges, lengths, side="left") - 1, 0, len(edges) - 2)


def posterior_replicates(
    fit: ClosingFit, arrays: ClosingArrays, n_rows: int, seed: int, length_edges: np.ndarray, n_draws: int | None = None
) -> Replicates:
    data = dense_data(_grid_arrays(arrays, n_rows))
    sigma = jnp.asarray(_replicate_sigma(arrays, n_rows))
    observed = jnp.ones(sigma.shape, dtype=bool)
    reset = dense_reset(sigma.shape)
    indices = thinned(fit, n_draws)
    samples = {name: values[indices] for name, values in group_effects(fit).items()}
    episode = {name: fit.samples[name][indices] for name in PER_EPISODE_SITES}
    keys = {"key": np.asarray(jax.random.split(jax.random.PRNGKey(seed), len(indices)))}
    rows = jnp.arange(n_rows)

    def one(params: dict[str, jnp.ndarray], latent: dict[str, jnp.ndarray], key: dict[str, jnp.ndarray]) -> tuple[jnp.ndarray, ...]:
        values = episode_values(params, fit.spec, fit.priors, data, latent[START_SITE], latent[EPISODE_NOISE_SITE])
        process_key, error_key, decision_key, velocity_key = jax.random.split(key["key"], 4)
        drawn = dict(values)
        if "v" in values:
            drawn["v"] = values["v"] + jnp.sqrt(velocity_variance(params, fit.spec)) * jax.random.normal(velocity_key, values["v"].shape)
        mean = mean_gap(params, fit.spec, fit.shape_grid, data, drawn)
        increments = params["drift_sd"] * math.sqrt(fit.step_s) * jax.random.normal(process_key, mean.shape)
        process = jnp.cumsum(increments.at[:, 0].set(0.0), axis=1)
        gap = mean + process + sigma * jax.random.normal(error_key, mean.shape)
        inputs = latent_inputs(params, fit.spec, fit.shape_grid, data, values, gap)
        _, filtered = kalman_filter(
            inputs.residual,
            sigma,
            observed,
            reset,
            inputs.loading,
            inputs.velocity_mean,
            velocity_variance(params, fit.spec),
            jnp.square(params["drift_sd"]) * fit.step_s,
        )
        logit = hazard_logit(params, fit.priors, data, decision_gap(fit.spec, inputs.base + filtered, gap, observed))
        decide = jax.random.uniform(decision_key, logit.shape) < jax.nn.sigmoid(logit)
        first = jnp.where(decide.any(axis=1), jnp.argmax(decide, axis=1), n_rows - 1)
        return gap - gap[:, :1], mean - values["b"][:, None], first

    batched = jax.jit(jax.vmap(one))
    n_strata = len(length_edges) - 1
    lengths = np.empty((len(indices), arrays.n_episodes), dtype=int)
    at_risk_count = np.empty((len(indices), n_rows))
    naive_change = np.empty((len(indices), n_rows))
    immortal_change = np.empty((len(indices), n_rows))
    stratum_change = np.full((len(indices), n_strata, n_rows), np.nan)
    for low in range(0, len(indices), BATCH_DRAWS):
        positions = np.arange(low, min(low + BATCH_DRAWS, len(indices)))
        change, immortal, first = (
            np.asarray(value) for value in batched(_subset(samples, positions), _subset(episode, positions), _subset(keys, positions))
        )
        for offset, position in enumerate(positions):
            at_risk = np.asarray(rows)[None, :] <= first[offset][:, None]
            lengths[position] = first[offset] + 1
            at_risk_count[position] = at_risk.sum(axis=0)
            naive_change[position] = masked_mean(change[offset], at_risk, 0)
            immortal_change[position] = immortal[offset].mean(axis=0)
            strata = stratum_of(first[offset] + 1, length_edges)
            for stratum in range(n_strata):
                members = strata == stratum
                if members.any():
                    stratum_change[position, stratum] = masked_mean(change[offset][members], at_risk[members], 0)
    return Replicates(lengths, at_risk_count, naive_change, immortal_change, stratum_change)


def context_values(
    samples: Mapping[str, np.ndarray], spec: ModelSpec, priors: PriorScales, groups: Mapping[str, int], openness: float
) -> dict[str, np.ndarray]:
    start = priors.gap_center + openness * priors.gap_scale
    values = {"b": np.full(len(samples["b_intercept"]), start)}
    for target in spec.targets[1:]:
        value = samples[f"{target}_intercept"] + samples[f"{target}_openness"] * openness
        for group, level in groups.items():
            if group in spec.target_groups(target):
                value = value + samples[f"{target}_{group}_effect"][:, level]
        values[target] = value
    return values


def context_curves(
    fit: ClosingFit, groups: Mapping[str, int], openness: float, grid_s: np.ndarray
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    samples = group_effects(fit)
    values = context_values(samples, fit.spec, fit.priors, groups, openness)
    shape_sites = {name: samples[name] for name in ("log_shape", "log_damping", "shape_sd", "shape_increments") if name in samples}

    def one(params: dict[str, jnp.ndarray], value: dict[str, jnp.ndarray]) -> jnp.ndarray:
        return curve(params, fit.spec, fit.shape_grid, jnp.asarray(grid_s), value)

    batched = jax.jit(jax.vmap(one))
    curves = _chunked(batched, (shape_sites, values), fit.n_draws, BATCH_DRAWS * BATCH_DRAWS)
    return curves, values


def crossing_time(curves: np.ndarray, levels: np.ndarray, grid_s: np.ndarray) -> np.ndarray:
    below = curves <= levels[:, None]
    found = below.any(axis=1) & ~below[:, 0]
    position = np.where(found, np.argmax(below, axis=1), 1)
    rows = np.arange(len(curves))
    upper = curves[rows, position]
    lower = curves[rows, position - 1]
    drop = lower - upper
    share = np.divide(lower - levels, drop, out=np.zeros_like(drop), where=drop != 0)
    return np.where(found, grid_s[position - 1] + share * (grid_s[position] - grid_s[position - 1]), np.nan)


def context_draws(fit: ClosingFit, groups: Mapping[str, int], openness: float, grid_s: np.ndarray) -> dict[str, np.ndarray]:
    curves, values = context_curves(fit, groups, openness, grid_s)
    halfway = values["c"] + HALF * (values["b"] - values["c"])
    draws = {
        "half_life_s": crossing_time(curves, halfway, grid_s),
        "attractor_ft": values["c"],
        "amplitude_ft": values["b"] - values["c"],
        "gap_at_horizon_ft": curves[:, -1],
    }
    if "v" in values:
        draws["initial_velocity_ft_s"] = values["v"]
    return draws


def chain_diagnostics(values: np.ndarray, n_chains: int) -> dict[str, float]:
    by_chain = values.reshape(n_chains, -1)
    if not np.isfinite(by_chain).all() or np.ptp(by_chain) == 0:
        return {"rhat": float("nan"), "ess_bulk": float("nan"), "ess_tail": float("nan")}
    return {
        "rhat": float(az.rhat(by_chain, method="rank")),
        "ess_bulk": float(az.ess(by_chain, method="bulk")),
        "ess_tail": float(az.ess(by_chain, method="tail", prob=TAIL_ESS_QUANTILES)),
    }


def diagnostics_pass(values: Mapping[str, float]) -> bool:
    return bool(values["rhat"] < RHAT_THRESHOLD and values["ess_bulk"] > ESS_THRESHOLD and values["ess_tail"] > ESS_THRESHOLD)


def interval(values: np.ndarray, coverage: float) -> tuple[float, float, float]:
    tail = (1 - coverage) / 2
    finite = values[np.isfinite(values)]
    if not len(finite):
        return float("nan"), float("nan"), float("nan")
    low, mid, high = np.quantile(finite, [tail, HALF, 1 - tail])
    return float(low), float(mid), float(high)


def base_log_prior(fit: ClosingFit, n_covariates: int) -> np.ndarray:
    sites = top_level_priors(fit.spec, fit.priors, n_covariates)
    total = np.zeros(fit.n_draws)
    for name, prior in sites.items():
        total += np.asarray(prior.log_prob(jnp.asarray(fit.samples[name])))
    return total


def _cjs(base: np.ndarray, perturbed: np.ndarray, widths: np.ndarray) -> float:
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(base > 0, np.log2(2 * base / (base + perturbed)), 0.0)
    return float(np.sum(widths * (base * ratio + (perturbed - base) / (2 * np.log(2)))))


def cjs_distance(values: np.ndarray, weights: np.ndarray) -> float:
    distances = []
    for sign in (1.0, -1.0):
        order = np.argsort(sign * values)
        sorted_values = sign * values[order]
        widths = np.diff(sorted_values)
        base = np.arange(1, len(values)) / len(values)
        perturbed = np.cumsum(weights[order])[:-1]
        bound = np.sum(widths * (base + perturbed))
        if bound <= 0:
            distances.append(0.0)
            continue
        divergence = _cjs(base, perturbed, widths) + _cjs(perturbed, base, widths)
        distances.append(float(np.sqrt(max(divergence, 0.0) / bound)))
    return max(distances)


def power_scaling_weights(log_prior: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    log_weights = (alpha - 1) * log_prior
    weights = np.exp(log_weights - np.max(log_weights))
    weights = weights / weights.sum()
    return weights, float(1 / np.sum(np.square(weights)) / len(weights))


def prior_sensitivity(log_prior: np.ndarray, quantities: Mapping[str, np.ndarray]) -> dict[str, dict[str, float]]:
    lower, lower_efficiency = power_scaling_weights(log_prior, 1 / (1 + POWER_SCALING_STEP))
    upper, upper_efficiency = power_scaling_weights(log_prior, 1 + POWER_SCALING_STEP)
    efficiency = min(lower_efficiency, upper_efficiency)
    result = {}
    for name, values in quantities.items():
        if not np.isfinite(values).all():
            result[name] = {"sensitivity": float("nan"), "weight_efficiency": efficiency, "flagged": False}
            continue
        divergence = (cjs_distance(values, lower) + cjs_distance(values, upper)) / (2 * np.log2(1 + POWER_SCALING_STEP))
        result[name] = {
            "sensitivity": float(divergence),
            "weight_efficiency": efficiency,
            "flagged": bool(divergence >= POWER_SCALING_THRESHOLD),
        }
    return result


@dataclass(frozen=True)
class CurveFit:
    amplitude: float
    tau: float
    converged: bool


def exponential_least_squares(time_s: np.ndarray, change: np.ndarray, weights: np.ndarray | None = None) -> CurveFit:
    finite = np.isfinite(change) & (np.ones_like(change, dtype=bool) if weights is None else weights > 0)
    times = time_s[finite]
    values = change[finite]
    scale = None if weights is None else 1 / np.sqrt(weights[finite])

    def model(t: np.ndarray, amplitude: float, tau: float) -> np.ndarray:
        return -amplitude * (1 - np.exp(-t / tau))

    positive = times[times > 0]
    if len(values) < 2 or not len(positive):
        return CurveFit(float("nan"), float("nan"), False)
    amplitude = float(-values.min())
    tau = float(times[np.argmin(np.abs(values + amplitude / 2))])
    try:
        estimate, covariance = curve_fit(model, times, values, p0=(amplitude, max(tau, positive.min())), sigma=scale)
    except (RuntimeError, ValueError):
        return CurveFit(float("nan"), float("nan"), False)
    return CurveFit(float(estimate[0]), float(estimate[1]), bool(np.isfinite(covariance).all()))


def simulate_dataset(
    n_episodes: int, n_rows: int, step_s: float, truth: Mapping[str, float], seed: int, n_games: int
) -> tuple[ClosingArrays, np.ndarray]:
    rng = np.random.default_rng(seed)
    time_s = step_s * np.arange(n_rows)
    game = rng.integers(0, n_games, n_episodes)
    game_effect = rng.normal(0.0, truth["log_tau_game_sd"], n_games)
    b = truth["b"] + truth["b_sd"] * rng.normal(size=n_episodes)
    c = truth["c"] + truth["c_sd"] * rng.normal(size=n_episodes)
    log_tau = truth["log_tau"] + game_effect[game] + truth["log_tau_sd"] * rng.normal(size=n_episodes)
    tau = np.exp(log_tau)[:, None]
    velocity = truth.get("v", np.nan) + truth.get("v_sd", 0.0) * rng.normal(size=n_episodes)
    if np.isfinite(truth.get("v", np.nan)):
        mean = c[:, None] + ((b - c)[:, None] * (1 + time_s[None, :] / tau) + velocity[:, None] * time_s[None, :]) * np.exp(
            -time_s[None, :] / tau
        )
    else:
        mean = c[:, None] + (b - c)[:, None] * np.exp(-time_s[None, :] / tau)
    increments = truth["drift_sd"] * np.sqrt(step_s) * rng.normal(size=(n_episodes, n_rows))
    increments[:, 0] = 0.0
    latent = mean + np.cumsum(increments, axis=1)
    sigma = rng.uniform(truth["sigma_low"], truth["sigma_high"], (n_episodes, n_rows))
    gap = latent + sigma * rng.normal(size=(n_episodes, n_rows))
    logit = truth["hazard"] + truth["association"] * (latent - truth["b"]) / truth["b_sd"]
    decide = rng.random((n_episodes, n_rows)) < 1 / (1 + np.exp(-logit))
    decide[:, -1] = False
    first = np.where(decide.any(axis=1), decide.argmax(axis=1), n_rows - 1)
    at_risk = np.arange(n_rows)[None, :] <= first[:, None]
    event = np.zeros_like(at_risk)
    event[np.arange(n_episodes), first] = decide[np.arange(n_episodes), first]
    zeros = np.zeros(n_episodes, dtype=np.int32)
    approach = np.where(at_risk[:, 1], -(gap[:, 1] - gap[:, 0]) / step_s, np.nan)
    arrays = ClosingArrays(
        gap=np.where(at_risk, gap, 0.0),
        sigma=np.where(at_risk, sigma, 1.0),
        observed=at_risk,
        at_risk=at_risk,
        event=event,
        step_s=step_s,
        covariates=np.zeros((n_episodes, 0)),
        approach_speed=approach,
        game=game.astype(np.int32),
        zone=zeros,
        preceding=zeros,
        receiver=zeros,
        defender=zeros,
        levels={"game": tuple(range(n_games)), "zone": (0,), "preceding": (0,), "receiver": (0,), "defender": (0,)},
    )
    return arrays, latent
