from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Literal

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

from advantage_race.closing_model import (
    BATCH_DRAWS,
    INITIAL_FIT_LEARNING_RATE,
    PER_EPISODE_SITES,
    START_SITE,
    Check,
    ClosingArrays,
    ClosingFit,
    Diagnostics,
    ModelSpec,
    PriorScales,
    SamplerSettings,
    ShapeGrid,
    _check,
    _chunked,
    _diagnostics,
    decision_gap,
    dense_data,
    dense_reset,
    episode_values,
    extension_size,
    group_effects,
    group_sizes,
    hazard_logit,
    hazard_terms,
    latent_inputs,
    mean_gap,
    model_data,
    next_action,
    prior_scales,
    raised_target,
    shape_grid,
    start_mean,
    top_level_priors,
    velocity_variance,
)

WhiteScale = Literal["documented", "free"]
PersistentScale = Literal["none", "free", "fixed"]
KAPPA_SITE = "kappa"
LAMBDA_SITE = "lambda"
GAMMA_SITE = "gamma"
ERROR_SITES = (KAPPA_SITE, LAMBDA_SITE, GAMMA_SITE)
DOCUMENTED_SCALE = 1.0
KAPPA_UPPER = 1.0


@dataclass(frozen=True)
class ErrorModel:
    white: WhiteScale = "documented"
    persistent: PersistentScale = "none"
    persistent_value: float = 0.0
    heteroscedastic: bool = False

    def describe(self) -> dict[str, object]:
        return {
            "white": self.white,
            "persistent": self.persistent,
            "persistent_value": self.persistent_value,
            "heteroscedastic": self.heteroscedastic,
        }


@dataclass(frozen=True)
class CatchScales:
    catch_sigma: np.ndarray
    log_center: float
    log_scale: float

    def z(self) -> np.ndarray:
        return (np.log(self.catch_sigma) - self.log_center) / self.log_scale

    def with_sigma(self, catch_sigma: np.ndarray) -> CatchScales:
        return replace(self, catch_sigma=catch_sigma)


@dataclass(frozen=True)
class RobustFit:
    fit: ClosingFit
    error: ErrorModel
    lambda_max: float
    scales: CatchScales


def catch_sigma(arrays: ClosingArrays) -> np.ndarray:
    cells = arrays.at_risk & arrays.observed
    values = np.where(cells, arrays.sigma, np.nan)
    counts = cells.sum(axis=1)
    if (counts == 0).any():
        raise ValueError("every catch needs at least one measured at-risk keyframe to define its documented sigma")
    return np.nanmedian(values, axis=1)


def fit_catch_scales(arrays: ClosingArrays) -> CatchScales:
    sigma = catch_sigma(arrays)
    logs = np.log(sigma)
    return CatchScales(sigma, float(np.mean(logs)), float(np.std(logs, ddof=1)))


def error_priors(error: ErrorModel, priors: PriorScales, lambda_max: float) -> dict[str, dist.Distribution]:
    sites: dict[str, dist.Distribution] = {}
    if error.white == "free":
        sites[KAPPA_SITE] = dist.Uniform(0.0, KAPPA_UPPER)
    if error.persistent == "free":
        sites[LAMBDA_SITE] = dist.Uniform(0.0, lambda_max)
    if error.heteroscedastic:
        sites[GAMMA_SITE] = dist.Normal(0.0, priors.log_scale)
    return sites


def error_values(params: Mapping[str, jnp.ndarray], error: ErrorModel) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    kappa = params[KAPPA_SITE] if error.white == "free" else jnp.asarray(1.0)
    if error.persistent == "free":
        scale = params[LAMBDA_SITE]
    elif error.persistent == "fixed":
        scale = jnp.asarray(error.persistent_value)
    else:
        scale = jnp.asarray(0.0)
    gamma = params[GAMMA_SITE] if error.heteroscedastic else jnp.asarray(0.0)
    return kappa, scale, gamma


def offset_kalman_filter(
    residual: jnp.ndarray,
    noise_sd: jnp.ndarray,
    observed: jnp.ndarray,
    reset: jnp.ndarray,
    loading: jnp.ndarray,
    velocity_mean: jnp.ndarray,
    velocity_var: jnp.ndarray,
    offset_var: jnp.ndarray,
    innovation_variance: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    def step(
        carry: tuple[jnp.ndarray, ...], inputs: tuple[jnp.ndarray, ...]
    ) -> tuple[tuple[jnp.ndarray, ...], tuple[jnp.ndarray, jnp.ndarray]]:
        u, v, d, uu, uv, ud, vv, vd, dd = carry
        value, noise, mask, start, load, prior_velocity, prior_offset = inputs
        u = jnp.where(start, 0.0, u)
        v = jnp.where(start, prior_velocity, v)
        d = jnp.where(start, 0.0, d)
        uu = jnp.where(start, 0.0, uu)
        uv = jnp.where(start, 0.0, uv)
        ud = jnp.where(start, 0.0, ud)
        vv = jnp.where(start, velocity_var, vv)
        vd = jnp.where(start, 0.0, vd)
        dd = jnp.where(start, prior_offset, dd)
        cross_u = uu + load * uv + ud
        cross_v = uv + load * vv + vd
        cross_d = ud + load * vd + dd
        total = cross_u + load * cross_v + cross_d + jnp.square(noise)
        error = value - u - load * v - d
        log_density = -0.5 * (jnp.log(2 * jnp.pi * total) + jnp.square(error) / total)
        gain_u = cross_u / total
        gain_v = cross_v / total
        gain_d = cross_d / total
        u = jnp.where(mask, u + gain_u * error, u)
        v = jnp.where(mask, v + gain_v * error, v)
        d = jnp.where(mask, d + gain_d * error, d)
        uu = jnp.where(mask, uu - cross_u * gain_u, uu)
        uv = jnp.where(mask, uv - cross_u * gain_v, uv)
        ud = jnp.where(mask, ud - cross_u * gain_d, ud)
        vv = jnp.where(mask, vv - cross_v * gain_v, vv)
        vd = jnp.where(mask, vd - cross_v * gain_d, vd)
        dd = jnp.where(mask, dd - cross_d * gain_d, dd)
        filtered = u + load * v
        return (u, v, d, uu + innovation_variance, uv, ud, vv, vd, dd), (jnp.where(mask, log_density, 0.0), filtered)

    zeros = jnp.zeros(residual.shape[0])
    initial = tuple(zeros for _ in range(9))
    inputs = (residual.T, noise_sd.T, observed.T, reset.T, loading.T, velocity_mean.T, offset_var.T)
    _, (terms, filtered) = jax.lax.scan(step, initial, inputs)
    return terms.T, filtered.T


def packed_offset_kalman(
    data: Mapping[str, object],
    residual: jnp.ndarray,
    loading: jnp.ndarray,
    velocity_mean: jnp.ndarray,
    noise_sd: jnp.ndarray,
    offset_var: jnp.ndarray,
    velocity_var: jnp.ndarray,
    innovation_variance: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    cells = data["lane_cells"]

    def lanes(values: jnp.ndarray, fill: float) -> jnp.ndarray:
        return jnp.concatenate([values, jnp.full(1, fill, dtype=values.dtype)])[cells]

    terms, filtered = offset_kalman_filter(
        lanes(residual, 0.0),
        lanes(noise_sd, 1.0),
        lanes(data["observed"], False),
        data["lane_reset"],
        lanes(loading, 0.0),
        lanes(velocity_mean, 0.0),
        velocity_var,
        lanes(offset_var, 0.0),
        innovation_variance,
    )
    slot = data["cell_slot"]
    return terms.reshape(-1)[slot], filtered.reshape(-1)[slot]


def robust_data(arrays: ClosingArrays, scales: CatchScales) -> dict[str, object]:
    return {**model_data(arrays), "catch_sigma": jnp.asarray(scales.catch_sigma), "catch_z": jnp.asarray(scales.z())}


def _group_effect_sites(params: dict[str, jnp.ndarray], spec: ModelSpec, sizes: Mapping[str, int]) -> None:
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


def robust_model(
    data: Mapping[str, object],
    spec: ModelSpec,
    error: ErrorModel,
    lambda_max: float,
    priors: PriorScales,
    grid: ShapeGrid,
    sizes: Mapping[str, int],
    n_covariates: int,
) -> None:
    n_episodes = data["covariates"].shape[0]
    n_rows = data["n_rows"]
    sites = {**top_level_priors(spec, priors, n_covariates), **error_priors(error, priors, lambda_max)}
    params: dict[str, jnp.ndarray] = {name: numpyro.sample(name, prior) for name, prior in sites.items()}
    _group_effect_sites(params, spec, sizes)
    if spec.shape == "free_shape":
        params["shape_increments"] = numpyro.sample("shape_increments", dist.Normal(0.0, 1.0).expand([n_rows - 1]).to_event(1))
    params["hazard_increments"] = numpyro.sample("hazard_increments", dist.Normal(0.0, 1.0).expand([n_rows - 1]).to_event(1))
    kappa, scale, gamma = error_values(params, error)
    start_sd = params["b_episode_sd"] * jnp.exp(gamma * data["catch_z"])
    start = numpyro.sample(START_SITE, dist.Normal(start_mean(params, spec, data), start_sd).to_event(1))
    noise = numpyro.sample("episode_z", dist.Normal(0.0, 1.0).expand([len(spec.dynamics), n_episodes]).to_event(2))
    values = episode_values(params, spec, priors, data, start, noise)
    inputs = latent_inputs(params, spec, grid, data, values, data["gap"])
    offset_var = jnp.square(scale * data["catch_sigma"])[data["episode"]]
    terms, filtered = packed_offset_kalman(
        data,
        inputs.residual,
        inputs.loading,
        inputs.velocity_mean,
        kappa * data["sigma"],
        offset_var,
        velocity_variance(params, spec),
        jnp.square(params["drift_sd"]) * data["step"],
    )
    numpyro.factor("longitudinal", terms.sum())
    logit = hazard_logit(params, priors, data, decision_gap(spec, inputs.base + filtered, data["gap"], data["observed"]))
    numpyro.factor("dropout", hazard_terms(logit, data["event"]).sum())


def dense_sites(spec: ModelSpec, error: ErrorModel, priors: PriorScales, lambda_max: float, n_covariates: int) -> tuple[str, ...]:
    return (*top_level_priors(spec, priors, n_covariates), *error_priors(error, priors, lambda_max))


def _initial_values(model: Callable[..., None], arguments: tuple[object, ...], settings: SamplerSettings) -> dict[str, jnp.ndarray]:
    guide = AutoNormal(model, init_loc_fn=init_to_median)
    svi = SVI(model, guide, Adam(INITIAL_FIT_LEARNING_RATE), Trace_ELBO())
    fit_key, draw_key = jax.random.split(jax.random.PRNGKey(settings.seed))
    result = svi.run(fit_key, settings.initial_fit_steps, *arguments, progress_bar=False)
    starts = []
    for key in jax.random.split(draw_key, settings.chains):
        with handlers.seed(rng_seed=key), handlers.substitute(data=result.params):
            values = guide(*arguments)
        starts.append(unconstrain_fn(model, arguments, {}, values))
    if settings.chains == 1:
        return starts[0]
    return {name: jnp.stack([start[name] for start in starts]) for name in starts[0]}


def run_protocol(
    model: Callable[..., None], arguments: tuple[object, ...], dense: tuple[str, ...], settings: SamplerSettings
) -> tuple[dict[str, np.ndarray], Diagnostics]:
    started = time.perf_counter()
    target_accept = settings.target_accept
    history: list[Check] = []
    while True:
        grouped, diagnostics = _sample(model, arguments, dense, settings, target_accept, started, history)
        if diagnostics.outcome != "raise_target":
            return grouped, replace(diagnostics, history=tuple(history))
        target_accept = raised_target(target_accept)


def _sample(
    model: Callable[..., None],
    arguments: tuple[object, ...],
    dense: tuple[str, ...],
    settings: SamplerSettings,
    target_accept: float,
    started: float,
    history: list[Check],
) -> tuple[dict[str, np.ndarray], Diagnostics]:
    mcmc = MCMC(
        NUTS(model, target_accept_prob=target_accept, dense_mass=[dense]),
        num_warmup=settings.warmup,
        num_samples=settings.draws,
        num_chains=settings.chains,
        chain_method=settings.chain_method,
        progress_bar=False,
    )
    fields = ("diverging", "num_steps", "potential_energy")
    mcmc.run(jax.random.PRNGKey(settings.seed), *arguments, init_params=_initial_values(model, arguments, settings), extra_fields=fields)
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
        mcmc.run(mcmc.post_warmup_state.rng_key, *arguments, extra_fields=fields)
        batches.append(mcmc.get_samples(group_by_chain=True))
        extras.append(mcmc.get_extra_fields(group_by_chain=True))


def fit_robust_model(
    arrays: ClosingArrays,
    spec: ModelSpec,
    error: ErrorModel,
    lambda_max: float,
    settings: SamplerSettings,
    scales: CatchScales | None = None,
    priors: PriorScales | None = None,
) -> RobustFit:
    chosen_scales = scales or fit_catch_scales(arrays)
    priors = priors or prior_scales(arrays)
    grid = shape_grid(arrays)
    n_covariates = arrays.covariates.shape[1]
    arguments = (robust_data(arrays, chosen_scales), spec, error, lambda_max, priors, grid, group_sizes(arrays.levels), n_covariates)
    grouped, diagnostics = run_protocol(robust_model, arguments, dense_sites(spec, error, priors, lambda_max, n_covariates), settings)
    samples = {name: values.reshape(values.shape[0] * values.shape[1], *values.shape[2:]) for name, values in grouped.items()}
    fit = ClosingFit(spec, priors, samples, diagnostics, arrays.levels, arrays.step_s, arrays.n_rows, settings.chains, grid)
    return RobustFit(with_error_constants(fit, error), error, lambda_max, chosen_scales)


def with_error_constants(fit: ClosingFit, error: ErrorModel) -> ClosingFit:
    samples = dict(fit.samples)
    n_draws = fit.n_draws
    if KAPPA_SITE not in samples:
        samples[KAPPA_SITE] = np.ones(n_draws)
    if LAMBDA_SITE not in samples:
        samples[LAMBDA_SITE] = np.full(n_draws, error.persistent_value if error.persistent == "fixed" else 0.0)
    if GAMMA_SITE not in samples:
        samples[GAMMA_SITE] = np.zeros(n_draws)
    return replace(fit, samples=samples)


def error_log_prior(robust: RobustFit) -> np.ndarray:
    total = np.zeros(robust.fit.n_draws)
    for name, prior in error_priors(robust.error, robust.fit.priors, robust.lambda_max).items():
        total += np.asarray(prior.log_prob(jnp.asarray(robust.fit.samples[name])))
    return total


@dataclass(frozen=True)
class RobustScore:
    log_density: np.ndarray
    mcse: np.ndarray


def robust_held_out_log_score(robust: RobustFit, arrays: ClosingArrays, scales: CatchScales, seed: int) -> RobustScore:
    fit = robust.fit
    data = dense_data(arrays)
    gap = jnp.asarray(arrays.gap)
    sigma = jnp.asarray(arrays.sigma)
    observed = jnp.asarray(arrays.observed)
    at_risk = jnp.asarray(arrays.at_risk)
    event = jnp.asarray(arrays.event)
    reset = dense_reset(arrays.gap.shape)
    first_observed = jnp.asarray(arrays.observed[:, 0])
    first_sigma = jnp.asarray(np.where(arrays.observed[:, 0], arrays.sigma[:, 0], 1.0))
    first_gap = jnp.asarray(np.where(arrays.observed[:, 0], arrays.gap[:, 0], 0.0))
    catch = jnp.asarray(scales.catch_sigma)
    z = jnp.asarray(scales.z())
    samples = group_effects(fit)
    keys = {"key": np.asarray(jax.random.split(jax.random.PRNGKey(seed), fit.n_draws))}
    error = robust.error

    def one(params: dict[str, jnp.ndarray], key: dict[str, jnp.ndarray]) -> jnp.ndarray:
        kappa, scale, gamma = error_values(params, error)
        prior_mean = start_mean(params, fit.spec, data)
        prior_sd = params["b_episode_sd"] * jnp.exp(gamma * z)
        first_variance = jnp.square(kappa * first_sigma) + jnp.square(scale * catch)
        precision = 1 / jnp.square(prior_sd) + jnp.where(first_observed, 1 / first_variance, 0.0)
        proposal_sd = 1 / jnp.sqrt(precision)
        proposal_mean = (prior_mean / jnp.square(prior_sd) + jnp.where(first_observed, first_gap / first_variance, 0.0)) / precision
        noise = jax.random.normal(key["key"], (len(fit.spec.dynamics) + 1, arrays.n_episodes))
        start = proposal_mean + proposal_sd * noise[0]
        values = episode_values(params, fit.spec, fit.priors, data, start, noise[1:])
        inputs = latent_inputs(params, fit.spec, fit.shape_grid, data, values, gap)
        terms, filtered = offset_kalman_filter(
            jnp.where(observed, inputs.residual, 0.0),
            kappa * sigma,
            observed,
            reset,
            inputs.loading,
            inputs.velocity_mean,
            velocity_variance(params, fit.spec),
            jnp.broadcast_to(jnp.square(scale * catch)[:, None], gap.shape),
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
    return RobustScore(np.asarray(log_mean), np.sqrt(relative_variance / fit.n_draws))


@dataclass(frozen=True)
class ErrorTruth:
    kappa: float
    scale: float
    gamma: float
    start_variance_step: float = 0.0
    step_quantile: float = 1.0
    smooth_length_s: float = 0.0


@dataclass(frozen=True)
class Simulated:
    arrays: ClosingArrays
    latent_gap: np.ndarray
    decision_row: np.ndarray


def _start_scale(truth: ErrorTruth, scales: CatchScales) -> np.ndarray:
    z = scales.z()
    stepped = np.sqrt(1 + truth.start_variance_step * (scales.catch_sigma > np.quantile(scales.catch_sigma, truth.step_quantile)))
    return np.exp(truth.gamma * z) * stepped


def smooth_error(rng: np.random.Generator, catch: np.ndarray, times_s: np.ndarray, length_s: float) -> np.ndarray:
    lags = np.subtract.outer(times_s, times_s)
    correlation = np.exp(-np.square(lags) / (2 * length_s**2))
    eigenvalues, vectors = np.linalg.eigh(correlation)
    root = vectors * np.sqrt(np.clip(eigenvalues, 0.0, None))
    unit = rng.normal(size=(len(catch), len(times_s))) @ root.T
    return catch[:, None] * unit


def simulate_catches(
    params: Mapping[str, np.ndarray | float],
    spec: ModelSpec,
    priors: PriorScales,
    grid: ShapeGrid,
    arrays: ClosingArrays,
    scales: CatchScales,
    truth: ErrorTruth,
    filter_error: tuple[float, float],
    seed: int,
    latents: Mapping[str, np.ndarray] | None = None,
) -> Simulated:
    rng = np.random.default_rng(seed)
    point = {name: jnp.asarray(value) for name, value in params.items()}
    data = dense_data(arrays)
    n_episodes, n_rows = arrays.gap.shape
    if latents is None:
        mean_start = np.asarray(start_mean(point, spec, data))
        start = mean_start + float(params["b_episode_sd"]) * _start_scale(truth, scales) * rng.normal(size=n_episodes)
        noise = rng.normal(size=(len(spec.dynamics), n_episodes))
    else:
        start = np.asarray(latents[START_SITE])
        noise = np.asarray(latents["episode_z"])
    values = episode_values(point, spec, priors, data, jnp.asarray(start), jnp.asarray(noise))
    drawn = dict(values)
    if "v" in values:
        drawn["v"] = values["v"] + jnp.sqrt(velocity_variance(point, spec)) * jnp.asarray(rng.normal(size=n_episodes))
    mean = np.asarray(mean_gap(point, spec, grid, data, drawn))
    increments = float(params["drift_sd"]) * math.sqrt(arrays.step_s) * rng.normal(size=(n_episodes, n_rows))
    increments[:, 0] = 0.0
    latent = mean + np.cumsum(increments, axis=1)
    offset = truth.scale * scales.catch_sigma * rng.normal(size=n_episodes)
    white = truth.kappa * arrays.sigma * rng.normal(size=(n_episodes, n_rows))
    smooth = smooth_error(rng, scales.catch_sigma, arrays.time_s, truth.smooth_length_s) if truth.smooth_length_s > 0 else 0.0
    measured = latent + offset[:, None] + white + smooth
    observed = arrays.observed & arrays.at_risk
    inputs = latent_inputs(point, spec, grid, data, values, jnp.asarray(measured))
    kappa, scale = filter_error
    _, filtered = offset_kalman_filter(
        jnp.where(jnp.asarray(observed), inputs.residual, 0.0),
        kappa * jnp.asarray(arrays.sigma),
        jnp.asarray(observed),
        dense_reset(arrays.gap.shape),
        inputs.loading,
        inputs.velocity_mean,
        velocity_variance(point, spec),
        jnp.broadcast_to(jnp.square(scale * jnp.asarray(scales.catch_sigma))[:, None], arrays.gap.shape),
        jnp.square(point["drift_sd"]) * arrays.step_s,
    )
    logit = np.asarray(hazard_logit(point, priors, data, decision_gap(spec, inputs.base + filtered, jnp.asarray(measured), observed)))
    decide = (rng.random(logit.shape) < 1 / (1 + np.exp(-logit))) & arrays.at_risk
    last = arrays.at_risk.sum(axis=1) - 1
    decided = decide.any(axis=1)
    first = np.where(decided, np.argmax(decide, axis=1), last)
    rows = np.arange(n_rows)[None, :]
    at_risk = rows <= first[:, None]
    event = np.zeros_like(at_risk)
    event[np.arange(n_episodes), first] = decided
    width = int(at_risk.sum(axis=1).max())
    kept = at_risk[:, :width] & arrays.observed[:, :width]
    simulated = replace(
        arrays,
        gap=np.where(kept, measured[:, :width], 0.0),
        sigma=np.where(kept, arrays.sigma[:, :width], 1.0),
        observed=kept,
        at_risk=at_risk[:, :width],
        event=event[:, :width],
    )
    return Simulated(simulated, latent, first)


def gap_reliability(fit: ClosingFit, error: ErrorModel, arrays: ClosingArrays, scales: CatchScales) -> dict[str, float]:
    kappa = float(np.median(fit.samples.get(KAPPA_SITE, np.ones(1))))
    scale = float(np.median(fit.samples.get(LAMBDA_SITE, np.zeros(1))))
    drift = float(np.median(fit.samples["drift_sd"]))
    n_episodes = arrays.n_episodes
    uu = np.zeros(n_episodes)
    ud = np.zeros(n_episodes)
    dd = np.square(scale * scales.catch_sigma)
    filtered = np.zeros(arrays.gap.shape)
    for row in range(arrays.n_rows):
        noise = np.square(kappa * arrays.sigma[:, row])
        total = uu + 2 * ud + dd + noise
        mask = arrays.observed[:, row]
        gain_u = np.where(mask, (uu + ud) / total, 0.0)
        gain_d = np.where(mask, (ud + dd) / total, 0.0)
        uu, ud, dd = uu - gain_u * (uu + ud), ud - gain_u * (ud + dd), dd - gain_d * (ud + dd)
        filtered[:, row] = uu
        uu = uu + drift**2 * arrays.step_s
    cells = arrays.at_risk & arrays.observed
    gap_variance = float(np.var(arrays.gap[cells]))
    white = float(np.mean(np.square(kappa * arrays.sigma[cells])))
    persistent = float(np.mean(np.square(scale * np.broadcast_to(scales.catch_sigma[:, None], arrays.gap.shape)[cells])))
    deviation = float(np.mean(filtered[cells]))
    return {
        "kappa_median": kappa,
        "lambda_median": scale,
        "observed_gap_variance": gap_variance,
        "mean_white_variance": white,
        "mean_persistent_variance": persistent,
        "reliability_observed_gap": 1 - (white + persistent) / gap_variance,
        "mean_filtered_deviation_variance_without_velocity": deviation,
        "reliability_filtered_deviation_without_velocity": 1 - deviation / gap_variance,
    }
