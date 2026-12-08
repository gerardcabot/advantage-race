from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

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
from scipy.special import expit, logit

from advantage_race.cards_reliability import LOW_QUANTILE, LOWER, UPPER, Likelihood
from advantage_race.closing_model import (
    INITIAL_FIT_LEARNING_RATE,
    Check,
    Diagnostics,
    SamplerSettings,
    _check,
    _diagnostics,
    extension_size,
    next_action,
    raised_target,
)
from advantage_race.race_model import LOG_SCALE

EXTRA_FIELDS = ("diverging", "num_steps", "potential_energy")
GLOBAL_SITES = ("alpha", "tau", "sigma", "beta", "gamma")
Model = Callable[..., None]


@dataclass(frozen=True)
class PlayerData:
    likelihood: Likelihood
    players: tuple[Any, ...]
    n: np.ndarray
    mean: np.ndarray
    within_ss: float
    rows_player: np.ndarray
    rows_successes: np.ndarray
    rows_trials: np.ndarray
    design: np.ndarray
    player_covariate: np.ndarray | None = None

    @property
    def total(self) -> float:
        return float(self.n.sum())

    @property
    def league(self) -> float:
        return float(np.sum(self.mean * self.n) / self.total)


def player_data(
    likelihood: Likelihood,
    player: np.ndarray,
    y: np.ndarray,
    design: np.ndarray | None = None,
    player_covariate: np.ndarray | None = None,
) -> PlayerData:
    keys, index = np.unique(np.asarray(player), return_inverse=True)
    size = len(keys)
    y = np.asarray(y, dtype=float)
    n = np.bincount(index, minlength=size).astype(float)
    total = np.bincount(index, weights=y, minlength=size)
    mean = total / n
    within = float(np.sum((y - mean[index]) ** 2))
    if likelihood == "binomial" and (design is None or design.shape[1] == 0):
        rows_player, successes, trials, matrix = np.arange(size), total, n, np.zeros((size, 0))
    else:
        rows_player, successes, trials = index, y, np.ones(len(y))
        matrix = np.zeros((len(y), 0)) if design is None else np.asarray(design, dtype=float)
        matrix = matrix - matrix.mean(axis=0, keepdims=True) if matrix.shape[1] else matrix
    covariate = None
    if player_covariate is not None:
        values = np.asarray(player_covariate, dtype=float)
        covariate = values - values.mean()
    return PlayerData(likelihood, tuple(keys.tolist()), n, mean, within, rows_player, successes, trials, matrix, covariate)


def counts_data(players: Sequence[Any], successes: np.ndarray, trials: np.ndarray) -> PlayerData:
    successes = np.asarray(successes, dtype=float)
    trials = np.asarray(trials, dtype=float)
    size = len(trials)
    return PlayerData("binomial", tuple(players), trials, successes / trials, 0.0, np.arange(size), successes, trials, np.zeros((size, 0)))


def normal_model(data: Mapping[str, Any]) -> None:
    scale = data["scale"]
    alpha = numpyro.sample("alpha", dist.Normal(data["centre"], scale))
    tau = numpyro.sample("tau", dist.HalfNormal(scale))
    sigma = numpyro.sample("sigma", dist.HalfNormal(scale))
    z = numpyro.sample("z", dist.Normal(0.0, 1.0).expand([data["mean"].shape[0]]).to_event(1))
    level = alpha + tau * z
    if data["covariate"] is not None:
        gamma = numpyro.sample("gamma", dist.Normal(0.0, scale / data["covariate_sd"]))
        level = level + gamma * data["covariate"]
    numpyro.sample("means", dist.Normal(level, sigma / jnp.sqrt(data["n"])), obs=data["mean"])
    numpyro.factor("within", -data["within_dof"] * jnp.log(sigma) - data["within_ss"] / (2 * sigma**2))


def binomial_model(data: Mapping[str, Any]) -> None:
    alpha = numpyro.sample("alpha", dist.Normal(data["centre"], LOG_SCALE))
    tau = numpyro.sample("tau", dist.HalfNormal(LOG_SCALE))
    z = numpyro.sample("z", dist.Normal(0.0, 1.0).expand([data["players"]]).to_event(1))
    level = alpha + tau * z
    if data["covariate"] is not None:
        gamma = numpyro.sample("gamma", dist.Normal(0.0, LOG_SCALE / data["covariate_sd"]))
        level = level + gamma * data["covariate"]
    eta = level[data["rows_player"]]
    if data["design"].shape[1]:
        beta = numpyro.sample("beta", dist.Normal(0.0, LOG_SCALE).expand([data["design"].shape[1]]).to_event(1))
        eta = eta + data["design"] @ beta
    numpyro.sample("y", dist.Binomial(total_count=data["trials"], logits=eta), obs=data["successes"])


def covariate_arrays(data: PlayerData) -> tuple[Any, float]:
    if data.player_covariate is None:
        return None, 1.0
    spread = float(np.std(data.player_covariate))
    return jnp.asarray(data.player_covariate), spread if spread > 0 else 1.0


def model_arguments(data: PlayerData) -> tuple[Model, dict[str, Any]]:
    covariate, covariate_sd = covariate_arrays(data)
    if data.likelihood == "normal":
        spread = float(np.sqrt(np.sum(data.n * data.mean**2) / data.total - data.league**2 + data.within_ss / data.total))
        return normal_model, {
            "centre": data.league,
            "scale": spread if spread > 0 else 1.0,
            "mean": jnp.asarray(data.mean),
            "n": jnp.asarray(data.n),
            "within_ss": data.within_ss,
            "within_dof": data.total - len(data.n),
            "covariate": covariate,
            "covariate_sd": covariate_sd,
        }
    share = float(np.clip(data.league, 1.0 / (data.total + 1), 1 - 1.0 / (data.total + 1)))
    return binomial_model, {
        "centre": float(logit(share)),
        "players": len(data.n),
        "rows_player": jnp.asarray(data.rows_player),
        "successes": jnp.asarray(data.rows_successes),
        "trials": jnp.asarray(data.rows_trials).astype(int),
        "design": jnp.asarray(data.design),
        "covariate": covariate,
        "covariate_sd": covariate_sd,
    }


@dataclass(frozen=True)
class Fit:
    samples: dict[str, np.ndarray]
    diagnostics: Diagnostics


def initial_values(model: Model, arguments: tuple[Any, ...], settings: SamplerSettings) -> dict[str, jnp.ndarray]:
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


def sample_once(
    model: Model,
    arguments: tuple[Any, ...],
    settings: SamplerSettings,
    dense: Sequence[str],
    target_accept: float,
    started: float,
    history: list[Check],
) -> tuple[dict[str, np.ndarray], Diagnostics]:
    kernel = NUTS(model, target_accept_prob=target_accept, dense_mass=[tuple(dense)] if dense else False)
    mcmc = MCMC(
        kernel,
        num_warmup=settings.warmup,
        num_samples=settings.draws,
        num_chains=settings.chains,
        chain_method=settings.chain_method,
        progress_bar=False,
    )
    starts = initial_values(model, arguments, settings)
    mcmc.run(jax.random.PRNGKey(settings.seed), *arguments, init_params=starts, extra_fields=EXTRA_FIELDS)
    batches = [mcmc.get_samples(group_by_chain=True)]
    extras = [mcmc.get_extra_fields(group_by_chain=True)]
    while True:
        grouped = {name: np.concatenate([np.asarray(batch[name]) for batch in batches], axis=1) for name in batches[0]}
        divergences = int(sum(np.asarray(extra["diverging"]).sum() for extra in extras))
        steps = float(np.mean(np.concatenate([np.asarray(extra["num_steps"]).ravel() for extra in extras])))
        energy = np.concatenate([np.asarray(extra["potential_energy"]) for extra in extras], axis=1).mean(axis=1)
        diagnostics = _diagnostics(grouped, divergences, time.perf_counter() - started, steps, target_accept, energy, settings)
        action = next_action(diagnostics, settings)
        history.append(_check(diagnostics, action))
        if action != "extend":
            return grouped, replace(diagnostics, outcome=action)
        mcmc.post_warmup_state = mcmc.last_state
        mcmc.num_samples = extension_size(diagnostics, settings)
        mcmc.run(mcmc.post_warmup_state.rng_key, *arguments, extra_fields=EXTRA_FIELDS)
        batches.append(mcmc.get_samples(group_by_chain=True))
        extras.append(mcmc.get_extra_fields(group_by_chain=True))


def fit_nuts(model: Model, arguments: tuple[Any, ...], settings: SamplerSettings, dense: Sequence[str]) -> Fit:
    started = time.perf_counter()
    target = settings.target_accept
    history: list[Check] = []
    grouped, diagnostics = sample_once(model, arguments, settings, dense, target, started, history)
    while diagnostics.outcome == "raise_target":
        target = raised_target(target)
        grouped, diagnostics = sample_once(model, arguments, settings, dense, target, started, history)
    samples = {name: values.reshape(values.shape[0] * values.shape[1], *values.shape[2:]) for name, values in grouped.items()}
    return Fit(samples, replace(diagnostics, history=tuple(history)))


def fit_player_model(data: PlayerData, settings: SamplerSettings) -> Fit:
    model, arguments = model_arguments(data)
    dense = [name for name in GLOBAL_SITES if name in ("alpha", "tau") or (name == "sigma" and data.likelihood == "normal")]
    if data.player_covariate is not None:
        dense.append("gamma")
    return fit_nuts(model, (arguments,), settings, dense)


def interval(values: np.ndarray) -> dict[str, float]:
    low, high = np.quantile(values, [LOWER, UPPER])
    return {"mean": float(np.mean(values)), "median": float(np.median(values)), "low": float(low), "high": float(high)}


def binomial_shrinkage(alpha: np.ndarray, tau: np.ndarray, n: np.ndarray) -> np.ndarray:
    rate = expit(np.asarray(alpha, dtype=float))[:, None]
    between = np.square(np.asarray(tau, dtype=float))[:, None]
    within = 1.0 / (np.asarray(n, dtype=float)[None, :] * rate * (1 - rate))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.asarray(n)[None, :] > 0, between / (between + within), 0.0).mean(axis=0)


def binomial_shrinkage_at(alpha: np.ndarray, tau2: float, n: np.ndarray) -> np.ndarray:
    return binomial_shrinkage(alpha, np.full(len(alpha), np.sqrt(max(tau2, 0.0))), n)


def diagnostics_summary(diagnostics: Diagnostics) -> dict[str, Any]:
    return {
        "passed": bool(diagnostics.passed),
        "outcome": diagnostics.outcome,
        "max_rhat": diagnostics.max_rhat,
        "min_ess_bulk": diagnostics.min_ess_bulk,
        "min_ess_tail": diagnostics.min_ess_tail,
        "divergences": diagnostics.divergences,
        "worst_rhat_site": diagnostics.worst_rhat_site,
        "worst_ess_site": diagnostics.worst_ess_site,
        "draws_per_chain": diagnostics.draws_per_chain,
        "target_accept": diagnostics.target_accept,
        "runtime_s": diagnostics.runtime_s,
        "history": [
            {
                "target_accept": check.target_accept,
                "draws_per_chain": check.draws_per_chain,
                "max_rhat": check.max_rhat,
                "min_ess_bulk": check.min_ess_bulk,
                "min_ess_tail": check.min_ess_tail,
                "divergences": check.divergences,
                "action": check.action,
            }
            for check in diagnostics.history
        ],
    }


def player_draws(fit: Fit, data: PlayerData) -> np.ndarray:
    alpha = np.asarray(fit.samples["alpha"], dtype=float)
    tau = np.asarray(fit.samples["tau"], dtype=float)
    level = alpha[:, None] + tau[:, None] * np.asarray(fit.samples["z"], dtype=float)
    if data.player_covariate is not None:
        level = level + np.asarray(fit.samples["gamma"], dtype=float)[:, None] * data.player_covariate[None, :]
    return expit(level) if data.likelihood == "binomial" else level


def model_reliability(fit: Fit, data: PlayerData, n: np.ndarray | float) -> np.ndarray:
    n = np.atleast_1d(np.asarray(n, dtype=float))
    tau = np.asarray(fit.samples["tau"], dtype=float)
    if data.likelihood == "binomial":
        return binomial_shrinkage(np.asarray(fit.samples["alpha"], dtype=float), tau, n)
    tau2 = float(np.median(tau)) ** 2
    sigma2 = float(np.median(np.asarray(fit.samples["sigma"], dtype=float))) ** 2
    return tau2 / (tau2 + sigma2 / n)


def unit_at_median(fit: Fit, data: PlayerData) -> float:
    if data.likelihood == "binomial":
        rate = float(expit(np.median(np.asarray(fit.samples["alpha"], dtype=float))))
        return 1.0 / (rate * (1 - rate))
    return float(np.median(np.asarray(fit.samples["sigma"], dtype=float))) ** 2


def summarise_fit(
    fit: Fit,
    data: PlayerData,
    harmonic_n: float,
    median_n: float,
    transform: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict[str, Any]:
    values = player_draws(fit, data)
    shown = transform(values) if transform is not None else values
    low, high = np.quantile(shown, [LOWER, UPPER], axis=0)
    alpha = np.asarray(fit.samples["alpha"], dtype=float)
    tau = np.asarray(fit.samples["tau"], dtype=float)
    league = expit(alpha) if data.likelihood == "binomial" else alpha
    league_shown = transform(league) if transform is not None else league
    tau2_median = float(np.median(tau)) ** 2
    unit = unit_at_median(fit, data)
    result: dict[str, Any] = {
        "likelihood": data.likelihood,
        "diagnostics": diagnostics_summary(fit.diagnostics),
        "converged": bool(fit.diagnostics.passed),
        "league": interval(league_shown),
        "alpha": interval(alpha),
        "tau": interval(tau),
        "tau2_low_posterior": float(np.quantile(tau**2, LOW_QUANTILE)),
        "sigma": interval(np.asarray(fit.samples["sigma"], dtype=float)) if "sigma" in fit.samples else None,
        "n_star": float(unit / tau2_median) if tau2_median > 0 else float("inf"),
        "model_reliability": {
            "harmonic": float(model_reliability(fit, data, harmonic_n)[0]),
            "median": float(model_reliability(fit, data, median_n)[0]),
            "harmonic_n": harmonic_n,
            "median_n": median_n,
        },
        "players": {
            "player_id": list(data.players),
            "n": data.n.tolist(),
            "raw_mean": (transform(data.mean) if transform is not None else data.mean).tolist(),
            "mean": shown.mean(axis=0).tolist(),
            "low": low.tolist(),
            "high": high.tolist(),
            "reliability": model_reliability(fit, data, data.n).tolist(),
        },
    }
    if "beta" in fit.samples:
        result["beta"] = [interval(column) for column in np.asarray(fit.samples["beta"], dtype=float).T]
    if "gamma" in fit.samples:
        result["gamma"] = interval(np.asarray(fit.samples["gamma"], dtype=float))
    return result


def tau_draws(fit: Fit) -> np.ndarray:
    return np.asarray(fit.samples["tau"], dtype=float)
