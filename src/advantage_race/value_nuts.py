from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
from numpyro import handlers
from numpyro.infer import MCMC, NUTS, SVI, Trace_ELBO, init_to_median
from numpyro.infer.autoguide import AutoNormal
from numpyro.infer.util import unconstrain_fn
from numpyro.optim import Adam

from advantage_race.closing_model import (
    COVERAGE,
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

Model = Callable[..., None]
EXTRA_FIELDS = ("diverging", "num_steps", "potential_energy")
LOWER = (1 - COVERAGE) / 2
UPPER = 1 - LOWER


@dataclass(frozen=True)
class NutsFit:
    samples: dict[str, np.ndarray]
    diagnostics: Diagnostics
    n_chains: int

    @property
    def n_draws(self) -> int:
        return int(next(iter(self.samples.values())).shape[0])

    @property
    def passed(self) -> bool:
        return bool(self.diagnostics.passed)

    def by_chain(self, name: str) -> np.ndarray:
        values = self.samples[name]
        return values.reshape(self.n_chains, values.shape[0] // self.n_chains, *values.shape[1:])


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


def _sample(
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
    mcmc.run(
        jax.random.PRNGKey(settings.seed), *arguments, init_params=initial_values(model, arguments, settings), extra_fields=EXTRA_FIELDS
    )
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


def fit_nuts(model: Model, arguments: tuple[Any, ...], settings: SamplerSettings, dense: Sequence[str] = ()) -> NutsFit:
    started = time.perf_counter()
    target_accept = settings.target_accept
    history: list[Check] = []
    grouped, diagnostics = _sample(model, arguments, settings, dense, target_accept, started, history)
    while diagnostics.outcome == "raise_target":
        target_accept = raised_target(target_accept)
        grouped, diagnostics = _sample(model, arguments, settings, dense, target_accept, started, history)
    diagnostics = replace(diagnostics, history=tuple(history))
    samples = {name: values.reshape(values.shape[0] * values.shape[1], *values.shape[2:]) for name, values in grouped.items()}
    return NutsFit(samples=samples, diagnostics=diagnostics, n_chains=settings.chains)


def diagnostics_summary(fit: NutsFit) -> dict[str, Any]:
    item = fit.diagnostics
    return {
        "passed": bool(item.passed),
        "outcome": item.outcome,
        "max_rhat": item.max_rhat,
        "min_ess_bulk": item.min_ess_bulk,
        "min_ess_tail": item.min_ess_tail,
        "divergences": item.divergences,
        "draws_per_chain": item.draws_per_chain,
        "target_accept": item.target_accept,
        "runtime_s": item.runtime_s,
    }


def monte_carlo_se(values: np.ndarray, method: str = "mean", prob: float | None = None) -> float:
    return float(np.asarray(az.mcse(values, method=method, prob=prob)))


def interval(values: np.ndarray) -> dict[str, float]:
    low, high = np.quantile(values, [LOWER, UPPER])
    return {"mean": float(np.mean(values)), "median": float(np.median(values)), "low": float(low), "high": float(high)}


def thinned(n_draws: int, count: int) -> np.ndarray:
    return np.unique(np.linspace(0, n_draws - 1, min(count, n_draws)).round().astype(int))
