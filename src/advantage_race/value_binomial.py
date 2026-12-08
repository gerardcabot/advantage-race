from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from scipy import sparse
from scipy.linalg import cho_solve
from scipy.stats import halfnorm, norm

from advantage_race.closing_model import SamplerSettings
from advantage_race.race_map import (
    INITIAL_PRECISION,
    LAML_TOLERANCE,
    MAX_NEWTON_STEPS,
    MAX_OUTER_ITERATIONS,
    MIN_STEP_FRACTION,
    NEWTON_DECREMENT_TOLERANCE,
    PRECISION_BOUNDS,
    MapFailure,
    cholesky,
    log_determinant,
)
from advantage_race.race_model import LOG_SCALE
from advantage_race.value_nuts import NutsFit, fit_nuts

FIXED_SITE = "fixed"


@dataclass(frozen=True)
class Block:
    name: str
    columns: np.ndarray


@dataclass(frozen=True)
class Layout:
    matrix: sparse.csr_matrix
    successes: np.ndarray
    trials: np.ndarray
    blocks: tuple[Block, ...]
    fixed_precision: np.ndarray
    prior_mean: np.ndarray
    names: tuple[str, ...] = ()

    @property
    def width(self) -> int:
        return int(self.matrix.shape[1])

    @property
    def fixed_columns(self) -> np.ndarray:
        taken = np.concatenate([block.columns for block in self.blocks]) if self.blocks else np.zeros(0, dtype=int)
        return np.setdiff1d(np.arange(self.width), taken)

    def column(self, name: str) -> int:
        return self.names.index(name)


@dataclass(frozen=True)
class BinomialFit:
    coefficients: np.ndarray
    precision: dict[str, float]
    covariance: np.ndarray
    laml: float
    converged: bool
    outer_iterations: int
    newton_steps: int
    max_laml_decrease: float
    failure: str | None
    runtime_s: float
    history: tuple[float, ...] = field(default_factory=tuple)

    def sd(self, block: str) -> float:
        return float(1 / np.sqrt(self.precision[block])) if block in self.precision else 0.0


def penalty(layout: Layout, precision: Mapping[str, float]) -> np.ndarray:
    values = layout.fixed_precision.astype(float).copy()
    for block in layout.blocks:
        values[block.columns] = precision[block.name]
    return values


def log_likelihood(layout: Layout, coefficients: np.ndarray) -> float:
    eta = layout.matrix @ coefficients
    return float(layout.successes @ eta - layout.trials @ np.logaddexp(0.0, eta))


def penalised_objective(layout: Layout, coefficients: np.ndarray, weights: np.ndarray) -> float:
    return log_likelihood(layout, coefficients) - 0.5 * float(weights @ np.square(coefficients - layout.prior_mean))


def gradient_and_hessian(layout: Layout, coefficients: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    eta = layout.matrix @ coefficients
    probability = 1.0 / (1.0 + np.exp(-eta))
    gradient = layout.matrix.T @ (layout.successes - layout.trials * probability) - weights * (coefficients - layout.prior_mean)
    curvature = layout.trials * probability * (1.0 - probability)
    hessian = (layout.matrix.T @ layout.matrix.multiply(curvature[:, None])).toarray()
    hessian[np.diag_indices_from(hessian)] += weights
    return gradient, hessian


def newton(layout: Layout, coefficients: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, int, tuple[np.ndarray, bool]]:
    current = penalised_objective(layout, coefficients, weights)
    for step in range(1, MAX_NEWTON_STEPS + 1):
        gradient, hessian = gradient_and_hessian(layout, coefficients, weights)
        factor = cholesky(hessian)
        direction = cho_solve(factor, gradient)
        if float(gradient @ direction) < NEWTON_DECREMENT_TOLERANCE:
            return coefficients, step, factor
        fraction = 1.0
        while True:
            candidate = coefficients + fraction * direction
            value = penalised_objective(layout, candidate, weights)
            if np.isfinite(value) and value >= current:
                break
            fraction /= 2
            if fraction < MIN_STEP_FRACTION:
                raise MapFailure("Newton step halving could not increase the penalised log-likelihood")
        coefficients = candidate
        current = value
    raise MapFailure(f"Newton did not converge in {MAX_NEWTON_STEPS} steps")


def precision_update(
    blocks: Sequence[Block], precision: Mapping[str, float], coefficients: np.ndarray, diagonal: np.ndarray
) -> dict[str, float]:
    low, high = PRECISION_BOUNDS
    updated = {}
    for block in blocks:
        current = precision[block.name]
        numerator = len(block.columns) / current - float(diagonal[block.columns].sum())
        denominator = float(np.square(coefficients[block.columns]).sum())
        proposal = current * numerator / denominator if denominator > 0 and numerator > 0 else high
        updated[block.name] = float(np.clip(proposal, low, high))
    return updated


def laplace_evidence(layout: Layout, coefficients: np.ndarray, weights: np.ndarray, factor: tuple[np.ndarray, bool]) -> float:
    positive = weights[weights > 0]
    return penalised_objective(layout, coefficients, weights) + 0.5 * float(np.log(positive).sum()) - 0.5 * log_determinant(factor)


def fit_binomial_map(layout: Layout, start: np.ndarray | None = None) -> BinomialFit:
    started = time.perf_counter()
    precision = {block.name: INITIAL_PRECISION for block in layout.blocks}
    coefficients = layout.prior_mean.astype(float).copy() if start is None else start.astype(float).copy()
    previous = -np.inf
    history: list[float] = []
    newton_steps = 0
    largest_decrease = 0.0
    laml = float("nan")
    covariance = np.full((layout.width, layout.width), np.nan)

    def result(converged: bool, outer: int, failure: str | None) -> BinomialFit:
        elapsed = time.perf_counter() - started
        return BinomialFit(
            coefficients, precision, covariance, laml, converged, outer, newton_steps, largest_decrease, failure, elapsed, tuple(history)
        )

    try:
        for outer in range(1, MAX_OUTER_ITERATIONS + 1):
            weights = penalty(layout, precision)
            coefficients, steps, factor = newton(layout, coefficients, weights)
            newton_steps += steps
            laml = laplace_evidence(layout, coefficients, weights, factor)
            history.append(laml)
            if np.isfinite(previous):
                largest_decrease = max(largest_decrease, previous - laml)
            covariance = cho_solve(factor, np.eye(layout.width))
            if abs(laml - previous) < LAML_TOLERANCE or not layout.blocks:
                return result(True, outer, None)
            previous = laml
            precision = precision_update(layout.blocks, precision, coefficients, np.diag(covariance))
    except MapFailure as failure:
        return result(False, len(history), str(failure))
    return result(False, MAX_OUTER_ITERATIONS, f"no convergence in {MAX_OUTER_ITERATIONS} iterations")


def laplace_draws(fit: BinomialFit, n_draws: int, rng: np.random.Generator) -> np.ndarray:
    return rng.multivariate_normal(fit.coefficients, fit.covariance, size=n_draws, method="cholesky")


def model_data(layout: Layout) -> dict[str, Any]:
    fixed = layout.fixed_columns
    dense = layout.matrix.toarray()
    return {
        "fixed_matrix": jnp.asarray(dense[:, fixed]),
        "prior_mean": jnp.asarray(layout.prior_mean[fixed]),
        "prior_sd": jnp.asarray(1.0 / np.sqrt(layout.fixed_precision[fixed])),
        "blocks": tuple((block.name, jnp.asarray(dense[:, block.columns])) for block in layout.blocks),
        "successes": jnp.asarray(layout.successes),
        "trials": jnp.asarray(layout.trials).astype(int),
    }


def binomial_model(data: Mapping[str, Any], scale: float) -> None:
    fixed = numpyro.sample(FIXED_SITE, dist.Normal(data["prior_mean"], data["prior_sd"]).to_event(1))
    eta = data["fixed_matrix"] @ fixed
    for name, matrix in data["blocks"]:
        sd = numpyro.sample(f"{name}_sd", dist.HalfNormal(scale))
        z = numpyro.sample(f"{name}_z", dist.Normal(0.0, 1.0).expand([matrix.shape[1]]).to_event(1))
        eta = eta + matrix @ (sd * z)
    numpyro.sample("outcome", dist.Binomial(total_count=data["trials"], logits=eta), obs=data["successes"])


def fit_binomial_nuts(layout: Layout, settings: SamplerSettings, scale: float | None = None) -> NutsFit:
    if np.any(layout.fixed_precision[layout.fixed_columns] <= 0):
        raise ValueError("every fixed coefficient needs a proper prior for NUTS")
    dense = (FIXED_SITE, *(f"{block.name}_sd" for block in layout.blocks))
    return fit_nuts(binomial_model, (model_data(layout), LOG_SCALE if scale is None else scale), settings, dense)


def nuts_coefficients(fit: NutsFit, layout: Layout) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    draws = np.zeros((fit.n_draws, layout.width))
    draws[:, layout.fixed_columns] = np.asarray(fit.samples[FIXED_SITE], dtype=float)
    sds = {}
    for block in layout.blocks:
        sd = np.asarray(fit.samples[f"{block.name}_sd"], dtype=float)
        draws[:, block.columns] = sd[:, None] * np.asarray(fit.samples[f"{block.name}_z"], dtype=float)
        sds[block.name] = sd
    return draws, sds


def log_prior(fit: NutsFit, layout: Layout, scale: float) -> np.ndarray:
    fixed = layout.fixed_columns
    total = norm.logpdf(fit.samples[FIXED_SITE], layout.prior_mean[fixed], 1.0 / np.sqrt(layout.fixed_precision[fixed])).sum(axis=1)
    for block in layout.blocks:
        total = total + halfnorm.logpdf(fit.samples[f"{block.name}_sd"], scale=scale)
    return np.asarray(total, dtype=float)
