from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import special
from scipy.special import logsumexp

NUMERICAL_TOLERANCE = 1e-8
FIRST_NODES = 8
LAST_NODES = 256
BISECTION_STEPS = int(np.finfo(float).nmant) + 1


class QuadratureFailure(RuntimeError):
    pass


def hermite_rule(nodes: int) -> tuple[np.ndarray, np.ndarray]:
    points, weights = np.polynomial.hermite.hermgauss(nodes)
    return np.sqrt(2.0) * points, np.log(weights) - 0.5 * np.log(np.pi)


def log_normal_expectation(
    log_function: Callable[[np.ndarray], np.ndarray], sd: float | np.ndarray, mean: float | np.ndarray = 0.0
) -> np.ndarray:
    previous: np.ndarray | None = None
    nodes = FIRST_NODES
    while nodes <= LAST_NODES:
        points, log_weights = hermite_rule(nodes)
        values = np.asarray(log_function(np.asarray(mean)[..., None] + np.asarray(sd)[..., None] * points))
        current = logsumexp(values + log_weights, axis=-1)
        if previous is not None and np.all(np.abs(current - previous) < NUMERICAL_TOLERANCE):
            return current
        previous = current
        nodes *= 2
    raise QuadratureFailure(f"Gauss-Hermite rule did not settle within {NUMERICAL_TOLERANCE} at {LAST_NODES} nodes")


def adaptive_log_normal_expectation(
    log_function: Callable[[np.ndarray], np.ndarray], sd: float | np.ndarray, centre: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    previous: np.ndarray | None = None
    nodes = FIRST_NODES
    prior_sd = np.broadcast_to(np.asarray(sd, dtype=float), np.shape(centre))[..., None]
    while nodes <= LAST_NODES:
        points, log_weights = hermite_rule(nodes)
        values = np.asarray(centre)[..., None] + np.asarray(scale)[..., None] * points
        change = -0.5 * (values / prior_sd) ** 2 - np.log(prior_sd) + 0.5 * points**2 + np.log(np.asarray(scale)[..., None])
        current = logsumexp(np.asarray(log_function(values)) + change + log_weights, axis=-1)
        if previous is not None and np.all(np.abs(current - previous) < NUMERICAL_TOLERANCE):
            return current
        previous = current
        nodes *= 2
    raise QuadratureFailure(f"adaptive Gauss-Hermite rule did not settle within {NUMERICAL_TOLERANCE} at {LAST_NODES} nodes")


def decreasing_root(function: Callable[[np.ndarray], np.ndarray], low: np.ndarray, high: np.ndarray) -> np.ndarray:
    lower = np.array(low, dtype=float)
    upper = np.array(high, dtype=float)
    for _ in range(BISECTION_STEPS):
        middle = 0.5 * (lower + upper)
        positive = function(middle) > 0
        lower = np.where(positive, middle, lower)
        upper = np.where(positive, upper, middle)
    return 0.5 * (lower + upper)


def expit(values: np.ndarray | float) -> np.ndarray:
    return np.asarray(special.expit(np.asarray(values, dtype=float)))


def logit(values: np.ndarray | float) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    return np.log(array) - np.log1p(-array)
