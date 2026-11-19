from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.special import logsumexp

from advantage_race.race_model import LOG_SCALE, ModelShape, Params, RaceDesign

LAML_TOLERANCE = 1e-6
MAX_OUTER_ITERATIONS = 500
NEWTON_DECREMENT_TOLERANCE = 1e-9
MAX_NEWTON_STEPS = 100
MIN_STEP_FRACTION = float(np.finfo(float).eps)
PRECISION_BOUNDS = (1e-8, 1e8)
INITIAL_PRECISION = 1.0


class MapFailure(RuntimeError):
    pass


@dataclass(frozen=True)
class Block:
    name: str
    cause: int
    columns: np.ndarray
    unit: float


@dataclass(frozen=True)
class MapLayout:
    matrix: np.ndarray
    blocks: tuple[Block, ...]
    fixed_precision: np.ndarray
    prior_mean: np.ndarray
    walk: np.ndarray
    fixed: np.ndarray
    group_columns: dict[str, np.ndarray]
    bases: dict[str, np.ndarray]
    n_causes: int

    @property
    def width(self) -> int:
        return int(self.matrix.shape[1])


@dataclass(frozen=True)
class MapFit:
    coefficients: np.ndarray
    precision: dict[tuple[str, int], float]
    covariance_diagonal: np.ndarray
    laml: float
    converged: bool
    outer_iterations: int
    newton_steps: int
    max_laml_decrease: float
    failure: str | None
    runtime_s: float
    layout_width: int
    history: tuple[float, ...] = field(default_factory=tuple)

    def sd(self, block: str, n_causes: int) -> np.ndarray:
        return np.array(
            [1 / math.sqrt(self.precision[(block, cause)]) if (block, cause) in self.precision else 0.0 for cause in range(n_causes)]
        )


def zero_sum_basis(size: int) -> np.ndarray:
    if size < 2:
        return np.zeros((size, 0))
    centring = np.eye(size) - 1.0 / size
    vectors, values, _ = np.linalg.svd(centring)
    return vectors[:, : size - 1] * np.sign(values[: size - 1])[None, :]


def map_layout(design: RaceDesign, shape: ModelShape) -> MapLayout:
    n = len(design.row)
    rows = np.minimum(design.row, shape.n_rows - 1)
    walk = (np.arange(shape.n_rows - 1)[None, :] < rows[:, None]).astype(float)
    pieces = [np.ones((n, 1)), walk, design.fixed]
    offset = 1 + walk.shape[1] + design.fixed.shape[1]
    walk_columns = np.arange(1, 1 + walk.shape[1])
    fixed_columns = np.arange(1 + walk.shape[1], offset)
    group_columns: dict[str, np.ndarray] = {}
    bases: dict[str, np.ndarray] = {}
    for group, size in zip(shape.group_names, shape.sizes, strict=True):
        basis = zero_sum_basis(size)
        codes = design.groups[group]
        indicator = np.zeros((n, size))
        seen = codes < size
        indicator[np.flatnonzero(seen), codes[seen]] = 1.0
        pieces.append(indicator @ basis)
        group_columns[group] = np.arange(offset, offset + basis.shape[1])
        bases[group] = basis
        offset += basis.shape[1]
    matrix = np.column_stack(pieces)
    blocks: list[Block] = []
    fixed_precision = np.zeros((shape.n_causes, matrix.shape[1]))
    prior_mean = np.zeros((shape.n_causes, matrix.shape[1]))
    for cause in range(shape.n_causes):
        fixed_precision[cause, 0] = 1 / LOG_SCALE**2
        prior_mean[cause, 0] = shape.centres[cause]
        fixed_precision[cause, fixed_columns[list(shape.unpenalised)]] = 1 / LOG_SCALE**2
        if len(walk_columns):
            blocks.append(Block("walk", cause, walk_columns, 1 / shape.step_s))
        if shape.smooth:
            blocks.append(Block("smooth", cause, fixed_columns[list(shape.smooth)], 1.0))
        for group in shape.group_names:
            if len(group_columns[group]):
                blocks.append(Block(group, cause, group_columns[group], 1.0))
    return MapLayout(matrix, tuple(blocks), fixed_precision, prior_mean, walk_columns, fixed_columns, group_columns, bases, shape.n_causes)


def penalty(layout: MapLayout, precision: dict[tuple[str, int], float]) -> np.ndarray:
    values = layout.fixed_precision.copy()
    for block in layout.blocks:
        values[block.cause, block.columns] = precision[(block.name, block.cause)] * block.unit
    return values


def probabilities(eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    full = np.concatenate([np.zeros((eta.shape[0], 1)), eta], axis=1)
    log_norm = logsumexp(full, axis=1)
    return np.exp(eta - log_norm[:, None]), log_norm


def log_likelihood(layout: MapLayout, coefficients: np.ndarray, outcome: np.ndarray) -> float:
    eta = layout.matrix @ coefficients.T
    _, log_norm = probabilities(eta)
    return float((outcome * eta).sum() - log_norm.sum())


def penalised_objective(layout: MapLayout, coefficients: np.ndarray, outcome: np.ndarray, weights: np.ndarray) -> float:
    return log_likelihood(layout, coefficients, outcome) - 0.5 * float((weights * np.square(coefficients - layout.prior_mean)).sum())


def gradient_and_hessian(
    layout: MapLayout, coefficients: np.ndarray, outcome: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    matrix = layout.matrix
    width = layout.width
    n_causes = layout.n_causes
    probability, _ = probabilities(matrix @ coefficients.T)
    gradient = (matrix.T @ (outcome - probability)).T - weights * (coefficients - layout.prior_mean)
    hessian = np.zeros((n_causes * width, n_causes * width))
    for first in range(n_causes):
        for second in range(first, n_causes):
            weight = probability[:, first] * ((first == second) - probability[:, second])
            block = matrix.T @ (weight[:, None] * matrix)
            hessian[first * width : (first + 1) * width, second * width : (second + 1) * width] = block
            if first != second:
                hessian[second * width : (second + 1) * width, first * width : (first + 1) * width] = block
    hessian[np.diag_indices_from(hessian)] += weights.reshape(-1)
    return gradient, hessian


def cholesky(hessian: np.ndarray) -> tuple[np.ndarray, bool]:
    try:
        factor = cho_factor(hessian, lower=True, check_finite=True)
    except (LinAlgError, ValueError) as error:
        raise MapFailure(f"Cholesky factorisation failed: {error}") from error
    diagonal = np.diag(factor[0])
    if not np.all(np.isfinite(diagonal)) or not np.all(diagonal > 0):
        raise MapFailure("Cholesky factor has a non-finite or non-positive diagonal")
    return factor


def log_determinant(factor: tuple[np.ndarray, bool]) -> float:
    return 2.0 * float(np.log(np.diag(factor[0])).sum())


def newton(
    layout: MapLayout, coefficients: np.ndarray, outcome: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, int, tuple[np.ndarray, bool]]:
    current = penalised_objective(layout, coefficients, outcome, weights)
    for step in range(1, MAX_NEWTON_STEPS + 1):
        gradient, hessian = gradient_and_hessian(layout, coefficients, outcome, weights)
        factor = cholesky(hessian)
        direction = cho_solve(factor, gradient.reshape(-1)).reshape(coefficients.shape)
        decrement = float(gradient.reshape(-1) @ direction.reshape(-1))
        if decrement < NEWTON_DECREMENT_TOLERANCE:
            return coefficients, step, factor
        fraction = 1.0
        while True:
            candidate = coefficients + fraction * direction
            value = penalised_objective(layout, candidate, outcome, weights)
            if np.isfinite(value) and value >= current:
                break
            fraction /= 2
            if fraction < MIN_STEP_FRACTION:
                raise MapFailure("Newton step halving could not increase the penalised log-likelihood")
        coefficients = candidate
        current = value
    raise MapFailure(f"Newton did not converge in {MAX_NEWTON_STEPS} steps")


def outcome_matrix(design: RaceDesign) -> np.ndarray:
    outcome = np.zeros((len(design.cause), design.n_causes))
    events = design.cause > 0
    outcome[np.flatnonzero(events), design.cause[events] - 1] = 1.0
    return outcome


def fit_race_map(design: RaceDesign, shape: ModelShape) -> MapFit:
    started = time.perf_counter()
    layout = map_layout(design, shape)
    outcome = outcome_matrix(design)
    precision = {(block.name, block.cause): INITIAL_PRECISION for block in layout.blocks}
    coefficients = layout.prior_mean.copy()
    previous = -np.inf
    history: list[float] = []
    newton_steps = 0
    largest_decrease = 0.0
    laml = float("nan")
    diagonal = np.full(coefficients.size, np.nan)
    try:
        for outer in range(1, MAX_OUTER_ITERATIONS + 1):
            weights = penalty(layout, precision)
            coefficients, steps, factor = newton(layout, coefficients, outcome, weights)
            newton_steps += steps
            laml = (
                penalised_objective(layout, coefficients, outcome, weights)
                + 0.5 * float(np.log(weights).sum())
                - 0.5 * log_determinant(factor)
            )
            history.append(laml)
            if np.isfinite(previous):
                largest_decrease = max(largest_decrease, previous - laml)
            diagonal = np.diag(cho_solve(factor, np.eye(coefficients.size)))
            if abs(laml - previous) < LAML_TOLERANCE:
                return MapFit(
                    coefficients,
                    precision,
                    diagonal,
                    laml,
                    True,
                    outer,
                    newton_steps,
                    largest_decrease,
                    None,
                    time.perf_counter() - started,
                    layout.width,
                    tuple(history),
                )
            previous = laml
            precision = fellner_schall(layout, precision, coefficients, diagonal)
    except MapFailure as failure:
        return MapFit(
            coefficients,
            precision,
            diagonal,
            laml,
            False,
            len(history),
            newton_steps,
            largest_decrease,
            str(failure),
            time.perf_counter() - started,
            layout.width,
            tuple(history),
        )
    return MapFit(
        coefficients,
        precision,
        diagonal,
        laml,
        False,
        MAX_OUTER_ITERATIONS,
        newton_steps,
        largest_decrease,
        f"no convergence in {MAX_OUTER_ITERATIONS} iterations",
        time.perf_counter() - started,
        layout.width,
        tuple(history),
    )


def fellner_schall(
    layout: MapLayout, precision: dict[tuple[str, int], float], coefficients: np.ndarray, diagonal: np.ndarray
) -> dict[tuple[str, int], float]:
    variance = diagonal.reshape(coefficients.shape)
    updated = {}
    low, high = PRECISION_BOUNDS
    for block in layout.blocks:
        current = precision[(block.name, block.cause)]
        values = coefficients[block.cause, block.columns]
        numerator = len(block.columns) / current - block.unit * float(variance[block.cause, block.columns].sum())
        denominator = block.unit * float(np.square(values).sum())
        proposal = current * numerator / denominator if denominator > 0 and numerator > 0 else high
        updated[(block.name, block.cause)] = float(np.clip(proposal, low, high))
    return updated


def map_params(fit: MapFit, design: RaceDesign, shape: ModelShape) -> Params:
    if fit.layout_width != _width(design, shape):
        raise ValueError("the design does not match the fitted layout")
    coefficients = fit.coefficients
    n_causes = shape.n_causes
    walk_width = shape.n_rows - 1
    walk = coefficients[:, 1 : 1 + walk_width]
    baseline = coefficients[:, :1] + np.concatenate([np.zeros((n_causes, 1)), np.cumsum(walk, axis=1)], axis=1)
    offset = 1 + walk_width
    fixed = coefficients[:, offset : offset + shape.n_fixed]
    offset += shape.n_fixed
    params: Params = {"baseline": baseline[None], "coefficients": fixed[None]}
    for group, size in zip(shape.group_names, shape.sizes, strict=True):
        basis = zero_sum_basis(size)
        contrasts = coefficients[:, offset : offset + basis.shape[1]]
        offset += basis.shape[1]
        seen = contrasts @ basis.T if basis.shape[1] else np.zeros((n_causes, size))
        params[group] = np.concatenate([seen, np.zeros((n_causes, 2))], axis=1)[None]
        params[f"{group}_sd"] = fit.sd(group, n_causes)[None]
    return params


def _width(design: RaceDesign, shape: ModelShape) -> int:
    return 1 + (shape.n_rows - 1) + design.fixed.shape[1] + sum(max(size - 1, 0) for size in shape.sizes)


def new_game_params(params: Params, n_draws: int, seed: int) -> Params:
    rng = np.random.default_rng(seed)
    tiled = {name: np.repeat(values, n_draws, axis=0) for name, values in params.items()}
    if "game" not in params:
        return tiled
    sd = params["game_sd"][0]
    unseen = params["game"].shape[2] - 2
    tiled["game"] = tiled["game"].copy()
    tiled["game"][:, :, unseen] = rng.normal(size=(n_draws, len(sd))) * sd[None, :]
    return tiled


def fixed_standard_errors(fit: MapFit, shape: ModelShape) -> np.ndarray:
    variance = fit.covariance_diagonal.reshape(fit.coefficients.shape)
    offset = 1 + shape.n_rows - 1
    return np.sqrt(variance[:, offset : offset + shape.n_fixed])
