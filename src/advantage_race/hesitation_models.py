from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from advantage_race.race_simulation import gate_rule

COVERAGE = 0.95
ALPHA = 1 - COVERAGE
TAILS = (100 * ALPHA / 2, 100 * (1 - ALPHA / 2))
TIE_TOLERANCE = 1e-12
TWO_WAY_TOLERANCE = 1e-10
TWO_WAY_MAX_SWEEPS = 100_000
BISECTION_TOLERANCE = 1e-6
GRID_STEP = 0.005
GRID_HALF_WIDTH_SD = 6.0
GRID_MAX_WIDENINGS = 10
K_STAR_RELATIVE_TOLERANCE = 1e-10
K_STAR_MAX_STEPS = 400
WEBB_POINTS = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])


def group_codes(values: np.ndarray | pd.Series) -> np.ndarray:
    return np.unique(np.asarray(values, dtype=object).astype(str), return_inverse=True)[1]


def within(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    flat = matrix[:, None] if matrix.ndim == 1 else matrix
    codes = group_codes(groups)
    sums = np.zeros((codes.max() + 1 if len(codes) else 0, flat.shape[1]))
    np.add.at(sums, codes, flat)
    counts = np.bincount(codes, minlength=len(sums)).astype(float)
    demeaned = flat - sums[codes] / counts[codes, None]
    return demeaned[:, 0] if matrix.ndim == 1 else demeaned


def within_two_way(values: np.ndarray, first: np.ndarray, second: np.ndarray) -> np.ndarray:
    current = within(values, first)
    for _ in range(TWO_WAY_MAX_SWEEPS):
        updated = within(within(current, second), first)
        if np.max(np.abs(updated - current), initial=0.0) < TWO_WAY_TOLERANCE:
            return updated
        current = updated
    raise RuntimeError(f"two-way demeaning did not reach {TWO_WAY_TOLERANCE} in {TWO_WAY_MAX_SWEEPS} sweeps")


def connected_components(first: np.ndarray, second: np.ndarray) -> int:
    left = group_codes(first)
    right = group_codes(second) + (left.max() + 1 if len(left) else 0)
    parent = np.arange((right.max() + 1) if len(right) else 0)

    def root(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return int(node)

    for a, b in zip(left, right, strict=True):
        ra, rb = root(int(a)), root(int(b))
        if ra != rb:
            parent[rb] = ra
    used = np.unique(np.concatenate([left, right]))
    return len({root(int(node)) for node in used})


@dataclass(frozen=True)
class Gram:
    names: tuple[str, ...]
    clusters: tuple[Any, ...]
    matrices: np.ndarray
    rows: np.ndarray
    absorbed: np.ndarray

    def index(self, names: Sequence[str]) -> np.ndarray:
        position = {name: index for index, name in enumerate(self.names)}
        return np.array([position[name] for name in names], dtype=int)

    def weights(self, index: np.ndarray) -> np.ndarray:
        chosen = np.atleast_2d(np.asarray(index, dtype=int))
        return np.stack([np.bincount(row, minlength=len(self.clusters)) for row in chosen]).astype(float)

    def totals(self, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        w = np.atleast_2d(np.asarray(weights, dtype=float))
        size = len(self.names)
        matrices = (w @ self.matrices.reshape(len(self.clusters), size * size)).reshape(len(w), size, size)
        return matrices, w @ self.rows, w @ self.absorbed

    def full(self) -> tuple[np.ndarray, float, float]:
        matrices, rows, absorbed = self.totals(np.ones(len(self.clusters)))
        return matrices[0], float(rows[0]), float(absorbed[0])

    def merged(self, labels: Mapping[Any, Any]) -> Gram:
        target = [labels[cluster] for cluster in self.clusters]
        order = tuple(sorted(set(target), key=str))
        position = {label: index for index, label in enumerate(order)}
        codes = np.array([position[label] for label in target])
        matrices = np.zeros((len(order), *self.matrices.shape[1:]))
        np.add.at(matrices, codes, self.matrices)
        return Gram(
            self.names,
            order,
            matrices,
            np.bincount(codes, weights=self.rows, minlength=len(order)),
            np.bincount(codes, weights=self.absorbed, minlength=len(order)),
        )

    def without(self, names: Sequence[str]) -> Gram:
        keep = [index for index, name in enumerate(self.names) if name not in set(names)]
        return replace(self, names=tuple(self.names[index] for index in keep), matrices=self.matrices[:, keep][:, :, keep])


def absorbed_dimension(cells: np.ndarray, second: np.ndarray | None) -> int:
    count = len(np.unique(np.asarray(cells, dtype=object).astype(str)))
    if second is None:
        return count
    return count + len(np.unique(np.asarray(second, dtype=object).astype(str))) - connected_components(cells, second)


def build_gram(frame: pd.DataFrame, columns: Sequence[str], cluster: str, cell: str, second_cell: str | None = None) -> Gram:
    values = frame[list(columns)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        bad = [name for name, ok in zip(columns, np.isfinite(values).all(axis=0), strict=True) if not ok]
        raise ValueError(f"non-finite values in {bad}")
    cells = frame[cell].to_numpy()
    second = None if second_cell is None else frame[second_cell].to_numpy()
    demeaned = within(values, cells) if second is None else within_two_way(values, cells, second)
    labels = frame[cluster].to_numpy()
    clusters = tuple(sorted(pd.unique(labels).tolist(), key=lambda value: (str(type(value)), value)))
    matrices, rows, absorbed = [], [], []
    for label in clusters:
        chosen = labels == label
        part = demeaned[chosen]
        matrices.append(part.T @ part)
        rows.append(float(chosen.sum()))
        absorbed.append(float(absorbed_dimension(cells[chosen], None if second is None else second[chosen])))
    return Gram(tuple(columns), clusters, np.array(matrices), np.array(rows), np.array(absorbed))


def sub(matrix: np.ndarray, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    return matrix[..., rows, :][..., :, columns]


def solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.ndim == 2:
        return np.linalg.lstsq(a, b, rcond=None)[0]
    cutoff = np.finfo(float).eps * a.shape[-1]
    return (np.linalg.pinv(a, rcond=cutoff) @ b[..., None])[..., 0]


def inverse(a: np.ndarray) -> np.ndarray:
    return np.linalg.pinv(a, rcond=np.finfo(float).eps * a.shape[-1])


def rank(a: np.ndarray) -> np.ndarray:
    if a.shape[-1] == 0:
        return np.zeros(a.shape[:-2], dtype=int)
    return np.linalg.matrix_rank(a, hermitian=True)


def residual_ss(matrix: np.ndarray, target: int, regressors: np.ndarray) -> np.ndarray:
    regressors = np.asarray(regressors, dtype=int)
    total = matrix[..., target, target]
    if len(regressors) == 0:
        return total
    coef = solve(sub(matrix, regressors, regressors), matrix[..., regressors, target])
    return total - np.einsum("...i,...i->...", matrix[..., target, regressors], coef)


@dataclass(frozen=True)
class Spec:
    treatment: str
    controls: tuple[str, ...]
    outcome: str


@dataclass(frozen=True)
class Indices:
    t: int
    x: np.ndarray
    y: int

    @property
    def regressors(self) -> np.ndarray:
        return np.r_[self.t, self.x].astype(int)


def indices(gram: Gram, spec: Spec) -> Indices:
    return Indices(int(gram.index([spec.treatment])[0]), gram.index(spec.controls), int(gram.index([spec.outcome])[0]))


def fit(matrix: np.ndarray, rows: np.ndarray | float, absorbed: np.ndarray | float, where: Indices) -> dict[str, np.ndarray]:
    regressors = where.regressors
    coef = solve(sub(matrix, regressors, regressors), matrix[..., regressors, where.y])
    rss = matrix[..., where.y, where.y] - np.einsum("...i,...i->...", matrix[..., where.y, regressors], coef)
    df = np.asarray(rows, dtype=float) - np.asarray(absorbed, dtype=float) - rank(sub(matrix, regressors, regressors))
    q = residual_ss(matrix, where.t, where.x)
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.sqrt(rss / df / q)
        t = coef[..., 0] / se
    return {"beta": coef[..., 0], "coef": coef, "rss": rss, "df": df, "q": q, "se": se, "t": t}


def estimate(gram: Gram, spec: Spec) -> dict[str, Any]:
    matrix, rows, absorbed = gram.full()
    result = fit(matrix, rows, absorbed, indices(gram, spec))
    return {key: float(value) if np.ndim(value) == 0 else np.asarray(value) for key, value in result.items()}


def resampled_betas(gram: Gram, spec: Spec, index: np.ndarray) -> np.ndarray:
    matrices, rows, absorbed = gram.totals(gram.weights(index))
    return fit(matrices, rows, absorbed, indices(gram, spec))["beta"]


def percentile_interval(values: np.ndarray) -> list[float | None]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return [None, None]
    low, high = np.percentile(finite, TAILS)
    return [float(low), float(high)]


@dataclass(frozen=True)
class WildParts:
    r: np.ndarray
    q: np.ndarray
    py: np.ndarray
    pt: np.ndarray
    beta: float
    scale: float


def wild_parts(gram: Gram, spec: Spec) -> WildParts:
    where = indices(gram, spec)
    size = len(gram.names)
    total, _, _ = gram.full()
    a_inv = inverse(sub(total, where.x, where.x))
    u = a_inv @ total[where.x, where.t]
    g = a_inv @ total[where.x, where.y]
    a_vec = np.zeros(size)
    a_vec[where.t] = 1.0
    a_vec[where.x] = -u
    b_vec = np.zeros(size)
    b_vec[where.y] = 1.0
    b_vec[where.x] = -g
    matrices = gram.matrices
    r = np.einsum("i,gij,j->g", a_vec, matrices, b_vec)
    q = np.einsum("i,gij,j->g", a_vec, matrices, a_vec)
    c = np.einsum("i,gij->gj", a_vec, matrices[:, :, where.x])
    ey = np.einsum("gij,j->gi", matrices[:, where.x, :], b_vec)
    et = np.einsum("gij,j->gi", matrices[:, where.x, :], a_vec)
    py = c @ a_inv @ ey.T
    pt = c @ a_inv @ et.T
    clusters = len(gram.clusters)
    return WildParts(r, q, py, pt, float(r.sum() / q.sum()), clusters / (clusters - 1))


def wild_t(parts: WildParts, beta0: float, weights: np.ndarray) -> np.ndarray:
    a = parts.r - beta0 * parts.q
    m = parts.py - beta0 * parts.pt
    total_q = parts.q.sum()
    difference = (weights @ a) / total_q
    score = weights * a - weights @ m.T - difference[:, None] * parts.q[None, :]
    return difference / (np.sqrt(parts.scale * (score**2).sum(axis=1)) / total_q)


def observed_t(parts: WildParts, beta0: float) -> float:
    score = parts.r - parts.beta * parts.q
    total_q = parts.q.sum()
    return float((parts.beta - beta0) / (np.sqrt(parts.scale * (score**2).sum()) / total_q))


def wild_p(parts: WildParts, beta0: float, weights: np.ndarray) -> float:
    reference = abs(observed_t(parts, beta0))
    return float((np.abs(wild_t(parts, beta0, weights)) >= reference - TIE_TOLERANCE).mean())


def rademacher_patterns(clusters: int) -> np.ndarray:
    return np.array(list(itertools.product([-1.0, 1.0], repeat=clusters)))


def webb_weights(clusters: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(WEBB_POINTS, size=(draws, clusters))


def rejected(parts: WildParts, beta0: float, weights: np.ndarray) -> bool:
    return wild_p(parts, beta0, weights) < ALPHA


def boundary(parts: WildParts, weights: np.ndarray, inside: float, outside: float) -> float:
    while abs(outside - inside) > BISECTION_TOLERANCE:
        middle = 0.5 * (inside + outside)
        if rejected(parts, middle, weights):
            outside = middle
        else:
            inside = middle
    return 0.5 * (inside + outside)


def wild_interval(parts: WildParts, weights: np.ndarray, spread: float) -> dict[str, Any]:
    half = GRID_HALF_WIDTH_SD * (spread if np.isfinite(spread) and spread > 0 else GRID_STEP)
    widenings = 0
    while True:
        steps = int(np.ceil(half / GRID_STEP))
        grid = parts.beta + GRID_STEP * np.arange(-steps, steps + 1)
        kept = np.array([not rejected(parts, value, weights) for value in grid])
        if not (kept[0] or kept[-1]) or widenings == GRID_MAX_WIDENINGS:
            break
        half *= 2
        widenings += 1
    if not kept.any():
        return {
            "low": parts.beta,
            "high": parts.beta,
            "contiguous": True,
            "open_low": False,
            "open_high": False,
            "grid_points": len(grid),
            "widenings": widenings,
        }
    first, last = np.flatnonzero(kept)[[0, -1]]
    contiguous = bool(kept[first : last + 1].all())
    open_low, open_high = bool(first == 0), bool(last == len(grid) - 1)
    low = -np.inf if open_low else boundary(parts, weights, grid[first], grid[first - 1])
    high = np.inf if open_high else boundary(parts, weights, grid[last], grid[last + 1])
    return {
        "low": float(low),
        "high": float(high),
        "contiguous": contiguous,
        "open_low": open_low,
        "open_high": open_high,
        "grid_points": len(grid),
        "widenings": widenings,
    }


def cv3(gram: Gram, spec: Spec, beta: float) -> dict[str, float]:
    clusters = len(gram.clusters)
    leave = np.ones((clusters, clusters)) - np.eye(clusters)
    matrices, rows, absorbed = gram.totals(leave)
    left = fit(matrices, rows, absorbed, indices(gram, spec))["beta"]
    se = float(np.sqrt((clusters - 1) / clusters * ((left - beta) ** 2).sum()))
    p = float(2 * stats.t.sf(abs(beta / se), clusters - 1)) if se > 0 else float("nan")
    return {"se": se, "p": p, "leave_one_out": [float(value) for value in left]}


def held_out_scores(gram: Gram, spec: Spec) -> dict[str, float]:
    where = indices(gram, spec)
    result = {}
    for position, cluster in enumerate(gram.clusters):
        weights = np.ones(len(gram.clusters))
        weights[position] = 0.0
        train, train_rows, train_absorbed = gram.totals(weights)
        held = gram.matrices[position]
        dof = gram.rows[position] - gram.absorbed[position]
        scores = []
        for regressors in (where.regressors, where.x):
            coef = solve(sub(train[0], regressors, regressors), train[0][regressors, where.y])
            train_rss = (
                train[0][where.y, where.y] - 2 * coef @ train[0][regressors, where.y] + coef @ sub(train[0], regressors, regressors) @ coef
            )
            df = train_rows[0] - train_absorbed[0] - rank(sub(train[0], regressors, regressors))
            variance = train_rss / df
            held_rss = held[where.y, where.y] - 2 * coef @ held[regressors, where.y] + coef @ sub(held, regressors, regressors) @ coef
            scores.append(-0.5 * dof * np.log(2 * np.pi * variance) - held_rss / (2 * variance))
        result[str(cluster)] = float(scores[0] - scores[1])
    return result


def held_out_summary(per_game: Mapping[str, float]) -> dict[str, Any]:
    rule = gate_rule(per_game)
    return {
        "per_game": dict(per_game),
        "sum": rule["difference"],
        "favours_treatment": bool(rule["difference"] > 0),
        "step5_rule": {key: rule[key] for key in ("difference", "se", "t_multiplier", "small_difference", "games_won", "passed")},
    }


def robustness_value(t: float, df: float, q: float = 1.0) -> float:
    f = q * abs(t) / np.sqrt(df)
    return float(0.5 * (np.sqrt(f**4 + 4 * f**2) - f**2))


def treatment_partial_r2(t: float, df: float) -> float:
    return float(t**2 / (t**2 + df))


def group_r2_treatment(matrix: np.ndarray, where: Indices, group: np.ndarray) -> np.ndarray:
    rest = np.array([index for index in where.x if index not in set(group.tolist())], dtype=int)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1 - residual_ss(matrix, where.t, where.x) / residual_ss(matrix, where.t, rest)


def group_r2_outcome(matrix: np.ndarray, where: Indices, group: np.ndarray) -> np.ndarray:
    rest = np.array([index for index in where.x if index not in set(group.tolist())], dtype=int)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1 - residual_ss(matrix, where.y, where.regressors) / residual_ss(matrix, where.y, np.r_[where.t, rest].astype(int))


def confounder_r2(matrix: np.ndarray, where: Indices, confounder: int) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(divide="ignore", invalid="ignore"):
        r2d = 1 - residual_ss(matrix, where.t, np.r_[where.x, confounder].astype(int)) / residual_ss(matrix, where.t, where.x)
        r2y = 1 - residual_ss(matrix, where.y, np.r_[where.regressors, confounder].astype(int)) / residual_ss(
            matrix, where.y, where.regressors
        )
    return r2d, r2y


def bias(se: np.ndarray, df: np.ndarray, r2yz: np.ndarray, r2dz: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return se * np.sqrt(r2yz * r2dz / (1 - r2dz)) * np.sqrt(df)


def adjusted(beta: np.ndarray, removed: np.ndarray) -> np.ndarray:
    return np.sign(beta) * (np.abs(beta) - removed)


def bound_r2(r2d: np.ndarray, r2y: np.ndarray, k: float) -> tuple[np.ndarray, np.ndarray]:
    r2d = np.asarray(r2d, dtype=float)
    r2y = np.asarray(r2y, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2dz = k * r2d / (1 - r2d)
        r2zxj = k * r2d**2 / ((1 - k * r2d) * (1 - r2d))
        eta = (np.sqrt(k) + np.sqrt(r2zxj)) / np.sqrt(1 - r2zxj)
        r2yz = np.minimum(eta**2 * r2y / (1 - r2y), 1.0)
    valid = (r2dz < 1) & (r2zxj < 1)
    return np.where(valid, r2yz, np.nan), np.where(valid, r2dz, np.nan)


def bounded_estimate(beta: np.ndarray, se: np.ndarray, df: np.ndarray, r2d: np.ndarray, r2y: np.ndarray, k: float) -> np.ndarray:
    r2yz, r2dz = bound_r2(r2d, r2y, k)
    return adjusted(beta, bias(se, df, r2yz, r2dz))


def k_limit(r2d: float) -> float:
    return float("inf") if r2d <= 0 else (1 - r2d) / r2d


def k_star(beta: float, se: float, df: float, r2d: float, r2y: float) -> float:
    if not (np.isfinite(r2d) and np.isfinite(r2y)) or r2d <= 0 or r2y <= 0:
        return float("inf")
    limit = k_limit(r2d)
    low, high = 0.0, limit
    if bounded_estimate(beta, se, df, r2d, r2y, high * (1 - K_STAR_RELATIVE_TOLERANCE)) * np.sign(beta) > 0:
        return float("inf")
    for _ in range(K_STAR_MAX_STEPS):
        middle = 0.5 * (low + high)
        if bounded_estimate(beta, se, df, r2d, r2y, middle) * np.sign(beta) > 0:
            low = middle
        else:
            high = middle
        if high - low <= K_STAR_RELATIVE_TOLERANCE * max(high, 1.0):
            break
    return float(0.5 * (low + high))


@dataclass(frozen=True)
class Benchmark:
    name: str
    columns: tuple[str, ...]
    label: str | None = None


def benchmark_rows(
    matrix: np.ndarray,
    rows: np.ndarray,
    absorbed: np.ndarray,
    gram: Gram,
    spec: Spec,
    benchmarks: Sequence[Benchmark],
    confounder: str | None,
) -> dict[str, dict[str, np.ndarray]]:
    where = indices(gram, spec)
    result = fit(matrix, rows, absorbed, where)
    out: dict[str, dict[str, np.ndarray]] = {}
    for item in benchmarks:
        group = gram.index(item.columns)
        r2d = group_r2_treatment(matrix, where, group)
        r2y = group_r2_outcome(matrix, where, group)
        out[item.name] = {
            "r2_treatment": r2d,
            "r2_outcome": r2y,
            "adjusted_k1": bounded_estimate(result["beta"], result["se"], result["df"], r2d, r2y, 1.0),
        }
    if confounder is not None:
        r2dz, r2yz = confounder_r2(matrix, where, int(gram.index([confounder])[0]))
        out["B5"] = {
            "r2_treatment": r2dz,
            "r2_outcome": r2yz,
            "adjusted_k1": adjusted(result["beta"], bias(result["se"], result["df"], r2yz, r2dz)),
        }
    return out


def sensitivity(
    gram: Gram, spec: Spec, benchmarks: Sequence[Benchmark], confounder: str | None, index: np.ndarray | None
) -> dict[str, Any]:
    matrix, rows, absorbed = gram.full()
    point = fit(matrix, rows, absorbed, indices(gram, spec))
    beta, se, df, t = (float(point[key]) for key in ("beta", "se", "df", "t"))
    rows_out = benchmark_rows(matrix, rows, absorbed, gram, spec, benchmarks, confounder)
    resampled = None
    if index is not None:
        matrices, b_rows, b_absorbed = gram.totals(gram.weights(index))
        resampled = benchmark_rows(matrices, b_rows, b_absorbed, gram, spec, benchmarks, confounder)
    labels = {item.name: item.label for item in benchmarks}
    table = {}
    for name, values in rows_out.items():
        r2d, r2y = float(values["r2_treatment"]), float(values["r2_outcome"])
        entry: dict[str, Any] = {
            "r2_treatment": r2d,
            "r2_outcome": r2y,
            "adjusted_k1": float(values["adjusted_k1"]),
            "adjusted_k1_interval": None if resampled is None else percentile_interval(resampled[name]["adjusted_k1"]),
        }
        if name == "B5":
            entry["label"] = (
                "extreme scenario, not a covariate: a confounder as related to decision time and points as the post-catch change in "
                "log(1 + gap); an upper bound on what it could remove, not an estimate of bias"
            )
        else:
            entry["k_star"] = k_star(beta, se, df, r2d, r2y)
            entry["k_limit"] = k_limit(r2d)
            entry["columns"] = [item.columns for item in benchmarks if item.name == name][0]
            entry["label"] = labels[name]
        table[name] = entry
    return {
        "estimate": beta,
        "se_classical": se,
        "df": df,
        "t_classical": t,
        "rv_1": robustness_value(t, df),
        "r2_y_t_given_x": treatment_partial_r2(t, df),
        "benchmarks": table,
        "interval_label": "2.5-97.5% of the bias-adjusted estimate over the game resamples; pairs resamples under-cover (design 7.3)",
    }


def restricted_cubic_basis(values: np.ndarray, knots: Sequence[float]) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    k = np.asarray(knots, dtype=float)
    last, before = k[-1], k[-2]
    scale = (last - k[0]) ** 2

    def cube(z: np.ndarray) -> np.ndarray:
        return np.maximum(z, 0.0) ** 3

    columns = [x]
    for knot in k[:-2]:
        columns.append(
            (cube(x - knot) - cube(x - before) * (last - knot) / (last - before) + cube(x - last) * (before - knot) / (last - before))
            / scale
        )
    return np.column_stack(columns)
