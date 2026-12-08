from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from jax.scipy.special import logsumexp as jax_logsumexp
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp
from scipy.stats import norm

from advantage_race.closing_model import COVERAGE, SamplerSettings
from advantage_race.race_map import MAX_NEWTON_STEPS
from advantage_race.race_model import LOG_SCALE
from advantage_race.race_simulation import FAMILY_RATE, calibration_threshold, gate_rule
from advantage_race.value_data import PLAYER_FOLDS, player_folds
from advantage_race.value_numeric import (
    FIRST_NODES,
    LAST_NODES,
    NUMERICAL_TOLERANCE,
    QuadratureFailure,
    adaptive_log_normal_expectation,
    decreasing_root,
    expit,
    hermite_rule,
    logit,
)
from advantage_race.value_nuts import LOWER, UPPER, NutsFit, fit_nuts, monte_carlo_se

PRIOR_SCALE = LOG_SCALE
THREE_POINTS = 3.0
AGREEMENT_QUANTITIES = 3
AGREEMENT_Z = float(norm.ppf(1 - (1 - COVERAGE) / (2 * AGREEMENT_QUANTITIES)))
GRID_HALF_WIDTH_SDS = 10.0
FIRST_GRID_POINTS = 1024
LAST_GRID_POINTS = 1 << 24
QUADRATURE_BLOCK_BYTES = 1 << 26
BLOCK_IMPUTATIONS = 100
EVIDENCE = (
    "confirmed",
    "rule_only",
    "estimated_not_confirmed",
    "not_distinguishable",
    "inconclusive_convergence",
    "inconclusive_rule_not_calibrated",
)
HEADLINE = "delta_pts_h"
OPPOSITE_SIGN_NOTE = "a contrast opposite in sign to the expected one"
SENTENCES = {
    "confirmed": (
        "An uncontested three and a contested three of the same player differ in make probability: Δ_three = {delta} logit "
        "(95% interval {low}, {high}), {points} points per shot on the possession horizon ({points_chance} on the chance). "
        "The held-out rule confirms it."
    ),
    "rule_only": (
        "The held-out rule holds for a difference between uncontested and contested threes of the same player, but the 95% interval of "
        "Δ_three = {delta} logit ({low}, {high}) includes zero. It is reported as not confirmed."
    ),
    "estimated_not_confirmed": (
        "A difference between uncontested and contested threes of the same player is estimated at Δ_three = {delta} logit "
        "(95% interval {low}, {high}, which excludes zero), {points} points per shot on the possession horizon "
        "({points_chance} on the chance). The held-out rule did not confirm it. In simulation that rule passed in {power_half}% of seasons "
        "with a true contrast of half the published reference size and in {power_full}% at the full size, and an interval of this kind "
        "excluded zero in {null_interval}% of seasons with no contrast (nominal 5%){clause}."
    ),
    "not_distinguishable": (
        "A difference in three-point make rate between contested and uncontested attempts of the same player is not distinguishable from "
        "zero in a season of ACB aggregates: Δ_three = {delta} logit (95% interval {low}, {high}). In simulation the interval excluded "
        "zero in {interval_power_half}% of seasons with a true contrast of half the published reference size; a defender effect confined "
        "to gaps below 4 ft would not be seen by this contrast{clause}."
    ),
    "inconclusive_convergence": "Inconclusive: at least one of the NUTS fits of the label contrast failed its diagnostics.",
    "inconclusive_rule_not_calibrated": "Inconclusive: the held-out rule passed too often in the simulation with no contrast.",
}
UNCALIBRATED_CLAUSE = "; the interval is not calibrated: it excluded zero in {count} of {seeds} simulated seasons with no contrast"
CLAUSE_OUTCOMES = ("estimated_not_confirmed", "not_distinguishable")
NUMBER_FORMAT = "{:.3f}"


@dataclass(frozen=True)
class Tables:
    log_coefficient: np.ndarray
    support: np.ndarray
    observed: np.ndarray
    players: np.ndarray

    def select(self, positions: np.ndarray) -> Tables:
        return Tables(self.log_coefficient[positions], self.support[positions], self.observed[positions], self.players[positions])

    @property
    def observed_coefficient(self) -> np.ndarray:
        return np.take_along_axis(self.log_coefficient, self.observed[:, None], axis=1)[:, 0]


@dataclass(frozen=True)
class Estimate:
    delta: float
    se: float
    converged: bool
    informative: int


@dataclass(frozen=True)
class Posterior:
    mode: float
    sd: float
    mean: float
    low: float
    high: float


@dataclass(frozen=True)
class PlayerFold:
    train: pd.DataFrame
    test: pd.DataFrame


def log_choose(n: np.ndarray, k: np.ndarray) -> np.ndarray:
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def conditional_tables(cells: pd.DataFrame) -> Tables:
    n_1, y_1, n_0, y_0 = (cells[name].to_numpy(dtype=np.int64) for name in ("n_1", "y_1", "n_0", "y_0"))
    total = y_1 + y_0
    width = int(n_1.max(initial=0)) + 1
    k = np.broadcast_to(np.arange(width)[None, :], (len(cells), width))
    valid = (k >= np.maximum(0, total - n_0)[:, None]) & (k <= np.minimum(n_1, total)[:, None])
    safe = np.where(valid, k, 0)
    rest = np.where(valid, total[:, None] - safe, 0)
    coefficient = log_choose(n_1[:, None], safe) + log_choose(n_0[:, None], rest)
    return Tables(np.where(valid, coefficient, -np.inf), k.astype(float), y_1, cells.index.to_numpy())


def player_log_probability(tables: Tables, deltas: np.ndarray, player_deltas: bool = False) -> np.ndarray:
    values = np.asarray(deltas, dtype=float)
    shift = values if player_deltas else values[:, None]
    observed = tables.observed_coefficient[None, :] + tables.observed[None, :] * shift
    normaliser = logsumexp(tables.log_coefficient[None, :, :] + tables.support[None, :, :] * np.asarray(shift)[..., None], axis=2)
    return observed - normaliser


def log_likelihood(tables: Tables, deltas: np.ndarray) -> np.ndarray:
    return player_log_probability(tables, deltas).sum(axis=1)


def moments(tables: Tables, delta: float) -> tuple[np.ndarray, np.ndarray]:
    weights = tables.log_coefficient + tables.support * delta
    probability = np.exp(weights - logsumexp(weights, axis=1, keepdims=True))
    mean = (probability * tables.support).sum(axis=1)
    return mean, (probability * tables.support**2).sum(axis=1) - mean**2


def _newton(tables: Tables, prior_scale: float | None, start: float = 0.0) -> Estimate:
    delta = start
    precision = 0.0 if prior_scale is None else 1.0 / prior_scale**2
    informative = int((np.isfinite(tables.log_coefficient).sum(axis=1) > 1).sum())
    for _ in range(MAX_NEWTON_STEPS):
        mean, variance = moments(tables, delta)
        information = float(variance.sum()) + precision
        if information <= 0:
            return Estimate(float("nan"), float("nan"), False, informative)
        step = (float((tables.observed - mean).sum()) - precision * delta) / information
        delta += step
        if abs(step) < NUMERICAL_TOLERANCE:
            return Estimate(delta, float(1.0 / np.sqrt(information)), True, informative)
    return Estimate(delta, float("nan"), False, informative)


def conditional_ml(tables: Tables) -> Estimate:
    return _newton(tables, None)


def mantel_haenszel(cells: pd.DataFrame) -> float:
    both = cells[(cells["n_1"] > 0) & (cells["n_0"] > 0)]
    size = (both["n_1"] + both["n_0"]).to_numpy(dtype=float)
    concordant = (both["y_1"] * (both["n_0"] - both["y_0"])).to_numpy(dtype=float) / size
    discordant = ((both["n_1"] - both["y_1"]) * both["y_0"]).to_numpy(dtype=float) / size
    return float(np.log(concordant.sum() / discordant.sum()))


def log_posterior(tables: Tables, deltas: np.ndarray) -> np.ndarray:
    return log_likelihood(tables, deltas) + norm.logpdf(deltas, 0.0, PRIOR_SCALE)


def block_points(tables: Tables) -> int:
    return max(1, QUADRATURE_BLOCK_BYTES // (tables.log_coefficient.size * np.dtype(float).itemsize))


def _chunked(function: Callable[[np.ndarray], np.ndarray], points: np.ndarray, tables: Tables) -> np.ndarray:
    size = block_points(tables)
    return np.concatenate([function(points[start : start + size]) for start in range(0, len(points), size)])


def posterior_expectation(
    tables: Tables, mode: float, sd: float, log_function: Callable[[np.ndarray], np.ndarray] | None = None
) -> np.ndarray:
    previous: np.ndarray | None = None
    nodes = FIRST_NODES
    reference = float(log_posterior(tables, np.array([mode]))[0])
    while nodes <= LAST_NODES:
        points, log_weights = hermite_rule(nodes)
        deltas = mode + sd * points
        weight = _chunked(lambda values: log_posterior(tables, values), deltas, tables) - reference - norm.logpdf(points) + log_weights
        if log_function is None:
            current = np.atleast_1d(float(np.sum(np.exp(weight - logsumexp(weight)) * deltas)))
        else:
            current = logsumexp(weight[:, None] + log_function(deltas), axis=0) - logsumexp(weight)
        if previous is not None and np.all(np.abs(current - previous) < NUMERICAL_TOLERANCE):
            return current
        previous = current
        nodes *= 2
    raise QuadratureFailure(f"adaptive Gauss-Hermite rule did not settle within {NUMERICAL_TOLERANCE} at {LAST_NODES} nodes")


def posterior_limits(tables: Tables, mode: float, sd: float) -> tuple[float, float]:
    previous: np.ndarray | None = None
    points = FIRST_GRID_POINTS
    reference = float(log_posterior(tables, np.array([mode]))[0])
    while points <= LAST_GRID_POINTS:
        grid = np.linspace(mode - GRID_HALF_WIDTH_SDS * sd, mode + GRID_HALF_WIDTH_SDS * sd, points + 1)
        density = np.exp(_chunked(lambda values: log_posterior(tables, values), grid, tables) - reference)
        cumulative = np.concatenate([[0.0], np.cumsum((density[1:] + density[:-1]) / 2)])
        current = np.interp([LOWER, UPPER], cumulative / cumulative[-1], grid)
        if previous is not None and np.all(np.abs(current - previous) < NUMERICAL_TOLERANCE):
            return float(current[0]), float(current[1])
        previous = current
        points *= 2
    raise QuadratureFailure(f"posterior limits did not settle within {NUMERICAL_TOLERANCE} at {LAST_GRID_POINTS} grid points")


def posterior_mode(tables: Tables) -> Estimate:
    return _newton(tables, PRIOR_SCALE)


def quadrature_posterior(tables: Tables) -> Posterior:
    mode = posterior_mode(tables)
    mean = float(posterior_expectation(tables, mode.delta, mode.se)[0])
    low, high = posterior_limits(tables, mode.delta, mode.se)
    return Posterior(mode.delta, mode.se, mean, low, high)


def contrast_model(log_coefficient: jnp.ndarray, support: jnp.ndarray, observed: jnp.ndarray, constant: jnp.ndarray, varying: bool) -> None:
    delta = numpyro.sample("delta", dist.Normal(0.0, PRIOR_SCALE))
    by_player = delta * jnp.ones(observed.shape[0])
    if varying:
        omega = numpyro.sample("omega", dist.HalfNormal(PRIOR_SCALE))
        offset = numpyro.sample("offset", dist.Normal(0.0, 1.0).expand([observed.shape[0]]).to_event(1))
        by_player = delta + omega * offset
    weights = jnp.where(jnp.isfinite(log_coefficient), log_coefficient + support * by_player[:, None], -jnp.inf)
    numpyro.factor("likelihood", (constant + observed * by_player - jax_logsumexp(weights, axis=1)).sum())


def _contrast_arguments(tables: Tables, varying: bool) -> tuple[Any, ...]:
    informative = np.isfinite(tables.log_coefficient).sum(axis=1) > 1
    kept = tables.select(np.flatnonzero(informative))
    centre = np.where(np.isfinite(kept.log_coefficient), kept.log_coefficient, np.nan)
    shift = np.nanmax(centre, axis=1)
    return (
        jnp.asarray(kept.log_coefficient - shift[:, None]),
        jnp.asarray(kept.support),
        jnp.asarray(kept.observed, dtype=float),
        jnp.asarray(kept.observed_coefficient - shift),
        varying,
    )


def fit_contrast_nuts(tables: Tables, settings: SamplerSettings) -> NutsFit:
    return fit_nuts(contrast_model, _contrast_arguments(tables, False), settings, dense=("delta",))


def fit_varying_contrast(tables: Tables, settings: SamplerSettings) -> NutsFit:
    return fit_nuts(contrast_model, _contrast_arguments(tables, True), settings, dense=("delta", "omega"))


def agreement(fit: NutsFit, posterior: Posterior) -> dict[str, Any]:
    draws = fit.by_chain("delta")
    flat = fit.samples["delta"]
    rows = {}
    for name, estimate, exact, error in (
        ("mean", float(flat.mean()), posterior.mean, monte_carlo_se(draws)),
        ("low", float(np.quantile(flat, LOWER)), posterior.low, monte_carlo_se(draws, "quantile", LOWER)),
        ("high", float(np.quantile(flat, UPPER)), posterior.high, monte_carlo_se(draws, "quantile", UPPER)),
    ):
        rows[name] = {
            "nuts": estimate,
            "quadrature": exact,
            "monte_carlo_se": error,
            "within": bool(abs(estimate - exact) < AGREEMENT_Z * error),
        }
    return {"z": AGREEMENT_Z, "quantities": rows, "agrees": all(row["within"] for row in rows.values())}


def with_attempts(cells: pd.DataFrame) -> pd.DataFrame:
    return cells[(cells["n_1"] + cells["n_0"]) > 0]


def both_cells(cells: pd.DataFrame) -> pd.DataFrame:
    return cells[(cells["n_1"] > 0) & (cells["n_0"] > 0)]


def contrast_folds(cells: pd.DataFrame) -> dict[int, PlayerFold]:
    kept = with_attempts(cells)
    fold = player_folds(kept.index).reindex(kept.index).to_numpy()
    return {index: PlayerFold(kept[fold != index], kept[fold == index]) for index in range(PLAYER_FOLDS)}


def null_score(test: Tables) -> float:
    return float(log_likelihood(test, np.array([0.0]))[0])


def plug_in_fold_difference(train: Tables, test: Tables) -> float:
    fitted = conditional_ml(train)
    return float(log_likelihood(test, np.array([fitted.delta]))[0]) - null_score(test)


def quadrature_fold_difference(train: Tables, test: Tables) -> float:
    mode = posterior_mode(train)
    scores = posterior_expectation(train, mode.delta, mode.se, lambda deltas: player_log_probability(test, deltas))
    return float(scores.sum()) - null_score(test)


def draws_fold_difference(draws: np.ndarray, test: Tables) -> float:
    terms = _chunked(lambda values: player_log_probability(test, values), np.asarray(draws, dtype=float), test)
    return float((logsumexp(terms, axis=0) - np.log(len(draws))).sum()) - null_score(test)


def fold_gate(cells: pd.DataFrame, score: Callable[[Tables, Tables], float]) -> dict[str, Any]:
    differences = {
        index: score(conditional_tables(fold.train), conditional_tables(fold.test)) for index, fold in contrast_folds(cells).items()
    }
    return {**gate_rule(differences), "per_fold_values": differences}


def gate_from_differences(differences: Mapping[int, float]) -> dict[str, Any]:
    return {**gate_rule(differences), "per_fold_values": dict(differences)}


def pooled_contested_rate(cells: pd.DataFrame) -> float:
    kept = both_cells(cells)
    return float(kept["y_0"].sum() / kept["n_0"].sum())


def contrast_points(delta: float | np.ndarray, p_con: float | np.ndarray) -> float | np.ndarray:
    return THREE_POINTS * (expit(logit(p_con) + delta) - p_con)


def uncontested_rate(delta: float | np.ndarray, p_con: float | np.ndarray) -> np.ndarray:
    return expit(logit(p_con) + delta)


def raw_pooled_difference(cells: pd.DataFrame) -> float:
    kept = both_cells(cells)
    return float(kept["y_1"].sum() / kept["n_1"].sum() - kept["y_0"].sum() / kept["n_0"].sum())


def player_weighted_points(delta: float | np.ndarray, contested_rates: pd.Series, cells: pd.DataFrame) -> float | np.ndarray:
    kept = both_cells(cells).loc[contested_rates.index]
    weights = (kept["n_1"] + kept["n_0"]).to_numpy(dtype=float)
    rates = contested_rates.to_numpy(dtype=float)
    values = THREE_POINTS * (expit(logit(rates)[None, :] + np.atleast_1d(delta)[:, None]) - rates[None, :])
    weighted = (values * weights).sum(axis=1) / weights.sum()
    return float(weighted[0]) if np.ndim(delta) == 0 else weighted


def bootstrap_contrast(cells: pd.DataFrame, resamples: Sequence[np.ndarray]) -> pd.DataFrame:
    kept = with_attempts(cells)
    tables = conditional_tables(kept)
    position = pd.Series(np.arange(len(kept)), index=kept.index)
    contested = kept[["y_0", "n_0"]].to_numpy(dtype=float)
    informative = ((kept["n_1"] > 0) & (kept["n_0"] > 0)).to_numpy()
    rows = []
    for chosen in resamples:
        positions = position.reindex(chosen).dropna().to_numpy(dtype=int)
        estimate = conditional_ml(tables.select(positions))
        used = positions[informative[positions]]
        p_con = float(contested[used, 0].sum() / contested[used, 1].sum()) if len(used) else float("nan")
        delta = estimate.delta if estimate.converged else float("nan")
        rows.append({"delta": delta, "p_con": p_con, "delta_pts": float(contrast_points(delta, p_con))})
    return pd.DataFrame(rows, columns=["delta", "p_con", "delta_pts"])


def percentile_interval(values: np.ndarray) -> dict[str, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    low, high = np.quantile(finite, [LOWER, UPPER])
    return {"low": float(low), "high": float(high), "resamples": int(len(finite))}


def excludes_zero(interval: Mapping[str, float]) -> bool:
    return bool(interval["low"] > 0 or interval["high"] < 0)


def interval_calibration_threshold(n_seeds: int) -> int:
    return calibration_threshold(n_seeds, FAMILY_RATE, FAMILY_RATE)


def classify(rule_holds: bool, interval_excludes_zero: bool, converged: bool, null_passes: int, null_seeds: int) -> str:
    if not converged:
        return "inconclusive_convergence"
    if null_passes >= calibration_threshold(null_seeds):
        return "inconclusive_rule_not_calibrated"
    if rule_holds:
        return "confirmed" if interval_excludes_zero else "rule_only"
    return "estimated_not_confirmed" if interval_excludes_zero else "not_distinguishable"


def _text(value: object) -> str:
    return value if isinstance(value, str) else NUMBER_FORMAT.format(float(value))


def sentence(evidence: str, numbers: Mapping[str, object], uncalibrated_interval: tuple[int, int] | None = None) -> str:
    clause = ""
    if uncalibrated_interval is not None and evidence in CLAUSE_OUTCOMES:
        clause = UNCALIBRATED_CLAUSE.format(count=uncalibrated_interval[0], seeds=uncalibrated_interval[1])
    return SENTENCES[evidence].format(**{name: _text(value) for name, value in numbers.items()}, clause=clause)


def headline(evidence: str, delta: float) -> str | None:
    return HEADLINE if evidence == "confirmed" and delta > 0 else None


def remove_blocked(cells: pd.DataFrame, blocks: pd.Series, three_share: float, rng: np.random.Generator) -> pd.DataFrame:
    available = blocks.reindex(cells.index).fillna(0).clip(lower=0).to_numpy(dtype=np.int64)
    drawn = rng.binomial(available, three_share)
    misses = (cells["n_0"] - cells["y_0"]).to_numpy(dtype=np.int64)
    imputed = cells.copy()
    imputed["n_0"] = (cells["n_0"].to_numpy(dtype=np.int64) - np.minimum(drawn, misses)).astype(np.int64)
    return imputed.astype(np.int64)


def blocked_three_share(shots: pd.DataFrame) -> float:
    blocked = shots[shots["blocked"].astype(bool)]
    return float(blocked["three"].astype(bool).mean())


def block_sensitivity(
    cells: pd.DataFrame, season_blocks: pd.Series, shots: pd.DataFrame, rng: np.random.Generator, imputations: int = BLOCK_IMPUTATIONS
) -> dict[str, Any]:
    games = np.sort(shots["gameId"].unique())
    by_game = {game: shots[shots["gameId"] == game] for game in games}
    ten_game_blocks = shots[shots["blocked"].astype(bool)].groupby(shots["shooterId"].astype(int)).size()
    available = season_blocks.reindex(cells.index).fillna(0) - ten_game_blocks.reindex(cells.index).fillna(0)
    estimates = []
    shares = []
    for _ in range(imputations):
        sample = pd.concat([by_game[game] for game in rng.choice(games, len(games))])
        share = blocked_three_share(sample)
        shares.append(share)
        estimates.append(conditional_ml(conditional_tables(with_attempts(remove_blocked(cells, available, share, rng)))).delta)
    values = np.array(estimates)
    return {
        "imputations": imputations,
        "mean": float(values.mean()),
        "min": float(values.min()),
        "max": float(values.max()),
        "monte_carlo_se": float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else float("nan"),
        "full_sample_three_share_of_blocks": blocked_three_share(shots),
        "share_range": [float(min(shares)), float(max(shares))],
        "players_with_a_block": int((season_blocks > 0).sum()),
    }


def _player_modes(base: np.ndarray, delta: float, tau: float, counts: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    y_1, n_1, y_0, n_0 = counts

    def gradient(effect: np.ndarray) -> np.ndarray:
        return y_0 - n_0 * expit(base + effect) + y_1 - n_1 * expit(base + effect + delta) - effect / tau**2

    effect = decreasing_root(gradient, tau**2 * (y_0 - n_0 + y_1 - n_1), tau**2 * (y_0 + y_1))
    reference = expit(base + effect)
    exposed = expit(base + effect + delta)
    curvature = n_0 * reference * (1 - reference) + n_1 * exposed * (1 - exposed) + 1 / tau**2
    return effect, 1.0 / np.sqrt(curvature)


def _random_intercept_negative(theta: np.ndarray, cells: pd.DataFrame, share: np.ndarray | None) -> float:
    kappa, delta = float(theta[0]), float(theta[1])
    base = np.full(len(cells), kappa) + (theta[2] * share if share is not None else 0.0)
    tau = float(np.exp(theta[-1]))
    counts = [cells[name].to_numpy(dtype=float) for name in ("y_1", "n_1", "y_0", "n_0")]
    y_1, n_1, y_0, n_0 = (values[:, None] for values in counts)

    def log_terms(effects: np.ndarray) -> np.ndarray:
        reference = base[:, None] + effects
        exposed = reference + delta
        return y_0 * reference - n_0 * np.logaddexp(0.0, reference) + y_1 * exposed - n_1 * np.logaddexp(0.0, exposed)

    centre, scale = _player_modes(base, delta, tau, counts)
    return -float(adaptive_log_normal_expectation(log_terms, tau, centre, scale).sum())


def random_intercept_ml(cells: pd.DataFrame, share: np.ndarray | None = None) -> dict[str, float]:
    kept = with_attempts(cells)
    made = float(kept["y_0"].sum())
    start = [float(np.log(made / (kept["n_0"].sum() - made))), 0.0, *([0.0] if share is not None else []), 0.0]
    result = minimize(_random_intercept_negative, np.array(start), args=(kept, share), method="BFGS")
    return {"kappa": float(result.x[0]), "delta": float(result.x[1]), "tau": float(np.exp(result.x[-1])), "converged": bool(result.success)}


def uncontested_share(cells: pd.DataFrame) -> pd.Series:
    kept = with_attempts(cells)
    share = kept["n_1"] / (kept["n_1"] + kept["n_0"])
    return share - float(share[(kept["n_1"] > 0) & (kept["n_0"] > 0)].mean())


def between_within_model(data: Mapping[str, jnp.ndarray], centre: float, with_share: bool) -> None:
    kappa = numpyro.sample("kappa", dist.Normal(centre, PRIOR_SCALE))
    delta = numpyro.sample("delta", dist.Normal(0.0, PRIOR_SCALE))
    tau = numpyro.sample("tau", dist.HalfNormal(PRIOR_SCALE))
    effect = numpyro.sample("effect", dist.Normal(0.0, 1.0).expand([data["share"].shape[0]]).to_event(1))
    base = kappa + tau * effect
    if with_share:
        base = base + numpyro.sample("beta", dist.Normal(0.0, PRIOR_SCALE)) * data["share"]
    numpyro.sample("reference", dist.Binomial(data["n_0"], logits=base), obs=data["y_0"])
    numpyro.sample("exposed", dist.Binomial(data["n_1"], logits=base + delta), obs=data["y_1"])


def _between_within_arguments(cells: pd.DataFrame, with_share: bool) -> tuple[Any, ...]:
    kept = with_attempts(cells)
    data = {name: jnp.asarray(kept[name].to_numpy(dtype=np.int64)) for name in ("n_1", "y_1", "n_0", "y_0")}
    data["share"] = jnp.asarray(uncontested_share(cells).to_numpy(dtype=float))
    made = float(kept["y_1"].sum() + kept["y_0"].sum())
    centre = float(np.log(made / (kept["n_1"].sum() + kept["n_0"].sum() - made)))
    return data, centre, with_share


def fit_between_within(cells: pd.DataFrame, settings: SamplerSettings) -> NutsFit:
    return fit_nuts(between_within_model, _between_within_arguments(cells, True), settings, dense=("kappa", "delta", "beta", "tau"))


def fit_random_intercept(cells: pd.DataFrame, settings: SamplerSettings) -> NutsFit:
    return fit_nuts(between_within_model, _between_within_arguments(cells, False), settings, dense=("kappa", "delta", "tau"))


def contested_rates(fit: NutsFit, cells: pd.DataFrame) -> pd.Series:
    kept = with_attempts(cells)
    share = uncontested_share(cells).to_numpy(dtype=float)
    samples = fit.samples
    base = samples["kappa"][:, None] + samples["tau"][:, None] * samples["effect"]
    if "beta" in samples:
        base = base + samples["beta"][:, None] * share[None, :]
    rates = pd.Series(expit(base).mean(axis=0), index=kept.index)
    return rates[((kept["n_1"] > 0) & (kept["n_0"] > 0)).to_numpy()]


def player_effects(fit: NutsFit, cells: pd.DataFrame) -> pd.DataFrame:
    effects = fit.samples["tau"][:, None] * fit.samples["effect"]
    low, high = np.quantile(effects, [LOWER, UPPER], axis=0)
    return pd.DataFrame({"mean": effects.mean(axis=0), "low": low, "high": high}, index=with_attempts(cells).index)
