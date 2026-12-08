from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import norm, spearmanr

from advantage_race.closing_model import SamplerSettings
from advantage_race.io_utils import write_bytes_atomic
from advantage_race.race_map import INITIAL_PRECISION, PRECISION_BOUNDS
from advantage_race.race_model import LOG_SCALE, averaged_score
from advantage_race.race_simulation import calibration_threshold, gate_rule, t_multiplier
from advantage_race.value_data import PLAYER_FOLDS, player_folds
from advantage_race.value_numeric import adaptive_log_normal_expectation, decreasing_root, expit, logit
from advantage_race.value_nuts import NutsFit, diagnostics_summary, fit_nuts, interval, thinned

POSSESSION = "possession"
CHANCE = "chance"
HORIZON_COLUMNS = {POSSESSION: "possession_points", CHANCE: "chance_points"}
MAP_REFIT_RESAMPLES = 199
DELIVERED_DRAWS = 1000
HALF = 0.5
DRIVE_QUANTILES = (0.05, 0.5, 0.95)
LOW_DRIVES_QUANTILE = 0.25
PER_HUNDRED = 100.0
ORIGIN_COVARIATES = ("closeout_share", "pick_share", "handler_picks_per_100", "rim_share")
CONFIRMED = "player differences confirmed by the held-out rule"
NOT_CONFIRMED = "player differences not confirmed by the held-out rule"
INCONCLUSIVE_CONVERGENCE = "inconclusive (convergence)"
INCONCLUSIVE_CALIBRATION = "inconclusive (rule not calibrated)"
NOT_DISTINGUISHABLE = "players' drive values are not distinguishable from the league value in a season of ACB aggregates"
POPULATION = "ACB 2025-26 drives outside the ten games, all origins"
SIMULATION_KINDS = ("null", "heterogeneous")
ORIGIN_KINDS = ("within_player", "between_players")


def horizon_column(horizon: str) -> str:
    if horizon not in HORIZON_COLUMNS:
        raise ValueError(f"horizon must be one of {tuple(HORIZON_COLUMNS)}, not {horizon!r}")
    return HORIZON_COLUMNS[horizon]


def league_ratios(cells: pd.DataFrame) -> dict[str, float]:
    drives = float(cells["n"].sum())
    scoring = float(cells["s"].sum())
    fouls = float(cells["fouls"].sum())
    free_throws = float(cells["ft_mades"].sum())
    return {
        "w": float(cells["points"].sum()) / scoring,
        "f": free_throws / drives,
        "g": free_throws / fouls if fouls > 0 else float("nan"),
        "q": scoring / drives,
        "league_theta": (float(cells["points"].sum()) + free_throws) / drives,
    }


def ratio_resamples(cells: pd.DataFrame, resamples: np.ndarray) -> dict[str, np.ndarray]:
    columns = cells[["n", "s", "fouls", "points", "ft_mades"]].to_numpy(dtype=float)
    sums = columns[resamples].sum(axis=1)
    drives, scoring, fouls, points, free_throws = sums.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "w": points / scoring,
            "f": free_throws / drives,
            "g": free_throws / fouls,
            "q": scoring / drives,
            "league_theta": (points + free_throws) / drives,
        }


REFERENCE_TAU = 0.377


def reference_tau(cells: pd.DataFrame) -> float:
    rate = league_ratios(cells)["q"]
    drives = float(cells["n"].median())
    return float(np.sqrt(rate * (1 - rate) / drives) / (rate * (1 - rate)))


def tau_grid() -> tuple[float, float]:
    return REFERENCE_TAU, HALF * REFERENCE_TAU


def rate_model(n: jnp.ndarray, s: jnp.ndarray, covariates: jnp.ndarray, centre: float, hierarchical: bool) -> None:
    eta = numpyro.sample("alpha", dist.Normal(centre, LOG_SCALE)) * jnp.ones(n.shape[0])
    if covariates.shape[1]:
        gamma = numpyro.sample("gamma", dist.Normal(0.0, LOG_SCALE).expand([covariates.shape[1]]).to_event(1))
        eta = eta + covariates @ gamma
    if hierarchical:
        tau = numpyro.sample("tau", dist.HalfNormal(LOG_SCALE))
        z = numpyro.sample("z", dist.Normal(0.0, 1.0).expand([n.shape[0]]).to_event(1))
        eta = eta + tau * z
    numpyro.sample("s", dist.Binomial(total_count=n, logits=eta), obs=s)


def normal_model(mean: jnp.ndarray, n: jnp.ndarray, centre: float, scale: float, unit_scale: float) -> None:
    mu = numpyro.sample("mu", dist.Normal(centre, scale))
    tau = numpyro.sample("tau", dist.HalfNormal(scale))
    sigma = numpyro.sample("sigma", dist.HalfNormal(unit_scale))
    numpyro.sample("mean", dist.Normal(mu, jnp.sqrt(tau**2 + sigma**2 / n)), obs=mean)


@dataclass(frozen=True)
class Standardiser:
    names: tuple[str, ...]
    means: np.ndarray
    scales: np.ndarray

    def apply(self, covariates: pd.DataFrame | None, players: Sequence[int]) -> np.ndarray:
        if covariates is None or not self.names:
            return np.zeros((len(players), 0))
        values = covariates.reindex(players)[list(self.names)].to_numpy(dtype=float)
        return np.nan_to_num((values - self.means) / self.scales, nan=0.0)


def standardiser(covariates: pd.DataFrame | None, players: Sequence[int]) -> Standardiser:
    if covariates is None:
        return Standardiser((), np.zeros(0), np.ones(0))
    values = covariates.reindex(players).to_numpy(dtype=float)
    return Standardiser(tuple(covariates.columns), np.nanmean(values, axis=0), np.nanstd(values, axis=0, ddof=1))


def origin_covariates(cells: pd.DataFrame, picks: pd.DataFrame, shots: pd.DataFrame) -> pd.DataFrame:
    with np.errstate(divide="ignore", invalid="ignore"):
        table = pd.DataFrame(
            {
                "closeout_share": cells["closeout"] / cells["n"].where(cells["n"] > 0),
                "pick_share": cells["pick"] / cells["season_drives"].where(cells["season_drives"] > 0),
                "handler_picks_per_100": PER_HUNDRED
                * picks["handler_total_picks"].reindex(cells.index)
                / picks["possessions_played"].where(picks["possessions_played"] > 0).reindex(cells.index),
                "rim_share": shots["zone_restricted_area_attempts"].reindex(cells.index)
                / shots["two_attempts"].where(shots["two_attempts"] > 0).reindex(cells.index),
            }
        )
    return table[list(ORIGIN_COVARIATES)]


@dataclass(frozen=True)
class RateDraws:
    players: tuple[int, ...]
    alpha: np.ndarray
    tau: np.ndarray
    gamma: np.ndarray
    effect: np.ndarray
    design: np.ndarray

    @property
    def n_draws(self) -> int:
        return len(self.alpha)

    def subset(self, indices: np.ndarray) -> RateDraws:
        return RateDraws(self.players, self.alpha[indices], self.tau[indices], self.gamma[indices], self.effect[indices], self.design)

    def logits(self) -> np.ndarray:
        return self.alpha[:, None] + self.gamma @ self.design.T + self.effect


def pooled_logit(n: np.ndarray, s: np.ndarray) -> float:
    return float(logit(s.sum() / n.sum()))


def fit_rate(
    n: np.ndarray, s: np.ndarray, design: np.ndarray, hierarchical: bool, settings: SamplerSettings, players: Sequence[int]
) -> tuple[RateDraws, NutsFit]:
    arguments = (jnp.asarray(n, dtype=int), jnp.asarray(s, dtype=int), jnp.asarray(design), pooled_logit(n, s), hierarchical)
    dense = ("alpha", *(("gamma",) if design.shape[1] else ()), *(("tau",) if hierarchical else ()))
    fit = fit_nuts(rate_model, arguments, settings, dense)
    draws = fit.n_draws
    alpha = np.asarray(fit.samples["alpha"], dtype=float)
    tau = np.asarray(fit.samples["tau"], dtype=float) if hierarchical else np.zeros(draws)
    gamma = np.asarray(fit.samples["gamma"], dtype=float) if design.shape[1] else np.zeros((draws, 0))
    effect = tau[:, None] * np.asarray(fit.samples["z"], dtype=float) if hierarchical else np.zeros((draws, len(n)))
    return RateDraws(tuple(int(player) for player in players), alpha, tau, gamma, effect, np.asarray(design, dtype=float)), fit


def binomial_log_pmf(s: np.ndarray, n: np.ndarray, eta: np.ndarray) -> np.ndarray:
    coefficient = gammaln(n + 1) - gammaln(s + 1) - gammaln(n - s + 1)
    return coefficient + s * eta - n * np.logaddexp(0.0, eta)


def population_integral(
    n: np.ndarray, s: np.ndarray, mean: np.ndarray, tau: np.ndarray, log_weight: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    modes, curvature = laplace_modes(n, s, mean, tau)

    def integrand(effect: np.ndarray) -> np.ndarray:
        eta = mean[..., None] + effect
        return binomial_log_pmf(s[..., None], n[..., None], eta) + log_weight(eta)

    return adaptive_log_normal_expectation(integrand, tau, modes, 1.0 / np.sqrt(curvature))


def no_weight(eta: np.ndarray) -> np.ndarray:
    return np.zeros_like(eta)


def held_out_terms(alpha: np.ndarray, tau: np.ndarray, shift: np.ndarray, n: np.ndarray, s: np.ndarray) -> np.ndarray:
    mean = alpha[:, None] + shift
    counts_n = np.broadcast_to(np.asarray(n, dtype=float)[None, :], mean.shape)
    counts_s = np.broadcast_to(np.asarray(s, dtype=float)[None, :], mean.shape)
    spread = np.broadcast_to(np.asarray(tau, dtype=float)[:, None], mean.shape)
    terms = binomial_log_pmf(counts_s, counts_n, mean)
    positive = spread > 0
    if positive.any():
        terms[positive] = population_integral(counts_n[positive], counts_s[positive], mean[positive], spread[positive], no_weight)
    return terms


def held_out_scores(alpha: np.ndarray, tau: np.ndarray, shift: np.ndarray, n: np.ndarray, s: np.ndarray) -> np.ndarray:
    return np.asarray(averaged_score(held_out_terms(alpha, tau, shift, n, s)).log_density)


def season_folds(cells: pd.DataFrame, folds: int = PLAYER_FOLDS) -> pd.Series:
    return player_folds(cells.index[cells["n"] > 0], folds)


@dataclass(frozen=True)
class RateJob:
    model: str
    cells: pd.DataFrame
    count: str
    hierarchical: bool
    settings: SamplerSettings
    covariates: pd.DataFrame | None = None
    fold: int | None = None
    draws_path: Path | None = None
    score_draws: int = DELIVERED_DRAWS


def write_arrays(destination: Path, **arrays: np.ndarray) -> None:
    buffer = BytesIO()
    np.savez_compressed(buffer, **arrays)
    write_bytes_atomic(destination, buffer.getvalue())


def write_rate_draws(destination: Path, draws: RateDraws, scaling: Standardiser) -> None:
    write_arrays(
        destination,
        players=np.array(draws.players, dtype=np.int64),
        alpha=draws.alpha,
        tau=draws.tau,
        gamma=draws.gamma,
        effect=draws.effect,
        design=draws.design,
        covariate_names=np.array(scaling.names, dtype=str),
        covariate_means=scaling.means,
        covariate_scales=scaling.scales,
    )


def read_rate_draws(source: Path) -> RateDraws:
    with np.load(source) as stored:
        return RateDraws(
            tuple(int(player) for player in stored["players"]),
            stored["alpha"],
            stored["tau"],
            stored["gamma"],
            stored["effect"],
            stored["design"],
        )


def rate_job(job: RateJob) -> dict[str, Any]:
    cells = job.cells[job.cells["n"] > 0]
    folds = season_folds(job.cells)
    training = cells if job.fold is None else cells[(folds.reindex(cells.index) != job.fold).to_numpy()]
    scaling = standardiser(job.covariates, list(training.index))
    design = scaling.apply(job.covariates, list(training.index))
    counts_n = training["n"].to_numpy(dtype=float)
    counts_s = training[job.count].to_numpy(dtype=float)
    draws, fit = fit_rate(counts_n, counts_s, design, job.hierarchical, job.settings, list(training.index))
    result: dict[str, Any] = {
        "model": job.model,
        "count": job.count,
        "fold": job.fold,
        "hierarchical": job.hierarchical,
        "players": int(len(training)),
        "diagnostics": diagnostics_summary(fit),
        "alpha": interval(draws.alpha),
        "tau": interval(draws.tau) if job.hierarchical else None,
        "gamma": {name: interval(draws.gamma[:, index]) for index, name in enumerate(scaling.names)},
        "tau_draws": draws.tau[thinned(draws.n_draws, job.score_draws)].tolist() if job.hierarchical else None,
    }
    kept = draws.subset(thinned(draws.n_draws, job.score_draws))
    if job.fold is not None:
        held_out = cells[(folds.reindex(cells.index) == job.fold).to_numpy()]
        shift = kept.gamma @ scaling.apply(job.covariates, list(held_out.index)).T
        scores = held_out_scores(kept.alpha, kept.tau, shift, held_out["n"].to_numpy(), held_out[job.count].to_numpy())
        result["held_out"] = {str(int(player)): float(score) for player, score in zip(held_out.index, scores, strict=True)}
        result["elpd"] = float(scores.sum())
    if job.draws_path is not None:
        write_rate_draws(job.draws_path, kept, scaling)
        result["draws_file"] = str(job.draws_path)
    return result


def fold_comparison(model: Sequence[Mapping[str, Any]], reference: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_fold = {int(item["fold"]): float(item["elpd"]) for item in model}
    base = {int(item["fold"]): float(item["elpd"]) for item in reference}
    if set(by_fold) != set(base):
        raise ValueError("the two models were not scored on the same folds")
    converged = all(bool(item["diagnostics"]["passed"]) for item in (*model, *reference))
    return {**gate_rule({fold: by_fold[fold] - base[fold] for fold in by_fold}), "folds": "players", "converged": converged}


def season_rule_outcome(converged: bool, null_passes: int | None, null_seeds: int | None, gate_passed: bool) -> str:
    if not converged:
        return INCONCLUSIVE_CONVERGENCE
    if null_passes is not None and null_seeds is not None and null_passes >= calibration_threshold(null_seeds):
        return INCONCLUSIVE_CALIBRATION
    return CONFIRMED if gate_passed else NOT_CONFIRMED


def season_rule_sentence(outcome: str) -> str | None:
    return NOT_DISTINGUISHABLE if outcome == NOT_CONFIRMED else None


def player_rates(draws: RateDraws, players: Sequence[int], rng: np.random.Generator) -> np.ndarray:
    position = {player: index for index, player in enumerate(draws.players)}
    fitted = draws.logits()
    values = np.empty((draws.n_draws, len(players)))
    for column, player in enumerate(players):
        if int(player) in position:
            values[:, column] = fitted[:, position[int(player)]]
        else:
            values[:, column] = draws.alpha + draws.tau * rng.standard_normal(draws.n_draws)
    return expit(values)


def average_rate(draws: RateDraws) -> np.ndarray:
    return expit(draws.alpha)


def theta_draws(rate: np.ndarray, ratios: Mapping[str, np.ndarray], pair_players: np.ndarray) -> np.ndarray:
    w = np.asarray(ratios["w"])[pair_players]
    f = np.asarray(ratios["f"])[pair_players]
    return rate * (w[:, None] if rate.ndim == 2 else w) + (f[:, None] if rate.ndim == 2 else f)


def foul_theta_draws(rate: np.ndarray, foul_rate: np.ndarray, ratios: Mapping[str, np.ndarray], pair_players: np.ndarray) -> np.ndarray:
    w = np.asarray(ratios["w"])[pair_players]
    g = np.asarray(ratios["g"])[pair_players]
    return rate * (w[:, None] if rate.ndim == 2 else w) + foul_rate * (g[:, None] if rate.ndim == 2 else g)


def drive_value_draws(theta: np.ndarray, continuation: np.ndarray, pair_games: np.ndarray) -> np.ndarray:
    c = np.asarray(continuation)[pair_games]
    return theta + (c[:, None] if theta.ndim == 2 else c)


def proportional_value_draws(
    theta: np.ndarray,
    rate: np.ndarray,
    continuation: np.ndarray,
    ratios: Mapping[str, np.ndarray],
    pair_players: np.ndarray,
    pair_games: np.ndarray,
) -> np.ndarray:
    c = np.asarray(continuation)[pair_games]
    league = np.asarray(ratios["q"])[pair_players]
    factor = c / (1 - league)
    return theta + (1 - rate) * (factor[:, None] if theta.ndim == 2 else factor)


def binomial_shrinkage(draws: RateDraws, n: np.ndarray) -> np.ndarray:
    rate = expit(draws.alpha)[:, None]
    between = np.square(draws.tau)[:, None]
    within = 1.0 / (np.asarray(n, dtype=float)[None, :] * rate * (1 - rate))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.asarray(n)[None, :] > 0, between / (between + within), 0.0).mean(axis=0)


def summarise_columns(values: np.ndarray) -> list[dict[str, float]]:
    return [interval(values[:, column]) for column in range(values.shape[1])]


def player_table(
    cells: pd.DataFrame,
    draws: RateDraws,
    ratios: Mapping[str, np.ndarray],
    continuation: np.ndarray,
    pair_players: np.ndarray,
    pair_games: np.ndarray,
    horizon: str,
    rng: np.random.Generator,
    draws_path: Path | None = None,
) -> dict[str, Any]:
    players = [int(player) for player in cells.index]
    rate = player_rates(draws, players, rng)
    theta = theta_draws(rate, ratios, pair_players)
    value = drive_value_draws(theta, continuation, pair_games)
    proportional = proportional_value_draws(theta, rate, continuation, ratios, pair_players, pair_games)
    position = {player: index for index, player in enumerate(draws.players)}
    fitted_n = cells["n"].reindex(list(draws.players)).to_numpy(dtype=float)
    shrinkage = binomial_shrinkage(draws, fitted_n)
    average = average_rate(draws)
    average_theta = theta_draws(average, ratios, pair_players)
    average_value = drive_value_draws(average_theta, continuation, pair_games)
    if draws_path is not None:
        write_arrays(
            draws_path,
            players=np.array(players, dtype=np.int64),
            theta=theta,
            v_drive=value,
            average_theta=average_theta,
            average_v_drive=average_value,
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = (cells["s"] / cells["n"].where(cells["n"] > 0)).to_numpy(dtype=float)
        provider = (cells["season_points"] / cells["season_drives"].where(cells["season_drives"] > 0)).to_numpy(dtype=float)
    rows = []
    for column, player in enumerate(players):
        rows.append(
            {
                "player_id": player,
                "drives": int(cells["n"].iloc[column]),
                "raw_scoring_rate": None if np.isnan(raw[column]) else float(raw[column]),
                "provider_points_per_drive": None if np.isnan(provider[column]) else float(provider[column]),
                "rate": interval(rate[:, column]),
                "theta": interval(theta[:, column]),
                "v_drive": interval(value[:, column]),
                "v_drive_dv_k": interval(proportional[:, column]),
                "shrinkage": float(shrinkage[position[player]]) if player in position else 0.0,
                "league_posterior": player not in position,
            }
        )
    return {
        "horizon": horizon,
        "causal": False,
        "origin_adjusted": False,
        "population": POPULATION,
        "interval_kind": "uncertainty interval (posterior draws combined with bootstrap resamples), not a credible interval",
        "draws_file": None if draws_path is None else draws_path.name,
        "alpha_draws": draws.alpha.tolist(),
        "tau_draws": draws.tau.tolist(),
        "players": rows,
        "average_player": {
            "rate": interval(average),
            "theta": interval(average_theta),
            "v_drive": interval(average_value),
            "v_drive_dv_k": interval(proportional_value_draws(average_theta, average, continuation, ratios, pair_players, pair_games)),
        },
    }


def normal_inputs(cells: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[int]]:
    kept = cells[cells["n"] > 0]
    n = kept["n"].to_numpy(dtype=float)
    return (kept["points"] + kept["ft_mades"]).to_numpy(dtype=float) / n, n, [int(player) for player in kept.index]


def normal_scales(mean: np.ndarray, n: np.ndarray) -> tuple[float, float, float]:
    centre = float(np.average(mean, weights=n))
    return centre, float(np.std(mean, ddof=1)), float(np.std(np.sqrt(n) * (mean - centre), ddof=1))


def normal_posterior(
    mu: np.ndarray, tau: np.ndarray, sigma: np.ndarray, mean: np.ndarray, n: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    within = np.square(sigma)[:, None] / n[None, :]
    weight = np.square(tau)[:, None] / (np.square(tau)[:, None] + within)
    centre = mu[:, None] + weight * (mean[None, :] - mu[:, None])
    return centre + np.sqrt(weight * within) * rng.standard_normal(centre.shape)


def normal_shrinkage(tau: np.ndarray, sigma: np.ndarray, n: np.ndarray) -> np.ndarray:
    within = np.square(sigma)[:, None] / n[None, :]
    return (np.square(tau)[:, None] / (np.square(tau)[:, None] + within)).mean(axis=0)


@dataclass(frozen=True)
class NormalJob:
    cells: pd.DataFrame
    settings: SamplerSettings
    draws_path: Path | None = None
    score_draws: int = DELIVERED_DRAWS


def normal_job(job: NormalJob) -> dict[str, Any]:
    mean, n, players = normal_inputs(job.cells)
    centre, scale, unit_scale = normal_scales(mean, n)
    fit = fit_nuts(normal_model, (jnp.asarray(mean), jnp.asarray(n), centre, scale, unit_scale), job.settings, ("mu", "tau", "sigma"))
    kept = thinned(fit.n_draws, job.score_draws)
    mu, tau, sigma = (np.asarray(fit.samples[name], dtype=float)[kept] for name in ("mu", "tau", "sigma"))
    theta = normal_posterior(mu, tau, sigma, mean, n, np.random.default_rng(job.settings.seed))
    shrinkage = normal_shrinkage(tau, sigma, n)
    if job.draws_path is not None:
        write_arrays(job.draws_path, players=np.array(players, dtype=np.int64), mu=mu, tau=tau, sigma=sigma, theta=theta)
    return {
        "model": "DV-n",
        "diagnostics": diagnostics_summary(fit),
        "mu": interval(mu),
        "tau": interval(tau),
        "sigma": interval(sigma),
        "prior_scales": {"centre": centre, "scale": scale, "unit_scale": unit_scale},
        "players": [
            {"player_id": player, "theta": interval(theta[:, column]), "shrinkage": float(shrinkage[column])}
            for column, player in enumerate(players)
        ],
        "draws_file": None if job.draws_path is None else str(job.draws_path),
    }


def rank_agreement(first: Mapping[int, float], second: Mapping[int, float]) -> dict[str, float]:
    shared = sorted(set(first) & set(second))
    correlation = spearmanr([first[player] for player in shared], [second[player] for player in shared]).statistic
    return {"players": len(shared), "spearman": float(correlation)}


def largest_change(first: Mapping[int, float], second: Mapping[int, float]) -> dict[str, float]:
    shared = sorted(set(first) & set(second))
    changes = np.array([second[player] - first[player] for player in shared])
    worst = int(np.argmax(np.abs(changes))) if len(changes) else 0
    return {
        "players": len(shared),
        "player_id": int(shared[worst]) if shared else -1,
        "change": float(changes[worst]) if shared else float("nan"),
    }


@dataclass(frozen=True)
class RateMap:
    alpha: float
    gamma: np.ndarray
    tau: float
    modes: np.ndarray
    curvature: np.ndarray
    converged: bool
    objective: float


def laplace_modes(n: np.ndarray, s: np.ndarray, mean: np.ndarray, tau: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    variance = np.broadcast_to(np.square(np.asarray(tau, dtype=float)), np.shape(mean))
    precision = 1.0 / variance
    effect = decreasing_root(lambda value: s - n * expit(mean + value) - value * precision, variance * (s - n), variance * s)
    rate = expit(mean + effect)
    return effect, n * rate * (1 - rate) + precision


def laplace_marginal(n: np.ndarray, s: np.ndarray, mean: np.ndarray, tau: float) -> float:
    effect, curvature = laplace_modes(n, s, mean, tau)
    likelihood = binomial_log_pmf(s, n, mean + effect)
    return float(np.sum(likelihood - 0.5 * np.square(effect) / tau**2 - 0.5 * np.log(tau**2 * curvature)))


def fit_rate_map(n: np.ndarray, s: np.ndarray, design: np.ndarray | None = None, hierarchical: bool = True) -> RateMap:
    counts_n = np.asarray(n, dtype=float)
    counts_s = np.asarray(s, dtype=float)
    matrix = np.zeros((len(counts_n), 0)) if design is None else np.asarray(design, dtype=float)
    centre = pooled_logit(counts_n, counts_s)
    width = matrix.shape[1]
    low, high = (-0.5 * np.log(PRECISION_BOUNDS[1]), -0.5 * np.log(PRECISION_BOUNDS[0]))

    def objective(values: np.ndarray) -> float:
        alpha, gamma = values[0], values[1 : 1 + width]
        mean = alpha + matrix @ gamma
        prior = norm.logpdf(alpha, centre, LOG_SCALE) + norm.logpdf(gamma, 0.0, LOG_SCALE).sum()
        if not hierarchical:
            return -(float(binomial_log_pmf(counts_s, counts_n, mean).sum()) + prior)
        return -(laplace_marginal(counts_n, counts_s, mean, float(np.exp(values[-1]))) + prior)

    start = np.r_[centre, np.zeros(width), *([-0.5 * np.log(INITIAL_PRECISION)] if hierarchical else [])]
    bounds = [(None, None)] * (1 + width) + ([(low, high)] if hierarchical else [])
    result = minimize(objective, start, method="L-BFGS-B", bounds=bounds)
    alpha = float(result.x[0])
    gamma = np.asarray(result.x[1 : 1 + width], dtype=float)
    tau = float(np.exp(result.x[-1])) if hierarchical else 0.0
    if hierarchical:
        modes, curvature = laplace_modes(counts_n, counts_s, alpha + matrix @ gamma, tau)
    else:
        modes, curvature = np.zeros(len(counts_n)), np.full(len(counts_n), np.inf)
    return RateMap(alpha, gamma, tau, modes, curvature, bool(result.success), float(result.fun))


def log_rate(eta: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0.0, -eta)


def posterior_mean_rate(alpha: float | np.ndarray, tau: float, n: np.ndarray, s: np.ndarray) -> np.ndarray:
    counts_n = np.asarray(n, dtype=float)
    counts_s = np.asarray(s, dtype=float)
    mean = np.broadcast_to(np.asarray(alpha, dtype=float), counts_n.shape).copy()
    if tau <= 0:
        return expit(mean)
    spread = np.full(counts_n.shape, tau)
    base = population_integral(counts_n, counts_s, mean, spread, no_weight)
    return np.exp(population_integral(counts_n, counts_s, mean, spread, log_rate) - base)


def interval_width(values: np.ndarray) -> float:
    summary = interval(values)
    return summary["high"] - summary["low"]


def map_refit_draws(cells: pd.DataFrame, resamples: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    fitted = cells[cells["n"] > 0]
    n = fitted["n"].to_numpy(dtype=float)
    s = fitted["s"].to_numpy(dtype=float)
    ratios = ratio_resamples(fitted, resamples)
    theta = np.empty((len(resamples), len(fitted)))
    average = np.empty(len(resamples))
    failed = 0
    for index, chosen in enumerate(resamples):
        fit = fit_rate_map(n[chosen], s[chosen])
        failed += int(not fit.converged)
        modes, curvature = laplace_modes(n, s, np.full(len(n), fit.alpha), fit.tau)
        effect = modes + rng.standard_normal(len(n)) / np.sqrt(curvature)
        theta[index] = expit(fit.alpha + effect) * ratios["w"][index] + ratios["f"][index]
        average[index] = expit(fit.alpha) * ratios["w"][index] + ratios["f"][index]
    return {"players": [int(player) for player in fitted.index], "theta": theta, "average": average, "failed_fits": failed}


def map_refit_check(
    cells: pd.DataFrame, resamples: np.ndarray, rng: np.random.Generator, primary_theta: np.ndarray, primary_average: np.ndarray
) -> dict[str, Any]:
    joint = map_refit_draws(cells, resamples, rng)
    fitted = cells.loc[joint["players"]]
    drives = fitted["n"].to_numpy(dtype=float)
    position = {int(player): index for index, player in enumerate(cells.index)}
    rows = []
    for level in DRIVE_QUANTILES:
        column = int(np.argmin(np.abs(drives - np.quantile(drives, level, method="lower"))))
        player = joint["players"][column]
        primary = interval_width(primary_theta[:, position[player]])
        refit = interval_width(joint["theta"][:, column])
        rows.append({"quantile": level, "player_id": player, "drives": int(drives[column]), "primary_width": primary, "joint_width": refit})
    wider = [
        int(player)
        for column, player in enumerate(joint["players"])
        if interval_width(joint["theta"][:, column]) > interval_width(primary_theta[:, position[player]])
    ]
    joint_intervals = {
        str(player): interval(joint["theta"][:, column]) for column, player in enumerate(joint["players"]) if player in set(wider)
    }
    return {
        "resamples": int(len(resamples)),
        "failed_fits": joint["failed_fits"],
        "average_player": {
            "primary_width": interval_width(primary_average),
            "joint_width": interval_width(joint["average"]),
            "joint_interval": interval(joint["average"]),
        },
        "players_at_drive_quantiles": rows,
        "players_with_wider_joint_interval": wider,
        "joint_intervals_reported": joint_intervals,
    }


@dataclass(frozen=True)
class MapRefitJob:
    cells: pd.DataFrame
    resamples: np.ndarray
    seed: np.random.SeedSequence
    primary_theta: np.ndarray
    primary_average: np.ndarray


def map_refit_job(job: MapRefitJob) -> dict[str, Any]:
    return map_refit_check(job.cells, job.resamples, np.random.default_rng(job.seed), job.primary_theta, job.primary_average)


def game_sums(values: np.ndarray, games: np.ndarray, order: Sequence[object]) -> tuple[np.ndarray, np.ndarray]:
    position = {game: index for index, game in enumerate(order)}
    codes = np.array([position[game] for game in games], dtype=int)
    finite = np.isfinite(values)
    totals = np.bincount(codes[finite], weights=values[finite], minlength=len(order))
    return totals, np.bincount(codes[finite], minlength=len(order)).astype(float)


def mean_resamples(values: np.ndarray, games: np.ndarray, order: Sequence[object], resamples: np.ndarray) -> np.ndarray:
    totals, counts = game_sums(np.asarray(values, dtype=float), np.asarray(games), order)
    with np.errstate(divide="ignore", invalid="ignore"):
        return totals[resamples].sum(axis=1) / counts[resamples].sum(axis=1)


def leave_one_game_out(values: np.ndarray, games: np.ndarray, order: Sequence[object]) -> dict[str, float]:
    totals, counts = game_sums(np.asarray(values, dtype=float), np.asarray(games), order)
    with np.errstate(divide="ignore", invalid="ignore"):
        left = (totals.sum() - totals) / (counts.sum() - counts)
    return {str(game): float(value) for game, value in zip(order, left, strict=True)}


def excess_points(drives: pd.DataFrame, horizon: str) -> np.ndarray:
    return (drives[horizon_column(horizon)] - drives["direct_points"]).to_numpy(dtype=float)


def continuation(drives: pd.DataFrame, horizon: str, order: Sequence[object], resamples: np.ndarray) -> dict[str, Any]:
    values = excess_points(drives, horizon)
    games = drives["gameId"].to_numpy()
    draws = mean_resamples(values, games, order, resamples)
    return {
        "horizon": horizon,
        "version": "rebuild",
        "drives": int(len(drives)),
        "estimate": float(values.mean()),
        "interval": interval(draws),
        "resamples": draws,
        "leave_one_game_out": leave_one_game_out(values, games, order),
    }


def continuation_from_league(
    drives: pd.DataFrame,
    horizon: str,
    order: Sequence[object],
    game_resamples: np.ndarray,
    cells: pd.DataFrame,
    player_resamples: np.ndarray,
) -> dict[str, Any]:
    values = drives[horizon_column(horizon)].to_numpy(dtype=float)
    games = drives["gameId"].to_numpy()
    league = league_ratios(cells)["league_theta"]
    draws = mean_resamples(values, games, order, game_resamples) - ratio_resamples(cells, player_resamples)["league_theta"]
    return {
        "horizon": horizon,
        "version": "ten-game mean minus league theta",
        "drives": int(len(drives)),
        "estimate": float(values.mean() - league),
        "interval": interval(draws),
        "resamples": draws,
        "leave_one_game_out": {game: value - league for game, value in leave_one_game_out(values, games, order).items()},
    }


def group_difference(
    values: np.ndarray, group: np.ndarray, games: np.ndarray, order: Sequence[object], resamples: np.ndarray
) -> dict[str, Any]:
    inside = np.where(group, values, np.nan)
    outside = np.where(group, np.nan, values)
    draws = mean_resamples(inside, games, order, resamples) - mean_resamples(outside, games, order, resamples)
    left_in = leave_one_game_out(inside, games, order)
    left_out = leave_one_game_out(outside, games, order)
    return {
        "in_group": int(group.sum()),
        "others": int((~group).sum()),
        "estimate": float(np.nanmean(inside) - np.nanmean(outside)),
        "interval": interval(draws[np.isfinite(draws)]),
        "undefined_resamples": int((~np.isfinite(draws)).sum()),
        "leave_one_game_out": {game: left_in[game] - left_out[game] for game in left_in},
    }


def origin_differences(
    drives: pd.DataFrame,
    horizon: str,
    order: Sequence[object],
    resamples: np.ndarray,
    episode_drive: np.ndarray | None,
    definition: str = "primary",
) -> dict[str, Any]:
    games = drives["gameId"].to_numpy()
    outcomes = {
        "scoring_share": drives[f"scoring_{definition}"].to_numpy(dtype=float),
        f"{horizon}_points": drives[horizon_column(horizon)].to_numpy(dtype=float),
    }
    groups = {"closeout_origin": drives["closeout_origin"].to_numpy(dtype=bool)}
    if episode_drive is not None:
        groups["catch_episode"] = np.asarray(episode_drive, dtype=bool)
    result: dict[str, Any] = {"horizon": horizon, "scoring_definition": definition}
    for group_name, group in groups.items():
        result[group_name] = {name: group_difference(values, group, games, order, resamples) for name, values in outcomes.items()}
    result["sensitivity_band_for_step_7"] = {"group": "closeout_origin", "quantity": f"{horizon}_points"}
    return result


def end_type_points(drives: pd.DataFrame, horizon: str) -> dict[str, dict[str, float]]:
    grouped = drives.groupby(drives["endType"].fillna("missing"))[horizon_column(horizon)]
    return {str(name): {"drives": int(len(values)), "mean_points": float(values.mean()), "horizon": horizon} for name, values in grouped}


def ten_game_predictions(
    drives: pd.DataFrame, cells: pd.DataFrame, draws: RateDraws, definition: str, rng: np.random.Generator
) -> pd.DataFrame:
    drivers = drives["ballhandlerId"].astype(int).to_numpy()
    unique = sorted(set(drivers))
    posterior = pd.Series(player_rates(draws, unique, rng).mean(axis=0), index=unique)
    league = league_ratios(cells)["q"]
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = (cells["s"] / cells["n"].where(cells["n"] > 0)).reindex(unique)
    return pd.DataFrame(
        {
            "gameId": drives["gameId"].to_numpy(),
            "outcome": drives[f"scoring_{definition}"].to_numpy(dtype=float),
            "league": league,
            "unshrunk": raw.fillna(league).reindex(drivers).to_numpy(dtype=float),
            "posterior": posterior.reindex(drivers).to_numpy(dtype=float),
        }
    )


def bernoulli_log_score(outcome: np.ndarray, rate: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.where(outcome > 0, np.log(rate), np.log1p(-rate))


def mean_interval(values: np.ndarray) -> dict[str, float]:
    count = len(values)
    centre = float(np.mean(values))
    half = t_multiplier(count) * float(np.std(values, ddof=1)) / np.sqrt(count) if count > 1 else float("nan")
    return {"mean": centre, "low": centre - half, "high": centre + half}


def ten_game_check(predictions: pd.DataFrame) -> dict[str, Any]:
    outcome = predictions["outcome"].to_numpy(dtype=float)
    scores: dict[str, dict[str, pd.Series]] = {"log": {}, "brier": {}}
    for name in ("league", "unshrunk", "posterior"):
        rate = predictions[name].to_numpy(dtype=float)
        scores["log"][name] = pd.Series(bernoulli_log_score(outcome, rate)).groupby(predictions["gameId"].to_numpy()).sum()
        scores["brier"][name] = pd.Series(-np.square(outcome - rate)).groupby(predictions["gameId"].to_numpy()).sum()
    log_difference = scores["log"]["posterior"] - scores["log"]["league"]
    brier_difference = scores["brier"]["posterior"] - scores["brier"]["league"]
    gate = gate_rule({game: float(value) for game, value in log_difference.items()})
    return {
        "drives": int(len(predictions)),
        "totals": {kind: {name: float(values.sum()) for name, values in by_name.items()} for kind, by_name in scores.items()},
        "log_score_gate": gate,
        "negative_brier_per_game": {str(game): float(value) for game, value in brier_difference.items()},
        "negative_brier_difference": mean_interval(brier_difference.to_numpy(dtype=float)),
        "outcome": CONFIRMED if gate["passed"] else NOT_CONFIRMED,
        "expected_before_the_fit": NOT_CONFIRMED,
    }


@dataclass(frozen=True)
class SimulationJob:
    kind: str
    cells: pd.DataFrame
    drivers: np.ndarray
    games: np.ndarray
    alpha: float
    tau: float
    seed: np.random.SeedSequence


def simulated_counts(n: np.ndarray, alpha: float, tau: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    rate = expit(alpha + tau * rng.standard_normal(len(n)))
    return rate, rng.binomial(n.astype(int), rate).astype(float)


def map_fold_rule(cells: pd.DataFrame, s: np.ndarray) -> dict[str, Any]:
    folds = season_folds(cells).to_numpy()
    n = cells["n"].to_numpy(dtype=float)
    differences: dict[int, float] = {}
    for fold in sorted(set(folds)):
        train = folds != fold
        hierarchical = fit_rate_map(n[train], s[train])
        pooled = fit_rate_map(n[train], s[train], hierarchical=False)
        test_n, test_s = n[~train], s[~train]
        zero = np.zeros((1, len(test_n)))
        with_effect = held_out_terms(np.array([hierarchical.alpha]), np.array([hierarchical.tau]), zero, test_n, test_s)[0]
        without = held_out_terms(np.array([pooled.alpha]), np.zeros(1), zero, test_n, test_s)[0]
        differences[int(fold)] = float(with_effect.sum() - without.sum())
    return gate_rule(differences)


def simulated_ten_game_rule(
    cells: pd.DataFrame, s: np.ndarray, fit: RateMap, rate: np.ndarray, drivers: np.ndarray, games: np.ndarray, rng: np.random.Generator
) -> dict[str, Any]:
    n = cells["n"].to_numpy(dtype=float)
    position = pd.Series(np.arange(len(cells)), index=cells.index).reindex(drivers)
    known = position.notna().to_numpy()
    index = position.fillna(0).to_numpy(dtype=int)
    league_rate = float(s.sum() / n.sum())
    truth = np.where(known, rate[index], expit(fit.alpha))
    posterior = np.where(known, posterior_mean_rate(fit.alpha, fit.tau, n, s)[index], expit(fit.alpha))
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.where(n > 0, s / np.where(n > 0, n, 1.0), league_rate)
    outcome = (rng.random(len(drivers)) < truth).astype(float)
    predictions = pd.DataFrame(
        {
            "gameId": games,
            "outcome": outcome,
            "league": league_rate,
            "unshrunk": np.where(known, raw[index], league_rate),
            "posterior": posterior,
        }
    )
    return ten_game_check(predictions)


def normal_map(mean: np.ndarray, n: np.ndarray) -> np.ndarray:
    centre, scale, unit_scale = normal_scales(mean, n)

    def objective(values: np.ndarray) -> float:
        mu, tau, sigma = values[0], np.exp(values[1]), np.exp(values[2])
        spread = np.sqrt(tau**2 + sigma**2 / n)
        return -float(norm.logpdf(mean, mu, spread).sum() + norm.logpdf(mu, centre, scale))

    result = minimize(objective, np.array([centre, np.log(scale), np.log(unit_scale)]), method="L-BFGS-B")
    mu, tau, sigma = result.x[0], np.exp(result.x[1]), np.exp(result.x[2])
    weight = tau**2 / (tau**2 + sigma**2 / n)
    return mu + weight * (mean - mu)


def simulation_job(job: SimulationJob) -> dict[str, Any]:
    if job.kind not in SIMULATION_KINDS:
        raise ValueError(f"kind must be one of {SIMULATION_KINDS}")
    rng = np.random.default_rng(job.seed)
    cells = job.cells[job.cells["n"] > 0]
    n = cells["n"].to_numpy(dtype=float)
    tau = 0.0 if job.kind == "null" else job.tau
    rate, s = simulated_counts(n, job.alpha, tau, rng)
    ratios = league_ratios(cells)
    fit = fit_rate_map(n, s)
    estimate = posterior_mean_rate(fit.alpha, fit.tau, n, s)
    truth_theta = rate * ratios["w"] + ratios["f"]
    binomial_theta = estimate * ratios["w"] + ratios["f"]
    normal_theta = normal_map(s * ratios["w"] / n + ratios["f"], n)
    few = n <= np.quantile(n, LOW_DRIVES_QUANTILE, method="lower")
    season = map_fold_rule(cells, s)
    ten_games = simulated_ten_game_rule(cells, s, fit, rate, job.drivers, job.games, rng)

    def error(values: np.ndarray, mask: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.square(values[mask] - truth_theta[mask]))))

    everyone = np.ones(len(n), dtype=bool)
    return {
        "kind": job.kind,
        "true_tau": tau,
        "map_converged": fit.converged,
        "tau_hat": fit.tau,
        "alpha_hat": fit.alpha,
        "rank_correlation": float(spearmanr(truth_theta, binomial_theta).statistic) if tau > 0 else None,
        "season_rule_passed": bool(season["passed"]),
        "season_rule_difference": season["difference"],
        "ten_game_rule_passed": bool(ten_games["log_score_gate"]["passed"]),
        "ten_game_rule_difference": ten_games["log_score_gate"]["difference"],
        "rmse": {
            "binomial_all": error(binomial_theta, everyone),
            "normal_all": error(normal_theta, everyone),
            "binomial_lowest_quarter_of_drives": error(binomial_theta, few),
            "normal_lowest_quarter_of_drives": error(normal_theta, few),
        },
    }


def simulation_summary(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    seeds = len(items)
    season = int(sum(bool(item["season_rule_passed"]) for item in items))
    ten_games = int(sum(bool(item["ten_game_rule_passed"]) for item in items))
    tau = np.array([item["tau_hat"] for item in items], dtype=float)
    ranks = np.array([item["rank_correlation"] for item in items if item["rank_correlation"] is not None], dtype=float)
    return {
        "seeds": seeds,
        "true_tau": float(items[0]["true_tau"]) if items else float("nan"),
        "season_rule_passes": season,
        "ten_game_rule_passes": ten_games,
        "calibration_threshold": calibration_threshold(seeds),
        "tau_hat_mean": float(tau.mean()) if seeds else float("nan"),
        "tau_hat_mcse": float(tau.std(ddof=1) / np.sqrt(seeds)) if seeds > 1 else float("nan"),
        "rank_correlation_mean": float(ranks.mean()) if len(ranks) else None,
        "rmse_mean": {name: float(np.mean([item["rmse"][name] for item in items])) for name in items[0]["rmse"]} if items else {},
    }


@dataclass(frozen=True)
class OriginSimulationJob:
    kind: str
    cells: pd.DataFrame
    covariates: pd.DataFrame
    alpha: float
    tau: float
    effect: float
    seed: np.random.SeedSequence


def origin_simulation_job(job: OriginSimulationJob) -> dict[str, Any]:
    if job.kind not in ORIGIN_KINDS:
        raise ValueError(f"kind must be one of {ORIGIN_KINDS}")
    rng = np.random.default_rng(job.seed)
    cells = job.cells[job.cells["n"] > 0]
    players = list(cells.index)
    n = cells["n"].to_numpy(dtype=int)
    closeout = np.clip(cells["closeout"].to_numpy(dtype=int), 0, n)
    share = closeout / n
    scaling = standardiser(job.covariates, players)
    design = scaling.apply(job.covariates, players)
    column = scaling.names.index("closeout_share")
    base = job.alpha + job.tau * rng.standard_normal(len(n))
    if job.kind == "within_player":
        s = rng.binomial(closeout, expit(base + job.effect * (1 - share))) + rng.binomial(n - closeout, expit(base - job.effect * share))
    else:
        s = rng.binomial(n, expit(base + job.effect * design[:, column]))
    fit = fit_rate_map(n.astype(float), s.astype(float), design)
    return {
        "kind": job.kind,
        "true_effect": job.effect,
        "gamma_closeout_share": float(fit.gamma[column]),
        "tau_hat": fit.tau,
        "map_converged": fit.converged,
    }
