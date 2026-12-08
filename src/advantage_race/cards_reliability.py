from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from advantage_race.closing_model import COVERAGE

Likelihood = Literal["normal", "binomial"]
Status = Literal["fit_failed", "separates_players", "separates_high_volume_players", "does_not_separate_players"]

THRESHOLD = 0.5
LOW_QUANTILE = 0.05
SPLITS = 200
GAME_RESAMPLES = 999
SPLITS_PER_RESAMPLE = 50
FRANKS_RESAMPLES = 200
PLAYER_RESAMPLES = 999
POSSESSION_RESAMPLES = 999
EB_MAX_ITERATIONS = 200
EB_TOLERANCE = 1e-12
SECOND_HALF_FIRST_PERIOD = 3
STATUSES: tuple[Status, ...] = ("fit_failed", "separates_players", "separates_high_volume_players", "does_not_separate_players")
DISPLAYING: tuple[Status, ...] = ("separates_players", "separates_high_volume_players")
LOWER = (1 - COVERAGE) / 2
UPPER = 1 - LOWER
Z = float(norm.ppf(UPPER))


@dataclass(frozen=True)
class Layout:
    player: np.ndarray
    unit: np.ndarray
    game: np.ndarray
    unit_player: np.ndarray
    unit_start: np.ndarray
    n: np.ndarray
    m: np.ndarray

    @property
    def n_players(self) -> int:
        return len(self.n)

    @property
    def n_units(self) -> int:
        return len(self.unit_player)

    @property
    def eligible(self) -> np.ndarray:
        return self.m >= 2

    @property
    def harmonic_n(self) -> float:
        chosen = self.n[self.eligible]
        return float(len(chosen) / np.sum(1.0 / chosen)) if len(chosen) else float("nan")

    @property
    def median_n(self) -> float:
        return float(np.median(self.n))


def codes(values: np.ndarray) -> np.ndarray:
    return pd.factorize(pd.Series(values), sort=True)[0].astype(np.int64)


def make_layout(player: np.ndarray, possession: np.ndarray, game: np.ndarray) -> Layout:
    player_codes = codes(np.asarray(player))
    pairs = pd.Series(player_codes.astype(str)) + "#" + pd.Series(np.asarray(possession).astype(str))
    unit = codes(pairs.to_numpy())
    return layout_from_codes(player_codes, unit, codes(np.asarray(game)))


def layout_from_codes(player: np.ndarray, unit: np.ndarray, game: np.ndarray) -> Layout:
    n_players = int(player.max()) + 1
    n_units = int(unit.max()) + 1
    unit_player = np.zeros(n_units, dtype=np.int64)
    unit_player[unit] = player
    m = np.bincount(unit_player, minlength=n_players)
    start = np.concatenate([[0], np.cumsum(m)[:-1]]).astype(np.int64)
    return Layout(player, unit, game, unit_player, start, np.bincount(player, minlength=n_players).astype(float), m)


def spearman_brown(r: float) -> float:
    return float(2 * r / (1 + r)) if np.isfinite(r) and r > -1 else float("nan")


def group_means(values: np.ndarray, groups: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    total = np.bincount(groups, weights=values, minlength=size)
    count = np.bincount(groups, minlength=size).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return total / count, count


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    keep = np.isfinite(a) & np.isfinite(b)
    if keep.sum() < 3 or np.std(a[keep]) == 0 or np.std(b[keep]) == 0:
        return float("nan")
    return float(np.corrcoef(a[keep], b[keep])[0, 1])


def possession_halves(lay: Layout, rng: np.random.Generator) -> np.ndarray:
    keys = rng.random(lay.n_units)
    order = np.lexsort((keys, lay.unit_player))
    rank = np.empty(lay.n_units, dtype=np.int64)
    rank[order] = np.arange(lay.n_units) - lay.unit_start[lay.unit_player[order]]
    return (rank % 2)[lay.unit]


def catch_halves(lay: Layout, rng: np.random.Generator) -> np.ndarray:
    size = len(lay.player)
    order = np.lexsort((rng.random(size), lay.player))
    starts = np.concatenate([[0], np.cumsum(lay.n.astype(np.int64))[:-1]])
    rank = np.empty(size, dtype=np.int64)
    rank[order] = np.arange(size) - starts[lay.player[order]]
    return rank % 2


def half_correlation(y: np.ndarray, lay: Layout, half: np.ndarray, players: np.ndarray) -> float:
    first, _ = group_means(y[half == 0], lay.player[half == 0], lay.n_players)
    second, _ = group_means(y[half == 1], lay.player[half == 1], lay.n_players)
    return pearson(first[players], second[players])


def split_half(y: np.ndarray, lay: Layout, rng: np.random.Generator, splits: int, by: str = "possession") -> dict[str, float]:
    players = lay.eligible if by == "possession" else lay.n >= 2
    halves = possession_halves if by == "possession" else catch_halves
    rs = np.array([half_correlation(y, lay, halves(lay, rng), players) for _ in range(splits)])
    mean_r = float(np.nanmean(rs)) if np.isfinite(rs).any() else float("nan")
    return {"r_mean": mean_r, "estimate": spearman_brown(mean_r), "players": int(players.sum()), "splits": int(splits)}


def pooled_within(y: np.ndarray, player: np.ndarray, size: int) -> float:
    means, count = group_means(y, player, size)
    residual = y - means[player]
    dof = len(y) - int((count > 0).sum())
    return float(np.sum(residual**2) / dof) if dof > 0 else float("nan")


def unit_variance(y: np.ndarray, player: np.ndarray, size: int, likelihood: Likelihood) -> float:
    if likelihood == "binomial":
        share = float(np.mean(y))
        return share * (1 - share)
    return pooled_within(y, player, size)


def eb_mm(x: np.ndarray, v: np.ndarray) -> tuple[float, float]:
    keep = np.isfinite(x) & np.isfinite(v)
    x, v = np.asarray(x, dtype=float)[keep], np.asarray(v, dtype=float)[keep]
    count = len(x)
    if count < 2:
        return float(np.mean(x)) if count else float("nan"), 0.0
    mu = float(np.mean(x))
    tau2 = 0.0
    for _ in range(EB_MAX_ITERATIONS):
        tau2 = max(0.0, float(np.sum((x - mu) ** 2) / (count - 1) - np.mean(v)))
        weights = 1.0 / (tau2 + v)
        updated = float(np.sum(weights * x) / np.sum(weights))
        if abs(updated - mu) < EB_TOLERANCE:
            mu = updated
            break
        mu = updated
    return mu, tau2


def to_model_scale(tau2_data: float, unit: float, likelihood: Likelihood) -> float:
    return float(tau2_data / unit**2) if likelihood == "binomial" else float(tau2_data)


def reliability(tau2: float, unit: float, n: np.ndarray | float) -> np.ndarray:
    n = np.asarray(n, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tau2 > 0, tau2 / (tau2 + unit / n), 0.0)


def stabilization(unit: float, tau2: float) -> float:
    return float(unit / tau2) if tau2 > 0 else float("inf")


def metric_status(converged: bool, r_split: float, max_r_low: float) -> Status:
    if not converged:
        return "fit_failed"
    if np.isfinite(r_split) and r_split >= THRESHOLD:
        return "separates_players"
    if np.isfinite(max_r_low) and max_r_low >= THRESHOLD:
        return "separates_high_volume_players"
    return "does_not_separate_players"


def shown(status: Status, r_low: float) -> bool:
    return status in DISPLAYING and bool(np.isfinite(r_low) and r_low >= THRESHOLD)


@dataclass(frozen=True)
class Cells:
    player: np.ndarray
    game: np.ndarray
    count: np.ndarray
    total: np.ndarray
    squares: np.ndarray
    n_games: int


def make_cells(y: np.ndarray, lay: Layout) -> Cells:
    key = lay.player.astype(np.int64) * (int(lay.game.max()) + 1) + lay.game
    cell = codes(key)
    size = int(cell.max()) + 1
    player = np.zeros(size, dtype=np.int64)
    game = np.zeros(size, dtype=np.int64)
    player[cell] = lay.player
    game[cell] = lay.game
    return Cells(
        player,
        game,
        np.bincount(cell, minlength=size).astype(float),
        np.bincount(cell, weights=y, minlength=size),
        np.bincount(cell, weights=y * y, minlength=size),
        int(lay.game.max()) + 1,
    )


def copies_of(draw: np.ndarray) -> np.ndarray:
    seen: dict[int, int] = {}
    result = np.zeros(len(draw), dtype=np.int64)
    for position, game in enumerate(draw):
        result[position] = seen.get(int(game), 0)
        seen[int(game)] = result[position] + 1
    return result


def resampled_cells(cells: Cells, draw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    copy = copies_of(draw)
    by_game = [np.flatnonzero(cells.game == game) for game in range(cells.n_games)]
    chosen = np.concatenate([by_game[game] for game in draw])
    copy_per_cell = np.concatenate([np.full(len(by_game[game]), copy[position]) for position, game in enumerate(draw)])
    return chosen, codes(cells.player[chosen] * (len(draw) + 1) + copy_per_cell)


def eb_from_cells(count: np.ndarray, total: np.ndarray, squares: np.ndarray, likelihood: Likelihood) -> tuple[float, float, float]:
    n = count
    means = total / n
    if likelihood == "binomial":
        share = float(total.sum() / n.sum())
        unit = share * (1 - share)
    else:
        dof = n.sum() - len(n)
        unit = float((squares.sum() - np.sum(total**2 / n)) / dof) if dof > 0 else float("nan")
    _, tau2 = eb_mm(means, unit / n)
    return tau2, unit, float(np.median(n))


def player_totals(cells: Cells, chosen: np.ndarray, key: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    size = int(key.max()) + 1
    return (
        np.bincount(key, weights=cells.count[chosen], minlength=size),
        np.bincount(key, weights=cells.total[chosen], minlength=size),
        np.bincount(key, weights=cells.squares[chosen], minlength=size),
    )


def tau2_bootstrap(cells: Cells, likelihood: Likelihood, draws: np.ndarray) -> np.ndarray:
    values = np.empty(len(draws))
    for index, draw in enumerate(draws):
        chosen, key = resampled_cells(cells, draw)
        values[index] = eb_from_cells(*player_totals(cells, chosen, key), likelihood)[0]
    return values


def level_two(y: np.ndarray, lay: Layout, likelihood: Likelihood, draws: np.ndarray, full_tau2: float | None = None) -> dict[str, Any]:
    cells = make_cells(y, lay)
    boot = tau2_bootstrap(cells, likelihood, draws)
    unit = unit_variance(y, lay.player, lay.n_players, likelihood)
    tau2_low = float(np.quantile(boot, LOW_QUANTILE))
    means, _ = group_means(y, lay.player, lay.n_players)
    _, tau2_point = eb_mm(means, unit / lay.n) if full_tau2 is None else (0.0, full_tau2)
    r_low = reliability(tau2_low, unit, lay.n)
    with np.errstate(divide="ignore"):
        n_star_boot = np.where(boot > 0, unit / boot, np.inf)
    return {
        "unit_variance": unit,
        "tau2_eb_data": float(tau2_point),
        "tau2_eb": to_model_scale(tau2_point, unit, likelihood),
        "tau2_low_data": tau2_low,
        "tau2_low": to_model_scale(tau2_low, unit, likelihood),
        "n_star_eb": stabilization(unit, tau2_point),
        "n_star_up": stabilization(unit, tau2_low),
        "n_star_bootstrap_interval": [float(value) for value in np.quantile(n_star_boot, [LOWER, UPPER])],
        "reliability_low": r_low,
        "reliability_point_eb": reliability(tau2_point, unit, lay.n),
        "resamples": int(len(draws)),
    }


def game_draws(rng: np.random.Generator, n_games: int, resamples: int) -> np.ndarray:
    return rng.integers(0, n_games, (resamples, n_games))


def resample_catches(lay: Layout, draw: np.ndarray) -> tuple[np.ndarray, Layout]:
    copy = copies_of(draw)
    by_game = [np.flatnonzero(lay.game == game) for game in range(int(lay.game.max()) + 1)]
    index = np.concatenate([by_game[game] for game in draw])
    copy_per_row = np.concatenate([np.full(len(by_game[game]), copy[position]) for position, game in enumerate(draw)])
    instance = np.concatenate([np.full(len(by_game[game]), position) for position, game in enumerate(draw)])
    scale = len(draw) + 1
    player = codes(lay.player[index] * scale + copy_per_row)
    unit = codes(lay.unit[index] * scale + copy_per_row)
    return index, layout_from_codes(player, unit, instance)


def two_game_reliability(y: np.ndarray, lay: Layout) -> dict[str, Any]:
    frame = pd.DataFrame({"p": lay.player, "g": lay.game, "y": y})
    cell = frame.groupby(["p", "g"])["y"].mean().reset_index()
    games = cell.groupby("p")["g"].transform("size")
    pairs = cell[games == 2].sort_values(["p", "g"])
    first = pairs.groupby("p")["y"].first().to_numpy()
    second = pairs.groupby("p")["y"].last().to_numpy()
    r = pearson(first, second)
    return {"players": int(len(first)), "r": r, "estimate": spearman_brown(r)}


def game_halves_reliability(y: np.ndarray, lay: Layout, period: np.ndarray) -> dict[str, Any]:
    late = np.asarray(period) >= SECOND_HALF_FIRST_PERIOD
    first, n_first = group_means(y[~late], lay.player[~late], lay.n_players)
    second, n_second = group_means(y[late], lay.player[late], lay.n_players)
    both = (n_first > 0) & (n_second > 0)
    r = pearson(first[both], second[both])
    return {"players": int(both.sum()), "r": r, "estimate": spearman_brown(r)}


def held_out_errors(y: np.ndarray, lay: Layout, half: np.ndarray, likelihood: Likelihood) -> dict[str, float]:
    players = lay.eligible
    a, n_a = group_means(y[half == 0], lay.player[half == 0], lay.n_players)
    b, n_b = group_means(y[half == 1], lay.player[half == 1], lay.n_players)
    keep = players & (n_a > 0) & (n_b > 0)
    unit_a = unit_variance(y[half == 0], lay.player[half == 0], lay.n_players, likelihood)
    unit_b = unit_variance(y[half == 1], lay.player[half == 1], lay.n_players, likelihood)
    mu, tau2 = eb_mm(a[keep], unit_a / n_a[keep])
    weight = reliability(tau2, unit_a, n_a[keep])
    league = float(np.mean(y[half == 0]))
    predictions = {"eb": mu + weight * (a[keep] - mu), "naive": a[keep], "mean": np.full(int(keep.sum()), league)}
    oracle = float(np.sum(unit_b / n_b[keep]))
    sspe = {name: float(np.sum((value - b[keep]) ** 2)) for name, value in predictions.items()}
    tse = {name: value - oracle for name, value in sspe.items()}
    naive = tse["naive"]
    usable = naive > 0
    return {
        "tse_eb_over_naive": tse["eb"] / naive if usable else float("nan"),
        "tse_mean_over_naive": tse["mean"] / naive if usable else float("nan"),
        "tse_eb_minus_mean_over_naive": (tse["eb"] - tse["mean"]) / naive if usable else float("nan"),
        "sspe_eb_over_naive": sspe["eb"] / sspe["naive"] if sspe["naive"] > 0 else float("nan"),
        "sspe_mean_over_naive": sspe["mean"] / sspe["naive"] if sspe["naive"] > 0 else float("nan"),
    }


VALIDATION_KEYS = (
    "tse_eb_over_naive",
    "tse_mean_over_naive",
    "tse_eb_minus_mean_over_naive",
    "sspe_eb_over_naive",
    "sspe_mean_over_naive",
)


def validation_means(y: np.ndarray, lay: Layout, likelihood: Likelihood, rng: np.random.Generator, splits: int) -> dict[str, float]:
    rows = [held_out_errors(y, lay, possession_halves(lay, rng), likelihood) for _ in range(splits)]
    return {key: float(np.nanmean([row[key] for row in rows])) for key in VALIDATION_KEYS}


def validation_reading(estimate: Mapping[str, float], intervals: Mapping[str, list[float]]) -> dict[str, Any]:
    eb_naive = intervals["tse_eb_over_naive"]
    eb_mean = intervals["tse_eb_minus_mean_over_naive"]
    better_than_naive = bool(np.isfinite(eb_naive[1]) and eb_naive[1] < 1)
    not_worse_than_mean = bool(np.isfinite(eb_mean[0]) and eb_mean[0] <= 0)
    if better_than_naive and not_worse_than_mean:
        sentence = "shrinkage validated"
    elif not better_than_naive:
        sentence = "shrinkage not better than the naive mean on held-out halves"
    else:
        sentence = "shrinkage not better than the league mean on held-out halves"
    return {"validated": better_than_naive and not_worse_than_mean, "sentence": sentence}


def franks_discrimination(y: np.ndarray, lay: Layout, rng: np.random.Generator, resamples: int) -> float:
    unit_sum = np.bincount(lay.unit, weights=y, minlength=lay.n_units)
    unit_count = np.bincount(lay.unit, minlength=lay.n_units).astype(float)
    order = np.argsort(lay.unit_player, kind="stable")
    sorted_sum, sorted_count, owner = unit_sum[order], unit_count[order], lay.unit_player[order]
    boot = np.empty((resamples, lay.n_players))
    for index in range(resamples):
        pick = lay.unit_start[owner] + np.floor(rng.random(lay.n_units) * lay.m[owner]).astype(np.int64)
        total = np.bincount(owner, weights=sorted_sum[pick], minlength=lay.n_players)
        count = np.bincount(owner, weights=sorted_count[pick], minlength=lay.n_players)
        boot[index] = total / count
    means, _ = group_means(y, lay.player, lay.n_players)
    chosen = lay.eligible
    spread = float(np.var(means[chosen], ddof=1))
    return float(1 - np.var(boot[:, chosen], axis=0, ddof=1).mean() / spread) if spread > 0 else float("nan")


def morris_interval(means: np.ndarray, n: np.ndarray, unit: float, covariates: int = 1) -> dict[str, np.ndarray]:
    sampling = unit / n
    mu, tau2 = eb_mm(means, sampling)
    count = len(means)
    shrink = sampling / (sampling + tau2) if tau2 > 0 else np.ones(count)
    centre = mu + (1 - shrink) * (means - mu)
    extra = (2.0 / (count - covariates - 2)) * shrink**2
    variance = sampling * (1 - ((count - covariates) / count) * shrink) + extra * (means - mu) ** 2
    half = Z * np.sqrt(np.maximum(variance, 0.0))
    return {"centre": centre, "low": centre - half, "high": centre + half}


def percentile(values: np.ndarray) -> list[float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return [float("nan"), float("nan")]
    return [float(value) for value in np.quantile(finite, [LOWER, UPPER])]


def spearman_with_interval(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, resamples: int) -> dict[str, Any]:
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x, dtype=float)[keep], np.asarray(y, dtype=float)[keep]
    if len(x) < 3:
        return {"rho": float("nan"), "interval": [float("nan"), float("nan")], "players": int(len(x))}
    rho = float(spearmanr(x, y).statistic)
    boot = np.empty(resamples)
    for index in range(resamples):
        pick = rng.integers(0, len(x), len(x))
        boot[index] = spearmanr(x[pick], y[pick]).statistic if np.std(x[pick]) > 0 and np.std(y[pick]) > 0 else np.nan
    return {"rho": rho, "interval": percentile(boot), "players": int(len(x)), "resamples": int(resamples)}


def excludes_zero(interval: list[float]) -> bool:
    return bool(np.isfinite(interval[0]) and np.isfinite(interval[1]) and (interval[0] > 0 or interval[1] < 0))


def bootstrap_statistics(
    y: np.ndarray,
    lay: Layout,
    period: np.ndarray,
    likelihood: Likelihood,
    draws: np.ndarray,
    rng: np.random.Generator,
    splits: int,
) -> dict[str, np.ndarray]:
    out: dict[str, list[float]] = {"split_half": [], "between_games": [], "game_halves": [], **{key: [] for key in VALIDATION_KEYS}}
    for draw in draws:
        index, sample = resample_catches(lay, draw)
        values = y[index]
        out["split_half"].append(split_half(values, sample, rng, splits)["estimate"])
        out["between_games"].append(two_game_reliability(values, sample)["estimate"])
        out["game_halves"].append(game_halves_reliability(values, sample, np.asarray(period)[index])["estimate"])
        for key, value in validation_means(values, sample, likelihood, rng, splits).items():
            out[key].append(value)
    return {key: np.asarray(value, dtype=float) for key, value in out.items()}


def reliability_block(
    y: np.ndarray,
    lay: Layout,
    period: np.ndarray,
    likelihood: Likelihood,
    rng: np.random.Generator,
    splits: int = SPLITS,
    resamples: int = GAME_RESAMPLES,
    splits_per_resample: int = SPLITS_PER_RESAMPLE,
    franks_resamples: int = FRANKS_RESAMPLES,
) -> dict[str, Any]:
    draws = game_draws(rng, int(lay.game.max()) + 1, resamples)
    split = split_half(y, lay, rng, splits)
    catch = split_half(y, lay, rng, splits, by="catch")
    games = two_game_reliability(y, lay)
    halves = game_halves_reliability(y, lay, period)
    validation = validation_means(y, lay, likelihood, rng, splits)
    boot = bootstrap_statistics(y, lay, period, likelihood, draws, rng, splits_per_resample)
    intervals = {key: percentile(boot[key]) for key in VALIDATION_KEYS}
    return {
        "split_half": {**split, "interval": percentile(boot["split_half"]), "harmonic_n": lay.harmonic_n},
        "split_catch": catch,
        "between_games": {**games, "interval": percentile(boot["between_games"])},
        "game_halves": {**halves, "interval": percentile(boot["game_halves"])},
        "franks": franks_discrimination(y, lay, rng, franks_resamples),
        "franks_label": "biased upward when players have few possessions",
        "validation": {
            "estimate": validation,
            "intervals": intervals,
            **validation_reading(validation, intervals),
            "unit": "possession halves within player (declared deviation from leave-one-game-out)",
        },
        "level_two": level_two(y, lay, likelihood, draws),
        "game_draws": draws,
    }


def null_seed(
    y: np.ndarray,
    lay: Layout,
    likelihood: Likelihood,
    rng: np.random.Generator,
    splits: int,
    resamples: int,
) -> dict[str, Any]:
    permuted = y.copy()
    for game in np.unique(lay.game):
        where = np.flatnonzero(lay.game == game)
        permuted[where] = permuted[rng.permutation(where)]
    split = split_half(permuted, lay, rng, splits)["estimate"]
    second = level_two(permuted, lay, likelihood, game_draws(rng, int(lay.game.max()) + 1, resamples))
    return {
        "split_half": split,
        "level1_false_pass": bool(np.isfinite(split) and split >= THRESHOLD),
        "level2_false_display": bool(np.nanmax(second["reliability_low"]) >= THRESHOLD),
        "point_rule_display": bool(np.nanmax(second["reliability_point_eb"]) >= THRESHOLD),
    }


def summarise_null(records: list[Mapping[str, Any]], threshold: int) -> dict[str, Any]:
    level1 = int(sum(bool(item["level1_false_pass"]) for item in records))
    level2 = int(sum(bool(item["level2_false_display"]) for item in records))
    return {
        "seeds": len(records),
        "threshold": threshold,
        "level1_false_passes": level1,
        "level2_false_displays": level2,
        "point_rule_displays": int(sum(bool(item["point_rule_display"]) for item in records)),
        "calibrated": level1 < threshold and level2 < threshold,
        "note": None if level1 < threshold and level2 < threshold else "rule not calibrated for this metric",
    }


def family_wise(per_metric: Mapping[str, list[Mapping[str, Any]]]) -> dict[str, Any]:
    lengths = {len(records) for records in per_metric.values()}
    if len(lengths) != 1:
        return {"seeds": 0, "any_false_display": None}
    seeds = lengths.pop()
    hits = sum(any(bool(records[seed]["level2_false_display"]) for records in per_metric.values()) for seed in range(seeds))
    return {"seeds": seeds, "any_false_display": int(hits), "share": hits / seeds if seeds else float("nan"), "metrics": sorted(per_metric)}


def power_seed(
    lay: Layout,
    likelihood: Likelihood,
    centre: float,
    tau: float,
    sigma: float,
    rng: np.random.Generator,
    splits: int,
) -> bool:
    effect = rng.normal(0.0, tau, lay.n_players)
    if likelihood == "binomial":
        probability = 1 / (1 + np.exp(-(centre + effect[lay.player])))
        y = (rng.random(len(lay.player)) < probability).astype(float)
    else:
        y = centre + effect[lay.player] + rng.normal(0.0, sigma, len(lay.player))
    estimate = split_half(y, lay, rng, splits)["estimate"]
    return bool(np.isfinite(estimate) and estimate >= THRESHOLD)


def seeded(seed: int, *stream: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, *stream]))


def chunked(total: int, size: int) -> list[range]:
    return [range(start, min(start + size, total)) for start in range(0, total, size)]
