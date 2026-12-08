from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import halfnorm

from advantage_race.cards_reliability import LOW_QUANTILE, LOWER, THRESHOLD, UPPER, Z, metric_status
from advantage_race.race_model import LOG_SCALE

TOTAL_ROW = "total"
STEP6_FILES = ("step_8", "drive_value", "verdicts", "shot_value")
STEP6_REQUIRED: dict[str, tuple[tuple[str, ...], ...]] = {
    "step_8": (
        ("shooter_effects", "label_contrast_companion"),
        ("shooter_effects", "tracking", "shooter_two"),
        ("shooter_effects", "tracking", "shooter_three"),
        ("shooter_curves",),
        ("free_throws", "per_player"),
        ("free_throws", "player_sd"),
        ("drive_players", "possession", "players"),
        ("drive_players", "possession", "average_player"),
        ("end_type_shares", "turnover"),
        ("end_type_shares", "kickout"),
        ("end_type_draws_files",),
    ),
    "drive_value": (("horizon",), ("causal",), ("population",)),
    "verdicts": (("drive",),),
    "shot_value": (("draws", "V1", "sd_draws"),),
}
SHOOTER_COLUMNS = ("player_id", "mean", "low", "high")
FREE_THROW_COLUMNS = ("player_id", "mean", "low", "high", "attempts")
DRIVE_PLAYER_KEYS = ("player_id", "drives", "rate", "theta", "v_drive", "v_drive_dv_k", "shrinkage", "league_posterior")
END_TYPE_KEYS = ("alpha", "tau", "diagnostics")
DRAWS_FILE_KEYS = ("alpha", "tau", "effect", "players")
OPTIONAL_DRAWS_FILE_KEYS = ("n",)
STEP7_REQUIRED = {"primary": (("evidence",), ("sentence",), ("headline",), ("causal",)), "dose_response": (("spline",),)}
OVERLAY_EVIDENCE = ("confirmed", "estimated_not_confirmed")
SHOOTER_BLOCKS = {"S3_two": "shooter_two", "S3_three": "shooter_three"}
SEASON_LABEL = "model-based reliability (season totals; no split-half possible)"
SEASON_STATUS_NOTE = "season status from the model (no split-half possible); less conservative than the ten-game split-half"
TAU_GRID = 801
GRID_EDGE_MASS = 1e-6
GRID_MAX_WIDENINGS = 8


class SchemaError(ValueError):
    def __init__(self, missing: Sequence[str]) -> None:
        self.missing = list(missing)
        super().__init__("missing keys: " + ", ".join(self.missing))


def is_synthetic(payload: Mapping[str, Any]) -> bool:
    marker = payload.get("synthetic")
    return marker is not None and marker is not False


def nested(payload: Mapping[str, Any], path: Sequence[str]) -> Any:
    value: Any = payload
    for key in path:
        if not isinstance(value, Mapping) or key not in value:
            raise KeyError(".".join(path))
        value = value[key]
    return value


def missing_keys(name: str, payload: Mapping[str, Any], required: Sequence[Sequence[str]]) -> list[str]:
    found = []
    for path in required:
        try:
            nested(payload, path)
        except KeyError:
            found.append(f"{name}: {'.'.join(path)}")
    return found


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


@dataclass(frozen=True)
class Loaded:
    directory: Path
    payloads: Mapping[str, Mapping[str, Any]]
    hashes: Mapping[str, str]


def load_outputs(
    directory: Path, required: Mapping[str, Sequence[Sequence[str]]], synthetic_run: bool, extra_checks: bool = True
) -> Loaded:
    payloads: dict[str, Mapping[str, Any]] = {}
    hashes: dict[str, str] = {}
    missing: list[str] = []
    for name, paths in required.items():
        path = directory / f"{name}.json"
        if not path.is_file():
            missing.append(f"{name}: file {path.name}")
            continue
        payload = json.loads(path.read_text())
        if is_synthetic(payload) and not synthetic_run:
            missing.append(f"{name}: marked synthetic ({payload.get('synthetic')}); a real run refuses it")
        if synthetic_run and not is_synthetic(payload):
            missing.append(f"{name}: real outputs; a synthetic run refuses them")
        missing.extend(missing_keys(name, payload, paths))
        payloads[name] = payload
        hashes[name] = file_hash(path)
    if extra_checks and "step_8" in payloads and not missing:
        missing.extend(step6_row_checks(payloads["step_8"]))
    if missing:
        raise SchemaError(missing)
    return Loaded(directory, payloads, hashes)


def step6_row_checks(step_8: Mapping[str, Any]) -> list[str]:
    found = []
    for block in SHOOTER_BLOCKS.values():
        table = step_8["shooter_effects"]["tracking"][block]
        found.extend(f"step_8: shooter_effects.tracking.{block}.{key}" for key in SHOOTER_COLUMNS if key not in table)
    per_player = step_8["free_throws"]["per_player"]
    found.extend(f"step_8: free_throws.per_player.{key}" for key in FREE_THROW_COLUMNS if key not in per_player)
    for row in step_8["drive_players"]["possession"]["players"][:1]:
        found.extend(f"step_8: drive_players.possession.players[].{key}" for key in DRIVE_PLAYER_KEYS if key not in row)
    for name in ("turnover", "kickout"):
        found.extend(f"step_8: end_type_shares.{name}.{key}" for key in END_TYPE_KEYS if key not in step_8["end_type_shares"][name])
    return found


def load_step6(directory: Path, synthetic_run: bool) -> Loaded:
    return load_outputs(directory, STEP6_REQUIRED, synthetic_run)


def load_step7(directory: Path, synthetic_run: bool) -> Loaded:
    return load_outputs(directory, STEP7_REQUIRED, synthetic_run, extra_checks=False)


def read_draws(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as stored:
        missing = [key for key in DRAWS_FILE_KEYS if key not in stored]
        if missing:
            raise SchemaError([f"{path.name}: {key}" for key in missing])
        return {key: np.asarray(stored[key]) for key in (*DRAWS_FILE_KEYS, *OPTIONAL_DRAWS_FILE_KEYS) if key in stored}


def league_footer(step7: Loaded | None) -> dict[str, Any]:
    if step7 is None:
        return {"status": "step 7 not run", "sentence": None, "overlay": False}
    primary = step7.payloads["primary"]
    step7_sentence = str(primary["sentence"]).rstrip(".")
    sentence = f"League result (step 7): {step7_sentence}. This is an average over all catches; it is not a cost for this player."
    overlay = primary["evidence"] in OVERLAY_EVIDENCE
    return {
        "status": "ok",
        "evidence": primary["evidence"],
        "sentence": sentence,
        "overlay": overlay,
        "curve": step7.payloads["dose_response"]["spline"] if overlay else None,
        "curve_label": "league average over all catches, not this player's cost" if overlay else None,
        "causal": False,
    }


def season_counts(rows: pd.DataFrame, columns: Sequence[str], aliases: Mapping[int, int] | None = None) -> pd.DataFrame:
    kept = rows[rows["team_name"].astype(str) != TOTAL_ROW].copy()
    if aliases:
        kept["player_id"] = kept["player_id"].map(lambda value: aliases.get(int(value), int(value)))
    return kept.groupby("player_id")[list(columns)].sum().astype(int)


def catch_and_shoot_net(season_shots: pd.DataFrame, shots: pd.DataFrame, aliases: Mapping[int, int] | None = None) -> dict[str, Any]:
    season = season_counts(season_shots, ("cns_attempts", "od_attempts"), aliases)
    flags = shots.dropna(subset=["catchAndShoot"])
    flag = flags["catchAndShoot"].astype(bool)
    ten = pd.DataFrame({"cns": flag.groupby(flags["playerId"]).sum(), "od": (~flag).groupby(flags["playerId"]).sum()})
    ten = ten.reindex(season.index).fillna(0).astype(int)
    unknown = sorted(int(player) for player in set(flags["playerId"].astype(int)) - set(season.index.astype(int)))
    net = pd.DataFrame({"successes": season["cns_attempts"] - ten["cns"], "trials": None}, index=season.index)
    od = season["od_attempts"] - ten["od"]
    net["trials"] = net["successes"] + od
    violations = {int(player): [] for player in season.index[(net["successes"] < 0) | (od < 0)]}
    for player in violations:
        if net.loc[player, "successes"] < 0:
            violations[player].append("ten-game catch-and-shoot shots exceed the season cns_attempts")
        if od.loc[player] < 0:
            violations[player].append("ten-game other shots exceed the season od_attempts")
    kept = net.drop(index=list(violations))
    kept = kept[kept["trials"] > 0]
    return {
        "table": kept.astype(int),
        "violations": violations,
        "ten_game_players_without_season_row": unknown,
        "unclassified_ten_game_shots": int(shots["catchAndShoot"].isna().sum()),
    }


@dataclass(frozen=True)
class GridPosterior:
    tau: np.ndarray
    weights: np.ndarray
    centre: float
    effect_variance: np.ndarray

    def tau2_quantile(self, q: float) -> float:
        cumulative = np.cumsum(self.weights)
        return float(self.tau[min(int(np.searchsorted(cumulative, q)), len(self.tau) - 1)] ** 2)

    @property
    def tau2_median(self) -> float:
        return self.tau2_quantile(0.5)


def empirical_logit(successes: np.ndarray, trials: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    successes = np.asarray(successes, dtype=float)
    failures = np.asarray(trials, dtype=float) - successes
    return np.log((successes + 0.5) / (failures + 0.5)), 1.0 / (successes + 0.5) + 1.0 / (failures + 0.5)


def tau_grid_terms(x: np.ndarray, v: np.ndarray, tau: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    total = tau[:, None] ** 2 + v[None, :]
    precision = (1.0 / total).sum(axis=1)
    centre = (x[None, :] / total).sum(axis=1) / precision
    log_post = (
        halfnorm.logpdf(tau, scale=LOG_SCALE)
        - 0.5 * np.log(precision)
        - 0.5 * np.log(total).sum(axis=1)
        - 0.5 * ((x[None, :] - centre[:, None]) ** 2 / total).sum(axis=1)
    )
    return log_post, centre, 1.0 / precision


def grid_posterior(successes: np.ndarray, trials: np.ndarray) -> GridPosterior:
    x, v = empirical_logit(successes, trials)
    high = float(np.sqrt(max(np.var(x), float(np.mean(v))))) * 2
    for _ in range(GRID_MAX_WIDENINGS):
        tau = np.linspace(0.0, high, TAU_GRID)
        log_post, centre, centre_variance = tau_grid_terms(x, v, tau)
        weights = np.exp(log_post - log_post.max())
        weights /= weights.sum()
        if weights[-1] < GRID_EDGE_MASS:
            tau2 = tau[:, None] ** 2
            with np.errstate(divide="ignore", invalid="ignore"):
                data_weight = np.where(tau2 > 0, tau2 / (tau2 + v[None, :]), 0.0)
            conditional_variance = data_weight * v[None, :] + data_weight**2 * centre_variance[:, None]
            conditional_mean = data_weight * (x[None, :] - centre[:, None])
            mean = weights @ conditional_mean
            second = weights @ (conditional_variance + conditional_mean**2)
            return GridPosterior(tau, weights, float(weights @ centre), second - mean**2)
        high *= 2
    raise RuntimeError("the tau grid did not contain the posterior after the maximum number of widenings")


def harmonic(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[values > 0]
    return float(len(values) / np.sum(1.0 / values)) if len(values) else float("nan")


def odds_slope(reliability: np.ndarray, n: np.ndarray) -> float:
    reliability = np.asarray(reliability, dtype=float)
    n = np.asarray(n, dtype=float)
    keep = (reliability > 0) & (reliability < 1) & (n > 0)
    return float(np.median(reliability[keep] / (1 - reliability[keep]) / n[keep])) if keep.any() else 0.0


def reliability_from_slope(slope: float, n: float) -> float:
    return float(slope * n / (1 + slope * n))


def interval_variance(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    return ((np.asarray(high, dtype=float) - np.asarray(low, dtype=float)) / (2 * Z)) ** 2


def interval_reliability(low: np.ndarray, high: np.ndarray, tau2: float) -> np.ndarray:
    if tau2 <= 0:
        return np.zeros(len(np.atleast_1d(low)))
    return np.maximum(0.0, 1 - interval_variance(low, high) / tau2)


@dataclass(frozen=True)
class SeasonMetric:
    id: str
    name: str
    source: str
    players: pd.DataFrame
    tau2_median: float | None
    tau2_low: float | None
    tau2_low_label: str
    harmonic_n: float
    reliability_at_harmonic: float
    extra: Mapping[str, Any] = field(default_factory=dict)


def season_status(metric: SeasonMetric, converged: bool = True) -> dict[str, Any]:
    low = metric.players["reliability_low"].to_numpy(dtype=float) if "reliability_low" in metric.players else np.array([np.nan])
    max_low = float(np.nanmax(low)) if np.isfinite(low).any() else float("nan")
    status = metric_status(converged, metric.reliability_at_harmonic, max_low)
    shown = np.isfinite(low) & (low >= THRESHOLD) & (status in ("separates_players", "separates_high_volume_players"))
    return {"status": status, "shown": shown.tolist(), "label": SEASON_LABEL, "note": SEASON_STATUS_NOTE}


def shooter_metric(step_8: Mapping[str, Any], shot_value: Mapping[str, Any], key: str, attempts: pd.Series) -> SeasonMetric:
    block = SHOOTER_BLOCKS[key]
    table = pd.DataFrame({column: step_8["shooter_effects"]["tracking"][block][column] for column in SHOOTER_COLUMNS})
    sd = np.asarray(shot_value["draws"]["V1"]["sd_draws"][block], dtype=float)
    tau2_median = float(np.median(sd**2))
    tau2_low = float(np.quantile(sd**2, LOW_QUANTILE))
    table["reliability"] = interval_reliability(table["low"], table["high"], tau2_median)
    table["reliability_low"] = interval_reliability(table["low"], table["high"], tau2_low)
    delivered = step_8["shooter_effects"]["tracking"][block]
    if "attempts" in delivered and "made" in delivered:
        table["attempts"] = np.asarray(delivered["attempts"], dtype=float)
        table["made"] = np.asarray(delivered["made"], dtype=float)
        source = "attempts and makes that entered the V1 model (step 6 export)"
    else:
        table["attempts"] = attempts.reindex(table["player_id"].astype(int)).to_numpy(dtype=float)
        source = "season aggregate attempts (gross), for the harmonic mean only; step 6 does not export the V1 model counts"
    slope = odds_slope(table["reliability"], table["attempts"])
    n_h = harmonic(table["attempts"].dropna())
    total = float(np.var(table["mean"], ddof=1) + np.mean(interval_variance(table["low"], table["high"])))
    return SeasonMetric(
        key,
        f"Shooter effect, {block.split('_')[1]}s (V1)",
        f"step_8.shooter_effects.tracking.{block}; shot_value.draws.V1.sd_draws.{block}",
        table,
        tau2_median,
        tau2_low,
        "5% quantile of the posterior draws of the shooter sd, squared",
        n_h,
        reliability_from_slope(slope, n_h),
        {
            "law_of_total_variance_tau2": total,
            "attempts_source": source,
            "label_contrast_companion": step_8["shooter_effects"].get("label_contrast_companion"),
        },
    )


def free_throw_metric(step_8: Mapping[str, Any]) -> SeasonMetric:
    free = step_8["free_throws"]
    table = pd.DataFrame({column: free["per_player"][column] for column in FREE_THROW_COLUMNS})
    sd = free["player_sd"]
    tau2_median = float(sd["median"]) ** 2
    draws = free.get("player_sd_draws")
    if draws is not None:
        tau2_low = float(np.quantile(np.square(np.asarray(draws, dtype=float)), LOW_QUANTILE))
        label = "5% quantile of the posterior draws of the player sd, squared"
    else:
        tau2_low = float(sd["low"]) ** 2
        label = "2.5% quantile of the player sd, squared (step 6 delivers its 95% interval only; more conservative than the 5% quantile)"
    variance = interval_variance(logit(table["low"].to_numpy(dtype=float)), logit(table["high"].to_numpy(dtype=float)))
    table["reliability"] = np.maximum(0.0, 1 - variance / tau2_median) if tau2_median > 0 else 0.0
    table["reliability_low"] = np.maximum(0.0, 1 - variance / tau2_low) if tau2_low > 0 else 0.0
    slope = odds_slope(table["reliability"], table["attempts"])
    n_h = harmonic(table["attempts"])
    return SeasonMetric(
        "S4",
        "Free-throw probability",
        "step_8.free_throws.per_player; step_8.free_throws.player_sd",
        table,
        tau2_median,
        tau2_low,
        label,
        n_h,
        reliability_from_slope(slope, n_h),
        {"variance_scale": "interval ends on the probability scale mapped to the logit scale (monotone, so the quantiles map exactly)"},
    )


def drive_metric(step_8: Mapping[str, Any], drive_value: Mapping[str, Any] | None, verdict: Any = None) -> SeasonMetric:
    possession = step_8["drive_players"]["possession"]
    rows = possession["players"]
    table = pd.DataFrame(
        {
            "player_id": [row["player_id"] for row in rows],
            "drives": [row["drives"] for row in rows],
            "mean": [row["theta"]["mean"] for row in rows],
            "low": [row["theta"]["low"] for row in rows],
            "high": [row["theta"]["high"] for row in rows],
            "v_drive": [row["v_drive"]["mean"] for row in rows],
            "v_drive_low": [row["v_drive"]["low"] for row in rows],
            "v_drive_high": [row["v_drive"]["high"] for row in rows],
            "reliability": [row["shrinkage"] for row in rows],
            "league_posterior": [row["league_posterior"] for row in rows],
        }
    )
    rate = float(possession["average_player"]["rate"]["median"])
    drives = table["drives"].to_numpy(dtype=float)
    found = possession.get("tau_draws") or (drive_value or {}).get("tau_draws")
    alpha = possession.get("alpha_draws") or (drive_value or {}).get("alpha_draws")
    n_h = harmonic(drives)
    if found is not None and alpha is not None:
        tau = np.asarray(found, dtype=float)
        alpha = np.asarray(alpha, dtype=float)
        tau2_median: float | None = float(np.median(tau**2))
        tau2_low: float | None = float(np.quantile(tau**2, LOW_QUANTILE))
        table["reliability"] = binomial_shrinkage(alpha, tau, drives)
        table["reliability_low"] = binomial_shrinkage_low(alpha, tau2_low, drives)
        at_harmonic = float(binomial_shrinkage(alpha, tau, np.array([n_h]))[0])
        label = "5% quantile of the posterior draws of tau, squared"
        tau2_source = "posterior draws of tau and alpha exported by step 6"
    else:
        slope = odds_slope(table["reliability"], drives)
        tau2_median = slope / (rate * (1 - rate)) if 0 < rate < 1 else None
        tau2_low = None
        table["reliability_low"] = np.nan
        at_harmonic = reliability_from_slope(slope, n_h)
        label = "not available: step 6 does not export the DV1 tau and alpha draws (Level 2 not computable; no player shown in full)"
        tau2_source = "derived from the delivered shrinkage factors: odds R/(1 - R) = tau^2 n q(1 - q)"
    return SeasonMetric(
        "S1",
        "Drive value (DV1, possession horizon)",
        "step_8.drive_players.possession",
        table,
        tau2_median,
        tau2_low,
        label,
        n_h,
        at_harmonic,
        {"tau2_median_source": tau2_source, "base_rate": rate, "verdict": verdict},
    )


def binomial_shrinkage_low(alpha: np.ndarray, tau2_low: float, n: np.ndarray) -> np.ndarray:
    rate = expit(alpha)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        within = 1.0 / (np.asarray(n, dtype=float)[None, :] * rate * (1 - rate))
        return np.where(np.asarray(n)[None, :] > 0, tau2_low / (tau2_low + within), 0.0).mean(axis=0)


def binomial_shrinkage(alpha: np.ndarray, tau: np.ndarray, n: np.ndarray) -> np.ndarray:
    rate = expit(np.asarray(alpha, dtype=float))[:, None]
    between = np.square(np.asarray(tau, dtype=float))[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        within = 1.0 / (np.asarray(n, dtype=float)[None, :] * rate * (1 - rate))
        return np.where(np.asarray(n)[None, :] > 0, between / (between + within), 0.0).mean(axis=0)


def end_type_metric(name: str, draws: Mapping[str, np.ndarray], season_drives: pd.Series) -> SeasonMetric:
    players = [int(player) for player in draws["players"]]
    if "n" in draws:
        n = np.asarray(draws["n"], dtype=float)
        counts_source = "drive counts stored with the step 6 draws"
    else:
        n = season_drives.reindex(players).fillna(0).to_numpy(dtype=float)
        counts_source = "season aggregate total_drives (step 6 does not store its counts with the draws)"
    alpha = np.asarray(draws["alpha"], dtype=float)
    tau = np.asarray(draws["tau"], dtype=float)
    effect = np.asarray(draws["effect"], dtype=float)
    share = expit(alpha[:, None] + effect)
    low, high = np.quantile(share, [LOWER, UPPER], axis=0)
    tau2_low = float(np.quantile(tau**2, LOW_QUANTILE))
    table = pd.DataFrame(
        {
            "player_id": players,
            "drives": n,
            "mean": share.mean(axis=0),
            "low": low,
            "high": high,
            "reliability": binomial_shrinkage(alpha, tau, n),
            "reliability_low": binomial_shrinkage_low(alpha, tau2_low, n),
        }
    )
    n_h = harmonic(n)
    return SeasonMetric(
        f"S2_{name}",
        f"{name.capitalize()} share of drives (season including these ten games)",
        f"step_8.end_type_draws_files.{name}",
        table,
        float(np.median(tau**2)),
        tau2_low,
        "5% quantile of the posterior draws of tau, squared",
        n_h,
        float(binomial_shrinkage(alpha, tau, np.array([n_h]))[0]),
        {"counts_source": counts_source},
    )


def s5_metric(summary: Mapping[str, Any], alpha: np.ndarray, tau: np.ndarray) -> SeasonMetric:
    players = summary["players"]
    n = np.asarray(players["n"], dtype=float)
    tau2_low = float(np.quantile(np.square(tau), LOW_QUANTILE))
    table = pd.DataFrame(
        {
            "player_id": players["player_id"],
            "attempts": n,
            "mean": players["mean"],
            "low": players["low"],
            "high": players["high"],
            "reliability": binomial_shrinkage(alpha, tau, n),
            "reliability_low": binomial_shrinkage_low(alpha, tau2_low, n),
        }
    )
    n_h = harmonic(n)
    return SeasonMetric(
        "S5",
        "Season catch-and-shoot share (net of the ten games)",
        "season shots aggregate (cns_attempts, od_attempts) minus the ten-game events shots",
        table,
        float(np.median(np.square(tau))),
        tau2_low,
        "5% quantile of the posterior draws of tau, squared",
        n_h,
        float(binomial_shrinkage(alpha, tau, np.array([n_h]))[0]),
        {"diagnostics": summary["diagnostics"], "converged": summary["converged"]},
    )


def season_payload(metric: SeasonMetric, converged: bool = True) -> dict[str, Any]:
    status = season_status(metric, converged)
    players = metric.players.assign(shown=status["shown"])
    return {
        "id": metric.id,
        "name": metric.name,
        "source": metric.source,
        "tau2_median": metric.tau2_median,
        "tau2_low": metric.tau2_low,
        "tau2_low_label": metric.tau2_low_label,
        "harmonic_n": metric.harmonic_n,
        "reliability": {"model_at_harmonic": metric.reliability_at_harmonic, "label": SEASON_LABEL},
        **status,
        "extra": dict(metric.extra),
        "players": players.replace({np.nan: None}).to_dict("records"),
    }


def simulate_level_two(trials: np.ndarray, base: float, tau: float, rng: np.random.Generator, kind: str) -> dict[str, Any]:
    trials = np.asarray(trials, dtype=float)
    effect = rng.normal(0.0, tau, len(trials))
    successes = rng.binomial(trials.astype(int), expit(logit(base) + effect)).astype(float)
    posterior = grid_posterior(successes, trials)
    tau2_low = posterior.tau2_quantile(LOW_QUANTILE)
    tau2_median = posterior.tau2_median
    if kind == "interval":
        variance = posterior.effect_variance
        r_low = np.maximum(0.0, 1 - variance / tau2_low) if tau2_low > 0 else np.zeros(len(trials))
        r_model = np.maximum(0.0, 1 - variance / tau2_median) if tau2_median > 0 else np.zeros(len(trials))
    else:
        rate = float(expit(posterior.centre))
        unit = 1.0 / (rate * (1 - rate))
        r_low = tau2_low / (tau2_low + unit / trials) if tau2_low > 0 else np.zeros(len(trials))
        r_model = tau2_median / (tau2_median + unit / trials) if tau2_median > 0 else np.zeros(len(trials))
    true_unit = 1.0 / (base * (1 - base))
    n_h = harmonic(trials)
    return {
        "false_display": bool(np.max(r_low) >= THRESHOLD),
        "model_at_harmonic": float(tau2_median / (tau2_median + true_unit / n_h)) if tau2_median > 0 else 0.0,
        "true_at_harmonic": float(tau**2 / (tau**2 + true_unit / n_h)) if tau > 0 else 0.0,
        "model_median_player": float(np.median(r_model)),
    }
