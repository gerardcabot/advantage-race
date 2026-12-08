from __future__ import annotations

import ast
import hashlib
import json
import multiprocessing
import pickle
import time
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from advantage_race import cards_data, cards_models, cards_reliability, cards_season, cards_team, cards_text
from advantage_race.cards_data import (
    ADJUSTED,
    METRICS,
    PRIMARY_DEFINITION,
    RELEASE_DEFINITION,
    RELEASE_METRICS,
    TEAMMATE_RELATIVE,
    CardsData,
    Metric,
    MetricFrame,
)
from advantage_race.cards_models import PlayerData
from advantage_race.cards_reliability import (
    FRANKS_RESAMPLES,
    GAME_RESAMPLES,
    PLAYER_RESAMPLES,
    POSSESSION_RESAMPLES,
    SPLITS,
    SPLITS_PER_RESAMPLE,
    THRESHOLD,
    Layout,
    Likelihood,
)
from advantage_race.closing_model import COVERAGE, SamplerSettings
from advantage_race.io_utils import remove_stale_parts, write_text_atomic
from advantage_race.race_simulation import calibration_threshold
from advantage_race.value_report import WORKER_HASH_SEED, fixed_hash_seed

VERSION = 1
ROBUST_LAMBDA_PATH = ("error_models", "R2", "parameters", "lambda")
OWN_ENTROPY = 8
CALIBRATION_SEEDS = 400
CALIBRATION_RATE = 1 - COVERAGE
PLASMODE_SEEDS = 100
PLASMODE_SCALES = (1.0, 0.5)
POWER_SEEDS = 400
SEASON_SEEDS = 400
CHUNK_SEEDS = 20
PLASMODE_CHUNK = 10
DECILE = 0.1
SYNTHETIC_MARK = "SYNTHETIC DATA: no real data was read; these numbers are not results"
OUTPUT_FILES = ("player_cards", "season_cards", "team_summary", "inputs")
MODULES = ("cards_data", "cards_models", "cards_reliability", "cards_season", "cards_team", "cards_text", "cards_report")
TRANSFORMS: dict[str, Callable[[np.ndarray], np.ndarray]] = {"expm1": np.expm1}
STREAMS = {"reliability": 1, "split": 2, "null": 3, "power": 4, "plasmode": 5, "volume": 6, "season": 7, "team": 8, "validity": 9}
VARIANTS = ("primary", "adjusted", "teammate_relative", "release", "detected_only", "uncapped", "assigned", "volume")


@dataclass(frozen=True)
class CardsConfig:
    seed: int = 0
    workers: int = 2
    settings: SamplerSettings = field(default_factory=lambda: SamplerSettings(4, 1000, 1000, 0, 0.95, 20000, 0.99, "sequential"))
    splits: int = SPLITS
    game_resamples: int = GAME_RESAMPLES
    splits_per_resample: int = SPLITS_PER_RESAMPLE
    franks_resamples: int = FRANKS_RESAMPLES
    calibration_seeds: int = CALIBRATION_SEEDS
    plasmode_seeds: int = PLASMODE_SEEDS
    power_seeds: int = POWER_SEEDS
    season_seeds: int = SEASON_SEEDS
    player_resamples: int = PLAYER_RESAMPLES
    possession_resamples: int = POSSESSION_RESAMPLES
    step6_dir: Path | None = None
    step7_dir: Path | None = None
    robustness_summary: Path | None = None

    @property
    def preregistered(self) -> bool:
        defaults = CardsConfig()
        names = (
            "splits",
            "game_resamples",
            "splits_per_resample",
            "franks_resamples",
            "calibration_seeds",
            "plasmode_seeds",
            "power_seeds",
            "season_seeds",
            "player_resamples",
            "possession_resamples",
        )
        compared = ("chains", "warmup", "draws", "target_accept", "max_draws", "max_target_accept", "chain_method")
        settings = tuple(getattr(self.settings, name) for name in compared)
        reference = tuple(getattr(defaults.settings, name) for name in compared)
        return all(getattr(self, name) == getattr(defaults, name) for name in names) and settings == reference


def module_paths() -> list[Path]:
    root = Path(__file__).resolve().parent
    found: set[str] = set()
    pending = list(MODULES)
    while pending:
        name = pending.pop()
        if name in found or not (root / f"{name}.py").is_file():
            continue
        found.add(name)
        tree = ast.parse((root / f"{name}.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("advantage_race."):
                pending.append(node.module.split(".", 1)[1])
            elif isinstance(node, ast.ImportFrom) and node.module == "advantage_race":
                pending.extend(alias.name for alias in node.names)
    return [root / f"{name}.py" for name in sorted(found)]


def code_digest() -> str:
    return hashlib.sha256(b"".join(path.read_bytes() for path in module_paths())).hexdigest()[:16]


def jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, pd.DataFrame):
        return jsonable(value.to_dict("records"))
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if np.isnan(number):
            return None
        if np.isinf(number):
            return "inf" if number > 0 else "-inf"
        return number
    return value


@dataclass(frozen=True)
class Arrays:
    y: np.ndarray
    player: np.ndarray
    possession: np.ndarray
    game: np.ndarray
    period: np.ndarray
    likelihood: Likelihood

    @property
    def layout(self) -> Layout:
        return cards_reliability.make_layout(self.player, self.possession, self.game)


def arrays_of(frame: MetricFrame, y: np.ndarray | None = None, likelihood: Likelihood | None = None) -> Arrays:
    table = frame.frame
    return Arrays(
        frame.y if y is None else np.asarray(y, dtype=float),
        table["player"].to_numpy(),
        table["possession"].astype(str).to_numpy(),
        table["game"].to_numpy(),
        table["period"].to_numpy(dtype=float),
        frame.metric.likelihood if likelihood is None else likelihood,
    )


@dataclass(frozen=True)
class FitSpec:
    data: PlayerData
    settings: SamplerSettings
    harmonic_n: float
    median_n: float
    transform: str | None = None


def fit_task(spec: FitSpec) -> dict[str, Any]:
    fit = cards_models.fit_player_model(spec.data, spec.settings)
    transform = TRANSFORMS[spec.transform] if spec.transform else None
    summary = cards_models.summarise_fit(fit, spec.data, spec.harmonic_n, spec.median_n, transform)
    summary["alpha_draws"] = np.asarray(fit.samples["alpha"], dtype=float)
    summary["tau_draws"] = cards_models.tau_draws(fit)
    return jsonable(summary)


@dataclass(frozen=True)
class ReliabilitySpec:
    arrays: Arrays
    seed: tuple[int, ...]
    splits: int
    resamples: int
    splits_per_resample: int
    franks_resamples: int
    full: bool


def reliability_task(spec: ReliabilitySpec) -> dict[str, Any]:
    rng = np.random.default_rng(np.random.SeedSequence(spec.seed))
    arrays = spec.arrays
    lay = arrays.layout
    if spec.full:
        block = cards_reliability.reliability_block(
            arrays.y,
            lay,
            arrays.period,
            arrays.likelihood,
            rng,
            spec.splits,
            spec.resamples,
            spec.splits_per_resample,
            spec.franks_resamples,
        )
        block.pop("game_draws")
    else:
        draws = cards_reliability.game_draws(rng, int(lay.game.max()) + 1, spec.resamples)
        block = {
            "split_half": {**cards_reliability.split_half(arrays.y, lay, rng, spec.splits), "harmonic_n": lay.harmonic_n},
            "level_two": cards_reliability.level_two(arrays.y, lay, arrays.likelihood, draws),
        }
    block["players"] = sorted(np.unique(arrays.player).tolist())
    block["median_n"] = lay.median_n
    return jsonable(block)


@dataclass(frozen=True)
class NullSpec:
    arrays: Arrays
    seeds: tuple[int, ...]
    entropy: tuple[int, ...]
    splits: int
    resamples: int


def null_task(spec: NullSpec) -> dict[str, Any]:
    lay = spec.arrays.layout
    records = []
    for seed in spec.seeds:
        rng = np.random.default_rng(np.random.SeedSequence([*spec.entropy, seed]))
        records.append(
            {"seed": seed, **cards_reliability.null_seed(spec.arrays.y, lay, spec.arrays.likelihood, rng, spec.splits, spec.resamples)}
        )
    return jsonable({"records": records})


@dataclass(frozen=True)
class PowerSpec:
    arrays: Arrays
    seeds: tuple[int, ...]
    entropy: tuple[int, ...]
    splits: int
    centre: float
    tau: float
    sigma: float


def power_task(spec: PowerSpec) -> dict[str, Any]:
    lay = spec.arrays.layout
    passes = []
    for seed in spec.seeds:
        rng = np.random.default_rng(np.random.SeedSequence([*spec.entropy, seed]))
        passes.append(cards_reliability.power_seed(lay, spec.arrays.likelihood, spec.centre, spec.tau, spec.sigma, rng, spec.splits))
    return {"passes": int(sum(passes)), "seeds": len(passes)}


@dataclass(frozen=True)
class PlasmodeSpec:
    arrays: Arrays
    seeds: tuple[int, ...]
    entropy: tuple[int, ...]
    tau: float
    settings: SamplerSettings


def plasmode_data(arrays: Arrays, tau: float, rng: np.random.Generator) -> tuple[PlayerData, np.ndarray]:
    lay = arrays.layout
    effect = rng.normal(0.0, tau, lay.n_players)
    if arrays.likelihood == "binomial":
        base = float(logit(np.clip(np.mean(arrays.y), 1e-6, 1 - 1e-6)))
        probability = expit(base + effect)
        y = (rng.random(len(lay.player)) < probability[lay.player]).astype(float)
        truth = probability
    else:
        permuted = arrays.y.copy()
        for game in np.unique(lay.game):
            where = np.flatnonzero(lay.game == game)
            permuted[where] = permuted[rng.permutation(where)]
        y = permuted + effect[lay.player]
        truth = float(np.mean(permuted)) + effect
    return cards_models.player_data(arrays.likelihood, lay.player, y), truth


def plasmode_task(spec: PlasmodeSpec) -> dict[str, Any]:
    covered: list[float] = []
    extremes: list[float] = []
    converged = 0
    for seed in spec.seeds:
        rng = np.random.default_rng(np.random.SeedSequence([*spec.entropy, seed]))
        data, truth = plasmode_data(spec.arrays, spec.tau, rng)
        fit = cards_models.fit_player_model(data, replace(spec.settings, seed=int(seed)))
        if not fit.diagnostics.passed:
            continue
        converged += 1
        draws = cards_models.player_draws(fit, data)
        low, high = np.quantile(draws, [cards_reliability.LOWER, cards_reliability.UPPER], axis=0)
        inside = (truth >= low) & (truth <= high)
        covered.extend(inside.astype(float).tolist())
        bottom, top = np.quantile(truth, [DECILE, 1 - DECILE])
        extremes.extend(inside[(truth <= bottom) | (truth >= top)].astype(float).tolist())
    return {"seeds": len(spec.seeds), "converged": converged, "covered": covered, "extreme_covered": extremes}


TaskFunction = Callable[[Any], dict[str, Any]]


@dataclass
class Runner:
    directory: Path
    workers: int
    log: Callable[[str], None]

    def key_path(self, key: str, spec: Any) -> Path:
        digest = hashlib.sha256(code_digest().encode() + pickle.dumps(spec, protocol=5)).hexdigest()[:16]
        return self.directory / f"{key.replace(':', '_').replace('/', '_')}_{digest}.json"

    def run(self, tasks: Mapping[str, tuple[TaskFunction, Any]]) -> dict[str, dict[str, Any]]:
        self.directory.mkdir(parents=True, exist_ok=True)
        remove_stale_parts(self.directory)
        results: dict[str, dict[str, Any]] = {}
        todo: dict[str, tuple[TaskFunction, Any, Path]] = {}
        for key, (function, spec) in tasks.items():
            path = self.key_path(key, spec)
            if path.is_file():
                results[key] = json.loads(path.read_text())
            else:
                todo[key] = (function, spec, path)
        self.log(f"tasks: {len(results)} cached, {len(todo)} to run")
        context = multiprocessing.get_context("spawn")
        with (
            fixed_hash_seed(WORKER_HASH_SEED),
            ProcessPoolExecutor(max(self.workers, 1), mp_context=context, max_tasks_per_child=1) as pool,
        ):
            futures: dict[Future[dict[str, Any]], str] = {pool.submit(function, spec): key for key, (function, spec, _) in todo.items()}
            for future in as_completed(futures):
                key = futures[future]
                results[key] = self.store(key, future.result(), todo[key][2])
        return {key: results[key] for key in tasks}

    def store(self, key: str, result: dict[str, Any], path: Path) -> dict[str, Any]:
        item = jsonable({**result, "written_at_unix_s": time.time()})
        write_text_atomic(path, json.dumps(item))
        line = f"{key} done"
        diagnostics = item.get("diagnostics")
        if isinstance(diagnostics, Mapping):
            line += f": outcome={diagnostics['outcome']} rhat={diagnostics['max_rhat']:.4f} ess_bulk={diagnostics['min_ess_bulk']:.0f}"
        self.log(line)
        return item


@dataclass(frozen=True)
class Variant:
    metric: Metric
    name: str
    frame: MetricFrame
    arrays: Arrays
    fit_data: PlayerData
    transform: str | None


def variant_frames(data: CardsData) -> dict[tuple[str, str], Variant]:
    found: dict[tuple[str, str], Variant] = {}

    def add(
        metric: Metric,
        name: str,
        frame: MetricFrame,
        y: np.ndarray | None = None,
        likelihood: Likelihood | None = None,
        design: np.ndarray | None = None,
    ) -> None:
        arrays = arrays_of(frame, y, likelihood)
        transform = "expm1" if metric.id == "P6" and arrays.likelihood == "normal" and name != "teammate_relative" else None
        fit_data = cards_models.player_data(arrays.likelihood, arrays.player, arrays.y, design)
        found[(metric.id, name)] = Variant(metric, name, frame, arrays, fit_data, transform)

    for metric in METRICS:
        primary = cards_data.metric_frame(data, metric)
        add(metric, "primary", primary)
        if metric.id in ADJUSTED:
            matrix = cards_data.control_matrix(data, metric, primary)
            if metric.likelihood == "normal":
                residual, _ = cards_data.within_player_residual(primary.y, primary.frame["player"].to_numpy(), matrix)
                add(metric, "adjusted", replace(primary, variant="adjusted"), residual)
            else:
                add(metric, "adjusted", replace(primary, variant="adjusted"), design=matrix)
        if metric.id in TEAMMATE_RELATIVE:
            add(metric, "teammate_relative", replace(primary, variant="teammate_relative"), cards_data.teammate_relative(primary), "normal")
        if metric.id in RELEASE_METRICS:
            add(metric, "release", cards_data.metric_frame(data, metric, "release", definition=RELEASE_DEFINITION))
        add(metric, "detected_only", cards_data.metric_frame(data, metric, "detected_only", detected_only=True))
        if metric.id == "P1":
            add(metric, "uncapped", cards_data.metric_frame(data, metric, "uncapped", capped=False))
        if metric.id == "D1":
            add(metric, "assigned", cards_data.metric_frame(data, metric, "assigned", defender="assigned"))
    return found


def fit_spec(variant: Variant, config: CardsConfig) -> FitSpec:
    lay = variant.arrays.layout
    return FitSpec(variant.fit_data, replace(config.settings, seed=config.seed), lay.harmonic_n, lay.median_n, variant.transform)


def metric_index(metric_id: str) -> int:
    return [metric.id for metric in METRICS].index(metric_id)


def stream(config: CardsConfig, kind: str, metric_id: str, variant: str = "primary") -> tuple[int, ...]:
    return (config.seed, OWN_ENTROPY, STREAMS[kind], metric_index(metric_id), VARIANTS.index(variant))


def first_tasks(variants: Mapping[tuple[str, str], Variant], config: CardsConfig) -> dict[str, tuple[TaskFunction, Any]]:
    tasks: dict[str, tuple[TaskFunction, Any]] = {}
    for (metric_id, name), variant in variants.items():
        tasks[f"fit:{metric_id}:{name}"] = (fit_task, fit_spec(variant, config))
        full = name == "primary"
        tasks[f"reliability:{metric_id}:{name}"] = (
            reliability_task,
            ReliabilitySpec(
                variant.arrays,
                stream(config, "reliability" if full else "split", metric_id, name),
                config.splits,
                config.game_resamples,
                config.splits_per_resample,
                config.franks_resamples,
                full,
            ),
        )
        if full:
            for chunk in cards_reliability.chunked(config.calibration_seeds, CHUNK_SEEDS):
                tasks[f"null:{metric_id}:{chunk.start:04d}"] = (
                    null_task,
                    NullSpec(variant.arrays, tuple(chunk), stream(config, "null", metric_id), config.splits, config.game_resamples),
                )
    return tasks


def volume_check(variant: Variant, config: CardsConfig) -> dict[str, Any]:
    data = variant.fit_data
    rng = cards_reliability.seeded(*stream(config, "volume", variant.metric.id))
    result = cards_reliability.spearman_with_interval(data.n, data.mean, rng, config.player_resamples)
    result["refit"] = cards_reliability.excludes_zero(result["interval"])
    result["label"] = "shrinkage target depends on volume" if result["refit"] else None
    return result


def volume_variant(variant: Variant) -> Variant:
    data = replace(variant.fit_data, player_covariate=np.log(variant.fit_data.n) - np.log(variant.fit_data.n).mean())
    return replace(variant, name="volume", fit_data=data)


def calibration(results: Mapping[str, Mapping[str, Any]], metric_id: str, seeds: int) -> tuple[dict[str, Any], list[Mapping[str, Any]]]:
    records = [record for key, item in results.items() if key.startswith(f"null:{metric_id}:") for record in item["records"]]
    records.sort(key=lambda record: record["seed"])
    threshold = calibration_threshold(seeds, CALIBRATION_RATE)
    return cards_reliability.summarise_null(records, threshold), records


def fitted_values(fit: Mapping[str, Any]) -> tuple[float, float, float]:
    sigma = fit["sigma"]["median"] if fit.get("sigma") else 0.0
    return float(fit["alpha"]["median"]), float(fit["tau"]["median"]), float(sigma)


def second_tasks(
    variants: Mapping[tuple[str, str], Variant],
    statuses: Mapping[str, str],
    fits: Mapping[str, Mapping[str, Any]],
    volume: Mapping[str, Mapping[str, Any]],
    config: CardsConfig,
) -> dict[str, tuple[TaskFunction, Any]]:
    tasks: dict[str, tuple[TaskFunction, Any]] = {}
    for metric in METRICS:
        variant = variants[(metric.id, "primary")]
        fit = fits[metric.id]
        centre, tau, sigma = fitted_values(fit)
        for chunk in cards_reliability.chunked(config.power_seeds, 5 * CHUNK_SEEDS):
            tasks[f"power:{metric.id}:{chunk.start:04d}"] = (
                power_task,
                PowerSpec(variant.arrays, tuple(chunk), stream(config, "power", metric.id), config.splits, centre, tau, sigma),
            )
        if volume[metric.id]["refit"]:
            tasks[f"fit:{metric.id}:volume"] = (fit_task, fit_spec(volume_variant(variant), config))
        if statuses[metric.id] in cards_reliability.DISPLAYING and tau > 0:
            for scale in PLASMODE_SCALES:
                for chunk in cards_reliability.chunked(config.plasmode_seeds, PLASMODE_CHUNK):
                    entropy = (*stream(config, "plasmode", metric.id), int(scale * 100))
                    tasks[f"plasmode:{metric.id}:{scale}:{chunk.start:04d}"] = (
                        plasmode_task,
                        PlasmodeSpec(variant.arrays, tuple(chunk), entropy, tau * scale, replace(config.settings, seed=config.seed)),
                    )
    return tasks


def player_meta(frame: pd.DataFrame, names: Mapping[int, str]) -> pd.DataFrame:
    grouped = frame.groupby("player")
    teams = grouped["team"].agg(lambda values: sorted({int(value) for value in values}))
    return pd.DataFrame(
        {
            "name": [names.get(int(player), str(player)) for player in grouped.size().index],
            "teams": teams.to_numpy(),
            "games": grouped["game"].nunique().to_numpy(),
            "catches": grouped.size().to_numpy(),
            "possessions": grouped["possession"].nunique().to_numpy(),
        },
        index=grouped.size().index.astype(np.int64),
    )


def league_text(fit: Mapping[str, Any], metric: Metric) -> str:
    league = fit["league"]
    return f"{cards_text.number(league['mean'])} {metric.unit}".strip()


def metric_payload(
    metric: Metric,
    variant: Variant,
    fit: Mapping[str, Any],
    block: Mapping[str, Any],
    null: Mapping[str, Any],
    names: Mapping[int, str],
    teams: Mapping[int, str],
) -> dict[str, Any]:
    second = block["level_two"]
    r_split = block["split_half"]["estimate"]
    r_split = float("nan") if r_split is None else float(r_split)
    low = np.asarray([np.nan if value is None else value for value in second["reliability_low"]], dtype=float)
    status = cards_reliability.metric_status(bool(fit["converged"]), r_split, float(np.nanmax(low)) if np.isfinite(low).any() else np.nan)
    calibrated = null.get("calibrated") is True
    meta = player_meta(variant.frame.frame, names)
    players_fit = fit["players"]
    order = [int(player) for player in players_fit["player_id"]]
    shown_flags = [cards_reliability.shown(status, value) and calibrated for value in low]
    players = []
    for index, player in enumerate(order):
        row = meta.loc[player]
        players.append(
            {
                "player_id": player,
                "name": row["name"],
                "team": ", ".join(teams.get(team, str(team)) for team in row["teams"]),
                "games": int(row["games"]),
                "catches": int(row["catches"]),
                "possessions": int(row["possessions"]),
                "mean": players_fit["mean"][index],
                "low": players_fit["low"][index],
                "high": players_fit["high"][index],
                "raw_mean": players_fit["raw_mean"][index],
                "reliability": players_fit["reliability"][index],
                "n_star_up": second["n_star_up"],
                "reliability_low": low[index],
                "shown": bool(shown_flags[index]),
            }
        )
    k = int(sum(shown_flags))
    numbers = {
        "n_h": block["split_half"]["harmonic_n"],
        "r_split": r_split,
        "interval": block["split_half"].get("interval", [None, None]),
        "league": league_text(fit, metric),
        "n_star_up": second["n_star_up"],
        "n_star": fit["n_star"],
        "k": k,
        "diagnostic": f"outcome {fit['diagnostics']['outcome']}, max R-hat {cards_text.number(fit['diagnostics']['max_rhat'], 3)}",
    }
    sentence = cards_text.metric_sentence(metric.name, status, numbers)
    if metric.id == "D1" and status == "does_not_separate_players":
        sentence = sentence + " " + cards_text.D1_STATUS_FOUR
    notes = []
    if metric.id == "P1":
        notes.append(cards_text.p1_status_note(status))
    if not calibrated:
        notes.append(f"{cards_text.CALIBRATION_NOTE}; the card shows the league value only")
    games = block.get("between_games")
    if games:
        notes.append(cards_text.between_games_sentence(int(games["players"]), games["estimate"], games["interval"]))
    cards_text.check_text([sentence, *notes], separates=status == "separates_players")
    for player in players:
        line = cards_text.player_line(
            status,
            player["shown"],
            {
                "value": cards_text.number(player["mean"]),
                "low": cards_text.number(player["low"]),
                "high": cards_text.number(player["high"]),
                "reliability": player["reliability"],
                "n": player["catches"],
                "league": numbers["league"],
                "n_star_up": second["n_star_up"],
            },
            calibrated,
        )
        player["line"] = line
        if line is not None:
            cards_text.check_text([line], shown_player=player["shown"], separates=status == "separates_players")
    return {
        "id": metric.id,
        "name": metric.name,
        "definition": metric.definition,
        "likelihood": metric.likelihood,
        "side": metric.side,
        "unit": metric.unit,
        "league": fit["league"],
        "tau": fit["tau"],
        "sigma": fit["sigma"],
        "alpha": fit["alpha"],
        "n_star": fit["n_star"],
        "n_star_up": second["n_star_up"],
        "n_star_up_bootstrap_interval": second["n_star_bootstrap_interval"],
        "tau2_low": second["tau2_low"],
        "tau2_eb": second["tau2_eb"],
        "reliability": {
            "split_half": block["split_half"],
            "split_catch": block.get("split_catch"),
            "model": fit["model_reliability"],
            "franks": block.get("franks"),
            "franks_label": block.get("franks_label"),
            "between_games": block.get("between_games"),
            "game_halves": block.get("game_halves"),
        },
        "status": status,
        "sentence": sentence,
        "notes": notes,
        "validation": block.get("validation"),
        "calibration": null,
        "diagnostics": fit["diagnostics"],
        "converged": fit["converged"],
        "data_notes": dict(variant.frame.notes),
        "players": players,
    }


def morris(variant: Variant) -> dict[str, Any]:
    data = variant.fit_data
    unit = data.within_ss / (data.total - len(data.n))
    result = cards_reliability.morris_interval(data.mean, data.n, unit)
    transform = TRANSFORMS.get(variant.transform or "", None)
    values = {key: (transform(value) if transform else value) for key, value in result.items()}
    return {
        "player_id": list(data.players),
        **{key: value.tolist() for key, value in values.items()},
        "label": (
            "Morris 1983 eqs. 4.1-4.2 applied per player with its own sampling variance (the equations are written for equal "
            "variances); coverage is an average over players"
        ),
    }


def side_payload(variant: Variant, fit: Mapping[str, Any], block: Mapping[str, Any]) -> dict[str, Any]:
    second = block["level_two"]
    low = np.asarray([np.nan if value is None else value for value in second["reliability_low"]], dtype=float)
    r_split = block["split_half"]["estimate"]
    status = cards_reliability.metric_status(
        bool(fit["converged"]),
        float("nan") if r_split is None else float(r_split),
        float(np.nanmax(low)) if np.isfinite(low).any() else np.nan,
    )
    return {
        "variant": variant.name,
        "likelihood": variant.arrays.likelihood,
        "status_printed_not_classifying": status,
        "split_half": block["split_half"],
        "tau2_low": second["tau2_low"],
        "n_star_up": second["n_star_up"],
        "league": fit["league"],
        "tau": fit["tau"],
        "diagnostics": fit["diagnostics"],
        "beta": fit.get("beta"),
        "gamma": fit.get("gamma"),
        "players": {key: fit["players"][key] for key in ("player_id", "n", "mean", "low", "high", "reliability")},
        "catches": variant.frame.notes.get("catches"),
        "data_notes": dict(variant.frame.notes),
    }


def plasmode_summary(results: Mapping[str, Mapping[str, Any]], metric_id: str) -> dict[str, Any]:
    summary = {}
    for scale in PLASMODE_SCALES:
        items = [item for key, item in results.items() if key.startswith(f"plasmode:{metric_id}:{scale}:")]
        if not items:
            continue
        covered = [value for item in items for value in item["covered"]]
        extreme = [value for item in items for value in item["extreme_covered"]]
        summary[f"tau_times_{scale}"] = {
            "seeds": int(sum(item["seeds"] for item in items)),
            "converged_fits": int(sum(item["converged"] for item in items)),
            "coverage": float(np.mean(covered)) if covered else None,
            "coverage_top_and_bottom_decile": float(np.mean(extreme)) if extreme else None,
            "label": "share of players whose 95% interval covers the synthetic truth; an average over players",
        }
    return summary


def power_summary(results: Mapping[str, Mapping[str, Any]], metric_id: str) -> dict[str, Any]:
    items = [item for key, item in results.items() if key.startswith(f"power:{metric_id}:")]
    seeds = int(sum(item["seeds"] for item in items))
    passes = int(sum(item["passes"] for item in items))
    return {
        "seeds": seeds,
        "level1_passes": passes,
        "share": passes / seeds if seeds else None,
        "label": "power of Level 1 at the fitted values (post-fit description, not a result of the rule)",
    }


def step10_synthetic(summary: Mapping[str, Any]) -> bool:
    return summary.get("mode") == "synthetic" or cards_season.is_synthetic(summary)


def step10_lambda(summary: Mapping[str, Any], synthetic_run: bool) -> tuple[float, str]:
    if step10_synthetic(summary) != synthetic_run:
        state = "synthetic" if step10_synthetic(summary) else "real"
        raise cards_season.SchemaError([f"step 10 summary: mode {summary.get('mode')!r} ({state}) does not match this run"])
    if bool((summary.get("identification") or {}).get("lambda_read", False)):
        try:
            return float(cards_season.nested(summary, ROBUST_LAMBDA_PATH)[1]), "lambda posterior median (error model R2)"
        except (KeyError, IndexError, TypeError) as error:
            raise cards_season.SchemaError(["step 10 summary: " + ".".join(ROBUST_LAMBDA_PATH) + " (lambda_read is true)"]) from error
    try:
        return float(cards_season.nested(summary, ("lambda_max", "lambda_max"))), "lambda_max"
    except (KeyError, TypeError) as error:
        raise cards_season.SchemaError(["step 10 summary: lambda_max.lambda_max"]) from error


def tracking_error_bound(data: CardsData, fit: Mapping[str, Any], summary_path: Path | None) -> dict[str, Any]:
    if summary_path is None or not summary_path.is_file():
        return {"status": "step 10 not run"}
    value, source = step10_lambda(json.loads(summary_path.read_text()), data.synthetic is not None)
    table = data.catches[PRIMARY_DEFINITION]
    gap = np.expm1(table[cards_data.GAP_COLUMN].to_numpy(dtype=float))
    frame = pd.DataFrame({"player": table["receiverId"], "sigma": table["closest_distance_sigma"].astype(float), "slope": 1 / (1 + gap)})
    per = frame.groupby("player").mean()
    added = float(np.nanmean((float(value) * per["sigma"] * per["slope"]) ** 2))
    tau2 = float(fit["tau"]["median"]) ** 2
    return {
        "status": "ok",
        "lambda": float(value),
        "lambda_source": source,
        "step10_file": str(summary_path),
        "step10_hash": cards_season.file_hash(summary_path),
        "added_between_player_variance": added,
        "tau2_median": tau2,
        "share_of_tau2": added / tau2 if tau2 > 0 else None,
        "label": "upper bound on the part of P6's between-player variance that a persistent per-player tracking offset could explain",
    }


def end_type_draws_path(directory: Path, recorded: str) -> Path:
    source = Path(recorded)
    candidates = (source, directory / source.name, directory.parent / "draws" / source.name)
    return next((path for path in candidates if path.is_file()), source)


def step6_season_metrics(directory: Path, data: CardsData) -> tuple[cards_season.Loaded, list[cards_season.SeasonMetric]]:
    drives = cards_season.season_counts(data.season_drives, ("total_drives",))["total_drives"]
    shots_columns = [name for name in ("two_attempts", "three_attempts") if name in data.season_shots]
    attempts = cards_season.season_counts(data.season_shots, shots_columns) if shots_columns else pd.DataFrame()
    loaded = cards_season.load_step6(directory, data.synthetic is not None)
    step_8, shot_value = loaded.payloads["step_8"], loaded.payloads["shot_value"]
    metrics = [cards_season.drive_metric(step_8, loaded.payloads["verdicts"]["drive"])]
    for name in ("turnover", "kickout"):
        path = end_type_draws_path(directory, str(step_8["end_type_draws_files"][name]))
        metrics.append(cards_season.end_type_metric(name, cards_season.read_draws(path), drives))
    for key, column in (("S3_two", "two_attempts"), ("S3_three", "three_attempts")):
        series = attempts[column] if column in attempts else pd.Series(dtype=float)
        metrics.append(cards_season.shooter_metric(step_8, shot_value, key, series))
    metrics.append(cards_season.free_throw_metric(step_8))
    return loaded, metrics


def season_section(
    data: CardsData,
    config: CardsConfig,
    runner: Runner,
    fits: Mapping[str, Mapping[str, Any]],
    log: Callable[[str], None],
) -> dict[str, Any]:
    rng = cards_reliability.seeded(config.seed, OWN_ENTROPY, STREAMS["season"])
    net = cards_season.catch_and_shoot_net(data.season_shots, data.shots)
    if net["violations"]:
        log(f"season subtraction: {len(net['violations'])} player(s) with a negative net count get no season value: {net['violations']}")
    table = net["table"]
    s5_data = cards_models.counts_data([int(player) for player in table.index], table["successes"].to_numpy(), table["trials"].to_numpy())
    s5_spec = FitSpec(
        s5_data,
        replace(config.settings, seed=config.seed),
        cards_season.harmonic(table["trials"].to_numpy()),
        float(np.median(table["trials"])),
    )
    s5_fit = runner.run({"fit:S5:primary": (fit_task, s5_spec)})["fit:S5:primary"]
    metrics: list[cards_season.SeasonMetric] = [
        cards_season.s5_metric(s5_fit, np.asarray(s5_fit["alpha_draws"], dtype=float), np.asarray(s5_fit["tau_draws"], dtype=float))
    ]
    not_available: dict[str, str] = {}
    step6_status: dict[str, Any] = {"status": "not run"}
    directory = config.step6_dir
    if directory is not None and directory.is_dir():
        try:
            loaded, step6_metrics = step6_season_metrics(directory, data)
            metrics.extend(step6_metrics)
            step6_status = {"status": "ok", "hashes": dict(loaded.hashes), "verdict_drive": loaded.payloads["verdicts"]["drive"]}
        except (cards_season.SchemaError, FileNotFoundError) as error:
            step6_status = {"status": "failed", "missing": getattr(error, "missing", [str(error)])}
            not_available = {name: f"step 6 outputs rejected: {step6_status['missing']}" for name in ("S1", "S2", "S3", "S4")}
    else:
        not_available = {name: f"step 6 not run (no outputs directory {directory})" for name in ("S1", "S2", "S3", "S4")}
    payloads = []
    threshold = calibration_threshold(config.season_seeds, CALIBRATION_RATE)
    for metric in metrics:
        converged = bool(s5_fit["converged"]) if metric.id == "S5" else True
        payloads.append(gated_season_payload(metric, season_calibration(metric, rng, config.season_seeds, threshold), converged))
    validity = convergent_validity(fits, s5_fit, net["table"], config)
    return {
        "metrics": payloads,
        "not_available": not_available,
        "step6": step6_status,
        "s5_subtraction": {key: value for key, value in net.items() if key != "table"},
        "convergent_validity": validity,
        "s5_fit": {key: value for key, value in s5_fit.items() if key not in ("alpha_draws", "tau_draws")},
    }


def season_base(metric: cards_season.SeasonMetric) -> tuple[np.ndarray, float, str] | None:
    table = metric.players
    if metric.id == "S5":
        trials = table["attempts"].to_numpy(dtype=float)
        base = float(np.average(table["mean"], weights=trials))
        return trials, base, "shrinkage"
    if metric.id.startswith("S2"):
        trials = table["drives"].to_numpy(dtype=float)
        return trials, float(np.average(table["mean"], weights=trials)), "shrinkage"
    if metric.id == "S1":
        return table["drives"].to_numpy(dtype=float), float(metric.extra["base_rate"]), "shrinkage"
    if metric.id.startswith("S3"):
        if "attempts" not in table or "made" not in table:
            return None
        trials = table["attempts"].to_numpy(dtype=float)
        return trials, float(table["made"].sum() / trials.sum()), "interval"
    if metric.id == "S4":
        trials = table["attempts"].to_numpy(dtype=float)
        return trials, float(np.average(table["mean"], weights=trials)), "interval"
    return None


def gated_season_payload(metric: cards_season.SeasonMetric, calibration: Mapping[str, Any], converged: bool) -> dict[str, Any]:
    payload = cards_season.season_payload(metric, converged)
    payload["calibration"] = dict(calibration)
    if calibration.get("calibrated") is not True:
        payload["players"] = [{**player, "shown": False} for player in payload["players"]]
        payload["shown"] = [False] * len(payload["shown"])
        reason = "" if calibration.get("calibrated") is False else f": {calibration.get('status')}"
        payload["note_calibration"] = f"{cards_text.CALIBRATION_NOTE}{reason}; the card shows the league value only"
    return payload


def season_calibration(metric: cards_season.SeasonMetric, rng: np.random.Generator, seeds: int, threshold: int) -> dict[str, Any]:
    found = season_base(metric)
    if found is None:
        return {
            "status": "calibration not run: step 6 does not deliver the attempts or the base rate behind this metric",
            "calibrated": None,
        }
    trials, base, kind = found
    keep = np.isfinite(trials) & (trials > 0)
    trials = trials[keep]
    null = [cards_season.simulate_level_two(trials, base, 0.0, rng, kind) for _ in range(seeds)]
    tau = float(np.sqrt(metric.tau2_median)) if metric.tau2_median else 0.0
    known = [cards_season.simulate_level_two(trials, base, tau, rng, kind) for _ in range(seeds)] if tau > 0 else []
    displays = int(sum(item["false_display"] for item in null))
    return {
        "seeds": seeds,
        "threshold": threshold,
        "level2_false_displays": displays,
        "calibrated": displays < threshold,
        "known_tau": tau,
        "model_at_harmonic_mean": float(np.mean([item["model_at_harmonic"] for item in known])) if known else None,
        "true_at_harmonic": known[0]["true_at_harmonic"] if known else None,
        "method": "tau posterior on a grid, normal approximation on the empirical-logit scale (not NUTS)",
    }


def convergent_validity(
    fits: Mapping[str, Mapping[str, Any]], s5_fit: Mapping[str, Any], table: pd.DataFrame, config: CardsConfig
) -> dict[str, Any]:
    s5 = pd.Series(s5_fit["players"]["mean"], index=[int(player) for player in s5_fit["players"]["player_id"]])
    eligible = set(int(player) for player in table.index[table["trials"] >= 1])
    result = {}
    for metric_id, sign in (("P1", -1), ("P2", 1)):
        players = fits[metric_id]["players"]
        own = pd.Series(players["mean"], index=[int(player) for player in players["player_id"]])
        shared = sorted(set(own.index) & set(s5.index) & eligible)
        rng = cards_reliability.seeded(*stream(config, "validity", metric_id))
        item = cards_reliability.spearman_with_interval(
            own.reindex(shared).to_numpy(), s5.reindex(shared).to_numpy(), rng, config.player_resamples
        )
        item["expected_sign"] = "negative" if sign < 0 else "positive"
        item["sentence"] = cards_text.convergent_sentence(item, sign) if metric_id == "P1" else None
        item["changes_status"] = False
        result[metric_id] = item
    return result


def opponents(data: CardsData) -> dict[tuple[int, int], int]:
    table = data.catches[PRIMARY_DEFINITION][["offTeamId", "defTeamId", "gameId"]].drop_duplicates()
    return {(int(row.offTeamId), int(row.gameId)): int(row.defTeamId) for row in table.itertuples()}


def team_section(data: CardsData, variants: Mapping[tuple[str, str], Variant], config: CardsConfig) -> dict[str, Any]:
    values = {metric_id: variants[(metric_id, "primary")].frame.frame for metric_id in cards_team.OFFENCE_METRICS}
    values["D1"] = variants[("D1", "primary")].frame.frame
    table = data.catches[PRIMARY_DEFINITION]
    gap = cards_data.keys(table, "defender").assign(y=np.expm1(table[cards_data.GAP_COLUMN].to_numpy(dtype=float)))
    values["gap_allowed_ft"] = gap.dropna(subset=["y"])
    rng = cards_reliability.seeded(config.seed, OWN_ENTROPY, STREAMS["team"])
    return cards_team.team_summary(values, dict(data.teams), opponents(data), rng, config.possession_resamples)


def histograms(data: CardsData) -> dict[str, Any]:
    table = data.catches[PRIMARY_DEFINITION]
    values = np.minimum(table["T"].to_numpy(dtype=float), data.cap_s)
    edges = np.round(np.arange(0, data.horizon_row + 2) * data.step_s, 6)
    counts = {
        str(int(player)): np.histogram(values[table["receiverId"].to_numpy() == player], bins=edges)[0].tolist()
        for player in np.unique(table["receiverId"].to_numpy())
    }
    return {"edges_s": edges.tolist(), "counts": counts, "label": "the player's own capped decision times; no value is derived from them"}


def refuse_to_replace_real(directory: Path) -> None:
    for name in OUTPUT_FILES:
        path = directory / f"{name}.json"
        if path.is_file() and not json.loads(path.read_text()).get("synthetic"):
            raise SystemExit(f"{directory} holds outputs of a real run; a synthetic run does not replace them")


def cards(data: CardsData, config: CardsConfig, outputs: Path, log: Callable[[str], None]) -> dict[str, Any]:
    started = time.perf_counter()
    outputs.mkdir(parents=True, exist_ok=True)
    synthetic = None if data.synthetic is None else f"synthetic-{data.synthetic}"
    runner = Runner(outputs / "checkpoints", config.workers, log)
    variants = variant_frames(data)
    log(f"metric versions: {len(variants)}; catches in the population: {len(data.catches[PRIMARY_DEFINITION])}")
    first = runner.run(first_tasks(variants, config))
    fits = {metric.id: first[f"fit:{metric.id}:primary"] for metric in METRICS}
    blocks = {metric.id: first[f"reliability:{metric.id}:primary"] for metric in METRICS}
    nulls = {}
    null_records = {}
    for metric in METRICS:
        nulls[metric.id], null_records[metric.id] = calibration(first, metric.id, config.calibration_seeds)
    payloads = {
        metric.id: metric_payload(
            metric, variants[(metric.id, "primary")], fits[metric.id], blocks[metric.id], nulls[metric.id], data.names, data.teams
        )
        for metric in METRICS
    }
    statuses = {metric_id: payload["status"] for metric_id, payload in payloads.items()}
    volume = {metric.id: volume_check(variants[(metric.id, "primary")], config) for metric in METRICS}
    second = runner.run(second_tasks(variants, statuses, fits, volume, config))
    for metric in METRICS:
        payload = payloads[metric.id]
        side = {
            name: side_payload(variants[(metric.id, name)], first[f"fit:{metric.id}:{name}"], first[f"reliability:{metric.id}:{name}"])
            for (metric_id, name) in variants
            if metric_id == metric.id and name != "primary"
        }
        payload["adjusted"] = side.pop("adjusted", None)
        payload["teammate_relative"] = side.pop("teammate_relative", None)
        payload["sensitivity"] = side
        payload["volume_check"] = volume[metric.id]
        if f"fit:{metric.id}:volume" in second:
            payload["volume_check"]["refit"] = {
                key: second[f"fit:{metric.id}:volume"][key] for key in ("league", "tau", "gamma", "diagnostics", "players")
            }
        payload["power_at_fitted_values"] = power_summary(second, metric.id)
        payload["plasmode_coverage"] = plasmode_summary(second, metric.id)
        if metric.likelihood == "normal":
            payload["morris_interval"] = morris(variants[(metric.id, "primary")])
    payloads["P6"]["tracking_error_bound"] = tracking_error_bound(data, fits["P6"], config.robustness_summary)
    family = cards_reliability.family_wise(null_records)
    step7 = None
    step7_status: dict[str, Any] = {"status": "not run"}
    if config.step7_dir is not None and config.step7_dir.is_dir():
        try:
            step7 = cards_season.load_step7(config.step7_dir, data.synthetic is not None)
            step7_status = {"status": "ok", "hashes": dict(step7.hashes)}
        except cards_season.SchemaError as error:
            step7_status = {"status": "failed", "missing": error.missing}
    footer = cards_season.league_footer(step7)
    player_cards = {
        "version": VERSION,
        "synthetic": synthetic,
        "synthetic_mark": SYNTHETIC_MARK if synthetic else None,
        "causal": False,
        "threshold": THRESHOLD,
        "threshold_label": "declared convention: the player's own catches weigh as much as the league average (design §7.1)",
        "cap_s": data.cap_s,
        "metrics": [payloads[metric.id] for metric in METRICS],
        "family_wise_null_false_display": family,
        "league_footer": footer,
        "p1_histograms": histograms(data) if footer.get("overlay") else None,
        "scope_line_template": cards_text.scope_line("[name]", 0, 0, 0),
    }
    write_json(outputs, "player_cards", player_cards)
    log("player_cards.json written")
    season = season_section(data, config, runner, fits, log)
    season.update({"synthetic": synthetic, "causal": False})
    write_json(outputs, "season_cards", season)
    log("season_cards.json written")
    team = {**team_section(data, variants, config), "synthetic": synthetic}
    write_json(outputs, "team_summary", team)
    log("team_summary.json written")
    inputs = {
        "synthetic": synthetic,
        "version": VERSION,
        "code": code_digest(),
        "seed": config.seed,
        "own_seed_stream": {"entropy": [config.seed, OWN_ENTROPY], "streams": STREAMS},
        "preregistered_settings": config.preregistered,
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in asdict(config).items()},
        "population": {
            "catches": int(len(data.catches[PRIMARY_DEFINITION])),
            "receivers": int(data.catches[PRIMARY_DEFINITION]["receiverId"].nunique()),
            "games": int(data.catches[PRIMARY_DEFINITION]["gameId"].nunique()),
            "cap_s": data.cap_s,
            "horizon_row": data.horizon_row,
            "step_s": data.step_s,
        },
        "step6": season["step6"],
        "step6_keys_read": {name: [".".join(path) for path in paths] for name, paths in cards_season.STEP6_REQUIRED.items()},
        "step7": step7_status,
        "step7_keys_read": {name: [".".join(path) for path in paths] for name, paths in cards_season.STEP7_REQUIRED.items()},
        "step10": {
            key: payloads["P6"]["tracking_error_bound"].get(key)
            for key in ("status", "step10_file", "step10_hash", "lambda", "lambda_source")
        },
        "elapsed_s": time.perf_counter() - started,
    }
    write_json(outputs, "inputs", inputs)
    report = cards_text.markdown(player_cards, season, team, footer)
    write_text_atomic(outputs / "player_cards.md", report)
    log("inputs.json and player_cards.md written")
    return {"player_cards": player_cards, "season_cards": season, "team_summary": team, "inputs": inputs, "markdown": report}


def write_json(directory: Path, name: str, payload: Mapping[str, Any]) -> None:
    write_text_atomic(directory / f"{name}.json", json.dumps(jsonable(payload)))
