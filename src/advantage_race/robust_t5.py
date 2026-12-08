from __future__ import annotations

import hashlib
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from advantage_race import race_report, robust_extras
from advantage_race.closing_model import COVERAGE, SamplerSettings
from advantage_race.closing_report import GameTables, _digest, _write_parquet, concatenate
from advantage_race.episode_store import game_context
from advantage_race.episodes import EpisodeParameters, GameEpisodes, ParameterSamples, build_game_episodes, fit_episode_parameters
from advantage_race.paths import GamePaths
from advantage_race.race_data import PREREGISTERED_LAG, THRESHOLDS_FT, person_period, row_step
from advantage_race.race_map import LAML_TOLERANCE
from advantage_race.race_model import MODEL_A, MODEL_B, lagged_a
from advantage_race.race_report import COMMIT_DATA, PRIMARY_DATA, Fold, Pending, RaceConfig, RaceData, Run

NINE_GAME = "t5b-nine-game"
DETECTED_ONLY = "t5c-detected-only"
SCORED_ONLY = "t5c-scored-only"
T5_SUFFIXES = (NINE_GAME, DETECTED_ONLY, SCORED_ONLY)
TRAINING_DIRECTORY = ("closing", "robust", "t5b")
TABLES = ("episodes", "panel")
NO_NUTS = "no NUTS counterpart"
README_MAP_ITEMS = ("gate", "V1", "V2", "V3")
D65_LAML = {"flagged": 18, "fits": 62}
Results = dict[tuple[Any, ...], dict[str, Any]]


def fold_key(key: str, game_id: int) -> str:
    return f"{key}-t5b-fold{game_id}"


def suffixed(game: GameTables, suffix: str) -> GameTables:
    return replace(game, key=f"{game.key}-{suffix}")


def pending_item(available: int, expected: int) -> dict[str, Any]:
    return {"pending": True, "available": available, "expected": expected}


def game_samples(cache_dir: Path, games: Sequence[GameTables], aliases: Mapping[int, int]) -> dict[int, ParameterSamples]:
    samples = {}
    for game in games:
        built = build_game_episodes(game_context(GamePaths(cache_dir, game.game_id), aliases=aliases))
        if built.samples is None:
            raise ValueError(f"game {game.game_id} returned no episode parameter samples")
        samples[game.game_id] = built.samples
    return samples


def rebuild(cache_dir: Path, game_id: int, aliases: Mapping[int, int], parameters: EpisodeParameters) -> GameEpisodes:
    return build_game_episodes(game_context(GamePaths(cache_dir, game_id), aliases=aliases), parameters)


def source_digest() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def training_paths(cache_dir: Path, games: Sequence[GameTables]) -> dict[int, dict[int, dict[str, Path]]]:
    key = _digest({"games": sorted(game.key for game in games), "source": source_digest(), "step5": race_report.code_digest()})
    directory = cache_dir.joinpath(*TRAINING_DIRECTORY)
    return {
        held.game_id: {
            game.game_id: {name: directory / f"fold{held.game_id}_{game.game_id}_{name}_{key}.parquet" for name in TABLES}
            for game in games
            if game.game_id != held.game_id
        }
        for held in games
    }


def read_training(cache_dir: Path, games: Sequence[GameTables]) -> dict[int, tuple[GameTables, ...]] | None:
    paths = training_paths(cache_dir, games)
    if not all(path.is_file() for fold in paths.values() for entry in fold.values() for path in entry.values()):
        return None
    keys = {game.game_id: game.key for game in games}
    return {
        held: tuple(
            GameTables(game_id, pd.read_parquet(entry["episodes"]), pd.read_parquet(entry["panel"]), fold_key(keys[game_id], held))
            for game_id, entry in fold.items()
        )
        for held, fold in paths.items()
    }


def nine_game_training(cache_dir: Path, games: Sequence[GameTables], aliases: Mapping[int, int]) -> dict[int, tuple[GameTables, ...]]:
    paths = training_paths(cache_dir, games)
    missing = {held: fold for held, fold in paths.items() if not all(path.is_file() for entry in fold.values() for path in entry.values())}
    if missing:
        samples = game_samples(cache_dir, games, aliases)
        for held, fold in missing.items():
            parameters = fit_episode_parameters([samples[game.game_id] for game in games if game.game_id != held])
            for game_id, entry in fold.items():
                built = rebuild(cache_dir, game_id, aliases, parameters)
                _write_parquet(built.episodes, entry["episodes"])
                _write_parquet(built.panel, entry["panel"])
    training = read_training(cache_dir, games)
    if training is None:
        raise FileNotFoundError(f"T5-b training tables missing under {cache_dir.joinpath(*TRAINING_DIRECTORY)} after building them")
    return training


@dataclass(frozen=True)
class NineGameRaceData(RaceData):
    training: Mapping[int, tuple[GameTables, ...]] = field(default_factory=dict)

    def _folds(self, variant: race_report.DataVariant) -> list[Fold]:
        folds = []
        for game in self.games:
            train_episodes, train_panel = concatenate(self.training[game.game_id])
            target = self.held_out[game.game_id]
            train_rows, train_table = race_report.variant_frames(train_episodes, train_panel, variant)
            test_rows, test_table = race_report.variant_frames(target.episodes, target.panel, variant)
            folds.append(Fold(game.game_id, train_rows, train_table, test_rows, test_table))
        return folds


def nine_game_data(data: RaceData, training: Mapping[int, tuple[GameTables, ...]]) -> NineGameRaceData:
    games = tuple(suffixed(game, NINE_GAME) for game in data.games)
    return NineGameRaceData(games, data.held_out, data.episodes, data.panel, data.step_s, training=training)


def filtered(game: GameTables, dropped: Collection[str], suffix: str) -> GameTables:
    keep_episodes = ~game.episodes["episode_id"].isin(dropped)
    keep_panel = ~game.panel["episode_id"].isin(dropped)
    return GameTables(game.game_id, game.episodes[keep_episodes], game.panel[keep_panel], f"{game.key}-{suffix}")


def subset_data(data: RaceData, dropped: Collection[str], scored_only: bool) -> RaceData:
    suffix = SCORED_ONLY if scored_only else DETECTED_ONLY
    games = tuple(filtered(game, dropped, suffix) for game in data.games)
    held_out = dict(data.held_out) if scored_only else {game_id: filtered(game, dropped, suffix) for game_id, game in data.held_out.items()}
    episodes, panel = concatenate(games)
    return RaceData(games, held_out, episodes, panel, data.step_s)


def fold_tasks(pending: Pending, engine: str) -> Pending:
    return {label: task for label, task in pending.items() if label[0] == engine and label[3] != "full"}


def map_gate_tasks(run: Run) -> Pending:
    return fold_tasks(race_report.gate_pending(run), "map")


def map_label_tasks(run: Run) -> Pending:
    return {**map_gate_tasks(run), **fold_tasks(race_report.label_pending(run, PREREGISTERED_LAG), "map")}


def execute(pending: Pending, config: RaceConfig, progress: Callable[[str], None], run_now: bool) -> Results:
    return race_report.run_tasks(pending, config, progress) if run_now else race_report.collect(pending)


def lag_tasks(run: Run, lags: Sequence[int]) -> Pending:
    pending = {label: task for label, task in fold_tasks(race_report.gate_pending(run), "nuts").items() if label[2] == MODEL_B.name}
    for lag in lags:
        pending.update(run.fit(PRIMARY_DATA, lagged_a(lag), "nuts"))
        pending.update(run.logo(PRIMARY_DATA, (lagged_a(lag),), "nuts"))
    return pending


def lag_availability(results: Mapping[tuple[Any, ...], Any], lags: Sequence[int], n_games: int) -> dict[int, dict[str, Any]]:
    found = {}
    for lag in lags:
        name = lagged_a(lag).name
        folds = sum(1 for label in results if label[:3] == ("nuts", PRIMARY_DATA.name, name) and label[3] != "full")
        found[lag] = {"folds": folds, "expected_folds": n_games, "full_fit": ("nuts", PRIMARY_DATA.name, name, "full") in results}
    return found


def t5a(run: Run, settings: SamplerSettings, progress: Callable[[str], None], run_now: bool) -> dict[str, Any]:
    data = run.data
    lags = robust_extras.bootstrap_lags(data.episodes, data.step_s, robust_extras.LAG_RESAMPLES, settings.seed)
    found = robust_extras.lag_interval(lags, COVERAGE)
    pending = lag_tasks(run, found["lags"])
    results = execute(pending, run.config, progress, run_now)
    item: dict[str, Any] = {
        **found,
        "bootstrap_lags": np.bincount(lags).tolist(),
        "comparisons": {lag: race_report.nuts_comparisons(results, "nuts", lag)["lag"] for lag in found["lags"]},
        "availability": lag_availability(results, found["lags"], len(data.games)),
    }
    if len(results) < len(pending):
        item.update(pending_item(len(results), len(pending)))
    return item


def t5b(
    cache_dir: Path,
    step5: Run,
    aliases: Mapping[int, int],
    progress: Callable[[str], None],
    run_now: bool,
) -> dict[str, Any]:
    data = step5.data
    expected = 2 * len(data.games)
    training = nine_game_training(cache_dir, data.games, aliases) if run_now else read_training(cache_dir, data.games)
    if training is None:
        return pending_item(0, expected)
    run = Run(cache_dir, nine_game_data(data, training), step5.config)
    pending = map_gate_tasks(run)
    results = execute(pending, step5.config, progress, run_now)
    if len(results) < len(pending):
        return pending_item(len(results), len(pending))
    step5_results = race_report.collect(map_gate_tasks(step5))
    return {
        "gate": race_report.comparison(results, "map", PRIMARY_DATA.name, MODEL_A.name, MODEL_B.name),
        "step5_map_gate": race_report.comparison(step5_results, "map", PRIMARY_DATA.name, MODEL_A.name, MODEL_B.name),
        "folds": len(data.games),
    }


def map_pairs(results: Results) -> dict[str, Any]:
    return race_report.nuts_comparisons(results, "map", PREREGISTERED_LAG)


def t5c(step5: Run, dropped: Collection[str], progress: Callable[[str], None], run_now: bool) -> dict[str, Any]:
    variants = {
        "detected_only": subset_data(step5.data, dropped, scored_only=False),
        "scored_only": subset_data(step5.data, dropped, scored_only=True),
    }
    available = 0
    expected = 0
    item: dict[str, Any] = {"dropped_catches": len(dropped)}
    for name, data in variants.items():
        pending = map_label_tasks(Run(step5.cache_dir, data, step5.config))
        results = execute(pending, step5.config, progress, run_now)
        available += len(results)
        expected += len(pending)
        item[name] = {**map_pairs(results), "fits": len(results)}
    if available < expected:
        return pending_item(available, expected)
    item["step5_map"] = map_pairs(race_report.collect(map_label_tasks(step5)))
    return item


def comparisons_entered(label: tuple[Any, ...], lag: int, curve_fits: Collection[str]) -> list[str]:
    _, variant, model, game = label
    if game != "full":
        if variant == PRIMARY_DATA.name and model in (MODEL_A.name, MODEL_B.name):
            return ["gate", "V1", "V3"]
        if variant == COMMIT_DATA.name and model in (MODEL_A.name, MODEL_B.name):
            return ["commit"]
        if variant == PRIMARY_DATA.name and model == lagged_a(lag).name:
            return ["lag"]
        return []
    entered = ["V1"] if variant == PRIMARY_DATA.name and model in (MODEL_A.name, MODEL_B.name) else []
    if f"{variant} {model}" in curve_fits:
        entered += ["V2", "map_curves"]
    return entered


def nuts_counterpart(results: Mapping[tuple[Any, ...], Mapping[str, Any]], label: tuple[Any, ...]) -> dict[str, Any] | str:
    item = results.get(("nuts", *label[1:]))
    if item is None:
        return NO_NUTS
    return {"elpd": item.get("elpd"), "passed": bool(item["diagnostics"]["passed"])}


def laml_findings(results: Results, lag: int, curve_fits: Collection[str]) -> dict[str, Any]:
    flagged = sorted(
        (label for label, item in results.items() if label[0] == "map" and float(item.get("max_laml_decrease") or 0.0) > LAML_TOLERANCE),
        key=lambda label: tuple(map(str, label)),
    )
    counted = race_report.real_map_laml(results)
    rows = [
        {
            "fit": " ".join(map(str, label[1:])),
            "max_laml_decrease": float(results[label]["max_laml_decrease"]),
            "map_elpd": results[label].get("elpd"),
            "map_converged": results[label].get("converged"),
            "enters": comparisons_entered(label, lag, curve_fits),
            "nuts": nuts_counterpart(results, label),
        }
        for label in flagged
    ]
    entered = {name for row in rows for name in row["enters"]}
    return {
        "tolerance": LAML_TOLERANCE,
        "map_fits": counted["fits"],
        "flagged_count": len(flagged),
        "consistent_with_real_map_laml": len(flagged) == counted["decrease_beyond_tolerance"],
        "matches_d65": {"flagged": len(flagged), "fits": counted["fits"]} == D65_LAML,
        "d65": D65_LAML,
        "flagged": rows,
        "readme_numbers_affected": [name for name in README_MAP_ITEMS if name in entered],
    }


def step5_pending(run: Run) -> Pending:
    return {
        **race_report.gate_pending(run),
        **race_report.label_pending(run, PREREGISTERED_LAG),
        **race_report.first_event_pending(run),
        **race_report.sensitivity_pending(run),
    }


def step5_config(settings: SamplerSettings, workers: int) -> RaceConfig:
    return RaceConfig(settings=settings, workers=workers, map_workers=workers, thresholds=THRESHOLDS_FT)


def laml_audit(
    cache_dir: Path,
    games: Sequence[GameTables],
    aliases: Mapping[int, int],
    settings: SamplerSettings,
    data: RaceData | None = None,
) -> dict[str, Any]:
    race_data = data if data is not None else race_report.load_race_data(cache_dir, games, aliases)
    config = step5_config(settings, 1)
    run = Run(cache_dir, race_data, config)
    pending = step5_pending(run)
    results = race_report.collect(pending)
    expected = sum(1 for label in pending if label[0] == "map")
    available = sum(1 for label in results if label[0] == "map")
    if available < expected:
        return pending_item(available, expected)
    curve_fits = {f"{variant.name} {spec.name}" for variant, spec in race_report.bundle_sources(config.thresholds).values()}
    return laml_findings(results, PREREGISTERED_LAG, curve_fits)


def t5_runner(
    cache_dir: Path,
    games: Sequence[GameTables],
    aliases: Mapping[int, int],
    held_out: Mapping[int, GameTables],
    settings: SamplerSettings,
    workers: int,
    dropped: set[str],
) -> Callable[[str, Callable[[str], None], bool], dict[str, Any]]:
    def run(_: str, progress: Callable[[str], None], run_now: bool) -> dict[str, Any]:
        episodes, panel = concatenate(games)
        data = RaceData(tuple(games), dict(held_out), episodes, panel, row_step(person_period(episodes, panel)))
        step5 = Run(cache_dir, data, step5_config(settings, workers))
        return {
            "T5-a": t5a(step5, settings, progress, run_now),
            "T5-b": t5b(cache_dir, step5, aliases, progress, run_now),
            "T5-c": t5c(step5, dropped, progress, run_now),
            "T5-d": laml_audit(cache_dir, games, aliases, settings, data),
        }

    return run
