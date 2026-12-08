from __future__ import annotations

import argparse
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from advantage_race.cards_data import CardsData, build_cards_data, player_names, synthetic_cards_data
from advantage_race.cards_reliability import (
    FRANKS_RESAMPLES,
    GAME_RESAMPLES,
    PLAYER_RESAMPLES,
    POSSESSION_RESAMPLES,
    SPLITS,
    SPLITS_PER_RESAMPLE,
)
from advantage_race.cards_report import (
    CALIBRATION_SEEDS,
    PLASMODE_SEEDS,
    POWER_SEEDS,
    SEASON_SEEDS,
    SYNTHETIC_MARK,
    CardsConfig,
    cards,
    refuse_to_replace_real,
)
from advantage_race.closing_model import SamplerSettings
from advantage_race.closing_report import concatenate, load_games
from advantage_race.io_utils import write_text_atomic
from advantage_race.loaders import load_events, load_game_data
from advantage_race.paths import GamePaths

DEFAULT_WORKERS = 2
DEFAULT_SEED = 0
CHAIN_METHOD = "sequential"
AGGREGATE_FILE = "data/aggregates/acb_{name}aggregates_20252026.csv"
SEASON_SHOT_COLUMNS = ("player_id", "team_name", "cns_attempts", "od_attempts", "two_attempts", "three_attempts")
SEASON_DRIVE_COLUMNS = ("player_id", "team_name", "total_drives")
REPOSITORY_RESULTS = Path(__file__).resolve().parents[2] / "docs" / "player_cards.md"


def add_cards_parser(commands: Any, shared: argparse.ArgumentParser, sampler_defaults: dict[str, Any]) -> None:
    parser = commands.add_parser("cards", parents=[shared])
    preregistered = "any value other than the default marks the run as not pre-registered"
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="task processes in parallel (one task per process)")
    for name, value in sampler_defaults.items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    for name, value in (
        ("splits", SPLITS),
        ("game-resamples", GAME_RESAMPLES),
        ("splits-per-resample", SPLITS_PER_RESAMPLE),
        ("franks-resamples", FRANKS_RESAMPLES),
        ("calibration-seeds", CALIBRATION_SEEDS),
        ("plasmode-seeds", PLASMODE_SEEDS),
        ("power-seeds", POWER_SEEDS),
        ("season-seeds", SEASON_SEEDS),
        ("player-resamples", PLAYER_RESAMPLES),
        ("possession-resamples", POSSESSION_RESAMPLES),
    ):
        parser.add_argument(f"--{name}", type=int, default=value, help=preregistered)
    parser.add_argument("--synthetic", type=int, default=None, metavar="SEED", help="run on a synthetic data set (no real data is read)")
    parser.add_argument("--value-outputs", type=Path, default=None, help="step 6 outputs; default <cache-dir>/value/outputs")
    parser.add_argument("--hesitation-outputs", type=Path, default=None, help="step 7 outputs; default <cache-dir>/hesitation/outputs")
    parser.add_argument(
        "--robustness-summary", type=Path, default=None, help="step 10 summary JSON (R2 lambda posterior median when read, else lambda_max)"
    )
    parser.add_argument("--outputs-dir", type=Path, default=None, help="default <cache-dir>/cards/outputs (outputs_synthetic-<seed>)")
    parser.add_argument(
        "--results-file", type=Path, default=None, help="where to write the generated Markdown; a real run defaults to docs/player_cards.md"
    )


def season_file(cache_dir: Path, clone_dir: Path | None, name: str) -> Path:
    relative = AGGREGATE_FILE.format(name=name)
    cached = cache_dir / "aggregates" / Path(relative).name
    if not cached.is_file():
        if clone_dir is None or not (clone_dir / relative).is_file():
            raise SystemExit(f"season file {relative} is neither in {cached.parent} nor in the clone directory")
        cached.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(clone_dir / relative, cached)
    return cached


def real_data(arguments: argparse.Namespace, acquired: dict[int, GamePaths], aliases: dict[int, int]) -> CardsData:
    episodes, panel = concatenate(load_games(arguments.cache_dir, list(acquired), aliases))
    names, teams = player_names([load_game_data(paths, aliases) for paths in acquired.values()])
    shots = pd.concat(
        [
            load_events(paths, aliases)["shots"]
            .assign(gameId=game_id)
            .rename(columns={"shooterId": "playerId"})[["playerId", "gameId", "catchAndShoot"]]
            for game_id, paths in acquired.items()
        ],
        ignore_index=True,
    )
    season_shots = pd.read_csv(season_file(arguments.cache_dir, arguments.clone_dir, "shots"), usecols=list(SEASON_SHOT_COLUMNS))
    season_drives = pd.read_csv(season_file(arguments.cache_dir, arguments.clone_dir, "drives"), usecols=list(SEASON_DRIVE_COLUMNS))
    for table in (season_shots, season_drives):
        table["player_id"] = table["player_id"].map(lambda value: aliases.get(int(value), int(value)))
    return build_cards_data(episodes, panel, names, teams, shots, season_shots, season_drives)


def cards_config(arguments: argparse.Namespace) -> CardsConfig:
    settings = SamplerSettings(
        arguments.chains,
        arguments.warmup,
        arguments.draws,
        arguments.seed,
        arguments.target_accept,
        arguments.max_draws,
        arguments.max_target_accept,
        CHAIN_METHOD,
    )
    return CardsConfig(
        seed=arguments.seed,
        workers=arguments.workers,
        settings=settings,
        splits=arguments.splits,
        game_resamples=arguments.game_resamples,
        splits_per_resample=arguments.splits_per_resample,
        franks_resamples=arguments.franks_resamples,
        calibration_seeds=arguments.calibration_seeds,
        plasmode_seeds=arguments.plasmode_seeds,
        power_seeds=arguments.power_seeds,
        season_seeds=arguments.season_seeds,
        player_resamples=arguments.player_resamples,
        possession_resamples=arguments.possession_resamples,
        step6_dir=arguments.value_outputs or arguments.cache_dir / "value" / "outputs",
        step7_dir=arguments.hesitation_outputs or arguments.cache_dir / "hesitation" / "outputs",
        robustness_summary=arguments.robustness_summary,
    )


def results_path(synthetic: int | None, given: Path | None) -> Path | None:
    if given is not None:
        return given
    return REPOSITORY_RESULTS if synthetic is None else None


def run_cards(arguments: argparse.Namespace, acquire: Callable[[], tuple[dict[int, GamePaths], dict[int, int]]]) -> int:
    synthetic = arguments.synthetic
    folder = f"outputs_synthetic-{synthetic}" if synthetic is not None else "outputs"
    directory = arguments.outputs_dir or arguments.cache_dir / "cards" / folder
    if synthetic is not None:
        refuse_to_replace_real(directory)
        data = synthetic_cards_data(synthetic)
    else:
        acquired, aliases = acquire()
        data = real_data(arguments, acquired, aliases)
    result = cards(data, cards_config(arguments), directory, lambda message: print(message, flush=True))
    if synthetic is not None:
        print(SYNTHETIC_MARK)
    destination = results_path(synthetic, arguments.results_file)
    if destination is not None:
        write_text_atomic(destination, result["markdown"])
    for metric in result["player_cards"]["metrics"]:
        print(f"{metric['id']}: {metric['status']}")
    return 0


def sampler_defaults(chains: int, warmup: int, draws: int, max_draws: int, target: float, max_target: float) -> dict[str, Any]:
    return {
        "chains": chains,
        "warmup": warmup,
        "draws": draws,
        "max_draws": max_draws,
        "target_accept": target,
        "max_target_accept": max_target,
    }
