from __future__ import annotations

from pathlib import Path

import pytest

from advantage_race import cards_cli, cards_report, cards_season, cli, hesitation_value
from advantage_race.closing_model import ModelSpec
from advantage_race.closing_report import GameTables, concatenate, draws_path, load_games
from advantage_race.hesitation_data import HesitationData, build_hesitation_data, drive_closeout
from advantage_race.hesitation_report import (
    HesitationConfig,
    immortal_curves,
    machinery,
    mechanism_section,
    modelled_outcome_section,
    population,
)
from advantage_race.loaders import load_player_aliases
from advantage_race.paths import GamePaths
from advantage_race.robust_real import build_real_data
from advantage_race.robust_tasks import PRIMARY_SHAPE, RobustData, step4_config
from tests.test_integration_sync import CACHE_DIR, game_ids

pytestmark = pytest.mark.integration

__all__ = ["game_ids"]

STEP6_OUTPUTS = CACHE_DIR / "value" / "outputs"


def require(path: Path) -> None:
    if not path.exists():
        pytest.skip(f"real input missing: {path}")


@pytest.fixture(scope="module")
def aliases(game_ids: list[int]) -> dict[int, int]:
    return load_player_aliases(GamePaths(CACHE_DIR, game_ids[0]))


@pytest.fixture(scope="module")
def games(game_ids: list[int], aliases: dict[int, int]) -> list[GameTables]:
    return load_games(CACHE_DIR, game_ids, aliases)


@pytest.fixture(scope="module")
def robust_data(games: list[GameTables], aliases: dict[int, int]) -> RobustData:
    require(CACHE_DIR / "closing" / "tasks")
    config = cli.robust_config(cli.build_parser().parse_args(["robustness"]))
    return build_real_data(CACHE_DIR, games, aliases, config.settings, config.workers)


def test_step_10_reads_step_4_primary_fit_and_every_logo_fold_from_the_real_cache(robust_data: RobustData, game_ids: list[int]) -> None:
    assert robust_data.r0_fit is not None
    assert sorted(robust_data.r0_logo) == sorted(game_ids)
    assert all(isinstance(row["diagnostics"]["passed"], bool) for row in robust_data.r0_logo.values())
    assert len(robust_data.folds) == len(game_ids)


def test_step_10_phase_0_inputs_build_from_the_real_cache(robust_data: RobustData) -> None:
    assert robust_data.lambda_inputs is not None and robust_data.redetection_inputs is not None
    assert set(robust_data.lambda_inputs()) == {"data", "target", "step_s"}
    assert len(robust_data.redetection_inputs()) > 0


def test_step_10_t5_items_read_step_5_outputs_without_fitting(robust_data: RobustData) -> None:
    assert robust_data.t5_runner is not None
    items = robust_data.t5_runner(str(CACHE_DIR), lambda _: None, False)
    assert set(items) == {"T5-a", "T5-b", "T5-c", "T5-d"}


@pytest.fixture(scope="module")
def hesitation_data(games: list[GameTables], game_ids: list[int], aliases: dict[int, int]) -> HesitationData:
    episodes, panel = concatenate(games)
    closeout = drive_closeout(cli.load_drive_events(CACHE_DIR, game_ids, aliases), episodes)
    return build_hesitation_data(episodes, panel, outcomes=True, closeout=closeout)


def test_step_7_reads_the_real_step_6_outputs_and_step_4_draws(hesitation_data: HesitationData, games: list[GameTables]) -> None:
    require(STEP6_OUTPUTS)
    arguments = cli.build_parser().parse_args(["hesitation"])
    config = HesitationConfig(
        seed=arguments.seed,
        workers=1,
        simulation_seeds=arguments.simulation_seeds,
        bootstrap_resamples=arguments.bootstrap_resamples,
        webb_draws=arguments.webb_draws,
        step6_dir=STEP6_OUTPUTS,
        step6_required=True,
    )
    pop = population(hesitation_data)
    tools = machinery(config.seed, pop.frame["gameId"].nunique(), config)
    step6 = hesitation_value.load_step6(STEP6_OUTPUTS, False, config.bootstrap_resamples)
    curves = hesitation_value.step6_shot_functions(step6)
    assert "headline" in modelled_outcome_section(hesitation_data, pop, tools, step6, curves)
    settings = cli.robust_config(cli.build_parser().parse_args(["robustness"])).settings
    r0 = draws_path(CACHE_DIR, games, step4_config(settings, 2), PRIMARY_SHAPE, ModelSpec(shape=PRIMARY_SHAPE))
    immortal = immortal_curves(r0, hesitation_data, pop)
    assert "headline" in mechanism_section(hesitation_data, pop, tools, step6, curves, immortal)


def test_step_8_builds_its_real_data_and_reads_every_step_6_season_metric(game_ids: list[int], aliases: dict[int, int]) -> None:
    require(STEP6_OUTPUTS)
    arguments = cli.build_parser().parse_args(["cards", "--cache-dir", str(CACHE_DIR)])
    data = cards_cli.real_data(arguments, {game: GamePaths(CACHE_DIR, game) for game in game_ids}, aliases)
    assert len(cards_report.variant_frames(data)) > 0
    assert len(cards_season.catch_and_shoot_net(data.season_shots, data.shots)["table"]) > 0
    _, metrics = cards_report.step6_season_metrics(STEP6_OUTPUTS, data)
    assert len({metric.id for metric in metrics}) == 6


STEP7_OUTPUTS = CACHE_DIR / "hesitation" / "outputs"


def test_step_8_reads_every_step_7_key_from_the_real_step_7_outputs() -> None:
    require(STEP7_OUTPUTS)
    loaded = cards_season.load_step7(STEP7_OUTPUTS, False)
    assert set(loaded.payloads) == set(cards_season.STEP7_REQUIRED)
    footer = cards_season.league_footer(loaded)
    assert footer["status"] == "ok"
    assert isinstance(footer["sentence"], str)
    assert footer["overlay"] == (footer["curve"] is not None)
