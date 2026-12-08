from __future__ import annotations

from pathlib import Path

import pytest

from advantage_race import value_drive, value_shots
from advantage_race.aliases import load_player_aliases
from advantage_race.closing_model import SamplerSettings
from advantage_race.closing_report import concatenate, load_games
from advantage_race.paths import GamePaths
from advantage_race.value_data import AGGREGATE_NAMES, ValueData, aggregate_relative_path, build_value_data, drive_totals, load_contexts
from advantage_race.value_mapping import reference_slopes
from advantage_race.value_report import GATHER, RELEASE, ValueConfig, counts, made_shares, prepare, scored_threes
from tests.test_integration_sync import CACHE_DIR, game_ids

pytestmark = pytest.mark.integration

__all__ = ["game_ids"]
DESIGN_GAMES = 10
DESIGN_REFERENCE_TAU = 0.377
DESIGN_BOX_THREES = 529
UNTRACKED_BOX_THREES = 1
NET_OF_TEN_GAMES_TOLERANCE = 0.005
PASS_POSSESSIONS = 651
DESIGN_SEASON_THREES = {
    "attempts": 15053,
    "both_cells": 240,
    "attempts_both_cells": 15021,
    "one_cell": 21,
    "attempts_one_cell": 32,
    "no_cell": 47,
}
DESIGN_COUNTS = {
    "tracked_shots": 1458,
    "labelled_box_threes": 513,
    "ten_game_drives": 660,
    "gather_threes": 330,
    "gather_threes_contested": 224,
    "gather_threes_uncontested": 106,
    "shot_episodes": 596,
    "season_drives": 18073,
    "pass_episodes": 1031,
}


@pytest.fixture(scope="module")
def aggregates(request: pytest.FixtureRequest) -> dict[str, Path]:
    paths = {name: CACHE_DIR / "aggregates" / Path(aggregate_relative_path(name)).name for name in AGGREGATE_NAMES}
    missing = sorted(name for name, path in paths.items() if not path.is_file())
    if not missing:
        return paths
    reason = f"integration data missing: aggregate files {missing} under {CACHE_DIR / 'aggregates'}; run `uv run advantage-race value` once"
    if request.config.getoption("--run-integration"):
        pytest.fail(reason)
    pytest.skip(reason)


@pytest.fixture(scope="module")
def loaded(game_ids: list[int], aggregates: dict[str, Path]) -> tuple[ValueData, dict[str, object]]:
    aliases = load_player_aliases(GamePaths(CACHE_DIR, game_ids[0]))
    games = load_games(CACHE_DIR, game_ids, aliases)
    episodes, panel = concatenate(games)
    contexts = load_contexts(CACHE_DIR, game_ids, aliases)
    data = build_value_data(contexts, episodes, panel, aggregates, aliases, [game.key for game in games])
    settings = SamplerSettings(chains=1, warmup=1, draws=1, seed=0, target_accept=0.8, max_draws=1, max_target_accept=0.9)
    inputs = prepare(data, episodes, ValueConfig(settings, 1, 1, bootstrap_resamples=2))
    return data, counts(data, inputs)


def test_the_real_data_reproduce_the_counts_of_the_design(game_ids: list[int], loaded: tuple[ValueData, dict[str, object]]) -> None:
    if len(game_ids) != DESIGN_GAMES:
        pytest.skip("the design's counts are those of the ten games")
    _, found = loaded
    for name, expected in DESIGN_COUNTS.items():
        assert found[name] == expected, name
    season = found["season_threes"]
    assert isinstance(season, dict)
    for name, expected in DESIGN_SEASON_THREES.items():
        assert season[name] == expected, name


def test_no_total_row_reaches_a_model_and_every_dropped_player_is_reported(loaded: tuple[ValueData, dict[str, object]]) -> None:
    data, found = loaded
    assert set(found["total_rows"]) == set(AGGREGATE_NAMES)
    for table in data.season.values():
        assert "total" not in set(table.get("team_name", []))
    assert isinstance(found["dropped_players"], dict)


def test_the_reference_slopes_are_the_designs(loaded: tuple[ValueData, dict[str, object]], game_ids: list[int]) -> None:
    data, _ = loaded
    shares = made_shares(data.shots)
    assert round(shares["three"], 4) == 0.3327 and round(shares["two"], 4) == 0.4632
    reference = reference_slopes(shares["three"], shares["two"])
    assert round(reference["three"]["per_log_unit"], 3) == 0.577 and round(reference["three"]["per_foot"], 3) == 0.096


def test_the_keyframe_positions_reproduce_the_gather_gap_and_the_receiver_state_of_the_next_catch(
    loaded: tuple[ValueData, dict[str, object]], game_ids: list[int]
) -> None:
    data, _ = loaded
    shots = data.population
    gather = shots[shots["gather_gap"].notna()]
    recomputed = value_shots.closest_gap(data.gather_positions).reindex(gather["id"])
    assert recomputed.notna().all()
    assert recomputed.to_numpy() == pytest.approx(gather["gather_gap"].to_numpy())
    assert (data.gather_positions.groupby("id")["role"].size() == 6).all()
    passes = data.passes[~data.passes["next_missing"]]
    gaps = value_shots.closest_gap(data.pass_positions).reindex(passes["episode_id"])
    hoops = value_shots.shooter_hoop_distance(data.pass_positions).reindex(passes["episode_id"])
    assert gaps.notna().all() and hoops.notna().all()
    assert gaps.to_numpy() == pytest.approx(passes["next_gap"].to_numpy())
    assert hoops.to_numpy() == pytest.approx(passes["next_hoop_distance"].to_numpy())
    assert data.pass_positions["sigma"].notna().all() and data.gather_positions["sigma"].notna().all()


def test_the_reference_heterogeneity_of_the_drive_grid_is_the_designs(
    loaded: tuple[ValueData, dict[str, object]], game_ids: list[int]
) -> None:
    if len(game_ids) != DESIGN_GAMES:
        pytest.skip("the design's figure is that of the ten games")
    data, _ = loaded
    cells = drive_totals(data.season["drives"], data.drives, "primary", appearances=data.appearances).cells
    assert value_drive.tau_grid()[0] == DESIGN_REFERENCE_TAU
    assert value_drive.reference_tau(cells) == pytest.approx(DESIGN_REFERENCE_TAU, abs=NET_OF_TEN_GAMES_TOLERANCE)


def test_the_scenario_curves_are_scored_on_the_shots_the_design_names(
    loaded: tuple[ValueData, dict[str, object]], game_ids: list[int]
) -> None:
    if len(game_ids) != DESIGN_GAMES:
        pytest.skip("the design's counts are those of the ten games")
    data, _ = loaded
    population = data.population
    assert len(scored_threes(population, GATHER)) == DESIGN_COUNTS["gather_threes"]
    events = data.shots
    assert int((events["three"].astype(bool) & events["box"].astype(bool)).sum()) == DESIGN_BOX_THREES
    tracked = population["three"].astype(bool) & population["box"].astype(bool)
    assert len(scored_threes(population, RELEASE)) == int(tracked.sum()) == DESIGN_BOX_THREES - UNTRACKED_BOX_THREES


def test_every_pass_episode_has_a_possession_for_the_null_drawn_by_possession(
    loaded: tuple[ValueData, dict[str, object]], game_ids: list[int]
) -> None:
    if len(game_ids) != DESIGN_GAMES:
        pytest.skip("the decision's counts are those of the ten games")
    data, _ = loaded
    passes = data.passes
    assert passes["possessionId"].notna().all()
    assert len(passes) == DESIGN_COUNTS["pass_episodes"]
    assert passes.groupby(["gameId", "possessionId"]).ngroups == PASS_POSSESSIONS
