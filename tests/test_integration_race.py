from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from advantage_race import race_data
from advantage_race.aliases import load_player_aliases
from advantage_race.closing_data import FRANKS, trajectories
from advantage_race.closing_report import GameTables, concatenate, load_games
from advantage_race.paths import GamePaths
from advantage_race.race_bias import ROOT_RTOL, ROOT_XTOL, calibrate, error_rate_change_variance, innovations, positions, structure_process
from advantage_race.race_data import (
    CAUSES,
    COMMIT,
    NONE,
    PREREGISTERED_LAG,
    RECOVERED,
    THRESHOLDS_FT,
    checked_lag,
    first_event_rows,
    fold_horizon,
    person_period,
    position_rows,
    rate_change_variance,
    row_step,
    time_zero_table,
    with_measured_start,
)
from advantage_race.race_report import first_event_counts
from tests.test_integration_sync import CACHE_DIR, game_ids

pytestmark = pytest.mark.integration

__all__ = ["game_ids"]
DESIGN_FIRST_EVENTS = {
    3.5: {
        "contested_at_first_keyframe": 300,
        "recovered_first": 487,
        "decided_first": 2061,
        "censored_first": 10,
        "decisions_after_recovery": 482,
        "drives_after_recovery": 6,
        "open_rows": 20162,
        "contested_rows": 6808,
    },
    4.0: {
        "contested_at_first_keyframe": 425,
        "recovered_first": 549,
        "decided_first": 1875,
        "censored_first": 9,
        "decisions_after_recovery": 544,
        "drives_after_recovery": 13,
        "open_rows": 18476,
        "contested_rows": 8494,
    },
    6.0: {
        "contested_at_first_keyframe": 1040,
        "recovered_first": 769,
        "decided_first": 1044,
        "censored_first": 5,
        "decisions_after_recovery": 766,
        "drives_after_recovery": 34,
        "open_rows": 10951,
        "contested_rows": 16019,
    },
}


@pytest.fixture(scope="module")
def tables(game_ids: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    aliases = load_player_aliases(GamePaths(CACHE_DIR, game_ids[0]))
    games: list[GameTables] = load_games(CACHE_DIR, game_ids, aliases)
    return concatenate(games)


@pytest.fixture(scope="module")
def rows(tables: tuple[pd.DataFrame, pd.DataFrame]) -> pd.DataFrame:
    return person_period(*tables)


def test_person_periods_are_step_4s_risk_set_on_the_real_cache(tables: tuple[pd.DataFrame, pd.DataFrame], rows: pd.DataFrame) -> None:
    step_4 = trajectories(*tables).sort_values(["episode_id", "row"]).reset_index(drop=True)
    assert len(rows) == len(step_4) == 26970
    assert rows["episode_id"].nunique() == 2858
    assert np.array_equal(rows["gap"].to_numpy(), step_4["gap"].to_numpy())
    assert np.array_equal(rows["cause"].isin(CAUSES).to_numpy(), step_4["event"].to_numpy())


def test_descriptive_numbers_reproduce_the_design(tables: tuple[pd.DataFrame, pd.DataFrame], rows: pd.DataFrame) -> None:
    episodes, panel = tables
    assert row_step(rows) == pytest.approx(0.1)
    assert fold_horizon(rows, CAUSES) == 29
    assert checked_lag(episodes, 0.1) == PREREGISTERED_LAG
    assert rate_change_variance(rows) == pytest.approx(1.085, abs=5e-4)
    last = rows.groupby("episode_id").tail(1)["cause"].value_counts().to_dict()
    assert last == {"dribble": 1036, "pass": 981, "shoot": 572, "other": 145, "drive": 106, "censored": 18}
    zero = time_zero_table(episodes, panel)
    assert len(zero) == 3411 and int(zero["cause"].ne(NONE).sum()) == 553
    commit = time_zero_table(episodes, panel, COMMIT)
    assert int(commit["cause"].eq("shoot").sum()) == 84


@pytest.mark.parametrize("threshold", THRESHOLDS_FT)
def test_first_event_counts_reproduce_the_design(rows: pd.DataFrame, threshold: float) -> None:
    open_rows, contested = first_event_rows(rows, threshold)
    assert int(open_rows["cause"].eq(RECOVERED).sum()) == DESIGN_FIRST_EVENTS[threshold]["recovered_first"]
    assert int(open_rows["cause"].isin(CAUSES).sum()) == DESIGN_FIRST_EVENTS[threshold]["decided_first"]
    assert first_event_counts(rows, threshold) == {
        "open_catches": 2858 - DESIGN_FIRST_EVENTS[threshold]["contested_at_first_keyframe"],
        **DESIGN_FIRST_EVENTS[threshold],
    }


def test_the_franks_sensitivity_carries_the_gap_forward_on_the_declared_share(tables: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    episodes, panel = tables
    original = race_data.carry_forward
    race_data.carry_forward = lambda frame, columns=race_data.CARRIED: frame.sort_values(["episode_id", "row"]).reset_index(drop=True)
    try:
        uncarried = with_measured_start(person_period(episodes, panel, FRANKS))
    finally:
        race_data.carry_forward = original
    assert uncarried["episode_id"].nunique() == 2263 and len(uncarried) == 21737
    assert int(uncarried["gap"].isna().sum()) == 582
    assert not with_measured_start(person_period(episodes, panel, FRANKS))["gap"].isna().any()


def test_error_structures_can_be_calibrated_to_the_observed_rate_change(
    tables: tuple[pd.DataFrame, pd.DataFrame], rows: pd.DataFrame
) -> None:
    _, panel = tables
    data = positions(position_rows(panel, rows))
    target = rate_change_variance(rows)
    assert error_rate_change_variance(data, structure_process("offset", 0.0, data, innovations(data, 0)), 0.1) < target
    for structure in ("ornstein_uhlenbeck", "squared_exponential"):
        roughness = calibrate(structure, data, target, 0.1)
        assert np.isfinite(roughness)
        tolerance = 2 * (ROOT_XTOL + ROOT_RTOL * roughness)

        def excess(value: float, name: str = structure) -> float:
            return error_rate_change_variance(data, structure_process(name, value, data, innovations(data, 0)), 0.1) - target

        assert excess(roughness - tolerance) <= 0 <= excess(roughness + tolerance)
