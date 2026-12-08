from __future__ import annotations

import pandas as pd
import pytest

from advantage_race.aliases import load_player_aliases
from advantage_race.closing_report import concatenate, load_games
from advantage_race.hesitation_data import (
    DEFINITIONS,
    PREREGISTERED_HORIZON_ROW,
    HesitationData,
    build_hesitation_data,
)
from advantage_race.hesitation_report import population
from advantage_race.paths import GamePaths
from tests.test_integration_sync import CACHE_DIR, game_ids

pytestmark = pytest.mark.integration

__all__ = ["game_ids"]
DESIGN_NOT_CENSORED = 3393
DESIGN_DECIDED_AT_CATCH = 612
DESIGN_PRIMARY = 3278


@pytest.fixture(scope="module")
def data(game_ids: list[int]) -> HesitationData:
    aliases = load_player_aliases(GamePaths(CACHE_DIR, game_ids[0]))
    episodes, panel = concatenate(load_games(CACHE_DIR, game_ids, aliases))
    return build_hesitation_data(episodes, panel, outcomes=False)


def test_the_real_cache_gives_the_preregistered_horizon_and_no_outcome_column(data: HesitationData) -> None:
    assert data.horizon_row == PREREGISTERED_HORIZON_ROW
    assert data.step_s == pytest.approx(0.1)
    for table in data.catches.values():
        assert not {"y_possession", "y_chance"} & set(table.columns)
    assert set(data.catches) == set(DEFINITIONS)


def test_the_real_catch_population_counts(data: HesitationData) -> None:
    table = data.catches["commit"]
    assert table["gameId"].nunique() == 10
    assert table["episode_id"].is_unique
    assert (table.loc[table["decided_at_catch"], "T"] == 0).all()
    kept = table[~table["censored"]]
    assert len(kept) == DESIGN_NOT_CENSORED
    assert int((kept["T"] == 0).sum()) == DESIGN_DECIDED_AT_CATCH
    assert int((kept["T"] <= data.support_s + 1e-9).sum()) == DESIGN_PRIMARY


def test_the_real_population_has_complete_controls(data: HesitationData) -> None:
    catches = {name: table.assign(y_possession=0.0, y_chance=0.0) for name, table in data.catches.items()}
    pop = population(HesitationData(catches, data.rows, data.step_s, data.horizon_row))
    assert pop.frame[list(pop.controls)].notna().all().all()
    assert isinstance(pop.frame, pd.DataFrame)
    assert pop.description["games"] == 10
    assert pop.description["catches"] == DESIGN_PRIMARY
