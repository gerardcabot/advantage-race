from __future__ import annotations

import pandas as pd
import pytest

from advantage_race import cards_data, cards_reliability
from advantage_race.aliases import load_player_aliases
from advantage_race.cards_data import METRIC_BY_ID, metric_frame
from advantage_race.closing_report import concatenate, load_games
from advantage_race.paths import GamePaths
from tests.test_integration_sync import CACHE_DIR, game_ids

pytestmark = pytest.mark.integration

__all__ = ["game_ids"]


@pytest.fixture(scope="module")
def structure(game_ids: list[int]) -> cards_data.CardsData:
    pytest.importorskip("advantage_race.hesitation_data", reason="step 8 reads step 7's catch population; merge feature/hesitation first")
    aliases = load_player_aliases(GamePaths(CACHE_DIR, game_ids[0]))
    episodes, panel = concatenate(load_games(CACHE_DIR, game_ids, aliases))
    empty = pd.DataFrame()
    return cards_data.build_cards_data(episodes, panel, {}, {}, empty, empty, empty)


def test_receiver_structure_matches_the_design_counts(structure: cards_data.CardsData) -> None:
    frame = metric_frame(structure, METRIC_BY_ID["P2"]).frame
    assert len(frame) == 3393
    assert frame["player"].nunique() == 199
    games = frame.groupby("player")["game"].nunique()
    assert (games == 2).sum() == 25
    lay = cards_reliability.make_layout(frame["player"].to_numpy(), frame["possession"].astype(str).to_numpy(), frame["game"].to_numpy())
    assert int(lay.eligible.sum()) == 195
    assert lay.harmonic_n == pytest.approx(10.72, abs=0.005)
    assert frame["team"].nunique() == 17
    assert frame["team_game"].nunique() == 20


def test_defender_structure_matches_the_design_counts(structure: cards_data.CardsData) -> None:
    frame = metric_frame(structure, METRIC_BY_ID["D1"]).frame
    assert len(frame) == 2781
    assert frame["player"].nunique() == 199
    lay = cards_reliability.make_layout(frame["player"].to_numpy(), frame["possession"].astype(str).to_numpy(), frame["game"].to_numpy())
    assert int(lay.eligible.sum()) == 192


def test_decision_time_cap_is_the_checked_horizon(structure: cards_data.CardsData) -> None:
    assert structure.cap_s == pytest.approx(2.9)
