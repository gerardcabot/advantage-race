from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from advantage_race import cards_data
from advantage_race.cards_data import METRIC_BY_ID, metric_frame, synthetic_cards_data


@pytest.fixture(scope="module")
def data() -> cards_data.CardsData:
    return synthetic_cards_data(3)


def test_decision_time_is_capped_at_the_checked_horizon(data: cards_data.CardsData) -> None:
    assert data.cap_s == pytest.approx(data.horizon_row * data.step_s)
    capped = metric_frame(data, METRIC_BY_ID["P1"])
    uncapped = metric_frame(data, METRIC_BY_ID["P1"], capped=False)
    assert capped.y.max() <= data.cap_s
    assert uncapped.y.max() > data.cap_s
    np.testing.assert_allclose(capped.y, np.minimum(uncapped.y, data.cap_s))


def test_decision_shares_partition_every_catch(data: cards_data.CardsData) -> None:
    total = sum(metric_frame(data, METRIC_BY_ID[key]).y for key in ("P3a", "P3b", "P3c", "P3d", "P3e"))
    np.testing.assert_array_equal(total, 1.0)


def test_decided_at_the_catch_is_decision_time_zero(data: cards_data.CardsData) -> None:
    p1 = metric_frame(data, METRIC_BY_ID["P1"]).y
    p2 = metric_frame(data, METRIC_BY_ID["P2"]).y
    np.testing.assert_array_equal(p2 == 1, p1 == 0)


def test_closing_speed_uses_only_rows_of_the_catch_defender() -> None:
    table = pd.DataFrame({"episode_id": [1, 2, 3], "decided_at_catch": [False, False, True], "defenderId": [10, 20, 30]})
    rows = pd.DataFrame(
        {
            "episode_id": [1, 1, 1, 2, 2, 3],
            "row": [0, 1, 2, 0, 1, 0],
            "defenderId": [10, 10, 99, 21, 20, 30],
            "approach_speed": [2.0, 4.0, 100.0, 50.0, 6.0, 7.0],
        }
    )
    means, notes = cards_data.closing_speed(table, rows, "closest")
    assert means.to_dict() == {1: 3.0, 2: 6.0}
    assert notes["rows_with_another_defender"] == 2
    assert notes["catches_decided_at_catch"] == 1


def test_at_risk_rows_stop_at_the_horizon_row() -> None:
    rows = pd.DataFrame({"episode_id": [1] * 4, "row": [0, 28, 29, 30], "defenderId": [1] * 4, "approach_speed": [1.0] * 4})
    assert cards_data.at_risk_rows(rows, 29)["row"].tolist() == [0, 28, 29]


def test_defender_metric_is_keyed_by_the_defender_and_its_team(data: cards_data.CardsData) -> None:
    frame = metric_frame(data, METRIC_BY_ID["D1"]).frame
    table = data.catches["commit"].set_index("episode_id").loc[frame["episode_id"]]
    np.testing.assert_array_equal(frame["player"].to_numpy(), table["defenderId"].to_numpy())
    np.testing.assert_array_equal(frame["team"].to_numpy(), table["defTeamId"].to_numpy())


def test_outcome_columns_are_refused_as_controls() -> None:
    with pytest.raises(ValueError, match="outcome"):
        cards_data.guard_outcomes(["zone_key", "points_next"])
    cards_data.guard_outcomes(["zone_key", "preceding_picks", "period"])


def test_within_player_residual_recovers_a_planted_control_slope() -> None:
    rng = np.random.default_rng(1)
    player = np.repeat(np.arange(50), 20)
    x = rng.normal(size=(len(player), 1))
    effect = rng.normal(size=50)
    y = effect[player] + 0.8 * x[:, 0] + rng.normal(scale=0.1, size=len(player))
    residual, beta = cards_data.within_player_residual(y, player, x)
    assert beta[0] == pytest.approx(0.8, abs=0.02)
    np.testing.assert_allclose(residual, y - beta[0] * (x[:, 0] - x[:, 0].mean()))
    assert abs(np.corrcoef(residual - effect[player], x[:, 0])[0, 1]) < 0.1


def test_teammate_relative_removes_team_game_means_and_keeps_the_league_mean(data: cards_data.CardsData) -> None:
    frame = metric_frame(data, METRIC_BY_ID["P1"])
    relative = cards_data.teammate_relative(frame)
    assert relative.mean() == pytest.approx(frame.y.mean())
    means = pd.Series(relative).groupby(frame.frame["team_game"].to_numpy()).mean()
    np.testing.assert_allclose(means.to_numpy(), frame.y.mean())


def test_synthetic_data_carries_the_marker_and_has_two_game_players(data: cards_data.CardsData) -> None:
    assert data.synthetic == 3
    frame = metric_frame(data, METRIC_BY_ID["P1"]).frame
    games = frame.groupby("player")["game"].nunique()
    assert (games == 2).sum() > 0
    assert frame["game"].nunique() == cards_data.SYNTHETIC_GAMES


def test_detected_only_sensitivity_labels_its_difference_from_step_10_t4c(data: cards_data.CardsData) -> None:
    frame = metric_frame(data, METRIC_BY_ID["P1"], "detected_only", detected_only=True)
    assert "at the catch keyframe only" in frame.notes["detected_only_definition"]
    assert "T4-c" in frame.notes["detected_only_definition"]
