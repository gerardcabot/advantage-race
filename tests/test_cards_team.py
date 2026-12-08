from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from advantage_race import cards_team


def team_values() -> dict[str, pd.DataFrame]:
    rows = []
    for team, game, level in ((1, 10, 1.0), (1, 11, 3.0), (2, 10, 2.0), (3, 12, 5.0), (4, 12, 7.0)):
        for possession in range(30):
            for _ in range(2):
                rows.append({"team": team, "game": game, "possession": f"{team}|{game}|{possession}", "y": level + 0.1 * (possession % 3)})
    frame = pd.DataFrame(rows)
    return {"P1": frame, "P2": frame.assign(y=frame["y"] / 10)}


def test_possession_bootstrap_resamples_whole_possessions() -> None:
    frame = pd.DataFrame({"possession": ["a", "a", "b", "b"], "y": [1.0, 1.0, 3.0, 3.0]})
    result = cards_team.possession_bootstrap(frame, np.random.default_rng(1), 200)
    assert result["mean"] == pytest.approx(2.0)
    assert set(np.round(result["boot"], 6)) <= {1.0, 2.0, 3.0}


def test_team_game_intervals_use_only_that_team_game() -> None:
    rows, boots = cards_team.team_game_rows(team_values(), {1: "A"}, {(1, 10): 2}, np.random.default_rng(2), 200)
    assert len(rows) == 5
    first = next(row for row in rows if row["team"] == 1 and row["game"] == 10)
    low, high = first["metrics"]["P1"]["interval"]
    assert 1.0 <= low <= high <= 1.2
    assert first["opponent"] == 2
    assert first["label"] == cards_team.WITHIN_GAME_LABEL
    assert boots[(1, 10, "P1")].shape == (200,)


def test_two_game_teams_get_the_difference_of_their_games() -> None:
    rows, boots = cards_team.team_game_rows(team_values(), {}, {}, np.random.default_rng(3), 200)
    pairs = cards_team.two_game_differences(rows, boots)
    assert [item["team"] for item in pairs] == [1]
    assert pairs[0]["second_minus_first"]["P1"]["difference"] == pytest.approx(2.0)


def test_league_line_averages_every_team_game_with_a_game_cluster_bootstrap() -> None:
    rows, _ = cards_team.team_game_rows(team_values(), {}, {}, np.random.default_rng(4), 50)
    league = cards_team.league_line(rows, np.random.default_rng(5), 300)
    item = league["metrics"]["P1"]
    assert item["team_games"] == 5
    assert item["mean"] == pytest.approx(np.mean([row["metrics"]["P1"]["mean"] for row in rows]))
    assert item["interval"][0] < item["mean"] < item["interval"][1]


def test_team_summary_is_descriptive_only() -> None:
    summary = cards_team.team_summary(team_values(), {}, {}, np.random.default_rng(6), 20)
    assert summary["descriptive"] is True
    assert "ranking" in summary["not_done"]
    assert {row["team"] for row in summary["teams"]} == {1, 2, 3, 4}
