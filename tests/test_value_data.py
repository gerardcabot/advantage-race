from __future__ import annotations

import numpy as np
import pandas as pd

from advantage_race import value_data
from tests.value_fixtures import season_rows, shot

DRIVE_COLUMNS = (
    "games_played",
    "total_drives",
    "made_baskets",
    "assists",
    "fouls",
    "points",
    "ft_mades_in_drive",
    "category_closeout_count",
    "category_pick_count",
    "end_type_turnover_count",
    "end_type_kickout_count",
)


def traded_player_rows() -> pd.DataFrame:
    return season_rows(
        [
            {"player_id": 1, "team_name": "A", "games_played": 10, "uncontested_three_attempts": 4, "uncontested_three_mades": 2},
            {"player_id": 1, "team_name": "B", "games_played": 12, "uncontested_three_attempts": 6, "uncontested_three_mades": 3},
            {"player_id": 1, "team_name": "total", "games_played": 22, "uncontested_three_attempts": 10, "uncontested_three_mades": 5},
            {"player_id": 2, "team_name": "A", "games_played": 30, "uncontested_three_attempts": 7, "contested_three_attempts": 9},
        ]
    )


def test_a_total_row_never_enters_a_sum_and_a_traded_player_counts_once() -> None:
    rows = traded_player_rows()
    totals = value_data.season_totals(rows)
    assert totals.loc[1, "uncontested_three_attempts"] == 10 and totals.loc[1, "uncontested_three_mades"] == 5
    assert totals.loc[1, "games_played"] == 22 and len(totals) == 2
    assert totals["uncontested_three_attempts"].sum() == 17
    assert value_data.total_row_check(rows) == {"rows": 4, "total_rows": 1, "total_rows_equal_to_team_sums": 1}


def test_total_rows_are_dropped_in_each_of_the_three_files() -> None:
    for columns in (("games_played", "total_drives"), ("games_played", "handler_total_picks"), ("games_played", "attempts")):
        rows = season_rows(
            [
                {"player_id": 5, "team_name": "A", columns[1]: 3},
                {"player_id": 5, "team_name": "B", columns[1]: 4},
                {"player_id": 5, "team_name": "total", columns[1]: 7},
            ],
            columns,
        )
        assert value_data.season_totals(rows).loc[5, columns[1]] == 7


def test_a_total_row_that_differs_from_the_team_rows_is_counted_by_the_check() -> None:
    rows = traded_player_rows()
    rows.loc[rows["team_name"] == "total", "uncontested_three_attempts"] = 11
    assert value_data.total_row_check(rows)["total_rows_equal_to_team_sums"] == 0


def test_aliases_merge_a_player_before_the_sum(tmp_path) -> None:
    path = tmp_path / "season.csv"
    season_rows(
        [
            {"player_id": 7, "team_name": "A", "contested_three_attempts": 2},
            {"player_id": 8, "team_name": "A", "contested_three_attempts": 3},
        ]
    ).to_csv(path, index=False)
    rows = value_data.read_season_rows(path, {8: 7})
    assert value_data.season_totals(rows)["contested_three_attempts"].to_dict() == {7: 5}


def test_rates_and_identifiers_are_not_count_columns() -> None:
    columns = value_data.count_columns(traded_player_rows())
    assert "avg_attempts_distance" not in columns and "team_id" not in columns and "games_played" in columns


def test_the_subtraction_is_exact_follows_the_box_score_convention_and_ignores_null_labels() -> None:
    season = value_data.season_totals(
        season_rows(
            [
                {
                    "player_id": 1,
                    "team_name": "A",
                    "games_played": 20,
                    "uncontested_three_attempts": 10,
                    "uncontested_three_mades": 4,
                    "contested_three_attempts": 20,
                    "contested_three_mades": 6,
                }
            ]
        )
    )
    shots = pd.DataFrame(
        [
            shot("a", 1, False, True),
            shot("b", 1, False, False),
            shot("c", 1, True, True),
            shot("d", 1, None, True),
            shot("e", 1, True, False, fouled=True),
            shot("f", 1, True, True, fouled=True),
            shot("g", 1, True, True, three=False),
        ]
    )
    table = value_data.label_cells(season, shots, "three")
    assert table.dropped == {}
    assert table.cells.loc[1].to_dict() == {"n_1": 8, "y_1": 3, "n_0": 18, "y_0": 4}


def test_a_failing_player_is_dropped_and_listed_never_clipped() -> None:
    season = value_data.season_totals(
        season_rows(
            [
                {"player_id": 1, "team_name": "A", "games_played": 9, "uncontested_three_attempts": 1, "contested_three_attempts": 5},
                {"player_id": 2, "team_name": "A", "games_played": 9, "uncontested_three_attempts": 3, "contested_three_attempts": 5},
                {"player_id": 3, "team_name": "A", "games_played": 1, "uncontested_three_attempts": 3, "contested_three_attempts": 5},
            ]
        )
    )
    shots = pd.DataFrame([shot("a", 1, False, False), shot("b", 1, False, False), shot("c", 2, False, False)])
    table = value_data.label_cells(season, shots, "three", appearances=pd.Series({3: 2}))
    assert set(table.dropped) == {1, 3} and list(table.cells.index) == [2]
    assert (table.cells.to_numpy() >= 0).all()


def test_catch_and_shoot_cells_put_true_in_the_catch_and_shoot_cell_and_null_in_neither() -> None:
    season = value_data.season_totals(
        season_rows(
            [
                {
                    "player_id": 1,
                    "team_name": "A",
                    "games_played": 5,
                    "cns_three_attempts": 10,
                    "cns_three_mades": 5,
                    "od_three_attempts": 6,
                    "od_three_mades": 2,
                }
            ]
        )
    )
    shots = pd.DataFrame(
        [
            shot("a", 1, True, True, catch_and_shoot=True),
            shot("b", 1, True, False, catch_and_shoot=False),
            shot("c", 1, True, True, catch_and_shoot=None),
        ]
    )
    cells = value_data.catch_and_shoot_cells(season, shots).cells.loc[1]
    assert cells.to_dict() == {"n_1": 9, "y_1": 4, "n_0": 5, "y_0": 2}


def test_player_folds_are_deterministic_and_follow_the_integer_id_rank() -> None:
    folds = value_data.player_folds([30, 4, 100, 21, 5, 6, 7, 8, 9, 10, 11, 12])
    assert folds.loc[4] == 0 and folds.loc[5] == 1 and folds.loc[100] == 1 and folds.loc[30] == 0
    assert folds.equals(value_data.player_folds([12, 11, 10, 9, 8, 7, 6, 5, 21, 100, 4, 30]))


def test_only_the_declared_tags_make_a_scoring_drive_and_points_follow_the_tags() -> None:
    drives = pd.DataFrame(
        {
            "gameId": 1,
            "chanceId": ["c1", "c1", "c2", "c3", "c4", "c5"],
            "ballhandlerId": [1, 1, 2, 2, 3, 3],
            "category": ["closeout", "pick", "pick", "iso", "pick", "pick"],
            "bhrOutcomes": [["FGM"], ["FGM", "FGM3"], ["AST3"], ["AST", "ASTF"], ["AST0", "FOUL"], ["FOUL", "FOU_O"]],
        }
    )
    chances = pd.DataFrame(
        {
            "gameId": 1,
            "id": ["c1", "c2", "c3", "c4", "c5"],
            "possessionId": ["p1", "p1", "p2", "p3", "p4"],
            "startFrame": [1, 2, 3, 4, 5],
            "ptsScored": [5, 3, 0, 1, 0],
        }
    )
    free_throws = pd.DataFrame(
        {"gameId": [1, 1], "chanceId": ["c4", "c4"], "shooterId": [3, 9], "outcome": [True, True], "shotId": [None, None]}
    )
    table = value_data.drive_table(drives, chances, free_throws)
    assert table["scoring_primary"].tolist() == [True, True, True, False, False, False]
    assert table["scoring_s1"].tolist() == [True, True, True, True, False, False]
    assert table["scoring_s2"].tolist() == [True, True, True, True, False, False]
    assert table["fouled"].tolist() == [False, False, False, False, True, False]
    assert table["field_points"].tolist() == [2, 3, 3, 0, 0, 0]
    assert table["direct_points"].tolist() == [2, 3, 3, 0, 1, 0]
    assert table["chance_points"].tolist() == [5, 5, 3, 0, 1, 0]
    assert table["possession_points"].tolist() == [8, 8, 3, 0, 1, 0]
    assert table["closeout_origin"].tolist() == [True, False, False, False, False, False]


def test_a_possession_of_two_chances_gives_the_first_chance_the_later_points() -> None:
    chances = pd.DataFrame(
        {
            "gameId": 1,
            "id": ["foul", "basket", "alone"],
            "possessionId": ["p", "p", "q"],
            "startFrame": [10, 20, 30],
            "ptsScored": [0, 2, 3],
        }
    )
    horizons = value_data.chance_horizons(chances)
    assert horizons.loc[(1, "foul"), "chance_points"] == 0 and horizons.loc[(1, "foul"), "possession_points"] == 2
    assert not horizons.loc[(1, "foul"), "last_chance"] and horizons.loc[(1, "basket"), "last_chance"]
    assert horizons.loc[(1, "alone"), "chance_points"] == horizons.loc[(1, "alone"), "possession_points"] == 3


def drive_season(records: list[dict[str, object]]) -> pd.DataFrame:
    return value_data.season_totals(season_rows(records, DRIVE_COLUMNS))


def test_drive_totals_subtract_the_ten_games_with_one_scoring_definition() -> None:
    season = drive_season(
        [
            {
                "player_id": 1,
                "team_name": "A",
                "games_played": 20,
                "total_drives": 10,
                "made_baskets": 3,
                "assists": 2,
                "fouls": 2,
                "points": 11,
                "ft_mades_in_drive": 3,
                "category_closeout_count": 4,
            }
        ]
    )
    drives = pd.DataFrame(
        {
            "gameId": 1,
            "chanceId": ["c1", "c2", "c2"],
            "ballhandlerId": 1,
            "scoring_primary": [True, False, False],
            "scoring_s1": [True, True, False],
            "scoring_s2": [True, True, True],
            "fouled": [False, True, False],
            "field_points": [2, 0, 0],
            "own_free_throws": [0, 2, 2],
            "closeout_origin": [True, False, False],
        }
    )
    primary = value_data.drive_totals(season, drives).cells.loc[1]
    assert primary[["n", "s", "fouls", "points", "ft_mades", "closeout"]].tolist() == [7, 4, 1, 9, 1, 3]
    assert value_data.drive_totals(season, drives, "s1").cells.loc[1, "s"] == 3
    assert value_data.drive_totals(season, drives, "s2").cells.loc[1, "s"] == 2


def test_a_driver_whose_counts_go_negative_is_dropped_and_listed() -> None:
    season = drive_season([{"player_id": 1, "team_name": "A", "games_played": 20, "total_drives": 1, "made_baskets": 0, "assists": 0}])
    drives = pd.DataFrame(
        {
            "gameId": 1,
            "chanceId": ["c1", "c2"],
            "ballhandlerId": 1,
            "scoring_primary": [True, False],
            "scoring_s1": [True, False],
            "scoring_s2": [True, False],
            "fouled": False,
            "field_points": [2, 0],
            "own_free_throws": 0,
            "closeout_origin": False,
        }
    )
    table = value_data.drive_totals(season, drives)
    assert list(table.dropped) == [1] and table.cells.empty


def episodes_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "episode_id": ["e1", "e2", "e3"],
            "gameId": 1,
            "touchId": ["t1", "t2", "t3"],
            "passId": ["p0", "p1", "p9"],
            "risk": ["pass", "pass", "shoot"],
            "chanceId": ["c1", "c1", "c1"],
            "possessionId": ["q", "q", "q"],
            "receiverId": [1, 2, 3],
            "shot_clock": [12.0, np.nan, 3.0],
            "chance_points_after_catch": [0.0, 0.0, 0.0],
            "possession_points_after_catch": [2.0, 2.0, 2.0],
            "closest_distance": [4.0, 6.0, 8.0],
            "catch_hoop_distance": [20.0, 22.0, 24.0],
            "shotId": [None, None, "s1"],
        }
    )


def test_a_pass_without_a_next_catch_episode_gets_the_indicator_and_not_a_zero_gap() -> None:
    passes = pd.DataFrame({"gameId": 1, "id": ["p1", "p2"], "touchId": ["t1", "t2"], "startFrame": [5, 9]})
    table = value_data.pass_table(episodes_frame(), passes)
    assert table["next_missing"].tolist() == [False, True]
    assert table.loc[0, "next_gap"] == 6.0 and table.loc[0, "next_hoop_distance"] == 22.0
    assert np.isnan(table.loc[1, "next_gap"])
    assert table["possession_points_after_catch"].tolist() == [2.0, 2.0] and table["chance_points_after_catch"].tolist() == [0.0, 0.0]


def test_later_points_exclude_the_shots_own_free_throws_placed_in_another_chance() -> None:
    shots = pd.DataFrame(
        {"id": ["s1"], "three": [True], "outcome": [False], "fouled": [True], "gap": [5.0], "chanceId": ["c1"], "possessionId": ["q"]}
    )
    chances = pd.DataFrame({"gameId": 1, "id": ["c1", "c2"], "possessionId": ["q", "q"], "startFrame": [1, 2], "ptsScored": [0, 2]})
    free_throws = pd.DataFrame(
        {
            "gameId": 1,
            "shotId": ["s1", "s1", "s1"],
            "chanceId": ["c2", "c1", "c2"],
            "possessionId": ["q", "q", "q"],
            "outcome": [True, True, False],
        }
    )
    table = value_data.shot_episode_table(episodes_frame(), shots, free_throws, chances)
    assert len(table) == 1 and bool(table.loc[0, "continuing"])
    assert table.loc[0, "own_free_throws_elsewhere"] == 1.0 and table.loc[0, "later_points"] == 1.0


def test_a_made_free_throw_in_another_possession_is_not_moved_out_of_the_later_points() -> None:
    shots = pd.DataFrame(
        {"id": ["s1"], "three": [True], "outcome": [False], "fouled": [True], "gap": [5.0], "chanceId": ["c1"], "possessionId": ["q"]}
    )
    chances = pd.DataFrame({"gameId": 1, "id": ["c1", "c2"], "possessionId": ["q", "q"], "startFrame": [1, 2], "ptsScored": [0, 2]})
    free_throws = pd.DataFrame(
        {
            "gameId": 1,
            "shotId": ["s1", "s1", "s1"],
            "chanceId": ["c2", "c3", "c3"],
            "possessionId": ["q", "z", "z"],
            "outcome": [True, True, True],
        }
    )
    table = value_data.shot_episode_table(episodes_frame(), shots, free_throws, chances)
    assert table.loc[0, "own_free_throws_elsewhere"] == 1.0 and table.loc[0, "later_points"] == 1.0


def test_as_many_season_games_as_ten_game_appearances_is_not_a_failure_and_one_fewer_is() -> None:
    season = value_data.season_totals(
        season_rows(
            [
                {"player_id": 2, "team_name": "A", "games_played": 2, "uncontested_three_attempts": 3, "contested_three_attempts": 5},
                {"player_id": 3, "team_name": "A", "games_played": 1, "uncontested_three_attempts": 3, "contested_three_attempts": 5},
            ]
        )
    )
    shots = pd.DataFrame([shot("c", 2, False, False)])
    table = value_data.label_cells(season, shots, "three", appearances=pd.Series({2: 2, 3: 2}))
    assert list(table.cells.index) == [2]
    assert table.dropped == {3: ("season games played below the ten-game appearances",)}


def test_more_makes_than_attempts_after_the_subtraction_drops_the_player_with_its_reason() -> None:
    season = value_data.season_totals(
        season_rows(
            [
                {
                    "player_id": 1,
                    "team_name": "A",
                    "games_played": 9,
                    "uncontested_three_attempts": 4,
                    "contested_three_attempts": 2,
                    "contested_three_mades": 2,
                },
                {"player_id": 2, "team_name": "A", "games_played": 9, "uncontested_three_attempts": 3, "contested_three_attempts": 5},
            ]
        )
    )
    shots = pd.DataFrame([shot("a", 1, True, False)])
    table = value_data.label_cells(season, shots, "three")
    assert list(table.cells.index) == [2]
    assert table.dropped == {1: ("y_0 above n_0 after the subtraction",)}
