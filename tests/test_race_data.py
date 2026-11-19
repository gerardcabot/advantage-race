from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from advantage_race.closing_data import trajectories
from advantage_race.closing_report import concatenate
from advantage_race.episodes import CENSORED
from advantage_race.race_data import (
    BACKCOURT,
    CAUSES,
    COMMIT,
    NONE,
    PREREGISTERED_LAG,
    RECOVERED,
    anticipation_lag,
    carry_forward,
    catch_table,
    checked_lag,
    first_event_rows,
    fold_horizon,
    horizon,
    keyframes,
    lagged_source,
    person_period,
    recode,
    time_zero_table,
)
from advantage_race.race_model import MODEL_B, OUTSIDE_LEVELS, build_design, group_codes, missing_code, unseen_code
from advantage_race.race_simulation import fold_setup
from tests.race_fixtures import synthetic_games


@pytest.fixture(scope="module")
def tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    return concatenate(synthetic_games(3, 40, 2))


def rows_frame(gaps: list[list[float]], causes: list[str]) -> pd.DataFrame:
    records = []
    for index, (path, cause) in enumerate(zip(gaps, causes, strict=True)):
        for row, gap in enumerate(path):
            records.append(
                {
                    "episode_id": f"c{index}",
                    "game_id": 1,
                    "row": row,
                    "time_s": 0.1 * row,
                    "gap": gap,
                    "cause": cause if row == len(path) - 1 else NONE,
                }
            )
    return pd.DataFrame(records)


def test_person_period_keeps_one_event_per_catch_on_its_last_row(tables: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    episodes, panel = tables
    rows = person_period(episodes, panel)
    for _, catch in rows.groupby("episode_id"):
        assert catch["row"].tolist() == list(range(len(catch)))
        assert catch["cause"].iloc[:-1].eq(NONE).all()
        assert catch["cause"].iloc[-1] in (*CAUSES, CENSORED)
    decided = episodes.set_index("episode_id")["decided_before_catch"]
    assert not decided.reindex(rows["episode_id"].unique()).any()


def test_person_period_is_step_4s_risk_set(tables: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    episodes, panel = tables
    rows = person_period(episodes, panel)
    step_4 = trajectories(episodes, panel).sort_values(["episode_id", "row"]).reset_index(drop=True)
    assert len(rows) == len(step_4)
    assert np.array_equal(rows["row"].to_numpy(), step_4["row"].to_numpy())
    assert np.allclose(rows["gap"].to_numpy(), step_4["gap"].to_numpy(), equal_nan=True)
    assert np.array_equal(rows["cause"].isin(CAUSES).to_numpy(), step_4["event"].to_numpy())


def test_defender_and_receiver_parts_sum_to_the_closing_speed(tables: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    rows = person_period(*tables)
    finite = rows["approach_speed"].notna()
    total = rows.loc[finite, "defender_part"] + rows.loc[finite, "receiver_part"]
    assert np.allclose(total, rows.loc[finite, "approach_speed"], atol=1e-9)


def test_carry_forward_fills_from_earlier_rows_only() -> None:
    rows = pd.DataFrame(
        {
            "episode_id": ["a"] * 4 + ["b"] * 2,
            "row": [0, 1, 2, 3, 0, 1],
            "gap": [np.nan, 2.0, np.nan, 4.0, np.nan, 5.0],
        }
    )
    filled = carry_forward(rows, ("gap",))
    assert np.isnan(filled.loc[0, "gap"])
    assert filled["gap"].tolist()[1:4] == [2.0, 2.0, 4.0]
    assert np.isnan(filled.loc[4, "gap"])


def test_recovery_needs_the_next_gap_at_or_below_the_threshold_and_every_earlier_gap_above() -> None:
    rows = rows_frame([[8.0, 7.0, 3.0, 2.0, 1.0], [8.0, 6.0, 5.0], [3.0, 5.0], [8.0, 7.0]], ["shoot", "pass", "dribble", "pass"])
    open_rows, contested = first_event_rows(rows, 4.0)
    first = open_rows[open_rows["episode_id"].eq("c0")]
    assert first["row"].tolist() == [0, 1]
    assert first["cause"].tolist() == [NONE, RECOVERED]
    after = contested[contested["episode_id"].eq("c0")]
    assert after["row"].tolist() == [2, 3, 4]
    assert after["entry_row"].unique().tolist() == [2]
    assert after["contested_from_catch"].unique().tolist() == [0.0]
    assert after["cause"].iloc[-1] == "shoot"
    assert open_rows[open_rows["episode_id"].eq("c1")]["cause"].tolist() == [NONE, NONE, "pass"]
    start = contested[contested["episode_id"].eq("c2")]
    assert start["row"].tolist() == [0, 1] and start["contested_from_catch"].unique().tolist() == [1.0]
    assert "c2" not in set(open_rows["episode_id"])


def test_a_decision_wins_over_a_recovery_seen_at_the_end_of_its_interval() -> None:
    recovered_first = rows_frame([[8.0, 7.0, 1.0]], ["pass"])
    open_rows, contested = first_event_rows(recovered_first, 4.0)
    assert open_rows["cause"].tolist() == [NONE, RECOVERED]
    assert contested["row"].tolist() == [2] and contested["cause"].tolist() == ["pass"]
    decided = rows_frame([[8.0, 7.0]], ["pass"])
    decided_open, decided_contested = first_event_rows(decided, 4.0)
    assert decided_open["cause"].tolist() == [NONE, "pass"]
    assert decided_contested.empty


def test_recovered_rows_never_carry_a_decision() -> None:
    rows = rows_frame([[8.0, 3.0]], ["pass"])
    open_rows, contested = first_event_rows(rows, 4.0)
    assert open_rows["cause"].tolist() == [RECOVERED]
    assert contested["cause"].tolist() == ["pass"]


def test_lagged_terms_come_from_lag_rows_earlier_or_row_zero() -> None:
    row = np.array([0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7])
    episode = np.array(["a"] * 4 + ["b"] * 8)
    source = lagged_source(row, episode, 6)
    assert source[:4].tolist() == [0, 0, 0, 0]
    assert source[4:].tolist() == [4, 4, 4, 4, 4, 4, 4, 5]


def test_lagged_terms_refuse_delayed_entry_instead_of_reading_another_catch() -> None:
    row = np.array([0, 1, 2, 3, 4, 5, 6])
    episode = np.array(["a"] * 3 + ["b"] * 4)
    with pytest.raises(ValueError, match="start at row 0"):
        lagged_source(row, episode, 2)
    with pytest.raises(ValueError, match="consecutive"):
        lagged_source(np.array([0, 2, 3]), np.array(["a"] * 3), 2)


def test_time_zero_holds_every_catch_and_its_decision_at_or_before_the_catch(tables: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    episodes, panel = tables
    table = time_zero_table(episodes, panel)
    assert len(table) == len(episodes)
    decided = episodes.set_index("episode_id")["decided_before_catch"].reindex(table["episode_id"]).to_numpy()
    assert (table["cause"].to_numpy()[~decided] == NONE).all()
    assert np.isin(table["cause"].to_numpy()[decided], CAUSES).all()
    commit = time_zero_table(episodes, panel, COMMIT)
    assert commit["cause"].ne(NONE).sum() >= table["cause"].ne(NONE).sum()


def test_row_zero_decisions_move_to_the_time_zero_class(tables: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    episodes, panel = tables
    rows = person_period(episodes, panel)
    moved = time_zero_table(episodes, panel, rows=rows)
    row_zero = rows[rows["row"].eq(0) & rows["cause"].isin(CAUSES)]
    assert moved.set_index("episode_id").loc[row_zero["episode_id"], "cause"].tolist() == row_zero["cause"].tolist()


def test_recoding_variants_change_only_the_last_row(tables: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    episodes, panel = tables
    rows = person_period(episodes, panel)
    as_other = recode(rows, episodes, "censored_as_other")
    assert not as_other["cause"].eq(CENSORED).any()
    touch = recode(rows, episodes, "touch_end_censored")
    changed = touch["cause"].ne(rows["cause"])
    assert rows.loc[changed, "cause"].eq("other").all()
    assert touch.loc[changed, "cause"].eq(CENSORED).all()


def test_horizon_is_the_last_row_with_every_cause_at_or_beyond_it_in_every_training_fold() -> None:
    rows = pd.DataFrame(
        {
            "episode_id": ["a", "b", "c", "d"],
            "game_id": [1, 1, 2, 2],
            "row": [9, 5, 7, 3],
            "cause": ["shoot", "pass", "shoot", "pass"],
        }
    )
    assert horizon(rows, ("shoot", "pass")) == 5
    assert fold_horizon(rows, ("shoot", "pass")) == 3


def test_anticipation_lag_reproduces_d29(tables: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    episodes, _ = tables
    assert anticipation_lag(episodes, 0.1) == PREREGISTERED_LAG
    assert checked_lag(episodes, 0.1) == PREREGISTERED_LAG
    assert keyframes(np.array([0.56, 0.5, 0.30000000000000004]), 0.1).tolist() == [6, 5, 3]


def test_lag_check_refuses_a_lag_that_differs_from_the_preregistered_one(tables: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    episodes, _ = tables
    shifted = episodes.assign(commit_duration_s=episodes["commit_duration_s"] - 0.5)
    with pytest.raises(ValueError, match="pre-registered"):
        checked_lag(shifted, 0.1)


def test_backcourt_maps_to_the_population_mean_zone_slot_in_both_engines(tables: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    episodes, panel = tables
    rows = person_period(episodes, panel)
    table = catch_table(episodes, rows)
    moved = table["episode_id"].iloc[0]
    table.loc[table["episode_id"].eq(moved), "zone"] = BACKCOURT
    scaling, levels, causes, n_rows = fold_setup(rows, table, CAUSES, 0.1)
    assert BACKCOURT not in levels["zone"]
    assert group_codes([BACKCOURT], levels["zone"], OUTSIDE_LEVELS["zone"]).tolist() == [missing_code(levels, "zone")]
    assert group_codes(["new zone"], levels["zone"], OUTSIDE_LEVELS["zone"]).tolist() == [unseen_code(levels, "zone")]
    design = build_design(rows, table, MODEL_B, scaling, levels, causes, n_rows, 0.1)
    codes = design.groups["zone"][design.episode == list(design.episode_ids).index(str(moved))]
    assert (codes == missing_code(levels, "zone")).all()
    assert (design.groups["zone"] != unseen_code(levels, "zone")).all()


def test_catch_table_adds_the_log_gap_shot_clock_and_defender_part(tables: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    episodes, panel = tables
    rows = person_period(episodes, panel)
    table = catch_table(episodes, rows)
    first = rows[rows["row"].eq(0)].set_index("episode_id").loc[table["episode_id"]]
    assert np.allclose(table["log1p_first_gap"], np.log1p(first["gap"]))
    assert np.allclose(table["defender_part_at_catch"], first["defender_part"], equal_nan=True)
    assert table["shot_clock_missing"].eq(table["shot_clock"].isna().astype(float)).all()
