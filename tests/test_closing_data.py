from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from advantage_race.closing_data import (
    ASSIGNED_AT_CATCH,
    CLOSEST,
    COVARIATES,
    FRANKS,
    NO_PRECEDING_ACTION,
    ClosingDataError,
    episode_table,
    fit_standardisation,
    gap_definition_evidence,
    live_ball_rows,
    naive_pooled_curve,
    pattern_mixture_table,
    preceding_action,
    to_arrays,
    trajectories,
)
from advantage_race.episodes import CENSORED, PRECEDING_FAMILIES

STEP_S = 0.1
DEFENDERS = (201, 202, 203)


def episodes_frame() -> pd.DataFrame:
    rows = []
    for episode_id, game_id, assigned, region in (("e1", 1, 202, "key"), ("e2", 2, None, "far")):
        row: dict[str, object] = {
            "episode_id": episode_id,
            "gameId": game_id,
            "receiverId": 101,
            "assigned_defenderId": assigned,
            "catch_region": region,
            "pass_flight_s": 0.5 if episode_id == "e1" else 1.0,
            "pass_distance_tracking": 15.0 if episode_id == "e1" else 25.0,
            "pass_ball_z_max": 6.0,
            "pass_inbounds": False,
            "passer_drove": episode_id == "e2",
            "risk": "shoot" if episode_id == "e1" else CENSORED,
        }
        for family in PRECEDING_FAMILIES:
            row[f"{family}_seconds_before"] = np.nan
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.loc[0, "picks_seconds_before"] = 1.6
    frame.loc[0, "handoffs_seconds_before"] = 0.4
    return frame


def panel_frame() -> pd.DataFrame:
    rows = []
    layout = {"e1": (3, "shoot"), "e2": (2, CENSORED)}
    for episode_id, (n_knots, outcome) in layout.items():
        for knot in range(1, n_knots + 2):
            at_risk = knot <= n_knots
            for position, defender in enumerate(DEFENDERS):
                distance = 4.0 + position * 3.0 - 0.5 * knot
                if defender == 202 and knot == 2:
                    distance = 1.0
                rows.append(
                    {
                        "episode_id": episode_id,
                        "knot": knot,
                        "t_start": -0.04 + STEP_S * (knot - 1),
                        "primary_at_risk": at_risk,
                        "primary_event": outcome if knot == n_knots else None,
                        "defenderId": defender,
                        "distance": distance,
                        "distance_sigma": 0.3 + 0.1 * position,
                        "approach_speed": 1.0 + position + 10.0 * (knot - 1),
                        "game_clock_stopped": False,
                        "franks_guard": 1.0 if defender in (202, 203) else 0.0,
                        "franks_residual": 2.0 if defender == 202 else 1.0,
                    }
                )
    panel = pd.DataFrame(rows)
    closest = panel.groupby(["episode_id", "knot"])["distance"].transform("min")
    panel["closest"] = panel["distance"].eq(closest)
    return panel


def test_closest_gap_follows_the_nearest_defender_over_at_risk_rows_only() -> None:
    rows = trajectories(episodes_frame(), panel_frame(), CLOSEST)
    first = rows[rows["episode_id"] == "e1"]
    assert first["row"].tolist() == [0, 1, 2]
    assert first["time_s"].to_numpy() == pytest.approx([0.0, 0.1, 0.2])
    assert first["defenderId"].tolist() == [201, 202, 201]
    assert first["event"].tolist() == [False, False, True]


def test_censored_episode_has_no_event() -> None:
    rows = trajectories(episodes_frame(), panel_frame(), CLOSEST)
    assert not rows.loc[rows["episode_id"] == "e2", "event"].any()


def test_assigned_gap_keeps_the_identity_at_catch_and_drops_episodes_without_one() -> None:
    rows = trajectories(episodes_frame(), panel_frame(), ASSIGNED_AT_CATCH)
    first = rows[rows["episode_id"] == "e1"]
    assert first["defenderId"].tolist() == [202, 202, 202]
    assert rows.loc[rows["episode_id"] == "e2", "gap"].isna().all()


def test_franks_gap_takes_the_guard_with_the_smallest_residual() -> None:
    rows = trajectories(episodes_frame(), panel_frame(), FRANKS)
    assert set(rows["defenderId"]) == {203}


def test_unknown_gap_definition_raises() -> None:
    with pytest.raises(ClosingDataError):
        trajectories(episodes_frame(), panel_frame(), "nearest")


def test_preceding_action_is_the_most_recent_family_or_none() -> None:
    labels = preceding_action(episodes_frame())
    assert labels.tolist() == ["handoffs", NO_PRECEDING_ACTION]


def test_arrays_hold_each_episode_as_a_prefix_with_standardised_covariates() -> None:
    episodes = episodes_frame()
    rows = trajectories(episodes, panel_frame(), CLOSEST)
    table = episode_table(episodes, rows)
    arrays = to_arrays(table, rows, fit_standardisation(table))
    assert arrays.gap.shape == (2, 3)
    assert arrays.at_risk.tolist() == [[True, True, True], [True, True, False]]
    assert arrays.observed.tolist() == arrays.at_risk.tolist()
    assert arrays.event.sum() == 1
    assert arrays.step_s == pytest.approx(STEP_S)
    assert arrays.covariates.shape == (2, len(COVARIATES))
    continuous = arrays.covariates[:, 1]
    assert continuous.mean() == pytest.approx(0.0)
    assert table["first_gap"].tolist() == pytest.approx([3.5, 3.5])


def test_unseen_levels_get_the_extra_slot() -> None:
    episodes = episodes_frame()
    rows = trajectories(episodes, panel_frame(), CLOSEST)
    table = episode_table(episodes, rows)
    training = table.iloc[:1]
    levels = {
        "game": tuple(training["game_id"]),
        "zone": tuple(training["zone"]),
        "preceding": tuple(training["preceding_action"]),
        "receiver": tuple(training["receiverId"]),
        "defender": tuple(training["defenderId"]),
    }
    arrays = to_arrays(table, rows, fit_standardisation(training), levels)
    assert arrays.game.tolist() == [0, 1]
    assert arrays.zone.tolist() == [0, 1]


def test_gap_evidence_reports_coverage_and_identity_changes() -> None:
    evidence = gap_definition_evidence(episodes_frame(), panel_frame())
    assert evidence["closest_knot_coverage"] == pytest.approx(1.0)
    assert evidence["assigned_at_catch_knot_coverage"] == pytest.approx(3 / 5)
    assert evidence["closest_identity_unchanged_share"] == pytest.approx(0.5)
    assert evidence["closest_at_end_is_assigned_at_catch_share"] == pytest.approx(0.0)
    assert evidence["assigned_at_catch_missing_share"] == pytest.approx(0.5)


def test_naive_curve_and_pattern_mixture_average_changes_from_the_first_row() -> None:
    rows = trajectories(episodes_frame(), panel_frame(), CLOSEST)
    curve = naive_pooled_curve(rows)
    assert curve.iloc[0] == pytest.approx(0.0)
    table = pattern_mixture_table(rows, 2)
    assert table.shape[1] == 2
    assert np.allclose(table.iloc[0].to_numpy(), 0.0)


def test_dead_ball_after_live_play_censors_the_episode_at_the_stop() -> None:
    panel = panel_frame()
    panel.loc[(panel["episode_id"] == "e1") & (panel["knot"] >= 3), "game_clock_stopped"] = True
    rows = trajectories(episodes_frame(), panel, CLOSEST)
    first = rows[rows["episode_id"] == "e1"]
    assert first["row"].tolist() == [0, 1]
    assert not first["event"].any()
    assert first["dead_ball_censored"].all()
    assert not rows.loc[rows["episode_id"] == "e2", "dead_ball_censored"].any()


def test_clock_still_stopped_at_the_catch_of_a_throw_in_is_not_a_dead_ball() -> None:
    panel = panel_frame()
    panel.loc[(panel["episode_id"] == "e1") & (panel["knot"] == 1), "game_clock_stopped"] = True
    rows = trajectories(episodes_frame(), panel, CLOSEST)
    first = rows[rows["episode_id"] == "e1"]
    assert first["row"].tolist() == [0, 1, 2]
    assert first["event"].tolist() == [False, False, True]
    assert not first["dead_ball_censored"].any()


def test_live_ball_rows_keep_episodes_whose_clock_never_runs() -> None:
    rows = pd.DataFrame({"episode_id": ["a", "a"], "knot": [1, 2], "game_clock_stopped": [True, True], "primary_event": [None, "shoot"]})
    live = live_ball_rows(rows, "primary_event")
    assert live["primary_event"].isna().tolist() == [True, False]
    assert live["primary_event"].iloc[1] == "shoot"
    assert not live["dead_ball_censored"].any()


def test_approach_speed_at_catch_is_read_from_the_first_row_not_after_the_catch() -> None:
    episodes = episodes_frame()
    rows = trajectories(episodes, panel_frame(), CLOSEST)
    table = episode_table(episodes, rows).set_index("episode_id")
    first = rows[rows["row"].eq(0)].set_index("episode_id")["approach_speed"]
    later = rows[rows["row"].eq(1)].set_index("episode_id")["approach_speed"]
    assert (table["approach_speed_at_catch"] == first).all()
    assert (table["approach_speed_at_catch"] != later).all()


def test_missing_level_maps_to_the_zero_effect_slot_not_the_unseen_level() -> None:
    episodes = episodes_frame()
    rows = trajectories(episodes, panel_frame(), CLOSEST)
    table = episode_table(episodes, rows)
    table.loc[1, "defenderId"] = np.nan
    arrays = to_arrays(table, rows, fit_standardisation(table))
    levels = arrays.levels["defender"]
    assert arrays.defender.tolist() == [levels.index(table.loc[0, "defenderId"]), len(levels) + 1]
