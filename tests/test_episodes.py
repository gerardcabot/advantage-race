from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from advantage_race.episodes import (
    AT_CATCH_COVARIATES,
    CATCH_APPROACH_END,
    CATCH_ROLLAND,
    CENSORED,
    DRIBBLE,
    END_TYPE_RISK,
    NON_TERMINAL_FOR_ACTION,
    OTHER,
    PANEL_COVARIATES,
    POST_HOC_PREFIX,
    RISKS,
    ROLLAND_CATCH_RADIUS_FT,
    TOUCH_END,
    Tracks,
    _earliest,
    _resolve,
    attribute_free_throws,
    build_game_episodes,
    catch_candidates,
    causal_state,
    contiguous_around,
    event_knot,
    fit_episode_parameters,
    handoff_setter_touches,
    knot_positions,
    preceding_actions,
    receiver_events,
    refine_drive_onset,
    refine_gather,
    refine_push,
    release_window_start,
    rolland_catch,
    score_before,
    team_points,
)
from tests.episode_fixtures import (
    CATCH_STAMP,
    DEFENDERS,
    DEPARTURE,
    FRAME_RATE,
    GATHER_FRAME,
    PASS_STAMP,
    RECEIVER,
    RECEIVER_XY,
    ROLLAND_CATCH,
    SHOT_FRAME,
    ball_track,
    synthetic_context,
    synthetic_frames,
    synthetic_players,
)


def test_catch_is_touch_starting_at_completed_pass_end_for_the_receiver() -> None:
    touches = pd.DataFrame(
        [
            {"id": "a", "startFrame": 100, "endFrame": 120, "playerId": 7},
            {"id": "b", "startFrame": 100, "endFrame": 120, "playerId": 8},
            {"id": "c", "startFrame": 300, "endFrame": 320, "playerId": 7},
        ]
    )
    passes = pd.DataFrame(
        {
            "id": ["p1", "p2", "p3"],
            "startFrame": [90, 280, 400],
            "endFrame": [100, 299, 410],
            "receiverId": [7, 7, 7],
            "passerId": [5, 5, 5],
            "touchId": ["x", "y", "z"],
            "distance": [10.0, 10.0, 10.0],
            "inbounds": [False] * 3,
            "backcourt": [False] * 3,
            "complete": [True, True, False],
        }
    )
    catches, unmatched = catch_candidates(touches, passes)
    assert catches["id"].tolist() == ["a"]
    assert unmatched["id"].tolist() == ["p2"]


def test_rolland_catch_is_the_first_entry_within_the_cited_radius() -> None:
    frames = np.arange(10, 30)
    distance = pd.Series(np.maximum(20.0 - 2.0 * (frames - 10), 0.5), index=frames)
    frame, source = rolland_catch(distance, 15.0)
    assert source == CATCH_ROLLAND
    assert distance[frame] <= ROLLAND_CATCH_RADIUS_FT < distance[frame - 1]


def test_rolland_catch_needs_the_ball_to_leave_the_radius_first() -> None:
    frames = np.arange(0, 12)
    values = np.array([1.0, 1.2, 2.5, 4.0, 3.0, 2.0, 1.5, 1.4, 1.3, 1.3, 1.3, 1.3])
    frame, source = rolland_catch(pd.Series(values, index=frames), 4.0)
    assert (frame, source) == (6.0, CATCH_ROLLAND)


def test_catch_falls_back_to_end_of_approach_when_radius_is_never_reached() -> None:
    frames = np.arange(0, 20)
    values = np.concatenate([np.linspace(12.0, 2.0, 11), [2.1, 2.3, 2.2, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9]])
    frame, source = rolland_catch(pd.Series(values, index=frames), 5.0)
    assert (frame, source) == (10.0, CATCH_APPROACH_END)


def test_catch_is_undefined_without_tracking() -> None:
    frame, source = rolland_catch(pd.Series(dtype=float), 5.0)
    assert np.isnan(frame) and source is None


def test_catch_search_stops_at_the_first_tracking_gap() -> None:
    distance = pd.Series([3.0, 9.0, 8.0, 7.0, 1.0], index=[2, 10, 11, 12, 400])
    assert contiguous_around(distance, 11).index.tolist() == [10, 11, 12]
    assert contiguous_around(distance, 50).empty
    frame, source = rolland_catch(contiguous_around(distance, 50), 50.0)
    assert np.isnan(frame) and source is None


def test_receiver_events_classify_documented_cases() -> None:
    touches = pd.DataFrame(
        [
            {"id": "t1", "playerId": 7, "chanceId": "c", "startFrame": 100, "endFrame": 200},
            {"id": "t2", "playerId": 7, "chanceId": "c", "startFrame": 210, "endFrame": 300},
            {"id": "t3", "playerId": 7, "chanceId": "c", "startFrame": 310, "endFrame": 400},
        ]
    )
    events = {
        "shots": pd.DataFrame({"id": ["s1"], "touchId": ["t1"], "chanceId": ["c"], "startFrame": [150]}),
        "passes": pd.DataFrame({"id": ["p1"], "touchId": ["t2"], "chanceId": ["c"], "startFrame": [290]}),
        "dribbles": pd.DataFrame({"id": ["d2", "d1"], "touchId": ["t3", "t3"], "chanceId": ["c", "c"], "frame": [330, 320]}),
        "drives": pd.DataFrame({"id": ["far"], "touchId": ["t1"], "chanceId": ["other"], "startFrame": [90_000]}),
        "fouls": pd.DataFrame(
            {
                "id": ["f1", "f2"],
                "touchId": ["t2", "t3"],
                "chanceId": ["c", "c"],
                "frame": [260, 350],
                "shooting": [True, False],
                "fouledId": [7, 7],
                "foulerId": [9, 9],
            }
        ),
        "turnovers": pd.DataFrame({"id": ["to1", "to2"], "touchId": ["t2", "t3"], "chanceId": ["c", "c"], "frame": [295, 450]}),
    }
    table = receiver_events(["t1", "t2", "t3"], touches, events)
    found = {(row.touchId, row.end_type): row.stamp for row in table.itertuples()}
    assert found[("t1", "shot")] == 150
    assert found[("t2", "pass")] == 290
    assert found[("t2", "shooting_foul")] == 260
    assert ("t2", "turnover") not in found
    assert found[("t3", "dribble")] == 320
    assert found[("t3", "foul_drawn")] == 350
    assert found[("t3", "turnover")] == 400
    assert ("t1", "drive") not in found


def test_handoff_is_a_decision_of_the_setter_touch() -> None:
    touches = pd.DataFrame(
        [
            {"id": "setter", "playerId": 7, "chanceId": "c", "startFrame": 100, "endFrame": 150},
            {"id": "taker", "playerId": 8, "chanceId": "c", "startFrame": 152, "endFrame": 200},
        ]
    )
    handoffs = pd.DataFrame({"id": ["h"], "touchId": ["taker"], "setterId": [7], "receiverId": [8], "frame": [155]})
    linked = handoff_setter_touches(handoffs, touches)
    assert linked["setter_touchId"].tolist() == ["setter"] and linked["handoff_touch_start"].tolist() == [152]
    table = receiver_events(["setter"], touches, {"handoffs": handoffs})
    assert table[["touchId", "end_type", "stamp"]].values.tolist() == [["setter", "handoff", 155.0]]
    assert END_TYPE_RISK["handoff"] == "pass"


def test_earliest_uses_priority_on_ties_and_skips_non_terminal_types() -> None:
    candidates = pd.DataFrame(
        {
            "touchId": ["t", "t", "t"],
            "end_type": ["dribble", "drive", "pass"],
            "frame": [100.0, 100.0, 140.0],
        }
    )
    assert _earliest(candidates, frozenset()).iloc[0]["end_type"] == "drive"
    only_dribble_then_pass = candidates[candidates["end_type"] != "drive"]
    assert _earliest(only_dribble_then_pass, frozenset()).iloc[0]["end_type"] == "dribble"
    assert _earliest(only_dribble_then_pass, NON_TERMINAL_FOR_ACTION).iloc[0]["end_type"] == "pass"


def test_every_end_type_maps_to_a_planned_risk_and_dribble_is_its_own_cause() -> None:
    assert set(END_TYPE_RISK.values()) <= set(RISKS)
    assert NON_TERMINAL_FOR_ACTION <= set(END_TYPE_RISK)
    assert END_TYPE_RISK["dribble"] == DRIBBLE
    assert END_TYPE_RISK[TOUCH_END] == OTHER


def test_resolution_of_touch_end_timeout_tracking_and_decided_before_catch() -> None:
    no_decision = _resolve(None, 200.0, 300.0, 100.0, [])
    assert (no_decision.risk, no_decision.end_type, no_decision.censor_reason) == (OTHER, TOUCH_END, None)
    timeout = _resolve(None, 200.0, 300.0, 100.0, ["TMO"])
    assert (timeout.risk, timeout.censor_reason) == (CENSORED, "timeout")
    drive = pd.Series({"end_type": "drive"})
    early = _resolve(drive, 100.0, 300.0, 100.0, [])
    assert early.decided_before_catch and early.risk == "drive"
    late = _resolve(drive, 400.0, 300.0, 100.0, [])
    assert (late.risk, late.end_frame, late.censor_reason) == (CENSORED, 300.0, "tracking_ended_before_decision")


def test_event_knot_is_the_interval_that_contains_the_decision() -> None:
    knots = np.array([57.5, 60.0, 62.5, 65.0])
    assert event_knot(knots, 58.0) == 1
    assert event_knot(knots, 60.0) == 1
    assert event_knot(knots, 61.0) == 2


def test_release_window_starts_after_the_last_earlier_event() -> None:
    events = pd.DataFrame({"touchId": ["t", "t", "u"], "stamp": [110.0, 130.0, 120.0]})
    assert release_window_start(events, "t", 100.0, 125.0) == 110.0
    assert release_window_start(events, "t", 100.0, 105.0) == 100.0


def test_scores_come_from_shots_and_free_throws() -> None:
    shots = pd.DataFrame(
        {
            "outcome": [True, True, False, True],
            "offTeamId": [1, 1, 1, 2],
            "three": [True, False, True, False],
            "startFrame": [10, 20, 30, 40],
        }
    )
    free_throws = pd.DataFrame({"outcome": [True, False, True], "offTeamId": [1, 1, 2], "frame": [15, 16, 50]})
    assert score_before(shots, free_throws, 1, 20) == 4
    assert score_before(shots, free_throws, 2, 60) == 3
    assert team_points(shots, free_throws, 1) == 6


def test_free_throw_on_an_opponent_chance_moves_to_its_own_team_chance() -> None:
    chances = pd.DataFrame(
        {
            "id": ["a1", "b1", "a2"],
            "possessionId": ["pa1", "pb1", "pa2"],
            "offTeamId": [1, 2, 1],
            "startFrame": [0, 100, 200],
        }
    )
    free_throws = pd.DataFrame(
        {"id": ["ft1", "ft2"], "chanceId": ["b1", "b1"], "possessionId": ["pb1", "pb1"], "offTeamId": [1, 2], "frame": [250, 150]}
    )
    attributed = attribute_free_throws(free_throws, chances).set_index("id")
    assert attributed.loc["ft1", ["chanceId", "possessionId"]].tolist() == ["a2", "pa2"]
    assert bool(attributed.loc["ft1", "chance_reattributed"])
    assert attributed.loc["ft2", "chanceId"] == "b1" and not bool(attributed.loc["ft2", "chance_reattributed"])


def test_push_and_gather_onsets_on_ball_height() -> None:
    frames = synthetic_frames()
    tracks = Tracks(synthetic_players(), frames)
    assert refine_gather(tracks, float(ROLLAND_CATCH), float(SHOT_FRAME)) == GATHER_FRAME
    push, bounce = 120, 126
    steps = np.clip(frames["frameIdx"].to_numpy(dtype=float) - push, 0, None)
    height = 4.0 - 0.08 * steps**2
    dribbling = Tracks(synthetic_players(), frames.assign(ball_z=height))
    assert refine_push(dribbling, 100.0, float(bounce), FRAME_RATE) == push


def test_drive_onset_at_the_catch_frame_is_detectable() -> None:
    players = synthetic_players()
    moving = players["playerId"] == RECEIVER
    frames = players.loc[moving, "frameIdx"].to_numpy(dtype=float)
    hoopward = np.clip(frames - ROLLAND_CATCH, 0, None) * 0.4
    players.loc[moving, "vx"] = -hoopward
    tracks = Tracks(players, synthetic_frames())
    context = synthetic_context()
    onset = refine_drive_onset(
        tracks, RECEIVER, float(ROLLAND_CATCH), float(ROLLAND_CATCH + 10), float(ROLLAND_CATCH + 40), context.hoop, 1.0
    )
    assert onset == ROLLAND_CATCH


def test_synthetic_game_end_to_end() -> None:
    result = build_game_episodes(synthetic_context())
    assert result.exclusions.empty
    episode = result.episodes.iloc[0]
    distance = np.hypot(*(ball_track()[ROLLAND_CATCH - 1 : ROLLAND_CATCH + 1] - np.array(RECEIVER_XY)).T)
    assert distance[1] <= ROLLAND_CATCH_RADIUS_FT < distance[0]
    assert episode["catch_stamp"] == CATCH_STAMP
    assert episode["catch_frame"] == ROLLAND_CATCH and episode["catch_source"] == CATCH_ROLLAND
    assert episode["pass_stamp"] == PASS_STAMP
    assert episode["pass_release_frame"] == DEPARTURE
    assert episode["risk"] == "shoot" and episode["action_risk"] == "shoot" and episode["commit_risk"] == "shoot"
    assert episode["end_frame"] == SHOT_FRAME and episode["commit_end_frame"] == GATHER_FRAME
    assert not episode["decided_before_catch"]
    assert np.isclose(episode["duration_s"], (SHOT_FRAME - ROLLAND_CATCH) / FRAME_RATE)
    assert episode["closest_defenderId"] == DEFENDERS[0] and episode["assigned_defenderId"] == DEFENDERS[0]
    assert episode["post_touch_defender_is_closest"]
    assert episode["shot_points"] == 2 and episode["chance_points_after_catch"] == 2
    assert (episode["offense_score"], episode["defense_score"]) == (0, 1)
    assert episode["shot_clock_source"] == "tracking"
    assert episode["catch_region"] == "left wing two"
    assert set(result.guarding) == {"offender", "ball", "hoop", "n"}
    panel = result.panel
    knots = panel.drop_duplicates("knot")
    assert np.allclose(np.diff(knots["knot_frame"]), 2.5)
    assert knots["primary_event"].notna().sum() == 1
    assert knots.loc[knots["primary_event"].notna(), "knot_frame"].iloc[0] == SHOT_FRAME
    assert knots.loc[knots["commit_event"].notna(), "knot_frame"].iloc[0] == GATHER_FRAME
    assert knots["interval_start_frame"].iloc[0] <= ROLLAND_CATCH < knots["knot_frame"].iloc[0]
    closing = panel[panel["defenderId"] == DEFENDERS[0]]
    assert closing["approach_speed"].iloc[0] == 0 and (closing["approach_speed"].iloc[1:] > 0).all() and closing["assigned"].all()
    assert (panel.groupby("knot").size() == len(DEFENDERS)).all()
    assert (panel.groupby("knot")["assigned"].sum() <= 1).all()


def test_hazard_rows_read_covariates_at_the_start_of_their_interval() -> None:
    result = build_game_episodes(synthetic_context())
    panel = result.panel
    assert (panel["covariate_frame"] == np.floor(panel["interval_start_frame"])).all()
    assert (panel["covariate_frame"] < panel["knot_frame"]).all()
    assert np.allclose(panel["knot_frame"] - panel["interval_start_frame"], 2.5)


def test_no_hazard_covariate_uses_frames_after_the_row_start() -> None:
    context = synthetic_context()
    built = build_game_episodes(context)
    baseline = built.panel
    row = baseline.drop_duplicates("knot").iloc[3]
    cutoff = int(row["covariate_frame"])
    players = context.players.copy()
    later = players["frameIdx"] > cutoff
    for column in ("x", "y", "vx", "vy", "speed", "x_raw", "y_raw", "sigma"):
        players.loc[later, column] = players.loc[later, column] + 3.0
    players.loc[later, "isDetected"] = False
    frames = context.frames.copy()
    frames.loc[frames["frameIdx"] > cutoff, ["ball_x", "ball_y"]] += 3.0
    perturbed = build_game_episodes(replace(context, players=players, frames=frames), built.parameters).panel
    columns = ["knot", "defenderId", *PANEL_COVARIATES]
    before = baseline.loc[baseline["knot"] <= row["knot"], columns].reset_index(drop=True)
    after = perturbed.loc[perturbed["knot"] <= row["knot"], columns].reset_index(drop=True)
    pd.testing.assert_frame_equal(before, after)
    assert not perturbed.loc[perturbed["knot"] > row["knot"], "defender_x"].equals(
        baseline.loc[baseline["knot"] > row["knot"], "defender_x"]
    )


def test_hazard_covariates_ignore_the_zero_phase_smoothed_columns() -> None:
    context = synthetic_context()
    built = build_game_episodes(context)
    players = context.players.copy()
    players[["vx", "vy", "speed"]] = players[["vx", "vy", "speed"]] + 7.0
    perturbed = build_game_episodes(replace(context, players=players), built.parameters)
    columns = ["knot", "defenderId", *PANEL_COVARIATES]
    pd.testing.assert_frame_equal(built.panel[columns], perturbed.panel[columns])
    pd.testing.assert_frame_equal(built.episodes[list(AT_CATCH_COVARIATES)], perturbed.episodes[list(AT_CATCH_COVARIATES)])


def test_knot_positions_use_only_frames_at_or_before_the_knot() -> None:
    track = pd.DataFrame({"x": [0.0, 1.0, 2.0, 9.0], "y": [0.0, 0.0, 0.0, 9.0], "segment": [1, 1, 1, 1]}, index=[10, 11, 12, 13])
    x, _, segment = knot_positions(track, np.array([11.5, 12.0]), "x", "y")
    assert np.allclose(x, [1.5, 2.0]) and np.allclose(segment, [1, 1])
    split = track.assign(segment=[1, 2, 2, 2])
    x, _, segment = knot_positions(split, np.array([11.5]), "x", "y")
    assert x[0] == 1.0 and np.isnan(segment[0])


def test_causal_velocity_is_the_backward_keyframe_difference() -> None:
    frames = np.arange(0, 11)
    track = pd.DataFrame(
        {
            "x_raw": 2.0 * frames,
            "y_raw": np.zeros(len(frames)),
            "segment": 1,
            "sigma": 0.25,
            "isDetected": [True] * 6 + [False] * 5,
            "glitch": False,
        },
        index=frames,
    )
    state = causal_state(track, np.array([5.0, 7.5]), np.array([2.5, 5.0]), FRAME_RATE, -1.0)
    assert np.allclose(state["vx"], -2.0 * FRAME_RATE) and np.allclose(state["x"], [-10.0, -15.0])
    assert state["detection_switch"].tolist() == [False, False]
    switched = causal_state(track, np.array([6.0]), np.array([3.5]), FRAME_RATE, 1.0)
    assert switched["detection_switch"].tolist() == [True]


def test_parameters_refit_on_other_games_are_applied_unchanged() -> None:
    context = synthetic_context()
    own = build_game_episodes(context)
    assert own.samples is not None and own.parameters is not None
    refit = fit_episode_parameters([own.samples])
    assert refit.offsets.keys() == own.offsets.keys()
    for kind, value in own.offsets.items():
        assert (np.isnan(value) and np.isnan(refit.offsets[kind])) or value == refit.offsets[kind]
    shifted = replace(refit, offsets={**refit.offsets, "catch": 30.0})
    applied = build_game_episodes(context, shifted)
    assert applied.parameters is shifted and applied.offsets["catch"] == 30.0
    pd.testing.assert_frame_equal(applied.panel, own.panel)


def test_at_catch_covariates_ignore_everything_after_the_catch() -> None:
    context = synthetic_context()
    built = build_game_episodes(context)
    baseline = built.episodes
    players = context.players.copy()
    later = (players["frameIdx"] > ROLLAND_CATCH) & (players["playerId"] != RECEIVER)
    moved = ["x", "y", "vx", "vy", "x_raw", "y_raw"]
    players.loc[later, moved] = players.loc[later, moved] + 5.0
    frames = context.frames.copy()
    frames.loc[frames["frameIdx"] > ROLLAND_CATCH, "ball_z"] += 5.0
    events = dict(context.events)
    events["closeouts"] = pd.DataFrame(
        [{"id": "co", "touchId": "t-receiver", "startFrame": 50, "startDistance": 9.0, "touchDistance": 7.0, "endDistance": 3.0}]
    )
    events["touches"] = events["touches"].assign(numDribbles=3, touchTime=9.9)
    perturbed = build_game_episodes(replace(context, players=players, frames=frames, events=events), built.parameters).episodes
    columns = list(AT_CATCH_COVARIATES)
    pd.testing.assert_frame_equal(baseline[columns], perturbed[columns])
    assert perturbed["post_closeout"].iloc[0] and perturbed["post_num_dribbles"].iloc[0] == 3
    assert not set(AT_CATCH_COVARIATES) & {column for column in baseline.columns if column.startswith(POST_HOC_PREFIX)}


def test_missing_decision_is_a_touch_end_with_a_censoring_variant() -> None:
    context = synthetic_context()
    events = dict(context.events)
    events["shots"] = events["shots"].iloc[0:0]
    result = build_game_episodes(replace(context, events=events))
    episode = result.episodes.iloc[0]
    assert (episode["risk"], episode["end_type"]) == (OTHER, TOUCH_END)
    assert episode["censor_reason"] is None
    assert episode["risk_touch_end_censored"] == CENSORED
    assert result.panel.drop_duplicates("knot")["primary_event"].dropna().tolist() == [OTHER]


def test_decision_at_or_before_the_catch_leaves_the_risk_set() -> None:
    context = synthetic_context()
    events = dict(context.events)
    events["shots"] = events["shots"].assign(startFrame=ROLLAND_CATCH - 1)
    result = build_game_episodes(replace(context, events=events))
    episode = result.episodes.iloc[0]
    assert episode["decided_before_catch"] and episode["risk"] == "shoot"
    assert not result.panel["primary_at_risk"].any()
    assert result.panel["primary_event"].isna().all()


def test_backcourt_catch_is_excluded() -> None:
    context = synthetic_context()
    directions = context.directions.assign(flip=lambda table: ~table["flip"].astype(bool))
    result = build_game_episodes(replace(context, directions=directions))
    assert result.episodes.empty
    assert result.exclusions["reason"].tolist() == ["backcourt_catch"]


def test_receiver_id_is_the_panel_subject() -> None:
    result = build_game_episodes(synthetic_context())
    assert (result.panel["receiverId"] == RECEIVER).all()


def test_preceding_action_elapsed_time_is_in_seconds_not_frames() -> None:
    picks = pd.DataFrame({"chanceId": ["c1"], "frame": [100.0], "ballhandlerId": [RECEIVER], "screenerId": [9]})
    empty = pd.DataFrame()
    events = {"picks": picks, "handoffs": empty, "off_ball_screens": empty, "drives": empty}
    features = preceding_actions(events, "c1", 150.0, RECEIVER, "t1", FRAME_RATE)
    assert features["picks_seconds_before"] == 50.0 / FRAME_RATE
    assert features["picks_receiver_involved"]
    assert np.isnan(features["drives_seconds_before"])


def test_panel_marks_a_stopped_game_clock_at_each_interval_start() -> None:
    context = synthetic_context()
    stop = SHOT_FRAME - 5
    frames = context.frames.assign(gameClockStopped=context.frames["frameIdx"] >= stop)
    panel = build_game_episodes(replace(context, frames=frames)).panel
    assert (panel["game_clock_stopped"] == (panel["covariate_frame"] >= stop)).all()
    assert panel["game_clock_stopped"].any() and not panel["game_clock_stopped"].all()
