from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

figures = pytest.importorskip("advantage_race.viewer_figures", reason="plotly is in the optional viewer dependencies")


def test_hoops_and_three_point_line_follow_the_fiba_dimensions() -> None:
    left, right = figures.hoop_positions()
    expected = figures.feet(figures.COURT_LENGTH_M / 2 - figures.HOOP_FROM_ENDLINE_M)
    assert (left, right) == (pytest.approx(-expected), pytest.approx(expected))
    assert expected == pytest.approx(40.76, abs=0.01)
    lines = figures.court_lines()
    three_point = [(x, y) for x, y in lines if len(x) == figures.ARC_POINTS + 2]
    assert len(three_point) == 2
    for x, y in three_point:
        hoop = right if x[0] > 0 else left
        distance = np.hypot(x[1:-1] - hoop, y[1:-1])
        np.testing.assert_allclose(distance, figures.feet(figures.THREE_POINT_RADIUS_M))
        corner = figures.feet(figures.COURT_WIDTH_M / 2 - figures.THREE_POINT_SIDELINE_M)
        assert np.abs(y).max() == pytest.approx(corner)
        assert np.abs(x).max() == pytest.approx(figures.feet(figures.COURT_LENGTH_M / 2))


def positions() -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = np.arange(100, 106)
    rows = []
    for frame in frames:
        rows.append({"frameIdx": frame, "teamId": 1, "playerId": 11, "x": -20.0, "y": 5.0})
        rows.append({"frameIdx": frame, "teamId": 1, "playerId": 12, "x": -10.0, "y": 0.0})
        rows.append({"frameIdx": frame, "teamId": 2, "playerId": 21, "x": -25.0 + 0.5 * (frame - 100), "y": 5.0})
    ball = pd.DataFrame({"frameIdx": frames, "wallClock": frames * 40, "ball_x": -20.0, "ball_y": 5.0, "ball_z": 4.0})
    return pd.DataFrame(rows), ball


def test_court_animation_has_one_frame_per_step_and_starts_at_the_catch() -> None:
    players, ball = positions()
    roles = figures.Roles(offense_team_id=1, receiver_id=11, defender_id=21, names={11: "receiver"})
    figure = figures.court_figure(players, ball, roles, catch_frame=102.0, frame_rate=25.0, step=2)
    assert [frame.name for frame in figure.frames] == ["100", "102", "104"]
    link = figure.data[0]
    assert list(link.x) == [-20.0, -24.0] and list(link.y) == [5.0, 5.0]
    offense, defense = figure.data[1], figure.data[2]
    assert len(offense.x) == 2 and len(defense.x) == 1
    assert figures.frame_label(102, 100.0, 25.0) == "+0.08 s"


def test_gap_and_hazard_figures_carry_the_observed_series_reference_and_causes() -> None:
    gaps = pd.DataFrame(
        {"row": [0, 1, 2], "time_s": [0.0, 0.1, 0.2], "gap": [8.0, 7.0, 6.5], "sigma": 0.5, "assigned_gap": [8.0, np.nan, 7.0]}
    )
    reference = pd.DataFrame({"time_s": gaps["time_s"], "median": [8.0, 7.2, 6.6], "low": [8.0, 7.0, 6.3], "high": [8.0, 7.4, 6.9]})
    figure = figures.gap_figure(gaps, reference, "pass", "step 4 curve")
    names = [trace.name for trace in figure.data]
    assert "step 4 curve, median" in names and "decision" in names and "defender assigned at the catch" in names
    without = figures.gap_figure(gaps.drop(columns="assigned_gap"), None, "pass", "step 4 curve")
    assert len(without.data) == 2
    hazards = pd.DataFrame({"row": [0, 2], **{f"shoot_{part}": [0.01, 0.03] for part in ("mean", "low", "high")}})
    hazard = figures.hazard_figure(hazards, gaps, ("shoot",))
    assert list(hazard.data[-1].x) == [0.0, 0.2] and hazard.data[-1].name == "shoot"


def test_court_time_readout_follows_the_slider_and_controls_do_not_overlap() -> None:
    players, ball = positions()
    roles = figures.Roles(offense_team_id=1, receiver_id=11, defender_id=21, names={11: "receiver"})
    figure = figures.court_figure(players, ball, roles, catch_frame=102.0, frame_rate=25.0)
    slider = figure.layout.sliders[0]
    assert slider.currentvalue.visible is True
    assert slider.currentvalue.prefix == "time since the catch: "
    assert [step.label for step in slider.steps] == [figures.frame_label(frame, 102.0, 25.0) for frame in range(100, 106)]
    assert slider.steps[slider.active].label == "+0.00 s"
    assert all(frame.layout.title.text is None for frame in figure.frames)
    assert figure.layout.title.text is None
    buttons = figure.layout.updatemenus[0]
    assert buttons.y <= slider.y and buttons.yanchor == "top"
    assert figure.layout.legend.y >= 1 and figure.layout.legend.yanchor == "bottom"


def test_gap_and_hazard_legends_sit_above_the_plot_away_from_the_axis_title() -> None:
    gaps = pd.DataFrame({"row": [0, 1], "time_s": [0.0, 0.1], "gap": [8.0, 7.0], "sigma": 0.5})
    hazards = pd.DataFrame({"row": [0, 1], **{f"shoot_{part}": [0.01, 0.03] for part in ("mean", "low", "high")}})
    for figure in (figures.gap_figure(gaps, None, "pass", "expected closing"), figures.hazard_figure(hazards, gaps, ("shoot",))):
        assert figure.layout.legend.y >= 1 and figure.layout.legend.yanchor == "bottom"
        assert figure.layout.xaxis.automargin is True and figure.layout.yaxis.automargin is True
        assert figure.layout.xaxis.title.text == "seconds after the catch"
