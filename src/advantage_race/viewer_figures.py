from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go

METRES_PER_FOOT = 0.3048
COURT_LENGTH_M = 28.0
COURT_WIDTH_M = 15.0
HOOP_FROM_ENDLINE_M = 1.575
THREE_POINT_RADIUS_M = 6.75
THREE_POINT_SIDELINE_M = 0.90
KEY_HALF_WIDTH_M = 2.45
FREE_THROW_LINE_M = 5.80
CIRCLE_RADIUS_M = 1.80
RESTRICTED_RADIUS_M = 1.25
ARC_POINTS = 64
OFFENSE_COLOUR = "#1f77b4"
DEFENSE_COLOUR = "#d62728"
BALL_COLOUR = "#ff7f0e"
LINE_COLOUR = "#7f7f7f"
CAUSE_COLOURS = {"shoot": "#d62728", "pass": "#1f77b4", "drive": "#2ca02c", "dribble": "#9467bd", "other": "#7f7f7f"}
FRAME_DURATION_MS = 40


def feet(metres: float) -> float:
    return metres / METRES_PER_FOOT


def _circle(centre_x: float, radius: float) -> tuple[np.ndarray, np.ndarray]:
    angles = np.linspace(0.0, 2 * np.pi, ARC_POINTS)
    return centre_x + radius * np.cos(angles), radius * np.sin(angles)


def _towards_centre(hoop_x: float, side: float, radius: float, reach: float) -> tuple[np.ndarray, np.ndarray]:
    angles = np.linspace(-reach, reach, ARC_POINTS)
    return hoop_x - side * radius * np.cos(angles), radius * np.sin(angles)


def court_lines() -> list[tuple[np.ndarray, np.ndarray]]:
    half_length = feet(COURT_LENGTH_M) / 2
    half_width = feet(COURT_WIDTH_M) / 2
    lines = [
        (
            np.array([-half_length, half_length, half_length, -half_length, -half_length]),
            np.array([-half_width, -half_width, half_width, half_width, -half_width]),
        ),
        (np.array([0.0, 0.0]), np.array([-half_width, half_width])),
        _circle(0.0, feet(CIRCLE_RADIUS_M)),
    ]
    corner_y = half_width - feet(THREE_POINT_SIDELINE_M)
    radius = feet(THREE_POINT_RADIUS_M)
    key = feet(KEY_HALF_WIDTH_M)
    for side in (-1.0, 1.0):
        endline = side * half_length
        hoop = side * (half_length - feet(HOOP_FROM_ENDLINE_M))
        arc_x, arc_y = _towards_centre(hoop, side, radius, float(np.arcsin(corner_y / radius)))
        lines.append((np.concatenate([[endline], arc_x, [endline]]), np.concatenate([[arc_y[0]], arc_y, [arc_y[-1]]])))
        line_x = endline - side * feet(FREE_THROW_LINE_M)
        lines.append((np.array([endline, line_x, line_x, endline]), np.array([-key, -key, key, key])))
        lines.append(_circle(line_x, feet(CIRCLE_RADIUS_M)))
        lines.append(_towards_centre(hoop, side, feet(RESTRICTED_RADIUS_M), np.pi / 2))
    return lines


def hoop_positions() -> tuple[float, float]:
    distance = feet(COURT_LENGTH_M) / 2 - feet(HOOP_FROM_ENDLINE_M)
    return -distance, distance


@dataclass(frozen=True)
class Roles:
    offense_team_id: int
    receiver_id: int
    defender_id: int | None
    names: Mapping[int, str]


def _frame_traces(players: pd.DataFrame, ball: pd.Series | None, roles: Roles) -> list[go.Scatter]:
    offense = players[players["teamId"].eq(roles.offense_team_id)]
    defense = players[~players["teamId"].eq(roles.offense_team_id)]
    receiver = players[players["playerId"].eq(roles.receiver_id)]
    defender = players[players["playerId"].eq(roles.defender_id)] if roles.defender_id is not None else players.iloc[0:0]
    link_x = np.concatenate([receiver["x"].to_numpy(), defender["x"].to_numpy()]) if len(receiver) and len(defender) else np.array([])
    link_y = np.concatenate([receiver["y"].to_numpy(), defender["y"].to_numpy()]) if len(receiver) and len(defender) else np.array([])
    ball_x = [] if ball is None or not np.isfinite(ball["ball_x"]) else [float(ball["ball_x"])]
    ball_y = [] if ball is None or not np.isfinite(ball["ball_y"]) else [float(ball["ball_y"])]

    def text(table: pd.DataFrame) -> list[str]:
        return [roles.names.get(int(player), str(int(player))) for player in table["playerId"]]

    return [
        go.Scatter(
            x=link_x, y=link_y, mode="lines", line={"color": LINE_COLOUR, "dash": "dot"}, name="receiver to defender", hoverinfo="skip"
        ),
        go.Scatter(
            x=offense["x"],
            y=offense["y"],
            mode="markers",
            marker={"size": 13, "color": OFFENSE_COLOUR},
            name="offense",
            text=text(offense),
            hoverinfo="text",
        ),
        go.Scatter(
            x=defense["x"],
            y=defense["y"],
            mode="markers",
            marker={"size": 13, "color": DEFENSE_COLOUR},
            name="defense",
            text=text(defense),
            hoverinfo="text",
        ),
        go.Scatter(
            x=receiver["x"],
            y=receiver["y"],
            mode="markers",
            marker={"size": 22, "color": "rgba(0,0,0,0)", "line": {"width": 3, "color": OFFENSE_COLOUR}},
            name="receiver",
            hoverinfo="skip",
        ),
        go.Scatter(
            x=defender["x"],
            y=defender["y"],
            mode="markers",
            marker={"size": 22, "color": "rgba(0,0,0,0)", "line": {"width": 3, "color": DEFENSE_COLOUR}},
            name="closest defender at the catch",
            hoverinfo="skip",
        ),
        go.Scatter(
            x=ball_x,
            y=ball_y,
            mode="markers",
            marker={"size": 9, "color": BALL_COLOUR, "line": {"width": 1, "color": "black"}},
            name="ball",
            hoverinfo="skip",
        ),
    ]


def frame_label(frame: int, catch_frame: float, frame_rate: float) -> str:
    return f"{(frame - catch_frame) / frame_rate:+.2f} s"


def court_figure(
    players: pd.DataFrame, ball: pd.DataFrame, roles: Roles, catch_frame: float, frame_rate: float, step: int = 1
) -> go.Figure:
    frame_ids = sorted(players["frameIdx"].unique())[::step]
    by_frame = dict(tuple(players.groupby("frameIdx")))
    balls = ball.set_index("frameIdx")
    frames = [
        go.Frame(
            data=_frame_traces(by_frame[frame], balls.loc[frame] if frame in balls.index else None, roles),
            name=str(frame),
        )
        for frame in frame_ids
    ]
    start = min(frame_ids, key=lambda frame: abs(frame - catch_frame)) if frame_ids else None
    initial = _frame_traces(by_frame[start], balls.loc[start] if start in balls.index else None, roles) if start is not None else []
    court = [
        go.Scatter(x=x, y=y, mode="lines", line={"color": "#bbbbbb", "width": 1}, hoverinfo="skip", showlegend=False)
        for x, y in court_lines()
    ]
    figure = go.Figure(data=[*initial, *court], frames=frames)
    half_length = feet(COURT_LENGTH_M) / 2 + 2
    half_width = feet(COURT_WIDTH_M) / 2 + 2
    slider_steps = [
        {
            "args": [[str(frame)], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
            "label": frame_label(frame, catch_frame, frame_rate),
            "method": "animate",
        }
        for frame in frame_ids
    ]
    figure.update_layout(
        xaxis={"range": [-half_length, half_length], "showgrid": False, "zeroline": False, "visible": False},
        yaxis={"range": [-half_width, half_width], "scaleanchor": "x", "showgrid": False, "zeroline": False, "visible": False},
        height=560,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        legend={"orientation": "h", "x": 0.0, "y": 1.0, "yanchor": "bottom"},
        plot_bgcolor="white",
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "showactive": False,
                "x": 0.0,
                "xanchor": "left",
                "y": 0.0,
                "yanchor": "top",
                "pad": {"t": 95},
                "buttons": [
                    {
                        "label": "▶ play",
                        "method": "animate",
                        "args": [None, {"frame": {"duration": FRAME_DURATION_MS * step, "redraw": False}, "fromcurrent": True}],
                    },
                    {"label": "❚❚ pause", "method": "animate", "args": [[None], {"frame": {"duration": 0}, "mode": "immediate"}]},
                ],
            }
        ],
        sliders=[
            {
                "steps": slider_steps,
                "active": frame_ids.index(start) if start is not None else 0,
                "x": 0.0,
                "len": 1.0,
                "xanchor": "left",
                "y": 0.0,
                "yanchor": "top",
                "pad": {"t": 30, "b": 10},
                "font": {"color": "rgba(0,0,0,0)"},
                "currentvalue": {
                    "visible": True,
                    "prefix": "time since the catch: ",
                    "xanchor": "left",
                    "font": {"size": 15, "color": "#262730"},
                },
            }
        ],
    )
    return figure


def gap_figure(gaps: pd.DataFrame, reference: pd.DataFrame | None, decision: str, reference_label: str) -> go.Figure:
    figure = go.Figure()
    if reference is not None and len(reference):
        figure.add_trace(
            go.Scatter(x=reference["time_s"], y=reference["high"], mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip")
        )
        figure.add_trace(
            go.Scatter(
                x=reference["time_s"],
                y=reference["low"],
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor="rgba(127,127,127,0.25)",
                name=f"{reference_label}, 95% interval",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=reference["time_s"],
                y=reference["median"],
                mode="lines",
                line={"color": "black", "dash": "dash"},
                name=f"{reference_label}, median",
            )
        )
    figure.add_trace(
        go.Scatter(
            x=gaps["time_s"],
            y=gaps["gap"],
            error_y={"type": "data", "array": gaps["sigma"], "visible": True, "thickness": 1},
            mode="lines+markers",
            line={"color": DEFENSE_COLOUR},
            name="closest defender (measured, ±1 sd tracking error)",
        )
    )
    if "assigned_gap" in gaps and gaps["assigned_gap"].notna().any():
        figure.add_trace(
            go.Scatter(
                x=gaps["time_s"],
                y=gaps["assigned_gap"],
                mode="lines",
                line={"color": DEFENSE_COLOUR, "dash": "dot"},
                name="defender assigned at the catch",
            )
        )
    if len(gaps):
        last = gaps.iloc[-1]
        figure.add_trace(
            go.Scatter(
                x=[last["time_s"]],
                y=[last["gap"]],
                mode="markers+text",
                marker={"size": 14, "symbol": "star", "color": "black"},
                text=[decision],
                textposition="top center",
                name="decision",
            )
        )
    figure.update_layout(
        xaxis={"title": {"text": "seconds after the catch"}, "automargin": True},
        yaxis={"title": {"text": "distance to the receiver (ft)"}, "automargin": True},
        height=440,
        margin={"l": 60, "r": 10, "t": 10, "b": 10},
        legend={"orientation": "h", "x": 0.0, "y": 1.02, "yanchor": "bottom"},
    )
    return figure


def hazard_figure(hazards: pd.DataFrame, times: pd.DataFrame, causes: Sequence[str]) -> go.Figure:
    table = hazards.merge(times[["row", "time_s"]], on="row", how="inner")
    figure = go.Figure()
    for cause in causes:
        colour = CAUSE_COLOURS.get(cause, LINE_COLOUR)
        figure.add_trace(
            go.Scatter(
                x=table["time_s"],
                y=table[f"{cause}_high"],
                mode="lines",
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
                legendgroup=cause,
            )
        )
        figure.add_trace(
            go.Scatter(
                x=table["time_s"],
                y=table[f"{cause}_low"],
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor=_transparent(colour),
                showlegend=False,
                hoverinfo="skip",
                legendgroup=cause,
            )
        )
        figure.add_trace(
            go.Scatter(
                x=table["time_s"], y=table[f"{cause}_mean"], mode="lines+markers", line={"color": colour}, name=cause, legendgroup=cause
            )
        )
    figure.update_layout(
        xaxis={"title": {"text": "seconds after the catch"}, "automargin": True},
        yaxis={"title": {"text": "probability in the next 0.1 s"}, "automargin": True},
        height=380,
        margin={"l": 60, "r": 10, "t": 10, "b": 10},
        legend={"orientation": "h", "x": 0.0, "y": 1.02, "yanchor": "bottom"},
    )
    return figure


def _transparent(colour: str) -> str:
    red, green, blue = (int(colour[position : position + 2], 16) for position in (1, 3, 5))
    return f"rgba({red},{green},{blue},0.2)"
