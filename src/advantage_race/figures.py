from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text
from scipy.ndimage import gaussian_filter

from advantage_race import closing_report, race_report
from advantage_race.closing_model import COVERAGE
from advantage_race.race_data import BACKCOURT, CAUSES, RECOVERED
from advantage_race.race_outputs import first_event_labels
from advantage_race.zones import RegionClassifier, fit_region_classifier, labelled_points

CLOSING_SUMMARY_GLOB = "closing_curve_*.json"
RACE_SUMMARY_GLOB = "race_summary_*.json"
VALUE_FILES = ("pass_value", "drive_value", "shot_value")
SHOT_POINT_VALUES = ("three", "two")
OPENNESS_MEDIAN = 0.5
POPULATION = "population"
ENGINE = "nuts"
FORMATS = ("png", "svg")
COURT_FILE = "figure1_court_map"
RACE_FILE = "figure2_race"
VALUES_FILE = "figure2_values"

RASTER_STEP_FT = 0.25
SMOOTHING_FT = 1.0
FEET_PER_METRE = 1 / 0.3048
COURT_LENGTH_M = 28.0
COURT_WIDTH_M = 15.0
FREE_THROW_LINE_M = 5.80
FREE_THROW_LINE_LENGTH_M = 3.60
RESTRICTED_HALF_WIDTH_M = 2.45
THREE_SIDELINE_M = 0.90
THREE_RADIUS_M = 6.75
BASKET_FROM_ENDLINE_M = 1.575
SEMICIRCLE_RADIUS_M = 1.80
NO_CHARGE_RADIUS_M = 1.30
NO_CHARGE_END_M = 1.20
BACKBOARD_FROM_ENDLINE_M = 1.20
BACKBOARD_WIDTH_M = 1.80
RING_INSIDE_DIAMETER_M = 0.45
FAR = "far"
HOOP = ("ring", "backboard")
BOUNDARY = "boundary"
SEAM_WIDTH = 0.3
LABEL_INSET_PT = 4.0
MUTED = "#efefef"
DPI = 200
SURFACE = "#ffffff"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e6e6e6"
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
FOLDED = "#4d4d4d"
SEQUENTIAL = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
BAND_ALPHA = 0.15
OUTCOME_LABELS = {
    RECOVERED: "defender recovered first",
    "shoot": "shot while open",
    "pass": "pass while open",
    "drive": "drive while open",
    "dribble": "dribble while open",
    "other": "other while open",
}
RACE_SERIES = (RECOVERED, "shoot", "pass", "drive", "dribble")
COLOUR_BLIND_SAFE = ("#0072b2", "#d55e00", "#009e73", "#e69f00", "#cc79a7")
RACE_COLOURS = {**dict(zip(RACE_SERIES, COLOUR_BLIND_SAFE, strict=True)), "other": FOLDED}
RACE_STYLES = {**dict.fromkeys(RACE_SERIES, "-"), "other": "--"}
RACE_FOOTNOTE_SPACE = 0.09
RACE_HEADER_SPACE = 0.14
RACE_TITLE_TOP = 0.985
RACE_LEGEND_TOP = 0.93


class FigureDataError(RuntimeError):
    pass


def summary_with_code(directory: Path, pattern: str, code: str) -> tuple[Path, dict[str, Any]]:
    matches = []
    for path in sorted(directory.glob(pattern)):
        summary = json.loads(path.read_text())
        if summary.get("code") == code:
            matches.append((path, summary))
    if len(matches) != 1:
        raise FigureDataError(f"expected one {pattern} in {directory} with code digest {code}, found {len(matches)}")
    return matches[0]


def court_map_table(summary: Mapping[str, Any]) -> pd.DataFrame:
    rows = summary["primary"]["court_map"]
    columns = ["zone", "n_episodes", "openness_quantile", "start_gap_ft"]
    quantities = ("half_life_s", "attractor_ft")
    table = pd.DataFrame(
        [
            {
                **{column: row[column] for column in columns},
                **{f"{quantity}_{part}": row[f"{quantity}_{part}"] for quantity in quantities for part in ("low", "median", "high")},
            }
            for row in rows
        ]
    )
    return table.sort_values(["n_episodes", "zone", "openness_quantile"], ascending=[False, True, True], ignore_index=True)


def metres(value: float) -> float:
    return value * FEET_PER_METRE


HALF_LENGTH_FT = metres(COURT_LENGTH_M) / 2
HALF_WIDTH_FT = metres(COURT_WIDTH_M) / 2
BASKET_FT = metres(BASKET_FROM_ENDLINE_M)


def arc(radius: float, centre: float, start: float, stop: float, points: int = 181) -> np.ndarray:
    angles = np.linspace(start, stop, points)
    return np.column_stack([radius * np.cos(angles), centre + radius * np.sin(angles)])


def court_lines() -> dict[str, np.ndarray]:
    width, length = HALF_WIDTH_FT, HALF_LENGTH_FT
    corner = width - metres(THREE_SIDELINE_M)
    radius = metres(THREE_RADIUS_M)
    join = float(np.arccos(corner / radius))
    three = np.vstack([[[-corner, 0.0]], arc(radius, BASKET_FT, np.pi - join, join), [[corner, 0.0]]])
    key_width = metres(RESTRICTED_HALF_WIDTH_M)
    free_throw = metres(FREE_THROW_LINE_M)
    half_line = metres(FREE_THROW_LINE_LENGTH_M) / 2
    no_charge = metres(NO_CHARGE_RADIUS_M)
    no_charge_end = metres(NO_CHARGE_END_M)
    backboard = metres(BACKBOARD_FROM_ENDLINE_M)
    backboard_half = metres(BACKBOARD_WIDTH_M) / 2
    return {
        BOUNDARY: np.array([[-width, length], [-width, 0.0], [width, 0.0], [width, length], [-width, length]]),
        "restricted_area": np.array([[-key_width, 0.0], [-key_width, free_throw], [key_width, free_throw], [key_width, 0.0]]),
        "free_throw_line": np.array([[-half_line, free_throw], [half_line, free_throw]]),
        "free_throw_semicircle": arc(metres(SEMICIRCLE_RADIUS_M), free_throw, 0.0, np.pi),
        "three_point_line": three,
        "no_charge_semicircle": np.vstack(
            [[[-no_charge, no_charge_end]], arc(no_charge, BASKET_FT, np.pi, 0.0), [[no_charge, no_charge_end]]]
        ),
        "backboard": np.array([[-backboard_half, backboard], [backboard_half, backboard]]),
        "ring": arc(metres(RING_INSIDE_DIAMETER_M) / 2, BASKET_FT, 0.0, 2 * np.pi),
        "centre_circle": arc(metres(SEMICIRCLE_RADIUS_M), length, np.pi, 2 * np.pi),
    }


def to_court(x: np.ndarray | float, y: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(y, dtype=float), np.asarray(x, dtype=float) + HALF_LENGTH_FT


def zone_raster(classifier: RegionClassifier, step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    us = np.linspace(-HALF_WIDTH_FT, HALF_WIDTH_FT, int(round(2 * HALF_WIDTH_FT / step)) + 1)
    vs = np.linspace(0.0, HALF_LENGTH_FT, int(round(HALF_LENGTH_FT / step)) + 1)
    grid_u, grid_v = np.meshgrid(us, vs)
    labels = classifier.predict((grid_v - HALF_LENGTH_FT).ravel(), grid_u.ravel()).reshape(grid_u.shape)
    return us, vs, labels


def zone_weights(labels: np.ndarray, sigma_cells: float) -> tuple[np.ndarray, np.ndarray]:
    zones = np.array(sorted({str(label) for label in labels.ravel()}), dtype=object)
    weights = np.stack([gaussian_filter((labels == zone).astype(float), sigma_cells, mode="nearest") for zone in zones])
    return zones, weights


def smoothed_labels(labels: np.ndarray, sigma_cells: float) -> np.ndarray:
    zones, weights = zone_weights(labels, sigma_cells)
    return zones[np.argmax(weights, axis=0)]


def zone_anchors(points: pd.DataFrame) -> pd.DataFrame:
    medians = points.groupby("region")[["x", "y"]].median()
    u, v = to_court(medians["x"].to_numpy(), medians["y"].to_numpy())
    return pd.DataFrame({"u": u, "v": v}, index=medians.index)


def race_curve_table(curves: Mapping[str, Any], threshold: float, context: str, step_s: float) -> pd.DataFrame:
    key = f"first_event|{threshold:g}|{context}"
    if key not in curves[ENGINE]:
        raise FigureDataError(f"no {ENGINE} curve {key}")
    curve = curves[ENGINE][key]
    labels = first_event_labels(CAUSES)
    columns = {RECOVERED: labels.index(RECOVERED), **{cause: labels.index(f"{cause}_from_open") for cause in CAUSES}}
    rows = []
    for outcome, column in columns.items():
        rows.append({"outcome": outcome, "time_s": 0.0, "low": 0.0, "median": 0.0, "high": 0.0})
        for index in range(len(curve["median"])):
            rows.append(
                {
                    "outcome": outcome,
                    "time_s": round((index + 1) * step_s, 6),
                    **{part: float(curve[part][index][column]) for part in ("low", "median", "high")},
                }
            )
    return pd.DataFrame(rows)


def race_context(spec: Mapping[str, Any], quantile: float) -> dict[str, Any]:
    name = f"{POPULATION}|q{quantile:g}"
    for context in spec["contexts"]:
        if context["name"] == name:
            return dict(context)
    raise FigureDataError(f"no curve context {name}")


@dataclass(frozen=True)
class OptionValue:
    option: str
    estimate: float
    low: float
    high: float
    horizon: str
    source: str


@dataclass(frozen=True)
class ValueLayer:
    values: tuple[OptionValue, ...]
    missing: tuple[str, ...]
    causal: bool = False

    @property
    def available(self) -> bool:
        return bool(self.values)


def _read_output(directory: Path, name: str) -> dict[str, Any] | None:
    path = directory / f"{name}.json"
    if not path.is_file():
        return None
    output = json.loads(path.read_text())
    if output.get("synthetic"):
        raise FigureDataError(f"{path} comes from a synthetic run and is not plotted")
    return output


def pass_option(output: Mapping[str, Any]) -> OptionValue:
    horizon = output["horizon"]
    value = output[f"pv0_{horizon}"]
    return OptionValue(
        "pass", float(value["estimate"]), float(value["interval"]["low"]), float(value["interval"]["high"]), horizon, "pass_value"
    )


def drive_option(output: Mapping[str, Any]) -> OptionValue:
    horizon = output["horizon"]
    value = output["players"][horizon]["average_player"]["v_drive"]
    return OptionValue("drive", float(value["mean"]), float(value["low"]), float(value["high"]), horizon, "drive_value")


def shot_options(output: Mapping[str, Any]) -> list[OptionValue]:
    curves = output.get("curves") or {}
    options = []
    for name in SHOT_POINT_VALUES:
        curve = curves.get(name)
        if curve is None or "low" not in curve["v_h"]:
            continue
        middle = len(curve["gaps"]) // 2
        options.append(
            OptionValue(
                f"{name}, defender at {curve['gaps'][middle]:.1f} ft",
                float(curve["v_h"]["estimate"][middle]),
                float(curve["v_h"]["low"][middle]),
                float(curve["v_h"]["high"][middle]),
                output["horizon"],
                "shot_value",
            )
        )
    return options


READERS: dict[str, Callable[[Mapping[str, Any]], list[OptionValue]]] = {
    "pass_value": lambda output: [pass_option(output)],
    "drive_value": lambda output: [drive_option(output)],
    "shot_value": shot_options,
}


def read_value_layer(directory: Path) -> ValueLayer:
    values: list[OptionValue] = []
    missing: list[str] = []
    causal = False
    for name in VALUE_FILES:
        output = _read_output(directory, name)
        found = [] if output is None else READERS[name](output)
        if found:
            values.extend(found)
            causal = causal or bool(output.get("causal"))
        else:
            missing.append(name)
    return ValueLayer(tuple(values), tuple(missing), causal)


def _style(axis: plt.Axes) -> None:
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(INK_SECONDARY)
    axis.tick_params(colors=INK_SECONDARY, labelsize=8)
    axis.grid(color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)


def draw_court(axis: plt.Axes) -> dict[str, Line2D]:
    drawn = {}
    for name, line in court_lines().items():
        (drawn[name],) = axis.plot(
            line[:, 0],
            line[:, 1],
            color=INK if name in HOOP else SURFACE,
            linewidth=1.4,
            solid_capstyle="butt",
            clip_on=name != BOUNDARY,
        )
    axis.set_xlim(-HALF_WIDTH_FT, HALF_WIDTH_FT)
    axis.set_ylim(0, HALF_LENGTH_FT)
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)
    return drawn


def attractor_scale(attractors: Mapping[str, float]) -> ScalarMappable:
    values = list(attractors.values())
    colormap = LinearSegmentedColormap.from_list("sequential", SEQUENTIAL)
    return ScalarMappable(Normalize(min(values), max(values)), colormap)


def zone_colours(attractors: Mapping[str, float]) -> dict[str, tuple[float, float, float, float]]:
    scale = attractor_scale(attractors)
    return {zone: tuple(scale.to_rgba(value)) for zone, value in attractors.items()}


def fill_zones(axis: plt.Axes, us: np.ndarray, vs: np.ndarray, zones: np.ndarray, weights: np.ndarray, colours: Mapping[str, Any]) -> None:
    for index, zone in enumerate(zones):
        if zone not in colours:
            continue
        others = np.delete(weights, index, axis=0)
        margin = weights[index] - (others.max(axis=0) if len(others) else 0.0)
        if margin.max() <= 0:
            continue
        filled = axis.contourf(us, vs, margin, levels=[0.0, float(margin.max()) + 1.0], colors=[colours[zone]])
        filled.set_edgecolor(colours[zone])
        filled.set_linewidth(SEAM_WIDTH)


def keep_labels_clear(axis: plt.Axes, labels: Sequence[Text], obstacles: Sequence[Line2D]) -> None:
    figure = axis.get_figure()
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    inset = LABEL_INSET_PT * figure.dpi / 72
    frame = axis.get_window_extent(renderer).padded(-inset)
    blocked = [obstacle.get_window_extent(renderer).padded(inset) for obstacle in obstacles]
    for label in labels:
        box = label.get_bbox_patch().get_window_extent(renderer)
        dx = max(frame.x0 - box.x0, 0.0) + min(frame.x1 - box.x1, 0.0)
        dy = max(frame.y0 - box.y0, 0.0) + min(frame.y1 - box.y1, 0.0)
        box = box.translated(dx, dy)
        for _ in obstacles:
            hit = next((part for part in blocked if box.overlaps(part)), None)
            if hit is None:
                break
            dy += hit.y1 - box.y0
            box = box.translated(0.0, hit.y1 - box.y0)
        x, y = axis.transData.transform(label.get_position())
        label.set_position(axis.transData.inverted().transform((x + dx, y + dy)))


def zone_label(zone: str, row: pd.Series) -> str:
    if zone == FAR:
        return f"far: {row['attractor_ft_median']:.1f} ft, {row['half_life_s_median']:.2f} s"
    return f"{row['half_life_s_median']:.2f} s"


def openness_envelope(table: pd.DataFrame) -> pd.DataFrame:
    grouped = table.groupby("openness_quantile")
    return pd.DataFrame(
        {
            "start_gap_ft": grouped["start_gap_ft"].first(),
            "low": grouped["half_life_s_low"].min(),
            "lowest_median": grouped["half_life_s_median"].min(),
            "highest_median": grouped["half_life_s_median"].max(),
            "high": grouped["half_life_s_high"].max(),
            "zones": grouped["zone"].nunique(),
        }
    )


def court_map_figure(
    table: pd.DataFrame,
    us: np.ndarray,
    vs: np.ndarray,
    zones: np.ndarray,
    weights: np.ndarray,
    anchors: pd.DataFrame,
    title: str,
    footnote: str,
) -> Figure:
    median = table[table["openness_quantile"].eq(OPENNESS_MEDIAN)].set_index("zone")
    figure, (court, slopes) = plt.subplots(1, 2, figsize=(11, 6), gridspec_kw={"width_ratios": [1.1, 1]}, facecolor=SURFACE)
    coloured = median.drop(index=FAR, errors="ignore")["attractor_ft_median"]
    attractors = {str(zone): float(coloured[zone]) for zone in zones if zone in coloured.index}
    court.set_facecolor(MUTED)
    fill_zones(court, us, vs, zones, weights, zone_colours(attractors))
    lines = draw_court(court)
    labels = []
    for zone, row in median.iterrows():
        if zone not in anchors.index:
            continue
        label = court.text(
            anchors.loc[zone, "u"],
            anchors.loc[zone, "v"],
            zone_label(str(zone), row),
            ha="center",
            va="center",
            fontsize=7,
            color=INK,
            bbox={"boxstyle": "round,pad=0.15", "facecolor": SURFACE, "edgecolor": "none", "alpha": 0.8},
        )
        labels.append(label)
    court.set_title("a  Fill: gap the defender settles at. Label: half-life", loc="left", fontsize=10, color=INK)
    bar = figure.colorbar(attractor_scale(attractors), ax=court, orientation="horizontal", fraction=0.045, pad=0.02)
    bar.set_label("attractor, ft (median gap at the catch)", fontsize=8, color=INK_SECONDARY)
    bar.ax.tick_params(labelsize=8, colors=INK_SECONDARY)
    envelope = openness_envelope(table)
    positions = np.arange(len(envelope))
    slopes.fill_between(positions, envelope["low"], envelope["high"], color=SERIES[0], alpha=BAND_ALPHA, linewidth=0)
    for _, part in table.groupby("zone"):
        ordered = part.sort_values("openness_quantile")
        slopes.plot(positions, ordered["half_life_s_median"], color=SERIES[0], linewidth=1, alpha=0.6, marker="o", markersize=3)
    slopes.set_xticks(positions)
    slopes.set_xticklabels([f"{row.start_gap_ft:.1f} ft\n({quantile * 100:.0f}th percentile)" for quantile, row in envelope.iterrows()])
    slopes.set_xlim(-0.3, len(envelope) - 0.7)
    slopes.set_xlabel("gap to the closest defender at the catch", fontsize=9, color=INK_SECONDARY)
    slopes.set_ylabel("closing half-life, s", fontsize=9, color=INK_SECONDARY)
    zones = int(envelope["zones"].max())
    slopes.text(
        positions[-1],
        envelope["low"].iloc[0],
        f"{zones} zones, one line each\nband: span of their {COVERAGE:.0%} intervals",
        fontsize=8,
        color=INK,
        ha="right",
        va="bottom",
    )
    _style(slopes)
    slopes.set_title("b  Half-life rises with openness, not with zone", loc="left", fontsize=10, color=INK)
    figure.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK, fontweight="bold")
    figure.text(0.01, 0.01, footnote, fontsize=7, color=INK_SECONDARY, ha="left", va="bottom", wrap=True)
    figure.tight_layout(rect=(0, 0.05, 1, 0.97))
    keep_labels_clear(court, labels, [lines[name] for name in HOOP])
    return figure


def race_figure(panels: Mapping[float, pd.DataFrame], layer: ValueLayer, title: str, footnote: str) -> Figure:
    columns = len(panels) + (1 if layer.available else 0)
    ratios = [1.0] * len(panels) + ([0.9] if layer.available else [])
    figure, axes = plt.subplots(
        1, columns, figsize=(4 * columns, 4.6), gridspec_kw={"width_ratios": ratios}, facecolor=SURFACE, layout="constrained"
    )
    figure.get_layout_engine().set(rect=(0, RACE_FOOTNOTE_SPACE, 1, 1 - RACE_FOOTNOTE_SPACE - RACE_HEADER_SPACE))
    axes = np.atleast_1d(axes)
    colors = RACE_COLOURS
    top = max(float(table["high"].max()) for table in panels.values())
    for index, (axis, (threshold, table)) in enumerate(zip(axes, panels.items(), strict=False)):
        for outcome in (*RACE_SERIES, "other"):
            part = table[table["outcome"].eq(outcome)]
            axis.fill_between(part["time_s"], part["low"], part["high"], color=colors[outcome], alpha=BAND_ALPHA, linewidth=0)
            axis.plot(part["time_s"], part["median"], color=colors[outcome], linestyle=RACE_STYLES[outcome], linewidth=2)
        axis.set_ylim(0, top * 1.05)
        axis.set_xlim(0, float(table["time_s"].max()))
        axis.set_title(f"recovered = defender within {threshold:g} ft", loc="left", fontsize=9, color=INK)
        axis.set_xlabel("time after the catch, s", fontsize=9, color=INK_SECONDARY)
        if index == 0:
            axis.set_ylabel(f"cumulative probability ({COVERAGE:.0%} interval)", fontsize=9, color=INK_SECONDARY)
        else:
            axis.tick_params(labelleft=False)
        _style(axis)
    if layer.available:
        axis = axes[-1]
        values = list(layer.values)
        y = np.arange(len(values))
        axis.errorbar(
            [value.estimate for value in values],
            y,
            xerr=[[value.estimate - value.low for value in values], [value.high - value.estimate for value in values]],
            fmt="o",
            color=INK,
            markersize=4,
            elinewidth=1.2,
        )
        axis.set_yticks(y)
        axis.set_yticklabels([value.option for value in values], fontsize=8)
        axis.invert_yaxis()
        horizons = sorted({value.horizon for value in values})
        axis.set_xlabel(f"points, {' / '.join(horizons)} horizon ({COVERAGE:.0%} interval)", fontsize=9, color=INK_SECONDARY)
        axis.set_title(f"value of each option\n(step 6{'' if layer.causal else ', not causal'})", loc="left", fontsize=9, color=INK)
        _style(axis)
    handles = [
        plt.Line2D([], [], color=colors[outcome], linestyle=RACE_STYLES[outcome], linewidth=2) for outcome in (*RACE_SERIES, "other")
    ]
    figure.legend(
        handles,
        [OUTCOME_LABELS[outcome] for outcome in (*RACE_SERIES, "other")],
        loc="upper left",
        bbox_to_anchor=(0.01, RACE_LEGEND_TOP),
        ncol=len(handles),
        fontsize=8,
        frameon=False,
        labelcolor=INK,
    )
    note = footnote
    if layer.missing:
        note += f" Step 6 value layer: {', '.join(layer.missing)} not found among the step 6 outputs; that part of the layer is omitted."
    figure.suptitle(title, x=0.01, y=RACE_TITLE_TOP, ha="left", va="top", fontsize=12, color=INK, fontweight="bold")
    figure.text(0.01, 0.01, note, fontsize=7, color=INK_SECONDARY, ha="left", va="bottom", wrap=True)
    return figure


def race_table(panels: Mapping[float, pd.DataFrame]) -> pd.DataFrame:
    return pd.concat([table.assign(threshold_ft=threshold) for threshold, table in panels.items()], ignore_index=True)


def write_table(table: pd.DataFrame, directory: Path, stem: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{stem}.csv"
    table.to_csv(path, index=False, float_format="%.6g")
    return path


def save(figure: Figure, directory: Path, stem: str) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for extension in FORMATS:
        path = directory / f"{stem}.{extension}"
        figure.savefig(path, dpi=DPI, facecolor=SURFACE, metadata={"Date": None} if extension == "svg" else None)
        written.append(path)
    plt.close(figure)
    return written


def labelled_zone_points(event_tables: Sequence[Mapping[str, pd.DataFrame]]) -> pd.DataFrame:
    return pd.concat([labelled_points(dict(events)) for events in event_tables], ignore_index=True)


def family_range(summary: Mapping[str, Any], quantity: str) -> tuple[float, float]:
    values = [summary["primary"]["typical"][f"{quantity}_median"]]
    values += [fit["typical"][f"{quantity}_median"] for fit in summary["shapes"].values()]
    return float(min(values)), float(max(values))


def court_footnote(summary: Mapping[str, Any], table: pd.DataFrame, drawn: Sequence[str]) -> str:
    low_attractor, high_attractor = family_range(summary, "attractor_ft")
    hidden = table.drop_duplicates("zone").set_index("zone")["n_episodes"]
    hidden = hidden[~hidden.index.isin(drawn)]
    not_drawn = "".join(f" {zone.capitalize()} ({count} catches) not drawn." for zone, count in hidden.items())
    return (
        f"Step 4 primary curve ({summary['primary_model']}), code {summary['code']}, {summary['coverage']:.0%} intervals. "
        "Court lines: FIBA Official Basketball Rules 2024, Art. 2 (backboard, ring: FIBA Equipment 2026). "
        "Zone borders approximated from the data provider's region labels. "
        f"Levels depend on the curve family (attractor {low_attractor:.1f} to {high_attractor:.1f} ft across families); "
        f"compare zones, not levels.{not_drawn} Details: docs/figures/NOTES.md."
    )


def race_footnote(summary: Mapping[str, Any], path: Path, context: Mapping[str, Any]) -> str:
    return (
        f"Step 5 illness-death curves, NUTS, new-game {COVERAGE:.0%} intervals; code {summary['code']}, "
        f"source {path.name} and its curves file. "
        f"Population context, gap at the catch "
        f"{context['gap_ft']:.1f} ft (median), other catch covariates at their means. Share of all catches in that context; the rest "
        "decided at the catch or is still open. Recovered = first keyframe with the closest defender within the threshold; thresholds "
        "are published definitions (decision D56), not estimated for ACB."
    )


def make_figures(cache_dir: Path, output_dir: Path, value_dir: Path, event_tables: Sequence[Mapping[str, pd.DataFrame]]) -> list[Path]:
    _, closing = summary_with_code(cache_dir / "closing", CLOSING_SUMMARY_GLOB, closing_report.code_digest())
    race_path, race = summary_with_code(cache_dir / "race", RACE_SUMMARY_GLOB, race_report.code_digest())
    table = court_map_table(closing)
    points = labelled_zone_points(event_tables)
    zones = [zone for zone in table["zone"].unique() if zone != BACKCOURT and zone in set(points["region"])]
    frontcourt = points[points["region"].isin(zones)]
    us, vs, labels = zone_raster(fit_region_classifier(frontcourt), RASTER_STEP_FT)
    written = save(
        court_map_figure(
            table,
            us,
            vs,
            *zone_weights(labels, SMOOTHING_FT / RASTER_STEP_FT),
            zone_anchors(frontcourt),
            "No zone effect on how fast defenders close is detected; where they settle varies by zone",
            court_footnote(closing, table, zones),
        ),
        output_dir,
        COURT_FILE,
    )
    written.append(write_table(table, output_dir, COURT_FILE))
    curves = json.loads((cache_dir / race["outputs"]["curves_file"]).read_text())
    context = race_context(curves["spec"], OPENNESS_MEDIAN)
    step_s = float(race["data"]["step_s"])
    panels = {float(threshold): race_curve_table(curves, threshold, context["name"], step_s) for threshold in curves["spec"]["thresholds"]}
    layer = read_value_layer(value_dir)
    written.append(write_table(race_table(panels), output_dir, RACE_FILE))
    if layer.available:
        written.append(write_table(pd.DataFrame([asdict(value) for value in layer.values]), output_dir, VALUES_FILE))
    written += save(
        race_figure(
            panels,
            layer,
            "The race after an open catch: decisions against the defender's recovery",
            race_footnote(race, race_path, context),
        ),
        output_dir,
        RACE_FILE,
    )
    return written
