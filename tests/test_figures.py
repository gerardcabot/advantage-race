from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import QuadMesh
from matplotlib.colors import to_hex
from matplotlib.image import AxesImage
from matplotlib.text import Text

from advantage_race import figures
from advantage_race.cli import build_parser
from advantage_race.race_data import CAUSES, RECOVERED
from advantage_race.race_outputs import first_event_labels
from advantage_race.zones import fit_region_classifier

QUANTILES = (0.25, 0.5, 0.75)
COLOUR_VISION = {
    "typical": np.eye(3),
    "protanopia": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
    "deuteranopia": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
    "tritanopia": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]),
}
SRGB_TO_XYZ = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
MIN_DELTA_E = 10.0
EDGE_ATTRACTORS = {"ra": 3.8, "left corner": 3.5, "right corner": 3.6, "key": 3.1}


def court_row(zone: str, n: int, quantile: float, half_life: float, attractor: float) -> dict[str, object]:
    return {
        "zone": zone,
        "n_episodes": n,
        "openness_quantile": quantile,
        "start_gap_ft": 4.0 + 4 * quantile,
        "half_life_s_low": half_life - 0.05,
        "half_life_s_median": half_life,
        "half_life_s_high": half_life + 0.05,
        "attractor_ft_low": attractor - 0.3,
        "attractor_ft_median": attractor,
        "attractor_ft_high": attractor + 0.3,
        "amplitude_ft_median": 1.0,
    }


def closing_summary() -> dict[str, object]:
    rows = [court_row("key", 20, q, 0.5 + q / 10, 3.0) for q in QUANTILES]
    rows += [court_row("far", 50, q, 0.6 + q / 10, 5.0) for q in QUANTILES]
    rows += [court_row("backcourt", 2, q, 0.55, 4.0) for q in QUANTILES]
    return {
        "code": "abc",
        "primary_model": "free_shape",
        "coverage": 0.95,
        "primary": {"court_map": rows, "typical": {"attractor_ft_median": 3.9, "half_life_s_median": 0.56}},
        "shapes": {
            "exponential": {"typical": {"attractor_ft_median": 3.0, "half_life_s_median": 0.73}},
            "free_damping": {"typical": {"attractor_ft_median": 5.0, "half_life_s_median": 0.40}},
        },
    }


def synthetic_curves(n_rows: int = 4) -> dict[str, object]:
    labels = first_event_labels(CAUSES)
    median = np.zeros((n_rows, len(labels)))
    for row in range(n_rows):
        for column in range(len(labels)):
            median[row, column] = (row + 1) / 100 + column / 1000
    curve = {"low": (median - 0.001).tolist(), "median": median.tolist(), "high": (median + 0.001).tolist()}
    return {
        "spec": {"contexts": [{"name": "population|q0.5", "zone": None, "gap_ft": 7.1}], "thresholds": [3.5, 6.0]},
        "nuts": {"first_event|3.5|population|q0.5": curve, "first_event|6|population|q0.5": curve},
    }


def labelled() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x": [-40.0, -38.0, -10.0, -8.0, 20.0],
            "y": [0.0, 1.0, 0.0, 1.0, 0.0],
            "region": ["key", "key", "far", "far", "backcourt"],
        }
    )


def value_outputs(directory: Path, synthetic: bool = False) -> None:
    interval = {"mean": 1.1, "median": 1.1, "low": 0.9, "high": 1.3}
    (directory / "pass_value.json").write_text(
        json.dumps(
            {
                "horizon": "possession",
                "pv0_possession": {"estimate": 0.95, "interval": {"low": 0.9, "high": 1.0}},
                "synthetic": synthetic,
            }
        )
    )
    (directory / "drive_value.json").write_text(
        json.dumps({"horizon": "possession", "players": {"possession": {"average_player": {"v_drive": interval}}}, "synthetic": None})
    )
    shot_curve = {"gaps": [2.0, 4.0, 6.0], "v_h": {"estimate": [0.9, 1.0, 1.1], "low": [0.8, 0.9, 1.0], "high": [1.0, 1.1, 1.2]}}
    (directory / "shot_value.json").write_text(json.dumps({"horizon": "possession", "curves": {"three": shot_curve}, "synthetic": None}))


def test_court_map_table_keeps_both_quantities_and_sorts_by_catches() -> None:
    table = figures.court_map_table(closing_summary())
    assert list(table["zone"].unique()) == ["far", "key", "backcourt"]
    assert "amplitude_ft_median" not in table.columns
    far = table[table["zone"].eq("far") & table["openness_quantile"].eq(0.5)].iloc[0]
    assert far["attractor_ft_median"] == 5.0
    assert far["half_life_s_low"] == pytest.approx(0.6)


def test_court_lines_follow_the_fiba_dimensions_in_feet() -> None:
    lines = figures.court_lines()
    assert figures.HALF_LENGTH_FT == pytest.approx(14 / 0.3048)
    assert figures.BASKET_FT == pytest.approx(1.575 / 0.3048)
    boundary = lines["boundary"]
    assert boundary[:, 0].max() == pytest.approx(7.5 / 0.3048)
    three = lines["three_point_line"]
    distances = np.hypot(three[1:-1, 0], three[1:-1, 1] - figures.BASKET_FT)
    assert distances == pytest.approx(np.full(len(distances), 6.75 / 0.3048))
    corner = (7.5 - 0.90) / 0.3048
    assert three[0].tolist() == pytest.approx([-corner, 0.0])
    assert three[1, 0] == pytest.approx(-corner)
    assert lines["restricted_area"][:, 0].max() == pytest.approx(2.45 / 0.3048)
    assert lines["free_throw_line"][0, 1] == pytest.approx(5.80 / 0.3048)
    assert lines["backboard"][0, 1] == pytest.approx(1.20 / 0.3048)


def test_the_fiba_basket_matches_the_hoop_estimated_from_the_shots() -> None:
    u, v = figures.to_court(-40.75, 0.0)
    assert float(u) == 0.0
    assert float(v) == pytest.approx(figures.BASKET_FT, abs=0.02)


def test_zone_raster_covers_the_half_court_and_labels_by_nearest_position() -> None:
    points = labelled()
    frontcourt = points[points["region"].ne("backcourt")]
    us, vs, labels = figures.zone_raster(fit_region_classifier(frontcourt), 1.0)
    assert labels.shape == (len(vs), len(us))
    assert us[0] == -figures.HALF_WIDTH_FT
    assert vs[-1] <= figures.HALF_LENGTH_FT
    assert labels[0, len(us) // 2] == "key"
    assert labels[-1, len(us) // 2] == "far"


def test_smoothed_labels_remove_isolated_cells_and_keep_large_regions() -> None:
    labels = np.full((20, 20), "key", dtype=object)
    labels[:, 10:] = "far"
    labels[5, 3] = "far"
    smoothed = figures.smoothed_labels(labels, 1.0)
    assert smoothed[5, 3] == "key"
    assert smoothed[0, 0] == "key"
    assert smoothed[19, 19] == "far"


def test_zone_anchors_are_the_median_labelled_position_on_the_court() -> None:
    anchors = figures.zone_anchors(labelled())
    assert anchors.loc["key", "u"] == 0.5
    assert anchors.loc["key", "v"] == pytest.approx(-39.0 + figures.HALF_LENGTH_FT)


def test_openness_envelope_spans_every_zone_interval() -> None:
    envelope = figures.openness_envelope(figures.court_map_table(closing_summary()))
    assert list(envelope.index) == list(QUANTILES)
    assert envelope.loc[0.5, "low"] == pytest.approx(0.5)
    assert envelope.loc[0.5, "high"] == pytest.approx(0.70)
    assert envelope.loc[0.5, "zones"] == 3


def test_zone_label_gives_the_far_value_in_text() -> None:
    row = pd.Series({"attractor_ft_median": 5.01, "half_life_s_median": 0.564})
    assert figures.zone_label("far", row) == "far: 5.0 ft, 0.56 s"
    assert figures.zone_label("key", row) == "0.56 s"


def test_race_curve_table_reads_recovered_and_decisions_from_open_and_starts_at_zero() -> None:
    labels = first_event_labels(CAUSES)
    table = figures.race_curve_table(synthetic_curves(), 3.5, "population|q0.5", 0.1)
    assert set(table["outcome"]) == {RECOVERED, *CAUSES}
    recovered = table[table["outcome"].eq(RECOVERED)].reset_index(drop=True)
    assert recovered["time_s"].tolist() == [0.0, 0.1, 0.2, 0.3, 0.4]
    assert recovered.loc[0, ["low", "median", "high"]].tolist() == [0.0, 0.0, 0.0]
    assert recovered.loc[1, "median"] == pytest.approx(0.01 + labels.index(RECOVERED) / 1000)
    shoot = table[table["outcome"].eq("shoot")].reset_index(drop=True)
    assert shoot.loc[2, "median"] == pytest.approx(0.02 + labels.index("shoot_from_open") / 1000)
    assert not any(label.endswith("_after_recovery") for label in table["outcome"])


def test_race_curve_table_formats_whole_thresholds_like_the_curve_keys() -> None:
    table = figures.race_curve_table(synthetic_curves(), 6.0, "population|q0.5", 0.1)
    assert len(table) == (len(CAUSES) + 1) * 5


def test_race_curve_table_rejects_a_missing_curve() -> None:
    with pytest.raises(figures.FigureDataError):
        figures.race_curve_table(synthetic_curves(), 4.0, "population|q0.5", 0.1)


def test_race_context_finds_the_population_quantile() -> None:
    assert figures.race_context(synthetic_curves()["spec"], 0.5)["gap_ft"] == 7.1
    with pytest.raises(figures.FigureDataError):
        figures.race_context(synthetic_curves()["spec"], 0.25)


def test_race_table_stacks_the_thresholds() -> None:
    curves = synthetic_curves()
    panels = {threshold: figures.race_curve_table(curves, threshold, "population|q0.5", 0.1) for threshold in (3.5, 6.0)}
    stacked = figures.race_table(panels)
    assert sorted(stacked["threshold_ft"].unique()) == [3.5, 6.0]
    assert len(stacked) == 2 * len(panels[3.5])


def test_value_layer_is_empty_and_names_every_file_when_step_6_has_not_run(tmp_path: Path) -> None:
    layer = figures.read_value_layer(tmp_path)
    assert not layer.available
    assert layer.missing == figures.VALUE_FILES


def test_value_layer_reads_the_delivered_horizon_of_each_option(tmp_path: Path) -> None:
    value_outputs(tmp_path)
    layer = figures.read_value_layer(tmp_path)
    assert layer.missing == ()
    by_source = {value.source: value for value in layer.values}
    assert by_source["pass_value"].estimate == 0.95
    assert (by_source["pass_value"].low, by_source["pass_value"].high) == (0.9, 1.0)
    assert by_source["drive_value"].estimate == 1.1
    assert by_source["shot_value"].option == "three, defender at 4.0 ft"
    assert by_source["shot_value"].estimate == 1.0
    assert {value.horizon for value in layer.values} == {"possession"}


def test_value_layer_skips_a_shot_curve_without_an_interval(tmp_path: Path) -> None:
    value_outputs(tmp_path)
    (tmp_path / "shot_value.json").write_text(
        json.dumps({"horizon": "possession", "curves": {"three": {"gaps": [4.0], "v_h": {"estimate": [1.0]}}}})
    )
    layer = figures.read_value_layer(tmp_path)
    assert layer.missing == ("shot_value",)
    assert len(layer.values) == 2


def test_value_layer_refuses_synthetic_outputs(tmp_path: Path) -> None:
    value_outputs(tmp_path, synthetic=True)
    with pytest.raises(figures.FigureDataError):
        figures.read_value_layer(tmp_path)


def test_summary_with_code_needs_exactly_one_match(tmp_path: Path) -> None:
    (tmp_path / "closing_curve_a.json").write_text(json.dumps({"code": "abc"}))
    (tmp_path / "closing_curve_b.json").write_text(json.dumps({"code": "old"}))
    path, summary = figures.summary_with_code(tmp_path, figures.CLOSING_SUMMARY_GLOB, "abc")
    assert path.name == "closing_curve_a.json"
    with pytest.raises(figures.FigureDataError):
        figures.summary_with_code(tmp_path, figures.CLOSING_SUMMARY_GLOB, "missing")
    (tmp_path / "closing_curve_c.json").write_text(json.dumps({"code": "abc"}))
    with pytest.raises(figures.FigureDataError):
        figures.summary_with_code(tmp_path, figures.CLOSING_SUMMARY_GLOB, "abc")


def test_family_range_spans_the_primary_and_every_family() -> None:
    assert figures.family_range(closing_summary(), "attractor_ft") == (3.0, 5.0)
    assert figures.family_range(closing_summary(), "half_life_s") == (0.40, 0.73)


def test_court_footnote_reports_the_family_range_and_the_zones_not_drawn() -> None:
    summary = closing_summary()
    note = figures.court_footnote(summary, figures.court_map_table(summary), ["key", "far"])
    assert "3.0 to 5.0 ft" in note
    assert "Backcourt (2 catches) not drawn." in note
    assert "FIBA" in note


def test_both_figures_render_and_save_png_and_svg(tmp_path: Path) -> None:
    summary = closing_summary()
    table = figures.court_map_table(summary)
    points = labelled()
    frontcourt = points[points["region"].ne("backcourt")]
    us, vs, labels = figures.zone_raster(fit_region_classifier(frontcourt), 1.0)
    court = figures.court_map_figure(table, us, vs, *figures.zone_weights(labels, 1.0), figures.zone_anchors(frontcourt), "title", "note")
    written = figures.save(court, tmp_path, "court")
    curves = synthetic_curves()
    panels = {threshold: figures.race_curve_table(curves, threshold, "population|q0.5", 0.1) for threshold in (3.5, 6.0)}
    value_outputs(tmp_path)
    race = figures.race_figure(panels, figures.read_value_layer(tmp_path), "title", "note")
    written += figures.save(race, tmp_path, "race")
    assert [path.suffix for path in written] == [".png", ".svg", ".png", ".svg"]
    assert all(path.stat().st_size > 0 for path in written)


def test_cli_accepts_the_figures_command() -> None:
    arguments = build_parser().parse_args(["figures", "--cache-dir", "cache", "--output-dir", "out"])
    assert arguments.command == "figures"
    assert arguments.value_dir is None
    assert arguments.output_dir == Path("out")


def linear_rgb(colour: str) -> np.ndarray:
    channels = np.array([int(colour[index : index + 2], 16) / 255 for index in (1, 3, 5)])
    return np.where(channels <= 0.04045, channels / 12.92, ((channels + 0.055) / 1.055) ** 2.4)


def cielab(linear: np.ndarray) -> np.ndarray:
    ratio = SRGB_TO_XYZ @ np.clip(linear, 0, 1) / SRGB_TO_XYZ.sum(axis=1)
    f = np.where(ratio > (6 / 29) ** 3, np.cbrt(ratio), ratio / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def race_panels() -> dict[float, pd.DataFrame]:
    curves = synthetic_curves()
    curves["nuts"]["first_event|4|population|q0.5"] = curves["nuts"]["first_event|3.5|population|q0.5"]
    return {threshold: figures.race_curve_table(curves, threshold, "population|q0.5", 0.1) for threshold in (3.5, 4.0, 6.0)}


def court_figure() -> object:
    table = figures.court_map_table(closing_summary())
    frontcourt = labelled()[labelled()["region"].ne("backcourt")]
    us, vs, labels = figures.zone_raster(fit_region_classifier(frontcourt), 1.0)
    return figures.court_map_figure(table, us, vs, *figures.zone_weights(labels, 1.0), figures.zone_anchors(frontcourt), "title", "note")


def test_race_colours_stay_apart_for_every_colour_vision_type() -> None:
    colours = [figures.RACE_COLOURS[outcome] for outcome in (*figures.RACE_SERIES, "other")]
    for name, simulation in COLOUR_VISION.items():
        for first, second in itertools.combinations(colours, 2):
            distance = float(np.linalg.norm(cielab(simulation @ linear_rgb(first)) - cielab(simulation @ linear_rgb(second))))
            assert distance >= MIN_DELTA_E, f"{first} and {second} under {name}: delta E {distance:.1f}"


def test_everything_drawn_in_both_figures_stays_inside_the_canvas(tmp_path: Path) -> None:
    value_outputs(tmp_path)
    for figure in (court_figure(), figures.race_figure(race_panels(), figures.read_value_layer(tmp_path), "title", "note")):
        figure.canvas.draw()
        drawn = figure.get_tightbbox(figure.canvas.get_renderer())
        canvas = figure.bbox_inches
        tolerance = 1 / figure.dpi
        assert drawn.x0 >= canvas.x0 - tolerance and drawn.x1 <= canvas.x1 + tolerance
        assert drawn.y0 >= canvas.y0 - tolerance and drawn.y1 <= canvas.y1 + tolerance
        figures.plt.close(figure)


def test_race_legend_and_panels_sit_below_the_title(tmp_path: Path) -> None:
    value_outputs(tmp_path)
    figure = figures.race_figure(race_panels(), figures.read_value_layer(tmp_path), "title", "note")
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    title = next(text for text in figure.texts if text.get_text() == "title").get_window_extent(renderer)
    legend = figure.legends[0].get_window_extent(renderer)
    assert legend.y1 <= title.y0
    for axis in figure.axes:
        assert axis.get_tightbbox(renderer).y1 <= legend.y0
    figures.plt.close(figure)


def edge_points() -> pd.DataFrame:
    corner_x = -figures.HALF_LENGTH_FT + 2.0
    return pd.DataFrame(
        {
            "x": [-40.75, -40.5, corner_x, corner_x + 1, corner_x, corner_x + 1, -20.0, -15.0, -30.0, -35.0],
            "y": [0.0, 0.3, -24.4, -24.0, 24.4, 24.0, 0.0, 10.0, -10.0, 8.0],
            "region": ["ra", "ra", "left corner", "left corner", "right corner", "right corner", "far", "far", "key", "key"],
        }
    )


def edge_court_figure() -> object:
    rows = [court_row(zone, 10, q, 0.55, attractor) for zone, attractor in {**EDGE_ATTRACTORS, "far": 5.0}.items() for q in QUANTILES]
    table = figures.court_map_table({**closing_summary(), "primary": {"court_map": rows}})
    points = edge_points()
    us, vs, labels = figures.zone_raster(fit_region_classifier(points), figures.RASTER_STEP_FT)
    zones, weights = figures.zone_weights(labels, figures.SMOOTHING_FT / figures.RASTER_STEP_FT)
    return figures.court_map_figure(table, us, vs, zones, weights, figures.zone_anchors(points), "title", "note")


def zone_texts(axis: object) -> list[Text]:
    return [text for text in axis.texts if text.get_text().endswith(" s")]


def test_court_fill_is_drawn_as_smooth_vector_shapes_not_a_pixel_grid() -> None:
    figure = edge_court_figure()
    court = figure.axes[0]
    assert not [artist for artist in court.get_children() if isinstance(artist, (QuadMesh, AxesImage))]
    fills = [collection for collection in court.collections if len(collection.get_paths()) and collection.get_facecolor().size]
    assert fills
    figures.plt.close(figure)


def test_court_fill_colour_of_each_zone_is_its_attractor() -> None:
    figure = edge_court_figure()
    court = figure.axes[0]
    expected = {to_hex(colour) for colour in figures.zone_colours(EDGE_ATTRACTORS).values()}
    drawn = {to_hex(collection.get_facecolor()[0]) for collection in court.collections if collection.get_facecolor().size}
    assert expected <= drawn
    figures.plt.close(figure)


def test_court_zone_labels_stay_inside_the_court_panel() -> None:
    figure = edge_court_figure()
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    court = figure.axes[0]
    frame = court.get_window_extent(renderer)
    texts = zone_texts(court)
    assert len(texts) == 5
    for text in texts:
        box = text.get_bbox_patch().get_window_extent(renderer)
        assert frame.x0 <= box.x0 and box.x1 <= frame.x1, text.get_text()
        assert frame.y0 <= box.y0 and box.y1 <= frame.y1, text.get_text()
    figures.plt.close(figure)


def test_court_zone_labels_leave_the_hoop_and_backboard_visible() -> None:
    figure = edge_court_figure()
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    court = figure.axes[0]
    hoop = [line.get_window_extent(renderer) for line in court.lines if line.get_color() == figures.INK]
    assert len(hoop) == 2
    for text in zone_texts(court):
        box = text.get_bbox_patch().get_window_extent(renderer)
        assert not any(box.overlaps(part) for part in hoop), text.get_text()
    figures.plt.close(figure)


def test_court_boundary_is_drawn_in_full_over_the_fill_edge() -> None:
    figure = edge_court_figure()
    court = figure.axes[0]
    boundary = [line for line in court.lines if len(line.get_xdata()) == len(figures.court_lines()["boundary"])]
    assert len(boundary) == 1
    assert not boundary[0].get_clip_on()
    figures.plt.close(figure)


def axis_texts(figure: object) -> str:
    parts = [
        [axis.get_title(loc="left"), axis.get_xlabel(), axis.get_ylabel(), *(text.get_text() for text in axis.texts)]
        for axis in figure.axes
    ]
    return " ".join(itertools.chain.from_iterable(parts))


def test_interval_level_in_the_labels_comes_from_the_coverage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(figures, "COVERAGE", 0.9)
    value_outputs(tmp_path)
    race = figures.race_figure(race_panels(), figures.read_value_layer(tmp_path), "title", "note")
    court = court_figure()
    for figure in (race, court):
        labels = axis_texts(figure)
        assert "90%" in labels
        assert "95%" not in labels
        figures.plt.close(figure)


def test_value_panel_says_not_causal_only_when_every_output_says_so(tmp_path: Path) -> None:
    value_outputs(tmp_path)
    figure = figures.race_figure(race_panels(), figures.read_value_layer(tmp_path), "title", "note")
    assert "not causal" in axis_texts(figure)
    figures.plt.close(figure)
    drive = json.loads((tmp_path / "drive_value.json").read_text())
    (tmp_path / "drive_value.json").write_text(json.dumps({**drive, "causal": True}))
    figure = figures.race_figure(race_panels(), figures.read_value_layer(tmp_path), "title", "note")
    assert "not causal" not in axis_texts(figure)
    figures.plt.close(figure)
