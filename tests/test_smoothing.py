from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.signal import sosfiltfilt

from advantage_race.paths import GamePaths
from advantage_race.smoothing import (
    SMOOTHED_COLUMNS,
    FrameRateError,
    _read_smoothed,
    butterworth_sos,
    detection_transitions,
    dual_pass_correction,
    frame_rate,
    load_smoothed_tracking,
    min_filter_length,
    segment_ids,
    sigma_per_axis,
    smooth_players,
)
from advantage_race.sync import DOCUMENTED_PRED_ERROR_COVERAGE
from tests.conftest import GAME_ID, game_data, pointer_text, write_aliases

FS = 25.0
HALF_POWER_GAIN = 1.0 / np.sqrt(2.0)
SEED = 3


def players_table(rows: list[tuple[int, int, int, float, float, bool]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["frameIdx", "period", "playerId", "x", "y", "isDetected"]).assign(
        teamId=10, speed=0.0, predError=1.0, run=1
    )


def test_frame_rate_is_read_from_wall_clock() -> None:
    frames = pd.DataFrame({"frameIdx": [0, 1, 2, 10, 11], "wallClock": [0, 40, 80, 400, 440]})
    assert frame_rate(frames) == 25.0


def test_frame_rate_rejects_irregular_clock() -> None:
    frames = pd.DataFrame({"frameIdx": [0, 1, 2], "wallClock": [0, 40, 90]})
    with pytest.raises(FrameRateError):
        frame_rate(frames)


def test_segments_break_on_gap_period_and_player() -> None:
    rows = [(0, 1, 7, 0.0, 0.0, True), (1, 1, 7, 0.0, 0.0, True), (3, 1, 7, 0.0, 0.0, True), (4, 2, 7, 0.0, 0.0, True)]
    rows += [(0, 1, 8, 0.0, 0.0, True), (1, 1, 8, 0.0, 0.0, True)]
    segments = segment_ids(players_table(rows))
    assert segments.tolist() == [1, 1, 2, 3, 4, 4]


def test_dual_pass_correction_matches_published_value() -> None:
    assert dual_pass_correction() == pytest.approx(0.802, abs=5e-4)


def test_dual_pass_filter_has_half_power_at_the_requested_cutoff() -> None:
    cutoff = 3.0
    t = np.arange(int(60 * FS)) / FS
    tone = np.sin(2 * np.pi * cutoff * t)
    filtered = sosfiltfilt(butterworth_sos(cutoff, FS), tone)
    middle = slice(len(t) // 4, 3 * len(t) // 4)
    gain = np.sqrt(np.mean(filtered[middle] ** 2) / np.mean(tone[middle] ** 2))
    assert gain == pytest.approx(HALF_POWER_GAIN, abs=0.02)


def test_dual_pass_filter_is_zero_lag_in_the_pass_band() -> None:
    t = np.arange(int(60 * FS)) / FS
    tone = np.sin(2 * np.pi * 0.3 * t)
    filtered = sosfiltfilt(butterworth_sos(3.0, FS), tone)
    middle = slice(len(t) // 4, 3 * len(t) // 4)
    lags = np.arange(-5, 6)
    correlation = [np.dot(np.roll(filtered, lag)[middle], tone[middle]) for lag in lags]
    assert lags[int(np.argmax(correlation))] == 0


def test_sigma_reproduces_documented_coverage_for_isotropic_gaussian_error() -> None:
    rng = np.random.default_rng(SEED)
    pred_error = 2.0
    sigma = float(sigma_per_axis(np.array([pred_error]))[0])
    radial = np.hypot(rng.normal(0, sigma, 200_000), rng.normal(0, sigma, 200_000))
    assert float((radial <= pred_error).mean()) == pytest.approx(DOCUMENTED_PRED_ERROR_COVERAGE, abs=0.005)


def test_per_axis_reading_reproduces_documented_coverage_on_one_coordinate() -> None:
    rng = np.random.default_rng(SEED)
    pred_error = 2.0
    sigma = float(sigma_per_axis(np.array([pred_error]), reading="per_axis")[0])
    assert float((np.abs(rng.normal(0, sigma, 200_000)) <= pred_error).mean()) == pytest.approx(DOCUMENTED_PRED_ERROR_COVERAGE, abs=0.005)


def test_pred_error_readings_change_scale_but_not_relative_weights() -> None:
    pred_error = np.array([0.5, 0.9, 4.4])
    radial = 1.0 / sigma_per_axis(pred_error) ** 2
    per_axis = 1.0 / sigma_per_axis(pred_error, reading="per_axis") ** 2
    assert np.allclose(radial / radial.sum(), per_axis / per_axis.sum())
    assert not np.allclose(radial, per_axis)


def test_detection_transitions_mark_both_sides_of_a_switch() -> None:
    flags = detection_transitions(np.array([True, True, False, False, True]))
    assert flags.tolist() == [False, True, True, True, True]


def test_smoothing_keeps_constant_velocity_and_zero_acceleration() -> None:
    frames = int(10 * FS)
    rows = [(i, 1, 7, 1.0 + 0.2 * i, -3.0 + 0.1 * i, True) for i in range(frames)]
    smoothed = smooth_players(players_table(rows), FS, 5.0, {}, {}, np.inf)
    assert list(smoothed.columns) == SMOOTHED_COLUMNS
    middle = smoothed.iloc[frames // 4 : 3 * frames // 4]
    assert np.allclose(middle["vx"], 0.2 * FS, atol=1e-6)
    assert np.allclose(middle["vy"], 0.1 * FS, atol=1e-6)
    assert np.allclose(middle["accel"], 0.0, atol=1e-6)


def test_segment_shorter_than_filter_padding_is_left_raw_and_flagged() -> None:
    shortest = min_filter_length(butterworth_sos(3.0, FS))
    rows = [(i, 1, 7, float(i), 0.0, True) for i in range(shortest - 1)]
    smoothed = smooth_players(players_table(rows), FS, 3.0, {}, {}, np.inf)
    assert not smoothed["smoothed"].any()
    assert smoothed["speed"].isna().all()
    assert smoothed["x"].tolist() == smoothed["x_raw"].tolist()


KNOT_SPACING_FRAMES = 2.5


def keyframed_positions(count: int, phase: float, freq: float) -> tuple[np.ndarray, np.ndarray]:
    knots = np.arange(-KNOT_SPACING_FRAMES, count + KNOT_SPACING_FRAMES, KNOT_SPACING_FRAMES)
    seconds = knots / FS
    frames = np.arange(count)
    x = np.interp(frames, knots, 20 * np.sin(2 * np.pi * freq * seconds + phase))
    y = np.interp(frames, knots, 10 * np.cos(2 * np.pi * freq * seconds + phase))
    return x, y


def synthetic_player(pid: int, frame: int, positions: tuple[np.ndarray, np.ndarray]) -> dict[str, object]:
    x, y = positions
    detected = int(frame % 50 < 40)
    return {"xyz": [x[frame], y[frame], 0.0], "speed": 1.0, "jersey": "1", "playerId": pid, "isDetected": detected, "predError": 0.5}


def synthetic_tracking_frames(count: int) -> list[dict[str, object]]:
    rng = np.random.default_rng(SEED)
    positions = {pid: keyframed_positions(count, rng.uniform(0, 2 * np.pi), rng.uniform(0.1, 0.5)) for pid in (101, 102, 201, 202)}
    frames: list[dict[str, object]] = []
    for frame in range(count):
        frames.append(
            {
                "frameIdx": frame,
                "wallClock": frame * 40,
                "gameClock": 600.0,
                "gameClockStopped": False,
                "period": 1,
                "shotClock": 24.0,
                "homePlayers": [synthetic_player(pid, frame, positions[pid]) for pid in (101, 102)],
                "awayPlayers": [synthetic_player(pid, frame, positions[pid]) for pid in (201, 202)],
                "ball": {"xyz": [0.0, 0.0, 5.0], "speed": 2.0, "isDetected": 1.0, "predError": 1.0},
            }
        )
    return frames


def write_synthetic_game(tmp_path: Path) -> GamePaths:
    paths = GamePaths(tmp_path, GAME_ID)
    paths.raw_dir.mkdir(parents=True)
    with gzip.open(paths.tracking, "wt") as handle:
        for frame in synthetic_tracking_frames(int(40 * FS)):
            handle.write(json.dumps(frame) + "\n")
    paths.tracking_pointer.write_text(pointer_text(paths.tracking.read_bytes()))
    paths.game_data.write_text(json.dumps(game_data()))
    write_aliases(tmp_path)
    return paths


def test_load_smoothed_tracking_writes_and_reuses_cache(tmp_path: Path) -> None:
    paths = write_synthetic_game(tmp_path)
    first = load_smoothed_tracking(paths)
    assert first.frame_rate == FS
    assert first.source_rate_hz == pytest.approx(FS / KNOT_SPACING_FRAMES)
    assert first.cutoff_hz == pytest.approx(first.source_rate_hz / 2)
    assert first.players["smoothed"].all()
    cached_files = sorted(path.name for path in paths.smoothed_dir.iterdir())
    assert len(cached_files) == 3
    second = load_smoothed_tracking(paths)
    pd.testing.assert_frame_equal(first.players, second.players)
    assert second.cutoff_hz == first.cutoff_hz
    assert second.glitch == first.glitch
    assert sorted(path.name for path in paths.smoothed_dir.iterdir()) == cached_files


def test_corrupt_smoothed_cache_is_deleted_and_rebuilt(tmp_path: Path) -> None:
    paths = write_synthetic_game(tmp_path)
    first = load_smoothed_tracking(paths)
    files = {path.name.split("_")[0]: path for path in paths.smoothed_dir.iterdir()}
    files["players"].write_bytes(b"not parquet")
    assert _read_smoothed(files["players"], files["runs"], files["meta"]) is None
    assert not any(path.exists() for path in files.values())
    second = load_smoothed_tracking(paths)
    pd.testing.assert_frame_equal(first.players, second.players)
