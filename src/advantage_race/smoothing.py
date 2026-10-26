from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.signal import butter, sosfiltfilt
from scipy.stats import norm

from advantage_race.acquisition import parse_lfs_pointer
from advantage_race.io_utils import part_path, write_text_atomic
from advantage_race.keyframes import (
    GlitchRule,
    SegmentKnots,
    consensus_rate,
    glitch_frames,
    glitch_rule,
    keyframe_runs,
    knot_acceleration,
    live_runs,
    segment_knots,
)
from advantage_race.loaders import PARQUET_COMPRESSION, TrackingData, cache_key, load_game_data, load_tracking
from advantage_race.paths import GamePaths
from advantage_race.sync import DOCUMENTED_PRED_ERROR_COVERAGE

PredErrorReading = Literal["radial", "per_axis"]

AXES = ("x", "y")
MS_PER_SECOND = 1000.0
BUTTERWORTH_ORDER = 2
FILTER_PASSES = 2
SMOOTHING_VERSION = 2
DEFAULT_PRED_ERROR_READING: PredErrorReading = "radial"
SEGMENT_KEY = ["playerId", "frameIdx"]
SMOOTHED_COLUMNS = [
    "frameIdx",
    "period",
    "teamId",
    "playerId",
    "run",
    "segment",
    "x",
    "y",
    "vx",
    "vy",
    "speed",
    "accel",
    "x_raw",
    "y_raw",
    "speed_delivered",
    "isDetected",
    "predError",
    "sigma",
    "detection_transition",
    "glitch",
    "smoothed",
]


class FrameRateError(ValueError):
    pass


def dual_pass_correction(passes: int = FILTER_PASSES, order: int = BUTTERWORTH_ORDER) -> float:
    return float((2.0 ** (1.0 / passes) - 1.0) ** (1.0 / (2.0 * order)))


def frame_rate(frames: pd.DataFrame) -> float:
    ordered = frames.sort_values("frameIdx")
    step = ordered["frameIdx"].diff()
    clock_step = ordered["wallClock"].diff()[step == 1].unique()
    if len(clock_step) != 1 or clock_step[0] <= 0:
        raise FrameRateError(f"wallClock step between consecutive frames is not unique: {sorted(clock_step.tolist())}")
    return MS_PER_SECOND / float(clock_step[0])


def segment_ids(players: pd.DataFrame) -> pd.Series:
    ordered = players.sort_values(SEGMENT_KEY)
    starts = (
        (ordered["playerId"] != ordered["playerId"].shift())
        | (ordered["period"] != ordered["period"].shift())
        | (ordered["frameIdx"].diff() != 1)
    )
    return starts.cumsum().astype("int64").reindex(players.index)


def butterworth_sos(cutoff_hz: float, fs: float) -> np.ndarray:
    design = fs / np.pi * np.arctan(np.tan(np.pi * cutoff_hz / fs) / dual_pass_correction())
    return np.asarray(butter(BUTTERWORTH_ORDER, design / (fs / 2.0), output="sos"))


def min_filter_length(sos: np.ndarray) -> int:
    zero_b2 = int((sos[:, 2] == 0).sum())
    zero_a2 = int((sos[:, 5] == 0).sum())
    return 3 * (2 * len(sos) + 1 - min(zero_b2, zero_a2)) + 1


def iter_segments(players: pd.DataFrame, segments: pd.Series) -> Iterator[tuple[int, pd.DataFrame]]:
    ordered = players.assign(segment=segments).sort_values(["segment", "frameIdx"])
    for segment, group in ordered.groupby("segment", sort=False):
        yield int(segment), group


def pred_error_quantile(coverage: float, reading: PredErrorReading) -> float:
    if reading == "radial":
        return float(np.sqrt(-2.0 * np.log(1.0 - coverage)))
    if reading == "per_axis":
        return float(norm.ppf((1.0 + coverage) / 2.0))
    raise ValueError(f"unknown predError reading: {reading}")


def sigma_per_axis(
    pred_error: pd.Series | np.ndarray,
    coverage: float = DOCUMENTED_PRED_ERROR_COVERAGE,
    reading: PredErrorReading = DEFAULT_PRED_ERROR_READING,
) -> np.ndarray:
    return np.asarray(pred_error, dtype=float) / pred_error_quantile(coverage, reading)


def detection_transitions(detected: np.ndarray) -> np.ndarray:
    change = np.zeros(len(detected), dtype=bool)
    if len(detected) < 2:
        return change
    switched = detected[1:] != detected[:-1]
    change[1:] |= switched
    change[:-1] |= switched
    return change


def derivatives(x: np.ndarray, y: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dt = 1.0 / fs
    vx = np.gradient(x, dt)
    vy = np.gradient(y, dt)
    speed = np.hypot(vx, vy)
    accel = np.gradient(speed, dt)
    return vx, vy, speed, accel


def smooth_segment(x: np.ndarray, y: np.ndarray, fs: float, cutoff_hz: float) -> dict[str, np.ndarray]:
    sos = butterworth_sos(cutoff_hz, fs)
    if len(x) < min_filter_length(sos):
        nan = np.full(len(x), np.nan)
        return {"x": x, "y": y, "vx": nan, "vy": nan, "speed": nan, "accel": nan, "smoothed": np.zeros(len(x), dtype=bool)}
    xs = sosfiltfilt(sos, x)
    ys = sosfiltfilt(sos, y)
    vx, vy, speed, accel = derivatives(xs, ys, fs)
    return {"x": xs, "y": ys, "vx": vx, "vy": vy, "speed": speed, "accel": accel, "smoothed": np.ones(len(x), dtype=bool)}


def with_runs(tracking: TrackingData) -> pd.DataFrame:
    runs = live_runs(tracking.frames)
    return tracking.players.assign(run=runs.reindex(tracking.players["frameIdx"].to_numpy()).to_numpy())


def knots_by_segment(players: pd.DataFrame, runs: pd.DataFrame) -> dict[int, SegmentKnots]:
    cadence = runs.set_index("run")
    result: dict[int, SegmentKnots] = {}
    for segment, group in iter_segments(players, segment_ids(players)):
        knots = segment_knots(group, segment, cadence.loc[int(group["run"].iloc[0])])
        if knots is not None:
            result[segment] = knots
    return result


@dataclass(frozen=True)
class SmoothedTracking:
    players: pd.DataFrame
    frame_rate: float
    source_rate_hz: float
    cutoff_hz: float
    runs: pd.DataFrame
    glitch: GlitchRule
    zero_tolerance: float
    pred_error_reading: PredErrorReading


def smooth_players(
    players: pd.DataFrame,
    fs: float,
    cutoff_hz: float,
    knots: Mapping[int, SegmentKnots],
    accelerations: Mapping[int, np.ndarray],
    glitch_threshold: float,
    reading: PredErrorReading = DEFAULT_PRED_ERROR_READING,
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for segment, group in iter_segments(players, segment_ids(players)):
        frames = group["frameIdx"].to_numpy()
        x = group["x"].to_numpy(dtype=float)
        y = group["y"].to_numpy(dtype=float)
        detected = group["isDetected"].to_numpy(dtype=bool)
        pred_error = group["predError"].to_numpy(dtype=float)
        smoothed = smooth_segment(x, y, fs, cutoff_hz)
        glitch = (
            glitch_frames(frames, knots[segment], accelerations[segment], glitch_threshold)
            if segment in knots
            else np.zeros(len(frames), dtype=bool)
        )
        parts.append(
            pd.DataFrame(
                {
                    "frameIdx": frames,
                    "period": group["period"].to_numpy(),
                    "teamId": group["teamId"].to_numpy(),
                    "playerId": group["playerId"].to_numpy(),
                    "run": group["run"].to_numpy(),
                    "segment": segment,
                    "x": smoothed["x"],
                    "y": smoothed["y"],
                    "vx": smoothed["vx"],
                    "vy": smoothed["vy"],
                    "speed": smoothed["speed"],
                    "accel": smoothed["accel"],
                    "x_raw": x,
                    "y_raw": y,
                    "speed_delivered": group["speed"].to_numpy(dtype=float),
                    "isDetected": detected,
                    "predError": pred_error,
                    "sigma": sigma_per_axis(pred_error, reading=reading),
                    "detection_transition": detection_transitions(detected),
                    "glitch": glitch,
                    "smoothed": smoothed["smoothed"],
                }
            )
        )
    if not parts:
        return pd.DataFrame({column: pd.Series(dtype=float) for column in SMOOTHED_COLUMNS})
    return pd.concat(parts, ignore_index=True)[SMOOTHED_COLUMNS]


def smooth_tracking(tracking: TrackingData, reading: PredErrorReading = DEFAULT_PRED_ERROR_READING) -> SmoothedTracking:
    fs = frame_rate(tracking.frames)
    players = with_runs(tracking)
    detected_runs, tolerance = keyframe_runs(players, fs, AXES)
    rate, runs = consensus_rate(detected_runs)
    knots = knots_by_segment(players, runs)
    accelerations = {segment: knot_acceleration(knot_set, rate) for segment, knot_set in knots.items()}
    rule = glitch_rule(np.concatenate(list(accelerations.values())))
    cutoff = rate / 2.0
    table = smooth_players(players, fs, cutoff, knots, accelerations, rule.threshold, reading)
    return SmoothedTracking(table, fs, rate, cutoff, runs, rule, tolerance, reading)


def smoothed_key(tracking_key: str, reading: PredErrorReading) -> str:
    return f"{tracking_key}_s{SMOOTHING_VERSION}_{reading}"


def _remove(paths: tuple[Path, ...]) -> None:
    for path in paths:
        path.unlink(missing_ok=True)


def _read_smoothed(players_path: Path, runs_path: Path, meta_path: Path) -> SmoothedTracking | None:
    paths = (players_path, runs_path, meta_path)
    if not all(path.is_file() for path in paths):
        return None
    try:
        players = pd.read_parquet(players_path)
        runs = pd.read_parquet(runs_path)
        meta = json.loads(meta_path.read_text())
        rule = GlitchRule(**meta["glitch"])
        result = SmoothedTracking(
            players,
            float(meta["frame_rate"]),
            float(meta["source_rate_hz"]),
            float(meta["cutoff_hz"]),
            runs.assign(knot_offsets=runs["knot_offsets"].map(list)),
            rule,
            float(meta["zero_tolerance"]),
            meta["pred_error_reading"],
        )
    except (OSError, ValueError, KeyError, TypeError, pa.ArrowException):
        _remove(paths)
        return None
    if list(players.columns) != SMOOTHED_COLUMNS:
        _remove(paths)
        return None
    return result


def _write_table(table: pd.DataFrame, destination: Path) -> None:
    partial = part_path(destination)
    table.to_parquet(partial, index=False, compression=PARQUET_COMPRESSION)
    partial.replace(destination)


def _meta(result: SmoothedTracking) -> dict[str, Any]:
    return {
        "frame_rate": result.frame_rate,
        "source_rate_hz": result.source_rate_hz,
        "cutoff_hz": result.cutoff_hz,
        "zero_tolerance": result.zero_tolerance,
        "pred_error_reading": result.pred_error_reading,
        "glitch": asdict(result.glitch),
    }


def load_smoothed_tracking(
    paths: GamePaths,
    game_data: dict[str, Any] | None = None,
    aliases: Mapping[int, int] | None = None,
    reading: PredErrorReading = DEFAULT_PRED_ERROR_READING,
) -> SmoothedTracking:
    source_game_data = game_data if game_data is not None else load_game_data(paths, aliases)
    tracking = load_tracking(paths, source_game_data, aliases)
    key = smoothed_key(cache_key(parse_lfs_pointer(paths.tracking_pointer.read_text()).oid, source_game_data), reading)
    players_path = paths.smoothed("players", key)
    runs_path = paths.smoothed("runs", key)
    meta_path = paths.smoothed_meta(key)
    cached = _read_smoothed(players_path, runs_path, meta_path)
    if cached is not None:
        return cached
    result = smooth_tracking(tracking, reading)
    paths.smoothed_dir.mkdir(parents=True, exist_ok=True)
    _write_table(result.players, players_path)
    _write_table(result.runs, runs_path)
    write_text_atomic(meta_path, json.dumps(_meta(result)))
    keep = {players_path, runs_path, meta_path}
    for stale in paths.smoothed_dir.iterdir():
        if stale not in keep:
            stale.unlink(missing_ok=True)
    return result
