from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MIN_CADENCE_PERIOD_FRAMES = 2
MAX_INTERPOLATED_FRAMES_PER_KNOT = 2
MODIFIED_Z_SCALE = 0.6745
MODIFIED_Z_OUTLIER = 3.5
RUN_COLUMNS = ["run", "first_frame", "last_frame", "period_frames", "knot_offsets", "knot_rate_hz", "detected"]


class KeyframeError(ValueError):
    pass


def live_runs(frames: pd.DataFrame) -> pd.Series:
    ordered = frames.sort_values("frameIdx")
    live = (ordered["n_home"].astype(int) + ordered["n_away"].astype(int) > 0).to_numpy()
    frame = ordered["frameIdx"].to_numpy()
    period = ordered["period"].to_numpy()
    continues = np.r_[False, live[:-1] & (np.diff(frame) == 1) & (period[1:] == period[:-1])]
    run = np.cumsum(live & ~continues)
    run[~live] = 0
    return pd.Series(run, index=pd.Index(frame, name="frameIdx"), name="run")


def relative_second_differences(values: np.ndarray) -> np.ndarray:
    if len(values) < 3:
        return np.empty(0)
    second = np.abs(values[2:] - 2.0 * values[1:-1] + values[:-2])
    scale = np.maximum.reduce([np.abs(values[2:]), np.abs(values[1:-1]), np.abs(values[:-2])])
    return np.divide(second, scale, out=np.zeros(len(second)), where=scale > 0)


def zero_gap(relative: np.ndarray) -> tuple[float, float]:
    logs = np.unique(np.log10(relative[relative > 0]))
    if len(logs) < 2:
        raise KeyframeError("not enough non-zero second differences to separate rounding from movement")
    widest = int(np.argmax(np.diff(logs)))
    return float(logs[widest]), float(logs[widest + 1])


def zero_tolerance(relative: np.ndarray) -> float:
    low, high = zero_gap(relative)
    return float(10.0 ** ((low + high) / 2.0))


@dataclass(frozen=True)
class SecondDifferences:
    run: np.ndarray
    centre_frame: np.ndarray
    relative: np.ndarray


def second_differences(tracks: pd.DataFrame, axes: tuple[str, ...]) -> SecondDifferences:
    ordered = tracks.sort_values(["run", "playerId", "frameIdx"])
    frame = ordered["frameIdx"].to_numpy()
    run = ordered["run"].to_numpy()
    player = ordered["playerId"].to_numpy()
    same = (frame[2:] - frame[:-2] == 2) & (player[2:] == player[:-2]) & (run[2:] == run[:-2])
    relative = [relative_second_differences(ordered[axis].to_numpy(dtype=float))[same] for axis in axes]
    return SecondDifferences(
        run=np.tile(run[1:-1][same], len(axes)),
        centre_frame=np.tile(frame[1:-1][same], len(axes)),
        relative=np.concatenate(relative),
    )


def phase_zero_shares(centre_frame: np.ndarray, is_zero: np.ndarray, period: int) -> np.ndarray | None:
    phase = centre_frame % period
    counts = np.bincount(phase, minlength=period)
    if (counts == 0).any():
        return None
    return np.bincount(phase, weights=is_zero.astype(float), minlength=period) / counts


def split_at_widest_gap(shares: np.ndarray) -> tuple[np.ndarray, float]:
    ordered = np.sort(shares)
    gaps = np.diff(ordered)
    widest = int(np.argmax(gaps))
    return shares > ordered[widest], float(gaps[widest])


def fundamental_period(pattern: np.ndarray) -> int:
    period = len(pattern)
    for candidate in range(1, period + 1):
        if period % candidate == 0 and np.array_equal(pattern, np.tile(pattern[:candidate], period // candidate)):
            return candidate
    return period


def knot_offsets(zero: np.ndarray) -> tuple[float, ...] | None:
    period = len(zero)
    if zero.all() or not zero.any():
        return None
    start = int(np.argmax(zero))
    rotated = np.roll(~zero, -start)
    offsets: list[float] = []
    index = 0
    while index < period:
        if not rotated[index]:
            index += 1
            continue
        length = 1
        while index + length < period and rotated[index + length]:
            length += 1
        if length > MAX_INTERPOLATED_FRAMES_PER_KNOT:
            return None
        offsets.append(float((start + index + (length - 1) / 2.0) % period))
        index += length
    ordered = sorted(offsets)
    gaps = np.diff(np.r_[ordered, ordered[0] + period])
    if not np.allclose(gaps, gaps[0]):
        return None
    return tuple(ordered)


@dataclass(frozen=True)
class RunCadence:
    period_frames: int
    offsets: tuple[float, ...]


def detect_cadence(centre_frame: np.ndarray, is_zero: np.ndarray, max_period: int) -> RunCadence | None:
    best: tuple[float, np.ndarray] | None = None
    for period in range(MIN_CADENCE_PERIOD_FRAMES, max_period + 1):
        shares = phase_zero_shares(centre_frame, is_zero, period)
        if shares is None:
            break
        pattern, gap = split_at_widest_gap(shares)
        if best is None or gap > best[0]:
            best = (gap, pattern)
    if best is None:
        return None
    pattern = best[1][: fundamental_period(best[1])]
    offsets = knot_offsets(pattern)
    return None if offsets is None else RunCadence(len(pattern), offsets)


def keyframe_runs(tracks: pd.DataFrame, fs: float, axes: tuple[str, ...], max_period: int | None = None) -> tuple[pd.DataFrame, float]:
    differences = second_differences(tracks, axes)
    tolerance = zero_tolerance(differences.relative)
    is_zero = differences.relative <= tolerance
    limit = int(fs) if max_period is None else max_period
    bounds = tracks.groupby("run")["frameIdx"].agg(["min", "max"])
    order = np.argsort(differences.run, kind="stable")
    run_sorted = differences.run[order]
    starts = np.searchsorted(run_sorted, bounds.index.to_numpy(), side="left")
    ends = np.searchsorted(run_sorted, bounds.index.to_numpy(), side="right")
    rows: list[dict[str, object]] = []
    for (run, row), start, end in zip(bounds.iterrows(), starts, ends, strict=True):
        selected = order[start:end]
        cadence = detect_cadence(differences.centre_frame[selected], is_zero[selected], limit) if len(selected) else None
        rows.append(
            {
                "run": int(run),
                "first_frame": int(row["min"]),
                "last_frame": int(row["max"]),
                "period_frames": cadence.period_frames if cadence else 0,
                "knot_offsets": list(cadence.offsets) if cadence else [],
                "knot_rate_hz": len(cadence.offsets) * fs / cadence.period_frames if cadence else np.nan,
                "detected": cadence is not None,
            }
        )
    return pd.DataFrame(rows, columns=RUN_COLUMNS), tolerance


def consensus_rate(runs: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    detected = runs[runs["detected"]]
    if detected.empty:
        raise KeyframeError("no run has a detectable keyframe cadence")
    frames_by_rate = (detected["last_frame"] - detected["first_frame"] + 1).groupby(detected["knot_rate_hz"]).sum()
    rate = float(frames_by_rate.idxmax())
    agrees = runs["detected"] & np.isclose(runs["knot_rate_hz"], rate)
    return rate, runs.assign(detected=agrees)


def knot_times(first: int, last: int, period: int, offsets: list[float]) -> np.ndarray:
    times = [np.arange(first + (offset - first) % period, last + 1, period, dtype=float) for offset in offsets]
    return np.sort(np.concatenate(times)) if times else np.empty(0)


def knot_values(frames: np.ndarray, values: np.ndarray, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    base = np.floor(times).astype(int) - int(frames[0])
    fraction = times - np.floor(times)
    count = len(frames)
    integer = fraction == 0
    left = ~integer & (base >= 1) & (base + 1 < count)
    right = ~integer & ~left & (base >= 0) & (base + 2 < count)
    usable = integer | left | right
    result = np.full(len(times), np.nan)
    result[integer] = values[base[integer]]
    result[left] = values[base[left]] + fraction[left] * (values[base[left]] - values[base[left] - 1])
    result[right] = values[base[right] + 1] - (1.0 - fraction[right]) * (values[base[right] + 2] - values[base[right] + 1])
    return times[usable], result[usable]


def half_knot_disagreement(frames: np.ndarray, values: np.ndarray, times: np.ndarray) -> np.ndarray:
    base = np.floor(times).astype(int) - int(frames[0])
    fraction = times - np.floor(times)
    both = (fraction > 0) & (base >= 1) & (base + 2 < len(frames))
    index = base[both]
    share = fraction[both]
    left = values[index] + share * (values[index] - values[index - 1])
    right = values[index + 1] - (1.0 - share) * (values[index + 2] - values[index + 1])
    scale = np.maximum.reduce([np.abs(values[index + offset]) for offset in (-1, 0, 1, 2)])
    return np.divide(np.abs(left - right), scale, out=np.zeros(len(left)), where=scale > 0)


@dataclass(frozen=True)
class SegmentKnots:
    segment: int
    times: np.ndarray
    x: np.ndarray
    y: np.ndarray


def segment_knots(group: pd.DataFrame, segment: int, cadence: pd.Series, axes: tuple[str, str] = ("x", "y")) -> SegmentKnots | None:
    if not bool(cadence["detected"]):
        return None
    frames = group["frameIdx"].to_numpy()
    times = knot_times(int(frames[0]), int(frames[-1]), int(cadence["period_frames"]), list(cadence["knot_offsets"]))
    knot_x_times, knot_x = knot_values(frames, group[axes[0]].to_numpy(dtype=float), times)
    _, knot_y = knot_values(frames, group[axes[1]].to_numpy(dtype=float), times)
    return SegmentKnots(segment, knot_x_times, knot_x, knot_y)


def modified_z_scores(values: np.ndarray) -> tuple[np.ndarray, float, float]:
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    if mad == 0:
        raise KeyframeError("median absolute deviation is zero; modified z-scores are undefined")
    return MODIFIED_Z_SCALE * (values - median) / mad, median, mad


def knot_acceleration(knots: SegmentKnots, knot_rate: float) -> np.ndarray:
    if len(knots.times) < 3:
        return np.empty(0)
    step = 1.0 / knot_rate
    ax = (knots.x[2:] - 2.0 * knots.x[1:-1] + knots.x[:-2]) / step**2
    ay = (knots.y[2:] - 2.0 * knots.y[1:-1] + knots.y[:-2]) / step**2
    return np.hypot(ax, ay)


@dataclass(frozen=True)
class GlitchRule:
    log_median: float
    log_mad: float
    threshold: float
    n_knots: int
    n_zero_acceleration: int


def glitch_rule(accelerations: np.ndarray) -> GlitchRule:
    positive = accelerations[accelerations > 0]
    _, median, mad = modified_z_scores(np.log(positive))
    threshold = float(np.exp(median + MODIFIED_Z_OUTLIER * mad / MODIFIED_Z_SCALE))
    return GlitchRule(median, mad, threshold, len(accelerations), int((accelerations == 0).sum()))


def glitch_frames(frames: np.ndarray, knots: SegmentKnots, accelerations: np.ndarray, threshold: float) -> np.ndarray:
    flags = np.zeros(len(frames), dtype=bool)
    last = len(knots.times) - 1
    for index in np.nonzero(accelerations > threshold)[0] + 1:
        start = -np.inf if index - 1 == 0 else knots.times[index - 1]
        end = np.inf if index + 1 == last else knots.times[index + 1]
        flags |= (frames > start) & (frames < end)
    return flags
