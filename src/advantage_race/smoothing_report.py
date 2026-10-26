from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline, UnivariateSpline
from scipy.optimize import curve_fit
from scipy.signal import sosfiltfilt, welch
from scipy.stats import probplot, skew

from advantage_race.keyframes import (
    MODIFIED_Z_OUTLIER,
    MODIFIED_Z_SCALE,
    SegmentKnots,
    consensus_rate,
    half_knot_disagreement,
    keyframe_runs,
    knot_acceleration,
    knot_times,
    live_runs,
    modified_z_scores,
    second_differences,
    zero_gap,
)
from advantage_race.loaders import TrackingData
from advantage_race.smoothing import (
    AXES,
    SmoothedTracking,
    butterworth_sos,
    derivatives,
    detection_transitions,
    dual_pass_correction,
    iter_segments,
    knots_by_segment,
    min_filter_length,
    segment_ids,
    sigma_per_axis,
    smooth_segment,
    with_runs,
)

METRES_PER_FOOT = 0.3048
SECONDS_PER_HOUR = 3600.0
METRES_PER_KILOMETRE = 1000.0
COMPETITION_MAX_SPEED_KMH = 24.5
COMPETITION_MAX_SPEED_SD_KMH = 1.7
FASTEST_CLUSTER_PEAK_SPEED_KMH = 28.8
UNIFORM_QUANTISATION_VARIANCE_DIVISOR = 12.0
SPECTRUM_RESOLUTION_HZ = 0.1
REPORT_FREQUENCIES_HZ = (0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 12.0)
QUANTILES = (0.5, 0.95, 0.99, 0.999)
RESIDUAL_GRID_POINTS = 101
RESIDUAL_GRID_START_FRACTION_OF_NYQUIST = 0.01
TAIL_END_FRACTION = 0.95
TAIL_START_LIFETIMES = 3.0
HOLDOUT_STRIDE = 2
PROBE_HOLD_S = 2.5
PROBE_DETECTED_SHARE = 0.8
PROBE_GRID_STEP_S = 0.1
PROBE_BASELINE_S = 0.2
PROBE_BOOTSTRAP = 300
PROBE_SEED = 7
METHOD_COLUMNS = ["frameIdx", "period", "teamId", "playerId", "x", "y", "speed", "accel", "isDetected", "detection_transition", "glitch"]
METHODS = ("raw", "butterworth_winter", "butterworth_source", "cubic_keyframes", "butterworth_source_no_glitch")


class ResidualAnalysisError(ValueError):
    pass


def kmh_to_ft_per_s(value: float) -> float:
    return value * METRES_PER_KILOMETRE / SECONDS_PER_HOUR / METRES_PER_FOOT


@dataclass(frozen=True)
class Spectrum:
    frequencies: np.ndarray
    detected: np.ndarray
    extrapolated: np.ndarray
    n_detected_runs: int
    n_extrapolated_runs: int


def position_spectrum(players: pd.DataFrame, fs: float) -> Spectrum:
    window = int(round(fs / SPECTRUM_RESOLUTION_HZ))
    segments = segment_ids(players)
    runs: dict[bool, list[np.ndarray]] = {True: [], False: []}
    frequencies = np.empty(0)
    for _, group in iter_segments(players, segments):
        detected = group["isDetected"].to_numpy(dtype=bool)
        run_id = np.r_[0, np.cumsum(detected[1:] != detected[:-1])]
        for run in np.unique(run_id):
            rows = run_id == run
            if rows.sum() < window:
                continue
            for axis in AXES:
                frequencies, power = welch(group[axis].to_numpy(dtype=float)[rows], fs=fs, nperseg=window, detrend="linear")
                runs[bool(detected[rows][0])].append(power)
    empty = np.full(len(frequencies), np.nan)
    return Spectrum(
        frequencies=frequencies,
        detected=np.mean(runs[True], axis=0) if runs[True] else empty,
        extrapolated=np.mean(runs[False], axis=0) if runs[False] else empty,
        n_detected_runs=len(runs[True]) // len(AXES),
        n_extrapolated_runs=len(runs[False]) // len(AXES),
    )


def white_noise_level(pred_error: pd.Series, fs: float) -> float:
    return float(2.0 * np.mean(sigma_per_axis(pred_error) ** 2) / fs)


def residual_grid(fs: float) -> np.ndarray:
    nyquist = fs / 2.0
    return np.linspace(
        nyquist * RESIDUAL_GRID_START_FRACTION_OF_NYQUIST, nyquist * dual_pass_correction(), RESIDUAL_GRID_POINTS, endpoint=False
    )


def residual_curve(segments: list[np.ndarray], fs: float, freqs: np.ndarray) -> np.ndarray:
    squared = np.zeros(len(freqs))
    count = 0
    for index, cutoff in enumerate(freqs):
        sos = butterworth_sos(float(cutoff), fs)
        shortest = min_filter_length(sos)
        for values in segments:
            if len(values) < shortest:
                continue
            squared[index] += float(np.sum((sosfiltfilt(sos, values) - values) ** 2))
            if index == 0:
                count += len(values)
    if count == 0:
        raise ResidualAnalysisError("no segment is long enough for the residual analysis")
    return np.sqrt(squared / count)


@dataclass(frozen=True)
class ResidualAnalysis:
    cutoff_hz: float
    noise_rms: float
    tail_start_hz: float
    tail_end_hz: float
    tail_slope: float


def winter_cutoff(freqs: np.ndarray, residuals: np.ndarray) -> ResidualAnalysis:
    tail_end = int(TAIL_END_FRACTION * (len(freqs) - 1))
    distance = np.abs(residuals[: tail_end + 1] - residuals[tail_end])
    positive = distance > 0
    decay, _ = np.polyfit(freqs[: tail_end + 1][positive], np.log(distance[positive]), 1)
    if decay >= 0:
        raise ResidualAnalysisError("residuals do not decay with cutoff frequency")
    start_candidates = np.nonzero(freqs >= -TAIL_START_LIFETIMES / decay)[0]
    if not len(start_candidates) or start_candidates[0] >= tail_end - 1:
        raise ResidualAnalysisError("no residual tail to fit")
    tail_start = int(start_candidates[0])
    slope, intercept = np.polyfit(freqs[tail_start:tail_end], residuals[tail_start:tail_end], 1)
    roots = UnivariateSpline(freqs, residuals - intercept, s=0).roots()
    if not len(roots):
        raise ResidualAnalysisError("residual curve never reaches the noise intercept")
    return ResidualAnalysis(
        cutoff_hz=float(roots[0]),
        noise_rms=float(intercept),
        tail_start_hz=float(freqs[tail_start]),
        tail_end_hz=float(freqs[tail_end]),
        tail_slope=float(slope),
    )


def player_residual_analyses(players: pd.DataFrame, fs: float) -> pd.DataFrame:
    segments = segment_ids(players)
    freqs = residual_grid(fs)
    rows: list[dict[str, float]] = []
    for player_id, group in players.groupby("playerId"):
        for axis in AXES:
            values = [part[axis].to_numpy(dtype=float) for _, part in iter_segments(group, segments.loc[group.index])]
            try:
                analysis = winter_cutoff(freqs, residual_curve(values, fs, freqs))
            except ResidualAnalysisError:
                continue
            rows.append({"playerId": int(player_id), "axis": axis, **asdict(analysis)})
    return pd.DataFrame(rows, columns=["playerId", "axis", *ResidualAnalysis.__dataclass_fields__])


def winter_game_cutoff(analyses: pd.DataFrame) -> float:
    return float(analyses["cutoff_hz"].median())


def _method_frame(group: pd.DataFrame, x: np.ndarray, y: np.ndarray, speed: np.ndarray, accel: np.ndarray) -> pd.DataFrame:
    detected = group["isDetected"].to_numpy(dtype=bool)
    return pd.DataFrame(
        {
            "frameIdx": group["frameIdx"].to_numpy(),
            "period": group["period"].to_numpy(),
            "teamId": group["teamId"].to_numpy(),
            "playerId": group["playerId"].to_numpy(),
            "x": x,
            "y": y,
            "speed": speed,
            "accel": accel,
            "isDetected": detected,
            "detection_transition": detection_transitions(detected),
            "glitch": group["glitch"].to_numpy(dtype=bool) if "glitch" in group else np.zeros(len(group), dtype=bool),
        }
    )[METHOD_COLUMNS]


def raw_method(players: pd.DataFrame, fs: float) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for _, group in iter_segments(players, segment_ids(players)):
        x = group["x"].to_numpy(dtype=float)
        y = group["y"].to_numpy(dtype=float)
        if len(x) < 2:
            continue
        _, _, speed, accel = derivatives(x, y, fs)
        parts.append(_method_frame(group, x, y, speed, accel))
    return pd.concat(parts, ignore_index=True)


def butterworth_method(players: pd.DataFrame, fs: float, cutoff_hz: float) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for _, group in iter_segments(players, segment_ids(players)):
        result = smooth_segment(group["x"].to_numpy(dtype=float), group["y"].to_numpy(dtype=float), fs, cutoff_hz)
        if result["smoothed"].all():
            parts.append(_method_frame(group, result["x"], result["y"], result["speed"], result["accel"]))
    return pd.concat(parts, ignore_index=True)


def chosen_method(smoothed: SmoothedTracking) -> pd.DataFrame:
    return smoothed.players[smoothed.players["smoothed"]][METHOD_COLUMNS].reset_index(drop=True)


def cubic_method(players: pd.DataFrame, knots: Mapping[int, SegmentKnots], fs: float) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for segment, group in iter_segments(players, segment_ids(players)):
        knot_set = knots.get(segment)
        if knot_set is None or len(knot_set.times) < 4:
            continue
        frames = group["frameIdx"].to_numpy().astype(float)
        inside = (frames >= knot_set.times[0]) & (frames <= knot_set.times[-1])
        if inside.sum() < 2:
            continue
        spline_x = CubicSpline(knot_set.times, knot_set.x)
        spline_y = CubicSpline(knot_set.times, knot_set.y)
        x = spline_x(frames[inside])
        y = spline_y(frames[inside])
        vx = spline_x(frames[inside], 1) * fs
        vy = spline_y(frames[inside], 1) * fs
        speed = np.hypot(vx, vy)
        parts.append(_method_frame(group[inside], x, y, speed, np.gradient(speed, 1.0 / fs)))
    return pd.concat(parts, ignore_index=True)


def position_shifts(method: pd.DataFrame, raw: pd.DataFrame) -> dict[str, float]:
    merged = method.merge(raw[["frameIdx", "playerId", "x", "y"]], on=["frameIdx", "playerId"], suffixes=("", "_raw"))
    shift = np.hypot(merged["x"] - merged["x_raw"], merged["y"] - merged["y_raw"])
    detected = merged["isDetected"].to_numpy(dtype=bool)
    return {
        "all": float(np.sqrt(np.mean(shift**2))),
        "detected": float(np.sqrt(np.mean(shift[detected] ** 2))),
        "extrapolated": float(np.sqrt(np.mean(shift[~detected] ** 2))),
    }


def derivative_table(method: pd.DataFrame) -> pd.DataFrame:
    finite = method[np.isfinite(method["speed"]) & np.isfinite(method["accel"])]
    return pd.DataFrame(
        {
            "speed": finite["speed"].astype("float32"),
            "accel": finite["accel"].astype("float32"),
            "isDetected": finite["isDetected"].astype(bool),
            "detection_transition": finite["detection_transition"].astype(bool),
            "glitch": finite["glitch"].astype(bool),
        }
    ).reset_index(drop=True)


def distribution_row(table: pd.DataFrame, context_speed_ft_s: float) -> dict[str, float]:
    speed = table["speed"].to_numpy(dtype=float)
    magnitude = np.abs(table["accel"].to_numpy(dtype=float))
    transition = table["detection_transition"].to_numpy(dtype=bool)
    detected = table["isDetected"].to_numpy(dtype=bool)
    glitch = table["glitch"].to_numpy(dtype=bool)
    above = speed > context_speed_ft_s
    row: dict[str, float] = {
        "share_speed_above_competition_max": float(np.mean(above)),
        "share_of_those_flagged": float(np.mean((glitch | transition)[above])) if above.any() else float("nan"),
        "max_speed": float(speed.max()),
        "max_speed_unflagged": float(speed[~(glitch | transition)].max()),
    }
    for quantile in QUANTILES:
        row[f"speed_p{quantile * 100:g}"] = float(np.quantile(speed, quantile))
        row[f"abs_accel_p{quantile * 100:g}"] = float(np.quantile(magnitude, quantile))
    for label, mask in (("detected", detected & ~transition), ("extrapolated", ~detected & ~transition), ("transition", transition)):
        row[f"abs_accel_p99_{label}"] = float(np.quantile(magnitude[mask], 0.99))
    return row


@dataclass(frozen=True)
class KeyframeSummary:
    n_runs: int
    share_frames_detected_runs: float
    rate_hz: float
    offsets: dict[str, int]
    zero_tolerance: float
    zero_gap_log10: tuple[float, float]
    undetected_run_lengths: list[int]
    zero_share_at_zero_phases: float
    zero_share_elsewhere: float
    half_knot_disagreement_max: float
    float16_share_knots: float
    float16_share_other_frames: float
    quantisation_rms_ft: float
    ball_rate_hz: float
    ball_float16_share_knots: float
    ball_share_frames_detected_runs: float


def is_float16_metres(values_ft: np.ndarray) -> np.ndarray:
    metres = values_ft * METRES_PER_FOOT
    deviation = np.abs(metres.astype(np.float16).astype(float) - metres)
    return deviation <= np.finfo(float).eps * np.abs(metres)


def float16_step_ft(values_ft: np.ndarray) -> np.ndarray:
    metres = np.abs(values_ft * METRES_PER_FOOT).astype(np.float16)
    return np.spacing(metres).astype(float) / METRES_PER_FOOT


def _integer_knot_mask(tracks: pd.DataFrame, runs: pd.DataFrame) -> np.ndarray:
    cadence = runs.set_index("run")
    mask = np.zeros(len(tracks), dtype=bool)
    frames = tracks["frameIdx"].to_numpy()
    run_ids = tracks["run"].to_numpy()
    for run, row in cadence[cadence["detected"]].iterrows():
        rows = run_ids == run
        times = knot_times(int(row["first_frame"]), int(row["last_frame"]), int(row["period_frames"]), list(row["knot_offsets"]))
        integer = times[times == np.floor(times)].astype(int)
        mask[rows] = np.isin(frames[rows], integer)
    return mask


def _zero_shares(tracks: pd.DataFrame, runs: pd.DataFrame, tolerance: float) -> tuple[float, float]:
    differences = second_differences(tracks, AXES)
    zero = differences.relative <= tolerance
    cadence = runs.set_index("run")
    at_zero_phase = np.zeros(len(zero), dtype=bool)
    usable = np.zeros(len(zero), dtype=bool)
    for run, row in cadence[cadence["detected"]].iterrows():
        rows = differences.run == run
        times = knot_times(int(row["first_frame"]) - 1, int(row["last_frame"]) + 1, int(row["period_frames"]), list(row["knot_offsets"]))
        centre = differences.centre_frame[rows].astype(float)
        after = np.clip(np.searchsorted(times, centre), 1, len(times) - 1)
        nearest = np.minimum(np.abs(times[after] - centre), np.abs(centre - times[after - 1]))
        at_zero_phase[rows] = nearest >= 1.0
        usable[rows] = True
    return float(zero[usable & at_zero_phase].mean()), float(zero[usable & ~at_zero_phase].mean())


def ball_tracks(frames: pd.DataFrame) -> pd.DataFrame:
    runs = live_runs(frames)
    located = frames[frames["ball_x"].notna() & frames["ball_y"].notna()]
    return pd.DataFrame(
        {
            "frameIdx": located["frameIdx"].to_numpy(),
            "playerId": -1,
            "run": runs.reindex(located["frameIdx"].to_numpy()).to_numpy(),
            "x": located["ball_x"].to_numpy(dtype=float),
            "y": located["ball_y"].to_numpy(dtype=float),
        }
    )


def keyframe_summary(tracking: TrackingData, smoothed: SmoothedTracking) -> KeyframeSummary:
    players = with_runs(tracking)
    runs = smoothed.runs
    run_lengths = runs["last_frame"] - runs["first_frame"] + 1
    disagreements: list[np.ndarray] = []
    cadence = runs.set_index("run")
    for _, group in iter_segments(players, segment_ids(players)):
        row = cadence.loc[int(group["run"].iloc[0])]
        if not bool(row["detected"]):
            continue
        frames = group["frameIdx"].to_numpy()
        times = knot_times(int(frames[0]), int(frames[-1]), int(row["period_frames"]), list(row["knot_offsets"]))
        for axis in AXES:
            disagreements.append(half_knot_disagreement(frames, group[axis].to_numpy(dtype=float), times))
    knot_mask = _integer_knot_mask(players, runs)
    knot_values = np.concatenate([players.loc[knot_mask, axis].to_numpy(dtype=float) for axis in AXES])
    other_values = np.concatenate([players.loc[~knot_mask, axis].to_numpy(dtype=float) for axis in AXES])
    zero_at, zero_elsewhere = _zero_shares(players, runs, smoothed.zero_tolerance)
    ball = ball_tracks(tracking.frames)
    ball_runs, _ = keyframe_runs(ball, smoothed.frame_rate, AXES)
    ball_rate, ball_runs = consensus_rate(ball_runs)
    ball_knots = _integer_knot_mask(ball, ball_runs)
    ball_lengths = ball_runs["last_frame"] - ball_runs["first_frame"] + 1
    offsets = runs.loc[runs["detected"], "knot_offsets"].map(lambda values: ",".join(f"{value:g}" for value in values))
    return KeyframeSummary(
        n_runs=len(runs),
        share_frames_detected_runs=float(run_lengths[runs["detected"]].sum() / run_lengths.sum()),
        rate_hz=smoothed.source_rate_hz,
        offsets={str(key): int(value) for key, value in offsets.value_counts().items()},
        zero_tolerance=smoothed.zero_tolerance,
        zero_gap_log10=zero_gap(second_differences(players, AXES).relative),
        undetected_run_lengths=sorted(int(value) for value in run_lengths[~runs["detected"]]),
        zero_share_at_zero_phases=zero_at,
        zero_share_elsewhere=zero_elsewhere,
        half_knot_disagreement_max=float(np.concatenate(disagreements).max()),
        float16_share_knots=float(is_float16_metres(knot_values).mean()),
        float16_share_other_frames=float(is_float16_metres(other_values).mean()),
        quantisation_rms_ft=float(np.sqrt(np.mean(float16_step_ft(knot_values) ** 2 / UNIFORM_QUANTISATION_VARIANCE_DIVISOR))),
        ball_rate_hz=ball_rate,
        ball_float16_share_knots=float(
            is_float16_metres(np.concatenate([ball.loc[ball_knots, axis].to_numpy(dtype=float) for axis in AXES])).mean()
        ),
        ball_share_frames_detected_runs=float(ball_lengths[ball_runs["detected"]].sum() / ball_lengths.sum()),
    )


def normal_probability_correlation(values: np.ndarray) -> float:
    _, (_, _, correlation) = probplot(values)
    return float(correlation)


def glitch_normality(knots: Mapping[int, SegmentKnots], knot_rate: float) -> dict[str, float]:
    accelerations = np.concatenate([knot_acceleration(knot_set, knot_rate) for knot_set in knots.values()])
    positive = accelerations[accelerations > 0]
    logs = np.log(positive)
    raw_scores, raw_median, raw_mad = modified_z_scores(positive)
    return {
        "probplot_r_acceleration": normal_probability_correlation(positive),
        "probplot_r_log_acceleration": normal_probability_correlation(logs),
        "probplot_r_log_acceleration_upper_half": normal_probability_correlation(logs[logs > np.median(logs)]),
        "skew_acceleration": float(skew(positive)),
        "skew_log_acceleration": float(skew(logs)),
        "raw_scale_rule_threshold_ft_s2": raw_median + MODIFIED_Z_OUTLIER * raw_mad / MODIFIED_Z_SCALE,
        "raw_scale_rule_share_knots": float(np.mean(raw_scores > MODIFIED_Z_OUTLIER)),
    }


def _detected_at(frames: np.ndarray, detected: np.ndarray, times: np.ndarray) -> np.ndarray:
    lower = np.clip(np.floor(times).astype(int) - int(frames[0]), 0, len(frames) - 1)
    upper = np.clip(np.ceil(times).astype(int) - int(frames[0]), 0, len(frames) - 1)
    return detected[lower] & detected[upper]


def holdout_errors(
    players: pd.DataFrame, knots: Mapping[int, SegmentKnots], fs: float, knot_rate: float, winter_ratio: float
) -> pd.DataFrame:
    decimated_nyquist = knot_rate / HOLDOUT_STRIDE / 2.0
    cutoffs = {"butterworth_source": decimated_nyquist, "butterworth_winter": decimated_nyquist * winter_ratio}
    step_frames = fs / knot_rate
    rows: list[pd.DataFrame] = []
    for segment, group in iter_segments(players, segment_ids(players)):
        knot_set = knots.get(segment)
        if knot_set is None:
            continue
        times = knot_set.times
        retained = np.arange(0, len(times), HOLDOUT_STRIDE)
        if len(retained) < 4:
            continue
        held = np.arange(1, retained[-1], HOLDOUT_STRIDE)
        anchors = retained[1:-1]
        frames = group["frameIdx"].to_numpy()
        detected = group["isDetected"].to_numpy(dtype=bool)
        grid = np.arange(int(np.ceil(times[retained[0]])), int(np.floor(times[retained[-1]])) + 1)
        filters = {name: butterworth_sos(cutoff, fs) for name, cutoff in cutoffs.items()}
        if any(len(grid) < min_filter_length(sos) for sos in filters.values()):
            continue
        for values in (knot_set.x, knot_set.y):
            reference_velocity = (values[anchors + 1] - values[anchors - 1]) / (2.0 * step_frames) * fs
            linear_span = 2.0 * HOLDOUT_STRIDE * step_frames
            linear_velocity = (values[anchors + HOLDOUT_STRIDE] - values[anchors - HOLDOUT_STRIDE]) / linear_span * fs
            spline = CubicSpline(times[retained], values[retained])
            estimates = {
                "linear": (np.interp(times[held], times[retained], values[retained]), linear_velocity),
                "cubic": (spline(times[held]), spline(times[anchors], 1) * fs),
            }
            interpolated = np.interp(grid, times[retained], values[retained])
            for name, sos in filters.items():
                filtered = sosfiltfilt(sos, interpolated)
                velocity = np.gradient(filtered, 1.0 / fs)
                estimates[name] = (np.interp(times[held], grid, filtered), np.interp(times[anchors], grid, velocity))
            for name, (position, velocity) in estimates.items():
                rows.append(
                    pd.DataFrame(
                        {
                            "method": name,
                            "quantity": "position",
                            "error": position - values[held],
                            "isDetected": _detected_at(frames, detected, times[held]),
                        }
                    )
                )
                rows.append(
                    pd.DataFrame(
                        {
                            "method": name,
                            "quantity": "velocity",
                            "error": velocity - reference_velocity,
                            "isDetected": _detected_at(frames, detected, times[anchors]),
                        }
                    )
                )
    return pd.concat(rows, ignore_index=True)


def holdout_rmse(errors: pd.DataFrame) -> pd.DataFrame:
    return (
        errors.assign(squared=errors["error"] ** 2)
        .groupby(["quantity", "isDetected", "method"])["squared"]
        .mean()
        .pow(0.5)
        .unstack("method")
    )


def receptions(events: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    touches = events["touches"]
    passes = events["passes"]
    complete = passes[passes["complete"].eq(True)][["endFrame", "receiverId"]]
    merged = touches.merge(complete, left_on=["startFrame", "playerId"], right_on=["endFrame", "receiverId"], suffixes=("", "_pass"))
    located = merged[merged["location"].notna()]
    frontcourt = located[located["location"].str[0] < 0]
    return frontcourt[frontcourt["touchTime"] >= PROBE_HOLD_S][["startFrame", "playerId", "offTeamId"]].drop_duplicates()


def reception_curves(method: pd.DataFrame, plays: pd.DataFrame, fs: float) -> np.ndarray:
    grid = np.arange(0.0, PROBE_HOLD_S + PROBE_GRID_STEP_S / 2, PROBE_GRID_STEP_S)
    horizon = int(round(PROBE_HOLD_S * fs))
    indexed = method.set_index("frameIdx").sort_index()
    curves: list[np.ndarray] = []
    for play in plays.itertuples():
        window = indexed.loc[play.startFrame : play.startFrame + horizon]
        receiver = window[window["playerId"] == play.playerId]
        defenders = window[window["teamId"] != play.offTeamId]
        if receiver.empty:
            continue
        joined = defenders.join(receiver[["x", "y", "isDetected"]], rsuffix="_r", how="inner")
        joined = joined.assign(distance=np.hypot(joined["x"] - joined["x_r"], joined["y"] - joined["y_r"]))
        counts = joined.groupby(level=0).size()
        complete_frames = counts[counts == 5].index
        joined = joined.loc[complete_frames]
        if joined.empty:
            continue
        nearest = joined.reset_index().sort_values("distance").groupby("frameIdx").first()
        detected_share = float((nearest["isDetected"] & nearest["isDetected_r"]).mean())
        if detected_share < PROBE_DETECTED_SHARE:
            continue
        seconds = (nearest.index.to_numpy() - play.startFrame) / fs
        distance = nearest["distance"].to_numpy()
        early = seconds <= PROBE_BASELINE_S
        if not early.any():
            continue
        baseline = np.median(distance[early])
        curves.append(np.interp(grid, seconds, distance) - baseline)
    return np.asarray(curves)


def exponential_closing(t: np.ndarray, amplitude: float, tau: float) -> np.ndarray:
    return -amplitude * (1.0 - np.exp(-t / tau))


@dataclass(frozen=True)
class ClosingFit:
    n_receptions: int
    amplitude_ft: float
    tau_s: float
    half_life_s: float
    initial_closing_speed_ft_s: float
    half_life_ci: tuple[float, float]
    closing_speed_ci: tuple[float, float]


def _fit_curve(curves: np.ndarray, grid: np.ndarray) -> tuple[float, float]:
    mean = np.nanmean(curves, axis=0)
    start_amplitude = float(-mean[-1])
    start_tau = float(grid[np.argmin(np.abs(mean - mean[-1] / 2))] / np.log(2)) or PROBE_GRID_STEP_S
    parameters, _ = curve_fit(exponential_closing, grid, mean, p0=[start_amplitude, start_tau], maxfev=5000)
    return float(parameters[0]), float(parameters[1])


def closing_fit(curves_by_game: Mapping[int, np.ndarray]) -> ClosingFit:
    grid = np.arange(0.0, PROBE_HOLD_S + PROBE_GRID_STEP_S / 2, PROBE_GRID_STEP_S)
    games = [game for game, curves in curves_by_game.items() if len(curves)]
    pooled = np.concatenate([curves_by_game[game] for game in games])
    amplitude, tau = _fit_curve(pooled, grid)
    rng = np.random.default_rng(PROBE_SEED)
    half_lives: list[float] = []
    speeds: list[float] = []
    for _ in range(PROBE_BOOTSTRAP):
        sample = rng.choice(games, len(games))
        boot_amplitude, boot_tau = _fit_curve(np.concatenate([curves_by_game[game] for game in sample]), grid)
        half_lives.append(boot_tau * np.log(2))
        speeds.append(boot_amplitude / boot_tau)
    return ClosingFit(
        n_receptions=len(pooled),
        amplitude_ft=amplitude,
        tau_s=tau,
        half_life_s=tau * float(np.log(2)),
        initial_closing_speed_ft_s=amplitude / tau,
        half_life_ci=(float(np.percentile(half_lives, 2.5)), float(np.percentile(half_lives, 97.5))),
        closing_speed_ci=(float(np.percentile(speeds, 2.5)), float(np.percentile(speeds, 97.5))),
    )


def delivered_speed_agreement(players: pd.DataFrame, fs: float) -> dict[str, float]:
    segments = segment_ids(players)
    rows: dict[str, list[np.ndarray]] = {"central": [], "forward": []}
    delivered: list[np.ndarray] = []
    for _, group in iter_segments(players, segments):
        if len(group) < 3:
            continue
        x = group["x"].to_numpy(dtype=float)
        y = group["y"].to_numpy(dtype=float)
        rows["central"].append(np.hypot(x[2:] - x[:-2], y[2:] - y[:-2]) * fs / 2.0)
        rows["forward"].append(np.hypot(x[2:] - x[1:-1], y[2:] - y[1:-1]) * fs)
        delivered.append(group["speed"].to_numpy(dtype=float)[1:-1])
    target = np.concatenate(delivered)
    result: dict[str, float] = {}
    for name, values in rows.items():
        error = np.abs(np.concatenate(values) - target)
        result[f"{name}_median_abs_ft_s"] = float(np.median(error))
        result[f"{name}_p99_abs_ft_s"] = float(np.percentile(error, 99))
    return result


@dataclass(frozen=True)
class GameReport:
    game_id: int
    frame_rate: float
    winter: pd.DataFrame
    keyframes: KeyframeSummary
    spectrum: Spectrum
    filtered_spectrum: Spectrum
    white_noise_detected: float
    delivered_speed: dict[str, float]
    segments: dict[str, float]
    glitch_normality: dict[str, float]
    holdout: pd.DataFrame
    shifts: dict[str, dict[str, float]]
    derivatives: dict[str, pd.DataFrame]
    curves: dict[str, np.ndarray]


def segment_summary(players: pd.DataFrame, smoothed: SmoothedTracking) -> dict[str, float]:
    lengths = segment_ids(players).value_counts()
    table = smoothed.players
    return {
        "n_segments": float(len(lengths)),
        "median_segment_s": float(lengths.median() / smoothed.frame_rate),
        "share_frames_unsmoothed": float((~table["smoothed"]).mean()),
        "share_frames_extrapolated": float((~table["isDetected"]).mean()),
        "share_frames_detection_transition": float(table["detection_transition"].mean()),
        "share_frames_glitch": float(table["glitch"].mean()),
        "glitch_threshold_ft_s2": smoothed.glitch.threshold,
    }


def game_report(game_id: int, tracking: TrackingData, events: Mapping[str, pd.DataFrame], smoothed: SmoothedTracking) -> GameReport:
    fs = smoothed.frame_rate
    players = with_runs(tracking).merge(smoothed.players[["frameIdx", "playerId", "glitch"]], on=["frameIdx", "playerId"])
    knots = knots_by_segment(players, smoothed.runs)
    winter = player_residual_analyses(players, fs)
    winter_cutoff_hz = winter_game_cutoff(winter)
    raw = raw_method(players, fs)
    chosen = chosen_method(smoothed)
    methods = {
        "raw": raw,
        "butterworth_winter": butterworth_method(players, fs, winter_cutoff_hz),
        "butterworth_source": chosen,
        "cubic_keyframes": cubic_method(players, knots, fs),
        "butterworth_source_no_glitch": chosen[~chosen["glitch"]].reset_index(drop=True),
    }
    plays = receptions(events)
    return GameReport(
        game_id=game_id,
        frame_rate=fs,
        winter=winter,
        keyframes=keyframe_summary(tracking, smoothed),
        spectrum=position_spectrum(players, fs),
        filtered_spectrum=position_spectrum(smoothed.players[smoothed.players["smoothed"]], fs),
        white_noise_detected=white_noise_level(players.loc[players["isDetected"], "predError"], fs),
        delivered_speed=delivered_speed_agreement(players, fs),
        segments=segment_summary(players, smoothed),
        glitch_normality=glitch_normality(knots, smoothed.source_rate_hz),
        holdout=holdout_errors(players, knots, fs, smoothed.source_rate_hz, winter_cutoff_hz / smoothed.cutoff_hz).assign(game=game_id),
        shifts={name: position_shifts(method, raw) for name, method in methods.items()},
        derivatives={name: derivative_table(method) for name, method in methods.items()},
        curves={name: reception_curves(method, plays, fs) for name, method in methods.items()},
    )


def _range(values: Sequence[float], digits: int = 3) -> str:
    return f"median {np.median(values):.{digits}g} [{np.min(values):.{digits}g}, {np.max(values):.{digits}g}]"


def format_report(reports: Sequence[GameReport]) -> str:
    lines: list[str] = [f"games={len(reports)} frame_rate={sorted({report.frame_rate for report in reports})}"]
    for key in reports[0].segments:
        lines.append(f"segments {key}: {_range([report.segments[key] for report in reports])}")
    for key in reports[0].glitch_normality:
        lines.append(f"glitch statistic normality {key}: {_range([report.glitch_normality[key] for report in reports], 4)}")
    for report in reports:
        summary = asdict(report.keyframes)
        lines.append(f"keyframes {report.game_id}: " + ", ".join(f"{key}={value}" for key, value in summary.items()))
    for key in reports[0].delivered_speed:
        lines.append(f"delivered speed vs raw finite difference {key}: {_range([report.delivered_speed[key] for report in reports])}")
    for frequency in REPORT_FREQUENCIES_HZ:
        index = int(np.argmin(np.abs(reports[0].spectrum.frequencies - frequency)))
        detected = [report.spectrum.detected[index] for report in reports]
        extrapolated = [report.spectrum.extrapolated[index] for report in reports]
        filtered = [report.filtered_spectrum.detected[index] for report in reports]
        lines.append(
            f"PSD ft^2/Hz at {frequency:g} Hz: detected {_range(detected)} extrapolated {_range(extrapolated)} "
            f"detected after chosen filter {_range(filtered)}"
        )
    lines.append(f"white-noise PSD implied by detected predError: {_range([report.white_noise_detected for report in reports])}")
    analyses = pd.concat([report.winter.assign(game=report.game_id) for report in reports], ignore_index=True)
    for axis in AXES:
        per_axis = analyses[analyses["axis"] == axis]
        lines.append(
            f"Winter cutoff {axis}: player-level p5/p50/p95 {per_axis['cutoff_hz'].quantile([0.05, 0.5, 0.95]).round(3).tolist()} "
            f"game medians {_range(per_axis.groupby('game')['cutoff_hz'].median().tolist())} "
            f"noise_rms_ft {_range(per_axis['noise_rms'].tolist())}"
        )
    holdout = pd.concat([report.holdout for report in reports], ignore_index=True)
    lines.append("hold-out RMSE (position ft, velocity ft/s), pooled:\n" + holdout_rmse(holdout).round(4).to_string())
    for quantity in ("position", "velocity"):
        for detected in (True, False):
            subset = holdout[(holdout["quantity"] == quantity) & (holdout["isDetected"] == detected)]
            per_game = subset.assign(squared=subset["error"] ** 2).groupby(["game", "method"])["squared"].mean().unstack("method")
            winners = per_game.idxmin(axis=1).value_counts().to_dict()
            lines.append(f"hold-out best method per game {quantity} detected={detected}: {winners}")
    context = kmh_to_ft_per_s(COMPETITION_MAX_SPEED_KMH)
    fastest = kmh_to_ft_per_s(FASTEST_CLUSTER_PEAK_SPEED_KMH)
    lines.append(
        f"plausibility context: competition maxima {COMPETITION_MAX_SPEED_KMH} +/- {COMPETITION_MAX_SPEED_SD_KMH} km/h "
        f"= {context:.2f} ft/s; fastest cluster centre {FASTEST_CLUSTER_PEAK_SPEED_KMH} km/h = {fastest:.2f} ft/s"
    )
    for method in METHODS:
        shifts = {key: float(np.median([report.shifts[method][key] for report in reports])) for key in ("all", "detected", "extrapolated")}
        distribution = distribution_row(pd.concat([report.derivatives[method] for report in reports], ignore_index=True), context)
        fit = closing_fit({report.game_id: report.curves[method] for report in reports})
        lines.append(
            f"{method}: position shift RMS ft (median over games) {', '.join(f'{k}={v:.4f}' for k, v in shifts.items())}; "
            + ", ".join(f"{key}={value:.4g}" for key, value in distribution.items())
            + f"; half_life_s={fit.half_life_s:.4f} CI [{fit.half_life_ci[0]:.3f}, {fit.half_life_ci[1]:.3f}]"
            f" closing_speed_ft_s={fit.initial_closing_speed_ft_s:.4f} CI [{fit.closing_speed_ci[0]:.3f}, {fit.closing_speed_ci[1]:.3f}]"
            f" amplitude_ft={fit.amplitude_ft:.3f} receptions={fit.n_receptions}"
        )
    return "\n".join(lines)
