from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from advantage_race.keyframes import (
    MODIFIED_Z_OUTLIER,
    MODIFIED_Z_SCALE,
    KeyframeError,
    consensus_rate,
    fundamental_period,
    glitch_frames,
    glitch_rule,
    keyframe_runs,
    knot_acceleration,
    knot_offsets,
    live_runs,
    modified_z_scores,
    relative_second_differences,
    segment_knots,
    zero_tolerance,
)

FS = 25.0
KNOT_SPACING_FRAMES = 2.5
SOURCE_RATE = FS / KNOT_SPACING_FRAMES
SEED = 5


def knot_trajectory(rng: np.random.Generator, count: int) -> np.ndarray:
    velocity = np.cumsum(rng.normal(0.0, 0.3, count))
    return 10.0 + np.cumsum(velocity) / SOURCE_RATE


def interpolated_tracks(
    rng: np.random.Generator, first: int, last: int, offset: float, run: int, players: int = 4
) -> tuple[pd.DataFrame, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    knot_start = first + (offset - first) % 5 - KNOT_SPACING_FRAMES * 2
    times = knot_start + KNOT_SPACING_FRAMES * np.arange(int((last - knot_start) / KNOT_SPACING_FRAMES) + 3)
    frames = np.arange(first, last + 1)
    parts: list[pd.DataFrame] = []
    truth: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for player in range(players):
        knots_x = knot_trajectory(rng, len(times))
        knots_y = knot_trajectory(rng, len(times)) - 20.0
        truth[player] = (times, knots_x, knots_y)
        parts.append(
            pd.DataFrame(
                {
                    "frameIdx": frames,
                    "playerId": player,
                    "run": run,
                    "x": np.interp(frames, times, knots_x),
                    "y": np.interp(frames, times, knots_y),
                }
            )
        )
    return pd.concat(parts, ignore_index=True), truth


def test_live_runs_split_on_dead_frames_and_periods() -> None:
    frames = pd.DataFrame(
        {
            "frameIdx": [0, 1, 2, 3, 4, 5, 6],
            "period": [1, 1, 1, 1, 1, 2, 2],
            "n_home": [5, 5, 0, 5, 5, 5, 5],
            "n_away": [5, 5, 0, 5, 5, 5, 5],
        }
    )
    assert live_runs(frames).tolist() == [1, 1, 0, 2, 2, 3, 3]


def test_relative_second_differences_are_zero_on_a_line() -> None:
    values = np.array([1.0, 1.5, 2.0, 2.7])
    relative = relative_second_differences(values)
    assert relative[0] == pytest.approx(0.0, abs=1e-15)
    assert relative[1] > 0.0


def test_zero_tolerance_sits_inside_the_widest_gap() -> None:
    relative = np.r_[np.full(10, 1e-15), np.full(10, 2e-15), np.full(10, 1e-3), np.full(10, 2e-3)]
    tolerance = zero_tolerance(relative)
    assert 2e-15 < tolerance < 1e-3


def test_knot_offsets_follow_the_zero_pattern() -> None:
    assert knot_offsets(np.array([False, True, False, False, True])) == (0.0, 2.5)
    assert knot_offsets(np.array([True, False, True, False, False])) == (1.0, 3.5)
    assert knot_offsets(np.array([True, False, False, False, True])) is None


def test_fundamental_period_reduces_a_repeated_pattern() -> None:
    pattern = np.array([False, True, False, False, True] * 2)
    assert fundamental_period(pattern) == 5


@pytest.mark.parametrize("offset", [0.0, 1.0, 2.0])
def test_keyframe_runs_recover_cadence_and_phase(offset: int) -> None:
    tracks, _ = interpolated_tracks(np.random.default_rng(SEED), 100, 400, offset, 1)
    runs, _ = keyframe_runs(tracks, FS, ("x", "y"))
    row = runs.iloc[0]
    assert bool(row["detected"])
    assert row["period_frames"] == 5
    assert row["knot_rate_hz"] == pytest.approx(SOURCE_RATE)
    assert sorted(row["knot_offsets"]) == sorted([offset % 5, (offset + KNOT_SPACING_FRAMES) % 5])


def test_each_run_gets_its_own_phase() -> None:
    rng = np.random.default_rng(SEED)
    first, _ = interpolated_tracks(rng, 0, 300, 0.0, 1)
    second, _ = interpolated_tracks(rng, 400, 700, 1.0, 2)
    runs, _ = keyframe_runs(pd.concat([first, second], ignore_index=True), FS, ("x", "y"))
    assert runs.set_index("run").loc[1, "knot_offsets"] == [0.0, 2.5]
    assert runs.set_index("run").loc[2, "knot_offsets"] == [1.0, 3.5]


def test_segment_knots_reconstruct_the_keyframes() -> None:
    tracks, truth = interpolated_tracks(np.random.default_rng(SEED), 100, 300, 2.0, 1)
    runs, _ = keyframe_runs(tracks, FS, ("x", "y"))
    group = tracks[tracks["playerId"] == 0]
    knots = segment_knots(group, 1, runs.iloc[0])
    assert knots is not None
    times, knots_x, knots_y = truth[0]
    expected_x = np.interp(knots.times, times, knots_x)
    expected_y = np.interp(knots.times, times, knots_y)
    assert np.allclose(knots.x, expected_x, rtol=0, atol=1e-9)
    assert np.allclose(knots.y, expected_y, rtol=0, atol=1e-9)
    assert np.allclose(np.diff(knots.times), KNOT_SPACING_FRAMES)


def test_consensus_rate_keeps_the_rate_covering_most_frames() -> None:
    runs = pd.DataFrame(
        {
            "run": [1, 2, 3],
            "first_frame": [0, 1000, 2000],
            "last_frame": [900, 1006, 2800],
            "period_frames": [5, 2, 5],
            "knot_offsets": [[0.0, 2.5], [1.0], [0.0, 2.5]],
            "knot_rate_hz": [10.0, 12.5, 10.0],
            "detected": [True, True, True],
        }
    )
    rate, agreed = consensus_rate(runs)
    assert rate == 10.0
    assert agreed["detected"].tolist() == [True, False, True]


def test_consensus_rate_needs_a_detected_run() -> None:
    runs = pd.DataFrame({"first_frame": [0], "last_frame": [5], "knot_rate_hz": [np.nan], "detected": [False]})
    with pytest.raises(KeyframeError):
        consensus_rate(runs)


def test_modified_z_scores_follow_iglewicz_hoaglin() -> None:
    values = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    scores, median, mad = modified_z_scores(values)
    assert median == 3.0
    assert mad == 1.0
    assert scores[-1] == pytest.approx(MODIFIED_Z_SCALE * 97.0)


def test_glitch_rule_threshold_is_the_modified_z_cut_on_log_acceleration() -> None:
    rng = np.random.default_rng(SEED)
    accelerations = np.r_[np.exp(rng.normal(1.0, 0.5, 5000)), 0.0]
    rule = glitch_rule(accelerations)
    logs = np.log(accelerations[accelerations > 0])
    scores, _, _ = modified_z_scores(logs)
    assert rule.n_zero_acceleration == 1
    assert ((logs > np.log(rule.threshold)) == (scores > MODIFIED_Z_OUTLIER)).all()


def test_injected_teleport_is_flagged_on_its_frames_only() -> None:
    tracks, _ = interpolated_tracks(np.random.default_rng(SEED), 0, 600, 0.0, 1, players=10)
    runs, _ = keyframe_runs(tracks, FS, ("x", "y"))
    cadence = runs.iloc[0]
    clean = [segment_knots(group, int(player), cadence) for player, group in tracks.groupby("playerId")]
    accelerations = np.concatenate([knot_acceleration(knots, SOURCE_RATE) for knots in clean if knots is not None])
    rule = glitch_rule(accelerations)
    victim = tracks[tracks["playerId"] == 0].copy()
    spike_frame = 300
    victim.loc[victim["frameIdx"] == spike_frame, "x"] += 10.0
    knots = segment_knots(victim, 0, cadence)
    assert knots is not None
    flags = glitch_frames(victim["frameIdx"].to_numpy(), knots, knot_acceleration(knots, SOURCE_RATE), rule.threshold)
    flagged = victim["frameIdx"].to_numpy()[flags]
    assert spike_frame in flagged
    assert flagged.min() > spike_frame - 2 * KNOT_SPACING_FRAMES
    assert flagged.max() < spike_frame + 2 * KNOT_SPACING_FRAMES
