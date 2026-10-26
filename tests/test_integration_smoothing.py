from __future__ import annotations

import numpy as np
import pytest

from advantage_race.loaders import TrackingData, load_game_data, load_tracking
from advantage_race.paths import GamePaths
from advantage_race.smoothing import SMOOTHED_COLUMNS, SmoothedTracking, frame_rate, load_smoothed_tracking
from advantage_race.smoothing_report import delivered_speed_agreement, keyframe_summary, position_spectrum, white_noise_level
from tests.test_integration_sync import CACHE_DIR, game_ids

DOCUMENTED_FRAME_RATE = 25.0

pytestmark = pytest.mark.integration

__all__ = ["game_ids"]


@pytest.fixture(scope="module")
def smoothed_games(game_ids: list[int]) -> dict[int, tuple[TrackingData, SmoothedTracking]]:
    results: dict[int, tuple[TrackingData, SmoothedTracking]] = {}
    for game_id in game_ids:
        paths = GamePaths(CACHE_DIR, game_id)
        game_data = load_game_data(paths)
        results[game_id] = (load_tracking(paths, game_data), load_smoothed_tracking(paths, game_data))
    return results


def test_frame_rate_from_wall_clock_matches_documented_rate(smoothed_games: dict[int, tuple[TrackingData, SmoothedTracking]]) -> None:
    for tracking, smoothed in smoothed_games.values():
        assert frame_rate(tracking.frames) == DOCUMENTED_FRAME_RATE
        assert smoothed.frame_rate == DOCUMENTED_FRAME_RATE


def test_every_player_row_is_smoothed_once(smoothed_games: dict[int, tuple[TrackingData, SmoothedTracking]]) -> None:
    for tracking, smoothed in smoothed_games.values():
        table = smoothed.players
        assert list(table.columns) == SMOOTHED_COLUMNS
        assert len(table) == len(tracking.players)
        assert not table.duplicated(["frameIdx", "playerId"]).any()
        rows = table[table["smoothed"]]
        assert np.isfinite(rows[["x", "y", "vx", "vy", "speed", "accel", "sigma"]].to_numpy()).all()


def test_positions_are_linear_interpolations_of_float16_keyframes(smoothed_games: dict[int, tuple[TrackingData, SmoothedTracking]]) -> None:
    rates = set()
    for tracking, smoothed in smoothed_games.values():
        summary = keyframe_summary(tracking, smoothed)
        rates.add(summary.rate_hz)
        assert summary.ball_rate_hz == summary.rate_hz
        assert summary.half_knot_disagreement_max < smoothed.zero_tolerance
        assert summary.zero_share_at_zero_phases > summary.zero_share_elsewhere
        assert summary.float16_share_knots == 1.0
        assert summary.ball_float16_share_knots == 1.0
        assert smoothed.cutoff_hz == summary.rate_hz / 2.0
        run_lengths = smoothed.runs["last_frame"] - smoothed.runs["first_frame"] + 1
        detected = smoothed.runs["detected"]
        assert run_lengths[~detected].to_numpy().max(initial=0) < run_lengths[detected].min()
    assert len(rates) == 1


def test_glitch_flag_is_rare_and_removes_the_fastest_frames(smoothed_games: dict[int, tuple[TrackingData, SmoothedTracking]]) -> None:
    for _, smoothed in smoothed_games.values():
        table = smoothed.players[smoothed.players["smoothed"]]
        assert 0 < table["glitch"].mean() < table["detection_transition"].mean()
        assert table.loc[~table["glitch"], "speed"].max() < table["speed"].max()


def test_positions_are_already_low_pass_relative_to_pred_error(smoothed_games: dict[int, tuple[TrackingData, SmoothedTracking]]) -> None:
    for tracking, smoothed in smoothed_games.values():
        players = tracking.players
        spectrum = position_spectrum(players, smoothed.frame_rate)
        high = spectrum.frequencies >= smoothed.cutoff_hz
        level = white_noise_level(players.loc[players["isDetected"], "predError"], smoothed.frame_rate)
        assert (spectrum.detected[high] < level).all()


def test_delivered_speed_is_a_central_difference_of_positions(smoothed_games: dict[int, tuple[TrackingData, SmoothedTracking]]) -> None:
    for tracking, smoothed in smoothed_games.values():
        agreement = delivered_speed_agreement(tracking.players, smoothed.frame_rate)
        assert agreement["central_median_abs_ft_s"] < agreement["forward_median_abs_ft_s"]
