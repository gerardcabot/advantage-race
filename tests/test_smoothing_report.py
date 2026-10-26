from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from advantage_race.keyframes import SegmentKnots
from advantage_race.smoothing_report import (
    METRES_PER_FOOT,
    PROBE_GRID_STEP_S,
    PROBE_HOLD_S,
    ResidualAnalysisError,
    closing_fit,
    delivered_speed_agreement,
    exponential_closing,
    holdout_errors,
    holdout_rmse,
    is_float16_metres,
    kmh_to_ft_per_s,
    position_spectrum,
    residual_curve,
    residual_grid,
    white_noise_level,
    winter_cutoff,
)

FS = 25.0
SEED = 11


def test_closing_fit_recovers_half_life_and_initial_speed() -> None:
    rng = np.random.default_rng(SEED)
    grid = np.arange(0.0, PROBE_HOLD_S + PROBE_GRID_STEP_S / 2, PROBE_GRID_STEP_S)
    amplitude, tau = 4.0, 0.8
    curves = {game: exponential_closing(grid, amplitude, tau) + rng.normal(0, 0.05, (30, len(grid))) for game in range(8)}
    fit = closing_fit(curves)
    assert fit.half_life_s == pytest.approx(tau * np.log(2), rel=0.05)
    assert fit.initial_closing_speed_ft_s == pytest.approx(amplitude / tau, rel=0.05)
    assert fit.half_life_ci[0] <= fit.half_life_s <= fit.half_life_ci[1]


def test_kmh_conversion_uses_the_international_foot() -> None:
    assert kmh_to_ft_per_s(3.6 * 0.3048) == pytest.approx(1.0)


def test_white_noise_spectrum_sits_at_the_level_implied_by_pred_error() -> None:
    rng = np.random.default_rng(SEED)
    pred_error = 1.0
    sigma = pred_error / np.sqrt(-2.0 * np.log(0.1))
    count = int(120 * FS)
    players = pd.DataFrame(
        {
            "frameIdx": np.arange(count),
            "period": 1,
            "playerId": 7,
            "x": rng.normal(0, sigma, count),
            "y": rng.normal(0, sigma, count),
            "isDetected": True,
            "predError": pred_error,
        }
    )
    spectrum = position_spectrum(players, FS)
    level = white_noise_level(players["predError"], FS)
    interior = (spectrum.frequencies > 1.0) & (spectrum.frequencies < 12.0)
    assert np.median(spectrum.detected[interior]) == pytest.approx(level, rel=0.1)
    assert spectrum.n_extrapolated_runs == 0


def test_delivered_speed_agreement_identifies_central_difference() -> None:
    count = 200
    t = np.arange(count) / FS
    x = 5 * np.sin(2 * np.pi * 0.7 * t)
    central = np.r_[np.nan, np.abs(x[2:] - x[:-2]) * FS / 2, np.nan]
    players = pd.DataFrame({"frameIdx": np.arange(count), "period": 1, "playerId": 7, "x": x, "y": 0.0, "speed": central})
    agreement = delivered_speed_agreement(players, FS)
    assert agreement["central_median_abs_ft_s"] == pytest.approx(0.0, abs=1e-12)
    assert agreement["forward_median_abs_ft_s"] > 0


def synthetic_noisy_segments(noise: float, count: int = 20, seconds: float = 40.0) -> list[np.ndarray]:
    rng = np.random.default_rng(SEED)
    t = np.arange(int(seconds * FS)) / FS
    segments: list[np.ndarray] = []
    for _ in range(count):
        phases = rng.uniform(0, 2 * np.pi, 3)
        clean = 10 * np.sin(2 * np.pi * 0.2 * t + phases[0]) + 3 * np.sin(2 * np.pi * 0.6 * t + phases[1])
        clean += np.sin(2 * np.pi * 1.0 * t + phases[2])
        segments.append(clean + rng.normal(0, noise, len(t)))
    return segments


def test_winter_residual_analysis_recovers_white_noise_level() -> None:
    noise = 0.3
    freqs = residual_grid(FS)
    analysis = winter_cutoff(freqs, residual_curve(synthetic_noisy_segments(noise), FS, freqs))
    assert analysis.noise_rms == pytest.approx(noise, rel=0.2)
    assert 1.0 < analysis.cutoff_hz < FS / 2


def test_winter_cutoff_drops_when_noise_grows() -> None:
    freqs = residual_grid(FS)
    low = winter_cutoff(freqs, residual_curve(synthetic_noisy_segments(0.05), FS, freqs))
    high = winter_cutoff(freqs, residual_curve(synthetic_noisy_segments(0.5), FS, freqs))
    assert high.cutoff_hz < low.cutoff_hz


def test_residual_curve_needs_long_enough_segments() -> None:
    freqs = residual_grid(FS)
    with pytest.raises(ResidualAnalysisError):
        residual_curve([np.zeros(3)], FS, freqs)


def test_float16_metres_detection() -> None:
    rng = np.random.default_rng(SEED)
    metres = rng.uniform(-14, 14, 1000).astype(np.float16).astype(float)
    assert is_float16_metres(metres / METRES_PER_FOOT).all()
    assert is_float16_metres(rng.uniform(-45, 45, 1000)).mean() < 0.01


def test_holdout_prefers_cubic_over_linear_on_a_smooth_trajectory() -> None:
    spacing = 2.5
    times = np.arange(0.0, 600.0, spacing)
    frames = np.arange(0, 598)
    values = 10 * np.sin(2 * np.pi * 0.3 * times / FS)
    knots = {1: SegmentKnots(1, times, values, -values)}
    players = pd.DataFrame(
        {"frameIdx": frames, "period": 1, "playerId": 7, "x": np.interp(frames, times, values), "y": 0.0, "isDetected": True}
    )
    rmse = holdout_rmse(holdout_errors(players, knots, FS, FS / spacing, 0.65))
    assert rmse.loc[("position", True), "cubic"] < rmse.loc[("position", True), "linear"]
    assert rmse.loc[("velocity", True), "cubic"] < rmse.loc[("velocity", True), "linear"]
