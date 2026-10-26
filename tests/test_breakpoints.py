from __future__ import annotations

import numpy as np

from advantage_race.breakpoints import onset_breakpoint, valley_breakpoints

FRAMES = np.arange(0.0, 40.0)


def piecewise(arrival: float, departure: float, level: float, approach: float, leave: float) -> np.ndarray:
    return level + approach * np.clip(arrival - FRAMES, 0, None) + leave * np.clip(FRAMES - departure, 0, None)


def test_onset_recovers_planted_breakpoint_exactly() -> None:
    values = 1.0 + 2.0 * np.clip(FRAMES - 17.0, 0, None)
    fit = onset_breakpoint(FRAMES, values)
    assert fit is not None
    assert fit.frame == 17.0
    assert np.isclose(fit.level, 1.0)
    assert np.isclose(fit.slope, 2.0)
    assert np.isclose(fit.residual_sd, 0.0, atol=1e-9)


def test_onset_requires_a_rising_segment() -> None:
    assert onset_breakpoint(FRAMES, 5.0 - 0.1 * FRAMES) is None
    assert onset_breakpoint(FRAMES[:2], FRAMES[:2]) is None


def test_onset_ignores_missing_samples() -> None:
    values = 1.0 + 2.0 * np.clip(FRAMES - 17.0, 0, None)
    values[[3, 25]] = np.nan
    fit = onset_breakpoint(FRAMES, values)
    assert fit is not None and fit.frame == 17.0


def test_valley_recovers_arrival_and_departure() -> None:
    fit = valley_breakpoints(FRAMES, piecewise(12.0, 30.0, 3.0, 0.8, 0.5))
    assert fit is not None
    assert (fit.arrival, fit.departure) == (12.0, 30.0)
    assert np.isclose(fit.approach_slope, 0.8) and np.isclose(fit.departure_slope, 0.5)


def test_valley_without_departure_keeps_flat_tail() -> None:
    fit = valley_breakpoints(FRAMES, piecewise(12.0, 39.0, 3.0, 0.8, 0.0))
    assert fit is not None
    assert fit.arrival == 12.0
    assert np.isclose(fit.departure_slope, 0.0, atol=1e-9)


def test_valley_is_robust_to_noise() -> None:
    noisy = piecewise(12.0, 30.0, 3.0, 0.8, 0.5) + np.random.default_rng(0).normal(0.0, 0.3, len(FRAMES))
    fit = valley_breakpoints(FRAMES, noisy)
    assert fit is not None
    assert abs(fit.arrival - 12.0) <= 1 and abs(fit.departure - 30.0) <= 2


def test_departure_only_mode_does_not_need_an_arrival() -> None:
    values = piecewise(0.0, 25.0, 0.0, 0.0, 1.5)
    fit = valley_breakpoints(FRAMES, values, require_arrival=False)
    assert fit is not None and fit.departure == 25.0
    assert np.isclose(fit.residual_sd, 0.0, atol=1e-9)
    forced = valley_breakpoints(FRAMES, values)
    assert forced is None or forced.residual_sd > fit.residual_sd


def test_valley_blocks_give_the_same_answer_as_one_block(monkeypatch: object) -> None:
    import advantage_race.breakpoints as module

    values = piecewise(12.0, 30.0, 3.0, 0.8, 0.5) + np.random.default_rng(1).normal(0.0, 0.2, len(FRAMES))
    whole = valley_breakpoints(FRAMES, values)
    monkeypatch.setattr(module, "VALLEY_BLOCK_CELLS", len(FRAMES))
    blocked = valley_breakpoints(FRAMES, values)
    assert whole == blocked
