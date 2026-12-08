from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from advantage_race import value_mapping
from advantage_race.value_numeric import expit


def labelled(n: int, seed: int, intercept: float = 8.0, slope: float = -3.8) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    gap = np.exp(rng.normal(1.9, 0.45, n)) - 1
    gap = np.clip(gap, 0.5, None)
    contested = rng.random(n) < expit(intercept + slope * np.log1p(gap))
    return pd.DataFrame({"gap": gap, "contested": contested, "gameId": rng.integers(0, 10, n), "box": True})


def test_the_mapping_refuses_a_frame_with_an_outcome_or_a_foul_column() -> None:
    frame = labelled(200, 0)
    assert set(frame.columns) == set(value_mapping.MAPPING_COLUMNS)
    value_mapping.fit_mapping(frame)
    for forbidden in ("outcome", "fouled"):
        with pytest.raises(ValueError, match="outcome or foul"):
            value_mapping.fit_mapping(frame.assign(**{forbidden: True}))


def test_the_mapping_frame_keeps_labelled_box_score_threes_and_no_outcome() -> None:
    shots = pd.DataFrame(
        {
            "three": [True, True, True, False, True],
            "box": [True, True, False, True, True],
            "contested": [True, None, True, False, False],
            "gap": [3.0, 4.0, 5.0, 6.0, 7.0],
            "gameId": 1,
            "outcome": True,
            "fouled": False,
        }
    )
    frame = value_mapping.mapping_frame(shots, "gap")
    assert frame["gap"].tolist() == [3.0, 7.0] and set(frame.columns) == set(value_mapping.MAPPING_COLUMNS)


def test_delta_and_the_label_model_recover_planted_values() -> None:
    frame = labelled(20000, 1)
    mapping = value_mapping.fit_mapping(frame)
    x = np.log1p(frame["gap"])
    assert mapping.delta == pytest.approx(float(x[~frame["contested"]].mean() - x[frame["contested"]].mean()))
    assert mapping.intercept == pytest.approx(8.0, abs=0.4) and mapping.slope == pytest.approx(-3.8, abs=0.2)
    low, high = mapping.support
    assert low == pytest.approx(float(np.quantile(frame["gap"], 0.05))) and high == pytest.approx(float(np.quantile(frame["gap"], 0.95)))


def test_the_slopes_of_both_scenarios_match_finite_differences_of_their_curves() -> None:
    mapping = value_mapping.fit_mapping(labelled(3000, 2))
    gaps = np.linspace(mapping.support[0], mapping.support[1], 9)
    step = 1e-5
    for scenario in value_mapping.SCENARIOS:
        for rho in (None, (0.25, 0.02)):
            curve = value_mapping.scenario_curve(scenario, mapping, 0.26, 0.31, gaps, rho)
            above = value_mapping.scenario_curve(scenario, mapping, 0.26, 0.31, gaps + step, rho)
            below = value_mapping.scenario_curve(scenario, mapping, 0.26, 0.31, gaps - step, rho)
            for value, slope in (("value_fg", "slope_fg"), ("value_h_fg", "slope_h_fg")):
                assert np.allclose(curve[slope], (above[value] - below[value]) / (2 * step), atol=1e-6)
            assert curve["bound"] is False and curve["scenario"] == scenario and curve["assumption"]


def test_the_possession_slope_is_the_field_goal_slope_times_the_declared_factor() -> None:
    mapping = value_mapping.fit_mapping(labelled(3000, 3))
    gaps = np.array([4.0, 8.0])
    for scenario in value_mapping.SCENARIOS:
        curve = value_mapping.scenario_curve(scenario, mapping, 0.26, 0.31, gaps, (0.24, 0.03))
        assert np.allclose(curve["slope_h_fg"], curve["slope_fg"] * (3 - 0.24 + 0.03) / 3)
        chance = value_mapping.scenario_curve(scenario, mapping, 0.26, 0.31, gaps, None)
        assert np.allclose(chance["value_h_fg"], chance["value_fg"])


def test_the_gap_only_scenario_returns_the_uncontested_rate_at_the_uncontested_mean() -> None:
    mapping = value_mapping.fit_mapping(labelled(3000, 4))
    delta = 0.26
    p_con = 0.31
    gap = float(np.expm1(mapping.mean_contested + mapping.delta))
    curve = value_mapping.scenario_curve("gap_only", mapping, delta, p_con, np.array([gap]), None)
    assert curve["value_fg"][0] == pytest.approx(3 * expit(np.log(p_con / (1 - p_con)) + delta))


def simulate_outcomes(frame: pd.DataFrame, phi: float, psi: float, rng: np.random.Generator) -> np.ndarray:
    x = np.log1p(frame["gap"].to_numpy())
    return rng.random(len(frame)) < expit(-1.6 + phi * x + psi * frame["contested"].to_numpy())


def label_contrast(frame: pd.DataFrame, made: np.ndarray) -> float:
    open_rate = made[~frame["contested"].to_numpy()].mean()
    contested_rate = made[frame["contested"].to_numpy()].mean()
    return float(np.log(open_rate / (1 - open_rate)) - np.log(contested_rate / (1 - contested_rate)))


def test_inside_the_working_model_the_two_logit_slopes_fall_on_either_side_of_the_truth_and_outside_they_do_not() -> None:
    frame = labelled(400000, 5)
    mapping = value_mapping.fit_mapping(frame)
    x = np.log1p(frame["gap"].to_numpy())
    label_slope = value_mapping.label_slope(mapping, x)
    assert value_mapping.working_model_condition(mapping, x)["max"] < 1
    rng = np.random.default_rng(0)
    phi, psi = 0.5, -0.2
    contrast = label_contrast(frame, simulate_outcomes(frame, phi, psi, rng))
    truth = phi + (-psi) * label_slope.mean()
    assert contrast * label_slope.mean() < truth < contrast / mapping.delta
    outside = label_contrast(frame, simulate_outcomes(frame, 0.2, 0.25, rng))
    truth_outside = 0.2 + (-0.25) * label_slope.mean()
    assert not (outside * label_slope.mean() < truth_outside < outside / mapping.delta)


def test_the_reference_slope_conversion_equals_the_hand_calculation() -> None:
    reference = value_mapping.reference_slopes(0.3327, 0.4632)
    assert reference["three"]["per_log_unit"] == pytest.approx(0.032 / 1.5 / (0.3327 * 0.6673) * 6)
    assert reference["three"]["per_log_unit"] == pytest.approx(0.577, abs=5e-4)
    assert reference["three"]["per_foot"] == pytest.approx(0.096, abs=5e-4)
    assert reference["two"]["per_foot"] == pytest.approx(0.080, abs=6e-4) and reference["two"]["per_log_unit"] == pytest.approx(
        0.402, abs=2e-3
    )


def test_the_isotonic_label_model_is_monotone_non_increasing_and_needs_no_tuning() -> None:
    frame = labelled(2000, 6)
    isotonic = value_mapping.isotonic_label_model(frame)
    assert np.all(np.diff(isotonic["probability"]) <= 1e-12) and np.all(np.diff(isotonic["x"]) >= 0)
    hand = value_mapping.pool_adjacent_violators(np.array([1.0, 0.0, 1.0, 0.0, 0.0]), np.ones(5))
    assert np.allclose(hand, [1.0, 0.5, 0.5, 0.0, 0.0])
    mapping = value_mapping.fit_mapping(frame)
    secants = value_mapping.secant_slopes(frame, mapping, isotonic)
    assert secants["isotonic"] < 0 and secants["logistic"] < 0


def test_game_resamples_count_a_game_drawn_twice_as_two_games_and_never_discard_a_resample() -> None:
    frame = labelled(1500, 7)
    games = np.sort(frame["gameId"].unique())
    resamples = np.array([games, np.repeat(games[:1], len(games))])
    draws = value_mapping.bootstrap_mapping(frame, resamples)
    assert len(draws) == 2
    assert draws.loc[0, "delta"] == pytest.approx(value_mapping.fit_mapping(frame).delta)
    only = frame[frame["gameId"] == games[0]]
    assert draws.loc[1, "delta"] == pytest.approx(value_mapping.fit_mapping(only).delta)
    assert "condition_max" in draws.columns


def test_leave_one_game_out_mappings_use_no_row_of_the_held_out_game() -> None:
    frame = labelled(1500, 8)
    held = value_mapping.leave_one_game_out(frame)
    game = int(frame["gameId"].iloc[0])
    expected = value_mapping.fit_mapping(frame[frame["gameId"] != game])
    assert held[game].delta == pytest.approx(expected.delta) and held[game].slope == pytest.approx(expected.slope)


def test_calibration_of_a_correct_curve_has_slope_one_and_intercept_zero() -> None:
    rng = np.random.default_rng(0)
    probability = rng.uniform(0.2, 0.6, 200000)
    made = rng.random(len(probability)) < probability
    result = value_mapping.score_curve(probability, made)
    assert result["calibration_slope"] == pytest.approx(1.0, abs=0.03) and result["calibration_intercept"] == pytest.approx(0.0, abs=0.02)
    assert result["log_score"] == pytest.approx(float(np.where(made, np.log(probability), np.log1p(-probability)).sum()))
