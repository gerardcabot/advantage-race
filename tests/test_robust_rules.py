from __future__ import annotations

import numpy as np
import pytest

from advantage_race.closing_report import measurement_band
from advantage_race.robust_rules import (
    CURVE_QUANTITIES,
    SeedFit,
    Summary3,
    attribution,
    attribution_table,
    band_a,
    band_b,
    better_out_of_sample,
    bias,
    bias_sentence,
    gate_checks,
    heteroscedasticity_clear,
    identified,
    lag_sentence,
    lag_status,
    lambda_read,
    moves,
    outcome,
    paired,
    qualifier_sentence,
    readme_model_sentence,
    select_error_model,
    truncation_check,
)

SIGMA = 0.547


def row(amplitude_low: float, passed: bool = True, derived: bool = True, amplitude: float = 3.4, half_life: float = 0.5) -> dict:
    typical = {}
    for name, median in (("amplitude_ft", amplitude), ("half_life_s", half_life), ("attractor_ft", 4.0)):
        typical.update({f"{name}_low": median - 0.5, f"{name}_median": median, f"{name}_high": median + 0.5})
    typical["amplitude_ft_low"] = amplitude_low
    return {
        "typical": typical,
        "diagnostics": {"passed": passed, "outcome": "accept" if passed else "fail_budget"},
        "derived_diagnostics_passed": derived,
    }


def test_a_quantity_moves_only_when_the_later_median_is_strictly_outside_the_earlier_interval() -> None:
    earlier = Summary3(1.0, 2.0, 3.0)
    assert not moves(Summary3(0.0, 1.0, 5.0), earlier)
    assert not moves(Summary3(0.0, 3.0, 5.0), earlier)
    assert moves(Summary3(0.0, 3.0001, 5.0), earlier)
    assert moves(Summary3(0.0, 0.9999, 5.0), earlier)


def test_attribution_names_each_step_of_the_chain_whose_later_median_leaves_the_earlier_interval() -> None:
    base = Summary3(1.0, 2.0, 3.0)
    assert attribution({"R0": base, "R1_0": Summary3(3.5, 4.0, 4.5), "R1": Summary3(3.5, 4.0, 4.5), "R2": Summary3(3.5, 4.0, 4.5)}) == [
        "R1_0"
    ]
    assert attribution({"R0": base, "R1_0": base, "R1": base, "R2": Summary3(4.0, 5.0, 6.0)}) == ["R2"]
    drifting = {"R0": base, "R1_0": Summary3(1.8, 2.8, 3.8), "R1": Summary3(2.6, 3.6, 4.6), "R2": Summary3(3.4, 4.4, 5.4)}
    assert attribution(drifting) == ["joint"]


def test_gate_verdict_uses_step_4s_band_and_prints_the_band_implied_by_the_fitted_error() -> None:
    original = measurement_band(SIGMA, 0.95)
    assert band_b(SIGMA) == pytest.approx(original)
    assert band_a(0.1, SIGMA) == pytest.approx(0.1 * original)
    between = gate_checks(row(0.5 * original), 0.1, SIGMA, True)
    assert not between["passed"]
    assert between["exceeds_band_a"]
    assert between["band_a_ft"] < between["band_b_ft"]
    equal = gate_checks(row(original), 0.1, SIGMA, True)
    assert not equal["checks"]["amplitude_lower_bound_exceeds_measurement_band"]
    above = gate_checks(row(original + 0.01), 0.1, SIGMA, True)
    assert above["passed"]


def test_gate_check_four_appears_only_when_held_out_fits_exist_and_any_failure_fails_the_gate() -> None:
    assert "leave_one_game_out_fits_converged" not in gate_checks(row(3.0), 1.0, SIGMA, None)["checks"]
    assert not gate_checks(row(3.0), 1.0, SIGMA, False)["passed"]
    assert not gate_checks(row(3.0, passed=False), 1.0, SIGMA, True)["passed"]
    assert not gate_checks(row(3.0, derived=False), 1.0, SIGMA, True)["passed"]


def test_out_of_sample_rule_needs_more_than_four_and_more_than_z_times_the_se() -> None:
    assert not better_out_of_sample(4.0, 0.1)
    assert better_out_of_sample(4.01, 0.1)
    assert not better_out_of_sample(10.0, 10.0 / 1.959)
    assert better_out_of_sample(10.0, 10.0 / 1.96 - 0.01)


def test_paired_difference_uses_the_per_game_se_of_eq_23() -> None:
    model = {1: 10.0, 2: 12.0, 3: 5.0}
    reference = {1: 8.0, 2: 9.0, 3: 6.0}
    result = paired(model, reference)
    differences = np.array([2.0, 3.0, -1.0])
    assert result["difference"] == pytest.approx(4.0)
    assert result["se"] == pytest.approx(np.sqrt(3 * differences.var(ddof=1)))
    assert result["games_better"] == 2


def seeds(rows: list[tuple[float, float, float, float]], converged: bool = True) -> list[SeedFit]:
    return [SeedFit(seed, converged, low, high, one, median) for seed, (low, high, one, median) in enumerate(rows)]


GOOD_ZERO = [(0.0, 0.3, 0.25, 0.1)] * 3
GOOD_ONE = [(0.6, 1.4, 1.3, 1.0)] * 3


def test_identification_passes_only_when_every_seed_recovers_both_truths_and_separates_them() -> None:
    assert identified(seeds(GOOD_ZERO), seeds(GOOD_ONE), 3)["identified"]
    assert not identified(seeds(GOOD_ZERO), seeds([(1.01, 1.4, 1.3, 1.2)] + GOOD_ONE[1:]), 3)["identified"]
    assert not identified(seeds(GOOD_ZERO), seeds([(0.6, 0.99, 0.9, 0.8)] + GOOD_ONE[1:]), 3)["identified"]
    touching = identified(seeds([(0.0, 0.7, 0.6, 0.2)] + GOOD_ZERO[1:]), seeds([(0.6, 1.4, 1.3, 1.0)] * 3), 3)
    assert not touching["identified"]


def test_a_failed_or_missing_seed_counts_as_not_identified() -> None:
    assert not identified(seeds(GOOD_ZERO, converged=False), seeds(GOOD_ONE), 3)["identified"]
    assert not identified(seeds(GOOD_ZERO), seeds(GOOD_ONE, converged=False), 3)["identified"]
    assert not identified(seeds(GOOD_ZERO[:2]), seeds(GOOD_ONE[:2]), 3)["identified"]


def test_heteroscedasticity_outside_gamma_blocks_lambda_when_an_s_id3_median_exceeds_every_s_id0_quantile() -> None:
    zero = seeds([(0.0, 0.3, 0.25, 0.1), (0.0, 0.4, 0.35, 0.1), (0.0, 0.2, 0.15, 0.1)])
    assert heteroscedasticity_clear(seeds([(0.0, 0.5, 0.4, 0.35)]), zero)["clear"]
    assert not heteroscedasticity_clear(seeds([(0.0, 0.5, 0.4, 0.3501)]), zero)["clear"]
    assert not heteroscedasticity_clear(seeds([(0.0, 0.5, 0.4, 0.1)], converged=False), zero)["clear"]
    assert not heteroscedasticity_clear([], zero)["clear"]


def test_truncation_check_fails_on_mass_near_the_bound_or_on_a_move_under_restriction() -> None:
    rng = np.random.default_rng(0)
    scale = rng.uniform(0.0, 0.8, 4000)
    stable = {"amplitude_ft": rng.normal(3.0, 0.2, 4000)}
    assert truncation_check(scale, stable, 1.0, 2.0)["passed"]
    near = np.concatenate([scale, np.full(250, 1.95)])
    assert not truncation_check(near, {"amplitude_ft": np.concatenate([stable["amplitude_ft"], np.full(250, 3.0)])}, 1.0, 2.0)["passed"]
    below = np.concatenate([scale, np.full(150, 1.95)])
    assert truncation_check(below, {"amplitude_ft": np.concatenate([stable["amplitude_ft"], np.full(150, 3.0)])}, 1.0, 2.0)["passed"]
    shifted = np.concatenate([rng.uniform(0.0, 1.0, 60), rng.uniform(1.2, 1.5, 3940)])
    result = truncation_check(shifted, {"amplitude_ft": rng.normal(3.0, 0.2, 4000)}, 1.0, 2.0)
    assert result["moves"]["lambda"] and not result["passed"]
    assert not truncation_check(np.full(10, 1.5), {}, 1.0, 2.0)["passed"]


def test_lambda_is_read_only_when_all_three_conditions_hold() -> None:
    yes = {"identified": True}
    assert lambda_read(yes, {"clear": True}, {"passed": True})
    assert not lambda_read({"identified": False}, {"clear": True}, {"passed": True})
    assert not lambda_read(yes, {"clear": False}, {"passed": True})
    assert not lambda_read(yes, {"clear": True}, {"passed": False})


def test_q1_rule_keeps_r0_unless_r1_converges_everywhere_and_wins_and_needs_more_for_r2() -> None:
    win = {"better": True}
    lose = {"better": False}
    assert select_error_model(True, True, win, True, True, win, True)["selected"] == "R2"
    assert select_error_model(True, True, win, True, True, win, False)["selected"] == "R1"
    assert select_error_model(True, True, win, True, False, win, True)["selected"] == "R1"
    assert select_error_model(True, True, win, False, True, win, True)["selected"] == "R1"
    assert select_error_model(True, True, win, True, True, lose, True)["selected"] == "R1"
    assert select_error_model(True, True, lose, True, True, win, True)["selected"] == "R0"
    assert select_error_model(False, True, win, True, True, win, True)["selected"] == "R0"
    assert select_error_model(True, False, win, True, True, win, True)["selected"] == "R0"
    assert select_error_model(True, True, None, True, True, win, True)["selected"] == "R0"


def chain(values: dict[str, float]) -> dict[str, dict[str, Summary3]]:
    return {quantity: {name: Summary3(value - 0.2, value, value + 0.2) for name, value in values.items()} for quantity in CURVE_QUANTITIES}


STABLE = chain({"R0": 3.0, "R1_0": 3.0, "R1": 3.0, "R2": 3.05})
ENDS_PASS = {name: {"converged": True, "passes_full_data_checks": True} for name in ("R1", "R3", "R3+")}


def test_outcome_one_when_r2_does_not_converge_and_names_the_cause() -> None:
    result = outcome(row(3.0, passed=False), gate_checks(row(3.0, passed=False), 0.1, SIGMA, True), STABLE, True, ENDS_PASS)
    assert result["id"] == 1 and "fail_budget" in result["sentence"]
    assert outcome(None, None, STABLE, True, ENDS_PASS)["id"] == 1


def test_a_derived_quantity_failure_is_outcome_two_through_check_two_not_outcome_one() -> None:
    derived = outcome(row(3.0, derived=False), gate_checks(row(3.0, derived=False), 0.1, SIGMA, True), STABLE, True, ENDS_PASS)
    assert derived["id"] == 2
    assert "step 4's gate does not pass: reported_quantities_converged." in derived["sentence"]


def test_outcome_two_names_the_failed_checks_and_flags_a_fold_only_failure() -> None:
    low = row(1.0)
    result = outcome(low, gate_checks(low, 0.1, SIGMA, True), STABLE, True, ENDS_PASS)
    assert result["id"] == 2
    assert "amplitude_lower_bound_exceeds_measurement_band" in result["sentence"] and "is not above" in result["sentence"]
    folds = outcome(row(3.0), gate_checks(row(3.0), 0.1, SIGMA, False), STABLE, True, ENDS_PASS)
    assert folds["id"] == 2 and folds["sentence"].endswith("not of the signal.")
    assert "is above" in folds["sentence"]


def test_outcome_three_reports_the_moved_quantity_with_its_chain_split() -> None:
    moved = chain({"R0": 3.0, "R1_0": 3.5, "R1": 3.6, "R2": 4.0})
    result = outcome(row(3.0), gate_checks(row(3.0), 0.1, SIGMA, True), moved, True, ENDS_PASS)
    assert result["id"] == 3
    assert (
        "3.00 → 4.00, of which 0.50 from the white scale, 0.10 from the heteroscedastic start and 0.40 from the persistent part"
        in result["sentence"]
    )


def test_outcome_four_when_nothing_moves_and_the_qualifier_only_when_lambda_is_not_read() -> None:
    gate = gate_checks(row(3.0), 0.1, SIGMA, True)
    stable = outcome(row(3.0), gate, STABLE, True, ENDS_PASS)
    assert stable["id"] == 4 and "qualifier" not in stable
    qualified = outcome(row(3.0), gate, STABLE, False, ENDS_PASS)
    assert qualified["id"] == 4 and "passes in all three" in qualified["sentence"]


def test_qualifier_lists_passing_failing_and_unconverged_ends() -> None:
    ends = {
        "R1": {"converged": True, "passes_full_data_checks": True},
        "R3": {"converged": True, "passes_full_data_checks": False},
        "R3+": {"converged": False, "passes_full_data_checks": True},
    }
    sentence = qualifier_sentence(ends, "summary")
    assert "passes for R1 and not for R3 (R3+ not converged)" in sentence
    assert sentence.endswith("gives summary.")


def test_bias_is_the_mean_fitted_minus_truth_over_seeds() -> None:
    result = bias([3.2, 3.4, 3.0], 3.0)
    assert result["mean"] == pytest.approx(0.2)
    assert result["seeds"] == 3
    assert bias([3.2, float("nan")], 3.0)["seeds"] == 1


def test_bias_sentence_reports_no_number_when_no_simulated_data_set_converged() -> None:
    empty = {name: bias([float("nan")], 1.0) for name in ("amplitude_ft", "half_life_s", "attractor_ft")}
    full = {name: bias([1.2, 1.4], 1.0) for name in ("amplitude_ft", "half_life_s", "attractor_ft")}
    assert "not reported" in bias_sentence(empty, full, 3) and "nan" not in bias_sentence(empty, full, 3)
    assert "by 0.30 ft" in bias_sentence(full, full, 3)


def test_lag_sentence_follows_the_pre_declared_text() -> None:
    assert lag_sentence([5, 6, 7], [], []) == (
        "The race-signal label of step 5 holds with the lag at every value in its 95% range (L = 5, 6, 7)."
    )
    assert lag_sentence([6], [7], []) == "The race-signal label of step 5 holds with L = 6 and not with L = 7."


def test_lag_sentence_names_unconverged_lags_apart_from_failing_ones() -> None:
    assert lag_sentence([6], [], [7]) == ("The race-signal label of step 5 holds with L = 6 and not with L = none (L = 7 not converged).")
    assert lag_sentence([6], [5], [7]) == ("The race-signal label of step 5 holds with L = 6 and not with L = 5 (L = 7 not converged).")
    assert lag_sentence([5, 6], [], []).endswith("(L = 5, 6).")


def test_no_outcome_two_to_four_is_written_before_check_four_exists() -> None:
    for fit in (row(3.0), row(1.0), row(3.0, derived=False)):
        result = outcome(fit, gate_checks(fit, 0.1, SIGMA, None), STABLE, True, ENDS_PASS)
        assert result["id"] is None and result["provisional"]
        assert result["sentence"] == "The D42 test is not complete: check 4 (ten held-out R2 fits) has not run."
    failed = outcome(row(3.0, passed=False), gate_checks(row(3.0, passed=False), 0.1, SIGMA, None), STABLE, True, ENDS_PASS)
    assert failed["id"] == 1


def test_q1_waits_for_complete_folds_of_r1_and_r2() -> None:
    win = {"better": True}
    pending = select_error_model(True, None, win, True, True, win, True)
    assert pending["selected"] is None and pending["pending"] == ["R1"]
    partial = select_error_model(True, True, win, True, None, win, True)
    assert partial["selected"] is None and partial["pending"] == ["R2"]


def test_identification_uses_the_one_sided_s_id0_quantile_not_the_upper_end() -> None:
    zero = seeds([(0.0, 0.7, 0.5, 0.2)] * 3)
    assert identified(zero, seeds([(0.6, 1.4, 1.3, 1.0)] * 3), 3)["identified"]


def test_truncation_fails_when_the_mass_near_the_bound_is_exactly_the_threshold() -> None:
    scale = np.concatenate([np.full(95, 0.5), np.full(5, 1.99)])
    result = truncation_check(scale, {}, 1.0, 2.0)
    assert result["mass_above_bound_share"] == pytest.approx(0.05)
    assert not result["passed"]


def test_fold_only_clause_is_absent_when_check_four_fails_with_another_check() -> None:
    low = row(1.0)
    result = outcome(low, gate_checks(low, 0.1, SIGMA, False), STABLE, True, ENDS_PASS)
    assert result["id"] == 2 and "not of the signal" not in result["sentence"]


def test_outcome_four_sentence_is_the_pre_declared_text() -> None:
    result = outcome(row(3.0), gate_checks(row(3.0), 0.1, SIGMA, True), STABLE, True, ENDS_PASS)
    assert result["sentence"] == (
        "With the tracking error's white scale and persistent part estimated from the data, step 4's closing curve and gate are "
        "unchanged: amplitude 3.05 [2.85, 3.25] ft, half-life 3.05 [2.85, 3.25] s, gate passed."
    )


def test_readme_model_sentence_is_the_pre_declared_text() -> None:
    fit = row(3.0)
    assert readme_model_sentence("R1", fit, gate_checks(fit, 0.1, SIGMA, True)) == (
        "The step 4 numbers shown are from R1: amplitude 3.40 [3.00, 3.90] ft, half-life 0.50 [0.00, 1.00] s, "
        f"gate passed (check 3 against step 4's band {measurement_band(SIGMA, 0.95):.2f} ft)."
    )


def test_bias_sentence_counts_only_converged_data_sets() -> None:
    two = {name: bias([1.2, 1.4], 1.0) for name in CURVE_QUANTITIES}
    three = {name: bias([1.2, 1.4, 1.3], 1.0) for name in CURVE_QUANTITIES}
    assert bias_sentence(two, three, 3).endswith("(2 of 3 simulated data sets each; the others failed the convergence protocol).")
    assert bias_sentence(three, three, 3).endswith("(3 simulated data sets each).")


def test_s_id3_bound_uses_converged_s_id0_seeds_only() -> None:
    zero = seeds([(0.0, 0.3, 0.25, 0.1), (0.0, 0.4, 0.35, 0.1)]) + [SeedFit(2, False, 0.0, 3.0, 2.9, 1.0)]
    result = heteroscedasticity_clear(seeds([(0.0, 0.5, 0.4, 0.5)]), zero)
    assert result["bound"] == pytest.approx(0.35)
    assert not result["clear"]


def test_lag_status_separates_holding_failing_unconverged_and_missing() -> None:
    complete = {"folds": 10, "expected_folds": 10, "full_fit": True}
    assert lag_status({"available": True, "converged": True, "passed": True}, complete) == "holding"
    assert lag_status({"converged": True, "passed": False}, complete) == "failing"
    assert lag_status({"converged": False, "passed": False}, complete) == "not converged"
    assert lag_status({"available": False, "converged": False, "passed": False}, complete) == "not available"
    assert lag_status({"converged": True, "passed": True}, {**complete, "folds": 9}) == "not available"
    assert lag_status({"converged": True, "passed": True}, {**complete, "full_fit": False}) == "not available"


def full_row(shift: float) -> dict:
    fit = row(3.0, amplitude=3.4 + shift)
    fit["parameters"] = {"kappa": [0.1, 0.2 + shift, 0.3], "drift_sd": [0.5, 0.6, 0.7]}
    fit["new_game"] = {"amplitude_ft_low": 1.0, "amplitude_ft_median": 2.0 + shift, "amplitude_ft_high": 3.0}
    fit["reliability"] = {"reliability_filtered_deviation_without_velocity": 0.9 + shift / 10}
    return fit


def test_attribution_table_covers_every_reported_quantity_and_names_the_step() -> None:
    rows = {"R0": full_row(0.0), "R1_0": full_row(0.0), "R1": full_row(0.0), "R2": full_row(2.0)}
    table = attribution_table(rows)
    assert table["typical.amplitude_ft"]["steps"] == ["R2"]
    assert table["parameters.kappa"]["steps"] == ["R2"]
    assert table["parameters.drift_sd"]["steps"] == ["joint"] and not table["parameters.drift_sd"]["moves"]
    assert table["new_game.amplitude_ft"]["differences"] == pytest.approx([0.0, 0.0, 2.0])
    assert table["reliability.reliability_filtered_deviation_without_velocity"]["steps"] is None
    assert table["typical.amplitude_ft"]["moves"]
