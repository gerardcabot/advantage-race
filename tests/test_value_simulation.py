from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from advantage_race import value_mapping, value_simulation
from advantage_race.value_numeric import expit
from tests.test_value_mapping import labelled
from tests.value_fixtures import planted_cells


def structure(players: int = 120, seed: int = 0) -> value_simulation.SeasonStructure:
    return value_simulation.season_structure(planted_cells(players, 0.0, seed))


def test_the_structure_keeps_players_with_an_attempt_and_their_fold() -> None:
    cells = planted_cells(30, 0.0, 1)
    cells.loc[cells.index[0], ["n_1", "y_1", "n_0", "y_0"]] = 0
    built = value_simulation.season_structure(cells)
    assert len(built.n_1) == 29 and built.fold.tolist() == (np.arange(29) % 10).tolist()
    assert built.share == pytest.approx(built.n_1 / (built.n_1 + built.n_0))


def test_simulated_cells_reproduce_the_planted_contrast_and_correlation() -> None:
    built = structure(4000, 2)
    truth = value_simulation.ContrastTruth(contrast=0.3, correlation=0.5, omega=0.0, intercept=-0.7, shooter_sd=0.4)
    cells, skill = value_simulation.simulate_contrast_cells(built, truth, np.random.default_rng(0))
    assert np.corrcoef(skill, built.share)[0, 1] == pytest.approx(0.5, abs=0.05)
    assert skill.std() == pytest.approx(0.4, abs=0.03)
    rate_1 = cells["y_1"].sum() / cells["n_1"].sum()
    rate_0 = cells["y_0"].sum() / cells["n_0"].sum()
    assert (cells["y_1"] <= cells["n_1"]).all() and rate_1 > rate_0


def test_one_estimator_seed_reports_every_estimator_the_gate_and_the_interval() -> None:
    truth = value_simulation.ContrastTruth(contrast=0.4, correlation=0.0, omega=0.0, intercept=-0.7, shooter_sd=0.15)
    result = value_simulation.estimator_seed(structure(240, 3), truth, seed=5, resamples=60, estimators=True)
    for key in (
        "conditional_ml",
        "mantel_haenszel",
        "pooled",
        "random_intercept",
        "between_within",
        "gate_passed",
        "fold_sum",
        "plug_in_fold_sum",
    ):
        assert key in result, key
    assert result["interval"]["low"] < result["conditional_ml"] < result["interval"]["high"]
    assert result["gate_passed"] and result["interval_excludes_zero"]
    again = value_simulation.estimator_seed(structure(240, 3), truth, seed=5, resamples=60, estimators=True)
    assert again == result


def test_the_summary_applies_the_declared_pass_condition_and_tolerance() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for correlation, shift in ((-0.5, -0.05), (0.0, 0.0), (0.5, 0.05)):
        for _ in range(200):
            cml = 0.25 + rng.normal(0, 0.04)
            rows.append(
                {
                    "correlation": correlation,
                    "contrast": 0.25,
                    "conditional_ml": cml,
                    "random_intercept": cml + shift,
                    "between_within": cml + rng.normal(0, 0.001),
                }
            )
    summary = value_simulation.correlation_summary(pd.DataFrame(rows))
    assert summary["conditional_ml"]["passes"] and not summary["random_intercept"]["passes"]
    assert 0 < summary["between_within_tolerance"] < 0.01


def test_the_scenario_truths_cover_the_declared_grid() -> None:
    truths = value_simulation.scenario_truths(0.577, 0.096)
    families = {truth.family for truth in truths}
    assert families == {"inside", "outside_psi_positive", "outside_phi_negative", "outside_plateau"}
    assert {truth.plateau_ft for truth in truths if truth.plateau_ft is not None} == {3.5, 4.0, 6.0}
    assert {truth.psi for truth in truths} == {-0.1, 0.0, 0.1}


def test_a_scenario_seed_reports_coverage_of_the_true_average_slope() -> None:
    frame = labelled(600, 9)
    mapping = value_mapping.fit_mapping(frame)
    games = np.sort(frame["gameId"].unique())
    rng = np.random.default_rng(0)
    draws = value_mapping.bootstrap_mapping(frame, rng.choice(games, (40, len(games))))
    truth = value_simulation.ScenarioTruth("inside", "reference", phi=0.577, psi=0.0, plateau_ft=None, per_foot=0.096)
    world = value_simulation.scenario_world(frame, mapping, draws)
    result = value_simulation.scenario_seed(structure(240, 4), world, truth, intercept=-0.7, shooter_sd=0.15, seed=1)
    assert set(result) >= {
        "conditional_ml",
        "gate_passed",
        "interval_excludes_zero",
        "average_inside",
        "true_average_slope",
        "points_inside",
    }
    assert result["true_average_slope"] == pytest.approx(0.577)
    assert len(result["points_inside"]) == 3


def test_plateau_truths_have_no_slope_beyond_the_plateau() -> None:
    truth = value_simulation.ScenarioTruth("outside_plateau", "plateau", phi=0.0, psi=0.0, plateau_ft=4.0, per_foot=0.1)
    x = np.log1p(np.array([2.0, 3.9, 4.1, 9.0]))
    assert value_simulation.truth_derivative(truth, x).tolist() == pytest.approx([0.3, 0.49, 0.0, 0.0])
    assert value_simulation.truth_effect(truth, x).tolist() == pytest.approx([0.2, 0.39, 0.4, 0.4])


def test_the_isotonic_truth_draws_gaps_whose_label_probability_is_the_step_curve() -> None:
    frame = labelled(4000, 10)
    isotonic = value_mapping.isotonic_label_model(frame)
    x_open, x_contested = value_simulation.isotonic_gap_pools(frame, isotonic)
    rng = np.random.default_rng(0)
    drawn_open = rng.choice(x_open["x"], 20000, p=x_open["weight"])
    drawn_contested = rng.choice(x_contested["x"], 20000, p=x_contested["weight"])
    assert drawn_open.mean() > drawn_contested.mean()
    assert x_open["weight"].sum() == pytest.approx(1.0) and x_contested["weight"].sum() == pytest.approx(1.0)


def test_method_of_moments_variance_removes_the_sampling_part() -> None:
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(400), 30)
    values = rng.normal(0, 0.3, 400)[groups] + rng.normal(0, 1.0, len(groups))
    assert value_simulation.between_group_variance(values, groups) == pytest.approx(0.09, abs=0.03)
    assert value_simulation.between_group_variance(rng.normal(0, 1, 2000), np.repeat(np.arange(100), 20)) >= 0.0


def test_binomial_rows_equal_expanded_bernoulli_rows_in_the_conditional_likelihood_check() -> None:
    checks = value_simulation.engine_checks(np.random.default_rng(0))
    assert checks["conditional_equals_enumeration"] and checks["max_abs_difference"] < 1e-9
    assert expit(0.0) == 0.5
