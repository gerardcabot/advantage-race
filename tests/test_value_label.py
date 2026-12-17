from __future__ import annotations

from math import comb

import numpy as np
import pandas as pd
import pytest

from advantage_race import value_label
from advantage_race.closing_model import SamplerSettings
from advantage_race.race_simulation import gate_rule
from tests.value_fixtures import planted_cells

GRID_CHUNKS = 50
FAST = SamplerSettings(
    chains=2, warmup=300, draws=300, seed=0, target_accept=0.9, max_draws=3000, max_target_accept=0.99, chain_method="sequential"
)


def brute_force(n_1: int, y_1: int, n_0: int, y_0: int, delta: float) -> float:
    total = y_1 + y_0
    weights = {k: comb(n_1, k) * comb(n_0, total - k) * np.exp(k * delta) for k in range(max(0, total - n_0), min(n_1, total) + 1)}
    return float(np.log(weights[y_1] / sum(weights.values())))


def test_the_conditional_probability_equals_brute_force_enumeration() -> None:
    cells = pd.DataFrame({"n_1": [3, 5, 2, 4], "y_1": [1, 5, 0, 2], "n_0": [4, 2, 6, 0], "y_0": [2, 0, 3, 0]}, index=[1, 2, 3, 4])
    tables = value_label.conditional_tables(cells)
    for delta in (-0.7, 0.0, 0.4):
        got = value_label.player_log_probability(tables, np.array([delta]))[0]
        expected = [brute_force(*row, delta) for row in cells.to_numpy()]
        assert np.allclose(got, expected, atol=1e-12)
    assert value_label.player_log_probability(tables, np.array([1.3]))[0][3] == pytest.approx(0.0)


def test_the_conditional_probabilities_of_all_tables_with_one_margin_sum_to_one() -> None:
    n_1, n_0, total = 4, 5, 3
    logs = [
        value_label.player_log_probability(
            value_label.conditional_tables(pd.DataFrame({"n_1": [n_1], "y_1": [k], "n_0": [n_0], "y_0": [total - k]})), np.array([0.6])
        )[0][0]
        for k in range(0, total + 1)
    ]
    assert np.exp(logs).sum() == pytest.approx(1.0)


def test_the_cml_recovers_a_planted_contrast_and_mantel_haenszel_agrees() -> None:
    estimates = []
    for seed in range(8):
        cells = planted_cells(240, 0.3, seed)
        estimate = value_label.conditional_ml(value_label.conditional_tables(cells))
        estimates.append(estimate.delta)
        assert estimate.converged and abs(value_label.mantel_haenszel(cells) - estimate.delta) < 0.01
    assert abs(np.mean(estimates) - 0.3) < 3 * np.std(estimates, ddof=1) / np.sqrt(len(estimates))


def test_a_player_constant_and_one_cell_players_leave_the_estimate_unchanged() -> None:
    cells = planted_cells(60, 0.2, 3)
    base = value_label.conditional_ml(value_label.conditional_tables(cells)).delta
    extra = pd.DataFrame({"n_1": [0, 7, 0], "y_1": [0, 3, 0], "n_0": [9, 0, 0], "y_0": [4, 0, 0]}, index=[900, 901, 902])
    assert value_label.conditional_ml(value_label.conditional_tables(pd.concat([cells, extra]))).delta == pytest.approx(base, abs=1e-10)
    rng = np.random.default_rng(0)
    skill = rng.normal(-0.5, 0.2, 400)
    shifted = skill.copy()
    shifted[:200] += 1.5
    estimates = []
    for values in (skill, shifted):
        rng = np.random.default_rng(1)
        n_1 = np.full(400, 60)
        n_0 = np.full(400, 140)
        frame = pd.DataFrame(
            {
                "n_1": n_1,
                "y_1": rng.binomial(n_1, 1 / (1 + np.exp(-(values + 0.25)))),
                "n_0": n_0,
                "y_0": rng.binomial(n_0, 1 / (1 + np.exp(-values))),
            }
        )
        estimates.append(value_label.conditional_ml(value_label.conditional_tables(frame)).delta)
    assert abs(estimates[0] - 0.25) < 0.08 and abs(estimates[1] - 0.25) < 0.08


def test_the_quadrature_posterior_matches_a_fine_grid() -> None:
    tables = value_label.conditional_tables(planted_cells(40, 0.3, 5))
    posterior = value_label.quadrature_posterior(tables)
    grid = np.linspace(posterior.mode - 12 * posterior.sd, posterior.mode + 12 * posterior.sd, 200001)
    log_density = np.concatenate([value_label.log_posterior(tables, chunk) for chunk in np.array_split(grid, GRID_CHUNKS)])
    density = np.exp(log_density - value_label.log_posterior(tables, np.array([posterior.mode]))[0])
    density /= density.sum()
    cumulative = np.cumsum(density)
    assert posterior.mean == pytest.approx(float((grid * density).sum()), abs=1e-6)
    assert posterior.low == pytest.approx(float(grid[np.searchsorted(cumulative, 0.025)]), abs=1e-4)
    assert posterior.high == pytest.approx(float(grid[np.searchsorted(cumulative, 0.975)]), abs=1e-4)


def test_the_nuts_posterior_agrees_with_quadrature() -> None:
    tables = value_label.conditional_tables(planted_cells(60, 0.3, 7))
    fit = value_label.fit_contrast_nuts(tables, FAST)
    assert fit.passed
    check = value_label.agreement(fit, value_label.quadrature_posterior(tables))
    assert check["agrees"], check
    assert value_label.AGREEMENT_Z == pytest.approx(2.394, abs=5e-4)


def test_player_folds_score_each_held_out_player_once_and_training_never_sees_him() -> None:
    cells = planted_cells(50, 0.4, 11)
    folds = value_label.contrast_folds(cells)
    assert sorted(folds) == list(range(10))
    seen: list[int] = []
    for fold in folds.values():
        assert not set(fold.train.index) & set(fold.test.index)
        seen.extend(fold.test.index)
    assert sorted(seen) == sorted(cells.index)
    one = folds[0]
    changed = one.test.copy()
    changed["y_1"] = changed["n_1"]
    train_tables = value_label.conditional_tables(one.train)
    first = value_label.plug_in_fold_difference(train_tables, value_label.conditional_tables(one.test))
    second = value_label.plug_in_fold_difference(train_tables, value_label.conditional_tables(changed))
    assert value_label.conditional_ml(train_tables).delta == value_label.conditional_ml(value_label.conditional_tables(one.train)).delta
    assert first != second


def test_the_posterior_mean_fold_score_by_quadrature_matches_posterior_draws() -> None:
    cells = planted_cells(80, 0.5, 2)
    fold = value_label.contrast_folds(cells)[3]
    train = value_label.conditional_tables(fold.train)
    test = value_label.conditional_tables(fold.test)
    exact = value_label.quadrature_fold_difference(train, test)
    posterior = value_label.quadrature_posterior(train)
    rng = np.random.default_rng(0)
    grid = np.linspace(posterior.mode - 8 * posterior.sd, posterior.mode + 8 * posterior.sd, 4001)
    weights = np.exp(value_label.log_posterior(train, grid) - value_label.log_posterior(train, np.array([posterior.mode]))[0])
    draws = rng.choice(grid, 20000, p=weights / weights.sum())
    assert value_label.draws_fold_difference(draws, test) == pytest.approx(exact, abs=0.02)


def test_the_gate_uses_the_step_5_rule_on_player_folds() -> None:
    cells = planted_cells(240, 0.5, 4)
    result = value_label.fold_gate(cells, value_label.quadrature_fold_difference)
    assert result == gate_rule(result["per_fold_values"]) | {"per_fold_values": result["per_fold_values"]}
    assert result["games"] == 10 and result["passed"]
    null = value_label.fold_gate(planted_cells(240, 0.0, 4), value_label.quadrature_fold_difference)
    assert not null["passed"]


def test_points_follow_the_declared_formulas() -> None:
    cells = pd.DataFrame({"n_1": [10, 20, 0], "y_1": [4, 9, 0], "n_0": [30, 10, 50], "y_0": [9, 3, 40]}, index=[1, 2, 3])
    p_con = value_label.pooled_contested_rate(cells)
    assert p_con == pytest.approx(12 / 40)
    points = value_label.contrast_points(0.2, p_con)
    p_unc = 1 / (1 + np.exp(-(np.log(0.3 / 0.7) + 0.2)))
    assert points == pytest.approx(3 * (p_unc - 0.3))
    assert value_label.raw_pooled_difference(cells) == pytest.approx(13 / 30 - 12 / 40)
    weighted = value_label.player_weighted_points(0.2, pd.Series({1: 0.3, 2: 0.4}), cells)
    by_hand = (
        40 * 3 * (1 / (1 + np.exp(-(np.log(0.3 / 0.7) + 0.2))) - 0.3) + 30 * 3 * (1 / (1 + np.exp(-(np.log(0.4 / 0.6) + 0.2))) - 0.4)
    ) / 70
    assert weighted == pytest.approx(by_hand)


def test_the_player_bootstrap_recomputes_the_contrast_and_the_contested_rate_together() -> None:
    cells = planted_cells(120, 0.3, 9)
    rng = np.random.default_rng(0)
    resamples = [rng.choice(cells.index.to_numpy(), len(cells)) for _ in range(40)]
    draws = value_label.bootstrap_contrast(cells, resamples)
    assert draws.shape == (40, 3) and list(draws.columns) == ["delta", "p_con", "delta_pts"]
    first = cells.loc[resamples[0]]
    assert draws.loc[0, "p_con"] == pytest.approx(value_label.pooled_contested_rate(first))
    assert draws.loc[0, "delta"] == pytest.approx(value_label.conditional_ml(value_label.conditional_tables(first)).delta, abs=1e-8)
    assert draws.loc[0, "delta_pts"] == pytest.approx(value_label.contrast_points(draws.loc[0, "delta"], draws.loc[0, "p_con"]))


SENTENCE_NUMBERS = {
    "delta": 0.2,
    "low": 0.1,
    "high": 0.3,
    "points": 0.12,
    "points_chance": 0.13,
    "power_half": "16",
    "power_full": "88–91",
    "null_interval": "8–9",
    "interval_power_half": "90–95",
}


@pytest.mark.parametrize(
    ("rule", "excludes", "evidence", "start"),
    [
        (True, True, "confirmed", "An uncontested three and a contested three of the same player differ in make probability: Δ_three = "),
        (
            True,
            False,
            "rule_only",
            "The held-out rule holds for a difference between uncontested and contested threes of the same player, but",
        ),
        (
            False,
            True,
            "estimated_not_confirmed",
            "A difference between uncontested and contested threes of the same player is estimated at",
        ),
        (
            False,
            False,
            "not_distinguishable",
            "A difference in three-point make rate between contested and uncontested attempts of the same",
        ),
    ],
)
def test_the_four_outcomes_and_their_sentences(rule: bool, excludes: bool, evidence: str, start: str) -> None:
    outcome = value_label.classify(rule, excludes, converged=True, null_passes=0, null_seeds=100)
    assert outcome == evidence
    sentence = value_label.sentence(outcome, SENTENCE_NUMBERS)
    assert sentence.startswith(start)
    assert ("confirms" in sentence) == (evidence == "confirmed")


def test_the_sentences_are_verbatim() -> None:
    assert value_label.sentence("confirmed", SENTENCE_NUMBERS) == (
        "An uncontested three and a contested three of the same player differ in make probability: Δ_three = 0.200 logit "
        "(95% interval 0.100, 0.300), 0.120 points per shot on the possession horizon (0.130 on the chance). The held-out rule confirms it."
    )
    assert value_label.sentence("rule_only", SENTENCE_NUMBERS) == (
        "The held-out rule holds for a difference between uncontested and contested threes of the same player, but the 95% interval of "
        "Δ_three = 0.200 logit (0.100, 0.300) includes zero. It is reported as not confirmed."
    )
    assert value_label.sentence("estimated_not_confirmed", SENTENCE_NUMBERS) == (
        "A difference between uncontested and contested threes of the same player is estimated at Δ_three = 0.200 logit "
        "(95% interval 0.100, 0.300, which excludes zero), 0.120 points per shot on the possession horizon (0.130 on the chance). "
        "The held-out rule did not confirm it. In simulation that rule passed in 16% of seasons with a true contrast of half the published "
        "reference size and in 88–91% at the full size, and an interval of this kind excluded zero in 8–9% of seasons with no contrast "
        "(nominal 5%)."
    )
    assert value_label.sentence("not_distinguishable", SENTENCE_NUMBERS) == (
        "A difference in three-point make rate between contested and uncontested attempts of the same player is not distinguishable from "
        "zero in a season of ACB aggregates: Δ_three = 0.200 logit (95% interval 0.100, 0.300). In simulation the interval excluded zero "
        "in 90–95% of seasons with a true contrast of half the published reference size; a defender effect "
        "confined to gaps below 4 ft would "
        "not be seen by this contrast."
    )


def test_inconclusive_outcomes_come_first_and_the_interval_clause_is_added_when_not_calibrated() -> None:
    assert value_label.classify(True, True, converged=False, null_passes=0, null_seeds=100) == "inconclusive_convergence"
    assert value_label.classify(True, True, converged=True, null_passes=6, null_seeds=100) == "inconclusive_rule_not_calibrated"
    assert value_label.classify(True, True, converged=True, null_passes=5, null_seeds=100) == "confirmed"
    assert value_label.interval_calibration_threshold(100) == 10
    clause = "the interval is not calibrated: it excluded zero in 12 of 100 simulated seasons with no contrast"
    for outcome in ("estimated_not_confirmed", "not_distinguishable"):
        assert clause in value_label.sentence(outcome, SENTENCE_NUMBERS, uncalibrated_interval=(12, 100))
    assert clause not in value_label.sentence("confirmed", SENTENCE_NUMBERS, uncalibrated_interval=(12, 100))


def test_the_headline_exists_only_when_confirmed_and_positive() -> None:
    assert value_label.headline("confirmed", 0.2) == "delta_pts_h"
    assert value_label.headline("confirmed", -0.2) is None
    for outcome in value_label.EVIDENCE[1:]:
        assert value_label.headline(outcome, 0.2) is None


def test_block_imputation_keeps_integer_tables_and_never_removes_more_than_the_contested_misses() -> None:
    cells = pd.DataFrame({"n_1": [10, 12, 8], "y_1": [4, 5, 3], "n_0": [5, 20, 9], "y_0": [4, 6, 9]}, index=[1, 2, 3])
    blocks = pd.Series({1: 50, 2: 6, 3: 40})
    rng = np.random.default_rng(0)
    for _ in range(50):
        imputed = value_label.remove_blocked(cells, blocks, 0.9, rng)
        assert imputed.dtypes.map(lambda kind: np.issubdtype(kind, np.integer)).all()
        removed = cells["n_0"] - imputed["n_0"]
        assert (removed >= 0).all() and (removed <= cells["n_0"] - cells["y_0"]).all()
        assert (imputed["y_0"] == cells["y_0"]).all() and (imputed[["n_1", "y_1"]] == cells[["n_1", "y_1"]]).all().all()
    assert (
        value_label.remove_blocked(cells, blocks, 1.0, rng)["n_0"]
        == cells["y_0"].where(blocks >= cells["n_0"] - cells["y_0"], cells["n_0"] - blocks)
    ).all()


def test_the_random_intercept_likelihood_recovers_the_contrast_without_correlation() -> None:
    estimates = [value_label.random_intercept_ml(planted_cells(240, 0.3, seed))["delta"] for seed in range(4)]
    assert abs(np.mean(estimates) - 0.3) < 0.08


@pytest.mark.heavy
def test_the_varying_contrast_and_between_within_models_recover_their_parameters() -> None:
    cells = planted_cells(240, 0.3, 21)
    between_within = value_label.fit_between_within(cells, FAST)
    assert abs(float(between_within.samples["delta"].mean()) - 0.3) < 0.12
    varying = value_label.fit_varying_contrast(value_label.conditional_tables(cells), FAST)
    assert abs(float(varying.samples["delta"].mean()) - 0.3) < 0.12
