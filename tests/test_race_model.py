from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp, roots_hermitenorm
from scipy.stats import norm

from advantage_race.closing_model import COVERAGE, SamplerSettings
from advantage_race.closing_report import concatenate
from advantage_race.race_data import CAUSES, catch_table, person_period
from advantage_race.race_map import (
    LAML_TOLERANCE,
    Block,
    MapFailure,
    MapLayout,
    fellner_schall,
    fit_race_map,
    fixed_standard_errors,
    map_params,
    new_game_params,
    penalty,
)
from advantage_race.race_model import (
    AT_CATCH,
    MODEL_A,
    MODEL_B,
    MODEL_B_REC,
    MODEL_B_STAR,
    RACE_COLUMNS,
    TIME_ZERO_MODEL,
    build_design,
    catch_log_likelihood,
    fit_causes,
    fit_levels,
    fit_race_nuts,
    fit_scaling,
    held_out_score,
    lagged_a,
    log_probabilities,
    model_shape,
    nuts_params,
    restricted_cubic_basis,
)
from tests.race_fixtures import synthetic_design, synthetic_games

FAMILY_COVERAGE = COVERAGE


def test_the_time_zero_component_excludes_the_receivers_own_motion() -> None:
    columns = TIME_ZERO_MODEL.columns()
    assert "defender_part_at_catch" in columns and "log1p_first_gap" in columns
    excluded = {"approach_speed_at_catch", "receiver_part", "receiver_speed", "receiver_hoopward_speed", "closing_speed", "log1p_gap"}
    assert not excluded & set(columns)


def test_model_b_is_model_a_without_the_race_columns() -> None:
    assert MODEL_A.columns() == (*MODEL_B.columns(), *RACE_COLUMNS)
    assert MODEL_B.columns() == AT_CATCH
    assert "log1p_first_gap" in MODEL_B.columns() and "approach_speed_at_catch" in MODEL_B.columns()


def test_comparators_differ_from_b_only_by_their_declared_columns() -> None:
    assert MODEL_B_STAR.columns() == (*MODEL_B.columns(), "log1p_first_gap_x_time", "approach_speed_at_catch_x_time")
    assert MODEL_B_REC.columns() == (*MODEL_B.columns(), "receiver_speed", "receiver_hoopward_speed", "receiver_part")
    assert lagged_a(6).columns() == MODEL_A.columns()


@pytest.fixture(scope="module")
def frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    episodes, panel = concatenate(synthetic_games(3, 40, 3))
    rows = person_period(episodes, panel)
    return episodes, panel, rows, catch_table(episodes, rows)


def test_lagged_race_terms_are_the_row_zero_values_for_the_first_lag_rows(
    frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    _, _, rows, table = frames
    scaling = fit_scaling(rows, table, 0.1)
    levels = fit_levels(table)
    causes = fit_causes(rows)
    current = build_design(rows, table, MODEL_A, scaling, levels, causes, 20, 0.1)
    lagged = build_design(rows, table, lagged_a(6), scaling, levels, causes, 20, 0.1)
    race = [MODEL_A.columns().index(name) for name in RACE_COLUMNS]
    for episode in np.unique(current.episode)[:20]:
        positions = np.flatnonzero(current.episode == episode)
        for offset, position in enumerate(positions):
            source = positions[max(offset - 6, 0)]
            assert np.allclose(lagged.fixed[position, race], current.fixed[source, race])
    assert np.allclose(lagged.fixed[:, : len(AT_CATCH)], current.fixed[:, : len(AT_CATCH)])


def test_hazard_covariates_do_not_change_when_positions_after_a_row_change(
    frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    episodes, panel, rows, table = frames
    scaling = fit_scaling(rows, table, 0.1)
    levels = fit_levels(table)
    causes = fit_causes(rows)
    cut = 3
    changed = panel.copy()
    later = changed["knot"] > cut + 1
    for column in ("receiver_x", "receiver_y", "receiver_vx", "receiver_speed", "receiver_hoopward_speed", "defender_x", "defender_vx"):
        changed.loc[later, column] = changed.loc[later, column] + 7.0
    changed.loc[later, "distance"] = changed.loc[later, "distance"] * 0.5
    changed.loc[later, "approach_speed"] = changed.loc[later, "approach_speed"] + 3.0
    changed_rows = person_period(episodes, changed)
    for spec in (MODEL_A, lagged_a(6), MODEL_B_REC, MODEL_B_STAR):
        before = build_design(rows, table, spec, scaling, levels, causes, 20, 0.1)
        after = build_design(changed_rows, table, spec, scaling, levels, causes, 20, 0.1)
        early = before.row <= cut
        assert np.allclose(before.fixed[early], after.fixed[early]), spec.name


def test_constant_hazards_give_the_closed_form_cumulative_incidence() -> None:
    from advantage_race.race_outputs import competing_curves

    rates = np.array([0.05, 0.1, 0.02])
    total = rates.sum()
    hazard = np.repeat(rates[None, None, :], 12, axis=1)
    survival, incidence = competing_curves(hazard)
    steps = np.arange(1, 13)
    expected = rates[None, :] / total * (1 - (1 - total) ** steps[:, None])
    assert np.allclose(incidence[0], expected)
    assert np.allclose(survival[0] + incidence[0].sum(axis=1), 1.0)


def test_time_zero_and_hazards_sum_to_one_with_the_ball_still_held() -> None:
    from advantage_race.race_outputs import competing_curves, from_catch

    rng = np.random.default_rng(0)
    hazard = rng.uniform(0.0, 0.1, (5, 15, 4))
    time_zero = rng.dirichlet(np.ones(6), 5)[:, :4]
    survival, incidence = competing_curves(hazard)
    probability, still = from_catch(time_zero, survival, incidence)
    assert np.allclose(probability.sum(axis=2) + still, 1.0)


def test_illness_death_occupations_sum_to_one() -> None:
    from advantage_race.race_outputs import illness_death

    rng = np.random.default_rng(1)
    open_hazard = rng.uniform(0.0, 0.08, (3, 20, 5))
    contested_hazard = rng.uniform(0.0, 0.1, (3, 20, 4))
    for start in (1.0, 0.0, 0.3):
        states = illness_death(open_hazard, contested_hazard, start)
        total = states.open + states.contested + states.decided_open.sum(axis=2) + states.decided_contested.sum(axis=2)
        assert np.allclose(total, 1.0)
        moved = states.recovered[:, -1]
        assert np.allclose(moved, (open_hazard[:, :, 4] * states.open[:, :-1]).sum(axis=1))


def test_held_out_score_is_the_catch_level_average_of_the_summed_row_log_probabilities() -> None:
    design, params = synthetic_design(0, n_catches=40)
    draws = {name: np.repeat(values, 3, axis=0) for name, values in params.items()}
    draws["coefficients"] = draws["coefficients"] + np.random.default_rng(2).normal(0, 0.2, draws["coefficients"].shape)
    probabilities = log_probabilities(draws, design)
    rows = np.take_along_axis(probabilities, design.cause[None, :, None].repeat(3, axis=0), axis=2)[:, :, 0]
    by_catch = np.stack([np.bincount(design.episode, weights=draw, minlength=design.n_episodes) for draw in rows])
    expected = logsumexp(by_catch, axis=0) - np.log(3)
    assert np.allclose(catch_log_likelihood(draws, design), by_catch)
    assert np.allclose(held_out_score(draws, design).log_density, expected)


def test_new_game_integration_matches_quadrature_for_both_engines() -> None:
    design, params = synthetic_design(1, n_catches=30)
    unseen = len(design.levels["game"])
    design = replace(design, groups={**design.groups, "game": np.full(len(design.row), unseen, dtype=np.int32)})
    sd = np.array([0.6, 0.4, 0.5])
    params = {**params, "game_sd": sd[None]}
    nodes, weights = roots_hermitenorm(20)
    weights = weights / weights.sum()
    one_catch = design.select(design.episode == 0)
    grid = np.stack(np.meshgrid(nodes, nodes, nodes, indexing="ij"), axis=-1).reshape(-1, 3)
    grid_weights = np.prod(np.stack(np.meshgrid(weights, weights, weights, indexing="ij"), axis=-1).reshape(-1, 3), axis=1)
    shifted = {name: np.repeat(values, len(grid), axis=0) for name, values in params.items()}
    shifted["game"][:, :, unseen] = grid * sd[None, :]
    quadrature = float(logsumexp(catch_log_likelihood(shifted, one_catch)[:, 0], b=grid_weights))
    drawn = new_game_params(params, 20000, 3)
    monte_carlo = held_out_score(drawn, one_catch)
    z = float(norm.ppf(1 - (1 - FAMILY_COVERAGE) / 2))
    assert abs(monte_carlo.log_density[0] - quadrature) <= z * monte_carlo.mcse[0]
    nuts_like = {name: np.repeat(values, 20000, axis=0) for name, values in params.items()}
    nuts_like["game"] = drawn["game"]
    assert held_out_score(nuts_like, one_catch).log_density[0] == monte_carlo.log_density[0]


def test_fellner_schall_reaches_the_reml_variance_of_a_balanced_one_way_layout() -> None:
    rng = np.random.default_rng(4)
    groups, per_group = 12, 8
    effects = rng.normal(0.0, 0.7, groups)
    labels = np.repeat(np.arange(groups), per_group)
    response = 1.5 + effects[labels] + rng.normal(size=len(labels))
    matrix = np.column_stack([np.ones(len(labels)), np.eye(groups)[labels]])
    layout = MapLayout(
        matrix=matrix,
        blocks=(Block("zone", 0, np.arange(1, groups + 1), 1.0),),
        fixed_precision=np.zeros((1, groups + 1)),
        prior_mean=np.zeros((1, groups + 1)),
        walk=np.zeros(0, dtype=int),
        fixed=np.zeros(0, dtype=int),
        group_columns={},
        bases={},
        n_causes=1,
    )
    precision = {("zone", 0): 1.0}
    for _ in range(2000):
        weights = penalty(layout, precision)[0]
        hessian = matrix.T @ matrix + np.diag(weights)
        coefficients = np.linalg.solve(hessian, matrix.T @ response)
        diagonal = np.diag(np.linalg.inv(hessian))
        precision = fellner_schall(layout, precision, coefficients[None, :], diagonal)
    means = np.bincount(labels, weights=response) / per_group
    reml = np.var(means, ddof=1) - 1.0 / per_group
    assert 1 / precision[("zone", 0)] == pytest.approx(reml, rel=1e-4)


def test_map_fit_converges_without_decreasing_the_laml_beyond_tolerance() -> None:
    design, _ = synthetic_design(5)
    shape = model_shape(design, 1.0)
    fit = fit_race_map(design, shape)
    assert fit.converged, fit.failure
    assert fit.max_laml_decrease <= LAML_TOLERANCE
    assert np.all(np.diff(fit.history) >= -LAML_TOLERANCE)
    assert np.isfinite(fixed_standard_errors(fit, shape)).all()


def test_a_failed_cholesky_factorisation_fails_the_fit_instead_of_raising(monkeypatch: pytest.MonkeyPatch) -> None:
    design, _ = synthetic_design(6, n_catches=200)

    def broken(hessian: np.ndarray) -> tuple[np.ndarray, bool]:
        raise MapFailure("Cholesky factorisation failed: forced")

    monkeypatch.setattr("advantage_race.race_map.cholesky", broken)
    fit = fit_race_map(design, model_shape(design, 1.0))
    assert not fit.converged
    assert "Cholesky" in str(fit.failure)


def test_cholesky_check_rejects_an_indefinite_matrix() -> None:
    from advantage_race.race_map import cholesky

    with pytest.raises(MapFailure):
        cholesky(np.array([[1.0, 2.0], [2.0, 1.0]]))
    with pytest.raises(MapFailure):
        cholesky(np.array([[np.nan, 0.0], [0.0, 1.0]]))


def test_map_estimates_are_unbiased_over_simulated_seeds() -> None:
    errors = []
    truth = None
    for seed in range(30):
        design, params = synthetic_design(100 + seed, n_catches=600)
        shape = model_shape(design, 1.0)
        fit = fit_race_map(design, shape)
        assert fit.converged
        truth = params["coefficients"][0]
        errors.append((map_params(fit, design, shape)["coefficients"][0] - truth) / fixed_standard_errors(fit, shape))
    standardised = np.array(errors)
    from scipy.stats import ttest_1samp

    tests = ttest_1samp(standardised.reshape(len(errors), -1), 0.0)
    assert np.all(tests.pvalue > (1 - FAMILY_COVERAGE) / standardised[0].size)


def test_restricted_cubic_basis_is_linear_beyond_the_boundary_knots() -> None:
    knots = (0.5, 1.0, 1.5, 2.0, 3.0)
    values = np.linspace(3.5, 6.0, 6)
    basis = restricted_cubic_basis(values, knots)
    assert basis.shape == (6, 3)
    assert np.allclose(np.diff(basis, n=2, axis=0), 0.0, atol=1e-9)
    assert np.allclose(restricted_cubic_basis(np.array([0.1, 0.4]), knots), 0.0)


@pytest.mark.heavy
def test_nuts_recovers_known_coefficients_and_map_lies_inside_its_intervals() -> None:
    design, params = synthetic_design(7, n_catches=1500)
    shape = model_shape(design, 1.0)
    settings = SamplerSettings(
        chains=2, warmup=500, draws=500, seed=0, target_accept=0.95, max_draws=500, max_target_accept=0.99, chain_method="sequential"
    )
    fit = fit_race_nuts(design, shape, settings)
    draws = nuts_params(fit)["coefficients"]
    truth = params["coefficients"][0]
    bonferroni = 1 - (1 - FAMILY_COVERAGE) / truth.size
    low = np.quantile(draws, (1 - bonferroni) / 2, axis=0)
    high = np.quantile(draws, 1 - (1 - bonferroni) / 2, axis=0)
    assert np.all((low < truth) & (truth < high))
    estimate = map_params(fit_race_map(design, shape), design, shape)["coefficients"][0]
    inner_low, inner_high = np.quantile(draws, [0.025, 0.975], axis=0)
    assert np.all((inner_low <= estimate) & (estimate <= inner_high))
    assert CAUSES


def test_population_average_of_the_true_model_matches_the_aalen_johansen_curve() -> None:
    from advantage_race.race_outputs import Bundle, agreement, empirical_open_curves, open_population_average
    from advantage_race.race_simulation import draw_causes

    design, params = synthetic_design(8, n_catches=4000, n_rows=12)
    catches = design.n_episodes
    full = replace(design, fixed=np.repeat(np.random.default_rng(9).normal(size=(catches, design.fixed.shape[1])), 12, axis=0))
    grid = replace(
        full,
        row=np.tile(np.arange(12), catches).astype(np.int32),
        episode=np.repeat(np.arange(catches), 12).astype(np.int32),
        groups={name: np.repeat(np.random.default_rng(10).integers(0, 3, catches), 12).astype(np.int32) for name in design.groups},
        cause=np.zeros(12 * catches, dtype=np.int32),
    )
    from advantage_race.race_model import logits

    draws, keep = draw_causes(logits(params, grid)[0], grid.episode, np.random.default_rng(11))
    rows = pd.DataFrame(
        {"episode_id": grid.episode[keep], "row": grid.row[keep], "cause": np.array(["none", *grid.causes], dtype=object)[draws[keep]]}
    )
    bundle = Bundle({name: np.repeat(values, 4, axis=0) for name, values in params.items()}, None, grid)
    model = open_population_average(bundle, grid, catches, 11)
    empirical = empirical_open_curves(rows, grid.causes, 11)
    assert (model == model[0]).all()
    expected = model[0]
    informative = (expected > 0) & (expected < 1)
    se = np.sqrt(expected * (1 - expected) / catches)
    z = float(norm.ppf(1 - (1 - FAMILY_COVERAGE) / (2 * informative.sum())))
    assert np.all(np.abs(empirical - expected)[informative] <= z * se[informative])
    assert agreement(model, empirical)["max_abs_difference"] == pytest.approx(float(np.max(np.abs(expected - empirical))))


def test_the_race_sampling_loop_restarts_at_a_raised_target_and_extends_the_same_chains(monkeypatch: pytest.MonkeyPatch) -> None:
    from advantage_race import race_model
    from advantage_race.closing_model import raised_target

    design, _ = synthetic_design(12, n_catches=80, n_rows=4, n_fixed=1, n_causes=2)
    shape = model_shape(design, 1.0)
    settings = SamplerSettings(chains=1, warmup=20, draws=20, seed=0, target_accept=0.8, max_draws=60, max_target_accept=0.95)
    script = iter(("raise_target", "extend", "accept"))
    seen = []

    def scripted(diagnostics: object, settings: SamplerSettings) -> str:
        action = next(script)
        seen.append((action, diagnostics.target_accept, diagnostics.draws_per_chain))
        return action

    monkeypatch.setattr(race_model, "next_action", scripted)
    fit = fit_race_nuts(design, shape, settings)
    assert [action for action, _, _ in seen] == ["raise_target", "extend", "accept"]
    assert seen[0][1] == settings.target_accept and seen[1][1] == raised_target(settings.target_accept)
    assert seen[1][2] == settings.draws and seen[2][2] > settings.draws
    assert fit.diagnostics.outcome == "accept" and fit.diagnostics.target_accept == raised_target(settings.target_accept)
    assert [check.action for check in fit.diagnostics.history] == ["raise_target", "extend", "accept"]
    assert fit.n_draws == settings.chains * seen[2][2]


def simulated_illness_death(
    open_hazard: np.ndarray, contested_hazard: np.ndarray, start_open: float, catches: int, causes: tuple[str, ...], seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    from advantage_race.race_data import NONE, RECOVERED

    rng = np.random.default_rng(seed)
    n_rows = open_hazard.shape[0]
    open_labels = (*causes, RECOVERED, NONE)
    contested_labels = (*causes, NONE)
    open_records = []
    contested_records = []
    occupancy = np.zeros((n_rows + 1, 3 + 2 * len(causes)))
    for catch in range(catches):
        state_open = bool(rng.random() < start_open)
        recovered = False
        decided: int | None = None
        occupancy[0, 0 if state_open else 1] += 1
        for row in range(n_rows):
            if decided is None and state_open:
                probabilities = np.r_[open_hazard[row], 1 - open_hazard[row].sum()]
                outcome = open_labels[rng.choice(len(open_labels), p=probabilities)]
                open_records.append({"episode_id": f"c{catch}", "row": row, "cause": outcome})
                if outcome == RECOVERED:
                    state_open, recovered = False, True
                elif outcome in causes:
                    decided = 3 + causes.index(outcome)
            elif decided is None:
                probabilities = np.r_[contested_hazard[row], 1 - contested_hazard[row].sum()]
                outcome = contested_labels[rng.choice(len(contested_labels), p=probabilities)]
                contested_records.append({"episode_id": f"c{catch}", "row": row, "cause": outcome})
                if outcome in causes:
                    decided = 3 + len(causes) + causes.index(outcome)
            if decided is not None:
                occupancy[row + 1, decided] += 1
            else:
                occupancy[row + 1, 0 if state_open else 1] += 1
            occupancy[row + 1, 2] += recovered
    return pd.DataFrame(open_records), pd.DataFrame(contested_records), occupancy / catches


def test_with_complete_follow_up_the_aalen_johansen_illness_death_estimate_is_the_observed_state_share() -> None:
    from advantage_race.race_outputs import aalen_johansen, stacked_states

    causes = ("shoot", "pass")
    rng = np.random.default_rng(20)
    n_rows = 6
    open_hazard = rng.uniform(0.02, 0.12, (n_rows, len(causes) + 1))
    contested_hazard = rng.uniform(0.05, 0.2, (n_rows, len(causes)))
    open_rows, contested_rows, observed = simulated_illness_death(open_hazard, contested_hazard, 0.7, 4000, causes, 21)
    estimate = stacked_states(aalen_johansen(open_rows, contested_rows, causes, n_rows, observed[0, 0]))[0]
    rounding = n_rows * (len(causes) + 3) * float(np.finfo(float).eps)
    np.testing.assert_allclose(estimate, observed, rtol=0, atol=rounding)


def test_the_population_average_illness_death_is_the_mean_of_the_per_catch_recursions() -> None:
    from advantage_race.race_data import RECOVERED
    from advantage_race.race_model import grid_design
    from advantage_race.race_outputs import Bundle, illness_death, illness_death_population_average, stacked_states, template_design

    levels = {"zone": (), "preceding": (), "game": ()}
    horizon = 4
    starts = np.array([1.0, 0.0, 1.0, 1.0])
    rng = np.random.default_rng(30)
    open_baseline = rng.uniform(-3.0, -1.5, (2, len(CAUSES) + 1, horizon + 1))
    contested_baseline = rng.uniform(-3.0, -1.5, (2, len(CAUSES), horizon + 1))

    def bundle(baseline: np.ndarray, causes: tuple[str, ...]) -> tuple[Bundle, object]:
        params = {"baseline": baseline, "coefficients": np.zeros((*baseline.shape[:2], 0))}
        template = template_design((), causes, levels, horizon + 1, 0.1, ())
        rows = np.tile(np.arange(horizon + 1), len(starts))
        grid = grid_design(template, np.zeros((len(rows), 0)), rows, {})
        return Bundle(params, None, template), grid

    open_model, open_grid = bundle(open_baseline, (*CAUSES, RECOVERED))
    contested_model, contested_grid = bundle(contested_baseline, CAUSES)
    average = illness_death_population_average(open_model, contested_model, open_grid, contested_grid, starts, horizon)
    open_hazard = np.exp(open_baseline) / (1 + np.exp(open_baseline).sum(axis=1, keepdims=True))
    contested_hazard = np.exp(contested_baseline) / (1 + np.exp(contested_baseline).sum(axis=1, keepdims=True))
    per_catch = [
        stacked_states(illness_death(np.swapaxes(open_hazard, 1, 2), np.swapaxes(contested_hazard, 1, 2), start)) for start in starts
    ]
    expected = np.mean(per_catch, axis=0)
    np.testing.assert_allclose(average, expected, rtol=0, atol=len(starts) * float(np.finfo(float).eps))
