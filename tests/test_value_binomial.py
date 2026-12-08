from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from advantage_race.closing_model import SamplerSettings
from advantage_race.race_map import LAML_TOLERANCE
from advantage_race.value_binomial import (
    Block,
    Layout,
    fit_binomial_map,
    fit_binomial_nuts,
    log_likelihood,
    nuts_coefficients,
    precision_update,
)
from advantage_race.value_numeric import expit


def grouped_layout(seed: int, groups: int = 30, per_group: int = 40, sd: float = 0.6) -> tuple[Layout, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(groups), per_group)
    covariate = rng.normal(size=len(labels))
    effects = rng.normal(0.0, sd, groups)
    truth = np.array([-0.4, 0.8])
    outcome = rng.random(len(labels)) < expit(truth[0] + truth[1] * covariate + effects[labels])
    matrix = sparse.csr_matrix(np.column_stack([np.ones(len(labels)), covariate, np.eye(groups)[labels]]))
    layout = Layout(
        matrix=matrix,
        successes=outcome.astype(float),
        trials=np.ones(len(labels)),
        blocks=(Block("group", np.arange(2, groups + 2)),),
        fixed_precision=np.concatenate([np.full(2, 1 / 5.1**2), np.zeros(groups)]),
        prior_mean=np.zeros(groups + 2),
    )
    return layout, truth, effects


def test_binomial_rows_give_the_same_fit_as_their_expanded_bernoulli_rows() -> None:
    rng = np.random.default_rng(0)
    groups = 12
    trials = rng.integers(3, 20, groups)
    covariate = rng.normal(size=groups)
    successes = rng.binomial(trials, expit(0.3 + 0.5 * covariate))
    aggregated = Layout(
        matrix=sparse.csr_matrix(np.column_stack([np.ones(groups), covariate, np.eye(groups)])),
        successes=successes.astype(float),
        trials=trials.astype(float),
        blocks=(Block("group", np.arange(2, groups + 2)),),
        fixed_precision=np.concatenate([np.full(2, 1 / 5.1**2), np.zeros(groups)]),
        prior_mean=np.zeros(groups + 2),
    )
    rows = np.repeat(np.arange(groups), trials)
    bernoulli = np.concatenate([np.r_[np.ones(made), np.zeros(n - made)] for made, n in zip(successes, trials, strict=True)])
    expanded = Layout(
        matrix=sparse.csr_matrix(aggregated.matrix.toarray()[rows]),
        successes=bernoulli,
        trials=np.ones(len(rows)),
        blocks=aggregated.blocks,
        fixed_precision=aggregated.fixed_precision,
        prior_mean=aggregated.prior_mean,
    )
    first, second = fit_binomial_map(aggregated), fit_binomial_map(expanded)
    assert first.converged and second.converged
    assert first.coefficients == pytest.approx(second.coefficients, abs=1e-6)
    assert first.precision["group"] == pytest.approx(second.precision["group"], rel=1e-6)
    assert first.laml == pytest.approx(second.laml, abs=1e-6)
    coefficients = first.coefficients
    assert log_likelihood(aggregated, coefficients) == pytest.approx(log_likelihood(expanded, coefficients), abs=1e-9)


def test_the_precision_update_reaches_the_reml_variance_of_a_balanced_one_way_layout() -> None:
    rng = np.random.default_rng(4)
    groups, per_group = 12, 8
    labels = np.repeat(np.arange(groups), per_group)
    response = 1.5 + rng.normal(0.0, 0.7, groups)[labels] + rng.normal(size=len(labels))
    matrix = np.column_stack([np.ones(len(labels)), np.eye(groups)[labels]])
    blocks = (Block("group", np.arange(1, groups + 1)),)
    precision = {"group": 1.0}
    for _ in range(2000):
        weights = np.concatenate([[0.0], np.full(groups, precision["group"])])
        hessian = matrix.T @ matrix + np.diag(weights)
        coefficients = np.linalg.solve(hessian, matrix.T @ response)
        precision = precision_update(blocks, precision, coefficients, np.diag(np.linalg.inv(hessian)))
    means = np.bincount(labels, weights=response) / per_group
    assert 1 / precision["group"] == pytest.approx(np.var(means, ddof=1) - 1.0 / per_group, rel=1e-4)


def test_the_map_fit_recovers_planted_coefficients_and_the_group_sd() -> None:
    estimates = []
    sds = []
    for seed in range(8):
        layout, truth, _ = grouped_layout(seed, groups=60, per_group=60)
        fit = fit_binomial_map(layout)
        assert fit.converged, fit.failure
        assert abs(fit.history[-1] - fit.history[-2]) < LAML_TOLERANCE
        estimates.append(fit.coefficients[:2])
        sds.append(fit.sd("group"))
    assert np.mean(estimates, axis=0) == pytest.approx(np.array([-0.4, 0.8]), abs=0.08)
    assert np.mean(sds) == pytest.approx(0.6, abs=0.08)


def test_a_block_without_columns_is_a_plain_penalised_logistic_regression() -> None:
    layout, _, _ = grouped_layout(1)
    plain = Layout(
        matrix=layout.matrix[:, :2],
        successes=layout.successes,
        trials=layout.trials,
        blocks=(),
        fixed_precision=np.zeros(2),
        prior_mean=np.zeros(2),
    )
    fit = fit_binomial_map(plain)
    assert fit.converged and fit.outer_iterations <= 2
    eta = plain.matrix @ fit.coefficients
    assert plain.matrix.T @ (plain.successes - expit(eta)) == pytest.approx(np.zeros(2), abs=1e-6)


@pytest.mark.heavy
def test_nuts_and_map_agree_on_the_fixed_coefficients() -> None:
    layout, _, _ = grouped_layout(2, groups=20, per_group=40)
    settings = SamplerSettings(
        chains=2, warmup=300, draws=300, seed=0, target_accept=0.9, max_draws=3000, max_target_accept=0.99, chain_method="sequential"
    )
    fit = fit_binomial_nuts(layout, settings)
    draws, sds = nuts_coefficients(fit, layout)
    reference = fit_binomial_map(layout)
    low, high = np.quantile(draws[:, :2], [0.025, 0.975], axis=0)
    assert np.all(low < reference.coefficients[:2]) and np.all(reference.coefficients[:2] < high)
    assert draws.shape[1] == layout.width and sds["group"].shape == (draws.shape[0],)
