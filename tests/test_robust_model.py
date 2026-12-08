from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpyro.infer.util import log_density
from scipy.special import logsumexp
from scipy.stats import ks_2samp, multivariate_normal, norm

from advantage_race.closing_model import (
    EPISODE_NOISE_SITE,
    START_SITE,
    ClosingFit,
    ModelSpec,
    closing_model,
    decision_gap,
    dense_data,
    dense_reset,
    episode_values,
    group_sizes,
    hazard_logit,
    hazard_terms,
    held_out_log_score,
    kalman_filter,
    latent_inputs,
    masked_mean,
    model_data,
    posterior_replicates,
    prior_scales,
    shape_grid,
    simulate_dataset,
)
from advantage_race.closing_report import Prepared, decision_gap_reliability
from advantage_race.robust_model import (
    CatchScales,
    ErrorModel,
    ErrorTruth,
    RobustFit,
    catch_sigma,
    fit_catch_scales,
    gap_reliability,
    offset_kalman_filter,
    packed_offset_kalman,
    robust_data,
    robust_held_out_log_score,
    robust_model,
    simulate_catches,
    with_error_constants,
)
from tests.test_closing_model import STEP_S, TRUTH, diagnostics_with

KS_LEVEL = 0.05


def dense_covariance(
    n: int, innovation: float, sigma: np.ndarray, kappa: float, offset_sd: float, loading: np.ndarray, velocity_var: float
) -> np.ndarray:
    steps = np.arange(n)
    latent = innovation * np.minimum.outer(steps, steps) + velocity_var * np.outer(loading, loading)
    return latent, latent + offset_sd**2 * np.ones((n, n)) + np.diag((kappa * sigma) ** 2)


def run_filter(residual, sigma, observed, loading, velocity_mean, velocity_var, offset_var, innovation):
    n = len(residual)
    return offset_kalman_filter(
        jnp.asarray(residual[None, :]),
        jnp.asarray(sigma[None, :]),
        jnp.asarray(observed[None, :]),
        dense_reset((1, n)),
        jnp.asarray(loading[None, :]),
        jnp.full((1, n), velocity_mean),
        jnp.asarray(velocity_var),
        jnp.full((1, n), offset_var),
        jnp.asarray(innovation),
    )


@pytest.mark.parametrize("with_velocity", [False, True])
def test_offset_filter_is_the_dense_gaussian_and_filters_the_gap_without_the_offset(with_velocity: bool) -> None:
    rng = np.random.default_rng(3)
    n, innovation, kappa, offset_sd = 7, 0.3, 0.4, 0.9
    sigma = rng.uniform(0.3, 0.8, n)
    loading = STEP_S * np.arange(n) * np.exp(-STEP_S * np.arange(n) / 0.5) if with_velocity else np.zeros(n)
    velocity_mean, velocity_var = (-1.5, 0.6) if with_velocity else (0.0, 0.0)
    residual = rng.normal(size=n)
    latent, covariance = dense_covariance(n, innovation, sigma, kappa, offset_sd, loading, velocity_var)
    mean = velocity_mean * loading
    terms, filtered = run_filter(
        residual, kappa * sigma, np.ones(n, dtype=bool), loading, velocity_mean, velocity_var, offset_sd**2, innovation
    )
    assert float(terms.sum()) == pytest.approx(multivariate_normal(mean, covariance).logpdf(residual), rel=1e-5)
    for row in range(n):
        past = slice(0, row + 1)
        expected = mean[row] + latent[row, past] @ np.linalg.solve(covariance[past, past], residual[past] - mean[past])
        with_offset = expected + offset_sd**2 * np.ones(row + 1) @ np.linalg.solve(covariance[past, past], residual[past] - mean[past])
        assert float(filtered[0, row]) == pytest.approx(expected, abs=1e-4)
        assert abs(float(filtered[0, row]) - with_offset) > 1e-3


def test_offset_filter_skips_unobserved_rows_like_the_dense_marginal() -> None:
    rng = np.random.default_rng(4)
    n, innovation, kappa, offset_sd = 6, 0.5, 0.7, 0.6
    sigma = rng.uniform(0.3, 0.8, n)
    observed = np.ones(n, dtype=bool)
    observed[[2, 4]] = False
    residual = rng.normal(size=n)
    _, covariance = dense_covariance(n, innovation, sigma, kappa, offset_sd, np.zeros(n), 0.0)
    terms, _ = run_filter(residual, kappa * sigma, observed, np.zeros(n), 0.0, 0.0, offset_sd**2, innovation)
    marginal = covariance[np.ix_(observed, observed)]
    assert float(terms.sum()) == pytest.approx(multivariate_normal(np.zeros(observed.sum()), marginal).logpdf(residual[observed]), rel=1e-5)


def test_without_offset_and_with_the_documented_scale_the_filter_is_step_4s() -> None:
    rng = np.random.default_rng(5)
    shape = (3, 6)
    residual = rng.normal(size=shape)
    sigma = rng.uniform(0.3, 0.8, shape)
    observed = rng.random(shape) < 0.8
    loading = rng.uniform(0.0, 0.3, shape)
    velocity = rng.normal(size=shape)
    arguments = (
        jnp.asarray(residual),
        jnp.asarray(sigma),
        jnp.asarray(observed),
        dense_reset(shape),
        jnp.asarray(loading),
        jnp.asarray(velocity),
    )
    step4_terms, step4_filtered = kalman_filter(*arguments, jnp.asarray(0.4), jnp.asarray(0.2))
    terms, filtered = offset_kalman_filter(*arguments, jnp.asarray(0.4), jnp.zeros(shape), jnp.asarray(0.2))
    np.testing.assert_allclose(np.asarray(terms), np.asarray(step4_terms), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(filtered), np.asarray(step4_filtered), rtol=1e-6, atol=1e-6)


def small_arrays(seed: int = 21, n_episodes: int = 12, n_rows: int = 8):
    arrays, _ = simulate_dataset(n_episodes, n_rows, STEP_S, TRUTH, seed, 2)
    return arrays


def point_params(arrays, spec: ModelSpec) -> dict[str, np.ndarray]:
    priors = prior_scales(arrays)
    sizes = group_sizes(arrays.levels)
    with jax.default_device(jax.devices("cpu")[0]):
        from numpyro import handlers

        trace = handlers.trace(handlers.seed(closing_model, 0)).get_trace(
            model_data(arrays), spec, priors, shape_grid(arrays), sizes, arrays.covariates.shape[1]
        )
    return {name: np.asarray(site["value"]) for name, site in trace.items() if site["type"] == "sample"}


def test_documented_white_scale_without_offset_or_gamma_reproduces_step_4s_log_density() -> None:
    arrays = small_arrays()
    spec = ModelSpec(shape="free_shape")
    priors = prior_scales(arrays)
    grid = shape_grid(arrays)
    sizes = group_sizes(arrays.levels)
    params = point_params(arrays, spec)
    step4, _ = log_density(closing_model, (model_data(arrays), spec, priors, grid, sizes, 0), {}, params)
    scales = fit_catch_scales(arrays)
    robust, _ = log_density(robust_model, (robust_data(arrays, scales), spec, ErrorModel(), 2.0, priors, grid, sizes, 0), {}, params)
    assert float(robust) == pytest.approx(float(step4), rel=1e-6)
    free = ErrorModel(white="free", persistent="free", heteroscedastic=True)
    shifted, _ = log_density(
        robust_model,
        (robust_data(arrays, scales), spec, free, 2.0, priors, grid, sizes, 0),
        {},
        {**params, "kappa": 1.0, "lambda": 0.0, "gamma": 0.0},
    )
    priors_only = float(np.log(1 / 2.0)) + float(norm.logpdf(0.0, 0.0, priors.log_scale))
    assert float(shifted) == pytest.approx(float(step4) + priors_only, rel=1e-6)


def test_packed_offset_filter_equals_the_per_episode_filter() -> None:
    arrays = small_arrays()
    scales = fit_catch_scales(arrays)
    data = robust_data(arrays, scales)
    rng = np.random.default_rng(6)
    n_cells = int(arrays.at_risk.sum())
    residual = jnp.asarray(rng.normal(size=n_cells))
    offset = jnp.square(0.8 * data["catch_sigma"])[data["episode"]]
    noise = 0.5 * data["sigma"]
    terms, filtered = packed_offset_kalman(
        data, residual, jnp.zeros(n_cells), jnp.zeros(n_cells), noise, offset, jnp.zeros(()), jnp.asarray(0.3)
    )
    episode, row = np.nonzero(arrays.at_risk)
    dense = np.zeros(arrays.gap.shape)
    dense[episode, row] = np.asarray(residual)
    expected_terms, expected_filtered = offset_kalman_filter(
        jnp.asarray(dense),
        0.5 * jnp.asarray(arrays.sigma),
        jnp.asarray(arrays.observed & arrays.at_risk),
        dense_reset(arrays.gap.shape),
        jnp.zeros(arrays.gap.shape),
        jnp.zeros(arrays.gap.shape),
        jnp.zeros(()),
        jnp.broadcast_to(jnp.square(0.8 * jnp.asarray(scales.catch_sigma))[:, None], arrays.gap.shape),
        jnp.asarray(0.3),
    )
    np.testing.assert_allclose(np.asarray(terms), np.asarray(expected_terms)[episode, row], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(filtered), np.asarray(expected_filtered)[episode, row], rtol=1e-5, atol=1e-6)


def test_catch_sigma_is_the_median_over_measured_at_risk_keyframes_and_requires_one() -> None:
    arrays = small_arrays()
    sigma = catch_sigma(arrays)
    first = arrays.at_risk[0] & arrays.observed[0]
    assert sigma[0] == pytest.approx(np.median(arrays.sigma[0][first]))
    with pytest.raises(ValueError, match="at least one measured"):
        catch_sigma(replace(arrays, observed=np.zeros_like(arrays.observed)))
    scales = fit_catch_scales(arrays)
    assert np.mean(scales.z()) == pytest.approx(0.0, abs=1e-9)
    assert np.std(scales.z(), ddof=1) == pytest.approx(1.0)


HELD_OUT_POINT = {
    "b_intercept": 6.0,
    "b_beta": np.zeros(0),
    "b_episode_sd": 2.0,
    "c_intercept": 4.0,
    "c_beta": np.zeros(0),
    "c_episode_sd": 0.0,
    "c_openness": 0.3,
    "log_tau_intercept": float(np.log(0.8)),
    "log_tau_beta": np.zeros(0),
    "log_tau_episode_sd": 0.0,
    "log_tau_openness": 0.1,
    "drift_sd": 0.7,
    "hazard_intercept": -1.5,
    "hazard_sd": 0.3,
    "hazard_beta": np.zeros(0),
    "hazard_gap": -0.5,
}


def point_fit(arrays, point: dict[str, object], n_draws: int) -> ClosingFit:
    spec = ModelSpec(shape="exponential", groups=())
    full = {**point, "hazard_increments": np.linspace(-1.0, 1.0, arrays.n_rows - 1)}
    samples = {name: np.repeat(np.asarray(value, dtype=float)[None], n_draws, axis=0) for name, value in full.items()}
    return ClosingFit(
        spec, prior_scales(arrays), samples, diagnostics_with(), arrays.levels, arrays.step_s, arrays.n_rows, 1, shape_grid(arrays)
    )


def test_held_out_score_with_the_documented_error_equals_step_4s() -> None:
    arrays = small_arrays(21, 3, 8)
    fit = point_fit(arrays, HELD_OUT_POINT, 200)
    scales = fit_catch_scales(arrays)
    robust = RobustFit(with_error_constants(fit, ErrorModel()), ErrorModel(), 2.0, scales)
    expected = held_out_log_score(fit, arrays, 0)
    score = robust_held_out_log_score(robust, arrays, scales, 0)
    np.testing.assert_allclose(score.log_density, expected.log_density, rtol=1e-5)


def test_held_out_score_with_an_offset_integrates_the_start_and_the_offset() -> None:
    arrays = small_arrays(21, 3, 8)
    kappa, scale = 0.5, 1.3
    point = {**HELD_OUT_POINT, "kappa": kappa, "lambda": scale, "gamma": 0.0}
    error = ErrorModel(white="free", persistent="free", heteroscedastic=True)
    fit = point_fit(arrays, point, 4000)
    scales = fit_catch_scales(arrays)
    score = robust_held_out_log_score(RobustFit(fit, error, 2.0, scales), arrays, scales, 0)
    data = dense_data(arrays)
    params = {name: jnp.asarray(value) for name, value in {**point, "hazard_increments": np.linspace(-1.0, 1.0, arrays.n_rows - 1)}.items()}
    observed = jnp.asarray(arrays.observed)
    catch = scales.catch_sigma
    offsets = np.linspace(-8, 8, 801)
    starts = point["b_intercept"] + point["b_episode_sd"] * np.linspace(-10, 10, 801)

    def inputs_for(start: jnp.ndarray):
        values = episode_values(params, fit.spec, fit.priors, data, jnp.full(arrays.n_episodes, start), jnp.zeros((2, arrays.n_episodes)))
        return latent_inputs(params, fit.spec, fit.shape_grid, data, values, jnp.asarray(arrays.gap))

    def longitudinal(start: jnp.ndarray, offset: jnp.ndarray) -> jnp.ndarray:
        inputs = inputs_for(start)
        shifted = inputs.residual - offset * jnp.asarray(scale * catch)[:, None]
        terms, _ = kalman_filter(
            jnp.where(observed, shifted, 0.0),
            kappa * jnp.asarray(arrays.sigma),
            observed,
            dense_reset(arrays.gap.shape),
            inputs.loading,
            inputs.velocity_mean,
            jnp.zeros(()),
            jnp.square(params["drift_sd"]) * arrays.step_s,
        )
        return terms.sum(axis=1)

    def hazard(start: jnp.ndarray) -> jnp.ndarray:
        inputs = inputs_for(start)
        _, filtered = offset_kalman_filter(
            jnp.where(observed, inputs.residual, 0.0),
            kappa * jnp.asarray(arrays.sigma),
            observed,
            dense_reset(arrays.gap.shape),
            inputs.loading,
            inputs.velocity_mean,
            jnp.zeros(()),
            jnp.broadcast_to(jnp.square(scale * jnp.asarray(catch))[:, None], arrays.gap.shape),
            jnp.square(params["drift_sd"]) * arrays.step_s,
        )
        logit = hazard_logit(params, fit.priors, data, decision_gap(fit.spec, inputs.base + filtered, jnp.asarray(arrays.gap), observed))
        return jnp.where(jnp.asarray(arrays.at_risk), hazard_terms(logit, jnp.asarray(arrays.event)), 0.0).sum(axis=1)

    grid = jax.vmap(lambda start: jax.vmap(lambda offset: longitudinal(start, offset))(jnp.asarray(offsets)))(jnp.asarray(starts))
    offset_weight = norm.logpdf(offsets) + np.log(offsets[1] - offsets[0])
    marginal = logsumexp(np.asarray(grid, dtype=float) + offset_weight[None, :, None], axis=1)
    total = marginal + np.asarray(jax.vmap(hazard)(jnp.asarray(starts)), dtype=float)
    width = np.log(starts[1] - starts[0])
    exact = logsumexp(total + norm.logpdf(starts, point["b_intercept"], point["b_episode_sd"])[:, None], axis=0) + width
    assert np.all(np.abs(score.log_density - exact) < 4 * score.mcse + 2e-3)


def test_generator_with_the_documented_error_and_given_latents_matches_posterior_replicates() -> None:
    arrays = small_arrays(31, 15, 8)
    full = replace(
        arrays,
        observed=np.ones_like(arrays.observed),
        at_risk=np.ones_like(arrays.at_risk),
        sigma=np.where(arrays.sigma > 0, arrays.sigma, 0.5),
    )
    n_draws = 300
    fit = point_fit(full, HELD_OUT_POINT, n_draws)
    rng = np.random.default_rng(7)
    latents = {START_SITE: 6.0 + 2.0 * rng.normal(size=full.n_episodes), EPISODE_NOISE_SITE: rng.normal(size=(2, full.n_episodes))}
    fit = replace(fit, samples={**fit.samples, **{name: np.repeat(value[None], n_draws, axis=0) for name, value in latents.items()}})
    edges = np.array([0.0, full.n_rows + 1.0])
    replicates = posterior_replicates(fit, full, full.n_rows, 0, edges)
    scales = fit_catch_scales(full)
    point = {name: values[0] for name, values in fit.samples.items() if name not in latents}
    lengths, changes = [], []
    for seed in range(n_draws):
        simulated = simulate_catches(
            point, fit.spec, fit.priors, fit.shape_grid, full, scales, ErrorTruth(1.0, 0.0, 0.0), (1.0, 0.0), seed, latents
        )
        lengths.append(simulated.decision_row + 1)
        width = simulated.arrays.n_rows
        change = np.full((full.n_episodes, full.n_rows), np.nan)
        change[:, :width] = np.where(simulated.arrays.at_risk, simulated.arrays.gap - simulated.arrays.gap[:, :1], np.nan)
        changes.append(masked_mean(np.nan_to_num(change), np.isfinite(change), 0))
    stacked = np.stack(lengths)
    for episode in range(full.n_episodes):
        assert ks_2samp(stacked[:, episode], replicates.lengths[:, episode]).pvalue > KS_LEVEL / full.n_episodes
    mine = np.stack(changes)
    for row in range(1, full.n_rows):
        left = mine[:, row][np.isfinite(mine[:, row])]
        right = replicates.naive_change[:, row][np.isfinite(replicates.naive_change[:, row])]
        assert ks_2samp(left, right).pvalue > KS_LEVEL / (full.n_rows - 1)


def test_generator_draws_the_offset_from_the_truth_scale_and_censors_at_the_real_path() -> None:
    arrays = small_arrays(41, 400, 8)
    fit = point_fit(arrays, HELD_OUT_POINT, 1)
    scales = fit_catch_scales(arrays)
    point = {name: values[0] for name, values in fit.samples.items()}
    simulated = simulate_catches(point, fit.spec, fit.priors, fit.shape_grid, arrays, scales, ErrorTruth(1e-6, 1.0, 0.0), (1e-6, 1.0), 0)
    lengths = simulated.arrays.at_risk.sum(axis=1)
    assert np.all(lengths <= arrays.at_risk.sum(axis=1))
    first = simulated.arrays.observed[:, 0]
    offsets = (simulated.arrays.gap[:, 0] - simulated.latent_gap[:, 0])[first] / scales.catch_sigma[first]
    assert np.std(offsets) == pytest.approx(1.0, abs=0.15)


def test_filtered_variance_without_offset_matches_step_4s_reliability() -> None:
    arrays = small_arrays()
    fit = point_fit(arrays, HELD_OUT_POINT, 5)
    fit = with_error_constants(fit, ErrorModel())
    prepared = Prepared(None, None, arrays, None)
    expected = decision_gap_reliability(fit, prepared)
    result = gap_reliability(fit, ErrorModel(), arrays, CatchScales(catch_sigma(arrays), 0.0, 1.0))
    assert result["mean_filtered_deviation_variance_without_velocity"] == pytest.approx(
        expected["mean_filtered_deviation_variance_without_velocity"]
    )
    assert result["reliability_observed_gap"] == pytest.approx(expected["reliability_observed_gap"])
