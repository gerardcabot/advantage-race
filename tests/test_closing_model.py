from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from numpyro import handlers
from scipy.special import logsumexp
from scipy.stats import multivariate_normal, norm

from advantage_race.closing_data import Standardisation
from advantage_race.closing_model import (
    ESS_THRESHOLD,
    ClosingFit,
    Diagnostics,
    LatentInputs,
    ModelSpec,
    SamplerSettings,
    ShapeGrid,
    base_log_prior,
    cjs_distance,
    closing_model,
    context_draws,
    crossing_time,
    curve,
    dense_data,
    dense_reset,
    episode_values,
    exponential_least_squares,
    extension_draws,
    extension_size,
    fit_closing_model,
    global_samples,
    group_sizes,
    hazard_logit,
    hazard_terms,
    held_out_log_score,
    integrated_rate,
    interval,
    kalman_filter,
    latent_inputs,
    model_data,
    next_action,
    pack_lanes,
    packed_kalman,
    posterior_replicates,
    prior_scales,
    prior_sensitivity,
    raised_target,
    shape_grid,
    simulate_dataset,
    thinned,
    velocity_loading,
    velocity_variance,
)
from advantage_race.closing_report import Prepared, read_posterior_draws, replicate_draws, write_posterior_draws

STEP_S = 0.1
TRUTH = {
    "b": 7.0,
    "b_sd": 3.0,
    "c": 5.0,
    "c_sd": 1.0,
    "log_tau": float(np.log(1.4)),
    "log_tau_sd": 0.5,
    "log_tau_game_sd": 0.1,
    "drift_sd": 0.9,
    "sigma_low": 0.3,
    "sigma_high": 0.6,
    "hazard": -2.0,
    "association": -1.0,
}
FAMILY_COVERAGE = 0.95


def anchored_random_walk_covariance(n: int, innovation_variance: float, sigma: np.ndarray) -> np.ndarray:
    steps = np.arange(n)
    return innovation_variance * np.minimum.outer(steps, steps) + np.diag(sigma**2)


def test_kalman_likelihood_equals_the_dense_gaussian_of_a_walk_anchored_at_the_catch() -> None:
    rng = np.random.default_rng(0)
    n, innovation_variance = 6, 0.3
    sigma = rng.uniform(0.2, 0.8, n)
    residual = rng.normal(size=n)
    observed = np.ones(n, dtype=bool)
    observed[3] = False
    covariance = anchored_random_walk_covariance(n, innovation_variance, sigma)[np.ix_(observed, observed)]
    expected = multivariate_normal(np.zeros(observed.sum()), covariance).logpdf(residual[observed])
    terms, _ = kalman_filter(
        jnp.asarray(residual[None, :]),
        jnp.asarray(sigma[None, :]),
        jnp.asarray(observed[None, :]),
        dense_reset((1, n)),
        jnp.zeros((1, n)),
        jnp.zeros((1, n)),
        jnp.asarray(0.0),
        jnp.asarray(innovation_variance),
    )
    assert float(terms.sum()) == pytest.approx(expected, rel=1e-5)


def test_kalman_with_a_static_velocity_is_the_dense_gaussian_and_filters_the_current_latent_gap() -> None:
    rng = np.random.default_rng(1)
    n, innovation_variance, velocity_mean, velocity_var = 6, 0.4, -2.0, 0.8
    sigma = rng.uniform(0.3, 0.6, n)
    loading = STEP_S * np.arange(n) * np.exp(-STEP_S * np.arange(n) / 0.5)
    residual = rng.normal(size=n)
    terms, filtered = kalman_filter(
        jnp.asarray(residual[None, :]),
        jnp.asarray(sigma[None, :]),
        jnp.ones((1, n), dtype=bool),
        dense_reset((1, n)),
        jnp.asarray(loading[None, :]),
        jnp.full((1, n), velocity_mean),
        jnp.asarray(velocity_var),
        jnp.asarray(innovation_variance),
    )
    steps = np.arange(n)
    latent = innovation_variance * np.minimum.outer(steps, steps) + velocity_var * np.outer(loading, loading)
    covariance = latent + np.diag(sigma**2)
    mean = velocity_mean * loading
    assert float(terms.sum()) == pytest.approx(multivariate_normal(mean, covariance).logpdf(residual), rel=1e-5)
    for row in range(n):
        past = slice(0, row + 1)
        expected = mean[row] + latent[row, past] @ np.linalg.solve(covariance[past, past], residual[past] - mean[past])
        assert float(filtered[0, row]) == pytest.approx(expected, abs=1e-4)


def test_packed_lanes_hold_every_episode_contiguously_without_overlap() -> None:
    lengths = np.array([5, 3, 2, 5, 1, 4])
    lane, offset, n_lanes = pack_lanes(lengths)
    width = lengths.max()
    occupied = np.zeros((n_lanes, width), dtype=int)
    for episode, length in enumerate(lengths):
        assert offset[episode] + length <= width
        occupied[lane[episode], offset[episode] : offset[episode] + length] += 1
    assert occupied.max() == 1
    assert occupied.sum() == lengths.sum()
    assert n_lanes == int(np.ceil(lengths.sum() / width))


def test_packed_kalman_equals_the_per_episode_filter() -> None:
    arrays, _ = simulate_dataset(60, 25, STEP_S, TRUTH, 3, 2)
    data = model_data(arrays)
    rng = np.random.default_rng(2)
    cells = int(arrays.at_risk.sum())
    inputs = LatentInputs(
        jnp.asarray(rng.normal(size=cells)), jnp.asarray(rng.uniform(0, 0.3, cells)), jnp.asarray(rng.normal(size=cells)), jnp.zeros(cells)
    )
    terms, filtered = packed_kalman(data, inputs, jnp.asarray(0.7), jnp.asarray(0.05))

    def dense(values: jnp.ndarray) -> jnp.ndarray:
        out = np.zeros(arrays.gap.shape)
        out[arrays.at_risk] = np.asarray(values)
        return jnp.asarray(out)

    expected_terms, expected_filtered = kalman_filter(
        dense(inputs.residual),
        jnp.asarray(arrays.sigma),
        jnp.asarray(arrays.observed),
        dense_reset(arrays.gap.shape),
        dense(inputs.loading),
        dense(inputs.velocity_mean),
        jnp.asarray(0.7),
        jnp.asarray(0.05),
    )
    assert np.allclose(np.asarray(terms), np.asarray(expected_terms)[arrays.at_risk], atol=1e-5)
    assert np.allclose(np.asarray(filtered), np.asarray(expected_filtered)[arrays.at_risk], atol=1e-5)


def test_second_order_curve_starts_at_the_start_gap_with_the_given_velocity_and_nests_the_exponential() -> None:
    grid = ShapeGrid(STEP_S * np.arange(10))
    times = jnp.asarray([0.0, 1e-4, 50.0])
    values = {"b": jnp.asarray(8.0), "c": jnp.asarray(3.0), "log_tau": jnp.asarray(np.log(0.5)), "v": jnp.asarray(-2.0)}
    gap = np.asarray(curve({}, ModelSpec(shape="second_order"), grid, times, values))
    assert gap[0] == pytest.approx(8.0)
    assert (gap[1] - gap[0]) / 1e-4 == pytest.approx(-2.0, rel=1e-2)
    assert gap[2] == pytest.approx(3.0)
    nested = {**values, "v": jnp.asarray(-(8.0 - 3.0) / 0.5)}
    long_times = jnp.asarray(STEP_S * np.arange(30))
    second = np.asarray(curve({}, ModelSpec(shape="second_order"), grid, long_times, nested))
    exponential = np.asarray(curve({}, ModelSpec(shape="exponential"), grid, long_times, values))
    assert np.allclose(second, exponential, atol=1e-5)


def test_weibull_gradient_is_finite_at_the_catch_for_shapes_below_and_above_one() -> None:
    grid = ShapeGrid(STEP_S * np.arange(3))
    times = jnp.asarray([0.0, 0.1, 0.2])

    def total(log_tau: jnp.ndarray, log_shape: jnp.ndarray) -> jnp.ndarray:
        values = {"b": jnp.asarray(8.0), "c": jnp.asarray(3.0), "log_tau": log_tau}
        return curve({"log_shape": log_shape}, ModelSpec(shape="weibull"), grid, times, values).sum()

    for log_shape in (-0.3, 0.0, 0.3):
        gradient = jax.grad(total, argnums=(0, 1))(jnp.asarray(0.0), jnp.asarray(log_shape))
        assert all(np.isfinite(float(value)) for value in gradient)


def test_free_shape_with_a_flat_rate_walk_is_the_exponential_and_tau_is_the_initial_time_constant() -> None:
    rows = 30
    grid = ShapeGrid(STEP_S * np.arange(rows))
    times = jnp.asarray(STEP_S * np.arange(2 * rows))
    values = {"b": jnp.asarray(8.0), "c": jnp.asarray(3.0), "log_tau": jnp.asarray(np.log(0.6))}
    flat = {"shape_increments": jnp.zeros(rows - 1), "shape_sd": jnp.asarray(0.5)}
    free = np.asarray(curve(flat, ModelSpec(shape="free_shape"), grid, times, values))
    exponential = np.asarray(curve({}, ModelSpec(shape="exponential"), grid, times, values))
    assert np.allclose(free, exponential, atol=1e-5)
    bent = {"shape_increments": jnp.asarray(np.random.default_rng(0).normal(size=rows - 1)), "shape_sd": jnp.asarray(0.5)}
    early = np.asarray(curve(bent, ModelSpec(shape="free_shape"), grid, jnp.asarray([0.0, 1e-4]), values))
    assert (early[1] - early[0]) / 1e-4 == pytest.approx(-(8.0 - 3.0) / 0.6, rel=1e-2)
    late = np.asarray(integrated_rate(bent, grid, jnp.asarray([grid.times_s[-1], grid.times_s[-1] + 1.0])))
    assert late[1] > late[0]


def test_crossing_time_interpolates_the_first_passage_below_each_level() -> None:
    grid = np.array([0.0, 0.1, 0.2, 0.3])
    curves = np.array([[8.0, 7.0, 5.0, 4.0], [8.0, 8.0, 8.0, 8.0]])
    times = crossing_time(curves, np.array([6.0, 6.0]), grid)
    assert times[0] == pytest.approx(0.15)
    assert np.isnan(times[1])


def diagnostics_with(**changes: object) -> Diagnostics:
    base = Diagnostics(1.0, 2 * ESS_THRESHOLD, 2 * ESS_THRESHOLD, 0, "", "", 1.0, 7.0, 1000, 0.95, (0.0,), 0, 4000, "accept", ())
    return replace(base, **changes)


PROTOCOL = SamplerSettings(chains=4, warmup=1000, draws=1000, seed=0, target_accept=0.95, max_draws=4000, max_target_accept=0.99)


def test_extension_targets_the_ess_threshold() -> None:
    diagnostics = diagnostics_with(min_ess_bulk=ESS_THRESHOLD / 4, min_ess_tail=ESS_THRESHOLD, draws_per_chain=100)
    assert extension_draws(diagnostics) == 300
    stuck = diagnostics_with(max_rhat=1.05, draws_per_chain=100)
    assert extension_draws(stuck) == 100


def test_protocol_extends_the_same_chains_up_to_the_budget_and_then_fails() -> None:
    assert next_action(diagnostics_with(), PROTOCOL) == "accept"
    low = diagnostics_with(min_ess_tail=ESS_THRESHOLD / 10)
    assert next_action(low, PROTOCOL) == "extend"
    assert extension_size(low, PROTOCOL) == PROTOCOL.max_draws - low.draws_per_chain
    near = diagnostics_with(max_rhat=1.02, draws_per_chain=3000)
    assert next_action(near, PROTOCOL) == "extend" and extension_size(near, PROTOCOL) == 1000
    assert next_action(diagnostics_with(max_rhat=1.02, draws_per_chain=PROTOCOL.max_draws), PROTOCOL) == "fail_budget"


def test_protocol_restarts_divergent_fits_at_a_higher_target_until_the_cap() -> None:
    assert next_action(diagnostics_with(divergences=1, target_accept=0.95), PROTOCOL) == "raise_target"
    assert next_action(diagnostics_with(divergences=1, target_accept=0.9875), PROTOCOL) == "fail_divergent"
    assert next_action(diagnostics_with(divergences=1, max_rhat=1.2, draws_per_chain=PROTOCOL.max_draws), PROTOCOL) == "raise_target"


def test_cjs_distance_is_zero_for_equal_weights_and_grows_with_a_shift() -> None:
    values = np.random.default_rng(0).normal(size=4000)
    uniform = np.full(len(values), 1 / len(values))
    assert cjs_distance(values, uniform) == pytest.approx(0.0, abs=1e-6)
    tilted = np.exp(0.3 * values)
    near = np.exp(0.05 * values)
    assert cjs_distance(values, tilted / tilted.sum()) > cjs_distance(values, near / near.sum()) > 0


def test_exponential_least_squares_reports_failure_instead_of_raising(monkeypatch: pytest.MonkeyPatch) -> None:
    times = STEP_S * np.arange(5)
    change = -2.0 * (1 - np.exp(-times / 0.4))
    fitted = exponential_least_squares(times, change)
    assert fitted.converged and fitted.tau == pytest.approx(0.4, rel=1e-3)

    def failing(*_: object, **__: object) -> None:
        raise RuntimeError("Optimal parameters not found")

    monkeypatch.setattr("advantage_race.closing_model.curve_fit", failing)
    failed = exponential_least_squares(times, change)
    assert not failed.converged and np.isnan(failed.amplitude)
    assert not exponential_least_squares(np.zeros(5), change).converged
    assert not exponential_least_squares(times, np.full(5, np.nan)).converged

    def invalid(*_: object, **__: object) -> None:
        raise ValueError("array must not contain infs or NaNs")

    monkeypatch.setattr("advantage_race.closing_model.curve_fit", invalid)
    assert not exponential_least_squares(times, change).converged


def test_simulated_dropout_is_informative_and_biases_the_naive_curve() -> None:
    arrays, full = simulate_dataset(3000, 40, STEP_S, TRUTH, 1, 5)
    lengths = arrays.at_risk.sum(axis=1)
    short = (lengths > 3) & (lengths <= 6)
    long = lengths > 20
    change = full[:, 3] - full[:, 0]
    assert full[long, 0].mean() > full[short, 0].mean()
    assert change[long].mean() < change[short].mean()
    observed = np.where(arrays.observed, arrays.gap - arrays.gap[:, :1], np.nan)
    naive = exponential_least_squares(arrays.time_s, np.nanmean(observed, axis=0))
    immortal = exponential_least_squares(arrays.time_s, np.mean(full - full[:, :1], axis=0))
    assert naive.tau < immortal.tau / 1.5


@pytest.fixture(scope="module")
def recovered() -> tuple[object, ClosingFit]:
    arrays, _ = simulate_dataset(600, 40, STEP_S, TRUTH, 1, 5)
    settings = SamplerSettings(
        chains=2, warmup=400, draws=400, seed=0, target_accept=0.9, max_draws=400, max_target_accept=0.95, chain_method="sequential"
    )
    return arrays, fit_closing_model(arrays, ModelSpec(shape="exponential", groups=("game",)), settings)


def test_joint_model_recovers_known_parameters_under_informative_dropout(recovered: tuple[object, ClosingFit]) -> None:
    _, fit = recovered
    checks = {
        "c_intercept": TRUTH["c"],
        "log_tau_intercept": TRUTH["log_tau"],
        "hazard_gap": TRUTH["association"],
        "drift_sd": TRUTH["drift_sd"],
    }
    bonferroni = 1 - (1 - FAMILY_COVERAGE) / len(checks)
    for name, value in checks.items():
        low, _, high = interval(fit.samples[name], bonferroni)
        assert low < value < high, name


def test_replicates_reproduce_the_observed_dropout_pattern(recovered: tuple[object, ClosingFit]) -> None:
    arrays, fit = recovered
    observed_lengths = arrays.at_risk.sum(axis=1)
    edges = np.quantile(observed_lengths, [0.0, 0.5, 1.0])
    replicates = posterior_replicates(fit, arrays, arrays.n_rows, 0, edges, 50)
    low, high = np.quantile(replicates.lengths.mean(axis=1), [0.025, 0.975])
    assert low < observed_lengths.mean() < high
    assert replicates.stratum_change.shape == (50, 2, arrays.n_rows)
    assert np.nanmean(replicates.naive_change[:, -1]) < np.nanmean(replicates.immortal_change[:, -1])


def test_held_out_score_prefers_the_generating_process_to_a_reversed_one(recovered: tuple[object, ClosingFit]) -> None:
    _, fit = recovered
    held_out, _ = simulate_dataset(200, 40, STEP_S, TRUTH, 7, 5)
    score = held_out_log_score(fit, held_out, 0)
    assert score.log_density.shape == (200,)
    assert np.isfinite(score.log_density).all()
    assert (score.mcse >= 0).all() and np.isfinite(score.mcse).all()
    reversed_closing = replace(held_out, gap=np.where(held_out.observed, 2 * held_out.gap[:, :1] - held_out.gap, 0.0))
    reversed_score = held_out_log_score(fit, reversed_closing, 0)
    assert score.log_density.sum() - reversed_score.log_density.sum() > 10 * np.sqrt(np.sum(score.mcse**2) + np.sum(reversed_score.mcse**2))


def test_context_draws_give_one_value_per_posterior_draw(recovered: tuple[object, ClosingFit]) -> None:
    _, fit = recovered
    draws = context_draws(fit, {}, 0.0, STEP_S * np.arange(fit.n_rows))
    assert draws["half_life_s"].shape == (fit.n_draws,)
    expected = np.exp(fit.samples["log_tau_intercept"]) * np.log(2)
    finite = np.isfinite(draws["half_life_s"])
    assert finite.mean() > 0.99
    assert np.allclose(draws["half_life_s"][finite], expected[finite], atol=STEP_S / 10)


def test_prior_sensitivity_is_small_for_a_likelihood_dominated_quantity(recovered: tuple[object, ClosingFit]) -> None:
    _, fit = recovered
    log_prior = base_log_prior(fit, 0)
    result = prior_sensitivity(log_prior, {"c_intercept": fit.samples["c_intercept"]})
    assert result["c_intercept"]["sensitivity"] < 0.05


def test_prior_scales_come_from_the_training_data() -> None:
    arrays, _ = simulate_dataset(200, 30, STEP_S, TRUTH, 4, 2)
    priors = prior_scales(arrays)
    first = arrays.gap[:, 0]
    assert priors.gap_center == pytest.approx(first.mean())
    assert priors.gap_scale == pytest.approx(first.std(ddof=1))
    durations = STEP_S * arrays.at_risk.sum(axis=1)
    assert priors.time_scale_s == pytest.approx(np.std(durations, ddof=1))
    assert priors.log_time_scale == pytest.approx(np.std(np.log(durations), ddof=1))
    assert np.array_equal(shape_grid(arrays).times_s, arrays.time_s)


def test_raising_the_target_acceptance_reproduces_the_cmdstan_sequence() -> None:
    assert raised_target(0.8) == pytest.approx(0.9)
    assert raised_target(0.9) == pytest.approx(0.95)


def test_default_centring_is_limited_to_well_informed_group_effects() -> None:
    spec = ModelSpec()
    assert all(group in spec.target_groups(target) for target, group in spec.centred_groups)
    assert not any(group in ("receiver", "defender") for _, group in spec.centred_groups)
    assert not any(target == "log_tau" for target, _ in spec.centred_groups)


def test_second_order_model_recovers_the_initial_velocity_and_time_constant() -> None:
    truth = {**TRUTH, "v": -2.0, "v_sd": 0.0}
    arrays, _ = simulate_dataset(600, 40, STEP_S, truth, 5, 5)
    settings = SamplerSettings(
        chains=2, warmup=400, draws=400, seed=0, target_accept=0.9, max_draws=400, max_target_accept=0.95, chain_method="sequential"
    )
    fit = fit_closing_model(arrays, ModelSpec(shape="second_order", groups=("game",)), settings)
    checks = {"v_intercept": truth["v"], "c_intercept": truth["c"], "log_tau_intercept": truth["log_tau"], "drift_sd": truth["drift_sd"]}
    bonferroni = 1 - (1 - FAMILY_COVERAGE) / len(checks)
    for name, value in checks.items():
        low, _, high = interval(fit.samples[name], bonferroni)
        assert low < value < high, name


def critically_damped_reference(b: float, c: float, v: float, tau: float, zeta: float, times: np.ndarray) -> np.ndarray:
    omega = 1 / tau
    drive = v + zeta * omega * (b - c)
    if zeta < 1:
        frequency = omega * np.sqrt(1 - zeta**2)
        oscillation = (b - c) * np.cos(frequency * times) + drive / frequency * np.sin(frequency * times)
    else:
        frequency = omega * np.sqrt(zeta**2 - 1)
        oscillation = (b - c) * np.cosh(frequency * times) + drive / frequency * np.sinh(frequency * times)
    return c + np.exp(-zeta * omega * times) * oscillation


def test_free_damping_curve_is_the_damped_oscillator_solution_and_nests_critical_damping() -> None:
    grid = ShapeGrid(STEP_S * np.arange(10))
    times = np.linspace(0.0, 3.0, 301)
    values = {"b": jnp.asarray(8.0), "c": jnp.asarray(3.0), "log_tau": jnp.asarray(np.log(0.4)), "v": jnp.asarray(-2.5)}
    critical = np.asarray(curve({}, ModelSpec(shape="second_order"), grid, jnp.asarray(times), values))
    nested = np.asarray(curve({"log_damping": jnp.asarray(0.0)}, ModelSpec(shape="free_damping"), grid, jnp.asarray(times), values))
    assert np.allclose(nested, critical, atol=1e-5)
    for zeta in (0.3, 0.9, 0.999, 1.001, 1.5, 4.0):
        params = {"log_damping": jnp.asarray(np.log(zeta))}
        fitted = np.asarray(curve(params, ModelSpec(shape="free_damping"), grid, jnp.asarray(times), values))
        assert np.allclose(fitted, critically_damped_reference(8.0, 3.0, -2.5, 0.4, zeta, times), atol=2e-4), zeta
        loading = np.asarray(velocity_loading(params, ModelSpec(shape="free_damping"), jnp.asarray(times), values["log_tau"]))
        unit = np.asarray(curve(params, ModelSpec(shape="free_damping"), grid, jnp.asarray(times), {**values, "v": jnp.asarray(1.0)}))
        still = np.asarray(curve(params, ModelSpec(shape="free_damping"), grid, jnp.asarray(times), {**values, "v": jnp.asarray(0.0)}))
        assert np.allclose(loading, unit - still, atol=1e-5)


def test_free_damping_gradient_is_finite_on_both_sides_of_critical_damping() -> None:
    grid = ShapeGrid(STEP_S * np.arange(3))
    times = jnp.asarray(STEP_S * np.arange(40))

    def total(log_damping: jnp.ndarray) -> jnp.ndarray:
        values = {"b": jnp.asarray(8.0), "c": jnp.asarray(3.0), "log_tau": jnp.asarray(np.log(0.3)), "v": jnp.asarray(-2.0)}
        return curve({"log_damping": log_damping}, ModelSpec(shape="free_damping"), grid, times, values).sum()

    for log_damping in (np.log(0.3), np.log(0.999), 0.0, np.log(1.001), np.log(5.0)):
        assert np.isfinite(float(jax.grad(total)(jnp.asarray(log_damping))))


def test_full_specification_puts_group_effects_on_closing_speed_and_every_covariate_on_velocity() -> None:
    full = ModelSpec(shape="second_order")
    reduced = ModelSpec(shape="second_order", structure="reduced")
    assert full.target_groups("log_tau") == ("game", "zone", "preceding")
    assert full.target_groups("v") == ("zone",)
    assert reduced.target_groups("log_tau") == () and reduced.target_groups("v") == ()
    assert full.velocity_columns(6) == tuple(range(6))
    assert reduced.velocity_columns(6) == (3,)


def test_shared_hazard_uses_the_filtered_latent_gap_and_mar_the_observed_gap() -> None:
    arrays, _ = simulate_dataset(8, 6, STEP_S, TRUTH, 11, 1)
    data = model_data(arrays)
    priors = prior_scales(arrays)
    grid = shape_grid(arrays)
    for dropout, other in (("shared", "mar"), ("mar", "shared")):
        spec = ModelSpec(shape="second_order", dropout=dropout, groups=())
        trace = handlers.trace(handlers.seed(closing_model, 3)).get_trace(data, spec, priors, grid, group_sizes(arrays.levels), 0)
        params = {name: site["value"] for name, site in trace.items() if site["type"] == "sample" and not site["is_observed"]}
        values = episode_values(params, spec, priors, data, params["b_start"], params["episode_z"])
        inputs = latent_inputs(params, spec, grid, data, values, data["gap"])
        _, filtered = packed_kalman(data, inputs, velocity_variance(params, spec), jnp.square(params["drift_sd"]) * data["step"])
        candidates = {"shared": inputs.base + filtered, "mar": data["gap"]}
        expected = {
            name: float(hazard_terms(hazard_logit(params, priors, data, gap), data["event"]).sum()) for name, gap in candidates.items()
        }
        factor = float(trace["dropout"]["fn"].log_factor)
        assert factor == pytest.approx(expected[dropout], rel=1e-5)
        assert abs(factor - expected[other]) > 1e-2


def test_held_out_score_integrates_the_start_gap_over_its_prior_not_its_proposal() -> None:
    arrays, _ = simulate_dataset(3, 8, STEP_S, TRUTH, 21, 1)
    spec = ModelSpec(shape="exponential", groups=())
    priors = prior_scales(arrays)
    n_draws = 4000
    point = {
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
        "hazard_increments": np.linspace(-1.0, 1.0, arrays.n_rows - 1),
    }
    samples = {name: np.repeat(np.asarray(value, dtype=float)[None], n_draws, axis=0) for name, value in point.items()}
    fit = ClosingFit(spec, priors, samples, diagnostics_with(), arrays.levels, arrays.step_s, arrays.n_rows, 1, shape_grid(arrays))
    score = held_out_log_score(fit, arrays, 0)
    data = dense_data(arrays)
    params = {name: jnp.asarray(value) for name, value in point.items()}
    observed = jnp.asarray(arrays.observed)

    def conditional(start: jnp.ndarray) -> jnp.ndarray:
        values = episode_values(params, spec, priors, data, jnp.full(arrays.n_episodes, start), jnp.zeros((2, arrays.n_episodes)))
        inputs = latent_inputs(params, spec, fit.shape_grid, data, values, jnp.asarray(arrays.gap))
        terms, filtered = kalman_filter(
            jnp.where(observed, inputs.residual, 0.0),
            jnp.asarray(arrays.sigma),
            observed,
            dense_reset(arrays.gap.shape),
            inputs.loading,
            inputs.velocity_mean,
            jnp.zeros(()),
            jnp.square(params["drift_sd"]) * arrays.step_s,
        )
        logit = hazard_logit(params, priors, data, inputs.base + filtered)
        return terms.sum(axis=1) + jnp.where(jnp.asarray(arrays.at_risk), hazard_terms(logit, jnp.asarray(arrays.event)), 0.0).sum(axis=1)

    starts = point["b_intercept"] + point["b_episode_sd"] * np.linspace(-12, 12, 6001)
    log_likelihood = np.asarray(jax.vmap(conditional)(jnp.asarray(starts)), dtype=float)
    width = np.log(starts[1] - starts[0])
    exact = logsumexp(log_likelihood + norm.logpdf(starts, point["b_intercept"], point["b_episode_sd"])[:, None], axis=0) + width
    first_sigma = arrays.sigma[:, 0]
    precision = 1 / point["b_episode_sd"] ** 2 + 1 / first_sigma**2
    proposal_mean = (point["b_intercept"] / point["b_episode_sd"] ** 2 + arrays.gap[:, 0] / first_sigma**2) / precision
    proposal = norm.logpdf(starts[:, None], proposal_mean[None, :], 1 / np.sqrt(precision)[None, :])
    unweighted = logsumexp(log_likelihood + proposal, axis=0) + width
    tolerance = 4 * score.mcse + 1e-3
    assert np.all(np.abs(score.log_density - exact) < tolerance)
    assert np.all(np.abs(unweighted - exact) > 10 * tolerance)


def test_fit_records_its_seed_budget_and_every_protocol_check(recovered: tuple[object, ClosingFit]) -> None:
    _, fit = recovered
    diagnostics = fit.diagnostics
    assert diagnostics.seed == 0 and diagnostics.max_draws == 400
    assert diagnostics.history and diagnostics.history[-1].action == diagnostics.outcome
    assert diagnostics.history[-1].draws_per_chain == diagnostics.draws_per_chain


def test_posterior_draws_are_written_and_load_back_as_a_usable_fit(recovered: tuple[object, ClosingFit], tmp_path: Path) -> None:
    arrays, fit = recovered
    table = pd.DataFrame({"episode_id": [f"e{position}" for position in range(arrays.n_episodes)]})
    prepared = Prepared(table, pd.DataFrame(), arrays, Standardisation({}, {}))
    path = tmp_path / "draws" / "fit.npz"
    write_posterior_draws(path, fit, prepared)
    loaded = read_posterior_draws(path)
    assert set(loaded.fit.samples) == set(global_samples(fit))
    for name, values in global_samples(fit).items():
        np.testing.assert_allclose(loaded.fit.samples[name], values.astype(np.float32))
    index = thinned(fit, replicate_draws(fit))
    assert np.array_equal(loaded.latent_draw_index, index)
    np.testing.assert_allclose(loaded.latents["b_start"], fit.samples["b_start"][index].astype(np.float32))
    assert loaded.latents["episode_z"].shape == (len(index), *fit.samples["episode_z"].shape[1:])
    assert loaded.episode_ids == tuple(table["episode_id"])
    assert loaded.fit.spec == fit.spec and loaded.fit.priors == fit.priors and loaded.fit.levels == fit.levels
    assert loaded.fit.diagnostics == fit.diagnostics
    grid = STEP_S * np.arange(fit.n_rows)
    np.testing.assert_allclose(
        context_draws(loaded.fit, {}, 0.0, grid)["attractor_ft"], context_draws(fit, {}, 0.0, grid)["attractor_ft"], rtol=1e-5
    )
