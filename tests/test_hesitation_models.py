from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from advantage_race import hesitation_models as hm
from advantage_race.hesitation_models import Spec, build_gram


def panel(seed: int, games: int = 6, cells_per_game: int = 5, per_cell: int = 8, effect: float = -0.3, controls: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for game in range(games):
        for cell in range(cells_per_game):
            level = rng.normal()
            for _ in range(per_cell):
                x = rng.normal(size=controls)
                t = max(0.0, 0.8 + 0.3 * x[0] + 0.5 * level + rng.normal(0, 0.6))
                y = 2 * level + effect * t + x @ np.linspace(0.2, -0.4, controls) + rng.normal(0, 1.0)
                rows.append({"gameId": 100 + game, "cell": f"{game}|{cell}", "T": t, "y": y, **{f"x{i}": x[i] for i in range(controls)}})
    return pd.DataFrame(rows)


CONTROLS = ("x0", "x1")
SPEC = Spec("T", CONTROLS, "y")


def dummy_ols(frame: pd.DataFrame, columns: list[str], cell: str = "cell") -> tuple[np.ndarray, np.ndarray, int]:
    dummies = pd.get_dummies(frame[cell].astype(str), drop_first=False).astype(float).to_numpy()
    design = np.column_stack([frame[columns].to_numpy(dtype=float), dummies])
    coef, *_ = np.linalg.lstsq(design, frame["y"].to_numpy(), rcond=None)
    resid = frame["y"].to_numpy() - design @ coef
    return coef, resid, np.linalg.matrix_rank(design)


def test_within_cell_estimator_equals_dummy_variable_ols() -> None:
    frame = panel(1)
    gram = build_gram(frame, ["T", *CONTROLS, "y"], "gameId", "cell")
    result = hm.estimate(gram, SPEC)
    coef, resid, design_rank = dummy_ols(frame, ["T", *CONTROLS])
    assert result["beta"] == pytest.approx(coef[0], abs=1e-10)
    df = len(frame) - design_rank
    assert result["df"] == df
    xtx = np.linalg.pinv(
        np.column_stack([frame[["T", *CONTROLS]].to_numpy(), pd.get_dummies(frame["cell"]).astype(float).to_numpy()]).T
        @ np.column_stack([frame[["T", *CONTROLS]].to_numpy(), pd.get_dummies(frame["cell"]).astype(float).to_numpy()])
    )
    assert result["se"] == pytest.approx(np.sqrt(resid @ resid / df * xtx[0, 0]), rel=1e-9)


def test_resampled_sums_equal_a_direct_fit_where_a_game_drawn_twice_is_two_distinct_sets_of_cells() -> None:
    frame = panel(2)
    gram = build_gram(frame, ["T", *CONTROLS, "y"], "gameId", "cell")
    games = list(gram.clusters)
    draw = np.array([0, 0, 1, 3, 3, 3])
    parts = []
    for copy, position in enumerate(draw):
        part = frame[frame["gameId"] == games[position]].copy()
        part["cell"] = part["cell"] + f"#{copy}"
        part["gameId"] = copy
        parts.append(part)
    stacked = pd.concat(parts, ignore_index=True)
    direct = hm.estimate(build_gram(stacked, ["T", *CONTROLS, "y"], "gameId", "cell"), SPEC)
    assert hm.resampled_betas(gram, SPEC, draw[None, :])[0] == pytest.approx(direct["beta"], abs=1e-10)
    matrices, rows, absorbed = gram.totals(gram.weights(draw[None, :]))
    assert rows[0] == len(stacked)
    assert absorbed[0] == stacked["cell"].nunique()


def brute_force_wild(frame: pd.DataFrame, beta0: float, patterns: np.ndarray) -> tuple[float, np.ndarray]:
    dummies = pd.get_dummies(frame["cell"].astype(str)).astype(float).to_numpy()
    x = np.column_stack([frame[list(CONTROLS)].to_numpy(), dummies])
    full = np.column_stack([frame["T"].to_numpy(), x])
    y = frame["y"].to_numpy()
    restricted = np.linalg.lstsq(x, y - beta0 * frame["T"].to_numpy(), rcond=None)[0]
    fitted = beta0 * frame["T"].to_numpy() + x @ restricted
    residual = y - fitted
    games = frame["gameId"].to_numpy()
    labels = np.unique(games)
    bread = np.linalg.pinv(full.T @ full)
    scale = len(labels) / (len(labels) - 1)

    def t_stat(outcome: np.ndarray) -> float:
        coef = bread @ full.T @ outcome
        resid = outcome - full @ coef
        meat = sum(np.outer(full[games == g].T @ resid[games == g], full[games == g].T @ resid[games == g]) for g in labels)
        variance = scale * (bread @ meat @ bread)[0, 0]
        return (coef[0] - beta0) / np.sqrt(variance)

    observed = t_stat(y)
    stars = np.array([t_stat(fitted + residual * pattern[np.searchsorted(labels, games)]) for pattern in patterns])
    return observed, stars


def test_wild_bootstrap_score_form_equals_refitting_every_sign_pattern() -> None:
    frame = panel(3, games=5)
    gram = build_gram(frame, ["T", *CONTROLS, "y"], "gameId", "cell")
    parts = hm.wild_parts(gram, SPEC)
    patterns = hm.rademacher_patterns(5)
    for beta0 in (0.0, -0.2, 0.15):
        observed, stars = brute_force_wild(frame, beta0, patterns)
        assert hm.observed_t(parts, beta0) == pytest.approx(observed, rel=1e-8)
        np.testing.assert_allclose(hm.wild_t(parts, beta0, patterns), stars, rtol=1e-7, atol=1e-9)
        expected = float((np.abs(stars) >= abs(observed) - hm.TIE_TOLERANCE).mean())
        assert hm.wild_p(parts, beta0, patterns) == pytest.approx(expected)


def test_wild_p_value_does_not_depend_on_pattern_order_and_is_one_at_the_estimate() -> None:
    gram = build_gram(panel(4), ["T", *CONTROLS, "y"], "gameId", "cell")
    parts = hm.wild_parts(gram, SPEC)
    patterns = hm.rademacher_patterns(len(gram.clusters))
    shuffled = patterns[np.random.default_rng(0).permutation(len(patterns))]
    assert hm.wild_p(parts, 0.0, patterns) == hm.wild_p(parts, 0.0, shuffled)
    assert hm.wild_p(parts, parts.beta, patterns) == 1.0
    assert parts.beta == pytest.approx(hm.estimate(gram, SPEC)["beta"], abs=1e-12)


def test_smallest_attainable_p_value_with_full_enumeration_is_two_patterns() -> None:
    gram = build_gram(panel(5, effect=-3.0), ["T", *CONTROLS, "y"], "gameId", "cell")
    parts = hm.wild_parts(gram, SPEC)
    patterns = hm.rademacher_patterns(len(gram.clusters))
    assert hm.wild_p(parts, 0.0, patterns) >= 2 / len(patterns)


def test_wild_interval_contains_the_estimate_and_its_ends_are_test_inversion_limits() -> None:
    gram = build_gram(panel(6, games=8), ["T", *CONTROLS, "y"], "gameId", "cell")
    parts = hm.wild_parts(gram, SPEC)
    patterns = hm.rademacher_patterns(len(gram.clusters))
    spread = float(np.std(hm.resampled_betas(gram, SPEC, np.random.default_rng(0).integers(0, 8, (200, 8)))))
    interval = hm.wild_interval(parts, patterns, spread)
    assert interval["low"] < parts.beta < interval["high"]
    assert not interval["open_low"] and not interval["open_high"]
    step = 10 * hm.BISECTION_TOLERANCE
    assert hm.rejected(parts, interval["low"] - step, patterns)
    assert not hm.rejected(parts, interval["low"] + step, patterns)
    assert hm.rejected(parts, interval["high"] + step, patterns)
    assert not hm.rejected(parts, interval["high"] - step, patterns)
    narrow = hm.wild_interval(parts, patterns, spread / 100)
    assert not narrow["open_low"] and not narrow["open_high"]
    assert narrow["low"] == pytest.approx(interval["low"], abs=1e-5)
    assert narrow["high"] == pytest.approx(interval["high"], abs=1e-5)


def test_cv3_leave_one_out_estimates_equal_direct_fits() -> None:
    frame = panel(7)
    gram = build_gram(frame, ["T", *CONTROLS, "y"], "gameId", "cell")
    beta = hm.estimate(gram, SPEC)["beta"]
    result = hm.cv3(gram, SPEC, beta)
    for position, game in enumerate(gram.clusters):
        left = hm.estimate(build_gram(frame[frame["gameId"] != game], ["T", *CONTROLS, "y"], "gameId", "cell"), SPEC)["beta"]
        assert result["leave_one_out"][position] == pytest.approx(left, abs=1e-10)
    clusters = len(gram.clusters)
    se = np.sqrt((clusters - 1) / clusters * ((np.array(result["leave_one_out"]) - beta) ** 2).sum())
    assert result["p"] == pytest.approx(2 * stats.t.sf(abs(beta / se), clusters - 1))


def test_held_out_score_penalises_a_useless_treatment_and_rewards_a_real_one() -> None:
    useless, useful = [], []
    for seed in range(25):
        for effect, store in ((0.0, useless), (-1.0, useful)):
            gram = build_gram(panel(100 + seed, games=10, effect=effect), ["T", *CONTROLS, "y"], "gameId", "cell")
            store.append(sum(hm.held_out_scores(gram, SPEC).values()))
    assert np.mean(useless) < 0
    assert np.mean(useful) > 0


def test_held_out_score_uses_the_training_variance_and_within_cell_degrees_of_freedom() -> None:
    frame = panel(8)
    gram = build_gram(frame, ["T", *CONTROLS, "y"], "gameId", "cell")
    scores = hm.held_out_scores(gram, SPEC)
    game = gram.clusters[0]
    train = frame[frame["gameId"] != game]
    held = frame[frame["gameId"] == game]
    values = []
    for columns in (["T", *CONTROLS], list(CONTROLS)):
        coef, resid, design_rank = dummy_ols(train, columns)
        variance = resid @ resid / (len(train) - design_rank)
        xd = hm.within(held[columns].to_numpy(dtype=float), held["cell"].to_numpy())
        yd = hm.within(held["y"].to_numpy(dtype=float), held["cell"].to_numpy())
        r = yd - xd @ coef[: len(columns)]
        dof = len(held) - held["cell"].nunique()
        values.append(-0.5 * dof * np.log(2 * np.pi * variance) - r @ r / (2 * variance))
    assert scores[str(game)] == pytest.approx(values[0] - values[1], rel=1e-9)


def test_robustness_value_solves_its_defining_equation() -> None:
    for t, df in ((2.0, 100.0), (0.5, 3000.0), (8.0, 50.0)):
        rv = hm.robustness_value(t, df)
        f2 = t**2 / df
        assert rv**2 / (1 - rv) == pytest.approx(f2, rel=1e-10)
    assert hm.robustness_value(2.0, 100.0) == pytest.approx(0.5 * (np.sqrt(0.2**4 + 4 * 0.2**2) - 0.2**2))
    assert hm.treatment_partial_r2(2.0, 100.0) == pytest.approx(4 / 104)


def test_omitted_variable_bias_formula_is_exact_for_an_omitted_confounder() -> None:
    frame = panel(9)
    rng = np.random.default_rng(9)
    frame["z"] = 0.5 * frame["T"] + rng.normal(size=len(frame))
    frame["y"] = frame["y"] + 0.7 * frame["z"]
    gram = build_gram(frame, ["T", *CONTROLS, "z", "y"], "gameId", "cell")
    short = hm.estimate(gram, SPEC)
    long = hm.estimate(gram, Spec("T", (*CONTROLS, "z"), "y"))
    matrix, _, _ = gram.full()
    r2d, r2y = hm.confounder_r2(matrix, hm.indices(gram, SPEC), int(gram.index(["z"])[0]))
    removed = hm.bias(short["se"], short["df"], r2y, r2d)
    assert abs(short["beta"] - long["beta"]) == pytest.approx(float(removed), rel=1e-9)


def test_partial_r2_bound_matches_the_published_formula_at_hand_computed_values() -> None:
    r2yz, r2dz = hm.bound_r2(np.array(0.02), np.array(0.05), 1.0)
    fd2 = 0.02 / 0.98
    r2zxj = 0.02**2 / ((1 - 0.02) * (1 - 0.02))
    eta2 = ((1 + np.sqrt(r2zxj)) / np.sqrt(1 - r2zxj)) ** 2
    assert float(r2dz) == pytest.approx(fd2)
    assert float(r2yz) == pytest.approx(eta2 * 0.05 / 0.95)
    assert float(r2dz) == pytest.approx(0.0204081632653, rel=1e-10)
    assert np.isnan(hm.bound_r2(np.array(0.5), np.array(0.05), 1.0)[0])


def test_k_star_brings_the_bias_adjusted_estimate_to_zero() -> None:
    beta, se, df, r2d, r2y = -0.05, 0.02, 3000.0, 0.03, 0.01
    k = hm.k_star(beta, se, df, r2d, r2y)
    assert 0 < k < hm.k_limit(r2d)
    assert float(hm.bounded_estimate(beta, se, df, r2d, r2y, k)) == pytest.approx(0.0, abs=1e-8)
    assert float(hm.bounded_estimate(beta, se, df, r2d, r2y, 0.5 * k)) < 0
    assert float(hm.bounded_estimate(beta, se, df, r2d, r2y, min(2 * k, 0.99 * hm.k_limit(r2d)))) > 0
    assert hm.k_star(beta, se, df, 0.03, 0.0) == float("inf")


def test_group_partial_r2_of_all_controls_is_the_within_cell_r2_of_the_treatment() -> None:
    frame = panel(10)
    gram = build_gram(frame, ["T", *CONTROLS, "y"], "gameId", "cell")
    matrix, _, _ = gram.full()
    where = hm.indices(gram, SPEC)
    value = float(hm.group_r2_treatment(matrix, where, where.x))
    t = hm.within(frame["T"].to_numpy(), frame["cell"].to_numpy())
    x = hm.within(frame[list(CONTROLS)].to_numpy(), frame["cell"].to_numpy())
    resid = t - x @ np.linalg.lstsq(x, t, rcond=None)[0]
    assert value == pytest.approx(1 - resid @ resid / (t @ t), rel=1e-10)


def test_two_way_demeaning_equals_two_way_dummy_ols_and_counts_connected_components() -> None:
    frame = panel(11)
    rng = np.random.default_rng(11)
    frame["defender_cell"] = [f"{game}|d{value}" for game, value in zip(frame["gameId"], rng.integers(0, 4, len(frame)), strict=True)]
    gram = build_gram(frame, ["T", *CONTROLS, "y"], "gameId", "cell", "defender_cell")
    result = hm.estimate(gram, SPEC)
    dummies = np.column_stack(
        [pd.get_dummies(frame["cell"]).astype(float).to_numpy(), pd.get_dummies(frame["defender_cell"]).astype(float).to_numpy()]
    )
    design = np.column_stack([frame[["T", *CONTROLS]].to_numpy(dtype=float), dummies])
    coef = np.linalg.lstsq(design, frame["y"].to_numpy(), rcond=None)[0]
    assert result["beta"] == pytest.approx(coef[0], abs=1e-8)
    assert gram.absorbed.sum() == np.linalg.matrix_rank(dummies)
    assert result["df"] == len(frame) - np.linalg.matrix_rank(design)


def test_merged_clusters_equal_a_gram_built_on_the_merged_labels() -> None:
    frame = panel(12)
    gram = build_gram(frame, ["T", *CONTROLS, "y"], "gameId", "cell")
    labels = {game: ("A" if game in (100, 101) else str(game)) for game in gram.clusters}
    merged = gram.merged(labels)
    direct = build_gram(frame.assign(group=frame["gameId"].map(labels)), ["T", *CONTROLS, "y"], "group", "cell")
    assert merged.clusters == direct.clusters
    np.testing.assert_allclose(merged.matrices, direct.matrices, atol=1e-10)


def test_restricted_cubic_basis_is_linear_beyond_the_outer_knots() -> None:
    knots = [0.1, 0.3, 0.6, 1.0, 2.0]
    x = np.linspace(2.5, 4.0, 7)
    basis = hm.restricted_cubic_basis(x, knots)
    np.testing.assert_allclose(np.diff(basis, n=2, axis=0), 0.0, atol=1e-10)
    below = hm.restricted_cubic_basis(np.array([0.0, 0.05]), knots)
    np.testing.assert_allclose(below[:, 1:], 0.0)
    assert basis.shape[1] == len(knots) - 1


def test_bias_adjusted_bootstrap_interval_is_computed_on_every_resample() -> None:
    frame = panel(13, games=8)
    frame["w"] = frame["T"] * 0.3 + np.random.default_rng(1).normal(size=len(frame))
    gram = build_gram(frame, ["T", *CONTROLS, "w", "y"], "gameId", "cell")
    index = np.random.default_rng(2).integers(0, 8, (40, 8))
    result = hm.sensitivity(gram, SPEC, (hm.Benchmark("one", ("x0",)), hm.Benchmark("all", CONTROLS)), "w", index)
    for name in ("one", "all", "B5"):
        low, high = result["benchmarks"][name]["adjusted_k1_interval"]
        assert low <= high
    assert result["benchmarks"]["all"]["r2_treatment"] == pytest.approx(
        float(hm.group_r2_treatment(gram.full()[0], hm.indices(gram, SPEC), hm.indices(gram, SPEC).x))
    )
    assert "k_star" not in result["benchmarks"]["B5"]


def test_the_webb_six_point_weights_have_mean_zero_and_unit_variance() -> None:
    expected = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
    np.testing.assert_allclose(np.sort(hm.WEBB_POINTS), expected)
    assert hm.WEBB_POINTS.mean() == pytest.approx(0.0, abs=1e-15)
    assert (hm.WEBB_POINTS**2).mean() == pytest.approx(1.0)
    weights = hm.webb_weights(10, 50, np.random.default_rng(0))
    assert weights.shape == (50, 10)
    assert set(np.round(weights.ravel(), 12)) <= set(np.round(expected, 12))


def test_an_acceptance_region_that_never_closes_gives_an_infinite_interval() -> None:
    gram = build_gram(panel(6, games=8), ["T", *CONTROLS, "y"], "gameId", "cell")
    parts = hm.wild_parts(gram, SPEC)
    interval = hm.wild_interval(parts, np.ones((1, len(gram.clusters))), 1e-3)
    assert interval["low"] == -np.inf and interval["high"] == np.inf
    assert interval["open_low"] and interval["open_high"]
