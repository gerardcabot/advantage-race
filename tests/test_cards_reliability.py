from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from advantage_race import cards_reliability as rel
from advantage_race.race_simulation import calibration_threshold


def structure(players: int, rng: np.random.Generator, games: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    player, possession, game = [], [], []
    for p in range(players):
        home = int(rng.integers(0, games))
        for k in range(int(rng.integers(2, 30))):
            player.append(p)
            possession.append(f"{home}|{p}|{k // 2}")
            game.append(home)
    return np.array(player), np.array(possession), np.array(game)


def test_spearman_brown_is_the_doubling_formula() -> None:
    assert rel.spearman_brown(0.5) == pytest.approx(2 / 3)
    assert rel.spearman_brown(0.0) == 0.0
    assert rel.spearman_brown(1.0) == 1.0
    assert rel.spearman_brown(1 / 3) == pytest.approx(0.5)


def test_halves_never_split_a_possession_and_differ_by_at_most_one_possession() -> None:
    rng = np.random.default_rng(1)
    player, possession, game = structure(40, rng)
    lay = rel.make_layout(player, possession, game)
    for _ in range(20):
        half = rel.possession_halves(lay, rng)
        frame = pd.DataFrame({"unit": lay.unit, "half": half, "player": lay.player})
        assert (frame.groupby("unit")["half"].nunique() == 1).all()
        units = frame.drop_duplicates("unit").groupby("player")["half"].agg(["sum", "size"])
        assert ((units["size"] - 2 * units["sum"]).abs() <= 1).all()


def test_split_half_is_zero_without_a_player_effect_and_one_without_noise() -> None:
    rng = np.random.default_rng(2)
    player, possession, game = structure(150, rng)
    lay = rel.make_layout(player, possession, game)
    estimates = [rel.split_half(rng.normal(size=len(player)), lay, rng, 20)["r_mean"] for _ in range(60)]
    se = np.std(estimates, ddof=1) / np.sqrt(len(estimates))
    assert abs(np.mean(estimates)) < 3 * se + 1e-9
    effect = rng.normal(size=lay.n_players)
    exact = rel.split_half(effect[lay.player], lay, rng, 5)
    assert exact["r_mean"] == pytest.approx(1.0)
    assert exact["estimate"] == pytest.approx(1.0)


def test_split_half_estimates_the_reliability_at_the_harmonic_mean() -> None:
    rng = np.random.default_rng(3)
    player, possession, game = structure(200, rng)
    lay = rel.make_layout(player, possession, game)
    tau2, sigma2 = 0.15, 1.0
    values = []
    for _ in range(80):
        effect = rng.normal(0, np.sqrt(tau2), lay.n_players)
        y = effect[lay.player] + rng.normal(0, np.sqrt(sigma2), len(player))
        values.append(rel.split_half(y, lay, rng, 10)["estimate"])
    target = tau2 / (tau2 + sigma2 / lay.harmonic_n)
    median_target = tau2 / (tau2 + sigma2 / lay.median_n)
    se = np.std(values, ddof=1) / np.sqrt(len(values))
    assert abs(np.mean(values) - target) < 3 * se
    assert abs(np.mean(values) - median_target) > 3 * se


def test_eb_mm_matches_brown_equation_4_6_by_hand() -> None:
    x = np.array([0.1, 0.4, -0.2, 0.7, 0.3])
    v = np.array([0.01, 0.02, 0.015, 0.03, 0.01])
    mu, tau2 = rel.eb_mm(x, v)
    hand_tau2 = max(0.0, np.sum((x - mu) ** 2) / 4 - v.mean())
    weights = 1 / (hand_tau2 + v)
    assert tau2 == pytest.approx(hand_tau2)
    assert mu == pytest.approx(np.sum(weights * x) / np.sum(weights))
    one_step_tau2 = np.sum((x - x.mean()) ** 2) / 4 - v.mean()
    assert one_step_tau2 == pytest.approx(0.096)
    assert tau2 != pytest.approx(one_step_tau2, abs=1e-6)


def test_eb_mm_gives_zero_between_variance_when_the_spread_is_below_the_sampling_variance() -> None:
    x = np.array([0.0, 0.01, -0.01, 0.005, -0.005])
    assert rel.eb_mm(x, np.full(5, 1.0))[1] == 0.0


@pytest.mark.parametrize(
    ("converged", "split", "low", "expected"),
    [
        (False, 0.9, 0.9, "fit_failed"),
        (True, 0.5, 0.0, "separates_players"),
        (True, 0.4999, 0.5, "separates_high_volume_players"),
        (True, 0.4999, 0.4999, "does_not_separate_players"),
        (True, float("nan"), float("nan"), "does_not_separate_players"),
        (True, 0.7, float("nan"), "separates_players"),
    ],
)
def test_status_rule_maps_to_the_four_statuses_at_the_threshold(converged: bool, split: float, low: float, expected: str) -> None:
    assert rel.metric_status(converged, split, low) == expected


def test_threshold_is_the_declared_one_half() -> None:
    assert rel.THRESHOLD == 0.5
    assert rel.LOW_QUANTILE == 0.05


def test_a_player_is_shown_only_with_reliability_low_at_least_one_half_under_status_two_or_three() -> None:
    assert rel.shown("separates_players", 0.5)
    assert not rel.shown("separates_players", 0.4999)
    assert rel.shown("separates_high_volume_players", 0.51)
    assert not rel.shown("does_not_separate_players", 0.99)
    assert not rel.shown("fit_failed", 0.99)


def test_level_two_uses_the_five_percent_quantile_of_the_game_bootstrap_between_variance() -> None:
    rng = np.random.default_rng(4)
    player, possession, game = structure(120, rng)
    lay = rel.make_layout(player, possession, game)
    effect = rng.normal(0, 0.5, lay.n_players)
    y = effect[lay.player] + rng.normal(size=len(player))
    draws = rel.game_draws(rng, 10, 200)
    result = rel.level_two(y, lay, "normal", draws)
    cells = rel.make_cells(y, lay)
    boot = rel.tau2_bootstrap(cells, "normal", draws)
    assert result["tau2_low"] == pytest.approx(np.quantile(boot, 0.05))
    assert result["tau2_low"] < np.median(boot)
    unit = rel.pooled_within(y, lay.player, lay.n_players)
    assert result["unit_variance"] == pytest.approx(unit)
    expected = result["tau2_low"] / (result["tau2_low"] + unit / lay.n)
    np.testing.assert_allclose(result["reliability_low"], expected)
    assert result["n_star_up"] == pytest.approx(unit / result["tau2_low"])
    shown_by_n = lay.n >= result["n_star_up"]
    np.testing.assert_array_equal(result["reliability_low"] >= 0.5, shown_by_n)


def test_level_two_on_binomial_data_reports_the_logit_scale_and_keeps_the_ratio() -> None:
    rng = np.random.default_rng(5)
    player, possession, game = structure(150, rng)
    lay = rel.make_layout(player, possession, game)
    probability = 1 / (1 + np.exp(-(-1.0 + rng.normal(0, 1.0, lay.n_players))))
    y = (rng.random(len(player)) < probability[lay.player]).astype(float)
    result = rel.level_two(y, lay, "binomial", rel.game_draws(rng, 10, 100))
    share = y.mean()
    assert result["unit_variance"] == pytest.approx(share * (1 - share))
    assert result["tau2_low"] == pytest.approx(result["tau2_low_data"] / (share * (1 - share)) ** 2)
    logit_scale = result["tau2_low"] / (result["tau2_low"] + 1 / (lay.n * share * (1 - share)))
    np.testing.assert_allclose(result["reliability_low"], logit_scale)


def test_a_game_drawn_twice_gives_its_players_twice_as_distinct_players() -> None:
    player = np.array([0, 0, 1, 1, 2, 2])
    possession = np.array(["a", "b", "c", "d", "e", "f"])
    game = np.array([0, 0, 0, 1, 1, 1])
    lay = rel.make_layout(player, possession, game)
    index, sample = rel.resample_catches(lay, np.array([0, 0]))
    assert len(index) == 6
    assert sample.n_players == 4
    assert sorted(sample.n.tolist()) == [1, 1, 2, 2]
    cells = rel.make_cells(np.arange(6, dtype=float), lay)
    chosen, key = rel.resampled_cells(cells, np.array([0, 0]))
    assert len(np.unique(key)) == 4


def test_a_two_game_player_stays_two_game_when_both_games_are_drawn() -> None:
    player = np.array([0, 0, 0, 0, 1, 1])
    possession = np.array(["a", "b", "c", "d", "e", "f"])
    game = np.array([0, 0, 1, 1, 0, 1])
    lay = rel.make_layout(player, possession, game)
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    _, sample = rel.resample_catches(lay, np.array([0, 1]))
    assert rel.two_game_reliability(y, sample)["players"] == 2
    _, sample = rel.resample_catches(lay, np.array([0, 0]))
    assert rel.two_game_reliability(y, sample)["players"] == 0


def test_null_calibration_counts_and_the_28_of_400_gate() -> None:
    assert calibration_threshold(400, 0.05) == 28
    records = [{"level1_false_pass": False, "level2_false_display": index < 27, "point_rule_display": True} for index in range(400)]
    assert rel.summarise_null(records, 28)["calibrated"]
    records[27]["level2_false_display"] = True
    summary = rel.summarise_null(records, 28)
    assert not summary["calibrated"]
    assert summary["note"] == "rule not calibrated for this metric"
    records = [{"level1_false_pass": index < 28, "level2_false_display": False, "point_rule_display": False} for index in range(400)]
    assert not rel.summarise_null(records, 28)["calibrated"]


def test_family_wise_counts_seeds_with_any_false_display() -> None:
    first = [{"level2_false_display": seed in (0, 1)} for seed in range(5)]
    second = [{"level2_false_display": seed in (1, 3)} for seed in range(5)]
    assert rel.family_wise({"a": first, "b": second})["any_false_display"] == 3


@pytest.mark.heavy
def test_level_two_false_display_under_no_player_effect_is_within_the_gate() -> None:
    rng = np.random.default_rng(6)
    player, possession, game = structure(199, rng)
    lay = rel.make_layout(player, possession, game)
    displays = 0
    for seed in range(400):
        local = np.random.default_rng([6, seed])
        y = local.normal(size=len(player))
        result = rel.null_seed(y, lay, "normal", local, 20, 199)
        displays += result["level2_false_display"]
    assert displays <= calibration_threshold(400, 0.05)


def test_held_out_errors_subtract_brown_oracle_term() -> None:
    rng = np.random.default_rng(7)
    player, possession, game = structure(100, rng)
    lay = rel.make_layout(player, possession, game)
    y = rng.normal(size=len(player))
    half = rel.possession_halves(lay, rng)
    result = rel.held_out_errors(y, lay, half, "normal")
    a, n_a = rel.group_means(y[half == 0], lay.player[half == 0], lay.n_players)
    b, n_b = rel.group_means(y[half == 1], lay.player[half == 1], lay.n_players)
    keep = lay.eligible & (n_a > 0) & (n_b > 0)
    oracle = np.sum(rel.pooled_within(y[half == 1], lay.player[half == 1], lay.n_players) / n_b[keep])
    naive = np.sum((a[keep] - b[keep]) ** 2)
    league = np.sum((y[half == 0].mean() - b[keep]) ** 2)
    assert result["tse_mean_over_naive"] == pytest.approx((league - oracle) / (naive - oracle))
    assert result["sspe_mean_over_naive"] == pytest.approx(league / naive)


def test_validation_reading_needs_both_of_browns_comparators() -> None:
    estimate = {"tse_eb_over_naive": 0.6}
    good = {"tse_eb_over_naive": [0.5, 0.9], "tse_eb_minus_mean_over_naive": [-0.1, 0.05]}
    assert rel.validation_reading(estimate, good)["validated"]
    worse_than_mean = {"tse_eb_over_naive": [0.5, 0.9], "tse_eb_minus_mean_over_naive": [0.01, 0.2]}
    assert rel.validation_reading(estimate, worse_than_mean)["sentence"].endswith("the league mean on held-out halves")
    not_below_one = {"tse_eb_over_naive": [0.5, 1.0], "tse_eb_minus_mean_over_naive": [-0.1, 0.0]}
    assert not rel.validation_reading(estimate, not_below_one)["validated"]


def test_morris_interval_is_wider_than_the_plug_in_interval() -> None:
    rng = np.random.default_rng(8)
    n = rng.integers(5, 40, 60).astype(float)
    means = rng.normal(0, 0.3, 60) + rng.normal(0, 1, 60) / np.sqrt(n)
    result = rel.morris_interval(means, n, 1.0)
    mu, tau2 = rel.eb_mm(means, 1 / n)
    shrink = (1 / n) / (1 / n + tau2)
    plug_in = 2 * rel.Z * np.sqrt((1 - shrink) / n)
    assert np.all(result["high"] - result["low"] >= plug_in - 1e-12)


def test_franks_discrimination_grows_with_the_player_effect_and_stays_below_one() -> None:
    rng = np.random.default_rng(9)
    player, possession, game = structure(150, rng)
    lay = rel.make_layout(player, possession, game)
    null = np.mean([rel.franks_discrimination(rng.normal(size=len(player)), lay, rng, 50) for _ in range(10)])
    effect = rng.normal(0, 2.0, lay.n_players)
    strong = rel.franks_discrimination(effect[lay.player] + rng.normal(size=len(player)), lay, rng, 50)
    assert null < strong < 1


def test_split_half_splits_by_possession_so_a_possession_effect_does_not_count_as_a_player_effect() -> None:
    rng = np.random.default_rng(10)
    player = np.repeat(np.arange(120), 16)
    possession = np.array([f"{p}|{k // 4}" for p, k in zip(player, np.tile(np.arange(16), 120), strict=True)])
    lay = rel.make_layout(player, possession, np.repeat(np.arange(10), 192))
    shared = rng.normal(size=lay.n_units)[lay.unit]
    by_possession = rel.split_half(shared, lay, rng, 20)["r_mean"]
    by_catch = rel.split_half(shared, lay, rng, 20, by="catch")["r_mean"]
    assert abs(by_possession) < 0.15
    assert by_catch > 0.3


def test_spearman_brown_is_applied_to_the_mean_correlation_not_averaged_over_splits(monkeypatch: pytest.MonkeyPatch) -> None:
    values = iter([0.0, 0.8])
    monkeypatch.setattr(rel, "half_correlation", lambda *_: next(values))
    player, possession, game = structure(30, np.random.default_rng(11))
    result = rel.split_half(np.zeros(len(player)), rel.make_layout(player, possession, game), np.random.default_rng(1), 2)
    assert result["r_mean"] == pytest.approx(0.4)
    assert result["estimate"] == pytest.approx(0.8 / 1.4)


def test_null_permutation_keeps_each_value_in_its_game() -> None:
    rng = np.random.default_rng(12)
    player = np.repeat(np.arange(100), 12)
    possession = np.array([f"{p}|{k // 2}" for p, k in zip(player, np.tile(np.arange(12), 100), strict=True)])
    game = player % 10
    lay = rel.make_layout(player, possession, game)
    y = 10.0 * game + rng.normal(size=len(player))
    result = rel.null_seed(y, lay, "normal", rng, 5, 20)
    assert result["split_half"] > 0.9
    assert result["level1_false_pass"]


def test_level_two_false_display_is_counted_on_reliability_low_not_on_the_point_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    player, possession, game = structure(30, np.random.default_rng(13))
    lay = rel.make_layout(player, possession, game)
    monkeypatch.setattr(
        rel,
        "level_two",
        lambda *_, **__: {"reliability_low": np.full(lay.n_players, 0.4), "reliability_point_eb": np.full(lay.n_players, 0.9)},
    )
    result = rel.null_seed(np.zeros(len(player)), lay, "normal", np.random.default_rng(1), 2, 3)
    assert not result["level2_false_display"]
    assert result["point_rule_display"]


def test_morris_interval_matches_equation_4_2_by_hand() -> None:
    means = np.array([0.2, -0.1, 0.5, 0.0, 0.3])
    n = np.array([4.0, 10.0, 8.0, 20.0, 5.0])
    result = rel.morris_interval(means, n, 1.0)
    v = 1.0 / n
    mu, tau2 = rel.eb_mm(means, v)
    b = v / (v + tau2)
    variance = v * (1 - (4 / 5) * b) + (2 / (5 - 1 - 2)) * b**2 * (means - mu) ** 2
    np.testing.assert_allclose(result["high"] - result["centre"], rel.Z * np.sqrt(variance))
