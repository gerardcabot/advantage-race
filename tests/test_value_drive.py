from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from advantage_race import value_drive
from advantage_race.closing_model import SamplerSettings
from advantage_race.race_simulation import gate_rule
from advantage_race.value_data import drive_table, drive_totals
from advantage_race.value_drive import (
    CHANCE,
    CONFIRMED,
    INCONCLUSIVE_CALIBRATION,
    INCONCLUSIVE_CONVERGENCE,
    NOT_CONFIRMED,
    NOT_DISTINGUISHABLE,
    POSSESSION,
    RateDraws,
    RateJob,
    SimulationJob,
    continuation,
    drive_value_draws,
    fit_rate_map,
    fold_comparison,
    held_out_scores,
    league_ratios,
    map_refit_check,
    origin_differences,
    player_rates,
    player_table,
    posterior_mean_rate,
    proportional_value_draws,
    rate_job,
    ratio_resamples,
    reference_tau,
    season_folds,
    season_rule_outcome,
    season_rule_sentence,
    simulation_job,
    ten_game_check,
    ten_game_predictions,
    theta_draws,
)

SETTINGS = SamplerSettings(
    chains=2, warmup=300, draws=300, seed=0, target_accept=0.9, max_draws=4000, max_target_accept=0.99, chain_method="sequential"
)


def synthetic_cells(players: int, tau: float, seed: int, alpha: float = -1.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = rng.integers(5, 250, players)
    rate = 1 / (1 + np.exp(-(alpha + tau * rng.standard_normal(players))))
    s = rng.binomial(n, rate)
    fouls = rng.binomial(n, 0.12)
    return pd.DataFrame(
        {
            "n": n,
            "s": s,
            "fouls": fouls,
            "points": 2 * s + rng.binomial(s, 0.2),
            "ft_mades": rng.binomial(2 * fouls, 0.7),
            "closeout": rng.binomial(n, 0.18),
            "pick": rng.binomial(n, 0.45),
            "turnover": rng.binomial(n, 0.04),
            "kickout": rng.binomial(n, 0.28),
            "season_points": 2 * s,
            "season_drives": n,
        },
        index=pd.Index(np.arange(1000, 1000 + players), name="player_id"),
    )


def chances_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "gameId": [1, 1, 1],
            "id": ["a", "b", "c"],
            "possessionId": ["p", "p", "q"],
            "startFrame": [10, 20, 30],
            "ptsScored": [0, 2, 3],
            "transition": [False, False, False],
        }
    )


def drives_frame(tags: list[object]) -> pd.DataFrame:
    count = len(tags)
    return pd.DataFrame(
        {
            "gameId": [1] * count,
            "chanceId": (["a", "b", "c"] * count)[:count],
            "possessionId": (["p", "p", "q"] * count)[:count],
            "touchId": list(range(count)),
            "ballhandlerId": [7] * count,
            "category": (["closeout", "pick", "iso"] * count)[:count],
            "endType": ["kickout"] * count,
            "bhrOutcomes": tags,
        }
    )


def free_throws_frame() -> pd.DataFrame:
    return pd.DataFrame({"gameId": [1], "chanceId": ["b"], "shooterId": [7], "outcome": [True], "shotId": [None], "possessionId": ["p"]})


def test_only_made_baskets_and_converted_assists_are_scoring_drives_and_each_sensitivity_uses_one_definition() -> None:
    tags: list[object] = [["FGM"], ["FGM", "FGM3"], ["AST2"], ["AST3"], ["AST"], ["ASTF"], ["AST0"], ["FOUL"], ["FOUL", "FOU_O"], None]
    drives = drive_table(drives_frame(tags), chances_frame(), free_throws_frame())
    assert drives["scoring_primary"].tolist() == [True, True, True, True, False, False, False, False, False, False]
    assert drives["scoring_s1"].sum() == 5 and drives["scoring_s2"].sum() == 6
    assert drives["field_points"].tolist() == [2, 3, 2, 3, 0, 0, 0, 0, 0, 0]
    assert drives["fouled"].tolist() == [False] * 7 + [True, False, False]
    season = pd.DataFrame(
        {
            "total_drives": [30],
            "made_baskets": [8],
            "assists": [4],
            "fouls": [5],
            "points": [30],
            "ft_mades_in_drive": [6],
            "category_closeout_count": [9],
            "category_pick_count": [10],
            "end_type_turnover_count": [1],
            "end_type_kickout_count": [7],
            "games_played": [20],
        },
        index=pd.Index([7], name="player_id"),
    )
    for definition, scoring in (("primary", 4), ("s1", 5), ("s2", 6)):
        cells = drive_totals(season, drives, definition).cells
        assert cells.loc[7, "s"] == 12 - scoring and cells.loc[7, "n"] == 20
        assert int(drives[f"scoring_{definition}"].sum()) == scoring
        assert (cells["s"] <= cells["n"]).all()


def test_a_drive_takes_its_chance_points_from_the_provider_and_the_later_chances_only_on_the_possession_horizon() -> None:
    drives = drive_table(drives_frame([["FOUL"], ["FGM"], ["AST3"]]), chances_frame(), free_throws_frame())
    assert drives["chance_points"].tolist() == [0.0, 2.0, 3.0]
    assert drives["possession_points"].tolist() == [2.0, 2.0, 3.0]
    assert drives["direct_points"].tolist() == [0, 3, 3]
    order = [1]
    resamples = np.zeros((4, 1), dtype=int)
    on_possession = continuation(drives, POSSESSION, order, resamples)
    on_chance = continuation(drives, CHANCE, order, resamples)
    assert on_possession["estimate"] == pytest.approx((2 - 1 + 0) / 3) and on_possession["horizon"] == POSSESSION
    assert on_chance["estimate"] == pytest.approx((0 - 1 + 0) / 3) and on_chance["horizon"] == CHANCE
    last = drives.iloc[[2]]
    assert continuation(last, POSSESSION, order, resamples)["estimate"] == continuation(last, CHANCE, order, resamples)["estimate"]
    with pytest.raises(ValueError):
        continuation(drives, "game", order, resamples)


def test_league_ratios_divide_net_numerators_by_net_denominators_in_the_same_resample() -> None:
    cells = synthetic_cells(40, 0.3, 0)
    ratios = league_ratios(cells)
    assert ratios["w"] == pytest.approx(cells["points"].sum() / cells["s"].sum())
    assert ratios["f"] == pytest.approx(cells["ft_mades"].sum() / cells["n"].sum())
    assert ratios["g"] == pytest.approx(cells["ft_mades"].sum() / cells["fouls"].sum())
    assert ratios["q"] == pytest.approx(cells["s"].sum() / cells["n"].sum())
    identity = np.arange(40)[None, :]
    resampled = ratio_resamples(cells, np.vstack([identity, identity[:, ::-1]]))
    for name, value in ratios.items():
        assert resampled[name] == pytest.approx([value, value])
    twice = ratio_resamples(cells, np.zeros((1, 40), dtype=int))
    assert twice["q"][0] == pytest.approx(cells["s"].iloc[0] / cells["n"].iloc[0])


def test_the_reference_heterogeneity_is_the_half_signal_point_of_the_median_player() -> None:
    cells = pd.DataFrame({"n": [35] * 1000, "s": [0] * 721 + [35] * 279, "fouls": 1, "points": 1, "ft_mades": 1})
    assert reference_tau(cells) == pytest.approx(np.sqrt(0.279 * 0.721 / 35) / (0.279 * 0.721))
    assert reference_tau(cells) == pytest.approx(0.377, abs=5e-4)
    assert value_drive.tau_grid() == (value_drive.REFERENCE_TAU, value_drive.REFERENCE_TAU / 2)


def test_the_laplace_engine_recovers_a_planted_heterogeneity_and_reports_none_when_there_is_none() -> None:
    cells = synthetic_cells(400, 0.4, 1)
    fit = fit_rate_map(cells["n"].to_numpy(), cells["s"].to_numpy())
    assert fit.converged and fit.tau == pytest.approx(0.4, abs=0.08) and fit.alpha == pytest.approx(-1.0, abs=0.08)
    flat = synthetic_cells(400, 0.0, 2)
    assert fit_rate_map(flat["n"].to_numpy(), flat["s"].to_numpy()).tau < 0.1


def test_the_posterior_mean_rate_shrinks_towards_the_league_by_the_number_of_drives() -> None:
    n = np.array([4.0, 400.0])
    s = np.array([4.0, 400.0])
    rate = posterior_mean_rate(-1.0, 0.3, n, s)
    league = 1 / (1 + np.exp(1.0))
    assert league < rate[0] < rate[1] < 1.0
    assert posterior_mean_rate(-1.0, 0.0, n, s) == pytest.approx([league, league])


def test_with_no_heterogeneity_every_theta_is_the_league_value_and_the_drive_value_adds_one_constant() -> None:
    cells = synthetic_cells(6, 0.0, 3)
    players = tuple(int(player) for player in cells.index[:5])
    draws = RateDraws(players, np.full(8, -1.0), np.zeros(8), np.zeros((8, 0)), np.zeros((8, 5)), np.zeros((5, 0)))
    ratios = {name: np.full(3, value) for name, value in league_ratios(cells).items()}
    pair_players = np.array([0, 1, 2, 0, 1, 2, 0, 1])
    pair_games = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    c = np.array([0.2, 0.3])
    rate = player_rates(draws, list(cells.index), np.random.default_rng(0))
    theta = theta_draws(rate, ratios, pair_players)
    league = ratios["w"][0] / (1 + np.exp(1.0)) + ratios["f"][0]
    assert theta == pytest.approx(np.full((8, 6), league))
    value = drive_value_draws(theta, c, pair_games)
    assert (value - theta) == pytest.approx(np.tile(c[pair_games][:, None], (1, 6)))
    table = player_table(cells, draws, ratios, c, pair_players, pair_games, POSSESSION, np.random.default_rng(0))
    assert table["causal"] is False and table["origin_adjusted"] is False and table["horizon"] == POSSESSION
    assert "outside the ten games" in table["population"]
    assert table["players"][5]["league_posterior"] is True and table["players"][0]["league_posterior"] is False
    assert table["players"][0]["shrinkage"] == 0.0


def test_draw_k_uses_one_posterior_draw_and_one_pair_of_resamples() -> None:
    rate = np.array([[0.2, 0.4], [0.3, 0.5]])
    ratios = {"w": np.array([2.0, 3.0]), "f": np.array([0.1, 0.2]), "q": np.array([0.25, 0.5])}
    theta = theta_draws(rate, ratios, np.array([1, 0]))
    assert theta == pytest.approx(np.array([[0.2 * 3 + 0.2, 0.4 * 3 + 0.2], [0.3 * 2 + 0.1, 0.5 * 2 + 0.1]]))
    c = np.array([0.5, 1.0])
    proportional = proportional_value_draws(theta, rate, c, ratios, np.array([1, 0]), np.array([0, 1]))
    assert proportional[0, 0] == pytest.approx(theta[0, 0] + 0.5 * (1 - 0.2) / (1 - 0.5))
    assert proportional[1, 1] == pytest.approx(theta[1, 1] + 1.0 * (1 - 0.5) / (1 - 0.25))


def test_a_player_without_drives_gets_the_league_posterior() -> None:
    draws = RateDraws((1,), np.full(4000, -1.0), np.full(4000, 0.5), np.zeros((4000, 0)), np.full((4000, 1), 0.7), np.zeros((1, 0)))
    rate = player_rates(draws, [1, 2], np.random.default_rng(0))
    assert rate[:, 0] == pytest.approx(1 / (1 + np.exp(0.3)))
    logits = np.log(rate[:, 1] / (1 - rate[:, 1]))
    assert logits.mean() == pytest.approx(-1.0, abs=0.03) and logits.std() == pytest.approx(0.5, abs=0.03)


def test_the_fold_score_integrates_the_held_out_players_effect_over_the_population() -> None:
    n = np.array([10.0, 50.0])
    s = np.array([3.0, 20.0])
    alpha = np.array([-0.8, -0.6])
    flat = held_out_scores(alpha, np.zeros(2), np.zeros((2, 2)), n, s)
    from scipy.stats import binom

    by_draw = np.stack([binom.logpmf(s, n, 1 / (1 + np.exp(-value))) for value in alpha])
    assert flat == pytest.approx(np.log(np.exp(by_draw).mean(axis=0)))
    grid = np.linspace(-6, 6, 20001)
    weights = np.exp(-0.5 * (grid / 0.5) ** 2)
    weights /= weights.sum()
    brute = np.log([(binom.pmf(s[k], n[k], 1 / (1 + np.exp(-(-0.8 + grid)))) * weights).sum() for k in range(2)])
    assert held_out_scores(np.array([-0.8]), np.array([0.5]), np.zeros((1, 2)), n, s) == pytest.approx(brute, abs=1e-6)


def test_player_folds_are_deterministic_and_leave_out_players_without_drives() -> None:
    cells = synthetic_cells(25, 0.2, 4)
    cells.iloc[3, cells.columns.get_loc("n")] = 0
    folds = season_folds(cells)
    assert cells.index[3] not in folds.index and len(folds) == 24
    assert folds.tolist() == [rank % 10 for rank in range(24)]


def test_the_season_rule_uses_the_shared_gate_and_keeps_its_own_outcome_words() -> None:
    passed = {"passed": True}
    model = [{"fold": fold, "elpd": 1.0 + fold, "diagnostics": passed} for fold in range(10)]
    reference = [{"fold": fold, "elpd": 0.0, "diagnostics": passed} for fold in range(10)]
    comparison = fold_comparison(model, reference)
    expected = gate_rule({fold: 1.0 + fold for fold in range(10)})
    assert comparison["difference"] == expected["difference"] and comparison["passed"] == expected["passed"] and comparison["converged"]
    assert season_rule_outcome(False, 0, 100, True) == INCONCLUSIVE_CONVERGENCE
    assert season_rule_outcome(True, 6, 100, True) == INCONCLUSIVE_CALIBRATION
    assert season_rule_outcome(True, 5, 100, True) == CONFIRMED
    assert season_rule_outcome(True, 5, 100, False) == NOT_CONFIRMED
    assert season_rule_sentence(NOT_CONFIRMED) == NOT_DISTINGUISHABLE and season_rule_sentence(CONFIRMED) is None


def test_the_ten_game_check_scores_every_drive_under_the_three_predictors() -> None:
    cells = synthetic_cells(5, 0.0, 5)
    players = tuple(int(player) for player in cells.index)
    draws = RateDraws(players, np.full(4, -1.0), np.zeros(4), np.zeros((4, 0)), np.zeros((4, 5)), np.zeros((5, 0)))
    drives = pd.DataFrame(
        {
            "gameId": [1, 1, 2, 2],
            "ballhandlerId": [players[0], players[1], players[0], 99999],
            "scoring_primary": [True, False, False, True],
        }
    )
    predictions = ten_game_predictions(drives, cells, draws, "primary", np.random.default_rng(0))
    league = cells["s"].sum() / cells["n"].sum()
    assert predictions["league"].tolist() == pytest.approx([league] * 4)
    assert predictions["unshrunk"].iloc[0] == pytest.approx(cells["s"].iloc[0] / cells["n"].iloc[0])
    assert predictions["unshrunk"].iloc[3] == pytest.approx(league)
    assert predictions["posterior"].tolist() == pytest.approx([1 / (1 + np.exp(1.0))] * 4)
    check = ten_game_check(predictions)
    assert check["drives"] == 4 and set(check["log_score_gate"]["per_game"]) == {"1", "2"}
    assert check["outcome"] in (CONFIRMED, NOT_CONFIRMED)


def test_the_closeout_difference_is_a_difference_of_group_means_with_leave_one_game_out_values() -> None:
    drives = pd.DataFrame(
        {
            "gameId": [1, 1, 2, 2, 3, 3],
            "closeout_origin": [True, False, True, False, True, False],
            "scoring_primary": [True, False, False, False, True, True],
            "possession_points": [3.0, 0.0, 2.0, 1.0, 0.0, 2.0],
            "chance_points": [3.0, 0.0, 0.0, 1.0, 0.0, 2.0],
        }
    )
    resamples = np.array([[0, 1, 2], [0, 0, 0]])
    result = origin_differences(drives, POSSESSION, [1, 2, 3], resamples, np.array([True, True, False, False, False, False]))
    points = result["closeout_origin"]["possession_points"]
    assert points["estimate"] == pytest.approx(5 / 3 - 1.0) and points["in_group"] == 3
    assert points["leave_one_game_out"]["1"] == pytest.approx(1.0 - 1.5)
    assert result["catch_episode"]["scoring_share"]["estimate"] == pytest.approx(0.5 - 0.5)
    assert result["sensitivity_band_for_step_7"]["group"] == "closeout_origin" and result["horizon"] == POSSESSION
    assert "chance_points" in origin_differences(drives, CHANCE, [1, 2, 3], resamples, None)["closeout_origin"]


def test_the_refit_check_never_calls_nuts_and_reports_both_widths(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*arguments: object, **options: object) -> None:
        raise AssertionError("no NUTS fit inside a bootstrap")

    monkeypatch.setattr(value_drive, "fit_nuts", forbidden)
    cells = synthetic_cells(30, 0.3, 6)
    rng = np.random.default_rng(0)
    resamples = rng.integers(0, 30, (5, 30))
    primary = rng.normal(0.6, 0.05, (50, 30))
    check = map_refit_check(cells, resamples, rng, primary, primary[:, 0])
    assert check["resamples"] == 5 and len(check["players_at_drive_quantiles"]) == 3
    assert all(row["joint_width"] > 0 and row["primary_width"] > 0 for row in check["players_at_drive_quantiles"])
    assert set(check["joint_intervals_reported"]) == {str(player) for player in check["players_with_wider_joint_interval"]}


def test_a_null_simulation_seed_reports_both_rules_and_the_normal_comparison() -> None:
    cells = synthetic_cells(60, 0.0, 7)
    rng = np.random.default_rng(0)
    drivers = rng.choice(cells.index.to_numpy(), 80)
    games = rng.integers(0, 10, 80)
    item = simulation_job(SimulationJob("null", cells, drivers, games, -1.0, 0.0, np.random.SeedSequence(0)))
    assert item["true_tau"] == 0.0 and item["rank_correlation"] is None
    assert isinstance(item["season_rule_passed"], bool) and isinstance(item["ten_game_rule_passed"], bool)
    assert set(item["rmse"]) == {"binomial_all", "normal_all", "binomial_lowest_quarter_of_drives", "normal_lowest_quarter_of_drives"}
    summary = value_drive.simulation_summary([item])
    assert summary["seeds"] == 1 and summary["season_rule_passes"] in (0, 1)


def test_the_between_player_coefficient_does_not_see_a_within_player_origin_effect() -> None:
    cells = synthetic_cells(300, 0.2, 8)
    covariates = pd.DataFrame({"closeout_share": cells["closeout"] / cells["n"]}, index=cells.index)
    within = [
        value_drive.origin_simulation_job(
            value_drive.OriginSimulationJob("within_player", cells, covariates, -1.0, 0.2, 0.4, np.random.SeedSequence(seed))
        )["gamma_closeout_share"]
        for seed in range(6)
    ]
    between = [
        value_drive.origin_simulation_job(
            value_drive.OriginSimulationJob("between_players", cells, covariates, -1.0, 0.2, 0.4, np.random.SeedSequence(seed))
        )["gamma_closeout_share"]
        for seed in range(6)
    ]
    assert abs(float(np.mean(within))) < 0.1 and float(np.mean(between)) == pytest.approx(0.4, abs=0.1)


@pytest.mark.heavy
def test_nuts_recovers_a_planted_heterogeneity_and_scores_a_held_out_fold() -> None:
    cells = synthetic_cells(150, 0.4, 9)
    full = rate_job(RateJob("DV1", cells, "s", True, SETTINGS))
    assert full["diagnostics"]["passed"]
    assert full["tau"]["low"] < 0.4 < full["tau"]["high"] and full["alpha"]["low"] < -1.0 < full["alpha"]["high"]
    fold = rate_job(RateJob("DV1", cells, "s", True, SETTINGS, fold=0))
    pooled = rate_job(RateJob("DV0", cells, "s", False, SETTINGS, fold=0))
    held_out = season_folds(cells)
    assert set(fold["held_out"]) == {str(player) for player in held_out.index[held_out == 0]}
    assert fold["players"] == int((held_out != 0).sum()) and fold["elpd"] > pooled["elpd"]
