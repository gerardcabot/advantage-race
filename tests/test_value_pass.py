from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from advantage_race.race_model import LOG_SCALE
from advantage_race.race_simulation import gate_rule
from advantage_race.value_pass import (
    CHANCE,
    CONSTANT_LABEL,
    NOT_CALIBRATED,
    NULL_BY_EPISODE,
    POSSESSION,
    PV0,
    PV1,
    PV2,
    STATE_DEPENDENT,
    NullSimulationJob,
    PassFoldJob,
    calibration,
    category_codes,
    category_values,
    coefficients_per_category,
    design_matrix,
    fit_pass_model,
    fit_scaling,
    fitted_function,
    horizon_difference,
    merge_categories,
    null_simulation_job,
    null_summary,
    pass_comparisons,
    pass_fold_job,
    pass_statement,
    pass_value,
)


def small_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "episode_id": ["a", "b", "c", "d"],
            "gameId": [1, 1, 2, 2],
            "chanceId": ["c1", "c1", "c2", "c3"],
            "possessionId": ["p1", "p1", "p2", "p2"],
            "shot_clock": [20.0, 12.0, np.nan, 5.0],
            "chance_points_after_catch": [0.0, 0.0, 0.0, 3.0],
            "possession_points_after_catch": [2.0, 2.0, 3.0, 3.0],
            "next_gap": [4.0, np.nan, 6.0, 8.0],
            "next_hoop_distance": [20.0, np.nan, 10.0, 24.0],
            "next_missing": [False, True, False, False],
        }
    )


def synthetic_passes(episodes: int, seed: int, clock_effect: float = 0.0, gap_effect: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    clock = rng.uniform(1, 24, episodes)
    gap = rng.uniform(1, 15, episodes)
    hoop = rng.uniform(3, 28, episodes)
    z_clock = (clock - clock.mean()) / clock.std()
    z_gap = (np.log1p(gap) - np.log1p(gap).mean()) / np.log1p(gap).std()
    eta = np.column_stack([np.zeros(episodes), -0.3 + clock_effect * z_clock + gap_effect * z_gap, -1.0 + gap_effect * z_gap])
    probability = np.exp(eta) / np.exp(eta).sum(axis=1, keepdims=True)
    points = np.array([rng.choice([0.0, 2.0, 3.0], p=row) for row in probability])
    missing_clock = rng.random(episodes) < 0.06
    missing_next = rng.random(episodes) < 0.05
    return pd.DataFrame(
        {
            "episode_id": [f"e{index}" for index in range(episodes)],
            "gameId": rng.integers(0, 10, episodes),
            "shot_clock": np.where(missing_clock, np.nan, clock),
            "chance_points_after_catch": points,
            "possession_points_after_catch": points,
            "next_gap": np.where(missing_next, np.nan, gap),
            "next_hoop_distance": np.where(missing_next, np.nan, hoop),
            "next_missing": missing_next,
        }
    )


def test_the_pass_value_is_the_hand_computed_mean_on_each_horizon_and_names_its_variant() -> None:
    frame = small_frame()
    resamples = np.array([[0, 1], [0, 0], [1, 1]])
    possession = pass_value(frame, POSSESSION, [1, 2], resamples)
    chance = pass_value(frame, CHANCE, [1, 2], resamples)
    assert possession["estimate"] == pytest.approx(2.5) and chance["estimate"] == pytest.approx(0.75)
    assert possession["horizon"] == POSSESSION and chance["horizon"] == CHANCE
    assert possession["label"] == CONSTANT_LABEL and possession["causal"] is False and "ten games" in possession["population"]
    assert possession["resamples"] == pytest.approx([2.5, 2.0, 3.0])
    assert possession["distribution"] == {"2": 2, "3": 2}
    assert possession["leave_one_game_out"] == {"1": pytest.approx(3.0), "2": pytest.approx(2.0)}
    assert horizon_difference(frame, [1, 2], resamples)["estimate"] == pytest.approx(1.75)
    with pytest.raises(ValueError):
        pass_value(frame, "game", [1, 2], resamples)


def test_every_pass_episode_of_a_possession_gets_the_possessions_points_and_the_chance_variant_the_chances() -> None:
    frame = small_frame()
    assert frame.loc[frame["possessionId"] == "p2", "possession_points_after_catch"].tolist() == [3.0, 3.0]
    assert pass_value(frame[frame["possessionId"] == "p2"], CHANCE, [2], np.zeros((1, 1), dtype=int))["estimate"] == pytest.approx(1.5)
    last = frame[frame["episode_id"] == "d"]
    resamples = np.zeros((1, 1), dtype=int)
    assert pass_value(last, CHANCE, [2], resamples)["estimate"] == pass_value(last, POSSESSION, [2], resamples)["estimate"]


def test_rare_point_values_merge_downwards_and_the_lowest_merges_upwards() -> None:
    points = np.array([0.0] * 20 + [1.0] * 2 + [2.0] * 10 + [3.0] * 7 + [4.0] * 1 + [5.0] * 1)
    assert merge_categories(points, 6) == ((0.0, 1.0), (2.0,), (3.0, 4.0, 5.0))
    assert merge_categories(np.array([0.0] * 3 + [2.0] * 10 + [3.0] * 8), 6) == ((0.0, 2.0), (3.0,))
    assert merge_categories(np.array([0.0] * 9 + [2.0] * 9), 6) == ((0.0,), (2.0,))
    assert merge_categories(np.array([0.0] * 2 + [2.0] * 2), 6) == ((0.0, 2.0),)
    assert merge_categories(np.array([0.0] * 9 + [2.0] * 5 + [3.0] * 5), 6) == ((0.0,), (2.0, 3.0))
    assert coefficients_per_category(PV2) == 6 and coefficients_per_category(PV1) == 3 and coefficients_per_category(PV0) == 1


def test_a_merged_category_is_valued_at_the_mean_points_of_its_training_episodes() -> None:
    categories = ((0.0, 1.0), (2.0,), (3.0, 4.0))
    points = np.array([0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0])
    assert category_codes(points, categories).tolist() == [0, 0, 0, 1, 2, 2, 2]
    assert category_values(points, categories) == pytest.approx([1 / 3, 2.0, 11 / 3])


def test_missing_covariates_sit_at_the_training_mean_with_an_indicator_and_never_at_a_zero_gap() -> None:
    frame = small_frame()
    scaling = fit_scaling(frame)
    matrix = design_matrix(frame, PV2, scaling)
    assert matrix.shape == (4, 5)
    assert matrix[2, 0] == 0.0 and matrix[:, 1].tolist() == [0.0, 0.0, 1.0, 0.0]
    assert matrix[1, 2] == 0.0 and matrix[1, 3] == 0.0 and matrix[:, 4].tolist() == [0.0, 1.0, 0.0, 0.0]
    assert scaling.means["log1p_next_gap"] == pytest.approx(np.log1p([4.0, 6.0, 8.0]).mean())
    assert scaling.means["shot_clock"] == pytest.approx(np.mean([20.0, 12.0, 5.0]))
    assert matrix[0, 2] == pytest.approx((np.log1p(4.0) - scaling.means["log1p_next_gap"]) / scaling.scales["log1p_next_gap"])
    assert design_matrix(frame, PV0, scaling).shape == (4, 0) and design_matrix(frame, PV1, scaling).shape == (4, 2)


def test_the_intercept_only_model_reproduces_the_training_frequencies_up_to_its_prior() -> None:
    frame = synthetic_passes(900, 0)
    categories = merge_categories(frame["possession_points_after_catch"].to_numpy(), coefficients_per_category())
    fitted, _, shape, fit = fit_pass_model(frame, POSSESSION, PV0, categories)
    assert fit.converged and shape.n_fixed == 0 and len(shape.sizes) == 0
    shares = np.bincount(category_codes(frame["possession_points_after_catch"].to_numpy(), categories)) / len(frame)
    assert fitted.probabilities(frame.iloc[:1])[0] == pytest.approx(shares, abs=1e-4)
    assert fitted.expected_points(frame.iloc[:1])[0] == pytest.approx(frame["possession_points_after_catch"].mean(), abs=1e-3)
    assert LOG_SCALE == pytest.approx(5.10, abs=0.005)


def test_the_engine_recovers_a_planted_receiver_state_effect() -> None:
    frame = synthetic_passes(4000, 1, clock_effect=0.5, gap_effect=0.6)
    categories = ((0.0,), (2.0,), (3.0,))
    fitted, _, _, fit = fit_pass_model(frame, POSSESSION, PV2, categories)
    assert fit.converged
    assert fitted.coefficients[0, 1] == pytest.approx(0.5, abs=0.12)
    assert fitted.coefficients[0, 3] == pytest.approx(0.6, abs=0.12) and fitted.coefficients[1, 3] == pytest.approx(0.6, abs=0.15)
    function = fitted_function(frame, POSSESSION, categories)
    assert function["columns"][0] == "intercept" and len(function["coefficients"][0]) == 6 and function["horizon"] == POSSESSION


def test_the_fold_never_trains_on_its_game_and_the_gate_is_the_shared_rule() -> None:
    frame = synthetic_passes(1500, 2, clock_effect=0.8, gap_effect=0.8)
    categories = ((0.0,), (2.0,), (3.0,))
    folds = [pass_fold_job(PassFoldJob(frame, game, POSSESSION, categories)) for game in sorted(frame["gameId"].unique())]
    assert all(fold["train_episodes"] == int((frame["gameId"] != int(fold["game"])).sum()) for fold in folds)
    assert sum(len(fold["episode_ids"]) for fold in folds) == len(frame)
    comparisons = pass_comparisons(folds)
    differences = {fold["game"]: fold["models"][PV1]["elpd"] - fold["models"][PV0]["elpd"] for fold in folds}
    assert comparisons["PV1_vs_PV0"]["difference"] == pytest.approx(gate_rule(differences)["difference"])
    assert comparisons["PV1_vs_PV0"]["passed"] and comparisons["PV2_vs_PV1"]["passed"]
    statement = pass_statement(comparisons, {"PV1_vs_PV0": 0, "PV2_vs_PV1": 0}, 100)
    assert statement["sentence"] == STATE_DEPENDENT and statement["deliver_pv2"]
    blocked = pass_statement(comparisons, {"PV1_vs_PV0": 6, "PV2_vs_PV1": 0}, 100)
    assert blocked["outcome"] == NOT_CALIBRATED and blocked["sentence"] is None
    order = sorted(frame["gameId"].unique())
    resamples = np.random.default_rng(0).integers(0, len(order), (20, len(order)))
    line = calibration(folds, order, resamples)
    assert line["slope"] == pytest.approx(1.0, abs=0.35) and line["slope_interval"]["low"] < line["slope"] < line["slope_interval"]["high"]


def test_a_null_seed_reports_both_comparisons() -> None:
    frame = synthetic_passes(600, 3)
    categories = ((0.0,), (2.0,), (3.0,))
    item = null_simulation_job(NullSimulationJob(frame, POSSESSION, categories, np.random.SeedSequence(0), NULL_BY_EPISODE))
    assert set(item["passed"]) == {"PV1_vs_PV0", "PV2_vs_PV1"} and item["horizon"] == POSSESSION
    summary = null_summary([item])
    assert summary["seeds"] == 1 and set(summary["passes"]) == {"PV1_vs_PV0", "PV2_vs_PV1"}
