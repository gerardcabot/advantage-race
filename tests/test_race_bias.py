from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, t

from advantage_race.closing_model import COVERAGE
from advantage_race.closing_report import concatenate
from advantage_race.race_bias import (
    BISECTION_STEPS,
    ROOT_RTOL,
    ROOT_XTOL,
    WHITE_SECOND_DIFFERENCE,
    calibrate,
    error_rate_change_variance,
    innovations,
    lag_one_correlation,
    perturbed_rows,
    positions,
    second_difference_variance,
    shift_summary,
    structure_disagreement,
    structure_process,
    unit_process,
)
from advantage_race.race_data import person_period, position_rows, rate_change_variance
from tests.race_fixtures import synthetic_games

STEP_S = 0.1
FAMILY = 1 - COVERAGE


def bonferroni_z(comparisons: int) -> float:
    return float(norm.ppf(1 - FAMILY / (2 * comparisons)))


@pytest.fixture(scope="module")
def geometry() -> tuple[pd.DataFrame, pd.DataFrame]:
    episodes, panel = concatenate(synthetic_games(2, 40, 5))
    rows = person_period(episodes, panel)
    return rows, position_rows(panel, rows)


def far_defender_pairs(distances: np.ndarray, sigma: float) -> pd.DataFrame:
    n = len(distances)
    zeros = np.zeros(n)
    return pd.DataFrame(
        {
            "episode_id": [f"c{index:05d}" for index in range(n)],
            "row": 0,
            "defenderId": 1,
            "closest": True,
            "receiver_x": zeros,
            "receiver_y": zeros,
            "receiver_vx": zeros,
            "receiver_vy": zeros,
            "receiver_sigma": sigma,
            "defender_x": distances,
            "defender_y": zeros,
            "defender_vx": zeros,
            "defender_vy": zeros,
            "defender_sigma": sigma,
        }
    )


def test_the_production_perturbation_and_paired_shift_reproduce_the_classical_attenuation_factor() -> None:
    n_catches, replicates, sigma = 5000, 200, 0.5
    distances = 1000.0 + np.random.default_rng(0).normal(0.0, 1.5, n_catches)
    pairs = far_defender_pairs(distances, sigma)
    data = positions(pairs)
    rows = pairs[["episode_id", "row"]].assign(gap=distances, approach_speed=0.0, defender_part=0.0, receiver_part=0.0, defenderId=1)
    slope = 2.0
    unperturbed = np.empty(replicates)
    perturbed = np.empty(replicates)
    for replicate in range(replicates):
        rng = np.random.default_rng([1, replicate])
        response = slope * distances + rng.normal(size=n_catches)
        process = structure_process("offset", 0.0, data, innovations(data, replicate))
        noisy = perturbed_rows(rows, data, process, STEP_S).set_index("episode_id").loc[rows["episode_id"], "gap"].to_numpy()
        unperturbed[replicate] = np.polyfit(distances, response, 1)[0]
        perturbed[replicate] = np.polyfit(noisy, response, 1)[0]
    error_variance = 2 * sigma**2
    attenuation = np.var(distances) / (np.var(distances) + error_variance)
    shift = shift_summary(unperturbed, perturbed)
    assert shift["replicates"] == replicates
    assert abs(shift["mean_shift"] - slope * (attenuation - 1)) <= bonferroni_z(1) * shift["mc_se"]


def test_each_players_error_contributes_the_same_second_difference_variance() -> None:
    sigma = np.array([0.2, 0.4, 0.8])
    roughness = 0.01
    draws = 20000
    noise = np.random.default_rng(3).normal(size=(draws, len(sigma), 4))
    structures = ("ornstein_uhlenbeck", "squared_exponential")
    z = bonferroni_z(len(structures) * len(sigma))
    for structure in structures:
        correlation = lag_one_correlation(structure, roughness, sigma)
        assert np.all((correlation > 0) & (correlation < 1))
        process = unit_process(structure, correlation, noise, np.full(len(sigma), 4))
        second = (process[..., 2] - 2 * process[..., 1] + process[..., 0]) * sigma[None, :]
        variance = second.var(axis=0, ddof=1)
        se = roughness * np.sqrt(2 / (draws - 1))
        assert np.all(np.abs(variance - roughness) <= z * se), (structure, variance)


def test_the_squared_exponential_inversion_brackets_its_root_at_the_bisection_resolution() -> None:
    sigma = np.array([0.1, 0.3, 0.6, 2.0])
    roughness = 0.02
    correlation = lag_one_correlation("squared_exponential", roughness, sigma)
    target = np.minimum(roughness / sigma**2, WHITE_SECOND_DIFFERENCE)
    step = 2.0**-BISECTION_STEPS
    assert np.all(second_difference_variance("squared_exponential", correlation - step) >= target)
    assert np.all(second_difference_variance("squared_exponential", correlation + step) <= target)


def test_a_player_whose_sigma_cannot_reach_the_roughness_gets_white_error() -> None:
    correlation = lag_one_correlation("ornstein_uhlenbeck", 1.0, np.array([0.01, 0.0]))
    assert np.allclose(correlation, 0.0)
    assert np.all(lag_one_correlation("offset", 1.0, np.array([0.3])) == 1.0)
    assert np.all(lag_one_correlation("ornstein_uhlenbeck", 0.0, np.array([0.3])) == 1.0)


def test_a_zero_perturbation_reproduces_the_observed_rows(geometry: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    rows, pairs = geometry
    data = positions(pairs)
    still = perturbed_rows(rows, data, np.zeros((2, data.n_series, data.length)), STEP_S).sort_values(["episode_id", "row"])
    original = rows.sort_values(["episode_id", "row"])
    assert np.allclose(still["gap"].to_numpy(), original["gap"].to_numpy())
    assert np.allclose(still["approach_speed"].to_numpy(), original["approach_speed"].to_numpy(), equal_nan=True)
    assert (still["defenderId"].to_numpy() == original["defenderId"].to_numpy()).all()


def test_calibration_returns_a_perturbation_with_the_target_rate_change_variance(geometry: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    rows, pairs = geometry
    data = positions(pairs)
    target = rate_change_variance(rows)
    fresh_seeds = 8
    for structure in ("ornstein_uhlenbeck", "squared_exponential"):
        roughness = calibrate(structure, data, target, STEP_S)
        tolerance = 2 * (ROOT_XTOL + ROOT_RTOL * roughness)

        def excess(value: float, name: str = structure) -> float:
            return error_rate_change_variance(data, structure_process(name, value, data, innovations(data, 0)), STEP_S) - target

        assert excess(max(roughness - tolerance, 0.0)) <= 0 <= excess(roughness + tolerance)
        fresh = np.array(
            [
                error_rate_change_variance(data, structure_process(structure, roughness, data, innovations(data, seed)), STEP_S)
                for seed in range(1, fresh_seeds + 1)
            ]
        )
        bound = t.ppf(1 - FAMILY / 2, fresh_seeds - 1) * fresh.std(ddof=1) * np.sqrt(1 + 1 / fresh_seeds)
        assert abs(fresh.mean() - target) <= bound


def test_the_offset_needs_no_calibration_and_is_constant_within_a_catch(geometry: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    _, pairs = geometry
    data = positions(pairs)
    assert calibrate("offset", data, 1.0, STEP_S) == 0.0
    process = structure_process("offset", 0.0, data, innovations(data, 0))
    assert np.all(process == process[..., :1])


def test_a_misspecified_error_structure_is_reported_as_a_disagreement(geometry: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    rows, pairs = geometry
    data = positions(pairs)
    base = rate_change_variance(rows)
    roughness = {"offset": 0.0, "squared_exponential": calibrate("squared_exponential", data, base, STEP_S)}
    shifts = {}
    for structure, value in roughness.items():
        values = []
        for seed in range(10):
            process = structure_process(structure, value, data, innovations(data, seed))
            values.append(rate_change_variance(perturbed_rows(rows, data, process, STEP_S)))
        shifts[structure] = shift_summary(np.full(10, base), np.array(values))
    flagged = structure_disagreement(shifts)
    assert flagged and flagged[0]["structures"] == ["offset", "squared_exponential"]
    same = structure_disagreement({"first": shifts["offset"], "second": shifts["offset"]})
    assert same == []
