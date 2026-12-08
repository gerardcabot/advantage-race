from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from advantage_race import cli, value_data, value_frozen, value_markdown, value_outputs, value_pass, value_report, value_shots
from advantage_race.closing_model import SamplerSettings
from advantage_race.value_numeric import expit
from advantage_race.value_report import GATHER, RELEASE, ValueConfig, prepare
from advantage_race.value_synthetic import synthetic_value_data
from tests.value_fixtures import planted_cells

SETTINGS = SamplerSettings(chains=1, warmup=30, draws=30, seed=0, target_accept=0.8, max_draws=30, max_target_accept=0.95)
CONFIG = ValueConfig(
    SETTINGS,
    2,
    4,
    simulation_seeds=2,
    nuts_seeds=1,
    bootstrap_resamples=6,
    bias_replicates=2,
    block_imputations=2,
    map_refit_resamples=2,
    coverage_resamples=3,
)


def frozen_frame(seed: int, n: int = 900, games: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    gap = rng.gamma(3.0, 1.5, n)
    hoop = rng.uniform(2.0, 26.0, n)
    three = hoop > 22.0
    probability = expit(-1.0 - 0.3 * np.log(hoop) + 0.2 * three + 0.4 * np.minimum(gap, 4.0))
    return pd.DataFrame(
        {
            "id": [f"s{index}" for index in range(n)],
            "gameId": rng.integers(0, games, n),
            "gap": gap,
            "hoop_distance": hoop,
            "three": three,
            "outcome": (rng.random(n) < probability).astype(float),
        }
    )


def positions_for(frame: pd.DataFrame, seed: int, sigma: float = 0.5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for shot in frame.itertuples():
        rows.append({"id": shot.id, "role": "shooter", "x": 0.0, "y": 0.0, "sigma": sigma})
        angles = rng.uniform(0, 2 * np.pi, 5)
        radii = np.r_[shot.gap, shot.gap + rng.uniform(0.5, 10.0, 4)]
        rows.extend(
            {"id": shot.id, "role": "defender", "x": r * np.cos(a), "y": r * np.sin(a), "sigma": sigma}
            for r, a in zip(radii, angles, strict=True)
        )
    return pd.DataFrame(rows)


def test_held_out_frozen_predictions_never_use_the_held_out_game_and_reproduce_the_fold_scores() -> None:
    frame = frozen_frame(0)
    first = value_frozen.held_out_job(frame)
    assert set(first["predictions"]) == {"M0", "M1"}
    assert set(first["predictions"]["M1"]) == set(frame["id"])
    flipped = frame.assign(outcome=np.where(frame["gameId"] == 2, 1.0 - frame["outcome"], frame["outcome"]))
    second = value_frozen.held_out_job(flipped)
    held = frame.loc[frame["gameId"] == 2, "id"]
    for model in ("M0", "M1"):
        assert [second["predictions"][model][key] for key in held] == pytest.approx([first["predictions"][model][key] for key in held])
    scores = {}
    for model in ("M0", "M1"):
        probability = frame["id"].map(first["predictions"][model]).to_numpy(dtype=float)
        terms = np.where(frame["outcome"] > 0, np.log(probability), np.log1p(-probability))
        scores[model] = pd.Series(terms).groupby(frame["gameId"].to_numpy()).sum()
    expected = value_frozen.estimate(frame.drop(columns=["id"]))["comparisons"]["M1_minus_M0"]["per_game"]
    assert (scores["M1"] - scores["M0"]).to_numpy() == pytest.approx([expected[game] for game in sorted(expected)])


def test_a_zero_error_reproduces_the_gap_and_the_hoop_distance_and_the_same_noise_moves_both() -> None:
    frame = frozen_frame(1, n=40)
    positions = positions_for(frame, 1).assign(hoop_x=3.0, hoop_y=4.0)
    same = value_shots.perturbed_positions(positions, np.random.default_rng(0), scale=0.0)
    assert value_shots.closest_gap(same).reindex(frame["id"]).to_numpy() == pytest.approx(frame["gap"].to_numpy())
    assert value_shots.shooter_hoop_distance(same).to_numpy() == pytest.approx(5.0)
    moved = value_shots.perturbed_positions(positions, np.random.default_rng(0))
    assert not np.allclose(value_shots.shooter_hoop_distance(moved).to_numpy(), 5.0)
    again = value_shots.perturbed_gap(positions, np.random.default_rng(0))
    assert value_shots.closest_gap(moved).to_numpy() == pytest.approx(again.to_numpy())


def panel_rows(episode: str, frame: int, receiver: tuple[float, float], defenders: list[tuple[float, float]]) -> list[dict[str, object]]:
    rows = []
    for index, (x, y) in enumerate(defenders):
        distance = float(np.hypot(x - receiver[0], y - receiver[1])) if np.isfinite(x) else np.nan
        rows.append(
            {
                "episode_id": episode,
                "covariate_frame": frame,
                "receiver_x": receiver[0],
                "receiver_y": receiver[1],
                "receiver_sigma": 0.3,
                "defenderId": index,
                "defender_x": x,
                "defender_y": y,
                "defender_sigma": 0.4,
                "distance": distance,
            }
        )
    return rows


def test_keyframe_positions_take_the_six_players_of_the_asked_frame_only() -> None:
    panel = pd.DataFrame(
        panel_rows("e1", 10, (0.0, 0.0), [(3.0, 0.0), (0.0, 5.0), (np.nan, np.nan)])
        + panel_rows("e1", 12, (1.0, 0.0), [(2.0, 0.0), (1.0, 6.0), (9.0, 9.0)])
        + panel_rows("e2", 10, (5.0, 5.0), [(5.0, 6.5), (0.0, 0.0), (8.0, 8.0)])
    )
    keys = pd.DataFrame({"id": ["a", "b"], "episode_id": ["e1", "e2"], "covariate_frame": [12, 10]})
    positions = value_data.keyframe_positions(panel, keys)
    assert set(positions.columns) == {"id", "role", "x", "y", "sigma"}
    assert positions.groupby("id")["role"].apply(lambda roles: sorted(roles)).to_dict() == {
        "a": ["defender"] * 3 + ["shooter"],
        "b": ["defender"] * 3 + ["shooter"],
    }
    assert value_shots.closest_gap(positions).to_dict() == pytest.approx({"a": 1.0, "b": 1.5})
    dropped = value_data.keyframe_positions(panel, keys.assign(covariate_frame=[10, 10]))
    assert int(((dropped["id"] == "a") & (dropped["role"] == "defender")).sum()) == 2
    assert set(positions.loc[positions["role"] == "shooter", "sigma"]) == {0.3}
    assert set(positions.loc[positions["role"] == "defender", "sigma"]) == {0.4}


def test_pass_positions_carry_the_hoop_of_the_game_and_reproduce_both_receiver_covariates() -> None:
    panel = pd.DataFrame(
        panel_rows("n1", 4, (3.0, 4.0), [(3.0, 6.0), (10.0, 10.0)])
        + panel_rows("n1", 6, (0.0, 0.0), [(0.0, 1.0), (10.0, 10.0)])
        + panel_rows("n2", 9, (6.0, 8.0), [(6.0, 8.5), (0.0, 0.0)])
    )
    passes = pd.DataFrame(
        {"episode_id": ["p1", "p2", "p3"], "gameId": [1, 2, 1], "next_episode_id": ["n1", "n2", None], "next_missing": [False, False, True]}
    )
    positions = value_data.pass_positions(passes, panel, {1: (0.0, 0.0), 2: (6.0, 0.0)})
    assert set(positions["id"]) == {"p1", "p2"}
    assert value_shots.closest_gap(positions).to_dict() == pytest.approx({"p1": 2.0, "p2": 0.5})
    assert value_shots.shooter_hoop_distance(positions).to_dict() == pytest.approx({"p1": 5.0, "p2": 8.0})


def test_the_synthetic_positions_reproduce_the_gather_gap_and_the_receiver_state_of_the_next_catch() -> None:
    data, _ = synthetic_value_data(3, shots=200, drives=100, passes=120, games=3, players=12)
    shots = data.population
    gather = shots[shots["gather_gap"].notna()]
    recomputed = value_shots.closest_gap(data.gather_positions)
    assert recomputed.reindex(gather["id"]).to_numpy() == pytest.approx(gather["gather_gap"].to_numpy())
    passes = data.passes[~data.passes["next_missing"]]
    assert value_shots.closest_gap(data.pass_positions).reindex(passes["episode_id"]).to_numpy() == pytest.approx(
        passes["next_gap"].to_numpy()
    )
    assert value_shots.shooter_hoop_distance(data.pass_positions).reindex(passes["episode_id"]).to_numpy() == pytest.approx(
        passes["next_hoop_distance"].to_numpy()
    )


def shot_frame(seed: int, n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hoop = rng.uniform(2.0, 26.0, n)
    return pd.DataFrame(
        {
            "id": [f"s{index}" for index in range(n)],
            "gameId": rng.integers(0, 3, n),
            "shooterId": rng.integers(1, 6, n),
            "gap": rng.gamma(3.0, 1.5, n) + 0.2,
            "hoop_distance": hoop,
            "three": hoop > 22.0,
            "dribblesBefore": rng.integers(0, 3, n).astype(float),
            "family": rng.choice(["layup", "jumper", "post"], n),
            "outcome": rng.random(n) < 0.45,
        }
    )


def test_the_average_value_slope_is_the_mean_over_the_shots_of_the_derivative_of_the_field_goal_value() -> None:
    frame = shot_frame(4)
    spec = value_shots.V1
    scaling = value_shots.fit_scaling(frame, spec, None)
    coefficients = {name: 0.0 for name in value_shots.fixed_names(spec)}
    coefficients.update({"alpha": -0.3, "log_hoop": -0.2, "three": 0.1, "dribbled": -0.15, "phi_two": 0.3, "phi_three": 0.5})
    result = value_shots.average_value_slope(frame, spec, scaling, coefficients)
    step = 1e-5

    def values(shift: float) -> np.ndarray:
        columns = value_shots.shot_columns(frame.assign(gap=frame["gap"] + shift), spec, scaling)
        eta = sum(coefficients[name] * column for name, column in columns.items())
        return np.where(frame["three"], 3.0, 2.0) * expit(eta)

    numeric = (values(step) - values(-step)) / (2 * step)
    three = frame["three"].to_numpy(dtype=bool)
    assert float(result["three"]) == pytest.approx(numeric[three].mean(), rel=1e-5)
    assert float(result["two"]) == pytest.approx(numeric[~three].mean(), rel=1e-5)
    draws = {name: np.array([value, value]) for name, value in coefficients.items()}
    assert value_shots.average_value_slope(frame, spec, scaling, draws)["three"] == pytest.approx([result["three"]] * 2)


def test_the_frozen_bias_job_reproduces_the_fit_at_zero_error_and_reports_both_fits() -> None:
    frame = frozen_frame(5, n=500, games=4)
    full = value_frozen.profile(frame)
    exact = value_report._frozen_bias_job(frame, positions_for(frame, 5, sigma=0.0), full.fit.coefficients.tolist(), full.maximiser, 3)
    assert exact["moved_shots"] == len(frame) and exact["perturbed"]["at_end"] == exact["unperturbed"]["at_end"]
    for name in ("maximiser", "gamma"):
        assert exact["perturbed"][name] == pytest.approx(exact["unperturbed"][name])
    noisy = value_report._frozen_bias_job(frame, positions_for(frame, 5, sigma=1.5), full.fit.coefficients.tolist(), full.maximiser, 3)
    assert noisy["unperturbed"] == exact["unperturbed"]
    assert set(noisy["perturbed"]) == {"maximiser", "gamma", "at_end"}
    assert json.loads(json.dumps(noisy))["seed"] == 3


def test_the_mapping_bias_job_serves_the_gather_frame_with_the_gather_positions() -> None:
    data, episodes = synthetic_value_data(6, shots=400, drives=100, passes=100, games=4, players=16)
    inputs = prepare(data, episodes, CONFIG)
    frame = value_report.mapping_bias_frame(inputs, GATHER)
    still = data.gather_positions.assign(sigma=0.0)
    exact = value_report._mapping_bias_job(frame, still, 1)
    for name in ("delta", "slope", "intercept"):
        assert exact["perturbed"][name] == pytest.approx(exact["unperturbed"][name])
    assert exact["perturbed"]["mapping"]["mean_contested"] == pytest.approx(exact["unperturbed"]["mapping"]["mean_contested"])
    assert exact["moved_shots"] == len(frame)
    noisy = value_report._mapping_bias_job(frame, data.gather_positions.assign(sigma=2.0), 1)
    assert noisy["perturbed"]["delta"] != noisy["unperturbed"]["delta"]
    assert len(value_report.mapping_bias_frame(inputs, RELEASE)) == len(inputs.frames[RELEASE])


def test_the_pass_bias_job_reproduces_the_fit_at_zero_error_and_scores_both_gates() -> None:
    data, _ = synthetic_value_data(7, shots=200, drives=100, passes=400, games=4, players=16)
    passes = data.passes
    categories = value_report.pass_categories(passes, value_pass.POSSESSION)
    exact = value_report._pass_bias_job(passes, data.pass_positions.assign(sigma=0.0), value_pass.POSSESSION, categories, 2)
    for name in ("log1p_next_gap", "log_next_hoop_distance"):
        assert exact["perturbed"]["coefficients"][name] == pytest.approx(exact["unperturbed"]["coefficients"][name], abs=1e-6)
    assert exact["perturbed"]["difference"] == pytest.approx(exact["unperturbed"]["difference"], abs=1e-6)
    noisy = value_report._pass_bias_job(passes, data.pass_positions.assign(sigma=2.0), value_pass.POSSESSION, categories, 2)
    assert set(noisy["unperturbed"]["coefficients"]) == {"log1p_next_gap", "log_next_hoop_distance"}
    assert noisy["perturbed"]["coefficients"] != noisy["unperturbed"]["coefficients"]
    assert noisy["moved_passes"] == int((~passes["next_missing"]).sum())
    assert json.loads(json.dumps(noisy))["horizon"] == value_pass.POSSESSION


def test_the_bias_section_summarises_every_application_and_names_the_ones_not_run() -> None:
    def pair(first: float, second: float) -> dict[str, object]:
        return {
            "unperturbed": {"delta": first, "slope": first, "converged": True},
            "perturbed": {"delta": second, "slope": second, "converged": True},
        }

    results = {
        ("map", "bias", "mapping", RELEASE, 0): pair(1.0, 0.8),
        ("map", "bias", "mapping", RELEASE, 1): pair(1.0, 0.6),
        ("map", "bias", "mapping", GATHER, 0): pair(2.0, 1.0),
        ("map", "bias", "mapping", GATHER, 1): pair(2.0, 2.0),
    }
    section = value_report.bias_section(results, {"exists": False})
    assert "not run" in value_report.bias_section(results, None)["M2"]["reason"]
    assert section["mapping"][RELEASE]["delta"]["mean"] == pytest.approx(-0.3)
    assert section["mapping"][GATHER]["delta"]["mean"] == pytest.approx(-0.5)
    assert section["M2"]["applied"] is False and "G*_ACB" in section["M2"]["reason"]
    assert section["PV2"] == {}


def test_plateau_coverage_is_measured_only_when_the_plateau_exists() -> None:
    data, episodes = synthetic_value_data(8, shots=300, drives=100, passes=100, games=4, players=14)
    run = value_report.Run(Path("unused"), data, CONFIG, prepare(data, episodes, CONFIG))
    truth = value_shots.map_job(run.inputs.shots, "B0", run.inputs.aggregates)
    truths = {("map", "truth", "B0", "all"): truth}
    assert value_report.frozen_followups(run, {("map", "frozen", "all"): {"exists": False}}, truths) == {}
    pending = value_report.frozen_followups(run, {("map", "frozen", "all"): {"exists": True}}, truths)
    assert len(pending) == CONFIG.simulation_seeds * 3
    label, (function, arguments, _, _) = next(iter(pending.items()))
    assert label[:3] == ("map", "frozen", "coverage")
    result = function(*arguments)
    low, high = result["interval"]
    assert result["resamples"] == CONFIG.coverage_resamples
    assert result["covered"] == (low <= result["plateau"] <= high)
    assert function(*arguments)["interval"] == result["interval"]
    summary = value_report.coverage_summary({label: result})
    assert summary[f"{result['plateau']:g}"]["seeds"] == 1
    assert value_report.coverage_summary({}) is None


def test_the_covariate_adjusted_contrast_subtracts_the_fitted_coefficients_times_the_ten_game_differences() -> None:
    shots = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d", "e"],
            "three": [True, True, True, True, False],
            "box": [True, True, True, True, True],
            "contested": [True, True, False, False, False],
            "dribblesBefore": [1.0, 1.0, 0.0, 1.0, 0.0],
            "hoop_distance": [24.0, 24.0, 23.0, 25.0, 5.0],
            "gap": [2.0, 3.0, 6.0, 7.0, 1.0],
            "family": ["jumper"] * 5,
        }
    )
    scaling = value_shots.Scaling({"log_hoop": (3.0, 0.5), "gap": (1.0, 1.0)}, {"dribbled": 0.5}, {}, 0.0, (), ())
    item = {
        "coefficients": {"dribbled": {"mean": -0.4}, "log_hoop": {"mean": -0.2}},
        "scaling": value_shots.scaling_payload(scaling),
        "spec": "V1",
    }
    result = value_report.covariate_adjusted_contrast(shots, 0.3, item)
    hoop = (np.log(np.array([23.0, 25.0])).mean() - np.log(24.0)) / 0.5
    assert result["differences"]["dribbled"] == pytest.approx(0.5 - 1.0)
    assert result["differences"]["log_hoop"] == pytest.approx(hoop)
    assert result["estimate"] == pytest.approx(0.3 - (-0.4 * -0.5) - (-0.2 * hoop))
    assert result["shots"] == 4


def test_companion_folds_are_fitted_without_the_players_of_the_fold() -> None:
    cells = planted_cells(30, 0.3, 0)
    held = value_data.player_folds(cells.index)
    for between in (True, False):
        result = value_report._companion_job(cells, SETTINGS, between, 3)
        assert result["fold"] == 3 and result["training_players"] == int((held != 3).sum())
        assert result["held_out_players"] == int((held == 3).sum())
        assert {"mean", "low", "high"} <= set(result["delta"]) and "player_effects" not in result
    varying = value_report._contrast_job(cells, SETTINGS, 3, True)
    assert varying["fold"] == 3 and "omega" in varying and "difference" not in varying


def step_8_summary() -> dict[str, object]:
    frame = shot_frame(9, n=80)
    made = value_shots.V1
    fouled = value_shots.F1
    scaling = value_shots.fit_scaling(frame, made, None)
    foul_scaling = value_shots.fit_scaling(frame.assign(fouled=frame.index % 7 == 0), fouled, None)
    names = list(value_shots.fixed_names(made))
    foul_names = list(value_shots.fixed_names(fouled))
    values = {"alpha": -0.2, "log_hoop": -0.3, "phi_two": 0.2, "phi_three": 0.4, "dribbled": -0.1}
    foul_values = {"alpha": -2.0, "phi": -0.3}
    shooters = [int(player) for player in scaling.shooters]
    return {
        "frame": frame,
        "label": {"player_effects": None},
        "drive": {"players": {}, "end_types": {"shares": {}, "draws_files": {}}},
        "tracking": {
            "form_passed_on": "V1",
            "outcome": "not detected by the tracking-only rule",
            "twos_label": "low power",
            "shooter_effects": {
                "shooter_two": {"player_id": shooters, "mean": [0.1 * index for index in range(len(shooters))], "low": [], "high": []},
                "shooter_three": {"player_id": shooters, "mean": [-0.1 * index for index in range(len(shooters))], "low": [], "high": []},
            },
            "free_throw_model": {
                "league": {"mean": 0.75},
                "per_player": {"player_id": shooters[:-1], "mean": [0.6 + 0.05 * index for index in range(len(shooters) - 1)]},
            },
            "free_throw_constants": {
                "two": {"attempts_per_fouled_shot": 1.8, "m_ft": 1.3},
                "three": {"attempts_per_fouled_shot": 2.9, "m_ft": 2.2},
            },
            "draws": {
                "V1": {
                    "names": names,
                    "fixed_draws": [[values.get(name, 0.0) for name in names]] * 2,
                    "scaling": value_shots.scaling_payload(scaling),
                    "spec": "V1",
                },
                "F1": {
                    "names": foul_names,
                    "fixed_draws": [[foul_values.get(name, 0.0) for name in foul_names]] * 2,
                    "scaling": value_shots.scaling_payload(foul_scaling),
                    "spec": "F1",
                },
            },
            "curve_context": {
                "two": {"gaps": [1.0, 3.0, 6.0], "hoop_distance": 8.0, "dribbled": 0.4},
                "three": {"gaps": [2.0, 5.0, 9.0], "hoop_distance": 24.0, "dribbled": 0.2},
            },
        },
        "continuation": {
            "cells": {
                "two": {"miss": {"rho": 0.3}, "made": {"rho": 0.0}},
                "three": {"miss": {"rho": 0.35}, "made": {"rho": None}},
            },
            "rho_population": "episode shots",
        },
        "horizon": "possession",
    }


def test_per_shooter_curves_use_the_shooters_effect_and_his_free_throw_probability() -> None:
    summary = step_8_summary()
    curves = value_outputs.step_8(summary)["shooter_curves"]
    tracking = summary["tracking"]
    shooters = tracking["shooter_effects"]["shooter_three"]["player_id"]
    assert curves["player_id"] == shooters and curves["causal"] is False and curves["horizon"] == "possession"
    assert curves["three"]["gaps"] == [2.0, 5.0, 9.0]
    last = len(shooters) - 1
    assert curves["free_throw_probability"]["source"][last] == "league"
    assert curves["free_throw_probability"]["value"][last] == pytest.approx(0.75)
    assert curves["free_throw_probability"]["value"][1] == pytest.approx(0.65)
    output = value_outputs.shot_value_output(summary)
    reference = value_outputs.shot_value(output, [2.0, 5.0, 9.0], 24.0, True, 0.2, None, -0.1, "possession")
    assert curves["three"]["p_made"][1] == pytest.approx(np.asarray(reference["p_made"]).tolist())
    assert curves["three"]["v_fg"][1] == pytest.approx(np.asarray(reference["v_fg"]).tolist())
    fouled = np.asarray(reference["p_fouled"])
    expected = np.asarray(reference["v_fg"]) + fouled * 2.9 * 0.65
    assert curves["three"]["v_pts"][1] == pytest.approx(expected.tolist())
    assert curves["three"]["m_ft"][1] == pytest.approx(2.9 * 0.65)
    later = (1 - np.asarray(reference["p_made"])) * 0.35
    assert curves["three"]["v_h"][1] == pytest.approx((expected + later).tolist())
    assert len(curves["two"]["v_h"]) == len(shooters) and len(curves["two"]["v_h"][0]) == 3


def test_the_simulated_bias_of_the_value_slope_is_summarised_beside_the_slopes() -> None:
    items = [
        {
            "converged": True,
            "phi_per_log_unit": {"phi_two": 0.1, "phi_three": 0.2},
            "true_phi_per_log_unit": {"phi_two": 0.1, "phi_three": 0.1},
            "dv_dd": {"two": 0.01 + shift, "three": 0.02},
            "true_dv_dd": {"two": 0.01, "three": 0.02},
        }
        for shift in (0.0, 0.002)
    ]
    summary = value_report.tracking_summary(items)
    assert summary["bias_dv_dd"]["two"]["mean"] == pytest.approx(0.001)
    assert summary["bias_dv_dd"]["three"]["mean"] == pytest.approx(0.0)
    without = value_report.tracking_summary([{key: value for key, value in item.items() if "dv_dd" not in key} for item in items])
    assert "bias_dv_dd" not in without


@pytest.mark.heavy
def test_the_simulation_and_bias_jobs_report_the_value_slope() -> None:
    data, episodes = synthetic_value_data(10, shots=600, drives=100, passes=100, games=4, players=20)
    inputs = prepare(data, episodes, replace(CONFIG, bias_replicates=1))
    truth = value_shots.truth_from_map(
        value_shots.map_job(inputs.shots, "B0", inputs.aggregates), value_shots.V1, {"phi_two": 0.4, "phi_three": 0.6}
    )
    result = value_shots.simulation_job(inputs.shots, inputs.aggregates, truth, 1, gate=False)
    assert set(result["dv_dd"]) == set(result["true_dv_dd"]) == {"two", "three"} and result["true_dv_dd"]["three"] > 0
    bias = value_shots.bias_job(value_shots.select(inputs.shots, "all", value_shots.V1), inputs.positions, inputs.aggregates, truth, 2)
    assert set(bias["perturbed"]["dv_dd"]) == {"two", "three"}
    coverage = value_shots.coverage_job(
        inputs.shots, inputs.aggregates, value_shots.with_plateau(truth, 4.0, {"two": 0.08, "three": 0.1}), 3, 2
    )
    assert coverage["plateau"] == 4.0 and len(coverage["interval"]) == 2


def test_the_delivered_continuation_factor_is_the_analytic_one_and_the_weighted_estimate_lies_inside_its_interval() -> None:
    data, episodes = synthetic_value_data(11, shots=400, drives=100, passes=100, games=4, players=16)
    run = value_report.Run(Path("unused"), data, CONFIG, prepare(data, episodes, CONFIG))
    section = value_report.continuation_section(run)
    miss = float(section["cells"]["three"]["miss"]["rho"])
    made = float(section["cells"]["three"]["made"]["rho"])
    assert 0 < miss < 3
    assert section["factor"] == pytest.approx((3.0 - miss + made) / 3.0)
    assert section["factor_r0"] == pytest.approx((3.0 - miss) / 3.0)
    rho = value_report.Rho(0.24, 0.02)
    weighted = np.linspace(0.05, 0.07, 9)
    draws = pd.DataFrame({"three_miss": np.full(9, 0.24), "three_made": np.full(9, 0.02)})
    result = value_report.weighted_points(0.06, weighted, rho, draws)
    assert result["delta_pts_h"]["estimate"] == pytest.approx(0.06 * (3.0 - 0.24 + 0.02) / 3.0)
    assert result["delta_pts_h"]["low"] < result["delta_pts_h"]["estimate"] < result["delta_pts_h"]["high"]
    assert result["delta_pts"]["low"] < result["delta_pts"]["estimate"] < result["delta_pts"]["high"]


def test_the_reference_made_share_counts_every_shot_event_with_fouled_misses_as_misses() -> None:
    shots = pd.DataFrame(
        {
            "three": [True, True, True, True, False, False],
            "outcome": [True, False, False, False, True, False],
            "fouled": [False, False, True, True, False, True],
            "box": [True, True, False, False, True, False],
            "reason": ["ok", "ok", "ok", "shooter_untracked_or_no_direction", "ok", "ok"],
        }
    )
    assert value_report.made_shares(shots) == {"three": 0.25, "two": 0.5}
    data, episodes = synthetic_value_data(12, shots=300, drives=100, passes=100, games=3, players=12)
    events = data.shots.copy()
    events.loc[events.index[:40], "reason"] = "shooter_untracked_or_no_direction"
    inputs = prepare(replace(data, shots=events), episodes, CONFIG)
    assert inputs.made_share["three"] == pytest.approx(float(events.loc[events["three"], "outcome"].mean()))


def minimal_summary(synthetic: str | None) -> dict[str, object]:
    return {
        "version": 1,
        "code": "step6digest00000",
        "race_code": "9953e02215df5af3",
        "closing_code": "26b1783202052bdf",
        "config": {"stages": ["truths"]},
        "preregistered_counts": False,
        "horizon": "possession",
        "synthetic": synthetic,
        "data": {"shot_events": 3, "season_threes": {"attempts": 7}, "dropped_players": {"three": {}}, "total_rows": {}},
        "benchmark": {"quantity": "league points per direct pick as handler", "value": 0.9, "picks": 10, "label": "selected on outcome"},
        "simulations": {},
        "preregistered": {"counts": False, "real_data_tasks_written_before_the_simulations_were_frozen": True, "holds": False},
    }


def test_a_synthetic_run_is_marked_everywhere_and_cannot_replace_real_results(tmp_path: Path) -> None:
    data, _ = synthetic_value_data(4, shots=120, drives=60, passes=60, games=3, players=10)
    assert data.synthetic == "synthetic-4"
    real, generated = minimal_summary(None), minimal_summary("synthetic-4")
    assert value_markdown.SYNTHETIC_MARK in value_markdown.results_markdown(generated).splitlines()[2]
    assert value_markdown.SYNTHETIC_MARK not in value_markdown.results_markdown(real)
    assert value_outputs.outputs(generated)["benchmark"]["synthetic"] == "synthetic-4"
    assert value_outputs.outputs(real)["benchmark"]["synthetic"] is None
    files = {}
    for name, summary in (("real", real), ("generated", generated)):
        files[name] = tmp_path / f"{name}.json"
        files[name].write_text(json.dumps(summary))
    results = tmp_path / "value_results.md"
    common = ["--cache-dir", str(tmp_path / "cache")]
    assert cli.main(["value", "--from-summary", str(files["real"]), "--results-file", str(results), *common]) == 0
    official = results.read_text()
    real_outputs = tmp_path / "cache" / "value" / "outputs"
    assert (real_outputs / "benchmark.json").is_file()
    with pytest.raises(SystemExit):
        cli.main(["value", "--from-summary", str(files["generated"]), "--results-file", str(results), *common])
    assert results.read_text() == official
    with pytest.raises(SystemExit):
        cli.main(["value", "--from-summary", str(files["generated"]), "--outputs-dir", str(real_outputs), *common])
    assert json.loads((real_outputs / "benchmark.json").read_text())["synthetic"] is None
    other = tmp_path / "synthetic_results.md"
    assert cli.main(["value", "--from-summary", str(files["generated"]), "--results-file", str(other), *common]) == 0
    assert value_markdown.SYNTHETIC_MARK in other.read_text()
    written = tmp_path / "cache" / "value" / "outputs_synthetic-4" / "benchmark.json"
    assert json.loads(written.read_text())["synthetic"] == "synthetic-4"
    assert json.loads((real_outputs / "benchmark.json").read_text())["synthetic"] is None
    assert cli.main(["value", "--from-summary", str(files["generated"]), "--results-file", str(other), *common]) == 0


def test_the_shot_value_function_averages_over_the_posterior_draws_and_not_at_their_mean() -> None:
    summary = step_8_summary()
    draws = summary["tracking"]["draws"]
    names = draws["V1"]["names"]
    first = draws["V1"]["fixed_draws"][0]
    draws["V1"]["fixed_draws"] = [first, [value + (3.0 if name == "alpha" else 0.0) for name, value in zip(names, first, strict=True)]]
    output = value_outputs.shot_value_output(summary)
    result = value_outputs.shot_value(output, [2.0, 5.0, 9.0], 24.0, True, 0.2, None, 0.0, "possession")
    per_draw = []
    for row in draws["V1"]["fixed_draws"]:
        single = {**output, "draws": {**output["draws"], "V1": {**draws["V1"], "fixed_draws": [row]}}}
        per_draw.append(value_outputs.shot_value(single, [2.0, 5.0, 9.0], 24.0, True, 0.2, None, 0.0, "possession"))
    for key in ("p_made", "v_fg", "v_pts", "v_h", "dv_fg_dd"):
        expected = (np.asarray(per_draw[0][key]) + np.asarray(per_draw[1][key])) / 2
        assert np.asarray(result[key]) == pytest.approx(expected), key
        assert np.asarray(result[key]).shape == (3,)
    at_the_mean = {
        **output,
        "draws": {**output["draws"], "V1": {**draws["V1"], "fixed_draws": [np.mean(draws["V1"]["fixed_draws"], axis=0).tolist()]}},
    }
    plug_in = value_outputs.shot_value(at_the_mean, [2.0, 5.0, 9.0], 24.0, True, 0.2, None, 0.0, "possession")
    assert np.abs(np.asarray(plug_in["p_made"]) - np.asarray(result["p_made"])).min() > 0.01
