from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as t_distribution

from advantage_race import (
    cli,
    value_continuation,
    value_data,
    value_drive,
    value_frozen,
    value_label,
    value_mapping,
    value_outputs,
    value_pass,
    value_report,
    value_shots,
)
from advantage_race.closing_model import SamplerSettings
from advantage_race.closing_report import SMALL_ELPD_DIFFERENCE
from advantage_race.episodes import Tracks
from advantage_race.geometry import pair_geometry
from advantage_race.race_simulation import gate_rule
from advantage_race.value_report import ValueConfig, prepare
from advantage_race.value_synthetic import synthetic_value_data
from tests.value_fixtures import planted_cells


def fouled_threes() -> pd.DataFrame:
    rows = []
    for game in (1, 2, 3):
        for index in range(4):
            rows.append(
                {
                    "id": f"g{game}s{index}",
                    "gameId": game,
                    "three": True,
                    "box": True,
                    "contested": bool(index % 2),
                    "gap": 3.0 + index,
                    "gather_gap": 4.0 + index if index else np.nan,
                    "fouled": index == 0,
                    "ft_attempts": 3 if index == 0 else 0,
                    "ft_made": game if index == 0 else 0,
                }
            )
    return pd.DataFrame(rows)


def test_the_leave_one_game_out_free_throw_constant_never_uses_the_left_out_game() -> None:
    shots = fouled_threes()
    held_out = {str(key): 0.9 for key in shots["id"]}
    training = {game: {str(key): 0.1 * game for key in shots.loc[shots["gameId"] != game, "id"]} for game in (1, 2, 3)}
    folds = value_report.free_throw_constant_folds(shots, training)
    for game in (1, 2, 3):
        others = shots[shots["gameId"] != game]
        m_ft = value_shots.free_throw_constants(others)["three"]["m_ft"]
        assert m_ft == pytest.approx(others.loc[others["fouled"], "ft_made"].mean())
        assert folds["release"][str(game)] == pytest.approx(0.1 * game * m_ft)
        assert folds["gather"][str(game)] == pytest.approx(0.1 * game * m_ft)
    table = shots[["id", "gameId", "three", "box", "contested", "gap", "gather_gap"]].copy()
    table["v_fg"] = 1.0
    table["v_pts"] = 1.0 + np.array([held_out[key] for key in table["id"]])
    summary = {
        "predictions": {column: table[column].tolist() for column in table.columns},
        "tracking": {"free_throw_constant_leave_one_game_out": folds},
    }
    summary["predictions"]["gather_gap"] = [None if pd.isna(value) else value for value in summary["predictions"]["gather_gap"]]
    release = value_outputs.free_throw_constant(summary, "release")
    assert release["threes"] == 12 and release["value"] == pytest.approx(0.9)
    assert release["leave_one_game_out"] == folds["release"]
    gather = value_outputs.free_throw_constant(summary, "gather")
    assert gather["threes"] == 9 and gather["leave_one_game_out"] == folds["gather"]


def test_a_fold_fit_can_return_the_predictions_of_its_training_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, list[str]] = {}

    def recorded(test: pd.DataFrame, *arguments: object) -> dict[str, object]:
        seen.setdefault("frames", []).append(sorted(test["gameId"].unique().tolist()))
        return {"predictions": {str(key): 0.5 for key in test["id"]}, "elpd": 0.0, "brier": 0.0, "n": len(test), "unseen_shooters": 0}

    frame = fouled_threes()
    train, test = value_shots.split(frame, 2)
    monkeypatch.setattr(value_shots, "held_out", recorded)
    result = value_shots.fold_predictions(train, test, value_shots.F1, None, np.zeros((1, 1)), {}, 0, training=True)
    assert set(result["training_predictions"]) == set(train["id"]) and set(result["predictions"]) == set(test["id"])
    assert seen["frames"] == [[2], [1, 3]]
    assert "training_predictions" not in value_shots.fold_predictions(train, test, value_shots.F1, None, np.zeros((1, 1)), {}, 0)


def curve_frame(seed: int, n: int = 80) -> pd.DataFrame:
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
            "fouled": rng.random(n) < 0.15,
        }
    )


def curve_inputs() -> dict[str, object]:
    frame = curve_frame(3)
    made, fouled = value_shots.V1, value_shots.F1
    scaling = value_shots.scaling_payload(value_shots.fit_scaling(frame, made, None))
    foul_scaling = value_shots.scaling_payload(value_shots.fit_scaling(frame, fouled, None))
    names, foul_names = list(value_shots.fixed_names(made)), list(value_shots.fixed_names(fouled))
    base = {"alpha": -0.2, "log_hoop": -0.3, "phi_two": 0.2, "phi_three": 0.4, "dribbled": -0.1}
    foul_base = {"alpha": -2.0, "phi": -0.3}
    full = {
        "V1": {"names": names, "fixed_draws": [[base.get(name, 0.0) for name in names]] * 3, "scaling": scaling, "spec": "V1"},
        "F1": {
            "names": foul_names,
            "fixed_draws": [[foul_base.get(name, 0.0) for name in foul_names]] * 3,
            "scaling": foul_scaling,
            "spec": "F1",
        },
    }
    constants = {"two": {"m_ft": 1.3}, "three": {"m_ft": 2.2}}
    bootstrap = []
    for index, shift in enumerate((-0.2, 0.0, 0.1, 0.3, 0.5)):
        bootstrap.append(
            {
                "free_throws": {"two": {"m_ft": 1.3}, "three": {"m_ft": 2.0 + 0.1 * index}},
                "fits": {
                    "V1": {
                        "converged": index != 2,
                        "coefficients": {name: base.get(name, 0.0) + (shift if name == "phi_three" else 0.0) for name in names},
                        "scaling": scaling,
                        "spec": "V1",
                    },
                    "F1": {
                        "converged": True,
                        "coefficients": {name: foul_base.get(name, 0.0) for name in foul_names},
                        "scaling": foul_scaling,
                        "spec": "F1",
                    },
                },
            }
        )
    rho_draws = pd.DataFrame(
        {
            "three_miss": [0.1, 0.2, 9.0, 0.4, 0.5],
            "three_made": [0.0, np.nan, 9.0, 0.02, 0.0],
            "two_miss": [0.3] * 5,
            "two_made": [0.0] * 5,
        }
    )
    cells = {"two": {"miss": {"rho": 0.3}, "made": {"rho": 0.0}}, "three": {"miss": {"rho": 0.35}, "made": {"rho": 0.01}}}
    context = {
        "two": {"gaps": [1.0, 3.0, 6.0], "hoop_distance": 8.0, "dribbled": 0.4, "family": "layup"},
        "three": {"gaps": [2.0, 5.0, 9.0], "hoop_distance": 24.0, "dribbled": 0.2, "family": "jumper"},
    }
    return {"context": context, "full": full, "constants": constants, "cells": cells, "bootstrap": bootstrap, "rho_draws": rho_draws}


def test_the_tracking_curves_carry_per_game_bootstrap_intervals_with_the_continuation_of_the_same_resample() -> None:
    inputs = curve_inputs()
    curves = value_report.tracking_curves(**inputs)
    assert curves["resamples"] == 5 and curves["failed"] == 1 and curves["causal"] is False
    three = curves["three"]
    assert three["gaps"] == [2.0, 5.0, 9.0]
    full = inputs["full"]
    spec, foul_spec = value_shots.V1, value_shots.F1
    scaling, foul_scaling = (value_shots.scaling_from(full[name]["scaling"]) for name in ("V1", "F1"))

    def one(made: dict[str, float], fouled: dict[str, float], m_ft: float, miss: float, scored: float) -> dict[str, np.ndarray]:
        value = value_shots.shot_value(
            spec,
            scaling,
            made,
            np.array([2.0, 5.0, 9.0]),
            24.0,
            True,
            0.2,
            ["jumper"] * 3,
            0.0,
            (foul_spec, foul_scaling, fouled),
            {
                "two": 1.3,
                "three": m_ft,
            },
        )
        slope = value["dv_fg_dd"] / 3.0
        return {
            "v_fg": value["v_fg"],
            "v_pts": value["v_pts"],
            "v_h": value["v_pts"] + (1 - value["p_made"]) * miss + value["p_made"] * scored,
            "dv_fg_dd": value["dv_fg_dd"],
            "dv_h_dd": value["dv_pts_dd"] + (scored - miss) * slope,
        }

    made = dict(zip(full["V1"]["names"], full["V1"]["fixed_draws"][0], strict=True))
    fouled = dict(zip(full["F1"]["names"], full["F1"]["fixed_draws"][0], strict=True))
    estimate = one(made, fouled, 2.2, 0.35, 0.01)
    for quantity, values in estimate.items():
        assert three[quantity]["estimate"] == pytest.approx(values.tolist())
    kept = [0, 1, 3, 4]
    rho = inputs["rho_draws"]
    resampled = [
        one(
            inputs["bootstrap"][index]["fits"]["V1"]["coefficients"],
            inputs["bootstrap"][index]["fits"]["F1"]["coefficients"],
            2.0 + 0.1 * index,
            float(rho["three_miss"][index]),
            float(np.nan_to_num(rho["three_made"][index])),
        )
        for index in kept
    ]
    for quantity in ("v_fg", "v_pts", "v_h", "dv_fg_dd", "dv_h_dd"):
        stacked = np.array([item[quantity] for item in resampled])
        low, high = np.quantile(stacked, [0.025, 0.975], axis=0)
        assert three[quantity]["low"] == pytest.approx(low.tolist())
        assert three[quantity]["high"] == pytest.approx(high.tolist())
    assert max(three["v_h"]["high"]) < 3.0
    assert curves["two"]["v_fg"]["low"] == pytest.approx(curves["two"]["v_fg"]["high"])


def engine_inputs(shift: float = 0.0) -> dict[str, object]:
    inputs = curve_inputs()
    full = inputs["full"]
    nuts, mapped = {}, {}
    for name in ("V1", "F1"):
        draws = np.asarray(full[name]["fixed_draws"], dtype=float)
        spread = np.linspace(-0.1, 0.1, 21)[:, None]
        widened = draws[:1] + spread
        centre = dict(zip(full[name]["names"], draws[0], strict=True))
        nuts[name] = {
            **full[name],
            "fixed_draws": widened.tolist(),
            "coefficients": {key: {"mean": value, "low": value - 0.095, "high": value + 0.095} for key, value in centre.items()},
        }
        mapped[name] = {"converged": True, "coefficients": dict(centre), "scaling": full[name]["scaling"], "spec": name}
    mapped["V1"]["coefficients"]["phi_three"] += shift
    return {"context": inputs["context"], "nuts": nuts, "mapped": mapped}


def gate(difference: float, passed: bool) -> dict[str, object]:
    return {"difference": difference, "passed": passed}


def test_the_engine_validation_compares_map_with_nuts_on_coefficients_curve_points_and_the_fold_sum() -> None:
    valid = value_report.engine_validation(**engine_inputs(), nuts_gate=gate(6.0, True), map_gate=gate(9.9, True))
    assert valid["E1"]["passed"] and valid["E2"]["passed"] and valid["E3"]["passed"] and valid["validated"]
    assert valid["label"] is None
    outside = value_report.engine_validation(**engine_inputs(0.2), nuts_gate=gate(6.0, True), map_gate=gate(9.9, True))
    assert not outside["E1"]["passed"] and outside["E1"]["outside"] == ["V1 phi_three"]
    curved = value_report.engine_validation(**engine_inputs(3.0), nuts_gate=gate(6.0, True), map_gate=gate(9.9, True))
    assert not curved["E2"]["passed"] and curved["E2"]["outside"]
    assert all(name.startswith("V1 three") for name in curved["E2"]["outside"]) and curved["E2"]["points"] == 12
    assert not outside["validated"] and outside["label"] == value_report.ENGINE_NOT_VALIDATED
    far = value_report.engine_validation(**engine_inputs(), nuts_gate=gate(6.0, True), map_gate=gate(10.0, True))
    assert not far["E3"]["passed"] and far["E1"]["passed"] and not far["validated"]
    other = value_report.engine_validation(**engine_inputs(), nuts_gate=gate(6.0, True), map_gate=gate(3.0, False))
    assert not other["E3"]["passed"] and other["E3"]["same_outcome"] is False
    failed = engine_inputs()
    failed["mapped"]["F1"]["converged"] = False
    assert not value_report.engine_validation(**failed, nuts_gate=gate(6.0, True), map_gate=gate(6.0, True))["validated"]


def recovery_items(bias: float, failed: int = 0, seeds: int = 40) -> list[dict[str, object]]:
    rng = np.random.default_rng(5)
    items = []
    for seed in range(seeds):
        error = rng.normal(0.0, 0.1, 2)
        items.append(
            {
                "converged": seed >= failed,
                "phi_per_log_unit": {"phi_two": 0.3 + error[0] + bias, "phi_three": 0.5 + error[1]},
                "phi_standard_error_per_log_unit": {"phi_two": 0.1, "phi_three": 0.1},
                "true_phi_per_log_unit": {"phi_two": 0.3, "phi_three": 0.5},
            }
        )
    return items


def test_a_biased_map_recovery_fails_e4_a_failed_seed_is_excluded_and_the_simulations_of_a_failed_e4_are_not_used() -> None:
    unbiased = value_report.recovery_validation({"V1|all|null": recovery_items(0.0), "V1|all|reference": recovery_items(0.0)})
    assert unbiased["passed"] and len(unbiased["tests"]) == 4 and unbiased["failed_seeds"] == 0
    biased = value_report.recovery_validation({"V1|all|null": recovery_items(0.0), "V1|all|reference": recovery_items(0.2)})
    assert not biased["passed"] and [test["rejected"] for test in biased["tests"]].count(True) == 1
    excluded = value_report.recovery_validation({"V1|all|null": recovery_items(0.0, failed=1)})
    assert excluded["passed"] and excluded["failed_seeds"] == 1
    null = {"gate_passes": 50, "calibration_threshold": 6}
    assert value_report.tracking_outcome(True, null, True) == value_report.INCONCLUSIVE_CALIBRATION
    assert value_report.tracking_outcome(True, null, True, simulations_used=False) == value_report.DETECTED
    assert value_report.simulations_note({"engine_validation": {"E4": {"passed": False}}}) == value_report.SIMULATIONS_NOT_USED
    assert value_report.simulations_note({"engine_validation": {"E4": {"passed": True}}}) is None


def test_a_fold_never_trains_on_the_held_out_game() -> None:
    frame = curve_frame(8, n=120)
    for game in frame["gameId"].unique():
        train, test = value_shots.split(frame, game)
        assert len(train) == int((frame["gameId"] != game).sum()) and game not in set(train["gameId"])
        assert len(test) == int((frame["gameId"] == game).sum()) and set(test["gameId"]) == {game}
    everything, nothing = value_shots.split(frame, None)
    assert len(everything) == len(frame) and nothing is None


def frozen_frame(seed: int, n: int = 500, games: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    gap = rng.gamma(3.0, 1.5, n)
    hoop = rng.uniform(2.0, 26.0, n)
    three = hoop > 22.0
    probability = 1 / (1 + np.exp(1.0 + 0.3 * np.log(hoop) - 0.2 * three - 0.4 * np.minimum(gap, 4.0)))
    return pd.DataFrame(
        {
            "gameId": rng.integers(0, games, n),
            "gap": gap,
            "hoop_distance": hoop,
            "three": three,
            "outcome": (rng.random(n) < probability).astype(float),
        }
    )


def test_the_frozen_folds_are_fitted_without_their_game_and_g_star_needs_both_comparisons(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = frozen_frame(2)
    result = value_frozen.estimate(frame)
    for game in sorted(frame["gameId"].unique()):
        train, test = frame[frame["gameId"] != game], frame[frame["gameId"] == game]
        outcome, held = train["outcome"].to_numpy(dtype=float), test["outcome"].to_numpy(dtype=float)
        scores = {
            model: value_frozen.log_likelihood(
                value_frozen.design(test, model), held, value_frozen.fit_logistic(value_frozen.design(train, model), outcome).coefficients
            )
            for model in ("M0", "M1")
        }
        assert result["comparisons"]["M1_minus_M0"]["per_game"][str(game)] == pytest.approx(scores["M1"] - scores["M0"])
        assert result["fold_maximisers"][str(game)] == value_frozen.profile(train).maximiser
    for passes, exists in (((True, True), True), ((True, False), False), ((False, True), False), ((False, False), False)):
        answers = iter((*passes, True))
        monkeypatch.setattr(value_frozen, "gate_rule", lambda per_game, answers=answers: {"passed": next(answers)})
        estimate = value_frozen.estimate(frame)
        assert estimate["exists"] is exists
        assert estimate["statement"] == ("G*_ACB exists" if exists else value_frozen.NO_PLATEAU)


def test_a_drive_fold_is_fitted_without_the_players_of_the_fold(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(3)
    players = np.arange(1000, 1030)
    n = rng.integers(0, 60, len(players))
    n[:3] = 0
    cells = pd.DataFrame({"n": n, "s": rng.binomial(n, 0.3)}, index=pd.Index(players, name="player_id"))
    folds = value_drive.season_folds(cells)
    seen: dict[str, list[int]] = {}

    def recorded(
        counts_n: np.ndarray, counts_s: np.ndarray, design: np.ndarray, hierarchical: bool, settings: object, fitted: list[int]
    ) -> tuple[value_drive.RateDraws, None]:
        seen["players"] = [int(player) for player in fitted]
        seen["n"] = [int(value) for value in counts_n]
        draws = value_drive.RateDraws(
            tuple(seen["players"]), np.full(8, -1.0), np.full(8, 0.3), np.zeros((8, 0)), np.zeros((8, len(fitted))), np.asarray(design)
        )
        return draws, None

    monkeypatch.setattr(value_drive, "fit_rate", recorded)
    monkeypatch.setattr(value_drive, "diagnostics_summary", lambda fit: {"passed": True})
    result = value_drive.rate_job(value_drive.RateJob("DV1", cells, "s", True, None, fold=4))
    held = [int(player) for player in folds.index[folds == 4]]
    assert held and not set(held) & set(seen["players"])
    assert sorted(seen["players"]) == sorted(int(player) for player in folds.index[folds != 4])
    assert seen["n"] == cells.loc[seen["players"], "n"].tolist()
    assert result["players"] == len(seen["players"]) and sorted(result["held_out"]) == sorted(str(player) for player in held)


def test_the_ten_game_rule_scores_the_posterior_against_the_league_rate() -> None:
    predictions = pd.DataFrame(
        {
            "gameId": [1, 1, 2, 2, 3, 3],
            "outcome": [1.0, 0.0, 1.0, 1.0, 0.0, 0.0],
            "league": [0.3] * 6,
            "unshrunk": [0.9, 0.1, 0.5, 0.5, 0.2, 0.2],
            "posterior": [0.5, 0.2, 0.6, 0.4, 0.1, 0.25],
        }
    )
    check = value_drive.ten_game_check(predictions)

    def log_score(outcome: float, rate: float) -> float:
        return float(np.log(rate) if outcome else np.log1p(-rate))

    expected = {
        "1": log_score(1, 0.5) + log_score(0, 0.2) - log_score(1, 0.3) - log_score(0, 0.3),
        "2": log_score(1, 0.6) + log_score(1, 0.4) - 2 * log_score(1, 0.3),
        "3": log_score(0, 0.1) + log_score(0, 0.25) - 2 * log_score(0, 0.3),
    }
    assert check["log_score_gate"]["per_game"] == pytest.approx(expected)
    assert all(value > 0 for value in expected.values()) and check["log_score_gate"]["difference"] > 0
    brier = {
        "1": -(0.5**2) - 0.2**2 + 0.7**2 + 0.3**2,
        "2": -(0.4**2) - 0.6**2 + 2 * 0.7**2,
        "3": -(0.1**2) - 0.25**2 + 2 * 0.3**2,
    }
    assert check["negative_brier_per_game"] == pytest.approx(brier)
    worse = value_drive.ten_game_check(predictions.assign(posterior=[0.1, 0.8, 0.1, 0.1, 0.8, 0.8]))
    assert worse["log_score_gate"]["difference"] < 0 and worse["outcome"] == value_drive.NOT_CONFIRMED


def test_the_classifying_interval_excludes_zero_on_either_side_and_is_the_95_percent_one() -> None:
    assert value_label.excludes_zero({"low": -0.3, "high": -0.1}) is True
    assert value_label.excludes_zero({"low": 0.1, "high": 0.3}) is True
    assert value_label.excludes_zero({"low": 0.0, "high": 0.3}) is False
    assert value_label.excludes_zero({"low": -0.3, "high": 0.0}) is False
    assert value_label.excludes_zero({"low": -0.1, "high": 0.3}) is False
    limits = value_label.percentile_interval(np.arange(1001, dtype=float))
    assert limits["low"] == pytest.approx(25.0) and limits["high"] == pytest.approx(975.0)


def test_the_label_scenario_goes_from_the_contested_rate_up_close_to_the_uncontested_rate_far_away() -> None:
    rng = np.random.default_rng(6)
    gap = np.clip(np.exp(rng.normal(1.9, 0.45, 4000)) - 1, 0.5, None)
    contested = rng.random(4000) < 1 / (1 + np.exp(-(8.0 - 3.8 * np.log1p(gap))))
    mapping = value_mapping.fit_mapping(
        pd.DataFrame({"gap": gap, "contested": contested, "gameId": rng.integers(0, 10, 4000), "box": True})
    )
    delta, p_con = 0.26, 0.31
    p_unc = 1 / (1 + np.exp(-(np.log(p_con / (1 - p_con)) + delta)))
    curve = value_mapping.scenario_curve(value_mapping.LABEL_SUFFICIENT, mapping, delta, p_con, np.array([0.0, 4.0, 8.0, 500.0]), None)
    assert curve["value_fg"][0] == pytest.approx(3 * p_con, abs=2e-3)
    assert curve["value_fg"][-1] == pytest.approx(3 * p_unc, abs=1e-6)
    assert np.all(np.diff(curve["value_fg"]) > 0) and np.all(curve["slope_fg"] >= 0)
    gap_only = value_mapping.scenario_curve(value_mapping.GAP_ONLY, mapping, delta, p_con, np.array([1.0, 4.0, 8.0]), None)
    assert np.all(np.diff(gap_only["value_fg"]) > 0)


LABEL_CONFIG = ValueConfig(
    SamplerSettings(chains=1, warmup=30, draws=30, seed=0, target_accept=0.8, max_draws=30, max_target_accept=0.95),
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
RESAMPLES = 6


def label_run(swapped: bool = False) -> value_report.Run:
    data, episodes = synthetic_value_data(21, shots=300, drives=100, passes=100, games=3, players=14)
    inputs = prepare(data, episodes, LABEL_CONFIG)
    if swapped:
        cells = inputs.three.cells.rename(columns={"n_1": "n_0", "y_1": "y_0", "n_0": "n_1", "y_0": "y_1"})
        inputs = replace(inputs, three=replace(inputs.three, cells=cells))
    return value_report.Run(Path("unused"), data, LABEL_CONFIG, inputs)


def label_results(run: value_report.Run, differences: list[float], converged: bool = True, agrees: bool = True) -> dict[tuple, dict]:
    diagnostics = {"passed": True, "outcome": "passed"}
    results: dict[tuple, dict] = {
        ("nuts", "LC", "full"): {
            "diagnostics": diagnostics,
            "delta": {"mean": 0.9, "low": 0.5, "high": 1.3},
            "quadrature": {"mean": 0.9, "low": 0.5, "high": 1.3},
            "agreement": {"agrees": agrees},
            "draws": [0.5, 0.9, 1.3],
        }
    }
    for fold, difference in enumerate(differences):
        results[("nuts", "LC", fold)] = {
            "difference": difference,
            "diagnostics": {"passed": converged or fold != 3, "outcome": "passed" if converged or fold != 3 else "failed"},
        }
    return results


def label_simulations(gate_passed: int = 0, interval_excludes_zero: int = 5) -> dict[str, object]:
    return {
        "label": {
            "null": {
                "seeds": 100,
                "gate_passed": gate_passed,
                "interval_excludes_zero": interval_excludes_zero,
                "gate_passed_rate": gate_passed / 100,
                "interval_excludes_zero_rate": interval_excludes_zero / 100,
            },
            "half": {"seeds": 100, "gate_passed_rate": 0.16, "interval_excludes_zero_rate": 0.92},
            "reference": {"seeds": 100, "gate_passed_rate": 0.89, "interval_excludes_zero_rate": 1.0},
        }
    }


def label_continuation() -> dict[str, object]:
    draws = pd.DataFrame(
        {
            "three_miss": [0.10, 0.20, 0.30, 0.40, 0.50, 0.60],
            "three_made": [0.00, 0.01, 0.02, 0.03, 0.04, 0.05],
            "two_miss": [0.3] * RESAMPLES,
            "two_made": [0.0] * RESAMPLES,
        }
    )
    cells = {"two": {"miss": {"rho": 0.3}, "made": {"rho": 0.0}}, "three": {"miss": {"rho": 0.35}, "made": {"rho": 0.02}}}
    return {"draws": draws, "cells": cells}


PASSING = [3.0, 2.5, 3.5, 2.8, 3.1, 2.9, 3.3, 2.7, 3.2, 3.0]
FAILING = [0.3, -0.5, 0.4, -0.2, 0.1, -0.3, 0.2, -0.1, 0.0, 0.1]
EXCLUDING = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
INCLUDING = [-0.20, -0.05, 0.10, 0.25, 0.40, 0.45]


@pytest.mark.parametrize(
    ("differences", "deltas", "converged", "null_passes", "evidence"),
    [
        (PASSING, EXCLUDING, True, 5, "confirmed"),
        (PASSING, INCLUDING, True, 5, "rule_only"),
        (FAILING, EXCLUDING, True, 5, "estimated_not_confirmed"),
        (FAILING, INCLUDING, True, 5, "not_distinguishable"),
        (PASSING, EXCLUDING, False, 0, "inconclusive_convergence"),
        (PASSING, EXCLUDING, True, 6, "inconclusive_rule_not_calibrated"),
    ],
)
def test_the_label_section_reaches_each_of_the_six_outcomes_from_its_inputs(
    monkeypatch: pytest.MonkeyPatch, differences: list[float], deltas: list[float], converged: bool, null_passes: int, evidence: str
) -> None:
    run = label_run()
    contrast = pd.DataFrame({"delta": deltas, "p_con": [0.30, 0.31, 0.32, 0.33, 0.34, 0.35], "delta_pts": [0.1] * RESAMPLES})
    monkeypatch.setattr(value_report, "bootstrap_contrast", lambda cells, resamples: contrast)
    monkeypatch.setattr(value_report, "label_companions", lambda *arguments: {})
    continuation = label_continuation()
    simulations = label_simulations(null_passes, 9)
    section = value_report.label_section(run, label_results(run, differences, converged), simulations, continuation)
    assert section["evidence"] == evidence
    delta = section["conditional_ml"]["delta"]
    assert section["headline"] == (value_label.HEADLINE if evidence == "confirmed" and delta > 0 else None)
    assert section["interval"]["low"] == pytest.approx(np.quantile(deltas, 0.025))
    assert section["interval_excludes_zero"] is (deltas is EXCLUDING)
    assert section["interval_uncalibrated"] is None
    assert section["gate"]["converged"] is converged and section["gate"]["nuts"]["passed"] is (differences is PASSING)
    p_unc = 1 / (1 + np.exp(-(np.log(contrast["p_con"] / (1 - contrast["p_con"])) + contrast["delta"])))
    rho = continuation["draws"]
    paired = (3.0 - rho["three_miss"] + rho["three_made"]) * (p_unc - contrast["p_con"])
    assert section["bootstrap"]["delta_pts_h"] == pytest.approx(paired.to_numpy())
    assert section["delta_pts_h"]["low"] == pytest.approx(np.quantile(paired, 0.025))
    assert section["sentence"] == value_label.sentence(
        evidence,
        {
            "delta": delta,
            "low": section["interval"]["low"],
            "high": section["interval"]["high"],
            "points": section["delta_pts_h"]["estimate"],
            "points_chance": section["delta_pts"]["estimate"],
            "power_half": "16",
            "power_full": "89",
            "null_interval": "9",
            "interval_power_half": "92",
        },
        None,
    )


def test_the_label_section_keeps_a_fit_whose_posterior_disagrees_with_quadrature_and_marks_an_uncalibrated_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contrast = pd.DataFrame({"delta": EXCLUDING, "p_con": [0.3] * RESAMPLES, "delta_pts": [0.1] * RESAMPLES})
    monkeypatch.setattr(value_report, "bootstrap_contrast", lambda cells, resamples: contrast)
    monkeypatch.setattr(value_report, "label_companions", lambda *arguments: {})
    run = label_run()
    disagreeing = value_report.label_section(run, label_results(run, FAILING, agrees=False), label_simulations(0, 10), label_continuation())
    assert disagreeing["evidence"] == "estimated_not_confirmed" and disagreeing["gate"]["converged"] is True
    assert disagreeing["posterior"]["printed"] == "quadrature" and "quadrature" in disagreeing["gate"]
    assert disagreeing["interval_uncalibrated"] == {"count": 10, "seeds": 100}
    assert "the interval is not calibrated: it excluded zero in 10 of 100" in disagreeing["sentence"]
    agreeing = value_report.label_section(run, label_results(run, FAILING), label_simulations(0, 9), label_continuation())
    assert "printed" not in agreeing["posterior"] and "quadrature" not in agreeing["gate"]
    signs = set()
    for swapped in (False, True):
        chosen = label_run(swapped)
        section = value_report.label_section(chosen, label_results(chosen, PASSING), label_simulations(), label_continuation())
        positive = section["conditional_ml"]["delta"] > 0
        signs.add(positive)
        assert section["evidence"] == "confirmed"
        assert section["headline"] == (value_label.HEADLINE if positive else None)
        assert (section["opposite_sign"] is None) is positive
    assert signs == {True, False}


SHOOTER, DEFENDERS = 7, (21, 22, 23, 24, 25)
DEFENDER_SPOTS = {21: (6.0, 8.0), 22: (-3.0, 4.0), 23: (12.0, 5.0), 24: (0.0, 9.0), 25: (-7.0, -7.0)}


def hand_tracks(moved_after: int | None = None, missing: tuple[int, int] | None = None) -> Tracks:
    rows = []
    for frame in range(0, 21):
        late = moved_after is not None and frame > moved_after
        rows.append({"playerId": SHOOTER, "teamId": 1, "frameIdx": frame, "x_raw": 50.0 if late else 0.0, "y_raw": 50.0 if late else 0.0})
        for player, (x, y) in DEFENDER_SPOTS.items():
            if missing is not None and player == missing[0] and frame <= missing[1]:
                continue
            rows.append({"playerId": player, "teamId": 2, "frameIdx": frame, "x_raw": 0.5 if late else x, "y_raw": 0.5 if late else y})
    players = pd.DataFrame(rows).assign(segment=0.0, isDetected=True, sigma=0.4, glitch=False)
    frames = pd.DataFrame({"frameIdx": range(0, 21), "ball_x": 0.0, "ball_y": 0.0, "ball_z": 0.0})
    return Tracks(players, frames)


RUNS = pd.DataFrame({"first_frame": [0], "last_frame": [20], "detected": [True], "period_frames": [5], "knot_offsets": [[0]]})
SHOT = {"startFrame": 12.3, "shooterId": SHOOTER, "defTeamId": 2}


def test_a_shot_needs_six_players_at_the_last_keyframe_before_the_stamp_and_later_positions_do_not_move_the_gap() -> None:
    hoop = (3.0, 4.0)
    state = value_data.release_state(hand_tracks(), RUNS, SHOT, 1.0, 25.0, hoop)
    assert state["reason"] == value_data.OK and state["release_knot"] == 10.0 and state["n_defenders"] == 5
    still = (np.array([0.0]),) * 2 + (np.array([0.0]),) * 2 + (np.array([0.4]),)
    distances = {
        player: float(
            pair_geometry(still, (np.array([x]), np.array([y]), np.array([0.0]), np.array([0.0]), np.array([0.4])), hoop).distance[0]
        )
        for player, (x, y) in DEFENDER_SPOTS.items()
    }
    assert state["gap"] == pytest.approx(min(distances.values())) == pytest.approx(5.0)
    assert state["gap_defender"] == min(distances, key=distances.get) == 22
    assert state["hoop_distance"] == pytest.approx(5.0) and state["gap_sigma"] == pytest.approx(np.hypot(0.4, 0.4))
    assert len(state["positions"]) == 6 and state["positions"][0][0] == value_data.SHOOTER_ROLE
    later = value_data.release_state(hand_tracks(moved_after=10), RUNS, SHOT, 1.0, 25.0, hoop)
    assert later["gap"] == pytest.approx(state["gap"]) and later["gap_defender"] == 22 and later["reason"] == value_data.OK
    earlier = value_data.release_state(hand_tracks(moved_after=9), RUNS, SHOT, 1.0, 25.0, hoop)
    assert earlier["gap"] == pytest.approx(np.hypot(49.5, 49.5)) and earlier["reason"] == value_data.OK
    absent = value_data.release_state(hand_tracks(missing=(24, 10)), RUNS, SHOT, 1.0, 25.0, hoop)
    assert absent["reason"] == "fewer_than_five_defenders" and absent["n_defenders"] == 4 and np.isnan(absent["gap"])
    returned = value_data.release_state(hand_tracks(missing=(24, 4)), RUNS, SHOT, 1.0, 25.0, hoop)
    assert returned["reason"] == value_data.OK and returned["n_defenders"] == 5
    no_shooter = value_data.release_state(hand_tracks(), RUNS, {**SHOT, "shooterId": 99}, 1.0, 25.0, hoop)
    assert no_shooter["reason"] == "shooter_untracked_or_no_direction" and np.isnan(no_shooter["gap"])
    undetected = value_data.release_state(hand_tracks(), RUNS.assign(detected=False), SHOT, 1.0, 25.0, hoop)
    assert undetected["reason"] == "keyframe_cadence_undetected"
    first = value_data.release_state(hand_tracks(), RUNS, {**SHOT, "startFrame": 3.0}, 1.0, 25.0, hoop)
    assert first["reason"] == "no_keyframe_before_release"


def test_the_gather_gap_is_the_closest_defender_distance_at_the_last_keyframe_at_or_before_the_gather() -> None:
    shots = pd.DataFrame({"id": ["s1", "s2", "s3", "s4"], "gap": [9.0, 9.0, 9.0, 9.0]})
    episodes = pd.DataFrame(
        {
            "episode_id": ["e1", "e2", "e3", "e4"],
            "risk": ["shoot", "shoot", "drive", "shoot"],
            "shotId": ["s1", "s2", "s3", None],
            "decision_shot_commit_frame": [20.0, np.nan, 20.0, 20.0],
            "decision_shot_frame": [30.0, 30.0, 30.0, 30.0],
        }
    )
    panel = pd.DataFrame(
        {
            "episode_id": ["e1", "e1", "e1", "e1", "e1", "e2", "e3"],
            "covariate_frame": [10.0, 15.0, 15.0, 20.0, 25.0, 10.0, 10.0],
            "closest": [True, True, False, True, True, True, True],
            "distance": [7.0, 6.0, 1.0, 4.5, 2.0, 3.0, 3.0],
            "receiver_hoop_distance": [24.0, 24.0, 24.0, 23.5, 23.0, 22.0, 22.0],
        }
    )
    table = value_data.gather_states(shots, episodes, panel).set_index("id")
    assert table.loc["s1", "episode_id"] == "e1" and table.loc["s1", "gather_gap"] == pytest.approx(4.5)
    assert table.loc["s1", "gather_hoop_distance"] == pytest.approx(23.5) and table.loc["s1", "gather_frame"] == pytest.approx(20.0)
    assert table.loc["s2", "episode_id"] == "e2" and np.isnan(table.loc["s2", "gather_gap"])
    assert pd.isna(table.loc["s3", "episode_id"]) and np.isnan(table.loc["s3", "gather_gap"])
    assert pd.isna(table.loc["s4", "episode_id"]) and (table["gap"] == 9.0).all()
    moved = value_data.gather_states(shots, episodes.assign(decision_shot_commit_frame=[19.0, np.nan, 20.0, 20.0]), panel).set_index("id")
    assert moved.loc["s1", "gather_gap"] == pytest.approx(6.0) and moved.loc["s1", "gather_frame"] == pytest.approx(15.0)
    before = value_data.gather_states(shots, episodes.assign(decision_shot_commit_frame=[5.0, np.nan, 20.0, 20.0]), panel).set_index("id")
    assert np.isnan(before.loc["s1", "gather_gap"])


def test_every_simulation_seed_comes_from_the_one_seed_sequence_of_the_run() -> None:
    assert value_report.STREAMS == ("players", "games", "blocks", "pairing", "map_refit", "bias", "simulations")
    chosen = value_report.streams(0)
    spawned = np.random.SeedSequence(0).spawn(len(value_report.STREAMS))
    for name, child in zip(value_report.STREAMS, spawned, strict=True):
        assert getattr(chosen, name).generate_state(2).tolist() == child.generate_state(2).tolist()
    seeds = value_report.simulation_seeds(chosen, 4)
    assert seeds == [int(child.generate_state(1)[0]) for child in spawned[6].spawn(4)]
    assert seeds != [0, 1, 2, 3] and value_report.simulation_seeds(value_report.streams(1), 4) != seeds
    assert value_report.simulation_seeds(chosen, 2) == seeds[:2]
    run = label_run()
    truth = value_shots.map_job(run.inputs.shots, "B0", run.inputs.aggregates)
    pending = value_report.frozen_followups(run, {("map", "frozen", "all"): {"exists": True}}, {("map", "truth", "B0", "all"): truth})
    expected = value_report.simulation_seeds(run.inputs.streams, LABEL_CONFIG.simulation_seeds)
    used = {label[-1]: task[1][3] for label, task in pending.items()}
    assert used == dict(enumerate(expected))


def test_the_pass_categories_merge_the_highest_rare_value_first() -> None:
    points = np.array([0.0] * 10 + [1.0] * 2 + [2.0] * 2 + [3.0] * 10)
    assert value_pass.merge_categories(points, 3) == ((0.0,), (1.0, 2.0), (3.0,))
    assert value_pass.merge_categories(points, 5) == ((0.0, 1.0, 2.0), (3.0,))
    rare_top = np.array([0.0] * 10 + [2.0] * 2 + [3.0] * 4 + [4.0] * 2)
    assert value_pass.merge_categories(rare_top, 5) == ((0.0, 2.0), (3.0, 4.0))


def test_a_player_failing_any_cell_check_leaves_the_label_contrast_as_he_leaves_the_aggregate_likelihood() -> None:
    data, episodes = synthetic_value_data(23, shots=400, drives=100, passes=100, games=3, players=14)
    shots = data.shots
    twos = shots[~shots["three"].astype(bool) & shots["box"].astype(bool) & shots["contested"].eq(True)]
    player = int(twos["shooterId"].iloc[0])
    season = data.season["shots"].copy()
    assert player in season.index and season.loc[player, "contested_three_attempts"] > 0
    season.loc[player, ["contested_two_attempts", "contested_two_mades"]] = 0
    inputs = prepare(replace(data, season={**data.season, "shots": season}), episodes, LABEL_CONFIG)
    assert player in inputs.aggregates.dropped and player not in set(inputs.aggregates.cells["player_id"])
    assert player not in inputs.three.cells.index and player not in inputs.two.cells.index
    assert player in inputs.three.dropped and player in inputs.two.dropped
    assert inputs.three.dropped[player] == inputs.aggregates.dropped[player]
    untouched = prepare(data, episodes, LABEL_CONFIG)
    assert player in untouched.three.cells.index
    assert len(inputs.three.cells) == len(untouched.three.cells) - 1


def test_only_a_rule_that_did_not_hold_gives_the_not_distinguishable_sentence() -> None:
    assert value_drive.season_rule_sentence(value_drive.NOT_CONFIRMED) == value_drive.NOT_DISTINGUISHABLE
    for outcome in (value_drive.CONFIRMED, value_drive.INCONCLUSIVE_CONVERGENCE, value_drive.INCONCLUSIVE_CALIBRATION):
        assert value_drive.season_rule_sentence(outcome) is None


def test_the_drive_heterogeneity_grid_is_the_pre_registered_one_whatever_the_cells() -> None:
    assert value_drive.tau_grid() == (0.377, 0.377 / 2)
    assert value_drive.REFERENCE_TAU == pytest.approx(np.sqrt(0.279 * 0.721 / 35) / (0.279 * 0.721), abs=5e-4)


def test_the_scenario_curves_are_scored_on_every_box_three_at_release_and_on_the_labelled_ones_at_gather() -> None:
    shots = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d", "e", "f"],
            "three": [True, True, True, True, False, True],
            "box": [True, True, True, True, True, False],
            "contested": [True, False, None, True, True, True],
            "gap": [3.0, 6.0, 5.0, 4.0, 2.0, 5.0],
            "gather_gap": [5.0, 8.0, 7.0, np.nan, 3.0, 6.0],
        }
    )
    assert value_report.scored_threes(shots, value_report.RELEASE)["id"].tolist() == ["a", "b", "c", "d"]
    assert value_report.scored_threes(shots, value_report.GATHER)["id"].tolist() == ["a", "b"]


def test_the_published_catch_and_shoot_margin_is_printed_as_the_designs_comparison() -> None:
    comparison = value_report.published_catch_and_shoot_comparison(0.3327, 0.109, 0.258)
    assert comparison["efg_margin"] == 0.044
    assert comparison["logit"] == pytest.approx(0.044 / 1.5 / (0.3327 * 0.6673) * 0.109)
    assert round(comparison["logit"], 3) == 0.014 and round(comparison["share_of_reference_contrast"], 2) == 0.06


def test_a_simulated_aggregate_bias_beyond_its_monte_carlo_error_is_stated_and_shows_the_fit_without_aggregates() -> None:
    quiet = {"mean": 0.01, "monte_carlo_se": 0.02, "exceeds_monte_carlo_error": False}
    loud = {"mean": 0.09, "monte_carlo_se": 0.02, "exceeds_monte_carlo_error": True}
    tracking = {
        "aggregates|aggregate_gap_shift|0": {"bias_per_log_unit": {"phi_two": quiet, "phi_three": loud}, "bias_dv_dd": {"two": quiet}},
        "aggregates|location_mix_shift|0": {"bias_per_log_unit": {"phi_two": quiet}, "bias_dv_dd": {"two": loud, "three": quiet}},
        "V1|all|reference": {"bias_per_log_unit": {"phi_two": loud}},
    }
    assert value_report.aggregate_bias(tracking) == ["aggregate_gap_shift|0: phi_three", "location_mix_shift|0: dV/dd two"]
    assert value_report.aggregate_bias({"aggregates|location_mix_shift|0": {"bias_per_log_unit": {"phi_two": quiet}}}) == []


def test_the_made_share_of_fouled_twos_has_a_value_leaving_each_game_out() -> None:
    shots = pd.DataFrame(
        {
            "gameId": [1, 1, 2, 2, 3, 3, 3],
            "three": [False, False, False, False, False, True, False],
            "fouled": [True, True, True, True, True, True, False],
            "outcome": [1, 0, 0, 0, 1, 1, 1],
        }
    )
    held = value_continuation.made_share_of_fouled_twos_leave_one_game_out(shots)
    assert held == {1: pytest.approx(1 / 3), 2: pytest.approx(2 / 3), 3: pytest.approx(1 / 4)}
    run = label_run()
    section = value_report.continuation_section(run)
    games = np.sort(run.inputs.shots["gameId"].unique())
    for game in games:
        others = run.inputs.shots[run.inputs.shots["gameId"] != game]
        expected = value_continuation.made_share_of_fouled_twos(others)
        assert section["leave_one_game_out"][str(game)]["a_two"] == pytest.approx(expected, nan_ok=True)


def test_pre_registration_needs_the_default_seed_and_sampler_settings() -> None:
    assert LABEL_CONFIG.preregistered_settings is False
    assert replace(LABEL_CONFIG, preregistered_settings=True).preregistered_settings is True
    assert "preregistered_settings" not in LABEL_CONFIG.counts()
    assert replace(LABEL_CONFIG, preregistered_settings=True).counts() == LABEL_CONFIG.counts()
    assert value_report.preregistration(True, True, True, False) == {
        "counts": True,
        "settings": True,
        "real_data_tasks_written_before_the_simulations_were_frozen": False,
        "holds": True,
    }
    assert value_report.preregistration(True, True, False, False)["holds"] is False
    assert value_report.preregistration(True, False, True, False)["holds"] is False
    assert value_report.preregistration(False, True, True, False)["holds"] is False
    assert value_report.preregistration(True, True, True, True)["holds"] is False


def test_the_command_line_marks_only_the_default_seed_and_sampler_as_pre_registered() -> None:
    parser = cli.build_parser()
    assert cli.value_config(parser.parse_args(["value"])).preregistered_settings is True
    for changed in (["--seed", "3"], ["--draws", "200"], ["--warmup", "50"], ["--chains", "2"], ["--target-accept", "0.9"]):
        assert cli.value_config(parser.parse_args(["value", *changed])).preregistered_settings is False


def test_the_cache_identity_depends_on_the_content_of_the_season_files() -> None:
    run = label_run()
    name = next(iter(run.data.season))
    column = next(column for column in run.data.season[name].columns if pd.api.types.is_numeric_dtype(run.data.season[name][column]))
    changed = {**run.data.season, name: run.data.season[name].assign(**{column: run.data.season[name][column] + 1})}
    other = value_report.Run(Path("unused"), replace(run.data, season=changed), LABEL_CONFIG, run.inputs)
    same = value_report.Run(Path("unused"), run.data, LABEL_CONFIG, run.inputs)
    assert run.path("nuts", ["a"]) == same.path("nuts", ["a"])
    assert run.path("nuts", ["a"]) != other.path("nuts", ["a"])
    assert run.output("summary") != other.output("summary")


def test_the_draw_files_of_the_drive_models_are_written_atomically(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    written: list[Path] = []
    original = value_drive.write_bytes_atomic

    def record(destination: Path, data: bytes) -> None:
        written.append(destination)
        original(destination, data)

    monkeypatch.setattr(value_drive, "write_bytes_atomic", record)
    draws = value_drive.RateDraws((1, 2), np.full(4, -1.0), np.zeros(4), np.zeros((4, 0)), np.zeros((4, 2)), np.zeros((2, 0)))
    scaling = value_drive.Standardiser((), np.zeros(0), np.ones(0))
    value_drive.write_rate_draws(tmp_path / "rates.npz", draws, scaling)
    assert written == [tmp_path / "rates.npz"]
    with np.load(tmp_path / "rates.npz") as stored:
        assert stored["players"].tolist() == [1, 2] and stored["alpha"].shape == (4,)


def test_the_drive_value_delivers_the_draws_of_theta_for_every_driver_and_the_average_player(tmp_path: Path) -> None:
    cells = pd.DataFrame(
        {"n": [10, 20, 0], "s": [3, 8, 0], "season_points": [9.0, 20.0, 0.0], "season_drives": [10, 20, 0]}, index=pd.Index([1, 2, 3])
    )
    draws = value_drive.RateDraws((1, 2), np.full(4, -1.0), np.full(4, 0.2), np.zeros((4, 0)), np.zeros((4, 2)), np.zeros((2, 0)))
    ratios = {"w": np.array([2.0, 2.2, 2.4]), "f": np.array([0.1, 0.2, 0.3]), "q": np.full(3, 0.3)}
    pair_players, pair_games = np.array([0, 1, 2, 0]), np.array([1, 0, 1, 0])
    c = np.array([0.2, 0.3])
    path = tmp_path / "theta.npz"
    table = value_drive.player_table(
        cells, draws, ratios, c, pair_players, pair_games, value_drive.POSSESSION, np.random.default_rng(0), path
    )
    with np.load(path) as stored:
        assert stored["players"].tolist() == [1, 2, 3]
        assert stored["theta"].shape == (4, 3) and stored["average_theta"].shape == (4,)
        assert stored["v_drive"] == pytest.approx(stored["theta"] + c[pair_games][:, None])
        assert stored["average_v_drive"] == pytest.approx(stored["average_theta"] + c[pair_games])
        for column, row in enumerate(table["players"]):
            assert row["theta"]["mean"] == pytest.approx(stored["theta"][:, column].mean())
        assert table["average_player"]["theta"]["mean"] == pytest.approx(stored["average_theta"].mean())
    assert table["draws_file"] == path.name
    produced = {"drive_value": {"theta_draws_file": {value_drive.POSSESSION: str(path)}}}
    value_outputs.write_outputs(tmp_path / "outputs", produced)
    delivered = json.loads((tmp_path / "outputs" / "drive_value.json").read_text())["theta_draws_file"][value_drive.POSSESSION]
    assert delivered == f"drive_value_theta_{value_drive.POSSESSION}.npz"
    with np.load(tmp_path / "outputs" / delivered) as copied:
        assert copied["theta"].shape == (4, 3)


def confirmed_label(delta: float | None) -> dict[str, object]:
    output: dict[str, object] = {key: None for key in value_outputs.REQUIRED["label_value"]}
    output.update(evidence="confirmed", headline=value_label.HEADLINE, points_quantity=value_label.HEADLINE, causal=False)
    if delta is not None:
        output["conditional_ml"] = {"delta": delta}
    return output


def test_a_headline_needs_a_positive_contrast_and_the_shot_predictions_name_their_horizon() -> None:
    assert value_outputs.violations({"label_value": confirmed_label(0.2)}) == []
    message = ["label_value: a headline without a positive contrast"]
    assert value_outputs.violations({"label_value": confirmed_label(-0.2)}) == message
    assert value_outputs.violations({"label_value": confirmed_label(0.0)}) == message
    assert value_outputs.violations({"label_value": confirmed_label(None)}) == message
    predictions = {key: [] for key in value_outputs.REQUIRED["shot_predictions"]}
    assert value_outputs.violations({"shot_predictions": {**predictions, "horizon": "possession"}}) == []
    assert value_outputs.violations({"shot_predictions": {**predictions, "horizon": ["possession", "possession"]}}) == []
    for unnamed in ("season", [], ["possession", None]):
        assert value_outputs.violations({"shot_predictions": {**predictions, "horizon": unnamed}}) == [
            "shot_predictions: the horizon must be named"
        ]
    assert value_outputs.violations({"shot_predictions": {**predictions, "horizon": None}}) == [
        "shot_predictions: the horizon must be named"
    ]


def test_a_fit_that_did_not_converge_is_inconclusive_for_convergence_whatever_the_null_count() -> None:
    assert value_label.classify(True, True, converged=False, null_passes=100, null_seeds=100) == "inconclusive_convergence"
    assert value_label.classify(False, False, converged=False, null_passes=100, null_seeds=100) == "inconclusive_convergence"


def test_the_fold_score_averages_over_the_posterior_and_is_not_the_score_at_the_mode() -> None:
    train = value_label.conditional_tables(planted_cells(6, 0.5, 2, attempts=(8, 12)))
    test = value_label.conditional_tables(planted_cells(200, 0.5, 3))
    exact = value_label.quadrature_fold_difference(train, test)
    plug_in = value_label.plug_in_fold_difference(train, test)
    posterior = value_label.quadrature_posterior(train)
    grid = np.linspace(posterior.mode - 8 * posterior.sd, posterior.mode + 8 * posterior.sd, 4001)
    weights = np.exp(value_label.log_posterior(train, grid) - value_label.log_posterior(train, np.array([posterior.mode]))[0])
    draws = np.random.default_rng(0).choice(grid, 20000, p=weights / weights.sum())
    sampled = value_label.draws_fold_difference(draws, test)
    assert abs(exact - sampled) < abs(exact - plug_in) / 5


SENTENCE_NUMBERS = {
    "delta": 0.2,
    "low": 0.1,
    "high": 0.3,
    "points": 0.12,
    "points_chance": 0.13,
    "power_half": "16",
    "power_full": "88–91",
    "null_interval": "8–9",
    "interval_power_half": "90–95",
}


def test_the_uncalibrated_interval_clause_belongs_to_the_two_sentences_without_the_rule_only() -> None:
    assert value_label.CLAUSE_OUTCOMES == ("estimated_not_confirmed", "not_distinguishable")
    for outcome in value_label.EVIDENCE:
        text = value_label.sentence(outcome, SENTENCE_NUMBERS, uncalibrated_interval=(12, 100))
        assert ("the interval is not calibrated" in text) == (outcome in value_label.CLAUSE_OUTCOMES), outcome


def test_the_bootstrap_contested_rate_leaves_out_the_players_with_one_cell() -> None:
    cells = pd.DataFrame({"n_1": [20, 30, 0], "y_1": [8, 12, 0], "n_0": [40, 60, 50], "y_0": [10, 20, 50]}, index=[1, 2, 3])
    draws = value_label.bootstrap_contrast(cells, [np.array([1, 2, 3]), np.array([1, 3, 3]), np.array([3, 3, 3])])
    assert draws.loc[0, "p_con"] == pytest.approx(30 / 100)
    assert draws.loc[1, "p_con"] == pytest.approx(10 / 40)
    assert np.isnan(draws.loc[2, "p_con"])
    assert value_label.pooled_contested_rate(cells) == pytest.approx(30 / 100)


def later_points(rows: list[tuple[int, bool, bool, float]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["gameId", "three", "made", "later_points"])
    return frame.assign(episode_id=np.arange(len(frame)), fouled=False, continuing=frame["later_points"] > 0)


def test_a_game_drawn_twice_counts_twice_in_the_continuation_of_the_resample() -> None:
    frame = later_points([(1, True, False, 3.0), (1, False, False, 2.0), (2, True, False, 0.0), (2, False, False, 0.0)])
    draws = value_continuation.bootstrap_rho(frame, np.array([[1, 1, 2], [1, 2, 2]]))
    assert draws["three_miss"].tolist() == pytest.approx([2.0, 1.0])
    assert draws["two_miss"].tolist() == pytest.approx([4 / 3, 2 / 3])


def test_a_resample_without_a_made_shot_that_continues_has_a_made_continuation_of_zero() -> None:
    frame = later_points([(1, True, False, 3.0), (1, False, False, 2.0), (2, True, True, 1.0), (2, False, True, 1.0)])
    draws = value_continuation.bootstrap_rho(frame, np.array([[1, 1], [2, 2]]))
    assert draws.loc[0, ["three_made", "two_made"]].tolist() == [0.0, 0.0]
    assert draws.loc[1, ["three_made", "two_made"]].tolist() == [1.0, 1.0]
    assert np.isnan(draws.loc[1, "three_miss"]) and np.isnan(draws.loc[1, "two_miss"])


def test_the_predictive_validation_scores_each_game_with_the_constants_of_the_other_games() -> None:
    frame = later_points(
        [
            (1, True, False, 3.0),
            (1, True, False, 3.0),
            (2, True, False, 0.0),
            (2, True, False, 0.0),
            (3, True, False, 0.0),
            (3, True, False, 3.0),
        ]
    )
    table = value_continuation.validate_predictive(frame, pd.Series(0.0, index=frame["episode_id"]))
    assert table["per_game"]["1"]["mse_r"] == pytest.approx((3.0 - 0.75) ** 2)
    assert table["per_game"]["2"]["mse_r"] == pytest.approx(2.25**2)
    assert table["per_game"]["3"]["mse_r"] == pytest.approx(2.25)
    assert table["per_game"]["1"]["mse_pooled"] == pytest.approx((3.0 - 0.75) ** 2)


def test_the_foul_version_of_the_drive_value_uses_free_throws_per_fouled_drive() -> None:
    rate = np.array([[0.2, 0.4], [0.3, 0.5]])
    foul_rate = np.array([[0.1, 0.2], [0.3, 0.4]])
    ratios = {"w": np.array([2.0, 2.5]), "f": np.array([0.11, 0.13]), "g": np.array([1.4, 1.6])}
    theta = value_drive.foul_theta_draws(rate, foul_rate, ratios, np.array([1, 0]))
    assert theta == pytest.approx(
        np.array([[0.2 * 2.5 + 0.1 * 1.6, 0.4 * 2.5 + 0.2 * 1.6], [0.3 * 2.0 + 0.3 * 1.4, 0.5 * 2.0 + 0.4 * 1.4]])
    )
    assert value_drive.foul_theta_draws(rate[0], foul_rate[0], ratios, np.array([1])) == pytest.approx(theta[0])


def test_the_gate_rule_is_strict_at_both_bounds_and_uses_the_t_quantile_of_the_games() -> None:
    assert gate_rule({1: 2.0, 2: 2.0})["passed"] is False
    assert gate_rule({1: 2.0, 2: 2.0})["difference"] == SMALL_ELPD_DIFFERENCE
    assert gate_rule({1: 2.5, 2: 2.5})["passed"] is True
    assert gate_rule({1: 0.0, 2: 0.0})["passed"] is False
    three_games = {1: 1.0, 2: 3.0, 3: 5.0}
    result = gate_rule(three_games)
    assert result["difference"] == pytest.approx(9.0) and result["se"] == pytest.approx(np.sqrt(12.0))
    assert result["t_multiplier"] == pytest.approx(t_distribution.ppf(0.975, 2))
    assert 1.96 * result["se"] < result["difference"] < result["t_multiplier"] * result["se"]
    assert result["passed"] is False
    assert gate_rule({1: 2.0, 2: 3.0, 3: 4.0})["passed"] is True


def test_the_conditional_estimate_is_not_the_pooled_contrast_when_skill_goes_with_the_uncontested_share() -> None:
    rng = np.random.default_rng(0)
    skill = np.where(np.arange(400) < 200, 0.6, -1.2)
    n_1 = np.where(np.arange(400) < 200, 150, 30)
    n_0 = np.where(np.arange(400) < 200, 30, 150)
    frame = pd.DataFrame(
        {
            "n_1": n_1,
            "y_1": rng.binomial(n_1, 1 / (1 + np.exp(-(skill + 0.25)))),
            "n_0": n_0,
            "y_0": rng.binomial(n_0, 1 / (1 + np.exp(-skill))),
        }
    )
    made_1, made_0 = frame["y_1"].sum() / frame["n_1"].sum(), frame["y_0"].sum() / frame["n_0"].sum()
    pooled = float(np.log(made_1 / (1 - made_1)) - np.log(made_0 / (1 - made_0)))
    estimate = value_label.conditional_ml(value_label.conditional_tables(frame))
    assert abs(estimate.delta - 0.25) < 3 * estimate.se
    assert abs(pooled - 0.25) > 1.0 and abs(pooled - estimate.delta) > 1.0


def test_the_agreement_bound_is_the_bonferroni_quantile_over_the_three_compared_quantities() -> None:
    assert value_label.AGREEMENT_QUANTITIES == 3
    assert value_label.AGREEMENT_Z == pytest.approx(2.394, abs=5e-4)


def test_a_point_value_with_exactly_the_minimum_number_of_episodes_keeps_its_own_category() -> None:
    assert value_pass.merge_categories(np.array([0.0] * 6 + [2.0] * 6), 6) == ((0.0,), (2.0,))
    assert value_pass.merge_categories(np.array([0.0] * 6 + [2.0] * 5), 6) == ((0.0, 2.0),)


def test_one_passing_comparison_supports_the_state_dependent_pass_value_and_a_fit_that_did_not_converge_does_not() -> None:
    passed, failed = {"passed": True, "converged": True}, {"passed": False, "converged": True}
    one = value_pass.pass_statement({"PV1_vs_PV0": passed, "PV2_vs_PV1": failed}, None, None)
    assert one == {"outcome": "supported", "sentence": value_pass.STATE_DEPENDENT, "deliver_pv2": True}
    other = value_pass.pass_statement({"PV1_vs_PV0": failed, "PV2_vs_PV1": passed}, None, None)
    assert other["outcome"] == "supported"
    assert value_pass.pass_statement({"PV1_vs_PV0": failed, "PV2_vs_PV1": failed}, None, None)["outcome"] == "not supported"
    unconverged = {"passed": False, "converged": False}
    assert value_pass.pass_statement({"PV1_vs_PV0": passed, "PV2_vs_PV1": unconverged}, None, None)["deliver_pv2"] is False


def test_a_game_drawn_twice_enters_the_mapping_resample_twice() -> None:
    frame = pd.DataFrame({"gameId": [1, 1, 2], "gap": [3.0, 4.0, 9.0], "contested": [True, False, False]})
    sample = value_mapping.resample_frame(frame, [1, 1, 2])
    assert sample["gap"].tolist() == [3.0, 4.0, 3.0, 4.0, 9.0]
    assert value_mapping.resample_frame(frame, [2, 2, 7])["gap"].tolist() == [9.0, 9.0]
