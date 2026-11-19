from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom

from advantage_race.race_data import NONE
from advantage_race.race_report import gate_outcome, race_label
from advantage_race.race_simulation import (
    anticipate,
    calibration_threshold,
    event_aligned_excess,
    gate_rule,
    moment_group_sd,
    paired,
    pooled_baseline,
    t_multiplier,
)

CALIBRATED = {"calibrated": True}
PASS = {"passed": True}
NOT_EXCLUDED = {"label_excluded": False}


def test_the_rule_multiplier_and_the_calibration_threshold_come_from_their_distributions() -> None:
    assert t_multiplier(10) == pytest.approx(2.2622, abs=1e-4)
    assert calibration_threshold(100) == 6
    assert binom.sf(5, 100, 0.025) == pytest.approx(0.0399, abs=1e-4)
    assert binom.sf(4, 100, 0.025) > 0.05


def test_gate_rule_needs_more_than_four_and_more_than_t_times_the_se() -> None:
    steady = {game: 1.0 for game in range(10)}
    assert gate_rule(steady)["difference"] == pytest.approx(10.0)
    assert not gate_rule({game: 0.39 for game in range(10)})["passed"]
    assert gate_rule({game: 1.0 + 0.01 * game for game in range(10)})["passed"]
    noisy = {game: (30.0 if game == 0 else -2.0) for game in range(10)}
    assert gate_rule(noisy)["difference"] > 4
    assert not gate_rule(noisy)["passed"]


def test_gate_outcomes_are_evaluated_in_the_declared_order() -> None:
    assert gate_outcome(False, {"calibrated": False}, False, PASS) == "inconclusive (convergence)"
    assert gate_outcome(True, {"calibrated": False}, True, PASS) == "inconclusive (rule not calibrated)"
    assert gate_outcome(True, CALIBRATED, False, PASS) == "inconclusive (rule not calibrated)"
    assert gate_outcome(True, CALIBRATED, True, PASS) == "pass"
    assert gate_outcome(True, CALIBRATED, True, {"passed": False}) == "fail"


def test_race_signal_needs_the_commit_and_lag_rules_and_a_clean_anticipation_simulation() -> None:
    assert race_label("pass", True, NOT_EXCLUDED, PASS, PASS, True) == "race signal"
    assert race_label("pass", True, NOT_EXCLUDED, {"passed": False}, PASS, True).startswith("predictive; compatible")
    assert race_label("pass", True, NOT_EXCLUDED, PASS, PASS, False).startswith("predictive; compatible")
    assert race_label("pass", True, {"label_excluded": True}, PASS, PASS, True).startswith("predictive; anticipation not excluded")
    assert race_label("pass", False, NOT_EXCLUDED, PASS, PASS, True).startswith("predictive; label not awarded")
    assert race_label("fail", True, NOT_EXCLUDED, PASS, PASS, True).startswith("not applicable")


def test_paired_comparison_is_unavailable_when_a_fold_is_missing() -> None:
    scores = [{"game": game, "model": model, "elpd": 1.0, "converged": True} for game in (1, 2) for model in ("A", "B")]
    assert paired(scores[:-1], "A", "B")["available"] is False
    assert paired(scores, "A", "B")["converged"] is True


def anticipation_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "episode_id": ["a"] * 5 + ["b"] * 3,
            "game_id": 1,
            "row": [0, 1, 2, 3, 4, 0, 1, 2],
            "gap": [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 5.0, 5.0],
            "defender_part": 0.0,
            "receiver_part": 0.0,
            "approach_speed": 0.0,
            "cause": [NONE, NONE, NONE, NONE, "shoot", NONE, NONE, "pass"],
        }
    )


def test_anticipation_shifts_only_the_window_before_each_decision_and_moves_the_gap_consistently() -> None:
    excess = {"defender_part": np.array([[1.0, 2.0, 3.0], [0.5, 0.5, 0.5]]), "receiver_part": np.zeros((2, 3))}
    result = anticipate(anticipation_rows(), excess, ("shoot", "pass"), np.array([3]), 0.1, np.random.default_rng(0))
    first = result.primary[result.primary["episode_id"].eq("a")]
    assert first["defender_part"].tolist() == [0.0, 0.0, 3.0, 2.0, 1.0]
    assert first["approach_speed"].tolist() == first["defender_part"].tolist()
    assert np.allclose(first["gap"].to_numpy(), [10.0, 9.0, 8.0 - 0.3, 7.0 - 0.5, 6.0 - 0.6])
    commit = result.commit[result.commit["episode_id"].eq("a")]
    assert commit["row"].tolist() == [0, 1, 2]
    assert commit["cause"].tolist() == [NONE, NONE, "shoot"]
    second = result.commit[result.commit["episode_id"].eq("b")]
    assert second["cause"].tolist() == [NONE, NONE, "pass"]


def test_a_shot_whose_window_starts_before_the_catch_leaves_the_commit_risk_set() -> None:
    excess = {"defender_part": np.zeros((2, 8)), "receiver_part": np.zeros((2, 8))}
    result = anticipate(anticipation_rows(), excess, ("shoot", "pass"), np.array([8]), 0.1, np.random.default_rng(0))
    assert "a" not in set(result.commit["episode_id"])
    none = anticipate(anticipation_rows(), excess, ("shoot", "pass"), np.array([0]), 0.1, np.random.default_rng(0))
    assert none.commit[none.commit["episode_id"].eq("a")]["cause"].tolist()[-1] == "shoot"


def test_event_aligned_excess_is_the_mean_deviation_from_the_row_mean_before_decisions() -> None:
    rows = pd.DataFrame(
        {
            "episode_id": ["a", "a", "b", "b"],
            "row": [0, 1, 0, 1],
            "defender_part": [1.0, 3.0, 3.0, 5.0],
            "receiver_part": [0.0, 0.0, 0.0, 0.0],
            "cause": [NONE, "shoot", NONE, NONE],
        }
    )
    excess = event_aligned_excess(rows, ("shoot",), 3)
    assert excess["defender_part"][0].tolist() == [-1.0, -1.0, 0.0]


def test_pooled_baseline_uses_the_finest_runs_with_a_finite_logit() -> None:
    rows = pd.DataFrame(
        {
            "row": [0, 0, 0, 1, 1, 2, 2, 2],
            "cause": ["shoot", NONE, NONE, NONE, NONE, "shoot", "shoot", NONE],
        }
    )
    baseline = pooled_baseline(rows, ("shoot",), 3)
    assert baseline[0, 0] == pytest.approx(np.log(1 / 2))
    assert baseline[0, 1] == pytest.approx(np.log(2 / 3))
    assert baseline[0, 2] == pytest.approx(np.log(2 / 3))
    assert np.isfinite(baseline).all()


def test_moment_group_sd_is_zero_without_between_level_variation() -> None:
    rows = pd.DataFrame({"episode_id": [f"e{i}" for i in range(40)], "cause": ["shoot", NONE, NONE, NONE] * 10})
    table = pd.DataFrame({"episode_id": rows["episode_id"], "zone": ["a", "a", "a", "a", "b", "b", "b", "b"] * 5})
    assert moment_group_sd(rows, table, ("shoot",), "zone")[0] == 0.0


def seed_item(passed: bool, failed: bool, events: int = 100) -> dict[str, object]:
    return {"gate": {"passed": passed}, "failed": failed, "counts": {"events": events}}


def test_failed_null_seeds_count_as_passes_and_can_decalibrate_the_rule() -> None:
    from advantage_race.race_report import null_summary

    threshold = calibration_threshold(100)
    items = [seed_item(False, False)] * (100 - threshold) + [seed_item(False, True)] * threshold
    summary = null_summary(items, 100)
    assert summary["passes"] == 0 and summary["failed_seeds_counted_as_passes"] == threshold
    assert not summary["calibrated"]
    assert null_summary([seed_item(False, False)] * 100, 100)["calibrated"]


def test_failed_anticipation_seeds_count_as_awarded_labels() -> None:
    from advantage_race.race_report import anticipation_summary

    def item(label: bool, failed: bool) -> dict[str, object]:
        outcome = {"passed": label}
        return {"label": label, "failed": failed, "gate": outcome, "lag": outcome, "commit": outcome, "clipped_gaps": 0}

    threshold = calibration_threshold(100)
    items = [item(False, False)] * (100 - threshold) + [item(False, True)] * threshold
    summary = anticipation_summary(items, 100)
    assert summary["label_awarded"] == 0 and summary["count"] == threshold and summary["label_excluded"]


def recovery_item(seed: int, error: float, converged: bool = True) -> dict[str, object]:
    item: dict[str, object] = {"seed": seed, "converged": converged, "max_laml_decrease": 0.0}
    if converged:
        item.update({"estimate": [[error, -error]], "truth": [[0.0, 0.0]], "se": [[1.0, 1.0]]})
    return item


def test_a_failed_map_recovery_seed_fails_v4_instead_of_being_dropped() -> None:
    from advantage_race.race_report import recovery_summary

    errors = np.random.default_rng(0).normal(size=30)
    clean = recovery_summary([recovery_item(seed, error) for seed, error in enumerate(errors)], [], ("x", "y"))
    assert clean["unbiased"] and clean["failed_seeds"] == 0
    with_failure = recovery_summary(
        [recovery_item(seed, error) for seed, error in enumerate(errors)] + [recovery_item(30, 0.0, converged=False)], [], ("x", "y")
    )
    assert with_failure["failed_seeds"] == 1 and with_failure["converged"] == 30
    assert not with_failure["unbiased"]


def test_an_integration_seed_with_a_missing_nuts_fold_does_not_agree() -> None:
    from advantage_race.race_report import integration_summary

    map_item = {"gate": {"difference": 10.0, "converged": True}}
    complete = [
        {"process": "null", "seed": 0, "game": game, "model": model, "elpd": 5.0 if model == "A" else 0.0, "converged": True}
        for game in ("1", "2")
        for model in ("A", "B")
    ]
    assert integration_summary({("null", 0): map_item}, complete)[0]["agree"]
    missing = integration_summary({("null", 0): map_item}, complete[:-1])[0]
    assert not missing["agree"] and not missing["nuts_converged"]
    failed_map = integration_summary({("null", 0): {"gate": {"difference": 10.0, "converged": False}}}, complete)[0]
    assert not failed_map["agree"]


def test_the_gate_needs_every_one_of_its_nuts_fits() -> None:
    from advantage_race.race_report import gate_fits_converged

    passed = {"diagnostics": {"passed": True}}
    results = {("nuts", "primary", model, game): passed for model in ("A", "B") for game in ("full", "1", "2")}
    assert gate_fits_converged(results, 2)
    assert not gate_fits_converged({label: item for label, item in results.items() if label[3] != "2"}, 2)
    assert not gate_fits_converged({**results, ("nuts", "primary", "A", "1"): {"diagnostics": {"passed": False}}}, 2)


def test_the_anticipation_simulation_gives_b_the_same_shifted_starting_state_as_a() -> None:
    from advantage_race.race_report import anticipation_data

    rows = anticipation_rows().assign(
        episode_id=["a"] * 5 + ["b"] * 3, cause=[NONE, NONE, NONE, NONE, "shoot", NONE, NONE, "pass"], defenderId=7
    )
    table = pd.DataFrame(
        {
            "episode_id": ["a", "b"],
            "game_id": 1,
            "first_gap": [10.0, 5.0],
            "log1p_first_gap": np.log1p([10.0, 5.0]),
            "approach_speed_at_catch": 0.0,
            "defender_part_at_catch": 0.0,
            "defenderId": 7,
        }
    )
    excess = {"defender_part": np.array([[1.0, 2.0, 3.0], [0.5, 0.5, 0.5]]), "receiver_part": np.zeros((2, 3))}
    anticipated = anticipate(rows, excess, ("shoot", "pass"), np.array([3]), 0.1, np.random.default_rng(0))
    frames = anticipation_data(anticipated, table)
    for frame_rows, frame_table in ((frames.rows, frames.table), (frames.commit_rows, frames.commit_table)):
        first = frame_rows[frame_rows["row"].eq(0)].set_index("episode_id").loc[frame_table["episode_id"]]
        assert np.allclose(frame_table["first_gap"], first["gap"])
        assert np.allclose(frame_table["log1p_first_gap"], np.log1p(first["gap"]))
        assert np.allclose(frame_table["approach_speed_at_catch"], first["approach_speed"])
        assert np.allclose(frame_table["defender_part_at_catch"], first["defender_part"])
    b_row0 = frames.rows[(frames.rows["episode_id"] == "b") & frames.rows["row"].eq(0)].iloc[0]
    assert b_row0["gap"] < 5.0 and frames.table.set_index("episode_id").loc["b", "first_gap"] == b_row0["gap"]
