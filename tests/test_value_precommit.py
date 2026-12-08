from __future__ import annotations

import json
import tracemalloc
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from advantage_race import (
    cli,
    value_continuation,
    value_drive,
    value_frozen,
    value_label,
    value_mapping,
    value_markdown,
    value_outputs,
    value_pass,
    value_report,
    value_shots,
)
from advantage_race.closing_model import SamplerSettings
from advantage_race.race_simulation import calibration_threshold
from advantage_race.value_continuation import DELIVERED_HORIZON, POSSESSION, Rho
from advantage_race.value_mapping import SCENARIOS, GapMapping, fit_mapping, scenario_curve
from advantage_race.value_numeric import expit
from advantage_race.value_report import RELEASE, jsonable
from advantage_race.value_synthetic import synthetic_value_data
from tests import race_tasks
from tests.test_value_completion import frozen_frame, positions_for
from tests.test_value_pass import synthetic_passes
from tests.test_value_review import (
    EXCLUDING,
    PASSING,
    RESAMPLES,
    curve_frame,
    curve_inputs,
    label_continuation,
    label_results,
    label_run,
    label_simulations,
)
from tests.value_fixtures import planted_cells

QUADRATURE_TEST_BUDGET = 1 << 20
SETTINGS = SamplerSettings(chains=1, warmup=10, draws=10, seed=0, target_accept=0.8, max_draws=10, max_target_accept=0.9)


def wide_tables() -> value_label.Tables:
    return value_label.conditional_tables(planted_cells(60, 0.3, 4, attempts=(30, 30)))


def test_a_quadrature_block_stays_within_the_memory_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    tables = wide_tables()
    monkeypatch.setattr(value_label, "QUADRATURE_BLOCK_BYTES", QUADRATURE_TEST_BUDGET)
    block = value_label.block_points(tables)
    assert block * tables.log_coefficient.size * np.dtype(float).itemsize <= QUADRATURE_TEST_BUDGET
    mode = value_label.posterior_mode(tables)
    tracemalloc.start()
    value_label.posterior_limits(tables, mode.delta, mode.se)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 16 * QUADRATURE_TEST_BUDGET


def test_the_quadrature_in_blocks_equals_the_point_by_point_reference_bit_for_bit(monkeypatch: pytest.MonkeyPatch) -> None:
    tables = wide_tables()
    blocked = value_label.quadrature_posterior(tables)
    monkeypatch.setattr(value_label, "block_points", lambda _: 1)
    assert value_label.quadrature_posterior(tables) == blocked


def bias_replicate(
    phi: tuple[float, float], slope: tuple[float, float], difference: tuple[float, float], fit_converged: bool, gate_converged: bool
) -> dict[str, object]:
    item: dict[str, object] = {"seed": 0}
    for index, name in enumerate(("unperturbed", "perturbed")):
        passed = gate_converged and difference[index] > 4
        item[name] = {
            "converged": fit_converged,
            "phi_per_log_unit": {"phi_three": phi[index]},
            "dv_dd": {"three": slope[index]},
            "gate": {"passed": passed, "difference": difference[index] if gate_converged else float("nan"), "converged": gate_converged},
        }
    return json.loads(json.dumps(value_report.jsonable(item)))


def test_a_bias_replicate_whose_gate_or_fit_did_not_converge_is_skipped_and_counted() -> None:
    results = {
        ("map", "bias", "V1", 0): bias_replicate((0.5, 0.3), (0.02, 0.01), (6.0, 2.0), True, True),
        ("map", "bias", "V1", 1): bias_replicate((0.5, 0.1), (0.02, 0.0), (8.0, 5.0), True, False),
        ("map", "bias", "V1", 2): bias_replicate((0.5, 9.0), (0.02, 9.0), (10.0, 6.0), False, True),
    }
    tracking = value_report.bias_section(results, None)["V1"]
    assert tracking["fit_not_converged"] == 1 and tracking["gate_not_converged"] == 1
    assert tracking["slope_shift_per_log_unit"]["phi_three"]["mean"] == pytest.approx(-0.3)
    assert tracking["slope_shift_per_log_unit"]["phi_three"]["n"] == 2
    assert tracking["value_slope_shift"]["three"]["mean"] == pytest.approx(-0.015)
    assert tracking["held_out_difference_shift"]["mean"] == pytest.approx(-4.0)
    assert tracking["held_out_difference_shift"]["n"] == 2
    assert tracking["gate_passes"] == {"unperturbed": 2, "perturbed": 1}


def mapping_entry(delta: float, slope: float, converged: bool = True) -> dict[str, object]:
    mapping = GapMapping(delta, 1.5, slope, 1.2, 1.2 + delta, (1.0, 9.0), 100, 60, converged)
    return {"delta": delta, "slope": slope, "intercept": 1.5, "converged": converged, "mapping": jsonable(asdict(mapping))}


def test_the_mapping_bias_reports_the_shift_of_both_scenario_curves() -> None:
    results = {
        ("map", "bias", "mapping", RELEASE, 0): {"unperturbed": mapping_entry(0.6, -1.4), "perturbed": mapping_entry(0.5, -1.0)},
        ("map", "bias", "mapping", RELEASE, 1): {"unperturbed": mapping_entry(0.6, -1.4), "perturbed": mapping_entry(0.4, -0.8)},
        ("map", "bias", "mapping", RELEASE, 2): {"unperturbed": mapping_entry(0.6, -1.4), "perturbed": mapping_entry(0.1, -9.0, False)},
    }
    gaps = np.array([2.0, 4.0, 7.0])
    inputs = value_report.MappingCurveInputs(estimate=(0.3, 0.33), rho=(0.4, 0.1), gaps={RELEASE: gaps})
    section = value_report.bias_section(results, None, inputs)
    assert section["mapping"][RELEASE]["delta"]["mean"] == pytest.approx(-0.15)
    assert section["mapping_not_converged"][RELEASE] == 1
    curves = section["mapping_curves"][RELEASE]
    assert curves["gap_ft"] == pytest.approx(gaps.tolist()) and curves["horizon"] == DELIVERED_HORIZON
    for scenario in SCENARIOS:
        expected = []
        for item in list(results.values())[:2]:
            moved, base = (
                scenario_curve(scenario, GapMapping(**{**item[name]["mapping"], "support": (1.0, 9.0)}), 0.3, 0.33, gaps, (0.4, 0.1))
                for name in ("perturbed", "unperturbed")
            )
            expected.append(np.asarray(moved["slope_h_fg"]) - np.asarray(base["slope_h_fg"]))
        shift = curves[scenario]["slope_h_fg"]
        assert [entry["mean"] for entry in shift] == pytest.approx(np.mean(expected, axis=0).tolist())
        assert all(entry["n"] == 2 for entry in shift)
        assert set(curves[scenario]) == {"value_h_fg", "slope_h_fg"}


def test_every_nuts_task_runs_in_a_fresh_worker_and_the_value_command_defaults_to_two_workers(tmp_path: Path) -> None:
    pending: value_report.Pending = {}
    for engine in ("nuts", "map"):
        for index in range(3):
            name = f"{engine}{index}"
            pending[(engine, name)] = (race_tasks.process, (name,), tmp_path / f"{name}.json", engine)
    results = value_report.run_tasks(pending, value_report.ValueConfig(SETTINGS, 1, 1), lambda _: None)
    nuts = {results[("nuts", f"nuts{index}")]["pid"] for index in range(3)}
    mapped = {results[("map", f"map{index}")]["pid"] for index in range(3)}
    assert len(nuts) == 3 and len(mapped) == 1
    assert cli.build_parser().parse_args(["value"]).workers == value_report.NUTS_WORKERS == 2


def recovery_seeds(bias: float, failed: int, seeds: int = 40) -> list[dict[str, object]]:
    rng = np.random.default_rng(7)
    items = []
    for seed in range(seeds):
        error = rng.normal(0.0, 0.1, 2)
        converged = seed >= failed
        items.append(
            {
                "converged": converged,
                "phi_per_log_unit": {"phi_two": 0.3 + error[0] + bias if converged else 99.0, "phi_three": 0.5 + error[1]},
                "phi_standard_error_per_log_unit": {"phi_two": 0.1, "phi_three": 0.1},
                "true_phi_per_log_unit": {"phi_two": 0.3, "phi_three": 0.5},
            }
        )
    return items


def test_e4_excludes_the_map_fits_that_did_not_converge_counts_them_and_tests_every_coefficient_at_family_005() -> None:
    configurations = {
        name: recovery_seeds(0.0, failed) for name, failed in zip(value_report.RECOVERY_CONFIGURATIONS, (2, 0, 1), strict=True)
    }
    recovery = value_report.recovery_validation(configurations)
    assert recovery["passed"] and recovery["failed_seeds"] == 3
    assert recovery["not_converged"] == dict(zip(value_report.RECOVERY_CONFIGURATIONS, (2, 0, 1), strict=True))
    assert recovery["seeds"] == {name: 40 for name in value_report.RECOVERY_CONFIGURATIONS}
    assert len(recovery["tests"]) == 6 and recovery["family_size"] == 6
    p_values = [test["p_value"] for test in recovery["tests"]]
    assert [test["rejected"] for test in recovery["tests"]] == [value < 0.05 / 6 for value in p_values]
    biased = value_report.recovery_validation({**configurations, "V1|all|half": recovery_seeds(0.2, 1)})
    assert not biased["passed"]
    untested = value_report.recovery_validation({**configurations, "V1|all|half": recovery_seeds(0.0, 39)})
    assert not untested["passed"] and untested["failed_seeds"] == 42


def test_the_simulated_tracking_rule_counts_passes_over_the_converged_seeds_with_the_others_beside() -> None:
    items = []
    for passed, converged in ((True, True), (True, True), (False, True), (False, True), (False, False), (False, False)):
        items.append(
            {
                "converged": True,
                "phi_per_log_unit": {"phi_three": 0.1},
                "true_phi_per_log_unit": {"phi_three": 0.1},
                "gate": {"passed": passed, "difference": 1.0 if converged else None, "converged": converged},
            }
        )
    summary = value_report.tracking_summary(items)
    assert summary["gate_passes"] == 2 and summary["gate_seeds"] == 4 and summary["gate_not_converged"] == 2
    assert summary["calibration_threshold"] == calibration_threshold(4)


def test_a_bootstrap_resample_without_a_linked_fouled_three_leaves_only_the_free_throw_quantities_out() -> None:
    reference = value_report.tracking_curves(**curve_inputs())
    inputs = curve_inputs()
    inputs["bootstrap"][0]["free_throws"]["three"]["m_ft"] = None
    curves = value_report.tracking_curves(**inputs)
    assert curves["m_ft_undefined"] == {"two": 0, "three": 1}
    for name in ("two", "three"):
        assert curves[name]["v_fg"] == reference[name]["v_fg"] and curves[name]["p_made"] == reference[name]["p_made"]
    assert curves["three"]["v_pts"]["estimate"] == reference["three"]["v_pts"]["estimate"]
    assert np.all(np.isfinite(curves["three"]["v_pts"]["low"])) and curves["three"]["v_pts"]["low"] != reference["three"]["v_pts"]["low"]


def test_the_tracking_curves_say_that_the_nuts_point_can_fall_outside_its_map_interval() -> None:
    curves = value_report.tracking_curves(**curve_inputs())
    assert value_report.POINT_OUTSIDE_INTERVAL_NOTE in curves["caveats"]
    report = "\n".join(value_markdown.curve_lines(curves))
    assert value_report.POINT_OUTSIDE_INTERVAL_NOTE in report and "free-throw constant undefined" in report


def test_the_step_6_digest_covers_the_numerical_outputs_module(monkeypatch: pytest.MonkeyPatch) -> None:
    names = {path.name for path in value_report.source_files()}
    assert "value_outputs.py" in names and not {"cli.py", "value_markdown.py", "value_synthetic.py"} & names
    before = value_report.code_digest()
    target = Path(value_report.__file__).with_name("value_outputs.py")
    original = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda path: original(path) + b"\n" if path == target else original(path))
    assert value_report.code_digest() != before


def possession_passes() -> pd.DataFrame:
    frame = synthetic_passes(400, 3)
    possession = np.arange(len(frame)) // 2
    return frame.assign(gameId=frame["gameId"].to_numpy()[possession * 2], possessionId=[f"p{value}" for value in possession])


def test_the_null_of_the_pass_rule_draws_one_outcome_per_possession_and_keeps_the_episode_draw_beside_it() -> None:
    frame = possession_passes()
    column = value_pass.point_column(POSSESSION)
    points = frame[column].to_numpy(dtype=float)
    shared = value_pass.simulated_points(frame, POSSESSION, value_pass.NULL_BY_POSSESSION, np.random.default_rng(1))
    assert np.array_equal(shared[0::2], shared[1::2]) and set(shared) <= set(points)
    assert len(np.unique(shared)) > 1
    iid = value_pass.simulated_points(frame, POSSESSION, value_pass.NULL_BY_EPISODE, np.random.default_rng(1))
    assert np.array_equal(iid, np.random.default_rng(1).choice(points, size=len(points), replace=True))
    categories = ((0.0,), (2.0,), (3.0,))
    for unit in value_pass.NULL_UNITS:
        item = value_pass.null_simulation_job(value_pass.NullSimulationJob(frame, POSSESSION, categories, np.random.SeedSequence(0), unit))
        assert item["unit"] == unit and set(item["passed"]) == {"PV1_vs_PV0", "PV2_vs_PV1"}
        assert value_pass.null_summary([item])["unit"] == unit
    results = {
        ("map", "simulation", "pass", POSSESSION, 0): {**item, "unit": value_pass.NULL_BY_POSSESSION},
        ("map", "simulation", "pass_iid", POSSESSION, 0): {**item, "unit": value_pass.NULL_BY_EPISODE},
    }
    nulls = value_report.pass_nulls(results)
    assert nulls["pass"][POSSESSION]["unit"] == value_pass.NULL_BY_POSSESSION
    assert nulls["pass_episode_iid"][POSSESSION]["unit"] == value_pass.NULL_BY_EPISODE


def test_a_pass_without_a_possession_cannot_be_drawn_by_possession() -> None:
    frame = possession_passes()
    frame.loc[3, "possessionId"] = None
    with pytest.raises(ValueError, match="possession"):
        value_pass.simulated_points(frame, POSSESSION, value_pass.NULL_BY_POSSESSION, np.random.default_rng(1))


def test_the_synthetic_data_exercise_a_made_three_that_continues_and_passes_that_share_a_possession() -> None:
    data, _ = synthetic_value_data(0)
    episodes = data.shot_episodes
    assert (episodes["three"] & episodes["made"] & episodes["continuing"] & (episodes["later_points"] > 0)).any()
    passes = data.passes
    possessions = passes.groupby(["gameId", "possessionId"]).size()
    assert len(possessions) < len(passes) and (possessions > 1).any()
    assert passes.groupby("possessionId")["gameId"].nunique().max() == 1


class StubFit:
    def __init__(self, draws: np.ndarray) -> None:
        self.samples = {name: draws for name in ("delta", "kappa", "tau", "beta", "omega")}


def stub_diagnostics(_: object) -> dict[str, object]:
    return {"passed": True, "outcome": "pass", "max_rhat": 1.0, "runtime_s": 0.0}


def test_a_label_fold_is_scored_on_its_held_out_players_only(monkeypatch: pytest.MonkeyPatch) -> None:
    cells = planted_cells(80, 0.4, 2)
    draws = np.linspace(0.1, 0.7, 50)
    trained: list[np.ndarray] = []

    def fit(tables: value_label.Tables, _: object) -> StubFit:
        trained.append(tables.players)
        return StubFit(draws)

    monkeypatch.setattr(value_report, "fit_contrast_nuts", fit)
    monkeypatch.setattr(value_report, "diagnostics_summary", stub_diagnostics)
    part = value_label.contrast_folds(cells)[3]
    result = value_report._contrast_job(cells, SETTINGS, 3, False)
    assert set(trained[0]) == set(part.train.index) and not set(trained[0]) & set(part.test.index)
    assert result["players"] == len(part.test)
    expected = value_label.draws_fold_difference(draws, value_label.conditional_tables(part.test))
    assert result["difference"] == pytest.approx(expected)
    assert result["difference"] != pytest.approx(value_label.draws_fold_difference(draws, value_label.conditional_tables(part.train)))


@pytest.mark.parametrize("between_within", [True, False])
def test_the_companion_models_of_a_fold_never_train_on_its_held_out_players(monkeypatch: pytest.MonkeyPatch, between_within: bool) -> None:
    cells = planted_cells(80, 0.4, 2)
    seen: list[pd.DataFrame] = []

    def fit(train: pd.DataFrame, _: object) -> StubFit:
        seen.append(train)
        return StubFit(np.linspace(0.0, 1.0, 20))

    monkeypatch.setattr(value_report, "fit_between_within", fit)
    monkeypatch.setattr(value_report, "fit_random_intercept", fit)
    monkeypatch.setattr(value_report, "diagnostics_summary", stub_diagnostics)
    part = value_label.contrast_folds(cells)[5]
    result = value_report._companion_job(cells, SETTINGS, between_within, 5)
    assert set(seen[0].index) == set(part.train.index) and not set(seen[0].index) & set(part.test.index)
    assert result["training_players"] == len(part.train) and result["held_out_players"] == len(part.test)


def test_the_player_weighted_interval_adds_the_made_continuation_in_each_resample() -> None:
    weighted = np.array([0.10, 0.12, 0.14, 0.16, 0.18])
    rho_draws = pd.DataFrame({"three_miss": [0.4, 0.3, 0.5, 0.35, 0.45], "three_made": [0.1, 0.2, 0.05, 0.15, 0.1]})
    result = value_report.weighted_points(0.12, weighted, Rho(0.4, 0.1), rho_draws)
    factor = (3.0 - rho_draws["three_miss"].to_numpy() + rho_draws["three_made"].to_numpy()) / 3.0
    assert result["delta_pts_h"]["estimate"] == pytest.approx(0.12 * 0.9)
    assert result["bootstrap"]["delta_pts_h"] == pytest.approx(weighted * factor)
    expected = np.quantile(weighted * factor, [0.025, 0.975])
    assert [result["delta_pts_h"]["low"], result["delta_pts_h"]["high"]] == pytest.approx(expected.tolist())


def test_lc_m_far_below_the_conditional_estimate_disagrees_and_within_the_tolerance_agrees() -> None:
    assert value_report.between_within_disagrees({"delta": {"mean": 0.1}}, 0.5, 0.2) is True
    assert value_report.between_within_disagrees({"delta": {"mean": 0.9}}, 0.5, 0.2) is True
    assert value_report.between_within_disagrees({"delta": {"mean": 0.45}}, 0.5, 0.2) is False
    assert value_report.between_within_disagrees({"delta": {"mean": 0.1}}, 0.5, None) is None


class ChainFit:
    def __init__(self, draws: np.ndarray) -> None:
        self.samples = {"delta": draws.reshape(-1)}
        self.draws = draws

    def by_chain(self, _: str) -> np.ndarray:
        return self.draws


def test_one_quantity_outside_its_tolerance_makes_the_nuts_and_quadrature_posteriors_disagree() -> None:
    draws = np.random.default_rng(3).normal(0.4, 0.1, (4, 1000))
    flat = draws.reshape(-1)
    low, high = np.quantile(flat, [0.025, 0.975])
    matched = value_label.Posterior(0.4, 0.1, float(flat.mean()), float(low), float(high))
    assert value_label.agreement(ChainFit(draws), matched)["agrees"]
    shifted = value_label.Posterior(0.4, 0.1, float(flat.mean()), float(low), float(high) + 0.2)
    result = value_label.agreement(ChainFit(draws), shifted)
    assert result["quantities"]["mean"]["within"] and not result["quantities"]["high"]["within"] and not result["agrees"]


def prediction_shots() -> pd.DataFrame:
    return pd.DataFrame(
        {"id": [f"s{index}" for index in range(8)], "gameId": [1, 1, 1, 1, 2, 2, 2, 2], "outcome": [1, 0, 1, 0, 1, 1, 0, 0]}
    )


def test_b0_minus_l0_is_the_hierarchical_score_minus_the_location_only_score_on_the_shots_both_scored() -> None:
    shots = prediction_shots()
    baseline = {f"s{index}": value for index, value in enumerate((0.7, 0.3, 0.6, 0.4, 0.8, 0.6, 0.4, 0.3))}
    literal = {"M0": {f"s{index}": 0.5 for index in range(6)}, "M1": {f"s{index}": 0.5 for index in (0, 1, 2, 3, 4, 5, 6, 7)}}
    result = value_report.location_only_comparison(baseline, literal, shots)
    assert result["shots"] == 6
    shared = [f"s{index}" for index in range(6)]
    own = value_report.log_scores(baseline, shots, shared)
    other = value_report.log_scores(literal["M0"], shots, shared)
    assert result["difference"] == pytest.approx(sum(own[game] - other[game] for game in own))
    assert result["difference"] > 0
    sources = dict(value_report.calibration_sources({"s0": 0.1}, {"s0": 0.2}, literal, {"predictions": {}, "raw_score": {}}))
    assert sources["M1"] is literal["M1"] and sources["B0"] == {"s0": 0.2} and sources["V1"] == {"s0": 0.1}


def test_the_unperturbed_mapping_of_a_bias_replicate_is_the_fit_on_the_tracked_gaps() -> None:
    data, episodes = synthetic_value_data(6, shots=400, drives=100, passes=100, games=4, players=16)
    inputs = value_report.prepare(data, episodes, value_report.ValueConfig(SETTINGS, 1, 1, bootstrap_resamples=2))
    frame = value_report.mapping_bias_frame(inputs, RELEASE)
    item = value_report._mapping_bias_job(frame, inputs.positions.assign(sigma=2.0), 4)
    plain = fit_mapping(frame.drop(columns=["id"]))
    assert item["unperturbed"]["delta"] == pytest.approx(plain.delta) and item["unperturbed"]["slope"] == pytest.approx(plain.slope)
    assert item["perturbed"]["delta"] != pytest.approx(plain.delta)


def test_the_truth_of_the_m2_bias_replicate_is_the_frozen_m2_at_its_maximiser() -> None:
    frame = frozen_frame(5, n=500, games=4)
    full = value_frozen.profile(frame)
    coefficients = full.fit.coefficients.tolist()
    item = value_report._frozen_bias_job(frame, positions_for(frame, 5, sigma=0.0), coefficients, full.maximiser, 3)
    rng = np.random.default_rng(3)
    probability = expit(value_frozen.design(frame, "M2", full.maximiser) @ np.asarray(coefficients, dtype=float))
    simulated = frame.assign(outcome=(rng.random(len(frame)) < probability).astype(float))
    expected = value_frozen.profile(simulated)
    assert item["unperturbed"]["maximiser"] == pytest.approx(expected.maximiser)
    assert item["unperturbed"]["gamma"] == pytest.approx(float(expected.fit.coefficients[-1]))


def test_every_bias_application_draws_from_its_own_stream() -> None:
    states = np.arange(100, 100 + len(value_report.BIAS_APPLICATIONS), dtype=np.uint32)
    seeds = [value_report.bias_seed(states, application) for application in value_report.BIAS_APPLICATIONS]
    assert seeds == list(range(100, 100 + len(value_report.BIAS_APPLICATIONS)))


def test_the_coverage_of_the_plateau_interval_is_the_share_of_covered_seeds() -> None:
    results = {
        ("map", "frozen", "coverage", 3.5, seed): {"plateau": 3.5, "resamples": 9, "covered": seed != 2, "failed_resamples": 0}
        for seed in range(4)
    }
    summary = value_report.coverage_summary(results)
    assert summary is not None and summary["3.5"]["covered"] == 3 and summary["3.5"]["coverage"] == pytest.approx(0.75)


def test_models_without_a_gap_or_with_another_outcome_have_no_value_slope() -> None:
    inputs = curve_inputs()
    assert value_report.value_slopes(curve_frame(3), {"F1": inputs["full"]["F1"]}) == {}


def test_a_summary_without_e4_uses_the_simulations() -> None:
    assert value_report.simulations_note({}) is None
    assert value_report.simulations_note({"engine_validation": {}}) is None


def test_the_posterior_mode_of_the_contrast_is_where_the_log_posterior_is_flat() -> None:
    tables = value_label.conditional_tables(planted_cells(6, 1.5, 8, attempts=(4, 4)))
    mode = value_label.posterior_mode(tables)
    step = 1e-5
    around = value_label.log_posterior(tables, np.array([mode.delta - step, mode.delta + step]))
    assert mode.converged and abs(float(around[1] - around[0]) / (2 * step)) < 1e-4
    assert abs(mode.delta - value_label.conditional_ml(tables).delta) > 1e-3


def test_a_fold_whose_contrast_is_exactly_zero_scores_zero_against_the_null() -> None:
    test = value_label.conditional_tables(planted_cells(12, 0.4, 9))
    assert value_label.draws_fold_difference(np.zeros(7), test) == pytest.approx(0.0, abs=1e-9)
    assert value_label.draws_fold_difference(np.full(7, 0.4), test) != pytest.approx(0.0, abs=1e-6)


def test_a_confirmed_contrast_of_exactly_zero_carries_no_headline() -> None:
    assert value_label.headline("confirmed", 0.0) is None


def test_the_percentile_interval_counts_only_the_finite_resamples() -> None:
    values = np.array([1.0, np.nan, 2.0, np.inf, 3.0])
    assert value_label.percentile_interval(values)["resamples"] == 3


def test_the_label_section_moves_the_uncontested_rate_by_the_fitted_contrast(monkeypatch: pytest.MonkeyPatch) -> None:
    contrast = pd.DataFrame({"delta": EXCLUDING, "p_con": [0.3] * RESAMPLES, "delta_pts": [0.1] * RESAMPLES})
    monkeypatch.setattr(value_report, "bootstrap_contrast", lambda cells, resamples: contrast)
    monkeypatch.setattr(value_report, "label_companions", lambda *arguments: {})
    run = label_run()
    continuation = label_continuation()
    section = value_report.label_section(run, label_results(run, PASSING), label_simulations(), continuation)
    delta = section["conditional_ml"]["delta"]
    p_con = section["p_con"]
    assert delta != 0
    assert section["p_unc"] == pytest.approx(expit(np.log(p_con / (1 - p_con)) + delta))
    rho = value_continuation.rho_of(continuation["cells"], "three")
    expected = value_continuation.contrast_points_h(section["p_unc"], p_con, rho, DELIVERED_HORIZON)
    assert section["delta_pts_h"]["estimate"] == pytest.approx(expected)
    p_unc_draws = expit(np.log(contrast["p_con"] / (1 - contrast["p_con"])) + contrast["delta"])
    r0 = (3.0 - continuation["draws"]["three_miss"]) * (p_unc_draws - contrast["p_con"])
    assert section["delta_pts_h_r0"]["low"] == pytest.approx(np.quantile(r0, 0.025))
    assert section["delta_pts_h_r0"]["high"] == pytest.approx(np.quantile(r0, 0.975))


def test_the_companion_models_report_their_shift_from_the_conditional_estimate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(value_report, "companion_folds", lambda *arguments: {})
    monkeypatch.setattr(value_report, "catch_and_shoot_adjustment", lambda *arguments: {})
    monkeypatch.setattr(value_report, "block_sensitivity", lambda *arguments: {})
    run = label_run()
    failed = {"passed": False, "outcome": "failed"}
    fit = {"diagnostics": failed, "kappa": {}, "tau": {}, "beta": {}, "omega": {}, "quadrature": {}}
    results = {
        ("nuts", "LC-m", "full"): {**fit, "delta": {"mean": 0.7}},
        ("nuts", "LC-ri", "full"): {**fit, "delta": {"mean": 1.5}},
        ("nuts", "LC-r", "full"): {**fit, "delta": {"mean": 0.0}},
        ("nuts", "LC-two", "full"): {**fit, "delta": {"mean": 0.0}},
    }
    continuation = label_continuation()
    rho = value_continuation.rho_of(continuation["cells"], "three")
    contrast = pd.DataFrame({"delta": EXCLUDING, "p_con": [0.3] * RESAMPLES})
    section = value_report.label_companions(run, results, {}, 1.0, contrast, continuation["draws"], rho)
    assert section["between_within"]["difference_from_conditional_ml"] == pytest.approx(-0.3)
    assert section["random_intercept"]["between_player_leak"] == pytest.approx(0.5)


@pytest.mark.parametrize(("between_within", "expected"), [(True, "fit_between_within"), (False, "fit_random_intercept")])
def test_each_companion_job_fits_its_own_model(monkeypatch: pytest.MonkeyPatch, between_within: bool, expected: str) -> None:
    cells = planted_cells(80, 0.4, 2)
    called: list[str] = []
    for name in ("fit_between_within", "fit_random_intercept"):

        def fit(train: pd.DataFrame, _: object, name: str = name) -> StubFit:
            called.append(name)
            return StubFit(np.linspace(0.0, 1.0, 20))

        monkeypatch.setattr(value_report, name, fit)
    monkeypatch.setattr(value_report, "diagnostics_summary", stub_diagnostics)
    result = value_report._companion_job(cells, SETTINGS, between_within, 5)
    assert called == [expected]
    assert result["model"] == ("LC-m" if between_within else "LC-ri")


def test_a_varying_contrast_fold_trains_without_its_held_out_players(monkeypatch: pytest.MonkeyPatch) -> None:
    cells = planted_cells(80, 0.4, 2)
    trained: list[np.ndarray] = []

    def fit(tables: value_label.Tables, _: object) -> StubFit:
        trained.append(tables.players)
        return StubFit(np.linspace(0.1, 0.7, 50))

    monkeypatch.setattr(value_report, "fit_varying_contrast", fit)
    monkeypatch.setattr(value_report, "diagnostics_summary", stub_diagnostics)
    part = value_label.contrast_folds(value_label.with_attempts(cells))[3]
    result = value_report._contrast_job(cells, SETTINGS, 3, True)
    assert set(trained[0]) == set(part.train.index) and not set(trained[0]) & set(part.test.index)
    assert result["training_players"] == len(part.train) and result["held_out_players"] == len(part.test)


def test_the_bias_analysis_draws_one_seed_set_per_configured_replicate() -> None:
    run = label_run()
    seeds = value_report.bias_seeds(run)
    assert len(seeds) == run.config.bias_replicates
    assert len({tuple(states) for states in seeds}) == run.config.bias_replicates


def test_the_pass_bias_summary_keeps_only_replicates_where_both_fits_converged() -> None:
    def fit(converged: bool, shift: float, passed: bool) -> dict[str, object]:
        coefficients = {name: [shift, shift] for name in value_report.PASS_RECEIVER_COVARIATES}
        return {"converged": converged, "coefficients": coefficients, "difference": shift, "passed": passed}

    items = [
        {"unperturbed": fit(True, 0.0, True), "perturbed": fit(True, 0.2, True)},
        {"unperturbed": fit(True, 0.0, True), "perturbed": fit(False, 9.0, True)},
        {"unperturbed": fit(False, 9.0, True), "perturbed": fit(True, 0.0, True)},
    ]
    summary = value_report.pass_bias_summary(items)
    assert summary["replicates"] == 3 and summary["not_converged"] == 2
    assert summary["held_out_difference_shift"]["n"] == 1
    assert summary["held_out_difference_shift"]["mean"] == pytest.approx(0.2)
    assert summary["gate_passes"] == {"unperturbed": 1, "perturbed": 1}


def test_the_v1_bias_replicates_perturb_with_the_full_tracking_error_and_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(value_report.value_shots, "truth_from_map", lambda *arguments: "truth")
    run = label_run()
    pending = value_report.bias_followups(run, {("map", "bias", "V1", "fit"): {}})
    tasks = [task for key, task in pending.items() if key[:3] == ("map", "bias", "V1")]
    assert len(tasks) == run.config.bias_replicates
    for function, arguments, _, _ in tasks:
        assert function is value_report.value_shots.bias_job
        assert arguments[3] == "truth" and arguments[5:] == (1.0, True)


@pytest.mark.parametrize("exists", [True, False])
def test_the_frozen_interval_coverage_label_follows_whether_the_plateau_exists(exists: bool) -> None:
    results = {("map", "frozen", name): {} for name in ("S15_twos", "S15_threes", "S16_detected")}
    results[("map", "frozen", "all")] = {"exists": exists}
    section = value_report.frozen_section(results, {"tracking": {}})
    expected = value_report.COVERAGE_LABEL if exists else value_report.COVERAGE_NOT_MEASURED
    assert section["interval_coverage_label"] == expected


def test_a_value_slope_draw_of_exactly_zero_does_not_count_as_positive(monkeypatch: pytest.MonkeyPatch) -> None:
    inputs = curve_inputs()
    monkeypatch.setattr(value_report.value_shots, "average_value_slope", lambda *arguments: {"V1": np.array([0.0, 0.0, 1.0, -1.0])})
    slopes = value_report.value_slopes(curve_frame(3), {"V1": inputs["full"]["V1"]})
    assert slopes["V1"]["V1"]["probability_positive"] == pytest.approx(0.25)


def test_the_curve_context_holds_the_hoop_distance_at_its_mean() -> None:
    shots = curve_frame(3)
    shots = shots.assign(hoop_distance=np.arange(len(shots), dtype=float) ** 2)
    context = value_report.curve_context(shots)
    for name, three in (("two", False), ("three", True)):
        part = shots[shots["three"].astype(bool) == three]
        assert part["hoop_distance"].mean() != pytest.approx(part["hoop_distance"].median())
        assert context[name]["hoop_distance"] == pytest.approx(part["hoop_distance"].mean())


def test_a_tied_plateau_profile_takes_the_smallest_maximiser(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = frozen_frame(4, n=200)

    def flat(design: np.ndarray, outcome: np.ndarray, start: np.ndarray | None = None) -> value_frozen.LogisticFit:
        return value_frozen.LogisticFit(np.zeros(design.shape[1]), True, 1, -1.0)

    monkeypatch.setattr(value_frozen, "fit_logistic", flat)
    grid = value_frozen.candidates(frame["gap"].to_numpy(dtype=float))
    profile = value_frozen.profile(frame)
    assert len(grid) > 1 and profile.maximiser == pytest.approx(float(grid[0]))


def test_a_plateau_maximiser_at_the_upper_end_of_the_grid_is_flagged(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = frozen_frame(4, n=200)

    def rising(design: np.ndarray, outcome: np.ndarray, start: np.ndarray | None = None) -> value_frozen.LogisticFit:
        return value_frozen.LogisticFit(np.zeros(design.shape[1]), True, 1, float(design[:, -1].max()))

    monkeypatch.setattr(value_frozen, "fit_logistic", rising)
    grid = value_frozen.candidates(frame["gap"].to_numpy(dtype=float))
    profile = value_frozen.profile(frame)
    assert profile.maximiser == pytest.approx(float(grid[-1])) and profile.at_end


def test_a_maximiser_interval_touching_one_end_does_not_cover_the_search_range(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = frozen_frame(4, n=300)
    grid = value_frozen.candidates(frame["gap"].to_numpy(dtype=float))
    fit = value_frozen.LogisticFit(np.zeros(3), True, 1, -1.0)

    def lowest(sample: pd.DataFrame) -> value_frozen.Profile:
        return value_frozen.Profile(grid, np.zeros(len(grid)), 0, float(grid[0]), fit, True)

    monkeypatch.setattr(value_frozen, "profile", lowest)
    games = np.sort(frame["gameId"].unique())
    result = value_frozen.bootstrap(frame, np.array([games, games]))
    assert result["maximiser_interval"][0] <= grid[0] and result["maximiser_interval"][1] < grid[-1]
    assert result["interval_covers_search_range"] is False


def test_the_plateau_candidates_include_observed_gaps_on_the_quantile_limits() -> None:
    gap = np.arange(101, dtype=float)
    low, high = np.quantile(gap, value_frozen.QUANTILE_RANGE)
    assert low in gap and high in gap
    grid = value_frozen.candidates(gap)
    assert grid[0] == low and grid[-1] == high


def test_the_frozen_interval_is_the_central_95_percent_ignoring_failed_resamples() -> None:
    values = np.append(np.arange(1001, dtype=float), np.nan)
    assert value_frozen.interval(values) == pytest.approx([25.0, 975.0])


def test_the_single_value_profile_caps_the_gap_at_each_candidate(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = frozen_frame(4, n=200)
    gap = frame["gap"].to_numpy(dtype=float)
    columns: list[np.ndarray] = []

    def capture(design: np.ndarray, outcome: np.ndarray, start: np.ndarray | None = None) -> value_frozen.LogisticFit:
        columns.append(design[:, -1].copy())
        return value_frozen.LogisticFit(np.zeros(design.shape[1]), True, 1, -1.0)

    monkeypatch.setattr(value_frozen, "fit_logistic", capture)
    value_frozen.single_value_profile_job(frame)
    grid = value_frozen.candidates(gap)
    assert len(columns) == len(grid)
    for column, threshold in zip(columns, grid, strict=True):
        np.testing.assert_array_equal(column, np.minimum(gap, threshold))


def test_the_plateau_coverage_counts_a_truth_on_the_interval_limit_and_resamples_every_game(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = frozen_frame(4, n=200, games=5)
    chosen: list[np.ndarray] = []

    def bootstrap(data: pd.DataFrame, resamples: np.ndarray) -> dict[str, object]:
        chosen.append(resamples)
        return {"maximiser_interval": [4.0, 6.0], "failed_resamples": 0}

    monkeypatch.setattr(value_shots, "select", lambda shots, population, spec: shots)
    monkeypatch.setattr(value_shots, "simulate", lambda shots, aggregates, truth, rng: (shots, None))
    monkeypatch.setattr(value_frozen, "bootstrap", bootstrap)
    monkeypatch.setattr(value_frozen, "profile", lambda data: SimpleNamespace(maximiser=5.0))
    result = value_shots.coverage_job(frame, None, SimpleNamespace(plateau=4.0, spec=None), 3, 7)
    assert result["covered"] is True
    assert chosen[0].shape == (7, 5)


def test_the_logistic_calibration_reports_its_summaries_with_their_defined_signs() -> None:
    rng = np.random.default_rng(5)
    prediction = rng.uniform(0.2, 0.6, 400)
    outcome = (rng.random(400) < prediction + 0.1).astype(float)
    result = value_shots.logistic_calibration(prediction, outcome)
    assert result["mean_calibration"] == pytest.approx(outcome.mean() - prediction.mean())
    assert result["mean_calibration"] > 0
    assert result["brier"] == pytest.approx(np.square(prediction - outcome).mean())
    fitted = expit(result["intercept"] + np.log(prediction / (1 - prediction)))
    assert result["intercept"] > 0 and float((outcome - fitted).sum()) == pytest.approx(0.0, abs=1e-6)


def test_the_v1_bias_job_scales_the_gap_slope_by_the_gap_spread_and_reads_each_slope_on_its_own_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = pd.DataFrame({"id": ["a", "b", "c"], "gap": [1.0, 2.0, 3.0]})
    monkeypatch.setattr(value_shots, "simulate", lambda shots, aggregates, truth, rng: (shots, "cells"))
    monkeypatch.setattr(value_shots, "perturbed_gap", lambda positions, rng, scale: pd.Series({"a": 11.0}))
    fit = {"converged": True, "coefficients": {"g": 2.0}, "scaling": "scaling"}
    monkeypatch.setattr(value_shots, "map_job", lambda data, spec, cells: fit)
    monkeypatch.setattr(value_shots, "scaling_from", lambda scaling: SimpleNamespace(moments={"gap": (10.0, 4.0)}))
    monkeypatch.setattr(value_shots, "gap_names", lambda spec: ["g"])
    monkeypatch.setattr(value_shots, "average_value_slope", lambda data, spec, scaling, coefficients: float(data["gap"].sum()))
    result = value_shots.bias_job(frame, pd.DataFrame(), None, SimpleNamespace(spec=None), 1)
    assert result["unperturbed"]["phi_per_log_unit"] == {"g": pytest.approx(0.5)}
    assert result["unperturbed"]["dv_dd"] == pytest.approx(6.0)
    assert result["perturbed"]["dv_dd"] == pytest.approx(16.0)
    assert result["moved_shots"] == 1


def test_a_drive_fold_comparison_needs_both_models_converged_and_scores_model_minus_reference() -> None:
    def fits(elpd: list[float], failed_fold: int | None = None) -> list[dict[str, object]]:
        return [{"fold": fold, "elpd": value, "diagnostics": {"passed": fold != failed_fold}} for fold, value in enumerate(elpd)]

    model = fits([3.0, 4.0, 5.0])
    reference = fits([1.0, 1.5, 2.0], failed_fold=1)
    result = value_drive.fold_comparison(model, reference)
    assert result["converged"] is False
    assert result["difference"] == pytest.approx(7.5) and result["games_won"] == 3
    assert value_drive.fold_comparison(model, fits([1.0, 1.5, 2.0]))["converged"] is True


def pass_fold(game: str, elpd: dict[str, float], converged: dict[str, bool]) -> dict[str, object]:
    return {"game": game, "models": {name: {"elpd": value, "converged": converged[name]} for name, value in elpd.items()}}


def test_a_pass_comparison_needs_every_fold_of_both_models_converged() -> None:
    names = (value_pass.PV0, value_pass.PV1, value_pass.PV2)
    folds = [
        pass_fold(str(game), dict(zip(names, (1.0, 2.0, 3.0), strict=True)), {name: game != 1 or name != value_pass.PV0 for name in names})
        for game in range(4)
    ]
    comparisons = value_pass.pass_comparisons(folds)
    assert comparisons["PV1_vs_PV0"]["converged"] is False
    assert comparisons["PV2_vs_PV1"]["converged"] is True
    assert comparisons["PV1_vs_PV0"]["difference"] == pytest.approx(4.0)


def test_one_pass_null_unit_reaching_the_threshold_leaves_the_pass_rule_uncalibrated() -> None:
    comparisons = {"PV1_vs_PV0": {"converged": True, "passed": True}}
    threshold = calibration_threshold(100)
    statement = value_pass.pass_statement(comparisons, {"PV1_vs_PV0": threshold, "PV2_vs_PV1": 0}, 100)
    assert statement["outcome"] == value_pass.NOT_CALIBRATED and statement["deliver_pv2"] is False


def test_the_pass_calibration_line_recovers_a_known_intercept_and_skips_unconverged_folds() -> None:
    predicted = np.array([0.5, 1.0, 1.5, 2.0])
    assert value_pass.regression_line(predicted, 1.0 + 2.0 * predicted) == pytest.approx((1.0, 2.0))
    folds = [
        {
            "game": str(game),
            "models": {value_pass.PV2: {"converged": game != 2, "expected_points": predicted.tolist()}},
            "realised_points": (0.2 + 0.5 * predicted if game != 2 else 9.0 - predicted).tolist(),
        }
        for game in range(3)
    ]
    result = value_pass.calibration(folds, ["0", "1", "2"], np.array([[0, 1, 2], [1, 0, 2]]))
    assert result["games"] == 2
    assert result["intercept"] == pytest.approx(0.2) and result["slope"] == pytest.approx(0.5)


def test_the_pass_null_summary_counts_passes_and_uses_the_threshold_of_its_seed_count() -> None:
    items = [{"unit": value_pass.NULL_BY_POSSESSION, "passed": {"a": seed < 2}, "converged": {"a": seed != 4}} for seed in range(5)]
    summary = value_pass.null_summary(items)
    assert summary["calibration_threshold"] == calibration_threshold(5)
    assert summary["passes"] == {"a": 2} and summary["not_converged"] == {"a": 1}
    assert summary["unit"] == value_pass.NULL_BY_POSSESSION and summary["seeds"] == 5


def test_the_isotonic_step_takes_the_value_of_a_knot_at_the_knot_itself() -> None:
    isotonic = {"x": np.array([0.0, 1.0, 2.0]), "probability": np.array([0.9, 0.5, 0.1])}
    values = value_mapping.isotonic_probability(isotonic, np.array([-1.0, 0.0, 0.5, 1.0, 2.0, 3.0]))
    np.testing.assert_array_equal(values, [0.9, 0.9, 0.9, 0.5, 0.1, 0.1])


def test_both_secant_slopes_divide_by_the_width_of_the_support_on_the_log_scale() -> None:
    mapping = GapMapping(0.5, 1.0, -0.8, 0.0, 0.0, (1.0, 9.0), 10, 5, True)
    ends = np.log1p(np.array(mapping.support))
    width = float(ends[1] - ends[0])
    isotonic = {"x": ends, "probability": np.array([0.8, 0.2])}
    logistic = value_mapping.contested_probability(mapping, ends)
    slopes = value_mapping.secant_slopes(pd.DataFrame(), mapping, isotonic)
    assert width != pytest.approx(1.0)
    assert slopes["isotonic"] == pytest.approx(-0.6 / width)
    assert slopes["logistic"] == pytest.approx(float(logistic[1] - logistic[0]) / width)


def test_the_working_model_psi_is_phi_times_the_mapping_delta_minus_the_label_contrast() -> None:
    mapping = GapMapping(0.5, 1.0, -0.8, 0.0, 0.0, (1.0, 9.0), 10, 5, True)
    x = np.array([0.5, 1.5])
    result = value_mapping.working_model_estimates(0.4, 0.3, mapping, x)
    assert result["psi"] == pytest.approx(0.4 * 0.5 - 0.3)
    expected = 0.4 + 0.1 * np.asarray(value_mapping.label_slope(mapping, x))
    assert result["predictive_slope"] == pytest.approx(expected.tolist())


def test_the_leave_one_game_out_mapping_is_fitted_without_the_held_out_game(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = pd.DataFrame({"gameId": [1, 1, 2, 3, 3, 3]})
    monkeypatch.setattr(value_mapping, "fit_mapping", lambda part: sorted(part["gameId"].unique().tolist()))
    assert value_mapping.leave_one_game_out(frame) == {1: [2, 3], 2: [1, 3], 3: [1, 2]}


def stub_specs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(value_outputs.value_shots, "resolve_spec", lambda spec: spec)
    monkeypatch.setattr(value_outputs.value_shots, "scaling_from", lambda scaling: scaling)


def rho_cells() -> dict[str, dict[str, dict[str, float]]]:
    return {"two": {"miss": {"rho": 0.1}, "made": {"rho": 0.0}}, "three": {"miss": {"rho": 0.4}, "made": {"rho": 0.02}}}


def test_the_shot_value_pairs_draws_averages_them_by_their_mean_and_uses_the_rho_of_its_point_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_specs(monkeypatch)
    lengths: list[tuple[int, int]] = []
    skewed = np.array([[0.0, 0.0], [0.0, 0.0], [3.0, 3.0]])

    def shot_value(spec: object, scaling: object, coefficients: dict[str, np.ndarray], *arguments: object) -> dict[str, object]:
        foul = arguments[6]
        lengths.append((len(coefficients["a"]), len(foul[2]["a"])))
        return {"v_fg": skewed, "v_pts": skewed, "p_made": skewed / 6, "support": [0.0, 9.0]}

    monkeypatch.setattr(value_outputs.value_shots, "shot_value", shot_value)
    draws = {
        "V1": {"spec": "V1", "scaling": "s", "names": ["a"], "fixed_draws": np.ones((5, 1)).tolist()},
        "F1": {"spec": "F1", "scaling": "s", "names": ["a"], "fixed_draws": np.ones((3, 1)).tolist()},
    }
    output = {
        "horizon": POSSESSION,
        "form": "V1",
        "draws": draws,
        "free_throw_constants": {"two": {"m_ft": 1.5}, "three": {"m_ft": 2.0}},
        "rho": rho_cells(),
        "rho_population": "episodes",
    }
    result = value_outputs.shot_value(output, [1.0, 2.0], 24.0, True, 0.0)
    assert lengths == [(3, 3)]
    np.testing.assert_allclose(result["v_pts"], [1.0, 1.0])
    expected = value_continuation.value_h(np.array([1.0, 1.0]), np.array([0.5, 0.5]) / 3, Rho(0.4, 0.02), POSSESSION)
    np.testing.assert_allclose(result["v_h"], expected)


def test_the_shooter_curves_scale_free_throws_by_attempts_default_to_the_league_and_add_them(monkeypatch: pytest.MonkeyPatch) -> None:
    stub_specs(monkeypatch)
    seen: dict[str, object] = {}

    def shot_value(
        spec: object, scaling: object, coefficients: dict[str, float], gaps: np.ndarray, *arguments: object
    ) -> dict[str, object]:
        seen.setdefault("coefficients", coefficients)
        seen.setdefault("effects", []).append(np.asarray(arguments[4]).tolist())
        ones = np.ones(len(gaps))
        return {"v_fg": np.zeros((2, len(gaps))), "p_fouled": 0.5 * ones, "p_made": 0.4 * ones}

    monkeypatch.setattr(value_outputs.value_shots, "shot_value", shot_value)
    point = {"gaps": [1.0, 3.0], "hoop_distance": 20.0, "dribbled": 0.0, "family": None}
    tracking = {
        "shooter_effects": {
            "shooter_two": {"player_id": [7, 8], "mean": [0.1, 0.2]},
            "shooter_three": {"player_id": [7, 8], "mean": [0.3, 0.4]},
        },
        "curve_context": {"two": point, "three": point},
        "free_throw_model": {"per_player": {"player_id": [7], "mean": [0.9]}, "league": {"mean": 0.7}},
        "free_throw_constants": {
            "two": {"attempts_per_fouled_shot": 2.0, "m_ft": 1.5},
            "three": {"attempts_per_fouled_shot": 3.0, "m_ft": 2.2},
        },
        "form_passed_on": "V1",
        "draws": {
            "V1": {"spec": "V1", "scaling": "s", "names": ["a"], "fixed_draws": [[0.0], [0.0], [3.0]]},
            "F1": {"spec": "F1", "scaling": "s", "names": ["a"], "fixed_draws": [[1.0]]},
        },
        "outcome": "confirmed",
        "twos_label": "twos",
    }
    summary = {
        "tracking": tracking,
        "continuation": {"cells": rho_cells(), "rho_population": "episodes"},
        "horizon": POSSESSION,
    }
    result = value_outputs.shooter_curves(summary)
    assert result is not None
    assert result["free_throw_probability"]["value"] == pytest.approx([0.9, 0.7])
    assert seen["coefficients"] == {"a": pytest.approx(1.0)}
    assert seen["effects"] == [pytest.approx([0.1, 0.2]), pytest.approx([0.3, 0.4])]
    assert result["three"]["m_ft"] == pytest.approx([2.7, 2.1])
    assert result["three"]["v_pts"] == [pytest.approx([1.35, 1.35]), pytest.approx([1.05, 1.05])]


def test_a_map_gate_with_a_failed_fold_reports_no_difference(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = pd.DataFrame({"gameId": [1, 2, 3]})
    monkeypatch.setattr(value_shots, "map_job", lambda data, spec, aggregates, game, seed: {"converged": game != 2, "elpd": 1.0})
    gate = value_shots.map_gate(frame, SimpleNamespace(name="M"), SimpleNamespace(name="R"), None, 0)
    assert gate["converged"] is False and gate["passed"] is False
    assert np.isnan(gate["difference"])


def test_a_bias_replicate_with_only_one_converged_gate_is_left_out_of_the_gate_counts() -> None:
    both = bias_replicate((0.5, 0.3), (0.02, 0.01), (6.0, 5.0), True, True)
    one = bias_replicate((0.5, 0.3), (0.02, 0.01), (6.0, 5.0), True, True)
    one["perturbed"]["gate"] = {"passed": False, "difference": float("nan"), "converged": False}
    tracking = value_report.bias_section({("map", "bias", "V1", 0): both, ("map", "bias", "V1", 1): one}, None)["V1"]
    assert tracking["gate_not_converged"] == 1
    assert tracking["gate_passes"] == {"unperturbed": 1, "perturbed": 1}
    assert tracking["held_out_difference_shift"]["n"] == 1


def test_the_simulated_tracking_threshold_is_that_of_the_converged_seed_count() -> None:
    items = [
        {
            "converged": True,
            "phi_per_log_unit": {"phi_three": 0.1},
            "true_phi_per_log_unit": {"phi_three": 0.1},
            "gate": {"passed": False, "difference": 1.0, "converged": seed < 20},
        }
        for seed in range(40)
    ]
    assert calibration_threshold(20) != calibration_threshold(40)
    assert value_report.tracking_summary(items)["calibration_threshold"] == calibration_threshold(20)


def test_the_recovery_test_corrects_for_every_coefficient_of_every_truth() -> None:
    spread = np.array([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, -0.25, 0.25, 0.0])

    def seeds(offset: float) -> list[dict[str, object]]:
        return [
            {
                "converged": True,
                "phi_per_log_unit": {"phi_two": float(value + offset), "phi_three": float(value)},
                "true_phi_per_log_unit": {"phi_two": 0.0, "phi_three": 0.0},
                "phi_standard_error_per_log_unit": {"phi_two": 1.0, "phi_three": 1.0},
            }
            for value in spread
        ]

    result = value_report.recovery_validation({"a": seeds(0.85), "b": seeds(0.0), "c": seeds(0.0)})
    p_value = next(test["p_value"] for test in result["tests"] if test["configuration"] == "a" and test["coefficient"] == "phi_two")
    assert result["family_size"] == 6
    assert 0.05 / 6 < p_value < 0.05 / 2
    assert result["passed"] is True


def test_the_pass_null_streams_are_distinct_after_the_drive_streams_and_keep_the_episode_draw_on_its_old_streams() -> None:
    spawned = value_report.children(np.random.SeedSequence(3), value_report.DRIVE_AND_PASS_STREAMS)
    streams = value_report.pass_null_streams(spawned)
    positions = {key: next(index for index, item in enumerate(spawned) if item is stream) for key, stream in streams.items()}
    assert sorted(positions.values()) == list(range(5, value_report.DRIVE_AND_PASS_STREAMS))
    episode = sorted(position for (unit, _), position in positions.items() if unit == value_pass.NULL_BY_EPISODE)
    assert episode == [5, 6]
