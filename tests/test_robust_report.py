from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from advantage_race import closing_report, race_report, robust_extras, robust_model, robust_report, robust_rules, robust_tasks
from advantage_race.cli import is_official_results_file
from advantage_race.closing_model import SamplerSettings, prior_scales
from advantage_race.robust_markdown import SYNTHETIC_MARK, results_markdown
from advantage_race.robust_model import ErrorTruth
from advantage_race.robust_tasks import error_models, synthetic_data, synthetic_keyframes, synthetic_lambda_inputs
from tests import race_tasks

STEP_4_DIGEST = "26b1783202052bdf"
STEP_5_DIGEST = "9953e02215df5af3"


def test_step_4_and_step_5_code_is_unchanged_and_not_part_of_the_step_10_digest() -> None:
    assert closing_report.code_digest() == STEP_4_DIGEST
    assert race_report.code_digest() == STEP_5_DIGEST
    names = {path.name for path in robust_report.source_files()}
    assert {"robust_model.py", "robust_rules.py", "robust_report.py", "robust_extras.py"} <= names
    assert not names & {path.name for path in closing_report.source_files()}
    assert not names & {path.name for path in race_report.source_files()}


def test_error_models_follow_the_design_table() -> None:
    models = error_models(2.1)
    assert models["R1_0"].white == "free" and not models["R1_0"].heteroscedastic and models["R1_0"].persistent == "none"
    assert models["R1"].heteroscedastic and models["R1"].persistent == "none"
    assert models["R2"].persistent == "free" and models["R2"].heteroscedastic
    assert models["R3"].persistent == "fixed" and models["R3"].persistent_value == 1.0
    assert models["R3+"].persistent_value == 2.1
    assert robust_tasks.R0.white == "documented" and robust_tasks.R0.persistent == "none"


def test_lambda_max_root_reproduces_the_target_variance() -> None:
    inputs = synthetic_lambda_inputs(0)
    seeds = range(5)
    result = robust_extras.lambda_max(inputs["data"], inputs["target"], inputs["step_s"], seeds)
    base = robust_extras.race_bias.pair_values(inputs["data"], robust_extras.race_bias.unperturbed(inputs["data"]))[
        "approach_speed"
    ].to_numpy()
    reached = robust_extras.offset_variance(inputs["data"], result["lambda_max"], seeds, inputs["step_s"], base)
    assert reached == pytest.approx(inputs["target"], rel=1e-6)
    assert robust_extras.offset_variance(inputs["data"], 0.9 * result["lambda_max"], seeds, inputs["step_s"], base) < inputs["target"]


def test_redetection_jump_is_zero_without_a_jump_and_recovers_one() -> None:
    clean = robust_extras.redetection_jump(synthetic_keyframes(0, jump_sd=0.0))
    jumped = robust_extras.redetection_jump(synthetic_keyframes(0, jump_sd=0.5))
    assert all(row["switches"] == 60 for row in jumped)
    assert clean[0]["sd_jump_ft"] < 0.1
    assert jumped[0]["sd_jump_ft"] == pytest.approx(0.5, rel=0.35)
    assert jumped[0]["var_switch_ft2"] > jumped[0]["var_baseline_ft2"]


def test_bootstrap_lags_use_the_step_5_quantile_rule_and_are_reproducible() -> None:
    episodes = pd.DataFrame(
        {
            "gameId": np.repeat([1, 2, 3], 40),
            "risk": "shoot",
            "commit_risk": "shoot",
            "duration_s": np.tile(np.linspace(0.5, 1.5, 40), 3),
            "commit_duration_s": np.tile(np.linspace(0.4, 1.3, 40), 3),
        }
    )
    first = robust_extras.bootstrap_lags(episodes, 0.1, 50, 0)
    assert np.array_equal(first, robust_extras.bootstrap_lags(episodes, 0.1, 50, 0))
    leads = (episodes["duration_s"] - episodes["commit_duration_s"]).to_numpy()
    assert set(first) <= {int(np.ceil(round(np.quantile(leads, 0.95) / 0.1, 6)))}


def test_extrapolated_cells_flag_a_keyframe_when_the_receiver_or_the_gap_defender_is_extrapolated() -> None:
    table = pd.DataFrame({"episode_id": ["a", "b"]})
    rows = pd.DataFrame({"episode_id": ["a", "a", "b"], "knot": [0, 1, 0], "row": [0, 1, 0], "defenderId": [7, 7, 8]})
    panel = pd.DataFrame(
        {
            "episode_id": ["a", "a", "a", "b"],
            "knot": [0, 1, 1, 0],
            "defenderId": [7, 7, 9, 8],
            "receiver_detected": [True, True, False, True],
            "defender_detected": [True, False, True, True],
        }
    )
    mask = robust_extras.extrapolated_cells(table, rows, panel, (2, 3))
    assert mask.tolist() == [[False, True, False], [False, False, False]]


def test_synthetic_variants_keep_their_catches_and_mask_rather_than_drop_keyframes() -> None:
    data = synthetic_data(0)
    full = data.full.arrays
    masked = data.variants["T4-c"].arrays
    assert masked.n_episodes == full.n_episodes
    assert masked.observed.sum() < full.observed.sum()
    assert np.array_equal(data.variants["T4-c"].scales.catch_sigma, data.full.scales.catch_sigma)
    for game, (train, test) in data.folds.items():
        assert not (train.arrays.game == game).any()
        assert (test.arrays.game == game).all()
        assert test.scales.log_center == train.scales.log_center


def test_results_markdown_renders_from_the_summary_only() -> None:
    row = {
        "diagnostics": {"outcome": "accept"},
        "typical": {
            f"{name}_{part}": 1.0 for name in ("amplitude_ft", "half_life_s", "attractor_ft") for part in ("low", "median", "high")
        },
        "new_game": {},
        "parameters": {"kappa": [0.05, 0.07, 0.09]},
        "reliability": {"reliability_filtered_deviation_without_velocity": 0.9},
        "gate_checks": {"band_a_ft": 0.1, "band_b_ft": 1.52, "passed": True},
    }
    summary = {
        "mode": "synthetic",
        "code": "x",
        "error_models": {"R1": row},
        "outcome": {"sentence": "Outcome sentence."},
        "lambda_max": {"lambda_max": 2.07, "target": 1.0846, "seeds": 100},
    }
    text = results_markdown(summary)
    assert "Outcome sentence." in text and "λ_max = 2.070" in text and "0.070 [0.050, 0.090]" in text


def test_truth_medians_carry_the_group_effects_the_generator_needs() -> None:
    from numpyro import handlers

    from advantage_race.closing_model import ModelSpec, closing_model, group_sizes, model_data, prior_scales, shape_grid
    from advantage_race.robust_model import ErrorTruth, fit_catch_scales, simulate_catches

    data = synthetic_data(0)
    arrays = data.full.arrays
    spec = ModelSpec(shape="free_shape")
    priors = prior_scales(arrays)
    trace = handlers.trace(handlers.seed(closing_model, 0)).get_trace(
        model_data(arrays), spec, priors, shape_grid(arrays), group_sizes(arrays.levels), arrays.covariates.shape[1]
    )
    draws = {
        name: np.repeat(np.asarray(site["value"])[None], 3, axis=0)
        for name, site in trace.items()
        if site["type"] == "sample" and name not in ("b_start", "episode_z")
    }
    medians = robust_tasks.posterior_medians(draws, spec)
    assert "b_zone_effect" in medians
    simulated = simulate_catches(
        medians, spec, priors, shape_grid(arrays), arrays, fit_catch_scales(arrays), ErrorTruth(0.5, 1.0, 0.0), (0.5, 1.0), 0
    )
    assert simulated.arrays.n_episodes == arrays.n_episodes


def test_lag_interval_is_a_pair_of_observed_lags_and_lists_every_integer_between() -> None:
    lags = np.array([5] * 25 + [7] * 974)
    result = robust_extras.lag_interval(lags, 0.95)
    assert result["interval"] == [5, 7]
    assert result["lags"] == [5, 6, 7]
    assert result["resamples"] == 999
    narrow = robust_extras.lag_interval(np.array([5] * 10 + [6] * 970 + [8] * 19), 0.95)
    assert narrow["interval"] == [6, 6]


def test_redetection_baseline_uses_only_players_that_have_a_switch() -> None:
    table = synthetic_keyframes(0, jump_sd=0.5)
    rng = np.random.default_rng(1)
    n = 40
    noisy = pd.DataFrame(
        {
            "series": 999,
            "player": 999,
            "keyframe": np.arange(n),
            "x": rng.normal(0.0, 3.0, n),
            "y": rng.normal(0.0, 3.0, n),
            "detected": True,
            "sigma": 0.5,
        }
    )
    alone = robust_extras.redetection_jump(table)
    mixed = robust_extras.redetection_jump(pd.concat([table, noisy], ignore_index=True))
    assert mixed[0]["var_baseline_ft2"] == pytest.approx(alone[0]["var_baseline_ft2"])
    assert mixed[0]["baseline_keyframes"] == alone[0]["baseline_keyframes"]


def test_segment_keyframes_read_the_nearest_frame_not_the_next_one() -> None:
    group = pd.DataFrame({"frameIdx": [0, 10], "playerId": 7, "isDetected": [True, False], "sigma": [0.1, 0.9]})
    table = robust_extras.segment_keyframes("s", group, np.array([3.0, 8.0]), np.zeros(2), np.zeros(2))
    assert table["detected"].tolist() == [True, False]
    assert table["sigma"].tolist() == [0.1, 0.9]


SETTINGS = SamplerSettings(2, 10, 10, 0, 0.95, 20, 0.99)


def synthetic_run(tmp_path: Path, selected: str | None = None, force: bool = False) -> robust_report.Run:
    config = robust_report.RobustConfig(SETTINGS, 1, robust_report.PHASES, selected, force)
    return robust_report.Run(tmp_path, synthetic_data(0), config, lambda _: None)


def fold(passed: bool = True) -> dict:
    return {"elpd": -10.0, "diagnostics": {"passed": passed}, "typical": {}}


def test_check_four_and_q1_need_every_fold_not_only_the_cached_ones() -> None:
    results = {("logo", name, str(game)): fold() for name in ("R0", "R1", "R2") for game in range(9)}
    logo = robust_report.logo_section(results, {}, 10)
    assert logo["folds"]["R2"] == 9 and not logo["complete"]["R2"] and not logo["folds_converged"]["R2"]
    assert "R2 - R1" not in logo and "R1 - R0" not in logo
    gate = robust_report.gate_rows({"R2": model_row()}, logo, 0.5)["R2"]
    assert not gate["complete"] and "leave_one_game_out_fits_converged" not in gate["checks"]
    chosen = robust_report.selection({"R1": model_row(), "R2": model_row()}, logo, {}, True)
    assert chosen["selected"] is None and chosen["pending"] == ["R1", "R2"]
    full = {**results, **{("logo", name, "9"): fold() for name in ("R0", "R1", "R2")}}
    assert robust_report.logo_section(full, {}, 10)["folds_converged"]["R2"]


def model_row(kappa: tuple[float, float, float] = (1.0, 1.0, 1.0), derived: bool = True) -> dict:
    typical = {f"{name}_{part}": 3.0 for name in robust_rules.CURVE_QUANTITIES for part in ("low", "median", "high")}
    return {
        "typical": typical,
        "diagnostics": {"passed": True, "outcome": "accept"},
        "derived_diagnostics_passed": derived,
        "parameters": {"kappa": list(kappa)},
    }


def test_band_a_reads_the_posterior_median_of_kappa() -> None:
    logo = robust_report.logo_section({}, {}, 10)
    gate = robust_report.gate_rows({"R1": model_row((0.1, 0.5, 0.9))}, logo, 0.547)["R1"]
    assert gate["band_a_ft"] == pytest.approx(robust_rules.band_a(0.5, 0.547))


def test_an_end_failing_check_two_does_not_pass_the_full_data_checks() -> None:
    rows = {"R1": model_row(), "R3": model_row(derived=False), "R3+": model_row()}
    gates = robust_report.gate_rows(rows, robust_report.logo_section({}, {}, 10), 0.547)
    states = robust_report.end_states(rows, gates)
    assert states["R1"]["passes_full_data_checks"]
    assert not states["R3"]["passes_full_data_checks"]


def test_simulation_truth_is_r2_unless_it_fails_and_waits_for_r2() -> None:
    assert robust_report.simulation_truth({}) is None
    assert robust_report.simulation_truth({"R2": {"diagnostics": {"passed": True}}}) == "R2"
    assert robust_report.simulation_truth({"R2": {"diagnostics": {"passed": False}}}) == "R3"


def test_every_simulation_row_has_the_designed_truth_and_fitted_model() -> None:
    rows = robust_report.simulation_rows(0.4, 0.2)
    assert rows["S-ID0"] == (ErrorTruth(0.4, 0.0, 0.2), robust_tasks.R2)
    assert rows["S-ID1"] == (ErrorTruth(0.4, 1.0, 0.2), robust_tasks.R2)
    assert rows["S-B0"] == (ErrorTruth(0.4, 0.0, 0.2), robust_tasks.R0)
    assert rows["S-B1"] == (ErrorTruth(0.4, 1.0, 0.2), robust_tasks.R0)
    assert rows["S-ID2"] == (ErrorTruth(0.4, 0.0, 0.2), robust_tasks.R2_WITHOUT_GAMMA)
    assert rows["S-ID3"] == (ErrorTruth(0.4, 0.0, 0.0, 0.30, 0.75), robust_tasks.R2)


def test_s_id3_raises_the_start_variance_not_the_sd_by_thirty_percent() -> None:
    scales = robust_model.fit_catch_scales(synthetic_data(0).full.arrays)
    scale = robust_model._start_scale(ErrorTruth(0.5, 0.0, 0.0, 0.30, 0.75), scales)
    above = scales.catch_sigma > np.quantile(scales.catch_sigma, 0.75)
    assert np.square(scale[above]).mean() / np.square(scale[~above]).mean() == pytest.approx(1.30)


def test_a_fit_that_raises_is_cached_as_failed_and_counts_as_not_identified(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def broken(*_: object, **__: object) -> None:
        raise ValueError("variational start is not finite")

    monkeypatch.setattr(robust_tasks, "fit_any", broken)
    monkeypatch.setattr(robust_tasks, "truth_typical", lambda *_: {})
    run = synthetic_run(tmp_path)
    data = run.data.full
    params = {"kappa": np.array(0.5), "gamma": np.array(0.0)}
    task = robust_tasks.SimulationTask(
        "S-ID0", 0, params, None, data, None, ErrorTruth(0.5, 0.0, 0.0), (0.5, 0.0), robust_tasks.R2, 2.0, SETTINGS
    )
    monkeypatch.setattr(robust_model, "simulate_catches", lambda *_: robust_model.Simulated(data.arrays, data.arrays.gap, np.zeros(1)))
    row = robust_tasks.run_simulation_task(task)
    assert row["failed"] and not row["converged"] and "variational start" in row["error"]
    fits = robust_report.seed_fits([row])
    assert not robust_rules.identified(fits, fits, 1)["identified"]
    fit_task = robust_tasks.FitTask("R2", data.arrays, data.scales, None, robust_tasks.R2, 2.0, SETTINGS, False, None)
    failed = robust_tasks.run_fit_task(fit_task)
    assert failed["failed"] and not failed["diagnostics"]["passed"]
    assert robust_rules.outcome(failed, None, {}, True, {})["id"] == 1


def test_t4c_keeps_the_primary_prior_scales_when_a_first_keyframe_is_masked() -> None:
    arrays = synthetic_data(0).full.arrays
    flagged = np.zeros(arrays.gap.shape, dtype=bool)
    flagged[: arrays.n_episodes // 2, 0] = True
    variant = robust_tasks.masked_variant(arrays, flagged, robust_model.fit_catch_scales(arrays))
    assert variant.priors == prior_scales(arrays)
    assert prior_scales(variant.arrays) != prior_scales(arrays)


def test_model_digest_excludes_reporting_code_and_model_code_imports_no_reporting_module() -> None:
    model = {path.name for path in robust_tasks.model_source_files()}
    reporting = {path.name for path in robust_report.reporting_source_files()}
    assert {"robust_model.py", "robust_tasks.py", "robust_extras.py", "robust_real.py", "robust_t5.py"} == model
    assert {"robust_rules.py", "robust_report.py", "robust_markdown.py"} == reporting
    for path in robust_tasks.model_source_files():
        imported = {
            alias.name if isinstance(node, ast.Import) else f"{node.module}.{alias.name}"
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.Import | ast.ImportFrom)
            for alias in node.names
        }
        assert not any(name.split(".")[-1] in {"robust_rules", "robust_report", "robust_markdown"} for name in imported), path.name
        assert not any(
            name.startswith(("advantage_race.robust_rules", "advantage_race.robust_report", "advantage_race.robust_markdown"))
            for name in imported
        )


def test_task_identity_carries_the_model_digest_only(tmp_path: Path) -> None:
    identity = synthetic_run(tmp_path).identity()
    assert identity["model_code"] == robust_tasks.model_digest()
    assert "code" not in identity


def test_simulations_refuse_to_run_without_the_truth_draws(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        robust_report.simulation_pending(synthetic_run(tmp_path), 2.0, "R2")


def test_select_override_cannot_contradict_a_completed_q1_unless_forced(tmp_path: Path) -> None:
    summary = {"q1": {"selected": "R1"}}
    assert robust_report.chosen_model(synthetic_run(tmp_path / "a").config, summary) == "R1"
    with pytest.raises(ValueError):
        robust_report.chosen_model(synthetic_run(tmp_path / "b", "R2").config, summary)
    assert robust_report.chosen_model(synthetic_run(tmp_path / "c", "R2", True).config, summary) == "R2"
    assert robust_report.chosen_model(synthetic_run(tmp_path / "d", "R2").config, {"q1": {"selected": None}}) == "R2"


def test_summary_carries_the_inventory_and_its_run_key(tmp_path: Path) -> None:
    run = synthetic_run(tmp_path)
    summary = robust_report.summarise(run, {}, {}, {})
    assert summary["run_key"] and summary["model_code"] == robust_tasks.model_digest()
    assert not any("not implemented" in row for row in summary["inventory"])
    assert [tuple(row) for row in summary["inventory"]] == list(robust_report.INVENTORY)
    text = results_markdown({**summary, "mode": "synthetic"})
    assert text.splitlines()[2] == SYNTHETIC_MARK
    assert SYNTHETIC_MARK not in results_markdown({**summary, "mode": "real"})


def test_synthetic_runs_cannot_write_the_official_results_file() -> None:
    assert is_official_results_file(Path("docs/robustness_results.md"))
    assert not is_official_results_file(Path("/tmp/robust.md"))


def test_offset_variance_scales_the_unit_offset_linearly() -> None:
    inputs = synthetic_lambda_inputs(0)
    data, step_s = inputs["data"], inputs["step_s"]
    base = robust_extras.race_bias.pair_values(data, robust_extras.race_bias.unperturbed(data))["approach_speed"].to_numpy()
    bias_module = robust_extras.race_bias
    expected = np.mean(
        [
            bias_module.error_rate_change_variance(
                data, 1.7 * bias_module.structure_process("offset", 0.0, data, bias_module.innovations(data, seed)), step_s, base
            )
            for seed in range(3)
        ]
    )
    assert robust_extras.offset_variance(data, 1.7, range(3), step_s, base) == pytest.approx(expected)


def test_results_markdown_prints_the_appendix_tables() -> None:
    quantities = {name: {"seeds": 2, "mean": 0.1, "sd": 0.01, "min": 0.0, "max": 0.2} for name in robust_rules.CURVE_QUANTITIES}
    typical = {f"{name}_{part}": 2.0 for name in robust_rules.CURVE_QUANTITIES for part in ("low", "median", "high")}
    summary = {
        "mode": "real",
        "bias": {
            "S-B0": {**quantities, "failed_seeds": [2]},
            "S-B1": {**quantities, "failed_seeds": []},
            "S-B1 - S-B0": {name: 0.0 for name in robust_rules.CURVE_QUANTITIES},
            "sentence": "Bias sentence.",
        },
        "logo": {"leverage": {"R2": {"7": typical}}, "folds": {"R2": 10}, "folds_converged": {"R2": True}, "expected_folds": 10},
        "error_models": {
            "R0": {
                "typical": typical,
                "diagnostics": {"outcome": "accept"},
                "new_game": {},
                "parameters": {},
                "reliability": {"reliability_filtered_deviation_without_velocity": 0.9},
                "prior_sensitivity": {"amplitude_ft": {"sensitivity": 0.01, "weight_efficiency": 0.9, "flagged": False}},
            }
        },
        "t_items": {
            "T4-b": {"diagnostics": {"outcome": "accept"}, "n_episodes": 900, "typical": {**typical, "amplitude_ft_median": 2.5}},
            "S-E3": {
                "S-E3 R0": [
                    {"seed": 0, "converged": True, "typical": typical, "truth": {name: 1.5 for name in robust_rules.CURVE_QUANTITIES}}
                ]
            },
        },
    }
    text = results_markdown(summary)
    assert "Bias sentence." in text and "| S-B0 | amplitude (ft) | 2 | 0.100 |" in text and "| 2 |" in text
    assert "Delete-one-game leverage" in text and "| R2 | 7 |" in text
    assert "| T4-b | accept | 900 |" in text and "| 0.50 |" in text
    assert "S-E3 (smooth error" in text and "| S-E3 R0 | amplitude (ft) | 1 of 1 | 0.500 |" in text
    assert "Prior sensitivity" in text


def test_the_simulation_truth_is_evaluated_on_the_simulated_data_grid(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    data = synthetic_run(tmp_path).data.full
    lengths = data.arrays.at_risk.sum(axis=1)
    shorter = robust_extras.select_catches(data.arrays, lengths < lengths.max())
    seen: list[int] = []

    def record(*arguments: object) -> dict:
        seen.append(len(arguments[-1]))
        raise ValueError("stop after the truth")

    monkeypatch.setattr(robust_model, "simulate_catches", lambda *_: robust_model.Simulated(shorter, shorter.gap, np.zeros(1)))
    monkeypatch.setattr(robust_tasks, "truth_typical", record)
    task = robust_tasks.SimulationTask(
        "S-ID0", 0, {}, None, data, None, ErrorTruth(0.5, 0.0, 0.0), (0.5, 0.0), robust_tasks.R2, 2.0, SETTINGS
    )
    assert robust_tasks.run_simulation_task(task)["failed"]
    assert seen == [len(shorter.time_s)] and len(shorter.time_s) < len(data.arrays.time_s)


def test_every_robust_worker_hashes_strings_the_same_whatever_the_parent_hash_seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hashes = []
    for seed in ("1", "2"):
        monkeypatch.setenv("PYTHONHASHSEED", seed)
        pending: robust_report.Pending = {("hash",): (race_tasks.string_hash, "advantage race", tmp_path / seed / "hash.json")}
        hashes.append(robust_report.execute(pending, 2, 1, lambda _: None)[("hash",)]["hash"])
    assert hashes[0] == hashes[1]
