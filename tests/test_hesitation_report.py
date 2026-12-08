from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from advantage_race import hesitation_models as hm
from advantage_race import hesitation_report as hr
from advantage_race.cli import main
from advantage_race.hesitation_data import keyed, synthetic_hesitation_data
from advantage_race.hesitation_report import HesitationConfig, classify, outcome_sentence
from advantage_race.race_simulation import calibration_threshold
from tests.hesitation_fixtures import LINEAR, write_step6

SMALL = HesitationConfig(seed=3, workers=1, simulation_seeds=3, bootstrap_resamples=29, webb_draws=49)


def numbers(x: float, low: float, high: float, held_out: float = 1.0) -> dict[str, Any]:
    return {
        "x": x,
        "l": low,
        "u": high,
        "x_plus": x,
        "l_plus": low,
        "u_plus": high,
        "jump": 0.1,
        "held_out_sum": held_out,
        "rule_passed": False,
        "rv": 0.03,
        "p0": 0.05,
        "p1": 0.2,
        "p2": 0.4,
        "p3": 0.8,
        "calibration_rejections": 30,
        "calibration_seeds": 400,
        "calibration_threshold": 28,
    }


def test_the_calibration_thresholds_are_28_for_the_classifying_test_and_16_for_the_rule_reference() -> None:
    assert calibration_threshold(400, hr.CALIBRATION_RATE) == 28
    assert calibration_threshold(400, hr.RULE_REFERENCE_RATE) == 16
    assert hr.SIMULATION_SEEDS == 400


@pytest.mark.parametrize(
    ("rejections", "interval", "held_out", "expected"),
    [
        (27, (-0.2, -0.01), 0.5, "confirmed"),
        (28, (-0.2, -0.01), 0.5, "inconclusive_not_calibrated"),
        (29, (-0.2, 0.1), -1.0, "inconclusive_not_calibrated"),
        (27, (-0.2, -0.01), 0.0, "estimated_not_confirmed"),
        (27, (-0.2, -0.01), -0.3, "estimated_not_confirmed"),
        (27, (0.01, 0.2), 1e-9, "confirmed"),
        (27, (0.01, 0.2), 0.0, "estimated_not_confirmed"),
        (27, (-0.2, 0.0), 5.0, "not_detected"),
        (27, (0.0, 0.2), 5.0, "not_detected"),
        (27, (-0.2, 0.1), 5.0, "not_detected"),
        (0, (-0.2, 0.1), -5.0, "not_detected"),
    ],
)
def test_classification_rules(rejections: int, interval: tuple[float, float], held_out: float, expected: str) -> None:
    assert classify(rejections, 28, interval, held_out) == expected


def summary_records(rejections: int, seeds: int = 400) -> list[dict[str, Any]]:
    def quick(excludes: bool) -> dict[str, Any]:
        return {"estimate": 0.0, "wild_excludes_zero": excludes, "pairs_excludes_zero": False, "held_out_sum": -1.0, "rule_passed": False}

    records = []
    for seed in range(seeds):
        record: dict[str, Any] = {"seed": seed}
        for estimator in ("e1", "e2"):
            for beta in (0.0, *hr.PLASMODE_EFFECTS_PER_S):
                record[f"{estimator}|{beta}"] = quick(seed < rejections if (estimator, beta) == ("e1", 0.0) else False)
        for beta in (0.0, *hr.PLASMODE_EFFECTS_PER_S):
            record[f"spline|{beta}"] = [False, False]
        record["confounded"] = {
            **quick(False),
            "rv_1": 0.01,
            "k_star": {"B1": 1.0},
            "b5_adjusted": 0.0,
            "interval_excludes_zero": {"B1": False},
        }
        records.append(record)
    return records


@pytest.mark.parametrize(("rejections", "calibrated"), [(27, True), (28, False)])
def test_the_simulation_summary_calibrates_at_28_of_400_null_rejections(rejections: int, calibrated: bool) -> None:
    summary = hr.simulation_summary(summary_records(rejections), 400)
    calibration = summary["calibration"]
    assert calibration["threshold"] == 28
    assert calibration["step5_rule_reference_threshold"] == 16
    assert calibration["wild_rejections"] == rejections
    assert calibration["calibrated"] is calibrated
    assert summary["rates"]["p0"] == pytest.approx(rejections / 400)
    evidence = classify(calibration["wild_rejections"], calibration["threshold"], (-0.2, -0.01), 1.0)
    assert (evidence == "inconclusive_not_calibrated") is (not calibrated)


@pytest.mark.parametrize("evidence", ["confirmed", "estimated_not_confirmed"])
def test_a_positive_estimate_is_never_called_a_cost_of_hesitating(evidence: str) -> None:
    sentence = outcome_sentence(evidence, numbers(0.02, 0.005, 0.04)).lower()
    assert "cost" not in sentence
    assert "hesitat" not in sentence
    assert "0.0200 more points per extra tenth" in sentence


def test_a_negative_confirmed_estimate_is_only_compatible_with_a_cost_of_hesitating() -> None:
    sentence = outcome_sentence("confirmed", numbers(-0.02, -0.04, -0.005))
    assert "compatible with a cost of hesitating; it is not proof of one" in sentence
    assert "-0.0200 points per extra tenth" in sentence
    assert "did not pass" in sentence


@pytest.mark.parametrize(
    ("low", "clause"),
    [
        (-0.005, "cannot be ruled out"),
        (-0.0051, "cannot be ruled out"),
        (-0.0049, "the interval excludes a cost of 0.05 points per second"),
    ],
)
def test_the_not_detected_clause_turns_at_minus_half_a_hundredth_per_tenth(low: float, clause: str) -> None:
    assert hr.CLAUSE_LIMIT_PER_TENTH == -0.005
    assert clause in outcome_sentence("not_detected", numbers(0.001, low, 0.01))


def test_the_inconclusive_sentence_classifies_nothing_and_unknown_evidence_raises() -> None:
    sentence = outcome_sentence("inconclusive_not_calibrated", numbers(-0.02, -0.04, -0.005))
    assert "30 of 400 samples (threshold 28)" in sentence
    assert "no outcome is classified" in sentence
    with pytest.raises(ValueError):
        outcome_sentence("detected", numbers(0.0, -1.0, 1.0))


def test_the_game_resamples_reproduce_step_6_and_the_own_stream_is_separate() -> None:
    first = hr.step6_game_resamples(5, 10, 999)
    explicit = np.random.default_rng(np.random.SeedSequence(5, spawn_key=(1,))).integers(0, 10, (999, 10))
    np.testing.assert_array_equal(first, explicit)
    np.testing.assert_array_equal(first, hr.step6_game_resamples(5, 10, 999))
    own = np.random.default_rng(hr.own_stream(5, "webb")).integers(0, 10, (999, 10))
    assert not np.array_equal(own, first)
    simulation = hr.simulation_rng(5, 0).integers(0, 10, (999, 10))
    assert not np.array_equal(simulation, own)


def test_the_game_resamples_equal_step_6_value_report_when_it_is_available() -> None:
    value_report = pytest.importorskip("advantage_race.value_report")
    expected = np.random.default_rng(value_report.streams(5).games).integers(0, 10, (999, 10))
    np.testing.assert_array_equal(hr.step6_game_resamples(5, 10, 999), expected)


def test_within_cell_permutation_keeps_every_value_in_its_cell() -> None:
    cells = np.array(["a", "b", "a", "c", "b", "a", "c"])
    permutation = hr.within_permutation(cells, np.random.default_rng(0))
    assert sorted(permutation.tolist()) == list(range(len(cells)))
    np.testing.assert_array_equal(cells[permutation], cells)


def test_the_primary_population_keeps_decisions_at_the_catch_and_drops_censored_catches() -> None:
    data = synthetic_hesitation_data(1)
    pop = hr.population(data)
    assert (pop.frame["T"] == 0).sum() > 0
    assert not pop.frame["censored"].any()
    assert pop.frame["T"].max() <= data.support_s
    assert "t_zero" not in pop.controls
    assert "T" not in pop.controls
    assert pop.description["games"] == 10


def run_pipeline(directory: Path, data: Any, config: HesitationConfig, **kwargs: Any) -> dict[str, Any]:
    return hr.hesitation(data, config, directory, lambda _: None, **kwargs)


def fake_curves(_: Any) -> Any:
    return LINEAR


def test_the_pipeline_writes_every_section_and_reads_step_6_through_its_schema(tmp_path: Path) -> None:
    data = synthetic_hesitation_data(2)
    pop = hr.population(data)
    write_step6(tmp_path / "value", pop.frame, SMALL.bootstrap_resamples)
    config = replace(SMALL, step6_dir=tmp_path / "value", step6_required=True)
    summary = run_pipeline(tmp_path / "out", data, config, curves=fake_curves)
    assert summary["status"]["step6"] == "ok"
    for name in hr.SECTIONS:
        stored = json.loads((tmp_path / "out" / f"{name}.json").read_text())
        assert stored["synthetic"] == "synthetic-2"
    final = json.loads((tmp_path / "out" / hr.OUTPUT_FILE).read_text())
    assert final["mark"] == hr.SYNTHETIC_MARK
    assert final["primary"]["evidence"] in hr.EVIDENCE
    assert final["primary"]["causal"] is False
    assert final["mechanism"]["headline"] is False
    assert not config.preregistered
    assert HesitationConfig().preregistered


def test_a_step_6_schema_failure_marks_the_run_failed_without_stopping_e1(tmp_path: Path) -> None:
    data = synthetic_hesitation_data(2)
    payloads = write_step6(tmp_path / "value", hr.population(data).frame, SMALL.bootstrap_resamples)
    broken = dict(payloads["pass_value"])
    broken.pop("delivered")
    (tmp_path / "value" / "pass_value.json").write_text(json.dumps(broken))
    config = replace(SMALL, step6_dir=tmp_path / "value", step6_required=True)
    summary = run_pipeline(tmp_path / "out", data, config, curves=fake_curves)
    assert summary["status"]["step6"] == "failed"
    assert summary["modelled_outcome"]["missing"] == ["pass_value.delivered"]
    assert summary["primary"]["evidence"] in hr.EVIDENCE


def test_missing_step_6_outputs_are_not_run_unless_required(tmp_path: Path) -> None:
    data = synthetic_hesitation_data(2)
    optional = run_pipeline(tmp_path / "a", data, replace(SMALL, step6_dir=tmp_path / "none"))
    assert optional["status"]["step6"] == "not run"
    required = run_pipeline(tmp_path / "b", data, replace(SMALL, step6_dir=tmp_path / "none", step6_required=True))
    assert required["status"]["step6"] == "failed"


def test_simulations_resume_from_checkpoints_and_do_not_depend_on_workers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hr, "CHUNK_SEEDS", 2)
    data = synthetic_hesitation_data(4)
    pop = hr.population(data)
    tools = hr.machinery(1, pop.frame["gameId"].nunique(), SMALL)
    context = hr.simulation_context(data, pop, 1, tools.index, tools.patterns)
    serial = hr.run_simulations(context, 4, 1, tmp_path / "serial", lambda _: None)
    parallel = hr.run_simulations(context, 4, 2, None, lambda _: None)
    assert json.dumps(hr.jsonable(serial)) == json.dumps(hr.jsonable(parallel))
    assert sorted(path.name for path in (tmp_path / "serial").iterdir()) == ["chunk_0000_0001.json", "chunk_0002_0003.json"]
    (tmp_path / "serial" / "chunk_0002_0003.json").unlink()
    messages: list[str] = []
    resumed = hr.run_simulations(context, 4, 1, tmp_path / "serial", messages.append)
    assert messages[0] == "simulations: 1 of 2 chunks cached, 1 to run"
    assert json.dumps(hr.jsonable(resumed)) == json.dumps(hr.jsonable(serial))


def test_the_null_simulation_permutes_decision_time_only_within_cells() -> None:
    data = synthetic_hesitation_data(5)
    pop = hr.population(data)
    tools = hr.machinery(1, pop.frame["gameId"].nunique(), SMALL)
    context = hr.simulation_context(data, pop, 1, tools.index, tools.patterns)
    rng = hr.simulation_rng(1, 0)
    permutation = hr.within_permutation(pop.frame["cell"].to_numpy(), rng)
    totals = pop.frame.assign(T=pop.frame["T"].to_numpy()[permutation]).groupby("cell")["T"].sum()
    np.testing.assert_allclose(totals, pop.frame.groupby("cell")["T"].sum())
    record = hr.simulate_seed(context, 0)
    assert set(record) >= {"e1|0.0", "e2|0.0", "spline|0.0", "confounded", *(f"e1|{beta}" for beta in hr.PLASMODE_EFFECTS_PER_S)}


def test_the_cli_synthetic_run_succeeds_and_never_replaces_real_outputs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    arguments = [
        "hesitation",
        "--synthetic",
        "6",
        "--workers",
        "1",
        "--simulation-seeds",
        "2",
        "--bootstrap-resamples",
        "19",
        "--webb-draws",
        "19",
        "--cache-dir",
        str(tmp_path / "cache"),
    ]
    assert main(arguments) == 0
    output = capsys.readouterr().out
    assert "SYNTHETIC" in output
    assert "evidence:" in output
    real = tmp_path / "real"
    real.mkdir()
    (real / "primary.json").write_text(json.dumps({"synthetic": None}))
    with pytest.raises(SystemExit):
        main([*arguments, "--outputs-dir", str(real)])


def design_records(rates: dict[str, tuple[int, int]], seeds: int = 40) -> list[dict[str, Any]]:
    records = summary_records(0, seeds)
    for name, (wild, rule) in rates.items():
        for seed, record in enumerate(records):
            record[name] = {**record[name], "wild_excludes_zero": seed < wild, "rule_passed": seed < rule}
    return records


def test_the_simulation_rates_come_from_their_own_design_and_test() -> None:
    records = design_records({"e1|-0.025": (1, 2), "e1|-0.05": (10, 4), "e1|-0.1": (30, 20), "e1|0.0": (3, 5)})
    rates = hr.simulation_summary(records, 40)["rates"]
    assert rates == {"p0": 3 / 40, "p1": 4 / 40, "p2": 10 / 40, "p3": 30 / 40}


def test_the_classifying_estimate_leaves_the_indicator_of_a_decision_at_the_catch_out() -> None:
    data = synthetic_hesitation_data(2, effect_per_s=-0.3)
    pop = hr.population(data)
    tools = hr.machinery(0, pop.frame["gameId"].nunique(), SMALL)
    primary, _ = hr.primary_section(pop, tools)
    without = hm.estimate(hr.gram_for(pop.frame, ["T", *pop.controls, "y"]), hr.main_spec(pop.controls))["beta"]
    with_indicator = hm.estimate(hr.gram_for(pop.frame, ["T", "t_zero", *pop.controls, "y"]), hm.Spec("T", ("t_zero", *pop.controls), "y"))
    assert primary["per_second"] == pytest.approx(without, abs=1e-12)
    assert abs(with_indicator["beta"] - without) > 1e-6
    assert primary["split"]["after_catch_slope"]["per_second"] == pytest.approx(with_indicator["beta"], abs=1e-12)


def few_cluster(wild: float, webb: float, cv3: float) -> dict[str, Any]:
    return {"wild": {"p": wild}, "webb_p": webb, "cv3": {"p": cv3}}


@pytest.mark.parametrize(
    ("wild", "webb", "cv3", "disagree"),
    [(0.01, 0.07, 0.01, True), (0.01, 0.01, 0.2, True), (0.2, 0.04, 0.3, True), (0.01, 0.02, 0.049, False), (0.3, 0.06, 0.9, False)],
)
def test_the_few_cluster_disagreement_is_added_to_the_sentence(wild: float, webb: float, cv3: float, disagree: bool) -> None:
    result = few_cluster(wild, webb, cv3)
    base = outcome_sentence("not_detected", numbers(0.001, -0.01, 0.01))
    sentence = hr.primary_sentence("not_detected", numbers(0.001, -0.01, 0.01), result)
    note = f"The few-cluster tests disagree (Rademacher p = {wild:.3f}, six-point p = {webb:.3f}, CV3 p = {cv3:.3f})."
    assert sentence == (f"{base} {note}" if disagree else base)


def test_the_pipeline_sentence_carries_the_disagreement(tmp_path: Path) -> None:
    summary = run_pipeline(tmp_path, synthetic_hesitation_data(2), SMALL)
    primary = summary["primary"]
    expected = outcome_sentence(
        primary["evidence"], hr.sentence_numbers(primary, summary["sensitivity_confounding"], summary["simulation"])
    )
    if primary["disagreement"]:
        expected = f"{expected} {primary['disagreement']}"
    assert primary["sentence"] == expected


def test_a_narrow_grid_gives_the_same_wild_interval_as_a_wide_one() -> None:
    data = synthetic_hesitation_data(5, effect_per_s=-0.05)
    pop = hr.population(data)
    gram = hr.gram_for(pop.frame, ["T", *pop.controls, "y"])
    spec = hr.main_spec(pop.controls)
    parts = hm.wild_parts(gram, spec)
    patterns = hm.rademacher_patterns(len(gram.clusters))
    se = float(hm.estimate(gram, spec)["se"])
    wide, tiny = hm.wild_interval(parts, patterns, se), hm.wild_interval(parts, patterns, se / 4)
    assert tiny["low"] == pytest.approx(wide["low"], abs=1e-5)
    assert tiny["high"] == pytest.approx(wide["high"], abs=1e-5)
    p = hm.wild_p(parts, 0.0, patterns)
    assert (tiny["low"] > 0 or tiny["high"] < 0) == (p < hm.ALPHA)


def test_the_headline_is_only_a_negative_confirmed_estimate() -> None:
    assert hr.headline("confirmed", -0.02) == -0.02
    assert hr.headline("confirmed", 0.02) is None
    assert hr.headline("estimated_not_confirmed", -0.02) is None


def test_an_unreached_k_star_is_kept_as_infinite_and_printed_as_such() -> None:
    confounding = {
        "rv_1": 0.02,
        "r2_y_t_given_x": 0.01,
        "benchmarks": {
            "B1": {"k_star": float("inf")},
            "B2": {"k_star": 2.5},
            "B5": {"adjusted_k1": -0.1, "adjusted_k1_interval": [-0.2, 0.0]},
        },
    }
    sentence = hr.sensitivity_sentence(confounding)
    assert "A factor more than any finite multiple (∞) as strong as the court zone" in sentence
    assert "2.50 times as strong as all at-catch covariates" in sentence
    assert hr.jsonable({"k": float("inf"), "m": float("-inf"), "n": float("nan")}) == {"k": "inf", "m": "-inf", "n": None}


def test_catches_without_a_defender_get_a_defender_cell_of_their_own() -> None:
    data = synthetic_hesitation_data(2)
    table = data.catches["commit"].copy()
    table.loc[table.index[:3], "defenderId"] = np.nan
    cells = keyed(table)["defender_cell"]
    assert cells.iloc[:3].nunique() == 3
    assert not cells.str.startswith("nan").any()


def test_sensitivity_7_changes_only_the_last_row_and_prints_the_all_t_variant(tmp_path: Path) -> None:
    summary = run_pipeline(tmp_path, synthetic_hesitation_data(2), SMALL)
    entries = {entry["name"]: entry for entry in summary["sensitivities"]["entries"]}
    primary_catches = summary["landmark"]["catches"]
    assert entries["7"]["catches"] == primary_catches
    assert entries["7"]["rows"] >= summary["landmark"]["rows"]
    assert entries["7b"]["catches"] > primary_catches


def test_the_checkpoint_key_follows_the_step_5_modules_the_simulations_use(monkeypatch: pytest.MonkeyPatch) -> None:
    data = synthetic_hesitation_data(2)
    pop = hr.population(data)
    before = hr.checkpoint_key(pop, data, SMALL)
    files = hr.checkpoint_files()
    assert {path.name for path in files} >= {"race_data.py", "race_simulation.py", "hesitation_report.py"}
    monkeypatch.setattr(hr, "checkpoint_files", lambda: files[:-1])
    assert hr.checkpoint_key(pop, data, SMALL) != before


@pytest.mark.parametrize("evidence", hr.EVIDENCE)
def test_a_positive_estimate_is_never_described_as_a_cost_and_carries_no_headline(evidence: str) -> None:
    values = numbers(0.02, 0.005, 0.04) if evidence != "not_detected" else numbers(0.002, -0.004, 0.008)
    sentence = outcome_sentence(evidence, values)
    assert "cost of hesitating" not in sentence
    assert "points of cost" not in sentence
    assert hr.headline(evidence, values["x"]) is None


def test_the_not_detected_sentence_keeps_the_hypothetical_cost_verbatim_with_a_positive_estimate() -> None:
    sentence = outcome_sentence("not_detected", numbers(0.002, -0.004, 0.008))
    assert "No association between decision time and the possession's points is detected in ten games: 0.0020 points" in sentence
    assert "samples with a true cost of 0.05 points per second and in 80.0% with 0.1;" in sentence
    assert sentence.endswith("the interval excludes a cost of 0.05 points per second, the size suggested earlier.")
