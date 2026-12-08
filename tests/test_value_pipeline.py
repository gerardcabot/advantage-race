from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from advantage_race import cli, value_report
from advantage_race.closing_model import SamplerSettings
from advantage_race.value_label import EVIDENCE
from advantage_race.value_markdown import results_markdown
from advantage_race.value_outputs import BUILDERS, outputs, violations
from advantage_race.value_report import REAL_STAGES, STAGES, Run, ValueConfig, prepare, simulations_path
from advantage_race.value_synthetic import synthetic_value_data

pytestmark = pytest.mark.heavy

SECTIONS = ("continuation", "label", "primary", "frozen", "tracking", "predictions", "drive", "pass", "bias", "coherence", "consistency")


def same(first: object, second: object) -> bool:
    return json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_the_pipeline_freezes_the_simulations_first_resumes_and_delivers_every_output(tmp_path: Path) -> None:
    data, episodes = synthetic_value_data(0, shots=500, drives=300, passes=300, games=4, players=20)
    settings = SamplerSettings(chains=1, warmup=30, draws=30, seed=0, target_accept=0.8, max_draws=30, max_target_accept=0.95)
    config = ValueConfig(
        settings,
        2,
        4,
        simulation_seeds=2,
        nuts_seeds=1,
        bootstrap_resamples=6,
        bias_replicates=2,
        block_imputations=2,
        map_refit_resamples=2,
        coverage_resamples=2,
    )
    first: list[str] = []
    summary = value_report.value(tmp_path, data, episodes, config, first.append)
    frozen = next(position for position, line in enumerate(first) if line.startswith("simulations frozen"))
    stages = [first.index(f"stage {stage}") for stage in REAL_STAGES]
    assert frozen < stages[0] and stages == sorted(stages)
    for key in ("data", "simulations", "preregistered", "summary_file", *SECTIONS):
        assert key in summary, key
    assert summary["preregistered"] == {
        "counts": False,
        "settings": False,
        "real_data_tasks_written_before_the_simulations_were_frozen": False,
        "holds": False,
    }
    assert summary["label"]["evidence"] in EVIDENCE
    assert summary["label"]["causal"] is False and summary["horizon"] == "possession"
    assert summary["frozen"]["fed_back_to_step_5"] is False
    assert summary["drive"]["origin_adjusted"] is False
    assert summary["synthetic"] == "synthetic-0"
    tracking = summary["tracking"]
    for value in ("two", "three"):
        for quantity in value_report.CURVE_QUANTITIES:
            assert len(tracking["curves"][value][quantity]["estimate"]) == len(tracking["curves"][value]["gaps"])
    assert {"E1", "E2", "E3", "validated", "label"} <= set(tracking["engine_validation"])
    assert "E4" in summary["simulations"]["engine_validation"]
    assert set(tracking["free_throw_constant_leave_one_game_out"]) == {"release", "gather"}
    assert summary["coherence"]["check"]["horizon"] == "chance"
    assert all("a_two" in row for row in summary["continuation"]["leave_one_game_out"].values())
    for path in summary["drive"]["theta_draws_file"].values():
        assert Path(path).is_file()
    stored = json.loads(Path(summary["summary_file"]).read_text())
    produced = outputs(stored)
    assert set(produced) == set(BUILDERS)
    assert violations(produced) == []
    report = results_markdown(stored)
    assert summary["label"]["sentence"] in report
    assert results_markdown(json.loads(json.dumps(summary))) == report
    frozen_file = simulations_path(Run(tmp_path, data, config, prepare(data, episodes, config)))
    frozen_text = frozen_file.read_text()
    second: list[str] = []
    again = value_report.value(tmp_path, data, episodes, config, second.append)
    task_lines = [line for line in second if line.startswith("tasks:")]
    assert task_lines and all(line.endswith(" 0 to run") for line in task_lines)
    assert frozen_file.read_text() == frozen_text
    for key in ("simulations", *SECTIONS):
        assert same(again[key], summary[key]), key
    third: list[str] = []
    partial = value_report.value(tmp_path, data, episodes, replace(config, stages=("label",)), third.append)
    assert "stage label" in third and not any(line.startswith(f"stage {stage}") for line in third for stage in STAGES if stage != "label")
    for key in SECTIONS:
        assert same(partial[key], summary[key]), key
    results_file = tmp_path / "docs" / "value_results.md"
    code = cli.main(
        ["value", "--from-summary", summary["summary_file"], "--results-file", str(results_file), "--outputs-dir", str(tmp_path / "out")]
    )
    assert code == 0
    assert partial["summary_file"] == summary["summary_file"]
    assert results_file.read_text() == results_markdown(json.loads(Path(summary["summary_file"]).read_text()))
    assert {path.stem for path in (tmp_path / "out").glob("*.json")} == set(BUILDERS)
    assert {path.name for path in (tmp_path / "out").glob("*.npz")} == {"drive_value_theta_possession.npz", "drive_value_theta_chance.npz"}
    assert "{'" not in results_file.read_text() and '{"' not in results_file.read_text()
