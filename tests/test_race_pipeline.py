from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from advantage_race import race_report
from advantage_race.closing_model import SamplerSettings
from advantage_race.closing_report import concatenate
from advantage_race.race_data import person_period, row_step
from advantage_race.race_markdown import results_markdown
from advantage_race.race_report import RaceConfig, RaceData, Run, simulations_path
from tests.race_fixtures import synthetic_games

pytestmark = pytest.mark.heavy


def same(first: object, second: object) -> bool:
    return json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_the_pipeline_freezes_the_simulations_first_resumes_and_reruns_at_a_new_threshold(tmp_path: Path) -> None:
    games = synthetic_games(4, 70, 1)
    episodes, panel = concatenate(games)
    data = RaceData(tuple(games), {game.game_id: game for game in games}, episodes, panel, row_step(person_period(episodes, panel)))
    settings = SamplerSettings(chains=1, warmup=30, draws=30, seed=0, target_accept=0.8, max_draws=30, max_target_accept=0.95)
    config = RaceConfig(settings, 2, 4, simulation_seeds=2, nuts_seeds=1, bootstrap_resamples=2, bias_replicates=2)
    first: list[str] = []
    summary = race_report.race(tmp_path, data, config, first.append)
    frozen = next(position for position, line in enumerate(first) if line.startswith("simulations frozen"))
    stages = [first.index(f"stage {stage}") for stage in ("gate", "label", "first_event", "sensitivity")]
    assert frozen < stages[0] and stages == sorted(stages)
    for key in ("data", "simulations", "gate", "agreement", "outputs", "bootstrap", "bias", "summary_file"):
        assert key in summary, key
    assert summary["gate"]["preregistered"]["real_data_tasks_written_before_the_simulations_were_frozen"] == []
    assert summary["gate"]["preregistered"]["holds"] is False
    assert summary["bootstrap"]["resamples"] == 2 and summary["bias"]["replicates"] == 2
    assert set(summary["outputs"]["in_sample_aalen_johansen"]["4"]["illness_death"]) >= {"pooled"}
    frozen_file = simulations_path(Run(tmp_path, data, config))
    frozen_text = frozen_file.read_text()
    second: list[str] = []
    again = race_report.race(tmp_path, data, config, second.append)
    task_lines = [line for line in second if line.startswith("tasks:")]
    assert task_lines and all(line.endswith(" 0 to run") for line in task_lines)
    assert frozen_file.read_text() == frozen_text
    assert same(again["gate"], summary["gate"]) and same(again["outputs"], summary["outputs"])
    stored = json.loads((tmp_path / again["summary_file"]).read_text())
    assert results_markdown(stored) == results_markdown(again)
    third: list[str] = []
    rerun = race_report.race(tmp_path, data, replace(config, stages=("first_event",), thresholds=(5.0,)), third.append)
    assert not any(line.startswith("stage simulations") for line in third)
    assert frozen_file.read_text() == frozen_text and same(rerun["simulations"], summary["simulations"])
    assert set(rerun["data"]["first_events"]) == {"5"} and "5" in rerun["first_event_logo"]
    assert rerun["summary_file"] != summary["summary_file"]
    assert same(rerun["gate"]["nuts"], summary["gate"]["nuts"])
