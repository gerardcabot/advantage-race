from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from advantage_race import cards_report, cards_season
from advantage_race.cards_data import METRIC_BY_ID, synthetic_cards_data
from advantage_race.closing_model import SamplerSettings
from advantage_race.race_simulation import calibration_threshold
from tests import race_tasks
from tests.cards_fixtures import write_step6, write_step7


def counted(spec: int) -> dict[str, Any]:
    return {"value": spec * 2, "nan": float("nan")}


def test_runner_checkpoints_each_task_and_reuses_it(tmp_path: Path) -> None:
    lines: list[str] = []
    runner = cards_report.Runner(tmp_path, 1, lines.append)
    first = runner.run({"fit:a": (counted, 3), "fit:b": (counted, 4)})
    assert first["fit:a"]["value"] == 6
    assert first["fit:a"]["nan"] is None
    again = runner.run({"fit:a": (counted, 3), "fit:b": (counted, 5)})
    assert [line for line in lines if line.startswith("tasks:")] == ["tasks: 0 cached, 2 to run", "tasks: 1 cached, 1 to run"]
    assert sorted(line for line in lines if line.endswith(" done")) == ["fit:a done", "fit:b done", "fit:b done"]
    assert again["fit:b"]["value"] == 10
    assert len(list(tmp_path.glob("fit_a_*.json"))) == 1


def test_jsonable_turns_nan_into_null_and_infinity_into_text() -> None:
    value = cards_report.jsonable({"a": np.array([1.0, np.nan, np.inf]), "b": np.int64(2), "c": np.bool_(True)})
    assert value == {"a": [1.0, None, "inf"], "b": 2, "c": True}
    json.dumps(value, allow_nan=False)


def test_preregistered_counts_are_the_design_defaults() -> None:
    config = cards_report.CardsConfig()
    assert config.preregistered
    assert config.calibration_seeds == 400
    assert config.splits == 200
    assert config.game_resamples == 999
    assert config.splits_per_resample == 50
    assert config.plasmode_seeds == 100
    assert config.settings.chains == 4 and config.settings.warmup == 1000 and config.settings.draws == 1000
    assert not replace(config, splits=199).preregistered
    assert not replace(config, settings=replace(config.settings, draws=500)).preregistered


def test_a_synthetic_run_does_not_replace_real_outputs(tmp_path: Path) -> None:
    (tmp_path / "player_cards.json").write_text(json.dumps({"synthetic": None}))
    with pytest.raises(SystemExit):
        cards_report.refuse_to_replace_real(tmp_path)
    (tmp_path / "player_cards.json").write_text(json.dumps({"synthetic": "synthetic-1"}))
    cards_report.refuse_to_replace_real(tmp_path)


def payload_inputs(converged: bool, r_split: float, low: float, calibrated: bool) -> dict[str, Any]:
    data = synthetic_cards_data(1)
    variant = cards_report.variant_frames(data)[("P1", "primary")]
    players = sorted(int(player) for player in variant.frame.frame["player"].unique())
    count = len(players)
    lows = [0.0] * (count - 1) + [low]
    fit = {
        "converged": converged,
        "players": {
            "player_id": players,
            "mean": [1.0] * count,
            "low": [0.5] * count,
            "high": [1.5] * count,
            "raw_mean": [1.0] * count,
            "reliability": [0.4] * count,
        },
        "league": {"mean": 1.0, "low": 0.9, "high": 1.1},
        "tau": {},
        "sigma": {},
        "alpha": {},
        "n_star": 20.0,
        "model_reliability": {},
        "diagnostics": {"outcome": "pass" if converged else "fail_budget", "max_rhat": 1.001},
    }
    block = {
        "split_half": {"estimate": r_split, "harmonic_n": 11.0, "interval": [0.1, 0.9]},
        "level_two": {
            "reliability_low": lows,
            "n_star_up": 40.0,
            "n_star_bootstrap_interval": [10.0, 80.0],
            "tau2_low": 0.01,
            "tau2_eb": 0.02,
        },
    }
    null = {"calibrated": calibrated}
    return {
        "metric": METRIC_BY_ID["P1"],
        "variant": variant,
        "fit": fit,
        "block": block,
        "null": null,
        "names": data.names,
        "teams": data.teams,
    }


@pytest.mark.parametrize(
    ("converged", "split", "low", "calibrated", "status", "shown"),
    [
        (True, 0.6, 0.5, True, "separates_players", 1),
        (True, 0.6, 0.4999, True, "separates_players", 0),
        (True, 0.3, 0.5, True, "separates_high_volume_players", 1),
        (True, 0.3, 0.4999, True, "does_not_separate_players", 0),
        (True, 0.6, 0.9, False, "separates_players", 0),
        (False, 0.9, 0.9, True, "fit_failed", 0),
    ],
)
def test_metric_payload_applies_the_display_rule_and_the_calibration_gate(
    converged: bool, split: float, low: float, calibrated: bool, status: str, shown: int
) -> None:
    payload = cards_report.metric_payload(**payload_inputs(converged, split, low, calibrated))
    assert payload["status"] == status
    assert sum(player["shown"] for player in payload["players"]) == shown
    if not calibrated:
        assert any("rule not calibrated for this metric" in note for note in payload["notes"])


FORBIDDEN_KEYS = ("cost", "slope", "rank", "percentile")


def keys_of(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set(value) | set().union(*(keys_of(item) for item in value.values()))
    if isinstance(value, list):
        return set().union(*(keys_of(item) for item in value))
    return set()


@pytest.mark.heavy
def test_synthetic_pipeline_writes_the_documented_outputs(tmp_path: Path) -> None:
    data = synthetic_cards_data(5)
    players = sorted(int(player) for player in data.season_shots["player_id"].unique())
    config = cards_report.CardsConfig(
        seed=5,
        workers=1,
        settings=SamplerSettings(2, 100, 100, 5, 0.95, 200, 0.99, "sequential"),
        splits=2,
        game_resamples=4,
        splits_per_resample=1,
        franks_resamples=3,
        calibration_seeds=2,
        plasmode_seeds=1,
        power_seeds=2,
        season_seeds=2,
        player_resamples=5,
        possession_resamples=5,
        step6_dir=write_step6(tmp_path / "six", players),
        step7_dir=write_step7(tmp_path / "seven", "confirmed"),
    )
    outputs = tmp_path / "out"
    cards_report.cards(data, config, outputs, lambda _: None)
    cards = json.loads((outputs / "player_cards.json").read_text())
    season = json.loads((outputs / "season_cards.json").read_text())
    team = json.loads((outputs / "team_summary.json").read_text())
    assert cards["synthetic"] == "synthetic-5"
    assert cards["causal"] is False
    assert [metric["id"] for metric in cards["metrics"]] == list(METRIC_BY_ID)
    assert {"S1", "S2_turnover", "S2_kickout", "S3_two", "S3_three", "S4", "S5"} <= {metric["id"] for metric in season["metrics"]}
    assert cards["league_footer"]["overlay"] is True
    assert team["descriptive"] is True
    for payload in (cards, season, team):
        assert not [key for key in keys_of(payload) if set(key.lower().split("_")) & set(FORBIDDEN_KEYS)]
    markdown = (outputs / "player_cards.md").read_text()
    assert cards_report.SYNTHETIC_MARK in markdown


ROBUST_FIXTURE = Path(__file__).parent / "data" / "robust_summary_synthetic.json"


def test_step_10_lambda_max_is_read_from_the_writer_output_when_lambda_is_not_read() -> None:
    summary = json.loads(ROBUST_FIXTURE.read_text())
    value, source = cards_report.step10_lambda(summary, synthetic_run=True)
    assert value == pytest.approx(summary["lambda_max"]["lambda_max"])
    assert source == "lambda_max"


def test_step_10_lambda_posterior_median_is_used_when_lambda_is_read() -> None:
    summary = json.loads(ROBUST_FIXTURE.read_text())
    summary["identification"]["lambda_read"] = True
    value, source = cards_report.step10_lambda(summary, synthetic_run=True)
    assert value == pytest.approx(summary["error_models"]["R2"]["parameters"]["lambda"][1])
    assert source == "lambda posterior median (error model R2)"
    del summary["error_models"]["R2"]
    with pytest.raises(cards_season.SchemaError, match="error_models.R2.parameters.lambda"):
        cards_report.step10_lambda(summary, synthetic_run=True)


def test_step_10_summary_from_a_synthetic_run_is_refused_by_a_real_run() -> None:
    summary = json.loads(ROBUST_FIXTURE.read_text())
    with pytest.raises(cards_season.SchemaError, match="synthetic"):
        cards_report.step10_lambda(summary, synthetic_run=False)


def test_tracking_error_bound_records_the_step_10_file_hash() -> None:
    data = synthetic_cards_data(1)
    result = cards_report.tracking_error_bound(data, {"tau": {"median": 0.5}}, ROBUST_FIXTURE)
    assert result["status"] == "ok"
    assert len(result["step10_hash"]) == 16
    assert result["lambda"] == pytest.approx(json.loads(ROBUST_FIXTURE.read_text())["lambda_max"]["lambda_max"])


def test_calibration_rate_gives_the_pre_registered_28_of_400() -> None:
    assert calibration_threshold(400, cards_report.CALIBRATION_RATE) == 28


def test_p1_card_always_carries_the_p1_status_note_and_other_cards_do_not() -> None:
    inputs = payload_inputs(True, 0.3, 0.1, True)
    payload = cards_report.metric_payload(**inputs)
    assert any("An earlier look at the spread of decision times" in note for note in payload["notes"])
    other = cards_report.metric_payload(**{**inputs, "metric": METRIC_BY_ID["P2"]})
    assert not any("An earlier look" in note for note in other["notes"])


def test_a_metric_without_a_calibration_result_shows_no_player() -> None:
    inputs = payload_inputs(True, 0.6, 0.9, True)
    payload = cards_report.metric_payload(**{**inputs, "null": {}})
    assert not any(player["shown"] for player in payload["players"])
    assert payload["players"][-1]["line"] == "not shown: rule not calibrated for this metric"


def season_metric(metric_id: str, table: pd.DataFrame, extra: dict[str, Any] | None = None) -> cards_season.SeasonMetric:
    return cards_season.SeasonMetric(metric_id, "x", "x", table, 0.04, 0.03, "x", 50.0, 0.7, extra or {})


def test_season_calibration_that_cannot_run_is_not_calibrated_and_hides_players() -> None:
    table = pd.DataFrame({"player_id": [1, 2], "mean": [0.1, -0.1], "low": [-0.1, -0.3], "high": [0.3, 0.1], "reliability_low": [0.9, 0.2]})
    metric = season_metric("S3_two", table)
    calibration = cards_report.season_calibration(metric, np.random.default_rng(1), 2, 1)
    assert calibration["calibrated"] is None
    payload = cards_report.gated_season_payload(metric, calibration, True)
    assert not any(player["shown"] for player in payload["players"])
    assert payload["note_calibration"].startswith("rule not calibrated for this metric")


def test_season_base_for_drives_uses_the_drives_and_the_average_player_rate() -> None:
    table = pd.DataFrame({"player_id": [1, 2], "drives": [30.0, 60.0], "mean": [1.0, 1.2]})
    trials, base, kind = cards_report.season_base(season_metric("S1", table, {"base_rate": 0.42}))
    np.testing.assert_array_equal(trials, [30.0, 60.0])
    assert base == pytest.approx(0.42)
    assert kind == "shrinkage"


def test_season_base_for_shooters_uses_the_exported_attempts_and_made() -> None:
    table = pd.DataFrame({"player_id": [1, 2], "attempts": [100.0, 300.0], "made": [40.0, 150.0]})
    trials, base, kind = cards_report.season_base(season_metric("S3_three", table))
    np.testing.assert_array_equal(trials, [100.0, 300.0])
    assert base == pytest.approx(190 / 400)
    assert kind == "interval"
    assert cards_report.season_base(season_metric("S3_three", table.drop(columns="made"))) is None


def test_preregistered_also_compares_the_extension_settings() -> None:
    config = cards_report.CardsConfig()
    assert not replace(config, settings=replace(config.settings, max_draws=5000)).preregistered
    assert not replace(config, settings=replace(config.settings, max_target_accept=0.95)).preregistered
    assert not replace(config, settings=replace(config.settings, chain_method="parallel")).preregistered


def test_checkpoint_digest_covers_the_imported_protocol_modules() -> None:
    names = {path.name for path in cards_report.module_paths()}
    assert {"closing_model.py", "race_model.py", "race_simulation.py", "cards_reliability.py"} <= names


def test_a_real_run_writes_the_markdown_into_the_repository_docs_by_default() -> None:
    from advantage_race import cards_cli

    assert cards_cli.results_path(None, None) == cards_cli.REPOSITORY_RESULTS
    assert cards_cli.REPOSITORY_RESULTS.parent.name == "docs"
    assert cards_cli.results_path(3, None) is None
    assert cards_cli.results_path(3, Path("x.md")) == Path("x.md")


def test_every_cards_worker_hashes_strings_the_same_whatever_the_parent_hash_seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hashes = []
    for seed in ("1", "2"):
        monkeypatch.setenv("PYTHONHASHSEED", seed)
        runner = cards_report.Runner(tmp_path / seed, 2, lambda _: None)
        hashes.append(runner.run({"hash": (race_tasks.string_hash, "advantage race")})["hash"]["hash"])
    assert hashes[0] == hashes[1]


def test_a_single_cards_worker_runs_its_tasks_outside_the_parent_process_with_the_pool_hash_seed(tmp_path: Path) -> None:
    task = {"hash": (race_tasks.string_hash, "advantage race")}
    single = cards_report.Runner(tmp_path / "single", 1, lambda _: None).run(task)["hash"]["hash"]
    assert single == cards_report.Runner(tmp_path / "pool", 2, lambda _: None).run(task)["hash"]["hash"]
    process = cards_report.Runner(tmp_path / "pid", 1, lambda _: None).run({"process": (race_tasks.process, "advantage race")})
    assert process["process"]["pid"] != os.getpid()


def test_an_end_type_draws_file_recorded_relative_to_another_directory_is_found_next_to_the_step_6_outputs(tmp_path: Path) -> None:
    outputs = tmp_path / "cache" / "value" / "outputs"
    draws = tmp_path / "cache" / "value" / "draws" / "draws_a.npz"
    outputs.mkdir(parents=True)
    draws.parent.mkdir(parents=True)
    draws.write_bytes(b"")
    assert cards_report.end_type_draws_path(outputs, ".cache/advantage_race/value/draws/draws_a.npz") == draws
    beside = outputs / "draws_b.npz"
    beside.write_bytes(b"")
    assert cards_report.end_type_draws_path(outputs, "elsewhere/draws_b.npz") == beside
    assert cards_report.end_type_draws_path(outputs, str(draws)) == draws
