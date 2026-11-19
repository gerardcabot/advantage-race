from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from advantage_race import closing_report, race_report
from advantage_race.cli import build_parser, race_config
from advantage_race.closing_model import SamplerSettings
from advantage_race.closing_report import GameTables, concatenate
from advantage_race.race_data import CAUSES, THRESHOLDS_FT, fold_horizon, person_period, row_step
from advantage_race.race_markdown import FAILED_FIT, NOT_VALIDATED, results_markdown
from advantage_race.race_model import MODEL_A, fit_levels
from advantage_race.race_report import (
    PRIMARY_DATA,
    STAGES,
    RaceConfig,
    RaceData,
    Run,
    check_horizon,
    open_data,
    source_files,
)
from advantage_race.race_simulation import fold_designs
from tests import race_tasks
from tests.race_fixtures import report_summary, synthetic_games

SETTINGS = SamplerSettings(chains=1, warmup=10, draws=10, seed=0, target_accept=0.8, max_draws=10, max_target_accept=0.95)
STEP_4_DIGEST = "26b1783202052bdf"


def race_data(games: list[GameTables], held_out: dict[int, GameTables] | None = None) -> RaceData:
    episodes, panel = concatenate(games)
    return RaceData(
        tuple(games), held_out or {game.game_id: game for game in games}, episodes, panel, row_step(person_period(episodes, panel))
    )


def test_step_5_has_its_own_digest_and_leaves_step_4s_untouched() -> None:
    assert {path.name for path in closing_report.source_files()} == {"closing_data.py", "closing_model.py", "closing_report.py"}
    assert closing_report.code_digest() == STEP_4_DIGEST
    names = {path.name for path in source_files()}
    race_modules = ("race_data", "race_model", "race_map", "race_simulation", "race_bias", "race_outputs", "race_report")
    assert {f"{name}.py" for name in race_modules} <= names
    assert {"closing_data.py", "closing_model.py", "closing_report.py", "geometry.py", "episodes.py", "episode_store.py"} <= names
    assert "race_markdown.py" not in names and "cli.py" not in names
    assert race_report.code_digest() != closing_report.code_digest()


def test_the_step_5_digest_follows_every_imported_module(monkeypatch: pytest.MonkeyPatch) -> None:
    before = race_report.code_digest()
    for name in ("geometry.py", "closing_report.py", "race_bias.py"):
        target = Path(race_report.__file__).with_name(name)
        original = Path.read_bytes

        def edited(path: Path, changed: Path = target, reader: object = original) -> bytes:
            return reader(path) + b"\n" if path == changed else reader(path)

        monkeypatch.setattr(Path, "read_bytes", edited)
        assert race_report.code_digest() != before, name
        monkeypatch.undo()
    assert race_report.code_digest() == before


def test_race_checkpoints_change_with_the_code_and_settings_but_not_with_run_time_options(tmp_path: Path) -> None:
    data = race_data(synthetic_games(2, 10, 0))
    config = RaceConfig(SETTINGS, 1, 1)
    before = Run(tmp_path, data, config, "a").path("nuts", ["primary", "A", "full"])
    assert before == Run(tmp_path, data, config, "a").path("nuts", ["primary", "A", "full"])
    assert Run(tmp_path, data, config, "b").path("nuts", ["primary", "A", "full"]) != before
    assert "race" in before.parts and "closing" not in before.parts
    runtime_only = replace(config, workers=7, map_workers=9, stages=("gate",))
    assert Run(tmp_path, data, runtime_only, "a").identity() == Run(tmp_path, data, config, "a").identity()
    for settings in (replace(SETTINGS, seed=1), replace(SETTINGS, draws=20), replace(SETTINGS, target_accept=0.9)):
        assert Run(tmp_path, data, replace(config, settings=settings), "a").path("nuts", ["primary", "A", "full"]) != before
    other_grid = replace(config, thresholds=(5.0,))
    assert Run(tmp_path, data, other_grid, "a").identity() == Run(tmp_path, data, config, "a").identity()
    assert Run(tmp_path, data, other_grid, "a").output("curves") != Run(tmp_path, data, config, "a").output("curves")


def test_logo_folds_train_without_the_held_out_game_and_test_on_its_rebuilt_episodes() -> None:
    games = synthetic_games(3, 30, 4)
    rebuilt = {}
    for game in games:
        episodes = game.episodes.assign(pass_flight_s=game.episodes["pass_flight_s"] * 2.0)
        rebuilt[game.game_id] = GameTables(game.game_id, episodes, game.panel, game.key)
    data = race_data(games, rebuilt)
    for fold in data.folds(PRIMARY_DATA):
        assert fold.game not in set(fold.train_rows["game_id"]) and fold.game not in set(fold.train_table["game_id"])
        assert set(fold.test_rows["game_id"]) == {fold.game}
        original = games[[game.game_id for game in games].index(fold.game)].episodes.set_index("episode_id")["pass_flight_s"]
        assert np.allclose(
            np.exp(fold.test_table.set_index("episode_id")["log_pass_flight_s"]), 2.0 * original.loc[fold.test_table["episode_id"]]
        )
        train, test, scaling = fold_designs(fold, MODEL_A, CAUSES, data.step_s)
        assert fold.game not in train.levels["game"]
        assert (test.groups["game"] == len(train.levels["game"])).all()
        assert train.levels == fit_levels(fold.train_table)
        assert scaling.means["log_pass_flight_s"] == pytest.approx(fold.train_table["log_pass_flight_s"].mean())
        column = MODEL_A.columns().index("log_pass_flight_s")
        first = test.fixed[np.flatnonzero(np.r_[True, np.diff(test.episode) != 0]), column]
        expected = (
            fold.test_table.set_index("episode_id").loc[list(test.episode_ids), "log_pass_flight_s"] - scaling.means["log_pass_flight_s"]
        ) / scaling.scales["log_pass_flight_s"]
        assert np.allclose(first, expected.to_numpy())


def test_a_held_out_game_with_the_latest_events_cannot_raise_the_check_horizon() -> None:
    causes = ("shoot", "pass")

    def rows(game: int, last_row: int) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "episode_id": [f"g{game}{cause}" for cause in causes],
                "game_id": game,
                "row": [last_row, last_row],
                "cause": list(causes),
            }
        )

    train = pd.concat([rows(1, 5), rows(2, 7)], ignore_index=True)
    test = rows(3, 40)
    assert fold_horizon(pd.concat([train, test], ignore_index=True), causes) == 7
    assert check_horizon(train, test, causes) == fold_horizon(train, causes) == 5
    assert check_horizon(train, rows(3, 3), causes) == 3
    for fold in race_data(synthetic_games(3, 120, 6)).folds(open_data(4.0)):
        assert fold.game not in set(fold.train_rows["game_id"])
        assert set(fold.test_rows["game_id"]) <= {fold.game}


def test_cli_parses_the_race_command_with_the_protocol_defaults() -> None:
    arguments = build_parser().parse_args(["race", "--stages", "simulations", "gate", "--results-file", "out.md"])
    config = race_config(arguments)
    assert config.stages == ("simulations", "gate")
    assert config.thresholds == THRESHOLDS_FT
    rerun = race_config(build_parser().parse_args(["race", "--stages", "first_event", "--thresholds", "4.7", "4.2", "5.3"]))
    assert rerun.thresholds == (4.7, 4.2, 5.3)
    assert build_parser().parse_args(["race", "--from-summary", "summary.json"]).from_summary == Path("summary.json")
    assert config.settings.chains == 4 and config.settings.warmup == 1000 and config.settings.draws == 1000
    assert config.settings.target_accept == 0.95 and config.settings.max_target_accept == 0.99 and config.settings.max_draws == 20000
    assert config.simulation_seeds == race_report.SIMULATION_SEEDS == 100
    assert config.bootstrap_resamples == 999 and config.bias_replicates == 100 and config.nuts_seeds == 3
    assert build_parser().parse_args(["race"]).stages == list(STAGES)


def test_real_data_stages_refuse_to_run_before_the_simulations_are_frozen(tmp_path: Path) -> None:
    data = race_data(synthetic_games(2, 80, 0))
    config = RaceConfig(SETTINGS, 1, 1, stages=("gate",))
    with pytest.raises(RuntimeError, match="simulations"):
        race_report.race(tmp_path, data, config, lambda message: None)


def test_a_game_drawn_twice_enters_the_bootstrap_as_two_games() -> None:
    data = race_data(synthetic_games(2, 20, 1))
    rows, table = data.frames(PRIMARY_DATA)
    resampled = race_report._resampled(table, [1, 1, 2])
    assert resampled["game_id"].nunique() == 3
    assert resampled["episode_id"].is_unique
    assert len(resampled) == 2 * int(table["game_id"].eq(1).sum()) + int(table["game_id"].eq(2).sum())


def test_bias_tables_take_the_gap_at_the_catch_from_the_perturbed_rows() -> None:
    data = race_data(synthetic_games(2, 20, 1))
    rows, table = data.frames(PRIMARY_DATA)
    moved = rows.assign(gap=rows["gap"] + 1.0)
    refreshed = race_report.refresh_table(table, moved)
    assert np.allclose(
        refreshed["first_gap"].to_numpy(), table.set_index("episode_id").loc[refreshed["episode_id"], "first_gap"].to_numpy() + 1.0
    )
    assert np.allclose(refreshed["log1p_first_gap"], np.log1p(refreshed["first_gap"]))


def test_curves_align_a_time_zero_component_that_lacks_a_cause() -> None:
    from advantage_race.race_model import Params, RaceScaling
    from advantage_race.race_outputs import Bundle, Context, from_catch_curves, template_design

    levels = {"zone": ("key",), "preceding": ("none",), "game": (1, 2)}
    scaling = RaceScaling({}, {}, (), 1.0)

    def bundle(causes: tuple[str, ...], n_rows: int, columns: tuple[str, ...]) -> Bundle:
        k = len(causes)
        params: Params = {"baseline": np.full((2, k, n_rows), -2.0), "coefficients": np.zeros((2, k, len(columns)))}
        for group in ("zone", "preceding", "game"):
            params[group] = np.zeros((2, k, len(levels[group]) + 2))
            params[f"{group}_sd"] = np.ones((2, k))
        return Bundle(params, scaling, template_design(columns, causes, levels, n_rows, 0.1, ("zone", "preceding", "game")))

    time_zero = bundle(("pass", "drive", "dribble", "other"), 1, ("log1p_first_gap",))
    model_b = bundle(CAUSES, 5, ("log1p_first_gap",))
    curves = from_catch_curves(time_zero, model_b, Context("population|q0.5", None, 5.0), 4)
    assert curves.shape == (2, 5, len(CAUSES) + 1)
    assert np.allclose(curves[:, :, 0][:, 0], np.exp(-2.0) / (1 + 5 * np.exp(-2.0)) * (1 - 4 * np.exp(-2.0) / (1 + 4 * np.exp(-2.0))))
    assert np.allclose(curves.sum(axis=2), 1.0)


def section(report: str, heading: str) -> str:
    return report.split(heading)[1].split("\n## ")[0]


def test_the_report_is_a_pure_function_of_the_summary_json() -> None:
    summary = report_summary()
    report = results_markdown(summary)
    assert results_markdown(json.loads(json.dumps(summary))) == report
    assert NOT_VALIDATED not in report and FAILED_FIT not in report
    assert "t_0.975,9 x se" in report and "the 22 gate NUTS fits" in report
    assert "t_0.975,7 x se" in results_markdown(report_summary(8)) and "the 18 gate NUTS fits" in results_markdown(report_summary(8))


def test_map_results_of_an_engine_that_failed_v1_are_reported_as_not_validated() -> None:
    summary = report_summary()
    summary["agreement"]["map_engine"] = {"validated": False, "failed": ["V1"]}
    report = results_markdown(summary)
    assert NOT_VALIDATED in section(report, "## Gate 2").split("MAP (secondary engine)")[0].splitlines()[-1]
    assert NOT_VALIDATED not in section(report, "## Gate 2").split("NUTS (primary engine)")[0]
    for heading in ("## Per-game cluster bootstrap", "## Measurement-error bias analysis"):
        assert NOT_VALIDATED in section(report, heading), heading


def test_power_from_an_engine_that_failed_v4_is_reported_as_such() -> None:
    summary = report_summary()
    summary["simulations"]["v4"] = {"passed": False}
    power = [line for line in results_markdown(summary).splitlines() if "power_gap: pass rate" in line]
    assert power and all(f"{NOT_VALIDATED} (V4 failed)" in line for line in power)


def test_a_run_off_the_preregistered_counts_or_order_is_qualified() -> None:
    summary = report_summary()
    summary["gate"]["preregistered"] = {
        "holds": False,
        "simulation_counts": False,
        "real_data_tasks_written_before_the_simulations_were_frozen": ["nuts primary A full"],
    }
    outcome = next(line for line in results_markdown(summary).splitlines() if line.startswith("**Outcome"))
    assert "not a pre-registered result" in outcome and "frozen 1" in outcome


def test_curves_and_metrics_from_fits_that_failed_the_protocol_are_marked() -> None:
    summary = report_summary()
    summary["outputs"]["curves_from_failed_fits"] = ["surface"]
    summary["outputs"]["failed_fits"] = ["A"]
    summary["gate"]["metrics_from_failed_fits"] = ["primary A 1"]
    report = results_markdown(summary)
    assert any(line.startswith(f"surface ({FAILED_FIT})") for line in report.splitlines())
    assert not any(line.startswith(f"from_catch|population|q0.5 ({FAILED_FIT})") for line in report.splitlines())
    assert f"catch-level se of A - B ({FAILED_FIT}: primary A 1)" in report


def test_the_report_renders_from_a_summary_file_without_running(tmp_path: Path) -> None:
    from advantage_race.cli import main

    path = tmp_path / "summary.json"
    path.write_text(json.dumps(report_summary()))
    output = tmp_path / "race_results.md"
    assert main(["race", "--from-summary", str(path), "--results-file", str(output)]) == 0
    assert output.read_text() == results_markdown(report_summary())


def task_pending(tmp_path: Path, names: list[str], crashing: str | None = None, seconds: float = 1.0) -> race_report.Pending:
    markers = tmp_path / "markers"
    markers.mkdir(exist_ok=True)
    pending: race_report.Pending = {}
    for name in names:
        function = race_tasks.crash if name == crashing else race_tasks.finish
        delay = 0.0 if name == crashing else seconds
        pending[("task", name)] = (function, (str(markers), name, delay), tmp_path / "tasks" / f"{name}.json", "map")
    return pending


def test_a_crashed_task_stops_new_tasks_and_keeps_every_finished_one(tmp_path: Path) -> None:
    names = [f"t{index}" for index in range(8)]
    pending = task_pending(tmp_path, names, crashing="t0")
    messages: list[str] = []
    with pytest.raises(race_report.TaskFailure) as raised:
        race_report.run_tasks(pending, RaceConfig(SETTINGS, 2, 2), messages.append)
    assert list(raised.value.failures) == [("task", "t0")]
    finished = {path.name for path in (tmp_path / "markers").iterdir()}
    cached = {path.stem for path in (tmp_path / "tasks").glob("*.json")}
    assert cached == finished
    assert "t0" not in cached
    assert len(finished) < len(names) - 1
    for name in cached:
        stored = json.loads((tmp_path / "tasks" / f"{name}.json").read_text())
        assert stored["name"] == name and stored["written_at_unix_s"] > 0


def test_a_resumed_run_reads_finished_tasks_and_runs_only_the_rest(tmp_path: Path) -> None:
    names = [f"t{index}" for index in range(4)]
    pending = task_pending(tmp_path, names, seconds=0.0)
    (tmp_path / "tasks").mkdir()
    for name in names[:2]:
        (tmp_path / "tasks" / f"{name}.json").write_text(json.dumps({"name": name, "cached": True}))
    messages: list[str] = []
    results = race_report.run_tasks(pending, RaceConfig(SETTINGS, 2, 2), messages.append)
    assert messages[0] == "tasks: 2 cached, 2 to run"
    assert {path.name for path in (tmp_path / "markers").iterdir()} == set(names[2:])
    assert all(results[("task", name)].get("cached") for name in names[:2])
    again: list[str] = []
    race_report.run_tasks(pending, RaceConfig(SETTINGS, 2, 2), again.append)
    assert again == ["tasks: 4 cached, 0 to run"]


BiasInputs = tuple[RaceData, pd.DataFrame, pd.DataFrame, pd.DataFrame, object]


@pytest.fixture(scope="module")
def bias_inputs() -> BiasInputs:
    from advantage_race.race_data import position_rows
    from advantage_race.race_simulation import truth_from_map

    data = race_data(synthetic_games(4, 70, 1))
    rows, table = data.frames(PRIMARY_DATA)
    truth, _ = truth_from_map(rows, table, MODEL_A, CAUSES, data.step_s)
    return data, rows, table, position_rows(data.panel, rows), truth


def bias_job(inputs: BiasInputs, structure: str | None, roughness: float, pairs: pd.DataFrame | None = None) -> race_report.BiasJob:
    data, rows, table, all_pairs, truth = inputs
    return race_report.BiasJob(0, structure, roughness, rows, table, all_pairs if pairs is None else pairs, truth, (4.0,), data.step_s, 50)


def test_every_structure_of_a_bias_replicate_shares_the_simulated_decisions(bias_inputs: BiasInputs) -> None:
    from advantage_race.race_bias import calibrate, positions
    from advantage_race.race_data import rate_change_variance

    _, rows, _, pairs, _ = bias_inputs
    base = race_report.bias_data(bias_job(bias_inputs, None, float("nan")))
    keyed = base.rows.set_index(["episode_id", "row"])["cause"]
    for structure in race_report.STRUCTURES:
        roughness = calibrate(structure, positions(pairs), rate_change_variance(rows), 0.1)
        perturbed = race_report.bias_data(bias_job(bias_inputs, structure, roughness))
        assert perturbed.rows.set_index(["episode_id", "row"])["cause"].equals(keyed), structure
        assert perturbed.realised_rate_change_variance is not None
        first = perturbed.rows[perturbed.rows["row"].eq(0)].set_index("episode_id").loc[perturbed.table["episode_id"], "gap"]
        assert np.allclose(perturbed.table["first_gap"].to_numpy(), first.to_numpy())


def test_a_zero_error_replicate_reproduces_the_unperturbed_fits_exactly(bias_inputs: BiasInputs) -> None:
    pairs = bias_inputs[3].assign(receiver_sigma=0.0, defender_sigma=0.0)
    unperturbed = race_report._bias_job(bias_job(bias_inputs, None, float("nan"), pairs))
    for structure in race_report.STRUCTURES:
        still = race_report._bias_job(bias_job(bias_inputs, structure, 0.0, pairs))
        assert still["race_coefficients"] == unperturbed["race_coefficients"], structure
        assert still["logo"]["difference"] == unperturbed["logo"]["difference"]
        assert still["first_event"] == unperturbed["first_event"]
        assert still["realised_rate_change_variance"] == 0.0
