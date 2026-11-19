from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from advantage_race import closing_report
from advantage_race.cli import build_parser, closing_config
from advantage_race.closing_data import CLOSEST, CONTINUOUS_COVARIATES, FRANKS
from advantage_race.closing_model import ESS_THRESHOLD, RHAT_THRESHOLD, ModelSpec, SamplerSettings
from advantage_race.closing_report import (
    LOGO_GROUPS,
    ClosingConfig,
    GameTables,
    checkpoint_path,
    derived_diagnostics_pass,
    draws_path,
    gate_verdict,
    logo_summary,
    logo_task_table,
    measurement_band,
    model_name,
    prepare,
    select_primary,
    select_structure,
    summary_path,
)
from tests.test_closing_data import episodes_frame, panel_frame

SETTINGS = SamplerSettings(chains=1, warmup=10, draws=10, seed=0, target_accept=0.8, max_draws=10, max_target_accept=0.95)
CONFIG = ClosingConfig(CLOSEST, SETTINGS, ("exponential",), logo_workers=1, run_logo=True, run_sensitivity=False)
PASSED = {"passed": True}


def fake_game(game_id: int, flight: float) -> GameTables:
    episodes = episodes_frame().iloc[:1].copy()
    panel = panel_frame()
    panel = panel[panel["episode_id"] == "e1"].copy()
    episode_id = f"g{game_id}"
    episodes["episode_id"] = episode_id
    episodes["gameId"] = game_id
    episodes["pass_flight_s"] = flight
    panel["episode_id"] = episode_id
    return GameTables(game_id, episodes, panel, f"key{game_id}")


def test_logo_tasks_train_without_the_held_out_game_and_score_it_with_training_scales() -> None:
    games = [fake_game(1, 0.5), fake_game(2, 1.0), fake_game(3, 2.0)]
    tasks = logo_task_table(games, {game.game_id: game for game in games}, CONFIG, [ModelSpec(shape="exponential")])
    assert set(tasks) == {(1, "exponential"), (2, "exponential"), (3, "exponential")}
    flights = {1: 0.5, 2: 1.0, 3: 2.0}
    for (held_out, _), (training, testing, spec, settings) in tasks.items():
        assert held_out not in training.levels["game"]
        assert training.n_episodes == 2 and testing.n_episodes == 1
        assert testing.game.tolist() == [len(training.levels["game"])]
        others = np.log([flights[game] for game in flights if game != held_out])
        position = CONTINUOUS_COVARIATES.index("log_pass_flight_s")
        expected = (np.log(flights[held_out]) - others.mean()) / others.std(ddof=1)
        assert testing.covariates[0, position] == pytest.approx(expected)
        assert spec.groups == LOGO_GROUPS
        assert settings == SETTINGS


def test_checkpoints_change_when_the_model_code_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    games = [fake_game(1, 0.5)]
    spec = ModelSpec()
    before = checkpoint_path(tmp_path, games, CONFIG, "fit", "second_order", spec)
    assert before == checkpoint_path(tmp_path, games, CONFIG, "fit", "second_order", spec)
    monkeypatch.setattr(closing_report, "code_digest", lambda: "changed")
    assert checkpoint_path(tmp_path, games, CONFIG, "fit", "second_order", spec) != before


def test_code_digest_covers_the_data_model_and_report_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    names = {path.name for path in closing_report.source_files()}
    assert names == {"closing_data.py", "closing_model.py", "closing_report.py"}
    before = closing_report.code_digest()
    assert len(before) == 16
    report = Path(closing_report.__file__)
    original = Path.read_bytes

    def edited(path: Path) -> bytes:
        return original(path) + b"\n" if path == report else original(path)

    monkeypatch.setattr(Path, "read_bytes", edited)
    assert closing_report.code_digest() != before


def test_checkpoints_ignore_run_time_options_but_not_sampler_settings(tmp_path: Path) -> None:
    games = [fake_game(1, 0.5)]
    spec = ModelSpec()
    before = checkpoint_path(tmp_path, games, CONFIG, "fit", "second_order", spec)
    runtime_only = replace(CONFIG, logo_workers=7, shapes=("exponential", "weibull"), run_logo=False, run_sensitivity=True)
    assert checkpoint_path(tmp_path, games, runtime_only, "fit", "second_order", spec) == before
    assert draws_path(tmp_path, games, runtime_only, "second_order", spec) == draws_path(tmp_path, games, CONFIG, "second_order", spec)
    assert summary_path(tmp_path, games, replace(CONFIG, logo_workers=7)) == summary_path(tmp_path, games, CONFIG)
    assert summary_path(tmp_path, games, runtime_only) != summary_path(tmp_path, games, CONFIG)
    for settings in (replace(SETTINGS, seed=1), replace(SETTINGS, max_draws=20), replace(SETTINGS, warmup=20)):
        assert checkpoint_path(tmp_path, games, replace(CONFIG, settings=settings), "fit", "second_order", spec) != before
    assert checkpoint_path(tmp_path, games, CONFIG, "fit", "second_order", replace(spec, structure="reduced")) != before


def test_model_names_mark_the_structure_and_the_dropout_link() -> None:
    assert model_name(ModelSpec(shape="second_order")) == "second_order"
    assert model_name(ModelSpec(shape="second_order", structure="reduced", dropout="mar")) == "second_order_reduced_mar"


def structure_scores(differences: list[float]) -> pd.DataFrame:
    rows = []
    for game, difference in enumerate(differences):
        rows.append({"game_id": game, "model": "a", "elpd": -100.0, "elpd_mcse": 0.1, "diagnostics_passed": True})
        rows.append({"game_id": game, "model": "a_reduced", "elpd": -100.0 + difference, "elpd_mcse": 0.1, "diagnostics_passed": True})
    return pd.DataFrame(rows)


def test_structure_rule_keeps_the_full_specification_unless_the_reduced_one_is_clearly_better() -> None:
    fits = {name: {"diagnostics": PASSED, "derived_diagnostics_passed": True} for name in ("a", "a_reduced")}
    small = structure_scores([0.5, 0.4, 0.3])
    assert select_structure(small, logo_summary(small), fits, "a")["structure"] == "full"
    noisy = structure_scores([20.0, -15.0, 1.0])
    assert select_structure(noisy, logo_summary(noisy), fits, "a")["structure"] == "full"
    clear = structure_scores([3.0, 2.5, 3.5, 2.8])
    chosen = select_structure(clear, logo_summary(clear), fits, "a")
    assert chosen["structure"] == "reduced" and chosen["comparison"]["difference"] == pytest.approx(11.8)
    failing = {**fits, "a": {"diagnostics": {"passed": False}, "derived_diagnostics_passed": True}}
    assert select_structure(small, logo_summary(small), failing, "a")["structure"] == "reduced"
    assert select_structure(None, None, fits, "a")["structure"] == "full"


def test_logo_summary_scores_differences_against_the_best_model_with_game_level_standard_error() -> None:
    scores = pd.DataFrame(
        {
            "game_id": [1, 1, 2, 2, 3, 3],
            "model": ["a", "b"] * 3,
            "elpd": [-10.0, -12.0, -20.0, -21.0, -5.0, -4.0],
            "elpd_mcse": [0.1] * 6,
            "diagnostics_passed": [True, True, True, False, True, True],
        }
    )
    summary = logo_summary(scores).set_index("model")
    assert summary.loc["a", "elpd_difference"] == 0.0
    differences = np.array([-2.0, -1.0, 1.0])
    assert summary.loc["b", "elpd_difference"] == pytest.approx(differences.sum())
    assert summary.loc["b", "difference_se"] == pytest.approx(np.sqrt(3 * differences.var(ddof=1)))
    assert summary.loc["b", "games_better_than_best"] == 1
    assert summary.loc["b", "folds_converged"] == 2 and summary.loc["a", "folds_converged"] == 3


def test_primary_is_the_best_held_out_shape_among_fully_converged_ones() -> None:
    logo = pd.DataFrame({"model": ["a", "b", "c"], "elpd": [-10.0, -5.0, -20.0], "folds_converged": [10, 9, 10], "folds": [10, 10, 10]})
    full = {name: {"diagnostics": PASSED, "derived_diagnostics_passed": True} for name in ("a", "b", "c")}
    assert select_primary(logo, full, ["a", "b", "c"])["model"] == "a"
    failing = {**full, "a": {"diagnostics": {"passed": False}, "derived_diagnostics_passed": True}}
    selection = select_primary(logo, failing, ["a", "b", "c"])
    assert selection["model"] == "c" and selection["rule_satisfied"]


def test_gate_requires_convergence_and_signal_beyond_the_measurement_band() -> None:
    typical = {"amplitude_ft_low": 4.0}
    good = {"diagnostics": PASSED, "derived_diagnostics_passed": True, "typical": typical}
    assert gate_verdict(good, 0.5, True)["passed"]
    assert not gate_verdict({**good, "diagnostics": {"passed": False}}, 0.5, True)["passed"]
    assert not gate_verdict(good, 0.5, False)["passed"]
    assert not gate_verdict(good, 4.0 / measurement_band(1.0, 0.95), True)["passed"]
    assert measurement_band(1.0, 0.95) == pytest.approx(np.sqrt(2) * 1.959964, rel=1e-6)


def test_held_out_preparation_reuses_training_standardisation_and_levels() -> None:
    episodes = episodes_frame()
    panel = panel_frame()
    training = prepare(episodes[episodes["gameId"] == 1], panel[panel["episode_id"] == "e1"], CLOSEST)
    testing = prepare(episodes[episodes["gameId"] == 2], panel[panel["episode_id"] == "e2"], CLOSEST, training)
    assert testing.standardisation == training.standardisation
    assert testing.arrays.levels == training.arrays.levels
    assert testing.arrays.game.tolist() == [len(training.arrays.levels["game"])]


def test_closing_curve_command_parses_sampler_settings() -> None:
    arguments = build_parser().parse_args(
        [
            "closing-curve",
            "--gap",
            FRANKS,
            "--chains",
            "2",
            "--draws",
            "50",
            "--shapes",
            "exponential",
            "free_damping",
            "--no-logo",
            "--results-file",
            "out.md",
        ]
    )
    assert arguments.results_file == Path("out.md")
    config = closing_config(arguments)
    assert config.gap == FRANKS
    assert config.settings.chains == 2
    assert config.settings.draws == 50
    assert config.shapes == ("exponential", "free_damping")
    assert not config.run_logo
    assert config.run_sensitivity


def test_derived_quantities_must_pass_the_ess_rule_as_well_as_r_hat() -> None:
    good = {f"half_life_s_{key}": value for key, value in (("rhat", 1.001), ("ess_bulk", 900.0), ("ess_tail", 900.0))}
    assert derived_diagnostics_pass(good)
    assert not derived_diagnostics_pass({**good, "half_life_s_ess_bulk": ESS_THRESHOLD - 1})
    assert not derived_diagnostics_pass({**good, "half_life_s_ess_tail": ESS_THRESHOLD - 1})
    assert not derived_diagnostics_pass({**good, "half_life_s_rhat": RHAT_THRESHOLD})
