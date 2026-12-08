from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from advantage_race import closing_report, race_report, value_report
from advantage_race.closing_model import SamplerSettings
from advantage_race.value_report import (
    BIAS_REPLICATES,
    BOOTSTRAP_RESAMPLES,
    NUTS_SEEDS,
    REAL_STAGES,
    SIMULATION_SEEDS,
    STAGES,
    STREAMS,
    Run,
    ValueConfig,
    children,
    jsonable,
    prepare,
    resamples,
    source_files,
    streams,
    written_before,
)
from advantage_race.value_synthetic import synthetic_value_data

STEP_4_DIGEST = "26b1783202052bdf"
STEP_5_DIGEST = "9953e02215df5af3"
SETTINGS = SamplerSettings(chains=1, warmup=30, draws=30, seed=0, target_accept=0.8, max_draws=30, max_target_accept=0.95)


def small_config(**changes: object) -> ValueConfig:
    base = ValueConfig(
        SETTINGS,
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
    return replace(base, **changes)


def test_step_6_has_its_own_digest_and_leaves_the_digests_of_steps_4_and_5_untouched() -> None:
    assert closing_report.code_digest() == STEP_4_DIGEST
    assert race_report.code_digest() == STEP_5_DIGEST
    names = {path.name for path in source_files()}
    modules = ("data", "label", "mapping", "continuation", "simulation", "drive", "pass", "frozen", "binomial", "shots", "nuts", "numeric")
    assert {f"value_{name}.py" for name in (*modules, "report")} <= names
    assert {"closing_report.py", "race_report.py", "race_map.py", "geometry.py"} <= names
    assert "value_outputs.py" in names and not {"cli.py", "value_markdown.py", "value_synthetic.py"} & names
    assert value_report.code_digest() not in (STEP_4_DIGEST, STEP_5_DIGEST)


def test_the_step_6_digest_follows_every_imported_module(monkeypatch: pytest.MonkeyPatch) -> None:
    before = value_report.code_digest()
    for name in ("value_label.py", "value_data.py", "race_map.py", "geometry.py"):
        target = Path(value_report.__file__).with_name(name)
        original = Path.read_bytes

        def edited(path: Path, changed: Path = target, reader: object = original) -> bytes:
            return reader(path) + b"\n" if path == changed else reader(path)

        monkeypatch.setattr(Path, "read_bytes", edited)
        assert value_report.code_digest() != before, name
        monkeypatch.undo()
    assert value_report.code_digest() == before


def test_the_random_streams_are_spawned_once_in_the_declared_order_and_are_reproducible() -> None:
    assert STREAMS[:6] == ("players", "games", "blocks", "pairing", "map_refit", "bias")
    assert STREAMS[6:] == ("simulations",)
    first = streams(7)
    again = streams(7)
    keys = [getattr(first, name).spawn_key for name in STREAMS]
    assert keys == [(index,) for index in range(len(STREAMS))]
    assert [getattr(again, name).spawn_key for name in STREAMS] == keys
    assert all(getattr(first, name).entropy == 7 for name in STREAMS)
    draws = [np.random.default_rng(getattr(first, name)).integers(0, 10**9) for name in STREAMS]
    assert len(set(draws)) == len(STREAMS)
    assert draws == [np.random.default_rng(getattr(again, name)).integers(0, 10**9) for name in STREAMS]
    assert np.random.default_rng(streams(8).players).integers(0, 10**9) != draws[0]


def test_children_of_a_stream_do_not_depend_on_how_often_they_are_asked_for() -> None:
    parent = streams(3).bias
    first = [np.random.default_rng(child).integers(0, 10**9) for child in children(parent, 4)]
    second = [np.random.default_rng(child).integers(0, 10**9) for child in children(parent, 6)]
    assert first == second[:4] and len(set(second)) == 6


def test_one_set_of_player_and_game_resamples_serves_every_estimator() -> None:
    data, episodes = synthetic_value_data(1, shots=300, drives=200, passes=200, games=4, players=16)
    config = small_config()
    inputs = prepare(data, episodes, config)
    chosen = inputs.resamples
    assert chosen.player_index.shape == (config.bootstrap_resamples, len(chosen.players))
    assert chosen.game_index.shape == (config.bootstrap_resamples, len(chosen.games))
    season_players = set().union(*(set(int(player) for player in table.index) for table in data.season.values()))
    assert set(chosen.players.tolist()) == season_players
    assert set(chosen.games.tolist()) == set(data.population["gameId"].unique().tolist())
    assert np.array_equal(chosen.game_ids, chosen.games[chosen.game_index])
    assert all(np.array_equal(ids, chosen.players[index]) for ids, index in zip(chosen.player_ids, chosen.player_index, strict=True))
    again = resamples(data, streams(config.settings.seed), config.bootstrap_resamples)
    assert np.array_equal(again.player_index, chosen.player_index) and np.array_equal(again.game_index, chosen.game_index)
    aligned = chosen.aligned(inputs.three.cells)
    assert list(aligned.index) == chosen.players.tolist()
    absent = [player for player in chosen.players if player not in inputs.three.cells.index]
    assert (aligned.loc[absent] == 0).all().all()


def test_only_the_declared_counts_make_a_run_preregistered() -> None:
    declared = ValueConfig(SETTINGS, 2, 4)
    assert (SIMULATION_SEEDS, NUTS_SEEDS, BOOTSTRAP_RESAMPLES, BIAS_REPLICATES) == (100, 3, 999, 100)
    assert declared.preregistered_counts
    for name in ("simulation_seeds", "nuts_seeds", "bootstrap_resamples", "bias_replicates", "block_imputations", "map_refit_resamples"):
        assert not replace(declared, **{name: getattr(declared, name) - 1}).preregistered_counts, name
    assert replace(declared, workers=7, map_workers=1, stages=("label",)).preregistered_counts
    assert "workers" not in declared.counts() and "map_workers" not in declared.counts()


def test_checkpoints_change_with_the_code_the_settings_and_the_counts_but_not_with_run_time_options(tmp_path: Path) -> None:
    data, episodes = synthetic_value_data(2, shots=300, drives=200, passes=200, games=4, players=16)
    config = small_config()
    inputs = prepare(data, episodes, config)
    run = Run(tmp_path, data, config, inputs)

    def job() -> dict[str, object]:
        return {}

    def path(other: Run, engine: str, *label: object) -> Path:
        return next(iter(other.task(engine, job, (), *label).values()))[2]

    assert path(run, "nuts", "label", "LC") == path(run, "nuts", "label", "LC")
    assert path(run, "nuts", "label", "LC") != path(run, "nuts", "label", "MH")
    assert path(Run(tmp_path, data, replace(config, workers=9, map_workers=1), inputs), "nuts", "label", "LC") == path(
        run, "nuts", "label", "LC"
    )
    assert path(Run(tmp_path, data, replace(config, bootstrap_resamples=7), inputs), "nuts", "label", "LC") == path(
        run, "nuts", "label", "LC"
    )
    assert path(Run(tmp_path, data, replace(config, bootstrap_resamples=7), inputs), "map", "label", "LC") != path(
        run, "map", "label", "LC"
    )
    assert path(Run(tmp_path, data, replace(config, simulation_seeds=3), inputs), "nuts", "simulation", "x") != path(
        run, "nuts", "simulation", "x"
    )
    changed_settings = replace(config, settings=replace(SETTINGS, draws=31))
    assert path(Run(tmp_path, data, changed_settings, inputs), "nuts", "label", "LC") != path(run, "nuts", "label", "LC")
    assert path(Run(tmp_path, data, config, inputs, code="changed"), "nuts", "label", "LC") != path(run, "nuts", "label", "LC")
    assert run.output("summary") != Run(tmp_path, data, replace(config, bias_replicates=3), inputs).output("summary")


def test_a_real_data_task_written_before_the_freeze_breaks_the_pre_registration() -> None:
    results = {("nuts", "label", "LC"): {"written_at_unix_s": 5.0}, ("map", "drive", "a"): {"written_at_unix_s": 20.0}}
    assert written_before(results, 10.0) is True
    assert written_before(results, 5.0) is False
    assert written_before({("map", "truth", "B0"): {"written_at_unix_s": 1.0}}, 5.0) is False
    assert written_before(results, None) is True


def test_real_stages_refuse_to_run_before_the_simulations_are_frozen(tmp_path: Path) -> None:
    data, episodes = synthetic_value_data(3, shots=300, drives=200, passes=200, games=4, players=16)
    assert STAGES[:2] == ("truths", "simulations") and set(REAL_STAGES) == set(STAGES[2:])
    for stage in REAL_STAGES:
        with pytest.raises(RuntimeError, match="before any real-data stage"):
            value_report.value(tmp_path, data, episodes, small_config(stages=(stage,)), lambda line: None)


def test_results_are_serialised_without_numpy_types_or_non_finite_numbers() -> None:
    frame = pd.DataFrame({"a": [1, 2], "b": [0.5, np.nan]})
    converted = jsonable(
        {1: np.float64(2.0), "bad": np.inf, "flag": np.bool_(True), "count": np.int64(3), "table": frame, "path": Path("x")}
    )
    assert converted == {"1": 2.0, "bad": None, "flag": True, "count": 3, "table": {"a": [1, 2], "b": [0.5, None]}, "path": "x"}
    assert json.loads(json.dumps(converted)) == converted
