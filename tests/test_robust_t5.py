from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from advantage_race import robust_t5
from advantage_race.aliases import load_player_aliases
from advantage_race.closing_model import SamplerSettings
from advantage_race.closing_report import GameTables, _write_parquet, concatenate, held_out_games, load_games
from advantage_race.episodes import fit_episode_parameters
from advantage_race.paths import GamePaths
from advantage_race.race_data import PREREGISTERED_LAG, person_period, row_step
from advantage_race.race_map import LAML_TOLERANCE
from advantage_race.race_model import MODEL_A, MODEL_B, lagged_a
from advantage_race.race_report import COMMIT_DATA, PRIMARY_DATA, RaceConfig, RaceData, Run, gate_pending
from tests.race_fixtures import synthetic_games
from tests.test_integration_sync import CACHE_DIR, game_ids

__all__ = ["game_ids"]

SETTINGS = SamplerSettings(chains=1, warmup=10, draws=10, seed=0, target_accept=0.8, max_draws=10, max_target_accept=0.95)
CONFIG = RaceConfig(SETTINGS, 1, 1)


def race_data(games: list[GameTables], held_out: dict[int, GameTables] | None = None) -> RaceData:
    episodes, panel = concatenate(games)
    return RaceData(
        tuple(games), held_out or {game.game_id: game for game in games}, episodes, panel, row_step(person_period(episodes, panel))
    )


def scaled(game: GameTables, factor: float, key: str) -> GameTables:
    episodes = game.episodes.assign(pass_flight_s=game.episodes["pass_flight_s"] * factor)
    return GameTables(game.game_id, episodes, game.panel, key)


def test_nine_game_folds_train_on_the_per_fold_tables_and_score_the_unchanged_held_out_game() -> None:
    games = synthetic_games(3, 30, 4)
    held_out = {game.game_id: scaled(game, 2.0, game.key) for game in games}
    training = {
        game.game_id: tuple(scaled(other, 3.0, robust_t5.fold_key(other.key, game.game_id)) for other in games if other is not game)
        for game in games
    }
    data = robust_t5.nine_game_data(race_data(games, held_out), training)
    original = pd.concat([game.episodes for game in games]).set_index("episode_id")["pass_flight_s"]
    folds = data.folds(PRIMARY_DATA)
    assert [fold.game for fold in folds] == [game.game_id for game in games]
    for fold in folds:
        assert fold.game not in set(fold.train_table["game_id"])
        train = fold.train_table.set_index("episode_id")["log_pass_flight_s"]
        test = fold.test_table.set_index("episode_id")["log_pass_flight_s"]
        assert np.allclose(np.exp(train), 3.0 * original.loc[train.index])
        assert np.allclose(np.exp(test), 2.0 * original.loc[test.index])
        assert set(fold.test_table["game_id"]) == {fold.game}


def test_every_t5_variant_has_its_own_game_keys_and_task_paths() -> None:
    games = synthetic_games(3, 20, 1)
    data = race_data(games)
    dropped = {"g1e0001", "g2e0003"}
    training = {game.game_id: tuple(other for other in games if other is not game) for game in games}
    variants = {
        "step5": data,
        "nine": robust_t5.nine_game_data(data, training),
        "detected": robust_t5.subset_data(data, dropped, scored_only=False),
        "scored": robust_t5.subset_data(data, dropped, scored_only=True),
    }
    keys = {name: {game.key for game in value.games} for name, value in variants.items()}
    for name, value in keys.items():
        assert len(value) == len(games)
        for other, other_keys in keys.items():
            assert other == name or not value & other_keys
    assert len(set(robust_t5.T5_SUFFIXES)) == len(robust_t5.T5_SUFFIXES) == 3
    fold_keys = {robust_t5.fold_key(game.key, fold) for game in games for fold in (1, 2, 3)}
    assert len(fold_keys) == 9 and not fold_keys & {key for value in keys.values() for key in value}
    label = ("map", PRIMARY_DATA.name, MODEL_A.name, "1")
    paths = {name: gate_pending(Run(Path("cache"), value, CONFIG, "code"))[label][2] for name, value in variants.items()}
    assert len(set(paths.values())) == len(paths)


def test_scored_only_keeps_the_held_out_game_whole_while_detected_only_filters_it() -> None:
    games = synthetic_games(3, 20, 2)
    data = race_data(games)
    dropped = {"g1e0001", "g2e0002", "g3e0003"}
    detected = robust_t5.subset_data(data, dropped, scored_only=False)
    scored = robust_t5.subset_data(data, dropped, scored_only=True)
    scored_dropped: set[str] = set()
    for variant in (PRIMARY_DATA, COMMIT_DATA):
        folds = zip(data.folds(variant), detected.folds(variant), scored.folds(variant), strict=True)
        for full_fold, detected_fold, scored_fold in folds:
            assert not set(detected_fold.train_table["episode_id"]) & dropped
            assert not set(scored_fold.train_table["episode_id"]) & dropped
            assert set(scored_fold.test_table["episode_id"]) == set(full_fold.test_table["episode_id"])
            assert not set(detected_fold.test_table["episode_id"]) & dropped
            scored_dropped |= set(scored_fold.test_table["episode_id"]) & dropped
    assert scored_dropped == dropped
    assert not set(detected.episodes["episode_id"]) & dropped and not set(scored.episodes["episode_id"]) & dropped


def fake_map(decrease: float | None, elpd: float = -10.0) -> dict[str, Any]:
    return {"converged": True, "elpd": elpd, "max_laml_decrease": decrease}


def test_laml_findings_flag_fits_beyond_the_tolerance_and_name_their_nuts_counterpart() -> None:
    lagged = lagged_a(PREREGISTERED_LAG).name
    results: dict[tuple[Any, ...], dict[str, Any]] = {
        ("map", PRIMARY_DATA.name, MODEL_A.name, "3"): fake_map(2 * LAML_TOLERANCE, -50.0),
        ("map", PRIMARY_DATA.name, MODEL_B.name, "3"): fake_map(LAML_TOLERANCE),
        ("map", COMMIT_DATA.name, MODEL_B.name, "4"): fake_map(None),
        ("map", PRIMARY_DATA.name, lagged, "5"): fake_map(3 * LAML_TOLERANCE),
        ("map", PRIMARY_DATA.name, MODEL_B.name, "full"): fake_map(4 * LAML_TOLERANCE),
        ("map", "time_zero", "T0", "full"): fake_map(5 * LAML_TOLERANCE),
        ("nuts", PRIMARY_DATA.name, MODEL_A.name, "3"): {"elpd": -48.0, "diagnostics": {"passed": True}},
        ("nuts", PRIMARY_DATA.name, lagged, "5"): {"elpd": -47.0, "diagnostics": {"passed": False}},
    }
    found = robust_t5.laml_findings(results, PREREGISTERED_LAG, ("primary A", "primary B", "time_zero T0"))
    assert found["flagged_count"] == 4 and found["map_fits"] == 6
    assert found["consistent_with_real_map_laml"] is True
    rows = {row["fit"]: row for row in found["flagged"]}
    assert set(rows) == {"primary A 3", f"primary {lagged} 5", "primary B full", "time_zero T0 full"}
    assert rows["primary A 3"]["enters"] == ["gate", "V1", "V3"]
    assert rows["primary A 3"]["nuts"] == {"elpd": -48.0, "passed": True}
    assert rows["primary A 3"]["map_elpd"] == -50.0
    assert rows[f"primary {lagged} 5"]["enters"] == ["lag"]
    assert rows[f"primary {lagged} 5"]["nuts"] == {"elpd": -47.0, "passed": False}
    assert rows["primary B full"]["enters"] == ["V1", "V2", "map_curves"]
    assert rows["primary B full"]["nuts"] == robust_t5.NO_NUTS
    assert rows["time_zero T0 full"]["enters"] == ["V2", "map_curves"]
    assert found["readme_numbers_affected"] == ["gate", "V1", "V2", "V3"]
    quiet = robust_t5.laml_findings({label: fake_map(0.0) for label in results if label[0] == "map"}, PREREGISTERED_LAG, ())
    assert quiet["flagged_count"] == 0 and quiet["readme_numbers_affected"] == []


def test_lag_availability_counts_folds_and_the_full_fit_per_lag() -> None:
    results: dict[tuple[Any, ...], dict[str, Any]] = {("nuts", PRIMARY_DATA.name, lagged_a(5).name, str(game)): {} for game in range(10)}
    results.update({("nuts", PRIMARY_DATA.name, lagged_a(6).name, str(game)): {} for game in range(9)})
    results[("nuts", PRIMARY_DATA.name, lagged_a(6).name, "full")] = {}
    results[("nuts", "commit", lagged_a(7).name, "1")] = {}
    found = robust_t5.lag_availability(results, [5, 6, 7], 10)
    assert found == {
        5: {"folds": 10, "expected_folds": 10, "full_fit": False},
        6: {"folds": 9, "expected_folds": 10, "full_fit": True},
        7: {"folds": 0, "expected_folds": 10, "full_fit": False},
    }


def test_an_incomplete_item_reports_what_is_available() -> None:
    assert robust_t5.pending_item(3, 10) == {"pending": True, "available": 3, "expected": 10}


@pytest.mark.integration
def test_a_held_out_game_rebuilt_with_nine_game_parameters_is_step_5s_held_out_game(game_ids: list[int], tmp_path: Path) -> None:
    aliases = load_player_aliases(GamePaths(CACHE_DIR, game_ids[0]))
    games = load_games(CACHE_DIR, game_ids, aliases)
    target = games[0].game_id
    samples = robust_t5.game_samples(CACHE_DIR, games, aliases)
    parameters = fit_episode_parameters([samples[game.game_id] for game in games if game.game_id != target])
    rebuilt = robust_t5.rebuild(CACHE_DIR, target, aliases, parameters)
    expected = held_out_games(CACHE_DIR, games, aliases)[target]
    for name, table in (("episodes", rebuilt.episodes), ("panel", rebuilt.panel)):
        _write_parquet(table, tmp_path / f"{name}.parquet")
        pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / f"{name}.parquet"), getattr(expected, name))
