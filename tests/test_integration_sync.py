from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest

from advantage_race.acquisition import LfsPointer, matches_pointer, parse_lfs_pointer
from advantage_race.loaders import load_events, load_game_data, load_tracking
from advantage_race.orientation import (
    SOURCE_SHOTS,
    agreement_with_possessions,
    estimate_attacking_directions,
    estimate_hoop,
)
from advantage_race.paths import DEFAULT_CACHE_DIR, GamePaths
from advantage_race.sync import SyncReport, sync_report

CACHE_DIR = Path(os.environ.get("ADVANTAGE_RACE_CACHE_DIR", DEFAULT_CACHE_DIR))
PRIOR_PROBE_SHOTS_WITH_LOCATION = 1433
PRIOR_PROBE_HOOP_X = -40.75
PRIOR_PROBE_ROUNDING_FT = 0.005
HOOP_TOLERANCE_FT = 0.05
DOCUMENTED_PRED_ERROR_COVERAGE = 0.90

pytestmark = pytest.mark.integration


def cached_game_ids() -> list[int]:
    raw = CACHE_DIR / "raw"
    if not raw.is_dir():
        return []
    ready: list[int] = []
    for directory in sorted(raw.iterdir()):
        paths = GamePaths(CACHE_DIR, int(directory.name))
        if paths.tracking.is_file() and paths.tracking_pointer.is_file() and paths.events.is_file():
            pointer: LfsPointer = parse_lfs_pointer(paths.tracking_pointer.read_text())
            if matches_pointer(paths.tracking, pointer):
                ready.append(int(directory.name))
    return ready


GAME_IDS = cached_game_ids()
requires_data = pytest.mark.skipif(not GAME_IDS, reason="verified SkillCorner data not in cache")


@pytest.fixture(scope="module")
def per_game() -> dict[int, dict[str, object]]:
    results: dict[int, dict[str, object]] = {}
    for game_id in GAME_IDS:
        paths = GamePaths(CACHE_DIR, game_id)
        tracking = load_tracking(paths, load_game_data(paths))
        events = load_events(paths)
        directions = estimate_attacking_directions(events["shots"], tracking.players)
        results[game_id] = {
            "events": events,
            "directions": directions,
            "report": sync_report(events["shots"], tracking.players, directions),
            "hoop": estimate_hoop(events["shots"]),
        }
    return results


@requires_data
def test_shooter_tracking_matches_event_location(per_game: dict[int, dict[str, object]]) -> None:
    reports: list[SyncReport] = [entry["report"] for entry in per_game.values()]
    for report in reports:
        assert report.n_tracked == report.n_located
        assert report.median_error_ft == pytest.approx(0.0, abs=PRIOR_PROBE_ROUNDING_FT)
        assert report.share_within_pred_error >= DOCUMENTED_PRED_ERROR_COVERAGE
    print("\n" + "\n".join(f"{game}: {entry['report'].as_text()}" for game, entry in per_game.items()))


@requires_data
def test_all_located_shots_are_synced_when_full_dataset_present(per_game: dict[int, dict[str, object]]) -> None:
    total_located = sum(entry["report"].n_located for entry in per_game.values())
    total_tracked = sum(entry["report"].n_tracked for entry in per_game.values())
    assert total_tracked == total_located
    if len(per_game) == 10:
        assert total_located == PRIOR_PROBE_SHOTS_WITH_LOCATION


@requires_data
def test_direction_agrees_with_documented_left_hoop_flag(per_game: dict[int, dict[str, object]]) -> None:
    for entry in per_game.values():
        agreement = agreement_with_possessions(entry["directions"], entry["events"]["possessions"])
        assert agreement == 1.0


@requires_data
def test_direction_votes_are_unanimous_and_opponents_oppose(per_game: dict[int, dict[str, object]]) -> None:
    for entry in per_game.values():
        directions: pd.DataFrame = entry["directions"]
        voted = directions[directions["source"] == SOURCE_SHOTS]
        assert (voted["agreement"] == 1.0).all()
        flips = directions.dropna(subset=["flip"]).groupby("period")["flip"].apply(lambda column: column.nunique())
        assert (flips == 2).all()


@requires_data
def test_estimated_hoop_matches_prior_probe(per_game: dict[int, dict[str, object]]) -> None:
    for entry in per_game.values():
        hoop = entry["hoop"]
        assert hoop.x == pytest.approx(PRIOR_PROBE_HOOP_X, abs=HOOP_TOLERANCE_FT)
        assert hoop.y == pytest.approx(0.0, abs=HOOP_TOLERANCE_FT)
