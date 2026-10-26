from __future__ import annotations

import inspect
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import least_squares

from advantage_race.acquisition import is_verified, parse_lfs_pointer
from advantage_race.aliases import load_player_aliases
from advantage_race.loaders import load_events, load_game_data, load_tracking
from advantage_race.orientation import (
    SOURCE_SHOTS,
    agreement_with_possessions,
    estimate_attacking_directions,
    estimate_hoop,
    to_offense_frame,
    with_location,
)
from advantage_race.paths import DEFAULT_CACHE_DIR, GamePaths
from advantage_race.sync import (
    DOCUMENTED_PRED_ERROR_COVERAGE,
    classify_residuals,
    oriented_shooter_errors,
    sync_report,
)

CACHE_DIR = Path(os.environ.get("ADVANTAGE_RACE_CACHE_DIR", DEFAULT_CACHE_DIR))
LEAST_SQUARES_XTOL = inspect.signature(least_squares).parameters["xtol"].default
ISOTROPIC_NULL_RADIAL_SHARE = 0.5

pytestmark = pytest.mark.integration


def cached_game_ids() -> list[int]:
    raw = CACHE_DIR / "raw"
    if not raw.is_dir():
        return []
    ready: list[int] = []
    for directory in sorted(path for path in raw.iterdir() if path.is_dir()):
        paths = GamePaths(CACHE_DIR, int(directory.name))
        if paths.tracking.is_file() and paths.tracking_pointer.is_file() and paths.events.is_file():
            if is_verified(paths, parse_lfs_pointer(paths.tracking_pointer.read_text())):
                ready.append(int(directory.name))
    return ready


@pytest.fixture(scope="module")
def game_ids(request: pytest.FixtureRequest) -> list[int]:
    ready = cached_game_ids()
    if ready:
        return ready
    reason = (
        f"integration data missing: no sha256-verified SkillCorner games under {CACHE_DIR}; "
        "run `uv run advantage-race fetch` (optionally with --clone-dir) first"
    )
    if request.config.getoption("--run-integration"):
        pytest.fail(reason)
    pytest.skip(reason)


@pytest.fixture(scope="module")
def per_game(game_ids: list[int]) -> dict[int, dict[str, object]]:
    results: dict[int, dict[str, object]] = {}
    for game_id in game_ids:
        paths = GamePaths(CACHE_DIR, game_id)
        tracking = load_tracking(paths, load_game_data(paths))
        events = load_events(paths)
        shots = events["shots"]
        directions = estimate_attacking_directions(shots, tracking.players)
        hoop = estimate_hoop(shots)
        results[game_id] = {
            "paths": paths,
            "tracking": tracking,
            "events": events,
            "directions": directions,
            "hoop": hoop,
            "report": sync_report(shots, tracking.players, directions),
            "residuals": classify_residuals(oriented_shooter_errors(shots, tracking.players, directions), shots, hoop),
        }
    return results


def test_every_located_shot_finds_its_shooter_with_zero_median_error(per_game: dict[int, dict[str, object]]) -> None:
    for entry in per_game.values():
        report = entry["report"]
        located = int(entry["events"]["shots"]["location"].notna().sum())
        assert report.n_located == located
        assert report.n_tracked == located
        assert report.n_unresolved == 0
        assert report.median_error_ft == 0.0
        assert report.share_within_pred_error >= DOCUMENTED_PRED_ERROR_COVERAGE


def test_direction_agrees_with_documented_left_hoop_flag(per_game: dict[int, dict[str, object]]) -> None:
    for entry in per_game.values():
        assert agreement_with_possessions(entry["directions"], entry["events"]["possessions"]) == 1.0


def test_direction_votes_are_unanimous_and_opponents_oppose(per_game: dict[int, dict[str, object]]) -> None:
    for entry in per_game.values():
        directions: pd.DataFrame = entry["directions"]
        voted = directions[directions["source"] == SOURCE_SHOTS]
        assert (voted["agreement"] == 1.0).all()
        flips = directions.dropna(subset=["flip"]).groupby("period")["flip"].apply(lambda column: column.nunique())
        assert (flips == 2).all()


def test_offense_frame_covers_every_period_of_every_team(per_game: dict[int, dict[str, object]]) -> None:
    for entry in per_game.values():
        tracking = entry["tracking"]
        for team_id in tracking.players["teamId"].unique():
            oriented = to_offense_frame(tracking.frames, entry["directions"], int(team_id), "ball_x", "ball_y")
            assert len(oriented) == len(tracking.frames)


def test_hoop_is_the_same_fixed_point_in_every_game(per_game: dict[int, dict[str, object]]) -> None:
    hoops = [entry["hoop"] for entry in per_game.values()]
    xs = np.array([hoop.x for hoop in hoops])
    ys = np.array([hoop.y for hoop in hoops])
    assert np.ptp(xs) <= LEAST_SQUARES_XTOL
    assert xs.max() < 0
    assert np.abs(ys).max() <= LEAST_SQUARES_XTOL
    assert all(hoop.median_abs_residual <= LEAST_SQUARES_XTOL for hoop in hoops)


def test_event_distance_field_is_computed_from_event_location(per_game: dict[int, dict[str, object]]) -> None:
    for entry in per_game.values():
        hoop = entry["hoop"]
        located = with_location(entry["events"]["shots"]).dropna(subset=["distance"])
        recomputed = np.hypot(located["loc_x"] - hoop.x, located["loc_y"] - hoop.y)
        assert np.abs(recomputed - located["distance"]).max() <= LEAST_SQUARES_XTOL


def test_nonzero_sync_errors_are_radial_arc_jumpers_snapped_toward_their_three_flag(
    per_game: dict[int, dict[str, object]],
) -> None:
    residuals = pd.concat([entry["residuals"] for entry in per_game.values()], ignore_index=True)
    assert not residuals.empty
    assert (residuals["shotType"] == "jumper").all()
    assert (residuals["radial_share"] > ISOTROPIC_NULL_RADIAL_SHARE).all()
    assert (residuals["snapped_outward"] == residuals["three"]).all()


def test_aliases_are_canonical_everywhere(per_game: dict[int, dict[str, object]]) -> None:
    for entry in per_game.values():
        aliases = load_player_aliases(entry["paths"])
        non_canonical = {alias for alias, canonical in aliases.items() if alias != canonical}
        assert not non_canonical & set(entry["tracking"].players["playerId"])
        assert not non_canonical & set(entry["events"]["shots"]["shooterId"])
        assert not non_canonical & set(entry["events"]["touches"]["playerId"])
