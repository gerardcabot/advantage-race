from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from advantage_race.loaders import parse_tracking
from advantage_race.orientation import (
    SOURCE_OPPONENT,
    SOURCE_SHOTS,
    SOURCE_UNRESOLVED,
    DuplicateShooterFrameError,
    MissingDirectionError,
    NoLocatedShotsError,
    agreement_with_possessions,
    estimate_attacking_directions,
    estimate_hoop,
    to_offense_frame,
)
from advantage_race.sync import sync_report
from tests.conftest import AWAY_TEAM, HOME_TEAM, game_data, write_jsonl_gz


def tracking_from(tmp_path: Path, frames: list[dict[str, object]]):
    path = tmp_path / "t.jsonl.gz"
    write_jsonl_gz(path, frames)
    return parse_tracking(path, game_data())


def test_directions_follow_shots_per_period_and_team(tmp_path: Path, synthetic_frames, synthetic_shots) -> None:
    tracking = tracking_from(tmp_path, synthetic_frames)
    directions = estimate_attacking_directions(synthetic_shots, tracking.players).set_index(["period", "teamId"])
    assert not directions.loc[(1, HOME_TEAM), "flip"]
    assert directions.loc[(2, HOME_TEAM), "flip"]
    assert directions.loc[(1, AWAY_TEAM), "flip"]
    assert directions.loc[(1, HOME_TEAM), "source"] == SOURCE_SHOTS
    assert directions.loc[(1, HOME_TEAM), "agreement"] == 1.0


def test_opponent_fallback_when_team_has_no_located_shots(tmp_path: Path, synthetic_frames, synthetic_shots) -> None:
    tracking = tracking_from(tmp_path, synthetic_frames)
    directions = estimate_attacking_directions(synthetic_shots, tracking.players).set_index(["period", "teamId"])
    assert directions.loc[(2, AWAY_TEAM), "source"] == SOURCE_OPPONENT
    assert not directions.loc[(2, AWAY_TEAM), "flip"]


def test_unresolved_when_no_shots_in_period(tmp_path: Path, synthetic_frames, synthetic_shots) -> None:
    tracking = tracking_from(tmp_path, synthetic_frames)
    only_period_one = synthetic_shots[synthetic_shots["period"] == 1]
    directions = estimate_attacking_directions(only_period_one, tracking.players).set_index(["period", "teamId"])
    assert directions.loc[(2, HOME_TEAM), "source"] == SOURCE_UNRESOLVED
    assert pd.isna(directions.loc[(2, HOME_TEAM), "flip"])


def test_to_offense_frame_rotates_by_team_and_period(tmp_path: Path, synthetic_frames, synthetic_shots) -> None:
    tracking = tracking_from(tmp_path, synthetic_frames)
    directions = estimate_attacking_directions(synthetic_shots, tracking.players)
    home = to_offense_frame(tracking.players, directions, HOME_TEAM)
    away = to_offense_frame(tracking.players, directions, AWAY_TEAM)
    home_period_two = home[(home["period"] == 2) & (home["playerId"] == 101) & (home["frameIdx"] == 40)].iloc[0]
    assert (home_period_two["x"], home_period_two["y"]) == (-30.0, -5.0)
    away_period_two = away[(away["period"] == 2) & (away["playerId"] == 101) & (away["frameIdx"] == 40)].iloc[0]
    assert (away_period_two["x"], away_period_two["y"]) == (30.0, 5.0)
    assert tracking.players.loc[home.index, "x"].tolist() != home["x"].tolist()


def test_to_offense_frame_ball_columns_and_unresolved_nan(tmp_path: Path, synthetic_frames, synthetic_shots) -> None:
    tracking = tracking_from(tmp_path, synthetic_frames)
    directions = estimate_attacking_directions(synthetic_shots[synthetic_shots["period"] == 1], tracking.players)
    ball = to_offense_frame(tracking.frames, directions, HOME_TEAM, "ball_x", "ball_y")
    period_two = ball[ball["period"] == 2]
    assert period_two["ball_x"].isna().all()
    period_one = ball[(ball["period"] == 1) & (ball["frameIdx"] == 30)].iloc[0]
    assert period_one["ball_x"] == 30.0


def test_sync_report_is_exact_after_orientation(tmp_path: Path, synthetic_frames, synthetic_shots) -> None:
    tracking = tracking_from(tmp_path, synthetic_frames)
    directions = estimate_attacking_directions(synthetic_shots, tracking.players)
    report = sync_report(synthetic_shots, tracking.players, directions)
    assert report.n_located == 4 and report.n_tracked == 4
    assert report.median_error_ft == 0.0 and report.max_error_ft == 0.0
    assert report.share_within_pred_error == 1.0
    assert report.median_error_unoriented_ft > 0


def test_join_uses_frame_idx_not_row_position(tmp_path: Path, synthetic_frames, synthetic_shots) -> None:
    shuffled = list(reversed(synthetic_frames))
    tracking = tracking_from(tmp_path, shuffled)
    directions = estimate_attacking_directions(synthetic_shots, tracking.players)
    assert sync_report(synthetic_shots, tracking.players, directions).max_error_ft == 0.0


def test_estimate_hoop_recovers_known_hoop() -> None:
    hoop_true = np.array([-41.0, 0.5])
    rng = np.random.default_rng(0)
    points = rng.uniform([-47, -20], [0, 20], size=(200, 2))
    distances = np.hypot(*(points - hoop_true).T)
    shots = pd.DataFrame({"location": [list(point) for point in points], "distance": distances})
    hoop = estimate_hoop(shots)
    assert abs(hoop.x - hoop_true[0]) < 1e-6 and abs(hoop.y - hoop_true[1]) < 1e-6
    assert hoop.n_shots == 200


def test_agreement_with_possession_left_hoop_flag() -> None:
    directions = pd.DataFrame({"period": [1, 1], "teamId": [HOME_TEAM, AWAY_TEAM], "flip": [False, True]})
    possessions = pd.DataFrame(
        {
            "period": [1, 1, 1],
            "offTeamId": [HOME_TEAM, HOME_TEAM, AWAY_TEAM],
            "leftHoop": [True, True, False],
        }
    )
    assert agreement_with_possessions(directions, possessions) == 1.0
    assert agreement_with_possessions(directions.assign(flip=[True, False]), possessions) == 0.0


def test_to_offense_frame_raises_for_missing_period(tmp_path: Path, synthetic_frames, synthetic_shots) -> None:
    tracking = tracking_from(tmp_path, synthetic_frames)
    directions = estimate_attacking_directions(synthetic_shots, tracking.players)
    only_period_one = directions[directions["period"] == 1]
    with pytest.raises(MissingDirectionError, match="periods \\[2\\]"):
        to_offense_frame(tracking.players, only_period_one, HOME_TEAM)


def test_to_offense_frame_raises_for_unknown_team(tmp_path: Path, synthetic_frames, synthetic_shots) -> None:
    tracking = tracking_from(tmp_path, synthetic_frames)
    directions = estimate_attacking_directions(synthetic_shots, tracking.players)
    with pytest.raises(MissingDirectionError):
        to_offense_frame(tracking.players, directions, 12345)


def test_duplicate_shooter_frame_in_shots_raises(tmp_path: Path, synthetic_frames, synthetic_shots) -> None:
    tracking = tracking_from(tmp_path, synthetic_frames)
    duplicated = pd.concat([synthetic_shots, synthetic_shots.iloc[[0]].assign(id="a2")], ignore_index=True)
    with pytest.raises(DuplicateShooterFrameError, match="a2"):
        estimate_attacking_directions(duplicated, tracking.players)


def test_duplicate_tracking_rows_for_shooter_frame_raise(tmp_path: Path, synthetic_frames, synthetic_shots) -> None:
    tracking = tracking_from(tmp_path, synthetic_frames)
    row = tracking.players[(tracking.players["frameIdx"] == 10) & (tracking.players["playerId"] == 101)]
    duplicated = pd.concat([tracking.players, row], ignore_index=True)
    with pytest.raises(DuplicateShooterFrameError, match="10, 101"):
        estimate_attacking_directions(synthetic_shots, duplicated)


def test_empty_shots_frame_gives_empty_results_and_clear_hoop_error(tmp_path: Path, synthetic_frames) -> None:
    tracking = tracking_from(tmp_path, synthetic_frames)
    for shots in (pd.DataFrame(), pd.DataFrame(columns=["id", "location"])):
        directions = estimate_attacking_directions(shots, tracking.players)
        assert directions["flip"].isna().all() and set(directions["source"]) == {SOURCE_UNRESOLVED}
        with pytest.raises(NoLocatedShotsError):
            estimate_hoop(shots)
