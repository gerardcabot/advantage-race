from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from advantage_race.cli import main
from advantage_race.loaders import parse_tracking
from advantage_race.orientation import Hoop, estimate_attacking_directions
from advantage_race.paths import GamePaths
from advantage_race.sync import (
    DOCUMENTED_PRED_ERROR_COVERAGE,
    MissingShotAttributeError,
    SyncReport,
    classify_residuals,
    oriented_shooter_errors,
    residual_band,
    sync_report,
    validation_failures,
)
from tests.conftest import (
    AWAY_TEAM,
    GAME_ID,
    HOME_TEAM,
    game_data,
    pointer_text,
    write_aliases,
    write_jsonl_gz,
)

HOOP = Hoop(x=-41.0, y=0.0, median_abs_residual=0.0, n_shots=0)


def tracking_from(tmp_path: Path, frames: list[dict[str, object]]):
    path = tmp_path / "t.jsonl.gz"
    write_jsonl_gz(path, frames)
    return parse_tracking(path, game_data())


def shifted_shots(synthetic_shots: pd.DataFrame, shifts: dict[str, list[float]], three: dict[str, bool]) -> pd.DataFrame:
    shots = synthetic_shots.copy()
    for shot_id, shift in shifts.items():
        index = shots.index[shots["id"] == shot_id][0]
        location = shots.at[index, "location"]
        shots.at[index, "location"] = [location[0] + shift[0], location[1] + shift[1]]
    for shot_id, flag in three.items():
        shots.loc[shots["id"] == shot_id, "three"] = flag
    return shots


def test_unresolved_direction_gives_nan_error_not_unflipped_error(tmp_path: Path, synthetic_frames, synthetic_shots) -> None:
    tracking = tracking_from(tmp_path, synthetic_frames)
    directions = estimate_attacking_directions(synthetic_shots[synthetic_shots["period"] == 1], tracking.players)
    errors = oriented_shooter_errors(synthetic_shots, tracking.players, directions).set_index("id")
    assert np.isnan(errors.loc["d", "error_ft"])
    assert errors.loc["a", "error_ft"] == 0.0
    report = sync_report(synthetic_shots, tracking.players, directions)
    assert report.n_unresolved == 1
    assert report.n_tracked == 4 and report.max_error_ft == 0.0


def test_classify_residuals_reports_radial_shift_and_three_flag(tmp_path: Path, synthetic_frames, synthetic_shots) -> None:
    tracking = tracking_from(tmp_path, synthetic_frames)
    directions = estimate_attacking_directions(synthetic_shots, tracking.players)
    outward_unit = np.array([-30.0 - HOOP.x, 5.0 - HOOP.y]) / np.hypot(-30.0 - HOOP.x, 5.0 - HOOP.y)
    shots = shifted_shots(
        synthetic_shots,
        {
            "a": list(0.5 * outward_unit),
            "b": list(-0.25 * np.array([-25.0 - HOOP.x, -8.0 - HOOP.y]) / np.hypot(-25.0 - HOOP.x, -8.0 - HOOP.y)),
        },
        {"a": True, "b": False},
    )
    errors = oriented_shooter_errors(shots, tracking.players, directions)
    classified = classify_residuals(errors, shots, HOOP).set_index("id")
    assert set(classified.index) == {"a", "b"}
    assert classified.loc["a", "radial_ft"] == pytest.approx(0.5)
    assert classified.loc["b", "radial_ft"] == pytest.approx(-0.25)
    assert classified["tangential_ft"].abs().max() < 1e-9
    assert classified["radial_share"].min() == pytest.approx(1.0)
    assert bool(classified.loc["a", "snapped_outward"]) is True and bool(classified.loc["b", "snapped_outward"]) is False
    assert bool(classified.loc["a", "three"]) is True
    low, high = residual_band(classified.reset_index())
    assert low == pytest.approx(classified["event_distance_ft"].min())
    assert high == pytest.approx(classified["event_distance_ft"].max())


def test_classify_residuals_detects_tangential_shift(tmp_path: Path, synthetic_frames, synthetic_shots) -> None:
    tracking = tracking_from(tmp_path, synthetic_frames)
    directions = estimate_attacking_directions(synthetic_shots, tracking.players)
    radial = np.array([-30.0 - HOOP.x, 5.0 - HOOP.y])
    tangent = np.array([-radial[1], radial[0]]) / np.hypot(*radial)
    shots = shifted_shots(synthetic_shots, {"a": list(0.5 * tangent)}, {})
    errors = oriented_shooter_errors(shots, tracking.players, directions)
    classified = classify_residuals(errors, shots, HOOP)
    assert classified["radial_share"].iloc[0] == pytest.approx(0.0, abs=1e-9)


def test_classify_residuals_empty_when_all_exact(tmp_path: Path, synthetic_frames, synthetic_shots) -> None:
    tracking = tracking_from(tmp_path, synthetic_frames)
    directions = estimate_attacking_directions(synthetic_shots, tracking.players)
    errors = oriented_shooter_errors(synthetic_shots, tracking.players, directions)
    assert classify_residuals(errors, synthetic_shots, HOOP).empty


def test_classify_residuals_rejects_missing_three_flag(tmp_path: Path, synthetic_frames, synthetic_shots) -> None:
    tracking = tracking_from(tmp_path, synthetic_frames)
    directions = estimate_attacking_directions(synthetic_shots, tracking.players)
    shots = shifted_shots(synthetic_shots, {"a": [-30.0, 6.0]}, {})
    errors = oriented_shooter_errors(shots, tracking.players, directions)
    with pytest.raises(MissingShotAttributeError):
        classify_residuals(errors, shots.assign(three=pd.Series([None, False, False, False, False], dtype=object)), HOOP)
    with pytest.raises(MissingShotAttributeError):
        classify_residuals(errors, shots[shots["id"] != "a"], HOOP)


def good_report(**overrides: float | int) -> SyncReport:
    values: dict[str, float | int] = {
        "n_shots": 5,
        "n_located": 4,
        "n_tracked": 4,
        "n_unresolved": 0,
        "median_error_ft": 0.0,
        "p95_error_ft": 0.0,
        "max_error_ft": 0.0,
        "share_within_pred_error": 1.0,
        "median_error_unoriented_ft": 1.0,
    }
    values.update(overrides)
    return SyncReport(**values)


def resolved_directions() -> pd.DataFrame:
    return pd.DataFrame({"period": [1], "teamId": [HOME_TEAM], "flip": [False]})


def test_validation_passes_on_clean_report() -> None:
    assert validation_failures(good_report(), resolved_directions(), 1.0) == []


@pytest.mark.parametrize(
    "report_overrides, agreement, fragment",
    [
        ({"n_tracked": 3}, 1.0, "no tracking row"),
        ({"n_unresolved": 1}, 1.0, "unresolved"),
        ({"share_within_pred_error": DOCUMENTED_PRED_ERROR_COVERAGE - 0.01}, 1.0, "predError"),
        ({}, 0.5, "possessions"),
        ({}, float("nan"), "possessions"),
    ],
)
def test_validation_reports_each_failure(report_overrides: dict[str, float | int], agreement: float, fragment: str) -> None:
    failures = validation_failures(good_report(**report_overrides), resolved_directions(), agreement)
    assert len(failures) == 1 and fragment in failures[0]


def test_validation_reports_unresolved_directions_table() -> None:
    directions = pd.DataFrame({"period": [1], "teamId": [HOME_TEAM], "flip": [pd.NA]})
    assert any("unresolved" in failure for failure in validation_failures(good_report(), directions, 1.0))


def write_synthetic_cache(cache_dir: Path, frames: list[dict[str, object]], shots: pd.DataFrame, left_hoop: list[bool]) -> None:
    paths = GamePaths(cache_dir, GAME_ID)
    write_jsonl_gz(paths.tracking, frames)
    paths.tracking_pointer.write_text(pointer_text(paths.tracking.read_bytes()))
    paths.game_data.write_text(json.dumps(game_data()))
    write_aliases(cache_dir)
    possessions = [
        {"period": 1, "offTeamId": HOME_TEAM, "leftHoop": left_hoop[0]},
        {"period": 1, "offTeamId": AWAY_TEAM, "leftHoop": left_hoop[1]},
        {"period": 2, "offTeamId": HOME_TEAM, "leftHoop": left_hoop[2]},
        {"period": 2, "offTeamId": AWAY_TEAM, "leftHoop": left_hoop[3]},
    ]
    paths.events.write_text(json.dumps({"shots": json.loads(shots.to_json(orient="records")), "possessions": possessions}))


def test_cli_validate_sync_exit_codes(tmp_path: Path, synthetic_frames, synthetic_shots, capsys: pytest.CaptureFixture[str]) -> None:
    arguments = ["validate-sync", "--cache-dir", str(tmp_path), "--games", str(GAME_ID)]
    write_synthetic_cache(tmp_path, synthetic_frames, synthetic_shots, [True, False, False, True])
    assert main(arguments) == 0
    write_synthetic_cache(tmp_path, synthetic_frames, synthetic_shots, [False, True, True, False])
    assert main(arguments) == 1
    assert "FAIL" in capsys.readouterr().err
