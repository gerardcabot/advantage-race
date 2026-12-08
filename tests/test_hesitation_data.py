from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from advantage_race import hesitation_data as hd
from advantage_race.hesitation_report import population


@pytest.mark.parametrize(
    "name",
    ["post_catch_gap", "decision", "gap_at_decision", "gather_gap", "y_possession", "shot_three", "commit_risk", "touch_defender_distance"],
)
def test_controls_that_are_consequences_of_decision_time_are_refused(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        hd.guard_controls(["shot_clock", name])


def test_the_primary_controls_are_the_at_catch_covariates_and_factor_dummies_only() -> None:
    data = hd.synthetic_hesitation_data(1)
    frame, controls = hd.add_controls(data.catches["commit"])
    assert controls[: len(hd.COVARIATES)] == hd.COVARIATES
    assert controls[len(hd.COVARIATES)] == hd.MISSING_INDICATOR
    extra = controls[len(hd.COVARIATES) + 1 :]
    assert extra and all(name.startswith(("zone_", "preceding_")) for name in extra)
    assert not {"t_zero", "T", "w", "gap_change", "decided_at_catch"} & set(controls)
    assert frame[list(controls)].notna().all().all()
    assert frame[hd.MISSING_INDICATOR].sum() == data.catches["commit"]["shot_clock"].isna().sum()


def rows_for(episodes: list[str], times: list[list[float]], gaps: list[list[float]]) -> pd.DataFrame:
    records = []
    for episode, steps, values in zip(episodes, times, gaps, strict=True):
        for row, (time, gap) in enumerate(zip(steps, values, strict=True)):
            records.append(
                {
                    "episode_id": episode,
                    "row": row,
                    "time_s": time,
                    "gap": gap,
                    "approach_speed": np.nan if row == 1 else 2.0,
                    "receiver_speed": 1.0,
                    "receiver_hoopward_speed": np.nan,
                    "receiver_part": 0.0,
                    "cause": "shoot" if row == len(steps) - 1 else "none",
                    "dead_ball_censored": False,
                }
            )
    return pd.DataFrame(records)


def test_gap_change_is_the_log1p_change_from_the_first_to_the_last_row() -> None:
    rows = rows_for(["a", "b"], [[0.0, 0.1, 0.2], [0.0]], [[4.0, 3.0, 1.0], [2.0]])
    change = hd.gap_change(rows, pd.Series(["b", "a", "missing"]))
    np.testing.assert_allclose(change, [0.0, np.log1p(1.0) - np.log1p(4.0), 0.0])


def test_landmark_rows_measure_the_remaining_time_and_fill_missing_state_with_zero() -> None:
    rows = rows_for(["a", "b"], [[0.0, 0.1, 0.2], [0.0, 0.1]], [[4.0, 3.0, 1.0], [2.0, 2.5]])
    catches = pd.DataFrame(
        {
            "episode_id": ["a", "b"],
            "gameId": [1, 1],
            "receiverId": [7, 8],
            "cell": ["7|1", "8|1"],
            "possession": ["1|1", "1|2"],
            "T": [0.2, 0.1],
            "gap_change": [0.0, 0.0],
            "shot_clock": [10.0, 12.0],
        }
    )
    frame, row_names = hd.landmark_rows(rows, catches, ["shot_clock"], 1)
    assert frame["row"].tolist() == [0, 1, 0, 1]
    np.testing.assert_allclose(frame["D"], [0.2, 0.1, 0.1, 0.0])
    np.testing.assert_allclose(frame["log1p_gap_s"], np.log1p([4.0, 3.0, 2.0, 2.5]))
    assert frame["closing_s"].tolist() == [2.0, 0.0, 2.0, 0.0]
    assert (frame["receiver_hoopward_speed"] == 0.0).all()
    assert frame["decided_here"].tolist() == [0.0, 0.0, 0.0, 1.0]
    assert row_names == ("row_1",)


def test_the_synthetic_data_is_marked_and_has_the_preregistered_horizon() -> None:
    data = hd.synthetic_hesitation_data(3)
    assert data.synthetic == 3
    assert data.horizon_row == hd.PREREGISTERED_HORIZON_ROW == 29
    assert data.support_s == pytest.approx(2.9)
    assert set(data.catches) == set(hd.DEFINITIONS)
    table = data.catches["commit"]
    assert table["gameId"].nunique() == 10
    assert (table.loc[table["decided_at_catch"], "T"] == 0).all()
    assert table["cell"].str.contains(r"\|").all()


def test_an_effect_in_the_synthetic_outcome_changes_only_the_outcome() -> None:
    plain, shifted = hd.synthetic_hesitation_data(3), hd.synthetic_hesitation_data(3, effect_per_s=-1.0)
    left, right = plain.catches["commit"], shifted.catches["commit"]
    pd.testing.assert_series_equal(left["T"], right["T"])
    assert (right["y_possession"] <= left["y_possession"]).all()
    assert (right["y_possession"] < left["y_possession"]).any()


def test_censored_catches_are_dropped_unless_asked_and_support_trims_long_decisions() -> None:
    data = hd.synthetic_hesitation_data(4)
    base = population(data, support=False)
    assert not base.frame["censored"].any()
    assert population(data, include_censored=True, support=False).frame["censored"].sum() == data.catches["commit"]["censored"].sum() > 0
    trimmed = population(data)
    assert len(trimmed.frame) == int((base.frame["T"] <= data.support_s + 1e-9).sum())
    assert (population(data, positive_only=True).frame["T"] > 0).all()
