from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from advantage_race import value_continuation as continuation


def episodes(seed: int = 0, n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    three = rng.random(n) < 0.57
    made = rng.random(n) < np.where(three, 0.34, 0.59)
    fouled = rng.random(n) < np.where(three, 0.01, 0.13)
    later = np.where(~made & (rng.random(n) < 0.28), rng.choice([0.0, 2.0, 3.0], n), 0.0)
    return pd.DataFrame(
        {
            "episode_id": np.arange(n),
            "gameId": rng.integers(0, 10, n),
            "three": three,
            "made": made,
            "fouled": fouled,
            "gap": rng.uniform(1, 12, n),
            "later_points": later,
            "continuing": later > 0,
        }
    )


def test_each_rho_is_the_mean_later_points_of_its_cell_with_its_two_counts() -> None:
    frame = pd.DataFrame(
        {
            "gameId": 1,
            "three": [True, True, True, False, False],
            "made": [False, False, True, False, True],
            "fouled": False,
            "later_points": [2.0, 0.0, 3.0, 1.0, 0.0],
            "continuing": [True, False, True, True, False],
        }
    )
    cells = continuation.rho_cells(frame)
    assert cells["three"]["miss"] == {"rho": 1.0, "episodes": 2, "continuing": 1}
    assert cells["three"]["made"] == {"rho": 3.0, "episodes": 1, "continuing": 1}
    assert cells["two"]["miss"]["rho"] == 1.0 and cells["two"]["made"]["rho"] == 0.0
    assert continuation.pooled_constant(frame) == pytest.approx(6.0 / 5)


def test_the_horizon_identity_and_its_chance_and_r0_variants() -> None:
    rho = continuation.Rho(miss=0.25, made=0.03)
    p_made = np.array([0.3, 0.5])
    v_pts = np.array([1.0, 1.6])
    possession = continuation.value_h(v_pts, p_made, rho, "possession")
    assert np.allclose(possession - v_pts, (1 - p_made) * 0.25 + p_made * 0.03)
    assert np.array_equal(continuation.value_h(v_pts, p_made, rho, "chance"), v_pts)
    assert np.all(continuation.shot_continuation(p_made, rho, "chance") == 0.0)
    assert np.allclose(continuation.shot_continuation(p_made, rho.without_made(), "possession"), (1 - p_made) * 0.25)
    with pytest.raises(ValueError):
        continuation.value_h(v_pts, p_made, rho, "game")


def test_when_only_misses_continue_two_shots_differ_by_the_point_value_minus_rho_miss() -> None:
    rho = continuation.Rho(miss=0.3, made=0.0)
    p_fouled, m_ft = 0.05, 1.7
    values = []
    for p_made in (0.3, 0.4):
        v_pts = 3 * p_made + p_fouled * m_ft
        values.append(continuation.value_h(v_pts, p_made, rho, "possession"))
    assert values[1] - values[0] == pytest.approx((3 - 0.3) * 0.1)


def test_the_factor_and_the_contrast_on_the_possession_horizon() -> None:
    rho = continuation.Rho(miss=0.24, made=0.02)
    assert continuation.factor(rho) == pytest.approx((3 - 0.24 + 0.02) / 3)
    assert continuation.contrast_points_h(0.36, 0.31, rho, "possession") == pytest.approx((3 - 0.24 + 0.02) * 0.05)
    assert continuation.contrast_points_h(0.36, 0.31, rho, "chance") == pytest.approx(3 * 0.05)


def test_the_fouled_miss_sensitivity_splits_the_miss_term_for_twos() -> None:
    frame = episodes(1)
    split = continuation.fouled_split(frame, a_two=0.25)
    twos = frame[~frame["three"] & ~frame["made"]]
    assert split["rho_umiss"] == pytest.approx(twos.loc[~twos["fouled"], "later_points"].mean())
    assert split["rho_fmiss"] == pytest.approx(twos.loc[twos["fouled"], "later_points"].mean())
    p_made, p_fouled = 0.5, 0.2
    value = continuation.shot_continuation_fouled(p_made, p_fouled, split, rho_made=0.0)
    expected = (1 - p_made - p_fouled * 0.75) * split["rho_umiss"] + p_fouled * 0.75 * split["rho_fmiss"]
    assert value == pytest.approx(expected)


def test_made_share_of_fouled_twos_uses_every_fouled_two() -> None:
    shots = pd.DataFrame({"three": [False, False, False, True], "fouled": [True, True, False, True], "outcome": [True, False, True, True]})
    assert continuation.made_share_of_fouled_twos(shots) == 0.5


def test_game_resamples_and_leave_one_game_out_values_use_the_right_rows() -> None:
    frame = episodes(2)
    games = np.sort(frame["gameId"].unique())
    draws = continuation.bootstrap_rho(frame, np.array([games, np.repeat(games[:1], len(games))]))
    full = continuation.rho_cells(frame)
    assert draws.loc[0, "three_miss"] == pytest.approx(full["three"]["miss"]["rho"])
    only = continuation.rho_cells(frame[frame["gameId"] == games[0]])
    assert draws.loc[1, "two_miss"] == pytest.approx(only["two"]["miss"]["rho"])
    held = continuation.leave_one_game_out(frame)
    game = int(games[3])
    expected = continuation.rho_cells(frame[frame["gameId"] != game])
    assert held[game]["three_miss"] == pytest.approx(expected["three"]["miss"]["rho"])
    assert held[game]["pooled"] == pytest.approx(continuation.pooled_constant(frame[frame["gameId"] != game]))


def test_the_constants_validation_scores_each_game_with_the_other_nine() -> None:
    frame = episodes(3)
    table = continuation.validate_constants(frame)
    assert len(table["per_game"]) == frame["gameId"].nunique()
    game = sorted(table["per_game"])[0]
    inside = frame[frame["gameId"] == int(game)]
    outside = continuation.leave_one_game_out(frame)[int(game)]
    rho_miss = np.where(inside["three"], outside["three_miss"], outside["two_miss"])
    rho_made = np.where(inside["three"], outside["three_made"], outside["two_made"])
    predicted = np.where(inside["made"], rho_made, rho_miss)
    mse = float(((inside["later_points"] - predicted) ** 2).mean())
    zero = float((inside["later_points"] ** 2).mean())
    assert table["per_game"][game]["mse_r"] == pytest.approx(mse)
    assert table["per_game"][game]["r_minus_zero"] == pytest.approx(mse - zero)
    assert set(table["against"]) == {"pooled", "zero"}
    assert table["against"]["zero"]["mean"] < 0


def test_the_predictive_validation_compares_three_constants() -> None:
    frame = episodes(4)
    p_made = pd.Series(np.where(frame["three"], 0.34, 0.59), index=frame["episode_id"])
    table = continuation.validate_predictive(frame, p_made)
    assert set(table["against"]) == {"pooled", "by_point_value", "zero"}
    assert abs(table["against"]["by_point_value"]["mean"]) < abs(table["against"]["zero"]["mean"])


def test_the_slope_check_recovers_a_planted_dependence_on_the_gap() -> None:
    frame = episodes(5, 4000)
    missed = ~frame["made"]
    frame.loc[missed, "later_points"] = 0.2 + 0.5 * np.log1p(frame.loc[missed, "gap"])
    games = np.sort(frame["gameId"].unique())
    rng = np.random.default_rng(0)
    check = continuation.slope_check(frame, rng.choice(games, (50, len(games))))
    assert check["three"]["slope"] == pytest.approx(0.5) and check["two"]["slope"] == pytest.approx(0.5)
    assert check["three"]["low"] <= 0.5 + 1e-9 <= check["three"]["high"] + 2e-9


def test_the_horizon_is_declared_in_one_place() -> None:
    from pathlib import Path

    assert continuation.DELIVERED_HORIZON == "possession" and continuation.HORIZONS == ("possession", "chance")
    package = Path(continuation.__file__).parent
    declaring = [path.name for path in package.glob("value_*.py") if 'HORIZON = "possession"' in path.read_text()]
    assert declaring == ["value_continuation.py"]
