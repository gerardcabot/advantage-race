from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from advantage_race.closing_model import SamplerSettings
from advantage_race.value_numeric import expit
from advantage_race.value_shots import (
    B0,
    F1,
    S1,
    S2,
    V1,
    V1C,
    V1L,
    Aggregates,
    aggregate_cells,
    bias_job,
    bootstrap_job,
    build_layout,
    calibration,
    fit_scaling,
    fixed_names,
    free_throw_constants,
    free_throw_job,
    held_out,
    map_job,
    nuts_job,
    paired_gate,
    perturbed_gap,
    resampled_games,
    score_benchmark,
    shot_rows,
    shot_value,
    simulation_job,
    truth_from_map,
    v2_spec,
    with_plateau,
)

FAMILY_NAMES = np.array(["layup", "jumper", "post", "floater", "other"])
SETTINGS = SamplerSettings(
    chains=2, warmup=150, draws=150, seed=0, target_accept=0.9, max_draws=600, max_target_accept=0.99, chain_method="sequential"
)


def skills(seed: int, players: int) -> np.ndarray:
    return np.random.default_rng(seed + 1000).normal(0.0, 0.3, (players, 2))


def synthetic_shots(seed: int, n: int = 1500, games: int = 6, shooters: int = 40, phi: tuple[float, float] = (0.6, 0.9)) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    three = rng.random(n) < 0.4
    gap = rng.gamma(3.0, 1.6, n) + 0.3
    hoop = np.where(three, rng.uniform(22.0, 27.0, n), rng.uniform(1.5, 18.0, n))
    dribbles = np.where(rng.random(n) < 0.06, np.nan, rng.integers(0, 3, n).astype(float))
    shooter = rng.integers(0, shooters, n)
    skill = skills(seed, shooters)
    eta = -0.3 - 0.2 * np.log(hoop) + np.where(three, phi[1], phi[0]) * (np.log1p(gap) - 1.6) + skill[shooter, three.astype(int)]
    fouled = rng.random(n) < 0.1
    attempts = np.where(fouled, np.where(three, 3, 2), 0)
    return pd.DataFrame(
        {
            "id": [f"s{index}" for index in range(n)],
            "gameId": rng.integers(0, games, n),
            "shooterId": shooter,
            "three": three,
            "outcome": rng.random(n) < expit(eta),
            "fouled": fouled,
            "blocked": False,
            "box": True,
            "dribblesBefore": dribbles,
            "contested": np.where(rng.random(n) < 0.02, None, gap < 4.0),
            "family": np.where(three, "jumper", FAMILY_NAMES[rng.integers(0, 5, n)]),
            "shotType": "jumper",
            "complexShotType": "catchAndShoot",
            "shotQuality": rng.uniform(5.0, 95.0, n),
            "closestDefDist": gap,
            "shotClock": rng.uniform(0.0, 24.0, n),
            "gap": gap,
            "hoop_distance": hoop,
            "gather_gap": gap + 1.0,
            "gather_hoop_distance": hoop,
            "episode_id": None,
            "shooter_detected": True,
            "defender_detected": True,
            "ft_attempts": attempts,
            "ft_made": rng.binomial(attempts, 0.75),
        }
    )


def synthetic_aggregates(seed: int, players: int = 50) -> Aggregates:
    rng = np.random.default_rng(seed)
    rows = []
    for player in range(players):
        skill = skills(seed, players)[player]
        for value_index, value in enumerate(("two", "three")):
            for label in ("uncontested", "contested"):
                n = int(rng.integers(5, 80))
                rate = expit((-0.6 if value == "three" else 0.1) + skill[value_index] + (0.2 if label == "uncontested" else 0.0))
                rows.append(
                    {
                        "player_id": player,
                        "label": label,
                        "value": value,
                        "n": float(n),
                        "y": float(rng.binomial(n, rate)),
                        "rim": rng.normal() * (value == "two"),
                    }
                )
    return Aggregates(pd.DataFrame(rows), {})


def season_frame() -> pd.DataFrame:
    counts = {
        "contested_three_attempts": [40, 30, 1],
        "contested_three_mades": [12, 10, 0],
        "uncontested_three_attempts": [20, 10, 0],
        "uncontested_three_mades": [8, 4, 0],
        "contested_two_attempts": [50, 20, 5],
        "contested_two_mades": [25, 9, 2],
        "uncontested_two_attempts": [10, 5, 0],
        "uncontested_two_mades": [6, 3, 0],
        "two_attempts": [62, 26, 5],
        "zone_restricted_area_attempts": [31, 5, 5],
        "games_played": [30, 28, 3],
    }
    return pd.DataFrame(counts, index=pd.Index([1, 2, 3], name="player_id"))


def test_a_player_failing_a_check_loses_every_aggregate_row_and_is_listed_not_clipped() -> None:
    shots = pd.DataFrame(
        {
            "shooterId": [3, 3, 1],
            "three": [True, True, False],
            "outcome": [True, False, True],
            "fouled": False,
            "contested": [True, True, None],
        }
    )
    result = aggregate_cells(season_frame(), shots)
    assert set(result.dropped) == {3}
    assert 3 not in set(result.cells["player_id"])
    first = result.cells[(result.cells["player_id"] == 1) & (result.cells["value"] == "two")].set_index("label")
    assert first.loc["contested", "n"] == 50 and first.loc["uncontested", "n"] == 10
    assert (result.cells["n"] > 0).all() and (result.cells["y"] <= result.cells["n"]).all()
    shares = np.array([31 / 62, 5 / 26, 1.0])
    expected = (shares - shares.mean()) / shares.std()
    assert first["rim"].iloc[0] == pytest.approx(expected[0])
    assert (result.cells.loc[result.cells["value"] == "three", "rim"] == 0).all()


def test_the_design_follows_the_covariate_table() -> None:
    frame = synthetic_shots(0, n=400)
    aggregates = synthetic_aggregates(0)
    scaling = fit_scaling(frame, V1, aggregates)
    layout = build_layout(frame, V1, scaling, aggregates)
    dense = layout.matrix.toarray()[: len(frame)]
    names = fixed_names(V1)
    missing = frame["dribblesBefore"].isna().to_numpy()
    assert dense[missing, names.index("dribbled")] == pytest.approx(scaling.means["dribbled"])
    assert np.array_equal(dense[:, names.index("miss_dribbled")], missing.astype(float))
    three = frame["three"].to_numpy()
    for family in ("jumper", "post", "floater", "other"):
        assert not dense[three, names.index(f"family_{family}")].any()
    assert not dense[three, names.index("phi_two")].any() and not dense[~three, names.index("phi_three")].any()
    standard = (np.log1p(frame["gap"]) - np.log1p(frame["gap"]).mean()) / np.log1p(frame["gap"]).std(ddof=0)
    assert dense[:, names.index("phi_two")] + dense[:, names.index("phi_three")] == pytest.approx(standard.to_numpy())
    assert layout.prior_mean[0] == pytest.approx(np.log(frame["outcome"].mean() / (1 - frame["outcome"].mean())))
    assert set(fixed_names(V1)) - set(fixed_names(B0)) == {"phi_two", "phi_three"}
    assert set(fixed_names(V1C)) - set(fixed_names(B0)) == {"phi"}
    assert set(fixed_names(V1L)) - set(fixed_names(V1)) == {"psi_two", "psi_three", "miss_contested"}
    assert len(fixed_names(F1)) == 6
    aggregate_part = layout.matrix.toarray()[len(frame) :]
    assert not aggregate_part[:, names.index("alpha")].any() and not aggregate_part[:, names.index("phi_three")].any()
    assert layout.trials[len(frame) :] == pytest.approx(aggregates.cells["n"].to_numpy())


def test_a_held_out_shooter_uses_no_shot_of_the_held_out_game() -> None:
    frame = synthetic_shots(1, n=600)
    frame.loc[frame.index[:5], ["gameId", "shooterId"]] = [0, 900]
    frame.loc[frame.index[5:10], ["gameId", "shooterId"]] = [0, 49]
    frame = frame[~((frame["shooterId"] == 49) & (frame["gameId"] != 0))]
    aggregates = synthetic_aggregates(1)
    train, test = frame[frame["gameId"] != 0], frame[frame["gameId"] == 0].reset_index(drop=True)
    scaling = fit_scaling(train, V1, aggregates)
    assert 49 in scaling.shooters and 900 not in scaling.shooters and 0 not in scaling.games
    rows = shot_rows(test, V1, scaling)
    only_aggregates = (test["shooterId"] == 49).to_numpy()
    absent = (test["shooterId"] == 900).to_numpy()
    unseen = np.maximum(rows.unseen["shooter_two"], rows.unseen["shooter_three"])
    assert (unseen[absent] >= 0).all() and (unseen[~absent] < 0).all()
    assert (rows.new_game >= 0).all()
    width = rows.matrix.shape[1]
    draws = np.zeros((50, width))
    sds = {"shooter_two": np.ones(50), "shooter_three": np.ones(50), "game": np.zeros(50)}
    first = held_out(test, V1, scaling, draws, sds, 0)
    changed = test.assign(outcome=~test["outcome"])
    scaling_again = fit_scaling(train, V1, aggregates)
    assert scaling_again == scaling
    assert first["n"] == len(test) and first["unseen_shooters"] == test.loc[absent, "three"].nunique()
    assert set(first["predictions"]) == set(test["id"])
    assert held_out(changed, V1, scaling, draws, sds, 0)["predictions"] == first["predictions"]
    assert only_aggregates.sum() == 5


def test_the_map_engine_recovers_planted_slopes_with_the_aggregate_likelihood() -> None:
    estimates = []
    for seed in range(8):
        frame = synthetic_shots(seed, n=5000, shooters=50)
        item = map_job(frame, V1, synthetic_aggregates(seed))
        assert item["converged"], item["failure"]
        sd = item["scaling"]["moments"]["gap"][1]
        estimates.append([item["coefficients"]["phi_two"] / sd, item["coefficients"]["phi_three"] / sd])
    assert np.mean(estimates, axis=0) == pytest.approx(np.array([0.6, 0.9]), abs=0.12)


def test_map_fold_scores_feed_the_gate_rule_and_detect_a_planted_slope() -> None:
    frame = synthetic_shots(3, n=3000, games=5, phi=(1.2, 1.2))
    model = [map_job(frame, "S4_no_aggregates", None, game) for game in range(5)]
    reference = [map_job(frame, "B0_S4_no_aggregates", None, game) for game in range(5)]
    gate = paired_gate(model, reference)
    assert gate["passed"] and gate["games"] == 5
    assert json.loads(json.dumps(model[0]))["engine"] == "map"


@pytest.mark.parametrize("spec", [V1, V1C, S1, S2, v2_spec(4.0)])
def test_the_value_arithmetic_and_the_analytic_slope(spec: object) -> None:
    frame = synthetic_shots(4, n=500)
    scaling = fit_scaling(frame, spec, None)
    foul_scaling = fit_scaling(frame, F1, None)
    rng = np.random.default_rng(0)
    coefficients = {name: rng.normal(0.0, 0.4) for name in fixed_names(spec)}
    foul_coefficients = {name: rng.normal(0.0, 0.4) for name in fixed_names(F1)}
    m_ft = {"two": 1.4, "three": 2.1}
    gap = np.array([1.5, 3.0, 6.5, 9.0])
    step = 1e-5

    def value(at: np.ndarray, three: bool) -> dict[str, object]:
        return shot_value(
            spec, scaling, coefficients, at, 23.0 if three else 8.0, three, 1.0, None, 0.1, (F1, foul_scaling, foul_coefficients), m_ft
        )

    for three in (False, True):
        centre = value(gap, three)
        assert centre["v_pts"] - centre["v_fg"] == pytest.approx(centre["p_fouled"] * m_ft["three" if three else "two"])
        assert centre["v_fg"] == pytest.approx((3.0 if three else 2.0) * centre["p_made"])
        for key, slope in (("v_fg", "dv_fg_dd"), ("v_pts", "dv_pts_dd")):
            numeric = (value(gap + step, three)[key] - value(gap - step, three)[key]) / (2 * step)
            assert centre[slope] == pytest.approx(numeric, abs=1e-6)
        assert centre["causal"] is False


def test_m_ft_with_an_unlinked_fouled_shot() -> None:
    frame = pd.DataFrame(
        {
            "three": [False, False, False, True, True],
            "fouled": [True, True, True, True, False],
            "ft_attempts": [2, 2, 0, 3, 0],
            "ft_made": [2, 1, 0, 2, 0],
        }
    )
    constants = free_throw_constants(frame)
    assert constants["two"]["m_ft"] == pytest.approx(1.5)
    assert constants["two"]["unlinked"] == 1
    assert constants["two"]["m_ft_unlinked_at_zero"] == pytest.approx(1.0)
    assert constants["two"]["m_ft_unlinked_at_maximum"] == pytest.approx(5 / 3)
    assert constants["three"]["m_ft"] == pytest.approx(2.0) and constants["three"]["attempts_per_fouled_shot"] == pytest.approx(3.0)


def test_calibration_of_correct_predictions_has_intercept_zero_and_slope_one() -> None:
    rng = np.random.default_rng(5)
    prediction = expit(rng.normal(0.0, 1.0, 20000))
    outcome = rng.random(20000) < prediction
    games = rng.integers(0, 5, 20000)
    result = calibration(prediction, outcome, games, np.array([[0, 1, 2, 3, 4], [0, 0, 1, 1, 2]]))
    assert result["intercept"] == pytest.approx(0.0, abs=0.06) and result["slope"] == pytest.approx(1.0, abs=0.06)
    assert result["mean_calibration"] == pytest.approx(0.0, abs=0.01)
    assert np.array(result["curve"]["observed"]) == pytest.approx(np.array(result["curve"]["prediction"]), abs=0.05)
    assert set(result["intervals"]) == {"mean_calibration", "intercept", "slope"}


def test_the_score_benchmark_never_trains_on_the_scored_game() -> None:
    frame = synthetic_shots(6, n=600, games=4)
    frame.loc[frame.index[:10], "shotQuality"] = np.nan
    result = score_benchmark(frame)
    assert result["n"] == 590 and set(result["elpd_per_game"]) == {"0", "1", "2", "3"}
    changed = frame.assign(outcome=np.where(frame["gameId"] == 0, ~frame["outcome"], frame["outcome"]))
    again = score_benchmark(changed)
    game_zero = frame.loc[(frame["gameId"] == 0) & frame["shotQuality"].notna(), "id"]
    assert [again["predictions"][key] for key in game_zero] == pytest.approx([result["predictions"][key] for key in game_zero])


def positions_for(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for shot in frame.itertuples():
        rows.append({"id": shot.id, "role": "shooter", "x": 0.0, "y": 0.0, "sigma": 0.5})
        angles = rng.uniform(0, 2 * np.pi, 5)
        radii = np.r_[shot.gap, shot.gap + rng.uniform(0.5, 10.0, 4)]
        rows.extend(
            {"id": shot.id, "role": "defender", "x": r * np.cos(a), "y": r * np.sin(a), "sigma": 0.5}
            for r, a in zip(radii, angles, strict=True)
        )
    return pd.DataFrame(rows)


def test_a_zero_error_reproduces_the_gap_and_an_error_moves_it() -> None:
    frame = synthetic_shots(7, n=50)
    positions = positions_for(frame, 0)
    same = perturbed_gap(positions, np.random.default_rng(0), scale=0.0)
    assert same.reindex(frame["id"]).to_numpy() == pytest.approx(frame["gap"].to_numpy())
    moved = perturbed_gap(positions, np.random.default_rng(0))
    assert not np.allclose(moved.reindex(frame["id"]).to_numpy(), frame["gap"].to_numpy())


def test_a_game_drawn_twice_is_two_game_levels() -> None:
    frame = synthetic_shots(8, n=300, games=3)
    sample = resampled_games(frame, [0, 0, 2])
    assert sample["gameId"].nunique() == 3
    assert len(sample) == 2 * int((frame["gameId"] == 0).sum()) + int((frame["gameId"] == 2).sum())
    result = bootstrap_job(frame, ["S4_no_aggregates", "F1"], [0, 0, 2])
    assert set(result["fits"]) == {"S4_no_aggregates", "F1"} and len(result["fits"]["F1"]["scaling"]["games"]) == 3
    assert json.loads(json.dumps(result))["games"] == ["0", "0", "2"]


@pytest.mark.heavy
def test_the_simulation_and_bias_jobs_run_from_a_fitted_truth() -> None:
    frame = synthetic_shots(9, n=900, games=4, shooters=25)
    aggregates = synthetic_aggregates(9, players=25)
    truth = truth_from_map(map_job(frame, B0, aggregates), V1, {"phi_two": 0.4, "phi_three": 0.6})
    result = simulation_job(frame, aggregates, truth, 1, frozen=True)
    assert set(result["phi_per_log_unit"]) == {"phi_two", "phi_three"} and "gate" in result and "frozen" in result
    assert result["true_phi_per_log_unit"]["phi_three"] == pytest.approx(0.6)
    for scenario in ("aggregate_gap_shift", "skill_gap_correlation", "location_mix_shift"):
        assert simulation_job(frame, aggregates, truth, 2, scenario=scenario, correlation=0.5, gate=False)["converged"]
    plateau = simulation_job(frame, aggregates, with_plateau(truth, 4.0, {"two": 0.08, "three": 0.096}), 3, gate=False, frozen=True)
    assert np.isfinite(plateau["frozen"]["maximiser"])
    bias = bias_job(frame, positions_for(frame, 1), aggregates, truth, 4)
    assert bias["moved_shots"] == len(frame) and set(bias["perturbed"]["phi_per_log_unit"]) == {"phi_two", "phi_three"}
    assert json.loads(json.dumps(bias))["seed"] == 4


@pytest.mark.heavy
def test_the_nuts_jobs_agree_with_the_map_engine_and_score_a_held_out_game() -> None:
    frame = synthetic_shots(10, n=700, games=4, shooters=20)
    aggregates = synthetic_aggregates(10, players=20)
    full = nuts_job(frame, "V1", SETTINGS, aggregates, prior_check=True)
    reference = map_job(frame, "V1", aggregates)
    for name in ("phi_two", "phi_three"):
        assert full["coefficients"][name]["low"] < reference["coefficients"][name] < full["coefficients"][name]["high"]
    assert set(full["shooter_effects"]) == {"shooter_two", "shooter_three"}
    assert len(full["fixed_draws"][0]) == len(full["names"])
    fold = nuts_job(frame, "V1", SETTINGS, aggregates, held_out_game=0)
    assert fold["game"] == "0" and np.isfinite(fold["elpd"]) and fold["n"] == int((frame["gameId"] == 0).sum())
    assert json.loads(json.dumps(fold))["model"] == "V1"
    season = pd.DataFrame({"ft_attempts": [40, 30, 20, 5], "ft_mades": [30, 25, 12, 5]}, index=[0, 1, 2, 3])
    throws = pd.DataFrame({"shooterId": [0, 0, 1, 7], "outcome": [True, False, True, True], "gameId": [0, 0, 1, 1]})
    free = free_throw_job(season, throws, SETTINGS)
    assert free["players"] == 4 and set(free["check"]) >= {"shrunk", "league", "unshrunk"}
