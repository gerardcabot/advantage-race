from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from advantage_race.race_simulation import gate_rule
from advantage_race.value_frozen import (
    QUANTILE_RANGE,
    bootstrap,
    candidates,
    design,
    estimate,
    fit_logistic,
    folds,
    frozen_job,
    profile,
)
from advantage_race.value_numeric import expit


def synthetic(
    seed: int, n: int = 1500, games: int = 10, plateau: float | None = 4.0, slope: float = 0.5, noiseless: bool = False
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    gap = rng.gamma(3.0, 1.5, n)
    hoop = rng.uniform(2.0, 26.0, n)
    three = hoop > 22.0
    effect = slope * np.minimum(gap, plateau) if plateau is not None else slope * np.log1p(gap)
    probability = expit(-1.0 - 0.3 * np.log(hoop) + 0.2 * three + effect)
    outcome = probability if noiseless else (rng.random(n) < probability).astype(float)
    return pd.DataFrame({"gameId": rng.integers(0, games, n), "gap": gap, "hoop_distance": hoop, "three": three, "outcome": outcome})


def test_m1_and_m2_differ_from_m0_only_by_their_column() -> None:
    frame = synthetic(0)
    base = design(frame, "M0")
    first = design(frame, "M1")
    second = design(frame, "M2", 3.0)
    assert base.shape[1] == 3 and first.shape[1] == second.shape[1] == 4
    assert np.array_equal(first[:, :3], base) and np.array_equal(second[:, :3], base)
    assert first[:, 3] == pytest.approx(np.log1p(frame["gap"]))
    assert second[:, 3] == pytest.approx(np.minimum(frame["gap"], 3.0))


def test_candidates_are_exactly_the_observed_gaps_in_the_training_range() -> None:
    gap = synthetic(1)["gap"].to_numpy()
    low, high = np.quantile(gap, QUANTILE_RANGE)
    assert np.array_equal(candidates(gap), np.unique(gap[(gap >= low) & (gap <= high)]))


def test_the_profile_returns_a_planted_plateau_on_noiseless_logits() -> None:
    frame = synthetic(2, plateau=4.0, noiseless=True)
    planted = float(np.sort(frame["gap"].to_numpy())[np.searchsorted(np.sort(frame["gap"].to_numpy()), 4.0)])
    frame["outcome"] = expit(-1.0 - 0.3 * np.log(frame["hoop_distance"]) + 0.2 * frame["three"] + 0.5 * np.minimum(frame["gap"], planted))
    result = profile(frame)
    assert result.maximiser == pytest.approx(planted)
    assert result.fit.coefficients[3] == pytest.approx(0.5, abs=1e-6)
    assert result.skipped == 0


def test_the_logistic_fit_solves_the_score_equations_and_reports_separation() -> None:
    frame = synthetic(3)
    matrix = design(frame, "M1")
    fit = fit_logistic(matrix, frame["outcome"].to_numpy())
    assert fit.converged
    assert matrix.T @ (frame["outcome"].to_numpy() - expit(matrix @ fit.coefficients)) == pytest.approx(np.zeros(4), abs=1e-6)
    separated = fit_logistic(np.column_stack([np.ones(6), np.arange(6.0)]), np.array([0, 0, 0, 1, 1, 1.0]))
    assert not separated.converged


def test_folds_never_contain_the_held_out_game() -> None:
    frame = synthetic(4)
    seen = []
    for game, train, test in folds(frame):
        assert game not in set(train["gameId"]) and set(test["gameId"]) == {game}
        assert len(train) + len(test) == len(frame)
        seen.append(game)
    assert sorted(seen) == sorted(frame["gameId"].unique())


def test_the_estimate_applies_the_gate_rule_to_the_three_per_game_differences() -> None:
    frame = synthetic(5, n=600, games=5)
    result = estimate(frame)
    for name in ("M2_minus_M0", "M2_minus_M1", "M1_minus_M0"):
        assert result["comparisons"][name] == gate_rule({game: value for game, value in result["comparisons"][name]["per_game"].items()})
    assert result["exists"] == (result["comparisons"]["M2_minus_M0"]["passed"] and result["comparisons"]["M2_minus_M1"]["passed"])
    assert len(result["profile"]["candidates"]) == len(result["profile"]["log_likelihood"])
    assert result["maximiser"] == min(
        g
        for g, v in zip(result["profile"]["candidates"], result["profile"]["log_likelihood"], strict=True)
        if v == max(result["profile"]["log_likelihood"])
    )
    assert set(result["fold_maximisers"]) == {str(game) for game in frame["gameId"].unique()}


def test_a_strong_planted_plateau_is_declared_and_a_null_is_not() -> None:
    assert estimate(synthetic(6, n=6000, plateau=3.0, slope=1.2))["exists"]
    assert not estimate(synthetic(7, n=1500, slope=0.0))["exists"]


def test_the_bootstrap_counts_a_game_drawn_twice_twice_and_flags_end_maximisers() -> None:
    frame = synthetic(8, n=500, games=4)
    games = np.sort(frame["gameId"].unique())
    resamples = np.array([games, np.repeat(games[:1], len(games))])
    result = bootstrap(frame, resamples)
    assert result["rows"] == [len(frame), int((frame["gameId"] == games[0]).sum()) * len(games)]
    assert len(result["maximiser"]) == 2 and len(result["at_end"]) == 2
    assert result["maximiser"][0] == pytest.approx(profile(frame).maximiser)
    assert set(result) >= {"gamma", "phi", "range", "skipped"}


def test_the_job_returns_a_json_serialisable_result() -> None:
    import json

    frame = synthetic(9, n=400, games=4)
    games = np.sort(frame["gameId"].unique())
    result = frozen_job(frame, np.array([games]))
    assert json.loads(json.dumps(result))["bootstrap"]["resamples"] == 1
