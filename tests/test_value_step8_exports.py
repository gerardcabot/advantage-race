from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from advantage_race import value_shots
from advantage_race.value_drive import POSSESSION, RateDraws, league_ratios, player_table
from advantage_race.value_nuts import interval, thinned
from advantage_race.value_shots import V1, build_layout, fit_scaling, free_throw_job, shooter_effects
from tests.test_value_drive import synthetic_cells
from tests.test_value_shots import SETTINGS, synthetic_aggregates, synthetic_shots


def test_the_drive_player_table_exports_the_paired_alpha_and_tau_draws_of_dv1() -> None:
    cells = synthetic_cells(6, 0.3, 3)
    players = tuple(int(player) for player in cells.index[:5])
    alpha = np.linspace(-1.4, -0.6, 8)
    tau = np.linspace(0.1, 0.5, 8)
    draws = RateDraws(players, alpha, tau, np.zeros((8, 0)), np.zeros((8, 5)), np.zeros((5, 0)))
    ratios = {name: np.full(3, value) for name, value in league_ratios(cells).items()}
    pair_players = np.array([0, 1, 2, 0, 1, 2, 0, 1])
    pair_games = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    table = player_table(cells, draws, ratios, np.array([0.2, 0.3]), pair_players, pair_games, POSSESSION, np.random.default_rng(0))
    assert table["alpha_draws"] == alpha.tolist() and table["tau_draws"] == tau.tolist()
    assert len(table["alpha_draws"]) == len(table["tau_draws"]) == draws.n_draws


def test_the_free_throw_job_exports_the_thinned_draws_of_the_player_sd(monkeypatch: pytest.MonkeyPatch) -> None:
    season = pd.DataFrame({"ft_attempts": [40, 30, 20, 5], "ft_mades": [30, 25, 12, 5]}, index=[0, 1, 2, 3])
    throws = pd.DataFrame({"shooterId": [0, 0, 1, 7], "outcome": [True, False, True, True], "gameId": [0, 0, 1, 1]})
    total = 1500
    sd = np.random.default_rng(2).gamma(2.0, 0.2, total)
    coefficients = np.random.default_rng(3).normal(0.5, 0.3, (total, 5))
    monkeypatch.setattr(value_shots, "fit_binomial_nuts", lambda layout, settings: SimpleNamespace(n_draws=total, passed=True))
    monkeypatch.setattr(value_shots, "nuts_coefficients", lambda fit, layout: (coefficients, {"player": sd}))
    monkeypatch.setattr(value_shots, "diagnostics_summary", lambda fit: {"passed": True})
    result = free_throw_job(season, throws, SETTINGS)
    kept = thinned(total, value_shots.DELIVERED_DRAWS)
    assert len(result["player_sd_draws"]) == value_shots.DELIVERED_DRAWS
    assert result["player_sd_draws"] == sd[kept].tolist()
    assert result["player_sd"] == interval(sd)


def test_the_shooter_effects_export_the_attempts_and_makes_that_inform_each_effect() -> None:
    frame = synthetic_shots(1, n=300, games=3, shooters=10)
    aggregates = synthetic_aggregates(1, players=12)
    scaling = fit_scaling(frame, V1, aggregates)
    layout = build_layout(frame, V1, scaling, aggregates)
    draws = np.random.default_rng(4).normal(size=(6, layout.width))
    effects = shooter_effects(draws, V1, scaling, layout)
    dense = layout.matrix.toarray()
    for name, columns in value_shots.block_columns(V1, scaling).items():
        if name == "game":
            continue
        assert set(np.unique(dense[:, columns])) <= {0.0, 1.0}
        informed = dense[:, columns] != 0
        expected_attempts = [float(layout.trials[informed[:, index]].sum()) for index in range(len(columns))]
        expected_made = [float(layout.successes[informed[:, index]].sum()) for index in range(len(columns))]
        assert effects[name]["attempts"] == pytest.approx(expected_attempts)
        assert effects[name]["made"] == pytest.approx(expected_made)
        assert len(effects[name]["attempts"]) == len(effects[name]["player_id"]) == len(scaling.shooters)
        assert sum(effects[name]["attempts"]) > 0
        assert effects[name]["mean"] == draws[:, columns].mean(axis=0).tolist()
