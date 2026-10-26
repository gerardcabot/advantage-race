from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from advantage_race.episodes import build_game_episodes
from advantage_race.guarding import GuardingWeights, canonical_position, fit_guarding_weights
from tests.episode_fixtures import DEFENDERS, LAST_FRAME, RECEIVER, synthetic_context

HOOP = (-40.75, 0.0)
PLANTED = GuardingWeights(0.6, 0.15, 0.25, 0)


def planted_samples(noise: float) -> pd.DataFrame:
    generator = np.random.default_rng(3)
    count = 400
    offender = generator.uniform([-45.0, -24.0], [-5.0, 24.0], size=(count, 2))
    ball = generator.uniform([-45.0, -24.0], [-5.0, 24.0], size=(count, 2))
    x, y = canonical_position(PLANTED, offender[:, 0], offender[:, 1], ball[:, 0], ball[:, 1], HOOP)
    return pd.DataFrame(
        {
            "defender_x": x + generator.normal(0.0, noise, count),
            "defender_y": y + generator.normal(0.0, noise, count),
            "offender_x": offender[:, 0],
            "offender_y": offender[:, 1],
            "ball_x": ball[:, 0],
            "ball_y": ball[:, 1],
        }
    )


def test_fit_recovers_planted_convex_weights() -> None:
    weights = fit_guarding_weights(planted_samples(0.0), HOOP)
    assert np.allclose([weights.offender, weights.ball, weights.hoop], [0.6, 0.15, 0.25])
    assert np.isclose(weights.offender + weights.ball + weights.hoop, 1.0)
    noisy = fit_guarding_weights(planted_samples(1.0), HOOP)
    assert abs(noisy.offender - 0.6) < 0.02 and abs(noisy.ball - 0.15) < 0.02


def test_fit_without_samples_is_unfitted() -> None:
    weights = fit_guarding_weights(planted_samples(0.0).iloc[0:0], HOOP)
    assert np.isnan(weights.offender) and weights.n == 0


def test_two_matchup_defenders_resolve_to_the_smallest_franks_residual() -> None:
    context = synthetic_context()
    events = dict(context.events)
    extra = pd.DataFrame(
        [{"defPlayerId": 203, "offPlayerId": RECEIVER, "startFrame": 0, "endFrame": LAST_FRAME, "chanceId": "c1", "period": 1}]
    )
    events["matchups"] = pd.concat([events["matchups"], extra], ignore_index=True)
    panel = build_game_episodes(replace(context, events=events)).panel
    covered = panel[panel["defenderId"].isin([DEFENDERS[0], 203])]
    assert (covered["matchup_assigned"]).all()
    assert (panel.groupby("knot")["assigned"].sum() == 1).all()
    for _, rows in covered.groupby("knot"):
        assert rows.loc[rows["assigned"], "franks_residual"].iloc[0] == rows["franks_residual"].min()


def test_help_is_a_franks_guard_without_a_matchup() -> None:
    panel = build_game_episodes(synthetic_context()).panel
    defined = panel["franks_guard"].notna()
    expected = panel.loc[defined, "franks_guard"] * (~panel.loc[defined, "matchup_assigned"]).astype(float)
    assert np.array_equal(panel.loc[defined, "help"].to_numpy(), expected.to_numpy())
    assert (panel.loc[panel["matchup_assigned"], "help"].fillna(0) == 0).all()
