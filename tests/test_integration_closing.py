from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from advantage_race.aliases import load_player_aliases
from advantage_race.closing_data import ASSIGNED_AT_CATCH, CLOSEST, FRANKS, gap_definition_evidence
from advantage_race.closing_model import SamplerSettings, stratum_of
from advantage_race.closing_report import (
    LENGTH_STRATA_QUANTILES,
    ClosingConfig,
    GameTables,
    Prepared,
    closing_curve,
    concatenate,
    load_games,
    observed_change,
    prepare,
    read_posterior_draws,
    results_markdown,
)
from advantage_race.episodes import CENSORED
from advantage_race.paths import GamePaths
from tests.test_integration_smoothing import DOCUMENTED_FRAME_RATE
from tests.test_integration_sync import CACHE_DIR, game_ids

pytestmark = pytest.mark.integration

__all__ = ["game_ids"]
SHOT_CLOCK_S = 24.0


@pytest.fixture(scope="module")
def games(game_ids: list[int]) -> list[GameTables]:
    aliases = load_player_aliases(GamePaths(CACHE_DIR, game_ids[0]))
    return load_games(CACHE_DIR, game_ids, aliases)


@pytest.fixture(scope="module")
def prepared(games: list[GameTables]) -> Prepared:
    return prepare(*concatenate(games), CLOSEST)


def test_every_at_risk_episode_is_modelled_with_its_decision(games: list[GameTables], prepared: Prepared) -> None:
    episodes, _ = concatenate(games)
    at_risk = episodes[~episodes["decided_before_catch"]]
    assert prepared.arrays.n_episodes == len(at_risk)
    dead_ball = prepared.rows.groupby("episode_id")["dead_ball_censored"].first()
    decided = at_risk.set_index("episode_id")["risk"].ne(CENSORED)
    assert int(prepared.arrays.event.sum()) == int((decided & ~dead_ball.reindex(decided.index)).sum())
    lengths = prepared.arrays.at_risk.sum(axis=1)
    assert np.array_equal(prepared.arrays.at_risk, np.arange(prepared.arrays.n_rows)[None, :] < lengths[:, None])
    assert prepared.arrays.observed.sum() == prepared.arrays.at_risk.sum()
    assert (prepared.arrays.gap[prepared.arrays.observed] > 0).all()
    assert (prepared.arrays.sigma[prepared.arrays.observed] > 0).all()


def test_closest_gap_is_defined_everywhere_and_alternatives_are_not(games: list[GameTables]) -> None:
    evidence = gap_definition_evidence(*concatenate(games))
    assert evidence["closest_knot_coverage"] == pytest.approx(1.0)
    assert evidence[f"{ASSIGNED_AT_CATCH}_knot_coverage"] < 1.0
    assert evidence[f"{FRANKS}_knot_coverage"] < 1.0
    assert evidence["closest_identity_unchanged_share"] < 1.0


def test_dropout_is_informative_episodes_that_end_early_have_closed_faster(prepared: Prepared) -> None:
    arrays = prepared.arrays
    lengths = arrays.at_risk.sum(axis=1)
    edges = np.unique(np.quantile(lengths, LENGTH_STRATA_QUANTILES))
    strata = stratum_of(lengths, edges)
    change = observed_change(arrays)
    common_row = int(edges[1])
    early = change[(strata == 1) & arrays.observed[:, common_row], common_row]
    late = change[(strata == len(edges) - 2) & arrays.observed[:, common_row], common_row]
    standard_error = np.sqrt(early.var(ddof=1) / len(early) + late.var(ddof=1) / len(late))
    assert early.mean() < late.mean() - 2 * standard_error


def test_keyframe_step_is_in_seconds_and_matches_the_tracking_keyframe_spacing(games: list[GameTables], prepared: Prepared) -> None:
    _, panel = concatenate(games)
    knots = panel.drop_duplicates(["episode_id", "knot"]).sort_values(["episode_id", "knot"])
    frame_steps = knots.groupby("episode_id")["knot_frame"].diff().dropna().unique()
    assert len(frame_steps) == 1
    assert prepared.arrays.step_s == pytest.approx(float(frame_steps[0]) / DOCUMENTED_FRAME_RATE)
    assert prepared.arrays.step_s == pytest.approx(0.1)


def test_no_live_ball_episode_outlasts_the_shot_clock(prepared: Prepared) -> None:
    durations = prepared.arrays.step_s * prepared.arrays.at_risk.sum(axis=1)
    assert durations.max() < SHOT_CLOCK_S
    assert int(prepared.rows.groupby("episode_id")["dead_ball_censored"].first().sum()) > 0


def test_closing_curve_runs_end_to_end_and_caches_its_summary(games: list[GameTables], tmp_path: Path) -> None:
    subset = games[:2]
    settings = SamplerSettings(
        chains=1, warmup=30, draws=30, seed=0, target_accept=0.8, max_draws=30, max_target_accept=0.95, chain_method="sequential"
    )
    config = ClosingConfig(CLOSEST, settings, ("exponential",), logo_workers=1, run_logo=False, run_sensitivity=False)
    aliases = load_player_aliases(GamePaths(CACHE_DIR, subset[0].game_id))
    summary = closing_curve(tmp_path, subset, aliases, config, lambda _: None)
    assert summary["data"]["episodes"] > 0
    assert {"primary", "gate", "data", "selection"} <= set(summary)
    assert {"court_map", "dropout", "variance_components", "typical", "prior_sensitivity"} <= set(summary["primary"])
    assert len(list((tmp_path / "closing").glob("closing_curve_*.json"))) == 1
    cached = closing_curve(tmp_path, subset, aliases, config, lambda _: None)
    assert json.dumps(cached, sort_keys=True) == json.dumps(summary, sort_keys=True)
    assert set(summary["draws"]) == {"exponential", "exponential_reduced"}
    assert summary["alternative_structure_model"] in summary["draws"]
    draws = read_posterior_draws(tmp_path / summary["draws"][summary["primary_model"]])
    assert len(draws.episode_ids) == summary["data"]["episodes"]
    assert draws.latents["b_start"].shape == (len(draws.latent_draw_index), summary["data"]["episodes"])
    assert draws.fit.diagnostics.outcome == summary["primary"]["diagnostics"]["outcome"]
    assert draws.fit.spec.structure == summary["structure_selection"]["structure"]
    report = results_markdown(summary)
    assert summary["primary_model"] in report and "## Convergence protocol" in report
