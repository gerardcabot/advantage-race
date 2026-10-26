from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from advantage_race.episode_store import load_game_episodes
from advantage_race.episodes import (
    CENSORED,
    DEFINITIONS,
    RISKS,
    GameEpisodes,
    attribute_free_throws,
    catch_candidates,
    team_points,
)
from advantage_race.loaders import load_events, load_game_data
from advantage_race.paths import GamePaths
from advantage_race.smoothing import load_smoothed_tracking
from advantage_race.zones import labelled_points, leave_one_group_out_accuracy
from tests.test_integration_sync import CACHE_DIR, game_ids

pytestmark = pytest.mark.integration

__all__ = ["game_ids"]


@pytest.fixture(scope="module")
def games(game_ids: list[int]) -> dict[int, tuple[GameEpisodes, dict[str, pd.DataFrame]]]:
    loaded: dict[int, tuple[GameEpisodes, dict[str, pd.DataFrame]]] = {}
    for game_id in game_ids:
        paths = GamePaths(CACHE_DIR, game_id)
        game_data = load_game_data(paths)
        loaded[game_id] = (load_game_episodes(paths, game_data), load_events(paths))
    return loaded


def test_every_catch_is_an_episode_or_an_explained_exclusion(games: dict[int, tuple[GameEpisodes, dict[str, pd.DataFrame]]]) -> None:
    for result, events in games.values():
        catches, unmatched = catch_candidates(events["touches"], events["passes"])
        assert len(result.episodes) > 0
        assert len(result.episodes) + len(result.exclusions) == len(catches) + len(unmatched)
        assert not result.episodes["episode_id"].duplicated().any()
        assert (result.episodes["catch_x"] < 0).all()


def test_outcomes_are_the_planned_competing_risks(games: dict[int, tuple[GameEpisodes, dict[str, pd.DataFrame]]]) -> None:
    allowed = {*RISKS, CENSORED}
    for result, _ in games.values():
        episodes = result.episodes
        for definition in DEFINITIONS:
            risk = episodes[f"{definition.prefix}risk"]
            decided = episodes[f"{definition.prefix}decided_before_catch"]
            end = episodes[f"{definition.prefix}end_frame"]
            assert set(risk) <= allowed
            assert episodes.loc[risk == CENSORED, f"{definition.prefix}censor_reason"].notna().all()
            assert (end[~decided] > episodes.loc[~decided, "catch_frame"]).all()
            assert (end[decided] <= episodes.loc[decided, "catch_frame"]).all()
        assert (episodes["action_end_frame"] >= episodes["end_frame"]).all()
        assert (episodes["commit_end_frame"] <= episodes["end_frame"]).all()
        assert "no_recorded_decision" not in set(episodes["censor_reason"].dropna())


def test_panel_is_on_keyframes_with_lagged_covariates_and_one_event_per_episode(
    games: dict[int, tuple[GameEpisodes, dict[str, pd.DataFrame]]], game_ids: list[int]
) -> None:
    for game_id in game_ids:
        result, _ = games[game_id]
        smoothed = load_smoothed_tracking(GamePaths(CACHE_DIR, game_id))
        spacing = smoothed.frame_rate / smoothed.source_rate_hz
        panel = result.panel
        knots = panel.drop_duplicates(["episode_id", "knot"]).sort_values(["episode_id", "knot"])
        assert np.allclose(knots.groupby("episode_id")["knot_frame"].diff().dropna(), spacing)
        assert np.allclose(knots["knot_frame"] - knots["interval_start_frame"], spacing)
        assert (panel["covariate_frame"] == np.floor(panel["interval_start_frame"])).all()
        assert (panel["covariate_frame"] < panel["knot_frame"]).all()
        assert (panel.groupby(["episode_id", "knot"]).size() == 5).all()
        assert (panel.groupby(["episode_id", "knot"])["assigned"].sum() <= 1).all()
        merged = knots.merge(result.episodes, on="episode_id")
        first_row = merged.groupby("episode_id").first()
        assert (
            (first_row["interval_start_frame"] <= first_row["catch_frame"]) & (first_row["catch_frame"] < first_row["knot_frame"])
        ).all()
        for definition in DEFINITIONS:
            decided = result.episodes.set_index("episode_id")[f"{definition.prefix}decided_before_catch"]
            counts = knots.groupby("episode_id")[f"{definition.name}_event"].count()
            assert (counts[decided.reindex(counts.index)] == 0).all()
            assert (counts[~decided.reindex(counts.index)] == 1).all()
            events = knots[knots[f"{definition.name}_event"].notna()]
            assert events[f"{definition.name}_at_risk"].all()
        assert np.isfinite(panel["distance_sigma"]).all()


def test_event_stamps_mark_ball_radius_crossings_not_hands(games: dict[int, tuple[GameEpisodes, dict[str, pd.DataFrame]]]) -> None:
    for result, _ in games.values():
        assert result.offsets["catch"] > 0
        assert result.offsets["incoming_pass_release"] < 0
        assert result.offsets["pass"] < 0
        assert result.offsets["drive"] < 0
        assert result.offsets["dribble"] < 0
        assert result.offsets["shot_gather"] < 0


def test_guarding_weights_are_convex_with_franks_ordering(games: dict[int, tuple[GameEpisodes, dict[str, pd.DataFrame]]]) -> None:
    for result, _ in games.values():
        weights = result.guarding
        assert np.isclose(weights["offender"] + weights["ball"] + weights["hoop"], 1.0)
        assert weights["offender"] > weights["hoop"] > weights["ball"] > 0


def test_free_throws_end_on_a_chance_of_their_own_team(games: dict[int, tuple[GameEpisodes, dict[str, pd.DataFrame]]]) -> None:
    for _, events in games.values():
        attributed = attribute_free_throws(events["free_throws"], events["chances"])
        teams = attributed["chanceId"].map(events["chances"].set_index("id")["offTeamId"])
        assert (teams == attributed["offTeamId"]).all()


def test_team_points_from_shots_and_free_throws_close_with_chances(games: dict[int, tuple[GameEpisodes, dict[str, pd.DataFrame]]]) -> None:
    for _, events in games.values():
        chances = events["chances"]
        for team, points in chances.groupby("offTeamId")["ptsScored"].sum().items():
            assert team_points(events["shots"], events["free_throws"], int(team)) == int(points)


def test_regions_are_learnable_from_event_positions(game_ids: list[int]) -> None:
    parts = []
    for game_id in game_ids:
        points = labelled_points(load_events(GamePaths(CACHE_DIR, game_id)))
        parts.append(points.assign(game=game_id))
    points = pd.concat(parts, ignore_index=True)
    accuracy = leave_one_group_out_accuracy(points, points["game"])
    majority = points["region"].value_counts(normalize=True).iloc[0]
    assert (accuracy > majority).all()
