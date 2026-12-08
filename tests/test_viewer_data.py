from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import advantage_race.viewer_data as viewer_data
from advantage_race.closing_data import trajectories
from advantage_race.episodes import build_game_episodes
from advantage_race.race_data import person_period
from advantage_race.viewer_data import (
    clock_label,
    decision_label,
    episode_table,
    filter_episodes,
    frame_window,
    game_ready,
    gap_rows,
    load_matches,
    parse_matches,
    player_names,
    prepare_environment,
    prepare_game,
    stage_of,
    team_names,
)
from tests.episode_fixtures import DEFENSE, OFFENSE, PASSER, RECEIVER, synthetic_context

MATCHES = [
    {"id": 2, "date_time": "2025-11-02T18:00:00Z", "home_team": {"id": 1, "name": "Home B"}, "away_team": {"id": 3, "name": "Away B"}},
    {
        "id": 1,
        "date_time": "2025-10-01T18:00:00Z",
        "home_team": {"id": 1, "name": "Home A"},
        "away_team": {"id": 2, "name": "Away A"},
        "home_score": 80,
        "away_score": 75,
    },
]
GAME_DATA = {
    "homeTeam": {
        "teamId": OFFENSE,
        "teamName": "Offense",
        "players": [{"playerId": RECEIVER, "firstName": "Rita", "lastName": "Receiver", "jersey": "7"}],
    },
    "awayTeam": {
        "teamId": DEFENSE,
        "teamName": "Defense",
        "players": [{"playerId": 201, "firstName": "Dan", "lastName": "Defender", "jersey": "3"}],
    },
}


class CountingTransport:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.reads = 0

    def read_bytes(self, url: str) -> bytes:
        self.reads += 1
        return self.payload

    def download(self, url: str, destination: Path) -> None:
        raise AssertionError("no download expected")


def test_matches_are_sorted_by_date_and_labelled_with_the_score() -> None:
    matches = parse_matches(json.dumps(MATCHES).encode())
    assert [match.game_id for match in matches] == [1, 2]
    assert matches[0].label == "2025-10-01 Home A vs Away A 80-75"
    assert matches[1].label == "2025-11-02 Home B vs Away B"


def test_match_list_is_downloaded_once_and_then_read_from_the_cache(tmp_path: Path) -> None:
    transport = CountingTransport(json.dumps(MATCHES).encode())
    first = load_matches(tmp_path, transport)
    second = load_matches(tmp_path, transport)
    assert first == second and transport.reads == 1


def test_a_corrupt_cached_match_list_is_downloaded_again(tmp_path: Path) -> None:
    viewer_data.matches_path(tmp_path).parent.mkdir(parents=True)
    viewer_data.matches_path(tmp_path).write_text("not json")
    transport = CountingTransport(json.dumps(MATCHES).encode())
    assert len(load_matches(tmp_path, transport)) == 2 and transport.reads == 1


def test_labels_for_decisions_clocks_and_people() -> None:
    assert decision_label("other", "turnover") == "other (turnover)"
    assert decision_label("pass", "handoff") == "pass (handoff)"
    assert decision_label("shoot", "shot") == "shoot"
    assert decision_label("drive", "drive") == "drive"
    assert decision_label(np.nan, "pass") == "unknown"
    assert clock_label(2, 125.9) == "P2 2:05"
    assert clock_label(1, float("nan")) == "P1"
    assert player_names(GAME_DATA)[RECEIVER] == "#7 Rita Receiver"
    assert team_names(GAME_DATA) == {OFFENSE: "Offense", DEFENSE: "Defense"}


@pytest.fixture(scope="module")
def synthetic_episodes() -> tuple[pd.DataFrame, pd.DataFrame]:
    result = build_game_episodes(synthetic_context())
    return result.episodes, result.panel


def test_episode_table_names_people_and_decisions(synthetic_episodes: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    episodes, _ = synthetic_episodes
    table = episode_table(episodes, player_names(GAME_DATA), team_names(GAME_DATA))
    assert len(table) == len(episodes)
    row = table.iloc[0]
    assert row["receiver"] == "#7 Rita Receiver"
    assert row["passer"] == str(PASSER)
    assert row["offense"] == "Offense"
    assert row["decision"] == decision_label(episodes["risk"].iloc[0], episodes["end_type"].iloc[0])
    assert row["label"].startswith(row["clock"]) and row["decision"] in row["label"]


def test_gap_rows_follow_the_step_4_trajectories_and_the_step_5_rows(synthetic_episodes: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    episodes, panel = synthetic_episodes
    gaps = gap_rows(episodes, panel)
    expected = trajectories(episodes, panel)
    np.testing.assert_allclose(gaps["gap"], expected["gap"])
    np.testing.assert_allclose(gaps["time_s"], expected["time_s"])
    race_rows = person_period(episodes, panel)
    assert gaps[["episode_id", "row"]].equals(race_rows[["episode_id", "row"]])
    assert {"assigned_gap", "assigned_sigma", "sigma", "defenderId"} <= set(gaps.columns)


def test_filters_combine_team_receiver_decision_and_risk_set() -> None:
    table = pd.DataFrame(
        {
            "offense": ["A", "A", "B"],
            "receiver": ["x", "y", "x"],
            "risk": ["pass", "shoot", "pass"],
            "decided_before_catch": [False, True, False],
        }
    )
    assert len(filter_episodes(table)) == 3
    assert filter_episodes(table, offense="A")["receiver"].tolist() == ["x", "y"]
    assert filter_episodes(table, receiver="x", decisions=["pass"])["offense"].tolist() == ["A", "B"]
    assert filter_episodes(table, offense="A", at_risk_only=True)["receiver"].tolist() == ["x"]


def test_frame_window_runs_from_the_pass_release_to_the_decision_with_padding() -> None:
    episode = {"catch_frame": 100.0, "pass_release_frame": 90.0, "end_frame": 150.0}
    assert frame_window(episode, 25.0, 1.0) == (65, 175)
    assert frame_window({**episode, "pass_release_frame": np.nan, "end_frame": np.nan}, 25.0, 0.0) == (100, 100)


def test_preparation_reports_its_stages_in_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(viewer_data, "acquire_games", lambda ids, cache, transport: calls.append(f"acquire {ids}"))
    monkeypatch.setattr(viewer_data, "load_player_aliases", lambda paths: {})
    monkeypatch.setattr(viewer_data, "load_game_data", lambda paths, aliases: {})
    monkeypatch.setattr(viewer_data, "load_game_episodes", lambda paths, game_data, aliases: calls.append("episodes"))
    stages: list[str] = []
    prepare_game(tmp_path, 5, CountingTransport(b""), stages.append)
    assert stages == ["download", "build", "done"]
    assert calls == ["acquire [5]", "episodes"]


def test_a_game_without_its_files_is_not_ready(tmp_path: Path) -> None:
    assert not game_ready(tmp_path, 5)


def test_stage_lines_and_subprocess_environment() -> None:
    assert stage_of("stage: build\n") == "build"
    assert stage_of("other output") is None
    environment = prepare_environment({"PYTHONPATH": "/elsewhere"})
    first, rest = environment["PYTHONPATH"].split(os.pathsep, 1)
    assert (Path(first) / "advantage_race").is_dir() and rest == "/elsewhere"
    assert "PYTHONPATH" in prepare_environment({})


def test_viewer_runtime_modules_do_not_import_the_samplers() -> None:
    code = (
        "import sys\n"
        "import advantage_race.viewer_data, advantage_race.viewer_results\n"
        "print(sorted(name for name in ('jax', 'numpyro', 'arviz') if name in sys.modules))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"


def requirement_name(line: str) -> str:
    return re.split(r"[<>=!~\[;@ ]", line.strip(), maxsplit=1)[0].lower()


def test_deployment_requirements_cover_the_viewer_dependencies() -> None:
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    required = {requirement_name(line) for line in (root / "viewer" / "requirements.txt").read_text().splitlines() if line.strip()}
    viewer = {requirement_name(line) for line in project["optional-dependencies"]["viewer"]}
    runtime = {"numpy", "pandas", "pyarrow", "scipy"}
    assert viewer | runtime <= required
    assert runtime <= {requirement_name(line) for line in project["dependencies"]}
