from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

HOME_TEAM = 10
AWAY_TEAM = 20
HOME_PLAYERS = [101, 102]
AWAY_PLAYERS = [201, 202]
GAME_ID = 999


def make_player(player_id: int, x: float, y: float, detected: int = 1) -> dict[str, object]:
    return {
        "xyz": [x, y, 0.0],
        "speed": 1.0,
        "jersey": str(player_id),
        "playerId": player_id,
        "isDetected": detected,
        "predError": 0.5,
    }


def make_frame(frame_idx: int, period: int, home_xy: list[tuple[float, float]], away_xy: list[tuple[float, float]]) -> dict[str, object]:
    live = bool(home_xy)
    return {
        "frameIdx": frame_idx,
        "wallClock": frame_idx * 40,
        "gameClock": 600.0,
        "gameClockStopped": not live,
        "period": period,
        "shotClock": 24.0 if live else None,
        "homePlayers": [make_player(pid, *xy) for pid, xy in zip(HOME_PLAYERS, home_xy, strict=False)],
        "awayPlayers": [make_player(pid, *xy) for pid, xy in zip(AWAY_PLAYERS, away_xy, strict=False)],
        "ball": {"xyz": [home_xy[0][0], home_xy[0][1], 5.0], "speed": 2.0, "isDetected": 0.0, "predError": 1.0} if live else {},
    }


def game_data() -> dict[str, object]:
    return {
        "gameId": GAME_ID,
        "homeTeam": {"teamId": HOME_TEAM, "teamName": "H", "players": []},
        "awayTeam": {"teamId": AWAY_TEAM, "teamName": "A", "players": []},
    }


def frames_for_two_periods() -> list[dict[str, object]]:
    frames = [make_frame(0, 1, [], [])]
    frames.append(make_frame(10, 1, [(-30.0, 5.0), (-20.0, 0.0)], [(-35.0, 6.0), (-10.0, 3.0)]))
    frames.append(make_frame(20, 1, [(-25.0, -8.0), (-20.0, 0.0)], [(-35.0, 6.0), (-10.0, 3.0)]))
    frames.append(make_frame(30, 1, [(30.0, 4.0), (20.0, 0.0)], [(35.0, 6.0), (10.0, 3.0)]))
    frames.append(make_frame(40, 2, [(30.0, 5.0), (20.0, 0.0)], [(35.0, 6.0), (10.0, 3.0)]))
    frames.append(make_frame(50, 2, [(33.0, -2.0), (20.0, 0.0)], [(35.0, 6.0), (10.0, 3.0)]))
    return frames


ALIAS_TABLE = "player_id,player_name,canonical_player_id,canonical_player_name,acb_player_id\n101,A,101,A,1\n999101,A,101,A,1\n"


def shot_record(
    shot_id: str, period: int, frame: int, shooter: int, team: int, location: list[float] | None, distance: float | None
) -> dict[str, object]:
    return {
        "shotType": "jumper",
        "three": False,
        "id": shot_id,
        "period": period,
        "startFrame": frame,
        "shooterId": shooter,
        "offTeamId": team,
        "location": location,
        "distance": distance,
    }


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-integration",
        action="store_true",
        default=False,
        help="fail instead of skipping when the verified SkillCorner data is missing from the cache",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-integration"):
        return
    skip = pytest.mark.skip(reason="heavy synthetic simulation test; pass --run-integration to run it")
    for item in items:
        if "heavy" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def synthetic_frames() -> list[dict[str, object]]:
    return frames_for_two_periods()


@pytest.fixture
def synthetic_shots() -> pd.DataFrame:
    return pd.DataFrame(
        [
            shot_record("a", 1, 10, 101, HOME_TEAM, [-30.0, 5.0], 11.0),
            shot_record("b", 1, 20, 101, HOME_TEAM, [-25.0, -8.0], 16.0),
            shot_record("c", 1, 30, 201, AWAY_TEAM, [-35.0, -6.0], 6.0),
            shot_record("d", 2, 40, 101, HOME_TEAM, [-30.0, -5.0], 11.0),
            shot_record("e", 2, 50, 101, HOME_TEAM, None, None),
        ]
    )


def write_jsonl_gz(path: Path, frames: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as handle:
        for frame in frames:
            handle.write(json.dumps(frame) + "\n")


def write_aliases(cache_dir: Path, text: str = ALIAS_TABLE) -> None:
    (cache_dir / "raw").mkdir(parents=True, exist_ok=True)
    (cache_dir / "raw" / "player_id_aliases.csv").write_text(text)


def pointer_text(content: bytes) -> str:
    digest = hashlib.sha256(content).hexdigest()
    return f"version https://git-lfs.github.com/spec/v1\noid sha256:{digest}\nsize {len(content)}\n"
