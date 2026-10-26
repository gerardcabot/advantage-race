from __future__ import annotations

import numpy as np
import pandas as pd

from advantage_race.episodes import GameContext
from advantage_race.orientation import Hoop
from advantage_race.smoothing import SMOOTHED_COLUMNS

FRAME_RATE = 25.0
OFFENSE = 10
DEFENSE = 20
RECEIVER = 101
PASSER = 102
DEFENDERS = [201, 202, 203, 204, 205]
TEAMMATES = [103, 104, 105]
LAST_FRAME = 200
DEPARTURE = 47
ARRIVAL = 60
ROLLAND_CATCH = 59
PASS_STAMP = 50
CATCH_STAMP = 57
GATHER_FRAME = 80
SHOT_FRAME = 90
HOLD_HEIGHT = 4.0
GATHER_RISE_FT_PER_FRAME = 0.5
RECEIVER_XY = (-20.0, 10.0)
PASSER_XY = (-20.0, -10.0)
CLOSING_DEFENDER_START = (-30.0, 10.0)
CLOSING_SPEED_FT_PER_FRAME = 0.1
STATIC_DEFENDERS = {202: (-35.0, -10.0), 203: (-30.0, 0.0), 204: (-38.0, 5.0), 205: (-25.0, -15.0)}
STATIC_TEAMMATES = {103: (-10.0, 15.0), 104: (-35.0, -20.0), 105: (-15.0, 0.0)}
PRED_ERROR = 0.5
SIGMA = 0.25


def _player_rows(player_id: int, team: int, positions: np.ndarray) -> pd.DataFrame:
    frames = np.arange(len(positions))
    velocity = np.gradient(positions, 1.0 / FRAME_RATE, axis=0)
    speed = np.hypot(velocity[:, 0], velocity[:, 1])
    return pd.DataFrame(
        {
            "frameIdx": frames,
            "period": 1,
            "teamId": team,
            "playerId": player_id,
            "run": 1,
            "segment": player_id,
            "x": positions[:, 0],
            "y": positions[:, 1],
            "vx": velocity[:, 0],
            "vy": velocity[:, 1],
            "speed": speed,
            "accel": np.gradient(speed, 1.0 / FRAME_RATE),
            "x_raw": positions[:, 0],
            "y_raw": positions[:, 1],
            "speed_delivered": speed,
            "isDetected": True,
            "predError": PRED_ERROR,
            "sigma": SIGMA,
            "detection_transition": False,
            "glitch": False,
            "smoothed": True,
        }
    )[SMOOTHED_COLUMNS]


def _static(xy: tuple[float, float]) -> np.ndarray:
    return np.tile(np.array(xy, dtype=float), (LAST_FRAME + 1, 1))


def closing_defender() -> np.ndarray:
    positions = _static(CLOSING_DEFENDER_START)
    frames = np.arange(LAST_FRAME + 1)
    moving = np.clip(frames - CATCH_STAMP, 0, None) * CLOSING_SPEED_FT_PER_FRAME
    positions[:, 0] = np.minimum(CLOSING_DEFENDER_START[0] + moving, RECEIVER_XY[0] - 3.0)
    return positions


def ball_track() -> np.ndarray:
    frames = np.arange(LAST_FRAME + 1, dtype=float)
    start = np.array(PASSER_XY)
    end = np.array(RECEIVER_XY)
    share = np.clip((frames - DEPARTURE) / (ARRIVAL - DEPARTURE), 0.0, 1.0)[:, None]
    return start + share * (end - start)


def synthetic_players() -> pd.DataFrame:
    parts = [
        _player_rows(RECEIVER, OFFENSE, _static(RECEIVER_XY)),
        _player_rows(PASSER, OFFENSE, _static(PASSER_XY)),
        _player_rows(DEFENDERS[0], DEFENSE, closing_defender()),
    ]
    parts += [_player_rows(pid, DEFENSE, _static(xy)) for pid, xy in STATIC_DEFENDERS.items()]
    parts += [_player_rows(pid, OFFENSE, _static(xy)) for pid, xy in STATIC_TEAMMATES.items()]
    return pd.concat(parts, ignore_index=True)


def ball_height() -> np.ndarray:
    frames = np.arange(LAST_FRAME + 1, dtype=float)
    return HOLD_HEIGHT + GATHER_RISE_FT_PER_FRAME * np.clip(frames - GATHER_FRAME, 0, None)


def synthetic_frames() -> pd.DataFrame:
    ball = ball_track()
    frames = np.arange(LAST_FRAME + 1)
    return pd.DataFrame(
        {
            "frameIdx": frames,
            "wallClock": frames * 40,
            "period": 1,
            "gameClock": 600.0 - frames / FRAME_RATE,
            "shotClock": 24.0 - frames / FRAME_RATE,
            "gameClockStopped": False,
            "ball_x": ball[:, 0],
            "ball_y": ball[:, 1],
            "ball_z": ball_height(),
            "ball_speed": 0.0,
            "ball_isDetected": 0.0,
            "ball_predError": 1.0,
            "n_home": 5,
            "n_away": 5,
        }
    )


def synthetic_events() -> dict[str, pd.DataFrame]:
    touches = pd.DataFrame(
        [
            {
                "id": "t-passer",
                "startFrame": 10,
                "endFrame": PASS_STAMP,
                "playerId": PASSER,
                "defenderId": 202,
                "offTeamId": OFFENSE,
                "defTeamId": DEFENSE,
                "chanceId": "c1",
                "possessionId": "p1",
                "period": 1,
                "outcomes": ["PASS"],
                "location": list(PASSER_XY),
                "touchTime": 1.6,
                "numDribbles": 0,
                "shotClock": 23.0,
            },
            {
                "id": "t-receiver",
                "startFrame": CATCH_STAMP,
                "endFrame": SHOT_FRAME,
                "playerId": RECEIVER,
                "defenderId": DEFENDERS[0],
                "offTeamId": OFFENSE,
                "defTeamId": DEFENSE,
                "chanceId": "c1",
                "possessionId": "p1",
                "period": 1,
                "outcomes": ["FGM"],
                "location": list(RECEIVER_XY),
                "touchTime": 1.32,
                "numDribbles": 0,
                "shotClock": None,
            },
        ]
    )
    passes = pd.DataFrame(
        [
            {
                "id": "pass-1",
                "startFrame": PASS_STAMP,
                "endFrame": CATCH_STAMP,
                "receiverId": RECEIVER,
                "passerId": PASSER,
                "touchId": "t-passer",
                "distance": 20.0,
                "inbounds": False,
                "backcourt": False,
                "complete": True,
                "turnover": False,
                "chanceId": "c1",
                "possessionId": "p1",
                "offTeamId": OFFENSE,
                "passerLoc": list(PASSER_XY),
                "passerRegion": "right wing two",
                "receiverLoc": list(RECEIVER_XY),
                "receiverRegion": "left wing two",
            }
        ]
    )
    shots = pd.DataFrame(
        [
            {
                "id": "shot-1",
                "touchId": "t-receiver",
                "startFrame": SHOT_FRAME,
                "shooterId": RECEIVER,
                "offTeamId": OFFENSE,
                "chanceId": "c1",
                "possessionId": "p1",
                "outcome": True,
                "three": False,
                "fouled": False,
                "shotQuality": 55.0,
            }
        ]
    )
    free_throws = pd.DataFrame([{"id": "ft-0", "chanceId": "c0", "possessionId": "p0", "frame": 5, "offTeamId": DEFENSE, "outcome": True}])
    matchups = pd.DataFrame(
        [{"defPlayerId": DEFENDERS[0], "offPlayerId": RECEIVER, "startFrame": 0, "endFrame": LAST_FRAME, "chanceId": "c1", "period": 1}]
        + [{"defPlayerId": 202, "offPlayerId": PASSER, "startFrame": 0, "endFrame": LAST_FRAME, "chanceId": "c1", "period": 1}]
        + [{"defPlayerId": 203, "offPlayerId": 105, "startFrame": 0, "endFrame": LAST_FRAME, "chanceId": "c1", "period": 1}]
    )
    chances = pd.DataFrame(
        [
            {"id": "c0", "possessionId": "p0", "offTeamId": DEFENSE, "period": 1, "startFrame": 0, "endFrame": 5},
            {"id": "c1", "possessionId": "p1", "offTeamId": OFFENSE, "period": 1, "startFrame": 6, "endFrame": LAST_FRAME},
        ]
    )
    empty = pd.DataFrame()
    return {
        "chances": chances,
        "touches": touches,
        "passes": passes,
        "shots": shots,
        "free_throws": free_throws,
        "matchups": matchups,
        "turnovers": pd.DataFrame(columns=["id", "touchId", "frame", "chanceId", "offTeamId"]),
        "fouls": empty,
        "dribbles": empty,
        "drives": empty,
        "isolations": empty,
        "posts": empty,
        "closeouts": empty,
        "picks": empty,
        "handoffs": empty,
        "off_ball_screens": empty,
    }


def synthetic_context() -> GameContext:
    runs = pd.DataFrame(
        [
            {
                "run": 1,
                "first_frame": 0,
                "last_frame": LAST_FRAME,
                "period_frames": 5,
                "knot_offsets": [0.0, 2.5],
                "knot_rate_hz": 10.0,
                "detected": True,
            }
        ]
    )
    directions = pd.DataFrame(
        [
            {"period": 1, "teamId": OFFENSE, "flip": False, "n_shots": 1, "agreement": 1.0, "source": "shots"},
            {"period": 1, "teamId": DEFENSE, "flip": True, "n_shots": 1, "agreement": 1.0, "source": "shots"},
        ]
    )
    return GameContext(
        game_id=1,
        events=synthetic_events(),
        frames=synthetic_frames(),
        players=synthetic_players(),
        runs=runs,
        frame_rate=FRAME_RATE,
        directions=directions,
        hoop=Hoop(-40.75, 0.0, 0.0, 1),
        home_team_id=OFFENSE,
    )
