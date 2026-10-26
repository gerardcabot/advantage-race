from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

SOURCE_SHOTS = "shots"
SOURCE_OPPONENT = "opponent"
SOURCE_UNRESOLVED = "unresolved"


class DuplicateShooterFrameError(ValueError):
    pass


class MissingDirectionError(ValueError):
    pass


@dataclass(frozen=True)
class Hoop:
    x: float
    y: float
    median_abs_residual: float
    n_shots: int

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y])


LOCATION_COLUMNS = ["loc_x", "loc_y"]
SHOOTER_POSITION_COLUMNS = ["id", "period", "offTeamId", "playerId", "frameIdx", *LOCATION_COLUMNS, "raw_x", "raw_y", "predError"]


class NoLocatedShotsError(ValueError):
    pass


def with_location(shots: pd.DataFrame) -> pd.DataFrame:
    if shots.empty or "location" not in shots.columns:
        return shots.iloc[0:0].assign(**{column: pd.Series(dtype=float) for column in LOCATION_COLUMNS})
    located = shots[shots["location"].map(lambda value: isinstance(value, list))]
    coordinates = pd.DataFrame(located["location"].tolist(), index=located.index, columns=LOCATION_COLUMNS)
    return located.join(coordinates)


def estimate_hoop(shots: pd.DataFrame) -> Hoop:
    located = with_location(shots)
    if "distance" in located.columns:
        located = located.dropna(subset=["distance"])
    if located.empty or "distance" not in located.columns:
        raise NoLocatedShotsError("no shot with both location and distance to fit the hoop")
    points = located[["loc_x", "loc_y"]].to_numpy(dtype=float)
    distances = located["distance"].to_numpy(dtype=float)
    start = points.mean(axis=0)

    def residuals(hoop: np.ndarray) -> np.ndarray:
        return np.hypot(points[:, 0] - hoop[0], points[:, 1] - hoop[1]) - distances

    fit = least_squares(residuals, start)
    return Hoop(
        x=float(fit.x[0]),
        y=float(fit.x[1]),
        median_abs_residual=float(np.median(np.abs(fit.fun))),
        n_shots=len(located),
    )


SHOOTER_FRAME_KEY = ["frameIdx", "playerId"]


def shooter_positions(shots: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    located = with_location(shots)
    if located.empty:
        return pd.DataFrame(columns=SHOOTER_POSITION_COLUMNS)
    keyed = located[["id", "period", "offTeamId", "shooterId", "startFrame", "loc_x", "loc_y"]].rename(
        columns={"startFrame": "frameIdx", "shooterId": "playerId"}
    )
    repeated_shots = keyed[keyed.duplicated(SHOOTER_FRAME_KEY, keep=False)]
    if not repeated_shots.empty:
        raise DuplicateShooterFrameError(f"several located shots share a (frame, shooter): ids {sorted(repeated_shots['id'])}")
    tracked = players[["frameIdx", "playerId", "x", "y", "predError"]].rename(columns={"x": "raw_x", "y": "raw_y"})
    candidates = tracked.merge(keyed[SHOOTER_FRAME_KEY], on=SHOOTER_FRAME_KEY, how="inner")
    repeated_tracking = candidates[candidates.duplicated(SHOOTER_FRAME_KEY, keep=False)]
    if not repeated_tracking.empty:
        pairs = sorted(set(map(tuple, repeated_tracking[SHOOTER_FRAME_KEY].to_numpy().tolist())))
        raise DuplicateShooterFrameError(f"tracking has several rows for (frame, player) pairs {pairs}")
    return keyed.merge(candidates, on=SHOOTER_FRAME_KEY, how="inner", validate="one_to_one")


def _vote_margins(positions: pd.DataFrame) -> pd.Series:
    kept = np.hypot(positions["raw_x"] - positions["loc_x"], positions["raw_y"] - positions["loc_y"])
    flipped = np.hypot(-positions["raw_x"] - positions["loc_x"], -positions["raw_y"] - positions["loc_y"])
    return kept - flipped


def estimate_attacking_directions(shots: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    positions = shooter_positions(shots, players)
    positions = positions.assign(margin=_vote_margins(positions))
    rows: list[dict[str, object]] = []
    for (period, team_id), group in positions.groupby(["period", "offTeamId"]):
        total = group["margin"].sum()
        if total == 0:
            continue
        flip = bool(total > 0)
        agreement = float((np.sign(group["margin"]) == np.sign(total)).mean())
        rows.append(
            {
                "period": int(period),
                "teamId": int(team_id),
                "flip": flip,
                "n_shots": len(group),
                "agreement": agreement,
                "source": SOURCE_SHOTS,
            }
        )
    directions = pd.DataFrame(rows, columns=["period", "teamId", "flip", "n_shots", "agreement", "source"])
    return _fill_from_opponent(directions, players)


def _fill_from_opponent(directions: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    known = {(int(r.period), int(r.teamId)): bool(r.flip) for r in directions.itertuples()}
    teams_by_period = players.groupby("period")["teamId"].unique()
    extra: list[dict[str, object]] = []
    for period, teams in teams_by_period.items():
        for team in map(int, teams):
            if (int(period), team) in known:
                continue
            opponents = [int(other) for other in teams if int(other) != team]
            opponent_flip = next(
                (known[(int(period), other)] for other in opponents if (int(period), other) in known),
                None,
            )
            extra.append(
                {
                    "period": int(period),
                    "teamId": team,
                    "flip": pd.NA if opponent_flip is None else (not opponent_flip),
                    "n_shots": 0,
                    "agreement": np.nan,
                    "source": SOURCE_UNRESOLVED if opponent_flip is None else SOURCE_OPPONENT,
                }
            )
    if not extra:
        return directions
    combined = pd.concat([directions, pd.DataFrame(extra)], ignore_index=True)
    return combined.sort_values(["period", "teamId"]).reset_index(drop=True)


def possession_hoop_directions(possessions: pd.DataFrame) -> pd.DataFrame:
    votes = (
        possessions.groupby(["period", "offTeamId"])["leftHoop"]
        .agg(lambda column: bool(column.mean() > 0.5))
        .rename("left_hoop")
        .reset_index()
        .rename(columns={"offTeamId": "teamId"})
    )
    votes["flip"] = ~votes["left_hoop"]
    return votes[["period", "teamId", "flip"]]


def agreement_with_possessions(directions: pd.DataFrame, possessions: pd.DataFrame) -> float:
    documented = possession_hoop_directions(possessions)
    merged = directions.dropna(subset=["flip"]).merge(documented, on=["period", "teamId"], suffixes=("", "_possessions"))
    if merged.empty:
        return float("nan")
    return float((merged["flip"].astype(bool) == merged["flip_possessions"]).mean())


def to_offense_frame(
    table: pd.DataFrame,
    directions: pd.DataFrame,
    team_id: int,
    x_column: str = "x",
    y_column: str = "y",
) -> pd.DataFrame:
    team = directions[directions["teamId"] == team_id]
    sign_by_period = {int(row.period): (np.nan if pd.isna(row.flip) else (-1.0 if row.flip else 1.0)) for row in team.itertuples()}
    missing = sorted(set(table["period"].unique().tolist()) - set(sign_by_period))
    if missing:
        raise MissingDirectionError(f"no direction for team {team_id} in periods {missing}")
    sign = table["period"].map(sign_by_period).astype(float)
    oriented = table.copy()
    oriented[x_column] = table[x_column] * sign
    oriented[y_column] = table[y_column] * sign
    return oriented
