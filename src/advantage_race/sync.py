from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from advantage_race.orientation import shooter_positions, with_location


@dataclass(frozen=True)
class SyncReport:
    n_shots: int
    n_located: int
    n_tracked: int
    median_error_ft: float
    p95_error_ft: float
    max_error_ft: float
    share_within_pred_error: float
    median_error_unoriented_ft: float

    def as_text(self) -> str:
        return (
            f"shots={self.n_shots} located={self.n_located} tracked_at_startFrame={self.n_tracked} "
            f"median_err={self.median_error_ft:.4f}ft p95={self.p95_error_ft:.4f}ft "
            f"max={self.max_error_ft:.4f}ft within_predError={self.share_within_pred_error:.4f} "
            f"median_err_without_orientation={self.median_error_unoriented_ft:.2f}ft"
        )


def oriented_shooter_errors(
    shots: pd.DataFrame, players: pd.DataFrame, directions: pd.DataFrame
) -> pd.DataFrame:
    positions = shooter_positions(shots, players)
    flips = directions.rename(columns={"teamId": "offTeamId"})[["period", "offTeamId", "flip"]]
    merged = positions.merge(flips, on=["period", "offTeamId"], how="left")
    sign = np.where(merged["flip"].fillna(False).astype(bool), -1.0, 1.0)
    oriented_x = merged["raw_x"] * sign
    oriented_y = merged["raw_y"] * sign
    return merged.assign(
        error_ft=np.hypot(oriented_x - merged["loc_x"], oriented_y - merged["loc_y"]),
        error_unoriented_ft=np.hypot(merged["raw_x"] - merged["loc_x"], merged["raw_y"] - merged["loc_y"]),
    )


def sync_report(shots: pd.DataFrame, players: pd.DataFrame, directions: pd.DataFrame) -> SyncReport:
    errors = oriented_shooter_errors(shots, players, directions)
    return SyncReport(
        n_shots=len(shots),
        n_located=len(with_location(shots)),
        n_tracked=len(errors),
        median_error_ft=float(errors["error_ft"].median()),
        p95_error_ft=float(errors["error_ft"].quantile(0.95)),
        max_error_ft=float(errors["error_ft"].max()),
        share_within_pred_error=float((errors["error_ft"] <= errors["predError"]).mean()),
        median_error_unoriented_ft=float(errors["error_unoriented_ft"].median()),
    )
