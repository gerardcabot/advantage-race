from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from advantage_race.orientation import Hoop, shooter_positions, with_location

DOCUMENTED_PRED_ERROR_COVERAGE = 0.90
FLIP_SIGN = {True: -1.0, False: 1.0}


@dataclass(frozen=True)
class SyncReport:
    n_shots: int
    n_located: int
    n_tracked: int
    n_unresolved: int
    median_error_ft: float
    p95_error_ft: float
    max_error_ft: float
    share_within_pred_error: float
    median_error_unoriented_ft: float

    def as_text(self) -> str:
        return (
            f"shots={self.n_shots} located={self.n_located} tracked_at_startFrame={self.n_tracked} "
            f"unresolved_direction={self.n_unresolved} "
            f"median_err={self.median_error_ft:.4f}ft p95={self.p95_error_ft:.4f}ft "
            f"max={self.max_error_ft:.4f}ft within_predError={self.share_within_pred_error:.4f} "
            f"median_err_without_orientation={self.median_error_unoriented_ft:.2f}ft"
        )


def oriented_shooter_errors(shots: pd.DataFrame, players: pd.DataFrame, directions: pd.DataFrame) -> pd.DataFrame:
    positions = shooter_positions(shots, players)
    flips = directions.rename(columns={"teamId": "offTeamId"})[["period", "offTeamId", "flip"]]
    merged = positions.merge(flips, on=["period", "offTeamId"], how="left")
    sign = merged["flip"].map(FLIP_SIGN).astype(float)
    trk_x = merged["raw_x"] * sign
    trk_y = merged["raw_y"] * sign
    return merged.assign(
        trk_x=trk_x,
        trk_y=trk_y,
        error_ft=np.hypot(trk_x - merged["loc_x"], trk_y - merged["loc_y"]),
        error_unoriented_ft=np.hypot(merged["raw_x"] - merged["loc_x"], merged["raw_y"] - merged["loc_y"]),
    )


def sync_report(shots: pd.DataFrame, players: pd.DataFrame, directions: pd.DataFrame) -> SyncReport:
    errors = oriented_shooter_errors(shots, players, directions)
    resolved = errors.dropna(subset=["error_ft"])
    return SyncReport(
        n_shots=len(shots),
        n_located=len(with_location(shots)),
        n_tracked=len(errors),
        n_unresolved=len(errors) - len(resolved),
        median_error_ft=float(resolved["error_ft"].median()),
        p95_error_ft=float(resolved["error_ft"].quantile(0.95)),
        max_error_ft=float(resolved["error_ft"].max()),
        share_within_pred_error=float((resolved["error_ft"] <= resolved["predError"]).mean()),
        median_error_unoriented_ft=float(errors["error_unoriented_ft"].median()),
    )


class MissingShotAttributeError(ValueError):
    pass


def classify_residuals(errors: pd.DataFrame, shots: pd.DataFrame, hoop: Hoop) -> pd.DataFrame:
    nonzero = errors[errors["error_ft"] > 0]
    attributes = shots[["id", "shotType", "three"]]
    merged = nonzero.merge(attributes, on="id", how="inner", validate="one_to_one")
    if len(merged) != len(nonzero) or merged["three"].isna().any():
        raise MissingShotAttributeError("non-zero sync error shots must each have a shot row with a non-missing `three` flag")
    hoop_x, hoop_y = hoop.x, hoop.y
    track_dx = merged["trk_x"] - hoop_x
    track_dy = merged["trk_y"] - hoop_y
    track_distance = np.hypot(track_dx, track_dy)
    unit_x = track_dx / track_distance
    unit_y = track_dy / track_distance
    shift_x = merged["loc_x"] - merged["trk_x"]
    shift_y = merged["loc_y"] - merged["trk_y"]
    radial = shift_x * unit_x + shift_y * unit_y
    tangential = -shift_x * unit_y + shift_y * unit_x
    return pd.DataFrame(
        {
            "id": merged["id"],
            "shotType": merged["shotType"],
            "three": merged["three"].astype(bool),
            "radial_ft": radial,
            "tangential_ft": tangential,
            "radial_share": radial**2 / (radial**2 + tangential**2),
            "tracking_distance_ft": track_distance,
            "event_distance_ft": np.hypot(merged["loc_x"] - hoop_x, merged["loc_y"] - hoop_y),
            "snapped_outward": radial > 0,
        }
    )


def residual_band(classified: pd.DataFrame) -> tuple[float, float]:
    distances = classified["event_distance_ft"]
    return float(distances.min()), float(distances.max())


def validation_failures(report: SyncReport, directions: pd.DataFrame, possession_agreement: float) -> list[str]:
    failures: list[str] = []
    if report.n_tracked != report.n_located:
        failures.append(f"{report.n_located - report.n_tracked} located shots have no tracking row at startFrame")
    if report.n_unresolved or directions["flip"].isna().any():
        failures.append("attacking direction unresolved for at least one (period, team)")
    if report.share_within_pred_error < DOCUMENTED_PRED_ERROR_COVERAGE:
        failures.append(f"share within predError {report.share_within_pred_error:.4f} below documented {DOCUMENTED_PRED_ERROR_COVERAGE}")
    if not possession_agreement == 1.0:
        failures.append(f"direction agreement with possessions.leftHoop is {possession_agreement:.3f}, expected 1.0")
    return failures
