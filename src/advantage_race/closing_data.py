from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from advantage_race.episodes import CENSORED, PRECEDING_FAMILIES

CLOSEST = "closest"
ASSIGNED_AT_CATCH = "assigned_at_catch"
FRANKS = "franks"
GAP_DEFINITIONS = (CLOSEST, ASSIGNED_AT_CATCH, FRANKS)
NO_PRECEDING_ACTION = "none"
TIME_DECIMALS = 6
CONTINUOUS_COVARIATES = ("log_pass_flight_s", "pass_distance_tracking", "pass_ball_z_max", "approach_speed_at_catch")
BINARY_COVARIATES = ("pass_inbounds", "passer_drove")
COVARIATES = (*CONTINUOUS_COVARIATES, *BINARY_COVARIATES)
REDUCED_VELOCITY_COVARIATES = ("approach_speed_at_catch",)
TRAJECTORY_COLUMNS = (
    "episode_id",
    "game_id",
    "row",
    "time_s",
    "gap",
    "sigma",
    "defenderId",
    "approach_speed",
    "event",
    "at_risk",
    "dead_ball_censored",
)


class ClosingDataError(ValueError):
    pass


@dataclass(frozen=True)
class Standardisation:
    means: dict[str, float]
    scales: dict[str, float]

    def apply(self, frame: pd.DataFrame) -> np.ndarray:
        columns = []
        for name in COVARIATES:
            values = frame[name].astype(float)
            if name in self.scales:
                values = (values - self.means[name]) / self.scales[name]
            columns.append(values.fillna(0.0).to_numpy(dtype=float))
        return np.column_stack(columns) if columns else np.zeros((len(frame), 0))


@dataclass(frozen=True)
class ClosingArrays:
    gap: np.ndarray
    sigma: np.ndarray
    observed: np.ndarray
    at_risk: np.ndarray
    event: np.ndarray
    step_s: float
    covariates: np.ndarray
    approach_speed: np.ndarray
    game: np.ndarray
    zone: np.ndarray
    preceding: np.ndarray
    receiver: np.ndarray
    defender: np.ndarray
    levels: dict[str, tuple[object, ...]] = field(default_factory=dict)

    @property
    def n_episodes(self) -> int:
        return int(self.gap.shape[0])

    @property
    def n_rows(self) -> int:
        return int(self.gap.shape[1])

    @property
    def time_s(self) -> np.ndarray:
        return self.step_s * np.arange(self.n_rows)


def _gap_rows(panel: pd.DataFrame, episodes: pd.DataFrame, gap: str) -> pd.DataFrame:
    if gap == CLOSEST:
        return panel[panel["closest"].eq(True)]
    if gap == ASSIGNED_AT_CATCH:
        assigned = episodes.set_index("episode_id")["assigned_defenderId"]
        return panel[panel["defenderId"].to_numpy() == panel["episode_id"].map(assigned).to_numpy()]
    if gap == FRANKS:
        guards = panel[panel["franks_guard"].eq(1)]
        return guards.sort_values("franks_residual").drop_duplicates(["episode_id", "knot"])
    raise ClosingDataError(f"unknown gap definition {gap!r}; expected one of {GAP_DEFINITIONS}")


def trajectories(episodes: pd.DataFrame, panel: pd.DataFrame, gap: str = CLOSEST, definition_prefix: str = "") -> pd.DataFrame:
    at_risk_column = f"{definition_prefix or 'primary_'}at_risk"
    event_column = f"{definition_prefix or 'primary_'}event"
    knots = panel.drop_duplicates(["episode_id", "knot"])
    knots = knots[knots[at_risk_column].eq(True)][["episode_id", "knot", "t_start", event_column, "game_clock_stopped"]]
    chosen = _gap_rows(panel, episodes, gap)[["episode_id", "knot", "distance", "distance_sigma", "defenderId", "approach_speed"]]
    rows = live_ball_rows(knots.merge(chosen, on=["episode_id", "knot"], how="left").sort_values(["episode_id", "knot"]), event_column)
    first = rows.groupby("episode_id")["t_start"].transform("min")
    games = episodes.set_index("episode_id")["gameId"]
    return pd.DataFrame(
        {
            "episode_id": rows["episode_id"].to_numpy(),
            "game_id": rows["episode_id"].map(games).to_numpy(),
            "row": rows.groupby("episode_id").cumcount().to_numpy(),
            "time_s": (rows["t_start"] - first).to_numpy(dtype=float),
            "gap": rows["distance"].to_numpy(dtype=float),
            "sigma": rows["distance_sigma"].to_numpy(dtype=float),
            "defenderId": rows["defenderId"].to_numpy(),
            "approach_speed": rows["approach_speed"].to_numpy(dtype=float),
            "event": (rows[event_column].notna() & rows[event_column].ne(CENSORED)).to_numpy(),
            "at_risk": True,
            "dead_ball_censored": rows["dead_ball_censored"].to_numpy(dtype=bool),
        }
    )


def live_ball_rows(rows: pd.DataFrame, event_column: str) -> pd.DataFrame:
    stopped = rows["game_clock_stopped"].astype(bool)
    has_run = (~stopped).groupby(rows["episode_id"]).cummax()
    dead = (stopped & has_run).groupby(rows["episode_id"]).cummax()
    live = rows[~dead].copy()
    cut = dead.groupby(rows["episode_id"]).any()
    last = live.groupby("episode_id")["knot"].transform("max").eq(live["knot"])
    censored = last & live["episode_id"].map(cut)
    live.loc[censored, event_column] = CENSORED
    return live.assign(dead_ball_censored=live["episode_id"].map(cut).to_numpy())


def preceding_action(episodes: pd.DataFrame) -> pd.Series:
    elapsed = pd.DataFrame({family: episodes[f"{family}_seconds_before"].astype(float) for family in PRECEDING_FAMILIES})
    families = np.array(list(PRECEDING_FAMILIES), dtype=object)
    values = elapsed.to_numpy(dtype=float)
    any_action = np.isfinite(values).any(axis=1)
    latest = families[np.argmin(np.where(np.isfinite(values), values, np.inf), axis=1)]
    return pd.Series(np.where(any_action, latest, NO_PRECEDING_ACTION), index=episodes.index, dtype=object).astype(str)


def episode_table(episodes: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    first = rows[rows["row"].eq(0)].set_index("episode_id")
    modelled = episodes[episodes["episode_id"].isin(first.index)].copy()
    modelled = modelled.set_index("episode_id").loc[first.index].reset_index()
    flight = modelled["pass_flight_s"].astype(float)
    return pd.DataFrame(
        {
            "episode_id": modelled["episode_id"].to_numpy(),
            "game_id": modelled["gameId"].to_numpy(),
            "receiverId": modelled["receiverId"].to_numpy(),
            "defenderId": first["defenderId"].to_numpy(),
            "zone": modelled["catch_region"].astype(str).to_numpy(),
            "preceding_action": preceding_action(modelled).to_numpy(),
            "log_pass_flight_s": np.log(flight.where(flight > 0)).to_numpy(),
            "pass_distance_tracking": modelled["pass_distance_tracking"].astype(float).to_numpy(),
            "pass_ball_z_max": modelled["pass_ball_z_max"].astype(float).to_numpy(),
            "approach_speed_at_catch": first["approach_speed"].to_numpy(dtype=float),
            "pass_inbounds": modelled["pass_inbounds"].astype(float).to_numpy(),
            "passer_drove": modelled["passer_drove"].astype(float).to_numpy(),
            "first_gap": first["gap"].to_numpy(dtype=float),
            "risk": modelled["risk"].to_numpy(),
            "n_rows": rows.groupby("episode_id").size().loc[first.index].to_numpy(),
        }
    )


def fit_standardisation(table: pd.DataFrame) -> Standardisation:
    means = {name: float(table[name].mean()) for name in CONTINUOUS_COVARIATES}
    scales = {name: float(table[name].std()) for name in CONTINUOUS_COVARIATES}
    return Standardisation(means, scales)


def _codes(values: pd.Series, levels: Sequence[object]) -> np.ndarray:
    index = {level: position for position, level in enumerate(levels)}
    missing = len(levels) + 1
    return np.array([missing if pd.isna(value) else index.get(value, len(levels)) for value in values], dtype=np.int32)


def to_arrays(
    table: pd.DataFrame,
    rows: pd.DataFrame,
    standardisation: Standardisation,
    levels: dict[str, tuple[object, ...]] | None = None,
) -> ClosingArrays:
    order = {episode: position for position, episode in enumerate(table["episode_id"])}
    rows = rows[rows["episode_id"].isin(order)]
    n_rows = int(rows["row"].max()) + 1
    shape = (len(table), n_rows)
    gap = np.zeros(shape)
    sigma = np.ones(shape)
    observed = np.zeros(shape, dtype=bool)
    at_risk = np.zeros(shape, dtype=bool)
    event = np.zeros(shape, dtype=bool)
    episode_index = rows["episode_id"].map(order).to_numpy()
    row_index = rows["row"].to_numpy()
    measured = np.isfinite(rows["gap"].to_numpy(dtype=float)) & np.isfinite(rows["sigma"].to_numpy(dtype=float))
    gap[episode_index[measured], row_index[measured]] = rows["gap"].to_numpy(dtype=float)[measured]
    sigma[episode_index[measured], row_index[measured]] = rows["sigma"].to_numpy(dtype=float)[measured]
    observed[episode_index, row_index] = measured
    at_risk[episode_index, row_index] = True
    event[episode_index, row_index] = rows["event"].to_numpy(dtype=bool)
    steps = np.unique(np.round(rows.groupby("episode_id")["time_s"].diff().dropna().to_numpy(dtype=float), TIME_DECIMALS))
    if len(steps) != 1:
        raise ClosingDataError(f"trajectory rows are not evenly spaced: {steps}")
    chosen = levels or {
        "game": tuple(sorted(table["game_id"].unique())),
        "zone": tuple(sorted(table["zone"].unique())),
        "preceding": tuple(sorted(table["preceding_action"].unique())),
        "receiver": tuple(sorted(table["receiverId"].unique())),
        "defender": tuple(sorted(table["defenderId"].dropna().unique())),
    }
    return ClosingArrays(
        gap=gap,
        sigma=sigma,
        observed=observed,
        at_risk=at_risk,
        event=event,
        step_s=float(steps[0]),
        covariates=standardisation.apply(table),
        approach_speed=table["approach_speed_at_catch"].to_numpy(dtype=float),
        game=_codes(table["game_id"], chosen["game"]),
        zone=_codes(table["zone"], chosen["zone"]),
        preceding=_codes(table["preceding_action"], chosen["preceding"]),
        receiver=_codes(table["receiverId"], chosen["receiver"]),
        defender=_codes(table["defenderId"], chosen["defender"]),
        levels=chosen,
    )


def gap_definition_evidence(episodes: pd.DataFrame, panel: pd.DataFrame) -> dict[str, float]:
    at_risk = panel[panel["primary_at_risk"].eq(True)]
    knots = at_risk.drop_duplicates(["episode_id", "knot"])
    evidence: dict[str, float] = {}
    for gap in GAP_DEFINITIONS:
        evidence[f"{gap}_knot_coverage"] = len(_gap_rows(at_risk, episodes, gap)) / len(knots)
    closest = at_risk[at_risk["closest"].eq(True)].sort_values(["episode_id", "knot"])
    first = closest.groupby("episode_id")["defenderId"].first()
    last = closest.groupby("episode_id")["defenderId"].last()
    assigned = episodes.set_index("episode_id")["assigned_defenderId"].reindex(last.index)
    evidence["closest_identity_unchanged_share"] = float((first == last).mean())
    evidence["closest_at_end_is_assigned_at_catch_share"] = float((last == assigned).mean())
    evidence["assigned_at_catch_missing_share"] = float(assigned.isna().mean())
    pairs = at_risk.sort_values("distance").groupby(["episode_id", "knot"]).head(2)
    two = pairs.groupby(["episode_id", "knot"]).agg(
        near=("distance", "min"),
        second=("distance", "max"),
        spread=("distance_sigma", lambda values: float(np.sqrt(np.square(values).sum()))),
    )
    evidence["second_closest_within_two_sigma_share"] = float(((two["second"] - two["near"]) < 2 * two["spread"]).mean())
    return evidence


def pattern_mixture_table(rows: pd.DataFrame, n_strata: int) -> pd.DataFrame:
    lengths = rows.groupby("episode_id")["row"].max() + 1
    strata = pd.qcut(lengths, n_strata, duplicates="drop")
    first = rows[rows["row"].eq(0)].set_index("episode_id")["gap"]
    change = rows.assign(change=rows["gap"] - rows["episode_id"].map(first), stratum=rows["episode_id"].map(strata))
    return change.pivot_table(index="time_s", columns="stratum", values="change", aggfunc="mean", observed=True)


def naive_pooled_curve(rows: pd.DataFrame) -> pd.Series:
    first = rows[rows["row"].eq(0)].set_index("episode_id")["gap"]
    change = rows["gap"] - rows["episode_id"].map(first)
    return change.groupby(rows["time_s"].round(TIME_DECIMALS)).mean()
