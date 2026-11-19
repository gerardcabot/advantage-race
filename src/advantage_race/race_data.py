from __future__ import annotations

import numpy as np
import pandas as pd

from advantage_race.closing_data import CLOSEST, _gap_rows, episode_table, live_ball_rows, preceding_action
from advantage_race.episodes import CENSORED, OTHER, RISKS, SHOOT, TOUCH_END

NONE = "none"
RECOVERED = "recovered"
BACKCOURT = "backcourt"
PRIMARY = ""
COMMIT = "commit_"
ACTION = "action_"
CAUSES = RISKS
FIRST_EVENT_CAUSES = (*RISKS, RECOVERED)
THRESHOLDS_FT = (3.5, 4.0, 6.0)
ANTICIPATION_LEAD_QUANTILE = 0.95
PREREGISTERED_LAG = 6
STEP_DECIMALS = 6
KNOT_COLUMNS = (
    "receiver_x",
    "receiver_y",
    "receiver_vx",
    "receiver_vy",
    "receiver_speed",
    "receiver_sigma",
    "receiver_hoopward_speed",
)
PAIR_COLUMNS = (
    "distance",
    "distance_sigma",
    "defenderId",
    "approach_speed",
    "defender_x",
    "defender_y",
    "defender_vx",
    "defender_vy",
    "defender_sigma",
)
CARRIED = ("gap", "approach_speed", "defender_part", "receiver_part", "receiver_speed", "receiver_hoopward_speed")
VARIANTS = ("primary", "touch_end_censored", "censored_as_other")


def column_names(definition: str) -> tuple[str, str]:
    prefix = definition or "primary_"
    return f"{prefix}at_risk", f"{prefix}event"


def closing_parts(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    gap = frame["distance"].to_numpy(dtype=float)
    unit_x = np.divide(
        frame["defender_x"].to_numpy(dtype=float) - frame["receiver_x"].to_numpy(dtype=float),
        gap,
        out=np.full(gap.shape, np.nan),
        where=gap > 0,
    )
    unit_y = np.divide(
        frame["defender_y"].to_numpy(dtype=float) - frame["receiver_y"].to_numpy(dtype=float),
        gap,
        out=np.full(gap.shape, np.nan),
        where=gap > 0,
    )
    defender = -(unit_x * frame["defender_vx"].to_numpy(dtype=float) + unit_y * frame["defender_vy"].to_numpy(dtype=float))
    receiver = unit_x * frame["receiver_vx"].to_numpy(dtype=float) + unit_y * frame["receiver_vy"].to_numpy(dtype=float)
    return defender, receiver


def person_period(episodes: pd.DataFrame, panel: pd.DataFrame, gap: str = CLOSEST, definition: str = PRIMARY) -> pd.DataFrame:
    at_risk_column, event_column = column_names(definition)
    knots = panel.drop_duplicates(["episode_id", "knot"])
    knots = knots[knots[at_risk_column].eq(True)][["episode_id", "knot", "t_start", event_column, "game_clock_stopped", *KNOT_COLUMNS]]
    chosen = _gap_rows(panel, episodes, gap)[["episode_id", "knot", *PAIR_COLUMNS]]
    rows = live_ball_rows(knots.merge(chosen, on=["episode_id", "knot"], how="left").sort_values(["episode_id", "knot"]), event_column)
    first = rows.groupby("episode_id")["t_start"].transform("min")
    games = episodes.set_index("episode_id")["gameId"]
    labels = rows[event_column]
    cause = np.where(labels.isna(), NONE, labels.astype(object)).astype(object)
    defender_part, receiver_part = closing_parts(rows)
    frame = pd.DataFrame(
        {
            "episode_id": rows["episode_id"].to_numpy(),
            "game_id": rows["episode_id"].map(games).to_numpy(),
            "knot": rows["knot"].to_numpy(),
            "row": rows.groupby("episode_id").cumcount().to_numpy(),
            "time_s": np.round((rows["t_start"] - first).to_numpy(dtype=float), STEP_DECIMALS),
            "gap": rows["distance"].to_numpy(dtype=float),
            "sigma": rows["distance_sigma"].to_numpy(dtype=float),
            "defenderId": rows["defenderId"].to_numpy(),
            "approach_speed": rows["approach_speed"].to_numpy(dtype=float),
            "defender_part": defender_part,
            "receiver_part": receiver_part,
            "receiver_speed": rows["receiver_speed"].to_numpy(dtype=float),
            "receiver_hoopward_speed": rows["receiver_hoopward_speed"].to_numpy(dtype=float),
            "cause": cause,
            "dead_ball_censored": rows["dead_ball_censored"].to_numpy(dtype=bool),
        }
    )
    return carry_forward(frame)


def carry_forward(rows: pd.DataFrame, columns: tuple[str, ...] = CARRIED) -> pd.DataFrame:
    ordered = rows.sort_values(["episode_id", "row"]).reset_index(drop=True)
    filled = ordered.groupby("episode_id")[list(columns)].ffill()
    return ordered.assign(**{name: filled[name].to_numpy() for name in columns})


def with_measured_start(rows: pd.DataFrame) -> pd.DataFrame:
    start = rows[rows["row"].eq(0)].set_index("episode_id")["gap"]
    measured = start[np.isfinite(start.to_numpy(dtype=float))].index
    return rows[rows["episode_id"].isin(measured)].reset_index(drop=True)


def recode(rows: pd.DataFrame, episodes: pd.DataFrame, variant: str) -> pd.DataFrame:
    if variant == "primary":
        return rows
    last = rows["row"].eq(rows.groupby("episode_id")["row"].transform("max"))
    if variant == "touch_end_censored":
        touch = rows["episode_id"].map(episodes.set_index("episode_id")["end_type"]).eq(TOUCH_END)
        return rows.assign(cause=np.where(last & touch & rows["cause"].ne(NONE), CENSORED, rows["cause"]).astype(object))
    if variant == "censored_as_other":
        return rows.assign(cause=np.where(last & rows["cause"].eq(CENSORED), OTHER, rows["cause"]).astype(object))
    raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")


def catch_table(episodes: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    table = episode_table(episodes, rows)
    indexed = episodes.set_index("episode_id")
    clock = indexed["shot_clock"].reindex(table["episode_id"]).astype(float).to_numpy()
    first = rows[rows["row"].eq(0)].set_index("episode_id").reindex(table["episode_id"])
    return table.assign(
        log1p_first_gap=np.log1p(table["first_gap"].to_numpy(dtype=float)),
        shot_clock=clock,
        shot_clock_missing=np.isnan(clock).astype(float),
        defender_part_at_catch=first["defender_part"].to_numpy(dtype=float),
    )


def time_zero_table(
    episodes: pd.DataFrame, panel: pd.DataFrame, definition: str = PRIMARY, rows: pd.DataFrame | None = None
) -> pd.DataFrame:
    start = panel[panel["knot"].eq(1) & panel["closest"].eq(True)].drop_duplicates("episode_id")
    modelled = episodes[episodes["episode_id"].isin(start["episode_id"])].copy()
    first = start.set_index("episode_id").loc[modelled["episode_id"]]
    defender_part, _ = closing_parts(first)
    decided = modelled[f"{definition}decided_before_catch"].astype(bool).to_numpy()
    cause = np.where(decided, modelled[f"{definition}risk"].astype(object), NONE).astype(object)
    if rows is not None:
        row_zero = rows[rows["row"].eq(0) & rows["cause"].isin(CAUSES)].set_index("episode_id")["cause"]
        moved = modelled["episode_id"].map(row_zero)
        cause = np.where(moved.notna(), moved.astype(object), cause).astype(object)
    flight = modelled["pass_flight_s"].astype(float)
    clock = modelled["shot_clock"].astype(float).to_numpy()
    distance = first["distance"].to_numpy(dtype=float)
    return pd.DataFrame(
        {
            "episode_id": modelled["episode_id"].to_numpy(),
            "game_id": modelled["gameId"].to_numpy(),
            "zone": modelled["catch_region"].astype(str).to_numpy(),
            "preceding_action": preceding_action(modelled).to_numpy(),
            "log_pass_flight_s": np.log(flight.where(flight > 0)).to_numpy(),
            "pass_distance_tracking": modelled["pass_distance_tracking"].astype(float).to_numpy(),
            "pass_ball_z_max": modelled["pass_ball_z_max"].astype(float).to_numpy(),
            "log1p_first_gap": np.log1p(distance),
            "first_gap": distance,
            "defender_part_at_catch": defender_part,
            "pass_inbounds": modelled["pass_inbounds"].astype(float).to_numpy(),
            "passer_drove": modelled["passer_drove"].astype(float).to_numpy(),
            "shot_clock": clock,
            "shot_clock_missing": np.isnan(clock).astype(float),
            "cause": cause,
            "row": 0,
        }
    )


def first_event_rows(rows: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = rows.sort_values(["episode_id", "row"]).reset_index(drop=True)
    grouped = ordered.groupby("episode_id")["gap"]
    contested_start = (grouped.transform("first") <= threshold).to_numpy()
    next_gap = grouped.shift(-1).to_numpy(dtype=float)
    crossing = ~contested_start & (next_gap <= threshold)
    first_cross = pd.Series(np.where(crossing, ordered["row"], np.nan)).groupby(ordered["episode_id"]).transform("min").to_numpy()
    row = ordered["row"].to_numpy()
    recovered_here = crossing & (row == first_cross)
    if ordered.loc[recovered_here, "cause"].ne(NONE).any():
        raise ValueError("a recovery was placed on a row that already carries a decision")
    in_open = ~contested_start & (np.isnan(first_cross) | (row <= first_cross))
    open_rows = ordered[in_open].copy()
    open_rows.loc[recovered_here[in_open], "cause"] = RECOVERED
    in_contested = contested_start | (row > np.nan_to_num(first_cross, nan=np.inf))
    entry = np.where(contested_start, 0, first_cross + 1)
    step = row_step(ordered)
    contested = ordered[in_contested].assign(
        contested_from_catch=contested_start[in_contested].astype(float),
        entry_row=entry[in_contested].astype(int),
        time_since_entry_s=(row[in_contested] - entry[in_contested]) * step,
    )
    return open_rows.reset_index(drop=True), contested.reset_index(drop=True)


def row_step(rows: pd.DataFrame) -> float:
    steps = np.unique(np.round(rows.groupby("episode_id")["time_s"].diff().dropna().to_numpy(dtype=float), STEP_DECIMALS))
    if len(steps) != 1:
        raise ValueError(f"person-period rows are not evenly spaced: {steps}")
    return float(steps[0])


def shot_leads_s(episodes: pd.DataFrame) -> np.ndarray:
    shots = episodes[episodes["risk"].eq(SHOOT) & episodes["commit_risk"].eq(SHOOT)]
    lead = (shots["duration_s"].astype(float) - shots["commit_duration_s"].astype(float)).to_numpy()
    return lead[np.isfinite(lead)]


def keyframes(seconds: np.ndarray, step_s: float) -> np.ndarray:
    return np.ceil(np.round(np.asarray(seconds, dtype=float) / step_s, STEP_DECIMALS)).astype(int)


def anticipation_lag(episodes: pd.DataFrame, step_s: float) -> int:
    return int(keyframes(np.array([np.quantile(shot_leads_s(episodes), ANTICIPATION_LEAD_QUANTILE)]), step_s)[0])


def checked_lag(episodes: pd.DataFrame, step_s: float) -> int:
    lag = anticipation_lag(episodes, step_s)
    if lag != PREREGISTERED_LAG:
        raise ValueError(f"D29's lead gives a lag of {lag} keyframes, not the pre-registered {PREREGISTERED_LAG}")
    return lag


def position_rows(panel: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    keys = rows[["episode_id", "knot", "row"]]
    columns = ["episode_id", "knot", "defenderId", "closest", *KNOT_COLUMNS, *PAIR_COLUMNS[1:]]
    merged = keys.merge(panel[[name for name in dict.fromkeys(columns)]], on=["episode_id", "knot"], how="left")
    return merged.sort_values(["episode_id", "row", "defenderId"]).reset_index(drop=True)


def rate_change_variance(rows: pd.DataFrame) -> float:
    ordered = rows.sort_values(["episode_id", "row"])
    grouped = ordered.groupby("episode_id")
    same = grouped["defenderId"].shift().eq(ordered["defenderId"])
    change = ordered["approach_speed"] - grouped["approach_speed"].shift()
    valid = same & change.notna()
    return float(change[valid].var())


def lagged_source(row: np.ndarray, episode: np.ndarray, lag: int) -> np.ndarray:
    row = np.asarray(row)
    episode = np.asarray(episode)
    start = np.r_[True, episode[1:] != episode[:-1]] if len(row) else np.zeros(0, dtype=bool)
    if (row[start] != 0).any():
        raise ValueError("lagged race terms need every catch to start at row 0; delayed entry has no lag rule")
    if (np.diff(row)[~start[1:]] != 1).any():
        raise ValueError("lagged race terms need the rows of a catch to be consecutive and grouped")
    return np.arange(len(row)) - np.minimum(row, lag)


def at_risk_duration_sd(rows: pd.DataFrame, step_s: float) -> float:
    durations = step_s * rows.groupby("episode_id").size().to_numpy(dtype=float)
    return float(np.std(durations, ddof=1))


def horizon(rows: pd.DataFrame, causes: tuple[str, ...]) -> int:
    events = rows[rows["cause"].isin(causes)]
    last = events.groupby("cause")["row"].max().reindex(list(causes))
    if last.isna().any():
        missing = [cause for cause, value in last.items() if pd.isna(value)]
        raise ValueError(f"no event of {missing} in the training rows")
    return int(last.min())


def fold_horizon(rows: pd.DataFrame, causes: tuple[str, ...]) -> int:
    return min(horizon(rows[rows["game_id"].ne(game)], causes) for game in sorted(rows["game_id"].unique()))
