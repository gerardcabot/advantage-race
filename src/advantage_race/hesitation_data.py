from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from advantage_race.race_data import ACTION, CAUSES, COMMIT, PRIMARY, fold_horizon, person_period, row_step, time_zero_table

PREREGISTERED_HORIZON_ROW = 29
DEFINITIONS = {"commit": COMMIT, "release": PRIMARY, "action": ACTION}
MAIN_DEFINITION = "commit"
HORIZON_OUTCOMES = {"possession": "possession_points_after_catch", "chance": "chance_points_after_catch"}
MAIN_HORIZON = "possession"
COVARIATES = (
    "log_pass_flight_s",
    "pass_distance_tracking",
    "pass_ball_z_max",
    "log1p_first_gap",
    "defender_part_at_catch",
    "pass_inbounds",
    "passer_drove",
    "shot_clock",
    "shot_clock_missing",
)
FILLED = tuple(name for name in COVARIATES if name != "shot_clock_missing")
MISSING_INDICATOR = "any_missing"
FACTORS = ("zone", "preceding_action")
ZONE_PREFIX = "zone_"
SHOT_CLOCK = ("shot_clock",)
GAP_AT_CATCH = ("log1p_first_gap",)
STATE_COLUMNS = ("log1p_gap_s", "closing_s")
RECEIVER_COLUMNS = ("receiver_speed", "receiver_hoopward_speed", "receiver_part")
ROW_PREFIX = "row_"
FORBIDDEN_PREFIXES = ("post_",)
FORBIDDEN_NAMES = (
    "decision",
    "risk",
    "commit_risk",
    "action_risk",
    "shot_three",
    "shot_quality",
    "gap_at_decision",
    "decision_gap",
    "gather_gap",
    "touch_defender_distance",
    "y_possession",
    "y_chance",
    "y_value",
)
CATCH_COLUMNS = ("episode_id", "gameId", "receiverId", "possessionId", "offTeamId", "defTeamId", "closest_defenderId")
PANEL_ROW_COLUMNS = ("receiver_hoop_distance", "receiver_region")


def checked_horizon(episodes: pd.DataFrame, panel: pd.DataFrame) -> tuple[int, float]:
    rows = person_period(episodes, panel)
    horizon = fold_horizon(rows, CAUSES)
    if horizon != PREREGISTERED_HORIZON_ROW:
        raise ValueError(f"step 5's horizon is row {horizon}, not the pre-registered {PREREGISTERED_HORIZON_ROW}")
    return horizon, row_step(rows)


def guard_controls(names: Sequence[str]) -> None:
    bad = [name for name in names if name.startswith(FORBIDDEN_PREFIXES) or name in FORBIDDEN_NAMES]
    if bad:
        raise ValueError(f"columns that are consequences of decision time cannot be controls: {bad}")


def definition_rows(episodes: pd.DataFrame, panel: pd.DataFrame, definition: str) -> pd.DataFrame:
    rows = person_period(episodes, panel, definition=definition)
    extra = panel[["episode_id", "knot", *PANEL_ROW_COLUMNS]].drop_duplicates(["episode_id", "knot"])
    return rows.merge(extra, on=["episode_id", "knot"], how="left")


def censored_ids(rows: pd.DataFrame) -> set[str]:
    last = rows.sort_values(["episode_id", "row"]).groupby("episode_id").tail(1)
    return set(last.loc[last["cause"].eq("censored") | last["dead_ball_censored"].astype(bool), "episode_id"])


def gap_change(rows: pd.DataFrame, episode_ids: pd.Series) -> np.ndarray:
    ordered = rows.sort_values(["episode_id", "row"])
    first = ordered.groupby("episode_id")["gap"].first()
    last = ordered.groupby("episode_id")["gap"].last()
    change = (np.log1p(last) - np.log1p(first)).reindex(episode_ids).to_numpy(dtype=float)
    return np.where(np.isfinite(change), change, 0.0)


def catch_population(episodes: pd.DataFrame, panel: pd.DataFrame, rows: pd.DataFrame, definition: str) -> pd.DataFrame:
    prefix = definition
    table = episodes[list(CATCH_COLUMNS)].rename(columns={"closest_defenderId": "defenderId"}).copy()
    decided = episodes[f"{prefix}decided_before_catch"].astype(bool).to_numpy()
    duration = episodes[f"{prefix}duration_s"].astype(float).to_numpy()
    table["T"] = np.where(decided, 0.0, duration)
    table["decided_at_catch"] = decided
    table["decision"] = episodes[f"{prefix}risk"].astype(object).to_numpy()
    reason = episodes[f"{prefix}censor_reason"] if f"{prefix}censor_reason" in episodes else pd.Series(None, index=episodes.index)
    table["censored"] = reason.notna().to_numpy() | episodes["episode_id"].isin(censored_ids(rows)).to_numpy()
    zero = time_zero_table(episodes, panel, definition)
    table = table.merge(zero[["episode_id", *FACTORS, *COVARIATES]], on="episode_id", how="inner")
    table = table[np.isfinite(table["T"].to_numpy(dtype=float))].reset_index(drop=True)
    table["gap_change"] = gap_change(rows, table["episode_id"])
    return keyed(table)


def keyed(table: pd.DataFrame) -> pd.DataFrame:
    return table.assign(
        cell=table["receiverId"].astype(str) + "|" + table["gameId"].astype(str),
        possession=table["gameId"].astype(str) + "|" + table["possessionId"].astype(str),
        defender_cell=np.where(
            table["defenderId"].isna(),
            "none:" + table["episode_id"].astype(str),
            table["defenderId"].astype("Int64").astype(str) + "|" + table["gameId"].astype(str),
        ),
    )


def with_outcomes(table: pd.DataFrame, episodes: pd.DataFrame) -> pd.DataFrame:
    outcomes = episodes[["episode_id", *HORIZON_OUTCOMES.values()]].rename(
        columns={column: f"y_{name}" for name, column in HORIZON_OUTCOMES.items()}
    )
    return table.merge(outcomes, on="episode_id", how="left")


def add_controls(table: pd.DataFrame) -> tuple[pd.DataFrame, tuple[str, ...]]:
    frame = table.reset_index(drop=True).copy()
    missing = np.zeros(len(frame), dtype=bool)
    for name in FILLED:
        values = frame[name].astype(float)
        missing |= values.isna().to_numpy()
        frame[name] = values.fillna(values.mean())
    frame[MISSING_INDICATOR] = missing.astype(float)
    dummies = pd.get_dummies(frame[list(FACTORS)].astype(str), prefix=[ZONE_PREFIX.rstrip("_"), "preceding"], drop_first=True).astype(float)
    frame = pd.concat([frame, dummies], axis=1)
    controls = (*COVARIATES, MISSING_INDICATOR, *dummies.columns)
    guard_controls(controls)
    return frame, tuple(controls)


def zone_columns(controls: Sequence[str]) -> tuple[str, ...]:
    return tuple(name for name in controls if name.startswith(ZONE_PREFIX))


def landmark_rows(
    rows: pd.DataFrame, catches: pd.DataFrame, controls: Sequence[str], last_row: int | None, extra: Sequence[str] = ()
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    chosen = rows if last_row is None else rows[rows["row"].le(last_row)]
    keep = ["episode_id", "gameId", "receiverId", "cell", "possession", "T", "gap_change", *controls, *extra]
    frame = chosen.merge(catches[[name for name in dict.fromkeys(keep)]], on="episode_id", how="inner")
    frame = frame.sort_values(["episode_id", "row"]).reset_index(drop=True)
    frame["D"] = frame["T"] - frame["time_s"]
    frame["log1p_gap_s"] = np.log1p(frame["gap"].astype(float))
    frame["closing_s"] = frame["approach_speed"].astype(float).fillna(0.0)
    for name in RECEIVER_COLUMNS:
        frame[name] = frame[name].astype(float).fillna(0.0)
    frame["decided_here"] = frame["cause"].isin(CAUSES).astype(float)
    dummies = pd.get_dummies(frame["row"].astype(int), prefix=ROW_PREFIX.rstrip("_"), drop_first=True).astype(float)
    frame = pd.concat([frame, dummies], axis=1)
    return frame, tuple(dummies.columns)


@dataclass(frozen=True)
class HesitationData:
    catches: Mapping[str, pd.DataFrame]
    rows: Mapping[str, pd.DataFrame]
    step_s: float
    horizon_row: int
    synthetic: int | None = None
    closeout: Mapping[str, bool] = field(default_factory=dict)

    @property
    def support_s(self) -> float:
        return round(self.horizon_row * self.step_s, 6)


def build_hesitation_data(
    episodes: pd.DataFrame, panel: pd.DataFrame, outcomes: bool, closeout: Mapping[str, bool] | None = None
) -> HesitationData:
    horizon, step = checked_horizon(episodes, panel)
    catches, rows = {}, {}
    for name, definition in DEFINITIONS.items():
        rows[name] = definition_rows(episodes, panel, definition)
        table = catch_population(episodes, panel, rows[name], definition)
        catches[name] = with_outcomes(table, episodes) if outcomes else table
    return HesitationData(catches, rows, step, horizon, None, dict(closeout or {}))


def drive_closeout(drives: pd.DataFrame, episodes: pd.DataFrame) -> dict[str, bool]:
    category = drives.drop_duplicates(["gameId", "touchId"]).set_index(["gameId", "touchId"])["category"]
    keys = pd.MultiIndex.from_frame(episodes[["gameId", "touchId"]])
    found = category.reindex(keys).to_numpy()
    return {
        str(episode): bool(value == "closeout")
        for episode, value in zip(episodes["episode_id"], found, strict=True)
        if isinstance(value, str)
    }


SYNTHETIC_GAMES = 10
SYNTHETIC_RECEIVERS_PER_GAME = 20
SYNTHETIC_POSSESSIONS_PER_GAME = 120
SYNTHETIC_ZONES = ("middle three", "left wing three", "key", "middle two")
SYNTHETIC_ACTIONS = ("none", "picks", "drives")
SYNTHETIC_DECISIONS = ("shoot", "pass", "drive", "dribble", "other")
SYNTHETIC_STEP_S = 0.1


def synthetic_hesitation_data(seed: int, effect_per_s: float = 0.0) -> HesitationData:
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7, 1]))
    records, row_records = [], []
    for game in range(SYNTHETIC_GAMES):
        game_id = 900_000 + game
        teams = (2 * game + 1, 2 * game + 2)
        possession_effect = rng.normal(0.0, 1.0, SYNTHETIC_POSSESSIONS_PER_GAME)
        for possession in range(SYNTHETIC_POSSESSIONS_PER_GAME):
            for touch in range(int(rng.integers(1, 5))):
                receiver = int(rng.integers(0, SYNTHETIC_RECEIVERS_PER_GAME))
                decided = bool(rng.random() < 0.18)
                duration = 0.0 if decided else float(np.round(rng.gamma(1.4, 0.5), 2))
                episode = f"{game_id}_{possession}_{touch}"
                first_gap = float(rng.gamma(4.0, 1.5))
                zone = SYNTHETIC_ZONES[int(rng.integers(0, len(SYNTHETIC_ZONES)))]
                three = "three" in zone
                decision = SYNTHETIC_DECISIONS[int(rng.integers(0, len(SYNTHETIC_DECISIONS)))]
                records.append(
                    {
                        "episode_id": episode,
                        "gameId": game_id,
                        "receiverId": game_id * 100 + receiver,
                        "possessionId": possession,
                        "offTeamId": teams[possession % 2],
                        "defTeamId": teams[1 - possession % 2],
                        "defenderId": game_id * 100 + 50 + int(rng.integers(0, 12)),
                        "T": duration,
                        "decided_at_catch": decided,
                        "decision": decision,
                        "censored": bool(rng.random() < 0.005),
                        "zone": zone,
                        "preceding_action": SYNTHETIC_ACTIONS[int(rng.integers(0, len(SYNTHETIC_ACTIONS)))],
                        "log_pass_flight_s": float(np.log(rng.uniform(0.3, 1.2))),
                        "pass_distance_tracking": float(rng.uniform(8, 35)),
                        "pass_ball_z_max": float(rng.uniform(6, 12)),
                        "log1p_first_gap": float(np.log1p(first_gap)),
                        "defender_part_at_catch": float(rng.normal(2.0, 3.0)),
                        "pass_inbounds": float(rng.random() < 0.05),
                        "passer_drove": float(rng.random() < 0.2),
                        "shot_clock": float(rng.uniform(1, 24)) if rng.random() > 0.05 else np.nan,
                        "y_possession_base": float(possession_effect[possession]),
                        "three": three,
                        "touchId": touch,
                    }
                )
                rows_here = int(np.floor(duration / SYNTHETIC_STEP_S)) + 1 if not decided else 0
                gap = first_gap
                for row in range(rows_here):
                    closing = float(rng.normal(1.5, 3.0))
                    row_records.append(
                        {
                            "episode_id": episode,
                            "game_id": game_id,
                            "knot": row + 1,
                            "row": row,
                            "time_s": round(row * SYNTHETIC_STEP_S, 6),
                            "gap": gap,
                            "approach_speed": closing,
                            "receiver_speed": float(abs(rng.normal(3.0, 2.0))),
                            "receiver_hoopward_speed": float(rng.normal(0.0, 2.0)),
                            "receiver_part": float(rng.normal(0.0, 1.0)),
                            "cause": decision if row == rows_here - 1 else "none",
                            "dead_ball_censored": False,
                            "receiver_hoop_distance": float(rng.uniform(22, 27) if three else rng.uniform(3, 18)),
                            "receiver_region": zone,
                        }
                    )
                    gap = max(0.5, gap - SYNTHETIC_STEP_S * closing)
    table = pd.DataFrame(records)
    table["shot_clock_missing"] = table["shot_clock"].isna().astype(float)
    rows = pd.DataFrame(row_records)
    table["gap_change"] = gap_change(rows, table["episode_id"])
    noise = rng.normal(0.0, 0.8, len(table))
    table["y_possession"] = np.clip(np.round(1.0 + table["y_possession_base"] + effect_per_s * table["T"] + noise), 0, 4)
    table["y_chance"] = np.clip(table["y_possession"] - (rng.random(len(table)) < 0.1), 0, 4)
    table = keyed(table.drop(columns=["y_possession_base"]))
    catches = {name: table.copy() for name in DEFINITIONS}
    all_rows = {name: rows.copy() for name in DEFINITIONS}
    closeout = {str(episode): bool(rng.random() < 0.3) for episode in table.loc[table["decision"].eq("drive"), "episode_id"]}
    return HesitationData(catches, all_rows, SYNTHETIC_STEP_S, PREREGISTERED_HORIZON_ROW, seed, closeout)
