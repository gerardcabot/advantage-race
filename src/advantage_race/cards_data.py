from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any, Literal

import numpy as np
import pandas as pd

from advantage_race.cards_reliability import Likelihood
from advantage_race.closing_data import ASSIGNED_AT_CATCH
from advantage_race.episodes import DRIBBLE, DRIVE, OTHER, PASS, SHOOT
from advantage_race.race_data import COMMIT, person_period

Side = Literal["receiver", "defender"]

PRIMARY_DEFINITION = "commit"
RELEASE_DEFINITION = "release"
POPULATION_CATCHES = 3393
GAP_COLUMN = "log1p_first_gap"
EXTRA_EPISODE_COLUMNS = ("period", "assigned_defenderId", "catch_receiver_detected", "closest_detected", "closest_distance_sigma")
OUTCOME_MARKERS = ("points", "shot_made", "turnover", "shot_quality", "shot_fouled", "shot_three", "next_chance")
ZONE_PREFIX = "zone_"
PRECEDING_PREFIX = "preceding_"
DEFENDER_COLUMN = {"closest": "defenderId", "assigned": "assigned_defenderId"}
DETECTED_ONLY_LABEL = (
    "receiver and closest defender detected at the catch keyframe only; step 10's T4-c flags a catch with any undetected receiver "
    "or gap-defender keyframe in its at-risk rows, so this is a narrower filter"
)


@dataclass(frozen=True)
class Metric:
    id: str
    name: str
    definition: str
    likelihood: Likelihood
    side: Side
    unit: str


METRICS: tuple[Metric, ...] = (
    Metric("P1", "Decision time", "min(T, cap) with T = 0 for catches decided at or before the catch", "normal", "receiver", "s"),
    Metric("P2", "Decided at the catch", "share of catches with T = 0", "binomial", "receiver", "share"),
    Metric("P3a", "Shoot share", "share of catches ending in a shot (commit definition)", "binomial", "receiver", "share"),
    Metric("P3b", "Pass share", "share of catches ending in a pass (commit definition)", "binomial", "receiver", "share"),
    Metric("P3c", "Dribble share", "share of catches ending in a dribble (commit definition)", "binomial", "receiver", "share"),
    Metric("P3d", "Drive share", "share of catches ending in a drive (commit definition)", "binomial", "receiver", "share"),
    Metric("P3e", "Other share", "share of catches ending in another decision (commit definition)", "binomial", "receiver", "share"),
    Metric("P6", "Openness at the catch", "log(1 + gap at the catch), shown back-transformed in ft", "normal", "receiver", "ft"),
    Metric(
        "D1",
        "Closing speed of the closest defender",
        "mean approach speed over the at-risk rows in which the row's defender is the catch's closest defender",
        "normal",
        "defender",
        "ft/s",
    ),
)
METRIC_BY_ID = {metric.id: metric for metric in METRICS}
DECISION_OF = {"P3a": SHOOT, "P3b": PASS, "P3c": DRIBBLE, "P3d": DRIVE, "P3e": OTHER}
ADJUSTED = ("P1", "P6", "P3a", "P3b", "P3c", "P3d", "P3e")
TEAMMATE_RELATIVE = ("P1", "P2", "P3a", "P3b", "P3c", "P3d", "P3e", "P6")
RELEASE_METRICS = ("P1", "P2", "P3a", "P3b", "P3c", "P3d", "P3e")


@dataclass(frozen=True)
class CardsData:
    catches: Mapping[str, pd.DataFrame]
    rows: Mapping[str, pd.DataFrame]
    controls: tuple[str, ...]
    step_s: float
    horizon_row: int
    names: Mapping[int, str]
    teams: Mapping[int, str]
    shots: pd.DataFrame
    season_shots: pd.DataFrame
    season_drives: pd.DataFrame
    synthetic: int | None = None
    notes: Mapping[str, Any] = field(default_factory=dict)

    @property
    def cap_s(self) -> float:
        return round(self.horizon_row * self.step_s, 6)


@dataclass(frozen=True)
class MetricFrame:
    metric: Metric
    variant: str
    frame: pd.DataFrame
    notes: Mapping[str, Any]

    @property
    def y(self) -> np.ndarray:
        return self.frame["y"].to_numpy(dtype=float)


def step7_data() -> ModuleType:
    try:
        return importlib.import_module("advantage_race.hesitation_data")
    except ImportError as error:
        raise RuntimeError("step 8 reads the catch population through step 7's hesitation_data; merge feature/hesitation first") from error


def guard_outcomes(columns: Sequence[str]) -> None:
    bad = [name for name in columns if any(marker in name for marker in OUTCOME_MARKERS)]
    if bad:
        raise ValueError(f"outcome columns cannot enter a card metric: {bad}")


def build_cards_data(
    episodes: pd.DataFrame,
    panel: pd.DataFrame,
    names: Mapping[int, str],
    teams: Mapping[int, str],
    shots: pd.DataFrame,
    season_shots: pd.DataFrame,
    season_drives: pd.DataFrame,
    expected_catches: int | None = POPULATION_CATCHES,
) -> CardsData:
    step7 = step7_data()
    horizon, step = step7.checked_horizon(episodes, panel)
    extra = episodes[["episode_id", *EXTRA_EPISODE_COLUMNS]]
    guard_outcomes(list(extra.columns))
    catches: dict[str, pd.DataFrame] = {}
    controls: tuple[str, ...] = ()
    closest_rows = pd.DataFrame()
    for name in (PRIMARY_DEFINITION, RELEASE_DEFINITION):
        definition = step7.DEFINITIONS[name]
        rows = step7.definition_rows(episodes, panel, definition)
        table = step7.catch_population(episodes, panel, rows, definition)
        table = table[~table["censored"].astype(bool)].reset_index(drop=True)
        table, names_of_controls = step7.add_controls(table)
        guard_outcomes(list(table.columns))
        catches[name] = table.merge(extra, on="episode_id", how="left", validate="one_to_one")
        if name == PRIMARY_DEFINITION:
            controls = tuple(names_of_controls)
            closest_rows = rows
    if expected_catches is not None and len(catches[PRIMARY_DEFINITION]) != expected_catches:
        raise ValueError(f"step 8 population has {len(catches[PRIMARY_DEFINITION])} catches, design §1.1 says {expected_catches}")
    assigned_rows = person_period(episodes, panel, gap=ASSIGNED_AT_CATCH, definition=COMMIT)
    rows_by_kind = {
        "closest": at_risk_rows(closest_rows, horizon),
        "assigned": at_risk_rows(assigned_rows, horizon),
    }
    return CardsData(catches, rows_by_kind, controls, step, horizon, dict(names), dict(teams), shots, season_shots, season_drives)


def at_risk_rows(rows: pd.DataFrame, horizon_row: int) -> pd.DataFrame:
    chosen = rows[rows["row"].le(horizon_row)][["episode_id", "row", "defenderId", "approach_speed"]]
    return chosen.reset_index(drop=True)


def keys(table: pd.DataFrame, side: Side, defender: str = "closest") -> pd.DataFrame:
    player = table["receiverId"] if side == "receiver" else table[DEFENDER_COLUMN[defender]]
    team = table["offTeamId"] if side == "receiver" else table["defTeamId"]
    return pd.DataFrame(
        {
            "episode_id": table["episode_id"].to_numpy(),
            "player": player.to_numpy(),
            "possession": table["possession"].to_numpy(),
            "game": table["gameId"].to_numpy(),
            "period": table["period"].to_numpy(),
            "team": team.to_numpy(),
            "team_game": team.astype(str).to_numpy() + "|" + table["gameId"].astype(str).to_numpy(),
        },
        index=table.index,
    )


def decision_time(table: pd.DataFrame, cap_s: float | None) -> np.ndarray:
    values = table["T"].to_numpy(dtype=float)
    return values if cap_s is None else np.minimum(values, cap_s)


def closing_speed(table: pd.DataFrame, rows: pd.DataFrame, defender: str) -> tuple[pd.Series, dict[str, int]]:
    column = DEFENDER_COLUMN[defender]
    eligible = table[~table["decided_at_catch"].astype(bool) & table[column].notna()]
    attributed = eligible[["episode_id", column]].rename(columns={column: "catch_defender"})
    merged = rows.merge(attributed, on="episode_id", how="inner")
    match = merged["defenderId"].astype(float).to_numpy() == merged["catch_defender"].astype(float).to_numpy()
    speed = merged["approach_speed"].astype(float)
    usable = match & speed.notna().to_numpy()
    means = speed[usable].groupby(merged.loc[usable, "episode_id"]).mean()
    notes = {
        "at_risk_rows": int(len(merged)),
        "rows_with_another_defender": int((~match).sum()),
        "rows_without_speed": int((match & ~speed.notna().to_numpy()).sum()),
        "catches_decided_at_catch": int(table["decided_at_catch"].astype(bool).sum()),
        "catches_without_a_matching_row": int(len(eligible) - len(means)),
    }
    return means, notes


def metric_frame(
    data: CardsData,
    metric: Metric,
    variant: str = "primary",
    definition: str = PRIMARY_DEFINITION,
    capped: bool = True,
    defender: str = "closest",
    detected_only: bool = False,
) -> MetricFrame:
    table = data.catches[definition]
    if detected_only:
        receiver = table["catch_receiver_detected"].astype("boolean").fillna(True).to_numpy(dtype=bool)
        closest = table["closest_detected"].astype("boolean").fillna(True).to_numpy(dtype=bool)
        table = table[receiver & closest]
    notes: dict[str, Any] = {"detected_only_definition": DETECTED_ONLY_LABEL} if detected_only else {}
    if metric.side == "defender":
        means, notes = closing_speed(table, data.rows[defender], defender)
        table = table[table["episode_id"].isin(means.index)]
        frame = keys(table, "defender", defender).assign(y=table["episode_id"].map(means).to_numpy(dtype=float))
    else:
        frame = keys(table, "receiver")
        if metric.id == "P1":
            frame["y"] = decision_time(table, data.cap_s if capped else None)
        elif metric.id == "P2":
            frame["y"] = table["decided_at_catch"].astype(bool).to_numpy(dtype=float)
        elif metric.id in DECISION_OF:
            frame["y"] = (table["decision"].astype(object).to_numpy() == DECISION_OF[metric.id]).astype(float)
        elif metric.id == "P6":
            frame["y"] = table[GAP_COLUMN].to_numpy(dtype=float)
        else:
            raise ValueError(f"unknown metric {metric.id}")
    keep = np.isfinite(frame["y"].to_numpy(dtype=float)) & frame["player"].notna().to_numpy()
    frame = frame[keep].reset_index(drop=True)
    frame["player"] = frame["player"].astype(np.int64)
    notes = {**notes, "catches": int(len(frame)), "dropped_missing": int((~keep).sum())}
    return MetricFrame(metric, variant, frame, notes)


def control_matrix(data: CardsData, metric: Metric, frame: MetricFrame, definition: str = PRIMARY_DEFINITION) -> np.ndarray:
    table = data.catches[definition].set_index("episode_id")
    if metric.likelihood == "binomial":
        names = [name for name in data.controls if name.startswith((ZONE_PREFIX, PRECEDING_PREFIX))]
    else:
        names = [name for name in data.controls if not (metric.id == "P6" and name == GAP_COLUMN)]
    guard_outcomes(names)
    return table.loc[frame.frame["episode_id"], names].to_numpy(dtype=float)


def within_player_residual(y: np.ndarray, player: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    groups = pd.Series(player)
    y_mean = pd.Series(y).groupby(groups).transform("mean").to_numpy()
    x_mean = pd.DataFrame(matrix).groupby(groups.to_numpy()).transform("mean").to_numpy()
    centred_y = y - y_mean
    centred_x = matrix - x_mean
    keep = centred_x.std(axis=0) > 0
    beta = np.zeros(matrix.shape[1])
    if keep.any():
        beta[keep] = np.linalg.lstsq(centred_x[:, keep], centred_y, rcond=None)[0]
    return y - (matrix - matrix.mean(axis=0)) @ beta, beta


def teammate_relative(frame: MetricFrame) -> np.ndarray:
    y = frame.y
    team_mean = pd.Series(y).groupby(frame.frame["team_game"].to_numpy()).transform("mean").to_numpy()
    return y - team_mean + float(np.mean(y))


def player_names(game_data: Sequence[Mapping[str, Any]]) -> tuple[dict[int, str], dict[int, str]]:
    names: dict[int, str] = {}
    teams: dict[int, str] = {}
    for game in game_data:
        for side in ("homeTeam", "awayTeam"):
            team = game[side]
            teams[int(team["teamId"])] = str(team["teamName"])
            for player in team["players"]:
                names[int(player["playerId"])] = f"{player.get('firstName', '')} {player.get('lastName', '')}".strip()
    return names, teams


SYNTHETIC_GAMES = 10
SYNTHETIC_TWO_GAME_TEAMS = 3
SYNTHETIC_ROSTER = 11
SYNTHETIC_DEFENDERS = 11
SYNTHETIC_POSSESSIONS = 64
SYNTHETIC_MAX_CATCHES = 3
SYNTHETIC_STEP_S = 0.1
SYNTHETIC_HORIZON_ROW = 29
SYNTHETIC_ZONES = ("middle three", "left wing three", "key", "middle two")
SYNTHETIC_ACTIONS = ("none", "picks", "drives")
SYNTHETIC_DECISIONS = (SHOOT, PASS, DRIBBLE, DRIVE, OTHER)
SYNTHETIC_DECISION_BASE = (0.18, 0.30, 0.39, 0.08, 0.05)


@dataclass(frozen=True)
class SyntheticEffects:
    decision_time_sd: float = 0.0
    decided_logit_sd: float = 0.0
    decision_logit_sd: float = 0.0
    gap_sd: float = 0.0
    closing_sd: float = 0.0


def synthetic_cards_data(seed: int, effects: SyntheticEffects | None = None) -> CardsData:
    effects = effects or SyntheticEffects()
    rng = np.random.default_rng(np.random.SeedSequence([seed, 8, 1]))
    home_teams = [
        1000 + (game % SYNTHETIC_TWO_GAME_TEAMS) if game < 2 * SYNTHETIC_TWO_GAME_TEAMS else 1000 + game for game in range(SYNTHETIC_GAMES)
    ]
    away_teams = [2000 + game for game in range(SYNTHETIC_GAMES)]
    rosters = {team: [team * 100 + k for k in range(SYNTHETIC_ROSTER)] for team in {*home_teams, *away_teams}}
    everyone = [player for roster in rosters.values() for player in roster]
    time_effect = dict(zip(everyone, rng.normal(0, effects.decision_time_sd, len(everyone)), strict=True))
    decided_effect = dict(zip(everyone, rng.normal(0, effects.decided_logit_sd, len(everyone)), strict=True))
    decision_effect = {player: rng.normal(0, effects.decision_logit_sd, len(SYNTHETIC_DECISIONS)) for player in everyone}
    gap_effect = dict(zip(everyone, rng.normal(0, effects.gap_sd, len(everyone)), strict=True))
    closing_effect = dict(zip(everyone, rng.normal(0, effects.closing_sd, len(everyone)), strict=True))
    base = np.log(np.asarray(SYNTHETIC_DECISION_BASE))
    records, row_records, shot_records = [], [], []
    for game in range(SYNTHETIC_GAMES):
        game_id = 800_000 + game
        pair = (home_teams[game], away_teams[game])
        for possession in range(2 * SYNTHETIC_POSSESSIONS):
            offence, defence = pair[possession % 2], pair[1 - possession % 2]
            period = 1 + (4 * possession) // (2 * SYNTHETIC_POSSESSIONS)
            for touch in range(int(rng.integers(1, SYNTHETIC_MAX_CATCHES + 1))):
                receiver = int(rng.choice(rosters[offence]))
                closest = int(rng.choice(rosters[defence]))
                assigned = closest if rng.random() < 0.7 else int(rng.choice(rosters[defence]))
                decided = bool(rng.random() < 1 / (1 + np.exp(-(np.log(0.18 / 0.82) + decided_effect[receiver]))))
                duration = 0.0 if decided else float(np.round(rng.gamma(1.6, 0.45) * np.exp(time_effect[receiver]), 2))
                weights = np.exp(base + decision_effect[receiver])
                decision = SYNTHETIC_DECISIONS[int(rng.choice(len(SYNTHETIC_DECISIONS), p=weights / weights.sum()))]
                gap = float(np.log1p(rng.gamma(4.0, 1.5)) + gap_effect[receiver])
                episode = f"{game_id}_{possession}_{touch}"
                records.append(
                    {
                        "episode_id": episode,
                        "gameId": game_id,
                        "receiverId": receiver,
                        "possessionId": possession,
                        "offTeamId": offence,
                        "defTeamId": defence,
                        "defenderId": closest,
                        "assigned_defenderId": assigned,
                        "T": duration,
                        "decided_at_catch": decided,
                        "decision": decision,
                        "censored": False,
                        "zone": SYNTHETIC_ZONES[int(rng.integers(0, len(SYNTHETIC_ZONES)))],
                        "preceding_action": SYNTHETIC_ACTIONS[int(rng.integers(0, len(SYNTHETIC_ACTIONS)))],
                        GAP_COLUMN: gap,
                        "shot_clock": float(rng.uniform(1, 24)),
                        "period": period,
                        "catch_receiver_detected": bool(rng.random() > 0.03),
                        "closest_detected": bool(rng.random() > 0.03),
                        "closest_distance_sigma": float(rng.uniform(0.3, 0.8)),
                    }
                )
                if not decided:
                    for row in range(min(int(duration / SYNTHETIC_STEP_S) + 1, SYNTHETIC_HORIZON_ROW + 1)):
                        other = rng.random() < 0.1
                        row_records.append(
                            {
                                "episode_id": episode,
                                "row": row,
                                "defenderId": float(int(rng.choice(rosters[defence])) if other else closest),
                                "assigned_defenderId": float(assigned),
                                "approach_speed": float(rng.normal(2.0 + closing_effect[closest], 3.0)),
                            }
                        )
                if decision == SHOOT:
                    shot_records.append({"playerId": receiver, "gameId": game_id, "catchAndShoot": bool(rng.random() < 0.6)})
    table = pd.DataFrame(records)
    table["cell"] = table["receiverId"].astype(str) + "|" + table["gameId"].astype(str)
    table["possession"] = table["gameId"].astype(str) + "|" + table["possessionId"].astype(str)
    dummies = pd.get_dummies(table[["zone", "preceding_action"]], prefix=["zone", "preceding"], drop_first=True).astype(float)
    table = pd.concat([table, dummies], axis=1)
    controls = (GAP_COLUMN, "shot_clock", *dummies.columns)
    rows = pd.DataFrame(row_records)
    closest_rows = rows[["episode_id", "row", "defenderId", "approach_speed"]]
    assigned_rows = rows.assign(defenderId=rows["assigned_defenderId"])[["episode_id", "row", "defenderId", "approach_speed"]]
    release = table.assign(T=np.round(table["T"] * 0.9, 2))
    shots = pd.DataFrame(shot_records)
    ten = shots.groupby("playerId")["catchAndShoot"].agg(["sum", "size"])
    season_players = sorted(set(everyone))
    season = pd.DataFrame({"player_id": season_players, "team_name": "synthetic"})
    extra_cns = rng.integers(10, 120, len(season_players))
    extra_od = rng.integers(10, 160, len(season_players))
    season["cns_attempts"] = ten["sum"].reindex(season_players).fillna(0).to_numpy(dtype=int) + extra_cns
    season["od_attempts"] = (ten["size"] - ten["sum"]).reindex(season_players).fillna(0).to_numpy(dtype=int) + extra_od
    drives = pd.DataFrame(
        {"player_id": season_players, "team_name": "synthetic", "total_drives": rng.integers(5, 200, len(season_players))}
    )
    names = {player: f"Synthetic {player}" for player in everyone}
    teams = {team: f"Synthetic team {team}" for team in rosters}
    return CardsData(
        {PRIMARY_DEFINITION: table, RELEASE_DEFINITION: release},
        {"closest": closest_rows, "assigned": assigned_rows},
        controls,
        SYNTHETIC_STEP_S,
        SYNTHETIC_HORIZON_ROW,
        names,
        teams,
        shots,
        season,
        drives,
        synthetic=seed,
    )
