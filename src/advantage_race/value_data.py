from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from advantage_race.acquisition import Transport, _source_bytes
from advantage_race.aliases import canonical_id
from advantage_race.episode_store import GameContext, game_context
from advantage_race.episodes import Tracks, _orientation_signs, _run_knots, causal_state
from advantage_race.geometry import distance_to_point, pair_geometry
from advantage_race.io_utils import write_bytes_atomic
from advantage_race.loaders import load_game_data
from advantage_race.paths import GamePaths

TOTAL_TEAM = "total"
AGGREGATE_NAMES = ("shots", "drives", "picks")
AGGREGATE_FILE = "data/aggregates/acb_{name}aggregates_20252026.csv"
ID_COLUMNS = ("competition_id", "season_id", "player_id", "team_id")
PLAYER_FOLDS = 10
DEFENDERS = 5
OK = "ok"
SCORING_TAGS = frozenset({"FGM", "AST2", "AST3"})
SCORING_TAGS_S1 = SCORING_TAGS | {"AST"}
SCORING_TAGS_S2 = SCORING_TAGS_S1 | {"ASTF"}
SCORING_DEFINITIONS = {"primary": SCORING_TAGS, "s1": SCORING_TAGS_S1, "s2": SCORING_TAGS_S2}
FOUL_TAG = "FOUL"
OFFENSIVE_FOUL_TAG = "FOU_O"
TWO_POINTS = 2
THREE_POINTS = 3
MADE_TAG = "FGM"
MADE_THREE_TAG = "FGM3"
ASSIST_TAG_POINTS = {"AST2": TWO_POINTS, "AST3": THREE_POINTS}
CLOSEOUT = "closeout"
SHOOTER_ROLE = "shooter"
DEFENDER_ROLE = "defender"
SHOOT = "shoot"
DRIVE = "drive"
PASS = "pass"
SHOT_COLUMNS = (
    "id",
    "gameId",
    "period",
    "startFrame",
    "shooterId",
    "offTeamId",
    "defTeamId",
    "chanceId",
    "possessionId",
    "three",
    "outcome",
    "fouled",
    "blocked",
    "dribblesBefore",
    "shotType",
    "complexShotType",
    "catchAndShoot",
    "contested",
    "shotQuality",
    "closestDefDist",
    "touchId",
    "shotClock",
)
POSITION_COLUMNS = ("id", "role", "x", "y", "sigma")
HOOP_COLUMNS = ("hoop_x", "hoop_y")
SHOT_FAMILIES = ("layup", "jumper", "post", "floater", "other")


@dataclass(frozen=True)
class CellTable:
    cells: pd.DataFrame
    dropped: dict[int, tuple[str, ...]]


@dataclass(frozen=True)
class ValueData:
    shots: pd.DataFrame
    drives: pd.DataFrame
    passes: pd.DataFrame
    shot_episodes: pd.DataFrame
    chances: pd.DataFrame
    free_throws: pd.DataFrame
    appearances: pd.Series
    season: dict[str, pd.DataFrame]
    total_rows: dict[str, dict[str, int]]
    keys: tuple[str, ...]
    gather_positions: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=list(POSITION_COLUMNS)))
    pass_positions: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=[*POSITION_COLUMNS, *HOOP_COLUMNS]))
    synthetic: str | None = None

    @property
    def population(self) -> pd.DataFrame:
        return self.shots[self.shots["reason"] == OK].reset_index(drop=True)


def aggregate_relative_path(name: str) -> str:
    return AGGREGATE_FILE.format(name=name)


def acquire_aggregates(cache_dir: Path, clone_dir: Path | None, transport: Transport) -> dict[str, Path]:
    paths = {}
    for name in AGGREGATE_NAMES:
        relative = aggregate_relative_path(name)
        destination = cache_dir / "aggregates" / Path(relative).name
        if not destination.is_file():
            write_bytes_atomic(destination, _source_bytes(relative, clone_dir, transport))
        paths[name] = destination
    return paths


def read_season_rows(path: Path, aliases: Mapping[int, int]) -> pd.DataFrame:
    rows = pd.read_csv(path)
    rows["player_id"] = rows["player_id"].map(lambda value: canonical_id(int(value), aliases))
    return rows


def count_columns(rows: pd.DataFrame) -> list[str]:
    names = []
    for name in rows.columns:
        if name in ID_COLUMNS or not pd.api.types.is_numeric_dtype(rows[name]):
            continue
        values = rows[name].dropna().to_numpy(dtype=float)
        if len(values) and np.array_equal(values, np.round(values)):
            names.append(name)
    return names


def total_row_check(rows: pd.DataFrame) -> dict[str, int]:
    columns = count_columns(rows)
    is_total = rows["team_name"] == TOTAL_TEAM
    totals = rows[is_total].groupby("player_id")[columns].sum()
    teams = rows[~is_total & rows["player_id"].isin(totals.index)].groupby("player_id")[columns].sum()
    equal = (teams.reindex(totals.index).fillna(0) == totals.fillna(0)).all(axis=1)
    return {"rows": int(len(rows)), "total_rows": int(is_total.sum()), "total_rows_equal_to_team_sums": int(equal.sum())}


def season_totals(rows: pd.DataFrame) -> pd.DataFrame:
    kept = rows[rows["team_name"] != TOTAL_TEAM]
    return kept.groupby("player_id")[count_columns(rows)].sum()


def box_score(shots: pd.DataFrame) -> pd.Series:
    return ~(shots["fouled"].astype(bool) & ~shots["outcome"].astype(bool))


def ten_game_split(shots: pd.DataFrame, flag: str, three: bool) -> pd.DataFrame:
    part = shots[(shots["three"].astype(bool) == three) & box_score(shots) & shots[flag].notna()]
    value = part[flag].astype(bool)
    made = part["outcome"].astype(bool)
    table = pd.DataFrame(
        {
            "n_1": (~value).astype(int),
            "y_1": (~value & made).astype(int),
            "n_0": value.astype(int),
            "y_0": (value & made).astype(int),
        }
    )
    return table.groupby(part["shooterId"].astype(int)).sum()


def _failures(net: pd.DataFrame, pairs: Sequence[tuple[str, str]]) -> dict[int, list[str]]:
    failures: dict[int, list[str]] = {}
    for trials, successes in pairs:
        below = (net[trials] < 0) | (net[successes] < 0)
        above = net[successes] > net[trials]
        for player in net.index[below]:
            failures.setdefault(int(player), []).append(f"season {trials} or {successes} below the ten-game count")
        for player in net.index[above & ~below]:
            failures.setdefault(int(player), []).append(f"{successes} above {trials} after the subtraction")
    return failures


def _appearance_failures(games_played: pd.Series, appearances: pd.Series | None) -> dict[int, list[str]]:
    if appearances is None:
        return {}
    played = games_played.reindex(appearances.index)
    short = played.notna() & (played < appearances)
    return {int(player): ["season games played below the ten-game appearances"] for player in appearances.index[short]}


def two_cell_table(
    season: pd.DataFrame,
    shots: pd.DataFrame,
    flag: str,
    exposed: str,
    reference: str,
    value: str,
    appearances: pd.Series | None = None,
) -> CellTable:
    ten = ten_game_split(shots, flag, value == "three").reindex(season.index).fillna(0).astype(int)
    flipped = flag == "catchAndShoot"
    ten_exposed = ten[["n_0", "y_0"]] if flipped else ten[["n_1", "y_1"]]
    ten_reference = ten[["n_1", "y_1"]] if flipped else ten[["n_0", "y_0"]]
    net = pd.DataFrame(
        {
            "n_1": season[f"{exposed}_{value}_attempts"] - ten_exposed.iloc[:, 0],
            "y_1": season[f"{exposed}_{value}_mades"] - ten_exposed.iloc[:, 1],
            "n_0": season[f"{reference}_{value}_attempts"] - ten_reference.iloc[:, 0],
            "y_0": season[f"{reference}_{value}_mades"] - ten_reference.iloc[:, 1],
        }
    ).astype(int)
    failures = _failures(net, (("n_1", "y_1"), ("n_0", "y_0")))
    for player, reasons in _appearance_failures(season["games_played"], appearances).items():
        if player in net.index:
            failures.setdefault(player, []).extend(reasons)
    kept = net.drop(index=[player for player in failures if player in net.index])
    return CellTable(kept, {player: tuple(reasons) for player, reasons in sorted(failures.items())})


def label_cells(season: pd.DataFrame, shots: pd.DataFrame, value: str, appearances: pd.Series | None = None) -> CellTable:
    return two_cell_table(season, shots, "contested", "uncontested", "contested", value, appearances)


def catch_and_shoot_cells(season: pd.DataFrame, shots: pd.DataFrame, appearances: pd.Series | None = None) -> CellTable:
    return two_cell_table(season, shots, "catchAndShoot", "cns", "od", "three", appearances)


def cell_counts(cells: pd.DataFrame) -> dict[str, int]:
    attempts = cells["n_1"] + cells["n_0"]
    both = (cells["n_1"] > 0) & (cells["n_0"] > 0)
    one = (attempts > 0) & ~both
    return {
        "players": int(len(cells)),
        "attempts_exposed": int(cells["n_1"].sum()),
        "attempts_reference": int(cells["n_0"].sum()),
        "attempts": int(attempts.sum()),
        "both_cells": int(both.sum()),
        "one_cell": int(one.sum()),
        "no_cell": int((attempts == 0).sum()),
        "attempts_both_cells": int(attempts[both].sum()),
        "attempts_one_cell": int(attempts[one].sum()),
    }


def player_folds(player_ids: Iterable[int], folds: int = PLAYER_FOLDS) -> pd.Series:
    ordered = sorted(int(player) for player in player_ids)
    return pd.Series(np.arange(len(ordered)) % folds, index=pd.Index(ordered, name="player_id"), name="fold")


def shot_family(shot_type: pd.Series) -> pd.Series:
    text = shot_type.fillna("").astype(str).str.lower()
    family = pd.Series("other", index=shot_type.index)
    for name in ("layup", "post", "floater"):
        family[text.str.contains(name)] = name
    family[text.str.contains("jump")] = "jumper"
    return family


def release_state(
    tracks: Tracks, runs: pd.DataFrame, shot: Any, sign: float, frame_rate: float, hoop: tuple[float, float]
) -> dict[str, Any]:
    empty: dict[str, Any] = {
        "reason": None,
        "gap": np.nan,
        "gap_sigma": np.nan,
        "gap_defender": np.nan,
        "hoop_distance": np.nan,
        "n_defenders": 0,
        "release_knot": np.nan,
        "shooter_detected": None,
        "defender_detected": None,
        "closing_speed": np.nan,
        "positions": (),
    }
    stamp = float(shot["startFrame"])
    knots = _run_knots(runs, stamp)
    if knots is None:
        return {**empty, "reason": "keyframe_cadence_undetected"}
    lower = knots[knots <= stamp]
    if len(lower) < 2:
        return {**empty, "reason": "no_keyframe_before_release"}
    knot = np.array([lower[-1]])
    previous = np.array([lower[-2]])
    rows = tracks.rows_between(int(np.floor(previous[0])) - 1, int(np.floor(knot[0])))
    shooter_rows = rows[rows["playerId"] == int(shot["shooterId"])]
    if shooter_rows.empty or not np.isfinite(sign):
        return {**empty, "reason": "shooter_untracked_or_no_direction", "release_knot": knot[0]}
    shooter = causal_state(shooter_rows.set_index("frameIdx"), knot, previous, frame_rate, sign)
    if not bool(shooter["present"].iloc[0]):
        return {**empty, "reason": "shooter_untracked_or_no_direction", "release_knot": knot[0]}
    found = []
    for defender_id, group in rows[rows["teamId"] == int(shot["defTeamId"])].groupby("playerId"):
        state = causal_state(group.set_index("frameIdx"), knot, previous, frame_rate, sign)
        if bool(state["present"].iloc[0]):
            gap = float(np.hypot(state["x"].iloc[0] - shooter["x"].iloc[0], state["y"].iloc[0] - shooter["y"].iloc[0]))
            sigma = float(np.hypot(state["sigma"].iloc[0], shooter["sigma"].iloc[0]))
            found.append((gap, sigma, int(defender_id), bool(state["isDetected"].iloc[0]), _position(state)))
    found.sort(key=lambda item: item[:3])
    result = {
        **empty,
        "n_defenders": len(found),
        "release_knot": knot[0],
        "hoop_distance": float(distance_to_point(shooter["x"], shooter["y"], *hoop)[0]),
        "shooter_detected": bool(shooter["isDetected"].iloc[0]),
    }
    if len(found) != DEFENDERS:
        return {**result, "reason": "fewer_than_five_defenders"}
    closest = found[0]
    return {
        **result,
        "reason": OK,
        "gap": closest[0],
        "gap_sigma": closest[1],
        "gap_defender": closest[2],
        "defender_detected": closest[3],
        "closing_speed": _closing_speed(_position(shooter), closest[4]),
        "positions": (
            (SHOOTER_ROLE, *_position(shooter)[:2], _position(shooter)[4]),
            *((DEFENDER_ROLE, *item[4][:2], item[4][4]) for item in found),
        ),
    }


def _position(state: pd.DataFrame) -> tuple[float, float, float, float, float]:
    return tuple(float(state[name].iloc[0]) for name in ("x", "y", "vx", "vy", "sigma"))


def _closing_speed(shooter: tuple[float, ...], defender: tuple[float, ...]) -> float:
    geometry = pair_geometry(tuple(np.array([value]) for value in shooter), tuple(np.array([value]) for value in defender), (0.0, 0.0))
    return float(geometry.approach_speed[0])


def release_positions(shots: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {"id": shot_id, "role": role, "x": x, "y": y, "sigma": sigma}
        for shot_id, positions in zip(shots["id"], shots["positions"], strict=True)
        for role, x, y, sigma in positions
    ]
    return pd.DataFrame(rows, columns=list(POSITION_COLUMNS))


def keyframe_positions(panel: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    rows = panel.merge(keys[["id", "episode_id", "covariate_frame"]], on=["episode_id", "covariate_frame"])
    rows = rows[np.isfinite(rows["distance"].to_numpy(dtype=float))]
    receivers = rows.drop_duplicates("id")
    parts = [
        pd.DataFrame(
            {
                "id": chosen["id"].to_numpy(),
                "role": role,
                "x": chosen[f"{prefix}_x"].to_numpy(dtype=float),
                "y": chosen[f"{prefix}_y"].to_numpy(dtype=float),
                "sigma": chosen[f"{prefix}_sigma"].to_numpy(dtype=float),
            }
        )
        for role, prefix, chosen in ((SHOOTER_ROLE, "receiver", receivers), (DEFENDER_ROLE, "defender", rows))
    ]
    return pd.concat(parts, ignore_index=True)[list(POSITION_COLUMNS)]


def gather_positions(shots: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    kept = shots[shots["gather_gap"].notna() & shots["gather_frame"].notna()]
    keys = pd.DataFrame(
        {"id": kept["id"].to_numpy(), "episode_id": kept["episode_id"].to_numpy(), "covariate_frame": kept["gather_frame"].to_numpy()}
    )
    return keyframe_positions(panel, keys.astype({"covariate_frame": panel["covariate_frame"].dtype}))


def pass_positions(passes: pd.DataFrame, panel: pd.DataFrame, hoops: Mapping[Any, tuple[float, float]]) -> pd.DataFrame:
    kept = passes[~passes["next_missing"].astype(bool) & passes["next_episode_id"].notna()]
    first = panel.groupby("episode_id")["covariate_frame"].min()
    keys = pd.DataFrame(
        {
            "id": kept["episode_id"].to_numpy(),
            "episode_id": kept["next_episode_id"].to_numpy(),
            "covariate_frame": first.reindex(kept["next_episode_id"]).to_numpy(),
        }
    ).dropna(subset=["covariate_frame"])
    positions = keyframe_positions(panel, keys.astype({"covariate_frame": panel["covariate_frame"].dtype}))
    games = kept.set_index("episode_id")["gameId"].reindex(positions["id"]).to_numpy()
    return positions.assign(hoop_x=[float(hoops[game][0]) for game in games], hoop_y=[float(hoops[game][1]) for game in games])


def game_shots(context: GameContext) -> pd.DataFrame:
    tracks = Tracks(context.players, context.frames)
    signs = _orientation_signs(context.directions)
    shots = context.events["shots"]
    hoop = (context.hoop.x, context.hoop.y)
    states = [
        release_state(
            tracks, context.runs, shot, signs.get((int(shot["period"]), int(shot["offTeamId"])), np.nan), context.frame_rate, hoop
        )
        for _, shot in shots.iterrows()
    ]
    table = pd.concat(
        [shots[[name for name in SHOT_COLUMNS if name in shots.columns]].reset_index(drop=True), pd.DataFrame(states)], axis=1
    )
    return with_free_throws(table, context.events.get("free_throws", pd.DataFrame()))


def with_free_throws(shots: pd.DataFrame, free_throws: pd.DataFrame) -> pd.DataFrame:
    table = shots.copy()
    table["ft_attempts"] = 0
    table["ft_made"] = 0
    if free_throws.empty or "shotId" not in free_throws.columns:
        return table
    linked = free_throws.dropna(subset=["shotId"]).groupby("shotId")["outcome"].agg(ft_attempts="size", ft_made="sum")
    table["ft_attempts"] = table["id"].map(linked["ft_attempts"]).fillna(0).astype(int)
    table["ft_made"] = table["id"].map(linked["ft_made"]).fillna(0).astype(int)
    return table


def gather_states(shots: pd.DataFrame, episodes: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    decisions = episodes[(episodes["risk"] == SHOOT) & episodes["shotId"].notna()]
    by_shot = decisions.drop_duplicates("shotId").set_index("shotId")
    table = shots.copy()
    table["episode_id"] = table["id"].map(by_shot["episode_id"])
    table["gather_gap"] = np.nan
    table["gather_hoop_distance"] = np.nan
    table["gather_frame"] = np.nan
    closest = panel[panel["closest"]].sort_values(["episode_id", "covariate_frame"])
    groups = {episode_id: rows for episode_id, rows in closest.groupby("episode_id")}
    for index, shot in table[table["episode_id"].notna()].iterrows():
        episode = by_shot.loc[shot["id"]]
        rows = groups.get(episode["episode_id"])
        if rows is None or pd.isna(episode["decision_shot_commit_frame"]):
            continue
        at_gather = rows[rows["covariate_frame"] <= episode["decision_shot_commit_frame"]]
        at_release = rows[rows["covariate_frame"] <= episode["decision_shot_frame"]]
        if len(at_gather) and len(at_release):
            table.loc[index, "gather_gap"] = float(at_gather["distance"].iloc[-1])
            table.loc[index, "gather_hoop_distance"] = float(at_gather["receiver_hoop_distance"].iloc[-1])
            table.loc[index, "gather_frame"] = float(at_gather["covariate_frame"].iloc[-1])
    return table


def tag_set(tags: object) -> frozenset[str]:
    if tags is None or isinstance(tags, float):
        return frozenset()
    return frozenset(str(item) for item in tags)


def has_tag(tags: object, names: Collection[str]) -> bool:
    return bool(tag_set(tags) & set(names))


def tag_points(tags: object) -> int:
    present = tag_set(tags)
    own = (THREE_POINTS if MADE_THREE_TAG in present else TWO_POINTS) if MADE_TAG in present else 0
    return own + sum(points for name, points in ASSIST_TAG_POINTS.items() if name in present)


def chance_horizons(chances: pd.DataFrame) -> pd.DataFrame:
    ordered = chances.sort_values(["gameId", "possessionId", "startFrame"])
    later = ordered.groupby(["gameId", "possessionId"])["ptsScored"].transform(lambda values: values[::-1].cumsum()[::-1])
    position = ordered.groupby(["gameId", "possessionId"]).cumcount()
    size = ordered.groupby(["gameId", "possessionId"])["id"].transform("size")
    table = pd.DataFrame(
        {
            "gameId": ordered["gameId"],
            "chanceId": ordered["id"],
            "chance_points": ordered["ptsScored"].astype(float),
            "possession_points": later.astype(float),
            "last_chance": position == size - 1,
            "transition": ordered["transition"] if "transition" in ordered.columns else np.nan,
        }
    )
    return table.set_index(["gameId", "chanceId"])


def drive_table(drives: pd.DataFrame, chances: pd.DataFrame, free_throws: pd.DataFrame) -> pd.DataFrame:
    table = drives.reset_index(drop=True).copy()
    tags = table["bhrOutcomes"]
    for name, names in SCORING_DEFINITIONS.items():
        table[f"scoring_{name}"] = tags.map(lambda value, names=names: has_tag(value, names))
    table["fouled"] = tags.map(lambda value: has_tag(value, {FOUL_TAG}) and not has_tag(value, {OFFENSIVE_FOUL_TAG}))
    made = free_throws[free_throws["outcome"].astype(bool)] if len(free_throws) else free_throws
    own = made.groupby(["gameId", "chanceId", "shooterId"]).size() if len(made) else pd.Series(dtype=float)
    keys = pd.MultiIndex.from_frame(table[["gameId", "chanceId", "ballhandlerId"]])
    table["own_free_throws"] = own.reindex(keys).fillna(0).to_numpy(dtype=int) if len(own) else 0
    table["field_points"] = tags.map(tag_points).astype(int)
    table["direct_points"] = table["field_points"] + table["own_free_throws"]
    horizons = chance_horizons(chances).reindex(pd.MultiIndex.from_frame(table[["gameId", "chanceId"]]))
    table["chance_points"] = horizons["chance_points"].to_numpy()
    table["possession_points"] = horizons["possession_points"].to_numpy()
    table["closeout_origin"] = table["category"] == CLOSEOUT
    return table


def drive_subtraction(drives: pd.DataFrame) -> pd.DataFrame:
    driver = drives["ballhandlerId"].astype(int)
    per_drive = pd.DataFrame(
        {
            "total_drives": 1,
            "scoring_primary": drives["scoring_primary"].astype(int),
            "scoring_s1": drives["scoring_s1"].astype(int),
            "scoring_s2": drives["scoring_s2"].astype(int),
            "fouls": drives["fouled"].astype(int),
            "points": drives["field_points"],
            "category_closeout_count": drives["closeout_origin"].astype(int),
        }
    )
    table = per_drive.groupby(driver).sum()
    distinct = drives.drop_duplicates(["gameId", "chanceId", "ballhandlerId"])
    table["ft_mades_in_drive"] = (
        distinct.groupby(distinct["ballhandlerId"].astype(int))["own_free_throws"].sum().reindex(table.index).fillna(0)
    )
    return table.astype(int)


def drive_totals(
    season: pd.DataFrame,
    drives: pd.DataFrame,
    definition: str = "primary",
    check_fouls: bool = False,
    appearances: pd.Series | None = None,
) -> CellTable:
    ten = drive_subtraction(drives).reindex(season.index).fillna(0).astype(int)
    net = pd.DataFrame(
        {
            "n": season["total_drives"] - ten["total_drives"],
            "s": season["made_baskets"] + season["assists"] - ten[f"scoring_{definition}"],
            "fouls": season["fouls"] - ten["fouls"],
            "points": season["points"] - ten["points"],
            "ft_mades": season["ft_mades_in_drive"] - ten["ft_mades_in_drive"],
            "closeout": season["category_closeout_count"] - ten["category_closeout_count"],
            "pick": season["category_pick_count"],
            "turnover": season["end_type_turnover_count"],
            "kickout": season["end_type_kickout_count"],
            "season_points": season["points"],
            "season_drives": season["total_drives"],
        }
    ).astype(int)
    pairs = [("n", "s"), ("n", "closeout"), *([("n", "fouls")] if check_fouls else [])]
    failures = _failures(net, pairs)
    for column in ("points", "ft_mades"):
        for player in net.index[net[column] < 0]:
            failures.setdefault(int(player), []).append(f"season {column} below the ten-game count")
    for player, reasons in _appearance_failures(season["games_played"], appearances).items():
        if player in net.index:
            failures.setdefault(player, []).extend(reasons)
    kept = net.drop(index=[player for player in failures if player in net.index])
    return CellTable(kept, {player: tuple(dict.fromkeys(reasons)) for player, reasons in sorted(failures.items())})


def pass_table(episodes: pd.DataFrame, passes: pd.DataFrame) -> pd.DataFrame:
    table = episodes[episodes["risk"] == PASS].copy()
    outgoing = (
        passes[passes["touchId"].isin(table["touchId"])].sort_values("startFrame").drop_duplicates(["gameId", "touchId"], keep="last")
    )
    receiving = episodes.drop_duplicates(["gameId", "passId"]).set_index(["gameId", "passId"])
    next_keys = pd.MultiIndex.from_frame(outgoing[["gameId", "id"]])
    state = receiving.reindex(next_keys)[["closest_distance", "catch_hoop_distance", "episode_id"]]
    state.index = pd.MultiIndex.from_frame(outgoing[["gameId", "touchId"]])
    joined = state.reindex(pd.MultiIndex.from_frame(table[["gameId", "touchId"]]))
    table["next_gap"] = joined["closest_distance"].to_numpy()
    table["next_hoop_distance"] = joined["catch_hoop_distance"].to_numpy()
    table["next_missing"] = table["next_gap"].isna() | table["next_hoop_distance"].isna()
    table["next_episode_id"] = joined["episode_id"].to_numpy()
    columns = [
        "episode_id",
        "gameId",
        "chanceId",
        "possessionId",
        "receiverId",
        "shot_clock",
        "chance_points_after_catch",
        "possession_points_after_catch",
        "next_gap",
        "next_hoop_distance",
        "next_missing",
        "next_episode_id",
    ]
    return table[columns].reset_index(drop=True)


def shot_episode_table(episodes: pd.DataFrame, shots: pd.DataFrame, free_throws: pd.DataFrame, chances: pd.DataFrame) -> pd.DataFrame:
    decisions = episodes[(episodes["risk"] == SHOOT) & episodes["shotId"].notna()].copy()
    rows = shots.drop_duplicates("id").set_index("id").reindex(decisions["shotId"])
    table = pd.DataFrame(
        {
            "episode_id": decisions["episode_id"].to_numpy(),
            "gameId": decisions["gameId"].to_numpy(),
            "shotId": decisions["shotId"].to_numpy(),
            "three": rows["three"].astype(bool).to_numpy(),
            "made": rows["outcome"].astype(bool).to_numpy(),
            "fouled": rows["fouled"].astype(bool).to_numpy(),
            "gap": rows["gap"].to_numpy(dtype=float) if "gap" in rows.columns else np.nan,
            "chance_points": decisions["chance_points_after_catch"].to_numpy(dtype=float),
            "possession_points": decisions["possession_points_after_catch"].to_numpy(dtype=float),
        }
    )
    horizons = chance_horizons(chances).reindex(pd.MultiIndex.from_frame(decisions[["gameId", "chanceId"]]))
    table["continuing"] = ~horizons["last_chance"].fillna(True).to_numpy(dtype=bool)
    moved = np.zeros(len(table))
    if len(free_throws):
        made = free_throws[free_throws["outcome"].astype(bool) & free_throws["shotId"].notna()]
        shot_keys = rows[["chanceId", "possessionId"]].set_axis(decisions["shotId"].to_numpy())
        elsewhere = made[
            (made["chanceId"].to_numpy() != shot_keys["chanceId"].reindex(made["shotId"]).to_numpy())
            & (made["possessionId"].to_numpy() == shot_keys["possessionId"].reindex(made["shotId"]).to_numpy())
        ]
        moved = decisions["shotId"].map(elsewhere.groupby("shotId").size()).fillna(0).to_numpy(dtype=float)
    table["own_free_throws_elsewhere"] = moved
    table["later_points"] = table["possession_points"] - table["chance_points"] - moved
    return table


def appearances(chance_players: Sequence[pd.DataFrame]) -> pd.Series:
    rows = pd.concat([table[["gameId", "playerId"]] for table in chance_players], ignore_index=True).drop_duplicates()
    return rows.groupby(rows["playerId"].astype(int))["gameId"].nunique()


def load_contexts(cache_dir: Path, game_ids: Sequence[int], aliases: Mapping[int, int]) -> list[GameContext]:
    contexts = []
    for game_id in game_ids:
        paths = GamePaths(cache_dir, game_id)
        contexts.append(game_context(paths, load_game_data(paths, dict(aliases)), dict(aliases)))
    return contexts


def _events(contexts: Sequence[GameContext], name: str) -> pd.DataFrame:
    return pd.concat([context.events[name] for context in contexts], ignore_index=True)


def build_value_data(
    contexts: Sequence[GameContext],
    episodes: pd.DataFrame,
    panel: pd.DataFrame,
    aggregate_paths: Mapping[str, Path],
    aliases: Mapping[int, int],
    keys: Sequence[str],
) -> ValueData:
    chances = _events(contexts, "chances")
    free_throws = _events(contexts, "free_throws")
    shots = gather_states(pd.concat([game_shots(context) for context in contexts], ignore_index=True), episodes, panel)
    shots["box"] = box_score(shots)
    shots["family"] = shot_family(shots["shotType"])
    horizons = chance_horizons(chances).reindex(pd.MultiIndex.from_frame(shots[["gameId", "chanceId"]]))
    shots["transition"] = horizons["transition"].to_numpy()
    rows = {name: read_season_rows(path, aliases) for name, path in aggregate_paths.items()}
    passes = pass_table(episodes, _events(contexts, "passes"))
    hoops = {context.game_id: (context.hoop.x, context.hoop.y) for context in contexts}
    return ValueData(
        shots=shots,
        drives=drive_table(_events(contexts, "drives"), chances, free_throws),
        passes=passes,
        shot_episodes=shot_episode_table(episodes, shots, free_throws, chances),
        chances=chances,
        free_throws=free_throws,
        appearances=appearances([context.events["chance_players"] for context in contexts]),
        season={name: season_totals(table) for name, table in rows.items()},
        total_rows={name: total_row_check(table) for name, table in rows.items()},
        keys=tuple(keys),
        gather_positions=gather_positions(shots, panel),
        pass_positions=pass_positions(passes, panel, hoops),
    )
