from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from advantage_race.breakpoints import onset_breakpoint, valley_breakpoints
from advantage_race.geometry import distance_to_point, pair_geometry, speed_toward_point
from advantage_race.guarding import (
    HOOP_ORIGIN,
    GuardingWeights,
    canonical_position,
    fit_guarding_weights,
    guarding_samples,
    hoop_centred,
)
from advantage_race.keyframes import knot_times
from advantage_race.orientation import Hoop
from advantage_race.zones import RegionClassifier, fit_region_classifier, labelled_points

SHOOT = "shoot"
PASS = "pass"
DRIVE = "drive"
DRIBBLE = "dribble"
OTHER = "other"
CENSORED = "censored"
RISKS = (SHOOT, PASS, DRIVE, DRIBBLE, OTHER)
TOUCH_END = "touch_end"

END_TYPE_RISK = {
    "shot": SHOOT,
    "shooting_foul": SHOOT,
    "pass": PASS,
    "handoff": PASS,
    "drive": DRIVE,
    "dribble": DRIBBLE,
    "isolation": OTHER,
    "post": OTHER,
    "turnover": OTHER,
    "foul_drawn": OTHER,
    "offensive_foul": OTHER,
    TOUCH_END: OTHER,
}
END_TYPE_PRIORITY = {end_type: rank for rank, end_type in enumerate(END_TYPE_RISK)}
NON_TERMINAL_FOR_ACTION = frozenset({"dribble", "isolation", "post"})
REFINED_FRAME_TYPES = ("pass", "handoff", "drive", "dribble")
OFFSET_KINDS = ("catch", "incoming_pass_release", *REFINED_FRAME_TYPES, "shot_gather")
LINK_FRAME_COLUMNS = {
    "shots": "startFrame",
    "passes": "startFrame",
    "drives": "startFrame",
    "dribbles": "frame",
    "isolations": "startFrame",
    "posts": "startFrame",
    "fouls": "frame",
    "turnovers": "frame",
}
ROLLAND_CATCH_RADIUS_FT = 1.6
SHOT_OUTCOME_POINTS = {True: 3, False: 2}
PRECEDING_FAMILIES = {
    "picks": ("frame", ("ballhandlerId", "screenerId")),
    "handoffs": ("frame", ("receiverId", "setterId")),
    "off_ball_screens": ("frame", ("cutterId", "screenerId")),
    "drives": ("startFrame", ("ballhandlerId",)),
}
SOURCE_TRACKING = "tracking"
SOURCE_FALLBACK = "stamp_plus_median_offset"
SOURCE_EVENT = "event"
CATCH_ROLLAND = "rolland_radius"
CATCH_APPROACH_END = "approach_end"
POST_HOC_PREFIX = "post_"
TIMEOUT_OUTCOME = "TMO"


@dataclass(frozen=True)
class OutcomeDefinition:
    name: str
    prefix: str
    frame_column: str
    excluded: frozenset[str]


DEFINITIONS = (
    OutcomeDefinition("primary", "", "frame", frozenset()),
    OutcomeDefinition("action", "action_", "frame", NON_TERMINAL_FOR_ACTION),
    OutcomeDefinition("commit", "commit_", "commit_frame", frozenset()),
)

AT_CATCH_COVARIATES = (
    "period",
    "offense_is_home",
    "catch_x",
    "catch_y",
    "catch_sigma",
    "catch_receiver_detected",
    "catch_receiver_speed",
    "catch_hoop_distance",
    "catch_hoopward_speed",
    "catch_region",
    "catch_n_defenders",
    "closest_defenderId",
    "closest_distance",
    "closest_distance_sigma",
    "closest_approach_speed",
    "closest_angle",
    "closest_detected",
    "assigned_defenderId",
    "assigned_distance",
    "assigned_distance_sigma",
    "assigned_approach_speed",
    "assigned_angle",
    "assigned_is_closest",
    "catch_n_matchup_defenders",
    "catch_n_help",
    "catch_ball_pred_error",
    "pass_distance_event",
    "pass_distance_tracking",
    "pass_flight_s",
    "pass_flight_event_s",
    "pass_ball_z_max",
    "pass_ball_z_min",
    "pass_inbounds",
    "pass_backcourt",
    *(f"n_{family}_before" for family in PRECEDING_FAMILIES),
    *(f"{family}_seconds_before" for family in PRECEDING_FAMILIES),
    *(f"{family}_receiver_involved" for family in PRECEDING_FAMILIES),
    "passer_drove",
    "shot_clock",
    "shot_clock_source",
    "game_clock",
    "offense_score",
    "defense_score",
    "score_margin",
)

PANEL_COVARIATES = (
    "receiver_x",
    "receiver_y",
    "receiver_vx",
    "receiver_vy",
    "receiver_speed",
    "receiver_sigma",
    "receiver_detected",
    "receiver_detection_switch",
    "receiver_present",
    "receiver_hoop_distance",
    "receiver_hoop_distance_sigma",
    "receiver_hoopward_speed",
    "receiver_region",
    "n_defenders",
    "n_matchup_defenders",
    "defender_x",
    "defender_y",
    "defender_vx",
    "defender_vy",
    "defender_speed",
    "defender_sigma",
    "defender_detected",
    "defender_detection_switch",
    "defender_present",
    "distance",
    "distance_sigma",
    "approach_speed",
    "angle_to_hoop_line",
    "angle_sigma",
    "matchup_assigned",
    "assigned",
    "franks_residual",
    "franks_guard",
    "help",
    "closest",
)


class EpisodeBuildError(ValueError):
    pass


@dataclass(frozen=True)
class GameContext:
    game_id: int
    events: dict[str, pd.DataFrame]
    frames: pd.DataFrame
    players: pd.DataFrame
    runs: pd.DataFrame
    frame_rate: float
    directions: pd.DataFrame
    hoop: Hoop
    home_team_id: int


@dataclass(frozen=True)
class ParameterSamples:
    guarding: pd.DataFrame
    regions: pd.DataFrame
    offsets: pd.DataFrame


@dataclass(frozen=True)
class EpisodeParameters:
    weights: GuardingWeights
    classifier: RegionClassifier
    offsets: dict[str, float]


@dataclass(frozen=True)
class GameEpisodes:
    episodes: pd.DataFrame
    panel: pd.DataFrame
    exclusions: pd.DataFrame
    offsets: dict[str, float] = field(default_factory=dict)
    guarding: dict[str, float] = field(default_factory=dict)
    parameters: EpisodeParameters | None = None
    samples: ParameterSamples | None = None


def offset_samples(kind: str, refined: pd.Series, stamps: pd.Series) -> pd.DataFrame:
    difference = (refined.astype(float) - stamps.astype(float)).dropna()
    return pd.DataFrame({"kind": kind, "difference": difference.to_numpy(dtype=float)})


def _median_difference(samples: pd.DataFrame) -> float:
    return float(samples["difference"].median()) if len(samples) else np.nan


def fit_episode_parameters(samples: Iterable[ParameterSamples]) -> EpisodeParameters:
    pooled = list(samples)
    offsets = pd.concat([part.offsets for part in pooled], ignore_index=True)
    return EpisodeParameters(
        fit_guarding_weights(pd.concat([part.guarding for part in pooled], ignore_index=True), HOOP_ORIGIN),
        fit_region_classifier(pd.concat([part.regions for part in pooled], ignore_index=True)),
        {kind: _median_difference(offsets[offsets["kind"] == kind]) for kind in OFFSET_KINDS},
    )


def _offset(parameters: EpisodeParameters | None, kind: str, samples: pd.DataFrame) -> float:
    return parameters.offsets[kind] if parameters is not None else _median_difference(samples)


def _table(events: dict[str, pd.DataFrame], family: str) -> pd.DataFrame:
    table = events.get(family)
    return table if table is not None else pd.DataFrame()


def catch_candidates(touches: pd.DataFrame, passes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    completed = passes[passes["complete"].eq(True)]
    incoming = completed[["id", "startFrame", "endFrame", "receiverId", "passerId", "touchId", "distance", "inbounds", "backcourt"]]
    incoming = incoming.rename(
        columns={
            "id": "passId",
            "startFrame": "pass_stamp",
            "endFrame": "catch_stamp",
            "touchId": "passer_touchId",
            "distance": "pass_distance_event",
        }
    )
    merged = touches.merge(
        incoming,
        left_on=["startFrame", "playerId"],
        right_on=["catch_stamp", "receiverId"],
        how="inner",
        validate="one_to_one",
    )
    unmatched = completed[~completed["id"].isin(merged["passId"])]
    return merged, unmatched


def _orientation_signs(directions: pd.DataFrame) -> dict[tuple[int, int], float]:
    return {
        (int(row.period), int(row.teamId)): (np.nan if pd.isna(row.flip) else (-1.0 if bool(row.flip) else 1.0))
        for row in directions.itertuples()
    }


class Tracks:
    def __init__(self, players: pd.DataFrame, frames: pd.DataFrame) -> None:
        ordered = players.sort_values(["playerId", "frameIdx"])
        self.by_player = {int(pid): group.set_index("frameIdx") for pid, group in ordered.groupby("playerId", sort=False)}
        self.by_frame = players.sort_values("frameIdx").reset_index(drop=True)
        self.frame_index = self.by_frame["frameIdx"].to_numpy()
        self.ball = frames.set_index("frameIdx").sort_index()

    def player(self, player_id: int, first: int, last: int) -> pd.DataFrame:
        table = self.by_player.get(int(player_id))
        if table is None:
            return pd.DataFrame()
        return table.loc[first:last]

    def rows_between(self, first: int, last: int) -> pd.DataFrame:
        start = int(np.searchsorted(self.frame_index, first, side="left"))
        end = int(np.searchsorted(self.frame_index, last, side="right"))
        return self.by_frame.iloc[start:end]

    def ball_player_distance(self, player_id: int, first: int, last: int) -> pd.Series:
        track = self.player(player_id, first, last)
        if track.empty:
            return pd.Series(dtype=float)
        ball = self.ball.loc[first:last, ["ball_x", "ball_y"]]
        joined = track[["x", "y"]].join(ball, how="inner")
        return pd.Series(np.hypot(joined["ball_x"] - joined["x"], joined["ball_y"] - joined["y"]), index=joined.index).dropna()

    def ball_height(self, first: int, last: int) -> pd.Series:
        return self.ball.loc[first:last, "ball_z"].dropna()


def handoff_setter_touches(handoffs: pd.DataFrame, touches: pd.DataFrame) -> pd.DataFrame:
    if handoffs.empty or touches.empty or "touchId" not in handoffs.columns:
        return pd.DataFrame(columns=[*handoffs.columns, "setter_touchId", "handoff_touch_start"])
    ordered = touches.sort_values(["chanceId", "startFrame"])
    previous = ordered.groupby("chanceId")[["id", "playerId"]].shift(1)
    lookup = pd.DataFrame(
        {
            "previous_id": previous["id"].to_numpy(),
            "previous_player": previous["playerId"].to_numpy(),
            "start": ordered["startFrame"].to_numpy(),
        },
        index=ordered["id"].to_numpy(),
    )
    linked = handoffs.join(lookup, on="touchId")
    setter = linked["previous_player"].eq(linked["setterId"])
    return linked[setter].assign(setter_touchId=linked.loc[setter, "previous_id"], handoff_touch_start=linked.loc[setter, "start"])


def consistent_links(table: pd.DataFrame, touches: pd.DataFrame, frame_column: str) -> pd.Series:
    touch = touches.set_index("id")[["chanceId", "startFrame", "endFrame"]].reindex(table["touchId"])
    same_chance = table["chanceId"].to_numpy() == touch["chanceId"].to_numpy()
    frames = table[frame_column].astype(float).to_numpy()
    inside = (frames >= touch["startFrame"].to_numpy(dtype=float)) & (frames <= touch["endFrame"].to_numpy(dtype=float))
    return pd.Series(same_chance | inside, index=table.index)


def receiver_events(touch_ids: Iterable[str], touches: pd.DataFrame, events: dict[str, pd.DataFrame]) -> pd.DataFrame:
    ids = set(touch_ids)
    owner = touches.set_index("id")[["playerId", "endFrame"]]
    rows: list[pd.DataFrame] = []

    def add(table: pd.DataFrame, frame_column: str, end_type: str, touch_column: str = "touchId") -> None:
        if table.empty:
            return
        rows.append(
            pd.DataFrame(
                {
                    "touchId": table[touch_column].to_numpy(),
                    "end_type": end_type,
                    "stamp": table[frame_column].astype(float).to_numpy(),
                    "event_id": table["id"].astype(str).to_numpy(),
                }
            )
        )

    def linked(family: str) -> pd.DataFrame:
        table = _table(events, family)
        if table.empty or "touchId" not in table.columns:
            return pd.DataFrame()
        mine = table[table["touchId"].isin(ids)]
        return mine[consistent_links(mine, touches, LINK_FRAME_COLUMNS[family])]

    shots = linked("shots")
    add(shots, "startFrame", "shot")
    passes = linked("passes")
    add(passes, "startFrame", "pass")
    handoffs = handoff_setter_touches(_table(events, "handoffs"), touches)
    if not handoffs.empty:
        add(handoffs[handoffs["setter_touchId"].isin(ids)], "frame", "handoff", "setter_touchId")
    add(linked("drives"), "startFrame", "drive")
    dribbles = linked("dribbles")
    if not dribbles.empty:
        add(dribbles.sort_values("frame").drop_duplicates("touchId"), "frame", "dribble")
    add(linked("isolations"), "startFrame", "isolation")
    add(linked("posts"), "startFrame", "post")
    fouls = linked("fouls")
    if not fouls.empty:
        receiver = fouls["touchId"].map(owner["playerId"])
        shooting_without_shot = fouls["shooting"].eq(True) & ~fouls["touchId"].isin(shots["touchId"] if not shots.empty else [])
        drawn = fouls["shooting"].ne(True) & fouls["fouledId"].eq(receiver)
        committed = fouls["shooting"].ne(True) & fouls["foulerId"].eq(receiver)
        add(fouls[shooting_without_shot], "frame", "shooting_foul")
        add(fouls[drawn], "frame", "foul_drawn")
        add(fouls[committed], "frame", "offensive_foul")
    turnovers = linked("turnovers")
    if not turnovers.empty:
        without_pass = turnovers[~turnovers["touchId"].isin(passes["touchId"] if not passes.empty else [])].copy()
        touch_end = without_pass["touchId"].map(owner["endFrame"]).astype(float)
        without_pass["loss_frame"] = np.minimum(without_pass["frame"].astype(float), touch_end)
        add(without_pass, "loss_frame", "turnover")
    if not rows:
        return pd.DataFrame(columns=["touchId", "end_type", "stamp", "event_id"])
    return pd.concat(rows, ignore_index=True)


def _first_stamps(candidates: pd.DataFrame) -> pd.Series:
    if candidates.empty:
        return pd.Series(dtype=float)
    return candidates.groupby("touchId")["stamp"].min()


def contiguous_around(series: pd.Series, frame: int) -> pd.Series:
    frames = series.index.to_numpy()
    position = np.flatnonzero(frames == frame)
    if not len(position):
        return series.iloc[0:0]
    run = np.cumsum(np.concatenate([[0], np.diff(frames) != 1]))
    return series[run == run[position[0]]]


def rolland_catch(distance: pd.Series, catch_stamp: float) -> tuple[float, str | None]:
    if distance.empty or distance.index.max() < catch_stamp:
        return np.nan, None
    values = distance.to_numpy(dtype=float)
    frames = distance.index.to_numpy(dtype=float)
    entry = np.nan
    outside = np.flatnonzero(values > ROLLAND_CATCH_RADIUS_FT)
    if len(outside):
        inside = np.flatnonzero((values <= ROLLAND_CATCH_RADIUS_FT) & (np.arange(len(values)) > outside[0]))
        if len(inside):
            entry = float(frames[inside[0]])
    approach_end = np.nan
    from_stamp = np.flatnonzero(frames >= catch_stamp)
    if len(from_stamp):
        stopped = np.flatnonzero(np.diff(values[from_stamp]) >= 0)
        approach_end = float(frames[from_stamp[stopped[0]]] if len(stopped) else frames[from_stamp[-1]])
    if np.isfinite(entry) and not approach_end < entry:
        return entry, CATCH_ROLLAND
    if np.isfinite(approach_end):
        return approach_end, CATCH_APPROACH_END
    return np.nan, None


def refine_departure(tracks: Tracks, player_id: int, window_start: float, window_end: float) -> float:
    if not np.isfinite(window_start) or not np.isfinite(window_end) or window_end <= window_start:
        return np.nan
    distance = tracks.ball_player_distance(player_id, int(window_start), int(window_end))
    fit = valley_breakpoints(distance.index.to_numpy(dtype=float), distance.to_numpy(), require_arrival=False)
    return np.nan if fit is None else fit.departure


def refine_drive_onset(
    tracks: Tracks, player_id: int, window_start: float, stamp: float, drive_end: float, hoop: Hoop, sign: float
) -> float:
    if not (np.isfinite(window_start) and np.isfinite(stamp) and np.isfinite(drive_end)) or drive_end < stamp or stamp < window_start:
        return np.nan
    track = tracks.player(player_id, int(window_start), int(drive_end)).dropna(subset=["vx", "vy"])
    if track.empty:
        return np.nan
    hoopward = speed_toward_point(
        track["x"].to_numpy() * sign,
        track["y"].to_numpy() * sign,
        track["vx"].to_numpy() * sign,
        track["vy"].to_numpy() * sign,
        hoop.x,
        hoop.y,
    )
    frames = track.index.to_numpy(dtype=float)
    after = frames >= stamp
    if not after.any():
        return np.nan
    peak = int(np.argmax(np.where(after, hoopward, -np.inf)))
    fit = onset_breakpoint(frames[: peak + 1], hoopward[: peak + 1])
    return np.nan if fit is None else fit.frame


def refine_push(tracks: Tracks, window_start: float, bounce: float, frame_rate: float) -> float:
    if not (np.isfinite(window_start) and np.isfinite(bounce)) or bounce <= window_start:
        return np.nan
    height = tracks.ball_height(int(window_start), int(bounce))
    if len(height) < 2:
        return np.nan
    frames = height.index.to_numpy(dtype=float)
    downward = -np.gradient(height.to_numpy(dtype=float), frames) * frame_rate
    fit = onset_breakpoint(frames, downward)
    return np.nan if fit is None else fit.frame


def refine_gather(tracks: Tracks, window_start: float, release: float) -> float:
    if not (np.isfinite(window_start) and np.isfinite(release)) or release <= window_start:
        return np.nan
    height = tracks.ball_height(int(window_start), int(release))
    fit = onset_breakpoint(height.index.to_numpy(dtype=float), height.to_numpy(dtype=float))
    return np.nan if fit is None else fit.frame


def release_window_start(touch_events: pd.DataFrame, touch_id: object, touch_start: float, pass_stamp: float) -> float:
    previous = touch_events.loc[(touch_events["touchId"] == touch_id) & (touch_events["stamp"] < pass_stamp), "stamp"]
    return max(touch_start, float(previous.max())) if len(previous) else touch_start


def fill_with_offset(refined: pd.Series, stamps: pd.Series, offset: float) -> tuple[pd.Series, pd.Series]:
    fallback = stamps + offset if np.isfinite(offset) else stamps
    source = np.where(refined.notna(), SOURCE_TRACKING, SOURCE_FALLBACK if np.isfinite(offset) else SOURCE_EVENT)
    return refined.fillna(fallback), pd.Series(source, index=refined.index)


def _earliest(candidates: pd.DataFrame, exclude: frozenset[str], frame_column: str = "frame") -> pd.DataFrame:
    usable = candidates[~candidates["end_type"].isin(exclude) & candidates[frame_column].notna()]
    if usable.empty:
        return usable.assign(priority=pd.Series(dtype=int))
    ranked = usable.assign(priority=usable["end_type"].map(END_TYPE_PRIORITY))
    return ranked.sort_values(["touchId", frame_column, "priority"]).drop_duplicates("touchId")


def attribute_free_throws(free_throws: pd.DataFrame, chances: pd.DataFrame) -> pd.DataFrame:
    if free_throws.empty or chances.empty:
        return free_throws.assign(chance_reattributed=False)
    team = free_throws["chanceId"].map(chances.set_index("id")["offTeamId"])
    wrong = team.notna() & team.ne(free_throws["offTeamId"])
    result = free_throws.assign(chance_reattributed=wrong)
    ordered = chances.sort_values("startFrame")
    for index in result.index[wrong]:
        row = result.loc[index]
        own = ordered[(ordered["offTeamId"] == row["offTeamId"]) & (ordered["startFrame"] <= row["frame"])]
        if own.empty:
            continue
        result.loc[index, "chanceId"] = own["id"].iloc[-1]
        result.loc[index, "possessionId"] = own["possessionId"].iloc[-1]
    return result


def score_before(shots: pd.DataFrame, free_throws: pd.DataFrame, team_id: int, frame: float) -> int:
    made_shots = shots[shots["outcome"].eq(True) & shots["offTeamId"].eq(team_id) & (shots["startFrame"] < frame)]
    shot_points = int(made_shots["three"].map(SHOT_OUTCOME_POINTS).sum()) if not made_shots.empty else 0
    made_free = free_throws[free_throws["outcome"].eq(True) & free_throws["offTeamId"].eq(team_id) & (free_throws["frame"] < frame)]
    return shot_points + len(made_free)


def team_points(shots: pd.DataFrame, free_throws: pd.DataFrame, team_id: int) -> int:
    made_shots = shots[shots["outcome"].eq(True) & shots["offTeamId"].eq(team_id)]
    free = free_throws[free_throws["outcome"].eq(True) & free_throws["offTeamId"].eq(team_id)]
    return (int(made_shots["three"].map(SHOT_OUTCOME_POINTS).sum()) if not made_shots.empty else 0) + len(free)


def knot_positions(track: pd.DataFrame, times: np.ndarray, x_column: str, y_column: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    base = np.floor(times).astype(int)
    fraction = times - base
    current = track.reindex(base)
    before = track.reindex(base - 1)
    has_segment = "segment" in track.columns
    segment = current["segment"].to_numpy(dtype=float) if has_segment else np.zeros(len(times))
    previous_segment = before["segment"].to_numpy(dtype=float) if has_segment else np.zeros(len(times))
    reconstructed = (fraction > 0) & (segment == previous_segment)

    def value(column: str) -> np.ndarray:
        now = current[column].to_numpy(dtype=float)
        earlier = before[column].to_numpy(dtype=float)
        return np.where(reconstructed, now + fraction * (now - earlier), now)

    exact = (fraction == 0) | reconstructed
    return value(x_column), value(y_column), np.where(exact, segment, np.nan)


def causal_state(track: pd.DataFrame, knots: np.ndarray, previous: np.ndarray, frame_rate: float, sign: float) -> pd.DataFrame:
    frames = np.floor(knots).astype(int)
    x, y, segment = knot_positions(track, knots, "x_raw", "y_raw")
    x_before, y_before, segment_before = knot_positions(track, previous, "x_raw", "y_raw")
    step = (knots - previous) / frame_rate
    same = segment == segment_before
    vx = np.where(same, (x - x_before) / step, np.nan)
    vy = np.where(same, (y - y_before) / step, np.nan)
    at = track.reindex(frames)
    earlier = track.reindex(frames - 1)
    detected = at["isDetected"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    detected_before = earlier["isDetected"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    same_segment = at["segment"].to_numpy(dtype=float) == earlier["segment"].to_numpy(dtype=float)
    switch = same_segment & (detected != detected_before)
    return pd.DataFrame(
        {
            "x": x * sign,
            "y": y * sign,
            "vx": vx * sign,
            "vy": vy * sign,
            "speed": np.hypot(vx, vy),
            "sigma": at["sigma"].to_numpy(dtype=float),
            "isDetected": detected,
            "detection_switch": switch,
            "glitch": at["glitch"].astype("boolean").fillna(True).to_numpy(dtype=bool),
            "present": np.isfinite(x),
        }
    )


def _covering(matchups: pd.DataFrame, frames: np.ndarray, receiver_id: int) -> list[set[int]]:
    if matchups.empty:
        return [set() for _ in frames]
    mine = matchups[matchups["offPlayerId"] == receiver_id]
    return [set(mine.loc[(mine["startFrame"] <= frame) & (mine["endFrame"] >= frame), "defPlayerId"].astype(int)) for frame in frames]


def frame_state(
    context: GameContext,
    tracks: Tracks,
    episode: dict[str, object],
    knots: np.ndarray,
    previous: np.ndarray,
    parameters: EpisodeParameters,
    matchups: pd.DataFrame,
    sign: float,
) -> pd.DataFrame:
    hoop = (context.hoop.x, context.hoop.y)
    knots = np.asarray(knots, dtype=float)
    previous = np.asarray(previous, dtype=float)
    frames = np.floor(knots).astype(int)
    rows = tracks.rows_between(int(np.floor(previous.min())) - 1, int(frames.max()))
    offense = rows[rows["teamId"] == episode["offTeamId"]]
    defense = rows[rows["teamId"] == episode["defTeamId"]]
    receiver_id = int(episode["receiverId"])

    def state(group: pd.DataFrame) -> pd.DataFrame:
        return causal_state(group.set_index("frameIdx"), knots, previous, context.frame_rate, sign)

    receiver = state(offense[offense["playerId"] == receiver_id])
    ball_x, ball_y, _ = knot_positions(tracks.ball, knots, "ball_x", "ball_y")
    ball_x = ball_x * sign
    ball_y = ball_y * sign
    weights = parameters.weights
    offenders = {int(pid): state(group) for pid, group in offense.groupby("playerId")}
    offender_ids = np.array(sorted(offenders), dtype=int)
    canonical = [canonical_position(weights, offenders[pid]["x"], offenders[pid]["y"], ball_x, ball_y, hoop) for pid in offender_ids]
    mu_x = np.column_stack([value[0] for value in canonical]) if canonical else np.empty((len(frames), 0))
    mu_y = np.column_stack([value[1] for value in canonical]) if canonical else np.empty((len(frames), 0))
    receiver_column = np.flatnonzero(offender_ids == receiver_id)
    covering = _covering(matchups, frames, receiver_id)
    defenders = {int(pid): state(group) for pid, group in defense.groupby("playerId")}
    present_defenders = np.zeros(len(frames), dtype=int)
    for table in defenders.values():
        present_defenders += table["present"].to_numpy().astype(int)
    base = pd.DataFrame(
        {
            "covariate_frame": frames,
            "receiverId": receiver_id,
            "receiver_x": receiver["x"],
            "receiver_y": receiver["y"],
            "receiver_vx": receiver["vx"],
            "receiver_vy": receiver["vy"],
            "receiver_speed": receiver["speed"],
            "receiver_sigma": receiver["sigma"],
            "receiver_detected": receiver["isDetected"],
            "receiver_detection_switch": receiver["detection_switch"],
            "receiver_present": receiver["present"],
            "post_receiver_glitch": receiver["glitch"],
            "receiver_hoop_distance": distance_to_point(receiver["x"], receiver["y"], *hoop),
            "receiver_hoop_distance_sigma": receiver["sigma"],
            "receiver_hoopward_speed": speed_toward_point(receiver["x"], receiver["y"], receiver["vx"], receiver["vy"], *hoop),
            "receiver_region": parameters.classifier.predict(receiver["x"].to_numpy(), receiver["y"].to_numpy()),
            "n_defenders": present_defenders,
            "n_matchup_defenders": [len(cover) for cover in covering],
        }
    )
    receiver_tuple = (receiver["x"], receiver["y"], receiver["vx"], receiver["vy"], receiver["sigma"])
    parts: list[pd.DataFrame] = []
    for defender_id, table in defenders.items():
        geometry = pair_geometry(receiver_tuple, (table["x"], table["y"], table["vx"], table["vy"], table["sigma"]), hoop)
        residuals = np.hypot(table["x"].to_numpy()[:, None] - mu_x, table["y"].to_numpy()[:, None] - mu_y)
        target = _franks_target(residuals, offender_ids)
        franks_guard = np.where(target >= 0, (target == receiver_id).astype(float), np.nan)
        matchup_assigned = np.array([defender_id in cover for cover in covering], dtype=bool)
        receiver_residual = residuals[:, receiver_column[0]] if len(receiver_column) else np.full(len(frames), np.nan)
        parts.append(
            base.assign(
                defenderId=defender_id,
                defender_x=table["x"].to_numpy(),
                defender_y=table["y"].to_numpy(),
                defender_vx=table["vx"].to_numpy(),
                defender_vy=table["vy"].to_numpy(),
                defender_speed=table["speed"].to_numpy(),
                defender_sigma=table["sigma"].to_numpy(),
                defender_detected=table["isDetected"].to_numpy(),
                defender_detection_switch=table["detection_switch"].to_numpy(),
                defender_present=table["present"].to_numpy(),
                post_defender_glitch=table["glitch"].to_numpy(),
                distance=geometry.distance,
                distance_sigma=geometry.sigma_distance,
                approach_speed=geometry.approach_speed,
                angle_to_hoop_line=geometry.angle,
                angle_sigma=geometry.sigma_angle,
                matchup_assigned=matchup_assigned,
                franks_residual=receiver_residual,
                franks_guard=franks_guard,
                help=np.where(np.isnan(franks_guard), np.nan, franks_guard * (~matchup_assigned)),
            )
        )
    if not parts:
        return base.iloc[0:0]
    state = pd.concat(parts, ignore_index=True)
    state["assigned"] = _single_assignment(state)
    distance = state["distance"].fillna(np.inf)
    nearest = distance.groupby(state["covariate_frame"]).transform("min")
    state["closest"] = np.isfinite(distance) & (distance == nearest)
    return state.sort_values(["covariate_frame", "defenderId"]).reset_index(drop=True)


def _franks_target(residuals: np.ndarray, offender_ids: np.ndarray) -> np.ndarray:
    finite = np.isfinite(residuals)
    defined = finite.any(axis=1)
    if not residuals.shape[1]:
        return np.full(len(residuals), -1)
    nearest = np.argmin(np.where(finite, residuals, np.inf), axis=1)
    return np.where(defined, offender_ids[nearest], -1)


def _single_assignment(state: pd.DataFrame) -> np.ndarray:
    candidates = state[state["matchup_assigned"]]
    assigned = np.zeros(len(state), dtype=bool)
    if candidates.empty:
        return assigned
    residual = candidates["franks_residual"].fillna(np.inf)
    best = residual.groupby(candidates["covariate_frame"]).transform("min")
    count = candidates.groupby("covariate_frame")["defenderId"].transform("size")
    chosen = candidates.index[(count == 1) | (np.isfinite(residual) & (residual == best))]
    first_per_frame = state.loc[chosen].drop_duplicates("covariate_frame").index
    assigned[state.index.get_indexer(first_per_frame)] = True
    return assigned


def previous_knots(knots: np.ndarray) -> np.ndarray:
    return np.concatenate([[knots[0] - (knots[1] - knots[0])], knots[:-2]])


def episode_panel(
    context: GameContext,
    tracks: Tracks,
    episode: dict[str, object],
    knots: np.ndarray,
    parameters: EpisodeParameters,
    matchups: pd.DataFrame,
    sign: float,
) -> pd.DataFrame:
    frames = np.floor(knots[:-1]).astype(int)
    state = frame_state(context, tracks, episode, knots[:-1], previous_knots(knots), parameters, matchups, sign)
    if state.empty:
        return state
    position = pd.Series(np.arange(1, len(knots)), index=frames)
    knot = position.reindex(state["covariate_frame"]).to_numpy()
    catch = float(episode["catch_frame"])
    return state.assign(
        gameId=context.game_id,
        episode_id=episode["episode_id"],
        knot=knot,
        knot_frame=knots[knot],
        interval_start_frame=knots[knot - 1],
        t=(knots[knot] - catch) / context.frame_rate,
        t_start=(knots[knot - 1] - catch) / context.frame_rate,
        post_touch_defender=state["defenderId"].to_numpy() == episode["touch_defenderId"],
    ).sort_values(["knot", "defenderId"], ignore_index=True)


def event_knot(knots: np.ndarray, end_frame: float) -> int:
    return int(np.searchsorted(knots, end_frame, side="left"))


def _run_knots(runs: pd.DataFrame, frame: float) -> np.ndarray | None:
    containing = runs[(runs["first_frame"] <= frame) & (runs["last_frame"] >= frame)]
    if containing.empty or not bool(containing["detected"].iloc[0]):
        return None
    row = containing.iloc[0]
    return knot_times(int(row["first_frame"]), int(row["last_frame"]), int(row["period_frames"]), list(row["knot_offsets"]))


def _last_complete_row(knot_table: pd.DataFrame) -> int:
    complete = knot_table["receiver_present"].to_numpy() & (knot_table["n_defenders"].to_numpy() == 5)
    if complete.all():
        return len(complete) - 1
    return int(np.argmin(complete)) - 1


def preceding_actions(
    events: dict[str, pd.DataFrame], chance_id: str, catch_frame: float, receiver_id: int, touch_id: str, frame_rate: float
) -> dict[str, object]:
    features: dict[str, object] = {}
    for family, (frame_column, roles) in PRECEDING_FAMILIES.items():
        table = _table(events, family)
        if not table.empty:
            own_touch = table["touchId"].eq(touch_id) if "touchId" in table.columns else pd.Series(False, index=table.index)
            before = table[(table["chanceId"] == chance_id) & (table[frame_column] <= catch_frame) & ~own_touch]
        else:
            before = table
        features[f"n_{family}_before"] = len(before)
        if before.empty:
            features[f"{family}_seconds_before"] = np.nan
            features[f"{family}_receiver_involved"] = False
            continue
        latest = before.sort_values(frame_column).iloc[-1]
        features[f"{family}_seconds_before"] = float(catch_frame - latest[frame_column]) / frame_rate
        features[f"{family}_receiver_involved"] = any(latest.get(role) == receiver_id for role in roles)
    return features


def _refine_candidates(
    context: GameContext, tracks: Tracks, candidates: pd.DataFrame, parameters: EpisodeParameters | None
) -> tuple[pd.DataFrame, dict[str, float], list[pd.DataFrame]]:
    events = context.events
    drives = _table(events, "drives").set_index("id") if not _table(events, "drives").empty else pd.DataFrame()
    out_passes = _table(events, "passes").set_index("id")
    handoffs = handoff_setter_touches(_table(events, "handoffs"), _table(events, "touches"))
    handoff_start = handoffs.set_index("id")["handoff_touch_start"] if not handoffs.empty else pd.Series(dtype=float)
    refined: list[float] = []
    gather: list[float] = []
    for row in candidates.itertuples():
        frame = np.nan
        commit = np.nan
        if row.end_type == "drive":
            frame = refine_drive_onset(
                tracks,
                int(row.playerId),
                float(row.catch_frame),
                float(row.stamp),
                float(drives.loc[row.event_id, "endFrame"]),
                context.hoop,
                float(row.sign),
            )
        elif row.end_type in ("pass", "handoff"):
            start = release_window_start(candidates, row.touchId, float(row.catch_frame), float(row.stamp))
            if row.end_type == "pass":
                pass_end = out_passes.loc[row.event_id, "endFrame"]
                end = float(pass_end) if pd.notna(pass_end) else float(row.stamp)
            else:
                end = max(float(row.stamp), float(handoff_start.get(row.event_id, np.nan)))
            frame = refine_departure(tracks, int(row.playerId), start, end)
        elif row.end_type == "dribble":
            frame = refine_push(tracks, float(row.catch_frame), float(row.stamp), context.frame_rate)
        elif row.end_type == "shot":
            start = release_window_start(candidates, row.touchId, float(row.catch_frame), float(row.stamp))
            commit = refine_gather(tracks, start, float(row.stamp))
        refined.append(frame)
        gather.append(commit)
    result = candidates.assign(refined=refined, gather=gather, frame=candidates["stamp"], frame_source=SOURCE_EVENT)
    tracked = result["catch_tracked"].astype(bool)
    offsets: dict[str, float] = {}
    samples: list[pd.DataFrame] = []

    def fill(kind: str, end_type: str, column: str, target: str, source_column: str) -> None:
        selected = result["end_type"] == end_type
        samples.append(offset_samples(kind, result.loc[selected & tracked, column], result.loc[selected & tracked, "stamp"]))
        offsets[kind] = _offset(parameters, kind, samples[-1])
        if selected.any():
            filled, source = fill_with_offset(result.loc[selected, column], result.loc[selected, "stamp"], offsets[kind])
            result.loc[selected, target] = filled
            result.loc[selected, source_column] = source

    for end_type in REFINED_FRAME_TYPES:
        fill(end_type, end_type, "refined", "frame", "frame_source")
    result["commit_frame"] = result["frame"]
    result["commit_source"] = result["frame_source"]
    fill("shot_gather", "shot", "gather", "commit_frame", "commit_source")
    return result, offsets, samples


def build_game_episodes(context: GameContext, parameters: EpisodeParameters | None = None) -> GameEpisodes:
    events = context.events
    touches = _table(events, "touches")
    passes = _table(events, "passes")
    catches, unmatched = catch_candidates(touches, passes)
    exclusions: list[dict[str, object]] = [
        {"gameId": context.game_id, "id": str(row.id), "reason": "completed_pass_without_receiver_touch"} for row in unmatched.itertuples()
    ]
    tracks = Tracks(context.players, context.frames)
    signs = _orientation_signs(context.directions)
    guarding = hoop_centred(
        guarding_samples(_table(events, "matchups"), _table(events, "chances"), context.players, context.frames, signs),
        (context.hoop.x, context.hoop.y),
    )
    candidates = receiver_events(catches["id"], touches, events)
    first_stamp = catches["id"].map(_first_stamps(candidates)).astype(float)
    catches = catches.assign(
        window_end=np.fmax(catches["catch_stamp"].astype(float), np.fmin(catches["endFrame"].astype(float), first_stamp))
    )
    refined_catch = [
        rolland_catch(
            contiguous_around(
                tracks.ball_player_distance(int(row.playerId), int(row.pass_stamp), int(row.window_end)), int(row.catch_stamp)
            ),
            float(row.catch_stamp),
        )
        for row in catches.itertuples()
    ]
    catches["catch_refined"] = [frame for frame, _ in refined_catch]
    offset_parts = [offset_samples("catch", catches["catch_refined"], catches["catch_stamp"])]
    catch_offset = _offset(parameters, "catch", offset_parts[-1])
    catches["catch_source"] = [source if source is not None else SOURCE_FALLBACK for _, source in refined_catch]
    fallback = np.fmin(catches["catch_stamp"] + catch_offset, catches["window_end"])
    catches["catch_frame"] = catches["catch_refined"].fillna(fallback).round()
    catches["sign"] = [signs.get((int(row.period), int(row.offTeamId)), np.nan) for row in catches.itertuples()]
    passer_touches = touches.set_index("id")["startFrame"]
    passer_events = receiver_events(catches["passer_touchId"].dropna(), touches, events)
    catches["pass_release"] = [
        refine_departure(
            tracks,
            int(row.passerId),
            release_window_start(
                passer_events, row.passer_touchId, float(passer_touches.get(row.passer_touchId, np.nan)), float(row.pass_stamp)
            ),
            float(row.catch_frame),
        )
        for row in catches.itertuples()
    ]
    tracked_catch = catches["catch_refined"].notna()
    offset_parts.append(
        offset_samples("incoming_pass_release", catches.loc[tracked_catch, "pass_release"], catches.loc[tracked_catch, "pass_stamp"])
    )
    release_offset = _offset(parameters, "incoming_pass_release", offset_parts[-1])
    catches["pass_release_source"] = np.where(catches["pass_release"].notna(), SOURCE_TRACKING, SOURCE_FALLBACK)
    catches["pass_release"] = catches["pass_release"].fillna(catches["pass_stamp"] + release_offset)
    candidates = candidates.merge(
        catches[["id", "catch_frame", "sign", "playerId"]].assign(catch_tracked=tracked_catch.to_numpy()),
        left_on="touchId",
        right_on="id",
        how="left",
    )
    candidates, candidate_offsets, candidate_samples = _refine_candidates(context, tracks, candidates, parameters)
    samples = ParameterSamples(guarding, labelled_points(events), pd.concat([*offset_parts, *candidate_samples], ignore_index=True))
    fitted = parameters if parameters is not None else fit_episode_parameters([samples])
    offsets = {"catch": catch_offset, "incoming_pass_release": release_offset, **candidate_offsets}
    chosen = {
        definition.name: _earliest(candidates, definition.excluded, definition.frame_column).set_index("touchId")
        for definition in DEFINITIONS
    }
    by_type = candidates.sort_values("frame").drop_duplicates(["touchId", "end_type"]).pivot(index="touchId", columns="end_type")
    free_throws = attribute_free_throws(_table(events, "free_throws"), _table(events, "chances"))
    assembled = _assemble(context, catches, chosen, by_type, exclusions, tracks, fitted, free_throws)
    return replace(assembled, offsets=offsets, guarding=fitted.weights.as_dict(), parameters=fitted, samples=samples)


@dataclass(frozen=True)
class Resolution:
    risk: str
    end_type: str
    end_frame: float
    censor_reason: str | None
    decided_before_catch: bool


def _resolve(first: pd.Series | None, end_frame: float, last_frame: float, catch_frame: float, outcomes: object) -> Resolution:
    listed = list(outcomes) if isinstance(outcomes, list | tuple | np.ndarray) else []
    if first is None and TIMEOUT_OUTCOME in listed:
        return Resolution(CENSORED, "none", min(end_frame, last_frame), "timeout", False)
    end_type = TOUCH_END if first is None else str(first["end_type"])
    if end_frame <= catch_frame:
        return Resolution(END_TYPE_RISK[end_type], end_type, end_frame, None, True)
    if end_frame > last_frame:
        return Resolution(CENSORED, end_type, last_frame, "tracking_ended_before_decision", False)
    return Resolution(END_TYPE_RISK[end_type], end_type, end_frame, None, False)


def _decision_columns(by_type: pd.DataFrame, touch_id: str) -> dict[str, float]:
    def value(column: str, end_type: str) -> float:
        return float(by_type[(column, end_type)].get(touch_id, np.nan)) if (column, end_type) in by_type.columns else np.nan

    columns = {f"decision_{end_type}_frame": value("frame", end_type) for end_type in END_TYPE_RISK if end_type != TOUCH_END}
    columns.update({f"decision_{end_type}_stamp": value("stamp", end_type) for end_type in REFINED_FRAME_TYPES})
    columns["decision_shot_commit_frame"] = value("commit_frame", "shot")
    return columns


def _assemble(
    context: GameContext,
    catches: pd.DataFrame,
    chosen: dict[str, pd.DataFrame],
    by_type: pd.DataFrame,
    exclusions: list[dict[str, object]],
    tracks: Tracks,
    parameters: EpisodeParameters,
    free_throws: pd.DataFrame,
) -> GameEpisodes:
    events = context.events
    shots = _table(events, "shots")
    turnovers = _table(events, "turnovers")
    closeouts = _table(events, "closeouts")
    matchups = _table(events, "matchups")
    passes = _table(events, "passes").set_index("id")
    drives = _table(events, "drives")
    episode_rows: list[dict[str, object]] = []
    panels: list[pd.DataFrame] = []
    frame_table = context.frames.set_index("frameIdx")
    for row in catches.itertuples():
        reason = _exclusion_reason(row, tracks)
        if reason is not None:
            exclusions.append({"gameId": context.game_id, "id": str(row.id), "reason": reason})
            continue
        sign = float(row.sign)
        catch_frame = float(row.catch_frame)
        receiver_at_catch = tracks.player(int(row.playerId), int(catch_frame), int(catch_frame))
        if not float(receiver_at_catch["x"].iloc[0]) * sign < 0:
            exclusions.append({"gameId": context.game_id, "id": str(row.id), "reason": "backcourt_catch"})
            continue
        knots = _run_knots(context.runs, catch_frame)
        if knots is None:
            exclusions.append({"gameId": context.game_id, "id": str(row.id), "reason": "keyframe_cadence_undetected"})
            continue
        firsts = {name: table.loc[row.id] if row.id in table.index else None for name, table in chosen.items()}
        ends = {
            definition.name: float(firsts[definition.name][definition.frame_column])
            if firsts[definition.name] is not None
            else float(row.endFrame)
            for definition in DEFINITIONS
        }
        horizon = max(*ends.values(), catch_frame)
        lower = knots[knots <= catch_frame]
        start_knot = lower.max() if len(lower) else knots.min()
        upper = knots[(knots >= horizon) & (knots > catch_frame)]
        stop_knot = upper.min() if len(upper) else knots.max()
        selected = knots[(knots >= start_knot) & (knots <= stop_knot)]
        if start_knot > catch_frame:
            exclusions.append({"gameId": context.game_id, "id": str(row.id), "reason": "no_keyframe_before_catch"})
            continue
        if not (selected > catch_frame).any():
            exclusions.append({"gameId": context.game_id, "id": str(row.id), "reason": "tracking_ends_at_catch"})
            continue
        episode = {
            "gameId": context.game_id,
            "episode_id": row.id,
            "receiverId": int(row.playerId),
            "offTeamId": int(row.offTeamId),
            "defTeamId": int(row.defTeamId),
            "touch_defenderId": row.defenderId,
            "catch_frame": catch_frame,
        }
        chance_matchups = (
            matchups[(matchups["endFrame"] >= selected.min()) & (matchups["startFrame"] <= selected.max())]
            if not matchups.empty
            else matchups
        )
        panel = episode_panel(context, tracks, episode, selected, parameters, chance_matchups, sign)
        knot_table = panel.drop_duplicates("knot").sort_values("knot") if not panel.empty else panel
        last_good = _last_complete_row(knot_table) if not panel.empty else -1
        if last_good < 0:
            exclusions.append({"gameId": context.game_id, "id": str(row.id), "reason": "receiver_or_five_defenders_missing_at_catch"})
            continue
        last_knot = int(knot_table["knot"].iloc[last_good])
        last_frame = float(selected[last_knot])
        panel = panel[panel["knot"] <= last_knot].copy()
        panel["game_clock_stopped"] = frame_table.loc[panel["covariate_frame"].to_numpy(), "gameClockStopped"].to_numpy(dtype=bool)
        resolutions = {name: _resolve(firsts[name], ends[name], last_frame, catch_frame, row.outcomes) for name in firsts}
        for definition in DEFINITIONS:
            resolution = resolutions[definition.name]
            if resolution.decided_before_catch:
                panel[f"{definition.name}_event"] = None
                panel[f"{definition.name}_at_risk"] = False
                continue
            index = event_knot(selected, resolution.end_frame)
            panel[f"{definition.name}_event"] = np.where(panel["knot"].to_numpy() == index, resolution.risk, None)
            panel[f"{definition.name}_at_risk"] = panel["knot"].to_numpy() <= index
        catch_state = panel[panel["knot"] == 1]
        if not float(catch_state["receiver_x"].iloc[0]) < 0:
            exclusions.append({"gameId": context.game_id, "id": str(row.id), "reason": "backcourt_catch"})
            continue
        panels.append(panel)
        outcome_columns: dict[str, object] = {}
        for definition in DEFINITIONS:
            resolution = resolutions[definition.name]
            outcome_columns.update(
                {
                    f"{definition.prefix}risk": resolution.risk,
                    f"{definition.prefix}end_type": resolution.end_type,
                    f"{definition.prefix}end_frame": resolution.end_frame,
                    f"{definition.prefix}censor_reason": resolution.censor_reason,
                    f"{definition.prefix}duration_s": (resolution.end_frame - catch_frame) / context.frame_rate,
                    f"{definition.prefix}decided_before_catch": resolution.decided_before_catch,
                }
            )
        primary = resolutions["primary"]
        offense_score = score_before(shots, free_throws, int(row.offTeamId), catch_frame)
        defense_score = score_before(shots, free_throws, int(row.defTeamId), catch_frame)
        episode_rows.append(
            {
                **episode,
                "touchId": row.id,
                "passId": row.passId,
                "chanceId": row.chanceId,
                "possessionId": row.possessionId,
                "period": int(row.period),
                "passerId": int(row.passerId),
                "offense_is_home": int(row.offTeamId) == context.home_team_id,
                "catch_stamp": float(row.catch_stamp),
                "catch_source": row.catch_source,
                "catch_offset_frames": catch_frame - float(row.catch_stamp),
                "pass_stamp": float(row.pass_stamp),
                "pass_release_frame": float(row.pass_release),
                "pass_release_source": row.pass_release_source,
                **outcome_columns,
                "risk_touch_end_censored": CENSORED if primary.end_type == TOUCH_END else primary.risk,
                **_decision_columns(by_type, row.id),
                **_catch_geometry(catch_state, tracks, row),
                **_pass_geometry(context, tracks, row, frame_table, catch_state, sign),
                **preceding_actions(events, row.chanceId, catch_frame, int(row.playerId), row.id, context.frame_rate),
                "passer_drove": bool(drives["touchId"].eq(row.passer_touchId).any()) if not drives.empty else False,
                **_clocks(row, frame_table, catch_frame),
                "offense_score": offense_score,
                "defense_score": defense_score,
                "score_margin": offense_score - defense_score,
                **_closeout(closeouts, row.id),
                "post_num_dribbles": row.numDribbles,
                "post_touch_time": float(row.touchTime),
                "post_touch_end_frame": float(row.endFrame),
                "post_episode_glitch": bool(panel["post_receiver_glitch"].any() or panel["post_defender_glitch"].any()),
                "post_panel_detected_share": float(panel["receiver_detected"].mean()),
                **_values(row, catch_frame, shots, free_throws, turnovers, passes),
            }
        )
    episodes = pd.DataFrame(episode_rows)
    panel_table = pd.concat(panels, ignore_index=True) if panels else pd.DataFrame()
    return GameEpisodes(episodes, panel_table, pd.DataFrame(exclusions, columns=["gameId", "id", "reason"]))


def _exclusion_reason(row: object, tracks: Tracks) -> str | None:
    if not np.isfinite(float(row.sign)):
        return "attacking_direction_unresolved"
    if not np.isfinite(float(row.catch_frame)):
        return "catch_frame_undetermined"
    if tracks.player(int(row.playerId), int(row.catch_frame), int(row.catch_frame)).empty:
        return "receiver_not_tracked_at_catch"
    return None


def _defender_summary(chosen: pd.DataFrame, prefix: str) -> dict[str, object]:
    if chosen.empty:
        return {
            f"{prefix}defenderId": np.nan,
            f"{prefix}distance": np.nan,
            f"{prefix}distance_sigma": np.nan,
            f"{prefix}approach_speed": np.nan,
            f"{prefix}angle": np.nan,
            f"{prefix}is_closest": False,
            f"{prefix}detected": False,
        }
    first = chosen.iloc[0]
    return {
        f"{prefix}defenderId": int(first["defenderId"]),
        f"{prefix}distance": float(first["distance"]),
        f"{prefix}distance_sigma": float(first["distance_sigma"]),
        f"{prefix}approach_speed": float(first["approach_speed"]),
        f"{prefix}angle": float(first["angle_to_hoop_line"]),
        f"{prefix}is_closest": bool(first["closest"]),
        f"{prefix}detected": bool(first["defender_detected"]),
    }


def _catch_geometry(state: pd.DataFrame, tracks: Tracks, row: object) -> dict[str, object]:
    ball = tracks.ball.loc[int(state["covariate_frame"].iloc[0])]
    first = state.iloc[0]
    closest = _defender_summary(state[state["closest"]], "closest_")
    assigned = _defender_summary(state[state["assigned"]], "assigned_")
    touch = _defender_summary(state[state["defenderId"] == row.defenderId], "post_touch_defender_")
    del closest["closest_is_closest"], assigned["assigned_detected"], touch["post_touch_defender_detected"]
    del touch["post_touch_defender_defenderId"]
    return {
        "catch_x": float(first["receiver_x"]),
        "catch_y": float(first["receiver_y"]),
        "catch_sigma": float(first["receiver_sigma"]),
        "catch_receiver_detected": bool(first["receiver_detected"]),
        "catch_receiver_speed": float(first["receiver_speed"]),
        "catch_hoop_distance": float(first["receiver_hoop_distance"]),
        "catch_hoopward_speed": float(first["receiver_hoopward_speed"]),
        "catch_region": first["receiver_region"],
        "catch_n_defenders": int(first["n_defenders"]),
        "catch_n_matchup_defenders": int(first["n_matchup_defenders"]),
        "catch_n_help": int((state["help"] == 1).sum()),
        **closest,
        **assigned,
        "post_touch_defenderId": row.defenderId,
        **touch,
        "catch_ball_pred_error": float(ball["ball_predError"]),
    }


def _passer_position(context: GameContext, tracks: Tracks, passer_id: int, release: float, sign: float) -> tuple[float, float]:
    knots = _run_knots(context.runs, release) if np.isfinite(release) else None
    earlier = knots[knots <= release] if knots is not None else np.empty(0)
    if not len(earlier):
        return np.nan, np.nan
    knot = earlier[-1:]
    track = tracks.player(passer_id, int(np.floor(knot[0])) - 1, int(np.floor(knot[0])))
    if track.empty:
        return np.nan, np.nan
    x, y, _ = knot_positions(track, knot, "x_raw", "y_raw")
    return float(x[0]) * sign, float(y[0]) * sign


def _pass_geometry(
    context: GameContext, tracks: Tracks, row: object, frame_table: pd.DataFrame, catch_state: pd.DataFrame, sign: float
) -> dict[str, object]:
    release = float(row.pass_release)
    catch = float(row.catch_frame)
    first = catch_state.iloc[0]
    passer_x, passer_y = _passer_position(context, tracks, int(row.passerId), release, sign)
    distance = float(np.hypot(passer_x - first["receiver_x"], passer_y - first["receiver_y"]))
    last_frame = int(first["covariate_frame"])
    flight = frame_table.loc[int(round(release)) : last_frame, "ball_z"] if np.isfinite(release) else pd.Series(dtype=float)
    return {
        "pass_distance_event": float(row.pass_distance_event) if pd.notna(row.pass_distance_event) else np.nan,
        "pass_distance_tracking": distance,
        "pass_flight_s": (catch - release) / context.frame_rate if np.isfinite(release) else np.nan,
        "pass_flight_event_s": (float(row.catch_stamp) - float(row.pass_stamp)) / context.frame_rate,
        "pass_ball_z_max": float(flight.max()) if len(flight) else np.nan,
        "pass_ball_z_min": float(flight.min()) if len(flight) else np.nan,
        "pass_inbounds": row.inbounds,
        "pass_backcourt": row.backcourt,
    }


def _closeout(closeouts: pd.DataFrame, touch_id: str) -> dict[str, object]:
    linked = closeouts[closeouts["touchId"] == touch_id] if not closeouts.empty else closeouts
    if linked.empty:
        return {
            "post_closeout": False,
            "post_closeout_start_distance": np.nan,
            "post_closeout_touch_distance": np.nan,
            "post_closeout_end_distance": np.nan,
        }
    first = linked.sort_values("startFrame").iloc[0]
    return {
        "post_closeout": True,
        "post_closeout_start_distance": float(first["startDistance"]),
        "post_closeout_touch_distance": float(first["touchDistance"]),
        "post_closeout_end_distance": float(first["endDistance"]),
    }


def _clocks(row: object, frame_table: pd.DataFrame, catch_frame: float) -> dict[str, object]:
    tracked = frame_table.loc[int(catch_frame)]
    event_clock = row.shotClock
    if pd.notna(event_clock):
        shot_clock, source = float(event_clock), "touch_event"
    elif pd.notna(tracked["shotClock"]):
        shot_clock, source = float(tracked["shotClock"]), "tracking"
    else:
        shot_clock, source = np.nan, "missing"
    return {"shot_clock": shot_clock, "shot_clock_source": source, "game_clock": float(tracked["gameClock"])}


def _values(
    row: object,
    catch_frame: float,
    shots: pd.DataFrame,
    free_throws: pd.DataFrame,
    turnovers: pd.DataFrame,
    passes: pd.DataFrame,
) -> dict[str, object]:
    own_shot = shots[shots["touchId"] == row.id]
    shot = own_shot.iloc[0] if not own_shot.empty else None
    team = int(row.offTeamId)
    chance_shots = shots[(shots["chanceId"] == row.chanceId) & (shots["offTeamId"] == team)]
    chance_free = free_throws[(free_throws["chanceId"] == row.chanceId) & (free_throws["offTeamId"] == team)]
    possession_shots = shots[(shots["possessionId"] == row.possessionId) & (shots["offTeamId"] == team)]
    possession_free = free_throws[(free_throws["possessionId"] == row.possessionId) & (free_throws["offTeamId"] == team)]
    after_shots = chance_shots[chance_shots["startFrame"] >= catch_frame].sort_values("startFrame")
    next_shot = after_shots.iloc[0] if not after_shots.empty else None
    chance_turnovers = turnovers[
        (turnovers["chanceId"] == row.chanceId) & (turnovers["offTeamId"] == team) & (turnovers["frame"] >= catch_frame)
    ]
    outgoing = passes[passes["touchId"] == row.id]
    return {
        "shotId": shot["id"] if shot is not None else None,
        "shot_quality": float(shot["shotQuality"]) if shot is not None and pd.notna(shot["shotQuality"]) else np.nan,
        "shot_made": bool(shot["outcome"]) if shot is not None else None,
        "shot_three": bool(shot["three"]) if shot is not None else None,
        "shot_fouled": bool(shot["fouled"]) if shot is not None else None,
        "shot_points": (SHOT_OUTCOME_POINTS[bool(shot["three"])] if bool(shot["outcome"]) else 0) if shot is not None else np.nan,
        "next_chance_shotId": next_shot["id"] if next_shot is not None else None,
        "next_chance_shooterId": int(next_shot["shooterId"]) if next_shot is not None else np.nan,
        "next_chance_shot_quality": float(next_shot["shotQuality"])
        if next_shot is not None and pd.notna(next_shot["shotQuality"])
        else np.nan,
        "next_chance_shot_made": bool(next_shot["outcome"]) if next_shot is not None else None,
        "chance_points": team_points(chance_shots, chance_free, team),
        "chance_points_after_catch": team_points(
            chance_shots[chance_shots["startFrame"] >= catch_frame], chance_free[chance_free["frame"] >= catch_frame], team
        ),
        "possession_points_after_catch": team_points(
            possession_shots[possession_shots["startFrame"] >= catch_frame], possession_free[possession_free["frame"] >= catch_frame], team
        ),
        "chance_turnover_after_catch": not chance_turnovers.empty,
        "receiver_turnover": bool((turnovers["touchId"] == row.id).any()),
        "outgoing_pass_turnover": bool(outgoing["turnover"].eq(True).any()) if not outgoing.empty else False,
    }
