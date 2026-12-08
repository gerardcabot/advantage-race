from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import special

from advantage_race.value_data import (
    DEFENDER_ROLE,
    DEFENDERS,
    DRIVE,
    OK,
    PASS,
    SHOOT,
    SHOOTER_ROLE,
    ValueData,
    box_score,
    drive_subtraction,
    release_positions,
    ten_game_split,
)
from advantage_race.value_numeric import expit

FAMILIES = np.array(["layup", "jumper", "post", "floater", "other"])
END_TYPES = np.array(["shot", "kickout", "turnover", "foul"])
POINT_CHOICES = np.array([0.0, 2.0, 3.0])


def _positions(gap: np.ndarray, rng: np.random.Generator) -> list[tuple[tuple[object, ...], ...]]:
    rows = []
    for distance in gap:
        angles = rng.uniform(0, 2 * np.pi, DEFENDERS)
        radii = np.r_[distance, distance + rng.uniform(0.5, 10.0, DEFENDERS - 1)]
        defenders = tuple(
            (DEFENDER_ROLE, float(radius * np.cos(angle)), float(radius * np.sin(angle)), 0.5)
            for radius, angle in zip(radii, angles, strict=True)
        )
        rows.append(((SHOOTER_ROLE, 0.0, 0.0, 0.5), *defenders))
    return rows


def _keyframe_table(ids: pd.Series, gap: pd.Series, hoop_distance: pd.Series | None, rng: np.random.Generator) -> pd.DataFrame:
    kept = gap.notna().to_numpy()
    table = release_positions(pd.DataFrame({"id": ids[kept].to_numpy(), "positions": _positions(gap[kept].to_numpy(dtype=float), rng)}))
    if hoop_distance is None:
        return table
    distance = pd.Series(hoop_distance[kept].to_numpy(dtype=float), index=ids[kept].to_numpy())
    return table.assign(hoop_x=distance.reindex(table["id"]).to_numpy(), hoop_y=0.0)


def synthetic_shots(rng: np.random.Generator, n: int, games: int, players: int, skill: np.ndarray, contrast: float) -> pd.DataFrame:
    three = rng.random(n) < 0.45
    gap = rng.gamma(3.0, 1.6, n) + 0.3
    hoop = np.where(three, rng.uniform(22.0, 27.0, n), rng.uniform(1.5, 18.0, n))
    shooter = rng.integers(1, players + 1, n)
    contested = rng.random(n) < special.expit(np.where(three, 6.0, 4.0) - gap)
    eta = -0.2 - 0.25 * np.log(hoop) + contrast * (~contested) + skill[shooter - 1]
    outcome = rng.random(n) < expit(eta)
    fouled = rng.random(n) < 0.1
    attempts = np.where(fouled, np.where(three, 3, 2), 0)
    episode = rng.random(n) < 0.45
    gather = episode & (rng.random(n) < 0.95)
    labels = contested.astype(object)
    labels[rng.random(n) < 0.02] = None
    catch = (rng.random(n) < np.where(contested, 0.6, 0.75)).astype(object)
    catch[rng.random(n) < 0.02] = None
    frame = pd.DataFrame(
        {
            "id": [f"s{index}" for index in range(n)],
            "gameId": rng.integers(1, games + 1, n),
            "chanceId": [f"sc{index}" for index in range(n)],
            "possessionId": [f"sp{index}" for index in range(n)],
            "shooterId": shooter,
            "three": three,
            "outcome": outcome,
            "fouled": fouled,
            "blocked": contested & ~outcome & (rng.random(n) < 0.08),
            "dribblesBefore": np.where(rng.random(n) < 0.06, np.nan, rng.integers(0, 3, n).astype(float)),
            "contested": labels,
            "catchAndShoot": catch,
            "family": np.where(three, "jumper", FAMILIES[rng.integers(0, len(FAMILIES), n)]),
            "shotType": "jumper",
            "complexShotType": "catchAndShoot",
            "shotQuality": np.where(rng.random(n) < 0.02, np.nan, rng.uniform(5.0, 95.0, n)),
            "closestDefDist": gap + rng.normal(0.0, 0.3, n).clip(-0.2, 1.0),
            "shotClock": rng.uniform(0.0, 24.0, n),
            "transition": rng.random(n) < 0.15,
            "reason": OK,
            "gap": gap,
            "hoop_distance": hoop,
            "gather_gap": np.where(gather, gap + rng.gamma(2.0, 1.0, n), np.nan),
            "gather_hoop_distance": np.where(gather, hoop, np.nan),
            "episode_id": np.where(episode, [f"e{index}" for index in range(n)], None),
            "shooter_detected": rng.random(n) < 0.9,
            "defender_detected": rng.random(n) < 0.9,
            "closing_speed": rng.normal(1.0, 2.0, n),
            "positions": _positions(gap, rng),
            "ft_attempts": attempts,
            "ft_made": rng.binomial(attempts, 0.75),
        }
    )
    frame["box"] = box_score(frame)
    return frame


def synthetic_episodes(shots: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    rows = shots[shots["episode_id"].notna()]
    made = rows["outcome"].astype(bool).to_numpy()
    continuing = rng.random(len(rows)) < np.where(made, 0.05, 0.3)
    later = np.where(continuing, rng.choice(POINT_CHOICES, len(rows)), 0.0)
    own = np.where(made, np.where(rows["three"], 3.0, 2.0), 0.0) + rows["ft_made"].to_numpy(dtype=float)
    return pd.DataFrame(
        {
            "episode_id": rows["episode_id"].to_numpy(),
            "gameId": rows["gameId"].to_numpy(),
            "shotId": rows["id"].to_numpy(),
            "three": rows["three"].to_numpy(dtype=bool),
            "made": made,
            "fouled": rows["fouled"].to_numpy(dtype=bool),
            "gap": rows["gap"].to_numpy(dtype=float),
            "chance_points": own,
            "possession_points": own + later,
            "continuing": continuing,
            "own_free_throws_elsewhere": 0.0,
            "later_points": later,
        }
    )


def synthetic_drives(rng: np.random.Generator, n: int, games: int, players: int, effect: np.ndarray) -> pd.DataFrame:
    driver = rng.integers(1, players + 1, n)
    scoring = rng.random(n) < expit(-1.0 + effect[driver - 1])
    first = scoring | (rng.random(n) < 0.02)
    second = first | (rng.random(n) < 0.03)
    fouled = rng.random(n) < 0.12
    free_throws = np.where(fouled, rng.binomial(2, 0.75, n), 0)
    field = np.where(scoring, rng.choice(POINT_CHOICES[1:], n, p=[0.8, 0.2]), 0.0)
    direct = field + free_throws
    extra = np.where(scoring, 0.0, rng.choice(POINT_CHOICES, n, p=[0.6, 0.25, 0.15]))
    later = np.where(rng.random(n) < 0.15, rng.choice(POINT_CHOICES, n), 0.0)
    return pd.DataFrame(
        {
            "id": [f"d{index}" for index in range(n)],
            "gameId": rng.integers(1, games + 1, n),
            "chanceId": [f"dc{index}" for index in range(n)],
            "possessionId": [f"dp{index}" for index in range(n)],
            "ballhandlerId": driver,
            "touchId": [f"t{index}" for index in range(n)],
            "endType": END_TYPES[rng.integers(0, len(END_TYPES), n)],
            "scoring_primary": scoring,
            "scoring_s1": first,
            "scoring_s2": second,
            "fouled": fouled,
            "own_free_throws": free_throws,
            "field_points": field.astype(int),
            "direct_points": direct,
            "chance_points": direct + extra,
            "possession_points": direct + extra + later,
            "closeout_origin": rng.random(n) < 0.17,
        }
    )


def synthetic_passes(rng: np.random.Generator, n: int, games: int, players: int) -> pd.DataFrame:
    chance = rng.choice(np.array([0.0, 1.0, 2.0, 3.0]), n, p=[0.6, 0.05, 0.25, 0.1])
    later = np.where(rng.random(n) < 0.2, rng.choice(POINT_CHOICES, n), 0.0)
    missing = rng.random(n) < 0.05
    possession = np.arange(n) // 2
    return pd.DataFrame(
        {
            "episode_id": [f"p{index}" for index in range(n)],
            "gameId": rng.integers(1, games + 1, n)[possession * 2],
            "chanceId": [f"pc{index}" for index in range(n)],
            "possessionId": [f"pp{index}" for index in possession],
            "receiverId": rng.integers(1, players + 1, n),
            "shot_clock": np.where(rng.random(n) < 0.06, np.nan, rng.uniform(1.0, 24.0, n)),
            "chance_points_after_catch": chance,
            "possession_points_after_catch": chance + later,
            "next_gap": np.where(missing, np.nan, rng.gamma(3.0, 1.6, n) + 0.3),
            "next_hoop_distance": np.where(missing, np.nan, rng.uniform(2.0, 27.0, n)),
            "next_missing": missing,
        }
    )


def _split(shots: pd.DataFrame, flag: str, three: bool, index: pd.Index) -> pd.DataFrame:
    return ten_game_split(shots, flag, three).reindex(index).fillna(0).astype(int)


def season_shots(
    shots: pd.DataFrame, players: int, skill: np.ndarray, contrast: float, games: int, rng: np.random.Generator
) -> pd.DataFrame:
    index = pd.Index(np.arange(1, players + 1), name="player_id")
    table = pd.DataFrame(index=index)
    table["games_played"] = games + rng.integers(5, 25, players)
    for value, is_three, base in (("three", True, -0.75), ("two", False, 0.0)):
        ten = _split(shots, "contested", is_three, index)
        for label, suffix, shift in (("uncontested", "1", contrast), ("contested", "0", 0.0)):
            extra = rng.integers(5, 60, players) * (rng.random(players) < 0.9)
            table[f"{label}_{value}_attempts"] = ten[f"n_{suffix}"] + extra
            table[f"{label}_{value}_mades"] = ten[f"y_{suffix}"] + rng.binomial(extra, expit(base + shift + skill))
    ten = _split(shots, "catchAndShoot", True, index)
    for label, suffix, shift in (("cns", "0", 0.2), ("od", "1", 0.0)):
        extra = rng.integers(5, 60, players) * (rng.random(players) < 0.9)
        table[f"{label}_three_attempts"] = ten[f"n_{suffix}"] + extra
        table[f"{label}_three_mades"] = ten[f"y_{suffix}"] + rng.binomial(extra, expit(-0.75 + shift + skill))
    blocks = shots[shots["blocked"].astype(bool)].groupby("shooterId").size().reindex(index).fillna(0).astype(int)
    table["cl_blocked_attempts"] = blocks + rng.integers(0, 6, players)
    table["two_attempts"] = table["uncontested_two_attempts"] + table["contested_two_attempts"] + rng.integers(0, 4, players)
    table["zone_restricted_area_attempts"] = rng.binomial(table["two_attempts"], 0.45)
    throws = shots.groupby("shooterId")[["ft_attempts", "ft_made"]].sum().reindex(index).fillna(0).astype(int)
    extra = rng.integers(5, 80, players)
    table["ft_attempts"] = throws["ft_attempts"] + extra
    table["ft_mades"] = throws["ft_made"] + rng.binomial(extra, expit(1.1 + skill))
    return table


def season_drives(drives: pd.DataFrame, players: int, effect: np.ndarray, games: int, rng: np.random.Generator) -> pd.DataFrame:
    index = pd.Index(np.arange(1, players + 1), name="player_id")
    ten = drive_subtraction(drives).reindex(index).fillna(0).astype(int)
    extra = rng.integers(3, 200, players)
    scoring = rng.binomial(extra, expit(-1.0 + effect))
    made = rng.binomial(scoring, 0.7)
    fouls = rng.binomial(extra, 0.12)
    return pd.DataFrame(
        {
            "games_played": games + rng.integers(5, 25, players),
            "total_drives": ten["total_drives"] + extra,
            "made_baskets": ten["scoring_s2"] + made,
            "assists": scoring - made,
            "fouls": ten["fouls"] + fouls,
            "points": ten["points"] + 2 * scoring + rng.binomial(scoring, 0.2),
            "ft_mades_in_drive": ten["ft_mades_in_drive"] + rng.binomial(2 * fouls, 0.75),
            "category_closeout_count": ten["category_closeout_count"] + rng.binomial(extra, 0.17),
            "category_pick_count": rng.binomial(extra, 0.4),
            "end_type_turnover_count": rng.binomial(extra, 0.08),
            "end_type_kickout_count": rng.binomial(extra, 0.3),
        },
        index=index,
    )


def season_picks(players: int, rng: np.random.Generator) -> pd.DataFrame:
    picks = rng.integers(0, 300, players)
    return pd.DataFrame(
        {
            "games_played": rng.integers(15, 34, players),
            "possessions_played": rng.integers(200, 2000, players),
            "handler_total_picks": picks,
            "handler_points": rng.binomial(picks, 0.45) * 2,
        },
        index=pd.Index(np.arange(1, players + 1), name="player_id"),
    )


def free_throw_rows(shots: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for shot in shots[shots["ft_attempts"] > 0].itertuples():
        made = int(shot.ft_made)
        for attempt in range(int(shot.ft_attempts)):
            rows.append(
                {
                    "gameId": shot.gameId,
                    "shooterId": shot.shooterId,
                    "shotId": shot.id,
                    "chanceId": shot.chanceId,
                    "possessionId": shot.possessionId,
                    "outcome": attempt < made,
                }
            )
    return pd.DataFrame(rows, columns=["gameId", "shooterId", "shotId", "chanceId", "possessionId", "outcome"])


def synthetic_value_data(
    seed: int,
    shots: int = 900,
    drives: int = 420,
    passes: int = 500,
    games: int = 6,
    players: int = 36,
    contrast: float = 0.25,
) -> tuple[ValueData, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    skill = rng.normal(0.0, 0.2, players)
    effect = rng.normal(0.0, 0.4, players)
    shot_table = synthetic_shots(rng, shots, games, players, skill, contrast)
    drive_table = synthetic_drives(rng, drives, games, players, effect)
    pass_table = synthetic_passes(rng, passes, games, players)
    in_episode = rng.random(drives) < 0.4
    episodes = pd.concat(
        [
            pd.DataFrame(
                {"gameId": drive_table.loc[in_episode, "gameId"], "touchId": drive_table.loc[in_episode, "touchId"], "risk": DRIVE}
            ),
            pd.DataFrame({"gameId": pass_table["gameId"], "touchId": pass_table["episode_id"], "risk": PASS}),
            pd.DataFrame({"gameId": shot_table["gameId"], "touchId": shot_table["episode_id"], "risk": SHOOT}).dropna(),
        ],
        ignore_index=True,
    )
    appearances = pd.concat(
        [
            shot_table[["shooterId", "gameId"]].set_axis(["player", "gameId"], axis=1),
            drive_table[["ballhandlerId", "gameId"]].set_axis(["player", "gameId"], axis=1),
        ]
    )
    position_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    data = ValueData(
        shots=shot_table,
        drives=drive_table,
        passes=pass_table,
        shot_episodes=synthetic_episodes(shot_table, rng),
        chances=pd.DataFrame(),
        free_throws=free_throw_rows(shot_table, rng),
        appearances=appearances.groupby("player")["gameId"].nunique(),
        season={
            "shots": season_shots(shot_table, players, skill, contrast, games, rng),
            "drives": season_drives(drive_table, players, effect, games, rng),
            "picks": season_picks(players, rng),
        },
        total_rows={name: {"rows": players, "total_rows": 0, "total_rows_equal_to_team_sums": 0} for name in ("shots", "drives", "picks")},
        keys=(f"synthetic-{seed}",),
        synthetic=f"synthetic-{seed}",
        gather_positions=_keyframe_table(shot_table["id"], shot_table["gather_gap"], None, position_rng),
        pass_positions=_keyframe_table(pass_table["episode_id"], pass_table["next_gap"], pass_table["next_hoop_distance"], position_rng),
    )
    return data, episodes
