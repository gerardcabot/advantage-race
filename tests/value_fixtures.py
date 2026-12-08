from __future__ import annotations

import numpy as np
import pandas as pd

SHOT_SEASON_COLUMNS = (
    "games_played",
    "uncontested_three_attempts",
    "uncontested_three_mades",
    "contested_three_attempts",
    "contested_three_mades",
    "cns_three_attempts",
    "cns_three_mades",
    "od_three_attempts",
    "od_three_mades",
    "cl_blocked_attempts",
)


def season_rows(records: list[dict[str, object]], columns: tuple[str, ...] = SHOT_SEASON_COLUMNS) -> pd.DataFrame:
    base = {"competition_id": 1, "season_id": 2, "team_id": 9, "avg_attempts_distance": 14.5}
    rows = []
    for record in records:
        row = {**base, **{name: 0 for name in columns}, **record}
        rows.append(row)
    return pd.DataFrame(rows)


def shot(
    shot_id: str,
    shooter: int,
    contested: bool | None,
    made: bool,
    three: bool = True,
    fouled: bool = False,
    catch_and_shoot: bool | None = True,
    game: int = 1,
) -> dict[str, object]:
    return {
        "id": shot_id,
        "gameId": game,
        "shooterId": shooter,
        "three": three,
        "outcome": made,
        "fouled": fouled,
        "contested": contested,
        "catchAndShoot": catch_and_shoot,
    }


def planted_cells(n_players: int, contrast: float, seed: int, attempts: tuple[int, int] = (40, 120), skill_sd: float = 0.3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    skill = rng.normal(-0.6, skill_sd, n_players)
    n_1 = rng.integers(attempts[0] // 2, attempts[0] * 2, n_players)
    n_0 = rng.integers(attempts[1] // 2, attempts[1] * 2, n_players)
    y_1 = rng.binomial(n_1, 1 / (1 + np.exp(-(skill + contrast))))
    y_0 = rng.binomial(n_0, 1 / (1 + np.exp(-skill)))
    return pd.DataFrame({"n_1": n_1, "y_1": y_1, "n_0": n_0, "y_0": y_0}, index=pd.Index(np.arange(100, 100 + n_players), name="player_id"))
