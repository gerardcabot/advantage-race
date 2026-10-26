from __future__ import annotations

import csv
import io
from collections.abc import Mapping

import pandas as pd

from advantage_race.paths import GamePaths

ALIAS_COLUMN = "player_id"
CANONICAL_COLUMN = "canonical_player_id"

PLAYER_ID_COLUMNS = (
    "playerId",
    "startMatchupId",
    "endMatchupId",
    "offPlayerId",
    "defPlayerId",
    "ballhandlerId",
    "ballhandlerDefId",
    "defenderId",
    "foulerId",
    "fouledId",
    "shooterId",
    "passerId",
    "blockerId",
    "closestDefId",
    "receiverId",
    "receiverDefId",
    "toReceiverId",
    "setterId",
    "setterDefId",
    "cutterId",
    "cutterDefId",
    "screenerId",
    "screenerDefId",
    "rebounderId",
    "stealerId",
    "turnedOverId",
)
PLAYER_ID_LIST_COLUMNS = ("offPlayerIds", "defPlayerIds")


def parse_player_aliases(text: str) -> dict[int, int]:
    reader = csv.DictReader(io.StringIO(text))
    required = {ALIAS_COLUMN, CANONICAL_COLUMN}
    if reader.fieldnames is None or not required <= set(reader.fieldnames):
        raise ValueError(f"player alias table must have columns {sorted(required)}")
    return {int(row[ALIAS_COLUMN]): int(row[CANONICAL_COLUMN]) for row in reader}


def load_player_aliases(paths: GamePaths) -> dict[int, int]:
    return parse_player_aliases(paths.aliases.read_text())


def canonical_id(player_id: int, aliases: Mapping[int, int]) -> int:
    return aliases.get(player_id, player_id)


def canonicalize_series(column: pd.Series, aliases: Mapping[int, int]) -> pd.Series:
    mapped = column.map(aliases)
    return mapped.where(mapped.notna(), column).astype(column.dtype)


def canonicalize_events(events: dict[str, pd.DataFrame], aliases: Mapping[int, int]) -> dict[str, pd.DataFrame]:
    canonical: dict[str, pd.DataFrame] = {}
    for family, table in events.items():
        updated = table.copy()
        for column in PLAYER_ID_COLUMNS:
            if column in updated.columns:
                updated[column] = canonicalize_series(updated[column], aliases)
        for column in PLAYER_ID_LIST_COLUMNS:
            if column in updated.columns:
                updated[column] = updated[column].map(
                    lambda ids: [canonical_id(int(value), aliases) for value in ids] if isinstance(ids, list) else ids
                )
        canonical[family] = updated
    return canonical
