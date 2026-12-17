from __future__ import annotations

import io
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from advantage_race.acquisition import ChecksumError, Transport, sha256_of
from advantage_race.io_utils import part_path, write_bytes_atomic

BUNDLE_VERSION = 1
BUNDLE_NAME = f"viewer_results_v{BUNDLE_VERSION}.npz"
COVERAGE = 0.95
HALF = 0.5
HAZARD_ROW_CHUNK = 2048
VALUE_OUTPUTS = ("pass_value", "drive_value")


@dataclass(frozen=True)
class ClosingReference:
    gap_center: float
    gap_scale: float
    times_s: np.ndarray
    integrated: np.ndarray
    c_intercept: np.ndarray
    c_openness: np.ndarray
    log_tau_intercept: np.ndarray
    log_tau_openness: np.ndarray
    zones: tuple[str, ...]
    c_zone: np.ndarray
    log_tau_zone: np.ndarray

    def draws(self, start_gap: float, times_s: np.ndarray, zone: str | None = None) -> np.ndarray:
        openness = (start_gap - self.gap_center) / self.gap_scale
        attractor = self.c_intercept + self.c_openness * openness
        log_tau = self.log_tau_intercept + self.log_tau_openness * openness
        if zone is not None and zone in self.zones:
            column = self.zones.index(zone)
            attractor = attractor + self.c_zone[:, column]
            log_tau = log_tau + self.log_tau_zone[:, column]
        times = np.asarray(times_s, dtype=float)
        inside = (times >= self.times_s[0]) & (times <= self.times_s[-1])
        integrated = np.stack([np.interp(times, self.times_s, row) for row in self.integrated])
        decay = np.exp(-integrated * np.exp(-log_tau)[:, None])
        curves = attractor[:, None] + (start_gap - attractor)[:, None] * decay
        curves[:, ~inside] = np.nan
        return curves

    def curve(self, start_gap: float, times_s: np.ndarray, zone: str | None = None) -> pd.DataFrame:
        curves = self.draws(start_gap, times_s, zone)
        tail = (1 - COVERAGE) / 2
        summary = np.full((3, curves.shape[1]), np.nan)
        defined = np.isfinite(curves).all(axis=0)
        if defined.any():
            summary[:, defined] = np.quantile(curves[:, defined], [tail, HALF, 1 - tail], axis=0)
        return pd.DataFrame({"time_s": np.asarray(times_s, dtype=float), "median": summary[1], "low": summary[0], "high": summary[2]})


@dataclass(frozen=True)
class RaceHazards:
    causes: tuple[str, ...]
    table: pd.DataFrame

    def for_episode(self, episode_id: str) -> pd.DataFrame:
        return self.table[self.table["episode_id"].eq(episode_id)].sort_values("row").reset_index(drop=True)


@dataclass(frozen=True)
class ViewerResults:
    metadata: dict[str, Any]
    closing: ClosingReference
    hazards: RaceHazards

    def matches_game(self, game_id: int, episodes_key: str) -> bool:
        return self.metadata.get("episodes_keys", {}).get(str(game_id)) == episodes_key


def hazard_table(episode_ids: Sequence[str], rows: np.ndarray, causes: Sequence[str], hazards: np.ndarray) -> pd.DataFrame:
    tail = (1 - COVERAGE) / 2
    n_rows = hazards.shape[1]
    low = np.empty(hazards.shape[1:])
    high = np.empty(hazards.shape[1:])
    mean = np.empty(hazards.shape[1:])
    for start in range(0, n_rows, HAZARD_ROW_CHUNK):
        chunk = np.asarray(hazards[:, start : start + HAZARD_ROW_CHUNK], dtype=float)
        low[start : start + HAZARD_ROW_CHUNK], high[start : start + HAZARD_ROW_CHUNK] = np.quantile(chunk, [tail, 1 - tail], axis=0)
        mean[start : start + HAZARD_ROW_CHUNK] = chunk.mean(axis=0)
    columns: dict[str, Any] = {"episode_id": np.asarray(episode_ids, dtype=str), "row": np.asarray(rows, dtype=np.int64)}
    for position, cause in enumerate(causes):
        columns[f"{cause}_mean"] = mean[:, position].astype(np.float32)
        columns[f"{cause}_low"] = low[:, position].astype(np.float32)
        columns[f"{cause}_high"] = high[:, position].astype(np.float32)
    return pd.DataFrame(columns)


def bundle_arrays(metadata: Mapping[str, Any], closing: ClosingReference, hazards: RaceHazards) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {
        "metadata": np.array(json.dumps({**metadata, "bundle_version": BUNDLE_VERSION, "coverage": COVERAGE})),
        "closing/gap_center": np.array(closing.gap_center),
        "closing/gap_scale": np.array(closing.gap_scale),
        "closing/times_s": closing.times_s.astype(np.float64),
        "closing/integrated": closing.integrated.astype(np.float32),
        "closing/c_intercept": closing.c_intercept.astype(np.float32),
        "closing/c_openness": closing.c_openness.astype(np.float32),
        "closing/log_tau_intercept": closing.log_tau_intercept.astype(np.float32),
        "closing/log_tau_openness": closing.log_tau_openness.astype(np.float32),
        "closing/zones": np.array(closing.zones, dtype=str),
        "closing/c_zone": closing.c_zone.astype(np.float32),
        "closing/log_tau_zone": closing.log_tau_zone.astype(np.float32),
        "race/causes": np.array(hazards.causes, dtype=str),
    }
    for column in hazards.table.columns:
        values = hazards.table[column].to_numpy()
        arrays[f"race/{column}"] = values.astype(str) if column == "episode_id" else values
    return arrays


def write_bundle(destination: Path, metadata: Mapping[str, Any], closing: ClosingReference, hazards: RaceHazards) -> None:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **bundle_arrays(metadata, closing, hazards))
    write_bytes_atomic(destination, buffer.getvalue())


def read_bundle(source: Path) -> ViewerResults:
    with np.load(source, allow_pickle=False) as stored:
        content = {name: stored[name] for name in stored.files}
    metadata = json.loads(str(content["metadata"]))
    if metadata.get("bundle_version") != BUNDLE_VERSION:
        raise ValueError(f"{source}: bundle version {metadata.get('bundle_version')} is not {BUNDLE_VERSION}")
    closing = ClosingReference(
        gap_center=float(content["closing/gap_center"]),
        gap_scale=float(content["closing/gap_scale"]),
        times_s=content["closing/times_s"].astype(float),
        integrated=content["closing/integrated"].astype(float),
        c_intercept=content["closing/c_intercept"].astype(float),
        c_openness=content["closing/c_openness"].astype(float),
        log_tau_intercept=content["closing/log_tau_intercept"].astype(float),
        log_tau_openness=content["closing/log_tau_openness"].astype(float),
        zones=tuple(str(zone) for zone in content["closing/zones"]),
        c_zone=content["closing/c_zone"].astype(float),
        log_tau_zone=content["closing/log_tau_zone"].astype(float),
    )
    causes = tuple(str(cause) for cause in content["race/causes"])
    table = pd.DataFrame(
        {name.removeprefix("race/"): values for name, values in content.items() if name.startswith("race/") and name != "race/causes"}
    )
    return ViewerResults(metadata, closing, RaceHazards(causes, table))


def fetch_bundle(url: str, sha256: str, destination: Path, transport: Transport) -> Path:
    if destination.is_file() and sha256_of(destination) == sha256:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = part_path(destination)
    try:
        transport.download(url, partial)
        if sha256_of(partial) != sha256:
            raise ChecksumError(f"{url}: downloaded bundle does not match sha256 {sha256}")
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
    return destination


PASS_LABEL = "average points after a pass in the ten games (the same for every catch)"
DRIVE_LABEL = "this receiver's average after a drive, pulled towards the league average"
AVERAGE_DRIVE_LABEL = "league-average drive (no season drives for this receiver)"
RELEASE_TAG = re.compile(r"/releases/download/([^/]+)/")


def results_source(url: str | None) -> str:
    tag = RELEASE_TAG.search(url or "")
    return f"Model results: {tag.group(1)} release (checksum verified)" if tag else "Model results: local export"


@dataclass(frozen=True)
class OptionValue:
    option: str
    estimate: float
    low: float | None
    high: float | None
    horizon: str
    label: str


def _interval_bounds(interval: object) -> tuple[float | None, float | None]:
    if isinstance(interval, Mapping) and "low" in interval and "high" in interval:
        return float(interval["low"]), float(interval["high"])
    return None, None


def pass_option(output: Mapping[str, Any]) -> OptionValue | None:
    horizon = output.get("horizon")
    delivered = output.get(f"pv0_{horizon}")
    if not isinstance(delivered, Mapping) or "estimate" not in delivered:
        return None
    low, high = _interval_bounds(delivered.get("interval"))
    return OptionValue("pass", float(delivered["estimate"]), low, high, str(horizon), PASS_LABEL)


def drive_option(output: Mapping[str, Any], player_id: int) -> OptionValue | None:
    horizon = output.get("horizon")
    table = output.get("players", {}).get(horizon) if isinstance(output.get("players"), Mapping) else None
    if not isinstance(table, Mapping):
        return None
    rows = {int(row["player_id"]): row for row in table.get("players", []) if "player_id" in row}
    if player_id in rows:
        value, label = rows[player_id].get("v_drive"), DRIVE_LABEL
    else:
        value, label = table.get("average_player", {}).get("v_drive"), AVERAGE_DRIVE_LABEL
    if not isinstance(value, Mapping) or "mean" not in value:
        return None
    low, high = _interval_bounds(value)
    return OptionValue("drive", float(value["mean"]), low, high, str(horizon), label)


def read_value_outputs(directory: Path) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for name in VALUE_OUTPUTS:
        path = directory / f"{name}.json"
        if path.is_file():
            content = json.loads(path.read_text())
            if isinstance(content, dict) and not content.get("synthetic"):
                found[name] = content
    return found


def trim_value_outputs(outputs: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    trimmed: dict[str, dict[str, Any]] = {}
    if "pass_value" in outputs:
        source = outputs["pass_value"]
        delivered = f"pv0_{source.get('horizon')}"
        trimmed["pass_value"] = {key: source[key] for key in ("horizon", "label", delivered) if key in source}
        if isinstance(trimmed["pass_value"].get(delivered), Mapping):
            trimmed["pass_value"][delivered] = {key: source[delivered][key] for key in ("estimate", "interval") if key in source[delivered]}
    if "drive_value" in outputs:
        source = outputs["drive_value"]
        horizon = source.get("horizon")
        table = source.get("players", {}).get(horizon, {}) if isinstance(source.get("players"), Mapping) else {}
        trimmed["drive_value"] = {
            "horizon": horizon,
            "players": {
                horizon: {
                    "players": [{"player_id": row["player_id"], "v_drive": row.get("v_drive")} for row in table.get("players", [])],
                    "average_player": {"v_drive": table.get("average_player", {}).get("v_drive")},
                }
            },
        }
    return trimmed


def option_values(outputs: Mapping[str, Mapping[str, Any]], receiver_id: int) -> list[OptionValue]:
    values = []
    if "pass_value" in outputs:
        values.append(pass_option(outputs["pass_value"]))
    if "drive_value" in outputs:
        values.append(drive_option(outputs["drive_value"], receiver_id))
    return [value for value in values if value is not None]
