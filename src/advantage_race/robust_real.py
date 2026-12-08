from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from advantage_race import race_bias, race_report, robust_extras
from advantage_race.closing_data import CLOSEST
from advantage_race.closing_model import ModelSpec, SamplerSettings
from advantage_race.closing_report import (
    GameTables,
    checkpoint_path,
    concatenate,
    draws_path,
    held_out_games,
    logo_spec,
    logo_task_table,
    prepare,
    read_posterior_draws,
)
from advantage_race.episodes import CATCH_ROLLAND
from advantage_race.keyframes import segment_knots
from advantage_race.loaders import load_game_data
from advantage_race.paths import GamePaths
from advantage_race.race_data import person_period, position_rows, rate_change_variance
from advantage_race.robust_model import fit_catch_scales
from advantage_race.robust_t5 import t5_runner
from advantage_race.robust_tasks import PRIMARY_SHAPE, RobustData, Variant, fold_variants, masked_variant, step4_config
from advantage_race.smoothing import iter_segments, load_smoothed_tracking, segment_ids

RAW_AXES = ("x_raw", "y_raw")


def clock_never_runs(panel: pd.DataFrame) -> pd.Series:
    knots = panel.drop_duplicates(["episode_id", "knot"])
    at_risk = knots[knots["primary_at_risk"].eq(True)]
    return at_risk.groupby("episode_id")["game_clock_stopped"].all()


def r0_logo_row(stored: Mapping[str, Any]) -> dict[str, Any]:
    return {"elpd": float(stored["elpd"]), "diagnostics": {"passed": bool(stored["diagnostics_passed"])}, "typical": {}}


def build_real_data(
    cache_dir: Path, games: Sequence[GameTables], aliases: Mapping[int, int], settings: SamplerSettings, workers: int
) -> RobustData:
    episodes, panel = concatenate(games)
    prepared = prepare(episodes, panel, CLOSEST)
    arrays = prepared.arrays
    full = Variant(arrays, fit_catch_scales(arrays))
    config = step4_config(settings, workers)
    spec = ModelSpec(shape=PRIMARY_SHAPE)
    held_out = held_out_games(cache_dir, games, aliases)
    folds = {game: fold_variants(task[0], task[1]) for (game, _), task in logo_task_table(games, held_out, config, [spec]).items()}
    r0_path = draws_path(cache_dir, games, config, PRIMARY_SHAPE, spec)
    if not r0_path.is_file():
        raise FileNotFoundError(f"step 4's primary draws file is missing ({r0_path}); R0 is read, not refitted (design §3.1)")
    r0_logo = {}
    for game in games:
        path = checkpoint_path(cache_dir, games, config, "logo", [game.game_id, PRIMARY_SHAPE], logo_spec(spec))
        if path.is_file():
            r0_logo[game.game_id] = r0_logo_row(json.loads(path.read_text()))
    rows = person_period(episodes, panel)
    table = prepared.table
    flagged = robust_extras.extrapolated_cells(table, rows, panel, arrays.gap.shape) & arrays.at_risk
    with_extrapolated = flagged.any(axis=1)
    sources = table["episode_id"].map(episodes.set_index("episode_id")["catch_source"]).to_numpy()
    never = table["episode_id"].map(clock_never_runs(panel)).fillna(False).to_numpy(dtype=bool)
    variants = {
        "T4-a": robust_extras.select_catches(arrays, sources == CATCH_ROLLAND),
        "T4-b": robust_extras.select_catches(arrays, ~never),
        "T4-c-drop": robust_extras.select_catches(arrays, ~with_extrapolated),
    }
    built = {name: Variant(value, fit_catch_scales(value)) for name, value in variants.items()}
    built["T4-c"] = masked_variant(arrays, flagged, full.scales)

    def lambda_inputs() -> dict[str, Any]:
        data = race_report.load_race_data(cache_dir, games, aliases)
        race_rows, _ = data.frames(race_report.PRIMARY_DATA)
        return {
            "data": race_bias.positions(position_rows(data.panel, race_rows)),
            "target": rate_change_variance(race_rows),
            "step_s": data.step_s,
        }

    def redetection_inputs() -> pd.DataFrame:
        frames = []
        for game in games:
            paths = GamePaths(cache_dir, game.game_id)
            smoothed = load_smoothed_tracking(paths, load_game_data(paths, aliases), aliases)
            cadence = smoothed.runs.set_index("run")
            for segment, group in iter_segments(smoothed.players, segment_ids(smoothed.players)):
                knots = segment_knots(group, segment, cadence.loc[int(group["run"].iloc[0])], RAW_AXES)
                if knots is not None:
                    frames.append(robust_extras.segment_keyframes(f"{game.game_id}-{segment}", group, knots.times, knots.x, knots.y))
        return pd.concat(frames, ignore_index=True)

    episode_ids = set(table.loc[with_extrapolated, "episode_id"])
    return RobustData(
        "real",
        tuple(game.key for game in games),
        full,
        folds,
        float(np.median(arrays.sigma[arrays.observed])),
        prepared=prepared,
        variants=built,
        r0_fit=read_posterior_draws(r0_path).fit,
        r0_logo=r0_logo,
        lambda_inputs=lambda_inputs,
        redetection_inputs=redetection_inputs,
        t5_runner=t5_runner(cache_dir, games, aliases, held_out, settings, workers, episode_ids),
    )
