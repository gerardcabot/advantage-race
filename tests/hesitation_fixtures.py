from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from advantage_race.hesitation_value import STEP6_REQUIRED, ShotCurves

RESAMPLES = 60
THETA_DRAWS = 7
PV0 = 0.9
C_DRIVE = 0.3
FREE_THROW = 0.05
CLOSEOUT_INTERVAL = {"low": -0.2, "high": 0.4}
MARK = "synthetic-test"


def game_values(games: list[Any], base: float) -> dict[str, float]:
    return {str(game): base + 0.01 * position for position, game in enumerate(games)}


def rho_draws(resamples: int) -> dict[str, list[float | None]]:
    steps = np.arange(resamples)
    made = [None if step % 5 == 0 else float(0.01 * (step % 3)) for step in steps]
    return {
        "three_miss": (0.4 + 0.02 * np.sin(steps)).tolist(),
        "three_made": made,
        "two_miss": (0.5 + 0.02 * np.cos(steps)).tolist(),
        "two_made": (0.01 + 0.005 * np.sin(steps)).tolist(),
    }


def step6_payloads(
    catches: pd.DataFrame, resamples: int = RESAMPLES, synthetic: str | None = MARK
) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    games = sorted(catches["gameId"].unique().tolist())
    shots = catches[catches["decision"].eq("shoot")].reset_index(drop=True)
    shots = shots.iloc[: max(len(shots) - 3, 0)]
    three = (np.arange(len(shots)) % 2 == 0).tolist()
    p_made = np.linspace(0.3, 0.6, len(shots))
    v_fg = np.where(three, 3 * p_made, 2 * p_made)
    gather_gap = np.linspace(1.0, 9.0, len(shots))
    predictions = {
        "id": [f"s{index}" for index in range(len(shots))] + ["no_episode"],
        "episode_id": shots["episode_id"].astype(str).tolist() + [None],
        "gameId": shots["gameId"].tolist() + [games[0]],
        "three": three + [True],
        "gather_gap": gather_gap.tolist() + [4.0],
        "p_made": p_made.tolist() + [0.4],
        "v_fg": v_fg.tolist() + [1.2],
        "v_pts": (v_fg + 0.02).tolist() + [1.22],
        "v_h": (v_fg + 0.3).tolist() + [1.5],
        "horizon": "possession",
    }
    for scenario in ("label_sufficient", "gap_only"):
        shift = 0.0 if scenario == "label_sufficient" else 0.05
        predictions[f"{scenario}_gather_v_fg"] = [
            float(value + shift) if flag else None for value, flag in zip(v_fg, three, strict=True)
        ] + [1.2]
        predictions[f"{scenario}_gather_v_h_fg"] = [
            float(value + shift + 0.25) if flag else None for value, flag in zip(v_fg, three, strict=True)
        ] + [1.45]
    drivers = sorted(catches.loc[catches["decision"].eq("drive"), "receiverId"].unique().tolist())
    known = drivers[: max(len(drivers) - 2, 0)]
    rng = np.random.default_rng(5)
    theta = rng.normal(0.8, 0.1, (THETA_DRAWS, len(known)))
    steps = np.arange(resamples)
    mapping_draws = {
        "delta": (2.0 + 0.1 * np.sin(steps)).tolist(),
        "intercept": (1.0 + 0.05 * np.cos(steps)).tolist(),
        "slope": (-1.0 + 0.02 * np.sin(steps)).tolist(),
        "mean_contested": [0.8] * resamples,
        "mean_uncontested": [1.8] * resamples,
        "support_low": [0.0] * resamples,
        "support_high": [20.0] * resamples,
        "n": [500] * resamples,
        "n_contested": [200] * resamples,
        "converged": [True] * resamples,
    }
    payloads: dict[str, dict[str, Any]] = {
        "label_value": {
            "conditional_ml": {"delta": 0.4},
            "p_con": 0.33,
            "evidence": "not_detected",
            "bootstrap": {"delta": (0.4 + 0.05 * np.cos(steps)).tolist(), "p_con": (0.33 + 0.01 * np.sin(steps)).tolist()},
        },
        "scenario_curves": {
            "curves": {},
            "label_model": {"gather": {"mapping": {"intercept": 1.0, "slope": -1.0, "support": [0.0, 20.0]}, "draws": mapping_draws}},
            "free_throw_constant": {"gather": {"value": FREE_THROW, "leave_one_game_out": game_values(games, FREE_THROW)}},
            "horizon": "possession",
            "per_tenth_of_a_second": "slope x closing speed x 0.1",
        },
        "shot_value": {"horizon": "possession", "causal": False},
        "shot_predictions": predictions,
        "verdicts": {},
        "drive_value": {
            "players": {
                "possession": {
                    "players": [
                        {"player_id": int(player), "theta": {"mean": float(theta[:, column].mean())}} for column, player in enumerate(known)
                    ],
                    "average_player": {"theta": {"mean": 0.7}},
                }
            },
            "continuation": {
                "rebuild": {
                    "possession": {
                        "estimate": C_DRIVE,
                        "resamples": (C_DRIVE + 0.01 * np.sin(steps)).tolist(),
                        "leave_one_game_out": game_values(games, C_DRIVE),
                    }
                }
            },
            "origin_differences": {"possession": {"closeout_origin": {"possession_points": {"interval": CLOSEOUT_INTERVAL}}}},
            "theta_draws_file": {"possession": "drive_value_theta_possession.npz"},
            "horizon": "possession",
        },
        "pass_value": {
            "pv0_possession": {
                "estimate": PV0,
                "resamples": (PV0 + 0.01 * np.cos(steps)).tolist(),
                "leave_one_game_out": game_values(games, PV0),
            },
            "horizon": "possession",
        },
        "leave_one_game_out": {},
        "shot_continuation": {"cells": {"three": {"miss": {"rho": 0.4}, "made": {"rho": None}}}, "draws": rho_draws(resamples)},
    }
    for name, keys in STEP6_REQUIRED.items():
        for key in keys:
            payloads[name].setdefault(key, None)
        payloads[name]["output"] = name
        payloads[name]["synthetic"] = synthetic
    arrays = {"players": np.array(known, dtype=np.int64), "theta": theta, "average_theta": rng.normal(0.7, 0.1, THETA_DRAWS)}
    return payloads, arrays


def write_payloads(directory: Path, payloads: dict[str, dict[str, Any]], arrays: dict[str, np.ndarray]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, payload in payloads.items():
        (directory / f"{name}.json").write_text(json.dumps(payload))
    np.savez(directory / "drive_value_theta_possession.npz", **arrays)


def write_step6(
    directory: Path, catches: pd.DataFrame, resamples: int = RESAMPLES, synthetic: str | None = MARK
) -> dict[str, dict[str, Any]]:
    payloads, arrays = step6_payloads(catches, resamples, synthetic)
    write_payloads(directory, payloads, arrays)
    return payloads


def factor(replicate: int | None) -> float:
    return 1.0 if replicate is None else 1.0 + 0.1 * ((replicate % 5) - 2)


def linear_three(gaps: np.ndarray, scenario: str, replicate: int | None = None) -> np.ndarray:
    return factor(replicate) * (0.02 if scenario == "label_sufficient" else 0.03) * np.asarray(gaps, dtype=float)


def linear_two(gaps: np.ndarray, hoop: np.ndarray, replicate: int | None = None) -> np.ndarray:
    return factor(replicate) * (0.01 * np.asarray(gaps, dtype=float) - 0.001 * np.asarray(hoop, dtype=float))


LINEAR = ShotCurves(linear_three, linear_two)
FIXED = ShotCurves(lambda gaps, scenario, _=None: linear_three(gaps, scenario), lambda gaps, hoop, _=None: linear_two(gaps, hoop))
