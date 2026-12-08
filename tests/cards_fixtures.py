from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit

SYNTHETIC_MARK = "synthetic step 6/7 fixture for the cards tests"


def interval(values: np.ndarray) -> dict[str, float]:
    low, high = np.quantile(values, [0.025, 0.975])
    return {"mean": float(np.mean(values)), "median": float(np.median(values)), "low": float(low), "high": float(high)}


def drive_rows(players: list[int], rng: np.random.Generator) -> list[dict[str, Any]]:
    rows = []
    for player in players:
        drives = int(rng.integers(5, 200))
        rate = expit(rng.normal(-0.3, 0.2, 400))
        shrinkage = drives * 0.04 / (1 + drives * 0.04)
        rows.append(
            {
                "player_id": player,
                "drives": drives,
                "raw_scoring_rate": None,
                "provider_points_per_drive": None,
                "rate": interval(rate),
                "theta": interval(2 * rate),
                "v_drive": interval(2 * rate - 0.9),
                "v_drive_dv_k": interval(2 * rate - 0.95),
                "shrinkage": float(shrinkage),
                "league_posterior": False,
            }
        )
    return rows


def write_end_type_draws(path: Path, players: list[int], rng: np.random.Generator) -> None:
    draws = 400
    tau = np.abs(rng.normal(0.4, 0.05, draws))
    np.savez_compressed(
        path,
        players=np.array(players, dtype=np.int64),
        alpha=rng.normal(-1.5, 0.05, draws),
        tau=tau,
        gamma=np.zeros(draws),
        effect=rng.normal(size=(draws, len(players))) * tau[:, None],
        design=np.zeros((len(players), 1)),
    )


def shooter_block(players: list[int], rng: np.random.Generator, exports: bool) -> dict[str, Any]:
    block: dict[str, Any] = {
        "player_id": players,
        "mean": rng.normal(0, 0.2, len(players)).tolist(),
        "low": (rng.normal(0, 0.2, len(players)) - 0.4).tolist(),
        "high": (rng.normal(0, 0.2, len(players)) + 0.4).tolist(),
    }
    if exports:
        attempts = rng.integers(10, 400, len(players))
        block["attempts"] = attempts.tolist()
        block["made"] = rng.binomial(attempts, 0.45).tolist()
    return block


def step6_payloads(
    players: list[int], directory: Path, rng: np.random.Generator, synthetic: bool, exports: bool = True
) -> dict[str, dict[str, Any]]:
    mark = {"synthetic": SYNTHETIC_MARK} if synthetic else {}
    shooters = {block: shooter_block(players, rng, exports) for block in ("shooter_two", "shooter_three")}
    attempts = rng.integers(5, 300, len(players))
    mean = expit(rng.normal(1.2, 0.4, len(players)))
    step_8 = {
        **mark,
        "shooter_effects": {"label_contrast_companion": None, "tracking": shooters},
        "shooter_curves": {},
        "free_throws": {
            "player_sd": {"mean": 0.45, "median": 0.45, "low": 0.3, "high": 0.6},
            "per_player": {
                "player_id": players,
                "mean": mean.tolist(),
                "low": (mean * 0.85).tolist(),
                "high": np.minimum(mean * 1.1, 0.999).tolist(),
                "attempts": attempts.tolist(),
            },
        },
        "drive_players": {
            "possession": {
                "players": drive_rows(players, rng),
                "average_player": {"rate": interval(expit(rng.normal(-0.3, 0.02, 400)))},
            }
        },
        "end_type_shares": {
            name: {"alpha": interval(np.zeros(4)), "tau": interval(np.ones(4)), "diagnostics": {}} for name in ("turnover", "kickout")
        },
        "end_type_draws_files": {},
    }
    if exports:
        step_8["free_throws"]["player_sd_draws"] = np.abs(rng.normal(0.45, 0.05, 400)).tolist()
        step_8["drive_players"]["possession"]["alpha_draws"] = rng.normal(-0.3, 0.02, 400).tolist()
        step_8["drive_players"]["possession"]["tau_draws"] = np.abs(rng.normal(0.35, 0.05, 400)).tolist()
    for name in ("turnover", "kickout"):
        path = directory / f"{name}_full.npz"
        write_end_type_draws(path, players, rng)
        step_8["end_type_draws_files"][name] = str(path)
    return {
        "step_8": step_8,
        "drive_value": {**mark, "horizon": "possession", "causal": False, "population": "drives"},
        "verdicts": {**mark, "drive": {"verdict": "fixture drive verdict"}},
        "shot_value": {**mark, "draws": {"V1": {"sd_draws": {block: np.abs(rng.normal(0.3, 0.05, 400)).tolist() for block in shooters}}}},
    }


def write_step6(directory: Path, players: list[int], seed: int = 0, synthetic: bool = True, exports: bool = True) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for name, payload in step6_payloads(players, directory, rng, synthetic, exports).items():
        (directory / f"{name}.json").write_text(json.dumps(payload))
    return directory


def write_step7(directory: Path, evidence: str, synthetic: bool = True) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    mark = {"synthetic": SYNTHETIC_MARK} if synthetic else {}
    primary = {**mark, "evidence": evidence, "sentence": "Fixture sentence.", "headline": {}, "causal": False}
    (directory / "primary.json").write_text(json.dumps(primary))
    (directory / "dose_response.json").write_text(json.dumps({**mark, "spline": {"x": [0, 1], "y": [0, 0.1]}}))
    return directory
