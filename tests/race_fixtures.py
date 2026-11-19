from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from advantage_race.closing_report import GameTables
from advantage_race.episodes import CENSORED, PRECEDING_FAMILIES, RISKS, TOUCH_END
from advantage_race.geometry import pair_geometry, speed_toward_point
from advantage_race.race_model import Params, RaceDesign, logits
from advantage_race.race_simulation import draw_causes

STEP_S = 0.1
ZONES = ("key", "far", "left wing three", "right wing three", "middle three")
PRECEDING = (None, "picks", "handoffs")
HOOP = (-40.75, 0.0)
SHOT_LEADS_S = (0.2, 0.3, 0.32, 0.4, 0.5, 0.56)


def _catch(rng: np.random.Generator, game_id: int, index: int, decided_before: bool) -> tuple[dict[str, object], pd.DataFrame]:
    episode_id = f"g{game_id}e{index:04d}"
    n_risk = int(rng.integers(1, 14))
    knots = np.arange(1, n_risk + 2)
    times = STEP_S * (knots - 1)
    receiver = np.array([-25.0 + rng.normal(0, 3), rng.normal(0, 6)])
    receiver_velocity = rng.normal(0, 2, 2)
    receiver_xy = receiver[None, :] + times[:, None] * receiver_velocity[None, :]
    receiver_before = receiver_xy - STEP_S * receiver_velocity[None, :]
    defenders = 201 + 10 * game_id + np.arange(3)
    parts = []
    start_gaps = rng.uniform(2.0, 12.0, 3)
    for position, defender in enumerate(defenders):
        angle = rng.uniform(0, 2 * np.pi)
        direction = np.array([np.cos(angle), np.sin(angle)])
        closing = rng.uniform(0.0, 6.0)
        offsets = np.maximum(start_gaps[position] - closing * times, 0.8)
        defender_xy = receiver_xy + offsets[:, None] * direction[None, :]
        previous = np.vstack([defender_xy[:1] + closing * STEP_S * direction[None, :], defender_xy[:-1]])
        defender_velocity = (defender_xy - previous) / STEP_S
        receiver_v = (receiver_xy - receiver_before) / STEP_S
        sigma_receiver = rng.uniform(0.2, 0.6, len(knots))
        sigma_defender = rng.uniform(0.2, 0.6, len(knots))
        geometry = pair_geometry(
            (receiver_xy[:, 0], receiver_xy[:, 1], receiver_v[:, 0], receiver_v[:, 1], sigma_receiver),
            (defender_xy[:, 0], defender_xy[:, 1], defender_velocity[:, 0], defender_velocity[:, 1], sigma_defender),
            HOOP,
        )
        parts.append(
            pd.DataFrame(
                {
                    "episode_id": episode_id,
                    "gameId": game_id,
                    "knot": knots,
                    "t_start": times - 0.03,
                    "receiver_x": receiver_xy[:, 0],
                    "receiver_y": receiver_xy[:, 1],
                    "receiver_vx": receiver_v[:, 0],
                    "receiver_vy": receiver_v[:, 1],
                    "receiver_speed": np.hypot(receiver_v[:, 0], receiver_v[:, 1]),
                    "receiver_sigma": sigma_receiver,
                    "receiver_hoopward_speed": speed_toward_point(
                        receiver_xy[:, 0], receiver_xy[:, 1], receiver_v[:, 0], receiver_v[:, 1], *HOOP
                    ),
                    "defenderId": defender,
                    "defender_x": defender_xy[:, 0],
                    "defender_y": defender_xy[:, 1],
                    "defender_vx": defender_velocity[:, 0],
                    "defender_vy": defender_velocity[:, 1],
                    "defender_sigma": sigma_defender,
                    "distance": geometry.distance,
                    "distance_sigma": geometry.sigma_distance,
                    "approach_speed": geometry.approach_speed,
                    "game_clock_stopped": False,
                    "franks_guard": float(position == 0),
                    "franks_residual": 1.0 + position,
                }
            )
        )
    panel = pd.concat(parts, ignore_index=True)
    nearest = panel.groupby("knot")["distance"].transform("min")
    panel["closest"] = panel["distance"].eq(nearest)
    censored = bool(rng.random() < 0.02)
    cause = CENSORED if censored else str(rng.choice(RISKS, p=(0.2, 0.3, 0.12, 0.28, 0.1)))
    decided_before = decided_before and not censored
    lead = float(rng.choice(SHOT_LEADS_S))
    commit_index = n_risk - int(np.ceil(round(lead / STEP_S, 6))) + 1 if cause == "shoot" else n_risk
    commit_before = decided_before or commit_index < 1
    for name, index, outcome, before in (
        ("primary", n_risk, cause, decided_before),
        ("commit", commit_index, cause, commit_before),
        ("action", n_risk, "other" if cause == "dribble" else cause, decided_before),
    ):
        if before:
            panel[f"{name}_at_risk"] = False
            panel[f"{name}_event"] = None
        else:
            panel[f"{name}_at_risk"] = panel["knot"] <= index
            panel[f"{name}_event"] = np.where(panel["knot"] == index, outcome, None)
    zone = ZONES[int(rng.integers(len(ZONES)))]
    preceding = PRECEDING[int(rng.integers(len(PRECEDING)))]
    duration = STEP_S * n_risk
    episode: dict[str, object] = {
        "episode_id": episode_id,
        "gameId": game_id,
        "receiverId": 101,
        "assigned_defenderId": int(defenders[0]) if rng.random() < 0.85 else None,
        "catch_region": zone,
        "pass_flight_s": float(rng.uniform(0.4, 1.4)),
        "pass_distance_tracking": float(rng.uniform(8, 30)),
        "pass_ball_z_max": float(rng.uniform(5, 12)),
        "pass_inbounds": bool(rng.random() < 0.05),
        "passer_drove": bool(rng.random() < 0.07),
        "risk": cause,
        "commit_risk": cause,
        "action_risk": "other" if cause == "dribble" else cause,
        "end_type": TOUCH_END if cause == "other" and rng.random() < 0.3 else cause,
        "duration_s": duration,
        "commit_duration_s": duration - lead if cause == "shoot" else duration,
        "decided_before_catch": decided_before,
        "commit_decided_before_catch": commit_before,
        "action_decided_before_catch": decided_before,
        "shot_clock": float(rng.uniform(2, 24)) if rng.random() > 0.05 else np.nan,
    }
    for family in PRECEDING_FAMILIES:
        episode[f"{family}_seconds_before"] = float(rng.uniform(0.5, 3)) if family == preceding else np.nan
    return episode, panel


def synthetic_games(n_games: int = 4, catches_per_game: int = 60, seed: int = 0) -> list[GameTables]:
    rng = np.random.default_rng(seed)
    games = []
    for game_id in range(1, n_games + 1):
        episodes = []
        panels = []
        for index in range(catches_per_game):
            episode, panel = _catch(rng, game_id, index, decided_before=bool(rng.random() < 0.15))
            episodes.append(episode)
            panels.append(panel)
        games.append(GameTables(game_id, pd.DataFrame(episodes), pd.concat(panels, ignore_index=True), f"key{game_id}"))
    return games


def synthetic_design(seed: int, n_catches: int = 1200, n_rows: int = 20, n_fixed: int = 3, n_causes: int = 3) -> tuple[RaceDesign, Params]:
    rng = np.random.default_rng(seed)
    levels = {"zone": tuple(range(5)), "preceding": tuple(range(3)), "game": tuple(range(6))}
    truth_rng = np.random.default_rng(1000)
    params: Params = {
        "baseline": (np.linspace(-3.2, -2.4, n_causes)[:, None] + np.linspace(0.0, 0.6, n_rows)[None, :])[None],
        "coefficients": truth_rng.normal(0.0, 0.4, (n_causes, n_fixed))[None],
    }
    for group, sd in (("zone", 0.4), ("preceding", 0.3), ("game", 0.1)):
        size = len(levels[group])
        draws = truth_rng.normal(0.0, sd, (n_causes, size))
        params[group] = np.concatenate([draws - draws.mean(axis=1, keepdims=True), np.zeros((n_causes, 2))], axis=1)[None]
        params[f"{group}_sd"] = np.full((1, n_causes), sd)
    codes = {group: rng.integers(0, len(values), n_catches) for group, values in levels.items()}
    rows = np.tile(np.arange(n_rows), n_catches)
    episode = np.repeat(np.arange(n_catches), n_rows)
    fixed = rng.normal(size=(len(rows), n_fixed))
    template = RaceDesign(
        cause=np.zeros(len(rows), dtype=np.int32),
        row=rows.astype(np.int32),
        episode=episode.astype(np.int32),
        fixed=fixed,
        groups={group: codes[group][episode].astype(np.int32) for group in levels},
        columns=tuple(f"x{position}" for position in range(n_fixed)),
        smooth=(),
        causes=tuple(f"cause{position}" for position in range(n_causes)),
        levels=levels,
        episode_ids=tuple(f"e{position:05d}" for position in range(n_catches)),
        row_games=codes["game"][episode],
        n_rows=n_rows,
        step_s=STEP_S,
    )
    draws, keep = draw_causes(logits(params, template)[0], episode, rng)
    design = template.select(keep)
    return replace(design, cause=draws[keep].astype(np.int32)), params


def report_summary(games: int = 10) -> dict[str, object]:
    comparison = {
        "available": True,
        "difference": 12.5,
        "se": 3.0,
        "t_multiplier": 2.262,
        "games_won": 8,
        "games": games,
        "converged": True,
        "passed": True,
    }
    curve = {"low": [0.1, 0.2], "median": [0.15, 0.25], "high": [0.2, 0.3]}
    return {
        "version": 1,
        "code": "step5digest00000",
        "closing_code": "26b1783202052bdf",
        "summary_file": "race/race_summary_0.json",
        "config": {"settings": {"chains": 4}, "stages": ["simulations", "gate"], "thresholds": [3.5, 4.0, 6.0]},
        "runtime_s": 12.0,
        "data": {
            "catches": 3411,
            "decided_before_catch": 553,
            "at_risk_catches": 2858,
            "person_periods": 26970,
            "games": games,
            "step_s": 0.1,
            "horizon": 29,
            "lag_keyframes": 6,
            "rate_change_variance": 1.085,
            "terminal": {"pass": 981},
            "row0_events": {"pass": 68},
            "censored": 18,
            "dead_ball_censored": 14,
            "tracking_ended_censored": 4,
            "missing_closing_speed_rows": 2,
            "shot_clock_missing_share": 0.049,
            "time_zero_catches": 3411,
            "time_zero": {"none": 2858},
            "time_zero_commit": {"shoot": 84},
            "first_events": {"4": {"recovered_first": 549}},
        },
        "simulations": {
            "frozen_at_unix_s": 1.0,
            "code": "step5digest00000",
            "seeds": 100,
            "nuts_seeds": 3,
            "preregistered_counts": True,
            "null": {"passes": 1, "failed_seeds_counted_as_passes": 0, "threshold": 6, "calibrated": True, "events_mean": 2500.0},
            "power": {"power_gap": {"rate": 0.9, "mc_se": 0.03, "failed_seeds": 0, "events_mean": 2500.0}},
            "anticipation": {
                "gate_passes": 50,
                "lag_passes": 2,
                "commit_passes": 40,
                "label_awarded": 1,
                "failed_seeds_counted_as_label": 0,
                "threshold": 6,
                "label_excluded": False,
                "clipped_gaps": 0,
            },
            "recovery": {"converged": 100, "seeds": 100, "failed_seeds": 0, "unbiased": True, "max_laml_decrease": 0.0, "nuts": []},
            "integration": [{"process": "null", "seed": 0, "map_difference": 1.0, "nuts_difference": 1.5, "agree": True}],
            "v4": {"passed": True},
            "map_laml": {"tolerance": 1e-6, "decrease_beyond_tolerance": 0, "fits": 11000},
        },
        "gate": {
            "outcome": "pass",
            "preregistered": {"holds": True, "simulation_counts": True, "real_data_tasks_written_before_the_simulations_were_frozen": []},
            "label": "race signal",
            "gate_fits": 2 * (games + 1),
            "nuts_fits_converged": True,
            "label_fits_converged": True,
            "nuts": {"gate": comparison},
            "map": {"gate": comparison},
            "metrics_from_failed_fits": [],
            "catch_level_se": {"catches": 2858, "se": 4.0},
            "per_cause_decomposition": {"pass": 3.0},
            "brier_sums": {"A": 100.0},
            "relative_improvement_over_null": {"A": 0.1},
            "assigned_excluded_catches": {"difference": 1.0},
            "statements": [],
        },
        "clamped_held_out_rows": {"nuts primary A 114086": 63},
        "map_laml": {"tolerance": 1e-6, "decrease_beyond_tolerance": 0, "fits": 44},
        "agreement": {
            "map_engine": {"validated": True, "failed": []},
            "v1": {"primary": {"passed": True}},
            "v2": {"checks": 3, "all_inside": True, "passed": True},
            "v3": {"passed": True},
            "v4": {"passed": True},
        },
        "first_event_logo": {
            "4": {
                "comparison": {"difference": 50.0, "se": 5.0, "converged": True},
                "relative_improvement": 0.05,
                "held_out_aalen_johansen": [],
            }
        },
        "outputs": {
            "in_sample_aalen_johansen": {
                "4": {"illness_death": {"pooled": {"inside_share": 0.9, "max_abs_difference": 0.01, "by_quantity": {"open": 1.0}}}}
            },
            "spec": {"horizon": 1},
            "population_median": {"from_catch|population|q0.5": curve, "surface": curve},
            "curves_from_failed_fits": [],
            "keys": ["from_catch|population|q0.5", "surface"],
            "failed_fits": [],
            "curves_file": "race/curves_0.json",
            "hazard_files": {},
        },
        "fits": {},
        "protocol": [],
        "bootstrap": {
            "resamples": 999,
            "requested": 999,
            "preregistered": True,
            "resamples_with_a_failed_fit": 0,
            "intervals_file": "race/bootstrap_0.json",
            "written_before_freeze": [],
            "population_median": {"surface": {"low": [0.1, 0.2], "high": [0.2, 0.3], "resamples": 999}},
        },
        "bias": {
            "replicates": 100,
            "shifts": {"offset": {"pass:log1p_gap": {"mean_shift": 0.01, "mc_se": 0.001, "replicates": 100}}},
            "scales": {"target": 1.085, "roughness_ft2": {"offset": 0.0}, "implied_scales": {}},
            "not_calibrated": [],
            "realised_rate_change_variance": {},
            "completed": {"offset": 100},
            "failed": {"offset": 0},
            "written_before_freeze": [],
            "structures_disagree": {},
        },
    }
