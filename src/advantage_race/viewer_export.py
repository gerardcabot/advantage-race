from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from advantage_race.closing_model import ClosingFit, context_curves, group_effects, integrated_rate
from advantage_race.closing_report import read_posterior_draws
from advantage_race.episode_store import episodes_key
from advantage_race.loaders import load_game_data
from advantage_race.paths import GamePaths
from advantage_race.smoothing import DEFAULT_PRED_ERROR_READING
from advantage_race.viewer_results import (
    BUNDLE_NAME,
    ClosingReference,
    RaceHazards,
    hazard_table,
    read_value_outputs,
    trim_value_outputs,
    write_bundle,
)

FREE_SHAPE = "free_shape"
ZONE = "zone"
CHECK_OPENNESS = (-1.0, 0.0, 1.0)
CHECK_TOLERANCE_FT = 1e-3


class ExportCheckError(RuntimeError):
    pass


def _zone_effects(samples: dict[str, np.ndarray], fit: ClosingFit, target: str, n_zones: int) -> np.ndarray:
    if ZONE not in fit.spec.target_groups(target):
        return np.zeros((fit.n_draws, n_zones))
    return np.asarray(samples[f"{target}_{ZONE}_effect"])[:, :n_zones]


def closing_reference(fit: ClosingFit) -> ClosingReference:
    if fit.spec.shape != FREE_SHAPE:
        raise ValueError(f"the viewer reproduces the primary {FREE_SHAPE} curve, not {fit.spec.shape}")
    samples = group_effects(fit)
    times = fit.step_s * np.arange(fit.n_rows)
    shape_sites = {name: samples[name] for name in ("shape_sd", "shape_increments")}
    integrate = jax.jit(jax.vmap(lambda params: integrated_rate(params, fit.shape_grid, jnp.asarray(times))))
    integrated = np.asarray(integrate({name: jnp.asarray(values) for name, values in shape_sites.items()}), dtype=float)
    zones = tuple(str(level) for level in fit.levels.get(ZONE, ()))
    return ClosingReference(
        gap_center=fit.priors.gap_center,
        gap_scale=fit.priors.gap_scale,
        times_s=times,
        integrated=integrated,
        c_intercept=np.asarray(samples["c_intercept"], dtype=float),
        c_openness=np.asarray(samples["c_openness"], dtype=float),
        log_tau_intercept=np.asarray(samples["log_tau_intercept"], dtype=float),
        log_tau_openness=np.asarray(samples["log_tau_openness"], dtype=float),
        zones=zones,
        c_zone=_zone_effects(samples, fit, "c", len(zones)),
        log_tau_zone=_zone_effects(samples, fit, "log_tau", len(zones)),
    )


def check_reference(reference: ClosingReference, fit: ClosingFit) -> float:
    worst = 0.0
    contexts: list[tuple[dict[str, int], str | None]] = [({}, None)]
    contexts += [({ZONE: position}, zone) for position, zone in enumerate(reference.zones)]
    for groups, zone in contexts:
        for openness in CHECK_OPENNESS:
            expected, _ = context_curves(fit, groups, openness, reference.times_s)
            start = reference.gap_center + openness * reference.gap_scale
            produced = reference.draws(start, reference.times_s, zone)
            worst = max(worst, float(np.max(np.abs(produced - expected))))
    if worst > CHECK_TOLERANCE_FT:
        raise ExportCheckError(f"viewer closing curve differs from the step 4 code by {worst:.2e} ft")
    return worst


def race_hazards(source: Path) -> tuple[RaceHazards, int]:
    with np.load(source, allow_pickle=False) as stored:
        hazards = stored["hazards"]
        episode_ids = stored["episode_id"]
        rows = stored["row"]
        causes = tuple(str(cause) for cause in stored["causes"])
    return RaceHazards(causes, hazard_table(episode_ids, rows, causes, hazards)), int(hazards.shape[0])


def closing_summary_for(cache_dir: Path, closing_code: str) -> dict[str, Any]:
    candidates = []
    for path in sorted((cache_dir / "closing").glob("closing_curve_*.json")):
        summary = json.loads(path.read_text())
        if summary.get("code") == closing_code and "draws" in summary:
            candidates.append(summary)
    if len(candidates) != 1:
        raise ValueError(f"expected one step 4 summary with code {closing_code} and draws, found {len(candidates)}")
    return candidates[0]


def export_viewer_results(cache_dir: Path, race_summary_path: Path, game_ids: Sequence[int], destination: Path | None = None) -> Path:
    race_summary = json.loads(race_summary_path.read_text())
    closing_summary = closing_summary_for(cache_dir, race_summary["closing_code"])
    primary = closing_summary["primary_model"]
    fit = read_posterior_draws(cache_dir / closing_summary["draws"][primary]).fit
    reference = closing_reference(fit)
    worst = check_reference(reference, fit)
    hazards, hazard_draws = race_hazards(cache_dir / race_summary["outputs"]["hazard_files"]["A"])
    keys = {}
    for game_id in game_ids:
        paths = GamePaths(cache_dir, game_id)
        keys[str(game_id)] = episodes_key(paths, load_game_data(paths), DEFAULT_PRED_ERROR_READING)
    typical = closing_summary["primary"]["typical"]
    metadata = {
        "closing_code": closing_summary["code"],
        "closing_model": primary,
        "closing_gap": closing_summary["gap"],
        "closing_draws": int(fit.n_draws),
        "closing_check_max_abs_ft": worst,
        "typical_half_life_s": [typical["half_life_s_low"], typical["half_life_s_median"], typical["half_life_s_high"]],
        "typical_attractor_ft": [typical["attractor_ft_low"], typical["attractor_ft_median"], typical["attractor_ft_high"]],
        "race_code": race_summary["code"],
        "race_model": "A",
        "race_gate_outcome": race_summary["gate"]["outcome"],
        "race_gate_label": race_summary["gate"]["label"],
        "race_hazard_draws": hazard_draws,
        "episodes_keys": keys,
        "value_outputs": trim_value_outputs(read_value_outputs(cache_dir / "value" / "outputs")),
    }
    target = destination or cache_dir / "viewer" / BUNDLE_NAME
    write_bundle(target, metadata, reference, hazards)
    return target
