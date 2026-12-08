from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from advantage_race import value_continuation, value_shots
from advantage_race.io_utils import write_bytes_atomic, write_text_atomic
from advantage_race.value_continuation import HORIZONS, Rho
from advantage_race.value_label import EVIDENCE, HEADLINE
from advantage_race.value_mapping import SCENARIOS

MOMENTS = ("release", "gather")
SHOOTER_BLOCKS = {"two": "shooter_two", "three": "shooter_three"}
SHOOTER_CURVE_LABEL = (
    "posterior-mean coefficients and shooter effects; gaps at the 5/25/50/75/95% quantiles of the ten-game gaps of the point value; "
    "hoop distance and dribble share at the ten-game means of the point value; the most frequent shot family of the point value; "
    "m_FT(p) = league attempts per fouled shot x the shooter's free-throw probability "
    "(the league probability for a shooter outside the free-throw model)"
)
FREE_THROW_FOLD_LABEL = (
    "for game g: the foul model fitted without g, averaged over the other nine games' threes, times m_FT of the other nine games"
)
SECTIONS = {
    "label_value": ("label", "continuation"),
    "scenario_curves": ("label", "primary"),
    "shot_value": ("tracking", "continuation"),
    "shot_predictions": ("predictions",),
    "g_star": ("frozen",),
    "verdicts": ("label", "tracking", "drive", "pass"),
    "step_8": ("label", "tracking", "drive"),
    "drive_value": ("drive",),
    "pass_value": ("pass",),
    "benchmark": ("benchmark",),
    "leave_one_game_out": ("primary", "continuation", "tracking", "drive", "pass"),
    "shot_continuation": ("continuation",),
}
THETA_DRAWS_FILE = "drive_value_theta_{horizon}.npz"
REQUIRED = {
    "label_value": (
        "bootstrap",
        "posterior_draws",
        "rho_three_resamples",
        "delta_pts",
        "delta_pts_h",
        "headline",
        "points_quantity",
        "horizon",
        "evidence",
        "sentence",
        "causal",
        "assumptions",
        "population",
    ),
    "scenario_curves": ("curves", "label_model", "free_throw_constant", "horizon", "per_tenth_of_a_second"),
    "shot_value": ("draws", "form", "causal", "horizon", "rho", "rho_population", "free_throw_constants"),
    "shot_predictions": ("id", "v_fg", "v_pts", "v_h", "horizon"),
    "g_star": ("exists", "statement", "fed_back_to_step_5"),
    "verdicts": ("label", "tracking", "drive", "pass", "consistency", "distillation_label"),
    "step_8": ("shooter_effects", "shooter_curves", "free_throws", "drive_players", "end_type_shares"),
    "drive_value": (
        "players",
        "ratio_resamples",
        "continuation",
        "origin_adjusted",
        "origin_differences",
        "causal",
        "population",
        "horizon",
        "versions",
    ),
    "pass_value": ("delivered", "horizon", "label", "causal"),
    "benchmark": ("quantity", "value", "label"),
    "leave_one_game_out": ("pass_value", "drive_continuation", "shot_continuation", "free_throws", "label_model", "origin_differences"),
    "shot_continuation": ("cells", "draws", "pooled_constant", "fouled_split", "factor", "rho_made_interval", "horizon"),
}


def available(summary: Mapping[str, Any], name: str) -> bool:
    return all(summary.get(section) is not None for section in SECTIONS[name])


def label_value(summary: Mapping[str, Any]) -> dict[str, Any]:
    label = summary["label"]
    keys = (*REQUIRED["label_value"], "conditional_ml", "interval", "p_con", "delta_pts_h_r0", "player_weighted", "opposite_sign")
    return {key: label[key] for key in keys if key in label}


def free_throw_constant(summary: Mapping[str, Any], moment: str) -> dict[str, Any] | None:
    table = summary.get("predictions")
    if table is None:
        return None
    column = {"release": "gap", "gather": "gather_gap"}[moment]
    rows = [
        index
        for index in range(len(table["id"]))
        if table["three"][index] and table["box"][index] and table["contested"][index] is not None and table[column][index] is not None
    ]
    values = np.array([table["v_pts"][index] - table["v_fg"][index] for index in rows], dtype=float)
    return {
        "quantity": "league mean of P(fouled) x m_FT over the threes of the label model's population (held-out predictions)",
        "threes": len(rows),
        "value": float(np.nanmean(values)) if len(values) else None,
        "leave_one_game_out": summary["tracking"]["free_throw_constant_leave_one_game_out"][moment],
        "leave_one_game_out_quantity": FREE_THROW_FOLD_LABEL,
    }


def scenario_curves(summary: Mapping[str, Any]) -> dict[str, Any]:
    primary = summary["primary"]
    return {
        "horizon": summary["horizon"],
        "curves": primary["curves"],
        "label_model": {
            moment: {key: primary["moments"][moment][key] for key in ("mapping", "draws", "gap_distribution", "curve_gaps", "condition")}
            for moment in MOMENTS
        },
        "free_throw_constant": {moment: free_throw_constant(summary, moment) for moment in MOMENTS},
        "one_number_per_shot": primary["one_number_per_shot"],
        "working_model_sentence_allowed": primary["working_model_sentence_allowed"],
        "per_tenth_of_a_second": "slope x closing speed x 0.1; step 6 delivers the slope per scenario and nothing about the closing speed",
    }


def shot_value_output(summary: Mapping[str, Any]) -> dict[str, Any]:
    tracking = summary["tracking"]
    continuation = summary["continuation"]
    return {
        "form": tracking["form_passed_on"],
        "draws": tracking["draws"],
        "causal": False,
        "horizon": summary["horizon"],
        "rho": continuation["cells"],
        "rho_population": continuation["rho_population"],
        "free_throw_constants": tracking["free_throw_constants"],
        "curves": tracking.get("curves"),
        "support": tracking.get("gap_support"),
        "support_label": tracking.get("gap_support_label"),
        "rule_outcome": tracking["outcome"],
        "twos_label": tracking["twos_label"],
    }


def mean_coefficients(draws: Mapping[str, Any]) -> dict[str, float]:
    values = np.asarray(draws["fixed_draws"], dtype=float).mean(axis=0)
    return {name: float(value) for name, value in zip(draws["names"], values, strict=True)}


def draw_coefficients(draws: Mapping[str, Any], count: int) -> dict[str, np.ndarray]:
    values = np.asarray(draws["fixed_draws"], dtype=float)[:count]
    return {name: values[:, index] for index, name in enumerate(draws["names"])}


def shot_value(
    output: Mapping[str, Any],
    gap: Sequence[float],
    hoop_distance: float,
    three: bool,
    dribbled: float,
    family: str | None = None,
    shooter_effect: float = 0.0,
    horizon: str | None = None,
) -> dict[str, Any]:
    chosen = value_continuation.check_horizon(output["horizon"] if horizon is None else horizon)
    made, fouled = output["draws"][output["form"]], output["draws"]["F1"]
    distance = np.asarray(gap, dtype=float)
    paired = min(len(made["fixed_draws"]), len(fouled["fixed_draws"]))
    by_draw = value_shots.shot_value(
        value_shots.resolve_spec(made["spec"]),
        value_shots.scaling_from(made["scaling"]),
        draw_coefficients(made, paired),
        distance,
        hoop_distance,
        three,
        dribbled,
        None if family is None else [family] * len(distance),
        shooter_effect,
        (value_shots.resolve_spec(fouled["spec"]), value_shots.scaling_from(fouled["scaling"]), draw_coefficients(fouled, paired)),
        {name: float(output["free_throw_constants"][name]["m_ft"]) for name in ("two", "three")},
    )
    result = {key: value.mean(axis=0) if isinstance(value, np.ndarray) and value.ndim > 1 else value for key, value in by_draw.items()}
    cells = output["rho"]["three" if three else "two"]
    rho = Rho(float(cells["miss"]["rho"]), float(np.nan_to_num(cells["made"]["rho"] if cells["made"]["rho"] is not None else 0.0)))
    support = output.get("support")
    return {
        **result,
        "evaluated_at": "mean over the paired posterior draws of the made and the fouled model",
        "support": result["support"] if support is None else support["three" if three else "two"],
        "v_h": value_continuation.value_h(result["v_pts"], result["p_made"], rho, chosen),
        "horizon": chosen,
        "rho_population": output["rho_population"],
    }


def verdicts(summary: Mapping[str, Any]) -> dict[str, Any]:
    label, tracking, drive, passes = (summary[name] for name in ("label", "tracking", "drive", "pass"))
    return {
        "label": {"evidence": label["evidence"], "sentence": label["sentence"], "headline": label["headline"]},
        "tracking": {"rule": tracking["rule"], "outcome": tracking["outcome"], "power": tracking["power"]},
        "drive": {
            name: {"season": rule["season"]["outcome"], "ten_games": rule["ten_games"]["outcome"]} for name, rule in drive["rules"].items()
        },
        "pass": {horizon: passes[horizon]["statement"] for horizon in HORIZONS},
        "measurement_error": summary.get("bias"),
        "calibration": tracking["calibration"],
        "consistency": summary.get("consistency"),
        "distillation_label": tracking["distillation"]["label"],
    }


def free_throw_probabilities(tracking: Mapping[str, Any], players: Sequence[int]) -> dict[str, list[Any]]:
    model = tracking["free_throw_model"]
    fitted = dict(zip(model["per_player"]["player_id"], model["per_player"]["mean"], strict=True))
    league = float(model["league"]["mean"])
    return {
        "value": [float(fitted.get(player, league)) for player in players],
        "source": ["player" if player in fitted else "league" for player in players],
    }


def shooter_curves(summary: Mapping[str, Any]) -> dict[str, Any] | None:
    tracking = summary["tracking"]
    effects = tracking.get("shooter_effects")
    context = tracking.get("curve_context")
    if not effects or context is None or summary.get("continuation") is None:
        return None
    output = shot_value_output(summary)
    made, fouled = output["draws"]["V1"], output["draws"]["F1"]
    foul = (value_shots.resolve_spec(fouled["spec"]), value_shots.scaling_from(fouled["scaling"]), mean_coefficients(fouled))
    players = [int(player) for player in effects[SHOOTER_BLOCKS["three"]]["player_id"]]
    probabilities = free_throw_probabilities(tracking, players)
    horizon = value_continuation.check_horizon(output["horizon"])
    result: dict[str, Any] = {
        "player_id": players,
        "free_throw_probability": probabilities,
        "horizon": horizon,
        "causal": False,
        "rho_population": output["rho_population"],
        "form": output["form"],
        "evaluated_at": SHOOTER_CURVE_LABEL,
    }
    for name, three in (("two", False), ("three", True)):
        point = context[name]
        gaps = np.asarray(point["gaps"], dtype=float)
        family = point.get("family")
        attempts = float(tracking["free_throw_constants"][name]["attempts_per_fouled_shot"])
        m_ft = attempts * np.asarray(probabilities["value"], dtype=float)
        values = value_shots.shot_value(
            value_shots.resolve_spec(made["spec"]),
            value_shots.scaling_from(made["scaling"]),
            mean_coefficients(made),
            gaps,
            float(point["hoop_distance"]),
            three,
            float(point["dribbled"]),
            None if family is None else [family] * len(gaps),
            np.asarray(effects[SHOOTER_BLOCKS[name]]["mean"], dtype=float),
            foul,
            {value: float(tracking["free_throw_constants"][value]["m_ft"]) for value in ("two", "three")},
        )
        cells = output["rho"][name]
        rho = Rho(float(cells["miss"]["rho"]), float(np.nan_to_num(cells["made"]["rho"] if cells["made"]["rho"] is not None else 0.0)))
        v_pts = values["v_fg"] + values["p_fouled"][None, :] * m_ft[:, None]
        result[name] = {
            "gaps": gaps.tolist(),
            "hoop_distance": float(point["hoop_distance"]),
            "dribbled": float(point["dribbled"]),
            "family": family,
            "attempts_per_fouled_shot": attempts,
            "m_ft": m_ft.tolist(),
            "p_made": values["p_made"].tolist(),
            "p_fouled": values["p_fouled"].tolist(),
            "v_fg": values["v_fg"].tolist(),
            "v_pts": v_pts.tolist(),
            "v_h": np.asarray(value_continuation.value_h(v_pts, values["p_made"], rho, horizon)).tolist(),
        }
    return result


def step_8(summary: Mapping[str, Any]) -> dict[str, Any]:
    label, tracking, drive = (summary[name] for name in ("label", "tracking", "drive"))
    return {
        "shooter_effects": {"label_contrast_companion": label.get("player_effects"), "tracking": tracking["shooter_effects"]},
        "shooter_curves": shooter_curves(summary),
        "free_throws": tracking["free_throw_model"],
        "drive_players": drive["players"],
        "end_type_shares": drive["end_types"]["shares"],
        "end_type_draws_files": drive["end_types"]["draws_files"],
    }


def drive_value(summary: Mapping[str, Any]) -> dict[str, Any]:
    drive = summary["drive"]
    return {
        "horizon": drive["horizon"],
        "causal": False,
        "origin_adjusted": False,
        "population": drive["population"],
        "players": drive["players"],
        "theta_draws_file": drive["theta_draws_file"],
        "league_ratios": drive["league_ratios"],
        "ratio_resamples": drive["ratio_resamples"],
        "pairing": drive["pairing"],
        "continuation": drive["continuation"],
        "origin_differences": drive["origin_ten_games"],
        "versions": {name: drive[key] for name, key in (("DV-n", "normal"), ("DV-f", "fouls"))}
        | {f"DV-{name}": rule for name, rule in drive["rules"].items() if name != "primary"}
        | {"DV-k": "the v_drive_dv_k column of every player", "DV-c": drive["origin_between_players"]},
        "interval_check": drive.get("interval_check"),
    }


def pass_value(summary: Mapping[str, Any]) -> dict[str, Any]:
    passes = summary["pass"]
    return {
        "delivered": passes["delivered"],
        "horizon": passes["horizon"],
        "label": passes[passes["horizon"]]["pv0"]["label"],
        "causal": False,
        **{f"pv0_{horizon}": passes[horizon]["pv0"] for horizon in HORIZONS},
        **{
            f"checks_{horizon}": {key: passes[horizon][key] for key in ("comparisons", "statement", "fitted_function", "calibration")}
            for horizon in HORIZONS
        },
        "horizon_difference": passes["horizon_difference"],
    }


def leave_one_game_out(summary: Mapping[str, Any]) -> dict[str, Any]:
    drive, passes, tracking = summary["drive"], summary["pass"], summary["tracking"]
    origin = drive["origin_ten_games"]
    return {
        "pass_value": {horizon: passes[horizon]["pv0"]["leave_one_game_out"] for horizon in HORIZONS},
        "drive_continuation": {
            version: {horizon: values[horizon]["leave_one_game_out"] for horizon in HORIZONS}
            for version, values in drive["continuation"].items()
        },
        "shot_continuation": summary["continuation"]["leave_one_game_out"],
        "free_throws": tracking["free_throw_constants_leave_one_game_out"],
        "label_model": {moment: summary["primary"]["moments"][moment]["leave_one_game_out"] for moment in MOMENTS},
        "origin_differences": {
            horizon: {
                group: {name: item["leave_one_game_out"] for name, item in origin[horizon][group].items()}
                for group in ("closeout_origin", "catch_episode")
                if group in origin[horizon]
            }
            for horizon in HORIZONS
        },
    }


def shot_continuation(summary: Mapping[str, Any]) -> dict[str, Any]:
    return dict(summary["continuation"])


BUILDERS = {
    "label_value": label_value,
    "scenario_curves": scenario_curves,
    "shot_value": shot_value_output,
    "shot_predictions": lambda summary: dict(summary["predictions"]),
    "g_star": lambda summary: dict(summary["frozen"]),
    "verdicts": verdicts,
    "step_8": step_8,
    "drive_value": drive_value,
    "pass_value": pass_value,
    "benchmark": lambda summary: dict(summary["benchmark"]),
    "leave_one_game_out": leave_one_game_out,
    "shot_continuation": shot_continuation,
}


def outputs(summary: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    marker = summary.get("synthetic")
    return {
        name: {**builder(summary), "output": name, "synthetic": marker} for name, builder in BUILDERS.items() if available(summary, name)
    }


def _scenarios(curves: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [curves[moment][scenario][horizon] for moment in curves for scenario in curves[moment] for horizon in curves[moment][scenario]]


def violations(produced: Mapping[str, Mapping[str, Any]]) -> list[str]:
    found = []
    for name, output in produced.items():
        found.extend(f"{name}: missing {key}" for key in REQUIRED[name] if key not in output)
    label = produced.get("label_value")
    if label is not None:
        if label.get("evidence") not in EVIDENCE:
            found.append("label_value: evidence is not one of the six declared values")
        if label.get("headline") is not None and label.get("evidence") != "confirmed":
            found.append("label_value: a headline without the confirmed outcome")
        delta = (label.get("conditional_ml") or {}).get("delta")
        if label.get("headline") is not None and not (delta is not None and float(delta) > 0):
            found.append("label_value: a headline without a positive contrast")
        if label.get("headline") not in (None, HEADLINE) or label.get("points_quantity") != HEADLINE:
            found.append("label_value: the headline quantity is not delta_pts_h")
        if label.get("causal") is not False:
            found.append("label_value: causal must be false")
    curves = produced.get("scenario_curves")
    if curves is not None:
        for curve in _scenarios(curves.get("curves", {})):
            if curve.get("bound") is not False or curve.get("scenario") not in SCENARIOS or not curve.get("assumption"):
                found.append("scenario_curves: a curve without bound = false, its scenario name or its assumption")
            if curve.get("horizon") not in HORIZONS:
                found.append("scenario_curves: a curve without the name of its horizon")
    for name in ("shot_value", "drive_value", "pass_value"):
        output = produced.get(name)
        if output is not None and (output.get("causal") is not False or output.get("horizon") not in HORIZONS):
            found.append(f"{name}: causal must be false and the horizon named")
    predictions = produced.get("shot_predictions")
    if predictions is not None:
        named = predictions.get("horizon")
        horizons = list(named) if isinstance(named, (list, tuple)) else [named]
        if not horizons or any(horizon not in HORIZONS for horizon in horizons):
            found.append("shot_predictions: the horizon must be named")
    drive = produced.get("drive_value")
    if drive is not None and drive.get("origin_adjusted") is not False:
        found.append("drive_value: origin_adjusted must be false")
    continuation = produced.get("shot_continuation")
    if continuation is not None and continuation.get("rho_made_interval") is not None:
        found.append("shot_continuation: no interval of rho_made is reported")
    return found


def copy_draw_files(directory: Path, files: Mapping[str, Any]) -> dict[str, str]:
    copied = {}
    for horizon, source in files.items():
        path = Path(str(source))
        copied[horizon] = THETA_DRAWS_FILE.format(horizon=horizon)
        if path.is_file():
            write_bytes_atomic(directory / copied[horizon], path.read_bytes())
    return copied


def write_outputs(directory: Path, produced: Mapping[str, Mapping[str, Any]]) -> dict[str, Path]:
    written = {}
    for name, output in produced.items():
        written[name] = directory / f"{name}.json"
        delivered = dict(output)
        if name == "drive_value" and isinstance(output.get("theta_draws_file"), Mapping):
            delivered["theta_draws_file"] = copy_draw_files(directory, output["theta_draws_file"])
        write_text_atomic(written[name], json.dumps(delivered))
    return written
