from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from advantage_race.race_model import RACE_COLUMNS

NOT_VALIDATED = "from an engine that did not validate"
FAILED_FIT = "from a fit that failed D46"
REPORTED_TERMS = (*RACE_COLUMNS, "defender_part", "receiver_part", "contested_from_catch")


def _number(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return "n/a" if not np.isfinite(number) else f"{number:.{digits}f}"


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return lines


def _comparison_row(name: str, entry: Mapping[str, Any]) -> list[str]:
    if not entry.get("available", True) or "difference" not in entry:
        return [name, "n/a", "n/a", "n/a", "n/a", str(entry.get("converged", False)), "False"]
    return [
        name,
        _number(entry["difference"], 1),
        _number(entry["se"], 1),
        _number(entry["t_multiplier"] * entry["se"], 1),
        f"{entry['games_won']}/{entry['games']}",
        str(entry["converged"]),
        str(entry["passed"]),
    ]


def comparison_header(games: int) -> tuple[str, ...]:
    return (
        "comparison",
        "summed difference",
        "se (eq. 23, games)",
        f"t_0.975,{games - 1} x se",
        "games won",
        "folds converged",
        "rule passed",
    )


def _curve_line(name: str, curve: Mapping[str, Sequence[float]], horizon_label: str) -> list[str]:
    median = np.asarray(curve["median"])
    low = np.asarray(curve["low"])
    high = np.asarray(curve["high"])
    if median.ndim == 1:
        return [f"{name}: {median[-1]:.3f} [{low[-1]:.3f}, {high[-1]:.3f}] at {horizon_label}"]
    return [
        name
        + " at "
        + horizon_label
        + ": "
        + ", ".join(f"{median[-1, k]:.3f} [{low[-1, k]:.3f}, {high[-1, k]:.3f}]" for k in range(median.shape[1]))
    ]


def _interval_line(name: str, interval: Mapping[str, Any], horizon_label: str) -> str:
    low = np.asarray(interval["low"])
    high = np.asarray(interval["high"])
    if low.ndim == 1:
        values = f"[{low[-1]:.3f}, {high[-1]:.3f}]"
    else:
        values = ", ".join(f"[{low[-1, k]:.3f}, {high[-1, k]:.3f}]" for k in range(low.shape[1]))
    return f"{name} at {horizon_label}: {values} ({interval['resamples']} resamples)"


def map_status(summary: Mapping[str, Any]) -> str:
    engine = summary.get("agreement", {}).get("map_engine", {"validated": False, "failed": ["not evaluated"]})
    if engine.get("validated"):
        return ""
    return f"**{NOT_VALIDATED} ({', '.join(engine.get('failed', []))} failed or not evaluated); not used for a claim.** "


def v4_status(simulations: Mapping[str, Any]) -> str:
    if simulations.get("v4", {}).get("passed"):
        return ""
    return f"**{NOT_VALIDATED} (V4 failed).** "


def _data_lines(data: Mapping[str, Any]) -> list[str]:
    lines = [
        f"catches={data['catches']} decided at or before the catch={data['decided_before_catch']} at-risk "
        f"catches={data['at_risk_catches']} person-periods={data['person_periods']} games={data['games']} step_s={data['step_s']:.3f} "
        f"horizon row={data['horizon']} lag={data['lag_keyframes']} keyframes rate-change variance={data['rate_change_variance']:.3f} "
        "(ft/s)^2",
        f"terminal outcomes: {json.dumps(data['terminal'])}; row-0 events: {json.dumps(data['row0_events'])}",
        f"censored={data['censored']} (dead ball {data['dead_ball_censored']}, tracking ended {data['tracking_ended_censored']}); "
        f"missing closing speed rows={data['missing_closing_speed_rows']}; shot clock missing share="
        f"{_number(data['shot_clock_missing_share'], 3)}",
        f"time-zero component: {data['time_zero_catches']} catches, {json.dumps(data['time_zero'])}; commit definition: "
        f"{json.dumps(data['time_zero_commit'])}",
    ]
    for threshold, counts in data["first_events"].items():
        lines.append(f"first events at G* = {threshold} ft: {json.dumps(counts)}")
    return lines


def _simulation_lines(simulations: Mapping[str, Any]) -> list[str]:
    null = simulations["null"]
    anticipation = simulations["anticipation"]
    recovery = simulations["recovery"]
    laml = simulations["map_laml"]
    return [
        f"frozen at unix time {simulations['frozen_at_unix_s']:.0f} with code `{simulations['code']}`; "
        f"seeds={simulations['seeds']} NUTS seeds={simulations['nuts_seeds']} "
        f"(pre-registered counts: {simulations['preregistered_counts']})",
        f"null: passes={null['passes']} failed seeds counted as passes={null['failed_seeds_counted_as_passes']} "
        f"threshold={null['threshold']} calibrated={null['calibrated']} mean simulated events={_number(null['events_mean'], 0)}",
        *(
            f"{v4_status(simulations)}{name}: pass rate {_number(entry['rate'], 3)} (mc se {_number(entry['mc_se'], 3)}), failed seeds "
            f"{entry['failed_seeds']}, mean events {_number(entry['events_mean'], 0)}"
            for name, entry in simulations["power"].items()
        ),
        f"anticipation: gate passes={anticipation['gate_passes']} A_L6 passes={anticipation['lag_passes']} commit "
        f"passes={anticipation['commit_passes']} label awarded={anticipation['label_awarded']} "
        f"(+{anticipation['failed_seeds_counted_as_label']} failed seeds) threshold={anticipation['threshold']} "
        f"label excluded on the real data={anticipation['label_excluded']} clipped gaps={anticipation['clipped_gaps']}",
        f"recovery (V4): MAP seeds converged {recovery['converged']}/{recovery['seeds']} (failed seeds count against V4: "
        f"{recovery['failed_seeds']}), unbiased={recovery['unbiased']}, largest LAML decrease {recovery['max_laml_decrease']:.2e}; "
        f"NUTS coverage {json.dumps(recovery.get('nuts', []))}",
        "integration seeds (MAP vs NUTS summed A - B): "
        + "; ".join(
            f"{row['process']} seed {row['seed']}: MAP {_number(row['map_difference'], 1)} NUTS "
            f"{_number(row['nuts_difference'], 1)} agree={row['agree']}"
            for row in simulations["integration"]
        ),
        f"V4 passed: {simulations['v4']['passed']}",
        f"MAP fits whose LAML decreased by more than the tolerance {laml['tolerance']:g}: {laml['decrease_beyond_tolerance']} of "
        f"{laml['fits']}",
        "",
    ]


def _gate_lines(summary: Mapping[str, Any]) -> list[str]:
    gate = summary["gate"]
    games = summary["data"]["games"]
    preregistered = gate["preregistered"]
    qualifier = (
        ""
        if preregistered["holds"]
        else " (not a pre-registered result: simulations at the pre-registered counts "
        f"{preregistered['simulation_counts']}, real-data tasks written before the simulations were frozen "
        f"{len(preregistered['real_data_tasks_written_before_the_simulations_were_frozen'])})"
    )
    failed = gate["metrics_from_failed_fits"]
    metrics_status = f" ({FAILED_FIT}: {', '.join(failed)})" if failed else ""
    return [
        "## Gate 2",
        "",
        f"**Outcome: {gate['outcome']}**{qualifier}; label: **{gate['label']}**; the {gate['gate_fits']} gate NUTS fits converged: "
        f"{gate['nuts_fits_converged']}; label fits converged: {gate['label_fits_converged']}",
        "",
        "NUTS (primary engine):",
        "",
        *_table(comparison_header(games), [_comparison_row(name, entry) for name, entry in gate["nuts"].items()]),
        "",
        f"{map_status(summary)}MAP (secondary engine):",
        "",
        *_table(comparison_header(games), [_comparison_row(name, entry) for name, entry in gate["map"].items()]),
        "",
        f"catch-level se of A - B{metrics_status}: {json.dumps(gate['catch_level_se'])}",
        f"per-outcome decomposition of A - B (row log predictive densities){metrics_status}: "
        f"{json.dumps({key: round(value, 2) for key, value in gate['per_cause_decomposition'].items()})}",
        f"held-out Brier sums by model{metrics_status}: {json.dumps({key: round(value, 2) for key, value in gate['brier_sums'].items()})}",
        f"relative improvement over the baselines-only null{metrics_status}: "
        f"{json.dumps({key: round(value, 4) for key, value in gate['relative_improvement_over_null'].items()})}",
        f"assigned-gap subset: primary A - B on the catches without an assigned gap: "
        f"{_number(gate['assigned_excluded_catches']['difference'], 1)}",
        f"held-out rows beyond the training walk's last row (scored with its last value, D57): "
        f"{json.dumps(summary['clamped_held_out_rows'])}",
        f"real-data MAP fits whose LAML decreased by more than the tolerance {summary['map_laml']['tolerance']:g}: "
        f"{summary['map_laml']['decrease_beyond_tolerance']} of {summary['map_laml']['fits']}",
        *(f"statement: {statement}" for statement in gate["statements"]),
        "",
    ]


def _agreement_lines(summary: Mapping[str, Any]) -> list[str]:
    agreement = summary["agreement"]
    engine = agreement["map_engine"]
    return [
        "## Agreement of the engines",
        "",
        f"MAP engine validated on the real data (V1-V3): {engine['validated']}"
        + (f"; failed: {', '.join(engine['failed'])}" if engine["failed"] else ""),
        f"V1 (MAP fixed coefficients inside the NUTS 95% intervals): {json.dumps(agreement['v1'])}",
        f"V2 (MAP predictions inside the NUTS 95% intervals): checks={agreement['v2']['checks']} "
        f"all inside={agreement['v2']['all_inside']}",
        f"V3: {json.dumps(agreement['v3'])}",
        f"V4: {json.dumps(agreement['v4'])}",
        "",
    ]


def _first_event_lines(summary: Mapping[str, Any]) -> list[str]:
    lines = ["## First event: recovered against the five decisions", ""]
    for threshold, entry in summary["first_event_logo"].items():
        lines.append(
            f"G* = {threshold} ft: first transition minus baselines-only null {_number(entry['comparison'].get('difference'), 1)} "
            f"(se {_number(entry['comparison'].get('se'), 1)}, folds converged {entry['comparison'].get('converged')}), relative "
            f"improvement {_number(entry['relative_improvement'], 4)}; held-out Aalen-Johansen inside share of the open state by game: "
            f"{[round(check.get('inside_share', float('nan')), 3) for check in entry['held_out_aalen_johansen']]}"
        )
    outputs = summary["outputs"]
    for threshold, check in outputs["in_sample_aalen_johansen"].items():
        pooled = check.get("illness_death", {}).get("pooled")
        if pooled:
            lines.append(
                f"G* = {threshold} ft, in-sample illness-death Aalen-Johansen (pooled): inside share {pooled['inside_share']:.3f}, "
                f"largest difference {pooled['max_abs_difference']:.3f}, by quantity "
                f"{json.dumps({key: round(value, 3) for key, value in pooled['by_quantity'].items()})}"
            )
    horizon = outputs["spec"]["horizon"]
    heading = f"Curves at the population context and median gap at the catch, to row {horizon} (NUTS, new-game 95% intervals):"
    lines.extend(["", heading, ""])
    for key, curve in outputs["population_median"].items():
        marked = f"{key} ({FAILED_FIT})" if key in outputs["curves_from_failed_fits"] else key
        lines.extend(_curve_line(marked, curve, f"row {horizon}"))
    lines.extend(
        [
            "",
            f"curves from fits that failed D46: {len(outputs['curves_from_failed_fits'])} of {len(outputs['keys'])} "
            f"(failed full-data fits: {', '.join(outputs['failed_fits']) or 'none'})",
            f"Full curve tables: `{outputs['curves_file']}`; per-row hazard draws: {json.dumps(outputs['hazard_files'])}",
            "",
        ]
    )
    return lines


def _fit_lines(summary: Mapping[str, Any]) -> list[str]:
    rows = []
    for name, entry in summary["fits"].items():
        race_terms = [
            f"{row['cause']}:{row['column']} {row['median']:.3f} [{row['low']:.3f}, {row['high']:.3f}]"
            for row in entry.get("coefficients", [])
            if "low" in row and row["column"] in REPORTED_TERMS
        ]
        diagnostics = entry.get("diagnostics", {})
        rows.append(
            [
                name,
                entry.get("kind"),
                diagnostics.get("outcome", entry.get("converged")),
                _number(diagnostics.get("max_rhat"), 4),
                _number(diagnostics.get("min_ess_bulk"), 0),
                diagnostics.get("divergences", ""),
                "; ".join(race_terms) or "",
            ]
        )
    protocol = [
        [
            row["fit"],
            row["outcome"],
            row["target_accept"],
            row["draws_per_chain"],
            _number(row["max_rhat"], 4),
            _number(row["min_ess_bulk"], 0),
            _number(row["min_ess_tail"], 0),
            row["divergences"],
            row["extensions"],
            row["restarts"],
            _number(row["runtime_s"], 0),
        ]
        for row in summary["protocol"]
    ]
    return [
        "## Full-data fits",
        "",
        *_table(("fit", "engine", "outcome", "max R-hat", "min bulk-ESS", "divergences", "race terms (95%)"), rows),
        "",
        "## Convergence protocol (every NUTS fit)",
        "",
        *_table(
            ("fit", "outcome", "target", "draws/chain", "max R-hat", "bulk-ESS", "tail-ESS", "div", "extensions", "restarts", "runtime s"),
            protocol,
        ),
        "",
    ]


def _bootstrap_lines(summary: Mapping[str, Any]) -> list[str]:
    bootstrap = summary.get("bootstrap", {})
    lines = ["## Per-game cluster bootstrap (MAP)", ""]
    if not bootstrap.get("resamples"):
        return [*lines, "not run", ""]
    horizon = summary.get("outputs", {}).get("spec", {}).get("horizon")
    lines.append(
        f"{map_status(summary)}resamples={bootstrap['resamples']} of {bootstrap['requested']} (pre-registered count: "
        f"{bootstrap['preregistered']}), resamples with a failed fit={bootstrap['resamples_with_a_failed_fit']}; each interval uses "
        f"the resamples whose fits for that curve converged (conditional on convergence), counts per curve below; intervals: "
        f"`{bootstrap['intervals_file']}`. Percentile intervals with 10 games: no asymptotic refinement, few-cluster caveats "
        f"(design §10.1). Resample tasks written before the simulations were frozen: {len(bootstrap['written_before_freeze'])}."
    )
    for key, interval in bootstrap["population_median"].items():
        lines.append(_interval_line(key, interval, f"row {horizon}"))
    lines.append("")
    return lines


def _bias_lines(summary: Mapping[str, Any]) -> list[str]:
    bias = summary.get("bias", {})
    lines = ["## Measurement-error bias analysis (MAP, bounding, not correcting)", ""]
    if not (bias.get("replicates") and bias.get("shifts")):
        return [*lines, "not run", ""]
    scales = bias["scales"]
    lines.append(
        f"{map_status(summary)}target variance of the change in closing speed {scales['target']:.4f} (ft/s)^2; per-player "
        f"roughness (ft^2): {json.dumps(scales['roughness_ft2'])}; implied correlation scales at the 25/50/75% per-axis sigma: "
        f"{json.dumps(scales['implied_scales'])}; not calibratable: {bias['not_calibrated']}"
    )
    lines.append(
        f"realised variance of the change in closing-speed error per replicate (Monte Carlo spread of the calibration): "
        f"{json.dumps(bias['realised_rate_change_variance'])}; completed replicates: {json.dumps(bias['completed'])}; replicates with "
        f"a failed fit (dropped from the paired shifts): {json.dumps(bias['failed'])}; replicate tasks written before the simulations "
        f"were frozen: {len(bias['written_before_freeze'])}"
    )
    rows = []
    for structure, entry in bias["shifts"].items():
        for quantity, shift in entry.items():
            rows.append([structure, quantity, _number(shift.get("mean_shift"), 4), _number(shift.get("mc_se"), 4), shift.get("replicates")])
    lines.extend(["", *_table(("structure", "quantity", "mean shift", "mc se", "replicates"), rows)])
    lines.append(f"structures disagree (difference > 1.96 mc se): {json.dumps(bias['structures_disagree'])}")
    lines.append("")
    return lines


def results_markdown(summary: Mapping[str, Any]) -> str:
    simulations = summary.get("simulations", {})
    lines = [
        "# Step 5 results: the race",
        "",
        "Generated by `advantage-race race` from the cached run summary; do not edit by hand.",
        f"Step 5 code digest `{summary['code']}`, step 4 code digest `{summary['closing_code']}`, race version {summary['version']}. "
        f"Run summary: `{summary['summary_file']}` (under the cache directory). Sampler: {json.dumps(summary['config']['settings'])}. "
        f"Stages: {', '.join(summary['config']['stages'])}. G* grid: {summary['config']['thresholds']}. "
        f"Pipeline wall time of this invocation {summary.get('runtime_s', float('nan')):.0f} s (cached tasks keep their own runtimes).",
        "",
        "## Data",
        "",
        *_data_lines(summary["data"]),
        "",
        "## Pre-registered simulations (frozen before the real-data stages)",
        "",
    ]
    lines.extend(_simulation_lines(simulations) if simulations else ["not run", ""])
    if summary.get("gate"):
        lines.extend(_gate_lines(summary))
        lines.extend(_agreement_lines(summary))
        lines.extend(_first_event_lines(summary))
        lines.extend(_fit_lines(summary))
    lines.extend(_bootstrap_lines(summary))
    lines.extend(_bias_lines(summary))
    return "\n".join(lines)
