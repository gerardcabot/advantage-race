from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from advantage_race.robust_rules import CHAIN, CURVE_QUANTITIES, QUANTITY_LABELS, fmt

OFFICIAL_RESULTS_FILE = Path("docs/robustness_results.md")
SYNTHETIC_MARK = (
    "> **SYNTHETIC REHEARSAL.** Every number below comes from simulated data run with `--synthetic`; none is a result of this project."
)
MODEL_ORDER = ("R0", "R1_0", "R1", "R2", "R3", "R3+")
T4_ITEMS = ("T4-a", "T4-b", "T4-c", "T4-c-drop")


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines


def _interval(row: Mapping[str, Any] | None, name: str) -> str:
    if not row or f"{name}_median" not in row:
        return "—"
    return f"{fmt(row[f'{name}_median'])} [{fmt(row[f'{name}_low'])}, {fmt(row[f'{name}_high'])}]"


def _parameter(row: Mapping[str, Any], name: str) -> str:
    values = row.get("parameters", {}).get(name)
    return "—" if values is None else f"{fmt(values[1], 3)} [{fmt(values[0], 3)}, {fmt(values[2], 3)}]"


def _comparison(item: Mapping[str, Any] | None) -> str:
    if not item or "difference" not in item:
        return "not available"
    won = item.get("games_won", item.get("games_better"))
    verdict = "passed" if item.get("passed", item.get("better")) else "not passed"
    converged = "" if item.get("converged", True) else ", not converged"
    return f"{fmt(item['difference'], 1)} (se {fmt(item['se'], 1)}, {won}/{item['games']} games better{converged}); {verdict}"


def models_section(summary: Mapping[str, Any]) -> list[str]:
    models = summary.get("error_models", {})
    names = [name for name in MODEL_ORDER if name in models]
    if not names:
        return ["No error-model fit has finished yet."]
    rows = []
    for name in names:
        row = models[name]
        if row.get("failed"):
            rows.append([name, "exception", *(["—"] * 16)])
            continue
        gate = row.get("gate_checks") or {}
        rows.append(
            [
                name,
                row["diagnostics"]["outcome"],
                _interval(row["typical"], "amplitude_ft"),
                _interval(row["typical"], "half_life_s"),
                _interval(row["typical"], "attractor_ft"),
                _interval(row["new_game"], "amplitude_ft"),
                _parameter(row, "drift_sd"),
                _parameter(row, "c_openness"),
                _parameter(row, "log_tau_openness"),
                _parameter(row, "hazard_gap"),
                _parameter(row, "kappa"),
                _parameter(row, "lambda"),
                _parameter(row, "gamma"),
                fmt(row["reliability"]["reliability_filtered_deviation_without_velocity"], 3),
                fmt(row.get("long_catch_share", float("nan")), 3),
                fmt(gate.get("band_a_ft", float("nan"))),
                fmt(gate.get("band_b_ft", float("nan"))),
                _gate_verdict(gate),
            ]
        )
    header = (
        "fit",
        "outcome",
        "amplitude ft",
        "half-life s",
        "attractor ft",
        "new-game amplitude ft",
        "drift_sd",
        "c_openness",
        "log_tau_openness",
        "hazard_gap",
        "κ",
        "λ",
        "γ",
        "filtered-gap reliability",
        "share of catches > 2 s",
        "band (a) ft",
        "band (b) ft",
        "gate",
    )
    lines = _table(header, rows)
    failed = [f"{name}: {models[name]['error']}" for name in names if models[name].get("failed")]
    if failed:
        lines += ["", "Fits that raised an exception (counted as not converged): " + "; ".join(failed) + "."]
    return lines


def _gate_verdict(gate: Mapping[str, Any]) -> str:
    if not gate:
        return "—"
    verdict = "passed" if gate["passed"] else "failed"
    return verdict if gate.get("complete") else f"{verdict} on checks 1–3 (check 4 not run)"


def attribution_section(summary: Mapping[str, Any]) -> list[str]:
    table = summary.get("attribution")
    if not table:
        return []
    rows = []
    for quantity, entry in table.items():
        medians = [entry["medians"][name] for name in CHAIN]
        steps = "—" if entry["steps"] is None else ", ".join(entry["steps"])
        moved = "—" if entry["moves"] is None else ("yes" if entry["moves"] else "no")
        rows.append([quantity, *(fmt(value, 3) for value in medians), *(fmt(value, 3) for value in entry["differences"]), moved, steps])
    header = ("quantity", *CHAIN, "R1₀ − R0", "R1 − R1₀", "R2 − R1", "R2 outside R0's 95% interval", "attributed to")
    return ["", "### Attribution along R0 → R1₀ → R1 → R2 (§3.4)", "", *_table(header, rows)]


def prior_section(summary: Mapping[str, Any]) -> list[str]:
    rows = []
    for name in MODEL_ORDER:
        row = summary.get("error_models", {}).get(name, {})
        for quantity, item in (row.get("prior_sensitivity") or {}).items():
            rows.append(
                [name, quantity, fmt(item["sensitivity"], 3), fmt(item["weight_efficiency"], 3), "yes" if item["flagged"] else "no"]
            )
    if not rows:
        return []
    return [
        "",
        "### Prior sensitivity (power scaling)",
        "",
        *_table(("fit", "quantity", "sensitivity", "weight efficiency", "flagged"), rows),
    ]


def identification_section(summary: Mapping[str, Any]) -> list[str]:
    section = summary.get("identification")
    if not section:
        return ["Identification simulations have not finished."]
    rows = [
        [
            name,
            item["seed"],
            "yes" if item["converged"] else "no",
            fmt(item["median"], 3),
            fmt(item["q_low"], 3),
            fmt(item["q_high"], 3),
            fmt(item["q_one_sided"], 3),
        ]
        for name, items in sorted(section["rows"].items())
        for item in items
    ]
    lines = _table(("row", "seed", "converged", "λ median", "2.5%", "97.5%", "95% one-sided"), rows)
    lines += [
        "",
        f"Identified: {section['rule']['identified']} ({'; '.join(section['rule']['reasons']) or 'every condition met'}).",
        f"Heteroscedasticity outside γ's family clear: {section['heteroscedasticity']['clear']} "
        f"({'; '.join(section['heteroscedasticity']['reasons']) or 'no S-ID3 median above the bound'}).",
        f"Truncation check passed: {section['truncation'].get('passed')}; λ read as an estimate: {section['lambda_read']}.",
    ]
    return lines


def bias_section(summary: Mapping[str, Any]) -> list[str]:
    bias = summary.get("bias")
    if not bias or "sentence" not in bias:
        return []
    rows = []
    for name in ("S-B0", "S-B1"):
        for quantity in CURVE_QUANTITIES:
            item = bias[name][quantity]
            rows.append(
                [
                    name,
                    QUANTITY_LABELS[quantity],
                    item["seeds"],
                    fmt(item["mean"], 3),
                    fmt(item["sd"], 3),
                    fmt(item["min"], 3),
                    fmt(item["max"], 3),
                    ", ".join(map(str, bias[name]["failed_seeds"])) or "none",
                ]
            )
    lines = ["", "## Bias of D42's model", "", bias["sentence"], ""]
    lines += _table(("row", "quantity", "converged seeds", "mean bias", "sd", "min", "max", "failed seeds"), rows)
    difference = bias.get("S-B1 - S-B0", {})
    lines += [
        "",
        "S-B1 − S-B0: "
        + "; ".join(f"{QUANTITY_LABELS[name]} {fmt(difference.get(name, float('nan')), 3)}" for name in CURVE_QUANTITIES)
        + ".",
    ]
    return lines


def logo_section(summary: Mapping[str, Any]) -> list[str]:
    logo = summary.get("logo", {})
    lines = []
    folds = logo.get("folds", {})
    if folds:
        expected = logo.get("expected_folds")
        lines.append(
            "Held-out fits present (of "
            f"{expected}): "
            + "; ".join(f"{name} {count}, all converged: {logo['folds_converged'].get(name)}" for name, count in folds.items())
            + "."
        )
    for key in ("R1 - R0", "R2 - R1"):
        if key in logo:
            item = logo[key]
            lines.append(f"- {key}: {_comparison(item)}; better by D44's rule: {item['better']}.")
    return lines or ["Leave-one-game-out comparisons have not finished."]


def leverage_section(leverage: Mapping[str, Mapping[str, Mapping[str, float]]]) -> list[str]:
    rows = []
    for name, games in leverage.items():
        for game, typical in sorted(games.items(), key=lambda pair: str(pair[0])):
            rows.append(
                [name, game, _interval(typical, "amplitude_ft"), _interval(typical, "half_life_s"), _interval(typical, "attractor_ft")]
            )
    if not rows:
        return []
    header = ("fit", "game left out", "amplitude ft", "half-life s", "attractor ft")
    return ["", "### Delete-one-game leverage (§7.2)", "", *_table(header, rows)]


def jump_section(summary: Mapping[str, Any]) -> list[str]:
    jump = summary.get("redetection_jump", {}).get("rows", [])
    if not jump:
        return []
    lines = ["", "## Re-detection jump (S-J, descriptive)", ""]
    lines += _table(
        ("h", "switches", "baseline keyframes", "var switch ft²", "var baseline ft²", "sd_jump ft"),
        [
            [
                row["horizon"],
                row["switches"],
                row["baseline_keyframes"],
                fmt(row["var_switch_ft2"], 4),
                fmt(row["var_baseline_ft2"], 4),
                fmt(row["sd_jump_ft"], 3),
            ]
            for row in jump
        ],
    )
    lines.append(
        "Median documented per-axis sigma of extrapolated positions: "
        f"{fmt(summary['redetection_jump']['extrapolated_median_sigma_ft'], 3)} ft. How the provider re-anchors is undocumented."
    )
    return lines


def t4_section(summary: Mapping[str, Any]) -> list[str]:
    items = summary.get("t_items", {})
    primary = summary.get("error_models", {}).get("R0", {}).get("typical", {})
    rows = []
    for name, item in items.items():
        if not isinstance(item, Mapping) or "diagnostics" not in item or name == "T5":
            continue
        if item.get("failed"):
            rows.append([name, "exception", *(["—"] * 7)])
            continue
        shifts = [
            fmt(item["typical"][f"{quantity}_median"] - primary.get(f"{quantity}_median", float("nan"))) for quantity in CURVE_QUANTITIES
        ]
        rows.append(
            [
                name,
                item["diagnostics"]["outcome"],
                item["n_episodes"],
                _interval(item["typical"], "amplitude_ft"),
                _interval(item["typical"], "half_life_s"),
                _interval(item["typical"], "attractor_ft"),
                *shifts,
            ]
        )
    if not rows:
        return []
    header = (
        "item",
        "outcome",
        "catches",
        "amplitude ft",
        "half-life s",
        "attractor ft",
        "Δ amplitude vs R0",
        "Δ half-life vs R0",
        "Δ attractor vs R0",
    )
    return _table(header, rows)


def smooth_section(summary: Mapping[str, Any]) -> list[str]:
    smooth = summary.get("t_items", {}).get("S-E3") or {}
    rows = []
    for name, items in sorted(smooth.items()):
        converged = [item for item in items if item.get("converged")]
        for quantity in CURVE_QUANTITIES:
            errors = [item["typical"][f"{quantity}_median"] - item["truth"][quantity] for item in converged]
            mean = float(np.mean(errors)) if errors else float("nan")
            rows.append([name, QUANTITY_LABELS[quantity], f"{len(converged)} of {len(items)}", fmt(mean, 3)])
    if not rows:
        return []
    return ["", "### S-E3 (smooth error, descriptive)", "", *_table(("fit", "quantity", "converged", "mean fitted − truth"), rows)]


def t5_section(t5: Mapping[str, Any]) -> list[str]:
    lines: list[str] = []
    lag = t5.get("T5-a")
    if lag:
        status = ", ".join(f"L = {value}: {state}" for value, state in (lag.get("status") or {}).items())
        lines += [
            "",
            f"T5-a lag interval {lag['interval']} over {lag['resamples']} game-cluster resamples; {status or 'no lag fitted yet'}.",
        ]
        if "sentence" in lag:
            lines.append(lag["sentence"])
    nine = t5.get("T5-b")
    if nine and not nine.get("pending"):
        lines += [
            "",
            f"T5-b MAP gate with nine-game episode parameters: {_comparison(nine.get('gate'))}; "
            f"step 5's MAP gate: {_comparison(nine.get('step5_map_gate'))}.",
        ]
    extrapolated = t5.get("T5-c")
    if extrapolated and not extrapolated.get("pending"):
        lines += ["", f"T5-c without the {extrapolated['dropped_catches']} catches with an extrapolated keyframe (MAP):"]
        for variant in ("detected_only", "scored_only", "step5_map"):
            entry = extrapolated.get(variant) or {}
            if entry:
                parts = "; ".join(f"{name} {_comparison(entry.get(name))}" for name in ("gate", "commit", "lag") if name in entry)
                lines.append(f"- {variant.replace('_', ' ')}: {parts}.")
    audit = t5.get("T5-d")
    if audit and not audit.get("pending"):
        flagged = audit.get("flagged", [])
        lines += [
            "",
            f"T5-d: {len(flagged)} of {audit.get('map_fits')} MAP fits whose LAML decreased beyond tolerance "
            f"(D65 count {audit.get('d65')}; matches: {audit.get('matches_d65')}); reported numbers resting on them: "
            f"{', '.join(map(str, audit.get('readme_numbers_affected', []))) or 'none'}.",
        ]
    for name in ("T5-b", "T5-c", "T5-d"):
        item = t5.get(name)
        if item and item.get("pending"):
            lines.append(f"{name}: {item.get('available', 0)} of {item.get('expected', '?')} tasks available.")
    return lines


def tier_b_section(summary: Mapping[str, Any]) -> list[str]:
    items = summary.get("t_items")
    if not items:
        return ["Tier B items have not finished."]
    lines = t4_section(summary) + smooth_section(summary)
    if "T5" in items:
        lines += t5_section(items["T5"])
    return lines or ["Tier B items have not finished."]


def tier_c_section(summary: Mapping[str, Any]) -> list[str]:
    tier = summary.get("tier_c") or {}
    lines = []
    row = tier.get("R2 second_order")
    if row and not row.get("failed"):
        lines += _table(
            ("fit", "outcome", "amplitude ft", "half-life s", "attractor ft", "λ"),
            [
                [
                    "R2 second_order",
                    row["diagnostics"]["outcome"],
                    _interval(row["typical"], "amplitude_ft"),
                    _interval(row["typical"], "half_life_s"),
                    _interval(row["typical"], "attractor_ft"),
                    _parameter(row, "lambda"),
                ]
            ],
        )
    elif row:
        lines.append(f"R2 second_order raised an exception: {row['error']}.")
    folds = tier.get("logo", {}).get("folds_converged")
    if folds:
        listed = "; ".join(f"{name} {'yes' if passed else 'no'}" for name, passed in folds.items())
        lines += ["", f"Every leave-one-game-out fold present and passed the convergence protocol: {listed}."]
    return lines or ["Tier C items have not finished."]


def q1_lines(summary: Mapping[str, Any]) -> list[str]:
    q1 = summary.get("q1")
    if not q1:
        return []
    if q1.get("selected") is None:
        text = f"Q1 rule: waiting for complete held-out fits of {', '.join(q1.get('pending', []))}."
    else:
        text = f"Q1 rule: selected {q1['selected']}. {q1.get('sentence', '')}".rstrip()
    if q1.get("override"):
        text += f" Override by --select: {q1['override']}."
    return ["", text]


def results_markdown(summary: Mapping[str, Any]) -> str:
    lines = ["# Step 10: robustness results", ""]
    if summary.get("mode") == "synthetic":
        lines += [SYNTHETIC_MARK, ""]
    lines.append(
        f"Generated from the run summary. Mode `{summary.get('mode')}`, step 10 code `{summary.get('code')}` "
        f"(model code `{summary.get('model_code')}`), step 4 code `{summary.get('closing_code')}`, "
        f"step 5 code `{summary.get('race_code')}`."
    )
    outcome = summary.get("outcome")
    lines += ["", "## Outcome of the D42 test", "", outcome["sentence"] if outcome else "The D42 test has not finished."]
    lines += q1_lines(summary)
    bound = summary.get("lambda_max")
    if bound:
        lines += ["", f"λ_max = {fmt(bound['lambda_max'], 3)} (target variance {fmt(bound['target'], 4)} (ft/s)², {bound['seeds']} seeds)."]
    lines += ["", "## Error models (§3.4)", "", *models_section(summary), *attribution_section(summary), *prior_section(summary)]
    lines += ["", "## Identification of λ (§3.5, §3.6)", "", *identification_section(summary)]
    lines += bias_section(summary)
    lines += ["", "## Out of sample (D44 rule)", "", *logo_section(summary), *leverage_section(summary.get("logo", {}).get("leverage", {}))]
    lines += jump_section(summary)
    lines += ["", "## Tier B items", "", *tier_b_section(summary)]
    lines += ["", "## Tier C items", "", *tier_c_section(summary)]
    lines += ["", "## Inventory (§5)", "", *_table(("step", "parameter", "step 10", "summary key"), summary.get("inventory", []))]
    return "\n".join(lines) + "\n"
