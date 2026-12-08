from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import norm

from advantage_race.closing_model import COVERAGE, interval
from advantage_race.closing_report import SMALL_ELPD_DIFFERENCE, measurement_band
from advantage_race.robust_model import DOCUMENTED_SCALE
from advantage_race.robust_tasks import CURVE_QUANTITIES

QUANTITY_LABELS = {"amplitude_ft": "amplitude (ft)", "half_life_s": "half-life (s)", "attractor_ft": "attractor (ft)"}
CHAIN = ("R0", "R1_0", "R1", "R2")
CHAIN_LABELS = {"R1_0": "white scale", "R1": "heteroscedastic start", "R2": "persistent part"}
ENDS = ("R1", "R3", "R3+")
CHECK_NAMES = (
    "primary_converged",
    "reported_quantities_converged",
    "amplitude_lower_bound_exceeds_measurement_band",
    "leave_one_game_out_fits_converged",
)
TRUNCATION_MASS_SHARE = 0.05
TRUNCATION_BOUND_SHARE = 0.95
SE_MULTIPLIER = float(norm.ppf(1 - (1 - COVERAGE) / 2))
ONE_SIDED_QUANTILE = COVERAGE
INCOMPLETE_SENTENCE = "The D42 test is not complete: check 4 (ten held-out R2 fits) has not run."
CHAIN_INCOMPLETE_SENTENCE = "The D42 test is not complete: a full-data fit of the chain R0 → R1₀ → R1 → R2 raised an exception."
LOWER_QUANTILE = (1 - COVERAGE) / 2
UPPER_QUANTILE = 1 - LOWER_QUANTILE


@dataclass(frozen=True)
class Summary3:
    low: float
    median: float
    high: float

    @classmethod
    def of(cls, row: Mapping[str, float], name: str) -> Summary3:
        return cls(float(row[f"{name}_low"]), float(row[f"{name}_median"]), float(row[f"{name}_high"]))

    @classmethod
    def from_draws(cls, values: np.ndarray) -> Summary3:
        return cls(*interval(np.asarray(values, dtype=float), COVERAGE))


def moves(later: Summary3, earlier: Summary3) -> bool:
    return bool(later.median < earlier.low or later.median > earlier.high)


def attribution(chain: Mapping[str, Summary3]) -> list[str]:
    steps = [later for earlier, later in zip(CHAIN, CHAIN[1:], strict=False) if moves(chain[later], chain[earlier])]
    return steps if steps else ["joint"]


def reported_quantities(row: Mapping[str, Any]) -> dict[str, Summary3 | float]:
    found: dict[str, Summary3 | float] = {}
    for section in ("typical", "new_game"):
        values = row.get(section) or {}
        for key in values:
            if key.endswith("_median"):
                name = key.removesuffix("_median")
                if f"{name}_low" in values and f"{name}_high" in values:
                    found[f"{section}.{name}"] = Summary3.of(values, name)
    for name, values in (row.get("parameters") or {}).items():
        if isinstance(values, Sequence) and len(values) == 3:
            found[f"parameters.{name}"] = Summary3(float(values[0]), float(values[1]), float(values[2]))
    for name, value in (row.get("reliability") or {}).items():
        if isinstance(value, int | float):
            found[f"reliability.{name}"] = float(value)
    return found


def attribution_table(rows: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    per_model = {name: reported_quantities(rows[name]) for name in CHAIN if name in rows}
    if len(per_model) != len(CHAIN):
        return {}
    table: dict[str, dict[str, Any]] = {}
    for quantity in per_model[CHAIN[0]]:
        values = [per_model[name].get(quantity) for name in CHAIN]
        if any(value is None for value in values):
            continue
        medians = [value.median if isinstance(value, Summary3) else float(value) for value in values]
        entry: dict[str, Any] = {
            "medians": dict(zip(CHAIN, medians, strict=True)),
            "differences": [later - earlier for earlier, later in zip(medians, medians[1:], strict=False)],
            "moves": None,
            "steps": None,
        }
        if all(isinstance(value, Summary3) for value in values):
            chain = dict(zip(CHAIN, values, strict=True))
            entry["moves"] = moves(chain["R2"], chain["R0"])
            entry["steps"] = attribution(chain)
        table[quantity] = entry
    return table


def band_a(kappa_median: float, median_sigma: float) -> float:
    return measurement_band(kappa_median * median_sigma, COVERAGE)


def band_b(median_sigma: float) -> float:
    return measurement_band(median_sigma, COVERAGE)


def gate_checks(fit: Mapping[str, Any], kappa_median: float, median_sigma: float, folds_converged: bool | None) -> dict[str, Any]:
    typical = fit["typical"]
    lower = float(typical["amplitude_ft_low"])
    original = band_b(median_sigma)
    checks: dict[str, bool] = {
        "primary_converged": bool(fit["diagnostics"]["passed"]),
        "reported_quantities_converged": bool(fit["derived_diagnostics_passed"]),
        "amplitude_lower_bound_exceeds_measurement_band": bool(lower > original),
    }
    if folds_converged is not None:
        checks["leave_one_game_out_fits_converged"] = bool(folds_converged)
    implied = band_a(kappa_median, median_sigma)
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "complete": folds_converged is not None,
        "amplitude_lower_bound_ft": lower,
        "band_a_ft": implied,
        "band_b_ft": original,
        "exceeds_band_a": bool(lower > implied),
    }


def converged(fit: Mapping[str, Any] | None) -> bool:
    return bool(fit is not None and fit["diagnostics"]["passed"] and fit["derived_diagnostics_passed"])


def better_out_of_sample(difference: float, se: float) -> bool:
    return bool(difference > SMALL_ELPD_DIFFERENCE and difference > SE_MULTIPLIER * se)


def paired(per_game: Mapping[int, float], reference: Mapping[int, float]) -> dict[str, Any]:
    games = sorted(set(per_game) & set(reference))
    differences = np.array([per_game[game] - reference[game] for game in games], dtype=float)
    total = float(differences.sum())
    se = float(math.sqrt(len(differences) * differences.var(ddof=1))) if len(differences) > 1 else float("nan")
    return {
        "games": len(games),
        "difference": total,
        "se": se,
        "games_better": int((differences > 0).sum()),
        "better": better_out_of_sample(total, se),
        "per_game": {int(game): float(value) for game, value in zip(games, differences, strict=True)},
    }


@dataclass(frozen=True)
class SeedFit:
    seed: int
    converged: bool
    q_low: float
    q_high: float
    q_one_sided: float
    median: float

    @classmethod
    def from_draws(cls, seed: int, converged_fit: bool, values: np.ndarray) -> SeedFit:
        if len(values) == 0:
            return cls(seed, False, math.nan, math.nan, math.nan, math.nan)
        low, high, one_sided, median = np.quantile(values, [LOWER_QUANTILE, UPPER_QUANTILE, ONE_SIDED_QUANTILE, 0.5])
        return cls(seed, converged_fit, float(low), float(high), float(one_sided), float(median))


def identified(zero: Sequence[SeedFit], one: Sequence[SeedFit], expected_seeds: int) -> dict[str, Any]:
    reasons: list[str] = []
    zero_by_seed = {fit.seed: fit for fit in zero}
    one_by_seed = {fit.seed: fit for fit in one}
    if len(zero_by_seed) != expected_seeds or len(one_by_seed) != expected_seeds or set(zero_by_seed) != set(one_by_seed):
        reasons.append("missing seeds")
    for fit in (*zero, *one):
        if not fit.converged:
            reasons.append(f"seed {fit.seed} failed the convergence protocol")
    for fit in one:
        if fit.converged and not (fit.q_low <= DOCUMENTED_SCALE <= fit.q_high):
            reasons.append(f"S-ID1 seed {fit.seed}: 95% interval [{fit.q_low:.3f}, {fit.q_high:.3f}] excludes 1")
    for seed in sorted(set(zero_by_seed) & set(one_by_seed)):
        if not zero_by_seed[seed].q_one_sided < one_by_seed[seed].q_low:
            reasons.append(
                f"seed {seed}: S-ID0 95% quantile {zero_by_seed[seed].q_one_sided:.3f} "
                f"not below S-ID1 2.5% quantile {one_by_seed[seed].q_low:.3f}"
            )
    return {"identified": not reasons, "reasons": reasons}


def heteroscedasticity_clear(outside: Sequence[SeedFit], zero: Sequence[SeedFit]) -> dict[str, Any]:
    converged_zero = [fit for fit in zero if fit.converged]
    if not converged_zero or not outside:
        return {"clear": False, "reasons": ["missing seeds"]}
    bound = max(fit.q_one_sided for fit in converged_zero)
    reasons = [f"S-ID3 seed {fit.seed} failed the convergence protocol" for fit in outside if not fit.converged]
    reasons += [
        f"S-ID3 seed {fit.seed}: median {fit.median:.3f} above the largest S-ID0 95% quantile {bound:.3f}"
        for fit in outside
        if fit.converged and fit.median > bound
    ]
    return {"clear": not reasons, "bound": bound, "reasons": reasons}


def truncation_check(scale_draws: np.ndarray, quantities: Mapping[str, np.ndarray], restriction: float, upper: float) -> dict[str, Any]:
    scale_draws = np.asarray(scale_draws, dtype=float)
    kept = scale_draws <= restriction
    mass_above = float(np.mean(scale_draws > TRUNCATION_BOUND_SHARE * upper))
    result: dict[str, Any] = {
        "restriction": restriction,
        "upper": upper,
        "kept_draws": int(kept.sum()),
        "mass_above_bound_share": mass_above,
        "mass_threshold": TRUNCATION_MASS_SHARE,
        "moves": {},
    }
    if not kept.any():
        return {**result, "passed": False}
    every = {"lambda": scale_draws, **quantities}
    for name, values in every.items():
        values = np.asarray(values, dtype=float)
        result["moves"][name] = moves(Summary3.from_draws(values[kept]), Summary3.from_draws(values))
    passed = not any(result["moves"].values()) and mass_above < TRUNCATION_MASS_SHARE
    return {**result, "passed": bool(passed)}


def lambda_read(identification: Mapping[str, Any], heteroscedasticity: Mapping[str, Any], truncation: Mapping[str, Any]) -> bool:
    return bool(identification["identified"] and heteroscedasticity["clear"] and truncation["passed"])


def select_error_model(
    r1_full: bool,
    r1_folds: bool | None,
    r1_vs_r0: Mapping[str, Any] | None,
    r2_full: bool,
    r2_folds: bool | None,
    r2_vs_r1: Mapping[str, Any] | None,
    read: bool,
) -> dict[str, Any]:
    inputs = {
        "r1_full_converged": r1_full,
        "r1_folds_converged": r1_folds,
        "r1_beats_r0": bool(r1_vs_r0 is not None and r1_vs_r0["better"]),
        "r2_full_converged": r2_full,
        "r2_folds_converged": r2_folds,
        "r2_beats_r1": bool(r2_vs_r1 is not None and r2_vs_r1["better"]),
        "lambda_read": read,
    }
    pending = [name for name, folds in (("R1", r1_folds), ("R2", r2_folds)) if folds is None]
    if pending:
        return {"inputs": inputs, "selected": None, "pending": pending}
    if not (r1_full and r1_folds and inputs["r1_beats_r0"]):
        return {"inputs": inputs, "selected": "R0", "step": 1}
    if r2_full and r2_folds and inputs["r2_beats_r1"] and read:
        return {"inputs": inputs, "selected": "R2", "step": 2}
    return {"inputs": inputs, "selected": "R1", "step": 2}


def fmt(value: float, digits: int = 2) -> str:
    return "nan" if not np.isfinite(value) else f"{value:.{digits}f}"


def with_interval(summary: Summary3, digits: int = 2) -> str:
    return f"{fmt(summary.median, digits)} [{fmt(summary.low, digits)}, {fmt(summary.high, digits)}]"


def failed_checks(gate: Mapping[str, Any]) -> list[str]:
    return [name for name in CHECK_NAMES if name in gate["checks"] and not gate["checks"][name]]


def _signal_text(gate: Mapping[str, Any]) -> str:
    return (
        f"amplitude lower bound {fmt(gate['amplitude_lower_bound_ft'])} ft against step 4's band {fmt(gate['band_b_ft'])} ft; "
        f"the band implied by the fitted error model is {fmt(gate['band_a_ft'])} ft"
    )


def gate_summary(row: Mapping[str, Any], gate: Mapping[str, Any]) -> str:
    amplitude = Summary3.of(row["typical"], "amplitude_ft")
    half_life = Summary3.of(row["typical"], "half_life_s")
    verdict = "gate passed" if gate["passed"] else f"gate failed: {', '.join(failed_checks(gate))}"
    return f"amplitude {with_interval(amplitude)} ft, half-life {with_interval(half_life)} s, {verdict}"


def qualifier_sentence(ends: Mapping[str, Mapping[str, Any] | None], r2_text: str) -> str:
    passing: list[str] = []
    failing: list[str] = []
    unconverged: list[str] = []
    for name in ENDS:
        entry = ends.get(name)
        if entry is None or not entry["converged"]:
            unconverged.append(name)
        elif entry["passes_full_data_checks"]:
            passing.append(name)
        else:
            failing.append(name)
    if len(passing) == len(ENDS):
        verdict = "passes in all three"
    else:
        verdict = f"passes for {', '.join(passing) or 'none'} and not for {', '.join(failing) or 'none'}"
        if unconverged:
            verdict += f" ({', '.join(unconverged)} not converged)"
    return (
        "The size of the persistent error is not identified by these data; with no persistent part (R1), with one of the documented "
        f"size (R3) and at the data bound (R3+) the gate {verdict} (checks 1–3 on the full-data fits; check 4 printed for R1 and, "
        f"once tier C has run, R3; not run for R3+), and R2, which averages over that range, gives {r2_text}."
    )


def outcome(
    r2_fit: Mapping[str, Any] | None,
    r2_gate: Mapping[str, Any] | None,
    chain: Mapping[str, Mapping[str, Summary3]],
    read: bool,
    ends: Mapping[str, Mapping[str, Any] | None],
) -> dict[str, Any]:
    if r2_fit is None or r2_gate is None or not r2_fit["diagnostics"]["passed"]:
        cause = "not fitted" if r2_fit is None else f"outcome {r2_fit['diagnostics']['outcome']}"
        return {
            "id": 1,
            "sentence": "The test of a persistent per-catch tracking error is not conclusive: the model with that error did not pass the "
            f"convergence protocol ({cause}). Step 4's curve and gate stand as reported, with the D42 Flag still open.",
        }
    if not r2_gate["complete"]:
        return {"id": None, "provisional": True, "sentence": INCOMPLETE_SENTENCE}
    if any(len(chain.get(name, {})) != len(CHAIN) for name in CURVE_QUANTITIES):
        return {"id": None, "provisional": True, "sentence": CHAIN_INCOMPLETE_SENTENCE}
    moved = {name: moves(chain[name]["R2"], chain[name]["R0"]) for name in CURVE_QUANTITIES}
    if not r2_gate["passed"]:
        failed = failed_checks(r2_gate)
        above = r2_gate["checks"]["amplitude_lower_bound_exceeds_measurement_band"]
        sentence = (
            "With the tracking error's white scale and persistent part estimated from the data, step 4's gate does not pass: "
            f"{', '.join(failed)}. The closing signal {'is' if above else 'is not'} above step 4's error band ({_signal_text(r2_gate)})."
        )
        if failed == ["leave_one_game_out_fits_converged"]:
            sentence += " The failure is one of convergence of the held-out fits, not of the signal."
        result = {"id": 2, "sentence": sentence}
    elif any(moved.values()):
        parts = []
        for name in CURVE_QUANTITIES:
            if not moved[name]:
                continue
            values = chain[name]
            parts.append(
                f"{QUANTITY_LABELS[name]} {fmt(values['R0'].median)} → {fmt(values['R2'].median)}, of which "
                f"{fmt(values['R1_0'].median - values['R0'].median)} from the white scale, "
                f"{fmt(values['R1'].median - values['R1_0'].median)} from the heteroscedastic start and "
                f"{fmt(values['R2'].median - values['R1'].median)} from the persistent part"
            )
        sentence = (
            "With the tracking error's white scale and persistent part estimated from the data, step 4's gate still passes "
            f"({_signal_text(r2_gate)}), but the size or time scale of the closing changes: {'; '.join(parts)}."
        )
        result = {"id": 3, "sentence": sentence, "moved": [name for name in CURVE_QUANTITIES if moved[name]]}
    else:
        sentence = (
            "With the tracking error's white scale and persistent part estimated from the data, step 4's closing curve and gate are "
            f"unchanged: amplitude {with_interval(chain['amplitude_ft']['R2'])} ft, "
            f"half-life {with_interval(chain['half_life_s']['R2'])} s, "
            "gate passed."
        )
        result = {"id": 4, "sentence": sentence}
    if not read:
        result["qualifier"] = qualifier_sentence(ends, gate_summary(r2_fit, r2_gate))
        result["sentence"] = f"{result['sentence']} {result['qualifier']}"
    return result


def bias(fitted_medians: Sequence[float], truth: float) -> dict[str, float]:
    values = np.asarray(fitted_medians, dtype=float) - truth
    finite = values[np.isfinite(values)]
    return {
        "seeds": int(len(finite)),
        "mean": float(finite.mean()) if len(finite) else float("nan"),
        "sd": float(finite.std(ddof=1)) if len(finite) > 1 else float("nan"),
        "min": float(finite.min()) if len(finite) else float("nan"),
        "max": float(finite.max()) if len(finite) else float("nan"),
    }


def bias_sentence(zero: Mapping[str, Mapping[str, float]], one: Mapping[str, Mapping[str, float]], seeds: int) -> str:
    converged = min(int(zero["amplitude_ft"]["seeds"]), int(one["amplitude_ft"]["seeds"]))
    count = (
        f"{converged} simulated data sets each"
        if converged == seeds
        else (f"{converged} of {seeds} simulated data sets each; the others failed the convergence protocol")
    )
    if converged == 0:
        return (
            "The bias of D42's model is not reported: no simulated data set of S-B0 or of S-B1 passed the convergence "
            f"protocol ({seeds} simulated data sets each)."
        )
    return (
        "If the error had no persistent part (and the start's spread grows with sigma as fitted), D42's model would bias the amplitude "
        f"by {fmt(zero['amplitude_ft']['mean'])} ft and the half-life by {fmt(zero['half_life_s']['mean'])} s; with a persistent part "
        f"of the documented size, by {fmt(one['amplitude_ft']['mean'])} ft and {fmt(one['half_life_s']['mean'])} s "
        f"({count})."
    )


def readme_model_sentence(selected: str, row: Mapping[str, Any], gate: Mapping[str, Any]) -> str:
    amplitude = Summary3.of(row["typical"], "amplitude_ft")
    half_life = Summary3.of(row["typical"], "half_life_s")
    verdict = "passed" if gate["passed"] else f"failed: {', '.join(failed_checks(gate))}"
    return (
        f"The step 4 numbers shown are from {selected}: amplitude {with_interval(amplitude)} ft, half-life {with_interval(half_life)} s, "
        f"gate {verdict} (check 3 against step 4's band {fmt(gate['band_b_ft'])} ft)."
    )


def lag_status(comparison: Mapping[str, Any] | None, availability: Mapping[str, Any]) -> str:
    complete = availability.get("full_fit") and availability.get("folds") == availability.get("expected_folds")
    if comparison is None or not complete or comparison.get("available") is False:
        return "not available"
    if not comparison.get("converged"):
        return "not converged"
    return "holding" if comparison.get("passed") else "failing"


def lag_section(t5a: Mapping[str, Any]) -> dict[str, Any]:
    comparisons = {int(lag): item for lag, item in (t5a.get("comparisons") or {}).items()}
    availability = {int(lag): item for lag, item in (t5a.get("availability") or {}).items()}
    status = {lag: lag_status(comparisons.get(lag), availability.get(lag, {})) for lag in t5a.get("lags", [])}
    section: dict[str, Any] = {"status": status}
    if status and "not available" not in status.values():
        section["sentence"] = lag_sentence(
            [lag for lag, value in status.items() if value == "holding"],
            [lag for lag, value in status.items() if value == "failing"],
            [lag for lag, value in status.items() if value == "not converged"],
        )
    return section


def lag_sentence(holding: Sequence[int], failing: Sequence[int], unconverged: Sequence[int]) -> str:
    if not failing and not unconverged:
        return f"The race-signal label of step 5 holds with the lag at every value in its 95% range (L = {', '.join(map(str, holding))})."
    sentence = (
        f"The race-signal label of step 5 holds with L = {', '.join(map(str, holding)) or 'none'} "
        f"and not with L = {', '.join(map(str, failing)) or 'none'}"
    )
    if unconverged:
        sentence += f" (L = {', '.join(map(str, unconverged))} not converged)"
    return sentence + "."
