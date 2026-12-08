from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from advantage_race import hesitation_data, hesitation_models, hesitation_value, race_data, race_simulation
from advantage_race.hesitation_data import (
    GAP_AT_CATCH,
    MAIN_DEFINITION,
    MAIN_HORIZON,
    RECEIVER_COLUMNS,
    SHOT_CLOCK,
    STATE_COLUMNS,
    HesitationData,
    add_controls,
    landmark_rows,
    zone_columns,
)
from advantage_race.hesitation_models import Benchmark, Gram, Spec, build_gram, percentile_interval
from advantage_race.io_utils import write_text_atomic
from advantage_race.race_simulation import calibration_threshold

SIMULATION_SEEDS = 400
BOOTSTRAP_RESAMPLES = 999
WEBB_DRAWS = 9_999
CALIBRATION_RATE = 0.05
RULE_REFERENCE_RATE = 0.025
REFERENCE_EFFECT_PER_S = -0.05
PLASMODE_EFFECTS_PER_S = (-0.025, -0.05, -0.1)
CONFOUNDED_NAIVE_SLOPE_PER_S = -0.05
STEP6_GAMES_STREAM = 1
OWN_ENTROPY = 7
OWN_STREAMS = ("webb", "simulations")
SPLINE_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
BINS = 5
CURVE_STEP_S = 0.05
TENTHS_PER_SECOND = 10
CLAUSE_LIMIT_PER_TENTH = -0.005
SUPPORT_TOLERANCE_S = 1e-9
CHUNK_SEEDS = 20
VERSION = 1
SYNTHETIC_MARK = "SYNTHETIC DATA: no real data was read; these numbers are not results"
EVIDENCE = ("confirmed", "estimated_not_confirmed", "not_detected", "inconclusive_not_calibrated")
SECTIONS = (
    "estimand",
    "simulation",
    "primary",
    "dose_response",
    "sensitivity_confounding",
    "landmark",
    "modelled_outcome",
    "mechanism",
    "sensitivities",
    "inputs",
)
OUTPUT_FILE = "cost_of_hesitation.json"


@dataclass(frozen=True)
class HesitationConfig:
    seed: int = 0
    workers: int = 2
    simulation_seeds: int = SIMULATION_SEEDS
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES
    webb_draws: int = WEBB_DRAWS
    step6_dir: Path | None = None
    step6_required: bool = False
    closing_draws: Path | None = None

    @property
    def preregistered(self) -> bool:
        return (self.simulation_seeds, self.bootstrap_resamples, self.webb_draws) == (SIMULATION_SEEDS, BOOTSTRAP_RESAMPLES, WEBB_DRAWS)


def source_files() -> tuple[Path, ...]:
    return tuple(Path(module.__file__) for module in (hesitation_data, hesitation_models, hesitation_value)) + (Path(__file__),)


def checkpoint_files() -> tuple[Path, ...]:
    return (Path(race_data.__file__), Path(race_simulation.__file__), *source_files())


def code_digest() -> str:
    return hashlib.sha256(b"".join(path.read_bytes() for path in source_files())).hexdigest()[:16]


def jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, pd.DataFrame):
        return jsonable(value.to_dict("list"))
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, list | tuple | set | frozenset):
        return [jsonable(item) for item in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating | float):
        if np.isinf(value):
            return "inf" if value > 0 else "-inf"
        return float(value) if np.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def children(entropy: Any, count: int, prefix: tuple[int, ...] = ()) -> list[np.random.SeedSequence]:
    return [np.random.SeedSequence(entropy, spawn_key=(*prefix, index)) for index in range(count)]


def step6_game_resamples(seed: int, n_games: int, count: int) -> np.ndarray:
    stream = np.random.SeedSequence(seed, spawn_key=(STEP6_GAMES_STREAM,))
    return np.random.default_rng(stream).integers(0, n_games, (count, n_games))


def own_stream(seed: int, name: str) -> np.random.SeedSequence:
    return np.random.SeedSequence([seed, OWN_ENTROPY], spawn_key=(OWN_STREAMS.index(name),))


def simulation_rng(seed: int, index: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, OWN_ENTROPY], spawn_key=(OWN_STREAMS.index("simulations"), index)))


def within_permutation(cells: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    codes = hesitation_models.group_codes(cells)
    by_cell = np.argsort(codes, kind="stable")
    shuffled = np.lexsort((rng.random(len(codes)), codes))
    permutation = np.empty(len(codes), dtype=int)
    permutation[by_cell] = shuffled
    return permutation


@dataclass(frozen=True)
class Population:
    frame: pd.DataFrame
    controls: tuple[str, ...]
    description: dict[str, Any] = field(default_factory=dict)


def population(
    data: HesitationData,
    definition: str = MAIN_DEFINITION,
    horizon: str = MAIN_HORIZON,
    support: bool = True,
    positive_only: bool = False,
    include_censored: bool = False,
    drop_single_possessions: bool = False,
    drop_clock_missing: bool = False,
) -> Population:
    table = data.catches[definition]
    base = table if include_censored else table[~table["censored"].astype(bool)]
    frame, controls = add_controls(base)
    description: dict[str, Any] = {"definition": definition, "horizon": horizon, "base_catches": int(len(frame))}
    if drop_single_possessions:
        sizes = frame.groupby("possession")["episode_id"].transform("size")
        frame = frame[sizes.to_numpy() > 1]
    if support:
        frame = frame[frame["T"].to_numpy(dtype=float) <= data.support_s + SUPPORT_TOLERANCE_S]
    if positive_only:
        frame = frame[frame["T"].to_numpy(dtype=float) > 0]
    if drop_clock_missing:
        frame = frame[frame["shot_clock_missing"].to_numpy(dtype=float) == 0]
    frame = frame.reset_index(drop=True).copy()
    frame["y"] = frame[f"y_{horizon}"].astype(float)
    frame["t_zero"] = (frame["T"].to_numpy(dtype=float) == 0).astype(float)
    change = frame["gap_change"].to_numpy(dtype=float)
    frame["w"] = (change - change.mean()) / change.std() if change.std() > 0 else 0.0
    sizes = frame.groupby("cell").size()
    description.update(
        {
            "catches": int(len(frame)),
            "games": int(frame["gameId"].nunique()),
            "cells": int(len(sizes)),
            "cells_with_two_or_more": int((sizes >= 2).sum()),
            "singletons": int((sizes == 1).sum()),
            "decided_at_catch": int((frame["T"] == 0).sum()),
            "censored_included": int(frame["censored"].astype(bool).sum()),
            "support_s": data.support_s if support else None,
        }
    )
    return Population(frame, controls, description)


def main_spec(controls: Sequence[str], treatment: str = "T", outcome: str = "y") -> Spec:
    return Spec(treatment, tuple(controls), outcome)


def benchmarks(controls: Sequence[str]) -> tuple[Benchmark, ...]:
    return (
        Benchmark("B1", zone_columns(controls), "court zone (strongest at-catch predictor of decision time, partial R2 0.0228 in §1.1)"),
        Benchmark("B2", tuple(controls), "all at-catch covariates together"),
        Benchmark("B3", SHOT_CLOCK, "shot clock"),
        Benchmark(
            "B4",
            GAP_AT_CATCH,
            "weak benchmark for T (partial R2 0.0017); shown because it is the step 5 race variable, not as evidence of robustness",
        ),
    )


@dataclass(frozen=True)
class Machinery:
    index: np.ndarray
    patterns: np.ndarray
    webb: np.ndarray


def machinery(seed: int, n_games: int, config: HesitationConfig) -> Machinery:
    return Machinery(
        step6_game_resamples(seed, n_games, config.bootstrap_resamples),
        hesitation_models.rademacher_patterns(n_games),
        hesitation_models.webb_weights(n_games, config.webb_draws, np.random.default_rng(own_stream(seed, "webb"))),
    )


def per_tenth(value: float | None) -> float | None:
    return None if value is None or np.isnan(value) else float(value) / TENTHS_PER_SECOND


def summarise(gram: Gram, spec: Spec, tools: Machinery, with_pairs: bool = True, with_logo: bool = True) -> dict[str, Any]:
    point = hesitation_models.estimate(gram, spec)
    beta = float(point["beta"])
    pairs = hesitation_models.resampled_betas(gram, spec, tools.index) if with_pairs else np.array([])
    spread = float(np.nanstd(pairs, ddof=1)) if len(pairs) > 1 else float("nan")
    parts = hesitation_models.wild_parts(gram, spec)
    patterns = (
        tools.patterns if len(gram.clusters) == tools.patterns.shape[1] else hesitation_models.rademacher_patterns(len(gram.clusters))
    )
    p_wild = hesitation_models.wild_p(parts, 0.0, patterns)
    interval = hesitation_models.wild_interval(parts, patterns, spread if np.isfinite(spread) else abs(float(point["se"])))
    result: dict[str, Any] = {
        "per_second": beta,
        "per_tenth": per_tenth(beta),
        "wild": {
            "p": p_wild,
            "interval_per_second": [interval["low"], interval["high"]],
            "interval_per_tenth": [per_tenth(interval["low"]), per_tenth(interval["high"])],
            "excludes_zero": bool(interval["low"] > 0 or interval["high"] < 0),
            "interval_is_hull": not interval["contiguous"],
            "open_low": interval["open_low"],
            "open_high": interval["open_high"],
            "patterns": int(len(patterns)),
            "clusters": int(len(gram.clusters)),
        },
        "classical": {"se": float(point["se"]), "df": float(point["df"]), "t": float(point["t"])},
    }
    if len(gram.clusters) == tools.webb.shape[1]:
        result["webb_p"] = hesitation_models.wild_p(parts, 0.0, tools.webb)
    result["cv3"] = hesitation_models.cv3(gram, spec, beta)
    if with_pairs:
        result["pairs"] = {
            "resamples": [float(value) for value in pairs],
            "interval_per_second": percentile_interval(pairs),
            "interval_per_tenth": [per_tenth(value) for value in percentile_interval(pairs)],
            "sd_per_second": spread,
        }
    if with_logo:
        result["held_out"] = hesitation_models.held_out_summary(hesitation_models.held_out_scores(gram, spec))
    return result


def disagreement(result: Mapping[str, Any]) -> str | None:
    p = result["wild"]["p"]
    others = [result.get("webb_p"), result["cv3"]["p"]]
    if any(
        value is not None and np.isfinite(value) and (value < hesitation_models.ALPHA) != (p < hesitation_models.ALPHA) for value in others
    ):
        return (
            f"The few-cluster tests disagree (Rademacher p = {p:.3f}, six-point p = {result.get('webb_p', float('nan')):.3f}, "
            f"CV3 p = {result['cv3']['p']:.3f})."
        )
    return None


def gram_for(frame: pd.DataFrame, columns: Sequence[str], second_cell: str | None = None, cluster: str = "gameId") -> Gram:
    return build_gram(frame, list(dict.fromkeys(columns)), cluster, "cell", second_cell)


def primary_section(pop: Population, tools: Machinery) -> tuple[dict[str, Any], Gram]:
    columns = ["T", "t_zero", *pop.controls, "w", "y"]
    gram = gram_for(pop.frame, columns)
    spec = main_spec(pop.controls)
    result = summarise(gram, spec, tools)
    result["split"] = {
        "after_catch_slope": summarise(gram, Spec("T", ("t_zero", *pop.controls), "y"), tools, with_logo=False),
        "jump_at_catch": summarise(gram, Spec("t_zero", ("T", *pop.controls), "y"), tools, with_logo=False),
        "label": "the T = 0 indicator enters only this split, never the classifying E1",
    }
    result["disagreement"] = disagreement(result)
    result["leave_one_game_out_estimates_per_second"] = dict(
        zip([str(game) for game in gram.clusters], result["cv3"]["leave_one_out"], strict=True)
    )
    return result, gram


def spline_columns(frame: pd.DataFrame, knots: Sequence[float]) -> tuple[pd.DataFrame, tuple[str, ...]]:
    basis = hesitation_models.restricted_cubic_basis(frame["T"].to_numpy(dtype=float), knots)
    names = tuple(f"rcs_{index}" for index in range(basis.shape[1]))
    return frame.assign(**{name: basis[:, index] for index, name in enumerate(names)}), names


def spline_knots(frame: pd.DataFrame) -> list[float]:
    positive = frame.loc[frame["T"] > 0, "T"].to_numpy(dtype=float)
    return [float(value) for value in np.quantile(positive, SPLINE_QUANTILES)]


def curve_grid(frame: pd.DataFrame, support_s: float | None) -> np.ndarray:
    top = support_s if support_s is not None else float(frame["T"].max())
    return np.round(np.arange(0.0, top + CURVE_STEP_S / 2, CURVE_STEP_S), 6)


def spline_curve(
    gram: Gram, names: Sequence[str], controls: Sequence[str], knots: Sequence[float], grid: np.ndarray, index: np.ndarray | None
) -> dict[str, Any]:
    spec = Spec(names[0], (*names[1:], "t_zero", *controls), "y")
    where = hesitation_models.indices(gram, spec)
    basis = hesitation_models.restricted_cubic_basis(grid, knots)
    zero = len(names)

    def curves(coef: np.ndarray) -> np.ndarray:
        values = coef[..., :zero] @ basis.T - coef[..., zero : zero + 1]
        return np.where(grid[None, :] > 0, values, 0.0) if values.ndim == 2 else np.where(grid > 0, values, 0.0)

    matrix, rows, absorbed = gram.full()
    point = curves(hesitation_models.fit(matrix, rows, absorbed, where)["coef"])
    result: dict[str, Any] = {"knots_s": list(knots), "grid_s": grid.tolist(), "relative_to_t0": point.tolist()}
    if index is not None:
        matrices, b_rows, b_absorbed = gram.totals(gram.weights(index))
        drawn = curves(hesitation_models.fit(matrices, b_rows, b_absorbed, where)["coef"])
        low, high = np.nanpercentile(drawn, hesitation_models.TAILS, axis=0)
        result["band"] = {"low": low.tolist(), "high": high.tolist(), "kind": "pointwise per-game pairs bootstrap percentile"}
    return result


def bin_columns(frame: pd.DataFrame) -> tuple[pd.DataFrame, tuple[str, ...], list[float]]:
    positive = frame.loc[frame["T"] > 0, "T"].to_numpy(dtype=float)
    edges = [float(value) for value in np.quantile(positive, np.linspace(0, 1, BINS + 1))]
    t = frame["T"].to_numpy(dtype=float)
    position = np.clip(np.searchsorted(edges, t, side="left"), 1, BINS)
    names = tuple(f"bin_{index}" for index in range(1, BINS + 1))
    values = {name: ((t > 0) & (position == index + 1)).astype(float) for index, name in enumerate(names)}
    return frame.assign(**values), names, edges


def bins_table(gram: Gram, names: Sequence[str], controls: Sequence[str], index: np.ndarray) -> list[dict[str, Any]]:
    rows = []
    for name in names:
        spec = Spec(name, (*[other for other in names if other != name], *controls), "y")
        point = hesitation_models.estimate(gram, spec)
        drawn = hesitation_models.resampled_betas(gram, spec, index)
        rows.append({"bin": name, "against_t0": float(point["beta"]), "pairs_interval": percentile_interval(drawn)})
    return rows


def dose_response_section(pop: Population, tools: Machinery, support_s: float | None) -> dict[str, Any]:
    knots = spline_knots(pop.frame)
    frame, names = spline_columns(pop.frame, knots)
    frame, bins, edges = bin_columns(frame)
    gram = gram_for(frame, [*names, *bins, "t_zero", *pop.controls, "y"])
    return {
        "spline": spline_curve(gram, names, pop.controls, knots, curve_grid(frame, support_s), tools.index),
        "knot_source": "5/25/50/75/95% quantiles of T among T > 0 (step 5 S10 convention, Harrell's restricted cubic basis, Flag)",
        "bins": {"edges_s": edges, "reference": "T = 0", "rows": bins_table(gram, bins, pop.controls, tools.index)},
        "tested": False,
        "label": "described, not tested; a non-linearity is reported as seen",
    }


def confounding_section(pop: Population, gram: Gram, tools: Machinery, sentence_numbers: bool = True) -> dict[str, Any]:
    result = hesitation_models.sensitivity(gram, main_spec(pop.controls), benchmarks(pop.controls), "w", tools.index)
    result["rv_alpha"] = "not reported: it uses the classical standard error, which ignores the game clustering (design §7.1)"
    return result


def landmark_population(
    data: HesitationData, pop: Population, last_row: int | None, extra: Sequence[str] = ()
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    rows = data.rows[pop.description["definition"]]
    return landmark_rows(rows, pop.frame, pop.controls, last_row, (*extra, "y", "w"))


def landmark_section(
    data: HesitationData, pop: Population, tools: Machinery, last_row: int | None, receiver: bool = False
) -> dict[str, Any]:
    frame, row_names = landmark_population(data, pop, last_row)
    controls = (*STATE_COLUMNS, *(RECEIVER_COLUMNS if receiver else ()), *row_names, *pop.controls)
    gram = gram_for(frame, ["D", *controls, "w", "y"])
    result = summarise(gram, Spec("D", controls, "y"), tools)
    result["disagreement"] = disagreement(result)
    result["rows"] = int(len(frame))
    result["catches"] = int(frame["episode_id"].nunique())
    result["name"] = "landmark check"
    confounding = hesitation_models.sensitivity(gram, Spec("D", controls, "y"), benchmarks(pop.controls), "w", None)
    result["sensitivity_confounding"] = {key: confounding[key] for key in ("rv_1", "r2_y_t_given_x", "benchmarks")}
    return result


def target_trial_section(data: HesitationData, pop: Population, tools: Machinery, last_row: int) -> dict[str, Any]:
    frame, row_names = landmark_population(data, pop, last_row)
    controls = (*STATE_COLUMNS, *row_names, *pop.controls)
    gram = gram_for(frame, ["decided_here", *controls, "y"])
    result = summarise(gram, Spec("decided_here", controls, "y"), tools)
    result["quantity"] = "points of deciding in this row against still undecided after it, adjusted as E2; not a per-tenth slope"
    return result


def classify(calibration_rejections: int, threshold: int, interval: Sequence[float], held_out_sum: float) -> str:
    if calibration_rejections >= threshold:
        return "inconclusive_not_calibrated"
    excludes = interval[0] > 0 or interval[1] < 0
    if excludes and held_out_sum > 0:
        return "confirmed"
    if excludes:
        return "estimated_not_confirmed"
    return "not_detected"


def number(value: float | None, digits: int = 4) -> str:
    if value is None or np.isnan(value):
        return "NA"
    if np.isinf(value):
        return "∞" if value > 0 else "-∞"
    return f"{value:.{digits}f}"


def multiple(value: float | None) -> str:
    if value is not None and np.isinf(float(value)):
        return "more than any finite multiple (∞) as strong as"
    return f"{number(value, 2)} times as strong as"


def headline(evidence: str, estimate: float) -> float | None:
    return estimate if evidence == "confirmed" and estimate < 0 else None


def primary_sentence(evidence: str, numbers: Mapping[str, Any], result: Mapping[str, Any]) -> str:
    sentence = outcome_sentence(evidence, numbers)
    note = disagreement(result)
    return sentence if note is None else f"{sentence} {note}"


def percent(value: float | None) -> str:
    return "NA" if value is None or not np.isfinite(value) else f"{100 * value:.1f}"


def amount(value: float) -> str:
    return f"{number(value)} more points" if value > 0 else f"{number(value)} points"


def outcome_sentence(evidence: str, numbers: Mapping[str, Any]) -> str:
    x = numbers["x"]
    interval = f"(95% interval [{number(numbers['l'])}, {number(numbers['u'])}]"
    split = (
        f"Among catches decided after the catch only, the slope is {number(numbers['x_plus'])} points per extra tenth "
        f"(95% interval [{number(numbers['l_plus'])}, {number(numbers['u_plus'])}]); the catches decided at the "
        "catch differ from the rest by "
        f"{number(numbers['jump'])} points."
    )
    lead = "Among catches of the same player in the same game, with the same situation at the catch, a later decision went with"
    if evidence == "confirmed":
        rule = "passed" if numbers["rule_passed"] else "did not pass"
        causal = (
            "This is compatible with a cost of hesitating; it is not proof of one:"
            if x < 0
            else "This is an association, not proof of a causal link:"
        )
        return (
            f"{lead} {amount(x)} per extra tenth of a second over the rest of the possession {interval}); the "
            "model with decision time also "
            f"predicts the held-out games better (summed held-out log-score gain {number(numbers['held_out_sum'], 2)} nats; the stricter "
            f"step 5 rule {rule}, which in simulation passed in {percent(numbers['p1'])}% of samples with a true slope of -0.05 points per "
            f"second). {causal} an unobserved factor explaining {percent(numbers['rv'])}% of the remaining "
            "variation of both decision time and "
            f"points would remove it. {split}"
        )
    if evidence == "estimated_not_confirmed":
        return (
            f"{lead} {amount(x)} per extra tenth of a second over the rest of the possession {interval}, which "
            "excludes zero). The held-out "
            f"games do not confirm it: the model with decision time predicts them worse in total (summed held-out log-score difference "
            f"{number(numbers['held_out_sum'], 2)} nats). In simulation the interval excluded zero in {percent(numbers['p0'])}% of samples "
            f"with no slope. An unobserved factor explaining {percent(numbers['rv'])}% of the remaining "
            "variation of both decision time and "
            f"points would remove it. {split}"
        )
    if evidence == "not_detected":
        clause = (
            "a cost of the size suggested earlier (0.05 points per second) cannot be ruled out."
            if numbers["l"] <= CLAUSE_LIMIT_PER_TENTH
            else "the interval excludes a cost of 0.05 points per second, the size suggested earlier."
        )
        return (
            "No association between decision time and the possession's points is detected in ten games: "
            f"{number(x)} points per extra tenth "
            f"of a second {interval}). In simulation the interval excluded zero in {percent(numbers['p2'])}% of "
            "samples with a true cost of "
            f"0.05 points per second and in {percent(numbers['p3'])}% with 0.1; {clause}"
        )
    if evidence == "inconclusive_not_calibrated":
        return (
            f"The classifying test is not calibrated on this outcome: under within-cell permutations of decision time it rejected in "
            f"{numbers['calibration_rejections']} of {numbers['calibration_seeds']} samples (threshold "
            f"{numbers['calibration_threshold']}); "
            f"no outcome is classified. The estimate is {number(x)} points per extra tenth of a second {interval})."
        )
    raise ValueError(f"unknown evidence {evidence!r}")


def sensitivity_sentence(confounding: Mapping[str, Any]) -> str:
    rows = confounding["benchmarks"]
    b5 = rows["B5"]
    interval = b5.get("adjusted_k1_interval") or [None, None]
    return (
        f"To remove the estimate, an unobserved factor would need to explain {percent(confounding['rv_1'])}% of the variation of both "
        "decision time and points left after the player-game cell and the situation at the catch; a factor "
        "that explained all the remaining "
        f"variation of points would need to explain {percent(confounding['r2_y_t_given_x'])}% of decision time. A factor "
        f"{multiple(rows['B1']['k_star'])} the court zone, or {multiple(rows['B2']['k_star'])} all "
        "at-catch covariates together, would remove it. A factor as related to decision time and points as the "
        "defence's closing after the "
        f"catch would leave {number(per_tenth(b5['adjusted_k1']))} points per extra tenth (interval [{number(per_tenth(interval[0]))}, "
        f"{number(per_tenth(interval[1]))}])."
    )


def sentence_numbers(primary: Mapping[str, Any], confounding: Mapping[str, Any], simulation: Mapping[str, Any]) -> dict[str, Any]:
    split = primary["split"]
    rates = simulation["rates"]
    return {
        "x": primary["per_tenth"],
        "l": primary["wild"]["interval_per_tenth"][0],
        "u": primary["wild"]["interval_per_tenth"][1],
        "x_plus": split["after_catch_slope"]["per_tenth"],
        "l_plus": split["after_catch_slope"]["wild"]["interval_per_tenth"][0],
        "u_plus": split["after_catch_slope"]["wild"]["interval_per_tenth"][1],
        "jump": split["jump_at_catch"]["per_second"],
        "held_out_sum": primary["held_out"]["sum"],
        "rule_passed": primary["held_out"]["step5_rule"]["passed"],
        "rv": confounding["rv_1"],
        "p0": rates["p0"],
        "p1": rates["p1"],
        "p2": rates["p2"],
        "p3": rates["p3"],
        "calibration_rejections": simulation["calibration"]["wild_rejections"],
        "calibration_seeds": simulation["seeds"],
        "calibration_threshold": simulation["calibration"]["threshold"],
    }


@dataclass(frozen=True)
class SimulationContext:
    primary: pd.DataFrame
    controls: tuple[str, ...]
    landmark: pd.DataFrame
    landmark_controls: tuple[str, ...]
    knots: tuple[float, ...]
    grid: np.ndarray
    kappa_unit: float
    seed: int
    index: np.ndarray
    patterns: np.ndarray


CONTEXT: dict[str, SimulationContext] = {}


def kappa_unit(frame: pd.DataFrame) -> float:
    t = hesitation_models.within(frame["T"].to_numpy(dtype=float), frame["cell"].to_numpy())
    w = hesitation_models.within(frame["w"].to_numpy(dtype=float), frame["cell"].to_numpy())
    return float((w @ t) / (t @ t))


def simulation_context(data: HesitationData, pop: Population, seed: int, index: np.ndarray, patterns: np.ndarray) -> SimulationContext:
    landmark, row_names = landmark_population(data, pop, data.horizon_row)
    knots = tuple(spline_knots(pop.frame))
    return SimulationContext(
        pop.frame,
        pop.controls,
        landmark,
        (*STATE_COLUMNS, *row_names, *pop.controls),
        knots,
        curve_grid(pop.frame, data.support_s),
        kappa_unit(pop.frame),
        seed,
        index,
        patterns,
    )


def quick(gram: Gram, spec: Spec, context: SimulationContext) -> dict[str, Any]:
    parts = hesitation_models.wild_parts(gram, spec)
    p = hesitation_models.wild_p(parts, 0.0, context.patterns)
    drawn = hesitation_models.resampled_betas(gram, spec, context.index)
    low, high = percentile_interval(drawn)
    scores = hesitation_models.held_out_summary(hesitation_models.held_out_scores(gram, spec))
    return {
        "estimate": parts.beta,
        "wild_excludes_zero": bool(p < hesitation_models.ALPHA),
        "pairs_excludes_zero": bool(low is not None and (low > 0 or high < 0)),
        "held_out_sum": scores["sum"],
        "rule_passed": bool(scores["step5_rule"]["passed"]),
    }


def spline_exclusion(frame: pd.DataFrame, context: SimulationContext) -> list[bool]:
    with_basis, names = spline_columns(frame, context.knots)
    gram = gram_for(with_basis, [*names, "t_zero", *context.controls, "y"])
    curve = spline_curve(gram, names, context.controls, context.knots, context.grid, context.index)
    low, high = np.asarray(curve["band"]["low"]), np.asarray(curve["band"]["high"])
    return ((low > 0) | (high < 0)).tolist()


def confounded_record(frame: pd.DataFrame, context: SimulationContext) -> dict[str, Any]:
    gram = gram_for(frame, ["T", *context.controls, "w", "y"])
    spec = main_spec(context.controls)
    base = quick(gram, spec, context)
    tools = Machinery(context.index, context.patterns, np.zeros((0, len(gram.clusters))))
    sensitivity = hesitation_models.sensitivity(gram, spec, benchmarks(context.controls), "w", tools.index)
    rows = sensitivity["benchmarks"]
    return {
        **base,
        "rv_1": sensitivity["rv_1"],
        "k_star": {name: rows[name].get("k_star") for name in rows if name != "B5"},
        "b5_adjusted": rows["B5"]["adjusted_k1"],
        "interval_excludes_zero": {
            name: bool(
                row["adjusted_k1_interval"][0] is not None and (row["adjusted_k1_interval"][0] > 0 or row["adjusted_k1_interval"][1] < 0)
            )
            for name, row in rows.items()
        },
    }


def simulate_seed(context: SimulationContext, index: int) -> dict[str, Any]:
    rng = simulation_rng(context.seed, index)
    frame = context.primary
    permutation = within_permutation(frame["cell"].to_numpy(), rng)
    permuted = frame.assign(T=frame["T"].to_numpy()[permutation], w=frame["w"].to_numpy()[permutation])
    permuted = permuted.assign(t_zero=(permuted["T"].to_numpy() == 0).astype(float))
    spec = main_spec(context.controls)
    record: dict[str, Any] = {"seed": index}
    for beta in (0.0, *PLASMODE_EFFECTS_PER_S):
        shifted = permuted.assign(y=permuted["y"].to_numpy() + beta * permuted["T"].to_numpy())
        gram = gram_for(shifted, ["T", *context.controls, "y"])
        record[f"e1|{beta}"] = quick(gram, spec, context)
        record[f"spline|{beta}"] = spline_exclusion(shifted, context)
    landmark = context.landmark
    outcome_order = within_permutation(frame["cell"].to_numpy(), rng)
    y_by_episode = pd.Series(frame["y"].to_numpy()[outcome_order], index=frame["episode_id"].to_numpy())
    landmark_y = y_by_episode.reindex(landmark["episode_id"]).to_numpy(dtype=float)
    landmark_spec = Spec("D", context.landmark_controls, "y")
    for beta in (0.0, *PLASMODE_EFFECTS_PER_S):
        shifted = landmark.assign(y=landmark_y + beta * landmark["T"].to_numpy(dtype=float))
        gram = gram_for(shifted, ["D", *context.landmark_controls, "y"])
        record[f"e2|{beta}"] = quick(gram, landmark_spec, context)
    kappa = CONFOUNDED_NAIVE_SLOPE_PER_S / context.kappa_unit if context.kappa_unit else 0.0
    confounded = permuted.assign(y=permuted["y"].to_numpy() + kappa * permuted["w"].to_numpy())
    record["confounded"] = confounded_record(confounded, context)
    return record


def initialise(context: SimulationContext) -> None:
    CONTEXT["current"] = context


def simulate_chunk(indices: Sequence[int]) -> list[dict[str, Any]]:
    context = CONTEXT["current"]
    return [simulate_seed(context, index) for index in indices]


def run_simulations(
    context: SimulationContext, seeds: int, workers: int, checkpoints: Path | None, log: Callable[[str], None]
) -> list[dict[str, Any]]:
    chunks = [list(range(start, min(start + CHUNK_SEEDS, seeds))) for start in range(0, seeds, CHUNK_SEEDS)]
    done: dict[int, list[dict[str, Any]]] = {}
    pending = []
    for position, chunk in enumerate(chunks):
        path = None if checkpoints is None else checkpoints / f"chunk_{chunk[0]:04d}_{chunk[-1]:04d}.json"
        if path is not None and path.is_file():
            done[position] = json.loads(path.read_text())
        else:
            pending.append((position, chunk, path))
    log(f"simulations: {len(done)} of {len(chunks)} chunks cached, {len(pending)} to run")

    def store(position: int, chunk_result: list[dict[str, Any]], path: Path | None) -> None:
        done[position] = jsonable(chunk_result)
        if path is not None:
            write_text_atomic(path, json.dumps(done[position]))
        log(f"simulations: chunk {position + 1}/{len(chunks)} done")

    if workers <= 1 or len(pending) <= 1:
        initialise(context)
        for position, chunk, path in pending:
            store(position, simulate_chunk(chunk), path)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=initialise, initargs=(context,)) as pool:
            futures = {pool.submit(simulate_chunk, chunk): (position, path) for position, chunk, path in pending}
            for future, (position, path) in futures.items():
                store(position, future.result(), path)
    return [record for position in range(len(chunks)) for record in done[position]]


def share(values: Sequence[bool]) -> float:
    return float(np.mean(np.asarray(values, dtype=float))) if len(values) else float("nan")


def simulation_summary(records: Sequence[Mapping[str, Any]], n_seeds: int) -> dict[str, Any]:
    threshold = calibration_threshold(n_seeds, CALIBRATION_RATE)
    reference = calibration_threshold(n_seeds, RULE_REFERENCE_RATE)
    designs: dict[str, Any] = {}
    for estimator in ("e1", "e2"):
        for beta in (0.0, *PLASMODE_EFFECTS_PER_S):
            items = [record[f"{estimator}|{beta}"] for record in records]
            designs[f"{estimator}|{beta}"] = {
                "estimator": estimator,
                "effect_per_second": beta,
                "seeds": len(items),
                "mean_estimate": float(np.mean([item["estimate"] for item in items])),
                "sd_estimate": float(np.std([item["estimate"] for item in items], ddof=1)) if len(items) > 1 else None,
                "wild_excludes_zero": share([item["wild_excludes_zero"] for item in items]),
                "wild_rejections": int(sum(item["wild_excludes_zero"] for item in items)),
                "pairs_excludes_zero": share([item["pairs_excludes_zero"] for item in items]),
                "rule_passed": share([item["rule_passed"] for item in items]),
                "rule_passes": int(sum(item["rule_passed"] for item in items)),
                "held_out_positive": share([item["held_out_sum"] > 0 for item in items]),
                "wild_and_held_out_positive": share([item["wild_excludes_zero"] and item["held_out_sum"] > 0 for item in items]),
            }
    spline = {
        str(beta): np.mean(np.array([record[f"spline|{beta}"] for record in records], dtype=float), axis=0).tolist()
        for beta in (0.0, *PLASMODE_EFFECTS_PER_S)
    }
    confounded = [record["confounded"] for record in records]
    names = sorted(confounded[0]["k_star"]) if confounded else []
    null = designs["e1|0.0"]
    return {
        "seeds": n_seeds,
        "designs": designs,
        "calibration": {
            "wild_rejections": null["wild_rejections"],
            "threshold": threshold,
            "calibrated": null["wild_rejections"] < threshold,
            "step5_rule_passes": null["rule_passes"],
            "step5_rule_reference_threshold": reference,
            "joint_wild_and_held_out_positive": null["wild_and_held_out_positive"],
            "pairs_excludes_zero": null["pairs_excludes_zero"],
        },
        "rates": {
            "p0": null["wild_excludes_zero"],
            "p1": designs[f"e1|{REFERENCE_EFFECT_PER_S}"]["rule_passed"],
            "p2": designs[f"e1|{REFERENCE_EFFECT_PER_S}"]["wild_excludes_zero"],
            "p3": designs[f"e1|{PLASMODE_EFFECTS_PER_S[-1]}"]["wild_excludes_zero"],
        },
        "spline_pointwise_exclusion_share": spline,
        "confounded": {
            "mean_estimate": float(np.mean([item["estimate"] for item in confounded])) if confounded else None,
            "wild_excludes_zero": share([item["wild_excludes_zero"] for item in confounded]),
            "median_rv_1": float(np.median([item["rv_1"] for item in confounded])) if confounded else None,
            "median_k_star": {name: float(np.median([float(item["k_star"][name]) for item in confounded])) for name in names},
            "mean_b5_adjusted": float(np.mean([item["b5_adjusted"] for item in confounded])) if confounded else None,
            "interval_excludes_zero": {
                name: share([item["interval_excludes_zero"][name] for item in confounded])
                for name in (confounded[0]["interval_excludes_zero"] if confounded else {})
            },
        },
        "designs_note": (
            "E1 and the spline: T permuted within receiver x game cell; E2: the outcome permuted within cell "
            "(T fixes the landmark rows); plasmode: + beta T on the permuted data; confounded: (T, w) permuted jointly, + kappa w"
        ),
    }


def team_components(frame: pd.DataFrame) -> dict[Any, str]:
    teams = frame.groupby("gameId").apply(lambda part: set(part["offTeamId"]).union(set(part["defTeamId"])), include_groups=False)
    games = sorted(teams.index.tolist())
    parent = {game: game for game in games}

    def root(game: Any) -> Any:
        while parent[game] != game:
            game = parent[game]
        return game

    for first in games:
        for second in games:
            if first < second and teams[first] & teams[second]:
                parent[root(second)] = root(first)
    return {game: str(root(game)) for game in games}


def sensitivity_entry(name: str, description: str, result: Mapping[str, Any]) -> dict[str, Any]:
    keep = ("per_second", "per_tenth", "wild", "webb_p", "cv3", "pairs", "held_out", "rows", "catches", "quantity", "disagreement")
    entry = {key: value for key, value in result.items() if key in keep}
    if "pairs" in entry:
        entry["pairs"] = {key: value for key, value in entry["pairs"].items() if key != "resamples"}
    return {"name": name, "description": description, **entry}


def e1_on(pop: Population, tools: Machinery, second_cell: str | None = None) -> dict[str, Any]:
    gram = gram_for(pop.frame, ["T", *pop.controls, "y"], second_cell)
    result = summarise(gram, main_spec(pop.controls), tools)
    result["catches"] = int(len(pop.frame))
    return result


def sensitivities_section(data: HesitationData, pop: Population, primary: Mapping[str, Any], tools: Machinery) -> list[dict[str, Any]]:
    entries = []
    positive = population(data, positive_only=True)
    entries.append(sensitivity_entry("1", "T > 0 only (at-risk catches)", e1_on(positive, tools)))
    full = population(data, support=False)
    linear = e1_on(full, tools)
    linear["spline"] = dose_response_section(full, tools, None)["spline"]
    entries.append({**sensitivity_entry("2", "all T (no support limit) with the spline", linear), "spline": linear["spline"]})
    for definition in ("release", "action"):
        entries.append(
            sensitivity_entry("3", f"{definition} definition of decision time", e1_on(population(data, definition=definition), tools))
        )
    entries.append(sensitivity_entry("4", "chance horizon", e1_on(population(data, horizon="chance"), tools)))
    two_way = e1_on(pop, tools, second_cell="defender_cell")
    two_way["missing_defender"] = int(pop.frame["defenderId"].isna().sum())
    entries.append(
        {
            **sensitivity_entry("5", "defender x game cells added (two-way demeaning)", two_way),
            "missing_defender": two_way["missing_defender"],
        }
    )
    entries.append(
        sensitivity_entry(
            "6", "E2 with the B_rec receiver kinematics at s", landmark_section(data, pop, tools, data.horizon_row, receiver=True)
        )
    )
    entries.append(
        sensitivity_entry(
            "7", "E2 with every at-risk row up to the last observed row instead of row 29", landmark_section(data, pop, tools, None)
        )
    )
    entries.append(
        sensitivity_entry(
            "7b",
            "E2 with every at-risk row up to the last observed row, all T (no support limit)",
            landmark_section(data, population(data, support=False), tools, None),
        )
    )
    entries.append(
        {
            "name": "8",
            "description": "leave-one-game-out estimates of beta_1 (per second)",
            "estimates_per_second": primary["leave_one_game_out_estimates_per_second"],
        }
    )
    entries.append(
        sensitivity_entry("9", "excluding possessions with a single catch", e1_on(population(data, drop_single_possessions=True), tools))
    )
    entries.append(sensitivity_entry("10", "shot-clock-missing catches excluded", e1_on(population(data, drop_clock_missing=True), tools)))
    entries.append({"name": "11", "description": "E3 with scenario G instead of L", "see": "modelled_outcome.scenarios.gap_only"})
    entries.append({"name": "12", "description": "E3 with the DV-e closeout-origin band", "see": "modelled_outcome.scenarios.*.bands"})
    censored = population(data, include_censored=True)
    entry = sensitivity_entry("13", "censored catches included with T = censoring time (support applied)", e1_on(censored, tools))
    entries.append({**entry, "censored_in_support": censored.description["censored_included"]})
    entries.append(
        sensitivity_entry(
            "14",
            "landmark target-trial contrast (decided in this row vs still undecided)",
            target_trial_section(data, pop, tools, data.horizon_row),
        )
    )
    components = team_components(pop.frame)
    merged = gram_for(pop.frame, ["T", *pop.controls, "y"]).merged({game: components[game] for game in components})
    merged_result = summarise(merged, main_spec(pop.controls), tools, with_pairs=False, with_logo=False)
    entries.append(
        {
            **sensitivity_entry("15", "clusters merged by shared team (connected components of games)", merged_result),
            "components": {str(game): label for game, label in components.items()},
        }
    )
    return entries


def modelled_outcome_section(
    data: HesitationData, pop: Population, tools: Machinery, step6: hesitation_value.Step6Inputs, curves: hesitation_value.ShotCurves
) -> dict[str, Any]:
    reference = data.catches[MAIN_DEFINITION]
    games = sorted(pop.frame["gameId"].unique().tolist())
    scenarios: dict[str, Any] = {}
    counts: dict[str, Any] = {}
    for scenario in hesitation_value.SCENARIOS:
        scenarios[scenario] = {"bands": {}}
        for band in hesitation_value.BANDS:
            values = hesitation_value.option_values(pop.frame, reference, step6, data.closeout, scenario, band, games, tools.index, curves)
            counts = values.counts
            frame = pop.frame.assign(y=values.point)[values.covered].reset_index(drop=True)
            gram = gram_for(frame, ["T", *pop.controls, "y"])
            result = summarise(gram, main_spec(pop.controls), tools, with_pairs=False)
            replicate = replicate_betas(frame, pop.controls, values.replicates[values.covered], tools.index)
            result["pairs"] = {
                "interval_per_second": percentile_interval(replicate),
                "interval_per_tenth": [per_tenth(value) for value in percentile_interval(replicate)],
                "replicate_median_per_second": float(np.nanmedian(replicate)) if np.isfinite(replicate).any() else None,
                "replicate_center_label": (
                    "the point uses held-out-game constants (free throws, DB0, OT0, PV0, c, label model); the replicates use the "
                    "full-data or resampled values, so the interval need not be centred on the point"
                ),
                "propagation": (
                    "PV0, c, theta draws, rho draws, DB0, OT0, and for threes the label-model draw (pi_g, delta_g), Delta_three and "
                    "p_con at replicate b (design §9.3)"
                ),
            }
            result["catches"] = int(len(frame))
            scenarios[scenario]["bands"][band] = result
            scenarios[scenario]["constants"] = values.constants
    label = None if step6.evidence == "confirmed" else "the value of space was not confirmed in step 6"
    return {
        "scenarios": scenarios,
        "main_scenario": hesitation_value.MAIN_SCENARIO,
        "counts": counts,
        "step6_evidence": step6.evidence,
        "step6_label": label,
        "headline": False,
        "label": "a sensitivity and a mechanism, never a headline; blind to losses inside the pass, drive and dribble options (Flag 3)",
    }


def replicate_betas(frame: pd.DataFrame, controls: Sequence[str], replicates: np.ndarray, index: np.ndarray) -> np.ndarray:
    gram = gram_for(frame.assign(y=0.0), ["T", *controls, "y"])
    where = hesitation_models.indices(gram, main_spec(controls))
    cells = frame["cell"].to_numpy()
    x = hesitation_models.within(frame[["T", *controls]].to_numpy(dtype=float), cells)
    y = hesitation_models.within(replicates, cells)
    games = frame["gameId"].to_numpy()
    betas = np.full(len(index), np.nan)
    per_game_xy = np.stack([x[games == game].T @ y[games == game] for game in gram.clusters])
    weights = gram.weights(index)
    matrices, rows, absorbed = gram.totals(weights)
    regressors = where.regressors
    for replicate in range(len(index)):
        xy = weights[replicate] @ per_game_xy[:, :, replicate]
        coef = hesitation_models.solve(hesitation_models.sub(matrices[replicate], regressors, regressors), xy)
        betas[replicate] = coef[0]
    return betas


def mechanism_section(
    data: HesitationData,
    pop: Population,
    tools: Machinery,
    step6: hesitation_value.Step6Inputs,
    curves: hesitation_value.ShotCurves,
    immortal: pd.DataFrame | None,
) -> dict[str, Any]:
    rows = data.rows[MAIN_DEFINITION]
    at_risk = rows[rows["episode_id"].isin(pop.frame["episode_id"])].merge(pop.frame[["episode_id", "gameId"]], on="episode_id")
    pairs = hesitation_value.consecutive_pairs(at_risk, data.horizon_row)
    shots = set(pop.frame.loc[pop.frame["decision"].eq(hesitation_value.SHOOT), "episode_id"].astype(str))
    games = sorted(pop.frame["gameId"].unique().tolist())
    result = hesitation_value.option_decay(pairs, shots, curves, games, tools.index)
    result["immortal_cohort"] = (
        hesitation_value.immortal_decay(immortal, curves) if immortal is not None else {"status": "not run: no step 4 draws file given"}
    )
    result["step6_evidence"] = step6.evidence
    result["step6_label"] = None if step6.evidence == "confirmed" else "the value of space was not confirmed in step 6"
    return result


def immortal_curves(path: Path, data: HesitationData, pop: Population) -> pd.DataFrame:
    from advantage_race.closing_model import context_curves
    from advantage_race.closing_report import OPENNESS_QUANTILES, read_posterior_draws

    draws = read_posterior_draws(path)
    fit = draws.fit
    grid = data.step_s * np.arange(data.horizon_row + 1)
    at_risk = pop.frame[pop.frame["T"] > 0]
    first_gap = np.expm1(at_risk["log1p_first_gap"].to_numpy(dtype=float))
    rows_hoop = data.rows[MAIN_DEFINITION].groupby("receiver_region")["receiver_hoop_distance"].median()
    records = []
    for level, zone in enumerate(fit.levels["zone"]):
        weight = int((at_risk["zone"] == zone).sum())
        for quantile in OPENNESS_QUANTILES:
            openness = float((np.quantile(first_gap, quantile) - fit.priors.gap_center) / fit.priors.gap_scale)
            curves, _ = context_curves(fit, {"zone": level}, openness, grid)
            mean = np.asarray(curves).mean(axis=0)
            record = {
                "zone": zone,
                "openness_quantile": quantile,
                "weight": weight / len(OPENNESS_QUANTILES),
                "hoop_distance": rows_hoop.get(zone, np.nan),
            }
            record.update({f"gap_{index:02d}": float(value) for index, value in enumerate(mean)})
            records.append(record)
    return pd.DataFrame(records)


def estimand_section(pop: Population, data: HesitationData) -> dict[str, Any]:
    full = data.catches[MAIN_DEFINITION]
    kept = full[~full["censored"].astype(bool)]
    return {
        "text": (
            "beta_1 = the coefficient of T in the linear projection of the possession's points on T and the at-catch covariates within "
            "receiver x game cells, reported per tenth of a second; an association adjusted for observed confounders"
        ),
        "population": pop.description,
        "not_censored_with_t": int(len(kept)),
        "censored_excluded": int(full["censored"].astype(bool).sum()),
        "excluded_tail": int((kept["T"].to_numpy(dtype=float) > data.support_s + SUPPORT_TOLERANCE_S).sum()),
        "decision_definition": MAIN_DEFINITION,
        "horizon": MAIN_HORIZON,
        "step_s": data.step_s,
        "horizon_row": data.horizon_row,
        "causal": False,
    }


def write_section(directory: Path, name: str, payload: Any) -> None:
    write_text_atomic(directory / f"{name}.json", json.dumps(jsonable(payload)))


def checkpoint_key(pop: Population, data: HesitationData, config: HesitationConfig) -> str:
    frame = pop.frame[["episode_id", "T", "y", "cell", "gameId"]]
    payload = {
        "version": VERSION,
        "code": hashlib.sha256(b"".join(path.read_bytes() for path in checkpoint_files())).hexdigest(),
        "frame": hashlib.sha256(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes()).hexdigest(),
        "rows": hashlib.sha256(
            pd.util.hash_pandas_object(data.rows[MAIN_DEFINITION][["episode_id", "row", "gap"]], index=False).to_numpy().tobytes()
        ).hexdigest(),
        "seed": config.seed,
        "resamples": config.bootstrap_resamples,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def hesitation(
    data: HesitationData,
    config: HesitationConfig,
    outputs: Path,
    log: Callable[[str], None],
    step6_loader: Callable[[Path, bool, int], hesitation_value.Step6Inputs] = hesitation_value.load_step6,
    curves: Callable[[hesitation_value.Step6Inputs], hesitation_value.ShotCurves] = hesitation_value.step6_shot_functions,
) -> dict[str, Any]:
    outputs.mkdir(parents=True, exist_ok=True)
    pop = population(data)
    tools = machinery(config.seed, pop.frame["gameId"].nunique(), config)
    summary: dict[str, Any] = {"synthetic": None if data.synthetic is None else f"synthetic-{data.synthetic}", "version": VERSION}
    if data.synthetic is not None:
        summary["mark"] = SYNTHETIC_MARK

    def done(name: str, payload: Any) -> None:
        summary[name] = payload
        write_section(outputs, name, {**payload, "synthetic": summary["synthetic"]} if isinstance(payload, Mapping) else payload)
        log(f"section {name} written")

    done("estimand", estimand_section(pop, data))
    context = simulation_context(data, pop, config.seed, tools.index, tools.patterns)
    checkpoints = outputs / "checkpoints" / checkpoint_key(pop, data, config)
    records = run_simulations(context, config.simulation_seeds, config.workers, checkpoints, log)
    done("simulation", {**simulation_summary(records, config.simulation_seeds), "kappa_unit_per_s": context.kappa_unit})
    primary, gram = primary_section(pop, tools)
    confounding = confounding_section(pop, gram, tools)
    simulation = summary["simulation"]
    evidence = classify(
        simulation["calibration"]["wild_rejections"],
        simulation["calibration"]["threshold"],
        primary["wild"]["interval_per_second"],
        primary["held_out"]["sum"],
    )
    numbers = sentence_numbers(primary, confounding, simulation)
    primary.update(
        {
            "evidence": evidence,
            "sentence": primary_sentence(evidence, numbers, primary),
            "headline": headline(evidence, primary["per_tenth"]),
            "causal": False,
            "classifying_test": "wild cluster bootstrap-t, null imposed, Rademacher, all 2^G patterns (design §8.2)",
            "held_out_condition": "sum of held-out log-score differences > 0 (design §8.1); step 5 rule printed, not classifying",
        }
    )
    done("primary", primary)
    done("dose_response", dose_response_section(pop, tools, data.support_s))
    confounding["sentence"] = sensitivity_sentence(confounding)
    done("sensitivity_confounding", confounding)
    landmark = landmark_section(data, pop, tools, data.horizon_row)
    landmark["power"] = {key: value for key, value in simulation["designs"].items() if key.startswith("e2|")}
    done("landmark", landmark)
    step6_status: dict[str, Any] = {}
    step6 = None
    directory = config.step6_dir
    if directory is None or not directory.is_dir():
        step6_status = {"status": "not run", "reason": f"no step 6 outputs directory ({directory})"}
        if config.step6_required:
            step6_status["status"] = "failed"
    else:
        try:
            step6 = step6_loader(directory, data.synthetic is not None, config.bootstrap_resamples)
        except hesitation_value.Step6SchemaError as error:
            step6_status = {"status": "failed", "missing": error.missing}
    if step6 is None:
        done("modelled_outcome", step6_status)
        done("mechanism", step6_status)
    else:
        shot_curves = curves(step6)
        done("modelled_outcome", modelled_outcome_section(data, pop, tools, step6, shot_curves))
        immortal = None if config.closing_draws is None else immortal_curves(config.closing_draws, data, pop)
        done("mechanism", mechanism_section(data, pop, tools, step6, shot_curves, immortal))
    done("sensitivities", {"entries": sensitivities_section(data, pop, primary, tools)})
    done(
        "inputs",
        {
            "code": code_digest(),
            "seed": config.seed,
            "own_seed_stream": {"entropy": [config.seed, OWN_ENTROPY], "streams": list(OWN_STREAMS)},
            "game_resamples": "step 6's: SeedSequence(seed) child (1,) = value_report.streams(seed).games, integers(0, G, (B, G))",
            "step6_pairing_checks": (
                "every step 6 file carries the same synthetic marker as this run and every resampled quantity has B values; "
                "step 6 outputs do not record their seed, so the seed match is not checked: run both steps with the same --seed"
            ),
            "preregistered_settings": config.preregistered,
            "config": {key: str(value) if isinstance(value, Path) else value for key, value in asdict(config).items()},
            "step6": {
                "directory": None if step6 is None else str(step6.directory),
                "hashes": {} if step6 is None else dict(step6.hashes),
                "keys_read": {name: list(keys) for name, keys in hesitation_value.STEP6_REQUIRED.items()},
                "paths_read": [".".join(path) for path in hesitation_value.STEP6_EXTRA_PATHS],
            },
            "closing_draws": None if config.closing_draws is None else str(config.closing_draws),
            "step5": {"definitions": dict(hesitation_data.DEFINITIONS), "horizon_row": data.horizon_row, "step_s": data.step_s},
        },
    )
    write_text_atomic(outputs / OUTPUT_FILE, json.dumps(jsonable(summary)))
    summary["status"] = {"step6": step6_status.get("status", "ok")}
    return summary
