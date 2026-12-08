from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from advantage_race.race_map import MAX_NEWTON_STEPS
from advantage_race.value_label import THREE_POINTS
from advantage_race.value_numeric import NUMERICAL_TOLERANCE, expit, logit

MAPPING_COLUMNS = ("gap", "contested", "gameId", "box")
FORBIDDEN_COLUMNS = ("outcome", "fouled")
SUPPORT_QUANTILES = (0.05, 0.95)
CURVE_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
LABEL_SUFFICIENT = "label_sufficient"
GAP_ONLY = "gap_only"
SCENARIOS = (LABEL_SUFFICIENT, GAP_ONLY)
ASSUMPTIONS = {
    LABEL_SUFFICIENT: "given the label, the gap carries no further information about the outcome",
    GAP_ONLY: "at a fixed gap the label has no association with the outcome",
}
CHANG_EFG_GRADIENT_PER_FOOT = {"three": 0.032, "two": 0.020}
EFG_PER_FG = {"three": 1.5, "two": 1.0}
CHANG_RANGE_MIDPOINT_FT = {"three": 5.0, "two": 4.0}
HALF = 0.5


@dataclass(frozen=True)
class GapMapping:
    delta: float
    intercept: float
    slope: float
    mean_contested: float
    mean_uncontested: float
    support: tuple[float, float]
    n: int
    n_contested: int
    converged: bool


def logistic_fit(design: np.ndarray, outcome: np.ndarray, offset: np.ndarray | None = None) -> tuple[np.ndarray, bool]:
    beta = np.zeros(design.shape[1])
    shift = np.zeros(len(outcome)) if offset is None else offset
    for _ in range(MAX_NEWTON_STEPS):
        probability = expit(design @ beta + shift)
        hessian = design.T @ (design * (probability * (1 - probability))[:, None])
        try:
            step = np.linalg.solve(hessian, design.T @ (outcome - probability))
        except np.linalg.LinAlgError:
            return beta, False
        beta = beta + step
        if np.all(np.abs(step) < NUMERICAL_TOLERANCE):
            return beta, True
    return beta, False


def mapping_frame(shots: pd.DataFrame, gap_column: str, subset: pd.Series | None = None) -> pd.DataFrame:
    keep = shots["three"].astype(bool) & shots["box"].astype(bool) & shots["contested"].notna() & shots[gap_column].notna()
    if subset is not None:
        keep &= subset.astype(bool)
    part = shots[keep]
    return pd.DataFrame(
        {
            "gap": part[gap_column].to_numpy(dtype=float),
            "contested": part["contested"].astype(bool).to_numpy(),
            "gameId": part["gameId"].to_numpy(),
            "box": part["box"].astype(bool).to_numpy(),
        },
        index=part.index,
    )


def fit_mapping(frame: pd.DataFrame) -> GapMapping:
    if any(name in frame.columns for name in FORBIDDEN_COLUMNS):
        raise ValueError("the mapping frame must hold no outcome or foul column")
    part = frame[frame["box"].astype(bool)]
    x = np.log1p(part["gap"].to_numpy(dtype=float))
    contested = part["contested"].to_numpy(dtype=bool)
    beta, converged = logistic_fit(np.column_stack([np.ones(len(x)), x]), contested.astype(float))
    mean_contested = float(x[contested].mean()) if contested.any() else float("nan")
    mean_uncontested = float(x[~contested].mean()) if (~contested).any() else float("nan")
    low, high = np.quantile(part["gap"].to_numpy(dtype=float), SUPPORT_QUANTILES)
    return GapMapping(
        delta=mean_uncontested - mean_contested,
        intercept=float(beta[0]),
        slope=float(beta[1]),
        mean_contested=mean_contested,
        mean_uncontested=mean_uncontested,
        support=(float(low), float(high)),
        n=int(len(part)),
        n_contested=int(contested.sum()),
        converged=bool(converged and contested.any() and (~contested).any()),
    )


def contested_probability(mapping: GapMapping, x: np.ndarray) -> np.ndarray:
    return expit(mapping.intercept + mapping.slope * np.asarray(x, dtype=float))


def label_slope(mapping: GapMapping, x: np.ndarray) -> np.ndarray:
    probability = contested_probability(mapping, x)
    return -mapping.slope * probability * (1 - probability)


def working_model_condition(mapping: GapMapping, x: np.ndarray) -> dict[str, float]:
    values = mapping.delta * label_slope(mapping, x)
    return {"mean": float(values.mean()), "max": float(values.max())}


def continuation_factor(rho: tuple[float, float] | None) -> float:
    return 1.0 if rho is None else (THREE_POINTS - rho[0] + rho[1]) / THREE_POINTS


def scenario_curve(
    scenario: str, mapping: GapMapping, delta_three: float, p_con: float, gaps: np.ndarray, rho: tuple[float, float] | None
) -> dict[str, Any]:
    gap = np.asarray(gaps, dtype=float)
    x = np.log1p(gap)
    p_unc = float(expit(logit(p_con) + delta_three))
    if scenario == LABEL_SUFFICIENT:
        probability = p_unc - (p_unc - p_con) * contested_probability(mapping, x)
        slope = THREE_POINTS * (p_unc - p_con) * label_slope(mapping, x) / (1 + gap)
    elif scenario == GAP_ONLY:
        secant = delta_three / mapping.delta
        probability = expit(logit(p_con) + secant * (x - mapping.mean_contested))
        slope = THREE_POINTS * probability * (1 - probability) * secant / (1 + gap)
    else:
        raise ValueError(f"unknown scenario {scenario}")
    value = THREE_POINTS * probability
    continuation = 0.0 if rho is None else (1 - probability) * rho[0] + probability * rho[1]
    return {
        "scenario": scenario,
        "assumption": ASSUMPTIONS[scenario],
        "bound": False,
        "gap_ft": gap,
        "probability": probability,
        "value_fg": value,
        "slope_fg": slope,
        "value_h_fg": value + continuation,
        "slope_h_fg": slope * continuation_factor(rho),
    }


def reference_slopes(made_share_three: float, made_share_two: float) -> dict[str, dict[str, float]]:
    result = {}
    for name, share in (("three", made_share_three), ("two", made_share_two)):
        per_foot = CHANG_EFG_GRADIENT_PER_FOOT[name] / EFG_PER_FG[name] / (share * (1 - share))
        result[name] = {"per_foot": per_foot, "per_log_unit": per_foot * (1 + CHANG_RANGE_MIDPOINT_FT[name])}
    return result


def reference_contrast(reference: Mapping[str, Mapping[str, float]], mapping: GapMapping) -> float:
    return reference["three"]["per_log_unit"] * mapping.delta


def pool_adjacent_violators(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    blocks: list[list[float]] = []
    for value, weight in zip(values, weights, strict=True):
        blocks.append([float(value), float(weight), 1.0])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            last = blocks.pop()
            previous = blocks.pop()
            weight_sum = previous[1] + last[1]
            blocks.append([(previous[0] * previous[1] + last[0] * last[1]) / weight_sum, weight_sum, previous[2] + last[2]])
    return np.concatenate([np.full(int(count), value) for value, _, count in blocks])


def isotonic_label_model(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    part = frame[frame["box"].astype(bool)].sort_values("gap", kind="stable")
    x = np.log1p(part["gap"].to_numpy(dtype=float))
    fitted = pool_adjacent_violators(part["contested"].to_numpy(dtype=float), np.ones(len(part)))
    return {"x": x, "probability": fitted}


def isotonic_probability(isotonic: Mapping[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    position = np.clip(np.searchsorted(isotonic["x"], np.asarray(x, dtype=float), side="right") - 1, 0, len(isotonic["x"]) - 1)
    return isotonic["probability"][position]


def secant_slopes(frame: pd.DataFrame, mapping: GapMapping, isotonic: Mapping[str, np.ndarray]) -> dict[str, float]:
    ends = np.log1p(np.array(mapping.support))
    width = float(ends[1] - ends[0])
    logistic = contested_probability(mapping, ends)
    step = isotonic_probability(isotonic, ends)
    return {"isotonic": float((step[1] - step[0]) / width), "logistic": float((logistic[1] - logistic[0]) / width)}


def resample_frame(frame: pd.DataFrame, games: Sequence[object]) -> pd.DataFrame:
    by_game = {game: part for game, part in frame.groupby("gameId")}
    parts = [by_game[game] for game in games if game in by_game]
    return pd.concat(parts) if parts else frame.iloc[:0]


def mapping_row(mapping: GapMapping, x: np.ndarray) -> dict[str, float]:
    row = {name: value for name, value in asdict(mapping).items() if name != "support"}
    condition = working_model_condition(mapping, x)
    return {
        **row,
        "support_low": mapping.support[0],
        "support_high": mapping.support[1],
        "condition_mean": condition["mean"],
        "condition_max": condition["max"],
    }


def bootstrap_mapping(frame: pd.DataFrame, game_resamples: np.ndarray) -> pd.DataFrame:
    rows = []
    for games in game_resamples:
        sample = resample_frame(frame, list(games))
        rows.append(mapping_row(fit_mapping(sample), np.log1p(sample["gap"].to_numpy(dtype=float))))
    return pd.DataFrame(rows)


def mapping_from_row(row: Mapping[str, float]) -> GapMapping:
    return GapMapping(
        delta=float(row["delta"]),
        intercept=float(row["intercept"]),
        slope=float(row["slope"]),
        mean_contested=float(row["mean_contested"]),
        mean_uncontested=float(row["mean_uncontested"]),
        support=(float(row["support_low"]), float(row["support_high"])),
        n=int(row["n"]),
        n_contested=int(row["n_contested"]),
        converged=bool(row["converged"]),
    )


def leave_one_game_out(frame: pd.DataFrame) -> dict[int, GapMapping]:
    return {int(game): fit_mapping(frame[frame["gameId"] != game]) for game in np.sort(frame["gameId"].unique())}


def curve_gaps(frame: pd.DataFrame) -> np.ndarray:
    return np.quantile(frame["gap"].to_numpy(dtype=float), CURVE_QUANTILES)


def score_curve(probability: np.ndarray, made: np.ndarray) -> dict[str, float]:
    outcome = np.asarray(made, dtype=float)
    score = logit(np.asarray(probability, dtype=float))
    slope, slope_converged = logistic_fit(np.column_stack([np.ones(len(score)), score]), outcome)
    intercept, intercept_converged = logistic_fit(np.ones((len(score), 1)), outcome, score)
    return {
        "n": int(len(outcome)),
        "log_score": float(np.where(outcome > 0, np.log(probability), np.log1p(-np.asarray(probability))).sum()),
        "calibration_intercept": float(intercept[0]),
        "calibration_slope": float(slope[1]),
        "converged": bool(slope_converged and intercept_converged),
    }


def working_model_estimates(phi: float, delta_three: float, mapping: GapMapping, x: np.ndarray) -> dict[str, Any]:
    psi = phi * mapping.delta - delta_three
    return {"psi": float(psi), "predictive_slope": (phi + (-psi) * label_slope(mapping, x)).tolist()}
