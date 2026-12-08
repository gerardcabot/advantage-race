from __future__ import annotations

import hashlib
import importlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

THREE_POINTS = 3.0
MOMENT = "gather"
HORIZON = "possession"
SCENARIOS = ("label_sufficient", "gap_only")
MAIN_SCENARIO = "label_sufficient"
DRIVE_VERSION = "rebuild"
BANDS = ("unadjusted", "low", "high")
CONSTANT_DECISIONS = {"dribble": "DB0", "other": "OT0"}
SHOOT, PASS, DRIVE = "shoot", "pass", "drive"
MAPPING_FIELDS = (
    "delta",
    "intercept",
    "slope",
    "mean_contested",
    "mean_uncontested",
    "support_low",
    "support_high",
    "n",
    "n_contested",
    "converged",
)
STEP6_REQUIRED = {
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
    "verdicts": ("label", "tracking", "drive", "pass", "consistency", "distillation_label"),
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
    "leave_one_game_out": ("pass_value", "drive_continuation", "shot_continuation", "free_throws", "label_model", "origin_differences"),
    "shot_continuation": ("cells", "draws", "pooled_constant", "fouled_split", "factor", "rho_made_interval", "horizon"),
}
STEP6_EXTRA_PATHS = (
    ("shot_predictions", "episode_id"),
    ("shot_predictions", "gameId"),
    ("shot_predictions", "three"),
    ("shot_predictions", "p_made"),
    ("shot_predictions", f"{MOMENT}_gap"),
    *(("shot_predictions", f"{scenario}_{MOMENT}_{column}") for scenario in SCENARIOS for column in ("v_fg", "v_h_fg")),
    ("pass_value", f"pv0_{HORIZON}", "estimate"),
    ("pass_value", f"pv0_{HORIZON}", "resamples"),
    ("pass_value", f"pv0_{HORIZON}", "leave_one_game_out"),
    ("drive_value", "theta_draws_file", HORIZON),
    *(("drive_value", "continuation", DRIVE_VERSION, HORIZON, key) for key in ("estimate", "resamples", "leave_one_game_out")),
    ("drive_value", "players", HORIZON, "players"),
    ("drive_value", "players", HORIZON, "average_player", "theta", "mean"),
    ("drive_value", "origin_differences", HORIZON, "closeout_origin", f"{HORIZON}_points", "interval"),
    ("scenario_curves", "free_throw_constant", MOMENT, "value"),
    ("scenario_curves", "free_throw_constant", MOMENT, "leave_one_game_out"),
    ("scenario_curves", "label_model", MOMENT, "mapping"),
    *(("scenario_curves", "label_model", MOMENT, "draws", name) for name in MAPPING_FIELDS),
    *(("label_value", "bootstrap", name) for name in ("delta", "p_con")),
    *(("shot_continuation", "draws", name) for name in ("three_miss", "three_made", "two_miss", "two_made")),
    ("shot_continuation", "cells", "three", "miss", "rho"),
    ("shot_continuation", "cells", "three", "made", "rho"),
    ("label_value", "conditional_ml", "delta"),
    ("label_value", "p_con"),
)
THETA_ARRAYS = ("players", "theta", "average_theta")
RESAMPLED_PATHS = (
    ("pass_value", f"pv0_{HORIZON}", "resamples"),
    ("drive_value", "continuation", DRIVE_VERSION, HORIZON, "resamples"),
    *(("shot_continuation", "draws", name) for name in ("three_miss", "three_made", "two_miss", "two_made")),
    *(("scenario_curves", "label_model", MOMENT, "draws", name) for name in MAPPING_FIELDS),
    *(("label_value", "bootstrap", name) for name in ("delta", "p_con")),
)


def run_mismatches(files: Mapping[str, Mapping[str, Any]], synthetic: bool, resamples: int) -> list[str]:
    found = []
    for name, payload in files.items():
        marker = payload.get("synthetic")
        if bool(marker) != synthetic:
            found.append(f"{name}.synthetic: {marker}, expected {'a synthetic' if synthetic else 'a real'} run")
    for path in RESAMPLED_PATHS:
        count = len(nested(files, path))
        if count != resamples:
            found.append(f"{'.'.join(path)}: {count} values, expected {resamples}")
    return found


class Step6SchemaError(ValueError):
    def __init__(self, missing: Sequence[str]) -> None:
        self.missing = list(missing)
        super().__init__("step 6 outputs are missing or do not match this run: " + ", ".join(self.missing))


def nested(container: Any, path: Sequence[str]) -> Any:
    current = container
    for key in path:
        if not isinstance(current, Mapping) or key not in current:
            raise KeyError(".".join(path))
        current = current[key]
    return current


def has_path(container: Any, path: Sequence[str]) -> bool:
    try:
        nested(container, path)
    except KeyError:
        return False
    return True


@dataclass(frozen=True)
class Step6Inputs:
    files: Mapping[str, Mapping[str, Any]]
    theta: Mapping[str, np.ndarray]
    hashes: Mapping[str, str]
    directory: Path

    @property
    def evidence(self) -> str | None:
        return self.files["label_value"].get("evidence")


def load_step6(directory: Path, synthetic: bool, resamples: int) -> Step6Inputs:
    missing: list[str] = []
    files: dict[str, Mapping[str, Any]] = {}
    hashes: dict[str, str] = {}
    for name in STEP6_REQUIRED:
        path = directory / f"{name}.json"
        if not path.is_file():
            missing.append(f"{name}.json")
            continue
        raw = path.read_bytes()
        hashes[path.name] = hashlib.sha256(raw).hexdigest()
        files[name] = json.loads(raw)
    for name, keys in STEP6_REQUIRED.items():
        if name in files:
            missing.extend(f"{name}.{key}" for key in keys if key not in files[name])
    missing.extend(".".join(path) for path in STEP6_EXTRA_PATHS if path[0] in files and not has_path(files, path))
    theta: dict[str, np.ndarray] = {}
    if not missing:
        missing.extend(run_mismatches(files, synthetic, resamples))
    if not missing:
        path = directory / str(files["drive_value"]["theta_draws_file"][HORIZON])
        if not path.is_file():
            missing.append(path.name)
        else:
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path, allow_pickle=False) as stored:
                missing.extend(f"{path.name}:{name}" for name in THETA_ARRAYS if name not in stored.files)
                theta = {name: stored[name] for name in THETA_ARRAYS if name in stored.files}
    if missing:
        raise Step6SchemaError(missing)
    return Step6Inputs(files, theta, hashes, directory)


def by_game(mapping: Mapping[Any, Any], game: Any) -> float:
    for key in (game, str(game)):
        if key in mapping:
            return float(mapping[key])
    try:
        return float(mapping[int(game)])
    except (KeyError, ValueError):
        raise KeyError(f"no leave-one-game-out value for game {game}") from None


def interval_ends(value: Any) -> tuple[float, float]:
    if isinstance(value, Mapping):
        return float(value["low"]), float(value["high"])
    low, high = value
    return float(low), float(high)


def shot_table(step6: Step6Inputs) -> pd.DataFrame:
    table = pd.DataFrame(step6.files["shot_predictions"])
    table = table[table["episode_id"].notna()].copy()
    table["episode_id"] = table["episode_id"].astype(str)
    return table.drop_duplicates("episode_id").set_index("episode_id")


def constant_reference(reference: pd.DataFrame, decision: str) -> pd.DataFrame:
    chosen = reference[reference["decision"].eq(decision) & ~reference["censored"].astype(bool)]
    return chosen[["gameId", "y_possession"]]


def game_sums(values: pd.DataFrame, games: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
    grouped = values.groupby("gameId")["y_possession"]
    totals = grouped.sum().reindex(games).fillna(0.0).to_numpy(dtype=float)
    counts = grouped.size().reindex(games).fillna(0.0).to_numpy(dtype=float)
    return totals, counts


def decision_constants(reference: pd.DataFrame, games: Sequence[Any], index: np.ndarray | None) -> dict[str, dict[str, Any]]:
    result = {}
    for decision, name in CONSTANT_DECISIONS.items():
        totals, counts = game_sums(constant_reference(reference, decision), games)
        with np.errstate(divide="ignore", invalid="ignore"):
            left = (totals.sum() - totals) / (counts.sum() - counts)
            resampled = None if index is None else totals[index].sum(axis=1) / counts[index].sum(axis=1)
        result[decision] = {
            "name": name,
            "estimate": float(totals.sum() / counts.sum()) if counts.sum() else float("nan"),
            "catches": int(counts.sum()),
            "leave_one_game_out": {str(game): float(value) for game, value in zip(games, left, strict=True)},
            "resamples": resampled,
        }
    return result


def drive_theta(step6: Step6Inputs) -> tuple[dict[int, float], float]:
    table = step6.files["drive_value"]["players"][HORIZON]
    players = {int(row["player_id"]): float(row["theta"]["mean"]) for row in table["players"]}
    return players, float(table["average_player"]["theta"]["mean"])


RHO_NAMES = ("three_miss", "three_made", "two_miss", "two_made")


def rho_replicates(step6: Step6Inputs) -> dict[str, np.ndarray]:
    draws = step6.files["shot_continuation"]["draws"]
    return {name: np.nan_to_num(np.array([np.nan if value is None else value for value in draws[name]], dtype=float)) for name in RHO_NAMES}


ThreeValue = Callable[[np.ndarray, str, int | None], np.ndarray]
TwoValue = Callable[[np.ndarray, np.ndarray, int | None], np.ndarray]


@dataclass(frozen=True)
class ShotCurves:
    three: ThreeValue
    two: TwoValue


@dataclass(frozen=True)
class OptionValues:
    point: np.ndarray
    replicates: np.ndarray | None
    covered: np.ndarray
    counts: dict[str, int]
    constants: dict[str, dict[str, Any]]


def option_values(
    catches: pd.DataFrame,
    reference: pd.DataFrame,
    step6: Step6Inputs,
    closeout: Mapping[str, bool],
    scenario: str,
    band: str,
    games: Sequence[Any],
    index: np.ndarray | None,
    curves: ShotCurves,
) -> OptionValues:
    n = len(catches)
    decision = catches["decision"].astype(str).to_numpy()
    game = catches["gameId"].to_numpy()
    episode = catches["episode_id"].astype(str).to_numpy()
    point = np.full(n, np.nan)
    replicates = None if index is None else np.full((n, len(index)), np.nan)
    constants = decision_constants(reference, games, index)
    for name, item in constants.items():
        chosen = decision == name
        point[chosen] = [by_game(item["leave_one_game_out"], value) for value in game[chosen]]
        if replicates is not None:
            replicates[chosen] = item["resamples"][None, :]
    passes = step6.files["pass_value"][f"pv0_{HORIZON}"]
    chosen = decision == PASS
    point[chosen] = [by_game(passes["leave_one_game_out"], value) for value in game[chosen]]
    if replicates is not None:
        replicates[chosen] = np.asarray(passes["resamples"], dtype=float)[None, :]
    continuation = step6.files["drive_value"]["continuation"][DRIVE_VERSION][HORIZON]
    players, average = drive_theta(step6)
    low, high = interval_ends(step6.files["drive_value"]["origin_differences"][HORIZON]["closeout_origin"][f"{HORIZON}_points"]["interval"])
    shift = {"unadjusted": 0.0, "low": low, "high": high}[band]
    chosen = np.flatnonzero(decision == DRIVE)
    receivers = catches["receiverId"].to_numpy()
    closeout_flags = np.array([bool(closeout.get(str(episode[row]), False)) for row in chosen], dtype=bool)
    theta_players = {int(player): column for column, player in enumerate(step6.theta["players"])}
    for position, row in enumerate(chosen):
        receiver = int(receivers[row])
        point[row] = (
            players.get(receiver, average) + by_game(continuation["leave_one_game_out"], game[row]) + shift * closeout_flags[position]
        )
        if replicates is not None:
            draws = len(step6.theta["theta"])
            rows = np.arange(len(index)) % draws
            theta = step6.theta["theta"][rows, theta_players[receiver]] if receiver in theta_players else step6.theta["average_theta"][rows]
            replicates[row] = theta + np.asarray(continuation["resamples"], dtype=float) + shift * closeout_flags[position]
    shots = shot_table(step6)
    free_throw = step6.files["scenario_curves"]["free_throw_constant"][MOMENT]
    chosen = np.flatnonzero(decision == SHOOT)
    rho = rho_replicates(step6)
    found = 0
    threes: list[tuple[int, float]] = []
    for row in chosen:
        if episode[row] not in shots.index:
            continue
        found += 1
        shot = shots.loc[episode[row]]
        if bool(shot["three"]):
            point[row] = float(shot[f"{scenario}_{MOMENT}_v_h_fg"]) + by_game(free_throw["leave_one_game_out"], game[row])
            threes.append((row, float(shot[f"{MOMENT}_gap"])))
        else:
            point[row] = float(shot["v_h"])
            if replicates is not None:
                probability = float(shot["p_made"])
                replicates[row] = float(shot["v_pts"]) + (1 - probability) * rho["two_miss"] + probability * rho["two_made"]
    if replicates is not None and threes:
        rows = np.array([row for row, _ in threes])
        gaps = np.array([gap for _, gap in threes])
        for replicate in range(len(index)):
            replicates[rows, replicate] = curves.three(gaps, scenario, replicate) + float(free_throw["value"])
    covered = np.isfinite(point)
    counts = {
        "catches": int(n),
        "with_value": int(covered.sum()),
        "shots_without_prediction": int(len(chosen) - found),
        "closeout_drives": int(closeout_flags.sum()),
        "drives": int(len(np.flatnonzero(decision == DRIVE))),
        "drives_league_theta": int(sum(int(receivers[row]) not in players for row in np.flatnonzero(decision == DRIVE))),
    }
    return OptionValues(
        point, replicates, covered, counts, {key: {k: v for k, v in item.items() if k != "resamples"} for key, item in constants.items()}
    )


def row_shot_type(region: Any) -> str | None:
    if not isinstance(region, str):
        return None
    if "three" in region or region == "far":
        return "three"
    if "two" in region or region in ("key", "ra"):
        return "two"
    return None


def consecutive_pairs(rows: pd.DataFrame, last_row: int) -> pd.DataFrame:
    ordered = rows[rows["row"].le(last_row)].sort_values(["episode_id", "row"]).reset_index(drop=True)
    following = ordered.groupby("episode_id").shift(-1)
    pairs = ordered.assign(
        next_gap=following["gap"],
        next_hoop=following["receiver_hoop_distance"],
        next_row=following["row"],
    )
    pairs = pairs[pairs["next_row"].eq(pairs["row"] + 1)].copy()
    pairs["shot_type"] = pairs["receiver_region"].map(row_shot_type)
    return pairs[pairs["shot_type"].notna() & np.isfinite(pairs["gap"]) & np.isfinite(pairs["next_gap"])].reset_index(drop=True)


def pair_decays(pairs: pd.DataFrame, curves: ShotCurves, replicate: int | None) -> pd.DataFrame:
    result = pairs[["episode_id", "gameId", "row", "shot_type"]].copy()
    three = pairs["shot_type"].eq("three").to_numpy()
    for scenario in SCENARIOS:
        values = np.full(len(pairs), np.nan)
        if three.any():
            values[three] = curves.three(pairs.loc[three, "next_gap"].to_numpy(dtype=float), scenario, replicate) - curves.three(
                pairs.loc[three, "gap"].to_numpy(dtype=float), scenario, replicate
            )
        result[f"three_{scenario}"] = values
    two = ~three
    values = np.full(len(pairs), np.nan)
    if two.any():
        values[two] = curves.two(
            pairs.loc[two, "next_gap"].to_numpy(dtype=float), pairs.loc[two, "next_hoop"].to_numpy(dtype=float), replicate
        ) - curves.two(
            pairs.loc[two, "gap"].to_numpy(dtype=float), pairs.loc[two, "receiver_hoop_distance"].to_numpy(dtype=float), replicate
        )
    result["two"] = values
    for scenario in SCENARIOS:
        result[f"shot_option_{scenario}"] = np.where(three, result[f"three_{scenario}"], result["two"])
    return result


def game_totals(values: np.ndarray, games: np.ndarray, order: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
    finite = np.isfinite(values)
    codes = pd.Index(order).get_indexer(games[finite])
    totals = np.bincount(codes, weights=values[finite], minlength=len(order))
    counts = np.bincount(codes, minlength=len(order)).astype(float)
    return totals, counts


def percentile_draws(draws: np.ndarray) -> list[float | None]:
    draws = draws[np.isfinite(draws)]
    return [float(value) for value in np.percentile(draws, [2.5, 97.5])] if len(draws) else [None, None]


def resampled_ratio(totals: np.ndarray, counts: np.ndarray, index: np.ndarray) -> np.ndarray:
    rows = np.arange(len(index))[:, None]
    numerator = totals[rows, index].sum(axis=1)
    denominator = counts[rows, index].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denominator > 0, numerator / denominator, np.nan)


def resampled_means(values: np.ndarray, games: np.ndarray, order: Sequence[Any], index: np.ndarray | None) -> dict[str, Any]:
    totals, counts = game_totals(values, games, order)
    estimate = float(totals.sum() / counts.sum()) if counts.sum() else float("nan")
    interval: list[float | None] = [None, None]
    if index is not None and counts.sum():
        interval = percentile_draws(resampled_ratio(np.tile(totals, (len(index), 1)), np.tile(counts, (len(index), 1)), index))
    return {"per_tenth": estimate, "pairs": int(counts.sum()), "interval": interval}


DECAY_ASSUMPTIONS = (
    "no selection on unobservables given the covariates of the shot model (step 6 §3.2)",
    "an unchanged shot type between consecutive rows (the type of the earlier row is kept)",
    "twos evaluated with dribbled = 0 and no play family: the person-period rows do not carry them",
    "the posterior draw of V1 and F1 (b mod draws) and the label-model, Delta_three, p_con and rho draws paired with game resample b "
    "are treated as independent of the resampling of rows, an approximation (design §9.3)",
)
DECAY_COLUMNS = (*(f"three_{scenario}" for scenario in SCENARIOS), "two", *(f"shot_option_{scenario}" for scenario in SCENARIOS))


def option_decay(
    pairs: pd.DataFrame,
    shot_catches: set[str],
    curves: ShotCurves,
    order: Sequence[Any],
    index: np.ndarray | None,
) -> dict[str, Any]:
    decays = pair_decays(pairs, curves, None)
    games = decays["gameId"].to_numpy()
    subsets = {
        "all_at_risk_rows": np.ones(len(decays), dtype=bool),
        "rows_of_catches_ending_in_a_shot": decays["episode_id"].isin(shot_catches).to_numpy(),
    }
    table = {
        subset: {
            column: resampled_means(decays[column].to_numpy(dtype=float)[chosen], games[chosen], order, None) for column in DECAY_COLUMNS
        }
        for subset, chosen in subsets.items()
    }
    if index is not None:
        shape = (len(index), len(order))
        totals = {(subset, column): np.zeros(shape) for subset in subsets for column in DECAY_COLUMNS}
        counts = {(subset, column): np.zeros(shape) for subset in subsets for column in DECAY_COLUMNS}
        for replicate in range(len(index)):
            drawn = pair_decays(pairs, curves, replicate)
            for subset, chosen in subsets.items():
                for column in DECAY_COLUMNS:
                    key = (subset, column)
                    totals[key][replicate], counts[key][replicate] = game_totals(
                        drawn[column].to_numpy(dtype=float)[chosen], games[chosen], order
                    )
        for subset in subsets:
            for column in DECAY_COLUMNS:
                key = (subset, column)
                if table[subset][column]["pairs"]:
                    table[subset][column]["interval"] = percentile_draws(resampled_ratio(totals[key], counts[key], index))
    return {
        "table": table,
        "unit": "points per tenth of a second (one person-period row)",
        "assumptions": list(DECAY_ASSUMPTIONS),
        "headline": False,
        "label": "a table, never a headline and never the cost of hesitating (step 6 §6.2(5), design §13.2)",
        "interval_label": (
            "2.5-97.5% over the game resamples of the rows, each paired with the step 6 curve draw of the same index b "
            "(V1/F1 posterior draw b mod draws; label model, Delta_three, p_con and rho draws b)"
        ),
        "rows_by_type": decays["shot_type"].value_counts().to_dict(),
    }


def immortal_decay(curves: pd.DataFrame, shot_curves: ShotCurves) -> dict[str, Any]:
    rows = []
    gap_columns = [name for name in curves.columns if name.startswith("gap_")]
    for _, context in curves.iterrows():
        gaps = context[gap_columns].to_numpy(dtype=float)
        kind = row_shot_type(context["zone"])
        if kind is None:
            continue
        entry = {"zone": context["zone"], "openness_quantile": float(context["openness_quantile"]), "weight": float(context["weight"])}
        if kind == "three":
            for scenario in SCENARIOS:
                entry[scenario] = float(np.mean(np.diff(shot_curves.three(gaps, scenario, None))))
        else:
            hoop = np.full(len(gaps), float(context["hoop_distance"]))
            value = float(np.mean(np.diff(shot_curves.two(gaps, hoop, None))))
            entry.update({scenario: value for scenario in SCENARIOS})
        entry["shot_type"] = kind
        rows.append(entry)
    table = pd.DataFrame(rows)
    weighted = {}
    if len(table):
        for scenario in SCENARIOS:
            weighted[scenario] = float(np.average(table[scenario], weights=table["weight"])) if table["weight"].sum() else None
    return {
        "contexts": rows,
        "weighted_per_tenth": weighted,
        "label": "shape undetermined (D52); immortal-cohort mean gap curve of the step 4 draws file given",
    }


def mapping_draw(step6: Step6Inputs, replicate: int) -> dict[str, float]:
    draws = step6.files["scenario_curves"]["label_model"][MOMENT]["draws"]
    return {name: draws[name][replicate] for name in MAPPING_FIELDS}


def single_draw(shot_output: Mapping[str, Any], replicate: int, rho: Mapping[str, np.ndarray]) -> dict[str, Any]:
    made_name = shot_output["form"]
    made, fouled = shot_output["draws"][made_name], shot_output["draws"]["F1"]
    paired = min(len(made["fixed_draws"]), len(fouled["fixed_draws"]))
    chosen = replicate % paired
    draws = {
        **shot_output["draws"],
        made_name: {**made, "fixed_draws": [made["fixed_draws"][chosen]]},
        "F1": {**fouled, "fixed_draws": [fouled["fixed_draws"][chosen]]},
    }
    cells = {
        **shot_output["rho"],
        "two": {"miss": {"rho": float(rho["two_miss"][replicate])}, "made": {"rho": float(rho["two_made"][replicate])}},
    }
    return {**shot_output, "draws": draws, "rho": cells}


def step6_shot_functions(step6: Step6Inputs) -> ShotCurves:
    mapping_module = importlib.import_module("advantage_race.value_mapping")
    outputs_module = importlib.import_module("advantage_race.value_outputs")
    stored = step6.files["scenario_curves"]["label_model"][MOMENT]["mapping"]
    mapping = mapping_module.GapMapping(**{**stored, "support": tuple(stored["support"])})
    label = step6.files["label_value"]
    delta, p_con = float(label["conditional_ml"]["delta"]), float(label["p_con"])
    bootstrap = label["bootstrap"]
    cells = step6.files["shot_continuation"]["cells"]["three"]
    made = cells["made"]["rho"]
    rho_point = (float(cells["miss"]["rho"]), float(np.nan_to_num(float(made) if made is not None else 0.0)))
    rho = rho_replicates(step6)
    shot_output = step6.files["shot_value"]

    def three(gaps: np.ndarray, scenario: str, replicate: int | None) -> np.ndarray:
        if replicate is None:
            arguments = (mapping, delta, p_con, rho_point)
        else:
            arguments = (
                mapping_module.mapping_from_row(mapping_draw(step6, replicate)),
                float(bootstrap["delta"][replicate]),
                float(bootstrap["p_con"][replicate]),
                (float(rho["three_miss"][replicate]), float(rho["three_made"][replicate])),
            )
        chosen, delta_b, p_con_b, rho_b = arguments
        curve = mapping_module.scenario_curve(scenario, chosen, delta_b, p_con_b, np.asarray(gaps, dtype=float), rho_b)
        return np.asarray(curve["value_h_fg"])

    def two(gaps: np.ndarray, hoop: np.ndarray, replicate: int | None) -> np.ndarray:
        output = shot_output if replicate is None else single_draw(shot_output, replicate, rho)
        return np.asarray(
            outputs_module.shot_value(output, np.asarray(gaps, dtype=float), np.asarray(hoop, dtype=float), False, 0.0)["v_h"]
        )

    return ShotCurves(three, two)
