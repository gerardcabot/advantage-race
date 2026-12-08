from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from scipy import sparse

from advantage_race import value_frozen
from advantage_race.closing_model import COVERAGE, SamplerSettings, prior_sensitivity
from advantage_race.race_map import zero_sum_basis
from advantage_race.race_model import LOG_SCALE, averaged_score, restricted_cubic_basis, spline_knots
from advantage_race.race_simulation import gate_rule
from advantage_race.value_binomial import (
    Block,
    Layout,
    fit_binomial_map,
    fit_binomial_nuts,
    log_prior,
    nuts_coefficients,
)
from advantage_race.value_data import CellTable, label_cells
from advantage_race.value_numeric import expit, logit
from advantage_race.value_nuts import NutsFit, diagnostics_summary, fit_nuts, interval, thinned

POINT_VALUES = ("two", "three")
POINTS = {"two": 2.0, "three": 3.0}
LABELS = ("uncontested", "contested")
FAMILY_REFERENCE = "layup"
FAMILIES = ("jumper", "post", "floater", "other")
DELIVERED_DRAWS = 1000
SCORE_SCALE = 100.0
INTERVAL = ((1 - COVERAGE) / 2, 1 - (1 - COVERAGE) / 2)
JUMP_SHOT = "jumper"
HEAVE = "heave"
TIPS_AND_LOBS = ("tip", "lob")
SHOOTER = "shooter"
SPLINE_BASIS = (0, 1, 2)
DEFENDER = "defender"


@dataclass(frozen=True)
class ShotSpec:
    name: str
    gap: str = "log"
    slopes: str = "two"
    family: bool = True
    label: bool = False
    shooter: str = "two"
    aggregates: bool = True
    gap_column: str = "gap"
    hoop_column: str = "hoop_distance"
    extra: tuple[str, ...] = ()
    threshold: float | None = None
    outcome: str = "outcome"

    @property
    def shooter_blocks(self) -> tuple[str, ...]:
        return {"two": ("shooter_two", "shooter_three"), "one": ("shooter",), "none": ()}[self.shooter]


V1 = ShotSpec("V1")
B0 = ShotSpec("B0", gap="none")
V1C = ShotSpec("V1c", slopes="one")
V1N = ShotSpec("V1n", family=False)
B0N = ShotSpec("B0n", gap="none", family=False)
V1L = ShotSpec("V1L", label=True)
V1G = ShotSpec("V1g", gap_column="gather_gap", hoop_column="gather_hoop_distance")
B0G = ShotSpec("B0g", gap="none", gap_column="gather_gap", hoop_column="gather_hoop_distance")
F1 = ShotSpec("F1", slopes="one", family=False, shooter="none", aggregates=False, outcome="fouled")
F0 = replace(F1, name="F0", gap="none")
S1 = ShotSpec("S1_spline", gap="spline")
S2 = ShotSpec("S2_linear_feet", gap="linear")
S4 = ShotSpec("S4_no_aggregates", aggregates=False)
B0_S4 = ShotSpec("B0_S4_no_aggregates", gap="none", aggregates=False)
S5 = ShotSpec("S5_no_shooter", shooter="none", aggregates=False)
S6 = ShotSpec("S6_one_shooter_effect", shooter="one")
S7 = ShotSpec("S7_shot_clock", extra=("shotClock",))
S8 = ShotSpec("S8_closing_speed", extra=("closing_speed",))
S9 = ShotSpec("S9_provider_distance", gap_column="closestDefDist")
SPECS = {spec.name: spec for spec in (V1, B0, V1C, V1N, B0N, V1L, V1G, B0G, F1, F0, S1, S2, S4, B0_S4, S5, S6, S7, S8, S9)}
BASELINES = {"V1": "B0", "V1c": "B0", "V1n": "B0n", "V1L": "V1", "V1g": "B0g", "F1": "F0", "S4_no_aggregates": "B0_S4_no_aggregates"}


def v2_spec(threshold: float) -> ShotSpec:
    return ShotSpec("V2", gap="min", threshold=threshold)


def resolve_spec(spec: str | ShotSpec | Mapping[str, Any]) -> ShotSpec:
    if isinstance(spec, ShotSpec):
        return spec
    if isinstance(spec, str):
        return SPECS[spec]
    return ShotSpec(**{**spec, "extra": tuple(spec.get("extra", ()))})


POPULATIONS: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "all": lambda frame: pd.Series(True, index=frame.index),
    "S10_no_heaves": lambda frame: frame["shotType"].ne(HEAVE).fillna(True),
    "S10_no_blocked": lambda frame: ~frame["blocked"].astype(bool),
    "S10_no_tips_lobs": lambda frame: ~frame["complexShotType"].isin(TIPS_AND_LOBS),
    "S11_jump_shots": lambda frame: frame["shotType"].eq(JUMP_SHOT).fillna(False),
    "S12_episode_decisions": lambda frame: frame["episode_id"].notna(),
    "S13_box_score": lambda frame: frame["box"].astype(bool),
    "S16_detected": lambda frame: frame["shooter_detected"].eq(True) & frame["defender_detected"].eq(True),
    "gather": lambda frame: frame["gather_gap"].notna() & frame["gather_hoop_distance"].notna(),
    "scored": lambda frame: frame["shotQuality"].notna(),
}


def select(frame: pd.DataFrame, population: str, spec: ShotSpec) -> pd.DataFrame:
    kept = frame[POPULATIONS[population](frame)]
    return kept[kept[spec.gap_column].notna() & kept[spec.hoop_column].notna()].reset_index(drop=True)


@dataclass(frozen=True)
class Aggregates:
    cells: pd.DataFrame
    dropped: dict[int, tuple[str, ...]]

    @property
    def players(self) -> list[int]:
        return sorted(int(player) for player in self.cells["player_id"].unique())


def rim_share(season: pd.DataFrame) -> pd.Series:
    with_twos = season[season["two_attempts"] > 0]
    share = with_twos["zone_restricted_area_attempts"] / with_twos["two_attempts"]
    return (share - share.mean()) / share.std(ddof=0)


def aggregate_cells(season: pd.DataFrame, shots: pd.DataFrame, appearances: pd.Series | None = None) -> Aggregates:
    tables: dict[str, CellTable] = {value: label_cells(season, shots, value, appearances) for value in POINT_VALUES}
    dropped: dict[int, tuple[str, ...]] = {}
    for table in tables.values():
        for player, reasons in table.dropped.items():
            dropped[player] = tuple(dict.fromkeys((*dropped.get(player, ()), *reasons)))
    rim = rim_share(season)
    rows = []
    for value, table in tables.items():
        for label, suffix in (("uncontested", "1"), ("contested", "0")):
            part = table.cells[(table.cells[f"n_{suffix}"] > 0) & ~table.cells.index.isin(list(dropped))]
            rows.append(
                pd.DataFrame(
                    {
                        "player_id": part.index.astype(int),
                        "label": label,
                        "value": value,
                        "n": part[f"n_{suffix}"].to_numpy(dtype=float),
                        "y": part[f"y_{suffix}"].to_numpy(dtype=float),
                        "rim": rim.reindex(part.index).fillna(0.0).to_numpy() if value == "two" else 0.0,
                    }
                )
            )
    return Aggregates(pd.concat(rows, ignore_index=True), dict(sorted(dropped.items())))


@dataclass(frozen=True)
class Scaling:
    moments: dict[str, tuple[float, float]]
    means: dict[str, float]
    knots: dict[str, tuple[float, ...]]
    centre: float
    shooters: tuple[int, ...]
    games: tuple[Any, ...]


def _moments(values: np.ndarray) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    sd = float(finite.std(ddof=0)) if len(finite) else 1.0
    return (float(finite.mean()) if len(finite) else 0.0, sd if sd > 0 else 1.0)


def gap_transform(spec: ShotSpec, gap: np.ndarray) -> np.ndarray:
    if spec.gap == "linear":
        return gap
    if spec.gap == "min":
        if spec.threshold is None:
            raise ValueError("a min(d, G) specification needs its plateau gap")
        return np.minimum(gap, spec.threshold)
    return np.log1p(gap)


def gap_transform_derivative(spec: ShotSpec, gap: np.ndarray) -> np.ndarray:
    if spec.gap == "linear":
        return np.ones_like(gap)
    if spec.gap == "min":
        return (gap < spec.threshold).astype(float)
    return 1.0 / (1.0 + gap)


def dribbled_values(frame: pd.DataFrame) -> np.ndarray:
    dribbles = frame["dribblesBefore"].to_numpy(dtype=float)
    return np.where(np.isfinite(dribbles), (dribbles > 0).astype(float), np.nan)


def contested_values(frame: pd.DataFrame) -> np.ndarray:
    return pd.to_numeric(frame["contested"].map(lambda value: np.nan if pd.isna(value) else float(bool(value))), errors="coerce").to_numpy()


def fit_scaling(frame: pd.DataFrame, spec: ShotSpec, aggregates: Aggregates | None) -> Scaling:
    gap = gap_transform(spec, frame[spec.gap_column].to_numpy(dtype=float))
    three = frame["three"].to_numpy(dtype=bool)
    moments = {"log_hoop": _moments(np.log(frame[spec.hoop_column].to_numpy(dtype=float))), "gap": _moments(gap)}
    means = {"dribbled": float(np.nanmean(dribbled_values(frame))) if np.isfinite(dribbled_values(frame)).any() else 0.0}
    if spec.label:
        labels = contested_values(frame)
        means["contested"] = float(np.nanmean(labels)) if np.isfinite(labels).any() else 0.0
    for name in spec.extra:
        moments[name] = _moments(frame[name].to_numpy(dtype=float))
    knots: dict[str, tuple[float, ...]] = {}
    if spec.gap == "spline":
        for value, mask in (("two", ~three), ("three", three)):
            knots[value] = spline_knots(gap[mask])
            basis = restricted_cubic_basis(gap[mask], knots[value])
            for index in range(basis.shape[1]):
                moments[f"rcs_{value}_{index}"] = (0.0, _moments(basis[:, index])[1])
    share = float(frame[spec.outcome].astype(float).mean())
    shooters = set(int(player) for player in frame["shooterId"].unique()) if spec.shooter != "none" else set()
    if aggregates is not None and spec.aggregates:
        shooters |= set(aggregates.players)
    return Scaling(moments, means, knots, float(logit(share)), tuple(sorted(shooters)), tuple(sorted(frame["gameId"].unique())))


def scaling_payload(scaling: Scaling) -> dict[str, Any]:
    return {**asdict(scaling), "games": [str(game) for game in scaling.games]}


def scaling_from(payload: Mapping[str, Any]) -> Scaling:
    return Scaling(
        {name: (float(values[0]), float(values[1])) for name, values in payload["moments"].items()},
        {name: float(value) for name, value in payload["means"].items()},
        {name: tuple(float(value) for value in values) for name, values in payload["knots"].items()},
        float(payload["centre"]),
        tuple(int(player) for player in payload["shooters"]),
        tuple(payload["games"]),
    )


def _z(scaling: Scaling, name: str, values: np.ndarray) -> np.ndarray:
    mean, sd = scaling.moments[name]
    return (values - mean) / sd


def gap_names(spec: ShotSpec) -> tuple[str, ...]:
    if spec.gap == "none":
        return ()
    groups = ("phi",) if spec.slopes == "one" else ("phi_two", "phi_three")
    if spec.gap != "spline":
        return groups
    extra = tuple(f"{group}_rcs{index}" for group in groups for index in range(len(SPLINE_BASIS)))
    return (*groups, *extra)


def fixed_names(spec: ShotSpec) -> tuple[str, ...]:
    names = ["alpha", "log_hoop", "three", "dribbled", "miss_dribbled"]
    if spec.family:
        names += [f"family_{family}" for family in FAMILIES]
    names += list(gap_names(spec))
    if spec.label:
        names += ["psi_two", "psi_three", "miss_contested"]
    for name in spec.extra:
        names += [name, f"miss_{name}"]
    if spec.aggregates:
        names += [f"kappa_{label}_{value}" for value in POINT_VALUES for label in LABELS]
        names += [f"lambda_{label}" for label in LABELS]
    return tuple(names)


def gap_columns(spec: ShotSpec, scaling: Scaling, gap: np.ndarray, three: np.ndarray, derivative: bool = False) -> dict[str, np.ndarray]:
    if spec.gap == "none":
        return {}
    transformed = gap_transform(spec, gap)
    chain = gap_transform_derivative(spec, gap) if derivative else None
    linear = chain / scaling.moments["gap"][1] if chain is not None else _z(scaling, "gap", transformed)
    masks = {"phi": np.ones_like(three)} if spec.slopes == "one" else {"phi_two": 1.0 - three, "phi_three": three}
    columns = {name: mask * linear for name, mask in masks.items()}
    if spec.gap == "spline":
        for value in POINT_VALUES:
            knots = scaling.knots[value]
            basis = (
                spline_derivative(transformed, knots) * chain[:, None] if chain is not None else restricted_cubic_basis(transformed, knots)
            )
            mask = three if value == "three" else 1.0 - three
            for index in SPLINE_BASIS:
                columns[f"phi_{value}_rcs{index}"] = mask * basis[:, index] / scaling.moments[f"rcs_{value}_{index}"][1]
    return columns


def spline_derivative(values: np.ndarray, knots: Sequence[float]) -> np.ndarray:
    points = np.asarray(knots, dtype=float)
    last, before = points[-1], points[-2]
    norm_factor = (last - points[0]) ** 2

    def square(shift: float) -> np.ndarray:
        return 3.0 * np.maximum(values - shift, 0.0) ** 2

    columns = [
        (square(knot) - square(before) * (last - knot) / (last - before) + square(last) * (before - knot) / (last - before)) / norm_factor
        for knot in points[:-2]
    ]
    return np.column_stack(columns)


def _with_missing(values: np.ndarray, fill: float) -> tuple[np.ndarray, np.ndarray]:
    missing = ~np.isfinite(values)
    return np.where(missing, fill, values), missing.astype(float)


def shot_columns(frame: pd.DataFrame, spec: ShotSpec, scaling: Scaling) -> dict[str, np.ndarray]:
    three = frame["three"].to_numpy(dtype=float)
    dribbled, miss_dribbled = _with_missing(dribbled_values(frame), scaling.means["dribbled"])
    columns: dict[str, np.ndarray] = {
        "alpha": np.ones(len(frame)),
        "log_hoop": _z(scaling, "log_hoop", np.log(frame[spec.hoop_column].to_numpy(dtype=float))),
        "three": three,
        "dribbled": dribbled,
        "miss_dribbled": miss_dribbled,
    }
    if spec.family:
        family = frame["family"].to_numpy()
        for name in FAMILIES:
            columns[f"family_{name}"] = (family == name).astype(float) * (1.0 - three)
    columns.update(gap_columns(spec, scaling, frame[spec.gap_column].to_numpy(dtype=float), three))
    if spec.label:
        contested, missing = _with_missing(contested_values(frame), scaling.means["contested"])
        columns.update({"psi_two": (1.0 - three) * contested, "psi_three": three * contested, "miss_contested": missing})
    for name in spec.extra:
        values, missing = _with_missing(_z(scaling, name, frame[name].to_numpy(dtype=float)), 0.0)
        columns.update({name: values, f"miss_{name}": missing})
    return columns


@dataclass(frozen=True)
class Rows:
    matrix: sparse.csr_matrix
    unseen: dict[str, np.ndarray]
    new_game: np.ndarray


def block_columns(spec: ShotSpec, scaling: Scaling) -> dict[str, np.ndarray]:
    offset = len(fixed_names(spec))
    blocks = {}
    for name in spec.shooter_blocks:
        blocks[name] = np.arange(offset, offset + len(scaling.shooters))
        offset += len(scaling.shooters)
    blocks["game"] = np.arange(offset, offset + max(len(scaling.games) - 1, 0))
    return blocks


def shooter_block(spec: ShotSpec, three: np.ndarray) -> np.ndarray:
    if spec.shooter == "one":
        return np.full(len(three), "shooter", dtype=object)
    return np.where(three.astype(bool), "shooter_three", "shooter_two").astype(object)


def shot_rows(frame: pd.DataFrame, spec: ShotSpec, scaling: Scaling) -> Rows:
    names = fixed_names(spec)
    blocks = block_columns(spec, scaling)
    width = len(names) + sum(len(columns) for columns in blocks.values())
    matrix = sparse.lil_matrix((len(frame), width))
    for name, values in shot_columns(frame, spec, scaling).items():
        matrix[:, names.index(name)] = values[:, None]
    unseen: dict[str, np.ndarray] = {}
    if spec.shooter != "none":
        position = {player: index for index, player in enumerate(scaling.shooters)}
        shooters = frame["shooterId"].to_numpy(dtype=int)
        which = shooter_block(spec, frame["three"].to_numpy())
        missing = np.array([player not in position for player in shooters])
        for name in spec.shooter_blocks:
            unseen[name] = np.where(missing & (which == name), pd.factorize(shooters)[0], -1)
        for row in np.flatnonzero(~missing):
            matrix[row, blocks[which[row]][position[shooters[row]]]] = 1.0
    basis = zero_sum_basis(len(scaling.games))
    game_position = {game: index for index, game in enumerate(scaling.games)}
    games = frame["gameId"].to_numpy()
    new_game = np.array([game not in game_position for game in games])
    if len(blocks["game"]):
        for row in np.flatnonzero(~new_game):
            matrix[row, blocks["game"]] = basis[game_position[games[row]]]
    return Rows(matrix.tocsr(), unseen, np.where(new_game, pd.factorize(games)[0], -1))


def aggregate_rows(aggregates: Aggregates, spec: ShotSpec, scaling: Scaling) -> sparse.csr_matrix:
    names = fixed_names(spec)
    blocks = block_columns(spec, scaling)
    width = len(names) + sum(len(columns) for columns in blocks.values())
    cells = aggregates.cells
    matrix = sparse.lil_matrix((len(cells), width))
    position = {player: index for index, player in enumerate(scaling.shooters)}
    for row, cell in enumerate(cells.itertuples()):
        matrix[row, names.index(f"kappa_{cell.label}_{cell.value}")] = 1.0
        if cell.value == "two":
            matrix[row, names.index(f"lambda_{cell.label}")] = cell.rim
        block = "shooter" if spec.shooter == "one" else f"shooter_{cell.value}"
        matrix[row, blocks[block][position[int(cell.player_id)]]] = 1.0
    return matrix.tocsr()


def build_layout(frame: pd.DataFrame, spec: ShotSpec, scaling: Scaling, aggregates: Aggregates | None) -> Layout:
    names = fixed_names(spec)
    rows = shot_rows(frame, spec, scaling)
    matrices = [rows.matrix]
    successes = [frame[spec.outcome].to_numpy(dtype=float)]
    trials = [np.ones(len(frame))]
    if spec.aggregates:
        if aggregates is None:
            raise ValueError(f"{spec.name} needs the season aggregates")
        matrices.append(aggregate_rows(aggregates, spec, scaling))
        successes.append(aggregates.cells["y"].to_numpy(dtype=float))
        trials.append(aggregates.cells["n"].to_numpy(dtype=float))
    matrix = sparse.vstack(matrices).tocsr()
    blocks = tuple(Block(name, columns) for name, columns in block_columns(spec, scaling).items() if len(columns))
    precision = np.zeros(matrix.shape[1])
    precision[: len(names)] = 1 / LOG_SCALE**2
    prior_mean = np.zeros(matrix.shape[1])
    prior_mean[0] = scaling.centre
    return Layout(matrix, np.concatenate(successes), np.concatenate(trials), blocks, precision, prior_mean, names)


def linear_predictor(rows: Rows, draws: np.ndarray, sds: Mapping[str, np.ndarray], rng: np.random.Generator) -> np.ndarray:
    eta = np.asarray((rows.matrix @ draws.T).T)
    for name, codes in rows.unseen.items():
        present = codes >= 0
        if present.any() and name in sds:
            effects = rng.normal(size=(draws.shape[0], int(codes.max()) + 1)) * np.asarray(sds[name])[:, None]
            eta[:, present] += effects[:, codes[present]]
    present = rows.new_game >= 0
    if present.any() and "game" in sds:
        effects = rng.normal(size=(draws.shape[0], int(rows.new_game.max()) + 1)) * np.asarray(sds["game"])[:, None]
        eta[:, present] += effects[:, rows.new_game[present]]
    return eta


def held_out(
    test: pd.DataFrame, spec: ShotSpec, scaling: Scaling, draws: np.ndarray, sds: Mapping[str, np.ndarray], seed: int
) -> dict[str, Any]:
    rows = shot_rows(test, spec, scaling)
    probability = expit(linear_predictor(rows, draws, sds, np.random.default_rng(seed)))
    outcome = test[spec.outcome].to_numpy(dtype=bool)
    terms = np.where(outcome[None, :], np.log(probability), np.log1p(-probability))
    score = averaged_score(terms)
    mean_probability = probability.mean(axis=0)
    return {
        "elpd": float(score.log_density.sum()),
        "brier": float(np.square(mean_probability - outcome).sum()),
        "n": int(len(test)),
        "predictions": {str(key): float(value) for key, value in zip(test["id"], mean_probability, strict=True)},
        "unseen_shooters": int(sum(len(np.unique(codes[codes >= 0])) for codes in rows.unseen.values())),
    }


def fold_predictions(
    train: pd.DataFrame,
    test: pd.DataFrame,
    spec: ShotSpec,
    scaling: Scaling,
    draws: np.ndarray,
    sds: Mapping[str, np.ndarray],
    seed: int,
    training: bool = False,
) -> dict[str, Any]:
    result = held_out(test, spec, scaling, draws, sds, seed)
    if training:
        result["training_predictions"] = held_out(train, spec, scaling, draws, sds, seed)["predictions"]
    return result


def coefficient_table(draws: np.ndarray, names: Sequence[str]) -> dict[str, dict[str, float]]:
    return {name: {**interval(draws[:, index]), "p_positive": float((draws[:, index] > 0).mean())} for index, name in enumerate(names)}


def shooter_effects(draws: np.ndarray, spec: ShotSpec, scaling: Scaling, layout: Layout) -> dict[str, dict[str, list[float]]]:
    result = {}
    for name, columns in block_columns(spec, scaling).items():
        if name == "game" or not len(columns):
            continue
        low, high = np.quantile(draws[:, columns], INTERVAL, axis=0)
        block = layout.matrix[:, columns]
        result[name] = {
            "player_id": list(scaling.shooters),
            "mean": draws[:, columns].mean(axis=0).tolist(),
            "low": low.tolist(),
            "high": high.tolist(),
            "attempts": np.asarray(block.T @ layout.trials).ravel().tolist(),
            "made": np.asarray(block.T @ layout.successes).ravel().tolist(),
        }
    return result


def split(frame: pd.DataFrame, game: Any | None) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    if game is None:
        return frame, None
    mask = frame["gameId"] == game
    return frame[~mask].reset_index(drop=True), frame[mask].reset_index(drop=True)


def nuts_job(
    frame: pd.DataFrame,
    spec: str | ShotSpec | Mapping[str, Any],
    settings: SamplerSettings,
    aggregates: Aggregates | None = None,
    held_out_game: Any | None = None,
    population: str = "all",
    prior_check: bool = False,
    training_predictions: bool = False,
) -> dict[str, Any]:
    chosen = resolve_spec(spec)
    train, test = split(select(frame, population, chosen), held_out_game)
    scaling = fit_scaling(train, chosen, aggregates)
    layout = build_layout(train, chosen, scaling, aggregates)
    fit = fit_binomial_nuts(layout, settings)
    draws, sds = nuts_coefficients(fit, layout)
    names = fixed_names(chosen)
    kept = thinned(fit.n_draws, DELIVERED_DRAWS)
    result: dict[str, Any] = {
        "model": chosen.name,
        "spec": asdict(chosen),
        "population": population,
        "engine": "nuts",
        "game": None if held_out_game is None else str(held_out_game),
        "rows": int(len(train)),
        "aggregate_rows": int(len(aggregates.cells)) if aggregates is not None and chosen.aggregates else 0,
        "diagnostics": diagnostics_summary(fit),
        "converged": fit.passed,
        "coefficients": coefficient_table(draws[:, : len(names)], names),
        "sds": {name: interval(values) for name, values in sds.items()},
        "scaling": scaling_payload(scaling),
        "names": list(names),
        "fixed_draws": draws[kept][:, : len(names)].tolist(),
        "sd_draws": {name: values[kept].tolist() for name, values in sds.items()},
    }
    if test is None:
        result["shooter_effects"] = shooter_effects(draws, chosen, scaling, layout)
    else:
        result.update(fold_predictions(train, test, chosen, scaling, draws, sds, settings.seed, training_predictions))
    if prior_check:
        quantities = {name: draws[:, index] for index, name in enumerate(names) if name.startswith(("phi", "psi"))}
        result["prior_sensitivity"] = prior_sensitivity(log_prior(fit, layout, LOG_SCALE), quantities) if quantities else {}
    return result


def map_job(
    frame: pd.DataFrame,
    spec: str | ShotSpec | Mapping[str, Any],
    aggregates: Aggregates | None = None,
    held_out_game: Any | None = None,
    population: str = "all",
    n_draws: int = DELIVERED_DRAWS,
    seed: int = 0,
) -> dict[str, Any]:
    chosen = resolve_spec(spec)
    train, test = split(select(frame, population, chosen), held_out_game)
    scaling = fit_scaling(train, chosen, aggregates)
    layout = build_layout(train, chosen, scaling, aggregates)
    fit = fit_binomial_map(layout)
    names = fixed_names(chosen)
    result: dict[str, Any] = {
        "model": chosen.name,
        "spec": asdict(chosen),
        "population": population,
        "engine": "map",
        "game": None if held_out_game is None else str(held_out_game),
        "rows": int(len(train)),
        "converged": bool(fit.converged),
        "failure": fit.failure,
        "laml": fit.laml,
        "max_laml_decrease": fit.max_laml_decrease,
        "names": list(names),
        "coefficients": {name: float(fit.coefficients[index]) for index, name in enumerate(names)},
        "standard_errors": {name: float(np.sqrt(fit.covariance[index, index])) for index, name in enumerate(names)},
        "sds": {block.name: fit.sd(block.name) for block in layout.blocks},
        "scaling": scaling_payload(scaling),
    }
    if test is not None and fit.converged:
        draws = np.tile(fit.coefficients, (n_draws, 1))
        sds = {block.name: np.full(n_draws, fit.sd(block.name)) for block in layout.blocks}
        result.update(held_out(test, chosen, scaling, draws, sds, seed))
    return result


def resampled_games(frame: pd.DataFrame, games: Sequence[Any]) -> pd.DataFrame:
    by_game = {game: rows for game, rows in frame.groupby("gameId")}
    parts = [by_game[game].assign(gameId=f"{position}:{game}") for position, game in enumerate(games)]
    return pd.concat(parts, ignore_index=True)


def bootstrap_job(
    frame: pd.DataFrame,
    specs: Sequence[str | ShotSpec | Mapping[str, Any]],
    games: Sequence[Any],
    aggregates: Aggregates | None = None,
    population: str = "all",
) -> dict[str, Any]:
    sample = resampled_games(frame, games)
    fits = {}
    for spec in specs:
        item = map_job(sample, spec, aggregates, None, population)
        fits[item["model"]] = {key: item[key] for key in ("converged", "coefficients", "sds", "scaling", "spec", "rows")}
    return {"games": [str(game) for game in games], "free_throws": free_throw_constants(sample), "fits": fits}


def paired_gate(model: Sequence[Mapping[str, Any]], reference: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    first = {item["game"]: item["elpd"] for item in model}
    second = {item["game"]: item["elpd"] for item in reference}
    if set(first) != set(second):
        raise ValueError("the two models were not scored on the same held-out games")
    return gate_rule({game: first[game] - second[game] for game in first})


def free_throw_constants(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    result = {}
    for value, is_three in (("two", False), ("three", True)):
        fouled = frame[frame["fouled"].astype(bool) & (frame["three"].astype(bool) == is_three)]
        linked = fouled[fouled["ft_attempts"] > 0]
        unlinked = len(fouled) - len(linked)
        made = linked["ft_made"].to_numpy(dtype=float)
        total = float(made.sum())
        largest = float(made.max()) if len(made) else float("nan")
        result[value] = {
            "fouled": int(len(fouled)),
            "linked": int(len(linked)),
            "unlinked": int(unlinked),
            "m_ft": total / len(linked) if len(linked) else float("nan"),
            "m_ft_unlinked_at_zero": total / len(fouled) if len(fouled) else float("nan"),
            "m_ft_unlinked_at_maximum": (total + unlinked * largest) / len(fouled) if len(fouled) else float("nan"),
            "attempts_per_fouled_shot": float(linked["ft_attempts"].mean()) if len(linked) else float("nan"),
        }
    return result


def _eta(coefficients: Mapping[str, Any], columns: Mapping[str, np.ndarray]) -> np.ndarray:
    total: np.ndarray | float = 0.0
    for name, values in columns.items():
        total = total + np.asarray(coefficients[name], dtype=float)[..., None] * values
    return np.asarray(total)


def context_frame(
    spec: ShotSpec, gap: np.ndarray, hoop_distance: np.ndarray, three: np.ndarray, dribbled: np.ndarray, family: Sequence[str] | None
) -> pd.DataFrame:
    size = len(gap)
    return pd.DataFrame(
        {
            spec.gap_column: gap,
            spec.hoop_column: np.broadcast_to(hoop_distance, size),
            "three": np.broadcast_to(three, size).astype(bool),
            "dribblesBefore": np.broadcast_to(dribbled, size).astype(float),
            "family": list(family) if family is not None else [FAMILY_REFERENCE] * size,
        }
    )


def shot_value(
    spec: ShotSpec,
    scaling: Scaling,
    coefficients: Mapping[str, Any],
    gap: np.ndarray,
    hoop_distance: np.ndarray | float,
    three: np.ndarray | bool,
    dribbled: np.ndarray | float,
    family: Sequence[str] | None = None,
    shooter_effect: np.ndarray | float = 0.0,
    foul: tuple[ShotSpec, Scaling, Mapping[str, Any]] | None = None,
    m_ft: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    distance = np.atleast_1d(np.asarray(gap, dtype=float))
    frame = context_frame(
        spec, distance, np.asarray(hoop_distance, dtype=float), np.asarray(three), np.asarray(dribbled, dtype=float), family
    )
    is_three = frame["three"].to_numpy(dtype=float)
    points = np.where(is_three > 0, POINTS["three"], POINTS["two"])
    columns = {name: values for name, values in shot_columns(frame, spec, scaling).items() if name in coefficients}
    probability = expit(_eta(coefficients, columns) + np.asarray(shooter_effect, dtype=float)[..., None])
    slope = _eta(coefficients, gap_columns(spec, scaling, distance, is_three, derivative=True)) if spec.gap != "none" else 0.0
    result: dict[str, Any] = {
        "p_made": probability,
        "v_fg": points * probability,
        "dv_fg_dd": points * probability * (1.0 - probability) * slope,
        "causal": False,
        "support": [float(distance.min()), float(distance.max())],
    }
    if foul is None or m_ft is None:
        return result
    foul_spec, foul_scaling, foul_coefficients = foul
    foul_frame = context_frame(
        foul_spec, distance, np.asarray(hoop_distance, dtype=float), np.asarray(three), np.asarray(dribbled, dtype=float), None
    )
    foul_columns = {name: values for name, values in shot_columns(foul_frame, foul_spec, foul_scaling).items() if name in foul_coefficients}
    fouled = expit(_eta(foul_coefficients, foul_columns))
    foul_slope = (
        _eta(foul_coefficients, gap_columns(foul_spec, foul_scaling, distance, is_three, derivative=True))
        if foul_spec.gap != "none"
        else 0.0
    )
    free_throws = np.where(is_three > 0, m_ft["three"], m_ft["two"])
    result.update(
        {
            "p_fouled": fouled,
            "v_pts": result["v_fg"] + fouled * free_throws,
            "dv_pts_dd": result["dv_fg_dd"] + free_throws * fouled * (1.0 - fouled) * foul_slope,
        }
    )
    return result


def logistic_calibration(prediction: np.ndarray, outcome: np.ndarray) -> dict[str, float]:
    score = logit(prediction)
    slope_fit = value_frozen.fit_logistic(np.column_stack([np.ones(len(score)), score]), outcome)
    intercept = 0.0
    for _ in range(value_frozen.MAX_NEWTON_STEPS):
        probability = expit(intercept + score)
        step = float((outcome - probability).sum() / (probability * (1 - probability)).sum())
        intercept += step
        if abs(step) < value_frozen.NUMERICAL_TOLERANCE:
            break
    return {
        "mean_prediction": float(prediction.mean()),
        "mean_outcome": float(outcome.mean()),
        "mean_calibration": float(outcome.mean() - prediction.mean()),
        "intercept": float(intercept),
        "slope": float(slope_fit.coefficients[1]) if slope_fit.converged else float("nan"),
        "log_score": float(np.where(outcome > 0, np.log(prediction), np.log1p(-prediction)).sum()),
        "brier": float(np.square(prediction - outcome).mean()),
    }


def calibration_curve(prediction: np.ndarray, outcome: np.ndarray) -> dict[str, list[float]]:
    score = logit(prediction)
    knots = spline_knots(score)
    design = np.column_stack([np.ones(len(score)), score, restricted_cubic_basis(score, knots)])
    fit = value_frozen.fit_logistic(design, outcome)
    grid = np.quantile(score, np.linspace(INTERVAL[0], INTERVAL[1], len(knots) * len(knots)))
    curve = expit(np.column_stack([np.ones(len(grid)), grid, restricted_cubic_basis(grid, knots)]) @ fit.coefficients)
    return {"knots": list(knots), "prediction": expit(grid).tolist(), "observed": curve.tolist(), "converged": [float(fit.converged)]}


def calibration(prediction: np.ndarray, outcome: np.ndarray, games: np.ndarray, resamples: np.ndarray | None = None) -> dict[str, Any]:
    outcome = np.asarray(outcome, dtype=float)
    result: dict[str, Any] = {
        **logistic_calibration(prediction, outcome),
        "curve": calibration_curve(prediction, outcome),
        "n": int(len(outcome)),
    }
    if resamples is None:
        return result
    index = {game: np.flatnonzero(games == game) for game in np.unique(games)}
    rows = []
    for chosen in resamples:
        picked = np.concatenate([index[game] for game in chosen])
        rows.append(logistic_calibration(prediction[picked], outcome[picked]))
    table = pd.DataFrame(rows)
    result["intervals"] = {
        name: [float(value) for value in np.nanquantile(table[name], INTERVAL)] for name in ("mean_calibration", "intercept", "slope")
    }
    return result


def score_benchmark(frame: pd.DataFrame) -> dict[str, Any]:
    scored = frame[frame["shotQuality"].notna()].reset_index(drop=True)
    outcome = scored["outcome"].to_numpy(dtype=float)
    raw = scored["shotQuality"].to_numpy(dtype=float) / SCORE_SCALE
    design = np.column_stack([np.ones(len(scored)), logit(raw)])
    games = scored["gameId"].to_numpy()
    prediction = np.full(len(scored), np.nan)
    per_game = {}
    for game in np.unique(games):
        test = games == game
        fit = value_frozen.fit_logistic(design[~test], outcome[~test])
        prediction[test] = expit(design[test] @ fit.coefficients)
        per_game[str(game)] = float(np.where(outcome[test] > 0, np.log(prediction[test]), np.log1p(-prediction[test])).sum())
    full = value_frozen.fit_logistic(design, outcome)
    return {
        "n": int(len(scored)),
        "coefficients": full.coefficients.tolist(),
        "elpd_per_game": per_game,
        "brier": float(np.square(prediction - outcome).mean()),
        "predictions": {str(key): float(value) for key, value in zip(scored["id"], prediction, strict=True)},
        "raw_score": {str(key): float(value) for key, value in zip(scored["id"], raw, strict=True)},
        "caveat": "the provider's model has probably seen these games' outcomes; a V1 - SQ-b difference is a description, not a test",
    }


def distillation_model(data: Mapping[str, Any], scale: float) -> None:
    fixed = numpyro.sample("fixed", dist.Normal(data["prior_mean"], scale).to_event(1))
    game_sd = numpyro.sample("game_sd", dist.HalfNormal(scale))
    game_z = numpyro.sample("game_z", dist.Normal(0.0, 1.0).expand([data["game"].shape[1]]).to_event(1))
    sigma = numpyro.sample("sigma", dist.HalfNormal(scale))
    mean = data["matrix"] @ fixed + data["game"] @ (game_sd * game_z)
    numpyro.sample("score", dist.Normal(mean, sigma), obs=data["response"])


SQ_D = ShotSpec("SQ-d", shooter="none", aggregates=False)


def distillation_job(frame: pd.DataFrame, settings: SamplerSettings) -> dict[str, Any]:
    scored = select(frame, "scored", SQ_D)
    response = logit(scored["shotQuality"].to_numpy(dtype=float) / SCORE_SCALE)
    scaling = fit_scaling(scored, SQ_D, None)
    rows = shot_rows(scored, SQ_D, scaling)
    names = fixed_names(SQ_D)
    dense = rows.matrix.toarray()
    prior_mean = np.zeros(len(names))
    prior_mean[0] = float(response.mean())
    data = {
        "matrix": jnp.asarray(dense[:, : len(names)]),
        "game": jnp.asarray(dense[:, len(names) :]),
        "response": jnp.asarray(response),
        "prior_mean": jnp.asarray(prior_mean),
    }
    fit: NutsFit = fit_nuts(distillation_model, (data, LOG_SCALE), settings, ("fixed", "game_sd", "sigma"))
    draws = np.asarray(fit.samples["fixed"], dtype=float)
    gap_sd = scaling.moments["gap"][1]
    return {
        "model": SQ_D.name,
        "label": "provider model, distilled",
        "n": int(len(scored)),
        "diagnostics": diagnostics_summary(fit),
        "converged": fit.passed,
        "coefficients": coefficient_table(draws, names),
        "slope_per_log_unit": {name: interval(draws[:, names.index(name)] / gap_sd) for name in ("phi_two", "phi_three")},
        "sigma": interval(np.asarray(fit.samples["sigma"], dtype=float)),
    }


def free_throw_layout(season: pd.DataFrame, free_throws: pd.DataFrame) -> tuple[Layout, pd.DataFrame, dict[int, tuple[str, ...]]]:
    ten = free_throws.groupby(free_throws["shooterId"].astype(int))["outcome"].agg(attempts="size", made="sum")
    ten = ten.reindex(season.index).fillna(0)
    net = pd.DataFrame({"n": season["ft_attempts"] - ten["attempts"], "y": season["ft_mades"] - ten["made"]}).astype(int)
    failing = (net["n"] < 0) | (net["y"] < 0) | (net["y"] > net["n"])
    dropped = {int(player): ("season free throws inconsistent with the ten-game count",) for player in net.index[failing]}
    cells = net[~failing & (net["n"] > 0)]
    size = len(cells)
    matrix = sparse.hstack([sparse.csr_matrix(np.ones((size, 1))), sparse.identity(size, format="csr")]).tocsr()
    share = float(cells["y"].sum() / cells["n"].sum())
    layout = Layout(
        matrix,
        cells["y"].to_numpy(dtype=float),
        cells["n"].to_numpy(dtype=float),
        (Block("player", np.arange(1, size + 1)),),
        np.concatenate([[1 / LOG_SCALE**2], np.zeros(size)]),
        np.concatenate([[float(logit(share))], np.zeros(size)]),
        ("alpha",),
    )
    return layout, cells, dropped


def free_throw_check(probabilities: pd.DataFrame, free_throws: pd.DataFrame) -> dict[str, Any]:
    shooter = free_throws["shooterId"].astype(int)
    made = free_throws["outcome"].to_numpy(dtype=float)
    games = free_throws["gameId"].to_numpy()
    result: dict[str, Any] = {"free_throws": int(len(free_throws))}
    for name in ("shrunk", "league", "unshrunk"):
        probability = shooter.map(probabilities[name]).fillna(probabilities["league"].iloc[0]).to_numpy(dtype=float)
        with np.errstate(divide="ignore"):
            log_score = np.where(made > 0, np.log(probability), np.log1p(-probability))
        result[name] = {
            "log_score": float(log_score.sum()),
            "brier": float(np.square(probability - made).mean()),
            "log_score_per_game": {str(game): float(log_score[games == game].sum()) for game in np.unique(games)},
        }
    return result


def free_throw_job(season: pd.DataFrame, free_throws: pd.DataFrame, settings: SamplerSettings) -> dict[str, Any]:
    layout, cells, dropped = free_throw_layout(season, free_throws)
    fit = fit_binomial_nuts(layout, settings)
    draws, sds = nuts_coefficients(fit, layout)
    player = expit(draws[:, :1] + draws[:, 1:])
    league = expit(draws[:, 0])
    low, high = np.quantile(player, INTERVAL, axis=0)
    unshrunk = cells["y"] / cells["n"]
    table = pd.DataFrame(
        {"shrunk": player.mean(axis=0), "league": float(league.mean()), "unshrunk": unshrunk.to_numpy()}, index=cells.index
    )
    return {
        "model": "free_throws",
        "players": int(len(cells)),
        "dropped": {str(key): list(value) for key, value in dropped.items()},
        "diagnostics": diagnostics_summary(fit),
        "converged": fit.passed,
        "league": interval(league),
        "player_sd": interval(sds["player"]),
        "player_sd_draws": sds["player"][thinned(fit.n_draws, DELIVERED_DRAWS)].tolist(),
        "per_player": {
            "player_id": [int(value) for value in cells.index],
            "mean": player.mean(axis=0).tolist(),
            "low": low.tolist(),
            "high": high.tolist(),
            "attempts": cells["n"].tolist(),
        },
        "check": free_throw_check(table, free_throws),
    }


def perturbed_positions(positions: pd.DataFrame, rng: np.random.Generator, scale: float = 1.0) -> pd.DataFrame:
    noise_x = rng.normal(size=len(positions)) * positions["sigma"].to_numpy(dtype=float) * scale
    noise_y = rng.normal(size=len(positions)) * positions["sigma"].to_numpy(dtype=float) * scale
    return positions.assign(x=positions["x"].to_numpy(dtype=float) + noise_x, y=positions["y"].to_numpy(dtype=float) + noise_y)


def closest_gap(positions: pd.DataFrame) -> pd.Series:
    shooters = positions[positions["role"] == SHOOTER].set_index("id")
    defenders = positions[positions["role"] == DEFENDER]
    distance = np.hypot(
        defenders["x"].to_numpy() - shooters["x"].reindex(defenders["id"]).to_numpy(),
        defenders["y"].to_numpy() - shooters["y"].reindex(defenders["id"]).to_numpy(),
    )
    return pd.Series(distance, index=defenders["id"].to_numpy()).groupby(level=0).min()


def shooter_hoop_distance(positions: pd.DataFrame) -> pd.Series:
    shooters = positions[positions["role"] == SHOOTER].set_index("id")
    return pd.Series(
        np.hypot(
            shooters["x"].to_numpy(dtype=float) - shooters["hoop_x"].to_numpy(dtype=float),
            shooters["y"].to_numpy(dtype=float) - shooters["hoop_y"].to_numpy(dtype=float),
        ),
        index=shooters.index,
    )


def perturbed_gap(positions: pd.DataFrame, rng: np.random.Generator, scale: float = 1.0) -> pd.Series:
    return closest_gap(perturbed_positions(positions, rng, scale))


def average_value_slope(frame: pd.DataFrame, spec: ShotSpec, scaling: Scaling, coefficients: Mapping[str, Any]) -> dict[str, Any]:
    three = frame["three"].to_numpy(dtype=float)
    columns = {name: values for name, values in shot_columns(frame, spec, scaling).items() if name in coefficients}
    probability = expit(_eta(coefficients, columns))
    derivative = gap_columns(spec, scaling, frame[spec.gap_column].to_numpy(dtype=float), three, derivative=True)
    slope = _eta(coefficients, {name: values for name, values in derivative.items() if name in coefficients})
    value = np.where(three > 0, POINTS["three"], POINTS["two"]) * probability * (1.0 - probability) * slope
    result = {}
    for name, mask in (("two", three == 0), ("three", three > 0)):
        mean = value[..., mask].mean(axis=-1) if mask.any() else np.full(value.shape[:-1], np.nan)
        result[name] = float(mean) if np.ndim(mean) == 0 else mean
    return result


@dataclass(frozen=True)
class Truth:
    spec: ShotSpec
    scaling: Scaling
    coefficients: dict[str, float]
    sds: dict[str, float]
    plateau: float | None = None
    plateau_slope_per_foot: dict[str, float] = field(default_factory=dict)


def truth_from_map(item: Mapping[str, Any], spec: ShotSpec = V1, slopes_per_log_unit: Mapping[str, float] | None = None) -> Truth:
    scaling = scaling_from(item["scaling"])
    coefficients = {name: 0.0 for name in fixed_names(spec)}
    coefficients.update({name: float(value) for name, value in item["coefficients"].items() if name in coefficients})
    for name, value in (slopes_per_log_unit or {}).items():
        coefficients[name] = float(value) * scaling.moments["gap"][1]
    return Truth(spec, scaling, coefficients, {name: float(value) for name, value in item["sds"].items()})


def with_plateau(truth: Truth, plateau: float, slope_per_foot: Mapping[str, float]) -> Truth:
    cleared = {name: (0.0 if name.startswith("phi") else value) for name, value in truth.coefficients.items()}
    return replace(truth, coefficients=cleared, plateau=plateau, plateau_slope_per_foot=dict(slope_per_foot))


def cell_means(frame: pd.DataFrame, values: np.ndarray, rng: np.random.Generator, cells: pd.DataFrame) -> np.ndarray:
    labelled = frame[frame["box"].astype(bool) & frame["contested"].notna()]
    covariate = pd.Series(values, index=frame.index).reindex(labelled.index)
    keys = pd.DataFrame(
        {
            "player_id": labelled["shooterId"].astype(int),
            "label": np.where(labelled["contested"].astype(bool), "contested", "uncontested"),
            "value": np.where(labelled["three"].astype(bool), "three", "two"),
            "covariate": covariate,
        }
    )
    means = keys.groupby(["player_id", "label", "value"])["covariate"].mean()
    result = np.empty(len(cells))
    for row, cell in enumerate(cells.itertuples()):
        key = (int(cell.player_id), cell.label, cell.value)
        if key in means.index:
            result[row] = means[key]
        else:
            pool = means.xs((cell.label, cell.value), level=("label", "value")).to_numpy()
            result[row] = rng.choice(pool) if len(pool) else 0.0
    return result


SCENARIOS = ("plain", "aggregate_gap_shift", "skill_gap_correlation", "location_mix_shift")


def simulate(
    frame: pd.DataFrame, aggregates: Aggregates, truth: Truth, rng: np.random.Generator, scenario: str = "plain", correlation: float = 0.0
) -> tuple[pd.DataFrame, Aggregates]:
    spec, scaling = truth.spec, truth.scaling
    names = fixed_names(spec)
    blocks = block_columns(spec, scaling)
    width = len(names) + sum(len(columns) for columns in blocks.values())
    coefficients = np.zeros(width)
    coefficients[: len(names)] = [truth.coefficients[name] for name in names]
    shot_design = shot_rows(frame, spec, scaling)
    gap = frame[spec.gap_column].to_numpy(dtype=float)
    three = frame["three"].to_numpy(dtype=bool)
    z_gap = _z(scaling, "gap", gap_transform(spec, gap))
    z_hoop = _z(scaling, "log_hoop", np.log(frame[spec.hoop_column].to_numpy(dtype=float)))
    cells = aggregates.cells
    for name in spec.shooter_blocks:
        effects = rng.normal(size=len(scaling.shooters))
        if scenario == "skill_gap_correlation":
            by_player = pd.Series(z_gap).groupby(frame["shooterId"].to_numpy(dtype=int)).mean()
            pool = by_player.to_numpy()
            mean_gap = np.array([by_player.get(player, np.nan) for player in scaling.shooters])
            mean_gap = np.where(np.isfinite(mean_gap), mean_gap, rng.choice(pool, len(mean_gap)))
            standard = (mean_gap - mean_gap.mean()) / mean_gap.std()
            effects = correlation * standard + np.sqrt(1 - correlation**2) * effects
        coefficients[blocks[name]] = truth.sds.get(name, 0.0) * effects
    game_effects = rng.normal(size=frame["gameId"].nunique()) * truth.sds.get("game", 0.0)
    eta = shot_design.matrix @ coefficients + game_effects[pd.factorize(frame["gameId"])[0]]
    if truth.plateau is not None:
        slope = np.where(three, truth.plateau_slope_per_foot.get("three", 0.0), truth.plateau_slope_per_foot.get("two", 0.0))
        capped = np.minimum(gap, truth.plateau)
        eta = eta + slope * (capped - capped.mean())
    simulated = frame.assign(outcome=rng.random(len(frame)) < expit(eta))
    cell_eta = aggregate_rows(aggregates, spec, scaling) @ coefficients
    if scenario == "aggregate_gap_shift":
        phi = np.where(cells["value"] == "three", truth.coefficients.get("phi_three", 0.0), truth.coefficients.get("phi_two", 0.0))
        cell_eta = cell_eta + phi * cell_means(frame, z_gap, rng, cells)
    if scenario == "location_mix_shift":
        cell_eta = cell_eta + np.where(cells["value"] == "two", truth.coefficients["log_hoop"] * cell_means(frame, z_hoop, rng, cells), 0.0)
    counts = rng.binomial(cells["n"].to_numpy(dtype=int), expit(cell_eta))
    return simulated, Aggregates(cells.assign(y=counts.astype(float)), aggregates.dropped)


def map_gate(frame: pd.DataFrame, model: ShotSpec, reference: ShotSpec, aggregates: Aggregates | None, seed: int) -> dict[str, Any]:
    scores: dict[str, list[dict[str, Any]]] = {model.name: [], reference.name: []}
    for game in sorted(frame["gameId"].unique()):
        for spec in (model, reference):
            scores[spec.name].append(map_job(frame, spec, aggregates, game, seed=seed))
    converged = all(item["converged"] and "elpd" in item for items in scores.values() for item in items)
    gate = paired_gate(scores[model.name], scores[reference.name]) if converged else {"passed": False, "difference": float("nan")}
    return {**gate, "converged": converged}


def simulation_job(
    frame: pd.DataFrame,
    aggregates: Aggregates,
    truth: Truth,
    seed: int,
    scenario: str = "plain",
    correlation: float = 0.0,
    population: str = "all",
    model: str = "V1",
    gate: bool = True,
    frozen: bool = False,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    chosen = SPECS[model]
    reference = SPECS[BASELINES[model]]
    simulated, cells = simulate(select(frame, population, truth.spec), aggregates, truth, rng, scenario, correlation)
    full = map_job(simulated, chosen, cells)
    gap_sd = scaling_from(full["scaling"]).moments["gap"][1]
    truth_sd = truth.scaling.moments["gap"][1]
    result: dict[str, Any] = {
        "seed": seed,
        "scenario": scenario,
        "correlation": correlation,
        "population": population,
        "model": model,
        "converged": full["converged"],
        "phi_per_log_unit": {name: full["coefficients"][name] / gap_sd for name in gap_names(chosen)},
        "phi_standard_error_per_log_unit": {name: full["standard_errors"][name] / gap_sd for name in gap_names(chosen)},
        "true_phi_per_log_unit": {name: truth.coefficients.get(name, 0.0) / truth_sd for name in gap_names(chosen)},
        "sds": full["sds"],
    }
    if truth.plateau is None and chosen.gap != "none":
        result["dv_dd"] = average_value_slope(simulated, chosen, scaling_from(full["scaling"]), full["coefficients"])
        result["true_dv_dd"] = average_value_slope(simulated, truth.spec, truth.scaling, truth.coefficients)
    if gate:
        result["gate"] = map_gate(simulated, chosen, reference, cells, seed)
    if frozen:
        estimate = value_frozen.estimate(simulated.assign(outcome=simulated["outcome"].astype(float)))
        result["frozen"] = {key: estimate[key] for key in ("exists", "maximiser", "maximiser_at_end", "gamma", "phi")}
        result["frozen"]["gates"] = {name: bool(item["passed"]) for name, item in estimate["comparisons"].items()}
    return result


def bias_job(
    frame: pd.DataFrame,
    positions: pd.DataFrame,
    aggregates: Aggregates,
    truth: Truth,
    seed: int,
    scale: float = 1.0,
    gate: bool = False,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    simulated, cells = simulate(frame, aggregates, truth, rng)
    moved = perturbed_gap(positions, rng, scale)
    perturbed = simulated.assign(gap=simulated["id"].map(moved).fillna(simulated["gap"]).to_numpy())
    result: dict[str, Any] = {"seed": seed, "scale": scale, "moved_shots": int(simulated["id"].isin(moved.index).sum())}
    for name, data in (("unperturbed", simulated), ("perturbed", perturbed)):
        fit = map_job(data, truth.spec, cells)
        gap_sd = scaling_from(fit["scaling"]).moments["gap"][1]
        entry: dict[str, Any] = {
            "converged": fit["converged"],
            "phi_per_log_unit": {key: fit["coefficients"][key] / gap_sd for key in gap_names(truth.spec)},
            "coefficients": fit["coefficients"],
            "scaling": fit["scaling"],
            "dv_dd": average_value_slope(data, truth.spec, scaling_from(fit["scaling"]), fit["coefficients"]),
        }
        if gate:
            entry["gate"] = map_gate(data, truth.spec, SPECS[BASELINES.get(truth.spec.name, "B0")], cells, seed)
        result[name] = entry
    return result


def coverage_job(frame: pd.DataFrame, aggregates: Aggregates, truth: Truth, seed: int, resamples: int) -> dict[str, Any]:
    if truth.plateau is None:
        raise ValueError("the coverage of the plateau interval needs a truth with a plateau")
    rng = np.random.default_rng(seed)
    simulated, _ = simulate(select(frame, "all", truth.spec), aggregates, truth, rng)
    data = simulated.assign(outcome=simulated["outcome"].astype(float))
    games = np.sort(data["gameId"].unique())
    chosen = games[rng.integers(0, len(games), (resamples, len(games)))]
    result = value_frozen.bootstrap(data, chosen)
    low, high = result["maximiser_interval"]
    return {
        "seed": seed,
        "plateau": float(truth.plateau),
        "resamples": int(resamples),
        "maximiser": value_frozen.profile(data).maximiser,
        "interval": [low, high],
        "covered": bool(low <= truth.plateau <= high),
        "failed_resamples": result["failed_resamples"],
    }
