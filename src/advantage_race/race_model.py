from __future__ import annotations

import math
import time
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro import handlers
from numpyro.infer import MCMC, NUTS, SVI, Trace_ELBO, init_to_median
from numpyro.infer.autoguide import AutoNormal
from numpyro.infer.util import unconstrain_fn
from numpyro.optim import Adam
from scipy.special import logsumexp
from scipy.stats import norm

from advantage_race.closing_model import (
    COVERAGE,
    GELMAN_LOG_SCALE_EFFECT_BOUND,
    INITIAL_FIT_LEARNING_RATE,
    Check,
    Diagnostics,
    HeldOutScore,
    SamplerSettings,
    _check,
    _diagnostics,
    extension_size,
    next_action,
    raised_target,
)
from advantage_race.race_data import BACKCOURT, CAUSES, NONE, at_risk_duration_sd, lagged_source

GROUPS = ("zone", "preceding", "game")
GROUP_COLUMNS = {"zone": "zone", "preceding": "preceding_action", "game": "game_id"}
OUTSIDE_LEVELS = {"zone": (BACKCOURT,)}
LOG_SCALE = GELMAN_LOG_SCALE_EFFECT_BOUND / float(norm.ppf(1 - (1 - COVERAGE) / 2))
SPLINE_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
CATCH_CONTINUOUS = (
    "log_pass_flight_s",
    "pass_distance_tracking",
    "pass_ball_z_max",
    "approach_speed_at_catch",
    "log1p_first_gap",
    "shot_clock",
    "defender_part_at_catch",
)
CATCH_BINARY = ("pass_inbounds", "passer_drove", "shot_clock_missing")
AT_CATCH = (
    "log_pass_flight_s",
    "pass_distance_tracking",
    "pass_ball_z_max",
    "approach_speed_at_catch",
    "pass_inbounds",
    "passer_drove",
    "log1p_first_gap",
    "shot_clock",
    "shot_clock_missing",
)
TIME_ZERO = (
    "log_pass_flight_s",
    "pass_distance_tracking",
    "pass_ball_z_max",
    "log1p_first_gap",
    "defender_part_at_catch",
    "pass_inbounds",
    "passer_drove",
    "shot_clock",
    "shot_clock_missing",
)
SPLINE_COLUMNS = ("rcs_1", "rcs_2", "rcs_3")
ROW_CONTINUOUS = (
    "log1p_gap",
    "closing_speed",
    "defender_part",
    "receiver_part",
    "receiver_speed",
    "receiver_hoopward_speed",
    "log1p_time_since_entry",
    *SPLINE_COLUMNS,
)
LAGGED = ("log1p_gap", "closing_speed", "defender_part", "receiver_part", *SPLINE_COLUMNS)
INTERACTIONS = {"log1p_first_gap_x_time": "log1p_first_gap", "approach_speed_at_catch_x_time": "approach_speed_at_catch"}
RACE_COLUMNS = ("log1p_gap", "closing_speed")
GLOBAL_SITES = ("intercept", "beta", "walk_sd", "zone_sd", "preceding_sd", "game_sd", "smooth_sd")
DRAW_CHUNK = 64


@dataclass(frozen=True)
class RaceSpec:
    name: str
    race: bool = False
    lag: int = 0
    split_closing: bool = False
    spline: bool = False
    time_interaction: bool = False
    receiver: bool = False
    entry: bool = False
    time_since_entry: bool = False
    time_zero: bool = False
    groups: bool = True
    covariates: bool = True

    def columns(self) -> tuple[str, ...]:
        if not self.covariates:
            return ()
        if self.time_zero:
            return TIME_ZERO
        columns = list(AT_CATCH)
        if self.race:
            columns.append("log1p_gap")
            if self.spline:
                columns.extend(SPLINE_COLUMNS)
            columns.extend(("defender_part", "receiver_part") if self.split_closing else ("closing_speed",))
        if self.time_interaction:
            columns.extend(INTERACTIONS)
        if self.receiver:
            columns.extend(("receiver_speed", "receiver_hoopward_speed", "receiver_part"))
        if self.entry:
            columns.append("contested_from_catch")
        if self.time_since_entry:
            columns.append("log1p_time_since_entry")
        return tuple(columns)

    def smooth_columns(self) -> tuple[str, ...]:
        return SPLINE_COLUMNS if self.spline else ()


MODEL_A = RaceSpec("A", race=True)
MODEL_B = RaceSpec("B")
MODEL_B_STAR = RaceSpec("B_star", time_interaction=True)
MODEL_B_REC = RaceSpec("B_rec", receiver=True)
FIRST_TRANSITION = RaceSpec("first_transition")
SECOND_TRANSITION = RaceSpec("second_transition", entry=True)
SECOND_TRANSITION_TIME = RaceSpec("second_transition_time_since_recovery", entry=True, time_since_entry=True)
TIME_ZERO_MODEL = RaceSpec("time_zero", time_zero=True)
NULL_MODEL = RaceSpec("null", groups=False, covariates=False)


def lagged_a(lag: int) -> RaceSpec:
    return RaceSpec(f"A_L{lag}", race=True, lag=lag)


MODEL_A_SPLIT = RaceSpec("A_split", race=True, split_closing=True)
MODEL_A_SPLINE = RaceSpec("A_spline", race=True, spline=True)


@dataclass(frozen=True)
class RaceScaling:
    means: dict[str, float]
    scales: dict[str, float]
    knots: tuple[float, ...]
    time_unit_s: float


@dataclass(frozen=True)
class RaceDesign:
    cause: np.ndarray
    row: np.ndarray
    episode: np.ndarray
    fixed: np.ndarray
    groups: dict[str, np.ndarray]
    columns: tuple[str, ...]
    smooth: tuple[int, ...]
    causes: tuple[str, ...]
    levels: dict[str, tuple[object, ...]]
    episode_ids: tuple[str, ...]
    row_games: np.ndarray
    n_rows: int
    step_s: float

    @property
    def n_causes(self) -> int:
        return len(self.causes)

    @property
    def n_episodes(self) -> int:
        return len(self.episode_ids)

    def select(self, mask: np.ndarray) -> RaceDesign:
        kept = np.unique(self.episode[mask])
        position = np.full(self.n_episodes, -1)
        position[kept] = np.arange(len(kept))
        return replace(
            self,
            cause=self.cause[mask],
            row=self.row[mask],
            episode=position[self.episode[mask]],
            fixed=self.fixed[mask],
            groups={name: codes[mask] for name, codes in self.groups.items()},
            episode_ids=tuple(self.episode_ids[index] for index in kept),
            row_games=self.row_games[mask],
        )


@dataclass(frozen=True)
class ModelShape:
    n_causes: int
    n_fixed: int
    smooth: tuple[int, ...]
    sizes: tuple[int, ...]
    n_rows: int
    step_s: float
    centres: tuple[float, ...]
    walk_scale: float
    group_names: tuple[str, ...] = GROUPS

    @property
    def unpenalised(self) -> tuple[int, ...]:
        return tuple(index for index in range(self.n_fixed) if index not in self.smooth)


@dataclass(frozen=True)
class RaceFit:
    samples: dict[str, np.ndarray]
    diagnostics: Diagnostics
    shape: ModelShape
    n_chains: int

    @property
    def n_draws(self) -> int:
        return len(self.samples["intercept"])


def spline_knots(values: np.ndarray) -> tuple[float, ...]:
    finite = values[np.isfinite(values)]
    return tuple(float(value) for value in np.quantile(finite, SPLINE_QUANTILES))


def restricted_cubic_basis(values: np.ndarray, knots: Sequence[float]) -> np.ndarray:
    points = np.asarray(knots, dtype=float)
    last, before = points[-1], points[-2]
    norm_factor = (last - points[0]) ** 2

    def cube(shift: float) -> np.ndarray:
        return np.maximum(values - shift, 0.0) ** 3

    columns = []
    for knot in points[:-2]:
        term = cube(knot) - cube(before) * (last - knot) / (last - before) + cube(last) * (before - knot) / (last - before)
        columns.append(term / norm_factor)
    return np.column_stack(columns)


def _catch_values(rows: pd.DataFrame, table: pd.DataFrame, name: str) -> np.ndarray:
    return rows["episode_id"].map(table.set_index("episode_id")[name]).to_numpy(dtype=float)


def raw_columns(rows: pd.DataFrame, table: pd.DataFrame, knots: Sequence[float], time_unit_s: float) -> pd.DataFrame:
    log_gap = np.log1p(rows["gap"].to_numpy(dtype=float))
    values: dict[str, np.ndarray] = {
        "log1p_gap": log_gap,
        "closing_speed": rows["approach_speed"].to_numpy(dtype=float),
        "defender_part": rows["defender_part"].to_numpy(dtype=float),
        "receiver_part": rows["receiver_part"].to_numpy(dtype=float),
        "receiver_speed": rows["receiver_speed"].to_numpy(dtype=float),
        "receiver_hoopward_speed": rows["receiver_hoopward_speed"].to_numpy(dtype=float),
        "time_units": rows["time_s"].to_numpy(dtype=float) / time_unit_s,
    }
    if "time_since_entry_s" in rows:
        values["log1p_time_since_entry"] = np.log1p(rows["time_since_entry_s"].to_numpy(dtype=float))
    if "contested_from_catch" in rows:
        values["contested_from_catch"] = rows["contested_from_catch"].to_numpy(dtype=float)
    basis = restricted_cubic_basis(np.nan_to_num(log_gap, nan=float(np.nanmean(log_gap))), knots)
    for position, name in enumerate(SPLINE_COLUMNS):
        values[name] = np.where(np.isfinite(log_gap), basis[:, position], np.nan)
    for name in (*CATCH_CONTINUOUS, *CATCH_BINARY):
        if name in table:
            values[name] = _catch_values(rows, table, name)
    return pd.DataFrame(values, index=rows.index)


def fit_scaling(rows: pd.DataFrame, table: pd.DataFrame, step_s: float) -> RaceScaling:
    time_unit = at_risk_duration_sd(rows, step_s) if rows["row"].max() > 0 else 1.0
    knots = spline_knots(np.log1p(rows["gap"].to_numpy(dtype=float))) if "gap" in rows else ()
    means: dict[str, float] = {}
    scales: dict[str, float] = {}
    for name in CATCH_CONTINUOUS:
        if name in table:
            values = table[name].astype(float)
            means[name] = float(values.mean())
            scales[name] = float(values.std())
    if "gap" in rows:
        raw = raw_columns(rows, table, knots, time_unit)
        for name in ROW_CONTINUOUS:
            if name in raw:
                means[name] = float(raw[name].mean())
                scales[name] = float(raw[name].std())
    return RaceScaling(means, scales, knots, time_unit)


def fit_levels(table: pd.DataFrame) -> dict[str, tuple[object, ...]]:
    return {
        "game": tuple(sorted(table["game_id"].unique())),
        "zone": tuple(sorted(level for level in table["zone"].unique() if level != BACKCOURT)),
        "preceding": tuple(sorted(table["preceding_action"].unique())),
    }


def fit_causes(rows: pd.DataFrame, candidates: Sequence[str] = CAUSES) -> tuple[str, ...]:
    present = set(rows["cause"].unique())
    return tuple(cause for cause in candidates if cause in present)


def group_codes(values: Sequence[object], levels: Sequence[object], outside: Collection[object] = ()) -> np.ndarray:
    index = {level: position for position, level in enumerate(levels)}
    missing = len(levels) + 1
    return np.array([missing if pd.isna(value) or value in outside else index.get(value, len(levels)) for value in values], dtype=np.int32)


def _standardised(raw: pd.DataFrame, scaling: RaceScaling, name: str) -> np.ndarray:
    values = raw[name].to_numpy(dtype=float)
    if name in scaling.scales:
        values = (values - scaling.means[name]) / scaling.scales[name]
    return np.nan_to_num(values, nan=0.0)


def design_columns(rows: pd.DataFrame, table: pd.DataFrame, spec: RaceSpec, scaling: RaceScaling) -> np.ndarray:
    raw = raw_columns(rows, table, scaling.knots, scaling.time_unit_s) if "gap" in rows else pd.DataFrame(index=rows.index)
    if spec.time_zero:
        raw = pd.DataFrame({name: rows[name].to_numpy(dtype=float) for name in TIME_ZERO}, index=rows.index)
    source = lagged_source(rows["row"].to_numpy(), rows["episode_id"].astype(str).to_numpy(), spec.lag) if spec.lag else None
    columns = []
    for name in spec.columns():
        if name in INTERACTIONS:
            columns.append(_standardised(raw, scaling, INTERACTIONS[name]) * raw["time_units"].to_numpy(dtype=float))
            continue
        values = _standardised(raw, scaling, name)
        if source is not None and name in LAGGED:
            values = values[source]
        columns.append(values)
    return np.column_stack(columns) if columns else np.zeros((len(rows), 0))


def build_design(
    rows: pd.DataFrame,
    table: pd.DataFrame,
    spec: RaceSpec,
    scaling: RaceScaling,
    levels: Mapping[str, tuple[object, ...]],
    causes: Sequence[str],
    n_rows: int,
    step_s: float,
) -> RaceDesign:
    ordered = rows.sort_values(["episode_id", "row"]).reset_index(drop=True)
    episode_ids, episode = np.unique(ordered["episode_id"].astype(str).to_numpy(), return_inverse=True)
    order = np.argsort(episode, kind="stable")
    ordered = ordered.iloc[order].reset_index(drop=True)
    episode = episode[order]
    index = {cause: position + 1 for position, cause in enumerate(causes)}
    unknown = set(ordered["cause"].unique()) - set(causes) - {NONE, "censored"}
    if unknown:
        raise ValueError(f"causes {sorted(unknown)} are not in the model's causes {tuple(causes)}")
    catch = table.set_index("episode_id")
    groups = {
        group: group_codes(ordered["episode_id"].map(catch[GROUP_COLUMNS[group]]).to_numpy(), levels[group], OUTSIDE_LEVELS.get(group, ()))
        for group in (GROUPS if spec.groups else ())
    }
    columns = spec.columns()
    return RaceDesign(
        cause=np.array([index.get(cause, 0) for cause in ordered["cause"]], dtype=np.int32),
        row=ordered["row"].to_numpy(dtype=np.int32),
        episode=episode.astype(np.int32),
        fixed=design_columns(ordered, table, spec, scaling),
        groups=groups,
        columns=columns,
        smooth=tuple(columns.index(name) for name in spec.smooth_columns()),
        causes=tuple(causes),
        levels=dict(levels),
        episode_ids=tuple(str(value) for value in episode_ids),
        row_games=ordered["game_id"].to_numpy(),
        n_rows=int(n_rows),
        step_s=float(step_s),
    )


def model_shape(design: RaceDesign, time_unit_s: float) -> ModelShape:
    counts = np.bincount(design.cause, minlength=design.n_causes + 1).astype(float)
    if (counts[1:] == 0).any():
        raise ValueError(f"a modelled cause has no event: {dict(zip(design.causes, counts[1:], strict=True))}")
    return ModelShape(
        n_causes=design.n_causes,
        n_fixed=design.fixed.shape[1],
        smooth=design.smooth,
        sizes=tuple(len(design.levels[group]) for group in design.groups),
        n_rows=design.n_rows,
        step_s=design.step_s,
        centres=tuple(float(value) for value in np.log(counts[1:] / counts[0])),
        walk_scale=LOG_SCALE / math.sqrt(time_unit_s),
        group_names=tuple(design.groups),
    )


def model_data(design: RaceDesign) -> dict[str, jnp.ndarray]:
    return {
        "row": jnp.asarray(np.minimum(design.row, design.n_rows - 1)),
        "fixed": jnp.asarray(design.fixed),
        "cause": jnp.asarray(design.cause),
        **{group: jnp.asarray(codes) for group, codes in design.groups.items()},
    }


def _coefficients(shape: ModelShape, beta: jnp.ndarray, smooth: jnp.ndarray | None) -> jnp.ndarray:
    if not shape.smooth:
        return beta
    columns = []
    unpenalised = {index: position for position, index in enumerate(shape.unpenalised)}
    penalised = {index: position for position, index in enumerate(shape.smooth)}
    for index in range(shape.n_fixed):
        columns.append(beta[:, unpenalised[index]] if index in unpenalised else smooth[:, penalised[index]])
    return jnp.stack(columns, axis=1)


def race_model(data: Mapping[str, jnp.ndarray], shape: ModelShape) -> None:
    n_causes = shape.n_causes
    intercept = numpyro.sample("intercept", dist.Normal(jnp.asarray(shape.centres), LOG_SCALE).to_event(1))
    beta = jnp.zeros((n_causes, 0))
    if shape.unpenalised:
        beta = numpyro.sample("beta", dist.Normal(0.0, LOG_SCALE).expand([n_causes, len(shape.unpenalised)]).to_event(2))
    smooth = None
    if shape.smooth:
        smooth_sd = numpyro.sample("smooth_sd", dist.HalfNormal(LOG_SCALE).expand([n_causes]).to_event(1))
        smooth_z = numpyro.sample("smooth_z", dist.Normal(0.0, 1.0).expand([n_causes, len(shape.smooth)]).to_event(2))
        smooth = smooth_z * smooth_sd[:, None]
    baseline = intercept[:, None] * jnp.ones((1, shape.n_rows))
    if shape.n_rows > 1:
        walk_sd = numpyro.sample("walk_sd", dist.HalfNormal(shape.walk_scale).expand([n_causes]).to_event(1))
        walk_z = numpyro.sample("walk_z", dist.Normal(0.0, 1.0).expand([n_causes, shape.n_rows - 1]).to_event(2))
        steps = walk_z * walk_sd[:, None] * math.sqrt(shape.step_s)
        baseline = baseline + jnp.concatenate([jnp.zeros((n_causes, 1)), jnp.cumsum(steps, axis=1)], axis=1)
    eta = baseline[:, data["row"]].T + data["fixed"] @ _coefficients(shape, beta, smooth).T
    for group, size in zip(shape.group_names, shape.sizes, strict=True):
        sd = numpyro.sample(f"{group}_sd", dist.HalfNormal(LOG_SCALE).expand([n_causes]).to_event(1))
        unseen = numpyro.sample(f"{group}_znew", dist.Normal(0.0, 1.0).expand([n_causes]).to_event(1))
        if size >= 2:
            seen = numpyro.sample(f"{group}_zsum", dist.ZeroSumNormal(1.0, event_shape=(size,)).expand([n_causes]).to_event(1))
        else:
            seen = jnp.zeros((n_causes, size))
        effect = sd[:, None] * jnp.concatenate([seen, unseen[:, None], jnp.zeros((n_causes, 1))], axis=1)
        eta = eta + effect[:, data[group]].T
    logits = jnp.concatenate([jnp.zeros((eta.shape[0], 1)), eta], axis=1)
    observed = jnp.take_along_axis(jax.nn.log_softmax(logits, axis=1), data["cause"][:, None], axis=1)
    numpyro.factor("likelihood", observed.sum())


def initial_values(arguments: tuple[object, ...], settings: SamplerSettings) -> dict[str, jnp.ndarray]:
    guide = AutoNormal(race_model, init_loc_fn=init_to_median)
    svi = SVI(race_model, guide, Adam(INITIAL_FIT_LEARNING_RATE), Trace_ELBO())
    fit_key, draw_key = jax.random.split(jax.random.PRNGKey(settings.seed))
    result = svi.run(fit_key, settings.initial_fit_steps, *arguments, progress_bar=False)
    starts = []
    for key in jax.random.split(draw_key, settings.chains):
        with handlers.seed(rng_seed=key), handlers.substitute(data=result.params):
            values = guide(*arguments)
        starts.append(unconstrain_fn(race_model, arguments, {}, values))
    if settings.chains == 1:
        return starts[0]
    return {name: jnp.stack([start[name] for start in starts]) for name in starts[0]}


def dense_sites(shape: ModelShape) -> tuple[str, ...]:
    present = {"intercept", *(f"{group}_sd" for group in shape.group_names)}
    if shape.unpenalised:
        present.add("beta")
    if shape.n_rows > 1:
        present.add("walk_sd")
    if shape.smooth:
        present.add("smooth_sd")
    return tuple(name for name in GLOBAL_SITES if name in present)


def _sample(
    arguments: tuple[object, ...], settings: SamplerSettings, target_accept: float, started: float, history: list[Check]
) -> tuple[dict[str, np.ndarray], Diagnostics]:
    shape = arguments[1]
    mcmc = MCMC(
        NUTS(race_model, target_accept_prob=target_accept, dense_mass=[dense_sites(shape)]),
        num_warmup=settings.warmup,
        num_samples=settings.draws,
        num_chains=settings.chains,
        chain_method=settings.chain_method,
        progress_bar=False,
    )
    mcmc.run(
        jax.random.PRNGKey(settings.seed),
        *arguments,
        init_params=initial_values(arguments, settings),
        extra_fields=("diverging", "num_steps", "potential_energy"),
    )
    batches = [mcmc.get_samples(group_by_chain=True)]
    extras = [mcmc.get_extra_fields(group_by_chain=True)]
    while True:
        grouped = {name: np.concatenate([np.asarray(batch[name]) for batch in batches], axis=1) for name in batches[0]}
        divergences = int(sum(np.asarray(extra["diverging"]).sum() for extra in extras))
        steps = float(np.mean(np.concatenate([np.asarray(extra["num_steps"]).ravel() for extra in extras])))
        energy = np.concatenate([np.asarray(extra["potential_energy"]) for extra in extras], axis=1).mean(axis=1)
        diagnostics = _diagnostics(grouped, divergences, time.perf_counter() - started, steps, target_accept, energy, settings)
        action = next_action(diagnostics, settings)
        history.append(_check(diagnostics, action))
        if action != "extend":
            return grouped, replace(diagnostics, outcome=action)
        mcmc.post_warmup_state = mcmc.last_state
        mcmc.num_samples = extension_size(diagnostics, settings)
        mcmc.run(mcmc.post_warmup_state.rng_key, *arguments, extra_fields=("diverging", "num_steps", "potential_energy"))
        batches.append(mcmc.get_samples(group_by_chain=True))
        extras.append(mcmc.get_extra_fields(group_by_chain=True))


def fit_race_nuts(design: RaceDesign, shape: ModelShape, settings: SamplerSettings) -> RaceFit:
    arguments = (model_data(design), shape)
    started = time.perf_counter()
    target_accept = settings.target_accept
    history: list[Check] = []
    grouped, diagnostics = _sample(arguments, settings, target_accept, started, history)
    while diagnostics.outcome == "raise_target":
        target_accept = raised_target(target_accept)
        grouped, diagnostics = _sample(arguments, settings, target_accept, started, history)
    diagnostics = replace(diagnostics, history=tuple(history))
    return RaceFit(
        samples={name: values.reshape(values.shape[0] * values.shape[1], *values.shape[2:]) for name, values in grouped.items()},
        diagnostics=diagnostics,
        shape=shape,
        n_chains=settings.chains,
    )


Params = dict[str, np.ndarray]


def _baseline(intercept: np.ndarray, walk_sd: np.ndarray | None, walk_z: np.ndarray | None, step_s: float, n_rows: int) -> np.ndarray:
    baseline = np.repeat(intercept[:, :, None], n_rows, axis=2)
    if walk_sd is None or walk_z is None:
        return baseline
    steps = walk_z * walk_sd[:, :, None] * math.sqrt(step_s)
    return baseline + np.concatenate([np.zeros((*steps.shape[:2], 1)), np.cumsum(steps, axis=2)], axis=2)


def nuts_params(fit: RaceFit, indices: np.ndarray | None = None) -> Params:
    chosen = np.arange(fit.n_draws) if indices is None else indices
    samples = {name: np.asarray(values)[chosen] for name, values in fit.samples.items()}
    shape = fit.shape
    params: Params = {
        "baseline": _baseline(samples["intercept"], samples.get("walk_sd"), samples.get("walk_z"), shape.step_s, shape.n_rows),
    }
    beta = samples["beta"] if "beta" in samples else np.zeros((len(chosen), shape.n_causes, 0))
    if shape.smooth:
        smooth = samples["smooth_z"] * samples["smooth_sd"][:, :, None]
        coefficients = np.zeros((len(chosen), shape.n_causes, shape.n_fixed))
        coefficients[:, :, list(shape.unpenalised)] = beta
        coefficients[:, :, list(shape.smooth)] = smooth
        params["coefficients"] = coefficients
    else:
        params["coefficients"] = beta
    for group, size in zip(shape.group_names, shape.sizes, strict=True):
        sd = samples[f"{group}_sd"]
        seen = samples[f"{group}_zsum"] if f"{group}_zsum" in samples else np.zeros((len(chosen), shape.n_causes, size))
        unseen = samples[f"{group}_znew"][:, :, None]
        params[group] = sd[:, :, None] * np.concatenate([seen, unseen, np.zeros_like(unseen)], axis=2)
        params[f"{group}_sd"] = sd
    return params


def subset_params(params: Params, indices: np.ndarray) -> Params:
    return {name: values[indices] for name, values in params.items()}


def n_param_draws(params: Params) -> int:
    return int(params["baseline"].shape[0])


def logits(params: Params, design: RaceDesign) -> np.ndarray:
    rows = np.minimum(design.row, params["baseline"].shape[2] - 1)
    eta = np.transpose(params["baseline"][:, :, rows], (0, 2, 1))
    eta = eta + np.einsum("np,skp->snk", design.fixed, params["coefficients"])
    for group in GROUPS:
        if group in params and group in design.groups:
            eta = eta + np.transpose(params[group][:, :, design.groups[group]], (0, 2, 1))
    return np.concatenate([np.zeros((*eta.shape[:2], 1)), eta], axis=2)


def log_probabilities(params: Params, design: RaceDesign) -> np.ndarray:
    values = logits(params, design)
    return values - logsumexp(values, axis=2, keepdims=True)


def row_log_likelihood(params: Params, design: RaceDesign) -> np.ndarray:
    pieces = []
    for low in range(0, n_param_draws(params), DRAW_CHUNK):
        chunk = subset_params(params, np.arange(low, min(low + DRAW_CHUNK, n_param_draws(params))))
        probabilities = log_probabilities(chunk, design)
        pieces.append(np.take_along_axis(probabilities, design.cause[None, :, None].repeat(len(probabilities), axis=0), axis=2)[:, :, 0])
    return np.concatenate(pieces, axis=0)


def episode_starts(design: RaceDesign) -> np.ndarray:
    if np.any(np.diff(design.episode) < 0):
        raise ValueError("design rows must be grouped by episode")
    return np.flatnonzero(np.r_[True, np.diff(design.episode) != 0])


def catch_log_likelihood(params: Params, design: RaceDesign) -> np.ndarray:
    return np.add.reduceat(row_log_likelihood(params, design), episode_starts(design), axis=1)


def averaged_score(terms: np.ndarray) -> HeldOutScore:
    n_draws = terms.shape[0]
    log_mean = logsumexp(terms, axis=0) - np.log(n_draws)
    log_square = logsumexp(2 * terms, axis=0) - np.log(n_draws)
    relative_variance = np.maximum(np.expm1(log_square - 2 * log_mean), 0.0)
    return HeldOutScore(np.asarray(log_mean), np.sqrt(relative_variance / n_draws))


def held_out_score(params: Params, design: RaceDesign) -> HeldOutScore:
    return averaged_score(catch_log_likelihood(params, design))


def hazards(params: Params, design: RaceDesign) -> np.ndarray:
    return np.exp(log_probabilities(params, design))[:, :, 1:]


def grid_design(template: RaceDesign, fixed: np.ndarray, rows: np.ndarray, groups: Mapping[str, np.ndarray]) -> RaceDesign:
    n = len(rows)
    return replace(
        template,
        cause=np.zeros(n, dtype=np.int32),
        row=np.asarray(rows, dtype=np.int32),
        episode=np.zeros(n, dtype=np.int32),
        fixed=np.asarray(fixed, dtype=float),
        groups={group: np.asarray(groups[group], dtype=np.int32) for group in template.groups},
        episode_ids=("grid",),
        row_games=np.zeros(n, dtype=object),
    )


def unseen_code(levels: Mapping[str, tuple[object, ...]], group: str) -> int:
    return len(levels[group])


def missing_code(levels: Mapping[str, tuple[object, ...]], group: str) -> int:
    return len(levels[group]) + 1


def population_codes(levels: Mapping[str, tuple[object, ...]], n: int, overrides: Mapping[str, int] | None = None) -> dict[str, np.ndarray]:
    codes = {group: np.full(n, missing_code(levels, group), dtype=np.int32) for group in GROUPS}
    for group, level in (overrides or {}).items():
        codes[group] = np.full(n, level, dtype=np.int32)
    return codes


def log_prior(fit: RaceFit) -> np.ndarray:
    shape = fit.shape
    samples = fit.samples
    total = np.asarray(dist.Normal(jnp.asarray(shape.centres), LOG_SCALE).to_event(1).log_prob(jnp.asarray(samples["intercept"])))
    if "beta" in samples:
        total = total + np.asarray(dist.Normal(0.0, LOG_SCALE).log_prob(jnp.asarray(samples["beta"]))).sum(axis=(1, 2))
    if "walk_sd" in samples:
        total = total + np.asarray(dist.HalfNormal(shape.walk_scale).log_prob(jnp.asarray(samples["walk_sd"]))).sum(axis=1)
    for name in ("zone_sd", "preceding_sd", "game_sd", "smooth_sd"):
        if name in samples:
            total = total + np.asarray(dist.HalfNormal(LOG_SCALE).log_prob(jnp.asarray(samples[name]))).sum(axis=1)
    return total


def thinned_indices(fit: RaceFit, settings: SamplerSettings) -> np.ndarray:
    n_draws = min(max(1, int(np.floor(fit.diagnostics.min_ess_bulk))), settings.chains * settings.draws)
    if n_draws >= fit.n_draws:
        return np.arange(fit.n_draws)
    return np.unique(np.linspace(0, fit.n_draws - 1, n_draws).round().astype(int))
