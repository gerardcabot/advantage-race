from __future__ import annotations

import hashlib
import json
import multiprocessing
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from advantage_race import closing_report, race_report, robust_extras, robust_model, robust_rules, robust_tasks
from advantage_race.closing_model import ModelSpec, PriorScales, SamplerSettings
from advantage_race.closing_report import _initialise_worker, _jsonable, logo_spec
from advantage_race.io_utils import write_text_atomic
from advantage_race.robust_model import ErrorModel, ErrorTruth, RobustFit
from advantage_race.robust_tasks import (
    PRIMARY_SHAPE,
    R0,
    R2,
    R2_WITHOUT_GAMMA,
    VELOCITY_SHAPE,
    FitTask,
    LogoTask,
    RobustData,
    SimulationTask,
    Variant,
    error_models,
    fit_row,
    posterior_medians,
    run_fit_task,
    run_logo_task,
    run_simulation_task,
)
from advantage_race.value_report import WORKER_HASH_SEED, fixed_hash_seed

ROBUST_VERSION = 1
PHASES = ("0", "A1", "A2", "A3", "B", "C")
SIMULATION_SEEDS = 3
S_ID3_VARIANCE_STEP = 0.30
S_ID3_QUANTILE = 0.75
S_E3_LENGTH_S = 0.32
PACKAGE = Path(__file__).parent


def source_files() -> tuple[Path, ...]:
    return tuple(sorted(PACKAGE.glob("robust_*.py")))


def reporting_source_files() -> tuple[Path, ...]:
    model = set(robust_tasks.model_source_files())
    return tuple(path for path in source_files() if path not in model)


def code_digest() -> str:
    return hashlib.sha256(b"".join(path.read_bytes() for path in source_files())).hexdigest()[:16]


def _digest(payload: object) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class RobustConfig:
    settings: SamplerSettings
    workers: int
    phases: tuple[str, ...]
    selected: str | None = None
    force_select: bool = False


Pending = dict[tuple[str, ...], tuple[Callable[[Any], dict[str, Any]], Any, Path]]


class TaskFailure(RuntimeError):
    pass


def execute(pending: Pending, workers: int, chains: int, progress: Callable[[str], None]) -> dict[tuple[str, ...], dict[str, Any]]:
    results = {label: json.loads(path.read_text()) for label, (_, _, path) in pending.items() if path.is_file()}
    to_run = {label: task for label, task in pending.items() if label not in results}
    progress(f"tasks: {len(results)} cached, {len(to_run)} to run")
    if not to_run:
        return results
    failures: dict[tuple[str, ...], str] = {}
    context = multiprocessing.get_context("spawn")
    with (
        fixed_hash_seed(WORKER_HASH_SEED),
        ProcessPoolExecutor(workers, mp_context=context, initializer=_initialise_worker, initargs=(chains,), max_tasks_per_child=1) as pool,
    ):
        futures: dict[Future[dict[str, Any]], tuple[str, ...]] = {
            pool.submit(function, argument): label for label, (function, argument, _) in to_run.items()
        }
        for future in as_completed(futures):
            label = futures[future]
            try:
                item = {**future.result(), "written_at_unix_s": time.time()}
            except Exception as error:
                failures[label] = repr(error)
                progress(f"{' '.join(label)}: failed with {error!r}")
                continue
            write_text_atomic(to_run[label][2], json.dumps(item, default=str))
            results[label] = item
            progress(progress_line(label, item))
    if failures:
        raise TaskFailure(f"{len(failures)} task(s) failed; finished tasks are cached: {failures}")
    return results


def collect(pending: Pending) -> dict[tuple[str, ...], dict[str, Any]]:
    return {label: json.loads(path.read_text()) for label, (_, _, path) in pending.items() if path.is_file()}


def progress_line(label: tuple[str, ...], item: Mapping[str, Any]) -> str:
    diagnostics = item.get("diagnostics", {})
    text = " ".join(label)
    if item.get("failed"):
        text += f": outcome=exception error={item.get('error')}"
    elif diagnostics:
        text += (
            f": outcome={diagnostics['outcome']} rhat={diagnostics['max_rhat']:.4f} ess_bulk={diagnostics['min_ess_bulk']:.0f} "
            f"div={diagnostics['divergences']} draws/chain={diagnostics['draws_per_chain']} runtime_s={diagnostics['runtime_s']:.0f}"
        )
    if "elpd" in item:
        text += f" elpd={item['elpd']:.1f}"
    return text


@dataclass
class Run:
    cache_dir: Path
    data: RobustData
    config: RobustConfig
    progress: Callable[[str], None]

    def identity(self) -> dict[str, Any]:
        return {
            "version": ROBUST_VERSION,
            "model_code": robust_tasks.model_digest(),
            "closing_code": closing_report.code_digest(),
            "mode": self.data.mode,
            "data": list(self.data.keys),
            "settings": asdict(self.config.settings),
        }

    def directory(self) -> Path:
        return self.cache_dir / ("closing" if self.data.mode == "real" else "robust_synthetic") / "robust"

    def path(self, kind: str, key: object, suffix: str = "json") -> Path:
        return (
            self.directory()
            / ("tasks" if suffix == "json" else "draws")
            / f"{kind}_{_digest({**self.identity(), 'kind': kind, 'key': key})}.{suffix}"
        )

    def run(self, pending: Pending, run_now: bool) -> dict[tuple[str, ...], dict[str, Any]]:
        if not run_now:
            return collect(pending)
        return execute(pending, self.config.workers, self.config.settings.chains, self.progress)

    def fit(
        self, label: str, variant: Variant, error: ErrorModel, lambda_max: float, detailed: bool, shape: str = PRIMARY_SHAPE
    ) -> Pending:
        spec = ModelSpec(shape=shape)
        key = {"label": label, "error": error.describe(), "lambda_max": lambda_max, "shape": shape}
        task = FitTask(
            label,
            variant.arrays,
            variant.scales,
            spec,
            error,
            lambda_max,
            self.config.settings,
            detailed,
            self.path("draws", key, "npz"),
            self.data.prepared if detailed else None,
            variant.priors,
        )
        return {("fit", label): (run_fit_task, task, self.path("fit", key))}

    def logo(self, label: str, error: ErrorModel, lambda_max: float) -> Pending:
        pending: Pending = {}
        spec = logo_spec(ModelSpec(shape=PRIMARY_SHAPE))
        for game, (train, test) in self.data.folds.items():
            key = {"label": label, "game": game, "error": error.describe(), "lambda_max": lambda_max}
            task = LogoTask(label, game, train, test, spec, error, lambda_max, self.config.settings)
            pending[("logo", label, str(game))] = (run_logo_task, task, self.path("logo", key))
        return pending


def phase_zero(run: Run, run_now: bool) -> dict[str, Any]:
    path = run.path("phase0", "lambda_max_and_redetection")
    if path.is_file():
        return json.loads(path.read_text())
    if not run_now or run.data.lambda_inputs is None:
        return {}
    run.progress("phase 0: lambda_max (100 innovation seeds, brentq) and the re-detection jump")
    inputs = run.data.lambda_inputs()
    bound = robust_extras.lambda_max(inputs["data"], inputs["target"], inputs["step_s"], range(robust_extras.LAMBDA_MAX_SEEDS))
    table = run.data.redetection_inputs() if run.data.redetection_inputs is not None else pd.DataFrame()
    result = {
        "lambda_max": bound,
        "redetection_jump": robust_extras.redetection_jump(table) if len(table) else [],
        "extrapolated_median_sigma_ft": robust_extras.extrapolated_sigma(table) if len(table) else float("nan"),
        "written_at_unix_s": time.time(),
    }
    write_text_atomic(path, json.dumps(_jsonable(result)))
    return result


def r0_row(run: Run, run_now: bool) -> dict[str, Any] | None:
    if run.data.r0_fit is not None:
        robust = RobustFit(robust_model.with_error_constants(run.data.r0_fit, R0), R0, 0.0, run.data.full.scales)
        return {"label": "R0", **fit_row(robust, run.data.full.arrays, True, run.data.prepared)}
    results = run.run(run.fit("R0", run.data.full, R0, 0.0, True), run_now)
    return results.get(("fit", "R0"))


def stored_draws(run: Run, label: str, lambda_max: float) -> tuple[dict[str, Any], dict[str, np.ndarray]] | None:
    key = {"label": label, "error": error_models(lambda_max)[label].describe(), "lambda_max": lambda_max, "shape": PRIMARY_SHAPE}
    path = run.path("draws", key, "npz")
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as stored:
        metadata = json.loads(str(stored["metadata"]))
        arrays = {name: stored[name] for name in stored.files if name != "metadata"}
    return metadata, arrays


def spec_from(metadata: Mapping[str, Any]) -> ModelSpec:
    return ModelSpec(
        **{
            **metadata,
            "groups": tuple(metadata["groups"]),
            "centred_groups": tuple(tuple(pair) for pair in metadata["centred_groups"]),
        }
    )


def truth_params(run: Run, label: str, lambda_max: float) -> tuple[dict[str, np.ndarray], PriorScales] | None:
    found = stored_draws(run, label, lambda_max)
    if found is None:
        return None
    metadata, arrays = found
    draws = {name.removeprefix("global/"): values for name, values in arrays.items() if name.startswith("global/")}
    return posterior_medians(draws, spec_from(metadata["spec"])), PriorScales(**metadata["priors"])


def truncation(run: Run, lambda_max: float) -> dict[str, Any]:
    found = stored_draws(run, "R2", lambda_max)
    if found is None:
        return {"passed": False, "reason": "R2's draws file is missing"}
    _, arrays = found
    quantities = {name.removeprefix("typical/"): values for name, values in arrays.items() if name.startswith("typical/")}
    scale = arrays[f"global/{robust_model.LAMBDA_SITE}"]
    return robust_rules.truncation_check(scale, quantities, robust_model.DOCUMENTED_SCALE, lambda_max)


def simulation_truth(rows: Mapping[str, Mapping[str, Any]]) -> str | None:
    if "R2" not in rows:
        return None
    return "R2" if rows["R2"]["diagnostics"]["passed"] else "R3"


def simulation_rows(kappa: float, gamma: float) -> dict[str, tuple[ErrorTruth, ErrorModel]]:
    return {
        "S-ID0": (ErrorTruth(kappa, 0.0, gamma), R2),
        "S-ID1": (ErrorTruth(kappa, robust_model.DOCUMENTED_SCALE, gamma), R2),
        "S-B0": (ErrorTruth(kappa, 0.0, gamma), R0),
        "S-B1": (ErrorTruth(kappa, robust_model.DOCUMENTED_SCALE, gamma), R0),
        "S-ID2": (ErrorTruth(kappa, 0.0, gamma), R2_WITHOUT_GAMMA),
        "S-ID3": (ErrorTruth(kappa, 0.0, 0.0, S_ID3_VARIANCE_STEP, S_ID3_QUANTILE), R2),
    }


def simulation_pending(run: Run, lambda_max: float, truth_label: str) -> Pending:
    found = truth_params(run, truth_label, lambda_max)
    if found is None:
        raise FileNotFoundError(f"{truth_label}'s full-data fit is cached but its draws file is missing; the simulations need it")
    params, priors = found
    kappa = float(params[robust_model.KAPPA_SITE])
    gamma = float(params[robust_model.GAMMA_SITE])
    spec = ModelSpec(shape=PRIMARY_SHAPE)
    pending: Pending = {}
    for name, (truth, fitted_with) in simulation_rows(kappa, gamma).items():
        for seed in range(SIMULATION_SEEDS):
            pending.update(
                simulation_task(
                    run, name, seed, params, priors, spec, truth, (truth.kappa, truth.scale), fitted_with, lambda_max, truth_label
                )
            )
    return pending


def simulation_task(
    run: Run,
    name: str,
    seed: int,
    params: dict[str, np.ndarray],
    priors: PriorScales,
    spec: ModelSpec,
    truth: ErrorTruth,
    filter_error: tuple[float, float],
    fitted_with: ErrorModel,
    lambda_max: float,
    truth_label: str,
) -> Pending:
    key = {"row": name, "seed": seed, "truth": asdict(truth), "fitted": fitted_with.describe(), "truth_label": truth_label}
    task = SimulationTask(
        name, seed, params, priors, run.data.full, spec, truth, filter_error, fitted_with, lambda_max, run.config.settings
    )
    return {("sim", name, str(seed)): (run_simulation_task, task, run.path("sim", key))}


def by_row(results: Mapping[tuple[str, ...], Mapping[str, Any]], kind: str) -> dict[str, list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for label, item in results.items():
        if label[0] == kind:
            grouped.setdefault(label[1], []).append(item)
    return grouped


def seed_fit(item: Mapping[str, Any]) -> robust_rules.SeedFit:
    return robust_rules.SeedFit.from_draws(int(item["seed"]), bool(item["converged"]), np.asarray(item["lambda_draws"], dtype=float))


def seed_fits(items: Sequence[Mapping[str, Any]]) -> list[robust_rules.SeedFit]:
    return [seed_fit(item) for item in items]


def bias_section(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    section: dict[str, Any] = {}
    for name in ("S-B0", "S-B1"):
        items = [item for item in rows.get(name, []) if item["converged"]]
        section[name] = {
            quantity: robust_rules.bias(
                [item["typical"][f"{quantity}_median"] for item in items],
                float(np.mean([item["truth"][quantity] for item in items])) if items else float("nan"),
            )
            for quantity in robust_rules.CURVE_QUANTITIES
        }
        fitted = [item for item in rows.get(name, []) if "typical" in item]
        section[name]["band_b_pass"] = [
            bool(item["typical"]["amplitude_ft_low"] > robust_rules.band_b(item["median_sigma_ft"])) for item in fitted
        ]
        section[name]["truth_band_a_ft"] = [robust_rules.band_a(item["truth_kappa"], item["median_sigma_ft"]) for item in fitted]
        section[name]["failed_seeds"] = sorted(int(item["seed"]) for item in rows.get(name, []) if not item["converged"])
    section["S-B1 - S-B0"] = {
        quantity: section["S-B1"][quantity]["mean"] - section["S-B0"][quantity]["mean"] for quantity in robust_rules.CURVE_QUANTITIES
    }
    section["sentence"] = robust_rules.bias_sentence(section["S-B0"], section["S-B1"], SIMULATION_SEEDS)
    return section


def logo_section(
    results: Mapping[tuple[str, ...], Mapping[str, Any]], r0_folds: Mapping[int, Mapping[str, Any]], expected: int
) -> dict[str, Any]:
    per_label: dict[str, dict[int, Mapping[str, Any]]] = {}
    for label, item in results.items():
        if label[0] == "logo":
            per_label.setdefault(label[1], {})[int(label[2])] = item
    if r0_folds and "R0" not in per_label:
        per_label["R0"] = dict(r0_folds)
    scores = {name: {game: float(item["elpd"]) for game, item in items.items()} for name, items in per_label.items()}
    complete = {name: len(items) == expected for name, items in per_label.items()}
    section: dict[str, Any] = {
        "expected_folds": expected,
        "per_game": scores,
        "folds": {name: len(items) for name, items in per_label.items()},
        "complete": complete,
        "folds_converged": {
            name: bool(complete[name] and all(item["diagnostics"]["passed"] for item in items.values()))
            for name, items in per_label.items()
        },
        "leverage": {
            name: {game: item["typical"] for game, item in items.items() if item.get("typical")} for name, items in per_label.items()
        },
    }
    for model, reference in (("R1", "R0"), ("R2", "R1")):
        if complete.get(model) and complete.get(reference):
            section[f"{model} - {reference}"] = robust_rules.paired(scores[model], scores[reference])
    return section


def chain_summaries(rows: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, robust_rules.Summary3]]:
    return {
        quantity: {name: robust_rules.Summary3.of(rows[name]["typical"], quantity) for name in robust_rules.CHAIN if name in rows}
        for quantity in robust_rules.CURVE_QUANTITIES
    }


def gate_rows(rows: Mapping[str, Mapping[str, Any]], logo: Mapping[str, Any], median_sigma: float) -> dict[str, Any]:
    gates = {}
    for name, row in rows.items():
        if name == "R1_0" or row.get("failed"):
            continue
        kappa = float(row["parameters"].get(robust_model.KAPPA_SITE, [1.0, 1.0, 1.0])[1])
        folds = logo["folds_converged"].get(name) if logo["complete"].get(name) else None
        gates[name] = robust_rules.gate_checks(row, kappa, median_sigma, folds)
    return gates


def end_states(rows: Mapping[str, Mapping[str, Any]], gates: Mapping[str, Any]) -> dict[str, dict[str, bool]]:
    states = {}
    for name in robust_rules.ENDS:
        if name not in rows:
            continue
        gate = gates.get(name)
        states[name] = {
            "converged": robust_rules.converged(rows[name]),
            "passes_full_data_checks": bool(gate is not None and all(gate["checks"][check] for check in robust_rules.CHECK_NAMES[:3])),
        }
    return states


def fold_state(logo: Mapping[str, Any], name: str) -> bool | None:
    return logo["folds_converged"][name] if logo["complete"].get(name) else None


def selection(rows: Mapping[str, Mapping[str, Any]], logo: Mapping[str, Any], gates: Mapping[str, Any], read: bool) -> dict[str, Any]:
    r1_folds = fold_state(logo, "R1") if logo["complete"].get("R0") else None
    chosen = robust_rules.select_error_model(
        bool(rows.get("R1", {}).get("diagnostics", {}).get("passed", False)),
        r1_folds,
        logo.get("R1 - R0"),
        bool(rows.get("R2", {}).get("diagnostics", {}).get("passed", False)),
        fold_state(logo, "R2"),
        logo.get("R2 - R1"),
        read,
    )
    model = chosen["selected"]
    if model is not None and model in rows and model in gates:
        chosen["sentence"] = robust_rules.readme_model_sentence(model, rows[model], gates[model])
    return chosen


def summarise(
    run: Run, phase0: Mapping[str, Any], rows: Mapping[str, Mapping[str, Any]], results: Mapping[tuple[str, ...], Mapping[str, Any]]
) -> dict[str, Any]:
    logo = logo_section(results, run.data.r0_logo, len(run.data.folds))
    valid = {name: row for name, row in rows.items() if not row.get("failed")}
    gates = gate_rows(valid, logo, run.data.median_sigma)
    sims = by_row(results, "sim")
    bound = float(phase0["lambda_max"]["lambda_max"]) if phase0.get("lambda_max") else float("nan")
    models = {name: {**row, "gate_checks": gates.get(name)} for name, row in rows.items()}
    if "R2" in valid:
        models["R2"]["truncation"] = truncation(run, bound)
    summary: dict[str, Any] = {
        "version": ROBUST_VERSION,
        "run_key": _digest(run.identity()),
        "code": code_digest(),
        "model_code": robust_tasks.model_digest(),
        "closing_code": closing_report.code_digest(),
        "race_code": race_report.code_digest(),
        "mode": run.data.mode,
        "settings": asdict(run.config.settings),
        "simulation_seeds": SIMULATION_SEEDS,
        "median_measurement_sd_ft": run.data.median_sigma,
        "lambda_max": phase0.get("lambda_max"),
        "phase0_written_at_unix_s": phase0.get("written_at_unix_s"),
        "redetection_jump": {
            "rows": phase0.get("redetection_jump", []),
            "extrapolated_median_sigma_ft": phase0.get("extrapolated_median_sigma_ft"),
        },
        "error_models": models,
        "logo": logo,
        "inventory": [list(item) for item in INVENTORY],
    }
    if sims:
        zero = seed_fits(sims.get("S-ID0", []))
        one = seed_fits(sims.get("S-ID1", []))
        identification = robust_rules.identified(zero, one, SIMULATION_SEEDS)
        clear = robust_rules.heteroscedasticity_clear(seed_fits(sims.get("S-ID3", [])), zero)
        truncated = models.get("R2", {}).get("truncation", {"passed": False})
        summary["identification"] = {
            "rows": {
                name: [asdict(seed_fit(item)) | {"written_at_unix_s": item.get("written_at_unix_s")} for item in items]
                for name, items in sims.items()
                if name.startswith("S-ID")
            },
            "rule": identification,
            "heteroscedasticity": clear,
            "truncation": truncated,
            "lambda_read": robust_rules.lambda_read(identification, clear, truncated),
        }
        summary["bias"] = bias_section(sims)
    read = bool(summary.get("identification", {}).get("lambda_read", False))
    if "R2" in rows:
        chain = chain_summaries(valid)
        summary["outcome"] = robust_rules.outcome(rows["R2"], gates.get("R2"), chain, read, end_states(valid, gates))
        summary["chain"] = {quantity: {name: asdict(value) for name, value in values.items()} for quantity, values in chain.items()}
        summary["attribution"] = robust_rules.attribution_table(valid)
    if "R1" in rows:
        summary["q1"] = selection(valid, logo, gates, read)
    return _jsonable(summary)


def t_items(run: Run, lambda_max: float, selected: str | None, run_now: bool) -> dict[str, Any]:
    items: dict[str, Any] = {}
    if run.data.t5_runner is not None:
        t5 = run.data.t5_runner(str(run.cache_dir), run.progress, run_now)
        if "T5-a" in t5:
            t5["T5-a"] = {**t5["T5-a"], **robust_rules.lag_section(t5["T5-a"])}
        items["T5"] = t5
    pending: Pending = {}
    for name, variant in run.data.variants.items():
        pending.update(run.fit(name, variant, R0, 0.0, False))
        if selected in ("R1", "R2") and name in ("T4-c", "T4-c-drop"):
            pending.update(run.fit(f"{name} under {selected}", variant, error_models(lambda_max)[selected], lambda_max, False))
    found = truth_params(run, "R2", lambda_max)
    if found is not None:
        params, priors = found
        truth = ErrorTruth(
            float(params[robust_model.KAPPA_SITE]), 0.0, float(params[robust_model.GAMMA_SITE]), smooth_length_s=S_E3_LENGTH_S
        )
        for fitted_name, fitted in (("R0", R0), ("R2", R2)):
            for seed in range(SIMULATION_SEEDS):
                pending.update(
                    simulation_task(
                        run,
                        f"S-E3 {fitted_name}",
                        seed,
                        params,
                        priors,
                        ModelSpec(shape=PRIMARY_SHAPE),
                        truth,
                        (truth.kappa, robust_model.DOCUMENTED_SCALE),
                        fitted,
                        lambda_max,
                        "R2",
                    )
                )
    results = run.run(pending, run_now)
    items.update({label[1]: item for label, item in results.items() if label[0] == "fit"})
    smooth = by_row(results, "sim")
    items["S-E3"] = {
        name: [{key: item.get(key) for key in ("seed", "converged", "typical", "truth")} for item in rows] for name, rows in smooth.items()
    }
    return items


def chosen_model(config: RobustConfig, summary: Mapping[str, Any]) -> str | None:
    found = summary.get("q1", {}).get("selected")
    if config.selected is None:
        return found
    if found is not None and found != config.selected and not config.force_select:
        raise ValueError(f"--select {config.selected} contradicts the completed Q1 selection {found}; pass --force-select to override")
    return config.selected


def robustness(
    cache_dir: Path, data: RobustData, config: RobustConfig, progress: Callable[[str], None], write: Callable[[Mapping[str, Any]], None]
) -> dict[str, Any]:
    run = Run(cache_dir, data, config, progress)
    phases = set(config.phases)
    phase0 = phase_zero(run, "0" in phases)
    summary: dict[str, Any] = {}
    if not phase0:
        progress("phase 0 has no result yet: lambda_max is needed by every later phase")
        return summary
    bound = float(phase0["lambda_max"]["lambda_max"])
    models = error_models(bound)
    rows: dict[str, Any] = {}
    r0 = r0_row(run, "A1" in phases)
    if r0 is not None:
        rows["R0"] = r0
    pending: Pending = {}
    for name, error in models.items():
        pending.update(run.fit(name, data.full, error, bound, True))
    results = run.run(pending, "A1" in phases)
    rows.update({label[1]: item for label, item in results.items()})
    progress("phase A1 collected")
    write(summarise(run, phase0, rows, results))
    truth_label = simulation_truth(rows)
    if truth_label is None or truth_label not in rows:
        progress("phase A2 skipped: the simulation truth has no full-data fit yet")
    elif rows[truth_label].get("failed"):
        progress(f"phase A2 skipped: the simulation truth {truth_label} raised {rows[truth_label]['error']}")
    else:
        results = {**results, **run.run(simulation_pending(run, bound, truth_label), "A2" in phases)}
    extras: dict[str, Any] = {"simulation_truth": truth_label}
    write({**summarise(run, phase0, rows, results), **extras})
    logo_pending: Pending = {}
    logo_pending.update(run.logo("R1", models["R1"], bound))
    logo_pending.update(run.logo("R2", models["R2"], bound))
    if data.mode == "synthetic":
        logo_pending.update(run.logo("R0", R0, 0.0))
    results = {**results, **run.run(logo_pending, "A3" in phases)}
    summary = {**summarise(run, phase0, rows, results), **extras}
    selected = chosen_model(config, summary)
    if "q1" in summary:
        summary["q1"]["override"] = config.selected
    extras["selected_for_t_items"] = selected
    write(summary)
    extras["t_items"] = _jsonable(t_items(run, bound, selected, "B" in phases))
    write({**summary, **extras})
    tier_c: Pending = {}
    tier_c.update(run.logo("R3", models["R3"], bound))
    tier_c.update(run.logo("R0 with summaries", R0, 0.0))
    tier_c.update(run.fit("R2 second_order", data.full, models["R2"], bound, False, shape=VELOCITY_SHAPE))
    tier = run.run(tier_c, "C" in phases)
    results = {**results, **tier}
    final = {**summarise(run, phase0, rows, results), **extras}
    if "q1" in final:
        final["q1"]["override"] = config.selected
    final["tier_c"] = {
        "R2 second_order": tier.get(("fit", "R2 second_order")),
        "logo": {key: value for key, value in final["logo"].items() if key in ("folds_converged", "complete", "leverage")},
    }
    write(final)
    return final


INVENTORY = (
    ("2→4–7", "Butterworth cutoff 5 Hz (D20)", "done (D21)", "—"),
    ("2→4–7", "glitch rule threshold (D23)", "done (D21)", "—"),
    ("2→4–7", "sigma reading radial vs per-axis (D22)", "κ free in R1₀–R3+", "error_models"),
    ("3→4", "catch frame: Rolland radius or end of approach (D26)", "T4-a", "t_items.T4-a"),
    ("3→4", "catches whose clock never runs (D40)", "T4-b", "t_items.T4-b"),
    ("4", "error model (D42)", "§3", "error_models"),
    ("4", "curve family (D41)", "R2 on second_order (tier C)", "tier_c"),
    ("4", "structure, dropout link, gap definition, priors (D44, D43, D38, D45)", "power-scaling of R2", "error_models.R2"),
    ("4", "extrapolated keyframes", "T4-c", "t_items.T4-c"),
    ("4", "per-game bootstrap", "delete-one-game leverage (§7.2)", "logo.leverage"),
    ("5", "lag L = 6", "T5-a", "t_items.T5.T5-a"),
    ("5", "episode parameters of training folds (Flag)", "T5-b", "t_items.T5.T5-b"),
    ("5", "extrapolated rows", "T5-c", "t_items.T5.T5-c"),
    ("5", "MAP fits with decreasing LAML", "T5-d", "t_items.T5.T5-d"),
    ("6", "step 6 §11 sensitivities", "collate only", "docs/value_results.md"),
    ("7", "not designed yet", "§7.3 requirements", "—"),
)
