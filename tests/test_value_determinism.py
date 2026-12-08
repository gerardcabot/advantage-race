from __future__ import annotations

from pathlib import Path

import pytest

from advantage_race import value_report, value_shots
from advantage_race.closing_model import SamplerSettings
from advantage_race.value_synthetic import synthetic_value_data
from tests import race_tasks

SETTINGS = SamplerSettings(chains=1, warmup=30, draws=30, seed=0, target_accept=0.8, max_draws=30, max_target_accept=0.95)
CONFIG = value_report.ValueConfig(
    SETTINGS,
    1,
    1,
    simulation_seeds=2,
    nuts_seeds=1,
    bootstrap_resamples=6,
    bias_replicates=2,
    block_imputations=2,
    map_refit_resamples=2,
    coverage_resamples=2,
)
HASH_SENSITIVE_TASK = ("nuts", "tracking", "B0", "all", 2)


def run_under_parent_hash_seed(monkeypatch: pytest.MonkeyPatch, seed: str, pending: value_report.Pending) -> value_report.Results:
    monkeypatch.setenv("PYTHONHASHSEED", seed)
    return value_report.run_tasks(pending, CONFIG, lambda _: None)


def test_every_value_worker_hashes_strings_the_same_whatever_the_parent_hash_seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hashes = []
    for seed in ("1", "2"):
        pending: value_report.Pending = {
            (engine, "hash"): (race_tasks.string_hash, ("advantage race",), tmp_path / seed / f"{engine}.json", engine)
            for engine in ("nuts", "map")
        }
        results = run_under_parent_hash_seed(monkeypatch, seed, pending)
        hashes.append({engine: results[(engine, "hash")]["hash"] for engine in ("nuts", "map")})
    assert hashes[0] == hashes[1]
    assert hashes[0]["nuts"] == hashes[0]["map"]


@pytest.mark.heavy
def test_a_shot_model_nuts_task_gives_the_same_draws_whatever_the_parent_hash_seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data, episodes = synthetic_value_data(0)
    run = value_report.Run(tmp_path, data, CONFIG, value_report.prepare(data, episodes, CONFIG))
    function, arguments, _, engine = value_report.tracking_pending(run, None)[HASH_SENSITIVE_TASK]
    assert function is value_shots.nuts_job
    draws = []
    for seed in ("0", "1"):
        pending: value_report.Pending = {HASH_SENSITIVE_TASK: (function, arguments, tmp_path / f"{seed}.json", engine)}
        draws.append(run_under_parent_hash_seed(monkeypatch, seed, pending)[HASH_SENSITIVE_TASK]["fixed_draws"])
    assert draws[0] == draws[1]
