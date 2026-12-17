from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import advantage_race.viewer_results as results
from advantage_race.acquisition import ChecksumError
from advantage_race.closing_model import ClosingFit, ModelSpec, PriorScales, ShapeGrid
from advantage_race.viewer_export import ExportCheckError, check_reference, closing_reference, race_hazards
from advantage_race.viewer_results import (
    ClosingReference,
    RaceHazards,
    ViewerResults,
    drive_option,
    fetch_bundle,
    hazard_table,
    option_values,
    pass_option,
    read_bundle,
    read_value_outputs,
    results_source,
    trim_value_outputs,
    write_bundle,
)
from tests.test_closing_model import diagnostics_with

STEP_S = 0.1
N_ROWS = 30
N_DRAWS = 50
ZONES = ("far", "key")


def free_shape_fit(seed: int = 0) -> ClosingFit:
    rng = np.random.default_rng(seed)
    n_zones = len(ZONES)
    samples = {
        "b_intercept": rng.normal(7.5, 0.2, N_DRAWS),
        "c_intercept": rng.normal(4.0, 0.2, N_DRAWS),
        "c_openness": rng.normal(0.8, 0.05, N_DRAWS),
        "log_tau_intercept": rng.normal(np.log(0.8), 0.05, N_DRAWS),
        "log_tau_openness": rng.normal(0.25, 0.02, N_DRAWS),
        "shape_sd": np.abs(rng.normal(0.8, 0.1, N_DRAWS)),
        "shape_increments": rng.normal(0.0, 1.0, (N_DRAWS, N_ROWS - 1)),
        "b_zone_esum": rng.normal(0.0, 1.0, (N_DRAWS, n_zones)),
        "b_zone_enew": rng.normal(0.0, 1.0, N_DRAWS),
        "c_zone_esum": rng.normal(0.0, 0.5, (N_DRAWS, n_zones)),
        "c_zone_enew": rng.normal(0.0, 0.5, N_DRAWS),
        "log_tau_zone_zsum": rng.normal(0.0, 1.0, (N_DRAWS, n_zones)),
        "log_tau_zone_znew": rng.normal(0.0, 1.0, N_DRAWS),
        "log_tau_zone_sd": np.abs(rng.normal(0.1, 0.02, N_DRAWS)),
    }
    priors = PriorScales(7.5, 3.4, -3.0, 4.7, -0.36, 0.88, 0.9, -2.1)
    return ClosingFit(
        ModelSpec(shape="free_shape", groups=("zone",)),
        priors,
        samples,
        diagnostics_with(),
        {"zone": ZONES},
        STEP_S,
        N_ROWS,
        1,
        ShapeGrid(STEP_S * np.arange(N_ROWS)),
    )


def test_viewer_closing_curve_equals_the_step_4_code_for_every_zone_and_openness() -> None:
    fit = free_shape_fit()
    reference = closing_reference(fit)
    assert reference.zones == ZONES
    assert check_reference(reference, fit) < 1e-5


def test_reference_check_rejects_a_curve_that_departs_from_the_step_4_code() -> None:
    fit = free_shape_fit()
    reference = closing_reference(fit)
    shifted = ClosingReference(**{**reference.__dict__, "c_intercept": reference.c_intercept + 0.5})
    with pytest.raises(ExportCheckError):
        check_reference(shifted, fit)


def test_curve_starts_at_the_given_gap_adds_the_zone_effect_and_is_missing_outside_the_grid() -> None:
    reference = closing_reference(free_shape_fit())
    times = np.array([0.0, 0.5, STEP_S * (N_ROWS - 1), STEP_S * N_ROWS + 1.0])
    typical = reference.curve(9.0, times)
    assert typical["median"].iloc[0] == pytest.approx(9.0)
    assert typical["low"].iloc[1] <= typical["median"].iloc[1] <= typical["high"].iloc[1]
    assert np.isnan(typical["median"].iloc[-1])
    zone = reference.draws(9.0, times[:3], "key")
    plain = reference.draws(9.0, times[:3])
    assert not np.allclose(zone[:, 1:], plain[:, 1:])
    np.testing.assert_allclose(reference.draws(9.0, times[:3], "unknown zone"), plain)


def test_hazard_table_summarises_draws_per_row_in_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(1)
    hazards = rng.uniform(0.0, 0.2, (400, 7, 2)).astype(np.float32)
    monkeypatch.setattr(results, "HAZARD_ROW_CHUNK", 3)
    table = hazard_table(["a"] * 4 + ["b"] * 3, np.array([0, 1, 2, 3, 0, 1, 2]), ("shoot", "pass"), hazards)
    np.testing.assert_allclose(table["pass_mean"], hazards[:, :, 1].mean(axis=0), rtol=1e-6)
    np.testing.assert_allclose(table["shoot_low"], np.quantile(hazards[:, :, 0].astype(float), 0.025, axis=0), rtol=1e-5)
    np.testing.assert_allclose(table["shoot_high"], np.quantile(hazards[:, :, 0].astype(float), 0.975, axis=0), rtol=1e-5)
    assert RaceHazards(("shoot", "pass"), table).for_episode("b")["row"].tolist() == [0, 1, 2]


def test_race_hazards_read_the_step_5_hazard_file(tmp_path: Path) -> None:
    hazards = np.full((5, 3, 2), 0.1, dtype=np.float32)
    source = tmp_path / "full_hazards.npz"
    np.savez_compressed(
        source, hazards=hazards, episode_id=np.array(["e1", "e1", "e2"]), row=np.array([0, 1, 0]), causes=np.array(["a", "b"])
    )
    read, draws = race_hazards(source)
    assert draws == 5 and read.causes == ("a", "b")
    assert read.table["a_mean"].tolist() == pytest.approx([0.1, 0.1, 0.1])


def bundle(tmp_path: Path) -> Path:
    reference = closing_reference(free_shape_fit())
    table = hazard_table(["e1", "e1"], np.array([0, 1]), ("shoot",), np.full((4, 2, 1), 0.05, dtype=np.float32))
    target = tmp_path / "viewer" / results.BUNDLE_NAME
    write_bundle(target, {"episodes_keys": {"7": "key-7"}, "closing_model": "free_shape"}, reference, RaceHazards(("shoot",), table))
    return target


def test_bundle_round_trip_keeps_curves_hazards_and_game_keys(tmp_path: Path) -> None:
    reference = closing_reference(free_shape_fit())
    loaded = read_bundle(bundle(tmp_path))
    np.testing.assert_allclose(loaded.closing.draws(8.0, reference.times_s), reference.draws(8.0, reference.times_s), rtol=1e-5)
    assert loaded.hazards.for_episode("e1")["shoot_mean"].tolist() == pytest.approx([0.05, 0.05])
    assert loaded.matches_game(7, "key-7") and not loaded.matches_game(7, "other") and not loaded.matches_game(8, "key-7")
    assert loaded.metadata["coverage"] == results.COVERAGE


def test_bundle_of_another_version_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = bundle(tmp_path)
    monkeypatch.setattr(results, "BUNDLE_VERSION", results.BUNDLE_VERSION + 1)
    with pytest.raises(ValueError):
        read_bundle(source)


class FakeTransport:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.calls = 0

    def read_bytes(self, url: str) -> bytes:
        self.calls += 1
        return self.payload

    def download(self, url: str, destination: Path) -> None:
        self.calls += 1
        destination.write_bytes(self.payload)


def test_fetch_bundle_verifies_sha256_and_reuses_a_verified_file(tmp_path: Path) -> None:
    payload = b"bundle bytes"
    digest = hashlib.sha256(payload).hexdigest()
    destination = tmp_path / "viewer" / "bundle.npz"
    transport = FakeTransport(payload)
    assert fetch_bundle("https://example.org/b", digest, destination, transport).read_bytes() == payload
    fetch_bundle("https://example.org/b", digest, destination, transport)
    assert transport.calls == 1


def test_fetch_bundle_with_a_wrong_checksum_leaves_nothing_behind(tmp_path: Path) -> None:
    destination = tmp_path / "viewer" / "bundle.npz"
    with pytest.raises(ChecksumError):
        fetch_bundle("https://example.org/b", "0" * 64, destination, FakeTransport(b"tampered"))
    assert list(destination.parent.iterdir()) == []


def value_files(directory: Path, synthetic: object = None) -> None:
    directory.mkdir(parents=True)
    interval = {"mean": 1.0, "median": 1.0, "low": 0.9, "high": 1.1}
    (directory / "pass_value.json").write_text(
        json.dumps(
            {
                "horizon": "possession",
                "label": "constant by declaration",
                "pv0_possession": {"estimate": 0.95, "interval": interval},
                "pv0_chance": {"estimate": 0.8, "interval": interval},
                "synthetic": synthetic,
            }
        )
    )
    players = {
        "players": [{"player_id": 5, "v_drive": {**interval, "mean": 1.2}}],
        "average_player": {"v_drive": {**interval, "mean": 1.05}},
    }
    (directory / "drive_value.json").write_text(
        json.dumps({"horizon": "possession", "players": {"possession": players, "chance": players}, "synthetic": synthetic})
    )


def test_option_values_read_the_delivered_horizon_and_the_receivers_drive_value(tmp_path: Path) -> None:
    value_files(tmp_path / "outputs")
    outputs = read_value_outputs(tmp_path / "outputs")
    by_option = {value.option: value for value in option_values(outputs, 5)}
    assert by_option["pass"].estimate == 0.95 and by_option["pass"].horizon == "possession"
    assert (by_option["pass"].low, by_option["pass"].high) == (0.9, 1.1)
    assert by_option["drive"].estimate == 1.2
    assert drive_option(outputs["drive_value"], 6).estimate == 1.05


def test_value_outputs_are_absent_when_missing_synthetic_or_incomplete(tmp_path: Path) -> None:
    assert read_value_outputs(tmp_path / "none") == {}
    value_files(tmp_path / "synthetic", synthetic="synthetic test data")
    assert read_value_outputs(tmp_path / "synthetic") == {}
    assert pass_option({"horizon": "possession"}) is None
    assert drive_option({"horizon": "possession", "players": {}}, 5) is None


def test_viewer_results_match_only_the_recorded_episodes_key() -> None:
    empty = RaceHazards((), pd.DataFrame({"episode_id": [], "row": []}))
    reference = closing_reference(free_shape_fit())
    loaded = ViewerResults({"episodes_keys": {"1": "abc"}}, reference, empty)
    assert loaded.matches_game(1, "abc") and not loaded.matches_game(2, "abc")


def test_trimmed_value_outputs_give_the_same_option_values(tmp_path: Path) -> None:
    value_files(tmp_path / "outputs")
    outputs = read_value_outputs(tmp_path / "outputs")
    trimmed = trim_value_outputs(outputs)
    assert option_values(trimmed, 5) == option_values(outputs, 5)
    assert option_values(trimmed, 6) == option_values(outputs, 6)
    assert "pv0_chance" not in trimmed["pass_value"] and set(trimmed["drive_value"]["players"]) == {"possession"}
    assert trim_value_outputs({}) == {}


def test_option_labels_are_plain_language(tmp_path: Path) -> None:
    value_files(tmp_path / "outputs")
    outputs = read_value_outputs(tmp_path / "outputs")
    labels = {value.option: value.label for value in option_values(outputs, 5)}
    assert labels["pass"] == "average points after a pass in the ten games (the same for every catch)"
    assert labels["drive"] == "this receiver's average after a drive, pulled towards the league average"
    assert drive_option(outputs["drive_value"], 6).label == "league-average drive (no season drives for this receiver)"
    assert all("declaration" not in label and "shrunk" not in label for label in labels.values())


def test_results_source_names_the_release_not_a_local_path() -> None:
    url = "https://github.com/gerardcabot/advantage-race/releases/download/v1.0.0/viewer_results_v1.npz"
    assert results_source(url) == "Model results: v1.0.0 release (checksum verified)"
    assert results_source(None) == "Model results: local export"
