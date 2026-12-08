from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from advantage_race import cards_models, cards_season, value_drive
from advantage_race.cards_reliability import LOW_QUANTILE
from tests.cards_fixtures import write_step6, write_step7

PLAYERS = list(range(500, 540))


def test_a_synthetic_run_reads_synthetic_fixtures_with_the_real_keys(tmp_path: Path) -> None:
    loaded = cards_season.load_step6(write_step6(tmp_path, PLAYERS), synthetic_run=True)
    assert set(loaded.payloads) == set(cards_season.STEP6_FILES)
    assert len(loaded.hashes["step_8"]) == 16


def test_a_real_run_refuses_outputs_marked_synthetic(tmp_path: Path) -> None:
    with pytest.raises(cards_season.SchemaError) as error:
        cards_season.load_step6(write_step6(tmp_path, PLAYERS), synthetic_run=False)
    assert any("marked synthetic" in item for item in error.value.missing)
    with pytest.raises(cards_season.SchemaError, match="marked synthetic"):
        cards_season.load_step7(write_step7(tmp_path / "seven", "confirmed"), synthetic_run=False)


def test_a_synthetic_run_refuses_real_outputs(tmp_path: Path) -> None:
    with pytest.raises(cards_season.SchemaError, match="a synthetic run refuses them"):
        cards_season.load_step6(write_step6(tmp_path, PLAYERS, synthetic=False), synthetic_run=True)


def test_a_missing_key_is_named(tmp_path: Path) -> None:
    write_step6(tmp_path, PLAYERS)
    path = tmp_path / "step_8.json"
    payload = json.loads(path.read_text())
    del payload["free_throws"]["player_sd"]
    del payload["drive_players"]["possession"]["players"][0]["shrinkage"]
    path.write_text(json.dumps(payload))
    with pytest.raises(cards_season.SchemaError) as error:
        cards_season.load_step6(tmp_path, synthetic_run=True)
    assert "step_8: free_throws.player_sd" in error.value.missing
    payload["free_throws"]["player_sd"] = {"median": 0.4, "low": 0.3, "high": 0.5}
    path.write_text(json.dumps(payload))
    with pytest.raises(cards_season.SchemaError) as error:
        cards_season.load_step6(tmp_path, synthetic_run=True)
    assert error.value.missing == ["step_8: drive_players.possession.players[].shrinkage"]


@pytest.mark.parametrize(
    ("evidence", "overlay"),
    [("confirmed", True), ("estimated_not_confirmed", True), ("not_detected", False), ("inconclusive_not_calibrated", False)],
)
def test_league_footer_overlays_the_curve_only_for_evidence_a_or_b(tmp_path: Path, evidence: str, overlay: bool) -> None:
    footer = cards_season.league_footer(cards_season.load_step7(write_step7(tmp_path, evidence), synthetic_run=True))
    assert footer["overlay"] is overlay
    assert (footer["curve"] is not None) is overlay
    assert footer["sentence"].startswith("League result (step 7): Fixture sentence. This is an average")
    assert ".." not in footer["sentence"]
    assert "not a cost for this player" in footer["sentence"]
    assert cards_season.league_footer(None)["sentence"] is None


def test_catch_and_shoot_net_drops_total_rows_and_refuses_negative_counts() -> None:
    season = pd.DataFrame(
        {
            "player_id": [1, 1, 2, 3, 99],
            "team_name": ["A", "B", "A", "C", "total"],
            "cns_attempts": [10, 5, 3, 20, 1000],
            "od_attempts": [20, 5, 1, 30, 1000],
        }
    )
    shots = pd.DataFrame({"playerId": [1, 1, 1, 2, 2, 2, 2, 4], "catchAndShoot": [True, True, False, True, True, True, True, None]})
    net = cards_season.catch_and_shoot_net(season, shots)
    table = net["table"]
    assert table.loc[1].tolist() == [13, 37]
    assert 2 in net["violations"]
    assert 2 not in table.index
    assert 99 not in table.index
    assert table.loc[3].tolist() == [20, 50]
    assert net["unclassified_ten_game_shots"] == 1


def test_free_throw_low_variance_uses_the_five_percent_draw_quantile_when_draws_exist(tmp_path: Path) -> None:
    step_8 = cards_season.load_step6(write_step6(tmp_path, PLAYERS, exports=False), synthetic_run=True).payloads["step_8"]
    without = cards_season.free_throw_metric(step_8)
    assert without.tau2_low == pytest.approx(0.3**2)
    assert without.tau2_low_label.startswith("2.5% quantile")
    draws = np.abs(np.random.default_rng(1).normal(0.45, 0.05, 1000))
    with_draws = cards_season.free_throw_metric({**step_8, "free_throws": {**step_8["free_throws"], "player_sd_draws": draws.tolist()}})
    assert with_draws.tau2_low == pytest.approx(np.quantile(draws**2, LOW_QUANTILE))
    assert with_draws.tau2_low_label.startswith("5% quantile")


def test_drive_metric_without_tau_draws_has_no_level_two(tmp_path: Path) -> None:
    step_8 = cards_season.load_step6(write_step6(tmp_path, PLAYERS, exports=False), synthetic_run=True).payloads["step_8"]
    metric = cards_season.drive_metric(step_8)
    assert metric.tau2_low is None
    assert metric.players["reliability_low"].isna().all()
    payload = cards_season.season_payload(metric)
    assert not any(payload["shown"])
    assert payload["tau2_low_label"].startswith("not available")


def test_end_type_metric_reads_the_draws_file_and_uses_the_five_percent_tau_quantile(tmp_path: Path) -> None:
    step_8 = cards_season.load_step6(write_step6(tmp_path, PLAYERS), synthetic_run=True).payloads["step_8"]
    draws = cards_season.read_draws(Path(step_8["end_type_draws_files"]["turnover"]))
    drives = pd.Series(np.arange(10, 10 + len(PLAYERS)), index=PLAYERS)
    metric = cards_season.end_type_metric("turnover", draws, drives)
    assert metric.tau2_low == pytest.approx(np.quantile(draws["tau"] ** 2, LOW_QUANTILE))
    rate = 1 / (1 + np.exp(-draws["alpha"]))[:, None]
    within = 1 / (drives.to_numpy()[None, :] * rate * (1 - rate))
    expected = (metric.tau2_low / (metric.tau2_low + within)).mean(axis=0)
    np.testing.assert_allclose(metric.players["reliability_low"], expected)


def test_binomial_shrinkage_matches_step_6(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(2)
    alpha, tau, n = rng.normal(-1, 0.1, 200), np.abs(rng.normal(0.5, 0.1, 200)), np.array([0, 3, 30, 300])
    expected = value_drive.binomial_shrinkage(value_drive.RateDraws((), alpha, tau, np.zeros(200), np.zeros((200, 0)), np.zeros((0, 0))), n)
    step_6 = value_drive.binomial_shrinkage
    calls: list[np.ndarray] = []

    def recorded(draws: value_drive.RateDraws, counts: np.ndarray) -> np.ndarray:
        calls.append(counts)
        return step_6(draws, counts)

    monkeypatch.setattr(value_drive, "binomial_shrinkage", recorded)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        shrinkage = cards_season.binomial_shrinkage(alpha.tolist(), tau.tolist(), n)
    np.testing.assert_array_equal(shrinkage, expected)
    assert len(calls) == 1
    assert cards_models.binomial_shrinkage is cards_season.binomial_shrinkage


def test_binomial_shrinkage_formula() -> None:
    alpha, tau, n = np.array([0.0]), np.array([0.5]), np.array([0.0, 4.0])
    np.testing.assert_allclose(cards_season.binomial_shrinkage(alpha, tau, n), [0.0, 0.25 / (0.25 + 1 / (4 * 0.25))])


def test_odds_slope_inverts_the_reliability_curve() -> None:
    n = np.array([5.0, 20.0, 80.0])
    slope = 0.03
    reliability = slope * n / (1 + slope * n)
    assert cards_season.odds_slope(reliability, n) == pytest.approx(slope)
    assert cards_season.reliability_from_slope(slope, 20.0) == pytest.approx(reliability[1])


def test_grid_posterior_quantiles_are_ordered_and_track_the_truth() -> None:
    rng = np.random.default_rng(3)
    trials = rng.integers(50, 400, 300).astype(float)
    effect = rng.normal(0, 0.5, 300)
    successes = rng.binomial(trials.astype(int), 1 / (1 + np.exp(-(-0.5 + effect)))).astype(float)
    posterior = cards_season.grid_posterior(successes, trials)
    low, median = posterior.tau2_quantile(LOW_QUANTILE), posterior.tau2_median
    assert low < median
    assert median == pytest.approx(0.25, rel=0.3)
    assert posterior.weights.sum() == pytest.approx(1.0)


def test_season_null_simulation_rarely_displays_anyone() -> None:
    rng = np.random.default_rng(4)
    trials = rng.integers(10, 300, 150).astype(float)
    results = [cards_season.simulate_level_two(trials, 0.3, 0.0, rng, "shrinkage") for _ in range(40)]
    assert sum(item["false_display"] for item in results) <= 4
    assert all(item["true_at_harmonic"] == 0.0 for item in results)


def test_drive_metric_with_exported_draws_uses_them_for_both_levels(tmp_path: Path) -> None:
    step_8 = cards_season.load_step6(write_step6(tmp_path, PLAYERS), synthetic_run=True).payloads["step_8"]
    possession = step_8["drive_players"]["possession"]
    alpha, tau = np.asarray(possession["alpha_draws"]), np.asarray(possession["tau_draws"])
    metric = cards_season.drive_metric(step_8)
    drives = metric.players["drives"].to_numpy(dtype=float)
    assert metric.tau2_low == pytest.approx(np.quantile(tau**2, LOW_QUANTILE))
    assert metric.tau2_median == pytest.approx(np.median(tau**2))
    np.testing.assert_allclose(metric.players["reliability"], cards_season.binomial_shrinkage(alpha, tau, drives))
    np.testing.assert_allclose(metric.players["reliability_low"], cards_season.binomial_shrinkage_low(alpha, metric.tau2_low, drives))
    assert metric.extra["base_rate"] == pytest.approx(possession["average_player"]["rate"]["median"])
    assert {"v_drive_low", "v_drive_high"} <= set(metric.players.columns)


def test_drive_payload_carries_the_step_6_verdict(tmp_path: Path) -> None:
    loaded = cards_season.load_step6(write_step6(tmp_path, PLAYERS), synthetic_run=True)
    metric = cards_season.drive_metric(loaded.payloads["step_8"], loaded.payloads["verdicts"]["drive"])
    assert metric.extra["verdict"] == {"verdict": "fixture drive verdict"}


def test_shooter_metric_uses_the_exported_model_attempts(tmp_path: Path) -> None:
    loaded = cards_season.load_step6(write_step6(tmp_path, PLAYERS), synthetic_run=True)
    step_8, shot_value = loaded.payloads["step_8"], loaded.payloads["shot_value"]
    block = step_8["shooter_effects"]["tracking"]["shooter_two"]
    metric = cards_season.shooter_metric(step_8, shot_value, "S3_two", pd.Series(dtype=float))
    np.testing.assert_array_equal(metric.players["attempts"], block["attempts"])
    np.testing.assert_array_equal(metric.players["made"], block["made"])
    assert metric.harmonic_n == pytest.approx(cards_season.harmonic(np.asarray(block["attempts"], dtype=float)))
    assert "label_contrast_companion" in metric.extra


def test_shooter_metric_without_exported_attempts_has_no_model_counts(tmp_path: Path) -> None:
    loaded = cards_season.load_step6(write_step6(tmp_path, PLAYERS, exports=False), synthetic_run=True)
    attempts = pd.Series(np.arange(10, 10 + len(PLAYERS)), index=PLAYERS)
    metric = cards_season.shooter_metric(loaded.payloads["step_8"], loaded.payloads["shot_value"], "S3_two", attempts)
    assert "made" not in metric.players.columns
    assert metric.extra["attempts_source"].startswith("season aggregate")


def test_end_type_metric_uses_the_counts_stored_with_the_draws(tmp_path: Path) -> None:
    step_8 = cards_season.load_step6(write_step6(tmp_path, PLAYERS), synthetic_run=True).payloads["step_8"]
    draws = dict(cards_season.read_draws(Path(step_8["end_type_draws_files"]["turnover"])))
    draws["n"] = np.arange(1, len(PLAYERS) + 1)
    metric = cards_season.end_type_metric("turnover", draws, pd.Series(dtype=float))
    np.testing.assert_array_equal(metric.players["drives"], np.arange(1, len(PLAYERS) + 1))


def test_negative_net_count_with_a_positive_total_is_refused() -> None:
    season = pd.DataFrame({"player_id": [1, 2], "team_name": ["A", "A"], "cns_attempts": [2, 10], "od_attempts": [8, 10]})
    shots = pd.DataFrame({"playerId": [1, 1, 1], "catchAndShoot": [True, True, True]})
    net = cards_season.catch_and_shoot_net(season, shots)
    assert 1 in net["violations"]
    assert 1 not in net["table"].index


def test_season_players_are_never_shown_when_the_fit_failed() -> None:
    table = pd.DataFrame({"player_id": [1, 2], "reliability_low": [0.9, 0.8]})
    metric = cards_season.SeasonMetric("S5", "x", "x", table, 0.1, 0.1, "x", 10.0, 0.9)
    status = cards_season.season_status(metric, converged=False)
    assert status["status"] == "fit_failed"
    assert status["shown"] == [False, False]
