from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from advantage_race import hesitation_value as hv
from advantage_race.hesitation_data import synthetic_hesitation_data
from advantage_race.hesitation_report import population
from tests.hesitation_fixtures import (
    C_DRIVE,
    CLOSEOUT_INTERVAL,
    FIXED,
    FREE_THROW,
    LINEAR,
    PV0,
    linear_three,
    step6_payloads,
    write_payloads,
    write_step6,
)

RESAMPLES = 40


@pytest.fixture(scope="module")
def setting(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    directory = tmp_path_factory.mktemp("value")
    data = synthetic_hesitation_data(8)
    pop = population(data)
    payloads = write_step6(directory, pop.frame, RESAMPLES)
    step6 = hv.load_step6(directory, synthetic=True, resamples=RESAMPLES)
    games = sorted(pop.frame["gameId"].unique().tolist())
    index = np.random.default_rng(0).integers(0, len(games), (RESAMPLES, len(games)))
    return {"data": data, "pop": pop, "payloads": payloads, "step6": step6, "games": games, "index": index, "directory": directory}


def values_for(setting: dict[str, object], scenario: str = "label_sufficient", band: str = "high") -> hv.OptionValues:
    data = setting["data"]
    return hv.option_values(
        setting["pop"].frame,
        data.catches["commit"],
        setting["step6"],
        data.closeout,
        scenario,
        band,
        setting["games"],
        setting["index"],
        LINEAR,
    )


def game_offset(setting: dict[str, object], game: object) -> float:
    return 0.01 * setting["games"].index(game)


def test_the_loader_lists_every_missing_required_key_and_nested_path(tmp_path: Path, setting: dict[str, object]) -> None:
    payloads = setting["payloads"]
    write_step6(tmp_path, setting["pop"].frame, RESAMPLES)
    broken_drive = json.loads(json.dumps(payloads["drive_value"]))
    broken_drive.pop("versions")
    broken_drive["continuation"]["rebuild"]["possession"].pop("resamples")
    (tmp_path / "drive_value.json").write_text(json.dumps(broken_drive))
    (tmp_path / "verdicts.json").unlink()
    with pytest.raises(hv.Step6SchemaError) as caught:
        hv.load_step6(tmp_path, synthetic=True, resamples=RESAMPLES)
    assert caught.value.missing == ["verdicts.json", "drive_value.versions", "drive_value.continuation.rebuild.possession.resamples"]


def test_the_loader_requires_the_theta_draws_file_and_its_arrays(tmp_path: Path, setting: dict[str, object]) -> None:
    write_step6(tmp_path, setting["pop"].frame, RESAMPLES)
    np.savez(tmp_path / "drive_value_theta_possession.npz", players=np.array([1]), theta=np.zeros((2, 1)))
    with pytest.raises(hv.Step6SchemaError) as caught:
        hv.load_step6(tmp_path, synthetic=True, resamples=RESAMPLES)
    assert caught.value.missing == ["drive_value_theta_possession.npz:average_theta"]


def test_the_loader_hashes_every_file_it_read(setting: dict[str, object]) -> None:
    step6 = setting["step6"]
    assert set(step6.hashes) == {*(f"{name}.json" for name in hv.STEP6_REQUIRED), "drive_value_theta_possession.npz"}
    assert step6.evidence == "not_detected"


def test_pass_dribble_and_other_options_use_held_out_game_constants(setting: dict[str, object]) -> None:
    values = values_for(setting)
    frame = setting["pop"].frame
    reference = setting["data"].catches["commit"]
    for row in np.flatnonzero(frame["decision"].eq("pass").to_numpy()):
        game = frame["gameId"].iloc[row]
        assert values.point[row] == pytest.approx(PV0 + game_offset(setting, game))
        np.testing.assert_allclose(values.replicates[row], PV0 + 0.01 * np.cos(np.arange(RESAMPLES)))
    for decision in ("dribble", "other"):
        pool = reference[reference["decision"].eq(decision) & ~reference["censored"]]
        for row in np.flatnonzero(frame["decision"].eq(decision).to_numpy())[:20]:
            game = frame["gameId"].iloc[row]
            assert values.point[row] == pytest.approx(pool.loc[pool["gameId"].ne(game), "y_possession"].mean())
    rows = np.flatnonzero(frame["decision"].eq("dribble").to_numpy())
    games = np.array(setting["games"])
    first = setting["index"][0]
    drawn = pd.concat([pool_for(reference, "dribble", game) for game in games[first]])
    assert values.replicates[rows[0], 0] == pytest.approx(drawn.mean())


def pool_for(reference: pd.DataFrame, decision: str, game: object) -> pd.Series:
    chosen = reference[reference["decision"].eq(decision) & ~reference["censored"] & reference["gameId"].eq(game)]
    return chosen["y_possession"]


@pytest.mark.parametrize(("band", "shift"), [("unadjusted", 0.0), ("low", CLOSEOUT_INTERVAL["low"]), ("high", CLOSEOUT_INTERVAL["high"])])
def test_drive_options_add_theta_continuation_and_the_closeout_band(setting: dict[str, object], band: str, shift: float) -> None:
    values = values_for(setting, band=band)
    frame = setting["pop"].frame
    players = {row["player_id"]: row["theta"]["mean"] for row in setting["payloads"]["drive_value"]["players"]["possession"]["players"]}
    closeout = setting["data"].closeout
    theta = setting["step6"].theta
    column = {int(player): position for position, player in enumerate(theta["players"])}
    league = 0
    for row in np.flatnonzero(frame["decision"].eq("drive").to_numpy()):
        receiver, game, episode = int(frame["receiverId"].iloc[row]), frame["gameId"].iloc[row], frame["episode_id"].iloc[row]
        flag = closeout.get(str(episode), False)
        league += receiver not in players
        expected = players.get(receiver, 0.7) + C_DRIVE + game_offset(setting, game) + shift * flag
        assert values.point[row] == pytest.approx(expected)
        draws = np.arange(RESAMPLES) % len(theta["theta"])
        base = theta["theta"][draws, column[receiver]] if receiver in column else theta["average_theta"][draws]
        np.testing.assert_allclose(values.replicates[row], base + C_DRIVE + 0.01 * np.sin(np.arange(RESAMPLES)) + shift * flag)
    assert values.counts["drives_league_theta"] == league > 0
    assert values.counts["closeout_drives"] == sum(
        closeout.get(str(e), False) for e in frame.loc[frame["decision"].eq("drive"), "episode_id"]
    )


@pytest.mark.parametrize(("scenario", "shift"), [("label_sufficient", 0.0), ("gap_only", 0.05)])
def test_shot_options_use_the_scenario_for_threes_and_the_held_out_value_for_twos(
    setting: dict[str, object], scenario: str, shift: float
) -> None:
    values = values_for(setting, scenario=scenario)
    frame = setting["pop"].frame
    predictions = pd.DataFrame(setting["payloads"]["shot_predictions"]).dropna(subset=["episode_id"]).set_index("episode_id")
    draws = setting["payloads"]["shot_continuation"]["draws"]
    rows = np.flatnonzero(frame["decision"].eq("shoot").to_numpy())
    missing = 0
    for row in rows:
        episode, game = str(frame["episode_id"].iloc[row]), frame["gameId"].iloc[row]
        if episode not in predictions.index:
            missing += 1
            assert np.isnan(values.point[row])
            continue
        shot = predictions.loc[episode]
        if shot["three"]:
            assert values.point[row] == pytest.approx(shot["v_fg"] + shift + 0.25 + FREE_THROW + game_offset(setting, game))
            expected = [linear_three(np.array([shot["gather_gap"]]), scenario, b)[0] + FREE_THROW for b in range(RESAMPLES)]
            np.testing.assert_allclose(values.replicates[row], expected)
        else:
            assert values.point[row] == pytest.approx(shot["v_h"])
            p = shot["p_made"]
            miss, made = np.array(draws["two_miss"]), np.array(draws["two_made"])
            np.testing.assert_allclose(values.replicates[row], shot["v_pts"] + (1 - p) * miss + p * made)
    assert missing == values.counts["shots_without_prediction"] == 3
    assert values.counts["with_value"] == len(frame) - 3
    assert np.isfinite(values.replicates[values.covered]).all()


@pytest.mark.parametrize(
    ("region", "kind"),
    [("middle three", "three"), ("far", "three"), ("left corner three", "three"), ("key", "two"), ("ra", "two"), ("middle two", "two")],
)
def test_row_shot_types(region: str, kind: str) -> None:
    assert hv.row_shot_type(region) == kind


def test_backcourt_and_missing_regions_have_no_shot_type() -> None:
    assert hv.row_shot_type("backcourt") is None
    assert hv.row_shot_type(np.nan) is None


def test_option_decay_differences_consecutive_rows_with_the_given_curves() -> None:
    rows = pd.DataFrame(
        {
            "episode_id": ["a", "a", "a", "b", "b", "b"],
            "gameId": [1, 1, 1, 2, 2, 2],
            "row": [0, 1, 2, 0, 1, 3],
            "gap": [4.0, 3.0, 2.5, 6.0, 5.0, 4.0],
            "receiver_hoop_distance": [24.0, 24.0, 24.0, 10.0, 9.0, 8.0],
            "receiver_region": ["middle three"] * 3 + ["key"] * 3,
        }
    )
    pairs = hv.consecutive_pairs(rows, 29)
    assert pairs[["episode_id", "row"]].values.tolist() == [["a", 0], ["a", 1], ["b", 0]]
    assert hv.consecutive_pairs(rows, 1)[["episode_id", "row"]].values.tolist() == [["a", 0], ["b", 0]]
    decays = hv.pair_decays(pairs, LINEAR, None)
    np.testing.assert_allclose(decays["three_label_sufficient"].iloc[:2], [0.02 * -1.0, 0.02 * -0.5])
    np.testing.assert_allclose(decays["three_gap_only"].iloc[:2], [0.03 * -1.0, 0.03 * -0.5])
    assert decays["two"].iloc[2] == pytest.approx(0.01 * -1.0 - 0.001 * -1.0)
    table = hv.option_decay(pairs, {"a"}, LINEAR, [1, 2], None)["table"]
    assert table["all_at_risk_rows"]["shot_option_label_sufficient"]["per_tenth"] == pytest.approx((-0.02 - 0.01 - 0.009) / 3)
    assert table["rows_of_catches_ending_in_a_shot"]["shot_option_label_sufficient"]["pairs"] == 2


def test_resampled_means_weight_games_by_their_pairs() -> None:
    values = np.array([1.0, 1.0, 4.0, np.nan])
    games = np.array([1, 1, 2, 2])
    result = hv.resampled_means(values, games, [1, 2], np.array([[0, 0], [1, 1], [0, 1]]))
    assert result["per_tenth"] == pytest.approx(2.0)
    assert result["pairs"] == 3
    np.testing.assert_allclose(result["interval"], np.percentile([1.0, 4.0, 2.0], [2.5, 97.5]))


def test_immortal_decay_averages_the_step_differences_of_each_context() -> None:
    curves = pd.DataFrame(
        {
            "zone": ["middle three", "key", "backcourt"],
            "openness_quantile": [0.5, 0.5, 0.5],
            "weight": [3.0, 1.0, 5.0],
            "hoop_distance": [24.0, 8.0, 40.0],
            "gap_0": [5.0, 4.0, 9.0],
            "gap_1": [4.0, 3.5, 8.0],
            "gap_2": [3.0, 3.0, 7.0],
        }
    )
    result = hv.immortal_decay(curves, LINEAR)
    assert [row["zone"] for row in result["contexts"]] == ["middle three", "key"]
    assert result["weighted_per_tenth"]["label_sufficient"] == pytest.approx((3 * -0.02 + 1 * -0.005) / 4)
    assert result["weighted_per_tenth"]["gap_only"] == pytest.approx((3 * -0.03 + 1 * -0.005) / 4)


def test_three_replicates_change_with_the_paired_label_model_draw(setting: dict[str, object]) -> None:
    values = values_for(setting)
    frame = setting["pop"].frame
    threes = set(pd.DataFrame(setting["payloads"]["shot_predictions"]).query("three == True")["episode_id"].dropna().astype(str))
    row = next(row for row in range(len(frame)) if str(frame["episode_id"].iloc[row]) in threes)
    assert np.ptp(values.replicates[row]) > 0
    still = hv.option_values(
        frame,
        setting["data"].catches["commit"],
        setting["step6"],
        setting["data"].closeout,
        "label_sufficient",
        "high",
        setting["games"],
        setting["index"],
        FIXED,
    )
    assert np.ptp(still.replicates[row]) == pytest.approx(0.0)


def test_the_loader_refuses_outputs_of_the_other_kind_of_run(tmp_path: Path, setting: dict[str, object]) -> None:
    write_step6(tmp_path / "synthetic", setting["pop"].frame, RESAMPLES)
    with pytest.raises(hv.Step6SchemaError) as caught:
        hv.load_step6(tmp_path / "synthetic", synthetic=False, resamples=RESAMPLES)
    assert caught.value.missing[0] == "label_value.synthetic: synthetic-test, expected a real run"
    write_step6(tmp_path / "real", setting["pop"].frame, RESAMPLES, synthetic=None)
    with pytest.raises(hv.Step6SchemaError) as caught:
        hv.load_step6(tmp_path / "real", synthetic=True, resamples=RESAMPLES)
    assert caught.value.missing[0] == "label_value.synthetic: None, expected a synthetic run"
    assert hv.load_step6(tmp_path / "real", synthetic=False, resamples=RESAMPLES).files["pass_value"]["synthetic"] is None


@pytest.mark.parametrize(
    ("path", "name"),
    [
        (("pass_value", "pv0_possession", "resamples"), "pass_value.pv0_possession.resamples"),
        (("drive_value", "continuation", "rebuild", "possession", "resamples"), "drive_value.continuation.rebuild.possession.resamples"),
        (("shot_continuation", "draws", "two_miss"), "shot_continuation.draws.two_miss"),
        (("scenario_curves", "label_model", "gather", "draws", "delta"), "scenario_curves.label_model.gather.draws.delta"),
        (("label_value", "bootstrap", "p_con"), "label_value.bootstrap.p_con"),
    ],
)
def test_the_loader_refuses_step_6_resamples_of_another_count(
    tmp_path: Path, setting: dict[str, object], path: tuple[str, ...], name: str
) -> None:
    payloads, arrays = step6_payloads(setting["pop"].frame, RESAMPLES)
    container = payloads
    for key in path[:-1]:
        container = container[key]
    container[path[-1]] = container[path[-1]][:-1]
    write_payloads(tmp_path, payloads, arrays)
    with pytest.raises(hv.Step6SchemaError) as caught:
        hv.load_step6(tmp_path, synthetic=True, resamples=RESAMPLES)
    assert caught.value.missing == [f"{name}: {RESAMPLES - 1} values, expected {RESAMPLES}"]


def test_option_decay_intervals_pair_each_resample_with_its_curve_draw() -> None:
    rows = pd.DataFrame(
        {
            "episode_id": ["a", "a", "a", "b", "b"],
            "gameId": [1, 1, 1, 2, 2],
            "row": [0, 1, 2, 0, 1],
            "gap": [4.0, 3.0, 2.5, 6.0, 5.0],
            "receiver_hoop_distance": [24.0, 24.0, 24.0, 10.0, 9.0],
            "receiver_region": ["middle three"] * 3 + ["key"] * 2,
        }
    )
    pairs = hv.consecutive_pairs(rows, 29)
    index = np.array([[0, 0], [1, 1], [0, 1], [1, 0], [0, 1]])
    paired = hv.option_decay(pairs, set(), LINEAR, [1, 2], index)["table"]["all_at_risk_rows"]["shot_option_label_sufficient"]
    fixed = hv.option_decay(pairs, set(), FIXED, [1, 2], index)["table"]["all_at_risk_rows"]["shot_option_label_sufficient"]
    assert paired["per_tenth"] == pytest.approx(fixed["per_tenth"])
    draws = []
    for b, games in enumerate(index):
        decays = hv.pair_decays(pairs, LINEAR, b)["shot_option_label_sufficient"].to_numpy()
        chosen = np.concatenate([decays[pairs["gameId"].to_numpy() == [1, 2][game]] for game in games])
        draws.append(chosen.mean())
    np.testing.assert_allclose(paired["interval"], np.percentile(draws, [2.5, 97.5]))
    assert paired["interval"][1] - paired["interval"][0] > fixed["interval"][1] - fixed["interval"][0]
