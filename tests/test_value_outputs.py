from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from advantage_race.value_label import EVIDENCE, HEADLINE
from advantage_race.value_mapping import ASSUMPTIONS, SCENARIOS
from advantage_race.value_outputs import BUILDERS, REQUIRED, SECTIONS, outputs, violations, write_outputs

DESIGN_OUTPUTS = (
    "label_value",
    "scenario_curves",
    "shot_value",
    "shot_predictions",
    "g_star",
    "verdicts",
    "step_8",
    "drive_value",
    "pass_value",
    "benchmark",
    "leave_one_game_out",
    "shot_continuation",
)


def label_output(**changes: Any) -> dict[str, Any]:
    base = {key: None for key in REQUIRED["label_value"]}
    base.update(
        {
            "evidence": "not_distinguishable",
            "headline": None,
            "points_quantity": HEADLINE,
            "causal": False,
            "horizon": "possession",
            "conditional_ml": {"delta": 0.2},
        }
    )
    return {**base, **changes}


def curve(name: str, horizon: str, changes: dict[str, Any]) -> dict[str, Any]:
    return {"scenario": name, "horizon": horizon, "bound": False, "assumption": ASSUMPTIONS[name], **changes}


def curves_output(**changes: Any) -> dict[str, Any]:
    curves = {
        moment: {name: {horizon: curve(name, horizon, changes) for horizon in ("possession", "chance")} for name in SCENARIOS}
        for moment in ("release", "gather")
    }
    return {**{key: None for key in REQUIRED["scenario_curves"]}, "curves": curves}


def valued(name: str, **changes: Any) -> dict[str, Any]:
    return {**{key: None for key in REQUIRED[name]}, "causal": False, "horizon": "possession", "origin_adjusted": False, **changes}


def test_every_output_of_the_design_has_a_builder_its_sections_and_a_schema() -> None:
    assert tuple(BUILDERS) == DESIGN_OUTPUTS
    assert set(SECTIONS) == set(REQUIRED) == set(DESIGN_OUTPUTS)
    assert {"headline", "points_quantity", "horizon", "evidence", "causal", "assumptions", "population"} <= set(REQUIRED["label_value"])
    assert {"bootstrap", "posterior_draws", "rho_three_resamples"} <= set(REQUIRED["label_value"])
    assert {"origin_adjusted", "causal", "population", "horizon"} <= set(REQUIRED["drive_value"])


def test_an_output_is_produced_only_when_all_of_its_sections_were_run() -> None:
    summary = {"benchmark": {"quantity": "q", "value": 1.0, "label": "selected on outcome"}, "label": None}
    produced = outputs(summary)
    assert set(produced) == {"benchmark"}
    assert produced["benchmark"]["output"] == "benchmark"
    assert violations(produced) == []


def test_a_complete_set_of_declared_fields_has_no_violation() -> None:
    produced = {"label_value": label_output(), "scenario_curves": curves_output()}
    produced.update({name: valued(name) for name in ("shot_value", "drive_value", "pass_value")})
    assert violations(produced) == []


def test_missing_fields_are_named() -> None:
    output = label_output()
    del output["bootstrap"]
    assert violations({"label_value": output}) == ["label_value: missing bootstrap"]


@pytest.mark.parametrize("evidence", [value for value in EVIDENCE if value != "confirmed"])
def test_only_the_confirmed_outcome_may_carry_a_headline(evidence: str) -> None:
    assert violations({"label_value": label_output(evidence=evidence)}) == []
    found = violations({"label_value": label_output(evidence=evidence, headline=HEADLINE)})
    assert found == ["label_value: a headline without the confirmed outcome"]


def test_the_headline_is_the_possession_contrast_and_never_causal() -> None:
    assert violations({"label_value": label_output(evidence="confirmed", headline=HEADLINE)}) == []
    assert violations({"label_value": label_output(evidence="confirmed", headline="delta_pts")}) == [
        "label_value: the headline quantity is not delta_pts_h"
    ]
    assert violations({"label_value": label_output(causal=True)}) == ["label_value: causal must be false"]
    assert violations({"label_value": label_output(evidence="detected")}) == ["label_value: evidence is not one of the six declared values"]


def test_scenario_curves_are_never_bounds_and_name_their_scenario_assumption_and_horizon() -> None:
    assert violations({"scenario_curves": curves_output()}) == []
    for changes in ({"bound": True}, {"bound": None}, {"scenario": "lower_bound"}, {"assumption": ""}):
        found = violations({"scenario_curves": curves_output(**changes)})
        assert found and set(found) == {"scenario_curves: a curve without bound = false, its scenario name or its assumption"}
    found = violations({"scenario_curves": curves_output(horizon="game")})
    assert set(found) == {"scenario_curves: a curve without the name of its horizon"}


@pytest.mark.parametrize("name", ["shot_value", "drive_value", "pass_value"])
def test_every_value_names_its_horizon_and_is_not_causal(name: str) -> None:
    assert violations({name: valued(name)}) == []
    assert violations({name: valued(name, causal=True)}) == [f"{name}: causal must be false and the horizon named"]
    assert violations({name: valued(name, horizon=None)}) == [f"{name}: causal must be false and the horizon named"]


def test_the_drive_value_is_never_adjusted_for_origin_and_rho_made_has_no_interval() -> None:
    assert violations({"drive_value": valued("drive_value", origin_adjusted=True)}) == ["drive_value: origin_adjusted must be false"]
    continuation = {key: None for key in REQUIRED["shot_continuation"]}
    assert violations({"shot_continuation": continuation}) == []
    assert violations({"shot_continuation": {**continuation, "rho_made_interval": {"low": 0.0, "high": 1.0}}}) == [
        "shot_continuation: no interval of rho_made is reported"
    ]


def test_outputs_are_written_one_file_each(tmp_path: Path) -> None:
    produced = {"benchmark": {"quantity": "q", "value": 1.0, "label": "l", "output": "benchmark"}}
    written = write_outputs(tmp_path / "outputs", produced)
    assert written == {"benchmark": tmp_path / "outputs" / "benchmark.json"}
    assert json.loads(written["benchmark"].read_text()) == produced["benchmark"]
