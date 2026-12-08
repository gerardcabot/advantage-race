from __future__ import annotations

import json
from typing import Any

import numpy as np

from advantage_race.value_markdown import NOT_RUN, results_markdown
from advantage_race.value_numeric import decreasing_root, expit

SECTION_TITLES = (
    "## Data",
    "## Primary: the season label contrast for threes",
    "## Shot continuation r(x)",
    "## G*_ACB: the frozen estimator",
    "## Secondary: the tracking value model",
    "## Value of a drive",
    "## Value of a pass",
    "## Pre-registered simulations",
)


def empty_summary() -> dict[str, Any]:
    return {
        "version": 1,
        "code": "step6digest00000",
        "race_code": "9953e02215df5af3",
        "closing_code": "26b1783202052bdf",
        "config": {"stages": ["truths"]},
        "preregistered_counts": False,
        "horizon": "possession",
        "data": {
            "shot_events": 3,
            "season_threes": {"attempts": 7},
            "dropped_players": {"three": {}},
            "total_rows": {"shots": {"rows": 2, "total_rows": 0, "total_rows_equal_to_team_sums": 0}},
        },
        "benchmark": {"quantity": "league points per direct pick as handler", "value": 0.9, "picks": 10, "label": "selected on outcome"},
        "simulations": {},
        "preregistered": {"counts": False, "real_data_tasks_written_before_the_simulations_were_frozen": True, "holds": False},
    }


def test_a_summary_without_real_stages_renders_every_section_as_not_run() -> None:
    report = results_markdown(empty_summary())
    for title in SECTION_TITLES:
        assert title in report, title
    assert report.count(NOT_RUN) >= 5
    assert "`step6digest00000`" in report and "`9953e02215df5af3`" in report and "`26b1783202052bdf`" in report
    assert "`possession`" in report


def test_the_report_is_a_pure_function_of_the_summary_json() -> None:
    summary = empty_summary()
    report = results_markdown(summary)
    assert results_markdown(json.loads(json.dumps(summary))) == report
    assert results_markdown(summary) == report


def test_the_bisection_finds_the_root_of_a_decreasing_function_where_newton_steps_diverge() -> None:
    n, s, mean, variance = np.array([119.0, 40.0, 5.0]), np.array([34.0, 0.0, 5.0]), np.array([3.6, -2.0, 0.5]), 0.8**2

    def gradient(effect: np.ndarray) -> np.ndarray:
        return s - n * expit(mean + effect) - effect / variance

    root = decreasing_root(gradient, variance * (s - n), variance * s)
    assert np.allclose(gradient(root), 0.0, atol=1e-9)
    assert np.all((root >= variance * (s - n)) & (root <= variance * s))
    assert root[0] < 0
