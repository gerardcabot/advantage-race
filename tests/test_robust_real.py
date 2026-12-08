from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from advantage_race import closing_report, robust_real
from advantage_race.closing_model import Diagnostics

STEP4_LOGO_CHECKPOINT = Path(__file__).parent / "data" / "step4_logo_checkpoint.json"


def test_the_step_4_logo_fixture_has_the_keys_step_4_writes() -> None:
    diagnostics = Diagnostics(1.0, 500.0, 500.0, 0, "a", "a", 1.0, 7.0, 1000, 0.95, (0.0,), 0, 4000, "accept", ())
    written = closing_report.logo_row((1, "x"), np.array([-1.0, -2.0]), np.array([0.1, 0.1]), diagnostics)
    assert set(json.loads(STEP4_LOGO_CHECKPOINT.read_text())) == set(written)


def test_an_r0_logo_row_reads_a_step_4_logo_checkpoint() -> None:
    row = robust_real.r0_logo_row(json.loads(STEP4_LOGO_CHECKPOINT.read_text()))
    assert row == {"elpd": -12.5, "diagnostics": {"passed": True}, "typical": {}}
