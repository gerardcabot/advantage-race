from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from advantage_race.zones import fit_region_classifier, labelled_points, leave_one_group_out_accuracy


def test_labelled_points_reads_every_documented_source() -> None:
    events = {
        "dribbles": pd.DataFrame({"location": [[-30.0, 0.0], None], "region": ["key", "far"]}),
        "passes": pd.DataFrame(
            {"passerLoc": [[-10.0, 20.0]], "passerRegion": ["left wing three"], "receiverLoc": [[-35.0, -20.0]], "receiverRegion": [None]}
        ),
    }
    points = labelled_points(events)
    assert sorted(points["region"]) == ["key", "left wing three"]


def test_nearest_label_and_missing_positions() -> None:
    model = fit_region_classifier(pd.DataFrame({"x": [-30.0, -10.0], "y": [0.0, 20.0], "region": ["key", "left wing three"]}))
    predicted = model.predict(np.array([-29.0, -12.0, np.nan]), np.array([1.0, 18.0, 0.0]))
    assert list(predicted) == ["key", "left wing three", None]


def test_empty_labels_raise() -> None:
    with pytest.raises(ValueError):
        fit_region_classifier(pd.DataFrame({"x": [], "y": [], "region": []}))


def test_leave_one_group_out_accuracy_on_separable_labels() -> None:
    xs = np.r_[np.linspace(-40, -30, 10), np.linspace(-10, 0, 10)]
    points = pd.DataFrame({"x": xs, "y": 0.0, "region": ["key"] * 10 + ["far"] * 10})
    groups = pd.Series(np.tile([1, 2], 10))
    assert (leave_one_group_out_accuracy(points, groups) == 1.0).all()
