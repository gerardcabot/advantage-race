from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

LABEL_SOURCES = (
    ("dribbles", "location", "region"),
    ("passes", "passerLoc", "passerRegion"),
    ("passes", "receiverLoc", "receiverRegion"),
)


@dataclass(frozen=True)
class RegionClassifier:
    tree: cKDTree
    labels: np.ndarray

    def predict(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        points = np.column_stack([np.asarray(x, dtype=float), np.asarray(y, dtype=float)])
        result = np.full(len(points), None, dtype=object)
        finite = np.isfinite(points).all(axis=1)
        if finite.any():
            _, index = self.tree.query(points[finite], k=1)
            result[finite] = self.labels[index]
        return result


def labelled_points(events: dict[str, pd.DataFrame]) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for family, location, region in LABEL_SOURCES:
        table = events.get(family)
        if table is None or table.empty or location not in table.columns or region not in table.columns:
            continue
        located = table[table[location].map(lambda value: isinstance(value, list)) & table[region].notna()]
        parts.append(
            pd.DataFrame(
                {
                    "x": located[location].str[0].astype(float),
                    "y": located[location].str[1].astype(float),
                    "region": located[region].astype(str),
                }
            )
        )
    if not parts:
        return pd.DataFrame({"x": pd.Series(dtype=float), "y": pd.Series(dtype=float), "region": pd.Series(dtype=str)})
    return pd.concat(parts, ignore_index=True)


def fit_region_classifier(points: pd.DataFrame) -> RegionClassifier:
    if points.empty:
        raise ValueError("no labelled event locations to learn regions from")
    return RegionClassifier(cKDTree(points[["x", "y"]].to_numpy(dtype=float)), points["region"].to_numpy(dtype=object))


def leave_one_group_out_accuracy(points: pd.DataFrame, groups: pd.Series) -> pd.Series:
    accuracy: dict[object, float] = {}
    for group in groups.unique():
        held = (groups == group).to_numpy()
        model = fit_region_classifier(points[~held])
        test = points[held]
        accuracy[group] = float((model.predict(test["x"].to_numpy(), test["y"].to_numpy()) == test["region"].to_numpy()).mean())
    return pd.Series(accuracy, name="accuracy")
