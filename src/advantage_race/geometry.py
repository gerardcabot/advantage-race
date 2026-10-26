from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PairGeometry:
    distance: np.ndarray
    sigma_distance: np.ndarray
    approach_speed: np.ndarray
    angle: np.ndarray
    sigma_angle: np.ndarray


def distance_to_point(x: np.ndarray, y: np.ndarray, point_x: float, point_y: float) -> np.ndarray:
    return np.hypot(np.asarray(x, dtype=float) - point_x, np.asarray(y, dtype=float) - point_y)


def speed_toward_point(x: np.ndarray, y: np.ndarray, vx: np.ndarray, vy: np.ndarray, point_x: float, point_y: float) -> np.ndarray:
    dx = point_x - np.asarray(x, dtype=float)
    dy = point_y - np.asarray(y, dtype=float)
    norm = np.hypot(dx, dy)
    return np.divide(np.asarray(vx) * dx + np.asarray(vy) * dy, norm, out=np.full(norm.shape, np.nan), where=norm > 0)


def pair_geometry(
    receiver: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    defender: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    hoop: tuple[float, float],
) -> PairGeometry:
    rx, ry, rvx, rvy, r_sigma = (np.asarray(value, dtype=float) for value in receiver)
    dx, dy, dvx, dvy, d_sigma = (np.asarray(value, dtype=float) for value in defender)
    ax = dx - rx
    ay = dy - ry
    bx = hoop[0] - rx
    by = hoop[1] - ry
    distance = np.hypot(ax, ay)
    hoop_distance = np.hypot(bx, by)
    unit_x = np.divide(ax, distance, out=np.full(distance.shape, np.nan), where=distance > 0)
    unit_y = np.divide(ay, distance, out=np.full(distance.shape, np.nan), where=distance > 0)
    approach = -(unit_x * (dvx - rvx) + unit_y * (dvy - rvy))
    angle = np.abs(np.arctan2(ax * by - ay * bx, ax * bx + ay * by))
    a2 = np.where(distance > 0, distance**2, np.nan)
    b2 = np.where(hoop_distance > 0, hoop_distance**2, np.nan)
    grad_a_x = ay / a2
    grad_a_y = -ax / a2
    grad_b_x = -by / b2
    grad_b_y = bx / b2
    receiver_x = -grad_a_x - grad_b_x
    receiver_y = -grad_a_y - grad_b_y
    sigma_angle = np.sqrt(d_sigma**2 * (grad_a_x**2 + grad_a_y**2) + r_sigma**2 * (receiver_x**2 + receiver_y**2))
    return PairGeometry(
        distance=distance,
        sigma_distance=np.sqrt(r_sigma**2 + d_sigma**2),
        approach_speed=approach,
        angle=angle,
        sigma_angle=sigma_angle,
    )
