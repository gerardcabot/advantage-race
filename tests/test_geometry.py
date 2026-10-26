from __future__ import annotations

import numpy as np

from advantage_race.geometry import distance_to_point, pair_geometry, speed_toward_point

HOOP = (-40.75, 0.0)


def single(x: float, y: float, vx: float = 0.0, vy: float = 0.0, sigma: float = 0.5) -> tuple[np.ndarray, ...]:
    return tuple(np.array([value]) for value in (x, y, vx, vy, sigma))


def test_defender_between_receiver_and_hoop_has_zero_angle_and_behind_has_pi() -> None:
    between = pair_geometry(single(-20.0, 0.0), single(-25.0, 0.0), HOOP)
    behind = pair_geometry(single(-20.0, 0.0), single(-15.0, 0.0), HOOP)
    assert np.isclose(between.angle[0], 0.0)
    assert np.isclose(behind.angle[0], np.pi)
    assert np.isclose(between.distance[0], 5.0)


def test_approach_speed_is_positive_when_closing() -> None:
    closing = pair_geometry(single(-20.0, 0.0), single(-25.0, 0.0, vx=3.0), HOOP)
    leaving = pair_geometry(single(-20.0, 0.0, vx=2.0), single(-25.0, 0.0, vx=-1.0), HOOP)
    assert np.isclose(closing.approach_speed[0], 3.0)
    assert np.isclose(leaving.approach_speed[0], -3.0)


def test_distance_sigma_adds_independent_errors_in_quadrature() -> None:
    geometry = pair_geometry(single(-20.0, 0.0, sigma=0.3), single(-25.0, 4.0, sigma=0.4), HOOP)
    assert np.isclose(geometry.sigma_distance[0], 0.5)


def test_angle_sigma_matches_numerical_jacobian() -> None:
    receiver = np.array([-18.0, 6.0])
    defender = np.array([-24.0, 2.0])
    sigma_r, sigma_d = 0.4, 0.7

    def angle(r: np.ndarray, d: np.ndarray) -> float:
        return float(pair_geometry(single(*r, sigma=sigma_r), single(*d, sigma=sigma_d), HOOP).angle[0])

    step = 1e-6
    grad_r = [(angle(receiver + step * e, defender) - angle(receiver - step * e, defender)) / (2 * step) for e in np.eye(2)]
    grad_d = [(angle(receiver, defender + step * e) - angle(receiver, defender - step * e)) / (2 * step) for e in np.eye(2)]
    expected = np.sqrt(sigma_r**2 * np.sum(np.square(grad_r)) + sigma_d**2 * np.sum(np.square(grad_d)))
    analytic = pair_geometry(single(*receiver, sigma=sigma_r), single(*defender, sigma=sigma_d), HOOP).sigma_angle[0]
    assert np.isclose(analytic, expected, rtol=1e-5)


def test_angle_sigma_reproduces_monte_carlo_spread() -> None:
    rng = np.random.default_rng(3)
    draws = 200_000
    sigma_r, sigma_d = 0.3, 0.5
    receiver = np.array([-18.0, 6.0])
    defender = np.array([-26.0, 1.0])
    noisy_r = receiver + rng.normal(0, sigma_r, (draws, 2))
    noisy_d = defender + rng.normal(0, sigma_d, (draws, 2))
    zeros = np.zeros(draws)
    sampled = pair_geometry(
        (noisy_r[:, 0], noisy_r[:, 1], zeros, zeros, zeros + sigma_r), (noisy_d[:, 0], noisy_d[:, 1], zeros, zeros, zeros + sigma_d), HOOP
    )
    analytic = pair_geometry(single(*receiver, sigma=sigma_r), single(*defender, sigma=sigma_d), HOOP)
    assert np.isclose(sampled.angle.std(), analytic.sigma_angle[0], rtol=0.05)
    assert np.isclose(sampled.distance.std(), analytic.sigma_distance[0], rtol=0.05)


def test_hoop_helpers() -> None:
    assert np.isclose(distance_to_point(np.array([-37.75]), np.array([4.0]), *HOOP)[0], 5.0)
    assert np.isclose(speed_toward_point(np.array([-30.0]), np.array([0.0]), np.array([-2.0]), np.array([1.0]), *HOOP)[0], 2.0)
