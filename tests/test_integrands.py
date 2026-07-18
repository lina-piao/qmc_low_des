import numpy as np
import pytest

from qmc.sampling import mc_points
from qmc.integrands import (
    sum_of_squares,
    sum_of_squares_true,
    genz_gaussian,
    genz_gaussian_true,
)


def test_sum_of_squares_true_matches_monte_carlo():
    d = 4
    x = mc_points(200_000, d, seed=0)
    estimate = np.mean(sum_of_squares(x))
    assert estimate == pytest.approx(sum_of_squares_true(d), abs=1e-2)


def test_genz_gaussian_true_matches_monte_carlo():
    a = np.array([5.0, 5.0, 5.0, 5.0])
    u = np.array([0.5, 0.5, 0.5, 0.5])
    x = mc_points(200_000, 4, seed=0)
    estimate = np.mean(genz_gaussian(x, a, u))
    assert estimate == pytest.approx(genz_gaussian_true(a, u), abs=1e-3)
