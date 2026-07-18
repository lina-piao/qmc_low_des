import numpy as np
import pytest

from qmc.sampling import mc_points, sobol_points, halton_points


@pytest.mark.parametrize("sampler", [mc_points, halton_points])
def test_shape_and_range(sampler):
    x = sampler(100, 3, seed=0)
    assert x.shape == (100, 3)
    assert np.all(x >= 0) and np.all(x <= 1)


def test_sobol_shape_and_range():
    x = sobol_points(128, 3, seed=0)
    assert x.shape == (128, 3)
    assert np.all(x >= 0) and np.all(x <= 1)


def test_sobol_rejects_non_power_of_two():
    with pytest.raises(ValueError):
        sobol_points(100, 2, seed=0)


def test_seeds_are_reproducible():
    a = mc_points(50, 2, seed=42)
    b = mc_points(50, 2, seed=42)
    np.testing.assert_array_equal(a, b)
