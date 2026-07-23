import numpy as np

from qmc.sampling import mc_points, sobol_points
from qmc.integrands import genz_gaussian, genz_gaussian_true


def _relative_error(sampler, n, d, a, u, true_value, seed):
    x = sampler(n, d, seed)
    estimate = np.mean(genz_gaussian(x, a, u))
    return abs(estimate - true_value) / true_value


def _advantage(d, n, reps):
    rng = np.random.default_rng(d)
    a = np.full(d, np.sqrt(100.0 / d))
    u = rng.uniform(0.2, 0.8, size=d)
    true_value = genz_gaussian_true(a, u)

    mc_err = np.mean([_relative_error(mc_points, n, d, a, u, true_value, s) for s in range(reps)])
    sobol_err = _relative_error(sobol_points, n, d, a, u, true_value, seed=0)
    return mc_err / max(sobol_err, 1e-14)


def test_qmc_advantage_shrinks_with_dimension():
    """Regression check on results/dimension_scaling.png: QMC's edge over MC
    should be far larger in low dimension than in high dimension, for a fixed
    sample budget."""
    n = 2**12
    reps = 5

    low_d_advantage = _advantage(d=1, n=n, reps=reps)
    high_d_advantage = _advantage(d=32, n=n, reps=reps)

    assert low_d_advantage > high_d_advantage
