import numpy as np
from scipy.stats import qmc

from qmc.sampling import mc_points, sobol_points, halton_points
from qmc.integrands import genz_gaussian, genz_gaussian_true

N = 256
D = 2
N_MC_REPS = 20


def test_qmc_sequences_have_lower_discrepancy_than_random():
    """The defining property of a "low-discrepancy sequence": this is the
    actual claim the project is named after, not just a sanity check on shape."""
    mc_discrepancy = np.mean(
        [qmc.discrepancy(mc_points(N, D, seed=s)) for s in range(N_MC_REPS)]
    )
    sobol_discrepancy = qmc.discrepancy(sobol_points(N, D, seed=0))
    halton_discrepancy = qmc.discrepancy(halton_points(N, D, seed=0))

    assert sobol_discrepancy < mc_discrepancy
    assert halton_discrepancy < mc_discrepancy


def test_qmc_integration_error_smaller_than_mc_for_genz_integrand():
    """Regression check on the core empirical claim in results/convergence.png:
    at matched N, QMC error should be smaller than MC error, on average."""
    n = 2**12
    a = np.array([5.0, 5.0])
    u = np.array([0.5, 0.5])
    true_value = genz_gaussian_true(a, u)

    mc_errors = [
        abs(np.mean(genz_gaussian(mc_points(n, D, seed=s), a, u)) - true_value)
        for s in range(N_MC_REPS)
    ]
    sobol_error = abs(
        np.mean(genz_gaussian(sobol_points(n, D, seed=0), a, u)) - true_value
    )
    halton_error = abs(
        np.mean(genz_gaussian(halton_points(n, D, seed=0), a, u)) - true_value
    )

    assert sobol_error < np.mean(mc_errors)
    assert halton_error < np.mean(mc_errors)
