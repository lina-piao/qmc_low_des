import numpy as np
from scipy.stats import qmc

from qmc.sampling import mc_points, sobol_points, halton_points
from qmc.integrands import genz_gaussian, genz_gaussian_true


def test_discrepancy_predicts_error_across_methods():
    """Regression check on results/koksma_hlawka.png: pooling (discrepancy, error)
    pairs across MC/Sobol/Halton and several N for one fixed integrand should
    show a clear positive log-log relationship, as Koksma-Hlawka predicts."""
    d = 3
    a = np.array([5.0, 5.0, 5.0])
    u = np.array([0.3, 0.65, 0.5])
    true_value = genz_gaussian_true(a, u)

    n_values = [32, 128, 512, 2048]
    samplers = [mc_points, sobol_points, halton_points]
    reps = 4

    discrepancies, errors = [], []
    for n in n_values:
        for sampler in samplers:
            for rep in range(reps):
                x = sampler(n, d, seed=rep)
                discrepancies.append(qmc.discrepancy(x, method="L2-star"))
                estimate = np.mean(genz_gaussian(x, a, u))
                errors.append(max(abs(estimate - true_value), 1e-14))

    log_d = np.log(discrepancies)
    log_e = np.log(errors)
    correlation = np.corrcoef(log_d, log_e)[0, 1]

    assert correlation > 0.5
