import numpy as np
from scipy.stats import qmc


def mc_points(n, d, seed):
    rng = np.random.default_rng(seed)
    return rng.random((n, d))


def sobol_points(n, d, seed):
    """n must be a power of 2 for Sobol's balance guarantees to hold."""
    m = int(np.log2(n))
    if 2**m != n:
        raise ValueError(f"n={n} is not a power of 2; use sobol_points_base2 sizes")
    sampler = qmc.Sobol(d=d, scramble=True, seed=seed)
    return sampler.random_base2(m)


def halton_points(n, d, seed):
    sampler = qmc.Halton(d=d, scramble=True, seed=seed)
    return sampler.random(n)
