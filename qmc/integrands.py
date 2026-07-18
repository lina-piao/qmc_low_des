import numpy as np
from scipy.special import erf


def sum_of_squares(x):
    return np.sum(x**2, axis=1)


def sum_of_squares_true(d):
    return d / 3.0


def genz_gaussian(x, a, u):
    """Standard Genz (1984) test integrand: a Gaussian bump inside the unit cube."""
    return np.exp(-np.sum((a * (x - u))**2, axis=1))


def genz_gaussian_true(a, u):
    """Closed-form integral of genz_gaussian over [0,1]^d, one erf term per dimension."""
    per_dim = (np.sqrt(np.pi) / (2 * a)) * (erf(a * (1 - u)) + erf(a * u))
    return np.prod(per_dim)
