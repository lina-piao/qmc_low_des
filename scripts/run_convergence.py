import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib.pyplot as plt

from qmc.sampling import mc_points, sobol_points, halton_points
from qmc.integrands import genz_gaussian, genz_gaussian_true

D = 4
A = np.array([5.0, 5.0, 5.0, 5.0])
U = np.array([0.5, 0.5, 0.5, 0.5])
TRUE_VALUE = genz_gaussian_true(A, U)

POWERS = np.arange(6, 17)          # N = 2^6 ... 2^16
N_VALUES = 2**POWERS
N_REPS = 25                        # independent randomizations per N, for error bars

METHODS = {
    "Monte Carlo": mc_points,
    "Sobol (scrambled)": sobol_points,
    "Halton (scrambled)": halton_points,
}


def estimate_error(sampler, n, seed):
    x = sampler(n, D, seed)
    estimate = np.mean(genz_gaussian(x, A, U))
    return abs(estimate - TRUE_VALUE)


def run():
    results = {name: [] for name in METHODS}
    for n in N_VALUES:
        for name, sampler in METHODS.items():
            errors = [estimate_error(sampler, int(n), seed=rep) for rep in range(N_REPS)]
            results[name].append(np.mean(errors))
    return results


def plot(results, out_path):
    fig, ax = plt.subplots(figsize=(7, 5.5))

    for name, errors in results.items():
        ax.loglog(N_VALUES, errors, marker="o", markersize=4, label=name)

    ref = results["Monte Carlo"][0] * (N_VALUES[0] / N_VALUES) ** 0.5
    ax.loglog(N_VALUES, ref, "k--", alpha=0.4, linewidth=1, label=r"$O(N^{-1/2})$ reference")
    ref2 = results["Sobol (scrambled)"][0] * (N_VALUES[0] / N_VALUES)
    ax.loglog(N_VALUES, ref2, "k:", alpha=0.4, linewidth=1, label=r"$O(N^{-1})$ reference")

    ax.set_xlabel("Number of samples (N)")
    ax.set_ylabel("Mean absolute error")
    ax.set_title(f"MC vs QMC convergence — Genz Gaussian integrand, d={D}")
    ax.legend()
    ax.grid(True, which="both", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"true value: {TRUE_VALUE:.6f}")
    print(f"saved plot to {out_path}")


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(exist_ok=True)
    results = run()
    plot(results, out_dir / "convergence.png")
