import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib.pyplot as plt

from qmc.sampling import mc_points, sobol_points, halton_points
from qmc.integrands import genz_gaussian, genz_gaussian_true

DIMENSIONS = [1, 2, 4, 8, 16, 32]
N = 2**14
N_REPS = 20
TOTAL_A_SQUARED = 100.0  # sum(a_i^2) held fixed across d so integrand "difficulty" is comparable

METHODS = {
    "Monte Carlo": mc_points,
    "Sobol (scrambled)": sobol_points,
    "Halton (scrambled)": halton_points,
}


def integrand_params(d):
    # u drawn off-center (not 0.5) so the integrand isn't symmetric about the
    # sampling grid -- a fixed u=0.5 lets low-discrepancy points cancel error
    # almost exactly by construction, which overstates the effect (Genz's own
    # convention is to randomize the shift for this reason).
    rng = np.random.default_rng(d)
    a = np.full(d, np.sqrt(TOTAL_A_SQUARED / d))
    u = rng.uniform(0.2, 0.8, size=d)
    return a, u


def relative_error(sampler, d, a, u, true_value, seed):
    x = sampler(N, d, seed)
    estimate = np.mean(genz_gaussian(x, a, u))
    error = abs(estimate - true_value) / true_value
    return max(error, 1e-14)


def run():
    results = {name: [] for name in METHODS}
    for d in DIMENSIONS:
        a, u = integrand_params(d)
        true_value = genz_gaussian_true(a, u)
        for name, sampler in METHODS.items():
            errors = [relative_error(sampler, d, a, u, true_value, seed=rep) for rep in range(N_REPS)]
            results[name].append(np.mean(errors))
    return results


def plot(results, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    for name, errors in results.items():
        ax.semilogy(DIMENSIONS, errors, marker="o", label=name)
    ax.set_xlabel("Dimension (d)")
    ax.set_ylabel("Mean relative error")
    ax.set_title(f"Error vs. dimension (N={N})")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    mc_errors = np.array(results["Monte Carlo"])
    for name in ["Sobol (scrambled)", "Halton (scrambled)"]:
        speedup = mc_errors / np.array(results[name])
        ax.semilogy(DIMENSIONS, speedup, marker="o", label=name)
    ax.axhline(1.0, color="k", linestyle="--", alpha=0.4, label="no advantage")
    ax.set_xlabel("Dimension (d)")
    ax.set_ylabel("MC error / QMC error")
    ax.set_title("QMC advantage vs. dimension")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.suptitle("QMC's advantage over standard Monte Carlo shrinks as dimension grows")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=150)
    print(f"saved plot to {out_path}")
    for d, mc, sobol, halton in zip(
        DIMENSIONS, results["Monte Carlo"], results["Sobol (scrambled)"], results["Halton (scrambled)"]
    ):
        print(f"d={d:>3}  MC={mc:.2e}  Sobol={sobol:.2e} (x{mc/sobol:5.1f})  Halton={halton:.2e} (x{mc/halton:5.1f})")


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(exist_ok=True)
    results = run()
    plot(results, out_dir / "dimension_scaling.png")
