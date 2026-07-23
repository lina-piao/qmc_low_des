import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import qmc

from qmc.sampling import mc_points, sobol_points, halton_points
from qmc.integrands import genz_gaussian, genz_gaussian_true

D = 3
A = np.array([5.0, 5.0, 5.0])
U = np.array([0.3, 0.65, 0.5])  # off-center shift, avoids symmetry artifacts
TRUE_VALUE = genz_gaussian_true(A, U)

POWERS = np.arange(5, 12)  # N = 32 ... 2048
N_VALUES = 2**POWERS
N_REPS = 8

METHODS = {
    "Monte Carlo": mc_points,
    "Sobol (scrambled)": sobol_points,
    "Halton (scrambled)": halton_points,
}


def collect():
    """Pools (discrepancy, error) pairs across ALL methods and sample sizes for
    the same fixed integrand. Koksma-Hlawka says error <= V(f) * discrepancy --
    with f fixed, V(f) is a constant, so error should scale with discrepancy
    regardless of which method produced the point set. That's the claim being
    tested here: it's discrepancy, not the algorithm label, that predicts error.
    """
    discrepancies, errors, labels = [], [], []
    for n in N_VALUES:
        for name, sampler in METHODS.items():
            for rep in range(N_REPS):
                x = sampler(int(n), D, seed=rep)
                disc = qmc.discrepancy(x, method="L2-star")
                estimate = np.mean(genz_gaussian(x, A, U))
                error = abs(estimate - TRUE_VALUE)
                discrepancies.append(disc)
                errors.append(max(error, 1e-14))
                labels.append(name)
    return np.array(discrepancies), np.array(errors), np.array(labels)


def plot(discrepancies, errors, labels, out_path):
    fig, ax = plt.subplots(figsize=(7.5, 6))

    colors = {
        "Monte Carlo": "tab:blue",
        "Sobol (scrambled)": "tab:orange",
        "Halton (scrambled)": "tab:green",
    }
    for name, color in colors.items():
        mask = labels == name
        ax.scatter(discrepancies[mask], errors[mask], s=18, alpha=0.6, label=name, color=color)

    log_d = np.log(discrepancies)
    log_e = np.log(errors)
    slope, intercept = np.polyfit(log_d, log_e, 1)
    r = np.corrcoef(log_d, log_e)[0, 1]

    xs = np.linspace(discrepancies.min(), discrepancies.max(), 100)
    fit_line = np.exp(intercept) * xs**slope
    ax.plot(xs, fit_line, "k--", alpha=0.6, label=f"log-log fit: slope={slope:.2f}, r={r:.2f}")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Discrepancy (L2-star)")
    ax.set_ylabel("Integration error")
    ax.set_title("Koksma–Hlawka in practice: discrepancy predicts error\n(same integrand, all methods and N pooled)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"true value: {TRUE_VALUE:.6f}")
    print(f"log-log fit: slope={slope:.3f}, intercept={intercept:.3f}, r={r:.3f}")
    print(f"saved plot to {out_path}")


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(exist_ok=True)
    discrepancies, errors, labels = collect()
    plot(discrepancies, errors, labels, out_dir / "koksma_hlawka.png")
