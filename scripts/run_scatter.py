import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt

from qmc.sampling import mc_points, sobol_points, halton_points

N = 256
D = 2
SEED = 0

METHODS = {
    "Monte Carlo": mc_points(N, D, SEED),
    "Sobol (scrambled)": sobol_points(N, D, SEED),
    "Halton (scrambled)": halton_points(N, D, SEED),
}


def plot(out_path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharex=True, sharey=True)

    for ax, (name, points) in zip(axes, METHODS.items()):
        ax.scatter(points[:, 0], points[:, 1], s=10, alpha=0.7)
        ax.set_title(f"{name}\n(N={N})")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.2)

    fig.suptitle("Same N, same square: random clumping vs. low-discrepancy coverage")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out_path, dpi=150)
    print(f"saved plot to {out_path}")


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(exist_ok=True)
    plot(out_dir / "scatter_comparison.png")
