# qmc_low_des

Quasi-Monte Carlo (Sobol, Halton) vs. standard Monte Carlo for numerical integration, benchmarked on the convergence rate each method actually achieves. Built as a hands-on companion to honors-thesis work on geometric discrepancy.

## The idea

Monte Carlo integration estimates an integral by averaging a function over random points. Random points clump — some regions get oversampled, others get gaps — so the error only shrinks as O(N^-1/2): to halve the error you need 4x the samples.

Low-discrepancy sequences (Sobol, Halton) are deterministic point sets constructed to cover space evenly. Swapping them in for random points is "Quasi-Monte Carlo," and for smooth enough integrands it converges close to O(N^-1) instead — halving the error only takes ~2x the samples. The **Koksma–Hlawka inequality** is the theoretical bridge: integration error is bounded by (a smoothness property of the function) x (the discrepancy of the point set), so a lower-discrepancy point set directly implies lower integration error.

## What's here

- `qmc/sampling.py` — MC, Sobol, and Halton point generators (`scipy.stats.qmc`, scrambled for randomized QMC so error bars are comparable across methods)
- `qmc/integrands.py` — test integrands with known closed-form answers: a simple sum-of-squares sanity check, and the Genz Gaussian, a standard benchmark integrand from the QMC literature (Genz, 1984)
- `scripts/run_convergence.py` — sweeps N from 2^6 to 2^16, averages error over 25 independent randomizations per point, plots error vs. N on a log-log scale against O(N^-1/2) and O(N^-1) reference slopes
- `scripts/run_scatter.py` — N=256 points in 2D, MC vs. Sobol vs. Halton side by side
- `scripts/run_dimension_scaling.py` — same benchmark repeated at dimensions 1 through 32, showing where QMC's advantage breaks down
- `scripts/run_koksma_hlawka.py` — pools (discrepancy, error) pairs across all three methods and several N, testing the mechanism directly rather than just the outcome
- `tests/` — checks the closed-form integrals against high-sample Monte Carlo estimates, sanity-checks the samplers (shape, range, reproducibility, Sobol's power-of-2 requirement), and regression-checks the substantive claims behind each results plot (lower discrepancy, faster convergence, dimension breakdown, discrepancy-predicts-error)

## Results

**Convergence:** MC tracks the O(N^-1/2) reference line; Sobol and Halton track much closer to O(N^-1) and land roughly an order of magnitude lower in error at every sample count.

![Convergence comparison](results/convergence.png)

**Coverage:** at the same N, random points visibly clump while low-discrepancy points spread evenly across the square — the geometric reason the convergence rate differs.

![Scatter comparison](results/scatter_comparison.png)

**Dimension scaling:** QMC's advantage isn't free — it comes from being able to fill space evenly, and that gets harder as dimension grows relative to the sample budget. Holding N fixed at 2^14 and sweeping dimension from 1 to 32 (Genz Gaussian, difficulty held constant across d via sum(a_i^2)=const, shift parameters randomized per Genz's own convention to avoid symmetry artifacts), Sobol and Halton's edge over MC collapses from >100,000x at d=1 to roughly parity by d=32.

![Dimension scaling](results/dimension_scaling.png)

**Koksma–Hlawka in practice:** the inequality says error is bounded by discrepancy (times a constant depending only on the integrand). Testing that directly — fixing one integrand, then pooling (discrepancy, error) pairs from MC, Sobol, and Halton at N from 32 to 2048 — shows all three methods falling on the *same* log-log trend (slope ≈ 1.1, r ≈ 0.78). Discrepancy, not the algorithm label, is what's actually predicting the error; QMC just happens to produce point sets with low discrepancy.

![Koksma-Hlawka](results/koksma_hlawka.png)

## Running it

```
pip install -r requirements.txt
python3 scripts/run_convergence.py
python3 scripts/run_scatter.py
python3 scripts/run_dimension_scaling.py
python3 scripts/run_koksma_hlawka.py
python3 -m pytest
```
