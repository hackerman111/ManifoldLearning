# Round 1, prover 1

Address Goal 1 in `problem.md:72–78,88–93`. Give finite-sample per-axis bias and SNR for an explicitly defined local coefficient or directional contrast, then characterize what the fixed-mass constraint implies about degradation. Distinguish local coefficient detectability from EDR capture and from the minimizer of the capped LOO1 objective. The ledger and round record have no entries. The facts in `problem.md:45–58` are assumed inputs, with no promoted L# or D#.

## Relevant prior evidence

- `docs/tex/ADP_LOO1_WLS.tex:222–244,693–725` (git object `dbcc3ea`). The positive fixed point controls a scalar quadratic population recursion at fixed bandwidth and strongest signal. It gives neither a finite-sample variance bound nor monotonicity along a joint bandwidth/mass trajectory.
- `docs/tex/ADP_LOO1_WLS.tex:574–646`. The population Taylor argument controls squared response approximation for profiled unpenalized WLS. Coefficient bias requires applying the inverse local Gram and accounting for ridge and alignment.
- `problem.md:74–84` and `literature.md:10–12`. The reported weak-coordinate drop is a diagnostic. Production fixes an average kernel weight sum subject to feasibility and separately filters active centers. The Add example’s coordinate derivative energy ratio differs from the eigengap, since the first and third derivatives have a nonzero cross moment.

## Starting options

For a fixed design and design-measurable windows and basis, put $H=(Z^\top A_j Z+\tau I)^{-1}Z^\top A_j$. Its rows annihilate constants. For $f=f(\mu)+Zb+R$ at a correctly aligned basis, the coefficient bias relative to $b$ is $HR-\tau G^{-1}b$ and its covariance is $H\operatorname{diag}(\sigma_i^2)H^\top$. A misaligned basis adds the omitted linear term. Apply an axis-specific bound to the Taylor remainder (include mixed Hessian terms), then pair it with the exact variance or Chebyshev under the stated covariance assumption. State the target slope, SNR convention, and degeneracies. Response-adaptive windows require separate justification (`literature.md:9`); overlapping neighborhoods reuse noise.

Look for an exact comparison using the residualized weak regressor or the squared coefficient mean-to-SD ratio. With an aligned Gaussian design and Gaussian profile, population window covariance is explicit (`literature.md:18`), but the variance of empirical WLS also involves squared weights. Any scalar threshold should specify whether it applies to a proxy, a population quantity, or the empirical estimator.

For a concrete test of universal shrinkage, try one center at zero in $d=3,m=2$ with the actual compact profile $(1-q^2)_+$. Use two sign-symmetric groups in coordinates $(z_1,z_2,x_\perp)$ of magnitudes $(1/\sqrt{10},2,4)$ and $(1/\sqrt{10},1,1)$, equal counts, $\ell=(1,1/2)$, $t=h^{-2}$, $s=t\alpha^2$, and $g=g_1(z_1)+\varepsilon z_2$. At $t=.02,s=.01$, group radii are $.202,.022$. Along fixed mass, $q_A^2+q_B^2$ stays constant locally and $q_A$ decreases as $t$ increases. The larger weak-spread group gains weight and the two weights become more equal. Check the homoskedastic linear-slope SNR directly from $\varepsilon^2(\sum_i w_i z_{2i}^2)^2/(\sigma^2\sum_i w_i^2 z_{2i}^2)$, including any ridge cancellation. For the opposite trend, swap the orthogonal magnitudes and initialize at $t=.02,s=.001$, yielding radii $.043,.028$ with $q_A$ increasing. In each case choose the target from the initial weights and check the bisection solution remains interior.

Apply `advisor_rules.md:3–4` to every assumption, inequality and edge case. Label added restrictions explicitly and preserve the distinction between theoretical oracle quantities and a non-oracle algorithm under `problem.md:103–107`.
