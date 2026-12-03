# Round 1 Briefing — Prover p2 (Question 2: Per-Axis Freezing / Decoupled Anisotropy or Impossibility)

## 1. Assigned Direction & Scope
You own **Question 2** (`cogentic_runs/agy-weak-edr/problem.md:95-97`), subject to the constraints in `cogentic_runs/agy-weak-edr/problem.md:103-107`:
- **Option A (Constructive):** Design a **fully data-driven** (no oracle $B_\star$, $\sigma^2$, or $\lambda_m$) rule that freezes or decouples per-axis effective bandwidths $h_{k,a} = h_k / \sqrt{\ell_{k,a}}$ when axis $a$'s marginal SNR approaches the noise floor while allowing strong curved axes to shrink further, and prove a **non-asymptotic recovery bound** (ideally matching Assouad scaling $\frac{\sigma^2(d-m)}{n\lambda_m}$ up to bias and log factors). Stay compatible with the local-linear `LOO1-WLS-ADP` framework and $O(ndm)$ complexity.
- **Option B (Impossibility):** Prove a **sharp impossibility / lower-bound theorem** showing when *no* single-kernel metric $A_k$ of the form in `problem.md:24` (with fixed scalar mass constraint $N_{\mathrm{loc}}$ or shared center weights $w_{ji}$) can simultaneously achieve optimal rates on both strong curved axes and weak nearly-linear axes.

*(Note: A hybrid result—an exact impossibility theorem for single-kernel $A_k$ plus a provably sound decoupled/multi-scale or floor-clamped modification—is also valid if every claim is rigorously proved.)*

## 2. Verified Lemmas (`L#`) & Excluded Dead Ends (`D#`)
- `cogentic_runs/agy-weak-edr/ledger.md`: **Empty** (Round 1; no promoted lemmas or excluded dead ends yet).
- **Baseline Established Facts (assumed known, do not reprove):** `cogentic_runs/agy-weak-edr/problem.md:45-58` and `cogentic_runs/agy-weak-edr/literature.md:45-58` (Assouad bound $\min(1/16, \frac{\sigma^2(d-m)}{32n\varepsilon^2})$, non-collapse for $\beta \in (0,1)$, population consistency of global minimizer, exact 3-term noise identity).

## 3. Prior-Attempt Lessons & Key Baseline Pointers
- `cogentic_runs/agy-weak-edr/record.jsonl`: **No prior rounds** (Round 1 baseline).
- **Failure mechanism to address:** `cogentic_runs/agy-weak-edr/problem.md:74-78` — shrinking shared $h_k$ under fixed $N_{\mathrm{loc}}$ increases $\alpha_k$ / alters per-axis variance, driving weak-axis SNR below detection while strong axes still need $h_k \downarrow$ to cut $O(L_{2,a} h_{k,a}^2)$ bias; sequential deflation fails via $\lambda_1 \sin^2\theta_1$ leakage (`problem.md:83-84`).
- **Current kernel & spectrum mechanics (workspace pointers):**
  - `ADP/engine/common/weights.py:88-184` — computes $w_{ji} = K((\alpha^2\cdot\mathrm{residual2}+\mathrm{principal2})/h^2)$, coupling $h_{k,a} = h_k/\sqrt{\ell_{k,a}}$ and $h_{k,\perp} = h_k/\alpha_k$.
  - `ADP/engine/common/calculus.py:259-388` (and `ADP/engine/common/loo1_wls.py:703-824`) — bisects $\alpha_k \in [0,1]$ for average mass $N_{\mathrm{loc}}$.
  - `ADP/engine/common/loo1_wls.py:413-455` — updates $\ell_{k+1,a} = \max(s_a/s_1, 10^{-12})^\beta$, enforcing $\ell_{k+1,1}=1$ without any SNR-based freeze or lower bound.
  - `ADP/core/experimental_centers.py:10-63` & `ADP/engine/common/experimental_step.py:42-164` — existing `lambda_floor` ideas for `estimator="new"` (not wired into `loo1_wls`).
  - `cogentic_runs/agy-weak-edr/literature.md:64-87` — summary of ADP/rMAVE mass-volume coupling, per-axis bias/variance scaling, difference-based $\hat{\sigma}^2$ (Rice/Spokoiny), Lepskii scale comparison, and Tropp matrix Bernstein concentration.

## 4. Standing Rules (`cogentic_runs/agy-weak-edr/advisor_rules.md`)
- Justify **every** inequality, quantifier, edge case, and citation; assume verifiers treat every unproved step as wrong.
- Do not use oracle quantities ($B_\star, \sigma^2, \lambda_m$) in any proposed algorithm or stopping/freezing threshold.

## 5. Suggested Starting Angles (Choose or Combine Freely)
1. **Impossibility / Trade-off Analysis First:** In the stylized 2D model $g(z_1, z_2) = g_1(z_1) + \varepsilon z_2$ (e.g., $g_1(z_1) = \tfrac{1}{2} z_1^2$ or $\sin(z_1)$) under Gaussian $X \sim N(0,I_d)$, check how a single kernel $A_k$ with fixed $N_{\mathrm{loc}}$ couples $(h_{k,1}, h_{k,2}, h_{k,\perp})$ through the volume $\prod_a h_{k,a} \cdot h_{k,\perp}^{d-m}$ and whether $h_{k,2} = h_k/\sqrt{\ell_{k,2}}$ can stay $\Omega(1)$ while $h_{k,1} \ll 1$ and $\alpha_k \le 1$—or whether a single-kernel metric forces an unavoidable bias–variance gap when $d$ is moderate/large.
2. **Oracle-Free Per-Axis Freezing ($h_{k,a}$ Cap):** Parameterize $\ell_{k,a}$ or separate per-axis widths $h_{k,a}$ directly, freezing $h_{k,a}$ (or setting $\ell_{k,a} \leftarrow (h_k / h_{\mathrm{freeze},a})^2$) once an empirical axis-level SNR / $t$-statistic (using an oracle-free variance proxy $\hat{\sigma}^2$ from pilot/difference residuals and local leverage variance) crosses a data-driven threshold, then prove non-asymptotic Wedin + concentration bounds.
3. **Numerical Sanity Check:** Test candidate rules or verify lower-bound scaling on $\mathrm{Add}(25,3)$ ($n=1000, d=25, \sigma=0.3$) or the 2D strong-curved + weak-linear model via short Python/NumPy checks.
