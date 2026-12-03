# Round 2 Briefing for Prover `p1` (Question 1)

## 1. Assigned Direction & Scope
Address **Question 1** (`problem.md:92-93`) within the `LOO1-WLS-ADP` framework (`problem.md:21-41`):
1. Establish explicit finite-sample bounds for per-axis local-linear bias $B_a(h_k, \ell_k, \alpha_k)$, slope variance $V_{j,a}$, and signal-to-noise ratio along each index direction $a \in \{1, \dots, m\}$ under the anisotropic kernel $A_k$.
2. Characterize the exact phase boundary where shrinking a shared scalar bandwidth $h_k$ under fixed target mass $N_{\mathrm{loc}}$ necessarily degrades the weak axis $a = m$ (accounting for $\alpha_k$-bisection, center-mass heterogeneity, and noise-induced spectrum inflation $\ell_{k,m}$).
3. Respect `problem.md:103-107`: no oracle parameters in any algorithmic criterion, explicitly state any specialization (e.g., homoskedastic vs. heteroskedastic $\sigma_i^2$, `F_WLS` vs. `F_LOO1`), and validate limits/inequalities numerically in `rounds/r02/scripts/`.

## 2. Verified Ledger Lemmas (`L#`) & Excluded Dead Ends (`D#`)
Cite promoted lemmas from `ledger.md` by ID; do **not** re-prove them:
- **`L1`** (`ledger.md:8-112`): Exact Gaussian-kernel tilted moments, mass–volume coupling $\overline{N}^{\mathrm{pop}}$, coupled single-kernel bias–SNR barrier ($\mathrm{Bias}_1^2 \le \sigma^2$ vs. $\mathrm{SNR}_{\mathrm{loc},2} \ge 1$), and $\alpha$-inflation under decreasing $\ell_2$.
- **`L2`** (`ledger.md:113-241`): Gaussian-design expected mass $\overline{M}(h_k,\ell_k,\alpha_k)$, $\alpha_k=0$ feasibility threshold $h_{\mathrm{feas}}(\ell_k, N_{\mathrm{loc}})$, and Chebyshev weak-axis variance bound $\overline{\Sigma}_{mm}^{\mathrm{pop}} \le \min(2, \kappa_m h_k^2/\ell_{k,m})$.
- **`L3`** (`ledger.md:243-348`): Exact single-center `F_WLS` ($\tau_j=0$) Grassmannian directional derivative $T_{j,1}+T_{j,2}$, $(1 + 1/\mathrm{SNR}_{j,a}^2)$ variance inflation, and noiseless Hessian curvature.
- **`L4`** (`ledger.md:350-509`): Exact `F_LOO1` decomposition $S_k + 2C_k + Q_k$, uniform PSD sandwich on $M_k(Y)$, cross-term variance bound, and Fact-4 noise-factor $\rho_k(Y)$ positivity.
- **`L5`** (`ledger.md:510-712`): Finite-sample ellipsoid geometry, 5-term slope decomposition (ridge, leakage, curvature, noise), per-axis bias bounds, and slope variance upper/lower bounds.
- **Avoid dead ends:** **`D1`** (`ledger.md:716-719`: unregularized single-scale `Gr(d,m)` $\epsilon$-net fails when $d-m > 2N_{\mathrm{loc}}$ or $\|E\|_F \to 0$), **`D2`** (`ledger.md:721-724`: $h_\perp = h_k/\alpha_k \ll 1$ is false under fixed $N_{\mathrm{loc}}$), **`D3`** (`ledger.md:726-729`: rank-1 mean-subtraction difference is $\Theta(n^{-1/2})$, not $O(n^{-1})$).

## 3. Selective Prior-Attempt Lessons (`rounds/r01/`)
- `rounds/r01/draft_p1.md:259-263,309-314` (`verdict_ind_p1.json:8-10`): **Dead end**—the Epanechnikov ratio claimed as $\to 2(m+4)/(m+10)$ omits Jacobian/volume factors and diverges as $O(h^{-m})$; only $\mathbb{E}[K(t)^2\Delta_m^2]/\mathbb{E}[K(t)\Delta_m^2] \to 8/(m+10)$ holds.
- `rounds/r01/draft_p1.md:379-394,406` (`verdict_ind_p1.json:13-15`): Theorem 1(2) leaped from population $\overline{\mathrm{SNR}}_m^2 < 1$ to finite-sample $\mathrm{Var}(T_{j,2}) > \mathrm{Var}(T_{j,1})$ without a lower bound on $V_{j,m}$, ignored high-density centers ($N_j > N_{\mathrm{loc}}$), and misapplied unweighted $1/|\mathcal{A}|$ Jensen to $N_j$-weighted `F_WLS`.
- `rounds/r01/draft_p1.md:395-403` (`verdict_cross.json:11`): Theorem 1(3) asserted $\ell_{k,m} \asymp (\lambda_m/\lambda_1)^{\beta/2}$ without proof—invalidated near $h_{\mathrm{crit}}$ by `p3` Lemma E (`rounds/r01/draft_p3.md:169-187`), which shows finite-sample slope noise drives $\ell_{k,m} \uparrow 1$ as $h_k \downarrow 0$—and never proved necessity of $h_k \le h_{\mathrm{bias},1}$.
- `verdict_cross.json:4-9`: Treating `k >= 1` data-adaptive weights $w_{ji}^{(k)}$ as $\varepsilon$-independent given $X$ is invalid without sample splitting or uniform concentration; also reconcile `SNR` vs. `SNR^2` notation (`p1` uses `SNR^2` where `p2`/`p3` use `SNR`) and distinguish the $\mathrm{SNR}_{\mathrm{loc}} = 1$ variance-crossover scale from the full collapse scale $v_m \sim (\sigma^2/\lambda_m)\sqrt{(d-m)/(n N_{\mathrm{loc}})}$.

## 4. Standing Rules (`advisor_rules.md`)
- Match theorem statements to proofs verbatim; explicitly flag any narrowing from `problem.md` (e.g., $\sigma_i^2 \equiv \sigma^2$, `F_WLS` vs. `F_LOO1`, or sample-split vs. coupled iterates).
- Audit `k >= 1` $\varepsilon$-dependence explicitly; guard all strict inequalities, `0/0` denominators, and rank-deficient $\Sigma_j(Y)$ cases.
- Define $\mathrm{SNR}_{j,a}^2$ vs. $\mathrm{SNR}_{\mathrm{loc},a}$ explicitly; verify all limits/constants with Python checks.

## 5. Suggested Starting Angles (Options)
- **Option A (Finite-sample `V_{j,m}` lower bound & weighted aggregation):** Pair `L5` Part 3(b)–(c) with concentration on $\Sigma_j(B_k)$ (or core-set weights $\mathcal{S}_j(\delta)$) to derive a genuine lower bound on $V_{j,m}$ and an $N_j$-weighted (rather than $1/|\mathcal{A}|$) crossover statement across centers.
- **Option B (Coupled spectrum + necessity in the phase boundary):** Incorporate noise-induced $\ell_{k,m} \uparrow 1$ (`rounds/r01/draft_p3.md:169-187`) alongside `L1` Part 4 / `L2` Part 2, and prove a genuine lower bound (rather than an upper bound) for strong-axis bias vs. $h_k$ (e.g., via a concrete quadratic/nonlinear lower bound as in `L1` Part 2).
- **Option C (`F_LOO1` & multi-center overlap bridge):** Use `L4` (decomposition, $M_k(Y)$ sandwich, $\rho_k$ bounds) to quantify how leverage weights $(1-\tilde\ell_{ji})^{-1}$, ridge $\tau_j$, and cross-center overlap affect the `L3` gradient-variance crossover and `k >= 1` conditioning.
