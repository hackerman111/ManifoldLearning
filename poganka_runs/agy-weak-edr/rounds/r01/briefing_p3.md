# Round 1 Briefing — Prover `p3` (Question 3: Noise-Floor-Safe Step Selection & Coupled Convergence)

## 1. Assigned Direction & Scope
Address **Question 3** (`problem.md:98-100`) under the constraints of `problem.md:103-107`:
1. Formulate a **data-driven, oracle-free** outer-loop step selection or early-stopping criterion replacing naive `argmin_k F_LOO1(B_k)` (`select_step="best"`), and **prove** it prevents weak-axis collapse caused by $O(\sigma^2/n)$ (or $O(\sigma^2 m(d-m)/n)$) empirical overfitting below the noise floor.
2. Analyze **stability and convergence** of the coupled outer-loop dynamics $(B_k, h_k, \alpha_k, \ell_k)$ under bandwidth shrinkage $h_{k+1} = h_k / a$, $\alpha_k$-bisection for fixed target mass $N_{\mathrm{loc}}$, Grassmann minimization of $F_{\mathrm{LOO1}}$, and subcritical spectrum update $\ell_{k+1,a} = (s_a/s_1)^\beta$ ($\beta \in (0,1)$).

Your criterion must require **no** oracle knowledge of $\sigma^2$, $B_\star$, or $\lambda_m$, preserve $O(ndm)$ ambient-dimension scaling, and remain compatible with `LOO1-WLS-ADP`.

---

## 2. Relevant Verified Lemmas (`L#`) & Excluded Dead Ends (`D#`)
- `ledger.md:1-9`: **Empty** (Round 1; no promoted `L#` or `D#` yet).
- **Assumed Baseline Facts** (`problem.md:45-58`; details in `literature.md:45-58`):
  - **Fact 2:** Subcritical $\beta \in (0,1)$ eliminates superexponential collapse $\ell_{k,2}\to 0$ in the 1D quadratic fixed-$(h,s_1)$ recursion, yielding positive fixed point $\ell_\star = c^{1/(1-\beta)}$ (`tests/test_loo1_wls.py:485-510`).
  - **Fact 4:** Exact 3-term heteroskedastic/clipped/ridge noise expectation identity for $F_{\mathrm{LOO1}}^{\mathrm{noise}}(Y)$ (`literature.md:55-58`).

---

## 3. Prior-Attempt Lessons & Concrete Workspace Pointers
- `record.jsonl`: **Empty** (no prior prover drafts in this run).
- **Empirical Failure Benchmark to Explain & Prevent** (`problem.md:80-82`): On `Add(25,3)` seed 7 ($\sigma^2 = 0.09$), `select_step="best"` picks $k=6$ ($h=0.725$, `err=0.0868`) over $k=5$ ($h=1.025$, `err=0.0870`), collapsing weak-axis capture $A_3: 0.497 \to 0.165$ ($\mathrm{EDR}: 0.4292 \to 0.5490$).
- **Exact Current Outer-Loop Mechanics:**
  - `ADP/engine/common/index_fit.py:887-943`: rotates $B_{k+1}$ and updates $\ell_{k+1}$ via `subcritical_eigenvalues`, records `fit_error = final_objective / sum(mass)`, updates `best_index` whenever `fit_error < best_error`.
  - `ADP/engine/common/index_fit.py:948-994`: shrinks $h_{k+1}=h_k/a$, solves for $\alpha_{k+1}$ (`calculate_alpha_k`, `ADP/engine/common/calculus.py:259-388`), stops on `h < h_min`, `outer_steps`, or `local_mass_limit`, then returns `best_index` if `select_step="best"`.
  - `ADP/engine/common/loo1_wls.py:413-455`: `subcritical_eigenvalues` computes SVD of $\mathrm{diag}(\sqrt{N_j})C_{\mathrm{act}}$ and sets $\ell_{k+1,a} = \max(s_a/s_1, 10^{-12})^\beta$.
  - `ADP/core/experimental_centers.py:10-63`: existing `lambda_floor`/`logdet` experimental hooks for `estimator="new"` (not wired into `loo1_wls`).

---

## 4. Standing Rules (`advisor_rules.md:1-5`)
- Justify **every** inequality, quantifier, edge case (e.g., $\tilde\ell_{ji}$ clipping, $\tau_j>0$ ridge, $\alpha_k \to 0$ or `local_mass_limit`, near-singular $G_j$), and citation explicitly.
- Do not invoke oracle quantities ($\sigma^2, B_\star, \lambda_m$) inside any algorithmic threshold.

---

## 5. Suggested Starting Angles (Options, Not Prescriptions)
- **Option A (Lepskii / Penalized Objective Gap):** Compare `literature.md:80-84` — pair `F_LOO1(B_k)/N_tot` (or step-to-step subspace change $\|P_{k+1}-P_k\|_F$ / weak-component statistic) against an explicit complexity/overfitting margin $C\,\hat{\sigma}^2 \frac{m(d-m)}{n}$ or per-axis $\frac{\hat{\sigma}^2(d-m)}{n}$, using a consistent oracle-free $\hat{\sigma}^2$ estimator (e.g., pilot high-bandwidth / held-out / low-$m$ NN differences, avoiding overfitting bias from small-$h_k$ residuals).
- **Option B (Noise-Corrected Stopping via Fact 4 + Empirical Effective Degrees of Freedom):** Bound the finite-sample fluctuation of $\min_{B \in \mathrm{Gr}(d,m)} F_{\mathrm{LOO1}}(B) - F_{\mathrm{LOO1}}(B_\star)$ uniformly over $k \le K_{\max}$ via Fact 4 and matrix/sub-Gaussian concentration (`literature.md:86-87`), proving a sharp stopping threshold where further reduction $\Delta F_{\mathrm{LOO1}}$ is indistinguishable from noise optimization.
- **Option C (Coupled Discrete Dynamical System):** Model $(B_k, h_k, \alpha_k, \ell_k)$ jointly—how shrinking $h_k$ and adjusting $\alpha_k$ to hold $N_{\mathrm{loc}}$ fixed shifts per-axis variance $\mathrm{Var}_{a_j}(z_a)$, enters $c_j(B_k)$ and singular values $s_a$, and feeds back into $\ell_{k+1,a}$ and $B_{k+1}$—establishing invariant basins, contraction conditions, or exact failure boundaries when $h_k$ crosses the weak-axis noise threshold.
- **Option D (Numerical Sanity Check):** Run small Python/NumPy checks on `Add(25,3)` or a 2D strong+weak toy model to validate any proposed stopping criterion and coupled fixed-point/collapse predictions before/alongside proving.
