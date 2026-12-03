# Round 2 Briefing — Prover p3 (Question 3)

## Assigned Direction & Scope
Address **Question 3** ([problem.md:98-100](file:///home/papayka/Documents/AMI/Vlad_EDR/EDR_code/cogentic_runs/agy-weak-edr/problem.md#L98-L100)):
1. Formulate a **strictly oracle-free** outer-step selection / early-stopping criterion (replacing `argmin_k F_LOO1(B_k)`) that provably prevents weak-axis collapse from $O(\sigma^2/n)$ empirical overfitting and noise-floor crossing.
2. Rigorously analyze stability, invariant basins, and collapse/inflation boundaries of the coupled $(B_k, h_k, \alpha_k, \ell_k)$ dynamics in `LOO1-WLS-ADP`.
3. Respect `problem.md:105-107` (no oracle $B_\star, \sigma^2, \lambda_m$; $O(ndm)$ scaling; flag any homoskedastic narrowing vs. `problem.md:9`).

---

## Verified Ledger (`ledger.md`) — Build On, Do Not Re-Prove
- **`L4` (`ledger.md:350-509`):** Exact `LOO1-WLS` decomposition $F_{\mathrm{LOO1}}^{(k)} = S_k + 2C_k + Q_k$, uniform PSD sandwich $0 \preceq M_k(Y) \preceq (1-\ell_{\max})^{-1}\mathrm{diag}(w_\cdot^{(k)})$, cross-term variance bound $\mathrm{Var}_\varepsilon(C_k\mid X) \le \sigma^2\|M_k(Y)\|_{\mathrm{op}} S_k(Y)$, and exact Fact-4 trace identity/positivity for $\rho_k(Y)$. *(Part 3 requires $w^{(k)}, \mathcal{A}_k, \tau_j, Y$ deterministic given $X$, plus homoskedastic $\sigma^2$.)*
- **`L5` (`ledger.md:510-713`):** Ellipsoid support/variance bounds ($\Sigma_{j,aa}(B_k) < h_{k,a}^2$), 5-term slope decomposition $c_j(Y)$, curvature/leakage bounds, and **heteroskedastic** slope variance bounds $V_{j,a}(Y)$ + Gram-inverse bounds.
- **`L2` (`ledger.md:113-242`):** Exact Gaussian-design expected mass $\overline{M}(h_k,\ell_k,\alpha_k)$, $\alpha_k=0$ feasibility cutoff $h_{\mathrm{feas}}(\ell_k, N_{\mathrm{loc}})$, and weak-axis Chebyshev variance bound $\overline{\Sigma}_{mm}^{\mathrm{pop}} \le \min(2, \kappa_m h_k^2/\ell_{k,m})$.
- **`L1` (`ledger.md:8-112`):** Exact Gaussian-kernel moments, mass–volume coupling, and $\alpha$-inflation ($\ell_2' < \ell_2 \implies \alpha(\ell_2') > \alpha(\ell_2)$, $v_\perp(\ell_2') < v_\perp(\ell_2)$).
- **`L3` (`ledger.md:243-349`):** Exact $1 + 1/\mathrm{SNR}_{j,a}^2$ Grassmannian gradient-variance inflation law (deterministic weights, $\tau_j=0$, locally linear signal, homoskedastic Gaussian $\varepsilon$).

**Excluded Dead Ends:**
- **`D1` (`ledger.md:716-719`):** Unregularized single-scale $\mathrm{Gr}(d,m)$ $\epsilon$-nets fail when $d-m > 2N_{\mathrm{loc}}$ or $\|E\|_F \to 0$.
- **`D2` (`ledger.md:721-724`):** Small-$h_{k,\perp}$ Gaussian expansion ($h_\perp \ll 1$) fails under fixed $N_{\mathrm{loc}}$ (already $h_\perp \in [8.3, 26.2]$ on `Add(25,3)`).
- **`D3` (`ledger.md:726-729`):** Bounding $\|M_k^{(0)}/N_{\mathrm{tot}}^{(k)} - M_r^{(0)}/N_{\mathrm{tot}}^{(r)}\|_F$ by $\omega_{k,r} + O(\mu_{\max})$ is false by $\Theta(\sqrt{n})$ due to rank-1 mean subtraction.

---

## Selective Round 1 Lessons (Defects to Repair)
- **Data-adaptive $\varepsilon$-dependence (`verdict_cross.json:4`):** In `draft_p3.md:81-149`, $k \ge 1$ weights $w_{ji}^{(k)}$ depend on $(B_k,\ell_k,\alpha_k)$ fitted on the same $y$, invalidating conditional-on-$X$ `L4(3)` expectations and Hanson–Wright bounds.
- **Uncontrolled $C_k(Y)$ net & $\Delta_{\mathrm{tol}}$ mismatches (`draft_p3.md:24-25,86-93,107-115`; `verdict_ind_p3.json:7-20`):** Discretizing $C_k(Y)$ on $\mathcal{N}_\epsilon$ leaves $\|f\|_2\,\epsilon\,\|\varepsilon\|_2$ uncontrolled; Lemma B(2) states $n_{\mathrm{eff}}^{-1/2}$ but proves $\mu_{\max}^{1/2}$; $\Delta_{\mathrm{tol}}$ swaps deterministic $\bar{\ell}_r$ for random $\max \tilde{\ell}_{ji}(\widehat{B}_r)$ and omits step-$k$ terms.
- **Non-cancelling $\sigma^2$ & global-risk blindness (`draft_p3.md:30-35,123-149`; `verdict_ind_p3.json:22-25`, `verdict_cross.json:6`):** `draft_p3.md:141` drops $(1/\rho_k - 1/\rho_r)(Q_r^{(0)} - \mathbb{E}Q_r^{(0)})/N_{\mathrm{tot}}^{(r)}$; `draft_p3.md:148-149` leaves $\sigma^2 \rho_r(B_\star)/\rho_r(\widehat{B}_r) \neq \sigma^2$; Lemma C has $117/64 > 7/4$. Moreover, global-risk $\Delta_{\mathrm{tol}}$ cannot halt weak-axis collapse when strong-axis bias drops exceed $\Delta_{\mathrm{tol}}$, while `K_snr` (`draft_p3.md:21-22,27`) lacks any concentration/trigger proof.
- **Heuristic Theorem 2 & threshold conflation (`draft_p3.md:37-45,169-199`; `verdict_ind_p3.json:27-35`, `verdict_cross.json:9`):** Lemma E (`draft_p3.md:169-187`) is valid (require $\lambda_m < \lambda_1$ for strict monotonicity) but unbridged to `LOO1-WLS-ADP`. Theorem 2(3) misapplies Fact 1 and conflates $\mathrm{SNR}_{\mathrm{loc}}=1$ (variance-doubling / rate shift) with full collapse $\sin\theta_m \to 1$ at $v_m \sim \frac{\sigma^2}{\lambda_m}\sqrt{\frac{d-m}{n N_{\mathrm{loc}}}}$.

---

## Standing Rules (`advisor_rules.md`)
- Audit $k \ge 1$ `y`-dependence explicitly (sample-split outer steps or prove uniform concentration over $(B,\ell,\alpha)$).
- Match statements and proofs verbatim (constants, hypotheses, $\tau_j > 0$ vs. pseudoinverse); flag homoskedastic narrowing vs. `problem.md:9`.
- Keep symbol conventions explicit (e.g. $\mathrm{SNR}$ vs. $\mathrm{SNR}^2$) and verify limits/inequalities numerically.

---

## Suggested Starting Angles (Options)
1. **Fix outer-loop independence:** Either analyze a **sample-split / cross-fitted** outer loop (making `L4(3)`/`L5(3)` exact at every $k$) or prove a **uniform Hanson–Wright / chaining bound** over $(B,\ell,\alpha)$ (avoiding `D1`, `D3`, and the $\|f\|_2 \epsilon \|\varepsilon\|_2$ net bug via Dudley/peeling or direct matrix-norm bounds on $M_k^{(0)}/N_{\mathrm{tot}}^{(k)} - M_r^{(0)}/N_{\mathrm{tot}}^{(r)}$).
2. **Pair global Lepskii stopping with provable weak-axis SNR stopping:** Rigorously prove concentration and correct stopping behavior for the observable $\widehat{\mathrm{SNR}}_{k,m}$ (`draft_p3.md:21-22`) using `L5` + `L3`, distinguishing the rate-transition threshold ($\mathrm{SNR}_{\mathrm{loc}} \asymp 1$) from global risk overfitting ($\Delta_{\mathrm{tol}}$) and fixing the $\rho_r(B_\star)/\rho_r(\widehat{B}_r)$ mismatch.
3. **Bridge Lemma E to actual `LOO1-WLS-ADP`:** Replace `draft_p3.md:153-165` with `L2`, and couple Lemma E's subcritical $\ell_{k,m}$-inflation to `L5` slope variance and `L1`/`L2` mass–volume geometry (`h_feas`, $\alpha$-inflation).
