# Round 1 Briefing for Prover `p1` — Question 1

## 1. Assigned Direction & Scope
You are assigned **Question 1** (`problem.md:92-94`):
1. Derive explicit **finite-sample bounds** for the per-axis signal-to-noise ratio $\mathrm{SNR}_a(h_k, \ell_k, \alpha_k)$ and local-linear bias $B_a(h_k, \ell_k, \alpha_k)$ along each index direction $a \in \{1, \dots, m\}$ inside the anisotropic kernel $A_k$.
2. Characterize the **phase boundary** where shrinking a shared scalar bandwidth $h_k$ at fixed target local mass $N_{\mathrm{loc}}$ necessarily degrades estimation/capture of the weak axis $a = m$.

Keep assumptions explicit (e.g., Gaussian $X \sim N(0, I_d)$ vs. general sub-Gaussian design, homoskedastic vs. heteroskedastic $\sigma_i^2$, aligned $B_k \approx B_\star$ vs. perturbed $B_k$, Epanechnikov kernel $K(u) = \max(1-u^2, 0)$). Numeric/symbolic checks on $\mathrm{Add}(25,3)$ or stylized 2D/3D strong-plus-weak models are welcome (`problem.md:90,107`).

## 2. Relevant Verified Lemmas (`L#`) & Excluded Dead Ends (`D#`)
- **Verified Lemmas:** None yet (Round 1; `ledger.md:6-7`).
- **Excluded Dead Ends:** None yet (Round 1; `ledger.md:8`).
- **Established Baseline Facts (assume known; do not reprove):** `problem.md:45-58` and `literature.md:45-59` (Assouad minimax lower bound; elimination of quadratic spectrum collapse for $\beta \in (0,1)$; population consistency of global minimizer; exact 3-term noise identity).

## 3. Selective Prior-Attempt Lessons
- None yet (`record.jsonl` is empty; Round 1).

## 4. Key Workspace & Literature Pointers
- **Problem & Paradox Setup:** `problem.md:3-42` (model, projector distance $D(\widehat{P}, P_\star)$, $A_k$, `LOO1-WLS`), `problem.md:62-79` ($\mathrm{Add}(d,3)$ testbed and Localization Paradox).
- **Anisotropic Weights:** `ADP/engine/common/weights.py:88-184` — `w_{ji} = K((\alpha^2 \cdot \mathrm{residual2} + \mathrm{principal2})/h^2)` with effective half-axis $h_{k,a} = h_k / \sqrt{\ell_{k,a}}$ and orthogonal half-axis $h_{k,\perp} = h_k / \alpha_k$ (`literature.md:18-21`).
- **Mass Matching ($\alpha_k$) & Bandwidth:** `ADP/engine/common/calculus.py:259-388` and `ADP/engine/common/loo1_wls.py:703-824` — $\alpha_k \in [0,1]$ solves average mass $\ge N_{\mathrm{loc}}$ (stopping if infeasible at $\alpha_k = 0$).
- **LOO1-WLS & Spectrum Update:** `ADP/engine/common/loo1_wls.py:217-361,413-455` (local Gram $G_j$, slope $c_j$, clipped leverage $\tilde{\ell}_{ji}$, subcritical update $\ell_{k+1,a} = \max(s_a/s_1, 10^{-12})^\beta$); `ADP/engine/common/index_fit.py:681-1031` (outer loop, active centers $k_j \ge k_{\min}$).
- **Literature Summary (`literature.md:62-87`):**
  - `literature.md:64-68`: Anisotropic `ADP` volume/mass coupling between $h_{k,a}$ and $h_{k,\perp}$.
  - `literature.md:69-74`: Local-linear bias $O(L_{2,a} h_{k,a}^2)$ (or $O(L_{3,a} h_{k,a}^2)$ under symmetry) and conditional slope variance $\asymp \sigma^2 / (n_{\mathrm{eff},j} \mathrm{Var}_{a_j}(z_a))$.
  - `literature.md:75-78`: Wedin $\sin\Theta$ perturbation bound and leakage $\lambda_1 \sin^2\theta_1$.
  - `literature.md:86-87`: Matrix concentration of $G_j$ at rate $O(\sqrt{m \log(J) / N_{\mathrm{loc}}})$.

## 5. Relevant Standing Rules (`advisor_rules.md:3-5`)
- Justify **every** inequality, quantifier, edge case (e.g., ridge $\tau_j$, leverage cap $\ell_{\max}$, $\alpha_k = 0$ boundary, small $N_{\mathrm{loc}}$), and citation.
- Do not rely on oracle parameters (`problem.md:105`); keep results faithful to the exact `LOO1-WLS-ADP` formulation (`weights.py`, `loo1_wls.py`, `calculus.py`).

## 6. Suggested Starting Angles (Options, Not Prescriptions)
1. **Mass-Constraint Coupling $(h_k, \ell_k, \alpha_k)$:** Derive how fixed $N_{\mathrm{loc}}$ under Epanechnikov truncation links $h_k$, $\ell_{k,m}$, and $\alpha_k$ (e.g., via expected local mass $\mathbb{E}[w_{ji}]$ around center $c_j$), identifying both the $\alpha_k \downarrow 0$ feasibility boundary and how $h_{k,m} = h_k/\sqrt{\ell_{k,m}}$ behaves when $h_k$ shrinks.
2. **Per-Axis Bias & Variance of $c_{j,a}$ and Gradient Matrix:** Conditioned on $X$, expand local-linear bias $B_a$ (Taylor remainder along $b_a$ plus cross-axis curvature terms and misalignment leakage) and conditional variance (accounting for $a_{ji}$, $G_j^{-1}$, $\tau_j$, and $\tilde{\ell}_{ji}$), tracking the dependence on local variance $\mathrm{Var}_{a_j}(z_a)$ and effective sample size $n_{\mathrm{eff},j}$.
3. **Weak-Axis SNR Phase Boundary:** Aggregate per-center signal vs. variance/perturbation across $J$ active centers (via matrix concentration + Wedin / first-order $F_{\mathrm{LOO1}}$ optimality) to pinpoint the critical $h_k$ (as a function of $n, d, m, N_{\mathrm{loc}}, \sigma, \lambda_m, L_{2,a}, \beta$) where shrinking $h_k$ forces $\mathrm{SNR}_m$ below the $d$-dimensional detection threshold or inflates weak-axis MSE.
