# Consolidation Selection Rationale (`agy-weak-edr`)

## 1. Selected Draft
- **Accepted Draft:** `rounds/r02/draft_p3.md` (Round 2, Prover `p3`, addressing Question 3 of `problem.md:98-100`).
- **Dual Verification Consensus:** Sole accepted draft in Round 2.
  - Individual Verification (`rounds/r02/verdict_ind_p3.json`): **PASS** (0 blocking defects, 4 minor non-blocking hygiene notes).
  - Cross-Draft Verification (`rounds/r02/verdict_cross.json`): **PASS** (0 blocking defects).

## 2. Comparison Across Round 2 Candidates

| Candidate | Direction | Cross-Draft Verdict | Key Strengths | Blocking Defects / Why Not Selected |
| :--- | :--- | :---: | :--- | :--- |
| **`r02:p3` (Selected)** | Q3: Noise-floor-safe step selection & coupled $(B_k, h_k, \alpha_k, \ell_k)$ dynamics | **PASS** | Zero blocking defects; exact constants; clean two-fold sample-split $k \ge 1$ conditioning (no Grassmann $\epsilon$-net circularity); tighter PSD operator sandwich for $P_{k,a}$ via $s_{k,a,i} = \sum_j w_{ji} q_{j,a}$; exact $(v_\perp v_m)^{-1}$ local Newton breakdown scale; avoids $0 \cdot \infty$ edge case in disjoint-cell ratio; valid `L1`–`L5` citations. | None (only minor non-blocking hygiene items, disclosed below). |
| `r02:p1` | Q1/Q3: Per-axis SNR & coupled dynamics | **REVISE** | Salvageable Lemmas A, C, D and Theorem 1(1) / Theorem 2(1–3). | Two blocking defects: (1) Theorem 2 Part 4 drops $v_\perp^{-1}$ and takes a spurious square root (contradicted by `p3` Lemma E(2)'s exact local Newton ratio); (2) Lemma B Part 2 has a $0 \cdot \infty$ and uniform-weight equality defect when $\gamma_{j,a} = 0$. |
| `r02:p2` | Q2: Decoupled anisotropy / freezing rule | **REVISE** | Salvageable Part I (Lemma A + Theorem 1) and Lemmas B–C. | Three blocking defects + cross-draft model mismatch: (1) Algorithm 1 vs. Theorem 2(3) $a_{\mathrm{shr}}^2$ freeze-branch mismatch; (2) Lemma D uses random $X_\perp$-dependent $\Sigma_{\max}$ inside a deterministic net; (3) Theorem 3 $\eta_{\mathrm{rec}}$ denominator $1024$ fails at shell $\ell=1$; (4) Corollary 1(ii) applies an isotropic ($v_\perp = v_m$) lower bound directly to `L1`'s anisotropic ($v_\perp \gg v_m$) kernel. |

## 3. Dependent Ledger Lemmas Expanded in Full
`rounds/r02/draft_p3.md` depends on all five verified ledger lemmas (`L1`–`L5`) and Established Facts 1–4 (`problem.md:45-58`), while respecting excluded dead ends `D1`–`D3`. In `final/manuscript.md`, every ledger lemma is written out in full (assumptions, statement, and complete proof) with zero dangling `L#` references:
- `L1` $\to$ **Lemma 1** (Exact Gaussian-Kernel Moments, Mass–Volume Coupling, and Coupled Single-Kernel Bias–SNR Barrier)
- `L2` $\to$ **Lemma 2** (Gaussian-Design Expected Mass, Feasibility Boundary, and Non-Asymptotic Weak-Axis Chebyshev Variance Bound)
- `L3` $\to$ **Lemma 3** (Exact Grassmannian Noise-Gradient Variance Inflation: $1 + 1/\mathrm{SNR}_{j,a}^2$ Law)
- `L4` $\to$ **Lemma 4** (Exact `LOO1-WLS` Quadratic-Form Decomposition, Uniform PSD Operator Sandwich, Cross-Term Variance Bound, and Noise-Factor Positivity)
- `L5` $\to$ **Lemma 5** (Finite-Sample Anisotropic Ellipsoid Geometry, 5-Term Slope Decomposition, and Per-Axis Bias–Variance Bounds)
- `draft_p3` Lemmas A–E $\to$ **Lemmas 6–10**, leading to **Theorems 1–2**.

## 4. Minor Hygiene Notes Addressed & Disclosed in `final/manuscript.md`
Without inventing new claims or weakening any assumptions, `final/manuscript.md` explicitly addresses and discloses all minor hygiene notes raised in `verdict_ind_p3.json` and `verdict_cross.json`:
1. **Basis-sum positivity guard in Lemma E(2) (Lemma 10(2)):** Explicitly states the hypothesis $\min_{1 \le r \le d-m} \sum_{j=1}^M k_j d_{j,u_r} > 0$ (implicit from applying Part 1 to each $u_r$, requiring $\sum_{j=1}^M k_j \Sigma_{j,\perp \mid Z}$ positive definite on $S_\star^\perp$, hence $n_{\mathrm{tot}} - M(m+1) \ge d-m$).
2. **Correction of non-blocking parenthetical remark in Proof of Theorem 2 (`draft_p3.md:406`):** Corrects the aside describing the $\pi/2$-swap scale $\frac{\sigma^2}{\gamma_m^2}\sqrt{\frac{d-m}{n_{\mathrm{tot}} N_{\mathrm{loc}}}}$ (it is the geometric mean of the variance-doubling scale $\frac{\sigma^2}{N_{\mathrm{loc}}\gamma_m^2}$ and the Assouad minimax rate $\frac{\sigma^2(d-m)}{n_{\mathrm{tot}}\gamma_m^2}$, not of variance-doubling and local Newton breakdown).
3. **Off-event zero-denominator convention for $\widehat{F}_{k,m}$ (`draft_p3.md:67`):** Specifies an explicit convention if $\hat{\sigma}_{\mathrm{adm}}^2 = 0$ off $\mathcal{E}_\delta$ (irrelevant on $\mathcal{E}_\delta$, where $\hat{\sigma}_{\mathrm{adm}}^2 \ge \frac{3}{4}\sigma^2 > 0$).
4. **Sorted-spectrum remark in Lemma C(1)(b) (Lemma 8(1)(b)):** Notes that if $\ell'$ is required to remain sorted ($1 = \ell_1 \ge \dots \ge \ell_m > 0$), the range is $0 < \ell_m < \ell_m' \le \ell_{m-1}$ for $m \ge 2$, while Lemma 2(1)'s mass formula holds for all $\ell \in (0, 1]^m$.
5. **Exact $O(\sum_j k_j m^2)$ factorization for $\rho_k$ (`draft_p3.md:39`):** Spells out the 3-moment identity for $\sum_l H_{j,il}^2$ so the claimed $O(k_j m^2)$ per-center complexity is self-evident.
6. **Transparent scope limitations:** Discloses homoskedastic noise narrowing, sample-splitting vs. unsplit $k \ge 1$ adaptivity, leakage/curvature contamination of expected-slope $\mathrm{SNR}_{k,m}^2$, diagonal/disjoint-cell idealizations in Theorem 2, and fallback behavior when $\mathcal{K}_{\mathrm{snr}} = \emptyset$.
