# Literature & Workspace Reference for Weak-Subspace Localization in Multi-Index EDR (`ADP` / `LOO1-WLS`)

---

## 1. Workspace Code & Problem Pointers (`EDR_code`)

### 1.1 Problem Specification & Motivating Regime
- **Problem statement, notation, and open questions:** [`problem.md:1-107`](file:///home/papayka/Documents/AMI/Vlad_EDR/EDR_code/problem.md#L1-L107)
  - Model: $y_i = g(B_\star^\top x_i) + \varepsilon_i$, $B_\star \in \mathrm{St}(d,m)$, $\mathrm{Cov}(\varepsilon_i, \varepsilon_r \mid X) = \sigma_i^2 \delta_{ir}$.
  - Projector distance: $D(\widehat{P}, P_\star) = \frac{1}{\sqrt{2m}}\|\widehat{P} - P_\star\|_F = \sqrt{\frac{1}{m}\sum_{a=1}^m \sin^2\theta_a} \in [0,1]$ (`problem.md:15-19`; implemented in `subspace_distance`, [`ADP/core/multi/ADP_multi_index_utils.py:28-40`](file:///home/papayka/Documents/AMI/Vlad_EDR/EDR_code/ADP/core/multi/ADP_multi_index_utils.py#L28-L40)).
  - Canonical testbed $\mathrm{Add}(d,3)$: $f(x)=\sin(z_1)+0.5z_2^2+0.35\tanh(z_3)$, $X \sim N(0,I_d)$, $\sigma=0.3$, $(n,d)=(1000,25)$ (`problem.md:66-70`).

### 1.2 Outer-Loop & Configuration Parameters
- **Default `ADP_Config`:** [`ADP/core/ADP_Config.py:26-54`](file:///home/papayka/Documents/AMI/Vlad_EDR/EDR_code/ADP/core/ADP_Config.py#L26-L54)
  - `N_loc=10`, `a=sqrt(2)`, `h_min=1.0`, `kernel=epanechnikov` ($K(u)=\max(1-u^2,0)$ at `ADP/core/ADP_Config.py:13-23`), `local_ridge=1e-8`, `multi_tensor="orthogonal"`, `select_step="best"`, `estimator="new"` (opt-in `"loo1_wls"`).
- **Default `LOO1WLSConfig`:** [`ADP/core/loo1_wls.py:32-49`](file:///home/papayka/Documents/AMI/Vlad_EDR/EDR_code/ADP/core/loo1_wls.py#L32-L49)
  - `spectrum_exponent=0.5` ($\beta$), `ridge=1e-4` ($\tau_j$), `leverage_cap=0.85` ($\ell_{\max}$), `smooth_cap_eps=0.0`, `preconditioner_reg=1e-3`, `min_neighbors=None` (defaults to $m+2$ in outer loop), `max_steps=25`, `tol=1e-6`, `armijo_c1=1e-4`, `max_line_search=14`.
- **Anisotropic Multi-Index Weights & Kernel Argument:** [`ADP/engine/common/weights.py:88-184`](file:///home/papayka/Documents/AMI/Vlad_EDR/EDR_code/ADP/engine/common/weights.py#L88-L184)
  - Decomposes $\|x_i - c_j\|^2$ into $\mathrm{principal2} = \sum_{q=1}^m \ell_q ((c_j - x_i)^\top b_q)^2$ and $\mathrm{orthogonal2} = \|x_i - c_j\|^2 - \sum_{q=1}^m ((c_j - x_i)^\top b_q)^2$.
  - Evaluates $w_{ji} = K\!\bigl((\alpha^2 \cdot \mathrm{residual2} + \mathrm{principal2}) / h^2\bigr)$, where $\mathrm{residual2}=\mathrm{orthogonal2}$ when `tensor="orthogonal"` (`ADP/engine/common/weights.py:148-150`; forced `"orthogonal"` at `outer_iteration == 0` in [`ADP/engine/common/index_fit.py:829`](file:///home/papayka/Documents/AMI/Vlad_EDR/EDR_code/ADP/engine/common/index_fit.py#L829)).
  - Effective half-axis along $b_a$ is $h_{k,a} = h_k / \sqrt{\ell_{k,a}}$, and orthogonally $h_{k,\perp} = h_k / \alpha_k$.
- **Bandwidth & $\alpha_k$ Search:**
  - $h_0$ solves $\frac{1}{J}\sum_{j=1}^J \sum_{i=1}^n K(\|x_i-c_j\|^2/h^2) \ge N_{\mathrm{loc}}$ via bisection with lower bound `h_min` (`search_bandwidth`, [`ADP/engine/common/calculus.py:51-108`](file:///home/papayka/Documents/AMI/Vlad_EDR/EDR_code/ADP/engine/common/calculus.py#L51-L108)).
  - $\alpha_k \in [0,1]$ maximizes $\alpha$ subject to average mass $\frac{1}{J}\sum_{j,i} w_{ji}(\alpha) \ge N_{\mathrm{loc}}$; returns `None` (stopping with `stop_reason="local_mass_limit"`) if infeasible even at $\alpha=0$ (`calculate_alpha_k`, [`ADP/engine/common/calculus.py:259-388`](file:///home/papayka/Documents/AMI/Vlad_EDR/EDR_code/ADP/engine/common/calculus.py#L259-L388); streaming equivalent [`ADP/engine/common/loo1_wls.py:703-824`](file:///home/papayka/Documents/AMI/Vlad_EDR/EDR_code/ADP/engine/common/loo1_wls.py#L703-L824)).
- **LOO1-WLS Outer Loop & Step Selection:** [`ADP/engine/common/index_fit.py:681-1031`](file:///home/papayka/Documents/AMI/Vlad_EDR/EDR_code/ADP/engine/common/index_fit.py#L681-L1031)
  - Initialization (`local` / `local-cv`): `initialize_basis_local_with_spectrum` ([`ADP/engine/common/initialize.py:70-182`](file:///home/papayka/Documents/AMI/Vlad_EDR/EDR_code/ADP/engine/common/initialize.py#L70-L182)) or streaming variant (`ADP/engine/common/loo1_wls.py:827-932`), using $N_{\mathrm{lin}} = \text{config.N\_lin or } 2d$.
  - Active neighborhoods: `build_loo1_neighborhoods` ([`ADP/engine/common/loo1_wls.py:67-177`](file:///home/papayka/Documents/AMI/Vlad_EDR/EDR_code/ADP/engine/common/loo1_wls.py#L67-L177)) filters centers with `mass > 0` and `count >= min_neighbors` ($m+2$ default).
  - Step error recorded for `select_step="best"` is normalized LOO1 objective `fit_error = final_objective / sum(neighborhoods.mass)` ([`ADP/engine/common/index_fit.py:904-905,936-942,988-993`](file:///home/papayka/Documents/AMI/Vlad_EDR/EDR_code/ADP/engine/common/index_fit.py#L904-L993)).
  - Spectrum & basis canonicalization: `subcritical_eigenvalues` ([`ADP/engine/common/loo1_wls.py:413-455`](file:///home/papayka/Documents/AMI/Vlad_EDR/EDR_code/ADP/engine/common/loo1_wls.py#L413-L455)) takes SVD of $\mathrm{diag}(\sqrt{N_j})\,C_{\mathrm{act}} = U \Sigma V^\top$, sets $\ell_{k+1,a} = \max(s_a/s_1, 10^{-12})^\beta$ with $\ell_{k+1,1}=1$, and rotates $B_{k+1}$ by $V^\top$.

### 1.3 LOO1-WLS Objective, Gradient, and Grassmann Solver
- **Objective & Exact Adjoint Gradient (2-DGEMM):** [`ADP/engine/common/loo1_wls.py:217-361`](file:///home/papayka/Documents/AMI/Vlad_EDR/EDR_code/ADP/engine/common/loo1_wls.py#L217-L361)
  - $G_j(Y) = Z_j^\top \mathrm{diag}(a_j) Z_j + \tau I_m$, $c_j = G_j^{-1} Z_j^\top \mathrm{diag}(a_j) \tilde{y}_j$, $r_j = \tilde{y}_j - Z_j c_j$, $\ell_{ji} = a_{ji}(1 + z_{ji}^\top G_j^{-1} z_{ji})$, $\tilde{\ell}_{ji} = \min(\ell_{ji}, \ell_{\max})$ (or smooth softplus cap if `smooth_cap_eps > 0`).
  - $F_{\mathrm{LOO1}}(Y) = \sum_{j\in\mathcal{A}} N_j \sum_{i\in\mathcal{I}_j} a_{ji} \frac{r_{ji}^2}{1 - \tilde{\ell}_{ji}}$, which is $O(m)$-invariant (`test_theorem_1_3_om_invariance`, [`tests/test_loo1_wls.py:353-370`](file:///home/papayka/Documents/AMI/Vlad_EDR/EDR_code/tests/test_loo1_wls.py#L353-L370)).
- **Preconditioned Grassmann Solver:** [`ADP/solver/loo1_wls.py:23-280`](file:///home/papayka/Documents/AMI/Vlad_EDR/EDR_code/ADP/solver/loo1_wls.py#L23-L280)
  - Right preconditioner $(R + \tau_{\mathrm{pre}} I_m)^{-1}$ with $R = \sum_{j\in\mathcal{A}} N_j c_j c_j^\top$ and $\tau_{\mathrm{pre}} = \mathrm{reg}\cdot\max(1, \mathrm{tr}(R_+))$, bounding $\kappa_2 \le 1 + 1/\mathrm{reg}$ (`ADP/solver/loo1_wls.py:23-41`; verified in `tests/test_loo1_wls.py:517-535`).
  - Barzilai–Borwein initial step + Armijo backtracking + polar retraction $\mathrm{Polar}(Y - t D)$ (`ADP/solver/loo1_wls.py:17-20,186-245`).

### 1.4 Experimental Center Selection & Weak-Moment References
- **Adaptive centers / $\lambda_{\mathrm{floor}}$ module (for `estimator="new"`):** [`ADP/core/experimental_centers.py:10-63`](file:///home/papayka/Documents/AMI/Vlad_EDR/EDR_code/ADP/core/experimental_centers.py#L10-L63), [`ADP/engine/common/experimental_step.py:42-164`](file:///home/papayka/Documents/AMI/Vlad_EDR/EDR_code/ADP/engine/common/experimental_step.py#L42-L164). Includes `lambda_floor`, `logdet`/`score` selection, and `quadrature` weighting (not currently wired into `loo1_wls`).
- **Weak-moment Hermite reference test:** [`tests/test_weak_moments.py:12-40`](file:///home/papayka/Documents/AMI/Vlad_EDR/EDR_code/tests/test_weak_moments.py#L12-L40) (verifies 1st/2nd Hermite moment identities and variances under Gaussian $X$ for linear + quadratic weak components).

---

## 2. Established Facts & Verified Identities (Baseline; Do Not Reprove)

1. **Assouad Minimax Lower Bound (Weak Linear Axis):** (`problem.md:47-51`)
   Under $X \sim N(0, I_d)$, $\varepsilon_i \stackrel{\text{i.i.d.}}{\sim} N(0, \sigma^2)$, $m-1$ known strong axes and a weak linear component $\varepsilon z_m$,
   $$\sup_\tau \mathbb{E}_\tau\!\Bigl[\sum_{a=1}^m \sin^2\theta_a\Bigr] \ge \min\!\left(\frac{1}{16},\; \frac{\sigma^2 (d-m)}{32\, n \varepsilon^2}\right).$$
2. **Elimination of Quadratic Spectrum Collapse:** (`problem.md:52`, verified in [`tests/test_loo1_wls.py:485-510`](file:///home/papayka/Documents/AMI/Vlad_EDR/EDR_code/tests/test_loo1_wls.py#L485-L510))
   In the 1D quadratic ratio map $r_{k+1} = c\,\ell_{k,2}$ with $c = \varepsilon/(2 s_1 h) < 1$ and $\ell_{k+1,2} = r_{k+1}^\beta$, $\beta=2$ makes $0$ attracting ($\ell_{k,2} \to 0$ superexponentially), whereas subcritical $\beta \in (0,1)$ makes $0$ repelling with positive fixed point $\ell_\star = c^{1/(1-\beta)}$, $r_\star = c^{1/(1-\beta)}$ (at $\beta=0.5$: $\ell_\star = c, r_\star = c^2$).
3. **Population Consistency of Global Minimizer:** (`problem.md:53-57`)
   Under regularity conditions (A1)–(A3) with $\lambda_m(M_g^{\mathrm{pop}}) > 0$, local curvature bound $L_2$, and minimum local Gram eigenvalue $\underline{\lambda}$, any global minimizer $\widehat{Y}_{\mathrm{pop}}$ of $F_{\mathrm{WLS}}^{\mathrm{pop}}$ satisfies
   $$m\, D(P_{\widehat{Y}_{\mathrm{pop}}}, P_\star)^2 \le \frac{L_2^2 \sum_{j=1}^J N_j^{\mathrm{pop}} r_{\parallel, j}^4}{\underline{\lambda}\, \lambda_m(M_g^{\mathrm{pop}})}.$$
4. **Exact 3-Term Heteroskedastic Regularized/Clipped Noise Identity:** (`problem.md:58`, verified to $<10^{-13}$ in [`tests/test_loo1_wls.py:248-314`](file:///home/papayka/Documents/AMI/Vlad_EDR/EDR_code/tests/test_loo1_wls.py#L248-L314))
   For a single center with weights $a_i$, centered projections $z_i^c$, Gram matrix $G = Z^\top \mathrm{diag}(a) Z + \tau I_m$, hat matrix $H = \mathbf{1}a^\top + Z G^{-1} Z^\top \mathrm{diag}(a)$, diagonal $h_i = H_{ii}$, clipped leverage $\tilde{h}_i = \min(h_i, \ell_{\max})$, and noise residual $\eta = (I - H)\varepsilon$:
   $$\sum_i a_i \frac{\mathbb{E}[\eta_i^2]}{1 - \tilde{h}_i} - \sum_i a_i \sigma_i^2 = -\sum_i a_i \sigma_i^2 \frac{h_i - \tilde{h}_i}{1 - \tilde{h}_i} - \tau \sum_i a_i^2 \sigma_i^2 \|G^{-1} z_i^c\|_2^2 + \sum_i a_i \frac{\tilde{h}_i}{1-\tilde{h}_i}\!\left(\sum_l H_{il}^2 \sigma_l^2 - \sigma_i^2 h_i\right).$$
   For uniform boxcar weights ($a_i = 1/k$), homoskedastic noise, $\tau=0$, and unclipped leverages, the bias is identically $0$.

---

## 3. Standard Mathematical & Statistical Results Relevant to Open Questions

1. **Multi-Index EDR & Iterative Anisotropic Localization (Hristache, Juditsky, Polzehl & Spokoiny 2001; Xia, Tong, Li & Zhu 2002):**
   - *Structure-Adaptive Estimation / ADP* (Hristache et al. 2001, *Ann. Statist.* 29(6), 1537–1566): iteratively shrinks bandwidth $h_k$ and elongates/contracts kernel metric $A_k$ along estimated index directions while holding orthogonal bandwidth $\sim h_k/\alpha_k$ wider to preserve target local sample size $N_{\mathrm{loc}}$.
   - *MAVE / rMAVE* (Xia et al. 2002, *JRSS-B* 64(3), 363–410): local linear multi-index WLS minimizing $\sum_j \sum_i w_{ji} (y_i - a_j - d_j^\top B^\top (x_i - x_j))^2$; refined MAVE (`rMAVE`) re-weights kernels using the current subspace estimate $B_k$ ($K_h(\|B_k^\top(x_i-x_j)\|)$), lowering local Taylor bias from $O(h^2)$ in $d$ dimensions to $O(h^2)$ in $m$ dimensions, provided the projected sample size grows.
   - *Key difference in anisotropic `ADP`:* when $\ell_{k,1}=1 \gg \ell_{k,m}$, enforcing a **scalar** $h_k$ and scalar $\alpha_k$ to meet fixed $N_{\mathrm{loc}}$ couples $h_{k,m}=h_k/\sqrt{\ell_{k,m}}$ and $h_{k,\perp}=h_k/\alpha_k$ through the product of marginal kernel volumes $\prod_{a=1}^m h_{k,a} \cdot h_{k,\perp}^{d-m}$ (up to Gaussian/Epanechnikov truncation).

2. **Local Linear Regression Bias–Variance & SNR Scaling (Ruppert & Wand 1994; Fan & Gijbels 1996):**
   - For a local linear fit on weights $a_{ji}$ around $\mu_j$ in $Z_j = (X_{\mathcal{I}_j}-\mathbf{1}\mu_j^\top)Y$, if $g(z) = g(\bar{z}_j) + \nabla g(\bar{z}_j)^\top (z - \bar{z}_j) + \frac{1}{2}(z - \bar{z}_j)^\top \nabla^2 g(\xi_{ji})(z - \bar{z}_j)$:
     - **Coordinate-wise Taylor bias** in slope $c_{j,a}$ scales with $G_j^{-1} \sum_i a_{ji} (z_{ji}-\bar{z}_j)\bigl[\frac{1}{2}(z_{ji}-\bar{z}_j)^\top \nabla^2 g(\xi_{ji}) (z_{ji}-\bar{z}_j)\bigr]$; for an axis-aligned additive link $g(z)=\sum_{a=1}^m g_a(z_a)$ with centered symmetric weights, the bias along axis $a$ is $O\!\left(\sup |g_a''| \frac{\mu_{4,a} - \mu_{2,a}^2 \text{ or } \mu_{3,a}}{\mathrm{Var}_{a_j}(z_a)}\right) = O(L_{2,a} h_{k,a}^2)$ (or $O(L_{3,a} h_{k,a}^2)$ when symmetric odd-order cancellation holds, leaving cubic remainder).
     - **Noise variance** of $c_{j,a}$ conditional on $X$ is $\sigma^2 [G_j^{-1} (\sum_i a_{ji}^2 z_{ji}^c (z_{ji}^c)^\top) G_j^{-1}]_{aa} \asymp \frac{\sigma^2}{n_{\mathrm{eff}, j}\, \mathrm{Var}_{a_j}(z_a)}$, where $n_{\mathrm{eff}, j} = (\sum_i a_{ji}^2)^{-1} \asymp N_j \asymp N_{\mathrm{loc}}$.
     - Aggregating over $J$ centers with effective independent sample size $n$ (or $N_{\mathrm{loc}}$ per center): per-axis detection requires the local signal-to-noise statistic along axis $a$ to exceed the $d$-dimensional degrees-of-freedom / sub-Gaussian noise threshold $\sim \sigma \sqrt{(d-m)/n}$ (globally) or $\sim \sigma / \sqrt{N_{\mathrm{loc}} \mathrm{Var}_{a_j}(z_a)}$ (per-center).

3. **Subspace Perturbation & Leakage Obstruction (Davis–Kahan 1970; Wedin 1972):**
   - *Wedin's $\sin\Theta$ Theorem:* If $M = M_0 + E$ with rank-$m$ SVD $M_0 = U_0 \Sigma_0 V_0^\top$ and perturbation $E$, and the $m$-th singular value gap $\delta = \sigma_m(M_0) - \sigma_{m+1}(M) > 0$, then
     $$\|\sin\Theta(\widehat{V}, V_0)\|_F \le \frac{\sqrt{2}\max(\|E^\top U_0\|_F, \|E V_0\|_F)}{\delta}.$$
   - *Sequential Deflation / Projection Leakage:* If a rank-$r$ strong estimate $\widehat{B}_1$ has angle $\sin\theta_1$ with $B_{\star,1}$, projecting $X$ onto $I - \widehat{B}_1\widehat{B}_1^\top$ (or subtracting $\hat{g}_1(\widehat{B}_1^\top x)$) leaves a spurious gradient component in the orthogonal complement of norm $\sim \|\nabla_1 g\| \sin\theta_1$ (energy $\sim \lambda_1 \sin^2\theta_1$), directly confounding any weak axis with $\lambda_m \lesssim \lambda_1 \sin^2\theta_1$.

4. **Adaptive Bandwidth Selection & Noise-Floor Prevention (Lepskii 1991; Goldenshluger–Lepski 2011; Spokoiny 2009):**
   - *Lepskii's Principle:* Compare estimators across bandwidth scales $h_0 > h_1 > \dots > h_k$; accept refinement $h_k$ only while pairwise differences (or risk/score differences) remain consistent with variance bounds $\tau_k \hat{\sigma} \sqrt{\text{eff\_df}_k / n}$ rather than minimizing raw empirical CV/WLS loss.
   - *Noise-Floor Overfitting of Empirical CV / LOO-WLS:* Because $\mathbb{E}[F_{\mathrm{LOO1}}(B_\star)/N_{\mathrm{tot}}] = \sigma^2 + \mathrm{Bias}^2(h_k) + O(\text{leverage/ridge defects})$, empirical minimization over $K$ candidate steps (or optimizing $B \in \mathrm{Gr}(d,m)$ with $m(d-m)$ degrees of freedom) incurs a finite-sample overfitting gap of order $\frac{\sigma^2 m(d-m)}{n}$ (or $\frac{\sigma^2 (d-m)}{n}$ per axis). When $\mathrm{Bias}^2(h_k) - \mathrm{Bias}^2(h_{k+1}) \ll \frac{\sigma^2 (d-m)}{n}$, `argmin_k F_LOO1` selects noise-aligned $B_{k+1}$ below $\sigma^2$.
   - *Data-Driven Noise Variance Estimation (No Oracle $\sigma^2$):*
     - Difference-based / nearest-neighbor estimators (Rice 1984; Gasser, Sroka & Jennen-Steinmetz 1986; Spokoiny 2002) or high-bandwidth/pilot local-linear residual variance adjusted for effective degrees of freedom $\mathrm{tr}(H_j)$, e.g. $\hat{\sigma}_j^2 = \frac{\sum_i a_{ji} r_{ji}^2}{1 - \sum_i a_{ji} H_{j,ii}}$ or median/trimmed across centers. Note: in LOO1-WLS, the normalized objective at a well-localized smooth scale estimates $\sigma^2 + \mathrm{Bias}^2$, so $\hat{\sigma}^2$ cannot naively be taken from the smallest $h_k$ where $B_k$ has already overfit, unless cross-fitted / held-out or computed from a fixed/pilot subspace or nearest-neighbor differences in low-$m$ projected coordinates.

5. **Matrix Concentration for Local Gram Matrices (Tropp 2012; Vershynin 2018):**
   - For bounded kernel weights $a_{ji} \le C / N_{\mathrm{loc}}$ and sub-Gaussian $x_i$, matrix Bernstein / Chernoff bounds give concentration of $Z_j^\top \mathrm{diag}(a_j) Z_j$ around its local population covariance $\Sigma_{j,\mathrm{pop}}(Y)$ at rate $O\!\left(\sqrt{\frac{m \log(J)}{N_{\mathrm{loc}}}}\right)$, governing local leverage $\ell_{ji}$ stability and Gram invertibility when $N_{\mathrm{loc}}$ is moderate (e.g. $N_{\mathrm{loc}} = 30$).
