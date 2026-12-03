# Draft p1 — Round 2
- **Direction:** Question 1 (`problem.md:92-93`): Per-axis bias–variance & SNR theory for anisotropic localization and the exact weak-axis phase boundary under fixed $N_{\mathrm{loc}}$ in the `LOO1-WLS-ADP` framework.
- **Method:** Direct finite-sample ellipsoid/Gram lower bounds extending `L5`, exact Epanechnikov Chebyshev moment ratios at $\alpha_k = 0$, multi-center Gaussian quadratic-form aggregation & `F_LOO1` operator bridge via `L3`–`L4`, a globally contractive coupled spectrum–bandwidth–noise fixed-point analysis, and a symmetric-Chebyshev nonlinear bias lower bound paired with `L1`–`L2`.
- **Dependencies:** `L1`, `L2`, `L3`, `L4`, `L5` (from `ledger.md`); avoids `D1`, `D2`, `D3`.
- **Python Checks:** `rounds/r02/scripts/check_p1.py` — **PASS** on all 5 verification suites (deterministic $V_{j,a}$ upper/lower bounds across 20 random anisotropic trials; Epanechnikov $\alpha_k=0$ non-asymptotic bounds $8/(m+10)$ and $8/(m+8)$ and small-$h$ limits; multi-center overlapping `F_WLS` gradient covariance formulas vs. $5\times 10^4$-draw Monte Carlo; coupled fixed-point $\ell_m^{\mathrm{eq}}(h)$ monotonicity and exact $h_{\mathrm{crit}}^{\mathrm{eq}}$ on $\mathrm{Add}(25,3)$; general $g_1'' \ge \gamma_{\min}$ nonlinear bias lower bound).

---

## Notation, Scope, and Conditioning Audit

Throughout this draft we work in the multi-index model $y_i = g(B_\star^\top x_i) + \varepsilon_i$ ($B_\star \in \mathrm{St}(d, m)$, $1 \le m < d$, $g \in C^2(\mathbb{R}^m)$) with anisotropic precision $A_k = h_k^{-2}[B_k \operatorname{diag}(\ell_k) B_k^\top + \alpha_k^2 P_{B_k}^\perp]$, $1 = \ell_{k,1} \ge \dots \ge \ell_{k,m} > 0$, $h_{k,a} := h_k/\sqrt{\ell_{k,a}}$, and $h_{k,\perp} := h_k/\alpha_k$ (for $\alpha_k > 0$, or $+\infty$ for $\alpha_k = 0$).

- **SNR convention (squared vs. unsquared):** We consistently denote **squared** signal-to-noise ratios with an explicit exponent $2$:
  1. *Finite-sample per-center squared SNR* (matching `L3`, `L5`): $\mathrm{SNR}_{j,a}^2(Y) := \gamma_{j,a}(Y)^2 / V_{j,a}(Y)$ whenever $V_{j,a}(Y) > 0$, where $\gamma_j(Y) := Y^\top B_\star \nabla g(\bar{z}_j^\star)$ and $V_{j,a}(Y) := \mathrm{Var}(c_{j,a}(Y) \mid X)$.
  2. *Population local squared SNR* (for target mass $N_{\mathrm{loc}} > 0$ and homoskedastic variance $\sigma^2 > 0$):
     $$
     \mathrm{SNR}_{\mathrm{loc}, a}^2(h_k, \ell_k, \alpha_k) := \frac{N_{\mathrm{loc}}\, \lambda_a\, v_a(h_k, \ell_k, \alpha_k)}{\sigma^2},
     $$
     where $\lambda_a := \mathbb{E}[(\partial_a g(B_\star^\top X))^2] > 0$ and $v_a$ is the population local variance along axis $a$ ($\overline{\Sigma}_{aa}^{\mathrm{pop}}$ under Epanechnikov in `L2`, or $v_a = \frac{h_{k,a}^2}{1 + h_{k,a}^2}$ under Gaussian kernel in `L1`). *Cross-reference:* `L1` Part 4 writes $\mathrm{SNR}_{\mathrm{loc}, 2}(h)$ without the superscript $2$ for this same squared ratio $\frac{N_{\mathrm{loc}}\varepsilon^2 v_2(h)}{\sigma^2}$.
  3. *Global minimax squared SNR* (Fact 1): $\mathrm{SNR}_{\mathrm{glob}, a}^2 := \frac{n \lambda_a}{\sigma^2 (d - m)}$.
- **Conditioning audit ($k = 0$ vs. $k \ge 1$):**
  - *Pathwise results* (`L5` Parts 1–2, `L4` Parts 1–2, and the geometric/operator inequalities below) hold deterministically for every fixed realization $(X, y)$ at **any** iteration $k \ge 0$, regardless of whether $(B_k, \ell_k, \alpha_k)$ depends on $\varepsilon$.
  - *Conditional-noise results* (`L5` Part 3, `L3`, `L4` Part 3, Lemma A, Lemma B) require **Hypothesis (CI)**: conditional on $X$, the active center set $\mathcal{A}_k$, kernel weights $\{w_{ji}^{(k)}\}$, ridge parameters $\{\tau_j\}$, and evaluation basis $Y \in \mathrm{St}(d, m)$ are deterministic functions of $X$ (independent of $\varepsilon$ given $X$). Hypothesis (CI) holds exactly at $k = 0$ (when initialization uses only $X$) and at **every** $k \ge 1$ under **sample splitting** (estimating $(B_k, \ell_k, \alpha_k)$ on a disjoint fold $\mathcal{D}_1$ and evaluating slopes/gradients on $\mathcal{D}_2$). For unsplit $k \ge 1$ iterates, $w_{ji}^{(k)}$ depends on $\varepsilon$ through $(B_k, \ell_k, \alpha_k)$, so (CI) does not hold automatically; moreover, by `D1`, naive unregularized $\epsilon$-net union bounds over $\mathrm{Gr}(d, m)$ fail when $d - m > 2 N_{\mathrm{loc}}$.
- **Specialization flags relative to `problem.md`:** Lemma A(1)–(2) and Theorem 1 allow heteroskedastic uncorrelated noise $\mathrm{Cov}(\varepsilon_i, \varepsilon_r \mid X) = \sigma_i^2 \delta_{ir}$ with $0 < \sigma_{j,\min}^2 \le \sigma_i^2 \le \sigma_{j,\max}^2$ and arbitrary $\tau_j \ge 0$. Lemma B specializes to homoskedastic Gaussian noise $\varepsilon \mid X \sim N(0, \sigma^2 I_n)$, locally linear signal on $\mathcal{I}_j$, and `F_WLS` ($\tau_j = 0$) in Part 1–2 (via `L3`), and bridges to `F_LOO1` ($\tau_j \ge 0$, $\ell_{\max} \in (0, 1)$) in Part 3 (via `L4`). Lemmas C–D and Theorem 2 analyze the population Gaussian-design regime $X \sim N(0, I_d)$ with homoskedastic $\sigma^2 > 0$ under both the Epanechnikov kernel $K(t) = (1 - t^2)_+$ and the Gaussian kernel.

---

## Main Claim

**Theorem 1 (Finite-Sample Per-Axis Bias–Variance–SNR Sandwich and Multi-Center `F_WLS`/`F_LOO1` Crossover).**
1. *Per-axis bias and two-sided variance/SNR bounds:* Under the hypotheses of `L5` at $Y = B_k$ with $G_j(B_k) \succ 0$, every axis $a \in \{1, \dots, m\}$ satisfies the pathwise 5-term bias bounds of `L5` Part 2(b) (ridge, misalignment leakage $\propto \|\sin\Theta(B_k, B_\star)\|_2 h_{k,\perp}$, and curvature $\propto \sqrt{[G_j(B_k)^{-1}]_{aa}} \sum_q L_{2,q} h_{k,q}^2$ in the aligned additive case). Under Hypothesis (CI) with heteroskedastic noise $\sigma_{j,\min}^2 \le \sigma_i^2 \le \sigma_{j,\max}^2$ and $\lambda_{\min}(\Sigma_j(B_k)) > 0$, letting $\widetilde{\Sigma}_j(B_k) := H_k^{-1} \Sigma_j(B_k) H_k^{-1}$ ($H_k := \operatorname{diag}(h_{k,1}, \dots, h_{k,m})$) and $\theta_{j,a}(\delta; B_k) \in [0, 1]$ be the core-set variance fraction on $\mathcal{S}_j(\delta) := \{i \in \mathcal{I}_j : w_{ji} \ge \delta\}$ ($\delta \in (0, 1)$), the slope variance satisfies
   $$
   \max\!\left(\frac{\delta\, \theta_{j,a}(\delta; B_k)}{N_j},\; \frac{\lambda_{\min}(\widetilde{\Sigma}_j(B_k))}{4 k_j}\right) \sigma_{j,\min}^2\, \frac{\lambda_{\min}(\Sigma_j(B_k))}{\lambda_{\min}(\Sigma_j(B_k)) + \tau_j}\, \frac{\ell_{k,a}}{h_k^2 + \tau_j \ell_{k,a}}
   \le V_{j,a}(B_k)
   \le \frac{\sigma_{j,\max}^2}{N_j} [G_j(B_k)^{-1}]_{aa},
   $$
   where the second branch of the $\max$ holds strictly ($>$). Consequently, whenever $\gamma_{j,a}(B_k) \neq 0$, $\mathrm{SNR}_{j,a}^2(B_k)$ is sandwiched explicitly above and below in terms of $(N_j, k_j, h_k, \ell_{k,a}, \tau_j, \Sigma_j(B_k))$.
2. *Exact $N_j$-weighted multi-center `F_WLS` gradient-variance crossover (with arbitrary overlap) and `F_LOO1` bridge:* Under Hypothesis (CI), $\varepsilon \mid X \sim N(0, \sigma^2 I_n)$, locally linear signal on each $\mathcal{I}_j$, and $\tau_j = 0$ with $\Sigma_j(B_\star) \succ 0$, the aggregated Grassmannian directional derivative $D F_{\mathrm{WLS}}(B_\star)[u e_a^\top] = \sum_{j \in \mathcal{A}} (T_{j,1} + T_{j,2})$ has **exact** zero cross-covariance $\mathrm{Cov}(\sum_j T_{j,1}, \sum_j T_{j,2} \mid X) = 0$ even under arbitrary neighborhood overlap. For disjoint neighborhoods ($\mathcal{I}_j \cap \mathcal{I}_{j'} = \emptyset$ for $j \neq j'$), the variance inflation satisfies
   $$
   \frac{\mathrm{Var}\!\left(D F_{\mathrm{WLS}}(B_\star)[u e_a^\top] \mid X\right)}{\mathrm{Var}\!\left(\sum_{j \in \mathcal{A}} T_{j,1} \mid X\right)}
   \ge 1 + \frac{\sum_{j \in \mathcal{A}} \omega_{j,a}\, \mathrm{SNR}_{j,a}^{-2}(B_\star)}{\sum_{j \in \mathcal{A}} \omega_{j,a}},
   \qquad \omega_{j,a} := 4 N_j^2 \gamma_{j,a}^2 \mathrm{Var}(L_{j,u}(\varepsilon) \mid X),
   $$
   with the exact $N_j^2$-weighted harmonic-mean SNR; in particular, quadratic noise overtakes linear noise whenever every active center satisfies $\mathrm{SNR}_{j,a}^2(B_\star) < 1$ (guaranteed deterministically by Part 1's upper bound on $\mathrm{SNR}_{j,a}^2$ at each center $j$, accounting for center-mass heterogeneity $N_j$). Under `F_LOO1` ($\tau_j \ge 0$, $\ell_{\max} \in (0, 1)$), the signal curvature is preserved within $[1, (1 - \ell_{\max})^{-1}]$ while the cross-term and pure-noise fluctuations are controlled by `L4` (Lemma B Part 3).

**Theorem 2 (Exact Weak-Axis Phase Boundary under Fixed $N_{\mathrm{loc}}$ and Coupled Spectrum Inflation).**
Consider Gaussian design $X \sim N(0, I_d)$ ($1 \le m < d$), homoskedastic noise variance $\sigma^2 > 0$, target local mass $N_{\mathrm{loc}} \in (1, n)$, and population gradient energies $\lambda_1 \ge \dots \ge \lambda_m > 0$ with subcritical exponent $\beta \in (0, 1)$ and oracle spectrum $\ell_{\star, m} := (\lambda_m/\lambda_1)^{\beta/2}$.
1. *Hard mass-feasibility and $\alpha$-inflation boundaries:* Under the Epanechnikov kernel $K(t) = (1 - t^2)_+$, expected feasibility $\overline{M}(h_k, \ell_k, 0) \ge N_{\mathrm{loc}}$ necessarily requires $h_k \ge h_{\mathrm{feas}}(\ell_k, N_{\mathrm{loc}})$ (`L2` Part 1), and at $\alpha_k = 0$ the Epanechnikov second-to-first weight ratio is uniformly bounded below by $\frac{\mathbb{E}[K(t)^2 \Delta_a^2]}{\mathbb{E}[K(t) \Delta_a^2]} \ge \frac{8}{m+10}$ for all $h_k > 0$ (Lemma A Part 3). Under the Gaussian kernel (`L1` Part 4(b)) for $d \ge 3$, lowering $\ell_{k,m}$ at fixed $(h_k, N_{\mathrm{loc}})$ strictly increases $\alpha_k$ and decreases orthogonal variance $v_\perp$, weakening the Grassmannian Hessian curvature (`L3` Part 3).
2. *Local weak-axis variance-crossover boundary with noise-induced spectrum inflation:*
   - Under the Epanechnikov kernel, for all $\alpha_k \in [0, 1]$ and $\ell_k$, $\mathrm{SNR}_{\mathrm{loc}, m}^2(h_k, \ell_k, \alpha_k) < 1$ whenever $h_k < h_{\mathrm{crit}}^{\mathrm{Epan}}(\ell_{k,m}) := \sqrt{\frac{\sigma^2 \ell_{k,m}}{\kappa_m N_{\mathrm{loc}} \lambda_m}}$ (where $\kappa_m = \frac{m+4}{(m+2)(m+6)}$).
   - Under the coupled Gaussian-kernel expected-energy recursion $\hat{\lambda}_a(h, \ell_a) = \lambda_a + \kappa_0(1 + \ell_a/h^2)$ ($\kappa_0 := \sigma^2/N_{\mathrm{loc}}$), $\Phi_h(\ell) = (\hat{\lambda}_m(h, \ell)/\hat{\lambda}_1(h))^{\beta/2}$ has a **unique globally attracting fixed point** $\ell_m^{\mathrm{eq}}(h) \in [\ell_{\star, m}, 1]$ for every $h > 0$. Whenever $\lambda_m < \lambda_1$, $\ell_m^{\mathrm{eq}}(h)$ is **strictly decreasing** in $h$ (hence strictly inflating toward $1$ as $h \downarrow 0$). When $\rho_m := N_{\mathrm{loc}}\lambda_m / \sigma^2 \le 1$, $\mathrm{SNR}_{\mathrm{loc}, m}^2(h, \ell_m^{\mathrm{eq}}(h)) < 1$ for all $h > 0$. When $\rho_m > 1$, there exists a **unique** coupled phase boundary $h_{\mathrm{crit}}^{\mathrm{eq}} > 0$ such that
     $$
     \mathrm{SNR}_{\mathrm{loc}, m}^2\bigl(h, \ell_m^{\mathrm{eq}}(h)\bigr) < 1 \iff h < h_{\mathrm{crit}}^{\mathrm{eq}} := \sqrt{\frac{\ell_{\mathrm{crit}}}{\rho_m - 1}},
     $$
     where $\ell_{\mathrm{crit}} \in (\ell_{\star, m}, 1)$ is the unique fixed point of $\Psi(\ell) := \bigl(\frac{2\lambda_m}{\lambda_1 + \kappa_0 + (\lambda_m - \kappa_0)/\ell}\bigr)^{\beta/2}$ (with $\ell_{\mathrm{crit}} = 1$ if $\lambda_m = \lambda_1$). In particular, whenever $\lambda_m < \lambda_1$, noise-induced spectrum inflation strictly raises the collapse threshold: $h_{\mathrm{crit}}^{\mathrm{eq}} > h_{\mathrm{crit}}^{\mathrm{oracle}} := \sqrt{\frac{\ell_{\star, m}}{\rho_m - 1}}$.
3. *Necessity of small $h$ for strong-axis bias and empty feasible window:* Under the Gaussian kernel, for **any** additive strong component $g_1 \in C^2(\mathbb{R})$ with $g_1''(z) \ge \gamma_{\min} > \sqrt{2}\sigma$ everywhere, achieving $\mathrm{Bias}_1^2(c; h) \le \sigma^2$ at any center $c \in \mathbb{R}^d$ **necessarily** requires
   $$
   h \le h_{\mathrm{bias}, 1} := \sqrt{\frac{\sqrt{2}\sigma/\gamma_{\min}}{1 - \sqrt{2}\sigma/\gamma_{\min}}}.
   $$
   Consequently, whenever $h_{\mathrm{bias}, 1} < h_{\mathrm{crit}}^{\mathrm{eq}}$ (strictly wider than `L1` Part 4(a)'s oracle-spectrum barrier whenever $\lambda_m < \lambda_1$), the feasible interval $[h_{\mathrm{crit}}^{\mathrm{eq}}, h_{\mathrm{bias}, 1}]$ is **empty**: no single scalar bandwidth $h > 0$ can simultaneously keep strong-axis bias at or below $\sigma^2$ and weak-axis local squared SNR at or above $1$.
4. *Separation of local crossover vs. global collapse scales:* In the multi-center regime with $J_{\mathrm{eff}} \asymp n / N_{\mathrm{loc}}$ effectively independent centers, $\mathrm{SNR}_{\mathrm{loc}, m}^2 \asymp 1$ ($v_m \asymp \frac{\sigma^2}{N_{\mathrm{loc}}\lambda_m}$) marks the **local variance-crossover and spectrum-inflation boundary**, whereas full weak-axis subspace collapse occurs when the aggregated $(d-m)$-dimensional quadratic noise norm overtakes the signal Hessian, at the strictly smaller variance scale $v_m \asymp \frac{\sigma^2}{\lambda_m}\sqrt{\frac{d-m}{n N_{\mathrm{loc}}}}$ (provided $n \lambda_m \gg \sigma^2(d-m)$, i.e., above the Assouad minimax floor of Fact 1).

---

## Proof

We structure the proof into four self-contained reusable lemmas (Lemmas A–D), then assemble Theorems 1 and 2.

### Lemma A (Finite-Sample Variance Lower Bounds and Exact $\alpha_k = 0$ Epanechnikov Moment Ratios)

**Hypotheses.**
- For Parts 1–2: Adopt the assumptions and notation of `L5` (`ledger.md:516-546`) at $Y = B_k$ with $G_j(B_k) \succ 0$, $\lambda_{\min}(\Sigma_j(B_k)) > 0$, and Hypothesis (CI) with $0 < \sigma_{j,\min}^2 \le \sigma_i^2 \le \sigma_{j,\max}^2$ on $\mathcal{I}_j$. Set $H_k := \operatorname{diag}(h_{k,1}, \dots, h_{k,m}) \succ 0$ and $\widetilde{\Sigma}_j(B_k) := H_k^{-1} \Sigma_j(B_k) H_k^{-1} \succ 0$. For any $\delta \in (0, 1)$, let $\mathcal{S}_j(\delta) := \{i \in \mathcal{I}_j : w_{ji} \ge \delta\}$ and define the core-variance fraction
  $$
  \theta_{j,a}(\delta; B_k) := \frac{\sum_{i \in \mathcal{S}_j(\delta)} a_{ji} (v_{j,a}^\top z_{ji}(B_k))^2}{v_{j,a}^\top \Sigma_j(B_k) v_{j,a}} \in [0, 1],
  $$
  where $v_{j,a} := G_j(B_k)^{-1} e_a$ (well-defined since $\Sigma_j(B_k) \succ 0 \implies v_{j,a}^\top \Sigma_j(B_k) v_{j,a} > 0$).
- For Part 3: Adopt the Gaussian-design assumptions of `L2` (`ledger.md:121-141`) with $X, C \stackrel{\text{i.i.d.}}{\sim} N(0, I_d)$, $\Delta := X - C \sim N(0, 2 I_d)$, $\Delta_a := \langle b_{k,a}, \Delta\rangle$, Epanechnikov kernel $K(t) = (1 - t^2)_+$, and $\alpha_k = 0$ (so $t = \sum_{q=1}^m \Delta_q^2 / h_{k,q}^2$).

**Statement.**
1. *Core-set lower bound:* For every $a \in \{1, \dots, m\}$ and $\delta \in (0, 1)$,
   $$
   V_{j,a}(B_k) \ge \frac{\sigma_{j,\min}^2\, \delta\, \theta_{j,a}(\delta; B_k)}{N_j} \cdot \frac{\lambda_{\min}(\Sigma_j(B_k))}{\lambda_{\min}(\Sigma_j(B_k)) + \tau_j} \cdot \frac{\ell_{k,a}}{h_k^2 + \tau_j \ell_{k,a}}.
   $$
2. *Support-size dimensionless-Gram lower bound:* For every $a \in \{1, \dots, m\}$, $\|H_k^{-1} z_{ji}(B_k)\|_2 < 2$ for all $i \in \mathcal{I}_j$, and
   $$
   V_{j,a}(B_k) > \frac{\sigma_{j,\min}^2\, \lambda_{\min}(\widetilde{\Sigma}_j(B_k))}{4 k_j} \cdot \frac{\lambda_{\min}(\Sigma_j(B_k))}{\lambda_{\min}(\Sigma_j(B_k)) + \tau_j} \cdot \frac{\ell_{k,a}}{h_k^2 + \tau_j \ell_{k,a}}.
   $$
3. *Exact non-asymptotic Epanechnikov moment ratios at $\alpha_k = 0$:* For all $h_k > 0$, all $1 = \ell_{k,1} \ge \dots \ge \ell_{k,m} > 0$, and every $a \in \{1, \dots, m\}$,
   $$
   \frac{\mathbb{E}[K(t)^2 \Delta_a^2]}{\mathbb{E}[K(t) \Delta_a^2]} \ge \frac{8}{m + 10},
   \qquad
   \frac{\mathbb{E}[K(t)^2]}{\mathbb{E}[K(t)]} \ge \frac{8}{m + 8},
   $$
   with $\lim_{h_{k,\max} \to 0^+} \frac{\mathbb{E}[K(t)^2 \Delta_a^2]}{\mathbb{E}[K(t) \Delta_a^2]} = \frac{8}{m+10}$ and $\lim_{h_{k,\max} \to 0^+} \frac{\mathbb{E}[K(t)^2]}{\mathbb{E}[K(t)]} = \frac{8}{m+8}$, where $h_{k,\max} := \max_{1 \le q \le m} h_{k,q} = h_k / \sqrt{\ell_{k,m}}$.

**Proof.**
- *Part 1.* By `L5` Part 3(b) (second inequality) and the definition of $\theta_{j,a}(\delta; B_k)$,
  $$
  V_{j,a}(B_k) \ge \frac{\sigma_{j,\min}^2 \delta}{N_j} \sum_{i \in \mathcal{S}_j(\delta)} a_{ji} (v_{j,a}^\top z_{ji}(B_k))^2 = \frac{\sigma_{j,\min}^2\, \delta\, \theta_{j,a}(\delta; B_k)}{N_j}\, v_{j,a}^\top \Sigma_j(B_k) v_{j,a}.
  $$
  Substituting the lower bound on $v_{j,a}^\top \Sigma_j(B_k) v_{j,a}$ from `L5` Part 3(c) (noting $\lambda_{\min}(\Sigma_j(B_k)) > 0$, so the ratio equals $1$ when $\tau_j = 0$) gives Part 1.
- *Part 2.* For every $i \in \mathcal{I}_j$, $w_{ji} = K(t_{ji}) > 0$ implies $t_{ji} < 1$, hence $\|H_k^{-1} B_k^\top (x_i - c_j)\|_2^2 \le t_{ji} < 1$, so $\|H_k^{-1} B_k^\top (x_i - c_j)\|_2 < 1$. Since $\mu_j = \sum_{i \in \mathcal{I}_j} a_{ji} x_i$ is a convex combination with $\sum_{i \in \mathcal{I}_j} a_{ji} = 1$, the triangle inequality yields $\|H_k^{-1} B_k^\top (\mu_j - c_j)\|_2 \le \sum_{i \in \mathcal{I}_j} a_{ji} \|H_k^{-1} B_k^\top (x_i - c_j)\|_2 < 1$. Therefore, for every $i \in \mathcal{I}_j$,
  $$
  \|H_k^{-1} z_{ji}(B_k)\|_2 = \|H_k^{-1} B_k^\top (x_i - c_j) - H_k^{-1} B_k^\top (\mu_j - c_j)\|_2 < 1 + 1 = 2.
  $$
  By Cauchy–Schwarz, $(v_{j,a}^\top z_{ji}(B_k))^2 = ((H_k v_{j,a})^\top (H_k^{-1} z_{ji}(B_k)))^2 < 4 \|H_k v_{j,a}\|_2^2$ for every $i \in \mathcal{I}_j$ (strict because $H_k v_{j,a} \neq 0$, as $v_{j,a} = G_j(B_k)^{-1} e_a \neq 0$ and $H_k \succ 0$). Summing over $i \in \mathcal{I}_j$ gives
  $$
  0 < \sum_{i \in \mathcal{I}_j} (v_{j,a}^\top z_{ji}(B_k))^2 < 4 k_j \|H_k v_{j,a}\|_2^2.
  $$
  Since $v_{j,a}^\top \Sigma_j(B_k) v_{j,a} = (H_k v_{j,a})^\top \widetilde{\Sigma}_j(B_k) (H_k v_{j,a}) \ge \lambda_{\min}(\widetilde{\Sigma}_j(B_k)) \|H_k v_{j,a}\|_2^2$ and $\lambda_{\min}(\widetilde{\Sigma}_j(B_k)) > 0$, we obtain
  $$
  \sum_{i \in \mathcal{I}_j} (v_{j,a}^\top z_{ji}(B_k))^2 < \frac{4 k_j}{\lambda_{\min}(\widetilde{\Sigma}_j(B_k))}\, v_{j,a}^\top \Sigma_j(B_k) v_{j,a}.
  $$
  Substituting this into the first inequality of `L5` Part 3(b) yields $V_{j,a}(B_k) > \frac{\sigma_{j,\min}^2 \lambda_{\min}(\widetilde{\Sigma}_j(B_k))}{4 k_j}\, v_{j,a}^\top \Sigma_j(B_k) v_{j,a}$, and applying `L5` Part 3(c) proves Part 2.
- *Part 3.* At $\alpha_k = 0$, substitute $u_q = \Delta_q / h_{k,q}$ ($q \in \{1, \dots, m\}$) so that $t = \|u\|_2^2$, $\Delta_a^2 = h_{k,a}^2 u_a^2$, and the joint density of $u$ is $(4\pi)^{-m/2}(\prod_{q=1}^m h_{k,q}) \exp(-\frac{1}{4}\sum_{q=1}^m h_{k,q}^2 u_q^2)$. Passing to polar coordinates $u = r \theta$ ($r \in [0, 1)$, $\theta \in S^{m-1}$) with $\psi_\theta(r) := \exp(-\frac{1}{4} r^2 \sum_{q=1}^m h_{k,q}^2 \theta_q^2)$,
  $$
  \mathbb{E}[K(t)^p \Delta_a^2]
  = h_{k,a}^2 \frac{\prod_{q=1}^m h_{k,q}}{(4\pi)^{m/2}} \int_{S^{m-1}} \theta_a^2 \left(\int_0^1 r^{m+1} (1 - r^4)^p \psi_\theta(r)\, dr\right) d\sigma(\theta)
  \qquad (p \in \{1, 2\}).
  $$
  For each fixed $\theta \in S^{m-1}$, define the probability measure $d\nu(r) \propto r^{m+1}(1 - r^4)\, dr$ on $[0, 1)$. Both $r \mapsto 1 - r^4$ and $r \mapsto \psi_\theta(r)$ are non-increasing on $[0, 1)$. By Chebyshev's association inequality (two non-increasing functions have nonnegative covariance),
  $$
  \frac{\int_0^1 r^{m+1}(1 - r^4)^2 \psi_\theta(r)\, dr}{\int_0^1 r^{m+1}(1 - r^4) \psi_\theta(r)\, dr}
  \ge \frac{\int_0^1 r^{m+1}(1 - r^4)^2\, dr}{\int_0^1 r^{m+1}(1 - r^4)\, dr}
  = \frac{\frac{1}{m+2} - \frac{2}{m+6} + \frac{1}{m+10}}{\frac{1}{m+2} - \frac{1}{m+6}}
  = \frac{\frac{32}{(m+2)(m+6)(m+10)}}{\frac{4}{(m+2)(m+6)}}
  = \frac{8}{m + 10}.
  $$
  Multiplying by $\theta_a^2 \int_0^1 r^{m+1}(1 - r^4)\psi_\theta(r)\, dr \ge 0$ and integrating over $\theta \in S^{m-1}$ cancels $h_{k,a}^2 (4\pi)^{-m/2}\prod_q h_{k,q} > 0$ and gives $\frac{\mathbb{E}[K(t)^2 \Delta_a^2]}{\mathbb{E}[K(t)\Delta_a^2]} \ge \frac{8}{m+10}$. For the small-$h$ limit, since $\exp(-\frac{1}{4} h_{k,\max}^2) \le \psi_\theta(r) \le 1$ on $r \in [0, 1)$, the ratio is also bounded above by $\exp(\frac{1}{4} h_{k,\max}^2)\frac{8}{m+10} \to \frac{8}{m+10}$ as $h_{k,\max} \to 0^+$. The identical argument with $r^{m-1}(1 - r^4)\, dr$ (omitting $\Delta_a^2$) yields $\frac{\mathbb{E}[K(t)^2]}{\mathbb{E}[K(t)]} \ge \frac{\int_0^1 r^{m-1}(1 - r^4)^2 dr}{\int_0^1 r^{m-1}(1 - r^4) dr} = \frac{8}{m+8}$ and its $h_{k,\max} \to 0^+$ limit. $\square$

---

### Lemma B (Multi-Center `F_WLS` Gradient-Variance Aggregation with Overlap and `F_LOO1` Bridge)

**Hypotheses.**
- For Parts 1–2: Let $\mathcal{A} \neq \emptyset$ be a set of active centers satisfying Hypothesis (CI) and the assumptions of `L3` (`ledger.md:251-264`) on every $j \in \mathcal{A}$: $\varepsilon \mid X \sim N(0, \sigma^2 I_n)$ ($\sigma > 0$), $\tau_j = 0$, $\Sigma_j(B_\star) \succ 0$, and locally linear signal on each $\mathcal{I}_j$. Fix $a \in \{1, \dots, m\}$ and unit $u \in S_\star^\perp$. For each $j \in \mathcal{A}$, let $E_j : \mathbb{R}^n \to \mathbb{R}^{k_j}$ be the restriction to $\mathcal{I}_j$, and define the vectors $p_j, q_j \in \mathbb{R}^n$ such that $\eta_{j,a}(B_\star) = p_j^\top \varepsilon$ and $L_{j,u}(\varepsilon) = q_j^\top \varepsilon$, namely
  $$
  p_j := E_j^\top \operatorname{diag}(a_j) Z_j(B_\star) \Sigma_j(B_\star)^{-1} e_a,
  \qquad
  q_j := E_j^\top (I_{k_j} - H_j)^\top \operatorname{diag}(a_j) v_{j,u},
  $$
  where $v_{j,u} := (E_j X - \mathbf{1}\mu_j^\top) u$. Set $F_{\mathrm{WLS}}(Y) := \sum_{j \in \mathcal{A}} F_{\mathrm{WLS}, j}(Y)$.
- For Part 3: Adopt the assumptions and notation of `L4` (`ledger.md:358-387`) with arbitrary $\tau_j \ge 0$, $\ell_{\max} \in (0, 1)$, and $\varepsilon \mid X \sim N(0, \sigma^2 I_n)$ under Hypothesis (CI).

**Statement.**
1. *Exact multi-center `F_WLS` variance decomposition (arbitrary overlap):* Along any $C^2$ curve $Y(t) \in \mathrm{St}(d, m)$ with $Y(0) = B_\star$ and $\dot{Y}(0) = u e_a^\top$,
   $$
   D F_{\mathrm{WLS}}(B_\star)[u e_a^\top] = T_{\mathrm{lin}} + T_{\mathrm{quad}},
   \qquad
   T_{\mathrm{lin}} := \sum_{j \in \mathcal{A}} T_{j,1} = -2\left(\sum_{j \in \mathcal{A}} N_j \gamma_{j,a} q_j\right)^\top \varepsilon,
   \qquad
   T_{\mathrm{quad}} := \sum_{j \in \mathcal{A}} T_{j,2} = \varepsilon^\top Q \varepsilon,
   $$
   where $Q := -\sum_{j \in \mathcal{A}} N_j (p_j q_j^\top + q_j p_j^\top) \in \mathbb{R}^{n \times n}$ is symmetric. Conditioned on $X$, $\mathrm{Cov}(T_{\mathrm{lin}}, T_{\mathrm{quad}} \mid X) = 0$ identically, and
   $$
   \mathrm{Var}(T_{\mathrm{lin}} \mid X) = 4 \sigma^2 \left\|\sum_{j \in \mathcal{A}} N_j \gamma_{j,a} q_j\right\|_2^2,
   \qquad
   \mathrm{Var}(T_{\mathrm{quad}} \mid X) = 2 \sigma^4 \|Q\|_F^2.
   $$
2. *Exact $N_j^2$-weighted harmonic-mean crossover (disjoint neighborhoods):* Suppose $\mathcal{I}_j \cap \mathcal{I}_{j'} = \emptyset$ for all distinct $j, j' \in \mathcal{A}$, and $\sum_{j \in \mathcal{A}} \omega_{j,a} > 0$ where $\omega_{j,a} := \mathrm{Var}(T_{j,1} \mid X) = 4 \sigma^2 N_j^2 \gamma_{j,a}^2 \|q_j\|_2^2$. If $\gamma_{j,a} \neq 0$ and $V_{j,a}(B_\star) = \sigma^2 \|p_j\|_2^2 > 0$ for all $j \in \mathcal{A}$ with $\omega_{j,a} > 0$, then
   $$
   \frac{\mathrm{Var}\!\left(D F_{\mathrm{WLS}}(B_\star)[u e_a^\top] \mid X\right)}{\mathrm{Var}(T_{\mathrm{lin}} \mid X)}
   \ge 1 + \frac{\sum_{j \in \mathcal{A}} \omega_{j,a}\, \mathrm{SNR}_{j,a}^{-2}(B_\star)}{\sum_{j \in \mathcal{A}} \omega_{j,a}},
   $$
   with equality if all active centers have uniform weights $a_{ji} = 1/k_j$.
3. *`F_LOO1` operator bridge:* For every $Y \in \mathrm{St}(d, m)$ and $\tau_j \ge 0$, writing $F_{\mathrm{LOO1}}^{(k)}(Y) = S_k(Y) + 2 C_k(Y) + Q_k(Y)$ (`L4` Part 1):
   - (a) *Signal curvature equivalence:* $F_{\mathrm{WLS}}^{\mathrm{sig}}(Y) \le S_k(Y) \le \frac{1}{1 - \ell_{\max}} F_{\mathrm{WLS}}^{\mathrm{sig}}(Y)$, where $F_{\mathrm{WLS}}^{\mathrm{sig}}(Y) := \sum_{j \in \mathcal{A}_k} N_j^{(k)} r_j^{\mathrm{sig}}(Y)^\top W_j r_j^{\mathrm{sig}}(Y)$.
   - (b) *Cross-term and pure-noise variance bounds:* Conditioned on $X$,
     $$
     \mathrm{Var}_\varepsilon(C_k(Y) \mid X) \le \frac{\sigma^2 \mu_{\max}^{(k)} N_{\mathrm{tot}}^{(k)}}{1 - \ell_{\max}} S_k(Y),
     \qquad
     \mathrm{Var}_\varepsilon(Q_k(Y) \mid X) = 2 \sigma^4 \|M_k(Y)\|_F^2 \le \frac{2 \sigma^4 (N_{\mathrm{tot}}^{(k)})^2}{(1 - \ell_{\max})^2 n_{\mathrm{eff}}^{(k)}}.
     $$

**Proof.**
- *Part 1.* Summing `L3` Part 1 over $j \in \mathcal{A}$ gives $D F_{\mathrm{WLS}}(B_\star)[u e_a^\top] = \sum_{j \in \mathcal{A}}(T_{j,1} + T_{j,2}) = T_{\mathrm{lin}} + T_{\mathrm{quad}}$ with $T_{j,2} = -2 N_j (p_j^\top \varepsilon)(q_j^\top \varepsilon) = \varepsilon^\top (-N_j(p_j q_j^\top + q_j p_j^\top)) \varepsilon$, so $T_{\mathrm{quad}} = \varepsilon^\top Q \varepsilon$ with symmetric $Q$. Since $\varepsilon \mid X \sim N(0, \sigma^2 I_n)$ is symmetric ($\varepsilon \stackrel{d}{=} -\varepsilon$), $T_{\mathrm{lin}}(-\varepsilon) = -T_{\mathrm{lin}}(\varepsilon)$ and $T_{\mathrm{quad}}(-\varepsilon) = T_{\mathrm{quad}}(\varepsilon)$, so $\mathbb{E}[T_{\mathrm{lin}} T_{\mathrm{quad}} \mid X] = 0$ and $\mathbb{E}[T_{\mathrm{lin}} \mid X] = 0$, yielding $\mathrm{Cov}(T_{\mathrm{lin}}, T_{\mathrm{quad}} \mid X) = 0$. Finally, $\mathrm{Var}(v^\top \varepsilon \mid X) = \sigma^2 \|v\|_2^2$ gives $\mathrm{Var}(T_{\mathrm{lin}} \mid X)$, and the standard Gaussian quadratic-form identity $\mathrm{Var}(\varepsilon^\top Q \varepsilon \mid X) = 2 \sigma^4 \operatorname{tr}(Q^2) = 2 \sigma^4 \|Q\|_F^2$ gives $\mathrm{Var}(T_{\mathrm{quad}} \mid X)$.
- *Part 2.* When the supports $\{\mathcal{I}_j\}_{j \in \mathcal{A}}$ are pairwise disjoint, $\{p_j, q_j\}$ and $\{p_{j'}, q_{j'}\}$ have disjoint coordinate supports for $j \neq j'$, so the random variables $\{(T_{j,1}, T_{j,2})\}_{j \in \mathcal{A}}$ are mutually independent conditional on $X$. Hence $\mathrm{Var}(T_{\mathrm{lin}} \mid X) = \sum_{j \in \mathcal{A}} \omega_{j,a}$ and $\mathrm{Var}(T_{\mathrm{quad}} \mid X) = \sum_{j \in \mathcal{A}} \mathrm{Var}(T_{j,2} \mid X)$. For each $j$ with $\omega_{j,a} > 0$, `L3` Part 2 gives $\mathrm{Var}(T_{j,2} \mid X) \ge \omega_{j,a} / \mathrm{SNR}_{j,a}^2(B_\star)$ (with equality for uniform weights), and for $\omega_{j,a} = 0$, $\mathrm{Var}(T_{j,2} \mid X) \ge 0$. Summing over $j \in \mathcal{A}$ and dividing by $\sum_{j \in \mathcal{A}} \omega_{j,a} > 0$ yields the stated bound.
- *Part 3.* From the proof of `L4` Part 2 (`ledger.md:452`), $0 \le \tilde{\ell}_{ji}(Y) \le \ell_{\max} < 1$ implies $W_j \preceq D_j(Y) \preceq (1 - \ell_{\max})^{-1} W_j$ for every $j \in \mathcal{A}_k$; summing $N_j^{(k)} r_j^{\mathrm{sig}}(Y)^\top D_j(Y) r_j^{\mathrm{sig}}(Y)$ over $j \in \mathcal{A}_k$ proves (a). In (b), the bound on $\mathrm{Var}_\varepsilon(C_k(Y) \mid X)$ is `L4` Part 3(a), and since $Q_k(Y) = \varepsilon^\top M_k(Y) \varepsilon$ with symmetric $M_k(Y)$ and $\varepsilon \mid X \sim N(0, \sigma^2 I_n)$, $\mathrm{Var}_\varepsilon(Q_k(Y) \mid X) = 2 \sigma^4 \|M_k(Y)\|_F^2 \le \frac{2\sigma^4 (N_{\mathrm{tot}}^{(k)})^2}{(1 - \ell_{\max})^2 n_{\mathrm{eff}}^{(k)}}$ by `L4` Part 2. $\square$

---

### Lemma C (Coupled Spectrum–Bandwidth–Noise Fixed Point and Strict Monotonicity)

**Hypotheses.** Fix $\lambda_1 \ge \lambda_m > 0$, $\kappa_0 := \sigma^2 / N_{\mathrm{loc}} > 0$, and $\beta \in (0, 1)$, and set $\ell_{\star, m} := (\lambda_m/\lambda_1)^{\beta/2} \in (0, 1]$. For any $h > 0$ and $\ell \in (0, 1]$, define the Gaussian-kernel local variance $v_a(h, \ell_a) := \frac{h^2/\ell_a}{1 + h^2/\ell_a}$ (so $v_a^{-1} = 1 + \ell_a / h^2$, matching `L1` Part 1), the expected local slope energies $\hat{\lambda}_1(h) := \lambda_1 + \kappa_0(1 + h^{-2})$ and $\hat{\lambda}_m(h, \ell) := \lambda_m + \kappa_0(1 + \ell h^{-2})$, and the subcritical spectrum map
$$
\Phi_h(\ell) := \left(\frac{\hat{\lambda}_m(h, \ell)}{\hat{\lambda}_1(h)}\right)^{\beta/2}
= \left(\frac{\lambda_m + \kappa_0 + \kappa_0 \ell / h^2}{\lambda_1 + \kappa_0 + \kappa_0 / h^2}\right)^{\beta/2}.
$$

**Statement.**
1. *Global log-contraction and unique fixed point:* For every $h > 0$, $\Phi_h$ maps $[\ell_{\star, m}, 1]$ into $[\ell_{\star, m}, 1]$ and is a global strict contraction on $(0, 1]$ in the log-metric $u = \log \ell$ with Lipschitz constant strictly bounded by $\beta/2 < 1/2$:
   $$
   0 < \frac{d}{du} \log \Phi_h(e^u) = \frac{\beta}{2} \cdot \frac{\kappa_0 e^u / h^2}{\lambda_m + \kappa_0 + \kappa_0 e^u / h^2} < \frac{\beta}{2} < \frac{1}{2}.
   $$
   Hence for every $h > 0$, $\Phi_h$ has a unique globally attracting fixed point $\ell_m^{\mathrm{eq}}(h) \in [\ell_{\star, m}, 1]$.
2. *Strict noise-induced inflation as $h \downarrow 0$:*
   - If $\lambda_m = \lambda_1$, then $\ell_m^{\mathrm{eq}}(h) \equiv 1$ for all $h > 0$.
   - If $\lambda_m < \lambda_1$, then $h \mapsto \ell_m^{\mathrm{eq}}(h)$ is $C^1$ and **strictly decreasing** on $(0, \infty)$ ($\frac{d \ell_m^{\mathrm{eq}}}{d h} < 0$), with limits
     $$
     \lim_{h \to 0^+} \ell_m^{\mathrm{eq}}(h) = 1,
     \qquad
     \lim_{h \to +\infty} \ell_m^{\mathrm{eq}}(h) = \left(\frac{\lambda_m + \kappa_0}{\lambda_1 + \kappa_0}\right)^{\beta/2} \in (\ell_{\star, m}, 1).
     $$
   In all cases, $h \mapsto h^2 / \ell_m^{\mathrm{eq}}(h)$ is continuous and strictly increasing from $0$ (as $h \to 0^+$) to $+\infty$ (as $h \to +\infty$).
3. *Exact coupled phase boundary $h_{\mathrm{crit}}^{\mathrm{eq}}$:* Let $\rho_m := \lambda_m / \kappa_0 = N_{\mathrm{loc}} \lambda_m / \sigma^2 > 0$ and $\mathrm{SNR}_{\mathrm{loc}, m}^2(h) := \rho_m\, v_m(h, \ell_m^{\mathrm{eq}}(h))$.
   - If $\rho_m \le 1$, then $\mathrm{SNR}_{\mathrm{loc}, m}^2(h) < 1$ for all $h > 0$.
   - If $\rho_m > 1$, then there is a unique $h_{\mathrm{crit}}^{\mathrm{eq}} > 0$ solving $\mathrm{SNR}_{\mathrm{loc}, m}^2(h_{\mathrm{crit}}^{\mathrm{eq}}) = 1$, given explicitly by $h_{\mathrm{crit}}^{\mathrm{eq}} = \sqrt{\ell_{\mathrm{crit}} / (\rho_m - 1)}$, where $\ell_{\mathrm{crit}} \in [\ell_{\star, m}, 1]$ is the unique fixed point on $(0, 1]$ of
     $$
     \Psi(\ell) := \left(\frac{2\lambda_m}{\lambda_1 + \kappa_0 + (\lambda_m - \kappa_0)/\ell}\right)^{\beta/2}.
     $$
     Moreover, $\mathrm{SNR}_{\mathrm{loc}, m}^2(h) < 1 \iff h < h_{\mathrm{crit}}^{\mathrm{eq}}$, and whenever $\lambda_m < \lambda_1$, we have $\ell_{\mathrm{crit}} \in (\ell_{\star, m}, 1)$ strictly, whence $h_{\mathrm{crit}}^{\mathrm{eq}} > h_{\mathrm{crit}}^{\mathrm{oracle}} := \sqrt{\ell_{\star, m} / (\rho_m - 1)}$.

**Proof.**
- *Part 1.* For $\ell \in (0, 1]$, since $\lambda_m \le \lambda_1$ and $\ell \le 1$, the numerator of $\Phi_h(\ell)$ is at most the denominator, so $\Phi_h(\ell) \le 1$. To check $\Phi_h(\ell) \ge \ell_{\star, m}$ on $[\ell_{\star, m}, 1]$, note that
  $$
  \frac{\lambda_m + \kappa_0 + \kappa_0 \ell/h^2}{\lambda_1 + \kappa_0 + \kappa_0/h^2} \ge \frac{\lambda_m}{\lambda_1}
  \iff \kappa_0(\lambda_1 - \lambda_m) + \frac{\kappa_0}{h^2}(\lambda_1 \ell - \lambda_m) \ge 0.
  $$
  For $\ell \ge \ell_{\star, m} = (\lambda_m/\lambda_1)^{\beta/2}$, since $\beta \in (0, 1)$ and $\lambda_m/\lambda_1 \in (0, 1]$, we have $\ell \ge \lambda_m/\lambda_1$, so both terms are nonnegative. Thus $\Phi_h([\ell_{\star, m}, 1]) \subseteq [\ell_{\star, m}, 1]$. Writing $u = \log \ell \in (-\infty, 0]$ and differentiating $\log \Phi_h(e^u) = \frac{\beta}{2}\log(\lambda_m + \kappa_0 + \kappa_0 h^{-2} e^u) - \frac{\beta}{2}\log(\lambda_1 + \kappa_0 + \kappa_0 h^{-2})$ yields the stated derivative in $(0, \beta/2)$. By the Banach fixed-point theorem on $(-\infty, 0]$ (and invariance of $[\log \ell_{\star, m}, 0]$), $\Phi_h$ has a unique globally attracting fixed point $\ell_m^{\mathrm{eq}}(h) \in [\ell_{\star, m}, 1]$.
- *Part 2.* If $\lambda_m = \lambda_1$, $\Phi_h(1) = 1$, so by uniqueness $\ell_m^{\mathrm{eq}}(h) \equiv 1$. Now assume $\lambda_m < \lambda_1$, set $s := h^{-2} > 0$, and write $R(\ell, s) := \frac{\lambda_m + \kappa_0 + \kappa_0 \ell s}{\lambda_1 + \kappa_0 + \kappa_0 s}$ and $F(\ell, s) := \ell - R(\ell, s)^{\beta/2}$. At $\ell = \ell_m^{\mathrm{eq}}(h) \in [\ell_{\star, m}, 1]$, we cannot have $R(\ell, s) = 1$ (which would require $\kappa_0 s(1 - \ell) = \lambda_m - \lambda_1 < 0$, impossible for $\ell \le 1$), so $R(\ell, s) \in (0, 1)$. Because $\beta/2 \in (0, 1/2)$, this forces $\ell = R(\ell, s)^{\beta/2} > R(\ell, s)$. Multiplying $\ell > \frac{\lambda_m + \kappa_0 + \kappa_0 \ell s}{\lambda_1 + \kappa_0 + \kappa_0 s}$ by the positive denominator cancels $\kappa_0 \ell s$ identically and gives
  $$
  \ell(\lambda_1 + \kappa_0) - (\lambda_m + \kappa_0) > 0.
  $$
  Consequently,
  $$
  \frac{\partial R}{\partial s}(\ell, s) = \frac{\kappa_0 \bigl[\ell(\lambda_1 + \kappa_0) - (\lambda_m + \kappa_0)\bigr]}{(\lambda_1 + \kappa_0 + \kappa_0 s)^2} > 0,
  $$
  so $\frac{\partial F}{\partial s}(\ell, s) = -\frac{\beta}{2} R(\ell, s)^{\beta/2 - 1} \frac{\partial R}{\partial s}(\ell, s) < 0$. Meanwhile, by Part 1, at $\ell = \Phi_h(\ell)$ we have $\frac{\partial F}{\partial \ell}(\ell, s) = 1 - \frac{\partial \Phi_h}{\partial \ell}(\ell) > 1 - \beta/2 > 1/2 > 0$. By the implicit function theorem, $\ell_m^{\mathrm{eq}}$ is $C^1$ with $\frac{d \ell_m^{\mathrm{eq}}}{ds} = -\frac{\partial F/\partial s}{\partial F/\partial \ell} > 0$, hence $\frac{d \ell_m^{\mathrm{eq}}}{dh} = -2 h^{-3}\frac{d \ell_m^{\mathrm{eq}}}{ds} < 0$. As $s \to \infty$ ($h \to 0^+$), since $\ell_m^{\mathrm{eq}}(h) \in [\ell_{\star, m}, 1]$ is bounded away from $0$, $R(\ell_m^{\mathrm{eq}}, s) = \ell_m^{\mathrm{eq}}(1 + O(s^{-1}))$, so $\ell_m^{\mathrm{eq}} = (\ell_m^{\mathrm{eq}})^{\beta/2}(1 + o(1)) \implies \ell_m^{\mathrm{eq}}(h) \to 1$. As $s \to 0^+$ ($h \to \infty$), $R(\ell_m^{\mathrm{eq}}, s) \to \frac{\lambda_m + \kappa_0}{\lambda_1 + \kappa_0} \in (\lambda_m/\lambda_1, 1)$, yielding the stated limit. Since $h^2$ is strictly increasing and $\ell_m^{\mathrm{eq}}(h)$ is non-increasing with values in $[\ell_{\star, m}, 1]$, $h \mapsto h^2 / \ell_m^{\mathrm{eq}}(h)$ is strictly increasing from $0$ to $+\infty$.
- *Part 3.* Since $v_m(h, \ell_m^{\mathrm{eq}}(h)) = \frac{h^2/\ell_m^{\mathrm{eq}}(h)}{1 + h^2/\ell_m^{\mathrm{eq}}(h)} \in (0, 1)$ is continuous and strictly increasing from $0$ to $1$ as $h$ runs over $(0, \infty)$, $\mathrm{SNR}_{\mathrm{loc}, m}^2(h) = \rho_m v_m(h, \ell_m^{\mathrm{eq}}(h))$ is strictly increasing from $0$ to $\rho_m$. If $\rho_m \le 1$, then $\mathrm{SNR}_{\mathrm{loc}, m}^2(h) < \rho_m \le 1$ for all $h > 0$. If $\rho_m > 1$, there is a unique $h_{\mathrm{crit}}^{\mathrm{eq}} > 0$ where $\mathrm{SNR}_{\mathrm{loc}, m}^2(h_{\mathrm{crit}}^{\mathrm{eq}}) = 1$, and $\mathrm{SNR}_{\mathrm{loc}, m}^2(h) < 1 \iff h < h_{\mathrm{crit}}^{\mathrm{eq}}$. At $h = h_{\mathrm{crit}}^{\mathrm{eq}}$, setting $\ell_{\mathrm{crit}} := \ell_m^{\mathrm{eq}}(h_{\mathrm{crit}}^{\mathrm{eq}})$, we have $v_m = 1/\rho_m \iff h^2/\ell_{\mathrm{crit}} = 1/(\rho_m - 1) \iff h_{\mathrm{crit}}^{\mathrm{eq}} = \sqrt{\ell_{\mathrm{crit}} / (\rho_m - 1)}$. Substituting $\kappa_0 \ell_{\mathrm{crit}}/h^2 = \kappa_0(\rho_m - 1) = \lambda_m - \kappa_0$ and $\kappa_0/h^2 = (\lambda_m - \kappa_0)/\ell_{\mathrm{crit}}$ into $\ell_{\mathrm{crit}} = \Phi_h(\ell_{\mathrm{crit}})$ gives $\ell_{\mathrm{crit}} = \Psi(\ell_{\mathrm{crit}})$. Finally, for $\rho_m > 1$ ($\lambda_m - \kappa_0 > 0$), $\frac{d}{du}\log \Psi(e^u) = \frac{\beta}{2} \frac{(\lambda_m - \kappa_0)e^{-u}}{\lambda_1 + \kappa_0 + (\lambda_m - \kappa_0)e^{-u}} \in (0, \beta/2)$, so $\Psi$ has a unique fixed point on $(0, 1]$. When $\lambda_m < \lambda_1$, $\Psi(1) = (\frac{2\lambda_m}{\lambda_1+\lambda_m})^{\beta/2} < 1$, and at $\ell_{\star, m} = (\lambda_m/\lambda_1)^{\beta/2} \in (\lambda_m/\lambda_1, 1)$,
  $$
  \lambda_1 - \kappa_0 - \frac{\lambda_m - \kappa_0}{\ell_{\star, m}}
  = \left(\lambda_1 - \frac{\lambda_m}{\ell_{\star, m}}\right) + \kappa_0\left(\frac{1}{\ell_{\star, m}} - 1\right) > 0,
  $$
  which rearranges to $\frac{2\lambda_m}{\lambda_1 + \kappa_0 + (\lambda_m - \kappa_0)/\ell_{\star, m}} > \frac{\lambda_m}{\lambda_1}$, i.e. $\Psi(\ell_{\star, m}) > \ell_{\star, m}$. Hence $\ell_{\mathrm{crit}} \in (\ell_{\star, m}, 1)$ strictly, giving $h_{\mathrm{crit}}^{\mathrm{eq}} > h_{\mathrm{crit}}^{\mathrm{oracle}}$. $\square$

---

### Lemma D (General Nonlinear Local-Linear Bias Lower Bound)

**Hypotheses.** Let $Z$ be a real-valued random variable with $\mathbb{E}[Z^4] < \infty$ whose distribution is symmetric around $\mu := \mathbb{E}[Z]$ (i.e., $Z - \mu \stackrel{d}{=} -(Z - \mu)$). Let $g_1 \in C^2(\mathbb{R})$ satisfy $g_1''(z) \ge \gamma_{\min} > 0$ for all $z \in \mathbb{R}$, with $\mathbb{E}[g_1(Z)^2] < \infty$.

**Statement.** The minimum $L^2$ local-linear approximation error satisfies
$$
\mathrm{Bias}_1^2 := \min_{a, b \in \mathbb{R}} \mathbb{E}\!\left[(g_1(Z) - a - b(Z - \mu))^2\right]
\ge \frac{\gamma_{\min}^2}{4}\, \mathrm{Var}\!\left((Z - \mu)^2\right).
$$
In particular, under the Gaussian kernel (`L1` Part 1) at any center $c \in \mathbb{R}^d$, where $z_1 - \mu_1(c) \sim N(0, v_1)$ with $v_1 = \frac{h_1^2}{1 + h_1^2}$ and $\mathrm{Var}((z_1 - \mu_1(c))^2) = 2 v_1^2$, we have $\mathrm{Bias}_1^2(c; h_1) \ge \frac{\gamma_{\min}^2}{2} v_1^2$.

**Proof.**
Set $W := Z - \mu$ (symmetric around $0$) and $\tilde{g}(w) := g_1(\mu + w)$, so $\tilde{g}''(w) \ge \gamma_{\min} > 0$ for all $w \in \mathbb{R}$. Decompose $\tilde{g} = g_{\mathrm{even}} + g_{\mathrm{odd}}$ where $g_{\mathrm{even}}(w) := \frac{1}{2}(\tilde{g}(w) + \tilde{g}(-w))$ and $g_{\mathrm{odd}}(w) := \frac{1}{2}(\tilde{g}(w) - \tilde{g}(-w))$. Because $W \stackrel{d}{=} -W$, any even function of $W$ is orthogonal in $L^2$ to any odd function of $W$; in particular, $g_{\mathrm{even}}(W) - a$ is orthogonal to $g_{\mathrm{odd}}(W) - b W$ for all $a, b \in \mathbb{R}$. Hence
$$
\min_{a, b \in \mathbb{R}} \mathbb{E}\!\left[(\tilde{g}(W) - a - b W)^2\right]
= \min_{a \in \mathbb{R}} \mathbb{E}\!\left[(g_{\mathrm{even}}(W) - a)^2\right] + \min_{b \in \mathbb{R}} \mathbb{E}\!\left[(g_{\mathrm{odd}}(W) - b W)^2\right]
\ge \mathrm{Var}(g_{\mathrm{even}}(W)).
$$
Define $r(w) := g_{\mathrm{even}}(w) - g_{\mathrm{even}}(0) - \frac{\gamma_{\min}}{2} w^2$. Then $r$ is even, $r(0) = r'(0) = 0$, and $r''(w) = \frac{1}{2}(\tilde{g}''(w) + \tilde{g}''(-w)) - \gamma_{\min} \ge 0$ for all $w \in \mathbb{R}$. Thus $r'(w) = \int_0^w r''(t)\, dt \ge 0$ for $w \ge 0$, so $r(w)$ is non-decreasing in $|w|$. Since $w^2$ is also non-decreasing in $|w|$, Chebyshev's association inequality gives $\mathrm{Cov}(W^2, r(W)) \ge 0$. Therefore,
$$
\mathrm{Var}(g_{\mathrm{even}}(W))
= \frac{\gamma_{\min}^2}{4} \mathrm{Var}(W^2) + \gamma_{\min} \mathrm{Cov}(W^2, r(W)) + \mathrm{Var}(r(W))
\ge \frac{\gamma_{\min}^2}{4} \mathrm{Var}(W^2).
$$
For $W = z_1 - \mu_1(c) \sim N(0, v_1)$, $\mathrm{Var}(W^2) = v_1^2 \mathrm{Var}(\chi_1^2) = 2 v_1^2$, giving $\mathrm{Bias}_1^2(c; h_1) \ge \frac{\gamma_{\min}^2}{2} v_1^2$. $\square$

---

### Proof of Theorems 1 and 2

**Proof of Theorem 1.**
Part 1 combines `L5` Part 2(b) (pathwise bias bounds), `L5` Part 3(a) (variance upper bound), and Lemma A Parts 1–2 (variance lower bounds); dividing $\gamma_{j,a}(B_k)^2$ by the lower and upper bounds on $V_{j,a}(B_k)$ gives the two-sided sandwich on $\mathrm{SNR}_{j,a}^2(B_k)$. Part 2 follows directly from Lemma B Parts 1–3. $\square$

**Proof of Theorem 2.**
- *Part 1:* `L2` Part 1 establishes $h_k \ge h_{\mathrm{feas}}(\ell_k, N_{\mathrm{loc}})$ for Epanechnikov expected feasibility; Lemma A Part 3 establishes the exact non-asymptotic ratio $\ge 8/(m+10)$ at $\alpha_k = 0$; `L1` Part 4(b) establishes strict $\alpha$-inflation and $v_\perp$-contraction when lowering $\ell_{k,m}$ at fixed $(h_k, N_{\mathrm{loc}})$.
- *Part 2:* For Epanechnikov, `L2` Part 2 gives $\overline{\Sigma}_{mm}^{\mathrm{pop}}(h_k, \ell_k, \alpha_k) \le \kappa_m h_k^2 / \ell_{k,m}$ for all $\alpha_k \in [0, 1]$, so $\mathrm{SNR}_{\mathrm{loc}, m}^2 = \frac{N_{\mathrm{loc}}\lambda_m \overline{\Sigma}_{mm}^{\mathrm{pop}}}{\sigma^2} \le \frac{\kappa_m N_{\mathrm{loc}} \lambda_m h_k^2}{\sigma^2 \ell_{k,m}} < 1$ whenever $h_k < h_{\mathrm{crit}}^{\mathrm{Epan}}(\ell_{k,m})$. The coupled Gaussian-kernel equilibrium statements and exact characterization of $h_{\mathrm{crit}}^{\mathrm{eq}} > h_{\mathrm{crit}}^{\mathrm{oracle}}$ are Lemma C Parts 1–3.
- *Part 3:* By Lemma D, $\mathrm{Bias}_1^2(c; h) \le \sigma^2$ implies $\frac{\gamma_{\min}^2}{2} v_1^2 \le \sigma^2 \iff v_1 = \frac{h^2}{1 + h^2} \le \frac{\sqrt{2}\sigma}{\gamma_{\min}} < 1$ (since $\gamma_{\min} > \sqrt{2}\sigma$). Solving for $h$ yields $h \le \sqrt{\frac{\sqrt{2}\sigma/\gamma_{\min}}{1 - \sqrt{2}\sigma/\gamma_{\min}}} = h_{\mathrm{bias}, 1}$. Combined with Part 2 ($\mathrm{SNR}_{\mathrm{loc}, m}^2(h, \ell_m^{\mathrm{eq}}(h)) \ge 1 \iff h \ge h_{\mathrm{crit}}^{\mathrm{eq}}$ when $\rho_m > 1$), no $h > 0$ can satisfy both requirements whenever $h_{\mathrm{bias}, 1} < h_{\mathrm{crit}}^{\mathrm{eq}}$.
- *Part 4:* Under `L3` with $J_{\mathrm{eff}} \asymp n / N_{\mathrm{loc}}$ disjoint centers of mass $N_j \asymp N_{\mathrm{loc}}$, typical signal slope $\gamma_{j,m}^2 \asymp \lambda_m$, local variance $v_m$, and orthogonal variance $v_\perp := u^\top \Sigma_{j,\perp \mid Z} u$: (i) the aggregated signal Hessian (`L3` Part 3) scales as $H_{\mathrm{sig}} \asymp J_{\mathrm{eff}} N_{\mathrm{loc}} \lambda_m v_\perp \asymp n \lambda_m v_\perp$; (ii) the linear-noise gradient variance (`L3` Part 2, Lemma B Part 2) scales as $\mathrm{Var}(T_{\mathrm{lin}} \mid X) \asymp J_{\mathrm{eff}} N_{\mathrm{loc}}^2 \lambda_m \frac{\sigma^2 v_\perp}{N_{\mathrm{loc}}} = \sigma^2 n \lambda_m v_\perp$; (iii) the quadratic-noise gradient variance scales as $\mathrm{Var}(T_{\mathrm{quad}} \mid X) \asymp \mathrm{Var}(T_{\mathrm{lin}} \mid X) / \mathrm{SNR}_{\mathrm{loc}, m}^2 \asymp \frac{\sigma^4 n v_\perp}{N_{\mathrm{loc}} v_m}$. Comparing (iii) to (ii) gives the local crossover $\mathrm{SNR}_{\mathrm{loc}, m}^2 \asymp 1 \iff v_m \asymp \frac{\sigma^2}{N_{\mathrm{loc}}\lambda_m}$. Across the $(d-m)$-dimensional orthogonal complement $S_\star^\perp$, the total squared gradient perturbation norm scales as $(d - m)\bigl(\mathrm{Var}(T_{\mathrm{lin}}) + \mathrm{Var}(T_{\mathrm{quad}})\bigr)$, so the quadratic-noise perturbation overtakes the signal Hessian ($H_{\mathrm{sig}}^2 \lesssim (d-m)\mathrm{Var}(T_{\mathrm{quad}})$) at $v_m \asymp \frac{\sigma^2}{\lambda_m}\sqrt{\frac{d-m}{n N_{\mathrm{loc}}}}$, whereas the linear-noise perturbation overtakes $H_{\mathrm{sig}}$ at $\frac{\sigma^2(d-m)}{n\lambda_m} \asymp 1$ (matching Fact 1). $\square$

---

## Numerical Sanity Check on $\mathrm{Add}(25, 3)$

From `rounds/r02/scripts/check_p1.py` on $\mathrm{Add}(25,3)$ ($f(x) = \sin(z_1) + 0.5 z_2^2 + 0.35\tanh(z_3)$, $\sigma = 0.3$, $N_{\mathrm{loc}} = 30$, $\beta = 0.5$): $\lambda_1 = 1.0$, $\lambda_3 \approx 0.05689$ ($\lambda_1/\lambda_3 \approx 17.58$), $\rho_3 = N_{\mathrm{loc}}\lambda_3/\sigma^2 \approx 18.96$, $\ell_{\star, 3} \approx 0.4884$. Under the coupled Gaussian recursion (Lemma C), $\ell_{\mathrm{crit}} \approx 0.5674$ ($+16.2\%$ noise-induced inflation right at $\mathrm{SNR}_{\mathrm{loc}, 3}^2 = 1$), raising the critical bandwidth from $h_{\mathrm{crit}}^{\mathrm{oracle}} \approx 0.1649$ to $h_{\mathrm{crit}}^{\mathrm{eq}} \approx 0.1777$. Under the Epanechnikov kernel ($\kappa_3 = 7/45$), $h_{\mathrm{crit}}^{\mathrm{Epan}}(\ell_{\star, 3}) \approx 0.407$ (and $\approx 0.439$ at $\ell = 0.567$), closely matching the empirical collapse onset as $h_k \downarrow 0.5$ noted in `problem.md:78`.

---

## Potential Weak Points / Assumptions to Check

1. **Sample-splitting / (CI) vs. unsplit $k \ge 1$ iterates:** All conditional-variance results (Theorem 1 Part 1 lower/upper variance bounds, Lemma B) require Hypothesis (CI), which holds rigorously at $k = 0$ or under sample splitting, but not for unsplit $k \ge 1$ iterates where $w_{ji}^{(k)}$ adapts to $\varepsilon$. Removing (CI) without sample splitting requires uniform concentration over regularized Grassmannian neighborhoods (respecting `D1`).
2. **Disjoint-neighborhood vs. overlapping-neighborhood lower bound in Lemma B:** Lemma B Part 1 gives the exact overlap formula $\mathrm{Var}(T_{\mathrm{quad}} \mid X) = 2\sigma^4 \|Q\|_F^2$ with zero linear–quadratic covariance, whereas the clean $N_j^2$-weighted harmonic-mean lower bound in Part 2 assumes pairwise disjoint supports $\mathcal{I}_j \cap \mathcal{I}_{j'} = \emptyset$. Under heavy overlap, cross-center off-diagonal terms in $Q$ can either reinforce or partially cancel individual-center variances.
3. **Idealized Gaussian-kernel recursion in Lemma C:** Lemma C models the per-axis slope variance via the exact Gaussian-kernel population variance $v_a = \frac{h^2/\ell_a}{1 + h^2/\ell_a}$ at fixed effective mass $N_{\mathrm{loc}}$ (abstracting away center-to-center mass fluctuations $N_j$ and Epanechnikov $\alpha_k$-truncation). Extending the exact fixed-point monotonicity to the finite-sample Epanechnikov SVD update (`subcritical_eigenvalues`) with random $N_j$ would require controlling finite-sample fluctuations of $\hat{\lambda}_{k,a}$.
4. **Global collapse scale in Theorem 2 Part 4:** Part 4 gives the exact asymptotic scaling comparison between local crossover ($v_m \asymp \frac{\sigma^2}{N_{\mathrm{loc}}\lambda_m}$) and global collapse ($v_m \asymp \frac{\sigma^2}{\lambda_m}\sqrt{\frac{d-m}{n N_{\mathrm{loc}}}}$) under disjoint centers and locally linear signal; turning this scaling into a non-asymptotic finite-sample minimax/lower bound for the empirical minimizer $\widehat{B}_k$ is left to Question 2 / Prover `p2`.
