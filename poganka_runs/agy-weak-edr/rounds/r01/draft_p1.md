# Draft p1 — Round 1
- **Direction:** Question 1 (`problem.md:92-94`) — Explicit finite-sample bounds for per-axis $\mathrm{SNR}_a(h_k, \ell_k, \alpha_k)$ and local-linear bias $B_a(h_k, \ell_k, \alpha_k)$ inside anisotropic kernel $A_k$, and exact phase boundary where shrinking a shared scalar $h_k$ at fixed $N_{\mathrm{loc}}$ necessarily degrades the weak axis $a = m$.
- **Method:** Fixed-design 5-term conditional decomposition and deterministic ellipsoid trace inequalities (Lemmas A–C), coupled with exact Gaussian mass-integral and Chebyshev variance bounds for the codebase kernel $K(t) = (1 - t^2)_+$ (Lemma D) and a Wick-theorem variance-inflation identity for the Grassmannian gradient of $F_{\mathrm{WLS}}$ at $B_\star$ (Lemma E).
- **Dependencies:** None (Round 1; uses Established Facts 1–2 from `problem.md:47-52` as context only, without reproving).
- **Python Checks:** `cogentic_runs/agy-weak-edr/rounds/r01/scripts/check_p1.py` — ALL PASS (exit 0; 5-term decomposition error $5.55 \times 10^{-16}$, deterministic trace/variance bounds verified, Gaussian mass & Chebyshev variance bounds verified against $4 \times 10^5$ MC samples, Wick $(1 + 1/\mathrm{SNR}^2)$ gradient variance inflation verified against $6 \times 10^4$ MC samples for uniform and Epanechnikov weights, and $\mathrm{Add}(25,3)$ thresholds computed).

---

## Main Claim

Fix outer iteration $k$ of the anisotropic `LOO1-WLS-ADP` algorithm (`ADP/engine/common/weights.py:148-150`, `ADP/core/ADP_Config.py:13-23`) with basis $B_k \in \mathrm{St}(d,m)$, normalized anisotropy spectrum $1 = \ell_{k,1} \ge \ell_{k,2} \ge \dots \ge \ell_{k,m} > 0$, scalar bandwidth $h_k > 0$, orthogonal weight $\alpha_k \in [0, 1]$, effective half-axes $h_{k,a} := h_k/\sqrt{\ell_{k,a}}$ ($a \in [m]$) and $h_{k,\perp} := h_k/\alpha_k$ ($+\infty$ if $\alpha_k = 0$), and kernel $K(t) = (1 - t^2)_+$ evaluated at $t_{ji} = (x_i - c_j)^\top A_k (x_i - c_j)$.

1. **Finite-Sample Per-Axis Bias and Slope SNR (Deterministic in $X$, Heteroskedastic Noise):**
   For every active center $j \in \mathcal{A}$ ($N_j > 0$, $G_j(Y) = \Sigma_j(Y) + \tau_j I_m \succ 0$) and $g \in C^2(\mathbb{R}^m)$, the local-linear slope $c_j(Y)$ admits an exact 5-term decomposition (Lemma B) yielding explicit per-axis bounds on ridge bias, misalignment leakage, and local-linear curvature bias—in particular, at $Y = B_k = B_\star$ for an additive link $g(z) = \sum_{q=1}^m g_q(z_q)$ with $|g_q''| \le L_{2,q}$,
   $$
   |b_{j,\mathrm{curv}, a}| \le \sqrt{[G_j(B_k)^{-1}]_{aa}} \sum_{q=1}^m L_{2,q}\, h_{k,q}\, \sqrt{\Sigma_{j,qq}(B_k)}
   < \sqrt{[G_j(B_k)^{-1}]_{aa}} \sum_{q=1}^m L_{2,q}\, h_{k,q}^2.
   $$
   Simultaneously, the conditional slope variance $V_{j,a}(Y) := \mathrm{Var}(c_{j,a}(Y) \mid X)$ satisfies (Lemma C)
   $$
   \sigma_{j,\min}^2 \frac{(v_{j,a}^\top \Sigma_j(Y) v_{j,a})^2}{\sum_{i \in \mathcal{I}_j} (v_{j,a}^\top z_{ji}(Y))^2}
   \le V_{j,a}(Y)
   \le \frac{\sigma_{j,\max}^2}{N_j} [G_j(Y)^{-1}]_{aa},
   $$
   where $v_{j,a} = G_j(Y)^{-1} e_a$, and deterministically for $Y = B_k$ (Lemmas A and C),
   $$
   \Sigma_{j,aa}(B_k) < h_{k,a}^2 = \frac{h_k^2}{\ell_{k,a}}, \qquad
   [G_j(B_k)^{-1}]_{aa} \ge \frac{1}{\Sigma_{j,aa}(B_k) + \tau_j} > \frac{\ell_{k,a}}{h_k^2 + \tau_j \ell_{k,a}}.
   $$

2. **Exact Phase Boundary for Shared-Scalar Bandwidth Shrinking at Fixed $N_{\mathrm{loc}}$:**
   Under Gaussian design $X_1, \dots, X_n \stackrel{\text{i.i.d.}}{\sim} N(0, I_d)$ with data centers $c_j = X_j$ and homoskedastic noise $\sigma^2$, the weak-axis mass-weighted population local variance obeys the exact non-asymptotic bound (Lemma D)
   $$
   \overline{\Sigma}_{mm}^{\mathrm{pop}}(h_k, \ell_k, \alpha_k) \le \min\!\left(2,\; \kappa_m \frac{h_k^2}{\ell_{k,m}}\right),
   \qquad \kappa_m := \frac{m+4}{(m+2)(m+6)},
   $$
   valid for all $h_k > 0$, all $\alpha_k \in [0, 1]$, and all $1 = \ell_{k,1} \ge \dots \ge \ell_{k,m} > 0$. Moreover, the Grassmannian noise gradient of $F_{\mathrm{WLS}, j}(Y)$ at $B_\star$ along any orthogonal perturbation $u e_a^\top$ ($u \in S_\star^\perp, \|u\|_2 = 1$) suffers an exact variance inflation factor (Lemma E)
   $$
   \frac{\mathrm{Var}\!\left(D F_{\mathrm{WLS}, j}(B_\star)[u e_a^\top] \mid X\right)}{\mathrm{Var}(T_{j,1} \mid X)}
   \ge 1 + \frac{1}{\mathrm{SNR}_{j,a}^2(B_\star)},
   $$
   with equality for uniform weights. Consequently, shrinking a shared scalar $h_k$ at fixed average local mass $N_{\mathrm{loc}}$ encounters two explicit critical thresholds (Theorem 1):
   - **Mass-feasibility boundary ($\alpha_k = 0$):** expected feasibility $\mathbb{E}[\frac{1}{J}\sum_j N_j] \ge N_{\mathrm{loc}}$ requires
     $$
     h_k \ge h_{\mathrm{feas}}(\ell_k, N_{\mathrm{loc}})
     := \left(\frac{N_{\mathrm{loc}} - 1}{(n - 1)\, C_m} \prod_{a=1}^m \sqrt{\ell_{k,a}}\right)^{1/m},
     \qquad C_m := \frac{4}{(m+4)\, 2^m\, \Gamma(m/2 + 1)}.
     $$
   - **Weak-axis SNR phase boundary ($\overline{\mathrm{SNR}}_m^2 = 1$):** quadratic noise $T_2$ overtakes linear signal-noise $T_1$ once $h_k$ crosses below
     $$
     h_{\mathrm{crit}, m}(\ell_{k,m})
     := \sqrt{\frac{\ell_{k,m}}{\kappa_m} \cdot \frac{\sigma^2}{N_{\mathrm{loc}}\, \lambda_m}}
     = \sqrt{\frac{(m+2)(m+6)}{m+4} \cdot \frac{\ell_{k,m}\, \sigma^2}{N_{\mathrm{loc}}\, \lambda_m}},
     $$
     (further inflated by $\sqrt{c_{\mathrm{disp}}}$ when center masses $N_j$ vary across Gaussian tails, since $\frac{1}{|\mathcal{A}|}\sum_j N_j^{-1} \ge N_{\mathrm{loc}}^{-1}$ by Jensen's inequality). Under the subcritical spectrum update $\ell_{k,m} = (s_m/s_1)^\beta \approx (\lambda_m/\lambda_1)^{\beta/2}$ ($\beta \in (0,1)$), $\ell_{k,m}$ stays bounded away from $0$, so whenever the strong-axis bias requirement $h_{\mathrm{bias},1}(\epsilon_{\mathrm{bias}})$ satisfies $h_{\mathrm{bias},1}(\epsilon_{\mathrm{bias}}) < h_{\mathrm{crit}, m}(\ell_{k,m})$, no shared scalar $h_k$ can simultaneously control strong-axis bias and keep the weak axis above the quadratic-noise phase boundary.

---

## Proof

### Notation and Exact Kernel Specification

At outer iteration $k$, let $B_k = [b_{k,1}, \dots, b_{k,m}] \in \mathrm{St}(d,m)$, $P_{B_k} = B_k B_k^\top$, $P_{B_k}^\perp = I_d - P_{B_k}$, $1 = \ell_{k,1} \ge \dots \ge \ell_{k,m} > 0$, $h_k > 0$, and $\alpha_k \in [0,1]$. In `ADP/engine/common/weights.py:148-150` (`tensor="orthogonal"`), the squared Mahalanobis argument is
$$
t_{ji} := (x_i - c_j)^\top A_k (x_i - c_j)
= \sum_{a=1}^m \frac{\langle b_{k,a}, x_i - c_j\rangle^2}{h_{k,a}^2} + \frac{\alpha_k^2}{h_k^2} \|P_{B_k}^\perp (x_i - c_j)\|_2^2,
$$
where $h_{k,a} := h_k/\sqrt{\ell_{k,a}}$ and $h_{k,\perp} := h_k/\alpha_k$ for $\alpha_k > 0$ ($+\infty$ for $\alpha_k = 0$). Weights are $w_{ji} := K(t_{ji})$ for a radial kernel $K : [0,\infty) \to [0, 1]$ satisfying $K(0) = 1$, $K$ non-increasing, and $K(t) = 0$ for all $t \ge 1$; the codebase default (`ADP/core/ADP_Config.py:13-23`) is $K(t) = (1 - t^2)_+$. For an active center $j \in \mathcal{A}$, let $\mathcal{I}_j := \{i \in [n] : w_{ji} > 0\}$, $k_j := |\mathcal{I}_j|$, $N_j := \sum_{i \in \mathcal{I}_j} w_{ji} > 0$, $a_{ji} := w_{ji}/N_j$, $\mu_j := \sum_{i \in \mathcal{I}_j} a_{ji} x_i$, $\Sigma_j := \sum_{i \in \mathcal{I}_j} a_{ji} (x_i - \mu_j)(x_i - \mu_j)^\top$, and for any $Y \in \mathrm{St}(d,m)$ let $z_{ji}(Y) := Y^\top(x_i - \mu_j)$, $\Sigma_j(Y) := Y^\top \Sigma_j Y$, and $G_j(Y) := \Sigma_j(Y) + \tau_j I_m$.

---

### Lemma A (Deterministic Ellipsoid Geometry & Effective Sample Size Bounds)

Let $K : [0,\infty) \to [0,1]$ satisfy $K(0)=1$ and $K(t) = 0$ for all $t \ge 1$. For any dataset $X = (x_1,\dots,x_n) \in \mathbb{R}^{n \times d}$, any center $c_j \in \mathbb{R}^d$ with $N_j > 0$, and any $(B_k, \ell_k, h_k, \alpha_k)$ with $\alpha_k \in [0, 1]$:
1. **Effective sample size:** $N_j \le n_{\mathrm{eff}, j} := \bigl(\sum_{i \in \mathcal{I}_j} a_{ji}^2\bigr)^{-1} \le k_j$.
2. **Coordinate support bounds:** For every $i \in \mathcal{I}_j$ and $a \in \{1,\dots,m\}$,
   $$
   |\langle b_{k,a}, x_i - c_j\rangle| < h_{k,a}, \qquad
   |z_{ji,a}(B_k)| = |\langle b_{k,a}, x_i - \mu_j\rangle| < 2 h_{k,a},
   $$
   and if $\alpha_k > 0$, $\|P_{B_k}^\perp (x_i - c_j)\|_2 < h_{k,\perp}$ and $\|P_{B_k}^\perp (x_i - \mu_j)\|_2 < 2 h_{k,\perp}$.
3. **Exact ellipsoid trace inequality:**
   $$
   \sum_{a=1}^m \frac{\Sigma_{j,aa}(B_k)}{h_{k,a}^2} + \frac{\alpha_k^2}{h_k^2} \operatorname{tr}\!\bigl(P_{B_k}^\perp \Sigma_j\bigr) < 1.
   $$
   In particular, $\Sigma_{j,aa}(B_k) < h_{k,a}^2 = h_k^2 / \ell_{k,a}$ for every $a \in \{1,\dots,m\}$.

**Proof.**
1. Since $0 < w_{ji} \le 1$ on $\mathcal{I}_j$, we have $w_{ji}^2 \le w_{ji}$, so $\sum_{i \in \mathcal{I}_j} w_{ji}^2 \le \sum_{i \in \mathcal{I}_j} w_{ji} = N_j$. Dividing by $N_j^2$ gives $\sum_{i \in \mathcal{I}_j} a_{ji}^2 \le 1/N_j$, hence $n_{\mathrm{eff}, j} \ge N_j$. Conversely, by Cauchy–Schwarz, $1 = (\sum_{i \in \mathcal{I}_j} a_{ji})^2 \le k_j \sum_{i \in \mathcal{I}_j} a_{ji}^2$, so $n_{\mathrm{eff}, j} \le k_j$.
2. For $i \in \mathcal{I}_j$, $w_{ji} > 0 \implies t_{ji} < 1$, which implies $\langle b_{k,a}, x_i - c_j\rangle^2 / h_{k,a}^2 < 1$ and (when $\alpha_k > 0$) $\|P_{B_k}^\perp(x_i - c_j)\|_2^2 < h_{k,\perp}^2$. Because $\mu_j = \sum_{i \in \mathcal{I}_j} a_{ji} x_i$ is a convex combination of $\{x_i : i \in \mathcal{I}_j\}$, the triangle inequality gives $|\langle b_{k,a}, \mu_j - c_j\rangle| < h_{k,a}$ and $\|P_{B_k}^\perp(\mu_j - c_j)\|_2 < h_{k,\perp}$, whence $|z_{ji,a}(B_k)| \le |\langle b_{k,a}, x_i - c_j\rangle| + |\langle b_{k,a}, \mu_j - c_j\rangle| < 2 h_{k,a}$, and analogously $\|P_{B_k}^\perp(x_i - \mu_j)\|_2 < 2 h_{k,\perp}$.
3. For any scalar random variable $U$ under weights $\{a_{ji}\}$, $\sum_i a_{ji} (U_i - \bar{U})^2 = \sum_i a_{ji} U_i^2 - \bar{U}^2 \le \sum_i a_{ji} U_i^2$. Applying this to $U_i = \langle b_{k,a}, x_i - c_j\rangle$ (for each $a \in [m]$) and to each coordinate of $P_{B_k}^\perp(x_i - c_j)$ yields
   $$
   \sum_{a=1}^m \frac{\Sigma_{j,aa}(B_k)}{h_{k,a}^2} + \frac{\alpha_k^2}{h_k^2}\operatorname{tr}(P_{B_k}^\perp \Sigma_j)
   \le \sum_{i \in \mathcal{I}_j} a_{ji} t_{ji}
   < \sum_{i \in \mathcal{I}_j} a_{ji} = 1,
   $$
   since $t_{ji} < 1$ for every $i \in \mathcal{I}_j$ and $\sum_{i \in \mathcal{I}_j} a_{ji} = 1$. Since all terms on the left are nonnegative, $\Sigma_{j,aa}(B_k) < h_{k,a}^2$ follows immediately. $\square$

---

### Lemma B (Exact 5-Term Conditional Decomposition & Finite-Sample Per-Axis Bias Bounds)

Condition on $X = (x_1,\dots,x_n)$. Fix $j \in \mathcal{A}$, $Y \in \mathrm{St}(d,m)$, and $\tau_j \ge 0$ such that $G_j(Y) = \Sigma_j(Y) + \tau_j I_m \succ 0$. Assume $g \in C^2(\mathbb{R}^m)$. Let $\bar{z}_j^\star := B_\star^\top \mu_j$, $\Delta_{ji}^\star := B_\star^\top(x_i - \mu_j)$, $\gamma_j(Y) := Y^\top B_\star \nabla g(\bar{z}_j^\star)$, and define the integral Taylor remainder
$$
\rho_{ji} := g(B_\star^\top x_i) - g(\bar{z}_j^\star) - \nabla g(\bar{z}_j^\star)^\top \Delta_{ji}^\star
= \int_0^1 (1 - s)\, (\Delta_{ji}^\star)^\top \nabla^2 g(\bar{z}_j^\star + s \Delta_{ji}^\star)\, \Delta_{ji}^\star \, ds.
$$
Then:
1. **Exact 5-term decomposition:**
   $$
   c_j(Y) = \gamma_j(Y) + b_{j,\mathrm{ridge}} + b_{j,\mathrm{leak}} + b_{j,\mathrm{curv}} + \eta_j(Y),
   $$
   where
   $$
   b_{j,\mathrm{ridge}} := -\tau_j G_j(Y)^{-1} \gamma_j(Y), \qquad
   b_{j,\mathrm{leak}} := G_j(Y)^{-1} \sum_{i \in \mathcal{I}_j} a_{ji} z_{ji}(Y)\, \nabla g(\bar{z}_j^\star)^\top B_\star^\top P_Y^\perp (x_i - \mu_j),
   $$
   $$
   b_{j,\mathrm{curv}} := G_j(Y)^{-1} \sum_{i \in \mathcal{I}_j} a_{ji} z_{ji}(Y)\, \rho_{ji}, \qquad
   \eta_j(Y) := G_j(Y)^{-1} \sum_{i \in \mathcal{I}_j} a_{ji} z_{ji}(Y)\, \varepsilon_i.
   $$
2. **Coordinate-wise bias bounds:** For every axis $a \in \{1,\dots,m\}$ with $v_{j,a} := G_j(Y)^{-1} e_a$:
   - *Ridge bias:* $|b_{j,\mathrm{ridge}, a}| \le \tau_j \sqrt{[G_j(Y)^{-1}]_{aa}}\, \|G_j(Y)^{-1/2} \gamma_j(Y)\|_2 \le \frac{\tau_j}{\lambda_{\min}(G_j(Y))} \|\gamma_j(Y)\|_2$.
   - *Misalignment leakage bias:* Setting $g_{j,\perp} := P_Y^\perp B_\star \nabla g(\bar{z}_j^\star)$,
     $$
     |b_{j,\mathrm{leak}, a}| \le \sqrt{[G_j(Y)^{-1}]_{aa}}\, \sqrt{g_{j,\perp}^\top \Sigma_j g_{j,\perp}}.
     $$
     In particular, for $Y = B_k$ and $\alpha_k > 0$, Lemma A gives $g_{j,\perp}^\top \Sigma_j g_{j,\perp} \le \|g_{j,\perp}\|_2^2 h_{k,\perp}^2 \le \|\sin\Theta(B_k, B_\star)\|_2^2 \|\nabla g(\bar{z}_j^\star)\|_2^2\, h_{k,\perp}^2$.
   - *Local-linear curvature bias:*
     $$
     |b_{j,\mathrm{curv}, a}| \le \sqrt{v_{j,a}^\top \Sigma_j(Y) v_{j,a}} \sqrt{\sum_{i \in \mathcal{I}_j} a_{ji} \rho_{ji}^2}
     \le \sqrt{[G_j(Y)^{-1}]_{aa}} \sqrt{\sum_{i \in \mathcal{I}_j} a_{ji} \rho_{ji}^2}.
     $$
     When $Y = B_k = B_\star$ (aligned regime):
     - If $\|\nabla^2 g(z)\|_2 \le L_2$ on $\mathrm{conv}\{B_\star^\top x_i : i \in \mathcal{I}_j\}$, then $|\rho_{ji}| \le \frac{L_2}{2}\|z_{ji}(B_k)\|_2^2$, so by Minkowski's inequality and Lemma A,
       $$
       |b_{j,\mathrm{curv}, a}| \le L_2 \sqrt{[G_j(B_k)^{-1}]_{aa}} \sum_{q=1}^m h_{k,q} \sqrt{\Sigma_{j,qq}(B_k)}
       < L_2 \sqrt{[G_j(B_k)^{-1}]_{aa}} \sum_{q=1}^m h_{k,q}^2.
       $$
     - If $g(z) = \sum_{q=1}^m g_q(z_q)$ is additive with $\sup |g_q''| \le L_{2,q}$, then $|\rho_{ji}| \le \frac{1}{2}\sum_{q=1}^m L_{2,q} z_{ji,q}(B_k)^2$, so
       $$
       |b_{j,\mathrm{curv}, a}| \le \sqrt{[G_j(B_k)^{-1}]_{aa}} \sum_{q=1}^m L_{2,q}\, h_{k,q}\, \sqrt{\Sigma_{j,qq}(B_k)}
       < \sqrt{[G_j(B_k)^{-1}]_{aa}} \sum_{q=1}^m L_{2,q}\, h_{k,q}^2.
       $$

**Proof.**
1. Since $\sum_{i \in \mathcal{I}_j} a_{ji} z_{ji}(Y) = Y^\top \sum_{i \in \mathcal{I}_j} a_{ji}(x_i - \mu_j) = 0$, any constant independent of $i$ (specifically $g(\bar{z}_j^\star) - \bar{f}_j$ and $-\bar{\varepsilon}_j$) drops out of $\sum_{i \in \mathcal{I}_j} a_{ji} z_{ji}(Y) \tilde{y}_{ji}$. Writing $I_d = P_Y + P_Y^\perp$ gives $\Delta_{ji}^\star = B_\star^\top Y z_{ji}(Y) + B_\star^\top P_Y^\perp(x_i - \mu_j)$, so
   $$
   \sum_{i \in \mathcal{I}_j} a_{ji} z_{ji}(Y) \tilde{y}_{ji}
   = \Sigma_j(Y) \gamma_j(Y) + \sum_{i \in \mathcal{I}_j} a_{ji} z_{ji}(Y) \bigl(g_{j,\perp}^\top (x_i - \mu_j) + \rho_{ji} + \varepsilon_i\bigr).
   $$
   Left-multiplying by $G_j(Y)^{-1}$ and using $G_j(Y)^{-1}\Sigma_j(Y) = I_m - \tau_j G_j(Y)^{-1}$ yields the exact 5-term identity.
2. For $b_{j,\mathrm{ridge}, a} = -\tau_j e_a^\top G_j(Y)^{-1} \gamma_j(Y)$, Cauchy–Schwarz in the $G_j(Y)^{-1}$ inner product gives $|e_a^\top G_j(Y)^{-1} \gamma_j(Y)| \le \|G_j(Y)^{-1/2} e_a\|_2 \|G_j(Y)^{-1/2} \gamma_j(Y)\|_2 = \sqrt{[G_j(Y)^{-1}]_{aa}} \|G_j(Y)^{-1/2} \gamma_j(Y)\|_2$, and $\|G_j(Y)^{-1}\|_2 = \lambda_{\min}(G_j(Y))^{-1}$ gives the second bound.
   For any scalar sequence $\{u_i\}_{i \in \mathcal{I}_j}$, Cauchy–Schwarz under probability weights $\{a_{ji}\}$ gives
   $$
   \left|\sum_{i \in \mathcal{I}_j} a_{ji} (v_{j,a}^\top z_{ji}(Y)) u_i\right|
   \le \sqrt{\sum_{i \in \mathcal{I}_j} a_{ji} (v_{j,a}^\top z_{ji}(Y))^2} \sqrt{\sum_{i \in \mathcal{I}_j} a_{ji} u_i^2}
   = \sqrt{v_{j,a}^\top \Sigma_j(Y) v_{j,a}} \sqrt{\sum_{i \in \mathcal{I}_j} a_{ji} u_i^2}.
   $$
   Since $\Sigma_j(Y) \preceq G_j(Y)$, we have $v_{j,a}^\top \Sigma_j(Y) v_{j,a} \le v_{j,a}^\top G_j(Y) v_{j,a} = [G_j(Y)^{-1}]_{aa}$. Taking $u_i = g_{j,\perp}^\top(x_i - \mu_j)$ gives the leakage bound (with $\|g_{j,\perp}\|_2 = \|P_Y^\perp B_\star \nabla g(\bar{z}_j^\star)\|_2 \le \|P_Y^\perp B_\star\|_2 \|\nabla g(\bar{z}_j^\star)\|_2 = \|\sin\Theta(Y, B_\star)\|_2 \|\nabla g(\bar{z}_j^\star)\|_2$ and $g_{j,\perp}^\top \Sigma_j g_{j,\perp} \le \|g_{j,\perp}\|_2^2 \operatorname{tr}(P_{B_k}^\perp \Sigma_j) < \|g_{j,\perp}\|_2^2 h_{k,\perp}^2$ by Lemma A). Taking $u_i = \rho_{ji}$ gives the curvature bound. For the additive case at $Y = B_k = B_\star$, Minkowski's inequality in $L^2(a_j)$ and Lemma A ($|z_{ji,q}| < 2 h_{k,q} \implies z_{ji,q}^4 < 4 h_{k,q}^2 z_{ji,q}^2$) yield
   $$
   \sqrt{\sum_{i \in \mathcal{I}_j} a_{ji} \rho_{ji}^2}
   \le \frac{1}{2}\sum_{q=1}^m L_{2,q} \sqrt{\sum_{i \in \mathcal{I}_j} a_{ji} z_{ji,q}^4}
   < \sum_{q=1}^m L_{2,q}\, h_{k,q}\, \sqrt{\Sigma_{j,qq}(B_k)}
   < \sum_{q=1}^m L_{2,q}\, h_{k,q}^2.
   $$
   The general $L_2$ bound follows identically from $\|z_{ji}\|_2^2 = \sum_{q=1}^m z_{ji,q}^2$. $\square$

*Remark (Symmetry cancellation & cross-axis contamination):* When $G_j(B_k) \approx \operatorname{diag}(\Sigma_{j,11},\dots,\Sigma_{j,mm})$ with $\Sigma_{j,aa} \asymp h_{k,a}^2$, Lemma B shows $|b_{j,\mathrm{curv}, a}| \lesssim L_{2,a} h_{k,a} + \sum_{q \neq a} L_{2,q} h_{k,q}^2 / h_{k,a}$. On a $C^3$ link in a symmetric neighborhood where $\sum_i a_{ji} z_{ji,a} z_{ji,q}^2 = 0$, the quadratic remainder cancels in $b_{j,\mathrm{curv}, a}$ and the leading own-axis bias improves to $O(L_{3,a} h_{k,a}^2)$; in asymmetric tail neighborhoods ($\mu_j \neq c_j$), the $O(L_{2,a} h_{k,a})$ term persists. Notice that strong-axis curvature $L_{2,q} h_{k,q}^2$ ($q < m$) requires small $h_{k,q}$, whereas keeping $h_{k,m}$ large *reduces* cross-axis contamination $L_{2,q} h_{k,q}^2 / h_{k,m}$ into the weak axis.

---

### Lemma C (Finite-Sample Conditional Variance & Per-Axis Slope SNR Bounds)

Under the setup of Lemma B, assume $\mathbb{E}[\varepsilon_i \mid X] = 0$ and $\mathrm{Cov}(\varepsilon_i, \varepsilon_r \mid X) = \sigma_i^2 \delta_{ir}$ with $0 < \sigma_{j,\min}^2 \le \sigma_i^2 \le \sigma_{j,\max}^2$ for $i \in \mathcal{I}_j$. Define $V_{j,a}(Y) := \mathrm{Var}(c_{j,a}(Y) \mid X)$ and $\mathrm{SNR}_{j,a}^2(Y) := \gamma_{j,a}(Y)^2 / V_{j,a}(Y)$ (when $V_{j,a}(Y) > 0$). Let $v_{j,a} := G_j(Y)^{-1} e_a$ and $a_{j,\max} := \max_{i \in \mathcal{I}_j} a_{ji}$. Then:
1. **Exact formula and upper bound on variance (lower bound on SNR):**
   $$
   V_{j,a}(Y) = \sum_{i \in \mathcal{I}_j} a_{ji}^2 \sigma_i^2 (v_{j,a}^\top z_{ji}(Y))^2
   \le \sigma_{j,\max}^2\, a_{j,\max}\, v_{j,a}^\top \Sigma_j(Y) v_{j,a}
   \le \frac{\sigma_{j,\max}^2}{N_j} [G_j(Y)^{-1}]_{aa}.
   $$
2. **Deterministic lower bounds on variance (upper bounds on SNR):**
   - *Cauchy–Schwarz lower bound:*
     $$
     V_{j,a}(Y) \ge \sigma_{j,\min}^2 \frac{(v_{j,a}^\top \Sigma_j(Y) v_{j,a})^2}{\sum_{i \in \mathcal{I}_j} (v_{j,a}^\top z_{ji}(Y))^2}.
     $$
   - *Core-weight lower bound:* For any threshold $\delta \in (0, 1)$, letting $\mathcal{S}_j(\delta) := \{i \in \mathcal{I}_j : w_{ji} \ge \delta\}$,
     $$
     V_{j,a}(Y) \ge \frac{\sigma_{j,\min}^2\, \delta}{N_j} \left(v_{j,a}^\top \Sigma_j(Y) v_{j,a} - \sum_{i \in \mathcal{I}_j \setminus \mathcal{S}_j(\delta)} a_{ji} (v_{j,a}^\top z_{ji}(Y))^2\right).
     $$
3. **Deterministic Gram-inverse lower bound at $Y = B_k$:**
   $$
   [G_j(B_k)^{-1}]_{aa} \ge \frac{1}{\Sigma_{j,aa}(B_k) + \tau_j} > \frac{\ell_{k,a}}{h_k^2 + \tau_j \ell_{k,a}},
   $$
   and
   $$
   v_{j,a}^\top \Sigma_j(B_k) v_{j,a}
   \ge \frac{\lambda_{\min}(\Sigma_j(B_k))}{\lambda_{\min}(\Sigma_j(B_k)) + \tau_j} \cdot \frac{1}{\Sigma_{j,aa}(B_k) + \tau_j}
   > \frac{\lambda_{\min}(\Sigma_j(B_k))}{\lambda_{\min}(\Sigma_j(B_k)) + \tau_j} \cdot \frac{\ell_{k,a}}{h_k^2 + \tau_j \ell_{k,a}}.
   $$

**Proof.**
1. From Lemma B, $\eta_{j,a}(Y) = \sum_{i \in \mathcal{I}_j} a_{ji} (v_{j,a}^\top z_{ji}(Y)) \varepsilon_i$. By conditional uncorrelatedness of $\varepsilon_i$, $V_{j,a}(Y) = \sum_{i \in \mathcal{I}_j} a_{ji}^2 \sigma_i^2 (v_{j,a}^\top z_{ji}(Y))^2$. Bounding $\sigma_i^2 \le \sigma_{j,\max}^2$ and $a_{ji} \le a_{j,\max} \le 1/N_j$ (since $w_{ji} \le 1$) yields $V_{j,a}(Y) \le \sigma_{j,\max}^2 a_{j,\max} v_{j,a}^\top \Sigma_j(Y) v_{j,a} \le (\sigma_{j,\max}^2/N_j) [G_j(Y)^{-1}]_{aa}$.
2. By Cauchy–Schwarz on $\mathcal{I}_j$,
   $$
   \bigl(v_{j,a}^\top \Sigma_j(Y) v_{j,a}\bigr)^2
   = \left(\sum_{i \in \mathcal{I}_j} \bigl(a_{ji} |v_{j,a}^\top z_{ji}(Y)|\bigr) \cdot |v_{j,a}^\top z_{ji}(Y)|\right)^2
   \le \left(\sum_{i \in \mathcal{I}_j} a_{ji}^2 (v_{j,a}^\top z_{ji}(Y))^2\right) \left(\sum_{i \in \mathcal{I}_j} (v_{j,a}^\top z_{ji}(Y))^2\right),
   $$
   giving the first lower bound after multiplying by $\sigma_{j,\min}^2$. For the second, on $\mathcal{S}_j(\delta)$ we have $a_{ji} = w_{ji}/N_j \ge \delta/N_j$, so
   $$
   \sum_{i \in \mathcal{I}_j} a_{ji}^2 (v_{j,a}^\top z_{ji}(Y))^2
   \ge \frac{\delta}{N_j} \sum_{i \in \mathcal{S}_j(\delta)} a_{ji} (v_{j,a}^\top z_{ji}(Y))^2
   = \frac{\delta}{N_j}\left(v_{j,a}^\top \Sigma_j(Y) v_{j,a} - \sum_{i \in \mathcal{I}_j \setminus \mathcal{S}_j(\delta)} a_{ji} (v_{j,a}^\top z_{ji}(Y))^2\right).
   $$
3. Since $G_j(B_k) \succ 0$, Cauchy–Schwarz gives $1 = (e_a^\top G_j(B_k)^{1/2} G_j(B_k)^{-1/2} e_a)^2 \le (e_a^\top G_j(B_k) e_a)(e_a^\top G_j(B_k)^{-1} e_a) = (\Sigma_{j,aa}(B_k) + \tau_j)[G_j(B_k)^{-1}]_{aa}$, and Lemma A gives $\Sigma_{j,aa}(B_k) < h_k^2/\ell_{k,a}$. Next, $G_j(B_k)^{-1}\Sigma_j(B_k)G_j(B_k)^{-1} = G_j(B_k)^{-1} - \tau_j G_j(B_k)^{-2}$. Because $G_j(B_k)^{-2} \preceq \lambda_{\min}(G_j(B_k))^{-1} G_j(B_k)^{-1}$ and $\lambda_{\min}(G_j(B_k)) = \lambda_{\min}(\Sigma_j(B_k)) + \tau_j$,
   $$
   G_j(B_k)^{-1}\Sigma_j(B_k)G_j(B_k)^{-1}
   \succeq \left(1 - \frac{\tau_j}{\lambda_{\min}(\Sigma_j(B_k)) + \tau_j}\right) G_j(B_k)^{-1}
   = \frac{\lambda_{\min}(\Sigma_j(B_k))}{\lambda_{\min}(\Sigma_j(B_k)) + \tau_j} G_j(B_k)^{-1}.
   $$
   Taking the $(a, a)$ diagonal entry and applying the bound on $[G_j(B_k)^{-1}]_{aa}$ completes the proof (note the edge case $\lambda_{\min}(\Sigma_j(B_k)) = 0, \tau_j > 0$ holds trivially as $0 \le v_{j,a}^\top \Sigma_j v_{j,a}$, and $\tau_j = 0, \Sigma_j \succ 0$ has ratio $1$). $\square$

---

### Lemma D (Gaussian Design: Mass-Constraint Coupling, Feasibility Boundary, and Weak-Axis Chebyshev Variance Bound)

Let $X_1, \dots, X_n \stackrel{\text{i.i.d.}}{\sim} N(0, I_d)$ with data centers $c_j = X_j$ ($j \in [J]$), fixed $B_k \in \mathrm{St}(d,m)$ (independent of $X$), $1 = \ell_{k,1} \ge \dots \ge \ell_{k,m} > 0$, $h_k > 0$, $\alpha_k \in [0,1]$, and codebase kernel $K(t) = (1 - t^2)_+$. Let $C_m := \frac{4}{(m+4) 2^m \Gamma(m/2 + 1)}$ and $\kappa_m := \frac{m+4}{(m+2)(m+6)}$. Then:
1. **Exact expected mass & $\alpha_k = 0$ feasibility boundary:**
   $$
   \overline{M}(h_k, \ell_k, \alpha_k)
   := \mathbb{E}\!\left[\frac{1}{J}\sum_{j=1}^J N_j\right]
   = 1 + (n - 1)\, \mathbb{E}\!\left[K\!\left(\sum_{a=1}^m \frac{2 Z_a^2}{h_{k,a}^2} + \frac{2 \alpha_k^2}{h_k^2} W_\perp\right)\right],
   $$
   where $Z_1,\dots,Z_m \stackrel{\text{i.i.d.}}{\sim} N(0,1)$ and $W_\perp \sim \chi^2_{d-m}$ are independent. At $\alpha_k = 0$:
   $$
   C_m \Bigl(\prod_{a=1}^m h_{k,a}\Bigr) \exp\!\left(-\frac{1}{4}\max_{1\le a \le m} h_{k,a}^2\right)
   \le \mathbb{E}\!\left[K\!\left(\sum_{a=1}^m \frac{2 Z_a^2}{h_{k,a}^2}\right)\right]
   \le C_m \prod_{a=1}^m h_{k,a}.
   $$
   Consequently, expected feasibility $\overline{M}(h_k, \ell_k, 0) \ge N_{\mathrm{loc}}$ ($N_{\mathrm{loc}} > 1$) necessarily requires
   $$
   h_k \ge h_{\mathrm{feas}}(\ell_k, N_{\mathrm{loc}})
   := \left(\frac{N_{\mathrm{loc}} - 1}{(n - 1)\, C_m} \prod_{a=1}^m \sqrt{\ell_{k,a}}\right)^{1/m}.
   $$
2. **Exact non-asymptotic Chebyshev bound on weak-axis local variance:**
   Define the mass-weighted population local variance along axis $m$ (for $i \neq j$):
   $$
   \overline{\Sigma}_{mm}^{\mathrm{pop}}(h_k, \ell_k, \alpha_k)
   := \frac{\mathbb{E}_{c_j}[N_j^{\mathrm{pop}} \Sigma_{j,mm}^{\mathrm{pop}}(B_k)]}{\mathbb{E}_{c_j}[N_j^{\mathrm{pop}}]},
   \qquad N_j^{\mathrm{pop}} := \mathbb{E}_X[w(X, c_j) \mid c_j].
   $$
   Then for **all** $h_k > 0$, **all** $\alpha_k \in [0, 1]$, and **all** $1 = \ell_{k,1} \ge \dots \ge \ell_{k,m} > 0$,
   $$
   \overline{\Sigma}_{mm}^{\mathrm{pop}}(h_k, \ell_k, \alpha_k)
   \le \min\!\left(2,\; \kappa_m \frac{h_k^2}{\ell_{k,m}}\right).
   $$
   (At the origin center $c_j = 0$, the exact same proof with $X \sim N(0, I_d)$ gives $\Sigma_{0,mm}^{\mathrm{pop}}(B_k) \le \min(1, \kappa_m h_k^2/\ell_{k,m})$.)
3. **Epanechnikov boundary-weight variance factor:** At $\alpha_k = 0$ in the small-bandwidth limit $h_{k,m} \to 0$,
   $$
   \frac{\mathbb{E}[K(t)^2 \langle b_{k,m}, X - c_j\rangle^2]}{\mathbb{E}[K(t)]\, \mathbb{E}[K(t)\langle b_{k,m}, X - c_j\rangle^2]}
   \longrightarrow \frac{2(m+4)}{m+10} \in \left[\frac{10}{11}, 2\right).
   $$

**Proof.**
1. For $i = j$, $t_{jj} = 0$ so $w_{jj} = K(0) = 1$. For $i \neq j$, $X_i - X_j \sim N(0, 2 I_d)$, so by orthogonal invariance of $N(0, 2 I_d)$, $\langle b_{k,a}, X_i - X_j\rangle = \sqrt{2} Z_a$ ($a \in [m]$) and $\|P_{B_k}^\perp(X_i - X_j)\|_2^2 = 2 W_\perp$ with $Z_a \stackrel{\text{i.i.d.}}{\sim} N(0,1)$ independent of $W_\perp \sim \chi^2_{d-m}$. This gives the exact expectation $\overline{M}$. At $\alpha_k = 0$, substitute $u_a = \sqrt{2} Z_a / h_{k,a}$ ($dZ_a = \frac{h_{k,a}}{\sqrt{2}} du_a$):
   $$
   \mathbb{E}\!\left[K\!\left(\sum_{a=1}^m \frac{2 Z_a^2}{h_{k,a}^2}\right)\right]
   = \frac{\prod_{a=1}^m h_{k,a}}{(4\pi)^{m/2}} \int_{\|u\|_2 \le 1} (1 - \|u\|_2^4) \exp\!\left(-\frac{1}{4}\sum_{a=1}^m h_{k,a}^2 u_a^2\right) du.
   $$
   On $\|u\|_2 \le 1$, $\exp(-\frac{1}{4}\max_a h_{k,a}^2) \le \exp(-\frac{1}{4}\sum_{a=1}^m h_{k,a}^2 u_a^2) \le 1$, and in polar coordinates
   $$
   \int_{\|u\|_2 \le 1} (1 - \|u\|_2^4)\, du
   = \operatorname{Vol}(B_m) \cdot m \int_0^1 (1 - r^4) r^{m-1}\, dr
   = \frac{\pi^{m/2}}{\Gamma(m/2 + 1)} \cdot \frac{4}{m+4}.
   $$
   Dividing by $(4\pi)^{m/2} = 2^m \pi^{m/2}$ yields both bounds with $C_m = \frac{4}{(m+4) 2^m \Gamma(m/2+1)}$. Substituting $\prod_{a=1}^m h_{k,a} = h_k^m / \prod_{a=1}^m \sqrt{\ell_{k,a}}$ into $1 + (n-1) C_m \prod_{a=1}^m h_{k,a} \ge N_{\mathrm{loc}}$ gives $h_k \ge h_{\mathrm{feas}}(\ell_k, N_{\mathrm{loc}})$.
2. By the variance-minimizing property of the mean, $\Sigma_{j,mm}^{\mathrm{pop}}(B_k) \le \mathbb{E}_X[w(X, c_j)\langle b_{k,m}, X - c_j\rangle^2 \mid c_j] / N_j^{\mathrm{pop}}$, hence
   $$
   \overline{\Sigma}_{mm}^{\mathrm{pop}}(h_k, \ell_k, \alpha_k)
   \le \frac{\mathbb{E}[K(t) \Delta_m^2]}{\mathbb{E}[K(t)]}, \qquad \Delta := X - c_j \sim N(0, 2 I_d).
   $$
   First, conditioned on $(\Delta_{-m}, P_{B_k}^\perp \Delta)$, $\Delta_m^2$ is increasing in $|\Delta_m|$ while $K(t)$ is non-increasing in $|\Delta_m|$. By Chebyshev's association inequality, $\mathbb{E}[K(t)\Delta_m^2 \mid \Delta_{-m}, P_{B_k}^\perp \Delta] \le \mathbb{E}[K(t) \mid \Delta_{-m}, P_{B_k}^\perp \Delta] \cdot \mathbb{E}[\Delta_m^2] = 2\, \mathbb{E}[K(t) \mid \Delta_{-m}, P_{B_k}^\perp \Delta]$; taking expectations gives $\mathbb{E}[K(t)\Delta_m^2]/\mathbb{E}[K(t)] \le 2$.
   Second, change variables to $u_a = \langle b_{k,a}, \Delta\rangle / h_{k,a}$ ($a \in [m]$) and $s^2 := \frac{\alpha_k^2}{h_k^2}\|P_{B_k}^\perp \Delta\|_2^2$. Condition on any fixed $s \in [0, 1)$ (on $s \ge 1$, $K(t) = 0$). Let $\mu_s$ be the probability measure on $B_m(\sqrt{1-s^2}) = \{u \in \mathbb{R}^m : \|u\|_2^2 < 1 - s^2\}$ with density proportional to $\bigl(1 - (s^2 + \|u\|_2^2)^2\bigr)\exp(-\frac{1}{4}\sum_{a=1}^m h_{k,a}^2 u_a^2)$.
   - *Step 2a (Coordinate ordering):* For any $q \in \{1,\dots,m-1\}$, since $\ell_{k,q} \ge \ell_{k,m}$ implies $h_{k,m}^2 \ge h_{k,q}^2$, swapping $u_q \leftrightarrow u_m$ yields
     $$
     \mathbb{E}_{\mu_s}[u_q^2 - u_m^2]
     \propto \int_{B_m(\sqrt{1-s^2})} \bigl(1 - (s^2 + \|u\|_2^2)^2\bigr)\frac{u_q^2 - u_m^2}{2}\Bigl(e^{-\frac{1}{4}(h_{k,q}^2 u_q^2 + h_{k,m}^2 u_m^2)} - e^{-\frac{1}{4}(h_{k,m}^2 u_q^2 + h_{k,q}^2 u_m^2)}\Bigr) e^{-\frac{1}{4}\sum_{r \neq q,m} h_{k,r}^2 u_r^2}\, du \ge 0,
     $$
     because whenever $u_q^2 > u_m^2$, $(h_{k,m}^2 - h_{k,q}^2)(u_q^2 - u_m^2) \ge 0$, so the integrand is pointwise nonnegative. Hence $\mathbb{E}_{\mu_s}[u_m^2] \le \mathbb{E}_{\mu_s}[u_q^2]$ for all $q$, so $\mathbb{E}_{\mu_s}[u_m^2] \le \frac{1}{m}\mathbb{E}_{\mu_s}[\|u\|_2^2]$.
   - *Step 2b (Radial Chebyshev bound):* Rescale $u = \sqrt{1 - s^2}\, r \theta$ with $r \in [0, 1]$ and $\theta \in S^{m-1}$. For every fixed $\theta \in S^{m-1}$, the radial weight relative to $r^{m-1}(1 - r^4)\, dr$ is
     $$
     \phi_{s,\theta}(r) := \frac{1 - \bigl(s^2 + (1-s^2)r^2\bigr)^2}{1 - r^4} \cdot \exp\!\left(-\frac{1-s^2}{4} r^2 \sum_{a=1}^m h_{k,a}^2 \theta_a^2\right).
     $$
     Writing $x = r^2 \in [0, 1)$, algebraic factorization gives
     $$
     \frac{1 - (s^2 + (1-s^2)x)^2}{1 - x^2}
     = (1 - s^2)\frac{1 + s^2 + (1-s^2)x}{1 + x}
     = (1 - s^2)\left(1 - s^2 + \frac{2 s^2}{1 + x}\right),
     $$
     which is non-increasing in $x = r^2$ for every $s \in [0, 1)$. The exponential factor is also non-increasing in $r^2$, so $\phi_{s,\theta}(r)$ is non-increasing in $r$, while $r^2$ is increasing in $r$. By Chebyshev's association inequality on $[0,1]$ with base measure $r^{m-1}(1 - r^4)\, dr$,
     $$
     \mathbb{E}_{\mu_s}[\|u\|_2^2 \mid \theta]
     = (1 - s^2)\, \frac{\int_0^1 r^2 \phi_{s,\theta}(r) r^{m-1}(1-r^4)\, dr}{\int_0^1 \phi_{s,\theta}(r) r^{m-1}(1-r^4)\, dr}
     \le (1 - s^2)\, \frac{\int_0^1 r^{m+1}(1-r^4)\, dr}{\int_0^1 r^{m-1}(1-r^4)\, dr}
     = (1 - s^2)\, \frac{m(m+4)}{(m+2)(m+6)}.
     $$
     Integrating over $\theta \in S^{m-1}$ and then over $s \in [0, 1)$ gives $\mathbb{E}[K(t) u_m^2]/\mathbb{E}[K(t)] \le \frac{m+4}{(m+2)(m+6)} = \kappa_m$. Multiplying by $h_{k,m}^2 = h_k^2 / \ell_{k,m}$ proves Part 2.
3. At $\alpha_k = 0$ as $h_{k,m} \to 0$, $\exp(-\frac{1}{4}\sum_a h_{k,a}^2 u_a^2) \to 1$ uniformly on $\|u\|_2 \le 1$, so by radial integration:
   $$
   \frac{\int_0^1 (1-r^4)^2 r^{m+1}\, dr}{\left(\int_0^1 (1-r^4) r^{m-1}\, dr\right)\left(\int_0^1 (1-r^4) r^{m+1}\, dr\right)} \cdot \frac{1}{m} \cdot m
   = \frac{\frac{32}{(m+2)(m+6)(m+10)}}{\frac{4}{m(m+4)} \cdot \frac{4}{(m+2)(m+6)} \cdot m}
   = \frac{2(m+4)}{m+10}. \quad \square
   $$

---

### Lemma E (Exact Grassmannian Noise-Gradient Variance Inflation: The $(1 + 1/\mathrm{SNR}_{j,a}^2)$ Law)

Fix an active center $j \in \mathcal{A}$ with $\tau_j = 0$, $\Sigma_j(B_\star) \succ 0$, locally linear signal ($\rho_{ji} = 0$ on $\mathcal{I}_j$), and Gaussian noise $\varepsilon_{\mathcal{I}_j} \mid X \sim N(0, \sigma^2 I_{k_j})$. Let $F_{\mathrm{WLS}, j}(Y) := N_j \sum_{i \in \mathcal{I}_j} a_{ji} r_{ji}(Y)^2$, and consider a Grassmannian tangent direction $\Delta = u e_a^\top \in T_{B_\star}\mathrm{Gr}(d,m)$ with $u \in S_\star^\perp$, $\|u\|_2 = 1$, and $a \in \{1,\dots,m\}$. Let $H_j := \mathbf{1} a_j^\top + Z_j(B_\star) \Sigma_j(B_\star)^{-1} Z_j(B_\star)^\top \operatorname{diag}(a_j)$ be the local-linear hat matrix and define the linear noise functional
$$
L_{j,u}(\varepsilon) := \sum_{i \in \mathcal{I}_j} a_{ji} \bigl((I - H_j)\varepsilon_{\mathcal{I}_j}\bigr)_i \, u^\top (x_i - \mu_j).
$$
Then, conditioned on $X$:
1. **Exact directional derivative:**
   $$
   D F_{\mathrm{WLS}, j}(B_\star)[u e_a^\top]
   = \underbrace{-2 N_j \gamma_{j,a} L_{j,u}(\varepsilon)}_{T_{j,1}\text{ (linear in }\varepsilon\text{)}}
   \underbrace{- 2 N_j \eta_{j,a}(B_\star) L_{j,u}(\varepsilon)}_{T_{j,2}\text{ (quadratic in }\varepsilon\text{)}}.
   $$
2. **Exact variance inflation:** $\mathrm{Cov}(T_{j,1}, T_{j,2} \mid X) = 0$, and whenever $\gamma_{j,a} \neq 0$ and $\mathrm{Var}(L_{j,u} \mid X) > 0$,
   $$
   \frac{\mathrm{Var}\!\left(D F_{\mathrm{WLS}, j}(B_\star)[u e_a^\top] \mid X\right)}{\mathrm{Var}(T_{j,1} \mid X)}
   = 1 + \frac{1}{\mathrm{SNR}_{j,a}^2(B_\star)} + \frac{\mathrm{Cov}(\eta_{j,a}(B_\star), L_{j,u} \mid X)^2}{\gamma_{j,a}^2\, \mathrm{Var}(L_{j,u} \mid X)}
   \ge 1 + \frac{1}{\mathrm{SNR}_{j,a}^2(B_\star)},
   $$
   with **equality** whenever the weights $a_{ji} = 1/k_j$ are uniform on $\mathcal{I}_j$.
3. **Exact noiseless signal curvature:** In the noiseless case ($\varepsilon = 0$),
   $$
   D^2 F_{\mathrm{WLS}, j}^{\mathrm{sig}}(B_\star)[u e_a^\top, u e_a^\top]
   = 2 N_j \gamma_{j,a}^2\, u^\top \Sigma_{j,\perp \mid Z} u,
   $$
   where $\Sigma_{j,\perp \mid Z} := \sum_{i \in \mathcal{I}_j} a_{ji} \tilde{x}_{ji}^\perp (\tilde{x}_{ji}^\perp)^\top$ and $\tilde{x}_{ji}^\perp := \bigl((I - H_j)(X_{\mathcal{I}_j} - \mathbf{1}\mu_j^\top)\bigr)_i$.

**Proof.**
1. For any smooth curve $Y(t) \in \mathrm{St}(d,m)$ with $Y(0) = B_\star$ and $\dot{Y}(0) = u e_a^\top$, $c_j(Y(t))$ minimizes $c \mapsto \sum_i a_{ji} (\tilde{y}_{ji} - z_{ji}(Y(t))^\top c)^2$. By the envelope theorem, differentiating at $t=0$ holds $c_j(B_\star)$ fixed:
   $$
   D F_{\mathrm{WLS}, j}(B_\star)[u e_a^\top]
   = -2 N_j \sum_{i \in \mathcal{I}_j} a_{ji} r_{ji}(B_\star)\, c_{j,a}(B_\star)\, u^\top (x_i - \mu_j).
   $$
   Since $\rho_{ji} = 0$ and $\tau_j = 0$, $r_j(B_\star) = (I - H_j)\varepsilon_{\mathcal{I}_j}$ and $c_{j,a}(B_\star) = \gamma_{j,a} + \eta_{j,a}(B_\star)$ (Lemma B), giving $T_{j,1} + T_{j,2}$.
2. Conditioned on $X$, $(A, B) := (\eta_{j,a}(B_\star), L_{j,u}(\varepsilon))$ is bivariate zero-mean Gaussian. Hence all third moments vanish ($\mathbb{E}[A B^2 \mid X] = 0$), so $\mathrm{Cov}(T_{j,1}, T_{j,2} \mid X) = 4 N_j^2 \gamma_{j,a} \mathbb{E}[A B^2 \mid X] = 0$. By Isserlis's / Wick's theorem, $\mathrm{Var}(A B \mid X) = \mathrm{Var}(A \mid X)\mathrm{Var}(B \mid X) + \mathrm{Cov}(A, B \mid X)^2$, yielding
   $$
   \mathrm{Var}(T_{j,1} + T_{j,2} \mid X)
   = 4 N_j^2 \Bigl(\gamma_{j,a}^2 \mathrm{Var}(B \mid X) + \mathrm{Var}(A \mid X)\mathrm{Var}(B \mid X) + \mathrm{Cov}(A, B \mid X)^2\Bigr).
   $$
   Dividing by $\mathrm{Var}(T_{j,1} \mid X) = 4 N_j^2 \gamma_{j,a}^2 \mathrm{Var}(B \mid X)$ and substituting $\mathrm{SNR}_{j,a}^2(B_\star) = \gamma_{j,a}^2/\mathrm{Var}(A \mid X)$ gives the identity and lower bound. For uniform weights $a_{ji} = 1/k_j$, $\operatorname{diag}(a_j) H_j = H_j^\top \operatorname{diag}(a_j)$ implies
   $$
   \mathrm{Cov}(A, B \mid X)
   = \sigma^2 e_a^\top \Sigma_j(B_\star)^{-1} Z_j(B_\star)^\top \operatorname{diag}(a_j)^2 (I - H_j) v_u
   = \frac{\sigma^2}{k_j} e_a^\top \Sigma_j(B_\star)^{-1} \underbrace{Z_j(B_\star)^\top \operatorname{diag}(a_j)(I - H_j)}_{= 0} v_u = 0,
   $$
   where $v_u := (X_{\mathcal{I}_j} - \mathbf{1}\mu_j^\top) u$.
3. When $\varepsilon = 0$ and $\rho_{ji} = 0$, $\tilde{y}_{ji} = z_{ji}(B_\star)^\top \gamma_j$. Along $Y(t) = B_\star + t u e_a^\top + O(t^2)$, we have $z_{ji}(B_\star)^\top \gamma_j = z_{ji}(Y(t))^\top \gamma_j - t \gamma_{j,a} u^\top(x_i - \mu_j) + O(t^2)$. Projecting onto the $a_j$-orthogonal complement of $\operatorname{span}(\mathbf{1}, Z_j(Y(t)))$ gives $r_j(Y(t)) = -t \gamma_{j,a} (I - H_j) v_u + O(t^2)$, hence $F_{\mathrm{WLS}, j}^{\mathrm{sig}}(Y(t)) = t^2 N_j \gamma_{j,a}^2 \sum_i a_{ji} ((I - H_j) v_u)_i^2 + O(t^3) = t^2 N_j \gamma_{j,a}^2 (u^\top \Sigma_{j,\perp \mid Z} u) + O(t^3)$, so $D^2 F_{\mathrm{WLS}, j}^{\mathrm{sig}}(B_\star)[u e_a^\top, u e_a^\top] = 2 N_j \gamma_{j,a}^2 u^\top \Sigma_{j,\perp \mid Z} u$. $\square$

*Remark (Extension to $F_{\mathrm{LOO1}}$):* In `LOO1-WLS` (`ADP/engine/common/loo1_wls.py:299-333`), each residual weight $a_{ji}$ is multiplied by $(1 - \tilde{\ell}_{ji})^{-1} \in [1, (1 - \ell_{\max})^{-1}]$, and the leverage-derivative term $v_{ji} = a_{ji} r_{ji}^2 (1 - \tilde{\ell}_{ji})^{-2} \mathbf{1}\{\ell_{ji} < \ell_{\max}\}$ is itself quadratic in $r_{ji}$. Thus the quadratic-noise crossover $\mathrm{SNR}_{j,a}^2 \lesssim 1$ governs `LOO1-WLS` with the same scaling up to the bounded factor $(1 - \ell_{\max})^{-2}$.

---

### Theorem 1 (Exact Phase Boundary for Shared-Scalar Bandwidth Shrinking at Fixed $N_{\mathrm{loc}}$)

Consider $X_1, \dots, X_n \stackrel{\text{i.i.d.}}{\sim} N(0, I_d)$ with data centers $c_j = X_j$, homoskedastic Gaussian noise $\varepsilon_i \stackrel{\text{i.i.d.}}{\sim} N(0, \sigma^2)$, codebase kernel $K(t) = (1 - t^2)_+$, and negligible ridge $\tau_j \to 0$. Suppose $B_k = B_\star$ with anisotropy spectrum $1 = \ell_{k,1} \ge \dots \ge \ell_{k,m} > 0$, average local mass $\frac{1}{J}\sum_{j=1}^J N_j = N_{\mathrm{loc}} > 1$, and weak-axis gradient energy $\lambda_m := \mathbb{E}[(\partial_m g(Z))^2] > 0$.

1. **Feasibility Phase Boundary:** Expected satisfaction of the mass constraint $\overline{M}(h_k, \ell_k, \alpha_k) \ge N_{\mathrm{loc}}$ for some $\alpha_k \in [0, 1]$ requires
   $$
   h_k \ge h_{\mathrm{feas}}(\ell_k, N_{\mathrm{loc}})
   := \left(\frac{N_{\mathrm{loc}} - 1}{(n - 1)\, C_m} \prod_{a=1}^m \sqrt{\ell_{k,a}}\right)^{1/m}.
   $$
2. **Weak-Axis SNR Phase Boundary:** Define the population weak-axis signal-to-noise ratio at uniform center mass $N_j \equiv N_{\mathrm{loc}}$ by $\overline{\mathrm{SNR}}_m^2(h_k, \ell_k, \alpha_k) := \frac{N_{\mathrm{loc}}\, \lambda_m\, \overline{\Sigma}_{mm}^{\mathrm{pop}}(h_k, \ell_k, \alpha_k)}{\sigma^2}$. By Lemma D, for every $\alpha_k \in [0, 1]$ and $h_k > 0$,
   $$
   \overline{\mathrm{SNR}}_m^2(h_k, \ell_k, \alpha_k)
   \le \frac{N_{\mathrm{loc}}\, \lambda_m}{\sigma^2} \min\!\left(2,\; \kappa_m \frac{h_k^2}{\ell_{k,m}}\right).
   $$
   Consequently, whenever $h_k$ is shrunk below the critical threshold
   $$
   h_{\mathrm{crit}, m}(\ell_{k,m})
   := \sqrt{\frac{\ell_{k,m}}{\kappa_m} \cdot \frac{\sigma^2}{N_{\mathrm{loc}}\, \lambda_m}}
   = \sqrt{\frac{(m+2)(m+6)}{m+4} \cdot \frac{\ell_{k,m}\, \sigma^2}{N_{\mathrm{loc}}\, \lambda_m}},
   $$
   we necessarily have $\overline{\mathrm{SNR}}_m^2(h_k, \ell_k, \alpha_k) < 1$ regardless of $\alpha_k \in [0, 1]$. By Lemma E, crossing $h_k < h_{\mathrm{crit}, m}(\ell_{k,m})$ forces the quadratic-noise variance $\mathrm{Var}(T_2)$ in the Grassmannian gradient along $u e_m^\top$ to strictly exceed the linear signal-noise variance $\mathrm{Var}(T_1)$ (inflating gradient variance by at least $1 + \overline{\mathrm{SNR}}_m^{-2} > 2$ and diverging as $O(h_k^{-2})$ as $h_k \downarrow 0$). Furthermore, center-mass heterogeneity across $c_j \sim N(0, I_d)$ strictly worsens average slope variance by Jensen's inequality:
   $$
   \frac{1}{|\mathcal{A}|}\sum_{j \in \mathcal{A}} \frac{1}{N_j} \ge \frac{1}{\frac{1}{|\mathcal{A}|}\sum_{j \in \mathcal{A}} N_j} = \frac{1}{N_{\mathrm{loc}}},
   $$
   raising the effective crossover to $h_{\mathrm{crit}, m}^{\mathrm{eff}} = \sqrt{c_{\mathrm{disp}}}\, h_{\mathrm{crit}, m}$ where $c_{\mathrm{disp}} := N_{\mathrm{loc}} \cdot \frac{1}{|\mathcal{A}|}\sum_{j \in \mathcal{A}} N_j^{-1} \ge 1$.
3. **Anisotropy–Curvature Incompatibility (Localization Paradox):** Under the subcritical spectrum update $\ell_{k,m} = (s_m/s_1)^\beta$ ($\beta \in (0, 1)$), at $B_k \approx B_\star$ we have $\ell_{k,m} \asymp (\lambda_m/\lambda_1)^{\beta/2}$, giving
   $$
   h_{\mathrm{crit}, m} \asymp \sqrt{\frac{(m+2)(m+6)}{m+4}} \cdot \frac{\sigma}{\sqrt{N_{\mathrm{loc}}\, \lambda_m}} \cdot \left(\frac{\lambda_m}{\lambda_1}\right)^{\beta/4}.
   $$
   If a strong nonlinear axis $a = 1$ with curvature $L_{2,1} > 0$ requires $h_k \le h_{\mathrm{bias}, 1}(\epsilon_{\mathrm{bias}})$ to achieve target local-linear bias $\epsilon_{\mathrm{bias}}$ (Lemma B), and
   $$
   h_{\mathrm{bias}, 1}(\epsilon_{\mathrm{bias}}) < h_{\mathrm{crit}, m}(\ell_{k,m}),
   $$
   then **no** shared scalar bandwidth $h_k$ at fixed $N_{\mathrm{loc}}$ and subcritical $\beta \in (0, 1)$ can simultaneously meet the strong-axis bias target and prevent quadratic-noise domination along the weak axis $a = m$. Avoiding this collapse while shrinking $h_k \downarrow 0$ requires decoupling $\ell_{k,m}$ from $(s_m/s_1)^\beta$ so that $\ell_{k,m} = O(h_k^2 \cdot \frac{\kappa_m N_{\mathrm{loc}} \lambda_m}{\sigma^2})$ (equivalently, freezing $h_{k,m} = h_k/\sqrt{\ell_{k,m}} \ge \sqrt{\sigma^2 / (\kappa_m N_{\mathrm{loc}} \lambda_m)}$).

**Proof.**
Part 1 follows directly from Lemma D(1) and monotonicity of $K(t)$ in $\alpha_k \ge 0$ (which implies $\overline{M}(h_k, \ell_k, \alpha_k) \le \overline{M}(h_k, \ell_k, 0)$). Part 2 substitutes Lemma D(2) into $\overline{\mathrm{SNR}}_m^2$: setting $\frac{N_{\mathrm{loc}} \lambda_m}{\sigma^2} \cdot \kappa_m \frac{h_k^2}{\ell_{k,m}} = 1$ gives $h_k = h_{\mathrm{crit}, m}(\ell_{k,m})$, and any $h_k < h_{\mathrm{crit}, m}$ forces $\overline{\mathrm{SNR}}_m^2 < 1$; Lemma E then establishes the $\ge (1 + 1/\mathrm{SNR}^2)$ variance inflation in the Grassmannian gradient, and convexity of $t \mapsto 1/t$ on $(0, \infty)$ gives the Jensen dispersion factor $c_{\mathrm{disp}} \ge 1$. Part 3 combines Part 2 with $\ell_{k,m} \asymp (\lambda_m/\lambda_1)^{\beta/2}$ and Lemma B. $\square$

---

### Quantitative Check on $\mathrm{Add}(25,3)$ (`check_p1.py`)

For $\mathrm{Add}(25,3)$ ($n=1000, d=25, m=3, \sigma=0.3, N_{\mathrm{loc}}=30$, seed 7), $\lambda \approx (0.570, 0.920, 0.0589)$ and $\ell \approx (0.887, 1.000, 0.503)$ at $\beta = 0.5$. Theorem 1 predicts:
- $h_{\mathrm{feas}} = 0.712$ (empirically: $\alpha_k = 0.018$ at $h_k = 0.725$ and infeasible at $h_k = 0.500$, max mass $11.43 < 30$);
- $h_{\mathrm{crit}, 3} = 0.406$ for uniform $N_j = 30$, while tail-center mass dispersion ($c_{\mathrm{disp}} \approx 4$) shifts the empirical quadratic-to-linear ratio $\mathrm{mean}(\mathrm{Var}(\eta_{j,3})) / \lambda_3$ across $1$ right between $h_k = 1.000$ ($0.824 < 1$) and $h_k = 0.725$ ($1.680 > 1$), matching the empirically observed weak-axis collapse on seed 7 (`problem.md:81`).

---

## Potential Weak Points / Assumptions to Check

1. **Center-wise vs. Aggregated Multi-Center Overlap in Lemma E:** Lemma E proves the exact $(1 + 1/\mathrm{SNR}_{j,a}^2)$ variance inflation for a *single* center $j \in \mathcal{A}$ (and hence for disjoint neighborhoods). When $J = n$ overlapping neighborhoods share samples $x_i$, cross-center covariances $\mathrm{Cov}(D F_{\mathrm{WLS}, j}, D F_{\mathrm{WLS}, j'} \mid X)$ are nonzero; proving a rigorous multi-center aggregated bound with kernel overlap (e.g., via U-statistic / $m$-dependent concentration) would strengthen Theorem 1 from per-center to global finite-sample MSE.
2. **Independence of $B_k$ from $X$ in Lemma D:** Lemma D evaluates the Gaussian mass and Chebyshev variance bounds at a *fixed* $B_k$ (e.g. $B_k = B_\star$). When $B_k$ is data-dependent from iteration $k-1$, uniform concentration over $\mathrm{St}(d,m)$ (covering number $O(\epsilon^{-m(d-m)})$) is needed to transfer population bounds to empirical $\Sigma_j(B_k)$ and $N_j$ with high probability.
3. **Exact `LOO1-WLS` vs. `WLS` in Lemma E:** Lemma E is exact for $F_{\mathrm{WLS}}$ ($\tau_j = 0$, no leverage weights); for $F_{\mathrm{LOO1}}$, the leverage weights $(1 - \tilde{\ell}_{ji})^{-1}$ and their derivatives $v_{ji}$ introduce additional $O(\ell_{\max})$ terms that are noted qualitatively rather than expanded with explicit constants.
4. **Finite-Sample Lower Bound on $V_{j,a}$ for Epanechnikov Weights:** Lemma C gives a tight deterministic upper bound $V_{j,a} \le \frac{\sigma_{j,\max}^2}{N_j} [G_j^{-1}]_{aa}$ and a core-weight lower bound, while the exact Epanechnikov factor $\frac{2(m+4)}{m+10}$ in Lemma D(3) is asymptotic as $h_{k,m} \to 0$; a non-asymptotic finite-sample lower bound on $\kappa_j(\delta)$ under $X \sim N(0, I_d)$ via matrix Chernoff/Bernstein concentration on $G_j$ would make the lower bound on $V_{j,a}$ completely non-asymptotic.
