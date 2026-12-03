# Candidate Lemma 1: Finite-Sample Anisotropic Ellipsoid Geometry, 5-Term Slope Decomposition, and Per-Axis Bias–Variance Bounds

## Assumptions and Notation

Let $X = (x_1, \dots, x_n)^\top \in \mathbb{R}^{n \times d}$ be covariates and $y_i = f(x_i) + \varepsilon_i$ with $f(x) = g(B_\star^\top x)$, where $B_\star \in \mathrm{St}(d, m) = \{Y \in \mathbb{R}^{d \times m} : Y^\top Y = I_m\}$ ($1 \le m < d$) and $g \in C^2(\mathbb{R}^m)$.

Fix a radial kernel $K : [0, \infty) \to [0, 1]$ satisfying $K(0) = 1$, $K$ non-increasing, and $K(t) = 0$ for all $t \ge 1$ (e.g., $K(t) = (1 - t^2)_+$). Fix a basis $B_k = [b_{k,1}, \dots, b_{k,m}] \in \mathrm{St}(d, m)$ with projectors $P_{B_k} = B_k B_k^\top$ and $P_{B_k}^\perp = I_d - P_{B_k}$, anisotropy spectrum $1 = \ell_{k,1} \ge \dots \ge \ell_{k,m} > 0$, scalar bandwidth $h_k > 0$, orthogonal weight $\alpha_k \in [0, 1]$, and effective half-axes
$$
h_{k,a} := \frac{h_k}{\sqrt{\ell_{k,a}}} \quad (a \in \{1, \dots, m\}),
\qquad
h_{k,\perp} := \begin{cases} h_k / \alpha_k & \text{if } \alpha_k > 0, \\ +\infty & \text{if } \alpha_k = 0. \end{cases}
$$
For a center $c_j \in \mathbb{R}^d$, define the anisotropic squared Mahalanobis argument and kernel weights
$$
t_{ji} := \sum_{a=1}^m \frac{\langle b_{k,a}, x_i - c_j\rangle^2}{h_{k,a}^2} + \frac{\alpha_k^2}{h_k^2} \|P_{B_k}^\perp (x_i - c_j)\|_2^2,
\qquad
w_{ji} := K(t_{ji}) \in [0, 1].
$$
Assume center $j$ is active: $\mathcal{I}_j := \{i \in \{1, \dots, n\} : w_{ji} > 0\}$ has $k_j := |\mathcal{I}_j| \ge 1$ and $N_j := \sum_{i \in \mathcal{I}_j} w_{ji} > 0$. Define normalized weights $a_{ji} := w_{ji}/N_j > 0$ ($\sum_{i \in \mathcal{I}_j} a_{ji} = 1$), $a_{j,\max} := \max_{i \in \mathcal{I}_j} a_{ji}$, local mean $\mu_j := \sum_{i \in \mathcal{I}_j} a_{ji} x_i$, and local covariance $\Sigma_j := \sum_{i \in \mathcal{I}_j} a_{ji}(x_i - \mu_j)(x_i - \mu_j)^\top$.

For any $Y \in \mathrm{St}(d, m)$ and ridge $\tau_j \ge 0$, define $z_{ji}(Y) := Y^\top(x_i - \mu_j)$, $\Sigma_j(Y) := Y^\top \Sigma_j Y = \sum_{i \in \mathcal{I}_j} a_{ji} z_{ji}(Y) z_{ji}(Y)^\top$, and $G_j(Y) := \Sigma_j(Y) + \tau_j I_m$. Assume $G_j(Y) \succ 0$. Let $\bar{y}_j := \sum_{i \in \mathcal{I}_j} a_{ji} y_i$, $\tilde{y}_{ji} := y_i - \bar{y}_j$, and define the local-linear slope vector
$$
c_j(Y) := G_j(Y)^{-1} \sum_{i \in \mathcal{I}_j} a_{ji} z_{ji}(Y) \tilde{y}_{ji} \in \mathbb{R}^m.
$$
Let $\bar{z}_j^\star := B_\star^\top \mu_j$, $\Delta_{ji}^\star := B_\star^\top(x_i - \mu_j)$, $\gamma_j(Y) := Y^\top B_\star \nabla g(\bar{z}_j^\star)$, and define the integral Taylor remainder
$$
\rho_{ji} := g(B_\star^\top x_i) - g(\bar{z}_j^\star) - \nabla g(\bar{z}_j^\star)^\top \Delta_{ji}^\star
= \int_0^1 (1 - s)\, (\Delta_{ji}^\star)^\top \nabla^2 g(\bar{z}_j^\star + s \Delta_{ji}^\star)\, \Delta_{ji}^\star \, ds.
$$
Write $\|\sin\Theta(Y, B_\star)\|_2 := \|P_Y^\perp B_\star\|_2$ where $P_Y^\perp = I_d - Y Y^\top$, and let $e_a \in \mathbb{R}^m$ be the $a$-th standard basis vector.

For Part 3 only, assume additionally that $(c_j, B_k, \ell_k, h_k, \alpha_k, \tau_j, Y)$ — and hence $\{w_{ji}\}$ and $\mathcal{I}_j$ — are deterministic functions of $X$ (independent of $\varepsilon$ conditional on $X$), and that conditional on $X$, $\mathbb{E}[\varepsilon_i \mid X] = 0$ and $\mathrm{Cov}(\varepsilon_i, \varepsilon_r \mid X) = \sigma_i^2 \delta_{ir}$ with $0 < \sigma_{j,\min}^2 \le \sigma_i^2 \le \sigma_{j,\max}^2$ for all $i \in \mathcal{I}_j$. (Parts 1 and 2 hold pathwise for any fixed realization.)

---

## Statement

1. **Deterministic Ellipsoid Geometry and Effective Sample Size:**
   - (a) $N_j \le n_{\mathrm{eff}, j} := \bigl(\sum_{i \in \mathcal{I}_j} a_{ji}^2\bigr)^{-1} \le k_j$.
   - (b) For every $i \in \mathcal{I}_j$ and $a \in \{1, \dots, m\}$,
     $$
     |\langle b_{k,a}, x_i - c_j\rangle| < h_{k,a}, \qquad
     |z_{ji,a}(B_k)| = |\langle b_{k,a}, x_i - \mu_j\rangle| < 2 h_{k,a},
     $$
     and if $\alpha_k > 0$, $\|P_{B_k}^\perp (x_i - c_j)\|_2 < h_{k,\perp}$ and $\|P_{B_k}^\perp (x_i - \mu_j)\|_2 < 2 h_{k,\perp}$.
   - (c) $\sum_{a=1}^m \frac{\Sigma_{j,aa}(B_k)}{h_{k,a}^2} + \frac{\alpha_k^2}{h_k^2} \operatorname{tr}\!\bigl(P_{B_k}^\perp \Sigma_j\bigr) < 1$. In particular, $\Sigma_{j,aa}(B_k) < h_{k,a}^2 = h_k^2 / \ell_{k,a}$ for every $a \in \{1, \dots, m\}$.

2. **Exact 5-Term Decomposition and Coordinate-Wise Bias Bounds:**
   - (a) For any $Y \in \mathrm{St}(d, m)$ with $G_j(Y) \succ 0$,
     $$
     c_j(Y) = \gamma_j(Y) + b_{j,\mathrm{ridge}} + b_{j,\mathrm{leak}} + b_{j,\mathrm{curv}} + \eta_j(Y),
     $$
     where $g_{j,\perp} := P_Y^\perp B_\star \nabla g(\bar{z}_j^\star)$ and
     $$
     b_{j,\mathrm{ridge}} := -\tau_j G_j(Y)^{-1} \gamma_j(Y), \qquad
     b_{j,\mathrm{leak}} := G_j(Y)^{-1} \sum_{i \in \mathcal{I}_j} a_{ji} z_{ji}(Y)\, g_{j,\perp}^\top (x_i - \mu_j),
     $$
     $$
     b_{j,\mathrm{curv}} := G_j(Y)^{-1} \sum_{i \in \mathcal{I}_j} a_{ji} z_{ji}(Y)\, \rho_{ji}, \qquad
     \eta_j(Y) := G_j(Y)^{-1} \sum_{i \in \mathcal{I}_j} a_{ji} z_{ji}(Y)\, \varepsilon_i.
     $$
   - (b) For every axis $a \in \{1, \dots, m\}$ with $v_{j,a} := G_j(Y)^{-1} e_a$:
     - *Ridge bias:* $|b_{j,\mathrm{ridge}, a}| \le \tau_j \sqrt{[G_j(Y)^{-1}]_{aa}}\, \|G_j(Y)^{-1/2} \gamma_j(Y)\|_2 \le \frac{\tau_j}{\lambda_{\min}(G_j(Y))} \|\gamma_j(Y)\|_2$.
     - *Misalignment leakage bias:*
       $$
       |b_{j,\mathrm{leak}, a}| \le \sqrt{[G_j(Y)^{-1}]_{aa}}\, \sqrt{g_{j,\perp}^\top \Sigma_j g_{j,\perp}}.
       $$
       In particular, for $Y = B_k$ and $\alpha_k > 0$, $g_{j,\perp}^\top \Sigma_j g_{j,\perp} \le \|g_{j,\perp}\|_2^2 h_{k,\perp}^2 \le \|\sin\Theta(B_k, B_\star)\|_2^2 \|\nabla g(\bar{z}_j^\star)\|_2^2\, h_{k,\perp}^2$.
     - *Local-linear curvature bias:*
       $$
       |b_{j,\mathrm{curv}, a}| \le \sqrt{v_{j,a}^\top \Sigma_j(Y) v_{j,a}} \sqrt{\sum_{i \in \mathcal{I}_j} a_{ji} \rho_{ji}^2}
       \le \sqrt{[G_j(Y)^{-1}]_{aa}} \sqrt{\sum_{i \in \mathcal{I}_j} a_{ji} \rho_{ji}^2}.
       $$
       When $Y = B_k = B_\star$:
       - If $\|\nabla^2 g(z)\|_2 \le L_2$ on $\mathrm{conv}\{B_\star^\top x_i : i \in \mathcal{I}_j\}$ ($L_2 \ge 0$), then
         $$
         |b_{j,\mathrm{curv}, a}| \le L_2 \sqrt{[G_j(B_k)^{-1}]_{aa}} \sum_{q=1}^m h_{k,q} \sqrt{\Sigma_{j,qq}(B_k)}
         \le L_2 \sqrt{[G_j(B_k)^{-1}]_{aa}} \sum_{q=1}^m h_{k,q}^2.
         $$
       - If $g(z) = \sum_{q=1}^m g_q(z_q)$ is additive with $\sup_{z_q \in \mathrm{conv}\{b_{\star,q}^\top x_i : i \in \mathcal{I}_j\}} |g_q''(z_q)| \le L_{2,q}$ ($L_{2,q} \ge 0$), then
         $$
         |b_{j,\mathrm{curv}, a}| \le \sqrt{[G_j(B_k)^{-1}]_{aa}} \sum_{q=1}^m L_{2,q}\, h_{k,q}\, \sqrt{\Sigma_{j,qq}(B_k)}
         \le \sqrt{[G_j(B_k)^{-1}]_{aa}} \sum_{q=1}^m L_{2,q}\, h_{k,q}^2.
         $$

3. **Finite-Sample Conditional Slope Variance and Gram-Inverse Bounds:**
   Under the additional conditional-noise assumptions above, define $V_{j,a}(Y) := \mathrm{Var}(c_{j,a}(Y) \mid X)$ and $\mathrm{SNR}_{j,a}^2(Y) := \gamma_{j,a}(Y)^2 / V_{j,a}(Y)$ (whenever $V_{j,a}(Y) > 0$). Then:
   - (a) *Exact variance and upper bound:*
     $$
     V_{j,a}(Y) = \sum_{i \in \mathcal{I}_j} a_{ji}^2 \sigma_i^2 (v_{j,a}^\top z_{ji}(Y))^2
     \le \sigma_{j,\max}^2\, a_{j,\max}\, v_{j,a}^\top \Sigma_j(Y) v_{j,a}
     \le \frac{\sigma_{j,\max}^2}{N_j} [G_j(Y)^{-1}]_{aa}.
     $$
   - (b) *Deterministic lower bounds on variance:*
     - Whenever $v_{j,a}^\top \Sigma_j(Y) v_{j,a} > 0$ (equivalently $\sum_{i \in \mathcal{I}_j} (v_{j,a}^\top z_{ji}(Y))^2 > 0$),
       $$
       V_{j,a}(Y) \ge \sigma_{j,\min}^2 \frac{(v_{j,a}^\top \Sigma_j(Y) v_{j,a})^2}{\sum_{i \in \mathcal{I}_j} (v_{j,a}^\top z_{ji}(Y))^2}.
       $$
     - For any $\delta \in (0, 1)$, letting $\mathcal{S}_j(\delta) := \{i \in \mathcal{I}_j : w_{ji} \ge \delta\}$,
       $$
       V_{j,a}(Y) \ge \frac{\sigma_{j,\min}^2\, \delta}{N_j} \left(v_{j,a}^\top \Sigma_j(Y) v_{j,a} - \sum_{i \in \mathcal{I}_j \setminus \mathcal{S}_j(\delta)} a_{ji} (v_{j,a}^\top z_{ji}(Y))^2\right).
       $$
   - (c) *Deterministic Gram-inverse lower bounds at $Y = B_k$:*
     $$
     [G_j(B_k)^{-1}]_{aa} \ge \frac{1}{\Sigma_{j,aa}(B_k) + \tau_j} > \frac{\ell_{k,a}}{h_k^2 + \tau_j \ell_{k,a}},
     $$
     and
     $$
     v_{j,a}^\top \Sigma_j(B_k) v_{j,a}
     \ge \frac{\lambda_{\min}(\Sigma_j(B_k))}{\lambda_{\min}(\Sigma_j(B_k)) + \tau_j} \cdot \frac{1}{\Sigma_{j,aa}(B_k) + \tau_j}
     \ge \frac{\lambda_{\min}(\Sigma_j(B_k))}{\lambda_{\min}(\Sigma_j(B_k)) + \tau_j} \cdot \frac{\ell_{k,a}}{h_k^2 + \tau_j \ell_{k,a}},
     $$
     where when $\tau_j = 0$, $G_j(B_k) = \Sigma_j(B_k) \succ 0$ implies $\lambda_{\min}(\Sigma_j(B_k)) > 0$ and the ratio equals $1$.

---

## Proof

**Part 1.**
- (a) Since $0 < w_{ji} \le 1$ on $\mathcal{I}_j$, we have $w_{ji}^2 \le w_{ji}$, so $\sum_{i \in \mathcal{I}_j} w_{ji}^2 \le \sum_{i \in \mathcal{I}_j} w_{ji} = N_j$. Dividing by $N_j^2$ gives $\sum_{i \in \mathcal{I}_j} a_{ji}^2 \le 1/N_j$, hence $n_{\mathrm{eff}, j} \ge N_j$. By Cauchy–Schwarz, $1 = (\sum_{i \in \mathcal{I}_j} a_{ji})^2 \le k_j \sum_{i \in \mathcal{I}_j} a_{ji}^2$, giving $n_{\mathrm{eff}, j} \le k_j$.
- (b) For every $i \in \mathcal{I}_j$, $w_{ji} = K(t_{ji}) > 0$ implies $t_{ji} < 1$ because $K(t) = 0$ for $t \ge 1$. Since every summand in $t_{ji}$ is nonnegative, $\langle b_{k,a}, x_i - c_j\rangle^2 / h_{k,a}^2 \le t_{ji} < 1$ and (when $\alpha_k > 0$) $\|P_{B_k}^\perp(x_i - c_j)\|_2^2 / h_{k,\perp}^2 \le t_{ji} < 1$, proving the bounds centered at $c_j$. Because $\mu_j = \sum_{i \in \mathcal{I}_j} a_{ji} x_i$ is a convex combination of $\{x_i : i \in \mathcal{I}_j\}$, $|\langle b_{k,a}, \mu_j - c_j\rangle| \le \sum_{i \in \mathcal{I}_j} a_{ji} |\langle b_{k,a}, x_i - c_j\rangle| < h_{k,a}$, and similarly $\|P_{B_k}^\perp(\mu_j - c_j)\|_2 < h_{k,\perp}$ when $\alpha_k > 0$. By the triangle inequality, $|z_{ji,a}(B_k)| \le |\langle b_{k,a}, x_i - c_j\rangle| + |\langle b_{k,a}, \mu_j - c_j\rangle| < 2 h_{k,a}$ and $\|P_{B_k}^\perp(x_i - \mu_j)\|_2 < 2 h_{k,\perp}$.
- (c) For any vector sequence $\{u_i\}_{i \in \mathcal{I}_j}$ with $\bar{u} = \sum_{i \in \mathcal{I}_j} a_{ji} u_i$, $\sum_{i \in \mathcal{I}_j} a_{ji}\|u_i - \bar{u}\|_2^2 = \sum_{i \in \mathcal{I}_j} a_{ji}\|u_i\|_2^2 - \|\bar{u}\|_2^2 \le \sum_{i \in \mathcal{I}_j} a_{ji}\|u_i\|_2^2$. Applying this to $u_i = \langle b_{k,a}, x_i - c_j\rangle$ ($a \in \{1, \dots, m\}$) and $u_i = P_{B_k}^\perp(x_i - c_j)$ gives
  $$
  \sum_{a=1}^m \frac{\Sigma_{j,aa}(B_k)}{h_{k,a}^2} + \frac{\alpha_k^2}{h_k^2}\operatorname{tr}(P_{B_k}^\perp \Sigma_j)
  \le \sum_{i \in \mathcal{I}_j} a_{ji} t_{ji}
  < \sum_{i \in \mathcal{I}_j} a_{ji} = 1,
  $$
  since $t_{ji} < 1$ for every $i \in \mathcal{I}_j$ and $\sum_{i \in \mathcal{I}_j} a_{ji} = 1$. As every term on the left is nonnegative, $\Sigma_{j,aa}(B_k) < h_{k,a}^2$ follows.

**Part 2.**
- (a) Since $\sum_{i \in \mathcal{I}_j} a_{ji} z_{ji}(Y) = Y^\top \sum_{i \in \mathcal{I}_j} a_{ji}(x_i - \mu_j) = 0$, any constant independent of $i$ drops out of $\sum_{i \in \mathcal{I}_j} a_{ji} z_{ji}(Y) \tilde{y}_{ji}$; in particular, writing $\bar{f}_j := \sum_{i \in \mathcal{I}_j} a_{ji} g(B_\star^\top x_i)$ and $\bar{\varepsilon}_j := \sum_{i \in \mathcal{I}_j} a_{ji} \varepsilon_i$, the constant $g(\bar{z}_j^\star) - \bar{f}_j - \bar{\varepsilon}_j$ cancels. Substituting $g(B_\star^\top x_i) = g(\bar{z}_j^\star) + \nabla g(\bar{z}_j^\star)^\top \Delta_{ji}^\star + \rho_{ji}$ and decomposing $I_d = P_Y + P_Y^\perp$ so that $\Delta_{ji}^\star = B_\star^\top Y z_{ji}(Y) + B_\star^\top P_Y^\perp(x_i - \mu_j)$ gives
  $$
  \sum_{i \in \mathcal{I}_j} a_{ji} z_{ji}(Y) \tilde{y}_{ji}
  = \Sigma_j(Y) \gamma_j(Y) + \sum_{i \in \mathcal{I}_j} a_{ji} z_{ji}(Y)\bigl(g_{j,\perp}^\top(x_i - \mu_j) + \rho_{ji} + \varepsilon_i\bigr).
  $$
  Left-multiplying by $G_j(Y)^{-1}$ and using $G_j(Y)^{-1} \Sigma_j(Y) = I_m - \tau_j G_j(Y)^{-1}$ yields the 5-term decomposition.
- (b) For $b_{j,\mathrm{ridge}, a} = -\tau_j e_a^\top G_j(Y)^{-1} \gamma_j(Y)$, Cauchy–Schwarz in the $G_j(Y)^{-1}$ inner product gives
  $$
  |b_{j,\mathrm{ridge}, a}|
  \le \tau_j \sqrt{e_a^\top G_j(Y)^{-1} e_a} \sqrt{\gamma_j(Y)^\top G_j(Y)^{-1} \gamma_j(Y)}
  = \tau_j \sqrt{[G_j(Y)^{-1}]_{aa}}\, \|G_j(Y)^{-1/2} \gamma_j(Y)\|_2,
  $$
  and $\|G_j(Y)^{-1}\|_2 = \lambda_{\min}(G_j(Y))^{-1}$ yields $\le \frac{\tau_j}{\lambda_{\min}(G_j(Y))} \|\gamma_j(Y)\|_2$.

  Next, for any scalar sequence $\{u_i\}_{i \in \mathcal{I}_j}$, Cauchy–Schwarz under probability weights $\{a_{ji}\}$ gives
  $$
  \left|\sum_{i \in \mathcal{I}_j} a_{ji} (v_{j,a}^\top z_{ji}(Y)) u_i\right|
  \le \sqrt{\sum_{i \in \mathcal{I}_j} a_{ji} (v_{j,a}^\top z_{ji}(Y))^2} \sqrt{\sum_{i \in \mathcal{I}_j} a_{ji} u_i^2}
  = \sqrt{v_{j,a}^\top \Sigma_j(Y) v_{j,a}} \sqrt{\sum_{i \in \mathcal{I}_j} a_{ji} u_i^2}.
  $$
  Since $0 \preceq \Sigma_j(Y) \preceq G_j(Y)$, we have $v_{j,a}^\top \Sigma_j(Y) v_{j,a} \le v_{j,a}^\top G_j(Y) v_{j,a} = [G_j(Y)^{-1}]_{aa}$.
  - Taking $u_i = g_{j,\perp}^\top(x_i - \mu_j)$ yields $\sum_{i \in \mathcal{I}_j} a_{ji} u_i^2 = g_{j,\perp}^\top \Sigma_j g_{j,\perp}$, proving the leakage bound. For $Y = B_k$ and $\alpha_k > 0$, $g_{j,\perp} \in \mathrm{ran}(P_{B_k}^\perp)$, so
    $$
    g_{j,\perp}^\top \Sigma_j g_{j,\perp}
    = g_{j,\perp}^\top (P_{B_k}^\perp \Sigma_j P_{B_k}^\perp) g_{j,\perp}
    \le \|g_{j,\perp}\|_2^2 \operatorname{tr}(P_{B_k}^\perp \Sigma_j)
    \le \|g_{j,\perp}\|_2^2 h_{k,\perp}^2
    $$
    by Part 1(c), and $\|g_{j,\perp}\|_2 = \|P_{B_k}^\perp B_\star \nabla g(\bar{z}_j^\star)\|_2 \le \|P_{B_k}^\perp B_\star\|_2 \|\nabla g(\bar{z}_j^\star)\|_2 = \|\sin\Theta(B_k, B_\star)\|_2 \|\nabla g(\bar{z}_j^\star)\|_2$.
  - Taking $u_i = \rho_{ji}$ gives the general curvature bound. When $Y = B_k = B_\star$, we have $\Delta_{ji}^\star = z_{ji}(B_k)$. In the additive case, $|\rho_{ji}| \le \frac{1}{2}\sum_{q=1}^m L_{2,q} z_{ji,q}(B_k)^2$, so by Minkowski's inequality in $L^2(a_j)$ and Part 1(b) ($|z_{ji,q}(B_k)| < 2 h_{k,q} \implies z_{ji,q}(B_k)^4 \le 4 h_{k,q}^2 z_{ji,q}(B_k)^2$),
    $$
    \sqrt{\sum_{i \in \mathcal{I}_j} a_{ji} \rho_{ji}^2}
    \le \frac{1}{2} \sum_{q=1}^m L_{2,q} \sqrt{\sum_{i \in \mathcal{I}_j} a_{ji} z_{ji,q}(B_k)^4}
    \le \sum_{q=1}^m L_{2,q}\, h_{k,q} \sqrt{\Sigma_{j,qq}(B_k)}
    \le \sum_{q=1}^m L_{2,q}\, h_{k,q}^2,
    $$
    using Part 1(c) ($\Sigma_{j,qq}(B_k) < h_{k,q}^2$). The general $L_2$ case follows identically from $|\rho_{ji}| \le \frac{L_2}{2}\|z_{ji}(B_k)\|_2^2 = \frac{L_2}{2}\sum_{q=1}^m z_{ji,q}(B_k)^2$.

**Part 3.**
- (a) By Part 2(a), $c_{j,a}(Y) - \mathbb{E}[c_{j,a}(Y) \mid X] = \eta_{j,a}(Y) = \sum_{i \in \mathcal{I}_j} a_{ji} (v_{j,a}^\top z_{ji}(Y)) \varepsilon_i$ (as weights and $z_{ji}(Y)$ are deterministic given $X$). By conditional uncorrelatedness of $\{\varepsilon_i\}$,
  $$
  V_{j,a}(Y) = \sum_{i \in \mathcal{I}_j} a_{ji}^2 \sigma_i^2 (v_{j,a}^\top z_{ji}(Y))^2
  \le \sigma_{j,\max}^2 a_{j,\max} \sum_{i \in \mathcal{I}_j} a_{ji} (v_{j,a}^\top z_{ji}(Y))^2
  = \sigma_{j,\max}^2 a_{j,\max} (v_{j,a}^\top \Sigma_j(Y) v_{j,a}).
  $$
  Since $w_{ji} \le 1$, $a_{j,\max} = \max_i w_{ji}/N_j \le 1/N_j$, and $v_{j,a}^\top \Sigma_j(Y) v_{j,a} \le [G_j(Y)^{-1}]_{aa}$, giving the upper bound.
- (b) Whenever $v_{j,a}^\top \Sigma_j(Y) v_{j,a} > 0$, Cauchy–Schwarz on $\mathcal{I}_j$ yields
  $$
  \bigl(v_{j,a}^\top \Sigma_j(Y) v_{j,a}\bigr)^2
  = \left(\sum_{i \in \mathcal{I}_j} \bigl(a_{ji} |v_{j,a}^\top z_{ji}(Y)|\bigr) \cdot |v_{j,a}^\top z_{ji}(Y)|\right)^2
  \le \left(\sum_{i \in \mathcal{I}_j} a_{ji}^2 (v_{j,a}^\top z_{ji}(Y))^2\right)\left(\sum_{i \in \mathcal{I}_j} (v_{j,a}^\top z_{ji}(Y))^2\right),
  $$
  where the second factor on the right is $> 0$ because $\sum_{i \in \mathcal{I}_j} a_{ji}(v_{j,a}^\top z_{ji}(Y))^2 = v_{j,a}^\top \Sigma_j(Y) v_{j,a} > 0$. Multiplying by $\sigma_{j,\min}^2$ gives the first lower bound. For the second, on $\mathcal{S}_j(\delta)$ we have $a_{ji} = w_{ji}/N_j \ge \delta/N_j$, so
  $$
  V_{j,a}(Y)
  \ge \sigma_{j,\min}^2 \sum_{i \in \mathcal{S}_j(\delta)} a_{ji}^2 (v_{j,a}^\top z_{ji}(Y))^2
  \ge \frac{\sigma_{j,\min}^2 \delta}{N_j} \left(v_{j,a}^\top \Sigma_j(Y) v_{j,a} - \sum_{i \in \mathcal{I}_j \setminus \mathcal{S}_j(\delta)} a_{ji} (v_{j,a}^\top z_{ji}(Y))^2\right).
  $$
- (c) Since $G_j(B_k) \succ 0$, Cauchy–Schwarz gives
  $$
  1 = \bigl(e_a^\top G_j(B_k)^{1/2} G_j(B_k)^{-1/2} e_a\bigr)^2 \le \bigl(e_a^\top G_j(B_k) e_a\bigr)\bigl(e_a^\top G_j(B_k)^{-1} e_a\bigr) = (\Sigma_{j,aa}(B_k) + \tau_j)[G_j(B_k)^{-1}]_{aa}.
  $$
  Because $G_j(B_k) \succ 0$, $\Sigma_{j,aa}(B_k) + \tau_j > 0$, and by Part 1(c), $\Sigma_{j,aa}(B_k) + \tau_j < h_k^2/\ell_{k,a} + \tau_j$, giving $[G_j(B_k)^{-1}]_{aa} \ge (\Sigma_{j,aa}(B_k)+\tau_j)^{-1} > \ell_{k,a}/(h_k^2 + \tau_j \ell_{k,a})$. Finally, if $\tau_j = 0$, then $G_j(B_k) = \Sigma_j(B_k) \succ 0$ and $v_{j,a}^\top \Sigma_j(B_k) v_{j,a} = [G_j(B_k)^{-1}]_{aa}$, matching the bound with ratio $1$. If $\tau_j > 0$, write $G_j(B_k)^{-1} \Sigma_j(B_k) G_j(B_k)^{-1} = G_j(B_k)^{-1} - \tau_j G_j(B_k)^{-2}$. Since $G_j(B_k)^{-2} \preceq \lambda_{\min}(G_j(B_k))^{-1} G_j(B_k)^{-1}$ and $\lambda_{\min}(G_j(B_k)) = \lambda_{\min}(\Sigma_j(B_k)) + \tau_j > 0$,
  $$
  G_j(B_k)^{-1} \Sigma_j(B_k) G_j(B_k)^{-1}
  \succeq \left(1 - \frac{\tau_j}{\lambda_{\min}(\Sigma_j(B_k)) + \tau_j}\right) G_j(B_k)^{-1}
  = \frac{\lambda_{\min}(\Sigma_j(B_k))}{\lambda_{\min}(\Sigma_j(B_k)) + \tau_j} G_j(B_k)^{-1}.
  $$
  Taking the $(a, a)$ diagonal entry and applying the bound on $[G_j(B_k)^{-1}]_{aa}$ (noting equality $0 \ge 0$ when $\lambda_{\min}(\Sigma_j(B_k)) = 0$) completes the proof. $\square$
