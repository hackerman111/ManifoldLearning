# Isolated Lemma Re-Verification: `lemma_cand_1.md`

**VERDICT: PASS**

## Summary
`lemma_cand_1.md` is completely self-contained, consistent with `problem.md` notation, and mathematically valid in every part. All algebraic identities, constants, strict/non-strict inequalities, and edge cases were verified analytically and corroborated with a 100-trial randomized/extremal numerical test suite (covering $k_j=1$, $\tau_j=0$, $\tau_j>0$, singular $\Sigma_j$, $\alpha_k=0$, $Y=B_k=B_\star$ vs. misaligned bases, additive and non-additive $g$, and heteroscedastic noise).

## Line-by-Line Audit

1. **Assumptions & Notation (L5–L32):**
   - Matches `problem.md` (`St(d,m)`, $1 \le m < d$, $g \in C^2(\mathbb{R}^m)$, anisotropic squared Mahalanobis argument $t_{ji} = (x_i - c_j)^\top A_k (x_i - c_j)$, normalized weights $a_{ji} = w_{ji}/N_j$, local-linear estimator $c_j(Y)$).
   - Integral Taylor remainder identity (L27–L28) holds by integration by parts for $g \in C^2(\mathbb{R}^m)$.
   - Separation of pathwise assumptions (Parts 1–2) from conditional-noise measurability assumptions (Part 3, L32) is clean and explicit.

2. **Part 1 — Deterministic Ellipsoid Geometry and Effective Sample Size (L38–L46, Proof L119–L128):**
   - **1(a):** $0 < w_{ji} \le 1 \implies w_{ji}^2 \le w_{ji} \implies \sum a_{ji}^2 \le 1/N_j \implies N_j \le n_{\mathrm{eff},j}$; Cauchy–Schwarz gives $n_{\mathrm{eff},j} \le k_j$. Holds down to $k_j = 1$.
   - **1(b):** $w_{ji} = K(t_{ji}) > 0$ with $K(t)=0$ for $t \ge 1$ forces strict $t_{ji} < 1$, giving strict componentwise bounds around $c_j$; convexity of $\mu_j = \sum a_{ji} x_i$ over non-empty $\mathcal{I}_j$ preserves strictness, and triangle inequality gives the strict $2 h_{k,a}$ and $2 h_{k,\perp}$ bounds.
   - **1(c):** Centering reduces second moments ($\sum a_{ji}\|u_i-\bar{u}\|_2^2 \le \sum a_{ji}\|u_i\|_2^2$), and $\operatorname{tr}(P_{B_k}^\perp \Sigma_j) = \sum a_{ji}\|P_{B_k}^\perp(x_i-\mu_j)\|_2^2$ since $P_{B_k}^\perp$ is an orthogonal projector. Summing gives LHS $\le \sum a_{ji} t_{ji} < 1$, and nonnegativity yields $\Sigma_{j,aa}(B_k) < h_{k,a}^2 = h_k^2/\ell_{k,a}$. Valid for $\alpha_k = 0$ as well.

3. **Part 2 — Exact 5-Term Decomposition and Coordinate-Wise Bias Bounds (L48–L84, Proof L130–L167):**
   - **2(a):** $\sum a_{ji} z_{ji}(Y) = 0$ annihilates all $i$-independent constants ($g(\bar{z}_j^\star) - \bar{f}_j - \bar{\varepsilon}_j$). Splitting $I_d = P_Y + P_Y^\perp$ and left-multiplying by $G_j(Y)^{-1}$ with $G_j(Y)^{-1}\Sigma_j(Y) = I_m - \tau_j G_j(Y)^{-1}$ yields the exact 5-term decomposition.
   - **2(b) Ridge bias:** Cauchy–Schwarz in the $G_j(Y)^{-1}$ inner product ($G_j(Y) \succ 0$) and $\|G_j(Y)^{-1}\|_2 = \lambda_{\min}(G_j(Y))^{-1}$ give both bounds (including $\tau_j = 0$).
   - **2(b) Leakage bias:** Probability-weighted Cauchy–Schwarz plus $0 \preceq \Sigma_j(Y) \preceq G_j(Y) \implies v_{j,a}^\top \Sigma_j(Y) v_{j,a} \le [G_j(Y)^{-1}]_{aa}$ gives the general bound. For $Y = B_k$ and $\alpha_k > 0$, $g_{j,\perp} \in \mathrm{ran}(P_{B_k}^\perp)$ and Part 1(c) give $g_{j,\perp}^\top \Sigma_j g_{j,\perp} \le \|g_{j,\perp}\|_2^2 \operatorname{tr}(P_{B_k}^\perp \Sigma_j) \le \|g_{j,\perp}\|_2^2 h_{k,\perp}^2 \le \|\sin\Theta(B_k, B_\star)\|_2^2 \|\nabla g(\bar{z}_j^\star)\|_2^2 h_{k,\perp}^2$.
   - **2(b) Curvature bias:** Convexity ensures $\bar{z}_j^\star + s\Delta_{ji}^\star \in \mathrm{conv}\{B_\star^\top x_r : r \in \mathcal{I}_j\}$ for all $s \in [0,1]$. When $Y = B_k = B_\star$, $\Delta_{ji}^\star = z_{ji}(B_k)$; Minkowski's inequality in $L^2(a_j)$ with $|z_{ji,q}(B_k)| < 2 h_{k,q}$ (cancelling the $1/2$ from $\int_0^1 (1-s)\,ds$) and $\Sigma_{j,qq}(B_k) < h_{k,q}^2$ verify both the general $L_2$ and additive $L_{2,q}$ bounds.

4. **Part 3 — Conditional Slope Variance and Gram-Inverse Bounds (L86–L113, Proof L169–L199):**
   - **3(a):** Conditional measurability of weights/design/ridge/basis given $X$ and conditional uncorrelatedness of $\varepsilon$ give the exact variance $V_{j,a}(Y)$; bounding $\sigma_i^2 \le \sigma_{j,\max}^2$, $a_{ji} \le a_{j,\max} \le 1/N_j$, and $v_{j,a}^\top \Sigma_j(Y) v_{j,a} \le [G_j(Y)^{-1}]_{aa}$ gives both upper bounds.
   - **3(b):** Equivalence of $v_{j,a}^\top \Sigma_j(Y) v_{j,a} > 0$ and $\sum_{i \in \mathcal{I}_j}(v_{j,a}^\top z_{ji}(Y))^2 > 0$ holds because $a_{ji} > 0$ on $\mathcal{I}_j$; Cauchy–Schwarz gives the first lower bound. For any $\delta \in (0,1)$, restricting to $\mathcal{S}_j(\delta)$ where $a_{ji} \ge \delta/N_j$ gives the second lower bound (trivially $V_{j,a}(Y) \ge 0$ if $\mathcal{S}_j(\delta) = \emptyset$).
   - **3(c):** Applying Cauchy–Schwarz to $1 = (e_a^\top G_j(B_k)^{1/2} G_j(B_k)^{-1/2} e_a)^2$ and strict $\Sigma_{j,aa}(B_k) < h_k^2/\ell_{k,a}$ from Part 1(c) gives $[G_j(B_k)^{-1}]_{aa} \ge (\Sigma_{j,aa}(B_k)+\tau_j)^{-1} > \ell_{k,a}/(h_k^2 + \tau_j \ell_{k,a})$. For $v_{j,a}^\top \Sigma_j(B_k) v_{j,a}$, the $\tau_j=0$ case holds with ratio $1$; for $\tau_j > 0$, $G_j(B_k)^{-2} \preceq \lambda_{\min}(G_j(B_k))^{-1} G_j(B_k)^{-1}$ yields $G_j(B_k)^{-1}\Sigma_j(B_k)G_j(B_k)^{-1} \succeq \frac{\lambda_{\min}(\Sigma_j(B_k))}{\lambda_{\min}(\Sigma_j(B_k))+\tau_j} G_j(B_k)^{-1}$, and the final $\ge$ properly handles $\lambda_{\min}(\Sigma_j(B_k)) = 0$.

## Minor Non-Blocking Notes
- $\mathrm{SNR}_{j,a}^2(Y)$ is defined in Part 3 (L87) for downstream reference without being bounded inside this lemma; this is harmless.
