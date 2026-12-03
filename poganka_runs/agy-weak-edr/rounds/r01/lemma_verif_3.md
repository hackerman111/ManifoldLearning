# Isolated Lemma Re-Verification: Candidate Lemma 3

**VERDICT: PASS**

## Summary
Candidate Lemma 3 (`lemma_cand_3.md`) is completely self-contained, consistent with the notation of `problem.md`, and mathematically sound in all three parts. All assumptions, edge cases, algebraic steps, and constants were checked analytically and verified numerically via Python (finite differences on $\mathrm{St}(d,m)$, exact covariance identities, and Monte Carlo variance checks for both uniform and non-uniform weights).

---

## Line-by-Line Verification

### Assumptions & Notation (L5–L18)
- **Self-containment & notation:** All objects ($X_{\mathcal{I}_j}$, $w_{ji} > 0$, $N_j > 0$, $a_j$, $\mu_j$, $Z_j(Y)$, $\Sigma_j(Y) = Y^\top \Sigma_j Y$, $H_j$, $\eta_{j,a}(B_\star)$, $V_{j,a}(B_\star)$, $\mathrm{SNR}_{j,a}^2(B_\star)$, $v_u$, $L_{j,u}(\varepsilon)$) are explicitly defined. The local objective $F_{\mathrm{WLS}, j}(Y)$ matches the $\tau_j = 0$ WLS objective (without LOO1 denominator), and $u e_a^\top \in T_{B_\star}\mathrm{St}(d, m)$ since $B_\star^\top(u e_a^\top) = 0$.
- **Well-posedness & edge cases:** Since $a_j^\top Z_j(B_\star) = 0$, $\operatorname{rank}(Z_j(B_\star)) \le k_j - 1$, so $\Sigma_j(B_\star) \succ 0$ automatically implies $k_j \ge m + 1 \ge 2$ and guarantees $c_j(Y)$ is the unique minimizer in a neighborhood of $B_\star$. Because $a_{ji} > 0$ and $\sigma > 0$, $V_{j,a}(B_\star) > 0$ is automatic, and Part 2 explicitly imposes $\gamma_{j,a} \neq 0$, $V_{j,a}(B_\star) > 0$, and $\mathrm{Var}(L_{j,u}(\varepsilon) \mid X) > 0$ before dividing.

### Part 1: Exact Directional Derivative (L26–L31, L53–L65)
- **Envelope theorem (L54–L58):** Since $\Sigma_j(Y(t)) \succ 0$ near $t = 0$ and $Y(t)$ is $C^2$, $c_j(Y(t))$ is $C^2$ and satisfies $Z_j(B_\star)^\top \operatorname{diag}(a_j) r_j(B_\star) = 0$. Thus differentiating $F_{\mathrm{WLS}, j}(Y(t))$ at $t = 0$ drops the $\dot{c}_j(0)$ term, and $\dot{z}_{ji}(0)^\top c_j(B_\star) = c_{j,a}(B_\star)\, u^\top (x_i - \mu_j)$. Correct.
- **Residual and slope decomposition (L59–L65):** Under local linearity on $\mathcal{I}_j$, $\bar{y}_j = g(\bar{z}_j^\star) + a_j^\top \varepsilon_{\mathcal{I}_j}$, so $\tilde{y}_j = Z_j(B_\star)\gamma_j + (I_{k_j} - \mathbf{1}a_j^\top)\varepsilon_{\mathcal{I}_j}$. Direct check confirms $H_j Z_j(B_\star) = Z_j(B_\star)$ and $H_j \mathbf{1} = \mathbf{1}$ (using $a_j^\top Z_j(B_\star) = 0$ and $a_j^\top \mathbf{1} = 1$), so $(I_{k_j} - H_j)Z_j(B_\star) = 0$ and $(I_{k_j} - H_j)(I_{k_j} - \mathbf{1}a_j^\top) = I_{k_j} - H_j$. Since $a_j^\top \tilde{y}_j = 0$, $r_j(B_\star) = (I_{k_j} - H_j)\tilde{y}_j = (I_{k_j} - H_j)\varepsilon_{\mathcal{I}_j}$. Likewise $Z_j(B_\star)^\top \operatorname{diag}(a_j)\mathbf{1} = Z_j(B_\star)^\top a_j = 0$, giving $c_j(B_\star) = \gamma_j + \Sigma_j(B_\star)^{-1} Z_j(B_\star)^\top \operatorname{diag}(a_j)\varepsilon_{\mathcal{I}_j}$ and $c_{j,a}(B_\star) = \gamma_{j,a} + \eta_{j,a}(B_\star)$. Substitution yields $T_{j,1} + T_{j,2}$. Correct.

### Part 2: Exact Variance Inflation (L33–L39, L67–L84)
- **Uncorrelatedness of $T_{j,1}, T_{j,2}$ (L68–L71):** By Assumptions 1–2, conditioned on $X$, $(A, B) = (\eta_{j,a}(B_\star), L_{j,u}(\varepsilon))$ is centered bivariate Gaussian. By sign symmetry $(A, B) \stackrel{d}{=} (-A, -B)$, $\mathbb{E}[AB^2 \mid X] = 0$, and $\mathbb{E}[B \mid X] = 0$, so $\mathrm{Cov}(T_{j,1}, T_{j,2} \mid X) = 4 N_j^2 \gamma_{j,a} \mathbb{E}[AB^2 \mid X] = 0$. Correct.
- **Isserlis/Wick variance formula (L72–L77):** For centered jointly Gaussian $(A, B)$, $\mathbb{E}[A^2 B^2 \mid X] = \mathrm{Var}(A \mid X)\mathrm{Var}(B \mid X) + 2\mathrm{Cov}(A, B \mid X)^2$, hence $\mathrm{Var}(AB \mid X) = \mathrm{Var}(A \mid X)\mathrm{Var}(B \mid X) + \mathrm{Cov}(A, B \mid X)^2$. Dividing $\mathrm{Var}(T_{j,1} + T_{j,2} \mid X)$ by $\mathrm{Var}(T_{j,1} \mid X) = 4 N_j^2 \gamma_{j,a}^2 \mathrm{Var}(B \mid X) > 0$ gives the exact identity and the lower bound $1 + 1/\mathrm{SNR}_{j,a}^2(B_\star)$. Correct.
- **Uniform-weight equality (L79–L84):** Since $\operatorname{diag}(a_j) H_j = a_j a_j^\top + \operatorname{diag}(a_j) Z_j(B_\star)\Sigma_j(B_\star)^{-1} Z_j(B_\star)^\top \operatorname{diag}(a_j)$ is symmetric, $(I_{k_j} - H_j)^\top \operatorname{diag}(a_j) = \operatorname{diag}(a_j)(I_{k_j} - H_j)$, so $\mathrm{Cov}(A, B \mid X) = \sigma^2 e_a^\top \Sigma_j(B_\star)^{-1} Z_j(B_\star)^\top \operatorname{diag}(a_j)^2 (I_{k_j} - H_j) v_u$. When $a_{ji} = 1/k_j$, $\operatorname{diag}(a_j)^2 = \frac{1}{k_j}\operatorname{diag}(a_j)$, and $Z_j(B_\star)^\top \operatorname{diag}(a_j)(I_{k_j} - H_j) = 0$ identically, yielding $\mathrm{Cov}(A, B \mid X) = 0$. Correct.

### Part 3: Exact Noiseless Signal Curvature (L41–L47, L86–L102)
- **Curve-independence & Taylor expansion (L87–L102):** Along any $C^2$ curve $Y(t) = B_\star + t u e_a^\top + O(t^2)$ in $\mathrm{St}(d,m)$, $Z_j(Y(t)) = Z_j(B_\star) + t v_u e_a^\top + O(t^2)$, so $\tilde{y}_j^{\mathrm{sig}} = Z_j(Y(t))\gamma_j - t \gamma_{j,a} v_u + O(t^2)$. Since $(I_{k_j} - H_j(Y(t))) Z_j(Y(t)) = 0$, $a_j^\top \tilde{y}_j^{\mathrm{sig}} = 0$, and $H_j(Y(t)) = H_j + O(t)$ is $C^2$ near $t=0$, we obtain $r_j^{\mathrm{sig}}(Y(t)) = -t \gamma_{j,a}(I_{k_j} - H_j) v_u + O(t^2)$ with $r_j^{\mathrm{sig}}(B_\star) = 0$. Consequently $F_{\mathrm{WLS}, j}^{\mathrm{sig}}(Y(t)) = t^2 N_j \gamma_{j,a}^2 u^\top \Sigma_{j,\perp \mid Z} u + O(t^3)$ (independent of $\ddot{Y}(0)$), and differentiating twice at $t=0$ gives $2 N_j \gamma_{j,a}^2 u^\top \Sigma_{j,\perp \mid Z} u$. Correct.

---

## Numerical Check
Verified in Python (`d=8, m=3, k_j=20, \sigma=0.7`) for both non-uniform and uniform weights:
- Part 1 matched centered finite differences along the geodesic $Y(t)$ to $< 10^{-7}$.
- Part 2 analytic formula matched `Cov(A, B | X)` to $< 10^{-10}$ (and $= 0$ to $10^{-12}$ for uniform weights) and matched 200,000-sample Monte Carlo variance ratios (`48.5846` vs `48.5622` non-uniform; `1.0644` vs `1.0624` uniform).
- Part 3 matched second-order finite differences along $Y(t)$ to $< 10^{-6}$.

## Minor Non-Blocking Editorial Notes
- L82 implicitly uses the symmetry of $\operatorname{diag}(a_j)(I_{k_j} - H_j)$ when transposing $L_{j,u}(\varepsilon)$'s weight vector; this holds identically and could be noted in one phrase for clarity.
- L95 contains a minor informal phrase ("Wait: note that...").
