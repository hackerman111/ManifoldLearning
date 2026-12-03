# Candidate Lemma 3: Exact Grassmannian Noise-Gradient Variance Inflation ($1 + 1/\mathrm{SNR}_{j,a}^2$ Law)

## Assumptions and Notation

Let $X = (x_1, \dots, x_n)^\top \in \mathbb{R}^{n \times d}$ and $y_i = g(B_\star^\top x_i) + \varepsilon_i$, where $B_\star \in \mathrm{St}(d, m)$ ($1 \le m < d$) spans $S_\star = \mathrm{col}(B_\star)$ and $g \in C^2(\mathbb{R}^m)$. Fix an active center $j$ with support $\mathcal{I}_j \subset \{1, \dots, n\}$ ($k_j := |\mathcal{I}_j| \ge 1$), positive weights $\{w_{ji}\}_{i \in \mathcal{I}_j}$, $N_j := \sum_{i \in \mathcal{I}_j} w_{ji} > 0$, and normalized weights $a_{ji} := w_{ji}/N_j > 0$ ($\sum_{i \in \mathcal{I}_j} a_{ji} = 1$, vector $a_j := (a_{ji})_{i \in \mathcal{I}_j} \in \mathbb{R}^{k_j}$). Assume:
1. The support $\mathcal{I}_j$ and weights $\{w_{ji}\}_{i \in \mathcal{I}_j}$ are **deterministic given $X$** (independent of $\varepsilon$ conditional on $X$, e.g., $k=0$ or sample-split).
2. Conditional on $X$, the noise on $\mathcal{I}_j$ is homoskedastic Gaussian: $\varepsilon_{\mathcal{I}_j} \mid X \sim N(0, \sigma^2 I_{k_j})$ with $\sigma > 0$.
3. Ridge is $\tau_j = 0$, $\mu_j := \sum_{i \in \mathcal{I}_j} a_{ji} x_i$, $Z_j(Y) := (X_{\mathcal{I}_j} - \mathbf{1}\mu_j^\top) Y \in \mathbb{R}^{k_j \times m}$, $\Sigma_j(Y) := Z_j(Y)^\top \operatorname{diag}(a_j) Z_j(Y)$, and $\Sigma_j(B_\star) \succ 0$.
4. The signal is locally linear on $\mathcal{I}_j$: setting $\bar{z}_j^\star := B_\star^\top \mu_j$ and $\gamma_j := \nabla g(\bar{z}_j^\star) \in \mathbb{R}^m$, $g(B_\star^\top x_i) = g(\bar{z}_j^\star) + \gamma_j^\top B_\star^\top(x_i - \mu_j)$ for all $i \in \mathcal{I}_j$ (zero Taylor curvature remainder on $\mathcal{I}_j$).

For any $Y \in \mathrm{St}(d, m)$ in a neighborhood of $B_\star$ where $\Sigma_j(Y) \succ 0$, let $\bar{y}_j := \sum_{i \in \mathcal{I}_j} a_{ji} y_i$, $\tilde{y}_{ji} := y_i - \bar{y}_j$, $c_j(Y) := \Sigma_j(Y)^{-1} Z_j(Y)^\top \operatorname{diag}(a_j) \tilde{y}_j$, $r_j(Y) := \tilde{y}_j - Z_j(Y) c_j(Y)$, and
$$
F_{\mathrm{WLS}, j}(Y) := N_j \sum_{i \in \mathcal{I}_j} a_{ji} r_{ji}(Y)^2 = N_j \min_{c \in \mathbb{R}^m} \sum_{i \in \mathcal{I}_j} a_{ji} \bigl(\tilde{y}_{ji} - z_{ji}(Y)^\top c\bigr)^2.
$$
Let $H_j := \mathbf{1} a_j^\top + Z_j(B_\star) \Sigma_j(B_\star)^{-1} Z_j(B_\star)^\top \operatorname{diag}(a_j) \in \mathbb{R}^{k_j \times k_j}$ be the local-linear hat matrix at $B_\star$. For axis $a \in \{1, \dots, m\}$, let $\eta_{j,a}(B_\star) := e_a^\top \Sigma_j(B_\star)^{-1} Z_j(B_\star)^\top \operatorname{diag}(a_j) \varepsilon_{\mathcal{I}_j}$, $V_{j,a}(B_\star) := \mathrm{Var}(\eta_{j,a}(B_\star) \mid X)$, and $\mathrm{SNR}_{j,a}^2(B_\star) := \gamma_{j,a}^2 / V_{j,a}(B_\star)$ (when $V_{j,a}(B_\star) > 0$). Consider any unit vector $u \in S_\star^\perp$ ($\|u\|_2 = 1$, $B_\star^\top u = 0$), tangent direction $\Delta = u e_a^\top \in T_{B_\star}\mathrm{St}(d, m)$, $v_u := (X_{\mathcal{I}_j} - \mathbf{1}\mu_j^\top) u \in \mathbb{R}^{k_j}$, and the linear noise functional
$$
L_{j,u}(\varepsilon) := \sum_{i \in \mathcal{I}_j} a_{ji} \bigl((I_{k_j} - H_j)\varepsilon_{\mathcal{I}_j}\bigr)_i \, u^\top (x_i - \mu_j) = v_u^\top \operatorname{diag}(a_j) (I_{k_j} - H_j) \varepsilon_{\mathcal{I}_j}.
$$

---

## Statement

Let $Y(t) \in \mathrm{St}(d, m)$ be any $C^2$ curve with $Y(0) = B_\star$ and $\dot{Y}(0) = u e_a^\top$, and write $D F_{\mathrm{WLS}, j}(B_\star)[u e_a^\top] := \left.\frac{d}{dt}\right|_{t=0} F_{\mathrm{WLS}, j}(Y(t))$. Conditioned on $X$:

1. **Exact Directional Derivative:**
   $$
   D F_{\mathrm{WLS}, j}(B_\star)[u e_a^\top]
   = \underbrace{-2 N_j \gamma_{j,a} L_{j,u}(\varepsilon)}_{T_{j,1}\text{ (linear in }\varepsilon\text{)}}
   \underbrace{- 2 N_j \eta_{j,a}(B_\star) L_{j,u}(\varepsilon)}_{T_{j,2}\text{ (quadratic in }\varepsilon\text{)}}.
   $$

2. **Exact Variance Inflation:** $\mathrm{Cov}(T_{j,1}, T_{j,2} \mid X) = 0$. Moreover, whenever $\gamma_{j,a} \neq 0$, $V_{j,a}(B_\star) > 0$, and $\mathrm{Var}(L_{j,u}(\varepsilon) \mid X) > 0$,
   $$
   \frac{\mathrm{Var}\!\left(D F_{\mathrm{WLS}, j}(B_\star)[u e_a^\top] \mid X\right)}{\mathrm{Var}(T_{j,1} \mid X)}
   = 1 + \frac{1}{\mathrm{SNR}_{j,a}^2(B_\star)} + \frac{\mathrm{Cov}\bigl(\eta_{j,a}(B_\star), L_{j,u}(\varepsilon) \mid X\bigr)^2}{\gamma_{j,a}^2\, \mathrm{Var}(L_{j,u}(\varepsilon) \mid X)}
   \ge 1 + \frac{1}{\mathrm{SNR}_{j,a}^2(B_\star)},
   $$
   with **equality** whenever the weights $a_{ji} = 1/k_j$ are uniform on $\mathcal{I}_j$.

3. **Exact Noiseless Signal Curvature:** In the noiseless case ($\varepsilon_{\mathcal{I}_j} = 0$), writing $F_{\mathrm{WLS}, j}^{\mathrm{sig}}$ for $F_{\mathrm{WLS}, j}$ evaluated at $y_{\mathcal{I}_j} = g(B_\star^\top X_{\mathcal{I}_j})$,
   $$
   D^2 F_{\mathrm{WLS}, j}^{\mathrm{sig}}(B_\star)[u e_a^\top, u e_a^\top]
   := \left.\frac{d^2}{dt^2}\right|_{t=0} F_{\mathrm{WLS}, j}^{\mathrm{sig}}(Y(t))
   = 2 N_j \gamma_{j,a}^2\, u^\top \Sigma_{j,\perp \mid Z} u,
   $$
   where $\tilde{X}_j^\perp := (I_{k_j} - H_j)(X_{\mathcal{I}_j} - \mathbf{1}\mu_j^\top) \in \mathbb{R}^{k_j \times d}$ and $\Sigma_{j,\perp \mid Z} := (\tilde{X}_j^\perp)^\top \operatorname{diag}(a_j) \tilde{X}_j^\perp \in \mathbb{R}^{d \times d}$.

---

## Proof

**Part 1.**
Because $\Sigma_j(B_\star) \succ 0$, by continuity $\Sigma_j(Y(t)) \succ 0$ for small $t$, so $c_j(Y(t))$ is $C^2$ near $t = 0$ and minimizes $c \mapsto N_j \sum_{i \in \mathcal{I}_j} a_{ji}(\tilde{y}_{ji} - z_{ji}(Y(t))^\top c)^2$. By the first-order optimality condition $\sum_{i \in \mathcal{I}_j} a_{ji} r_{ji}(B_\star) z_{ji}(B_\star) = 0$ (envelope theorem), differentiating at $t = 0$ holds $c_j(B_\star)$ fixed and uses $\dot{z}_{ji}(0) = \dot{Y}(0)^\top (x_i - \mu_j) = e_a u^\top(x_i - \mu_j)$:
$$
D F_{\mathrm{WLS}, j}(B_\star)[u e_a^\top]
= -2 N_j \sum_{i \in \mathcal{I}_j} a_{ji} r_{ji}(B_\star)\, c_{j,a}(B_\star)\, u^\top (x_i - \mu_j).
$$
Since the signal is locally linear on $\mathcal{I}_j$, $\tilde{y}_j = Z_j(B_\star) \gamma_j + (I_{k_j} - \mathbf{1} a_j^\top)\varepsilon_{\mathcal{I}_j}$. Observe that $H_j Z_j(B_\star) = \mathbf{1}(a_j^\top Z_j(B_\star)) + Z_j(B_\star) \Sigma_j(B_\star)^{-1}\Sigma_j(B_\star) = Z_j(B_\star)$ (as $a_j^\top Z_j(B_\star) = 0$) and $H_j \mathbf{1} = \mathbf{1}(a_j^\top \mathbf{1}) + 0 = \mathbf{1}$. Hence $(I_{k_j} - H_j) Z_j(B_\star) = 0$ and $(I_{k_j} - H_j)(I_{k_j} - \mathbf{1} a_j^\top) = I_{k_j} - H_j$, which gives
$$
r_j(B_\star) = (I_{k_j} - H_j)\varepsilon_{\mathcal{I}_j},
\qquad
c_j(B_\star) = \gamma_j + \Sigma_j(B_\star)^{-1} Z_j(B_\star)^\top \operatorname{diag}(a_j) \varepsilon_{\mathcal{I}_j}.
$$
In particular, $c_{j,a}(B_\star) = \gamma_{j,a} + \eta_{j,a}(B_\star)$. Substituting $r_j(B_\star)$ and $c_{j,a}(B_\star)$ into the directional derivative yields $T_{j,1} + T_{j,2}$.

**Part 2.**
Conditioned on $X$, $(A, B) := (\eta_{j,a}(B_\star), L_{j,u}(\varepsilon))$ is bivariate centered Gaussian. By symmetry of a centered Gaussian vector, all third moments vanish ($\mathbb{E}[A B^2 \mid X] = 0$), so
$$
\mathrm{Cov}(T_{j,1}, T_{j,2} \mid X) = 4 N_j^2 \gamma_{j,a}\, \mathbb{E}[A B^2 \mid X] = 0.
$$
By Isserlis's (Wick's) theorem for centered bivariate Gaussians, $\mathbb{E}[A B \mid X]^2$ and $\mathbb{E}[A^2 B^2 \mid X] = \mathbb{E}[A^2 \mid X]\mathbb{E}[B^2 \mid X] + 2\,\mathbb{E}[AB \mid X]^2$ give $\mathrm{Var}(A B \mid X) = \mathrm{Var}(A \mid X)\mathrm{Var}(B \mid X) + \mathrm{Cov}(A, B \mid X)^2$. Therefore,
$$
\mathrm{Var}(T_{j,1} + T_{j,2} \mid X)
= 4 N_j^2 \Bigl(\gamma_{j,a}^2 \mathrm{Var}(B \mid X) + \mathrm{Var}(A \mid X)\mathrm{Var}(B \mid X) + \mathrm{Cov}(A, B \mid X)^2\Bigr).
$$
Dividing by $\mathrm{Var}(T_{j,1} \mid X) = 4 N_j^2 \gamma_{j,a}^2 \mathrm{Var}(B \mid X) > 0$ and substituting $\mathrm{SNR}_{j,a}^2(B_\star) = \gamma_{j,a}^2 / \mathrm{Var}(A \mid X)$ proves the identity and lower bound.

When weights are uniform ($a_{ji} = 1/k_j$, so $\operatorname{diag}(a_j) = \frac{1}{k_j} I_{k_j}$), note that $Z_j(B_\star)^\top \operatorname{diag}(a_j) H_j = 0 + \Sigma_j(B_\star)\Sigma_j(B_\star)^{-1} Z_j(B_\star)^\top \operatorname{diag}(a_j) = Z_j(B_\star)^\top \operatorname{diag}(a_j)$, so $Z_j(B_\star)^\top \operatorname{diag}(a_j)(I_{k_j} - H_j) = 0$ holds identically. Thus, under $\operatorname{Cov}(\varepsilon_{\mathcal{I}_j} \mid X) = \sigma^2 I_{k_j}$,
$$
\mathrm{Cov}(A, B \mid X)
= \sigma^2 e_a^\top \Sigma_j(B_\star)^{-1} Z_j(B_\star)^\top \operatorname{diag}(a_j)^2 (I_{k_j} - H_j) v_u
= \frac{\sigma^2}{k_j} e_a^\top \Sigma_j(B_\star)^{-1} \underbrace{Z_j(B_\star)^\top \operatorname{diag}(a_j)(I_{k_j} - H_j)}_{= 0} v_u = 0.
$$

**Part 3.**
When $\varepsilon_{\mathcal{I}_j} = 0$, local linearity gives $\tilde{y}_j^{\mathrm{sig}} = Z_j(B_\star) \gamma_j$. Along $Y(t) = B_\star + t u e_a^\top + O(t^2)$, we have $Z_j(Y(t)) = Z_j(B_\star) + t v_u e_a^\top + O(t^2)$, so
$$
\tilde{y}_j^{\mathrm{sig}} = Z_j(B_\star)\gamma_j = Z_j(Y(t))\gamma_j - t \gamma_{j,a} v_u + O(t^2).
$$
Let $H_j(Y(t)) := \mathbf{1} a_j^\top + Z_j(Y(t)) \Sigma_j(Y(t))^{-1} Z_j(Y(t))^\top \operatorname{diag}(a_j)$. Since $(I_{k_j} - H_j(Y(t))) Z_j(Y(t)) = 0$ and $H_j(Y(t)) = H_j + O(t)$, we have
$$
r_j^{\mathrm{sig}}(Y(t)) = (I_{k_j} - H_j(Y(t))) \tilde{y}_j^{\mathrm{sig}} = -t \gamma_{j,a} (I_{k_j} - H_j(Y(t))) v_u + O(t^2) = -t \gamma_{j,a} (I_{k_j} - H_j) v_u + O(t^2).
$$
Wait: note that $(I_{k_j} - H_j(Y(t))) \tilde{y}_j^{\mathrm{sig}} = (I_{k_j} - H_j(Y(t)))(I_{k_j} - \mathbf{1}a_j^\top)\tilde{y}_j^{\mathrm{sig}}$ holds because $\mathbf{1}a_j^\top \tilde{y}_j^{\mathrm{sig}} = 0$. Therefore,
$$
F_{\mathrm{WLS}, j}^{\mathrm{sig}}(Y(t))
= N_j\, r_j^{\mathrm{sig}}(Y(t))^\top \operatorname{diag}(a_j)\, r_j^{\mathrm{sig}}(Y(t))
= t^2 N_j \gamma_{j,a}^2 \sum_{i \in \mathcal{I}_j} a_{ji} \bigl((I_{k_j} - H_j) v_u\bigr)_i^2 + O(t^3)
= t^2 N_j \gamma_{j,a}^2\, (u^\top \Sigma_{j,\perp \mid Z} u) + O(t^3).
$$
Differentiating twice at $t = 0$ yields $D^2 F_{\mathrm{WLS}, j}^{\mathrm{sig}}(B_\star)[u e_a^\top, u e_a^\top] = 2 N_j \gamma_{j,a}^2\, u^\top \Sigma_{j,\perp \mid Z} u$. $\square$
