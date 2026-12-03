# Noise-Floor-Safe Outer-Loop Step Selection and Coupled Localization Dynamics in Anisotropic Multi-Index Effective Dimension Reduction

## Abstract

In iterative anisotropic local-linear estimation of a multi-index Effective Dimension Reduction (EDR) subspace (`LOO1-WLS-ADP`), strongly imbalanced index energies create a *Weak-Subspace Localization Paradox*: shrinking a shared bandwidth $h_k$ reduces local-linear Taylor bias along strong nonlinear axes, but simultaneously shrinks local variance along weak nearly-linear axes, driving their local signal-to-noise ratio (SNR) below the noise floor. Under naive empirical risk minimization (`argmin_k F_LOO1`), $O(\sigma^2/n)$ fluctuations below the noise floor induce severe weak-axis collapse.

This manuscript establishes a complete, non-asymptotic theoretical framework for two-fold sample-split, strictly oracle-free outer-loop step selection and coupled $(B_k, h_k, \alpha_k, \ell_k)$ dynamical stability:
1. **Dual-Guard Oracle-Free Step Selection (Theorem 1):** Using held-out evaluation on a deterministic sample split $\mathcal{D}_1 \sqcup \mathcal{D}_2$ (eliminating $k \ge 1$ data-adaptivity circularity and Grassmann $\epsilon$-nets), we combine a bias-normalized `LOO1-WLS` risk tolerance rule with an observable weak-axis SNR guard $\widehat{F}_{k,m} \ge 1 + \tau_{\mathrm{snr}}$, calibrated via an oracle-free noise-variance estimator $\hat{\sigma}_{\mathrm{adm}}^2$ and a novel deterministic positive-semidefinite (PSD) operator sandwich for the slope-energy noise matrix $P_{k,a}$. Under homoskedastic $K_\varepsilon \sigma$-sub-Gaussian noise, we prove high-probability guarantees for (i) a noise-variance sandwich $\hat{\sigma}_{\mathrm{adm}}^2 \in [c_-\sigma^2, c_+\sigma^2]$, (ii) guaranteed rejection of weak-axis noise-floor crossings and acceptance of high-SNR scales, (iii) provable rejection of pure noise-floor overfitting, and (iv) a signal-risk oracle inequality.
2. **Coupled $(B_k, h_k, \alpha_k, \ell_k)$ Localization Dynamics (Theorem 2):** We characterize three coupled mechanisms: (i) exact Epanechnikov mass–volume monotonicity (showing without any small-$h_\perp$ assumption that both shrinking $h_k$ and inflating $\ell_{k,m}$ strictly increase $h_{k,\perp}$ and decrease $\alpha_k$, plus deterministic finite-step termination); (ii) global log-Lipschitz contraction ($\le \beta/2 < 1/2$) and noise-induced $\ell_{k,m} \uparrow 1$ inflation in the subcritical spectrum recursion; and (iii) exact disjoint-cell Grassmannian one-step Newton noise-to-curvature ratios, cleanly separating the variance-doubling / $\ell_{k,m}$-inflation boundary from deeper local perturbation breakdown.

All foundational lemmas (Gaussian-kernel bias–SNR barriers, Epanechnikov mass–volume and Chebyshev variance bounds, Grassmannian noise-gradient variance inflation, `LOO1-WLS` PSD operator sandwiches, and finite-sample anisotropic ellipsoid slope decompositions) are proved in full, making the exposition completely self-contained.

---

## 1. Problem Setup, Background, and Notation

### 1.1 Multi-Index EDR Model and Anisotropic `LOO1-WLS-ADP` Framework

Consider $n$ observations $(x_i, y_i)_{i=1}^n$ with covariates $x_i \in \mathbb{R}^d$ (stacked as $X = (x_1, \dots, x_n)^\top \in \mathbb{R}^{n \times d}$) and responses $y_i \in \mathbb{R}$ from the multi-index regression model
$$
y_i = f(x_i) + \varepsilon_i, \qquad f(x) = g(B_\star^\top x), \qquad \mathbb{E}[\varepsilon_i \mid X] = 0, \qquad \mathrm{Cov}(\varepsilon_i, \varepsilon_r \mid X) = \sigma_i^2 \delta_{ir},
$$
where $B_\star \in \mathrm{St}(d, m) := \{Y \in \mathbb{R}^{d \times m} : Y^\top Y = I_m\}$ ($1 \le m < d$) is an unknown orthonormal basis for the **Effective Dimension Reduction (EDR) subspace** $S_\star := \mathrm{col}(B_\star) \in \mathrm{Gr}(d, m)$, and $g : \mathbb{R}^m \to \mathbb{R}$ is an unknown $C^2$ link function.

Subspace estimation accuracy for $\widehat{B} \in \mathrm{St}(d, m)$ is measured by the normalized projector distance
$$
D(\widehat{P}, P_\star) := \frac{1}{\sqrt{2m}} \|\widehat{P} - P_\star\|_F = \sqrt{\frac{1}{m}\sum_{a=1}^m \sin^2 \theta_a} \in [0, 1],
$$
where $\widehat{P} = \widehat{B}\widehat{B}^\top$, $P_\star = B_\star B_\star^\top$, and $\theta_1, \dots, \theta_m \in [0, \pi/2]$ are the principal angles between $\mathrm{col}(\widehat{B})$ and $S_\star$.

At outer iteration $k \ge 0$ of the anisotropic **Adaptive Direction Projection (`ADP`) / Leave-One-Out Weighted Least Squares (`LOO1-WLS`)** algorithm, localization around centers $c_1, \dots, c_J \in \mathbb{R}^d$ ($J \le n$) uses the anisotropic precision tensor
$$
A_k = h_k^{-2}\!\left[B_k \operatorname{diag}(\ell_k) B_k^\top + \alpha_k^2 (I_d - P_{B_k})\right],
$$
where $B_k = [b_{k,1}, \dots, b_{k,m}] \in \mathrm{St}(d, m)$ is the current basis, $P_{B_k} = B_k B_k^\top$, $P_{B_k}^\perp = I_d - P_{B_k}$, $\ell_k = (\ell_{k,1}, \dots, \ell_{k,m})$ with $1 = \ell_{k,1} \ge \ell_{k,2} \ge \dots \ge \ell_{k,m} > 0$ is the normalized anisotropy spectrum, $h_k > 0$ is the scalar bandwidth (shrunk geometrically via $h_{k+1} = h_k / a$, $a > 1$), and $\alpha_k \in [0, 1]$ is selected by bisection to match a target average local kernel mass $N_{\mathrm{loc}}$. The effective half-axes are
$$
h_{k,a} := \frac{h_k}{\sqrt{\ell_{k,a}}} \quad (a \in \{1, \dots, m\}), \qquad
h_{k,\perp} := \begin{cases} h_k / \alpha_k & \text{if } \alpha_k > 0, \\ +\infty & \text{if } \alpha_k = 0. \end{cases}
$$
With radial kernel $K(t) = (1 - t^2)_+$ (Epanechnikov), the squared Mahalanobis argument and weights are
$$
t_{ji}^{(k)} := \sum_{a=1}^m \frac{\langle b_{k,a}, x_i - c_j\rangle^2}{h_{k,a}^2} + \frac{\alpha_k^2}{h_k^2}\|P_{B_k}^\perp(x_i - c_j)\|_2^2, \qquad w_{ji}^{(k)} := K(t_{ji}^{(k)}) \in [0, 1].
$$
For active centers $j \in \mathcal{A}_k = \{j : N_j^{(k)} > 0,\; k_j \ge k_{\min}\}$ with support $\mathcal{I}_j^{(k)} := \{i : w_{ji}^{(k)} > 0\}$, $k_j := |\mathcal{I}_j^{(k)}|$, mass $N_j^{(k)} := \sum_{i \in \mathcal{I}_j^{(k)}} w_{ji}^{(k)}$, normalized weights $a_{ji} := w_{ji}^{(k)} / N_j^{(k)}$, $W_j := \operatorname{diag}(a_j)$, local weighted mean $\mu_j := \sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} x_i$, local covariance $\Sigma_j := \sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} (x_i - \mu_j)(x_i - \mu_j)^\top$, centered projections $Z_j(Y) := (X_{\mathcal{I}_j^{(k)}} - \mathbf{1}\mu_j^\top) Y$ (with rows $z_{ji}(Y)^\top = (x_i - \mu_j)^\top Y$), and centered response $\tilde{y}_j := y_{\mathcal{I}_j^{(k)}} - \bar{y}_j \mathbf{1}$ ($\bar{y}_j := \sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} y_i$):
$$
G_j(Y) := Y^\top \Sigma_j Y + \tau_j I_m, \qquad
c_j(Y) := G_j(Y)^{-1} Z_j(Y)^\top W_j \tilde{y}_j, \qquad
r_j(Y) := \tilde{y}_j - Z_j(Y) c_j(Y),
$$
$$
\ell_{ji}(Y) := a_{ji} + a_{ji} z_{ji}(Y)^\top G_j(Y)^{-1} z_{ji}(Y), \qquad
\tilde{\ell}_{ji}(Y) := \min\bigl(\ell_{ji}(Y), \ell_{\max}\bigr),
$$
$$
F_{\mathrm{LOO1}}^{(k)}(Y) := \sum_{j \in \mathcal{A}_k} N_j^{(k)} \sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} \frac{r_{ji}(Y)^2}{1 - \tilde{\ell}_{ji}(Y)}.
$$
The next basis $B_{k+1}$ minimizes $F_{\mathrm{LOO1}}^{(k)}(Y)$ on $\mathrm{Gr}(d, m)$, and the anisotropy spectrum is updated from the singular values $s_1 \ge \dots \ge s_m$ of the mass-weighted local gradient matrix $\operatorname{diag}(\sqrt{N_j^{(k)}})\, C_{\mathrm{act}}$ via the subcritical rule $\ell_{k+1,a} = \max(s_a / s_1, \delta_0)^\beta$ with $\beta \in (0, 1)$ (default $\beta = 0.5$) and floor $\delta_0 \in (0, 1)$ (default $\delta_0 = 10^{-12}$), rotating $B_{k+1}$ into the canonical singular-vector ordering.

### 1.2 Established Baseline Facts

The following four baseline results are assumed known as background context (standard or previously established in the `LOO1-WLS-ADP` framework):

- **Fact 1 (Assouad Minimax Lower Bound for a Weak Linear Axis):** For $X \sim N(0, I_d)$, $\varepsilon_i \stackrel{\text{i.i.d.}}{\sim} N(0, \sigma^2)$, $m - 1$ known strong axes, and a weak linear component of amplitude $\varepsilon > 0$, any estimator $\widehat{P}$ satisfies
  $$
  \sup_{\tau} \mathbb{E}_\tau\!\Bigl[\sum_{a=1}^m \sin^2\theta_a\Bigr]
  \ge \min\!\left(\frac{1}{16},\; \frac{\sigma^2 (d - m)}{32\, n \varepsilon^2}\right).
  $$
- **Fact 2 (Elimination of Quadratic Spectrum Collapse):** Updating $\ell_{k+1,a} = (s_a / s_1)^2$ ($\beta = 2$) causes superexponential collapse $\ell_{k,m} \to 0$ when $\varepsilon < 2 s_1 h$ in the 1D quadratic model; subcritical $\beta \in (0, 1)$ eliminates collapse in that 1D recursion at fixed $(h, s_1)$.
- **Fact 3 (Population Consistency of Global Minimizer):** Under standard regularity conditions with minimum population gradient second-moment eigenvalue $\lambda_m(M_g^{\mathrm{pop}}) > 0$, minimum local Gram eigenvalue $\underline{\lambda} > 0$, local curvature bound $L_2$, and parallel local radii $r_{\parallel,j}$, any global minimizer $\widehat{Y}_{\mathrm{pop}}$ of $F_{\mathrm{WLS}}^{\mathrm{pop}}$ satisfies
  $$
  m\, D(P_{\widehat{Y}_{\mathrm{pop}}}, P_\star)^2 \le \frac{L_2^2 \sum_{j=1}^J N_j^{\mathrm{pop}} r_{\parallel, j}^4}{\underline{\lambda}\, \lambda_m(M_g^{\mathrm{pop}})}.
  $$
- **Fact 4 (Exact 3-Term Noise Identity):** Conditional on $X$ (when weights and $Y$ are independent of $\varepsilon$), $\mathbb{E}_\varepsilon[F_{\mathrm{LOO1}}^{\mathrm{noise}}(Y) \mid X]$ equals $\sum_{j \in \mathcal{A}} N_j \bar{\sigma}_j^2$ up to explicit leverage-cap, ridge-defect, and off-diagonal leverage-variation terms. (The homoskedastic version is derived in full in Lemma 4(3)(b) below.)

### 1.3 The Weak-Subspace Localization Paradox

In anisotropically imbalanced regimes where the population gradient second-moment matrix $G = \mathbb{E}[\nabla f(X)\nabla f(X)^\top] = B_\star \Lambda B_\star^\top$ has $\lambda_1 \ge \dots \ge \lambda_{m_1} \gg \lambda_{m_1+1} \ge \dots \ge \lambda_m > 0$ — exemplified by $\mathrm{Add}(d, 3)$, $f(x) = \sin(z_1) + 0.5 z_2^2 + 0.35 \tanh(z_3)$ with $X \sim N(0, I_d)$, $\sigma = 0.3$, $(n, d) = (1000, 25)$ — shrinking $h_k$ reduces $O(L_{2,a} h_{k,a}^2)$ bias along strong nonlinear axes but shrinks local variance along weak nearly-linear axes, driving weak-axis SNR below the noise floor. Selecting the outer step by naive empirical risk minimization (`argmin_k F_LOO1`) then overfits $O(\sigma^2/n)$ noise fluctuations below $\sigma^2$ and destroys weak-axis alignment. The results in Sections 2–4 resolve how to select the outer step safely without any oracle parameters and characterize the coupled $(B_k, h_k, \alpha_k, \ell_k)$ dynamics that drive weak-axis degradation.

### 1.4 Full Notation Table

| Symbol | Definition / Meaning |
| :--- | :--- |
| $n, d, m$ | Sample size, ambient dimension, EDR subspace dimension ($1 \le m < d$). |
| $\mathcal{D}_1, \mathcal{D}_2$ | Deterministic two-fold split $\{1, \dots, n\} = \mathcal{D}_1 \sqcup \mathcal{D}_2$ with sizes $n_1, n_2 \ge 1$. |
| $B_\star, S_\star, P_\star$ | True orthonormal basis $B_\star \in \mathrm{St}(d, m)$, subspace $S_\star = \mathrm{col}(B_\star)$, projector $P_\star = B_\star B_\star^\top$. |
| $\widehat{B}_k, B_k$ | Basis estimate at outer step $k \in \{0, \dots, K\}$ (fitted on $\mathcal{D}_1$ in Theorem 1); $P_{B_k} = B_k B_k^\top$, $P_{B_k}^\perp = I_d - P_{B_k}$. |
| $h_k, \ell_k, \alpha_k$ | Bandwidth $h_k = h_0 a^{-k}$ ($a > 1$), spectrum $1 = \ell_{k,1} \ge \dots \ge \ell_{k,m} > 0$, orthogonal weight $\alpha_k \in [0, 1]$. |
| $h_{k,a}, h_{k,\perp}$ | Effective half-axes: $h_{k,a} = h_k / \sqrt{\ell_{k,a}}$ ($a \in \{1, \dots, m\}$), $h_{k,\perp} = h_k / \alpha_k$ (or $+\infty$ if $\alpha_k = 0$). |
| $K(t), w_{ji}^{(k)}$ | Radial kernel (Epanechnikov $K(t) = (1 - t^2)_+$ unless noted); weight $w_{ji}^{(k)} = K(t_{ji}^{(k)}) \in [0, 1]$. |
| $\mathcal{A}_k, \mathcal{I}_j^{(k)}, k_j$ | Active centers at step $k$, support $\{i : w_{ji}^{(k)} > 0\}$, support size $k_j = |\mathcal{I}_j^{(k)}|$. |
| $N_j^{(k)}, N_{\mathrm{tot}}^{(k)}, a_{ji}$ | Center mass $\sum_i w_{ji}^{(k)}$, total active mass $\sum_{j \in \mathcal{A}_k} N_j^{(k)}$, normalized weights $a_{ji} = w_{ji}^{(k)} / N_j^{(k)}$, $W_j = \operatorname{diag}(a_j)$. |
| $w_{\cdot i}^{(k)}, n_{\mathrm{eff}}^{(k)}, \mu_{\max}^{(k)}$ | Aggregated weight $\sum_{j \in \mathcal{A}_k} w_{ji}^{(k)}$, effective sample size $(N_{\mathrm{tot}}^{(k)})^2 / \sum_i (w_{\cdot i}^{(k)})^2$, max weight ratio $\max_i w_{\cdot i}^{(k)} / N_{\mathrm{tot}}^{(k)}$. |
| $\mu_j, \Sigma_j, Z_j(Y)$ | Local mean $\sum_i a_{ji} x_i$, covariance $\sum_i a_{ji}(x_i-\mu_j)(x_i-\mu_j)^\top$, centered projections $Z_j(Y) = (X_{\mathcal{I}_j} - \mathbf{1}\mu_j^\top)Y$ with rows $z_{ji}(Y)^\top = z_{ji}^c(Y)^\top$. |
| $G_j(Y), \tau_j, v_{j,a}$ | Regularized Gram matrix $Z_j(Y)^\top W_j Z_j(Y) + \tau_j I_m$, ridge $\tau_j \ge 0$, $v_{j,a} = G_j(Y)^{-1} e_a$. |
| $H_j(Y), \ell_{ji}(Y), \tilde{\ell}_{ji}(Y)$ | Hat matrix $\mathbf{1}a_j^\top + Z_j(Y) G_j(Y)^+ Z_j(Y)^\top W_j$, leverage $[H_j(Y)]_{ii}$, capped leverage $\min(\ell_{ji}(Y), \ell_{\max})$ ($\ell_{\max} \in (0, 1)$). |
| $D_j(Y), M_k(Y)$ | Leverage-weight diagonal $\operatorname{diag}(a_{ji}/(1 - \tilde{\ell}_{ji}(Y)))$ and `LOO1-WLS` noise operator $\sum_j N_j^{(k)} E_j^\top(I - H_j)^\top D_j (I - H_j) E_j$. |
| $S_k, C_k, Q_k, \rho_k$ | Signal, cross, and noise quadratic forms in $F_{\mathrm{LOO1}}^{(k)} = S_k + 2 C_k + Q_k$; noise factor $\rho_k = \operatorname{tr}(M_k) / N_{\mathrm{tot}}^{(k)}$. |
| $\widehat{R}_k, \widetilde{R}_k, \widetilde{S}_k$ | Normalized risk $F_{\mathrm{LOO1}}^{(k)} / N_{\mathrm{tot}}^{(k)}$, bias-normalized risk $\widehat{R}_k / \rho_k$, bias-normalized signal risk $S_k / (N_{\mathrm{tot}}^{(k)} \rho_k)$. |
| $\hat{E}_{k,a}, \nu_{k,a}, \mathrm{SNR}_{k,a}^2$ | Weighted slope energy $\frac{1}{N_{\mathrm{tot}}^{(k)}}\sum_j N_j^{(k)} c_{j,a}^2$, variance factor $\frac{1}{N_{\mathrm{tot}}^{(k)}}\sum_j N_j^{(k)} [V_j]_{aa}$, squared SNR $\bar{\mu}_{k,a}^2 / (\sigma^2 \nu_{k,a})$. |
| $P_{k,a}, s_{k,a,i}, \zeta_{k,a}^{\mathrm{op}}, \zeta_{k,a}^F$ | Slope-energy noise matrix $U_{k,a}^\top U_{k,a}$, PSD upper diagonal $s_{k,a,i} = \sum_j w_{ji}^{(k)} q_{j,a}$, observable concentration ratios. |
| $\mathcal{K}_{\mathrm{adm}}, \mathcal{K}_{\mathrm{snr}}, \mathcal{K}_{\mathrm{safe}}$ | Admissible steps, SNR-guarded steps ($\widehat{F}_{k,m} \ge 1 + \tau_{\mathrm{snr}}$), and active candidate set (fallback to $\mathcal{K}_{\mathrm{adm}}$ if $\mathcal{K}_{\mathrm{snr}} = \emptyset$). |
| $\hat{\sigma}_{\mathrm{adm}}^2, \Delta_{\mathrm{tol}}(k, r), \widehat{k}_{\mathrm{safe}}$ | Oracle-free noise-variance estimate $\min_{k \in \mathcal{K}_{\mathrm{adm}}} \widetilde{R}_k$, Lepskii tolerance, and selected outer step. |
| $K_\varepsilon, c_{\mathrm{HW}}, c_0$ | Sub-Gaussian MGF parameter ($K_\varepsilon \ge 1$; $1$ for Gaussian), universal Hanson–Wright constant, $c_0 = \max(c_{\mathrm{HW}}^{-1/2}, c_{\mathrm{HW}}^{-1} + 8)$. |

---

## 2. Main Results

### 2.1 Scope, Statistical Model Narrowing, and Two-Fold Sample-Split Protocol

We state four explicit modeling and protocol conventions upfront:

1. **Homoskedastic Sub-Gaussian Noise Narrowing:** While the general multi-index model permits heteroskedastic errors $\mathrm{Cov}(\varepsilon_i, \varepsilon_r \mid X) = \sigma_i^2 \delta_{ir}$, Lemmas 6–7 and Theorem 1 assume that conditional on $X$, the errors $\varepsilon_1, \dots, \varepsilon_n$ are independent, mean-zero, **homoskedastic** ($\mathrm{Var}(\varepsilon_i \mid X) = \sigma^2 > 0$), and $K_\varepsilon \sigma$-sub-Gaussian in the moment-generating-function (MGF) sense:
   $$
   \mathbb{E}[\exp(\lambda \varepsilon_i) \mid X] \le \exp\!\left(\frac{\lambda^2 K_\varepsilon^2 \sigma^2}{2}\right) \qquad \forall \lambda \in \mathbb{R},
   $$
   with $K_\varepsilon \ge 1$ ($K_\varepsilon = 1$ for $N(0, \sigma^2)$). Lemma 10 (and Theorem 2(3)) further specializes to homoskedastic Gaussian noise $\varepsilon_i \mid X \stackrel{\text{i.i.d.}}{\sim} N(0, \sigma^2)$ as required by Lemma 3. Homoskedasticity is used so that $\sigma^2$ factors cleanly out of $\operatorname{tr}(M_k)$ in Lemma 4(3)(b) and $\operatorname{tr}(P_{k,a})$ in Lemma 7.
2. **Two-Fold Sample-Split Evaluation Protocol:** Partition $\{1, \dots, n\} = \mathcal{D}_1 \sqcup \mathcal{D}_2$ deterministically (independent of $(X, y)$) with $n_1 = |\mathcal{D}_1| \ge 1$ and $n_2 = |\mathcal{D}_2| \ge 1$ (e.g., $n_1 = \lceil n/2 \rceil$, $n_2 = \lfloor n/2 \rfloor$). Run `LOO1-WLS-ADP` on $\mathcal{D}_1$ for outer steps $k = 0, 1, \dots, K$, producing candidate iterates $\{(\widehat{B}_k, h_k, \alpha_k, \ell_k)\}_{k=0}^K$ with $\widehat{B}_k \in \mathrm{St}(d, m)$ in canonical singular-value order. For each $k \in \{0, \dots, K\}$, construct neighborhoods $\mathcal{I}_j^{(k)} \subset \mathcal{D}_2$, active centers $\mathcal{A}_k \subset \mathcal{D}_2$, kernel weights $w_{ji}^{(k)} \in [0, 1]$, masses $N_j^{(k)} = \sum_{i \in \mathcal{I}_j^{(k)}} w_{ji}^{(k)} > 0$, $N_{\mathrm{tot}}^{(k)} = \sum_{j \in \mathcal{A}_k} N_j^{(k)} > 0$, and deterministic ridge $\tau_j > 0$ on $\mathcal{D}_2$ using the $\mathcal{D}_1$-fitted metric $A_k$ and basis $\widehat{B}_k$. Conditional on $(X, y_{\mathcal{D}_1})$, every $\mathcal{D}_2$-weight, active set, and basis $\widehat{B}_k$ is **deterministic** and strictly independent of $\varepsilon_{\mathcal{D}_2}$, so Lemmas 4(3) and 5(3) apply verbatim at every $k \ge 0$ without $y$-dependence circularity or Grassmann $\epsilon$-nets.
3. **Squared-SNR Convention:** Consistent with Lemmas 3 and 5, $\mathrm{SNR}_{k,a}^2 := \bar{\mu}_{k,a}^2 / (\sigma^2 \nu_{k,a})$ and $\mathrm{SNR}_{j,a}^2(Y) := \gamma_{j,a}(Y)^2 / V_{j,a}(Y)$ denote **squared** signal-to-noise (energy) ratios. The observable statistic $\widehat{F}_{k,a} := \hat{E}_{k,a} / (\hat{\sigma}_{\mathrm{adm}}^2 \nu_{k,a})$ estimates $1 + \mathrm{SNR}_{k,a}^2$, and $\widehat{\mathrm{SNR}}_{k,a}^2 := (\widehat{F}_{k,a} - 1)_+$ estimates $\mathrm{SNR}_{k,a}^2$.
4. **Universal Sub-Gaussian Concentration Constants:** Under the MGF definition above, Hoeffding's inequality for linear forms $\sum_{i \in \mathcal{D}_2} a_i \varepsilon_i$ holds with exact exponent $-t^2 / (2 K_\varepsilon^2 \sigma^2 \|a\|_2^2)$, and the Hanson–Wright inequality (Rudelson & Vershynin 2013, Theorem 1.1; Vershynin 2018, Theorem 6.2.1) holds for any deterministic matrix $M \in \mathbb{R}^{n_2 \times n_2}$ and $t > 0$:
   $$
   \mathbb{P}\!\left(\left|\varepsilon_{\mathcal{D}_2}^\top M \varepsilon_{\mathcal{D}_2} - \mathbb{E}[\varepsilon_{\mathcal{D}_2}^\top M \varepsilon_{\mathcal{D}_2} \mid X, y_{\mathcal{D}_1}]\right| > t \,\Big|\, X, y_{\mathcal{D}_1}\right)
   \le 2 \exp\!\left(-c_{\mathrm{HW}} \min\!\left(\frac{t^2}{K_\varepsilon^4 \sigma^4 \|M\|_F^2},\; \frac{t}{K_\varepsilon^2 \sigma^2 \|M\|_{\mathrm{op}}}\right)\right)
   $$
   for a universal constant $c_{\mathrm{HW}} > 0$. Define the universal constant
   $$
   c_0 := \max\!\bigl(c_{\mathrm{HW}}^{-1/2},\; c_{\mathrm{HW}}^{-1} + 8\bigr).
   $$
   (In the Gaussian case $K_\varepsilon = 1$, Laurent–Massart 2000 Lemma 1 gives explicit $c_0 = 10$ for PSD $M$.)

### 2.2 Strictly Oracle-Free Observable Quantities on $\mathcal{D}_2$

At each step $k \in \{0, \dots, K\}$ with $\mathcal{A}_k \neq \emptyset$, compute on $\mathcal{D}_2$ (all quantities require only $(X, y)$ and a single forward pass of `LOO1-WLS` on $\mathcal{D}_2$, costing $O(n_2 d m + \sum_{j \in \mathcal{A}_k} |\mathcal{I}_j^{(k)}| m^2)$ arithmetic operations):

1. **Bias-normalized LOO1 risk (Lemma 4):** With leverage cap $\ell_{\max} \in (0, 1)$,
   $$
   \widehat{R}_k := \frac{F_{\mathrm{LOO1}}^{(k)}(\widehat{B}_k)}{N_{\mathrm{tot}}^{(k)}}, \qquad
   \rho_k := \frac{\operatorname{tr}(M_k(\widehat{B}_k))}{N_{\mathrm{tot}}^{(k)}}, \qquad
   \widetilde{R}_k := \frac{\widehat{R}_k}{\rho_k} \quad (\text{defined when } \rho_k > 0).
   $$
   By the exact 3-term identity of Lemma 4(3)(b), $\rho_k$ is computed without forming any $k_j \times k_j$ matrix in $O(\sum_{j \in \mathcal{A}_k} k_j m^2)$ time: specifically, since $H_{j,il} = a_{jl} + a_{jl} (z_{ji}^c)^\top G_j^{-1} z_{jl}^c$, the row-norm sum factorizes via three $O(k_j m^2)$ moments $s_{0,j} := \sum_l a_{jl}^2$, $s_{1,j} := \sum_l a_{jl}^2 z_{jl}^c \in \mathbb{R}^m$, and $S_{2,j} := \sum_l a_{jl}^2 z_{jl}^c (z_{jl}^c)^\top \in \mathbb{R}^{m \times m}$ as
   $$
   \sum_{l \in \mathcal{I}_j^{(k)}} H_{j,il}^2 = s_{0,j} + 2 (z_{ji}^c)^\top G_j^{-1} s_{1,j} + (z_{ji}^c)^\top G_j^{-1} S_{2,j} G_j^{-1} z_{ji}^c.
   $$
2. **Effective sample size and maximum weight (Lemma 4):**
   $$
   w_{\cdot i}^{(k)} := \sum_{j \in \mathcal{A}_k} w_{ji}^{(k)} \;\; (i \in \mathcal{D}_2), \qquad
   n_{\mathrm{eff}}^{(k)} := \frac{(N_{\mathrm{tot}}^{(k)})^2}{\sum_{i \in \mathcal{D}_2} (w_{\cdot i}^{(k)})^2} \in [1, n_2], \qquad
   \mu_{\max}^{(k)} := \frac{\max_{i \in \mathcal{D}_2} w_{\cdot i}^{(k)}}{N_{\mathrm{tot}}^{(k)}}.
   $$
3. **Observable slope energy, noise variance factor, and concentration weights (Lemma 5):** For each $j \in \mathcal{A}_k$ and $a \in \{1, \dots, m\}$, let $v_{j,a} := G_j(\widehat{B}_k)^{-1} e_a$, $q_{j,a} := v_{j,a}^\top \Sigma_j(\widehat{B}_k) v_{j,a} \ge 0$, and $V_j(\widehat{B}_k) := G_j(\widehat{B}_k)^{-1} (Z_j(\widehat{B}_k)^\top W_j^2 Z_j(\widehat{B}_k)) G_j(\widehat{B}_k)^{-1}$. Define
   $$
   \hat{E}_{k,a} := \frac{1}{N_{\mathrm{tot}}^{(k)}} \sum_{j \in \mathcal{A}_k} N_j^{(k)} c_{j,a}(\widehat{B}_k)^2, \qquad
   \nu_{k,a} := \frac{1}{N_{\mathrm{tot}}^{(k)}} \sum_{j \in \mathcal{A}_k} N_j^{(k)} [V_j(\widehat{B}_k)]_{aa},
   $$
   $$
   s_{k,a,i} := \sum_{j \in \mathcal{A}_k} w_{ji}^{(k)} q_{j,a} \;\; (i \in \mathcal{D}_2), \qquad
   \zeta_{k,a}^{\mathrm{op}} := \frac{\max_{i \in \mathcal{D}_2} s_{k,a,i}}{N_{\mathrm{tot}}^{(k)} \nu_{k,a}}, \qquad
   \zeta_{k,a}^F := \min\!\left(\frac{\|s_{k,a}\|_2}{N_{\mathrm{tot}}^{(k)} \nu_{k,a}},\; \sqrt{\zeta_{k,a}^{\mathrm{op}}}\right)
   $$
   (defined when $\nu_{k,a} > 0$).
4. **Admissible set and oracle-free noise-variance estimator:** Fix user tolerances $\rho_{\min} \in (0, 1)$ (e.g., $0.5$) and $c_{\mathrm{eff}} \in (0, 1)$ (e.g., $0.2$), and set
   $$
   \mathcal{K}_{\mathrm{adm}} := \left\{k \in \{0, \dots, K\} : \mathcal{A}_k \neq \emptyset,\; \rho_k \ge \rho_{\min},\; n_{\mathrm{eff}}^{(k)} \ge c_{\mathrm{eff}} n_2,\; \nu_{k,m} > 0\right\},
   \qquad
   \hat{\sigma}_{\mathrm{adm}}^2 := \min_{k \in \mathcal{K}_{\mathrm{adm}}} \widetilde{R}_k.
   $$
5. **Dual-Guard Noise-Floor-Safe Step Selection Rule ($\widehat{k}_{\mathrm{safe}}$):** For confidence level $\delta \in (0, 1)$, let $L := \log\!\frac{8(K+1)}{\delta}$, $L_m := \log\!\frac{8m(K+1)}{\delta}$, and
   $$
   \psi_k(\delta) := \frac{1}{\rho_k}\left(\sqrt{\frac{L}{n_{\mathrm{eff}}^{(k)}}} + \mu_{\max}^{(k)} L\right),
   \qquad
   \widehat{F}_{k,m} := \frac{\hat{E}_{k,m}}{\hat{\sigma}_{\mathrm{adm}}^2\, \nu_{k,m}}.
   $$
   *(Edge-case convention off $\mathcal{E}_\delta$: on the high-probability event $\mathcal{E}_\delta$ of Theorem 1, $\hat{\sigma}_{\mathrm{adm}}^2 \ge c_- \sigma^2 \ge \frac{3}{4}\sigma^2 > 0$; if $\hat{\sigma}_{\mathrm{adm}}^2 = 0$ ever occurs off $\mathcal{E}_\delta$ — e.g., for discrete sub-Gaussian noise — set $\widehat{F}_{k,m} := +\infty$ if $\hat{E}_{k,m} > 0$ and $0$ if $\hat{E}_{k,m} = 0$, or fall back to $\mathcal{K}_{\mathrm{adm}}$.)*

   Fix a weak-axis SNR guard threshold $\tau_{\mathrm{snr}} > 0$ (e.g., $\tau_{\mathrm{snr}} = 2$, requiring $\widehat{F}_{k,m} \ge 3$) and tolerance multiplier $\gamma_n := \frac{2 c_0 K_\varepsilon^2}{1 - \ell_{\max}}$ (with $K_\varepsilon = 1$ for Gaussian noise). Define
   $$
   \mathcal{K}_{\mathrm{snr}} := \left\{k \in \mathcal{K}_{\mathrm{adm}} : \widehat{F}_{k,m} \ge 1 + \tau_{\mathrm{snr}}\right\},
   \qquad
   \mathcal{K}_{\mathrm{safe}} := \begin{cases} \mathcal{K}_{\mathrm{snr}} & \text{if } \mathcal{K}_{\mathrm{snr}} \neq \emptyset, \\ \mathcal{K}_{\mathrm{adm}} & \text{if } \mathcal{K}_{\mathrm{snr}} = \emptyset, \end{cases}
   $$
   $$
   \Delta_{\mathrm{tol}}(k, r) := \gamma_n\, \hat{\sigma}_{\mathrm{adm}}^2 \bigl(\psi_k(\delta) + \psi_r(\delta)\bigr),
   \qquad
   k_{\min} := \arg\min_{r \in \mathcal{K}_{\mathrm{safe}}} \widetilde{R}_r,
   $$
   $$
   \widehat{k}_{\mathrm{safe}} := \min\left\{k \in \mathcal{K}_{\mathrm{safe}} : \widetilde{R}_k \le \widetilde{R}_{k_{\min}} + \Delta_{\mathrm{tol}}(k, k_{\min})\right\}.
   $$

### 2.3 Theorem 1 (Dual-Guard Oracle-Free Step Selection)

**Theorem 1.** *Under the two-fold sample-split protocol and homoskedastic $K_\varepsilon \sigma$-sub-Gaussian noise model of Section 2.1, fix $\delta \in (0, 1)$ and assume $\mathcal{K}_{\mathrm{adm}} \neq \emptyset$. For each $k \in \mathcal{K}_{\mathrm{adm}}$, let*
$$
\widetilde{S}_k := \frac{S_k(\widehat{B}_k)}{N_{\mathrm{tot}}^{(k)} \rho_k} \ge 0, \qquad
\eta_k(\delta) := \frac{c_0 K_\varepsilon^2}{1 - \ell_{\max}} \psi_k(\delta), \qquad
\eta_{\max}(\delta) := \max_{k \in \mathcal{K}_{\mathrm{adm}}} \eta_k(\delta),
$$
$$
\beta_\star := \min_{r \in \mathcal{K}_{\mathrm{adm}}} \frac{\widetilde{S}_r}{\sigma^2} \ge 0, \qquad
\xi_{k,a}(\delta) := c_0 K_\varepsilon^2 \bigl(\zeta_{k,a}^F \sqrt{L_m} + \zeta_{k,a}^{\mathrm{op}} L_m\bigr).
$$
*Assume $\eta_{\max}(\delta) \le \frac{1}{4}$, and define $c_- := 1 - \eta_{\max}(\delta) \in [\frac{3}{4}, 1]$ and $c_+ := 1 + \eta_{\max}(\delta) + \frac{5}{4}\beta_\star$.*

*Then there exists an event $\mathcal{E}_\delta$ with $\mathbb{P}(\mathcal{E}_\delta \mid X, y_{\mathcal{D}_1}) \ge 1 - \delta$ on which all four of the following hold simultaneously:*

1. **Noise-variance sandwich:**
   $$
   c_-\, \sigma^2 \le \hat{\sigma}_{\mathrm{adm}}^2 \le c_+\, \sigma^2.
   $$
   *In particular, whenever $\beta_\star \le \frac{1}{4}$, $\frac{3}{4}\sigma^2 \le \hat{\sigma}_{\mathrm{adm}}^2 \le \frac{25}{16}\sigma^2$.*
2. **Weak-axis SNR guard soundness (collapse rejection & detection):** *For every $k \in \mathcal{K}_{\mathrm{adm}}$:*
   - *Guaranteed rejection of weak-axis noise-floor crossing:* *Whenever the true weak-axis expected slope SNR satisfies*
     $$
     \mathrm{SNR}_{k,m}^2 < \tau_{\mathrm{low}}(k) := \frac{4}{5}\Bigl(c_-(1 + \tau_{\mathrm{snr}}) - 1 - \xi_{k,m}(\delta)\Bigr),
     $$
     *we have $\widehat{F}_{k,m} < 1 + \tau_{\mathrm{snr}}$ and thus $k \notin \mathcal{K}_{\mathrm{snr}}$. Consequently, whenever $\mathcal{K}_{\mathrm{snr}} \neq \emptyset$, $\widehat{k}_{\mathrm{safe}}$ cannot select $k$ **even if** strong-axis bias drops at step $k$ exceed $\Delta_{\mathrm{tol}}$.*
   - *Guaranteed acceptance of high-SNR scales:* *Whenever*
     $$
     \mathrm{SNR}_{k,m}^2 \ge \tau_{\mathrm{high}}(k) := \frac{4}{3}\Bigl(c_+(1 + \tau_{\mathrm{snr}}) - 1 + \xi_{k,m}(\delta)\Bigr),
     $$
     *we have $\widehat{F}_{k,m} \ge 1 + \tau_{\mathrm{snr}}$ and thus $k \in \mathcal{K}_{\mathrm{snr}}$.*
3. **Rejection of pure noise-floor overfitting:** *For any $k, k' \in \mathcal{K}_{\mathrm{safe}}$ with $k < k'$, if step $k$ has already reached the noise floor in the sense that*
   $$
   \widetilde{S}_k \le \frac{4}{15}\,\Delta_{\mathrm{tol}}(k, k'),
   $$
   *then $\widetilde{R}_k \le \widetilde{R}_{k'} + \Delta_{\mathrm{tol}}(k, k')$. In particular, taking $k' = k_{\min}$, $\widehat{k}_{\mathrm{safe}} \le k$ — the rule never advances past $k$ due to empirical noise fluctuations below $\sigma^2$.*
4. **Signal-risk oracle inequality:**
   $$
   \widetilde{S}_{\widehat{k}_{\mathrm{safe}}}
   \le \frac{5}{3} \min_{r \in \mathcal{K}_{\mathrm{safe}}} \widetilde{S}_r + \frac{8}{3}(1 + 2 c_+)\,\sigma^2 \eta_{\max}(\delta).
   $$

### 2.4 Theorem 2 (Coupled $(B_k, h_k, \alpha_k, \ell_k)$ Dynamics)

**Theorem 2.** *Consider the coupled outer-loop dynamics $(B_k, h_k, \alpha_k, \ell_k)$ of `LOO1-WLS-ADP` with geometric bandwidth shrinkage $h_{k+1} = h_k / a$ ($a > 1$), Epanechnikov kernel $K(t) = (1 - t^2)_+$, target mass $N_{\mathrm{loc}} \in (1, n)$, and subcritical spectrum exponent $\beta \in (0, 1)$ with floor $\delta_0 \in (0, 1)$:*

1. **Exact Epanechnikov mass–volume coupling & finite-step termination (no small-$h_\perp$ assumption):**
   - *Under $X_1, \dots, X_n \stackrel{\text{i.i.d.}}{\sim} N(0, I_d)$ ($1 \le m < d$) with deterministic $B_k$ independent of $X$, expected feasibility $\overline{M}(h_k, \ell_k, 0) \ge N_{\mathrm{loc}}$ requires $h_k \ge h_{\mathrm{feas}}(\ell_k, N_{\mathrm{loc}})$ (Lemma 2(1)). On the interior feasible region $\alpha_k \in (0, 1)$ solving $\overline{M}(h_k, \ell_k, \alpha_k) = N_{\mathrm{loc}}$, **both** shrinking $h_k$ (at fixed $\ell_k$) and inflating $\ell_{k,m}$ (at fixed $h_k$) **strictly increase** $h_{k,\perp} = h_k / \alpha_k$ and **strictly decrease** $\alpha_k$ (Lemma 8).*
   - *Deterministically, if $\delta_{\min} := \inf_{k \ge 0} \min_{j \in \mathcal{S},\, i \neq j} \|B_k^\top (x_i - c_j)\|_2 > 0$, then the mass-matching bisection terminates at `local_mass_limit` in finite steps $K_{\max} \le \lceil \log_a(h_0 / (\delta_{\min} \delta_0^{\beta/2})) \rceil_+ + 1$ (Lemma 8).*
2. **Signal-dominated contraction vs. noise-induced $\ell_{k,m}$-inflation:**
   *In the diagonal expected-energy model of the subcritical spectrum update bridged from Lemmas 5(2)–(3) and 2(2) (Lemma 9), with $\lambda_1 \ge \lambda_m > 0$ and $\ell_{\star,m} := (\lambda_m / \lambda_1)^{\beta/2} \in (0, 1]$:*
   - *In the small-window regime $c_K h^2 \le v_{\max} \ell_{\star,m}$ (Regime III), the fixed-$h$ spectrum map $\Phi_h$ maps $[\ell_{\star,m}, 1]$ into itself, is a **strict contraction** in $\log \ell$ with Lipschitz constant $\le \beta/2 < 1/2$, and has a unique globally attracting fixed point $\ell_m^{\mathrm{eq}}(h) \in [\ell_{\star,m}, 1]$.*
   - *Whenever $\lambda_m < \lambda_1$, $\ell_m^{\mathrm{eq}}(h)$ is **strictly increasing** as $h \downarrow 0$ in Regime III, with $\ell_m^{\mathrm{eq}}(h) = \ell_{\star,m}(1 + O(\sigma^2 \ell_{\star,m} / (N_{\mathrm{loc}} \lambda_m h^2)))$ for $h \gg h_{\mathrm{infl},m} := \sqrt{\frac{c_V \sigma^2 \ell_{\star,m}}{c_K N_{\mathrm{loc}} \lambda_m}}$ (where Fact 3 gives $O(h_k^4)$ population subspace bias), and $\ell_m^{\mathrm{eq}}(h) \to 1$ as $h \downarrow 0$. Inflating $\ell_{k,m} \uparrow 1$ accelerates $h_{k,m} = h_k / \sqrt{\ell_{k,m}} \downarrow 0$ and further drives $h_{k,\perp} \uparrow$ (Part 1).*
3. **Exact dual weak-axis degradation thresholds:**
   *In the disjoint-cell uniform-weight locally linear Gaussian regime of Lemma 3 (Lemma 10), the exact conditional-on-$X$ one-step Grassmannian noise-to-curvature ratio along $u \in S_\star^\perp$ ($\|u\|_2 = 1$) satisfies*
   $$
   \mathrm{Ratio}(u)
   := \frac{\mathrm{Var}\!\left(\sum_{j=1}^M D F_{\mathrm{WLS}, j}(B_\star)[u e_m^\top] \,\Big|\, X\right)}{\left(\sum_{j=1}^M D^2 F_{\mathrm{WLS}, j}^{\mathrm{sig}}(B_\star)[u e_m^\top, u e_m^\top]\right)^2}
   = \frac{\sigma^2 \sum_{j=1}^M (N_j^2 / k_j)\, \gamma_{j,m}^2 \bigl(1 + \mathrm{SNR}_{j,m}^{-2}(B_\star)\bigr)\, d_{j,u}}{\left(\sum_{j=1}^M N_j \gamma_{j,m}^2 d_{j,u}\right)^2},
   $$
   *where $d_{j,u} := u^\top \Sigma_{j,\perp \mid Z} u$. For boxcar weights ($N_j = k_j$) and constant $\gamma_{j,m} \equiv \gamma_m \neq 0$, Lemma 5(3)(c) yields $\mathrm{SNR}_{j,m}^{-2}(B_\star) > \frac{\sigma^2 \ell_{k,m}}{k_j \gamma_m^2 h_k^2}$, separating two distinct boundaries (under the basis positivity condition $\min_r \sum_j k_j d_{j,u_r} > 0$):*
   - **Variance-doubling / rate-transition & $\ell_{k,m}$-inflation boundary:** *$\mathrm{SNR}_{\mathrm{loc},m}^2 \asymp 1 \iff h_k^2 / \ell_{k,m} \asymp \frac{\sigma^2}{k_{\max} \gamma_m^2}$, where Lemma 3(2) doubles Grassmannian gradient variance and Lemma 9 initiates $\ell_{k,m}$-inflation.*
   - **Local one-step perturbation breakdown:** *$\sum_{r=1}^{d-m} \mathrm{Ratio}(u_r) \ge 1$, occurring at $h_k^2 / \ell_{k,m} \lesssim \frac{\sigma^4 (d-m)}{n_{\mathrm{tot}} k_{\max} \gamma_m^4 \bar{d}_{\max}}$ (when the Assouad minimax rate $\frac{\sigma^2 (d-m)}{n_{\mathrm{tot}} \gamma_m^2 \bar{d}_{\max}} < 1$).*

   *Thus Theorem 1's weak-axis guard $\mathcal{K}_{\mathrm{snr}}$ halts the outer loop **at or above** the variance-doubling boundary, preventing both $\ell_{k,m}$-inflation feedback and downstream weak-axis collapse.*

---

## 3. Foundational Lemmas (Self-Contained Proofs)

This section provides complete, self-contained statements and proofs of the five foundational lemmas underlying Theorems 1 and 2.

### Lemma 1 (Exact Gaussian-Kernel Moments, Mass–Volume Coupling, and Coupled Single-Kernel Bias–SNR Barrier)

**Assumptions and Notation.** Let $X \sim N(0, I_d)$ ($d \ge 2$) with density $\phi_d(x)$, $B_\star = [b_{\star,1}, b_{\star,2}] \in \mathrm{St}(d, 2)$, $z_a = b_{\star,a}^\top X$ ($a \in \{1, 2\}$), and consider the 2-index Gaussian model
$$
y = g_1(z_1) + \varepsilon z_2 + \xi, \qquad g_1(z_1) = \frac{\gamma}{2}(z_1^2 - 1), \qquad \xi \sim N(0, \sigma^2) \text{ independent of } X,
$$
with $\gamma > 0$, $\varepsilon > 0$, $\sigma > 0$. Consider the aligned precision matrix
$$
A = h_1^{-2} b_{\star,1} b_{\star,1}^\top + h_2^{-2} b_{\star,2} b_{\star,2}^\top + h_\perp^{-2}(I_d - B_\star B_\star^\top)
$$
with $h_1, h_2 \in (0, \infty)$ and $h_\perp \in (0, \infty]$ (interpreting $\infty^{-2} = 0$ and $\frac{\infty^2}{2 + \infty^2} = \frac{\infty^2}{1 + \infty^2} = 1$), and Gaussian kernel $w(x, c) := \exp\!\bigl(-\frac{1}{2}(x - c)^\top A (x - c)\bigr)$. For any fixed center $c \in \mathbb{R}^d$, define the tilted probability measure $d\mathbb{P}_c(x) \propto w(x, c)\,\phi_d(x)\, dx$, write $c_a := b_{\star,a}^\top c$, $\mu_a(c) := \mathbb{E}_{\mathbb{P}_c}[z_a]$, and let $c^{\mathrm{pop}}(c) \in \mathbb{R}^2$ be the slope vector minimizing $\mathbb{E}_{\mathbb{P}_c}\!\bigl[(g_1(z_1) + \varepsilon z_2 - \alpha_0 - \sum_{a=1}^2 \beta_a (z_a - \mu_a(c)))^2\bigr]$ over $(\alpha_0, \beta_1, \beta_2) \in \mathbb{R}^3$.

**Statement.**
1. **Exact Tilted Posterior Moments:** For every fixed $c \in \mathbb{R}^d$, $\mathbb{P}_c = N(\mu(c), \Sigma(A))$, where
   $$
   \Sigma(A) = (I_d + A)^{-1} = v_1 b_{\star,1} b_{\star,1}^\top + v_2 b_{\star,2} b_{\star,2}^\top + v_\perp (I_d - B_\star B_\star^\top),
   \qquad v_q := \frac{h_q^2}{1 + h_q^2} \in (0, 1] \quad (q \in \{1, 2, \perp\}),
   $$
   and $\mu(c) = (I_d + A)^{-1} A c$, so $\mu_a(c) = b_{\star,a}^\top \mu(c) = (1 - v_a) c_a$ for $a \in \{1, 2\}$.
2. **Exact Population Local-Linear Slope and Nonlinear Bias:** Under $\mathbb{P}_c$, the population local-linear regression of $y$ on $(1, z_1 - \mu_1(c), z_2 - \mu_2(c))$ has exact slope $c^{\mathrm{pop}}(c) = \bigl(\gamma(1 - v_1)c_1,\; \varepsilon\bigr)^\top$ and exact center-independent squared nonlinear bias
   $$
   \mathrm{Bias}_1^2(h_1) := \mathbb{E}_{\mathbb{P}_c}\!\left[\bigl(g_1(z_1) - \mathbb{E}_{\mathbb{P}_c}[g_1(z_1)] - c_1^{\mathrm{pop}}(c)(z_1 - \mu_1(c))\bigr)^2\right] = \frac{\gamma^2}{2} v_1^2.
   $$
3. **Exact Mass–Volume Coupling:** For $C \sim N(0, I_d)$ independent of $X$ and any $n \ge 1$, the expected total kernel mass across $n$ samples is
   $$
   \overline{N}^{\mathrm{pop}}(h_1, h_2, h_\perp) := n\,\mathbb{E}_{X,C}[w(X, C)]
   = n \left(\frac{h_1^2}{2 + h_1^2}\right)^{1/2} \left(\frac{h_2^2}{2 + h_2^2}\right)^{1/2} \left(\frac{h_\perp^2}{2 + h_\perp^2}\right)^{(d-2)/2}.
   $$
4. **Coupled Single-Kernel Bias–SNR Barrier and $\alpha$-Inflation:** Set $h_1 = h > 0$, $h_2 = h / \sqrt{\ell_2}$ with $\ell_2 = (\varepsilon / \gamma)^\beta$ ($\beta \in (0, 1]$), and $h_\perp = h / \alpha$ ($\alpha \in [0, 1]$). Assume $\gamma > \sqrt{2}\sigma$, and for $N_{\mathrm{loc}} > 0$ define $\mathrm{SNR}_{\mathrm{loc}, 2}(h) := \frac{N_{\mathrm{loc}} \varepsilon^2 v_2(h)}{\sigma^2}$ where $v_2(h) = \frac{h_2^2}{1 + h_2^2}$. Then:
   - (a) Whenever
     $$
     \frac{\varepsilon^{2-\beta}}{\gamma^{1-\beta}} < \frac{\sigma(1 - \sqrt{2}\sigma/\gamma)}{\sqrt{2}\, N_{\mathrm{loc}}},
     $$
     **no** scalar bandwidth $h > 0$ can simultaneously satisfy $\mathrm{Bias}_1^2(h) \le \sigma^2$ and $\mathrm{SNR}_{\mathrm{loc}, 2}(h) \ge 1$.
   - (b) If $d \ge 3$, fix $h > 0$ and $N_{\mathrm{loc}} \in (0, n)$. For any two anisotropy values $0 < \ell_2' < \ell_2 \le 1$ that admit interior solutions $\alpha(\ell_2), \alpha(\ell_2') \in (0, 1)$ to the mass constraint $\overline{N}^{\mathrm{pop}}(h, h/\sqrt{\ell}, h/\alpha) = N_{\mathrm{loc}}$, we necessarily have $\alpha(\ell_2') > \alpha(\ell_2)$ and $v_\perp(\ell_2') < v_\perp(\ell_2)$.

**Proof.**
*Part 1.* Completing the square in the log-density of $w(x, c)\,\phi_d(x) \propto \exp\bigl(-\frac{1}{2}[x^\top x + (x - c)^\top A (x - c)]\bigr)$,
$$
x^\top x + (x - c)^\top A (x - c) = (x - \mu(c))^\top (I_d + A)(x - \mu(c)) + c^\top A c - \mu(c)^\top (I_d + A)\mu(c),
$$
where $(I_d + A)\mu(c) = A c$, so $\mu(c) = (I_d + A)^{-1} A c$. Extending $B_\star$ to an orthonormal basis of $\mathbb{R}^d$ diagonalizes $I_d + A$ with eigenvalues $1 + h_q^{-2} = v_q^{-1}$ (multiplicity $1$ each for $b_{\star,1}, b_{\star,2}$, and $1 + h_\perp^{-2}$ with multiplicity $d - 2$ on $S_\star^\perp$). Thus $\Sigma(A) = (I_d + A)^{-1}$ has the stated spectral decomposition, and $(I_d + A)^{-1} A$ has eigenvalues $h_q^{-2}/(1 + h_q^{-2}) = 1 - v_q$, giving $b_{\star,a}^\top \mu(c) = (1 - v_a) c_a$.

*Part 2.* Under $\mathbb{P}_c$, $(z_1, z_2)$ are independent Gaussian with $z_1 = \mu_1(c) + \sqrt{v_1} U$, $U \sim N(0, 1)$, and $z_2 = \mu_2(c) + \sqrt{v_2} V$, $V \sim N(0, 1)$. Expanding $g_1(z_1)$ gives
$$
g_1(z_1) = \frac{\gamma}{2}\bigl(\mu_1(c)^2 + v_1 - 1\bigr) + \gamma \mu_1(c) \sqrt{v_1}\, U + \frac{\gamma}{2} v_1 (U^2 - 1).
$$
Since $\mathbb{E}[U] = \mathbb{E}[U^2 - 1] = \mathbb{E}[U(U^2 - 1)] = 0$ and $U$ is independent of $V$, while $z_1 - \mu_1(c) = \sqrt{v_1} U$ and $z_2 - \mu_2(c) = \sqrt{v_2} V$, the orthogonal $L^2(\mathbb{P}_c)$ projection of $g_1(z_1) + \varepsilon z_2$ onto $\mathrm{span}\{1, z_1 - \mu_1(c), z_2 - \mu_2(c)\}$ has coefficients $c_1^{\mathrm{pop}}(c) = \gamma \mu_1(c) = \gamma(1 - v_1)c_1$ and $c_2^{\mathrm{pop}}(c) = \varepsilon$, leaving the orthogonal remainder $\frac{\gamma}{2} v_1 (U^2 - 1)$. Because $\mathbb{E}[(U^2 - 1)^2] = \mathrm{Var}(\chi^2_1) = 2$,
$$
\mathrm{Bias}_1^2(h_1) = \frac{\gamma^2}{4} v_1^2 \cdot \mathbb{E}[(U^2 - 1)^2] = \frac{\gamma^2}{2} v_1^2.
$$

*Part 3.* Since $X - C \sim N(0, 2 I_d)$, for any positive semidefinite matrix $A$, a standard Gaussian integral gives
$$
\mathbb{E}_{X,C}\!\left[\exp\!\left(-\frac{1}{2}(X - C)^\top A (X - C)\right)\right]
= \det(I_d + 2 A)^{-1/2}
= \left(\frac{h_1^2}{2 + h_1^2}\right)^{1/2} \left(\frac{h_2^2}{2 + h_2^2}\right)^{1/2} \left(\frac{h_\perp^2}{2 + h_\perp^2}\right)^{(d-2)/2};
$$
multiplying by $n$ gives $\overline{N}^{\mathrm{pop}}(h_1, h_2, h_\perp)$.

*Part 4.*
- (a) Suppose $h > 0$ satisfies $\mathrm{Bias}_1^2(h) \le \sigma^2$. By Part 2 and $\gamma > \sqrt{2}\sigma$,
  $$
  \frac{\gamma^2}{2} v_1^2 \le \sigma^2
  \iff v_1 = \frac{h^2}{1 + h^2} \le \frac{\sqrt{2}\sigma}{\gamma} < 1,
  \qquad
  h^2 = \frac{v_1}{1 - v_1} \le \frac{\sqrt{2}\sigma/\gamma}{1 - \sqrt{2}\sigma/\gamma}.
  $$
  Consequently,
  $$
  v_2(h) = \frac{h_2^2}{1 + h_2^2} \le h_2^2 = \frac{h^2}{\ell_2} \le \frac{\sqrt{2}\sigma}{\gamma \ell_2 (1 - \sqrt{2}\sigma/\gamma)}.
  $$
  Substituting $\ell_2 = (\varepsilon/\gamma)^\beta$ into $\mathrm{SNR}_{\mathrm{loc}, 2}(h) = \frac{N_{\mathrm{loc}}\varepsilon^2 v_2(h)}{\sigma^2}$ gives
  $$
  \mathrm{SNR}_{\mathrm{loc}, 2}(h)
  \le \frac{\sqrt{2}\, N_{\mathrm{loc}}\, \varepsilon^2}{\sigma \gamma (\varepsilon/\gamma)^\beta (1 - \sqrt{2}\sigma/\gamma)}
  = \frac{\sqrt{2}\, N_{\mathrm{loc}}}{\sigma(1 - \sqrt{2}\sigma/\gamma)} \cdot \frac{\varepsilon^{2-\beta}}{\gamma^{1-\beta}} < 1.
  $$
- (b) By Part 3, at fixed $h > 0$ and $N_{\mathrm{loc}} \in (0, n)$, the mass constraint holds $\bigl(\frac{h_2^2}{2 + h_2^2}\bigr)^{1/2} \bigl(\frac{h_\perp^2}{2 + h_\perp^2}\bigr)^{(d-2)/2}$ constant. Since $\ell_2' < \ell_2$ gives $h_2' = h/\sqrt{\ell_2'} > h/\sqrt{\ell_2} = h_2$, and $t \mapsto \frac{t}{2+t}$ is strictly increasing on $(0, \infty)$ while $d - 2 \ge 1$, holding the product constant forces $h_\perp(\ell_2') < h_\perp(\ell_2)$ (where $h_\perp(\ell) = h/\alpha(\ell) \in (h, \infty)$). Hence $\alpha(\ell_2') > \alpha(\ell_2)$ and $v_\perp(\ell_2') = \frac{h_\perp(\ell_2')^2}{1 + h_\perp(\ell_2')^2} < v_\perp(\ell_2)$. $\square$

---

### Lemma 2 (Gaussian-Design Expected Mass, Feasibility Boundary, and Non-Asymptotic Weak-Axis Chebyshev Variance Bound)

**Assumptions and Notation.** Let $X_1, \dots, X_n \stackrel{\text{i.i.d.}}{\sim} N(0, I_d)$ ($1 \le m < d$, $n \ge 2$). Fix a deterministic index subset $\mathcal{S} \subset \{1, \dots, n\}$ of size $J := |\mathcal{S}| \ge 1$ with data centers $c_j = X_j$ ($j \in \mathcal{S}$), a deterministic basis $B_k = [b_{k,1}, \dots, b_{k,m}] \in \mathrm{St}(d, m)$ independent of $(X_1, \dots, X_n)$ with $P_{B_k}^\perp = I_d - B_k B_k^\top$, deterministic spectrum $1 = \ell_{k,1} \ge \ell_{k,2} \ge \dots \ge \ell_{k,m} > 0$, bandwidth $h_k > 0$ with $h_{k,a} := h_k / \sqrt{\ell_{k,a}}$ ($a \in \{1, \dots, m\}$), and $\alpha_k \in [0, 1]$. Use $K(t) = (1 - t^2)_+$ evaluated at
$$
t_{ji} := \sum_{a=1}^m \frac{\langle b_{k,a}, X_i - c_j\rangle^2}{h_{k,a}^2} + \frac{\alpha_k^2}{h_k^2} \|P_{B_k}^\perp (X_i - c_j)\|_2^2,
\qquad
N_j := \sum_{i=1}^n K(t_{ji}) \ge 1.
$$
Define the dimension-dependent constants
$$
C_m := \frac{4}{(m+4)\, 2^m\, \Gamma(m/2 + 1)},
\qquad
\kappa_m := \frac{m+4}{(m+2)(m+6)}.
$$
For an independent off-diagonal pair $X, C \stackrel{\text{i.i.d.}}{\sim} N(0, I_d)$, write $t(X, C)$ for the same quadratic form with $X_i - c_j$ replaced by $X - C$, $w(X, C) := K(t(X, C))$, $N^{\mathrm{pop}}(C) := \mathbb{E}_X[w(X, C) \mid C] > 0$, $\mu^{\mathrm{pop}}(C) := \mathbb{E}_X[w(X, C) X \mid C] / N^{\mathrm{pop}}(C)$, and
$$
\Sigma_{mm}^{\mathrm{pop}}(C; B_k) := \frac{\mathbb{E}_X\!\left[w(X, C) \langle b_{k,m}, X - \mu^{\mathrm{pop}}(C)\rangle^2 \mid C\right]}{N^{\mathrm{pop}}(C)},
\qquad
\overline{\Sigma}_{mm}^{\mathrm{pop}}(h_k, \ell_k, \alpha_k) := \frac{\mathbb{E}_C\!\left[N^{\mathrm{pop}}(C)\, \Sigma_{mm}^{\mathrm{pop}}(C; B_k)\right]}{\mathbb{E}_C\!\left[N^{\mathrm{pop}}(C)\right]}.
$$

**Statement.**
1. **Exact Expected Mass and $\alpha_k = 0$ Feasibility Boundary:**
   $$
   \overline{M}(h_k, \ell_k, \alpha_k)
   := \mathbb{E}\!\left[\frac{1}{J}\sum_{j \in \mathcal{S}} N_j\right]
   = 1 + (n - 1)\, \mathbb{E}\!\left[K\!\left(\sum_{a=1}^m \frac{2 Z_a^2}{h_{k,a}^2} + \frac{2 \alpha_k^2}{h_k^2} W_\perp\right)\right],
   $$
   where $Z_1, \dots, Z_m \stackrel{\text{i.i.d.}}{\sim} N(0, 1)$ and $W_\perp \sim \chi^2_{d-m}$ are independent. At $\alpha_k = 0$,
   $$
   C_m \Bigl(\prod_{a=1}^m h_{k,a}\Bigr) \exp\!\left(-\frac{1}{4}\max_{1\le a \le m} h_{k,a}^2\right)
   \le \mathbb{E}\!\left[K\!\left(\sum_{a=1}^m \frac{2 Z_a^2}{h_{k,a}^2}\right)\right]
   \le C_m \prod_{a=1}^m h_{k,a}.
   $$
   Consequently, for any target mass $N_{\mathrm{loc}} \in (1, n]$, expected feasibility $\overline{M}(h_k, \ell_k, 0) \ge N_{\mathrm{loc}}$ necessarily requires
   $$
   h_k \ge h_{\mathrm{feas}}(\ell_k, N_{\mathrm{loc}})
   := \left(\frac{N_{\mathrm{loc}} - 1}{(n - 1)\, C_m} \prod_{a=1}^m \sqrt{\ell_{k,a}}\right)^{1/m}.
   $$
2. **Exact Non-Asymptotic Chebyshev Bound on Weak-Axis Local Variance:** For **all** $h_k > 0$, **all** $\alpha_k \in [0, 1]$, and **all** $1 = \ell_{k,1} \ge \dots \ge \ell_{k,m} > 0$,
   $$
   \overline{\Sigma}_{mm}^{\mathrm{pop}}(h_k, \ell_k, \alpha_k)
   \le \min\!\left(2,\; \kappa_m \frac{h_k^2}{\ell_{k,m}}\right).
   $$
   *(Moreover, at the deterministic origin center $C = 0$ with $X \sim N(0, I_d)$, the identical argument yields $\Sigma_{mm}^{\mathrm{pop}}(0; B_k) \le \min(1,\; \kappa_m h_k^2/\ell_{k,m})$.)*

**Proof.**
*Part 1.* For $i = j$, $t_{jj} = 0$ so $K(t_{jj}) = K(0) = 1$. For any $i \neq j$, $X_i - X_j \sim N(0, 2 I_d)$. By orthogonal invariance of $N(0, 2 I_d)$ and independence of $B_k$ from $X$, $Z_a := \langle b_{k,a}, X_i - X_j\rangle / \sqrt{2}$ ($a = 1, \dots, m$) and $W_\perp := \|P_{B_k}^\perp(X_i - X_j)\|_2^2 / 2$ are independent with $Z_1, \dots, Z_m \stackrel{\text{i.i.d.}}{\sim} N(0, 1)$ and $W_\perp \sim \chi^2_{d-m}$. Summing over $i \in \{1, \dots, n\}$ and averaging over $j \in \mathcal{S}$ yields the exact formula for $\overline{M}(h_k, \ell_k, \alpha_k)$.

At $\alpha_k = 0$, substitute $u_a = \sqrt{2} Z_a / h_{k,a}$ ($dZ_a = \frac{h_{k,a}}{\sqrt{2}}\, du_a$):
$$
\mathbb{E}\!\left[K\!\left(\sum_{a=1}^m \frac{2 Z_a^2}{h_{k,a}^2}\right)\right]
= \frac{\prod_{a=1}^m h_{k,a}}{(4\pi)^{m/2}} \int_{\|u\|_2 \le 1} (1 - \|u\|_2^4) \exp\!\left(-\frac{1}{4}\sum_{a=1}^m h_{k,a}^2 u_a^2\right) du.
$$
On $\|u\|_2 \le 1$, $\exp(-\frac{1}{4}\max_{1\le a\le m} h_{k,a}^2) \le \exp(-\frac{1}{4}\sum_{a=1}^m h_{k,a}^2 u_a^2) \le 1$. In polar coordinates (with $\mathrm{Vol}(B_m) = \pi^{m/2}/\Gamma(m/2 + 1)$),
$$
\int_{\|u\|_2 \le 1} (1 - \|u\|_2^4)\, du
= \mathrm{Vol}(B_m) \cdot m \int_0^1 (1 - r^4) r^{m-1}\, dr
= \frac{\pi^{m/2}}{\Gamma(m/2 + 1)} \cdot \frac{4}{m + 4}.
$$
Dividing by $(4\pi)^{m/2} = 2^m \pi^{m/2}$ yields both bounds with $C_m = \frac{4}{(m+4) 2^m \Gamma(m/2+1)}$. Substituting $\prod_{a=1}^m h_{k,a} = h_k^m / \prod_{a=1}^m \sqrt{\ell_{k,a}}$ into $1 + (n-1) C_m \prod_{a=1}^m h_{k,a} \ge \overline{M}(h_k, \ell_k, 0) \ge N_{\mathrm{loc}}$ gives $h_k \ge h_{\mathrm{feas}}(\ell_k, N_{\mathrm{loc}})$.

*Part 2.* For every $C \in \mathbb{R}^d$, because $\langle b_{k,m}, \mu^{\mathrm{pop}}(C)\rangle$ minimizes $\mathbb{E}_X[w(X, C)(\langle b_{k,m}, X\rangle - c)^2 \mid C]$ over $c \in \mathbb{R}$, choosing $c = \langle b_{k,m}, C\rangle$ gives $N^{\mathrm{pop}}(C)\, \Sigma_{mm}^{\mathrm{pop}}(C; B_k) \le \mathbb{E}_X[w(X, C) \langle b_{k,m}, X - C\rangle^2 \mid C]$. Taking expectations over $C \sim N(0, I_d)$ and writing $\Delta := X - C \sim N(0, 2 I_d)$, $t := t(X, C)$, and $\Delta_a := \langle b_{k,a}, \Delta\rangle$, we obtain
$$
\overline{\Sigma}_{mm}^{\mathrm{pop}}(h_k, \ell_k, \alpha_k) \le \frac{\mathbb{E}[K(t) \Delta_m^2]}{\mathbb{E}[K(t)]}.
$$
First, conditioned on $(\Delta_{-m}, P_{B_k}^\perp \Delta)$, $\Delta_m \mapsto \Delta_m^2$ is increasing in $|\Delta_m|$ whereas $\Delta_m \mapsto K(t)$ is non-increasing in $|\Delta_m|$. By Chebyshev's association inequality applied to $\Delta_m \sim N(0, 2)$ (independent of $(\Delta_{-m}, P_{B_k}^\perp \Delta)$),
$$
\mathbb{E}[K(t) \Delta_m^2 \mid \Delta_{-m}, P_{B_k}^\perp \Delta]
\le \mathbb{E}[K(t) \mid \Delta_{-m}, P_{B_k}^\perp \Delta] \cdot \mathbb{E}[\Delta_m^2]
= 2\, \mathbb{E}[K(t) \mid \Delta_{-m}, P_{B_k}^\perp \Delta],
$$
which upon taking expectations gives $\mathbb{E}[K(t)\Delta_m^2] / \mathbb{E}[K(t)] \le 2$.

Second, change variables to $u_a = \Delta_a / h_{k,a}$ ($a \in \{1, \dots, m\}$) and $s^2 := \frac{\alpha_k^2}{h_k^2}\|P_{B_k}^\perp \Delta\|_2^2$. Since $K(t) = (1 - (s^2 + \|u\|_2^2)^2)_+$ vanishes identically when $s \ge 1$, fix any $s \in [0, 1)$. Conditioned on $s$ (independent of $\Delta_1, \dots, \Delta_m$), let $\mu_s$ be the probability measure on $B_m(\sqrt{1 - s^2}) := \{u \in \mathbb{R}^m : \|u\|_2^2 < 1 - s^2\}$ with density proportional to $\bigl(1 - (s^2 + \|u\|_2^2)^2\bigr) \exp\bigl(-\frac{1}{4}\sum_{a=1}^m h_{k,a}^2 u_a^2\bigr)$.
- *Step 2a (Coordinate ordering):* For any $q \in \{1, \dots, m - 1\}$, $\ell_{k,q} \ge \ell_{k,m}$ implies $h_{k,m}^2 \ge h_{k,q}^2$. Symmetrizing by swapping $u_q \leftrightarrow u_m$ gives
  $$
  \mathbb{E}_{\mu_s}[u_q^2 - u_m^2]
  \propto \int_{B_m(\sqrt{1-s^2})} \bigl(1 - (s^2 + \|u\|_2^2)^2\bigr) \frac{u_q^2 - u_m^2}{2} \Bigl(e^{-\frac{1}{4}(h_{k,q}^2 u_q^2 + h_{k,m}^2 u_m^2)} - e^{-\frac{1}{4}(h_{k,m}^2 u_q^2 + h_{k,q}^2 u_m^2)}\Bigr) e^{-\frac{1}{4}\sum_{r \neq q, m} h_{k,r}^2 u_r^2}\, du \ge 0,
  $$
  since $(h_{k,m}^2 - h_{k,q}^2)(u_q^2 - u_m^2)$ has the same sign as the difference of exponentials. Hence $\mathbb{E}_{\mu_s}[u_m^2] \le \mathbb{E}_{\mu_s}[u_q^2]$ for all $q$, so $\mathbb{E}_{\mu_s}[u_m^2] \le \frac{1}{m}\mathbb{E}_{\mu_s}[\|u\|_2^2]$.
- *Step 2b (Radial Chebyshev bound):* Rescale $u = \sqrt{1 - s^2}\, r \theta$ with $r \in [0, 1)$ and $\theta \in S^{m-1}$. For each fixed $\theta \in S^{m-1}$, the conditional radial density of $r$ on $[0, 1)$ relative to $r^{m-1}(1 - r^4)\, dr$ is proportional to
  $$
  \phi_{s,\theta}(r) := \frac{1 - \bigl(s^2 + (1 - s^2) r^2\bigr)^2}{1 - r^4} \cdot \exp\!\left(-\frac{1 - s^2}{4} r^2 \sum_{a=1}^m h_{k,a}^2 \theta_a^2\right).
  $$
  Setting $x = r^2 \in [0, 1)$, algebraic factorization yields
  $$
  \frac{1 - (s^2 + (1 - s^2)x)^2}{1 - x^2}
  = \frac{(1 - s^2)(1 - x)\bigl(1 + s^2 + (1 - s^2)x\bigr)}{(1 - x)(1 + x)}
  = (1 - s^2)\left(1 - s^2 + \frac{2 s^2}{1 + x}\right),
  $$
  which is positive and non-increasing in $x = r^2$ for every $s \in [0, 1)$. The exponential factor is likewise non-increasing in $r$, so $\phi_{s,\theta}(r)$ is non-increasing in $r$ while $r^2$ is increasing. Applying Chebyshev's association inequality on $[0, 1)$ with base measure $r^{m-1}(1 - r^4)\, dr$ gives
  $$
  \mathbb{E}_{\mu_s}[\|u\|_2^2 \mid \theta]
  = (1 - s^2)\, \frac{\int_0^1 r^2 \phi_{s,\theta}(r) r^{m-1}(1 - r^4)\, dr}{\int_0^1 \phi_{s,\theta}(r) r^{m-1}(1 - r^4)\, dr}
  \le (1 - s^2)\, \frac{\int_0^1 r^{m+1}(1 - r^4)\, dr}{\int_0^1 r^{m-1}(1 - r^4)\, dr}
  = (1 - s^2)\, \frac{m(m + 4)}{(m + 2)(m + 6)}.
  $$
  Integrating over $\theta \in S^{m-1}$ and combining with Step 2a gives $\mathbb{E}_{\mu_s}[u_m^2] \le (1 - s^2)\kappa_m \le \kappa_m$ for every $s \in [0, 1)$. Hence $\mathbb{E}[K(t) u_m^2 \mid s] \le \kappa_m \mathbb{E}[K(t) \mid s]$ for all $s \ge 0$. Taking expectation over $s$ and multiplying by $h_{k,m}^2 = h_k^2 / \ell_{k,m}$ gives $\mathbb{E}[K(t) \Delta_m^2]/\mathbb{E}[K(t)] \le \kappa_m h_k^2 / \ell_{k,m}$. For $C = 0$, $\Delta = X \sim N(0, I_d)$ replaces $\mathbb{E}[\Delta_m^2] = 2$ by $1$ and $\frac{1}{4}$ in the exponent by $\frac{1}{2}$. $\square$

---

### Lemma 3 (Exact Grassmannian Noise-Gradient Variance Inflation: $1 + 1/\mathrm{SNR}_{j,a}^2$ Law)

**Assumptions and Notation.** Let $X = (x_1, \dots, x_n)^\top \in \mathbb{R}^{n \times d}$ and $y_i = g(B_\star^\top x_i) + \varepsilon_i$, where $B_\star \in \mathrm{St}(d, m)$ ($1 \le m < d$) spans $S_\star = \mathrm{col}(B_\star)$ and $g \in C^2(\mathbb{R}^m)$. Fix an active center $j$ with support $\mathcal{I}_j \subset \{1, \dots, n\}$ ($k_j := |\mathcal{I}_j| \ge 1$), positive weights $\{w_{ji}\}_{i \in \mathcal{I}_j}$, $N_j := \sum_{i \in \mathcal{I}_j} w_{ji} > 0$, and normalized weights $a_{ji} := w_{ji}/N_j > 0$ ($\sum_{i \in \mathcal{I}_j} a_{ji} = 1$, vector $a_j := (a_{ji})_{i \in \mathcal{I}_j} \in \mathbb{R}^{k_j}$). Assume:
1. The support $\mathcal{I}_j$ and weights $\{w_{ji}\}_{i \in \mathcal{I}_j}$ are **deterministic given $X$** (independent of $\varepsilon$ conditional on $X$).
2. Conditional on $X$, the noise on $\mathcal{I}_j$ is homoskedastic Gaussian: $\varepsilon_{\mathcal{I}_j} \mid X \sim N(0, \sigma^2 I_{k_j})$ with $\sigma > 0$.
3. Ridge is $\tau_j = 0$, $\mu_j := \sum_{i \in \mathcal{I}_j} a_{ji} x_i$, $Z_j(Y) := (X_{\mathcal{I}_j} - \mathbf{1}\mu_j^\top) Y \in \mathbb{R}^{k_j \times m}$, $\Sigma_j(Y) := Z_j(Y)^\top \operatorname{diag}(a_j) Z_j(Y)$, and $\Sigma_j(B_\star) \succ 0$.
4. The signal is locally linear on $\mathcal{I}_j$: setting $\bar{z}_j^\star := B_\star^\top \mu_j$ and $\gamma_j := \nabla g(\bar{z}_j^\star) \in \mathbb{R}^m$, $g(B_\star^\top x_i) = g(\bar{z}_j^\star) + \gamma_j^\top B_\star^\top(x_i - \mu_j)$ for all $i \in \mathcal{I}_j$.

For any $Y \in \mathrm{St}(d, m)$ in a neighborhood of $B_\star$ where $\Sigma_j(Y) \succ 0$, let $\bar{y}_j := \sum_{i \in \mathcal{I}_j} a_{ji} y_i$, $\tilde{y}_{ji} := y_i - \bar{y}_j$, $c_j(Y) := \Sigma_j(Y)^{-1} Z_j(Y)^\top \operatorname{diag}(a_j) \tilde{y}_j$, $r_j(Y) := \tilde{y}_j - Z_j(Y) c_j(Y)$, and
$$
F_{\mathrm{WLS}, j}(Y) := N_j \sum_{i \in \mathcal{I}_j} a_{ji} r_{ji}(Y)^2 = N_j \min_{c \in \mathbb{R}^m} \sum_{i \in \mathcal{I}_j} a_{ji} \bigl(\tilde{y}_{ji} - z_{ji}(Y)^\top c\bigr)^2.
$$
Let $H_j := \mathbf{1} a_j^\top + Z_j(B_\star) \Sigma_j(B_\star)^{-1} Z_j(B_\star)^\top \operatorname{diag}(a_j) \in \mathbb{R}^{k_j \times k_j}$. For axis $a \in \{1, \dots, m\}$, let $\eta_{j,a}(B_\star) := e_a^\top \Sigma_j(B_\star)^{-1} Z_j(B_\star)^\top \operatorname{diag}(a_j) \varepsilon_{\mathcal{I}_j}$, $V_{j,a}(B_\star) := \mathrm{Var}(\eta_{j,a}(B_\star) \mid X)$, and $\mathrm{SNR}_{j,a}^2(B_\star) := \gamma_{j,a}^2 / V_{j,a}(B_\star)$ (when $V_{j,a}(B_\star) > 0$). Consider any unit vector $u \in S_\star^\perp$ ($\|u\|_2 = 1$, $B_\star^\top u = 0$), tangent direction $\Delta = u e_a^\top \in T_{B_\star}\mathrm{St}(d, m)$, $v_u := (X_{\mathcal{I}_j} - \mathbf{1}\mu_j^\top) u \in \mathbb{R}^{k_j}$, and
$$
L_{j,u}(\varepsilon) := \sum_{i \in \mathcal{I}_j} a_{ji} \bigl((I_{k_j} - H_j)\varepsilon_{\mathcal{I}_j}\bigr)_i \, u^\top (x_i - \mu_j) = v_u^\top \operatorname{diag}(a_j) (I_{k_j} - H_j) \varepsilon_{\mathcal{I}_j}.
$$

**Statement.** Let $Y(t) \in \mathrm{St}(d, m)$ be any $C^2$ curve with $Y(0) = B_\star$ and $\dot{Y}(0) = u e_a^\top$, and write $D F_{\mathrm{WLS}, j}(B_\star)[u e_a^\top] := \left.\frac{d}{dt}\right|_{t=0} F_{\mathrm{WLS}, j}(Y(t))$. Conditioned on $X$:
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

**Proof.**
*Part 1.* Because $\Sigma_j(B_\star) \succ 0$, by continuity $\Sigma_j(Y(t)) \succ 0$ for small $t$, so $c_j(Y(t))$ is $C^2$ near $t = 0$ and minimizes $c \mapsto N_j \sum_{i \in \mathcal{I}_j} a_{ji}(\tilde{y}_{ji} - z_{ji}(Y(t))^\top c)^2$. By the first-order optimality condition $\sum_{i \in \mathcal{I}_j} a_{ji} r_{ji}(B_\star) z_{ji}(B_\star) = 0$ (envelope theorem), differentiating at $t = 0$ holds $c_j(B_\star)$ fixed and uses $\dot{z}_{ji}(0) = \dot{Y}(0)^\top (x_i - \mu_j) = e_a u^\top(x_i - \mu_j)$:
$$
D F_{\mathrm{WLS}, j}(B_\star)[u e_a^\top]
= -2 N_j \sum_{i \in \mathcal{I}_j} a_{ji} r_{ji}(B_\star)\, c_{j,a}(B_\star)\, u^\top (x_i - \mu_j).
$$
By local linearity, $\tilde{y}_j = Z_j(B_\star) \gamma_j + (I_{k_j} - \mathbf{1} a_j^\top)\varepsilon_{\mathcal{I}_j}$. Since $a_j^\top Z_j(B_\star) = 0$ and $a_j^\top \mathbf{1} = 1$, we have $H_j Z_j(B_\star) = Z_j(B_\star)$ and $H_j \mathbf{1} = \mathbf{1}$, so $(I_{k_j} - H_j) Z_j(B_\star) = 0$ and $(I_{k_j} - H_j)(I_{k_j} - \mathbf{1} a_j^\top) = I_{k_j} - H_j$. Hence $r_j(B_\star) = (I_{k_j} - H_j)\varepsilon_{\mathcal{I}_j}$ and $c_j(B_\star) = \gamma_j + \Sigma_j(B_\star)^{-1} Z_j(B_\star)^\top \operatorname{diag}(a_j) \varepsilon_{\mathcal{I}_j}$, giving $c_{j,a}(B_\star) = \gamma_{j,a} + \eta_{j,a}(B_\star)$ and $D F_{\mathrm{WLS}, j}(B_\star)[u e_a^\top] = T_{j,1} + T_{j,2}$.

*Part 2.* Conditioned on $X$, $(A, B) := (\eta_{j,a}(B_\star), L_{j,u}(\varepsilon))$ is bivariate centered Gaussian. By symmetry, $\mathbb{E}[A B^2 \mid X] = 0$, so $\mathrm{Cov}(T_{j,1}, T_{j,2} \mid X) = 4 N_j^2 \gamma_{j,a}\, \mathbb{E}[A B^2 \mid X] = 0$. By Isserlis's (Wick's) theorem, $\mathbb{E}[A^2 B^2 \mid X] = \mathbb{E}[A^2 \mid X]\mathbb{E}[B^2 \mid X] + 2\,\mathbb{E}[AB \mid X]^2$, whence $\mathrm{Var}(A B \mid X) = \mathrm{Var}(A \mid X)\mathrm{Var}(B \mid X) + \mathrm{Cov}(A, B \mid X)^2$. Therefore,
$$
\mathrm{Var}(T_{j,1} + T_{j,2} \mid X)
= 4 N_j^2 \Bigl(\gamma_{j,a}^2 \mathrm{Var}(B \mid X) + \mathrm{Var}(A \mid X)\mathrm{Var}(B \mid X) + \mathrm{Cov}(A, B \mid X)^2\Bigr).
$$
Dividing by $\mathrm{Var}(T_{j,1} \mid X) = 4 N_j^2 \gamma_{j,a}^2 \mathrm{Var}(B \mid X) > 0$ proves the identity and lower bound. When weights are uniform ($a_{ji} = 1/k_j$, so $\operatorname{diag}(a_j) = \frac{1}{k_j} I_{k_j}$), $Z_j(B_\star)^\top \operatorname{diag}(a_j)(I_{k_j} - H_j) = 0$ holds identically, so
$$
\mathrm{Cov}(A, B \mid X)
= \frac{\sigma^2}{k_j} e_a^\top \Sigma_j(B_\star)^{-1} Z_j(B_\star)^\top \operatorname{diag}(a_j)(I_{k_j} - H_j) v_u = 0.
$$

*Part 3.* When $\varepsilon_{\mathcal{I}_j} = 0$, $\tilde{y}_j^{\mathrm{sig}} = Z_j(B_\star) \gamma_j$. Along $Y(t) = B_\star + t u e_a^\top + O(t^2)$, we have $Z_j(Y(t)) = Z_j(B_\star) + t v_u e_a^\top + O(t^2)$, so $\tilde{y}_j^{\mathrm{sig}} = Z_j(Y(t))\gamma_j - t \gamma_{j,a} v_u + O(t^2)$. Let $H_j(Y(t)) := \mathbf{1} a_j^\top + Z_j(Y(t)) \Sigma_j(Y(t))^{-1} Z_j(Y(t))^\top \operatorname{diag}(a_j)$. Note that $(I_{k_j} - H_j(Y(t))) \tilde{y}_j^{\mathrm{sig}} = (I_{k_j} - H_j(Y(t)))(I_{k_j} - \mathbf{1}a_j^\top)\tilde{y}_j^{\mathrm{sig}}$ because $\mathbf{1}a_j^\top \tilde{y}_j^{\mathrm{sig}} = 0$. Since $(I_{k_j} - H_j(Y(t))) Z_j(Y(t)) = 0$ and $H_j(Y(t)) = H_j + O(t)$,
$$
r_j^{\mathrm{sig}}(Y(t)) = (I_{k_j} - H_j(Y(t))) \tilde{y}_j^{\mathrm{sig}} = -t \gamma_{j,a} (I_{k_j} - H_j) v_u + O(t^2).
$$
Therefore,
$$
F_{\mathrm{WLS}, j}^{\mathrm{sig}}(Y(t))
= N_j\, r_j^{\mathrm{sig}}(Y(t))^\top \operatorname{diag}(a_j)\, r_j^{\mathrm{sig}}(Y(t))
= t^2 N_j \gamma_{j,a}^2\, (u^\top \Sigma_{j,\perp \mid Z} u) + O(t^3).
$$
Differentiating twice at $t = 0$ yields $D^2 F_{\mathrm{WLS}, j}^{\mathrm{sig}}(B_\star)[u e_a^\top, u e_a^\top] = 2 N_j \gamma_{j,a}^2\, u^\top \Sigma_{j,\perp \mid Z} u$. $\square$

---

### Lemma 4 (Exact `LOO1-WLS` Quadratic-Form Decomposition, Uniform PSD Operator Sandwich, Cross-Term Variance Bound, and Noise-Factor Positivity)

**Assumptions and Notation.** Let $X = (x_1, \dots, x_n)^\top \in \mathbb{R}^{n \times d}$ and $y = f + \varepsilon \in \mathbb{R}^n$, where $f_i = g(B_\star^\top x_i)$ ($B_\star \in \mathrm{St}(d, m)$, $1 \le m < d$). Fix an iteration $k$ with active center set $\mathcal{A}_k \neq \emptyset$, kernel weights $w_{ji}^{(k)} \in [0, 1]$ supported on $\mathcal{I}_j^{(k)} := \{i \in \{1, \dots, n\} : w_{ji}^{(k)} > 0\}$ ($k_j := |\mathcal{I}_j^{(k)}| \ge 1$), center masses $N_j^{(k)} := \sum_{i \in \mathcal{I}_j^{(k)}} w_{ji}^{(k)} > 0$, total active mass $N_{\mathrm{tot}}^{(k)} := \sum_{j \in \mathcal{A}_k} N_j^{(k)} > 0$, ridge parameters $\tau_j \ge 0$, and leverage cap $\ell_{\max} \in (0, 1)$.

Define $a_{ji} := w_{ji}^{(k)} / N_j^{(k)} > 0$ on $\mathcal{I}_j^{(k)}$, $W_j := \operatorname{diag}(a_j)$, $\mu_j := \sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} x_i$, restriction operator $E_j : \mathbb{R}^n \to \mathbb{R}^{k_j}$ onto $\mathcal{I}_j^{(k)}$, and
$$
w_{\cdot i}^{(k)} := \sum_{j \in \mathcal{A}_k} w_{ji}^{(k)} \;\; (w_{ji}^{(k)} = 0 \text{ for } i \notin \mathcal{I}_j^{(k)}),
\qquad
n_{\mathrm{eff}}^{(k)} := \frac{(N_{\mathrm{tot}}^{(k)})^2}{\sum_{i=1}^n (w_{\cdot i}^{(k)})^2} \in [1, n],
\qquad
\mu_{\max}^{(k)} := \frac{\max_{1 \le i \le n} w_{\cdot i}^{(k)}}{N_{\mathrm{tot}}^{(k)}}.
$$
For any $Y \in \mathrm{St}(d, m)$, let $Z_j(Y) := (E_j X - \mathbf{1}\mu_j^\top) Y \in \mathbb{R}^{k_j \times m}$ with rows $z_{ji}^c(Y)^\top$, $G_j(Y) := Z_j(Y)^\top W_j Z_j(Y) + \tau_j I_m$, and $G_j(Y)^+$ its inverse (or Moore–Penrose pseudoinverse if $\tau_j = 0$ and $Z_j(Y)$ is rank-deficient). Define
$$
H_j(Y) := \mathbf{1} a_j^\top + Z_j(Y) G_j(Y)^+ Z_j(Y)^\top W_j,
\qquad
\ell_{ji}(Y) := [H_j(Y)]_{ii} = a_{ji} + a_{ji}\, z_{ji}^c(Y)^\top G_j(Y)^+ z_{ji}^c(Y),
$$
$$
\tilde{\ell}_{ji}(Y) := \min\bigl(\ell_{ji}(Y), \ell_{\max}\bigr),
\qquad
D_j(Y) := \operatorname{diag}\!\left(\frac{a_{ji}}{1 - \tilde{\ell}_{ji}(Y)}\right)_{i \in \mathcal{I}_j^{(k)}},
$$
$r_j(Y) := (I_{k_j} - H_j(Y)) E_j y = r_j^{\mathrm{sig}}(Y) + r_j^{\mathrm{noise}}(Y)$, and
$$
F_{\mathrm{LOO1}}^{(k)}(Y) := \sum_{j \in \mathcal{A}_k} N_j^{(k)} r_j(Y)^\top D_j(Y) r_j(Y),
\qquad
M_k(Y) := \sum_{j \in \mathcal{A}_k} N_j^{(k)} E_j^\top (I_{k_j} - H_j(Y))^\top D_j(Y) (I_{k_j} - H_j(Y)) E_j \in \mathbb{R}^{n \times n}.
$$

For Part 3 only, assume additionally that $\{w_{ji}^{(k)}\}$, $\mathcal{A}_k$, $\{\tau_j\}$, and $Y \in \mathrm{St}(d, m)$ are **deterministic given $X$** (independent of $\varepsilon$ conditional on $X$), and that conditional on $X$, $\varepsilon_1, \dots, \varepsilon_n$ are uncorrelated with mean zero and homoskedastic variance $\mathrm{Cov}(\varepsilon \mid X) = \sigma^2 I_n$ ($\sigma > 0$). (Parts 1 and 2 hold deterministically for any fixed realization.)

**Statement.**
1. **Exact Quadratic-Form Decomposition:** For every $Y \in \mathrm{St}(d, m)$,
   $$
   F_{\mathrm{LOO1}}^{(k)}(Y) = S_k(Y) + 2 C_k(Y) + Q_k(Y),
   $$
   where
   $$
   S_k(Y) := \sum_{j \in \mathcal{A}_k} N_j^{(k)} r_j^{\mathrm{sig}}(Y)^\top D_j(Y) r_j^{\mathrm{sig}}(Y) \ge 0,
   \quad
   C_k(Y) := \sum_{j \in \mathcal{A}_k} N_j^{(k)} r_j^{\mathrm{sig}}(Y)^\top D_j(Y) r_j^{\mathrm{noise}}(Y),
   \quad
   Q_k(Y) := \varepsilon^\top M_k(Y) \varepsilon.
   $$
2. **Uniform PSD Operator Sandwich:** Deterministically for all $Y \in \mathrm{St}(d, m)$, $\tau_j \ge 0$, and $\ell_{\max} \in (0, 1)$,
   $$
   0 \preceq M_k(Y) \preceq \frac{1}{1 - \ell_{\max}} \operatorname{diag}\!\bigl(w_{\cdot 1}^{(k)}, \dots, w_{\cdot n}^{(k)}\bigr),
   $$
   and consequently
   $$
   \|M_k(Y)\|_{\mathrm{op}} \le \frac{\max_{1 \le i \le n} w_{\cdot i}^{(k)}}{1 - \ell_{\max}} = \frac{\mu_{\max}^{(k)} N_{\mathrm{tot}}^{(k)}}{1 - \ell_{\max}},
   \qquad
   \|M_k(Y)\|_F \le \frac{\|w_\cdot^{(k)}\|_2}{1 - \ell_{\max}} = \frac{N_{\mathrm{tot}}^{(k)}}{(1 - \ell_{\max})\sqrt{n_{\mathrm{eff}}^{(k)}}}.
   $$
3. **Conditional Cross-Term Variance Bound and Homoskedastic Noise-Factor Identity/Positivity:** Under the additional conditional-noise assumptions above:
   - (a) *Exact cross-term variance bound:*
     $$
     \mathrm{Var}_\varepsilon\bigl(C_k(Y) \mid X\bigr)
     \le \sigma^2 \|M_k(Y)\|_{\mathrm{op}}\, S_k(Y)
     \le \frac{\sigma^2 \mu_{\max}^{(k)} N_{\mathrm{tot}}^{(k)}}{1 - \ell_{\max}} S_k(Y).
     $$
   - (b) *Exact noise expectation, 3-term identity, and positivity:* $\mathbb{E}_\varepsilon[Q_k(Y) / N_{\mathrm{tot}}^{(k)} \mid X] = \sigma^2 \rho_k(Y)$, where $\rho_k(Y) := \operatorname{tr}(M_k(Y)) / N_{\mathrm{tot}}^{(k)} \in [0, (1 - \ell_{\max})^{-1}]$ satisfies (suppressing argument $Y$ inside the brackets)
     $$
     \rho_k(Y) = 1 + \frac{1}{N_{\mathrm{tot}}^{(k)}} \sum_{j \in \mathcal{A}_k} N_j^{(k)} \!\left[ -\sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} \frac{\ell_{ji} - \tilde{\ell}_{ji}}{1 - \tilde{\ell}_{ji}} - \tau_j \sum_{i \in \mathcal{I}_j^{(k)}} a_{ji}^2 \|G_j(Y)^+ z_{ji}^c(Y)\|_2^2 + \sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} \frac{\tilde{\ell}_{ji}}{1 - \tilde{\ell}_{ji}} \Bigl(\sum_{l \in \mathcal{I}_j^{(k)}} H_{j,il}^2 - \ell_{ji}\Bigr) \right].
     $$
     Moreover,
     $$
     \rho_k(Y) \ge \frac{1}{N_{\mathrm{tot}}^{(k)}} \sum_{j \in \mathcal{A}_k} N_j^{(k)} \Bigl(1 - \sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} \ell_{ji}(Y)\Bigr)_+^2,
     $$
     which is strictly positive whenever at least one active center $j \in \mathcal{A}_k$ satisfies $\max_{i \in \mathcal{I}_j^{(k)}} a_{ji} < (m + 1)^{-1}$.

**Proof.**
*Part 1.* Since $a_j^\top \mathbf{1} = 1$ and $a_j^\top Z_j(Y) = 0$, the centered response is $(I_{k_j} - \mathbf{1} a_j^\top) E_j y$ and $Z_j(Y) G_j(Y)^+ Z_j(Y)^\top W_j (I_{k_j} - \mathbf{1} a_j^\top) = Z_j(Y) G_j(Y)^+ Z_j(Y)^\top W_j$, confirming $r_j(Y) = (I_{k_j} - H_j(Y)) E_j y = r_j^{\mathrm{sig}}(Y) + r_j^{\mathrm{noise}}(Y)$. Expanding $r_j(Y)^\top D_j(Y) r_j(Y)$ and summing over $j \in \mathcal{A}_k$ gives $F_{\mathrm{LOO1}}^{(k)}(Y) = S_k(Y) + 2 C_k(Y) + Q_k(Y)$ with $S_k(Y) \ge 0$.

*Part 2.* Fix $j \in \mathcal{A}_k$ and write $W_j^{1/2} H_j(Y) W_j^{-1/2} = P_{0,j} + P_{Z,j}(Y)$, where
$$
P_{0,j} := (W_j^{1/2} \mathbf{1})(W_j^{1/2}\mathbf{1})^\top,
\qquad
P_{Z,j}(Y) := W_j^{1/2} Z_j(Y) \bigl(Z_j(Y)^\top W_j Z_j(Y) + \tau_j I_m\bigr)^+ Z_j(Y)^\top W_j^{1/2}.
$$
Since $\|W_j^{1/2}\mathbf{1}\|_2^2 = 1$, $P_{0,j}$ is a rank-1 orthogonal projector ($0 \preceq P_{0,j} \preceq I_{k_j}$). Since $\mathbf{1}^\top W_j Z_j(Y) = 0$, $P_{0,j} P_{Z,j}(Y) = P_{Z,j}(Y) P_{0,j} = 0$. From the thin SVD $W_j^{1/2} Z_j(Y) = U \Sigma V^\top$ with singular values $\sigma_r \ge 0$, $P_{Z,j}(Y) = U \operatorname{diag}(\frac{\sigma_r^2}{\sigma_r^2 + \tau_j}) U^\top$ ($0/0 := 0$), so $0 \preceq P_{Z,j}(Y) \preceq I_{k_j}$. Thus $0 \preceq P_{0,j} + P_{Z,j}(Y) \preceq I_{k_j}$, confirming $\ell_{ji}(Y) = [P_{0,j} + P_{Z,j}(Y)]_{ii} \in [0, 1]$ and $0 \le \tilde{\ell}_{ji}(Y) \le \ell_{\max} < 1$. Hence $0 \preceq I_{k_j} - P_{0,j} - P_{Z,j}(Y) \preceq I_{k_j}$ and $W_j \preceq D_j(Y) \preceq (1 - \ell_{\max})^{-1} W_j$. For any $v \in \mathbb{R}^{k_j}$, setting $u := W_j^{1/2} v$ gives
$$
v^\top (I_{k_j} - H_j(Y))^\top D_j(Y) (I_{k_j} - H_j(Y)) v
\le \frac{1}{1 - \ell_{\max}} \bigl\|\bigl(I_{k_j} - P_{0,j} - P_{Z,j}(Y)\bigr) u\bigr\|_2^2
\le \frac{1}{1 - \ell_{\max}} v^\top W_j v.
$$
Multiplying by $N_j^{(k)} > 0$ and summing over $j \in \mathcal{A}_k$ (using $N_j^{(k)} E_j^\top W_j E_j = \operatorname{diag}(w_{j1}^{(k)}, \dots, w_{jn}^{(k)})$) yields $0 \preceq M_k(Y) \preceq B := \frac{1}{1 - \ell_{\max}} \operatorname{diag}(w_{\cdot 1}^{(k)}, \dots, w_{\cdot n}^{(k)})$. Immediately $\|M_k(Y)\|_{\mathrm{op}} \le \|B\|_{\mathrm{op}} = \frac{\mu_{\max}^{(k)} N_{\mathrm{tot}}^{(k)}}{1 - \ell_{\max}}$, and $\operatorname{tr}(M_k(Y)^2) = \operatorname{tr}(M_k(Y)^{1/2} M_k(Y) M_k(Y)^{1/2}) \le \operatorname{tr}(B^{1/2} M_k(Y) B^{1/2}) \le \operatorname{tr}(B^2)$ gives $\|M_k(Y)\|_F \le \|B\|_F = \frac{N_{\mathrm{tot}}^{(k)}}{(1 - \ell_{\max})\sqrt{n_{\mathrm{eff}}^{(k)}}}$. (Also $n_{\mathrm{eff}}^{(k)} \in [1, n]$ follows from $\sum_i (w_{\cdot i}^{(k)})^2 \le (\sum_i w_{\cdot i}^{(k)})^2 \le n \sum_i (w_{\cdot i}^{(k)})^2$.)

*Part 3.*
- (a) Set $v_j := \sqrt{N_j^{(k)}} D_j(Y)^{1/2} r_j^{\mathrm{sig}}(Y)$ and $A_j := \sqrt{N_j^{(k)}} D_j(Y)^{1/2} (I_{k_j} - H_j(Y)) E_j$. Stacking $v := [v_j]_{j \in \mathcal{A}_k}$ and $A := [A_j]_{j \in \mathcal{A}_k}$ gives $S_k(Y) = \|v\|_2^2$, $C_k(Y) = (A^\top v)^\top \varepsilon$, and $A^\top A = M_k(Y)$. Since $\mathrm{Cov}(\varepsilon \mid X) = \sigma^2 I_n$ and $(A, v)$ are deterministic given $X$, $\mathrm{Var}_\varepsilon(C_k(Y) \mid X) = \sigma^2 \|A^\top v\|_2^2 \le \sigma^2 \|A\|_{\mathrm{op}}^2 \|v\|_2^2 = \sigma^2 \|M_k(Y)\|_{\mathrm{op}} S_k(Y)$, and Part 2 gives the second inequality.
- (b) Since $\mathrm{Cov}(\varepsilon \mid X) = \sigma^2 I_n$, $\mathbb{E}_\varepsilon[Q_k(Y) \mid X] = \sigma^2 \operatorname{tr}(M_k(Y)) = \sigma^2 N_{\mathrm{tot}}^{(k)} \rho_k(Y)$, and Part 2 gives $\rho_k(Y) \in [0, (1 - \ell_{\max})^{-1}]$. Decomposing $D_j(Y) = W_j + \widetilde{D}_j(Y)$ with $\widetilde{D}_j(Y) := \operatorname{diag}(a_{ji} \frac{\tilde{\ell}_{ji}}{1 - \tilde{\ell}_{ji}})$, using $P_{0,j}^2 = P_{0,j}$, $P_{0,j} P_{Z,j} = 0$, and $P_{Z,j} - P_{Z,j}^2 = \tau_j W_j^{1/2} Z_j (G_j^+)^2 Z_j^\top W_j^{1/2}$ (verified from the thin SVD of $W_j^{1/2} Z_j$, including $\tau_j = 0$) gives
  $$
  \operatorname{tr}\!\bigl((I_{k_j} - H_j)^\top W_j (I_{k_j} - H_j)\bigr)
  = 1 - \sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} \ell_{ji} - \tau_j \sum_{i \in \mathcal{I}_j^{(k)}} a_{ji}^2 \|G_j^+ z_{ji}^c\|_2^2.
  $$
  Using $\sum_l (I_{k_j} - H_j)_{il}^2 = 1 - 2 \ell_{ji} + \sum_l H_{j,il}^2$,
  $$
  \operatorname{tr}\!\bigl((I_{k_j} - H_j)^\top \widetilde{D}_j (I_{k_j} - H_j)\bigr)
  = \sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} \frac{\tilde{\ell}_{ji}}{1 - \tilde{\ell}_{ji}} (1 - \ell_{ji})
  + \sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} \frac{\tilde{\ell}_{ji}}{1 - \tilde{\ell}_{ji}} \Bigl(\sum_{l \in \mathcal{I}_j^{(k)}} H_{j,il}^2 - \ell_{ji}\Bigr).
  $$
  Combining $\frac{\tilde{\ell}_{ji}(1 - \ell_{ji})}{1 - \tilde{\ell}_{ji}} - \ell_{ji} = -\frac{\ell_{ji} - \tilde{\ell}_{ji}}{1 - \tilde{\ell}_{ji}}$, multiplying by $N_j^{(k)} / N_{\mathrm{tot}}^{(k)}$, and summing over $j \in \mathcal{A}_k$ proves the 3-term identity. Finally, $D_j(Y) \succeq W_j$ implies $\operatorname{tr}(M_k(Y)) \ge \sum_{j \in \mathcal{A}_k} N_j^{(k)} \|A_j(Y) W_j^{1/2}\|_F^2$ where $A_j(Y) := I_{k_j} - P_{0,j} - P_{Z,j}(Y) \succeq 0$. By Cauchy–Schwarz with $\|W_j^{1/2}\|_F = 1$, $\|A_j(Y) W_j^{1/2}\|_F \ge \langle A_j(Y) W_j^{1/2}, W_j^{1/2}\rangle_F = 1 - \sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} \ell_{ji}(Y)$, giving the lower bound. Since $\operatorname{rank}(P_{0,j} + P_{Z,j}(Y)) \le m + 1$ and $P_{0,j} + P_{Z,j}(Y) \preceq I_{k_j}$, $\sum_i \ell_{ji}(Y) \le m + 1$, whence $\sum_i a_{ji} \ell_{ji}(Y) \le (m + 1)\max_i a_{ji} < 1$ whenever $\max_i a_{ji} < (m + 1)^{-1}$. $\square$

---

### Lemma 5 (Finite-Sample Anisotropic Ellipsoid Geometry, 5-Term Slope Decomposition, and Per-Axis Bias–Variance Bounds)

**Assumptions and Notation.** Let $X = (x_1, \dots, x_n)^\top \in \mathbb{R}^{n \times d}$ and $y_i = g(B_\star^\top x_i) + \varepsilon_i$ with $B_\star \in \mathrm{St}(d, m)$ ($1 \le m < d$) and $g \in C^2(\mathbb{R}^m)$. Fix a radial kernel $K : [0, \infty) \to [0, 1]$ satisfying $K(0) = 1$, $K$ non-increasing, and $K(t) = 0$ for all $t \ge 1$ (e.g., $K(t) = (1 - t^2)_+$). Fix $B_k = [b_{k,1}, \dots, b_{k,m}] \in \mathrm{St}(d, m)$, $1 = \ell_{k,1} \ge \dots \ge \ell_{k,m} > 0$, $h_k > 0$, $\alpha_k \in [0, 1]$, and effective half-axes $h_{k,a} := h_k / \sqrt{\ell_{k,a}}$, $h_{k,\perp} := h_k / \alpha_k$ (or $+\infty$ if $\alpha_k = 0$). For a center $c_j \in \mathbb{R}^d$, define $t_{ji}$ and $w_{ji} := K(t_{ji}) \in [0, 1]$ as in Section 1.1, and assume center $j$ is active: $\mathcal{I}_j := \{i : w_{ji} > 0\}$ has $k_j := |\mathcal{I}_j| \ge 1$ and $N_j := \sum_{i \in \mathcal{I}_j} w_{ji} > 0$. Set $a_{ji} := w_{ji} / N_j$, $a_{j,\max} := \max_{i \in \mathcal{I}_j} a_{ji}$, $\mu_j := \sum_{i \in \mathcal{I}_j} a_{ji} x_i$, $\Sigma_j := \sum_{i \in \mathcal{I}_j} a_{ji}(x_i - \mu_j)(x_i - \mu_j)^\top$.

For any $Y \in \mathrm{St}(d, m)$ and $\tau_j \ge 0$, define $z_{ji}(Y) := Y^\top(x_i - \mu_j)$, $\Sigma_j(Y) := Y^\top \Sigma_j Y$, $G_j(Y) := \Sigma_j(Y) + \tau_j I_m$ (assumed $\succ 0$), and $c_j(Y) := G_j(Y)^{-1} \sum_{i \in \mathcal{I}_j} a_{ji} z_{ji}(Y) \tilde{y}_{ji}$. Let $\bar{z}_j^\star := B_\star^\top \mu_j$, $\Delta_{ji}^\star := B_\star^\top(x_i - \mu_j)$, $\gamma_j(Y) := Y^\top B_\star \nabla g(\bar{z}_j^\star)$, $\|\sin\Theta(Y, B_\star)\|_2 := \|P_Y^\perp B_\star\|_2$, and
$$
\rho_{ji} := g(B_\star^\top x_i) - g(\bar{z}_j^\star) - \nabla g(\bar{z}_j^\star)^\top \Delta_{ji}^\star
= \int_0^1 (1 - s)\, (\Delta_{ji}^\star)^\top \nabla^2 g(\bar{z}_j^\star + s \Delta_{ji}^\star)\, \Delta_{ji}^\star \, ds.
$$
For Part 3 only, assume additionally that $(c_j, B_k, \ell_k, h_k, \alpha_k, \tau_j, Y)$ — and hence $\{w_{ji}\}$ and $\mathcal{I}_j$ — are deterministic functions of $X$ (independent of $\varepsilon$ conditional on $X$), and that conditional on $X$, $\mathbb{E}[\varepsilon_i \mid X] = 0$ and $\mathrm{Cov}(\varepsilon_i, \varepsilon_r \mid X) = \sigma_i^2 \delta_{ir}$ with $0 < \sigma_{j,\min}^2 \le \sigma_i^2 \le \sigma_{j,\max}^2$ for all $i \in \mathcal{I}_j$. (Parts 1 and 2 hold pathwise.)

**Statement.**
1. **Deterministic Ellipsoid Geometry and Effective Sample Size:**
   - (a) $N_j \le n_{\mathrm{eff}, j} := \bigl(\sum_{i \in \mathcal{I}_j} a_{ji}^2\bigr)^{-1} \le k_j$.
   - (b) For every $i \in \mathcal{I}_j$ and $a \in \{1, \dots, m\}$, $|\langle b_{k,a}, x_i - c_j\rangle| < h_{k,a}$ and $|z_{ji,a}(B_k)| = |\langle b_{k,a}, x_i - \mu_j\rangle| < 2 h_{k,a}$; if $\alpha_k > 0$, $\|P_{B_k}^\perp (x_i - c_j)\|_2 < h_{k,\perp}$ and $\|P_{B_k}^\perp (x_i - \mu_j)\|_2 < 2 h_{k,\perp}$.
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
     - *Misalignment leakage bias:* $|b_{j,\mathrm{leak}, a}| \le \sqrt{[G_j(Y)^{-1}]_{aa}}\, \sqrt{g_{j,\perp}^\top \Sigma_j g_{j,\perp}}$. In particular, for $Y = B_k$ and $\alpha_k > 0$, $g_{j,\perp}^\top \Sigma_j g_{j,\perp} \le \|g_{j,\perp}\|_2^2 h_{k,\perp}^2 \le \|\sin\Theta(B_k, B_\star)\|_2^2 \|\nabla g(\bar{z}_j^\star)\|_2^2\, h_{k,\perp}^2$.
     - *Local-linear curvature bias:* $|b_{j,\mathrm{curv}, a}| \le \sqrt{v_{j,a}^\top \Sigma_j(Y) v_{j,a}} \sqrt{\sum_{i \in \mathcal{I}_j} a_{ji} \rho_{ji}^2} \le \sqrt{[G_j(Y)^{-1}]_{aa}} \sqrt{\sum_{i \in \mathcal{I}_j} a_{ji} \rho_{ji}^2}$. When $Y = B_k = B_\star$:
       - If $\|\nabla^2 g(z)\|_2 \le L_2$ on $\mathrm{conv}\{B_\star^\top x_i : i \in \mathcal{I}_j\}$ ($L_2 \ge 0$), then $|b_{j,\mathrm{curv}, a}| \le L_2 \sqrt{[G_j(B_k)^{-1}]_{aa}} \sum_{q=1}^m h_{k,q} \sqrt{\Sigma_{j,qq}(B_k)} \le L_2 \sqrt{[G_j(B_k)^{-1}]_{aa}} \sum_{q=1}^m h_{k,q}^2$.
       - If $g(z) = \sum_{q=1}^m g_q(z_q)$ is additive with $\sup_{z_q \in \mathrm{conv}\{b_{\star,q}^\top x_i : i \in \mathcal{I}_j\}} |g_q''(z_q)| \le L_{2,q}$ ($L_{2,q} \ge 0$), then $|b_{j,\mathrm{curv}, a}| \le \sqrt{[G_j(B_k)^{-1}]_{aa}} \sum_{q=1}^m L_{2,q}\, h_{k,q}\, \sqrt{\Sigma_{j,qq}(B_k)} \le \sqrt{[G_j(B_k)^{-1}]_{aa}} \sum_{q=1}^m L_{2,q}\, h_{k,q}^2$.
3. **Finite-Sample Conditional Slope Variance and Gram-Inverse Bounds:** Under the additional conditional-noise assumptions above, define $V_{j,a}(Y) := \mathrm{Var}(c_{j,a}(Y) \mid X)$ and $\mathrm{SNR}_{j,a}^2(Y) := \gamma_{j,a}(Y)^2 / V_{j,a}(Y)$ (when $V_{j,a}(Y) > 0$). Then:
   - (a) *Exact variance and upper bound:*
     $$
     V_{j,a}(Y) = \sum_{i \in \mathcal{I}_j} a_{ji}^2 \sigma_i^2 (v_{j,a}^\top z_{ji}(Y))^2
     \le \sigma_{j,\max}^2\, a_{j,\max}\, v_{j,a}^\top \Sigma_j(Y) v_{j,a}
     \le \frac{\sigma_{j,\max}^2}{N_j} [G_j(Y)^{-1}]_{aa}.
     $$
   - (b) *Deterministic lower bounds on variance:* Whenever $v_{j,a}^\top \Sigma_j(Y) v_{j,a} > 0$,
     $$
     V_{j,a}(Y) \ge \sigma_{j,\min}^2 \frac{(v_{j,a}^\top \Sigma_j(Y) v_{j,a})^2}{\sum_{i \in \mathcal{I}_j} (v_{j,a}^\top z_{ji}(Y))^2}.
     $$
     For any $\delta \in (0, 1)$, letting $\mathcal{S}_j(\delta) := \{i \in \mathcal{I}_j : w_{ji} \ge \delta\}$,
     $$
     V_{j,a}(Y) \ge \frac{\sigma_{j,\min}^2\, \delta}{N_j} \left(v_{j,a}^\top \Sigma_j(Y) v_{j,a} - \sum_{i \in \mathcal{I}_j \setminus \mathcal{S}_j(\delta)} a_{ji} (v_{j,a}^\top z_{ji}(Y))^2\right).
     $$
   - (c) *Deterministic Gram-inverse lower bounds at $Y = B_k$:*
     $$
     [G_j(B_k)^{-1}]_{aa} \ge \frac{1}{\Sigma_{j,aa}(B_k) + \tau_j} > \frac{\ell_{k,a}}{h_k^2 + \tau_j \ell_{k,a}},
     $$
     $$
     v_{j,a}^\top \Sigma_j(B_k) v_{j,a}
     \ge \frac{\lambda_{\min}(\Sigma_j(B_k))}{\lambda_{\min}(\Sigma_j(B_k)) + \tau_j} \cdot \frac{1}{\Sigma_{j,aa}(B_k) + \tau_j}
     \ge \frac{\lambda_{\min}(\Sigma_j(B_k))}{\lambda_{\min}(\Sigma_j(B_k)) + \tau_j} \cdot \frac{\ell_{k,a}}{h_k^2 + \tau_j \ell_{k,a}},
     $$
     where when $\tau_j = 0$, $G_j(B_k) = \Sigma_j(B_k) \succ 0$ implies $\lambda_{\min}(\Sigma_j(B_k)) > 0$ and the ratio equals $1$.

**Proof.**
*Part 1.*
- (a) Since $0 < w_{ji} \le 1$ on $\mathcal{I}_j$, $\sum_i w_{ji}^2 \le \sum_i w_{ji} = N_j$, so $\sum_i a_{ji}^2 \le 1/N_j$ ($n_{\mathrm{eff},j} \ge N_j$). By Cauchy–Schwarz, $1 = (\sum_i a_{ji})^2 \le k_j \sum_i a_{ji}^2$, giving $n_{\mathrm{eff},j} \le k_j$.
- (b) For $i \in \mathcal{I}_j$, $w_{ji} > 0 \implies t_{ji} < 1$, so each nonnegative summand of $t_{ji}$ is $< 1$, giving the bounds around $c_j$. Since $\mu_j = \sum_i a_{ji} x_i$ is a convex combination of $\{x_i : i \in \mathcal{I}_j\}$, the triangle inequality gives the $2 h_{k,a}$ and $2 h_{k,\perp}$ bounds around $\mu_j$.
- (c) Since $\sum_i a_{ji}\|u_i - \bar{u}\|_2^2 \le \sum_i a_{ji}\|u_i\|_2^2$, applying this to $u_i = \langle b_{k,a}, x_i - c_j\rangle$ and $u_i = P_{B_k}^\perp(x_i - c_j)$ yields $\sum_a \frac{\Sigma_{j,aa}(B_k)}{h_{k,a}^2} + \frac{\alpha_k^2}{h_k^2}\operatorname{tr}(P_{B_k}^\perp \Sigma_j) \le \sum_i a_{ji} t_{ji} < 1$.

*Part 2.*
- (a) Since $\sum_i a_{ji} z_{ji}(Y) = 0$, constants drop out of $\sum_i a_{ji} z_{ji}(Y) \tilde{y}_{ji}$. Substituting $g(B_\star^\top x_i) = g(\bar{z}_j^\star) + \nabla g(\bar{z}_j^\star)^\top \Delta_{ji}^\star + \rho_{ji}$ and $\Delta_{ji}^\star = B_\star^\top Y z_{ji}(Y) + B_\star^\top P_Y^\perp(x_i - \mu_j)$, then left-multiplying by $G_j(Y)^{-1}$ and using $G_j(Y)^{-1}\Sigma_j(Y) = I_m - \tau_j G_j(Y)^{-1}$, yields the 5-term decomposition.
- (b) For $b_{j,\mathrm{ridge}, a} = -\tau_j e_a^\top G_j(Y)^{-1} \gamma_j(Y)$, Cauchy–Schwarz in the $G_j(Y)^{-1}$ inner product yields both bounds. For any scalar sequence $\{u_i\}$, Cauchy–Schwarz under $\{a_{ji}\}$ gives $|\sum_i a_{ji} (v_{j,a}^\top z_{ji}(Y)) u_i| \le \sqrt{v_{j,a}^\top \Sigma_j(Y) v_{j,a}} \sqrt{\sum_i a_{ji} u_i^2}$, with $v_{j,a}^\top \Sigma_j(Y) v_{j,a} \le [G_j(Y)^{-1}]_{aa}$ since $\Sigma_j(Y) \preceq G_j(Y)$. Setting $u_i = g_{j,\perp}^\top(x_i - \mu_j)$ gives the leakage bound (and for $Y = B_k$, $\alpha_k > 0$, $g_{j,\perp}^\top \Sigma_j g_{j,\perp} \le \|g_{j,\perp}\|_2^2 \operatorname{tr}(P_{B_k}^\perp \Sigma_j) \le \|g_{j,\perp}\|_2^2 h_{k,\perp}^2$ by Part 1(c)). Setting $u_i = \rho_{ji}$ gives the general curvature bound; when $Y = B_k = B_\star$, $\Delta_{ji}^\star = z_{ji}(B_k)$, so in the additive case $|\rho_{ji}| \le \frac{1}{2}\sum_q L_{2,q} z_{ji,q}(B_k)^2$, and Minkowski's inequality in $L^2(a_j)$ with Part 1(b)–(c) ($z_{ji,q}^4 \le 4 h_{k,q}^2 z_{ji,q}^2$, $\Sigma_{j,qq}(B_k) < h_{k,q}^2$) yields $\sqrt{\sum_i a_{ji} \rho_{ji}^2} \le \sum_q L_{2,q} h_{k,q}\sqrt{\Sigma_{j,qq}(B_k)} \le \sum_q L_{2,q} h_{k,q}^2$ (and identically for general $L_2$).

*Part 3.*
- (a) By Part 2(a) and conditional uncorrelatedness of $\{\varepsilon_i\}$, $V_{j,a}(Y) = \sum_i a_{ji}^2 \sigma_i^2 (v_{j,a}^\top z_{ji}(Y))^2 \le \sigma_{j,\max}^2 a_{j,\max} (v_{j,a}^\top \Sigma_j(Y) v_{j,a}) \le \frac{\sigma_{j,\max}^2}{N_j}[G_j(Y)^{-1}]_{aa}$ since $a_{j,\max} \le 1/N_j$.
- (b) Cauchy–Schwarz on $\mathcal{I}_j$ gives $(v_{j,a}^\top \Sigma_j(Y) v_{j,a})^2 \le (\sum_i a_{ji}^2 (v_{j,a}^\top z_{ji}(Y))^2)(\sum_i (v_{j,a}^\top z_{ji}(Y))^2)$, yielding the first bound. Restricting to $\mathcal{S}_j(\delta)$ where $a_{ji} \ge \delta / N_j$ gives the second.
- (c) Cauchy–Schwarz gives $1 = (e_a^\top G_j^{1/2} G_j^{-1/2} e_a)^2 \le (\Sigma_{j,aa}(B_k) + \tau_j)[G_j(B_k)^{-1}]_{aa}$, and Part 1(c) gives $\Sigma_{j,aa}(B_k) + \tau_j < h_k^2 / \ell_{k,a} + \tau_j$. For $v_{j,a}^\top \Sigma_j(B_k) v_{j,a}$, if $\tau_j = 0$ equality holds with ratio $1$; if $\tau_j > 0$, $G_j^{-1}\Sigma_j G_j^{-1} = G_j^{-1} - \tau_j G_j^{-2} \succeq (1 - \frac{\tau_j}{\lambda_{\min}(\Sigma_j) + \tau_j}) G_j^{-1} = \frac{\lambda_{\min}(\Sigma_j)}{\lambda_{\min}(\Sigma_j) + \tau_j} G_j^{-1}$. Taking the $(a, a)$ diagonal entry completes the proof. $\square$

---

## 4. Core Analytical Lemmas and Proofs of Main Theorems

### Lemma 6 (Held-Out `LOO1-WLS` Risk Concentration and Noise-Variance Sandwich)

**Statement.** Under the hypotheses of Theorem 1, there exists an event $\mathcal{E}_{\mathrm{risk}}$ with $\mathbb{P}(\mathcal{E}_{\mathrm{risk}} \mid X, y_{\mathcal{D}_1}) \ge 1 - \delta/2$ on which, simultaneously for all $k \in \mathcal{K}_{\mathrm{adm}}$:
1. $\frac{3}{4}\widetilde{S}_k + (1 - \eta_k(\delta))\sigma^2 \le \widetilde{R}_k \le \frac{5}{4}\widetilde{S}_k + (1 + \eta_k(\delta))\sigma^2$.
2. $c_-\, \sigma^2 \le \hat{\sigma}_{\mathrm{adm}}^2 \le c_+\, \sigma^2$, where $c_- = 1 - \eta_{\max}(\delta)$ and $c_+ = 1 + \eta_{\max}(\delta) + \frac{5}{4}\beta_\star$.

**Proof.**
Fix any $k \in \mathcal{K}_{\mathrm{adm}}$ (so $\rho_k \ge \rho_{\min} > 0$). Conditional on $(X, y_{\mathcal{D}_1})$, the $\mathcal{D}_2$-weights $\{w_{ji}^{(k)}\}$, active centers $\mathcal{A}_k$, ridge $\{\tau_j\}$, and basis $\widehat{B}_k$ are deterministic and independent of $\varepsilon_{\mathcal{D}_2}$. Applying Lemma 4(1) and Lemma 4(3)(b) on $\mathcal{D}_2$ yields
$$
\widetilde{R}_k
= \frac{F_{\mathrm{LOO1}}^{(k)}(\widehat{B}_k)}{N_{\mathrm{tot}}^{(k)} \rho_k}
= \widetilde{S}_k + \sigma^2 + \frac{2 C_k(\widehat{B}_k)}{N_{\mathrm{tot}}^{(k)} \rho_k} + \frac{Q_k(\widehat{B}_k) - \mathbb{E}[Q_k(\widehat{B}_k) \mid X, y_{\mathcal{D}_1}]}{N_{\mathrm{tot}}^{(k)} \rho_k},
$$
where $Q_k(\widehat{B}_k) = \varepsilon_{\mathcal{D}_2}^\top M_k(\widehat{B}_k) \varepsilon_{\mathcal{D}_2}$ and $\mathbb{E}[Q_k(\widehat{B}_k) \mid X, y_{\mathcal{D}_1}] = \sigma^2 \operatorname{tr}(M_k(\widehat{B}_k)) = \sigma^2 N_{\mathrm{tot}}^{(k)} \rho_k$.

*Step 1 (Quadratic term $Q_k$).* By Lemma 4(2),
$$
\frac{\|M_k(\widehat{B}_k)\|_F}{N_{\mathrm{tot}}^{(k)} \rho_k} \le \frac{1}{(1 - \ell_{\max})\rho_k \sqrt{n_{\mathrm{eff}}^{(k)}}},
\qquad
\frac{\|M_k(\widehat{B}_k)\|_{\mathrm{op}}}{N_{\mathrm{tot}}^{(k)} \rho_k} \le \frac{\mu_{\max}^{(k)}}{(1 - \ell_{\max})\rho_k}.
$$
Applying the Hanson–Wright inequality with $t_Q = K_\varepsilon^2 \sigma^2 \max\!\bigl(\sqrt{L / c_{\mathrm{HW}}}\, \|M_k\|_F,\; (L / c_{\mathrm{HW}})\|M_k\|_{\mathrm{op}}\bigr)$ where $L = \log(8(K+1)/\delta)$, we obtain with conditional probability at least $1 - \frac{\delta}{4(K+1)}$:
$$
\left|\frac{Q_k(\widehat{B}_k) - \mathbb{E}[Q_k(\widehat{B}_k) \mid X, y_{\mathcal{D}_1}]}{N_{\mathrm{tot}}^{(k)} \rho_k}\right|
\le \frac{K_\varepsilon^2 \sigma^2}{(1 - \ell_{\max})\rho_k} \left(\sqrt{\frac{L}{c_{\mathrm{HW}}\, n_{\mathrm{eff}}^{(k)}}} + \frac{\mu_{\max}^{(k)} L}{c_{\mathrm{HW}}}\right).
$$

*Step 2 (Cross term $C_k$).* From the proof of Lemma 4(3)(a), $C_k(\widehat{B}_k) = (A_k^\top v_k)^\top \varepsilon_{\mathcal{D}_2}$ with deterministic vector $A_k^\top v_k \in \mathbb{R}^{n_2}$ satisfying $\|A_k^\top v_k\|_2^2 \le \|M_k(\widehat{B}_k)\|_{\mathrm{op}} S_k(\widehat{B}_k) \le \frac{\mu_{\max}^{(k)} N_{\mathrm{tot}}^{(k)}}{1 - \ell_{\max}} S_k(\widehat{B}_k)$. By sub-Gaussian Hoeffding's inequality with $t_C = K_\varepsilon \sigma \|A_k^\top v_k\|_2 \sqrt{2 L}$, with conditional probability at least $1 - \frac{\delta}{4(K+1)}$:
$$
\left|\frac{2 C_k(\widehat{B}_k)}{N_{\mathrm{tot}}^{(k)} \rho_k}\right|
\le 2 K_\varepsilon \sigma \sqrt{\frac{2 \mu_{\max}^{(k)} L}{(1 - \ell_{\max})\rho_k}} \sqrt{\widetilde{S}_k}
\le \frac{1}{4}\widetilde{S}_k + \frac{8 K_\varepsilon^2 \sigma^2 \mu_{\max}^{(k)} L}{(1 - \ell_{\max})\rho_k},
$$
using $2 a b \le \frac{1}{4} a^2 + 4 b^2$ with $a = \sqrt{\widetilde{S}_k}$ and $b = K_\varepsilon \sigma \sqrt{2 \mu_{\max}^{(k)} L / ((1 - \ell_{\max})\rho_k)}$.

*Step 3 (Union bound and sandwich).* Since $|\mathcal{K}_{\mathrm{adm}}| \le K + 1$, a union bound over Steps 1 and 2 across all $k \in \mathcal{K}_{\mathrm{adm}}$ defines an event $\mathcal{E}_{\mathrm{risk}}$ with $\mathbb{P}(\mathcal{E}_{\mathrm{risk}} \mid X, y_{\mathcal{D}_1}) \ge 1 - \frac{2|\mathcal{K}_{\mathrm{adm}}|\delta}{4(K+1)} \ge 1 - \frac{\delta}{2}$. On $\mathcal{E}_{\mathrm{risk}}$, using $c_0 = \max(c_{\mathrm{HW}}^{-1/2}, c_{\mathrm{HW}}^{-1} + 8)$, the sum of the two deviation terms is bounded by $\frac{1}{4}\widetilde{S}_k + \eta_k(\delta)\sigma^2$, establishing Part 1.

For Part 2, since $\widetilde{S}_k \ge 0$ and $\eta_k(\delta) \le \eta_{\max}(\delta)$ for all $k \in \mathcal{K}_{\mathrm{adm}}$, taking the minimum over $k \in \mathcal{K}_{\mathrm{adm}}$ in Part 1 yields
$$
(1 - \eta_{\max}(\delta))\sigma^2 \le \min_{k \in \mathcal{K}_{\mathrm{adm}}} \widetilde{R}_k = \hat{\sigma}_{\mathrm{adm}}^2 \le \frac{5}{4}\min_{r \in \mathcal{K}_{\mathrm{adm}}} \widetilde{S}_r + (1 + \eta_{\max}(\delta))\sigma^2 = c_+\, \sigma^2. \qquad \square
$$

---

### Lemma 7 (PSD Operator Sandwich for Slope-Energy Noise Matrix $P_{k,a}$ and Observable Weak-Axis SNR Concentration)

**Statement.** Fix $k \in \{0, \dots, K\}$ with $\mathcal{A}_k \neq \emptyset$ and any axis $a \in \{1, \dots, m\}$. For each $j \in \mathcal{A}_k$, let $\mu_{k,j,a} := \gamma_{j,a}(\widehat{B}_k) + b_{j,\mathrm{ridge},a} + b_{j,\mathrm{leak},a} + b_{j,\mathrm{curv},a}$ be the deterministic expected slope from Lemma 5(2)(a), $\bar{\mu}_{k,a}^2 := \frac{1}{N_{\mathrm{tot}}^{(k)}} \sum_{j \in \mathcal{A}_k} N_j^{(k)} \mu_{k,j,a}^2$, and let $u_{k,j,a} \in \mathbb{R}^{n_2}$ have entries $a_{ji}(v_{j,a}^\top z_{ji}(\widehat{B}_k))$ for $i \in \mathcal{I}_j^{(k)}$ and $0$ otherwise. Define $U_{k,a} \in \mathbb{R}^{|\mathcal{A}_k| \times n_2}$ with rows $\sqrt{N_j^{(k)}} u_{k,j,a}^\top$, $m_{k,a} \in \mathbb{R}^{|\mathcal{A}_k|}$ with entries $\sqrt{N_j^{(k)}} \mu_{k,j,a}$, and $P_{k,a} := U_{k,a}^\top U_{k,a} \in \mathbb{R}^{n_2 \times n_2}$. Then:
1. **Exact decomposition and PSD operator sandwich (deterministic):**
   $$
   N_{\mathrm{tot}}^{(k)} \hat{E}_{k,a} = \|m_{k,a}\|_2^2 + 2 m_{k,a}^\top U_{k,a} \varepsilon_{\mathcal{D}_2} + \varepsilon_{\mathcal{D}_2}^\top P_{k,a} \varepsilon_{\mathcal{D}_2},
   \qquad
   \operatorname{tr}(P_{k,a}) = N_{\mathrm{tot}}^{(k)} \nu_{k,a},
   $$
   $$
   0 \preceq P_{k,a} \preceq \operatorname{diag}\!\bigl(s_{k,a,1}, \dots, s_{k,a,n_2}\bigr),
   $$
   where $s_{k,a,i} = \sum_{j \in \mathcal{A}_k} w_{ji}^{(k)} q_{j,a}$ and $q_{j,a} = v_{j,a}^\top \Sigma_j(\widehat{B}_k) v_{j,a}$. Consequently, whenever $\nu_{k,a} > 0$,
   $$
   \frac{\|P_{k,a}\|_{\mathrm{op}}}{N_{\mathrm{tot}}^{(k)} \nu_{k,a}} \le \zeta_{k,a}^{\mathrm{op}},
   \qquad
   \frac{\|P_{k,a}\|_F}{N_{\mathrm{tot}}^{(k)} \nu_{k,a}} \le \zeta_{k,a}^F.
   $$
2. **Simultaneous SNR concentration:** Under the hypotheses of Theorem 1, there exists an event $\mathcal{E}_{\mathrm{snr}}$ with $\mathbb{P}(\mathcal{E}_{\mathrm{snr}} \mid X, y_{\mathcal{D}_1}) \ge 1 - \delta/2$ on which, simultaneously for all $k \in \mathcal{K}_{\mathrm{adm}}$ and all $a \in \{1, \dots, m\}$ with $\nu_{k,a} > 0$,
   $$
   1 + \frac{3}{4}\mathrm{SNR}_{k,a}^2 - \xi_{k,a}(\delta)
   \le \frac{\hat{E}_{k,a}}{\sigma^2 \nu_{k,a}}
   \le 1 + \frac{5}{4}\mathrm{SNR}_{k,a}^2 + \xi_{k,a}(\delta).
   $$

**Proof.**
*Part 1.* By Lemma 5(2)(a), $c_{j,a}(\widehat{B}_k) = \mu_{k,j,a} + u_{k,j,a}^\top \varepsilon_{\mathcal{D}_2}$. Multiplying by $\sqrt{N_j^{(k)}}$ and taking the squared Euclidean norm over $j \in \mathcal{A}_k$ gives $N_{\mathrm{tot}}^{(k)} \hat{E}_{k,a} = \|m_{k,a} + U_{k,a}\varepsilon_{\mathcal{D}_2}\|_2^2 = \|m_{k,a}\|_2^2 + 2 m_{k,a}^\top U_{k,a} \varepsilon_{\mathcal{D}_2} + \varepsilon_{\mathcal{D}_2}^\top P_{k,a} \varepsilon_{\mathcal{D}_2}$. By Lemma 5(3)(a) (with $\sigma_i^2 = 1$), $\|u_{k,j,a}\|_2^2 = \sum_{i \in \mathcal{I}_j^{(k)}} a_{ji}^2 (v_{j,a}^\top z_{ji}(\widehat{B}_k))^2 = [V_j(\widehat{B}_k)]_{aa}$, so
$$
\operatorname{tr}(P_{k,a}) = \sum_{j \in \mathcal{A}_k} N_j^{(k)} \|u_{k,j,a}\|_2^2 = \sum_{j \in \mathcal{A}_k} N_j^{(k)} [V_j(\widehat{B}_k)]_{aa} = N_{\mathrm{tot}}^{(k)} \nu_{k,a}.
$$
Clearly $P_{k,a} = U_{k,a}^\top U_{k,a} \succeq 0$. For any $v \in \mathbb{R}^{n_2}$, Cauchy–Schwarz under the probability weights $\{a_{ji}\}_{i \in \mathcal{I}_j^{(k)}}$ yields
$$
(u_{k,j,a}^\top v)^2
= \left(\sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} (v_{j,a}^\top z_{ji}(\widehat{B}_k)) v_i\right)^2
\le \left(\sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} (v_{j,a}^\top z_{ji}(\widehat{B}_k))^2\right)\left(\sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} v_i^2\right)
= q_{j,a} \sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} v_i^2.
$$
Multiplying by $N_j^{(k)} > 0$, using $N_j^{(k)} a_{ji} = w_{ji}^{(k)}$, and summing over $j \in \mathcal{A}_k$ gives
$$
v^\top P_{k,a} v = \sum_{j \in \mathcal{A}_k} N_j^{(k)} (u_{k,j,a}^\top v)^2 \le \sum_{i \in \mathcal{D}_2} \left(\sum_{j \in \mathcal{A}_k} w_{ji}^{(k)} q_{j,a}\right) v_i^2 = v^\top \operatorname{diag}(s_{k,a,1}, \dots, s_{k,a,n_2}) v,
$$
proving $0 \preceq P_{k,a} \preceq S := \operatorname{diag}(s_{k,a,1}, \dots, s_{k,a,n_2})$. Immediately $\|P_{k,a}\|_{\mathrm{op}} \le \|S\|_{\mathrm{op}} = \max_{i \in \mathcal{D}_2} s_{k,a,i}$. For the Frobenius norm, $0 \preceq P_{k,a} \preceq S$ implies both $\operatorname{tr}(P_{k,a}^2) \le \operatorname{tr}(S^2) = \|s_{k,a}\|_2^2$ (as in Lemma 4(2)) and $\operatorname{tr}(P_{k,a}^2) \le \|P_{k,a}\|_{\mathrm{op}} \operatorname{tr}(P_{k,a}) \le (\max_i s_{k,a,i}) N_{\mathrm{tot}}^{(k)} \nu_{k,a}$. Dividing by $N_{\mathrm{tot}}^{(k)} \nu_{k,a} > 0$ gives the stated bounds.

*Part 2.* Fix $k \in \mathcal{K}_{\mathrm{adm}}$ and $a \in \{1, \dots, m\}$ with $\nu_{k,a} > 0$. Conditional on $(X, y_{\mathcal{D}_1})$, $m_{k,a}$, $U_{k,a}$, and $P_{k,a}$ are deterministic and independent of $\varepsilon_{\mathcal{D}_2}$, with $\mathbb{E}[\varepsilon_{\mathcal{D}_2}^\top P_{k,a} \varepsilon_{\mathcal{D}_2} \mid X, y_{\mathcal{D}_1}] = \sigma^2 \operatorname{tr}(P_{k,a}) = N_{\mathrm{tot}}^{(k)} \sigma^2 \nu_{k,a}$. Dividing Part 1 by $N_{\mathrm{tot}}^{(k)} \sigma^2 \nu_{k,a}$ gives
$$
\frac{\hat{E}_{k,a}}{\sigma^2 \nu_{k,a}} = 1 + \mathrm{SNR}_{k,a}^2 + \frac{2 m_{k,a}^\top U_{k,a} \varepsilon_{\mathcal{D}_2}}{N_{\mathrm{tot}}^{(k)} \sigma^2 \nu_{k,a}} + \frac{\varepsilon_{\mathcal{D}_2}^\top P_{k,a} \varepsilon_{\mathcal{D}_2} - N_{\mathrm{tot}}^{(k)} \sigma^2 \nu_{k,a}}{N_{\mathrm{tot}}^{(k)} \sigma^2 \nu_{k,a}}.
$$
- *Quadratic term:* By Hanson–Wright and Part 1 with $L_m = \log(8m(K+1)/\delta)$, with conditional probability at least $1 - \frac{\delta}{4m(K+1)}$:
  $$
  \left|\frac{\varepsilon_{\mathcal{D}_2}^\top P_{k,a} \varepsilon_{\mathcal{D}_2} - N_{\mathrm{tot}}^{(k)} \sigma^2 \nu_{k,a}}{N_{\mathrm{tot}}^{(k)} \sigma^2 \nu_{k,a}}\right|
  \le K_\varepsilon^2 \left(\sqrt{\frac{L_m}{c_{\mathrm{HW}}}}\, \zeta_{k,a}^F + \frac{L_m}{c_{\mathrm{HW}}}\, \zeta_{k,a}^{\mathrm{op}}\right).
  $$
- *Cross term:* Note that $\|U_{k,a}^\top m_{k,a}\|_2^2 \le \|U_{k,a} U_{k,a}^\top\|_{\mathrm{op}} \|m_{k,a}\|_2^2 = \|P_{k,a}\|_{\mathrm{op}} N_{\mathrm{tot}}^{(k)} \bar{\mu}_{k,a}^2 \le (N_{\mathrm{tot}}^{(k)} \nu_{k,a})^2 \sigma^2 \zeta_{k,a}^{\mathrm{op}} \mathrm{SNR}_{k,a}^2$. By sub-Gaussian Hoeffding's inequality, with conditional probability at least $1 - \frac{\delta}{4m(K+1)}$:
  $$
  \left|\frac{2 m_{k,a}^\top U_{k,a} \varepsilon_{\mathcal{D}_2}}{N_{\mathrm{tot}}^{(k)} \sigma^2 \nu_{k,a}}\right|
  \le 2 K_\varepsilon \sqrt{2 \zeta_{k,a}^{\mathrm{op}} L_m}\, \sqrt{\mathrm{SNR}_{k,a}^2}
  \le \frac{1}{4}\mathrm{SNR}_{k,a}^2 + 8 K_\varepsilon^2 \zeta_{k,a}^{\mathrm{op}} L_m.
  $$
Taking a union bound over at most $m(K+1)$ pairs $(k, a)$ defines $\mathcal{E}_{\mathrm{snr}}$ with $\mathbb{P}(\mathcal{E}_{\mathrm{snr}} \mid X, y_{\mathcal{D}_1}) \ge 1 - \frac{\delta}{2}$. On $\mathcal{E}_{\mathrm{snr}}$, combining both bounds with $c_0 = \max(c_{\mathrm{HW}}^{-1/2}, c_{\mathrm{HW}}^{-1} + 8)$ yields Part 2. $\square$

---

### Proof of Theorem 1

Set $\mathcal{E}_\delta := \mathcal{E}_{\mathrm{risk}} \cap \mathcal{E}_{\mathrm{snr}}$. By Lemmas 6 and 7 and a union bound, $\mathbb{P}(\mathcal{E}_\delta \mid X, y_{\mathcal{D}_1}) \ge 1 - \delta$. Work on $\mathcal{E}_\delta$ throughout.

1. **Noise-variance sandwich:** Direct from Lemma 6(2). When $\eta_{\max}(\delta) \le \frac{1}{4}$ and $\beta_\star \le \frac{1}{4}$, $c_- \ge 1 - \frac{1}{4} = \frac{3}{4}$ and $c_+ \le 1 + \frac{1}{4} + \frac{5}{16} = \frac{25}{16}$.
2. **Weak-axis SNR guard soundness:** For any $k \in \mathcal{K}_{\mathrm{adm}}$, we have $\nu_{k,m} > 0$, so Lemma 7(2) and Part 1 ($c_- \sigma^2 \le \hat{\sigma}_{\mathrm{adm}}^2 \le c_+ \sigma^2$, with $c_- \ge \frac{3}{4} > 0$) give
   $$
   \frac{1 + \frac{3}{4}\mathrm{SNR}_{k,m}^2 - \xi_{k,m}(\delta)}{c_+}
   \le \widehat{F}_{k,m} = \frac{\hat{E}_{k,m}}{\sigma^2 \nu_{k,m}} \cdot \frac{\sigma^2}{\hat{\sigma}_{\mathrm{adm}}^2}
   \le \frac{1 + \frac{5}{4}\mathrm{SNR}_{k,m}^2 + \xi_{k,m}(\delta)}{c_-}.
   $$
   - If $\mathrm{SNR}_{k,m}^2 < \tau_{\mathrm{low}}(k) = \frac{4}{5}(c_-(1 + \tau_{\mathrm{snr}}) - 1 - \xi_{k,m}(\delta))$, then $1 + \frac{5}{4}\mathrm{SNR}_{k,m}^2 + \xi_{k,m}(\delta) < c_-(1 + \tau_{\mathrm{snr}})$, whence $\widehat{F}_{k,m} < 1 + \tau_{\mathrm{snr}}$ and $k \notin \mathcal{K}_{\mathrm{snr}}$.
   - If $\mathrm{SNR}_{k,m}^2 \ge \tau_{\mathrm{high}}(k) = \frac{4}{3}(c_+(1 + \tau_{\mathrm{snr}}) - 1 + \xi_{k,m}(\delta))$, then $1 + \frac{3}{4}\mathrm{SNR}_{k,m}^2 - \xi_{k,m}(\delta) \ge c_+(1 + \tau_{\mathrm{snr}})$, whence $\widehat{F}_{k,m} \ge 1 + \tau_{\mathrm{snr}}$ and $k \in \mathcal{K}_{\mathrm{snr}}$.
3. **Rejection of pure noise-floor overfitting:** By definition of $\gamma_n = \frac{2 c_0 K_\varepsilon^2}{1 - \ell_{\max}}$ and $\eta_k(\delta) = \frac{c_0 K_\varepsilon^2}{1 - \ell_{\max}} \psi_k(\delta)$, we have $\Delta_{\mathrm{tol}}(k, r) = 2 \hat{\sigma}_{\mathrm{adm}}^2 \bigl(\eta_k(\delta) + \eta_r(\delta)\bigr)$. Since $\hat{\sigma}_{\mathrm{adm}}^2 \ge c_- \sigma^2 \ge \frac{3}{4}\sigma^2$,
   $$
   \Delta_{\mathrm{tol}}(k, r) \ge \frac{3}{2}\,\sigma^2\bigl(\eta_k(\delta) + \eta_r(\delta)\bigr) \qquad \forall k, r \in \mathcal{K}_{\mathrm{adm}}.
   $$
   Now let $k, k' \in \mathcal{K}_{\mathrm{safe}}$ ($k < k'$) satisfy $\widetilde{S}_k \le \frac{4}{15}\Delta_{\mathrm{tol}}(k, k')$. By Lemma 6(1) and $\widetilde{S}_{k'} \ge 0$, $\sigma^2$ cancels identically in $\widetilde{R}_k - \widetilde{R}_{k'}$:
   $$
   \widetilde{R}_k - \widetilde{R}_{k'}
   \le \left[\frac{5}{4}\widetilde{S}_k + (1 + \eta_k(\delta))\sigma^2\right] - (1 - \eta_{k'}(\delta))\sigma^2
   = \frac{5}{4}\widetilde{S}_k + \sigma^2(\eta_k(\delta) + \eta_{k'}(\delta))
   \le \frac{1}{3}\Delta_{\mathrm{tol}}(k, k') + \frac{2}{3}\Delta_{\mathrm{tol}}(k, k')
   = \Delta_{\mathrm{tol}}(k, k').
   $$
   When $k' = k_{\min}$, this gives $\widetilde{R}_k \le \widetilde{R}_{k_{\min}} + \Delta_{\mathrm{tol}}(k, k_{\min})$, so $\widehat{k}_{\mathrm{safe}} \le k$ by minimality.
4. **Signal-risk oracle inequality:** Set $\widehat{k} := \widehat{k}_{\mathrm{safe}}$. By definition of $\widehat{k}_{\mathrm{safe}}$ and $k_{\min}$, for every $r \in \mathcal{K}_{\mathrm{safe}}$,
   $$
   \widetilde{R}_{\widehat{k}} \le \widetilde{R}_{k_{\min}} + \Delta_{\mathrm{tol}}(\widehat{k}, k_{\min}) \le \widetilde{R}_r + \Delta_{\mathrm{tol}}(\widehat{k}, k_{\min}).
   $$
   Applying Lemma 6(1) to both sides and cancelling $\sigma^2$ identically yields
   $$
   \frac{3}{4}\widetilde{S}_{\widehat{k}} \le \frac{5}{4}\widetilde{S}_r + \sigma^2(\eta_{\widehat{k}}(\delta) + \eta_r(\delta)) + \Delta_{\mathrm{tol}}(\widehat{k}, k_{\min}).
   $$
   Using $\eta_{\widehat{k}}(\delta) + \eta_r(\delta) \le 2\eta_{\max}(\delta)$ and $\Delta_{\mathrm{tol}}(\widehat{k}, k_{\min}) = 2 \hat{\sigma}_{\mathrm{adm}}^2 (\eta_{\widehat{k}}(\delta) + \eta_{k_{\min}}(\delta)) \le 4 c_+ \sigma^2 \eta_{\max}(\delta)$, multiplying by $\frac{4}{3}$ and minimizing over $r \in \mathcal{K}_{\mathrm{safe}}$ gives
   $$
   \widetilde{S}_{\widehat{k}} \le \frac{5}{3}\min_{r \in \mathcal{K}_{\mathrm{safe}}} \widetilde{S}_r + \frac{8}{3}(1 + 2 c_+)\,\sigma^2 \eta_{\max}(\delta). \qquad \square
   $$

---

### Lemma 8 (Exact Epanechnikov Mass–Volume Monotonicity, $\alpha$-Inflation, and Finite-Step Termination)

**Statement.** Consider the Epanechnikov kernel $K(t) = (1 - t^2)_+$ and target mass $N_{\mathrm{loc}} \in (1, n)$.
1. **Population monotonicity and orthogonal expansion (all $h_k, h_{k,\perp} > 0$):** Under the assumptions of Lemma 2(1) ($X_1, \dots, X_n \stackrel{\text{i.i.d.}}{\sim} N(0, I_d)$, $1 \le m < d$, deterministic $B_k$ independent of $X$), let $h_\perp := h / \alpha \in (0, \infty]$ and write $\overline{M}(h, \ell, \alpha)$ for the expected mass from Lemma 2(1).
   - Expected feasibility $\overline{M}(h, \ell, 0) \ge N_{\mathrm{loc}}$ requires $h \ge h_{\mathrm{feas}}(\ell, N_{\mathrm{loc}})$ (Lemma 2(1)).
   - Suppose $(h, \ell, \alpha)$ and $(h', \ell', \alpha')$ both satisfy $\overline{M} = N_{\mathrm{loc}}$ with interior solutions $\alpha, \alpha' \in (0, 1)$.
     - (a) *Shrinking $h$:* If $\ell' = \ell$ and $0 < h' < h$, then $h_\perp' > h_\perp$ and $\alpha' < \alpha$.
     - (b) *Inflating $\ell_m$:* If $h' = h$, $\ell_a' = \ell_a$ for $a < m$, and $0 < \ell_m < \ell_m' \le 1$, then $h_\perp' > h_\perp$ and $\alpha' < \alpha$ (conversely, decreasing $\ell_m$ forces $\alpha' > \alpha$ and $h_\perp' < h_\perp$, matching Lemma 1(4)(b) for Gaussian kernels). *(Note: Lemma 2(1)'s expected-mass formula holds for any $\ell \in (0, 1]^m$; if $\ell'$ is required to remain a sorted spectrum $1 = \ell_1 \ge \dots \ge \ell_m > 0$, restrict to $\ell_m' \le \ell_{m-1}$ for $m \ge 2$.)*
2. **Deterministic finite-step termination:** For any fixed dataset $X$ with centers $c_j = x_j$ ($j \in \mathcal{S}$), $h_k = h_0 a^{-k}$ ($a > 1$), and spectrum floor $\ell_{k,a} \ge \delta_0^\beta > 0$, if $\delta_{\min} := \inf_{k \ge 0} \min_{j \in \mathcal{S},\, i \neq j} \|B_k^\top (x_i - c_j)\|_2 > 0$, then for every $k \ge K_{\max} := \lceil \log_a(h_0 / (\delta_{\min} \delta_0^{\beta/2})) \rceil_+ + 1$ we have $\frac{1}{|\mathcal{S}|}\sum_{j \in \mathcal{S}} \sum_{i=1}^n w_{ji}^{(k)}(\alpha = 0) = 1 < N_{\mathrm{loc}}$, triggering `local_mass_limit`.

**Proof.**
*Part 1.* The feasibility cutoff $h \ge h_{\mathrm{feas}}(\ell, N_{\mathrm{loc}})$ is Lemma 2(1). For monotonicity, define
$$
g(h, \ell, h_\perp) := \mathbb{E}\!\left[K\!\left(\sum_{a=1}^m \frac{2 \ell_a Z_a^2}{h^2} + \frac{2 W_\perp}{h_\perp^2}\right)\right],
$$
where $Z_1, \dots, Z_m \stackrel{\text{i.i.d.}}{\sim} N(0, 1)$ and $W_\perp \sim \chi^2_{d-m}$ ($d - m \ge 1$) are independent, so $\overline{M}(h, \ell, \alpha) = 1 + (n - 1) g(h, \ell, h / \alpha)$ by Lemma 2(1). Let $T(h, \ell, h_\perp) := \sum_{a=1}^m \frac{2\ell_a Z_a^2}{h^2} + \frac{2 W_\perp}{h_\perp^2}$. Because $(Z_1, \dots, Z_m, W_\perp)$ has a strictly positive density on $\mathbb{R}^m \times (0, \infty)$, $\mathbb{P}(T(h, \ell, h_\perp) < 1) > 0$. Since $K(t) = (1 - t^2)_+$ is non-increasing on $[0, \infty)$ and strictly decreasing on $[0, 1]$, any change that strictly increases $T$ a.s. strictly decreases $g$, and any change that strictly decreases $T$ a.s. strictly increases $g$:
- (a) If $0 < h' < h$ and $\ell' = \ell$, then $T(h', \ell, h_\perp) > T(h, \ell, h_\perp)$ a.s., so $g(h', \ell, h_\perp) < g(h, \ell, h_\perp) = g(h', \ell, h_\perp')$. Since $h_\perp \mapsto g(h', \ell, h_\perp)$ is strictly increasing, we must have $h_\perp' > h_\perp$, and therefore $\alpha' = h' / h_\perp' < h / h_\perp = \alpha$.
- (b) If $h' = h$, $\ell_a' = \ell_a$ ($a < m$), and $\ell_m' > \ell_m$, then $T(h, \ell', h_\perp) > T(h, \ell, h_\perp)$ a.s., so $g(h, \ell', h_\perp) < g(h, \ell, h_\perp) = g(h, \ell', h_\perp')$, forcing $h_\perp' > h_\perp$ and $\alpha' = h / h_\perp' < h / h_\perp = \alpha$.

*Part 2.* For $k \ge K_{\max}$, $h_k = h_0 a^{-k} < \delta_{\min} \delta_0^{\beta/2}$. At $\alpha = 0$, for every $j \in \mathcal{S}$ and $i \neq j$,
$$
t_{ji}^{(k)}(0) = \sum_{a=1}^m \frac{\ell_{k,a} \langle b_{k,a}, x_i - c_j\rangle^2}{h_k^2} \ge \frac{\delta_0^\beta \|B_k^\top (x_i - c_j)\|_2^2}{h_k^2} \ge \frac{\delta_0^\beta \delta_{\min}^2}{h_k^2} > 1,
$$
so $w_{ji}^{(k)}(0) = K(t_{ji}^{(k)}(0)) = 0$. Only $i = j$ survives ($w_{jj}^{(k)}(0) = K(0) = 1$), giving average mass $1 < N_{\mathrm{loc}}$. $\square$

---

### Lemma 9 (Coupled Subcritical Spectrum–Bandwidth–Noise Recursion)

**Motivation / Bridge to `LOO1-WLS-ADP`.** In the subcritical spectrum update, $\ell_{k+1,a} = \max(s_{k,a}/s_{k,1}, \delta_0)^\beta$ where $s_{k,a}^2 / N_{\mathrm{tot}}^{(k)}$ are the eigenvalues of $\frac{1}{N_{\mathrm{tot}}^{(k)}} \sum_{j \in \mathcal{A}_k} N_j^{(k)} c_j(\widehat{B}_k) c_j(\widehat{B}_k)^\top$. By Lemma 7(1) (via Lemma 5(2)(a), (3)(a)), its $(a, a)$ expected diagonal entry is $\bar{\mu}_{k,a}^2 + \sigma^2 \nu_{k,a}$, where Lemmas 5(3)(b)–(c) and 2(2) give $\Sigma_{j,aa}(B_k) < h_k^2 / \ell_{k,a}$, $\overline{\Sigma}_{mm}^{\mathrm{pop}} \le \min(2, \kappa_m h_k^2 / \ell_{k,m})$, and $\nu_{k,a} \asymp \frac{1}{N_{\mathrm{loc}} \min(v_{\max}, c_K h_k^2 / \ell_{k,a})}$. This motivates the exact diagonal expected-energy map below.

**Statement.** Fix $\lambda_1 \ge \lambda_m > 0$, $\beta \in (0, 1)$, $\sigma^2 > 0$, $N_{\mathrm{loc}} > 0$, and constants $c_V, c_K, v_{\max} > 0$. Set $\ell_{\star,m} := (\lambda_m / \lambda_1)^{\beta/2} \in (0, 1]$, $\nu_1(h) := \frac{c_V}{N_{\mathrm{loc}} \min(v_{\max}, c_K h^2)}$, $\nu_m(\ell, h) := \frac{c_V}{N_{\mathrm{loc}} \min(v_{\max}, c_K h^2 / \ell)}$, and
$$
\Phi_h(\ell) := \left(\frac{\lambda_m + \sigma^2 \nu_m(\ell, h)}{\lambda_1 + \sigma^2 \nu_1(h)}\right)^{\beta/2}, \qquad \ell \in (0, 1].
$$
1. **Regime I ($c_K h^2 \ge v_{\max}$):** $\Phi_h(\ell)$ is constant in $\ell$, equal to $\bigl(\frac{\lambda_m + \sigma^2 c_V/(N_{\mathrm{loc}} v_{\max})}{\lambda_1 + \sigma^2 c_V/(N_{\mathrm{loc}} v_{\max})}\bigr)^{\beta/2} \in [\ell_{\star,m}, 1]$.
2. **Regime III ($c_K h^2 \le v_{\max} \ell_{\star,m}$, small-window regime):** Let $\kappa_h := \frac{c_V \sigma^2}{c_K N_{\mathrm{loc}} h^2} > 0$. Then on $[\ell_{\star,m}, 1]$, $\Phi_h(\ell) = \bigl(\frac{\lambda_m + \kappa_h \ell}{\lambda_1 + \kappa_h}\bigr)^{\beta/2}$, and:
   - (a) $\Phi_h$ maps $[\ell_{\star,m}, 1]$ into $[\ell_{\star,m}, 1]$ (and into $(\ell_{\star,m}, 1)$ if $\lambda_m < \lambda_1$).
   - (b) In log-coordinates $u = \log \ell \in [\log \ell_{\star,m}, 0]$, $\Phi_h$ is a **strict contraction** with
     $$
     0 < \frac{d}{du} \log \Phi_h(e^u) = \frac{\beta}{2} \cdot \frac{\kappa_h e^u}{\lambda_m + \kappa_h e^u} < \frac{\beta}{2} < \frac{1}{2}.
     $$
     Hence $\Phi_h$ has a **unique globally attracting fixed point** $\ell_m^{\mathrm{eq}}(h) \in [\ell_{\star,m}, 1]$ on $(0, 1]$.
   - (c) If $\lambda_m = \lambda_1$, then $\ell_m^{\mathrm{eq}}(h) \equiv 1$. If $\lambda_m < \lambda_1$, then $h \mapsto \ell_m^{\mathrm{eq}}(h)$ is **strictly decreasing** on $(0, \sqrt{v_{\max} \ell_{\star,m} / c_K}]$ (noise-induced inflation as $h \downarrow 0$), with
     $$
     \ell_m^{\mathrm{eq}}(h) = \ell_{\star,m}\!\left(1 + O\!\left(\frac{\sigma^2 \ell_{\star,m}}{N_{\mathrm{loc}} \lambda_m h^2}\right)\right) \quad \text{as } \frac{\kappa_h \ell_{\star,m}}{\lambda_m} \to 0,
     \qquad
     \lim_{h \downarrow 0} \ell_m^{\mathrm{eq}}(h) = 1.
     $$
3. *(Remark on Regime II, $v_{\max}\ell_{\star,m} < c_K h^2 < v_{\max}$):* In this intermediate band, $\nu_1(h)$ grows as $h^{-2}$ while $\nu_m(\ell, h)$ may remain saturated at $c_V/(N_{\mathrm{loc}} v_{\max})$, so $\Phi_h$ can dip slightly before entering Regime III's monotone inflation.

**Proof.**
Part 1 is immediate since $\min(v_{\max}, c_K h^2 / \ell) = v_{\max}$ for all $\ell \in (0, 1]$ when $c_K h^2 \ge v_{\max}$.

For Part 2, when $c_K h^2 \le v_{\max} \ell_{\star,m}$ and $\ell \in [\ell_{\star,m}, 1]$, we have $c_K h^2 / \ell \le v_{\max}$ and $c_K h^2 \le v_{\max}$, so $\sigma^2 \nu_1(h) = \kappa_h$ and $\sigma^2 \nu_m(\ell, h) = \kappa_h \ell$.
- (a) Since $\lambda_m \le \lambda_1$ and $\ell \le 1$, $\frac{\lambda_m + \kappa_h \ell}{\lambda_1 + \kappa_h} \le 1$ (strict when $\lambda_m < \lambda_1$). Also $\frac{\lambda_m + \kappa_h \ell}{\lambda_1 + \kappa_h} \ge \frac{\lambda_m}{\lambda_1} \iff \kappa_h(\lambda_1 \ell - \lambda_m) \ge 0$, which holds for all $\ell \ge \ell_{\star,m}$ because $\ell_{\star,m} = (\lambda_m/\lambda_1)^{\beta/2} \ge \lambda_m/\lambda_1$ (strictly $>$ when $\lambda_m < \lambda_1$ since $\beta/2 < 1$). Taking the $(\beta/2)$-th power gives $\Phi_h([\ell_{\star,m}, 1]) \subseteq [\ell_{\star,m}, 1]$ (and $\subseteq (\ell_{\star,m}, 1)$ if $\lambda_m < \lambda_1$).
- (b) Differentiating $\log \Phi_h(e^u) = \frac{\beta}{2}\log(\lambda_m + \kappa_h e^u) - \frac{\beta}{2}\log(\lambda_1 + \kappa_h)$ on $u \in [\log \ell_{\star,m}, 0]$ gives $\frac{d}{du}\log\Phi_h(e^u) = \frac{\beta}{2}\frac{\kappa_h e^u}{\lambda_m + \kappa_h e^u} \in (0, \frac{\beta}{2})$. By Banach's fixed-point theorem, $\Phi_h$ has a unique attracting fixed point $\ell_m^{\mathrm{eq}}(h) \in [\ell_{\star,m}, 1]$. Moreover, on the entire half-line $u \in (-\infty, 0]$ ($\ell = e^u \in (0, 1]$), $u \mapsto \log \Phi_h(e^u)$ is continuous, piecewise smooth, and satisfies $0 \le \frac{d}{du}\log \Phi_h(e^u) < \frac{\beta}{2}$ wherever $c_K h^2 / e^u \neq v_{\max}$ (the derivative is $0$ when $c_K h^2 / e^u > v_{\max}$ and $\frac{\beta}{2}\frac{\kappa_h e^u}{\lambda_m + \kappa_h e^u} < \frac{\beta}{2}$ when $c_K h^2 / e^u < v_{\max}$). Hence $u \mapsto \log \Phi_h(e^u)$ is a global contraction on $(-\infty, 0]$ with Lipschitz constant $\le \beta/2 < 1/2$, so $\ell_m^{\mathrm{eq}}(h)$ is the unique globally attracting fixed point on all of $(0, 1]$.
- (c) If $\lambda_m = \lambda_1$, $\ell_{\star,m} = 1$ and $\Phi_h(1) = 1$, so $\ell_m^{\mathrm{eq}}(h) \equiv 1$. If $\lambda_m < \lambda_1$, then $\ell_m^{\mathrm{eq}}(h) \in (\ell_{\star,m}, 1) \subset (\lambda_m/\lambda_1, 1)$. Define $G(\ell, \kappa) := \log \ell - \frac{\beta}{2}\log\frac{\lambda_m + \kappa \ell}{\lambda_1 + \kappa} = 0$. Then
  $$
  \frac{\partial G}{\partial \ell} = \frac{1}{\ell}\left(1 - \frac{\beta}{2}\frac{\kappa \ell}{\lambda_m + \kappa \ell}\right) > \frac{1 - \beta/2}{\ell} > 0,
  \qquad
  \frac{\partial G}{\partial \kappa} = -\frac{\beta}{2}\cdot\frac{\lambda_1 \ell - \lambda_m}{(\lambda_m + \kappa \ell)(\lambda_1 + \kappa)} < 0,
  $$
  since $\lambda_1 \ell > \lambda_m$. By the implicit function theorem, $\frac{d\ell_m^{\mathrm{eq}}}{d\kappa} = -\frac{\partial G/\partial \kappa}{\partial G/\partial \ell} > 0$. Because $\kappa_h \propto h^{-2}$ strictly increases as $h \downarrow 0$, $\ell_m^{\mathrm{eq}}(h)$ is strictly decreasing in $h$. As $\kappa_h \to \infty$, $\ell_m^{\mathrm{eq}}(h) \in [\ell_{\star,m}, 1]$ satisfies $\ell_m^{\mathrm{eq}}(h) = (\ell_m^{\mathrm{eq}}(h))^{\beta/2}(1 + O(\kappa_h^{-1}))$, so $(\ell_m^{\mathrm{eq}}(h))^{1 - \beta/2} \to 1$, whence $\ell_m^{\mathrm{eq}}(h) \to 1$. The small-$\kappa_h$ expansion follows from $\frac{\lambda_m + \kappa_h \ell}{\lambda_1 + \kappa_h} = \frac{\lambda_m}{\lambda_1}(1 + O(\kappa_h \ell / \lambda_m))$. $\square$

---

### Lemma 10 (Exact Disjoint-Cell Grassmannian One-Step Newton Noise-to-Curvature Ratio)

**Statement.** Consider $M \ge 1$ pairwise disjoint active neighborhoods $\mathcal{I}_1, \dots, \mathcal{I}_M \subset \{1, \dots, n\}$ ($k_j := |\mathcal{I}_j| \ge m + 2$) with uniform positive weights $w_{ji} = w_j \in (0, 1]$ on $\mathcal{I}_j$ (so $N_j = k_j w_j$ and $a_{ji} = 1/k_j$), deterministic given $X$. Assume for every $j \in \{1, \dots, M\}$ that $\tau_j = 0$, $\Sigma_j(B_\star) \succ 0$, the signal is locally linear on $\mathcal{I}_j$ with $\gamma_{j,m} \neq 0$, and conditional on $X$, $\varepsilon_1, \dots, \varepsilon_n \stackrel{\text{i.i.d.}}{\sim} N(0, \sigma^2)$ ($\sigma > 0$). Let $u \in S_\star^\perp$ ($\|u\|_2 = 1$), $d_{j,u} := u^\top \Sigma_{j,\perp \mid Z} u \ge 0$ (Lemma 3(3)), and assume $\sum_{j=1}^M N_j \gamma_{j,m}^2 d_{j,u} > 0$. Then:
1. **Exact conditional-on-$X$ one-step Newton ratio:**
   $$
   \mathrm{Ratio}(u)
   := \frac{\mathrm{Var}\!\left(\sum_{j=1}^M D F_{\mathrm{WLS}, j}(B_\star)[u e_m^\top] \,\Big|\, X\right)}{\left(\sum_{j=1}^M D^2 F_{\mathrm{WLS}, j}^{\mathrm{sig}}(B_\star)[u e_m^\top, u e_m^\top]\right)^2}
   = \frac{\sigma^2 \sum_{j=1}^M (N_j^2 / k_j)\, \gamma_{j,m}^2 \bigl(1 + \mathrm{SNR}_{j,m}^{-2}(B_\star)\bigr)\, d_{j,u}}{\left(\sum_{j=1}^M N_j \gamma_{j,m}^2 d_{j,u}\right)^2}.
   $$
2. **Non-asymptotic bandwidth lower bound (boxcar weights, constant slope):** If $w_j = 1$ ($N_j = k_j$, $k_{\max} := \max_j k_j$, $n_{\mathrm{tot}} := \sum_{j=1}^M k_j \le n$), $\gamma_{j,m} \equiv \gamma_m \neq 0$, and the neighborhoods are contained in the anisotropic ellipsoid $t_{ji} < 1$ of Lemma 5(1) at $B_k = B_\star$, then
   $$
   \mathrm{Ratio}(u)
   > \frac{\sigma^2}{\gamma_m^2 \sum_{j=1}^M k_j d_{j,u}} \left(1 + \frac{\sigma^2 \ell_{k,m}}{k_{\max} \gamma_m^2 h_k^2}\right).
   $$
   Moreover, for any orthonormal basis $\{u_1, \dots, u_{d-m}\}$ of $S_\star^\perp$ satisfying $\min_{1 \le r \le d-m} \sum_{j=1}^M k_j d_{j,u_r} > 0$ (equivalently, $\sum_{j=1}^M k_j \Sigma_{j,\perp \mid Z}$ is positive definite on $S_\star^\perp$, which requires $n_{\mathrm{tot}} - M(m+1) \ge d - m$), with $\bar{d}_{\max} := \max_{1 \le r \le d-m} \frac{1}{n_{\mathrm{tot}}} \sum_{j=1}^M k_j d_{j,u_r} > 0$:
   $$
   \sum_{r=1}^{d-m} \mathrm{Ratio}(u_r)
   > \frac{\sigma^2 (d - m)}{n_{\mathrm{tot}} \gamma_m^2 \bar{d}_{\max}} \left(1 + \frac{\sigma^2 \ell_{k,m}}{k_{\max} \gamma_m^2 h_k^2}\right).
   $$

**Proof.**
*Part 1.* Since $\mathcal{I}_1, \dots, \mathcal{I}_M$ are pairwise disjoint and $\varepsilon_1, \dots, \varepsilon_n$ are conditionally independent given $X$, the directional derivatives $D F_{\mathrm{WLS}, j}(B_\star)[u e_m^\top]$ are conditionally independent across $j$. For uniform weights $a_{ji} = 1/k_j$, $H_j$ is a symmetric orthogonal projector ($H_j^\top = H_j = H_j^2$), so
$$
\mathrm{Var}(L_{j,u}(\varepsilon) \mid X)
= \frac{\sigma^2}{k_j^2} v_u^\top (I_{k_j} - H_j)^2 v_u
= \frac{\sigma^2}{k_j} \cdot \frac{1}{k_j} v_u^\top (I_{k_j} - H_j) v_u
= \frac{\sigma^2}{k_j}\, d_{j,u}.
$$
When $d_{j,u} = 0$, $L_{j,u}(\varepsilon) = 0$ a.s. and both $D F_{\mathrm{WLS},j}$ and the $j$-th summand vanish. When $d_{j,u} > 0$, Lemma 3(2) (with exact equality for uniform weights) gives
$$
\mathrm{Var}\!\left(D F_{\mathrm{WLS}, j}(B_\star)[u e_m^\top] \,\Big|\, X\right)
= 4 N_j^2 \gamma_{j,m}^2 \bigl(1 + \mathrm{SNR}_{j,m}^{-2}(B_\star)\bigr) \frac{\sigma^2}{k_j} d_{j,u}.
$$
Summing over $j = 1, \dots, M$ and dividing by the squared total curvature $\bigl(\sum_{j=1}^M 2 N_j \gamma_{j,m}^2 d_{j,u}\bigr)^2 = 4\bigl(\sum_{j=1}^M N_j \gamma_{j,m}^2 d_{j,u}\bigr)^2$ from Lemma 3(3) cancels the factor $4$ identically and proves Part 1.

*Part 2.* For $w_j = 1$ ($N_j = k_j$, $a_{ji} = 1/k_j$, $\tau_j = 0$), Lemma 5(3)(a) gives $V_{j,m}(B_\star) = \frac{\sigma^2}{k_j} [\Sigma_j(B_\star)^{-1}]_{mm}$, and Lemma 5(3)(c) gives $[\Sigma_j(B_\star)^{-1}]_{mm} > \frac{\ell_{k,m}}{h_k^2}$. Hence $\mathrm{SNR}_{j,m}^{-2}(B_\star) = V_{j,m}(B_\star)/\gamma_m^2 > \frac{\sigma^2 \ell_{k,m}}{k_j \gamma_m^2 h_k^2} \ge \frac{\sigma^2 \ell_{k,m}}{k_{\max} \gamma_m^2 h_k^2}$ for every $j$. Substituting into Part 1 with $N_j^2 / k_j = k_j$ and $\gamma_{j,m} \equiv \gamma_m$ cancels one factor of $\gamma_m^2 \sum_j k_j d_{j,u} > 0$, yielding the bound on $\mathrm{Ratio}(u)$. Applying this to each $u_r$ (each denominator is strictly positive by hypothesis), summing over $r = 1, \dots, d - m$, and using $\sum_j k_j d_{j,u_r} \le n_{\mathrm{tot}} \bar{d}_{\max}$ gives the final inequality. $\square$

---

### Proof of Theorem 2

1. **Part 1** is Lemma 8(1)–(2) combined with Lemma 2(1).
2. **Part 2** is Lemma 9(2), bridged to `LOO1-WLS-ADP` via Lemmas 5(2)–(3) and 2(2), together with Fact 3 in the signal-dominated basin $h_k \gg h_{\mathrm{infl},m}$ where $\ell_{k,m} \approx \ell_{\star,m} > 0$ keeps local Gram matrices well-conditioned and population bias decays as $O(h_k^4)$. As $h_k$ drops into Regime III below $h_{\mathrm{infl},m}$, Lemma 9(2)(c) forces $\ell_m^{\mathrm{eq}}(h) \uparrow 1$, which by Lemma 8(1)(b) further increases $h_{k,\perp}$ and shrinks $h_{k,m} = h_k / \sqrt{\ell_{k,m}}$ faster than $h_k$.
3. **Part 3** follows directly from Lemma 10(1)–(2): the lower bound on $\sum_{r=1}^{d-m} \mathrm{Ratio}(u_r)$ explicitly separates the variance-doubling / $\ell_{k,m}$-inflation threshold $\frac{\sigma^2 \ell_{k,m}}{k_{\max} \gamma_m^2 h_k^2} = 1$ (where the inflation factor $1 + \mathrm{SNR}_{j,m}^{-2}$ exceeds $2$) from the deeper local perturbation breakdown threshold $\sum_{r=1}^{d-m} \mathrm{Ratio}(u_r) \ge 1$ at $h_k^2 / \ell_{k,m} \lesssim \frac{\sigma^4(d-m)}{n_{\mathrm{tot}} k_{\max} \gamma_m^4 \bar{d}_{\max}}$ (when $\frac{\sigma^2(d-m)}{n_{\mathrm{tot}} \gamma_m^2 \bar{d}_{\max}} < 1$). *(Aside: heuristically comparing $B_\star$ directly against a global $\pi/2$ swap $b_{\star,m} \mapsto u \in S_\star^\perp$ balances global signal loss $n_{\mathrm{tot}} \gamma_m^2 \bar{\Sigma}_{mm}$ against $M$-cell noise fitting $\Theta(\sigma^2 \sqrt{M(d-m)})$, suggesting an intermediate swap scale $\bar{\Sigma}_{mm} \asymp \frac{\sigma^2}{\gamma_m^2}\sqrt{\frac{d-m}{n_{\mathrm{tot}} N_{\mathrm{loc}}}}$ — the geometric mean of the variance-doubling scale $\frac{\sigma^2}{N_{\mathrm{loc}}\gamma_m^2}$ and the Assouad minimax rate $\frac{\sigma^2(d-m)}{n_{\mathrm{tot}}\gamma_m^2}$.)* Because Theorem 1(2) excludes any step whose $\mathrm{SNR}_{k,m}^2 < \tau_{\mathrm{low}}(k)$ (which scales as $\frac{4}{5}\tau_{\mathrm{snr}}$ for large $n_2$), choosing $\tau_{\mathrm{snr}} \ge 2$ halts the outer loop before crossing the variance-doubling boundary. $\square$

---

## 5. Numerical Sanity Checks (Non-Formal Verification)

*The following numerical experiments are independent sanity checks of the exact identities, inequalities, and monotonicities proved in Sections 3–4; no formal proof step depends on them.*

All four core theoretical checks were verified numerically in Python/NumPy (`check_p3.py`, fixed RNG seed `42`):

1. **PSD Operator Sandwich for $P_{k,a}$ (Lemma 7(1)):** On Gaussian design ($n_2 = 500, d = 25, m = 3$, $\ell = (1.0, 0.7, 0.35)$, $h = 1.2$, $\alpha = 0.08$, $\tau = 10^{-4}$, 200 centers, Epanechnikov kernel), the exact trace identity $\operatorname{tr}(P_{k,a}) = N_{\mathrm{tot}}^{(k)} \nu_{k,a}$ held to maximum relative error $2.81 \times 10^{-16}$, the PSD sandwich $0 \preceq P_{k,a} \preceq \operatorname{diag}(s_{k,a})$ held to maximum eigenvalue violation $8.02 \times 10^{-13}$, and both $\|P_{k,a}\|_{\mathrm{op}} / (N_{\mathrm{tot}}\nu_{k,a}) \le \zeta_{k,a}^{\mathrm{op}}$ and $\|P_{k,a}\|_F / (N_{\mathrm{tot}}\nu_{k,a}) \le \sqrt{\zeta_{k,a}^{\mathrm{op}}}$ passed across all three axes.
2. **Exact Disjoint-Cell Grassmannian Newton Ratio (Lemma 10(1)):** On $M = 20$ disjoint uniform-weight cells ($k_j = 15, d = 12, m = 3, \sigma = 0.3, \gamma_m = 0.25$), the theoretical ratio $\mathrm{Ratio}(u)$ matched a $4000$-trial Monte Carlo estimate to $2.4\%$ relative error, and the Gram-inverse lower bound of Lemma 5(3)(c) held at every cell.
3. **Coupled Subcritical Spectrum Recursion (Lemma 9):** For $\lambda_1 = 1.0, \lambda_m = 0.06, \beta = 0.5, c_V = 1.0, c_K = 0.2, v_{\max} = 1.0, N_{\mathrm{loc}} = 30, \sigma^2 = 0.09$: finite-difference log-Lipschitz slopes in Regime III satisfied $0 < \frac{d}{du}\log \Phi_h(e^u) < \beta/2 = 0.25$; $\ell_m^{\mathrm{eq}}(h)$ increased strictly as $h \downarrow 0$ and approached $1$; and for $\lambda_m = \lambda_1$, $\ell_m^{\mathrm{eq}}(h) \equiv 1.0$.
4. **Epanechnikov Mass-Constraint Monotonicity (Lemma 8(1)):** Using $40{,}000$-sample Monte Carlo evaluation of $\overline{M}$ at $(d, m) = (25, 3)$ and target $N_{\mathrm{loc}} = 30$ ($n = 1000$), shrinking $h \in \{2.5, 2.0, 1.5, 1.2\}$ at fixed $\ell = (1.0, 0.7, 0.35)$ and inflating $\ell_3 \in \{0.25, 0.35, 0.50, 0.80\}$ at fixed $h = 1.5$ both strictly increased $h_\perp$ and strictly decreased $\alpha$.

*(An additional diagnostic check on $\mathrm{Add}(25, 3)$, seed 7, was included in the script to inspect sample-split trajectories of $\widehat{R}_k$ and $\hat{E}_{k,3}$ on $\mathcal{D}_2$.)*

---

## 6. Scope Limitations, Technical Hygiene Notes, and Open Directions

To maintain complete transparency for domain-expert review, we record the exact scope boundaries and technical notes of the results above:

1. **Homoskedastic Noise Narrowing:** While the general problem formulation allows heteroskedastic errors $\mathrm{Cov}(\varepsilon_i, \varepsilon_r \mid X) = \sigma_i^2 \delta_{ir}$, Theorem 1 and Lemmas 6–7 require homoskedastic $\sigma^2$ so that $\sigma^2$ factors cleanly out of $\operatorname{tr}(M_k)$ and $\operatorname{tr}(P_{k,a})$ (and Lemma 10 requires homoskedastic Gaussian noise via Lemma 3). Under strong heteroskedasticity, Lemma 5(3) still bounds $V_{j,a}$, but $\rho_k$ would require local residual-variance weighting.
2. **Sample-Splitting vs. Unsplit $k \ge 1$ Adaptivity:** Theorem 1 applies strictly to the $\mathcal{D}_1$-fitted iterate $(\widehat{B}_k, h_k, \alpha_k, \ell_k)$ evaluated on the held-out split $\mathcal{D}_2$. Splitting halves the fitting sample size (a $2\times$ constant factor; in practice one may refit at $\widehat{k}_{\mathrm{safe}}$ on all $n$ points, though Theorem 1 does not cover the refit). Non-asymptotic concentration for unsplit adaptive $k \ge 1$ trajectories remains open.
3. **Expected-Slope Leakage/Curvature Contamination of $\mathrm{SNR}_{k,m}^2$:** In Lemma 7 and Theorem 1(2), $\mathrm{SNR}_{k,m}^2 = \bar{\mu}_{k,m}^2 / (\sigma^2 \nu_{k,m})$ is defined in terms of the full expected slope $\mu_{k,j,m} = \gamma_{j,m}(\widehat{B}_k) + b_{j,\mathrm{ridge},m} + b_{j,\mathrm{leak},m} + b_{j,\mathrm{curv},m}$ (Lemma 5(2)(a)). Consequently, when $\widehat{B}_k$ is strongly misaligned with $B_\star$ or when curvature bias is large, strong-axis leakage $b_{j,\mathrm{leak},m}$ or curvature bias $b_{j,\mathrm{curv},m}$ can inflate $\bar{\mu}_{k,m}^2$ above pure weak-axis signal energy $\gamma_{j,m}^2$, potentially causing false acceptance in $\mathcal{K}_{\mathrm{snr}}$.
4. **Diagonal & Disjoint-Cell Idealizations in Theorem 2:** Lemma 9 analyzes a diagonal expected-energy spectrum recursion (omitting off-diagonal cross-axis leakage from misaligned $B_k$), and Lemma 10 assumes pairwise disjoint uniform-weight neighborhoods with $\tau_j = 0$ and locally linear signal to invoke Lemma 3(2)–(3) with exact equality. Overlapping Epanechnikov neighborhoods introduce positive cross-center covariance of order $O(N_{\mathrm{loc}})$ in the numerator that scales similarly up to overlap constants.
5. **Fallback Behavior When $\mathcal{K}_{\mathrm{snr}} = \emptyset$:** If the weak axis is globally below the detection threshold at all admissible scales $k \in \mathcal{K}_{\mathrm{adm}}$, then $\mathcal{K}_{\mathrm{snr}} = \emptyset$ and $\widehat{k}_{\mathrm{safe}}$ falls back to $\mathcal{K}_{\mathrm{adm}}$, retaining the global signal-risk oracle inequality (Theorem 1(4)) and overfitting rejection (Theorem 1(3)) without weak-axis SNR guarantees.
6. **Calibration of $\gamma_n$:** In $\Delta_{\mathrm{tol}}(k, r)$, $\gamma_n = \frac{2 c_0 K_\varepsilon^2}{1 - \ell_{\max}}$ depends on the sub-Gaussian parameter $K_\varepsilon$ ($= 1$ for Gaussian noise) and the universal Hanson–Wright constant $c_0$ ($c_0 = 10$ for Gaussian noise via Laurent–Massart 2000).
7. **Technical Hygiene Clarifications:** Compared with preliminary notes, this exposition makes explicit (i) the basis positivity requirement $\min_r \sum_j k_j d_{j,u_r} > 0$ in Lemma 10(2) (preventing $0/0$ when $n_{\mathrm{tot}} - M(m+1) < d - m$), (ii) the off-event $\hat{\sigma}_{\mathrm{adm}}^2 = 0$ convention in Section 2.2, (iii) the sorted-spectrum range $\ell_m' \le \ell_{m-1}$ remark in Lemma 8(1)(b), (iv) the exact $O(k_j m^2)$ moment factorization for $\rho_k$ in Section 2.2, and (v) the corrected geometric-mean description in the non-blocking heuristic aside of Proof of Theorem 2(3).

---

## References

- Davis, C., & Kahan, W. M. (1970). The rotation of eigenvectors by a perturbation. III. *SIAM Journal on Numerical Analysis*, 7(1), 1–46.
- Fan, J., & Gijbels, I. (1996). *Local Polynomial Modelling and Its Applications*. Chapman & Hall.
- Goldenshluger, A., & Lepski, O. (2011). Bandwidth selection in kernel density estimation: oracle inequalities and adaptive minimax optimality. *The Annals of Statistics*, 39(3), 1608–1632.
- Hristache, M., Juditsky, A., Polzehl, J., & Spokoiny, V. (2001). Structure adaptive approach for dimension reduction. *The Annals of Statistics*, 29(6), 1537–1566.
- Laurent, B., & Massart, P. (2000). Adaptive estimation of a quadratic functional by model selection. *The Annals of Statistics*, 28(5), 1302–1338.
- Lepskii, O. V. (1991). On a problem of adaptive estimation in Gaussian white noise. *Theory of Probability & Its Applications*, 35(3), 454–466.
- Rudelson, M., & Vershynin, R. (2013). Hanson-Wright inequality and sub-Gaussian concentration. *Electronic Communications in Probability*, 18, 1–9.
- Ruppert, D., & Wand, M. P. (1994). Multivariate locally weighted least squares regression. *The Annals of Statistics*, 22(3), 1346–1370.
- Vershynin, R. (2018). *High-Dimensional Probability: An Introduction with Applications in Data Science*. Cambridge University Press.
- Wedin, P.-Å. (1972). Perturbation bounds in connection with singular value decomposition. *BIT Numerical Mathematics*, 12(1), 99–111.
- Xia, Y., Tong, H., Li, W. K., & Zhu, L.-X. (2002). An adaptive estimation of dimension reduction space. *Journal of the Royal Statistical Society: Series B*, 64(3), 363–410.
