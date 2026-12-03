# Problem Statement: Weak-Subspace Localization and Recovery in Multi-Index EDR (ADP / LOO1-WLS)

## 1. Statistical Model and Notation

Consider $n$ observations $(x_i, y_i)_{i=1}^n$ with $x_i \in \mathbb{R}^d$, $y_i \in \mathbb{R}$ from the multi-index regression model
$$
y_i = f(x_i) + \varepsilon_i, \qquad f(x) = g(B_\star^\top x),
\qquad \mathbb{E}[\varepsilon_i \mid X] = 0,
\qquad \mathrm{Cov}(\varepsilon_i, \varepsilon_r \mid X) = \sigma_i^2 \delta_{ir},
$$
where $B_\star \in \mathrm{St}(d, m) = \{Y \in \mathbb{R}^{d \times m} : Y^\top Y = I_m\}$ is an unknown orthonormal basis for the **Effective Dimension Reduction (EDR) subspace** $S_\star = \mathrm{col}(B_\star) \in \mathrm{Gr}(d, m)$, $1 \le m < d$, and $g : \mathbb{R}^m \to \mathbb{R}$ is an unknown smooth ($C^2$) link function.

Estimation accuracy for $\widehat{B} \in \mathrm{St}(d, m)$ is measured by the projector distance
$$
D(\widehat{P}, P_\star)
:= \frac{1}{\sqrt{2m}} \|\widehat{P} - P_\star\|_F
= \sqrt{\frac{1}{m}\sum_{a=1}^m \sin^2 \theta_a} \in [0, 1],
$$
where $\widehat{P} = \widehat{B}\widehat{B}^\top$, $P_\star = B_\star B_\star^\top$, and $\theta_1, \dots, \theta_m \in [0, \pi/2]$ are the principal angles between $\mathrm{col}(\widehat{B})$ and $S_\star$.

### Anisotropic ADP / `LOO1-WLS` Framework
At outer iteration $k$, localization around centers $c_1, \dots, c_J \in \mathbb{R}^d$ ($J \le n$) uses the anisotropic precision tensor
$$
A_k = h_k^{-2}\!\left[B_k \operatorname{diag}(\ell_k) B_k^\top + \alpha_k^2 (I_d - P_{B_k})\right],
$$
where $B_k \in \mathrm{St}(d, m)$ is the current basis, $\ell_k = (\ell_{k,1}, \dots, \ell_{k,m})$ with $1 = \ell_{k,1} \ge \ell_{k,2} \ge \dots \ge \ell_{k,m} > 0$ is the normalized anisotropy spectrum, $h_k > 0$ is the bandwidth (shrunk geometrically $h_{k+1} = h_k / a$, $a > 1$), and $\alpha_k \in [0, 1]$ is chosen by bisection to match a target average local kernel mass $N_{\mathrm{loc}}$.

For active centers $j \in \mathcal{A} = \{j : N_j > 0,\; k_j \ge k_{\min}\}$ with normalized kernel weights $a_{ji} = w_{ji} / N_j$, local weighted mean $\mu_j = \sum_i a_{ji} x_i$, local covariance $\Sigma_j = \sum_i a_{ji}(x_i - \mu_j)(x_i - \mu_j)^\top$, centered projections $Z_j(Y) = (X_{\mathcal{I}_j} - \mathbf{1}\mu_j^\top) Y$, and centered response $\tilde{y}_j = y_{\mathcal{I}_j} - \bar{y}_j \mathbf{1}$:
$$
G_j(Y) = Y^\top \Sigma_j Y + \tau_j I_m, \qquad
c_j(Y) = G_j(Y)^{-1} Z_j(Y)^\top A_j \tilde{y}_j, \qquad
r_j(Y) = \tilde{y}_j - Z_j(Y) c_j(Y),
$$
$$
\ell_{ji}(Y) = a_{ji} + a_{ji} z_{ji}(Y)^\top G_j(Y)^{-1} z_{ji}(Y), \qquad
\tilde\ell_{ji}(Y) = \min(\ell_{ji}(Y), \ell_{\max}),
$$
$$
F_{\mathrm{LOO1}}(Y) = \sum_{j \in \mathcal{A}} N_j \sum_{i \in \mathcal{I}_j} a_{ji} \frac{r_{ji}(Y)^2}{1 - \tilde\ell_{ji}(Y)}.
$$
The next basis $B_{k+1}$ minimizes $F_{\mathrm{LOO1}}(Y)$ on $\mathrm{Gr}(d, m)$, and the spectrum is updated via singular values $s_1 \ge \dots \ge s_m$ of the local gradient matrix as $\ell_{k+1,a} = (s_a / s_1)^\beta$ (subcritical $\beta \in (0, 1)$, default $\beta = 0.5$).

---

## 2. Established Facts (Assumed Known; Do Not Reprove)

1. **Assouad Minimax Lower Bound (Weak Linear Axis):** For $X \sim N(0, I_d)$, $\varepsilon_i \sim N(0, \sigma^2)$, $m - 1$ known strong axes and a weak linear component of amplitude $\varepsilon > 0$, any estimator $\widehat{P}$ satisfies
   $$
   \sup_{\tau} \mathbb{E}_\tau\!\Bigl[\sum_{a=1}^m \sin^2\theta_a\Bigr]
   \ge \min\!\left(\frac{1}{16},\; \frac{\sigma^2 (d - m)}{32\, n \varepsilon^2}\right).
   $$
2. **Elimination of Quadratic Spectrum Collapse:** Updating $\ell_{k+1,a} = (s_a/s_1)^2$ ($\beta = 2$) causes superexponential collapse $\ell_{k,m} \to 0$ when $\varepsilon < 2 s_1 h$ in the 1D quadratic model; subcritical $\beta \in (0, 1)$ eliminates collapse in that 1D recursion at fixed $(h, s_1)$.
3. **Population Consistency of Global Minimizer:** Under regularity conditions (A1)–(A3) with $\lambda_m(M_g^{\mathrm{pop}}) > 0$ and curvature bound $L_2$, any global minimizer $\widehat{Y}_{\mathrm{pop}}$ of $F_{\mathrm{WLS}}^{\mathrm{pop}}$ satisfies
   $$
   m\, D(P_{\widehat{Y}_{\mathrm{pop}}}, P_\star)^2
   \le \frac{L_2^2 \sum_{j=1}^J N_j^{\mathrm{pop}} r_{\parallel, j}^4}{\underline{\lambda}\, \lambda_m(M_g^{\mathrm{pop}})}.
   $$
4. **Exact 3-Term Noise Identity:** $\mathbb{E}_\varepsilon[F_{\mathrm{LOO1}}^{\mathrm{noise}}(Y) \mid X]$ equals $\sum_{j \in \mathcal{A}} N_j \bar\sigma_j^2$ up to explicit leverage-cap, ridge-defect, and off-diagonal leverage-variation terms.

---

## 3. The Core Open Problem: The Weak-Subspace Localization Paradox

Consider an **anisotropically imbalanced multi-index regime** where the population gradient second-moment matrix $G = \mathbb{E}[\nabla f(X)\nabla f(X)^\top] = B_\star \Lambda B_\star^\top$ has eigenvalues $\lambda_1 \ge \dots \ge \lambda_{m_1} \gg \lambda_{m_1+1} \ge \dots \ge \lambda_m > 0$, and the curvature scales along strong vs. weak axes differ sharply.

**Canonical Motivating Instance ($\mathrm{Add}(d, 3)$):**
$$
f(x) = \sin(z_1) + 0.5\, z_2^2 + 0.35 \tanh(z_3), \qquad Z = B_\star^\top X \sim N(0, I_3), \quad X \sim N(0, I_d), \quad \sigma = 0.3,
$$
at $(n, d) = (1000, 25)$ (gradient energy ratio $\lambda_{\max}/\lambda_{\min} \approx 17.6\times$, and $\mathrm{sech}^2(z_3)$ decays on tails).

Three coupled failure mechanisms remain unsolved in finite samples:

1. **Contradictory Per-Axis Bandwidth Requirements (Localization Paradox):**
   When $B_k \approx B_\star$, the effective window half-axis along $z_a$ is $h_{k,a} = h_k / \sqrt{\ell_{k,a}}$.
   - Along **strong nonlinear axes** ($z_1, z_2$), shrinking $h_k \downarrow 0.5$ is necessary to reduce local-linear Taylor bias $O(L_{2,a} h_{k,a}^2)$.
   - Along a **weak nearly-linear axis** ($z_3$), $0.35\tanh(z_3)$ has small curvature and small slope, so it requires a **wide window** $h_{k,3}$ to preserve local spread $\mathrm{Var}_{a_j}(z_3)$ and keep the weak slope detectable above noise $\sigma / \sqrt{N_{\mathrm{loc}}}$.
   - Empirically, under fixed target mass $N_{\mathrm{loc}} = 30$, weak-axis capture reaches $A_3 \in [0.77, 0.88]$ at intermediate scale $h_k \approx 1.0$, then collapses sharply as $h_k \downarrow 0.5$ because shrinking $h_k$ and adjusting $\alpha_k$ alters per-axis variance and drives weak-axis SNR below the detection threshold.

2. **Noise-Floor Overfitting in Empirical Step Selection:**
   Selecting the outer step via minimum empirical `LOO1-WLS` loss (`select_step="best"`) fails near the noise floor $\sum_j N_j \sigma^2$: e.g., on seed 7 of $\mathrm{Add}(25,3)$, at $k = 5$ ($h = 1.025$) the estimator achieves $A_3 = 0.497$, $\mathrm{EDR} = 0.4292$, $\mathrm{err} = 0.0870$, but at $k = 6$ ($h = 0.725$) a tiny empirical drop $\mathrm{err}: 0.0870 \to 0.0868$ (below $\sigma^2 = 0.09$) overfits noise along the weak axis and destroys $A_3: 0.497 \to 0.165$ ($\mathrm{EDR} = 0.5490$).

3. **Leakage Obstruction in Sequential Residual Deflation:**
   Estimating strong axes first and deflating residuals to recover the weak subspace fails whenever strong-axis angle error $\sin\theta_1$ is non-negligible (e.g., $\sin\theta_1 \approx 0.189$ leaks strong-axis signal energy of order $\lambda_1 \sin^2\theta_1$ into the residual, which can match or exceed $\lambda_m$).

---

## 4. Target Mathematical & Algorithmic Questions

A complete solution should address one or more of the following tightly linked goals with rigorous proofs (and, where helpful, Python/NumPy/SymPy numerical checks or counterexamples):

1. **Per-Axis Bias–Variance & SNR Theory for Anisotropic Localization:**
   Derive explicit finite-sample bounds for the per-axis signal-to-noise ratio $\mathrm{SNR}_a(h_k, \ell_k, \alpha_k)$ and local-linear bias $B_a(h_k, \ell_k, \alpha_k)$ along each index direction $a \in \{1, \dots, m\}$ inside the anisotropic kernel $A_k$. Characterize the exact phase boundary where shrinking a shared scalar $h_k$ with fixed $N_{\mathrm{loc}}$ necessarily degrades the weak axis $a = m$.

2. **Provably Sound Per-Axis Bandwidth Freezing / Decoupled Anisotropy Rule:**
   Design a data-driven rule (requiring **no** oracle knowledge of $B_\star$, $\sigma^2$, or $\lambda_m$) that determines **when to freeze or decouple the effective window width $h_{k,a} = h_k / \sqrt{\ell_{k,a}}$ for an individual axis $a$** once its marginal SNR approaches the noise floor, while allowing strong curved axes to continue shrinking. Prove a non-asymptotic recovery guarantee (or minimax-rate bound matching Assouad scaling $\frac{\sigma^2(d-m)}{n\lambda_m}$ up to bias and logarithmic terms) for the resulting estimator, OR prove a sharp impossibility result showing when no single-kernel metric $A_k$ can simultaneously achieve optimal rates on both strong curved and weak nearly-linear axes.

3. **Noise-Floor-Safe Outer-Loop Step Selection & Coupled Convergence:**
   Formulate a statistically justified outer-step selection / early-stopping criterion (replacing naive `argmin_k F_LOO1(B_k)`) that provably prevents weak-axis collapse caused by $O(\sigma^2 / n)$ empirical overfitting below the noise floor, and analyze stability/convergence of the coupled dynamics $(B_k, h_k, \alpha_k, \ell_k)$.

---

## 5. Constraints and Validation Context

- **No oracle parameters:** Any proposed stopping rule, spectrum update, or objective modification must estimate unknown quantities (such as local noise variance $\sigma^2$, per-axis curvature, or per-axis SNR) solely from $(X, y)$.
- **Algorithmic compatibility:** Prefer modifications compatible with the local-linear `LOO1-WLS-ADP` framework and $O(ndm)$ ambient-dimension computational scaling.
- **Reproducible testbed:** Numerical sanity checks and counterexample searches may use $\mathrm{Add}(25,3)$ ($n=1000, d=25, \sigma=0.3$), as well as stylized 2D/3D strong-plus-weak models $g(z_1, z_2) = g_1(z_1) + \varepsilon z_2$ or $g_1(z_1) + \frac{\varepsilon}{2} z_2^2$.
