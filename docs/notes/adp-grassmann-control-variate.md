# Orthogonal Mixture Control-Variate Debiasing for `ADP_Grassmann`

**Status:** Mathematical formalization (`[PROVED]` identities & theorems; `[VERIFIED_NUMERICALLY]` results linked in §6)  
**Scope:** Multi-index and single-index EDR estimation via `ADP_Grassmann` ([`ADP/solver/grassman.py`](../../ADP/solver/grassman.py)) preserving the first-derivative local approximation $\min_{c_j} \|I_j - U_j Y c_j\|_2^2$.

---

## 1. Problem Setup and Motivation

Consider the multi-index regression model from `multiindex.tex` and [`problem.md`](../../problem.md):
$$
Y_i = f(Y_\star^\top X_i) + \varepsilon_i, \qquad X_i \in \mathbb{R}^d, \quad Y_\star \in \mathrm{St}(d, m), \quad \mathbb{E}[\varepsilon_i \mid X] = 0, \quad \mathrm{Var}(\varepsilon_i \mid X) = \sigma^2.
$$
At outer iteration $k$ of structure-adaptive ADP, given centers $\{x_j\}_{j \in \mathcal{J}}$, localizing tensor $A_k$, kernel weights $w_{ij} = \mathcal{K}(\|A_k(X_i - x_j)\|^2)$, local mass $N_j = \sum_i w_{ij}$, normalized weights $a_{ji} = w_{ij}/N_j$, local weighted means $\bar{X}_j = \sum_i a_{ji} X_i$, $\bar{Y}_j = \sum_i a_{ji} Y_i$, and random unit directions $\Phi_j \in \mathbb{R}^{p \times d}$, the directional moment statistics are
$$
I_{j,\phi}(Y) = \sum_{i \in \mathcal{I}} a_{ji} (Y_i - \bar{Y}_j)\langle X_i - \bar{X}_j, \phi\rangle,
\qquad
U_{j,\phi}^\top = \sum_{i \in \mathcal{I}} a_{ji} (X_i - \bar{X}_j)^\top \langle X_i - \bar{X}_j, \phi\rangle = \phi^\top \Sigma_j.
$$
`ADP_Grassmann` minimizes the first-derivative Variable Projection objective on the Grassmannian $\mathrm{Gr}(d, m)$:
$$
F_{\mathrm{ADP}}(Y) = \sum_{j \in \mathcal{J}} N_j \min_{c_j \in \mathbb{R}^m} \| I_j(Y) - U_j Y c_j \|_2^2.
$$

### Why Naive Mixture Substitution Fails in `ADP_Grassmann` (`[PROVED]`)

1. **Linear collapse and $\mathrm{GL}(m)$-invariance:** For fixed $(I_j, U_j)$, replacing $c_j$ by a sum $\sum_{r=1}^R c_{j,r}$ satisfies $\sum_r U_j Y c_{j,r} = U_j Y (\sum_r c_{j,r})$, and any invertible transformation $Y \mapsto Y Q$ ($Q \in \mathrm{GL}(m)$) leaves $\min_{c_j} \|I_j - U_j Y c_j\|_2^2$ identically unchanged.
2. **Even-order blindness of $I_{j,\phi}$:** Because $\langle X_i - \bar{X}_j, \phi\rangle$ is odd in $\Delta X_i = X_i - \bar{X}_j$, under any centrally symmetric local weighted distribution $p_j(\Delta x) = p_j(-\Delta x)$, every even component $q(\Delta x) = q(-\Delta x)$ (in particular, the quadratic term $\frac{1}{2}\Delta x^\top Y H_j Y^\top \Delta x$) has zero expectation in $I_{j,\phi}$.
3. **Two mechanisms of curvature degradation in finite samples (`[PROVED]` under local Gaussianity):**
   Suppose the weighted local distribution in window $j$ is Gaussian, $X \sim \mathcal{N}(\mu_j, \Sigma_j)$. By Stein's lemma, for any smooth $f(Y_\star^\top x)$:
   $$
   \mathbb{E}_j\bigl[f(Y_\star^\top X)(X - \mu_j)\bigr] = \Sigma_j Y_\star\, \mathbb{E}_j[\nabla f(Y_\star^\top X)] =: \Sigma_j Y_\star c_j^{\mathrm{Stein}}.
   $$
   Thus, in population, curvature does not push $\mathbb{E}_j[I_j]$ outside $\mathrm{col}(U_j Y_\star)$; instead, it degrades estimation through two distinct effects:
   - **(A) Curvature pseudo-noise in finite samples:** Decomposing $f(Y_\star^\top X_i) = a_j^\star + (c_j^{\mathrm{lin},\star})^\top Y_\star^\top(X_i - \bar{X}_j) + R_{2,j}^\perp(Y_\star^\top X_i)$ where $R_{2,j}^\perp$ is orthogonal to $(1, Y_\star^\top(X_i - \bar{X}_j))$ under $a_{ji}$, the empirical residual inside window $j$ has effective variance
     $$
     \sigma_{\mathrm{eff},j}^2 = \sigma^2 + \mathrm{Var}_j\!\bigl(R_{2,j}^\perp(Y_\star^\top X)\bigr).
     $$
     At moderate/wide bandwidth $h_k$, curvature of strong nonlinear axes (e.g., $\sin(z_1), 0.5 z_2^2$) inflates $\sigma_{\mathrm{eff},j}^2 \gg \sigma^2$, injecting high-variance perturbations into all $d$ coordinates of $I_j$ and burying weak axes (e.g., $0.35\tanh(z_3)$).
   - **(B) Stein slope attenuation:** For oscillatory components $\sin(\omega z)$, $\|c_j^{\mathrm{Stein}}\|$ shrinks by $e^{-\frac{1}{2}\omega^2 h^2}$.

---

## 2. Construction: Orthogonal Mixture Control Variate

To reduce the curvature pseudo-noise (A) while **strictly preserving** the first-derivative `ADP_Grassmann` solver and introducing **zero anchor bias** toward the previous iterate $Y_k$:

At outer iteration $k$ with current basis $Y_k \in \mathrm{St}(d, m)$ and projections $z_i = Y_k^\top X_i \in \mathbb{R}^m$:

1. **Cross-fitted low-dimensional mixture surrogate $\hat{f}_k$:**
   Partition $\{1, \dots, n\}$ into $K$ folds. On each training complement $\mathcal{I}^{(-b)}$, fit a regularized mixture of simple basis functions in standardized coordinates $\tilde{z} \in \mathbb{R}^m$:
   $$
   \hat{f}_k^{(-b)}(z) = \gamma_0 + \sum_{r=1}^R \gamma_r \psi_r(\tilde{z}),
   $$
   combining low-degree polynomials (up to degree 2, capturing quadratic and bilinear interactions exactly) with $R$ Gaussian RBF centers, with ridge parameter $\lambda$ selected automatically via Generalized Cross-Validation (GCV) inside $\mathcal{I}^{(-b)}$. Evaluate out-of-fold predictions
   $$
   \hat{g}_i := \hat{f}_k^{(-b(i))}(Y_k^\top X_i), \qquad i = 1, \dots, n.
   $$
   Cross-fitting ensures $\hat{g}_i$ does not overfit observation noise $\varepsilon_i$ (i.e., $\mathrm{Cov}(\hat{g}_i, \varepsilon_i \mid X, Y_k) = 0$ for fixed $Y_k$).

2. **Local orthogonal nonlinear residual $\widehat{R}_{2,j}^\perp$:**
   In each window $j \in \mathcal{J}$, project $\hat{g}$ onto the local linear span $(1, z_i - \bar{z}_j)$ via weighted least squares:
   $$
   G_j = \sum_{i} a_{ji} (z_i - \bar{z}_j)(z_i - \bar{z}_j)^\top,
   \qquad
   \hat{c}_{j,g} = (G_j + \tau_j I_m)^{-1} \sum_i a_{ji} (z_i - \bar{z}_j)(\hat{g}_i - \bar{g}_j),
   $$
   and define the purely nonlinear orthogonal residual
   $$
   \widehat{R}_{2,j}^\perp(i) := (\hat{g}_i - \bar{g}_j) - \hat{c}_{j,g}^\top (z_i - \bar{z}_j).
   $$

3. **Optimal global variance-minimizing shrinkage $\eta^\star \in [0, 1]$:**
   Let $r_{ij}^{\mathrm{lin}} = (Y_i - \bar{Y}_j) - \hat{c}_{j,y}^\top (z_i - \bar{z}_j)$ be the local-linear WLS residual of $Y$ on $z = Y_k^\top X$. Choose the single global scalar $\eta^\star$ minimizing the total weighted squared residual $\sum_{j,i} w_{ij}(r_{ij}^{\mathrm{lin}} - \eta \widehat{R}_{2,j}^\perp(i))^2$ over $[0, \eta_{\max}]$:
   $$
   \eta^\star = \operatorname{clip}\!\left(
     \frac{\sum_{j \in \mathcal{J}} N_j \sum_i a_{ji}\, r_{ij}^{\mathrm{lin}}\, \widehat{R}_{2,j}^\perp(i)}
          {\sum_{j \in \mathcal{J}} N_j \sum_i a_{ji}\, (\widehat{R}_{2,j}^\perp(i))^2 + \epsilon},\;
     0,\; \eta_{\max}
   \right).
   $$
   When the true link is linear ($R_2 \equiv 0$) or $Y_k$ is uninformative, $\eta^\star \to 0$ automatically (safe fallback to standard `ADP_Grassmann`).

4. **Control-variate ADP moment $I_j^{\mathrm{cv}}$:**
   Define the curvature-cleaned local response $\widetilde{Y}_{ij} := Y_i - \eta^\star \widehat{R}_{2,j}^\perp(i)$ and pass $(I^{\mathrm{cv}}, U)$ to the **unmodified** `ADP_Grassmann` solver.

---

## 3. Exact Mathematical Properties

### Proposition 1 (Exact Moment Identity & Mean Preservation) `[PROVED]`
Let $Q_{j,\phi,i}$ be the centered directional weight operator from [`ADP/engine/common/statistic.py`](../../ADP/engine/common/statistic.py) such that $I_{j,\phi}(v) = \sum_i Q_{j,\phi,i} (v_i - \bar{v}_j)$ and $U_{j,\phi} = \sum_i Q_{j,\phi,i}(X_i - \bar{X}_j)^\top$. Then for every $j \in \mathcal{J}$ and every $\eta \in \mathbb{R}$:
$$
I_j^{\mathrm{cv}} := I_j(\widetilde{Y}_{\cdot, j}) = I_j(Y) - \eta\bigl(I_j(\hat{g}) - U_j Y_k \hat{c}_{j,g}\bigr),
$$
and the local weighted response mean is strictly preserved:
$$
\widetilde{S}_j := \sum_i a_{ji} \widetilde{Y}_{ij} = \sum_i a_{ji} Y_i = S_j.
$$
*Proof.* By linearity of $Q_{j,\phi,\cdot}$ and $\bar{z}_j = Y_k^\top \bar{X}_j$:
$$
\sum_i Q_{j,\phi,i}\widehat{R}_{2,j}^\perp(i)
= \sum_i Q_{j,\phi,i}(\hat{g}_i - \bar{g}_j) - \Bigl(\sum_i Q_{j,\phi,i}(X_i - \bar{X}_j)^\top\Bigr) Y_k \hat{c}_{j,g}
= I_{j,\phi}(\hat{g}) - U_{j,\phi} Y_k \hat{c}_{j,g}.
$$
Moreover, $\sum_i a_{ji} \widehat{R}_{2,j}^\perp(i) = \sum_i a_{ji}(\hat{g}_i - \bar{g}_j) - \hat{c}_{j,g}^\top \sum_i a_{ji}(z_i - \bar{z}_j) = 0$, hence $\widetilde{S}_j = S_j$. $\blacksquare$

*Note:* The identity holds identically for both `normalized=True` and `normalized=False` (where both $I_j$ and $U_j$ are scaled by $N_j$).

### Proposition 2 (Zero Anchor Bias under Local Conditional Linearity) `[PROVED]`
Fix any full-column-rank $Y_k \in \mathbb{R}^{d \times m}$ (possibly $Y_k \neq Y_\star$) and any deterministic square-integrable function $\hat{f}_k : \mathbb{R}^m \to \mathbb{R}$. Suppose the local weighted covariate distribution in window $j$ satisfies conditional linearity:
$$
\mathbb{E}_j\bigl[X - \mu_j \mid Z = z\bigr] = \Sigma_j Y_k (Y_k^\top \Sigma_j Y_k)^{-1} (z - \mu_{z,j}), \qquad Z = Y_k^\top X,
$$
(which holds **exactly** for any Gaussian/elliptical local weighted density, e.g., $X \sim \mathcal{N}(\mu, \Sigma)$ with a Gaussian kernel $w_{ij}$). Let $\widehat{R}_{2,j}^{\perp,\mathrm{pop}}(Z) = \hat{f}_k(Z) - \mathbb{E}_j[\hat{f}_k(Z)] - (c_{j,g}^{\mathrm{pop}})^\top (Z - \mu_{z,j})$ with $c_{j,g}^{\mathrm{pop}} = \mathrm{Cov}_j(Z)^{-1}\mathrm{Cov}_j(Z, \hat{f}_k(Z))$. Then
$$
\mathbb{E}_j\bigl[\widehat{R}_{2,j}^{\perp,\mathrm{pop}}(Y_k^\top X)\,(X - \mu_j)\bigr] = \mathbf{0} \in \mathbb{R}^d,
$$
and consequently $\mathbb{E}_j[I_j^{\mathrm{cv}}] = \mathbb{E}_j[I_j(Y)]$ for every $\eta \in \mathbb{R}$, regardless of the angle between $Y_k$ and $Y_\star$.

*Proof.* By the law of total expectation and conditional linearity:
$$
\mathbb{E}_j\bigl[\widehat{R}_{2,j}^{\perp,\mathrm{pop}}(Z)(X - \mu_j)\bigr]
= \mathbb{E}_j\bigl[\widehat{R}_{2,j}^{\perp,\mathrm{pop}}(Z)\,\mathbb{E}_j[X - \mu_j \mid Z]\bigr]
= \Sigma_j Y_k (Y_k^\top \Sigma_j Y_k)^{-1} \mathbb{E}_j\bigl[\widehat{R}_{2,j}^{\perp,\mathrm{pop}}(Z)(Z - \mu_{z,j})\bigr]
= \mathbf{0},
$$
where the final expectation vanishes identically by the normal equations defining $c_{j,g}^{\mathrm{pop}}$. $\blacksquare$

### Proposition 3 (Variance Reduction Guarantee) `[PROVED]`
At the optimal scalar $\eta^\star = \mathrm{Cov}_w(r^{\mathrm{lin}}, v) / \mathrm{Var}_w(v)$ (for $v = \widehat{R}_{2,j}^\perp$ with $\mathrm{Var}_w(v) > 0$), the weighted local-linear residual variance satisfies
$$
\mathrm{Var}_w(r^{\mathrm{lin}} - \eta^\star v) = \bigl(1 - \rho_w^2(r^{\mathrm{lin}}, v)\bigr)\,\mathrm{Var}_w(r^{\mathrm{lin}}) \le \mathrm{Var}_w(r^{\mathrm{lin}}).
$$

---

## 4. Assumptions, Scope Limits & Known Obstructions

The following limitations are **structural** and explicitly expected (do not overclaim beyond them):

1. **Pure-noise floor & `ADP_Grassmann` leverage overfitting (`[PROVED]`):** When $f$ is linear ($R_2 \equiv 0$), $\widehat{R}_{2,j}^\perp \equiv 0$, so $I_j^{\mathrm{cv}} \equiv I_j$. Control-variate debiasing **cannot** eliminate pure observation noise $\varepsilon_i$ (Assouad bound $\frac{\sigma^2(d-m)}{32 n \lambda_m}$), nor does it add LOO1 leverage correction or fix `select_step="best"` overfitting below $\sigma^2$. Its benefit on weak axes comes from reducing $\mathrm{Var}_j(R_2)$ of strong curved axes and enabling wider windows $h_k$.
2. **Epanechnikov boundary non-ellipticity (`[OPEN_GAP]`):** For compactly supported Epanechnikov weights on off-center Gaussian balls, $\mathbb{E}_j[X - \mu_j \mid Z]$ is only approximately linear (boundary truncation error); on Gaussian kernels with Gaussian $X$, Proposition 2 is exact.
3. **Stein slope attenuation on high frequencies (`[PROVED]`):** Because $\mathbb{E}_j[\widehat{R}_{2,j}^\perp (X - \mu_j)] = \mathbf{0}$, control-variate debiasing reduces curvature *variance* without undoing exponential slope attenuation $e^{-\frac{1}{2}\omega^2 h^2}$ on high-frequency links like $\sin(3z)$ at large $h$.
4. **Sequential dependence across outer steps:** Cross-fitting breaks dependence between $\hat{g}_i$ and $\varepsilon_i$ for fixed $Y_k$, though $Y_k$ itself depends on the full sample from step $k-1$.

---

## 5. Software Architecture

- Config: [`ADP/core/control_variate.py`](../../ADP/core/control_variate.py) (`ControlVariateConfig`, opt-in field `ADP_Config.control_variate`, default `None`).
- Implementation: [`ADP/engine/common/control_variate.py`](../../ADP/engine/common/control_variate.py):
  - `fit_cross_fitted_mixture(Z, Y, cfg, seed)` — K-fold cross-fitted polynomial+RBF surrogate with GCV ridge selection.
  - `calculate_control_variate_statistics(X, Y, g_hat, basis, weights, directions, ...)` — exact single-pass computation of $I_j^{\mathrm{cv}}, U_j$ and optimal shrinkage $\eta^\star$ via Proposition 1.
- Integration: [`ADP/engine/common/index_fit.py`](../../ADP/engine/common/index_fit.py) (active only when `config.control_variate is not None` and `outer_iteration >= cfg.min_step`; zero behavioral change otherwise).
- Unit tests: [`tests/test_control_variate.py`](../../tests/test_control_variate.py).

---

## 6. Empirical Verification (`[VERIFIED_NUMERICALLY]`)

Full reproducible benchmark and raw outputs: [`experiments/2026-12-15_adp-grassmann-control-variate/README.md`](../../experiments/2026-12-15_adp-grassmann-control-variate/README.md) (`outputs/results.json`, unit tests `tests/test_control_variate.py`).

Summary of key verified results:
- **Exact identities & unit properties:** `uv run pytest -q tests/test_control_variate.py` verifies Proposition 1 (`< 1e-11` agreement across dense/CSR, `normalized={False,True}`, `m={1,3}`), Proposition 2 (Monte Carlo zero anchor bias with off-center Gaussian kernel and wrong $Y_k$), linear auto-shutoff, and variance reduction.
- **Weak-axis benchmark `MI3-imbal-d25-s03` (10 seeds, $n=1000, d=25, \sigma=0.3$):**
  - `ADP_Grassmann`: $D_{\mathrm{sel}} = 0.426 \pm 0.102$ ($D_{\mathrm{ok}} = 0.413$), $A_{3,\mathrm{sel}} = 0.661 \pm 0.194$ ($A_{3,\mathrm{ok}} = 0.678$).
  - `ADP_Grassmann_CV`: $D_{\mathrm{sel}} = 0.384 \pm 0.056$ ($D_{\mathrm{ok}} = 0.354$), $A_{3,\mathrm{sel}} = 0.765 \pm 0.079$ ($A_{3,\mathrm{ok}} = 0.801$), wins 8/10 seeds, residual variance ratio `vr = 0.53`, $\bar\eta = 0.85$.
  - `ADP_Grassmann_OracleCV`: $D_{\mathrm{ok}} = 0.231$, $A_{3,\mathrm{ok}} = 0.934$ (and $D = 0.000$ at $\sigma = 0$), while `select_step="best"` drops it to $D_{\mathrm{sel}} = 0.390$ — confirming both the large curvature-pseudo-noise ceiling and the separate `select_step` bottleneck (`[OPEN_GAP]`).
- **High-dimensional multiplicative benchmark `MI2-mult-d40-t0` (5 seeds):** `ADP_Grassmann_CV` eliminates the seed-1 failure (`0.676 -> 0.056`), reducing mean $D_{\mathrm{sel}}$ from `0.189 ± 0.244` to `0.066 ± 0.009` (matching `OracleCV` `0.065 ± 0.008`).
- **No-regression & caveats:** Matches or slightly improves `MI2-add` (`d=20, 40`, $\tau \in \{0, 0.4\}$); on `MI2-mult-d20-t04`, $D_{\mathrm{ok}}$ ties (`0.078`) while $D_{\mathrm{sel}}$ slightly increases (`0.101 -> 0.108`). Runtime overhead is `~1.4×–1.7×`.
