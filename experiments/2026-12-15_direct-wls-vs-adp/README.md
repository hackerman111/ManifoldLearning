# Direct Local-Linear WLS (Without Average Derivative) vs ADP (Derivative Trick)

- **Date:** 2026-12-15
- **Git SHA:** `e6b4f0c` (working tree includes `ADP/solver/direct_wls.py` and `estimator="direct_wls"`)
- **Reproduce:**
  ```bash
  uv run pytest -q tests/test_direct_wls.py
  uv run python experiments/2026-12-15_direct-wls-vs-adp/scripts/run_comparison.py
  ```

## 1. Exact Mathematical Comparison

Both methods share the **identical** outer structure-adaptive loop from `multiindex.tex`:
same centers $x_j$, same local-linear PCA initialization $P_{\text{init}}$, same bandwidth schedule $h_k = h_0 / a^k$, same anisotropic tensor $A_k^2$ and bisection factor $\alpha_k/\rho_k$, same kernel weights $w_{ij}^{(k)} = \mathcal{K}(\|A_k(X_i - x_j)\|^2)$, and same stopping rule $\text{err}_k = \sum_{j \in J}(Y_{i(j)} - S_j^{(k)})^2$.

Let $\Sigma_j = \frac{1}{N_j}\sum_i w_{ij}(X_i - \bar{X}_j)(X_i - \bar{X}_j)^\top$ and $s_j = \frac{1}{N_j}\sum_i w_{ij}(X_i - \bar{X}_j)(Y_i - \bar{Y}_j)$.

- **With average derivative trick (ADP, `estimator="new"`):** draws $N_\Phi$ random unit directions $\Phi_j \in \mathbb{R}^{N_\Phi \times d}$, forms $I_j = \Phi_j s_j$ and $U_j = \Phi_j \Sigma_j$, and minimizes
  $$\sum_{j \in J} N_j \| \Phi_j (s_j - \Sigma_j B^\top c_j) \|_2^2.$$
  The normal-equation residual is weighted by $\Sigma_j (\Phi_j^\top \Phi_j) \Sigma_j$ (quadratic in $\Sigma_j$, plus Monte Carlo variance from $\Phi_j$).
- **Without average derivative (`estimator="direct_wls"`):** eliminates $a_j$ by centering and directly minimizes local-linear WLS
  $$\sum_{j \in J} \sum_{i \in I} w_{ij} \bigl( (Y_i - \bar{Y}_j) - (X_i - \bar{X}_j)^\top B^\top c_j \bigr)^2$$
  via the same alternating optimization (AO) with proximal penalty $\lambda \|B - P_{\text{init}}\|_F^2$ and SVD canonicalization of $J_{\text{EDR}} = \hat{B}^\top (\sum_j N_j \hat{c}_j \hat{c}_j^\top) \hat{B}$. No random directions $\Phi_j$ are used, and the normal equations are linear in $\Sigma_j$.

## 2. Empirical Results (`[VERIFIED_NUMERICALLY]`, 5 seeds, `outputs/results.json`)

Protocol: $n=1000$, $\sigma_X=1.0$, $N_J=250$, $\lambda=0.05$, `center_displacement=0.0`, `select_step="best"`.

### Single-index (higher $|\cos(\hat{\beta}, \beta^*)|$ is better)

| Case | Init | ADP_LSMR (best / time) | Direct_WLS (best / time) |
|---|---:|---:|---:|
| `SI-sin3-d10-t0` | 0.946 | `1.000 ± 0.000` (0.81s) | `1.000 ± 0.000` (0.44s) |
| `SI-sin3-d20-t0` | 0.424 | `0.757 ± 0.298` (1.33s) | **`0.895 ± 0.210`** (0.54s) |
| `SI-sin3-d40-t0` | 0.205 | `0.133 ± 0.102` (1.91s) | `0.185 ± 0.130` (0.70s) |
| `SI-sin3-d60-t0` | 0.211 | `0.323 ± 0.333` (2.65s) | `0.311 ± 0.366` (0.98s) |
| `SI-xsin3-d10-t0` | 0.981 | `1.000 ± 0.000` (0.83s) | `1.000 ± 0.000` (0.43s) |
| `SI-xsin3-d20-t0` | 0.656 | `1.000 ± 0.000` (1.46s) | `1.000 ± 0.000` (0.57s) |
| `SI-xsin3-d40-t0` | 0.285 | `0.505 ± 0.356` (2.06s) | **`1.000 ± 0.000`** (0.71s) |
| `SI-xsin3-d20-t04` | 0.785 | `0.999 ± 0.000` (1.19s) | `0.999 ± 0.000` (0.49s) |
| `SI-xsin3-d20-t04-s05` | 0.639 | **`0.788 ± 0.249`** (1.12s) | `0.749 ± 0.310` (0.46s) |
| `SI-sin3-d20-t04` | 0.971 | `0.999 ± 0.000` (1.12s) | `0.999 ± 0.000` (0.47s) |

### Multi-index (lower $D(\hat{P}, P^*)$ is better)

| Case | Init | ADP_LSMR | ADP_Grassmann | Direct_WLS | LOO1_WLS |
|---|---:|---:|---:|---:|---:|
| `MI2-add-d10-t0` | 0.101 | `0.016 ± 0.002` (0.87s) | `0.017 ± 0.002` (0.84s) | **`0.015 ± 0.002`** (0.42s) | `0.015 ± 0.002` (0.33s) |
| `MI2-add-d20-t0` | 0.294 | `0.024 ± 0.002` (1.27s) | `0.025 ± 0.001` (1.31s) | **`0.023 ± 0.002`** (0.55s) | `0.022 ± 0.002` (0.47s) |
| `MI2-add-d40-t0` | 0.508 | `0.037 ± 0.002` (2.26s) | `0.037 ± 0.002` (2.01s) | **`0.035 ± 0.003`** (0.86s) | `0.035 ± 0.005` (0.83s) |
| `MI2-add-d20-t04` | 0.167 | `0.057 ± 0.005` (1.52s) | `0.059 ± 0.008` (1.36s) | **`0.052 ± 0.004`** (0.60s) | `0.049 ± 0.005` (0.49s) |
| `MI2-mult-d10-t0` | 0.156 | `0.029 ± 0.007` (0.76s) | `0.029 ± 0.007` (0.82s) | **`0.027 ± 0.006`** (0.41s) | `0.027 ± 0.006` (0.32s) |
| `MI2-mult-d20-t0` | 0.615 | `0.047 ± 0.004` (1.46s) | `0.047 ± 0.002` (1.45s) | **`0.042 ± 0.004`** (0.59s) | `0.041 ± 0.005` (0.52s) |
| `MI2-mult-d40-t0` | 0.841 | `0.375 ± 0.348` (2.54s) | `0.189 ± 0.244` (1.94s) | **`0.069 ± 0.014`** (0.84s) | `0.066 ± 0.004` (1.11s) |
| `MI2-mult-d20-t04` | 0.324 | `0.100 ± 0.024` (1.41s) | `0.101 ± 0.022` (1.42s) | **`0.082 ± 0.017`** (0.58s) | `0.085 ± 0.019` (0.53s) |
| `MI3-imbal-d25-t0` | 0.580 | `0.493 ± 0.075` (5.88s) | `0.472 ± 0.075` (2.98s) | `0.516 ± 0.050` (1.14s) | **`0.446 ± 0.101`** (1.53s) |

## 3. Scope Limits & Open Gaps

- Tested on 5 seeds at $n=1000$, $d \le 60$, $m \le 3$, `center_displacement=0.0` (nonzero displacement $\nu=0.1$ with `h_min = 3/sqrt(n)` produces empty Epanechnikov neighborhoods in `ADP` and was disabled for both methods).
- On the imbalanced weak-axis benchmark `MI3-imbal-d25-t0`, plain `Direct_WLS` AO underperforms `LOO1_WLS` and `ADP_Grassmann`, indicating that without LOO1 leverage correction (or Grassmann preconditioning), plain WLS suffers on weak axes near the noise floor (`[OPEN_GAP]`).
