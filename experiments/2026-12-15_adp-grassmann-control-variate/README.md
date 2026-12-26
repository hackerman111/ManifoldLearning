# Orthogonal Mixture Control-Variate Debiasing for `ADP_Grassmann`

- **Date:** 2026-12-15
- **Git SHA:** `e6b4f0c` (working tree includes `ADP/core/control_variate.py`, `ADP/engine/common/control_variate.py`, `docs/notes/adp-grassmann-control-variate.md`, `tests/test_control_variate.py`)
- **Formalization:** [`docs/notes/adp-grassmann-control-variate.md`](../../docs/notes/adp-grassmann-control-variate.md)
- **Reproduce:**
  ```bash
  uv run pytest -q tests/test_control_variate.py tests/test_direct_wls.py
  uv run python experiments/2026-12-15_adp-grassmann-control-variate/scripts/run_experiment.py
  uv run python experiments/2026-12-15_adp-grassmann-control-variate/scripts/run_seven_families.py
  ```

## 1. Method Summary

At outer iteration $k$, fit a 5-fold cross-fitted polynomial (deg 2) + Gaussian RBF mixture $\hat{g}_i = \hat{f}_k^{\mathrm{oof}}(Y_k^\top X_i)$ with GCV ridge selection, project out its local linear part inside each window $j$ to get the orthogonal nonlinear residual $\widehat{R}_{2,j}^\perp$, and compute the control-variate debiased ADP moment
$$
I_j^{\mathrm{cv}} = I_j(Y) - \eta^\star \bigl(I_j(\hat{g}) - U_j Y_k \hat{c}_{j,g}\bigr),
$$
with optimal global variance-minimizing shrinkage $\eta^\star \in [0, 1]$, passing $(I^{\mathrm{cv}}, U)$ into the **unmodified** first-derivative `ADP_Grassmann` solver.

## 2. Empirical Results (`[VERIFIED_NUMERICALLY]`, `outputs/results.json`)

Metrics: lower projector distance $D(\hat{P}, P_\star)$ is better; higher weak-axis alignment $A_3 = \|\hat{P} b_{3,\star}\|_2 \in [0, 1]$ is better. `sel` = `select_step="best"` (empirical `err_k`); `ok` = best outer step $k$ (oracle step selection, separating estimation from stopping).

### Suite A1: Weak-Axis Dissection on `MI3-imbal-d25-s03` (10 seeds, $n=1000, d=25, m=3, \sigma=0.3$)

$f(z) = \sin(z_1) + 0.5 z_2^2 + 0.35\tanh(z_3)$, `N_J=250`, `N_phi=12`, `lambda=0.05`.

| Method | Kernel / Window | $D_{\mathrm{sel}}$ | $D_{\mathrm{ok}}$ | $A_{3,\mathrm{sel}}$ | $A_{3,\mathrm{ok}}$ | $\bar\eta$ / `vr` / $R^2_{\mathrm{oof}}$ | Time |
|---|---|---:|---:|---:|---:|---|---:|
| `ADP_Grassmann` | Epan (`N_loc=30, h_min=0.5`) | `0.426 ± 0.102` | `0.413` | `0.661 ± 0.194` | `0.678` | — | 1.87s |
| **`ADP_Grassmann_CV`** | Epan (`N_loc=30, h_min=0.5`) | **`0.384 ± 0.056`** | **`0.354`** | **`0.765 ± 0.079`** | **`0.801`** | `0.85 / 0.53 / 0.87` | 2.89s |
| `ADP_Grassmann_Wide` | Epan (`N_loc=50, h_min=0.85`) | `0.457 ± 0.102` | `0.457` | `0.592 ± 0.206` | `0.592` | — | 1.61s |
| `ADP_Grassmann_CV_Wide` | Epan (`N_loc=50, h_min=0.85`) | `0.418 ± 0.104` | `0.392` | `0.675 ± 0.184` | `0.730` | `0.96 / 0.36 / 0.87` | 2.28s |
| `ADP_Grassmann_OracleCV` | Epan (`N_loc=30, h_min=0.5`) | `0.390 ± 0.079` | `0.231` | `0.742 ± 0.134` | `0.934` | `0.97 / 0.46 / 1.00` | 2.74s |
| `ADP_Grassmann_OracleCV_Wide` | Epan (`N_loc=50, h_min=0.85`) | `0.375 ± 0.092` | `0.225` | `0.754 ± 0.149` | `0.939` | `0.98 / 0.29 / 1.00` | 2.17s |
| `ADP_Grassmann_Gauss` | Gauss (`N_loc=30, h_min=0.5`) | `0.577 ± 0.021` | `0.560` | `0.464 ± 0.065` | `0.499` | — | 1.44s |
| `ADP_Grassmann_Gauss_CV` | Gauss (`N_loc=30, h_min=0.5`) | `0.516 ± 0.055` | `0.505` | `0.595 ± 0.134` | `0.597` | `0.98 / 0.28 / 0.84` | 1.97s |
| `ADP_Grassmann_Gauss_OracleCV` | Gauss (`N_loc=30, h_min=0.5`) | `0.314 ± 0.082` | `0.243` | `0.859 ± 0.094` | `0.926` | `0.99 / 0.16 / 1.00` | 1.90s |

- On `MI3-imbal-d25-s03`, `ADP_Grassmann_CV` wins on **8/10 seeds** over `ADP_Grassmann`, raising mean weak-axis capture $A_{3,\mathrm{sel}}$ from **`0.661 ± 0.194` to `0.765 ± 0.079`** (`+0.104`, std reduced `2.5×`) and $A_{3,\mathrm{ok}}$ from **`0.678` to `0.801`** (`+0.123`). All three catastrophic baseline seeds are rescued (seed 0: `0.369 -> 0.635`; seed 4: `0.365 -> 0.759`; seed 8: `0.466 -> 0.711`); two already-strong seeds slightly dip (seed 5: `0.893 -> 0.859`; seed 9: `0.804 -> 0.767`).
- Comparing `OracleCV` (`D_ok = 0.231, A3_ok = 0.934`) vs `D_sel = 0.390, A3_sel = 0.742` exposes a **separate bottleneck**: because $\widetilde{S}_j = S_j$ (Proposition 1), `select_step="best"` via raw `err_k` still picks a suboptimal step even when curvature noise is completely removed.

### Suite A2 & A3: Noiseless & Zero-Curvature Controls

| Case | Method | $D_{\mathrm{sel}}$ | $D_{\mathrm{ok}}$ | $A_{3,\mathrm{sel}}$ | $A_{3,\mathrm{ok}}$ | $\bar\eta$ / `vr` |
|---|---|---:|---:|---:|---:|---|
| `MI3-imbal-d25-s00` ($\sigma=0$, 5 seeds) | `ADP_Grassmann` | `0.089 ± 0.023` | `0.087` | `0.988 ± 0.007` | `0.989` | — |
| `MI3-imbal-d25-s00` ($\sigma=0$, 5 seeds) | **`ADP_Grassmann_CV`** | **`0.063 ± 0.014`** | **`0.063`** | **`0.994 ± 0.003`** | **`0.994`** | `0.94 / 0.16` |
| `MI3-imbal-d25-s00` ($\sigma=0$, 5 seeds) | `ADP_Grassmann_OracleCV` | `0.000 ± 0.000` | `0.000` | `1.000 ± 0.000` | `1.000` | `1.00 / 0.00` |
| `MI3-linstrong-d25-s03` (10 seeds)* | `ADP_Grassmann` | `0.781 ± 0.026` | `0.748` | `0.350 ± 0.124` | `0.437` | — |
| `MI3-linstrong-d25-s03` (10 seeds)* | `ADP_Grassmann_CV` | `0.782 ± 0.025` | `0.752` | `0.327 ± 0.092` | `0.439` | `0.27 / 0.99` |

\*Note on `MI3-linstrong-d25-s03`: $f = c_1 z_1 + c_2 z_2 + 0.35\tanh(z_3)$ has **rank-1** strong gradient $c_1 e_1 + c_2 e_2$ (a single constant direction in $\mathrm{span}(b_1, b_2)$), so the effective EDR dimension is actually $2$, not $3$ — hence $D \approx 0.78$. Crucially, this control still verifies our auto-shutoff theory: with negligible curvature ($R_2 \approx 0$), `vr = 0.99` and `ADP_Grassmann_CV` leaves the estimator essentially unchanged.

### Suite B: General Multi-Index `MI2` Benchmarks (5 seeds, $n=1000, \sigma=0.2$)

| Case | `ADP_Grassmann` ($D_{\mathrm{sel}}$ / $D_{\mathrm{ok}}$) | `ADP_Grassmann_CV` ($D_{\mathrm{sel}}$ / $D_{\mathrm{ok}}$) | `ADP_Grassmann_OracleCV` ($D_{\mathrm{sel}}$ / $D_{\mathrm{ok}}$) | `vr` / $R^2_{\mathrm{oof}}$ |
|---|---:|---:|---:|---|
| `MI2-add-d20-t0` | `0.025 ± 0.001` / `0.023` | **`0.024 ± 0.002`** / `0.023` | `0.024 ± 0.002` / `0.023` | `0.46 / 0.93` |
| `MI2-add-d40-t0` | `0.037 ± 0.002` / `0.035` | `0.037 ± 0.002` / `0.035` | `0.037 ± 0.002` / `0.033` | `0.54 / 0.90` |
| `MI2-add-d20-t04` | `0.059 ± 0.008` / `0.051` | **`0.057 ± 0.004`** / **`0.050`** | `0.058 ± 0.005` / `0.050` | `0.55 / 0.95` |
| `MI2-mult-d20-t0` | `0.047 ± 0.002` / `0.044` | `0.048 ± 0.004` / **`0.042`** | `0.047 ± 0.002` / `0.042` | `0.83 / 0.41` |
| `MI2-mult-d40-t0` | `0.189 ± 0.244` / `0.186` | **`0.066 ± 0.009`** / **`0.063`** | `0.065 ± 0.008` / `0.061` | `0.95 / 0.25` |
| `MI2-mult-d20-t04` | `0.101 ± 0.022` / `0.078` | `0.108 ± 0.019` / `0.078` | `0.110 ± 0.019` / `0.076` | `0.79 / 0.74` |

### Suite C: Seven Families ($m=3$, `grassmann-weak` test protocol, 10 seeds `12120..12129`, `outputs/seven_families.json`)

$n=1000, d=25, \sigma=0.3$, `N_loc=30, N_phi=12, h_min=0.5, N_J=850`. Format: `edr_mean (worst_mean)`.

| Family | `grass` | `grass_cv` | `p1` | `mave` | `vr / r2` |
|---|---:|---:|---:|---:|---|
| `additive` | `0.399 (0.683)` | `0.381 (0.653)` | **`0.355 (0.608)`** | `0.534 (0.920)` | `0.51 / 0.88` |
| `quadratic` | `0.149 (0.222)` | `0.159 (0.240)` | `0.156 (0.244)` | **`0.109 (0.159)`** | `0.53 / 0.86` |
| `multiplicative` | `0.106 (0.125)` | `0.109 (0.138)` | `0.103 (0.126)` | **`0.086 (0.103)`** | `0.89 / 0.28` |
| `oscillatory` | `0.938 (0.992)` | `0.939 (0.993)` | `0.937 (0.994)` | **`0.931 (0.994)`** | `1.00 / 0.02` |
| `saturating` | `0.107 (0.138)` | `0.093 (0.121)` | `0.119 (0.160)` | **`0.074 (0.092)`** | `0.56 / 0.75` |
| `localized` | `0.224 (0.369)` | `0.202 (0.334)` | `0.301 (0.506)` | **`0.077 (0.107)`** | `0.59 / 0.58` |
| `nonsmooth` | `0.088 (0.106)` | `0.087 (0.105)` | `0.092 (0.117)` | **`0.075 (0.092)`** | `0.52 / 0.82` |
| **`mean_6_nonosc`** | `0.179 (0.274)` | `0.172 (0.265)` | `0.188 (0.293)` | **`0.159 (0.245)`** | — |
| **`mean_all_7`** | `0.287 (0.377)` | `0.282 (0.369)` | `0.295 (0.394)` | **`0.269 (0.352)`** | — |

## 3. Key Findings & Open Gaps

1. **Curvature pseudo-noise is a major contributor to weak-axis collapse (`[VERIFIED_NUMERICALLY]`):** On `MI3-imbal-d25-s03`, data-driven `ADP_Grassmann_CV` improves weak-axis capture $A_{3,\mathrm{sel}}$ by `+0.104` (`0.661 -> 0.765`) and cuts cross-seed std by `2.5×`, while `OracleCV` reaches `A3_ok = 0.934` (and `0.000` error when $\sigma = 0$).
2. **Stabilizes high-$d$ multiplicative recovery (`[VERIFIED_NUMERICALLY]`):** On `MI2-mult-d40-t0`, `ADP_Grassmann_CV` eliminates the seed-1 failure (`0.676 -> 0.056`), lowering mean $D_{\mathrm{sel}}$ from `0.189 ± 0.244` to `0.066 ± 0.009`.
3. **Remaining gaps (`[OPEN_GAP]`):**
   - `select_step="best"` using raw `err_k` degrades `OracleCV` from `D_ok = 0.231` to `D_sel = 0.390`; combining CV with a noise-floor-safe step selector is a clear next lever.
   - On `MI2-mult-d20-t04`, `D_sel` slightly regressed (`0.101 -> 0.108`) despite identical `D_ok = 0.078`, again pointing to step-selection noise.
   - Runtime overhead is `~1.4×–1.7×` due to 5-fold GCV surrogate fitting per outer step.
