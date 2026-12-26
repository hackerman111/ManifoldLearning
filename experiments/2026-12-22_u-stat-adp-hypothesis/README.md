# Idea 1 Hypothesis Test: Hollow U-Statistic & Split-Bilinear Debiased `ADP_Grassmann`

- **Date:** 2026-12-22
- **Git SHA:** `e6b4f0c` (branch `feat/adp-grassman`)
- **Status:** Completed hypothesis evaluation (mixed / partially confirmed, structural caveats exposed)
- **Scope:** Average-derivative model from `docs/multiindex.tex` (`ADP_Grassmann` outer loop untouched; only the symmetric moment matrix $S_j$ inside $\mathcal{J}(Y) = -\sum_j N_j \operatorname{tr}(P_{U_j Y} S_j)$ is changed).

## 1. Exact Hypothesis

In `docs/multiindex.tex` (`ADP_Grassmann`), minimizing $\sum_j N_j \min_{c_j} \|I_j - U_j Y c_j\|_2^2$ is equivalent to maximizing $\sum_j N_j \operatorname{tr}(P_{U_j Y} I_j I_j^\top)$. Under strong anisotropy ($\sigma_\perp \gg \sigma_\parallel$), the diagonal noise expectation $\operatorname{Cov}_\varepsilon(I_j \mid X) = \sigma^2 \sum_i z_{ji} z_{ji}^\top$ creates the noise saddle of Theorem 2.1.

**Hypothesis:** Replacing $I_j I_j^\top$ with a diagonal-subtracted (hollow U-statistic) or cross-fitted split-bilinear symmetric matrix $S_j$ cancels the diagonal noise saddle without knowing $\sigma^2$, improving weak-direction recovery while staying purely inside the `multiindex.tex` average-derivative formulation.

Variants tested (in `scripts/u_stat_solver.py`):
- `U_hollow` (`hollow_kappa`): $S_j = I_j I_j^\top - \sum_i \frac{(Y_i - \bar Y_j)^2}{\kappa_{ji}} z_{ji} z_{ji}^\top$, $\kappa_{ji} = 1 - 2 a_{ji} + \sum_r a_{jr}^2$.
- `U_hollow_debspec`: same as `U_hollow` plus debiased canonical spectrum $C_U = \sum_j N_j W_j^\top S_j W_j$.
- `U_split5` (`split_k`, $K=5$): exact 5-fold cross-fitted bilinear matrix $\frac{1}{K_j(K_j-1)}\sum_{b\neq b'} I_j^{(b)} (I_j^{(b')})^\top$.
- `U_resid` (`hollow_resid`): pointwise residual-only subtraction $D_j = \sum_i \frac{r_{ji}^2}{\max(1-\ell_{ji}, 0.1)} z_{ji} z_{ji}^\top$ using previous-step basis $Y_{k-1}$.
- `U_pool` (`hollow_pool`): window-pooled residual variance subtraction $D_j = \hat\sigma_{\mathrm{eff},j}^2 \sum_i z_{ji} z_{ji}^\top$, $\hat\sigma_{\mathrm{eff},j}^2 = \frac{\sum_i a_{ji} r_{ji}^2}{\max(1 - \sum_i a_{ji} \ell_{ji}, 0.1)}$.

## 2. Reproduction Commands

```bash
uv run python experiments/2026-12-22_u-stat-adp-hypothesis/scripts/verify_and_saddle.py
uv run python experiments/2026-12-22_u-stat-adp-hypothesis/scripts/run_benchmark.py
uv run python experiments/2026-12-22_u-stat-adp-hypothesis/scripts/run_ablation_resid.py
uv run python experiments/2026-12-22_u-stat-adp-hypothesis/scripts/run_seven_families.py
```

## 3. What Is Established

### 3.1 Exact Identities & Gradient Verification (`[PROVED]` / `[VERIFIED_NUMERICALLY]`)
- Riemannian gradient of $\mathcal{J}(Y) = -\sum_j N_j \operatorname{tr}(P_{U_j Y} S_j)$ matches central finite differences on $\mathrm{Gr}(d, m)$ to relative error $\le 3.7 \times 10^{-9}$ across all modes (`verify_and_saddle.py`).
- On `mode="standard"`, our Riemannian L-BFGS solver matches `ADP.solver.grassman.solve` (`obj_ref = 5.20351764`, `obj_new = 5.20350674`, subspace distance `1.39e-3`).

### 3.2 Controlled 1-Step Noise-Saddle Test (`[VERIFIED_NUMERICALLY]`, 30 MC trials, $h=1.15, \alpha \approx 0.104, h/\alpha \approx 11.1$)
Starting at $B_\star$ under strong anisotropy:
- **`linear_weak`** ($z_1 + z_2 + 0.25 z_3$, $\sigma=0.3$): basin depth $\mathbb{E}[\mathcal{J}(Y(\pi/2)) - \mathcal{J}(B_\star)]$ doubles (`+5.02 -> +11.21`); 1-step $A_3$ rises `0.815 ± 0.098 -> 0.966 ± 0.013` (`hollow_kappa`), 1-step EDR drops `0.466 -> 0.212` (>2×).
- **`curved_imbal`** ($\sin(z_1) + 0.5 z_2^2 + 0.35\tanh(z_3)$, $\sigma=0.3$): basin depth doubles (`+4.99 -> +9.82`); 1-step $A_3$ rises `0.827 ± 0.078 -> 0.942 ± 0.032`, 1-step EDR drops `0.333 -> 0.202`.

### 3.3 Full Multi-Step Suite A & Suite B (`[VERIFIED_NUMERICALLY]`, `outputs/results.json`)
- **`MI3-imbal-d25-s03` (10 seeds, $\sigma=0.3$, $N_J=250$):**
  - `ADP_Grassmann`: $D_{\mathrm{sel}} = 0.451 \pm 0.072$ ($D_{\mathrm{ok}} = 0.434 \pm 0.072$), $A_{3,\mathrm{sel}} = 0.634 \pm 0.174$ ($A_{3,\mathrm{ok}} = 0.675 \pm 0.144$).
  - `U_pool`: $D_{\mathrm{sel}} = 0.402 \pm 0.046$ ($D_{\mathrm{ok}} = 0.379 \pm 0.037$), $A_{3,\mathrm{sel}} = 0.743 \pm 0.081$ ($A_{3,\mathrm{ok}} = 0.780 \pm 0.047$), wins 8/10 (sel) and 8/10 (ok), $3\times$ smaller std on $A_{3,\mathrm{ok}}$.
  - `U_resid`: $D_{\mathrm{sel}} = 0.413 \pm 0.065$ ($D_{\mathrm{ok}} = 0.380 \pm 0.069$), $A_{3,\mathrm{sel}} = 0.716 \pm 0.109$ ($A_{3,\mathrm{ok}} = 0.768 \pm 0.095$), wins 6/10 (sel) and 8/10 (ok).
- **`MI3-imbal-d25-s00` (5 seeds, $\sigma=0.0$ control):**
  - `U_hollow` degrades (`0.096 -> 0.156`, 0/5 wins) due to subtracting 4th-moment linear signal variance; `U_pool` eliminates this regression (`0.097`, $D_{\mathrm{ok}} = 0.093$, 3/5 ok wins).
- **`MI2` Suite B (6 tasks, 5 seeds):**
  - `U_resid` beats or ties `ADP_Grassmann` on **6/6** tasks and eliminates the high-dimensional failure on `MI2-mult-d40-t0` (`0.349 -> 0.064`, oracle `0.314 -> 0.061`).
  - `U_pool` beats or ties on **6/6** tasks (`MI2-mult-d40-t0`: `0.349 -> 0.201`, 1 seed still fails).

## 4. What Failed & Structural Caveats (`[VERIFIED_NUMERICALLY]` / `[OPEN_GAP]`)

1. **7-families (`grassmann-weak`, 10 seeds, $N_J=850$) — overall mean is WORSE than baseline `grass`:**
   - Mean across 6 non-oscillatory families (`edr (worst)`): `grass = 0.179 (0.274)`, `u_resid = 0.186 (0.288)`, `u_pool = 0.199 (0.311)` (vs `grass_cv = 0.172`, `MEANMAVE = 0.159`).
   - **Two diagnosed failure mechanisms:**
     - **Over-subtraction / indefinite repulsion on pure-interaction & localized links (`multiplicative`, `localized`):** when $Y_{k-1}$ has not yet captured all axes (especially step $k=0$), local residual variance $\hat\sigma_{\mathrm{eff},j}^2$ includes unexplained signal variance, making $S_j = I_j I_j^\top - D_j$ strongly negative definite. Maximizing $\operatorname{tr}(P_{U_j Y} S_j)$ then actively *repels* $Y$ from high-variance directions (`u_pool` fails on `multiplicative` seeds `12123`, `12128`: `0.106 -> 0.189`; `u_resid` degrades `localized`: `0.224 -> 0.267`).
     - **`select_step="best"` hides oracle gains on `additive` and `localized`:** on `additive`, `u_pool` improves oracle EDR (`0.377 -> 0.344`) and on `localized` (`0.215 -> 0.205`), yet `select_step="best"` selects overfitted late steps (`0.405` and `0.246`).
2. **`U_split5` fails completely** on Suite A (`0.534` on `MI3-imbal`, `0.331` at $\sigma=0$): 5-fold splitting leaves too few points per fold inside $N_{\mathrm{loc}} = 30$ windows.
3. **`U_hollow_debspec` is unstable on `MI2-mult`** (`0.359` on `MI2-mult-d40-t0`, `0.109` on `MI2-mult-d20-t0`): negative debiased eigenvalues collapse $\Lambda_k$ on early interaction steps.
4. **Open follow-up (`[CONJECTURE]`):** Applying `U_pool`/`U_resid` **only after burn-in ($k \ge 1$) with a global noise floor** $\min(\hat\sigma_{\mathrm{eff},j}^2, \hat\sigma_{\mathrm{global}}^2)$ (so unexplained signal at $k=0$ is never over-subtracted) could prevent negative-definite repulsion on `multiplicative` while keeping the `additive`/`saturating` gains.
