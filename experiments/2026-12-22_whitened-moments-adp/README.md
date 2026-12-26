# Whitened Directional Moments, Flat Spectrum, Guarded AO & Gaussian Refinement Integration

- **Date:** 2026-12-22
- **Git SHA:** `e6b4f0c` (working tree with integrated `WhitenedMomentsConfig`, `ADP.solver.ao`, and `gaussian_refine`)
- **Status:** Completed verification & paired benchmark
- **Scope:** Full integration of the methods from `ADP.tex` and `ADP-code.zip` into the `ADP` package (`ADP_Config.whitened_moments`, `ADP.solver.ao`, `ADP.engine.common.whitened_moments`, `ADP.engine.common.gaussian_refine`), tested both on the 6-family `ADP.tex` benchmark and on the repository's 7-families (`grassmann-weak`) test set.

## 1. Exact Claims & Scope

1. **Distribution-free noise correction (`WhitenedMomentsConfig`, Formula (1) + $\Lambda = I_m$):**
   Replacing $(I_j, U_j)$ with thin-SVD whitened moments $\widetilde I_j = V_j^\top Y / \sqrt{N_j}$, $\widetilde U_j = V_j^\top X / \sqrt{N_j}$ (dropping windows with $r_j \le m$) and setting $\Lambda = I_m$ (`spectrum_beta=0.0`) removes the orientation dependence of the fixed-candidate noise expectation (Theorem 1) and prevents weak-axis window dilation (Section 03). Works with `solve_ao`, `solve_grassman`, and `solve_lsmr`.
2. **Guarded AO (`ADP.solver.ao.solve` + `TrajectoryGuard`, Theorem 5 / Formula (14)):**
   Enforces $D(P_k, R) \le r$ at every inner and outer step with exact normal-equation AO.
3. **Gaussian Hermite derivative averaging (`refine_gaussian` / `GaussianRefineConfig`, Formulas (8)–(10), Theorem 3):**
   Post-refinement strictly assuming i.i.d. $X_i \sim N(0, I_d)$ to recover lost weak directions (e.g. `additive`).
4. **Certified references & safe selection (`design_reference`, `gaussian_reference`, `safe_choice`, Theorem 4):**
   High-probability reference radii and guaranteed improvement over a baseline on the $(1 - \xi)$ event.

## 2. Reproduction Commands

```bash
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/pytest -v
.venv/bin/python experiments/2026-12-22_whitened-moments-adp/scripts/run_benchmarks.py
```

## 3. What Is Established (`[VERIFIED_NUMERICALLY]`)

### 3.1 Unit & Mathematical Identity Tests (`tests/test_whitened_moments.py`)
- `.venv/bin/pytest -q` -> **73 passed in 4.43s** (62 existing + 11 new tests), `.venv/bin/ruff check` -> **All checks passed!**.
- Verified to machine precision: Formula (1) whitened moments, Theorem 1 exact noise trace $\|\widetilde R_j V_j^\top\|_F^2 = r_j - m$, quadratic form $e_j^\top C_j^\dagger e_j$, shift invariance, $q \ge d$ full-row-space shortcut, AO normal equations + Formula (5) descent, Theorem 5 guard invariance across outer adaptive windows, `refine_gaussian` rotation/affine invariance and Section 11 lost-axis recovery, and Theorem 4 `safe_choice` inequalities.

### 3.2 Suite 1: `ADP.tex` 6-Family Paired Benchmark ($n=2000, d=20, m=3, \sigma=0.3, J=500$, 15 seeds `20000..20014`)

| Variant | $D \le 0.1$ | Median $D$ | Median $W$ | Median sec |
|---|---:|---:|---:|---:|
| `adp_ao` | 3/90 | 0.3601 | 0.5451 | 0.955 |
| `adp_grass` | 12/90 | 0.1623 | 0.2243 | 1.616 |
| `white_ao` | 67/90 | 0.0790 | 0.1029 | 1.190 |
| **`white_ao+G`** | **79/90** | **0.0559** | **0.0758** | **1.200** |
| `white_grass` | 64/90 | 0.0827 | 0.1072 | 1.549 |
| **`white_grass+G`** | **78/90** | **0.0559** | **0.0758** | **1.561** |

Matches `ADP.tex` Table (p. 15, quarter centers + (10): `79/90`, median $D = 0.0559$, median $W = 0.0757$).

Per-family median $D$:

| Family | `adp_ao` | `adp_grass` | `white_ao` | `white_ao+G` | `white_grass` | `white_grass+G` |
|---|---:|---:|---:|---:|---:|---:|
| `additive` | 0.5706 | 0.5479 | 0.5292 | **0.1097** | 0.5006 | 0.1113 |
| `quadratic` | 0.3603 | 0.1767 | 0.0959 | **0.0478** | 0.1038 | 0.0479 |
| `multiplicative` | 0.5036 | 0.1464 | 0.0706 | **0.0305** | 0.0786 | 0.0308 |
| `saturating` | 0.1676 | 0.1057 | **0.0494** | 0.0539 | 0.0498 | 0.0539 |
| `localized` | 0.4020 | 0.1023 | **0.0459** | 0.0724 | 0.0464 | 0.0723 |
| `nondif` | 0.2268 | 0.2129 | 0.0855 | 0.0559 | 0.0873 | **0.0558** |

### 3.3 Suite 2: Repository 7-Families Test Set (`grassmann-weak`, $n=1000, d=25, m=3, \sigma=0.3, N_J=850, N_{\mathrm{loc}}=30, N_\phi=12$, 10 seeds)

Mean `EDR (worst sin)` across 10 paired seeds (`outputs/results.json`):

| Family | `grass` | `mave` | `white_ao_last` | `white_ao_last+G` | `white_grass_last` | `white_grass_last+G` |
|---|---:|---:|---:|---:|---:|---:|
| `additive` | 0.399 (0.683) | 0.534 (0.920) | 0.534 (0.921) | 0.221 (0.374) | 0.384 (0.658) | **0.211 (0.357)** |
| `quadratic` | 0.149 (0.222) | 0.109 (0.159) | 0.117 (0.173) | **0.082 (0.114)** | 0.122 (0.184) | 0.082 (0.115) |
| `multiplicative` | 0.106 (0.125) | 0.086 (0.103) | 0.094 (0.112) | 0.065 (0.081) | 0.088 (0.105) | **0.064 (0.079)** |
| `oscillatory` | 0.938 (0.992) | 0.931 (0.994) | 0.936 (0.994) | 0.938 (0.996) | 0.935 (0.995) | 0.934 (0.996) |
| `saturating` | 0.107 (0.138) | 0.074 (0.092) | **0.068 (0.085)** | 0.083 (0.103) | **0.068 (0.085)** | 0.083 (0.103) |
| `localized` | 0.224 (0.369) | **0.077 (0.107)** | 0.179 (0.294) | 0.205 (0.319) | 0.118 (0.185) | 0.160 (0.238) |
| `nonsmooth` | 0.088 (0.106) | 0.075 (0.092) | 0.072 (0.090) | **0.071 (0.087)** | 0.072 (0.090) | **0.071 (0.087)** |
| **Mean (6 non-osc)** | 0.179 (0.274) | 0.159 (0.245) | 0.177 (0.279) | 0.121 (0.180) | **0.142 (0.218)** | **0.112 (0.163)** |
| **Mean (all 7)** | 0.287 (0.377) | 0.269 (0.352) | 0.286 (0.381) | 0.238 (0.296) | **0.255 (0.329)** | **0.229 (0.282)** |

## 4. Assumptions, Scope Limits & Caveats (`[VERIFIED_NUMERICALLY]` / `[OPEN_GAP]`)

1. **Synergy between whitened moments and Grassmann solver:** On the harder $n=1000, d=25$ regime (`grassmann-weak`), pure distribution-free `white_grass` (`0.142` 6-non-osc mean) beats both baseline `grass` (`0.179`) and `MEANMAVE` (`0.159`), whereas 5-step `white_ao` (`0.177`) under-converges on `additive` (`0.534`) and `localized` (`0.179`).
2. **Gaussian refinement scope limit:** `refine_gaussian` (`+G`) strictly assumes $X \sim N(0, I_d)$ and is **opt-in** (`GaussianRefineConfig`). Even under $X \sim N(0, I_d)$, it degrades already well-localized links (`localized`: `0.0459 -> 0.0724` on Suite 1, `0.118 -> 0.160` on Suite 2; `saturating`: `0.068 -> 0.083`), consistent with `ADP.tex` Section 16.
3. **High-frequency `oscillatory`:** Unresolved across all methods (`~0.935`).
4. **CPU-only:** `whitened_moments` and `ADP.solver.ao` currently target CPU NumPy; GPU acceleration is marked `NotImplementedError`.
