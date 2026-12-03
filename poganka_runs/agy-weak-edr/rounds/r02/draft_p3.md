# Draft p3 — Round 2
- **Direction:** Question 3 (`problem.md:98-100`) — Strictly oracle-free, noise-floor-safe outer-loop step selection / early stopping for `LOO1-WLS-ADP`, and stability/convergence analysis of the coupled $(B_k, h_k, \alpha_k, \ell_k)$ dynamics.
- **Method:** Two-fold sample-split evaluation ($\mathcal{D}_1$ for fitting, $\mathcal{D}_2$ for step selection) yielding exact conditional-on-$(X, y_{\mathcal{D}_1})$ `L4`/`L5` concentration without Grassmann $\epsilon$-nets (bypassing `D1`, `D3`, and $k \ge 1$ `y`-dependence); paired global Lepskii-type risk stopping + provable observable weak-axis SNR guard via a new PSD operator sandwich for the slope-energy noise matrix $P_{k,a}$; and coupled $(B_k, h_k, \alpha_k, \ell_k)$ dynamical analysis combining exact Epanechnikov mass–volume monotonicity (`L2`, avoiding `D2`), subcritical spectrum contraction/inflation, and exact disjoint-cell Grassmannian Newton perturbation ratios (`L3`, `L5`).
- **Dependencies:** Ledger lemmas `L1`, `L2`, `L3`, `L4`, `L5`; Established Facts 1–4 (`problem.md:45-58`); respects excluded dead ends `D1`–`D3`.
- **Python Checks:** `/home/papayka/Documents/AMI/Vlad_EDR/EDR_code/cogentic_runs/agy-weak-edr/rounds/r02/scripts/check_p3.py` — **PASS** on Checks 1–4: (1) $P_{k,a}$ PSD sandwich ($\max$ trace rel. err. $2.81\times 10^{-16}$, $\max$ PSD violation $8.02\times 10^{-13}$, $\mathrm{op}/\mathrm{tr} \le \zeta^{\mathrm{op}}$, $\mathrm{frob}/\mathrm{tr} \le \sqrt{\zeta^{\mathrm{op}}}$); (2) exact disjoint-cell Grassmannian Newton ratio matching Monte Carlo to $2.4\%$ relative error; (3) coupled spectrum recursion Regimes I–III confirming log-Lipschitz constant $< \beta/2 = 0.25$, strict inflation in Regime III for $\lambda_m < \lambda_1$, constancy for $\lambda_m = \lambda_1$, and $\ell_m^{\mathrm{eq}}(h) \to 1$ as $h \to 0$; (4) exact Epanechnikov mass-constraint monotonicity ($h_k \downarrow$ or $\ell_{k,m} \uparrow \implies h_{k,\perp} \uparrow$ and $\alpha_k \downarrow$).

---

## Scope, Narrowing, and Symbol Conventions

To ensure strict spec-fidelity (`problem.md:5-19, 98-107`; `advisor_rules.md`), we state four explicit conventions upfront:
1. **Homoskedastic Noise Narrowing:** While `problem.md:9` permits heteroskedastic errors $\mathrm{Cov}(\varepsilon_i, \varepsilon_r \mid X) = \sigma_i^2 \delta_{ir}$, Lemmas A, B, and Theorem 1 assume that conditional on $X$, the errors $\varepsilon_1, \dots, \varepsilon_n$ are independent, mean-zero, **homoskedastic** ($\mathrm{Var}(\varepsilon_i \mid X) = \sigma^2 > 0$), and $K_\varepsilon \sigma$-sub-Gaussian in the MGF sense: $\mathbb{E}[\exp(\lambda \varepsilon_i) \mid X] \le \exp(\lambda^2 K_\varepsilon^2 \sigma^2 / 2)$ for all $\lambda \in \mathbb{R}$ ($K_\varepsilon \ge 1$, with $K_\varepsilon = 1$ for $N(0, \sigma^2)$). Lemma E further specializes to homoskedastic Gaussian noise $\varepsilon_i \mid X \stackrel{\text{i.i.d.}}{\sim} N(0, \sigma^2)$ as required by `L3`. Homoskedasticity is needed so that $\sigma^2$ factors out of $\operatorname{tr}(M_k)$ in `L4(3)(b)` and $\operatorname{tr}(P_{k,a})$ in Lemma B.
2. **Two-Fold Sample-Split Evaluation Protocol:** Partition $\{1, \dots, n\} = \mathcal{D}_1 \sqcup \mathcal{D}_2$ deterministically (independent of $(X, y)$) with $n_1 = |\mathcal{D}_1| \ge 1$ and $n_2 = |\mathcal{D}_2| \ge 1$ (e.g., $n_1 = \lceil n/2 \rceil$, $n_2 = \lfloor n/2 \rfloor$). Run `LOO1-WLS-ADP` on $\mathcal{D}_1$ for outer steps $k = 0, 1, \dots, K$, producing candidate iterates $\{(\widehat{B}_k, h_k, \alpha_k, \ell_k)\}_{k=0}^K$ with $\widehat{B}_k \in \mathrm{St}(d, m)$ in canonical SVD order (`subcritical_eigenvalues`, `ADP/engine/common/loo1_wls.py:413-455`). For each $k \in \{0, \dots, K\}$, construct neighborhoods $\mathcal{I}_j^{(k)} \subset \mathcal{D}_2$, active centers $\mathcal{A}_k \subset \mathcal{D}_2$, kernel weights $w_{ji}^{(k)} \in [0, 1]$, masses $N_j^{(k)} = \sum_{i \in \mathcal{I}_j^{(k)}} w_{ji}^{(k)} > 0$, $N_{\mathrm{tot}}^{(k)} = \sum_{j \in \mathcal{A}_k} N_j^{(k)} > 0$, and deterministic ridge $\tau_j > 0$ on $\mathcal{D}_2$ using the $\mathcal{D}_1$-fitted metric $A_k$ and basis $\widehat{B}_k$. Conditional on $(X, y_{\mathcal{D}_1})$, every $\mathcal{D}_2$-weight, active set, and basis $\widehat{B}_k$ is **deterministic** and strictly independent of $\varepsilon_{\mathcal{D}_2}$, so `L4(3)` and `L5(3)` apply verbatim at every $k \ge 0$ without `y`-dependence circularity or Grassmann $\epsilon$-nets.
3. **Squared-SNR Convention:** Consistent with `L3` and `L5`, $\mathrm{SNR}_{k,a}^2 := \bar{\mu}_{k,a}^2 / (\sigma^2 \nu_{k,a})$ and $\mathrm{SNR}_{j,a}^2(Y) := \gamma_{j,a}(Y)^2 / V_{j,a}(Y)$ denote **squared** signal-to-noise (energy) ratios. The observable statistic $\widehat{F}_{k,a} := \hat{E}_{k,a} / (\hat{\sigma}_{\mathrm{adm}}^2 \nu_{k,a})$ estimates $1 + \mathrm{SNR}_{k,a}^2$, and $\widehat{\mathrm{SNR}}_{k,a}^2 := (\widehat{F}_{k,a} - 1)_+$ estimates $\mathrm{SNR}_{k,a}^2$.
4. **Universal Sub-Gaussian Constants:** Under the MGF definition above, Hoeffding's inequality for linear forms $\sum_{i \in \mathcal{D}_2} a_i \varepsilon_i$ holds with exact exponent $-t^2 / (2 K_\varepsilon^2 \sigma^2 \|a\|_2^2)$, and the Hanson–Wright inequality (Rudelson & Vershynin 2013, Theorem 1.1; Vershynin 2018, Theorem 6.2.1) holds for any deterministic matrix $M \in \mathbb{R}^{n_2 \times n_2}$ and $t > 0$:
   $$
   \mathbb{P}\!\left(\left|\varepsilon_{\mathcal{D}_2}^\top M \varepsilon_{\mathcal{D}_2} - \mathbb{E}[\varepsilon_{\mathcal{D}_2}^\top M \varepsilon_{\mathcal{D}_2} \mid X, y_{\mathcal{D}_1}]\right| > t \,\Big|\, X, y_{\mathcal{D}_1}\right)
   \le 2 \exp\!\left(-c_{\mathrm{HW}} \min\!\left(\frac{t^2}{K_\varepsilon^4 \sigma^4 \|M\|_F^2},\; \frac{t}{K_\varepsilon^2 \sigma^2 \|M\|_{\mathrm{op}}}\right)\right)
   $$
   for a universal constant $c_{\mathrm{HW}} > 0$. Define the universal constant
   $$
   c_0 := \max\!\bigl(c_{\mathrm{HW}}^{-1/2},\; c_{\mathrm{HW}}^{-1} + 8\bigr).
   $$
   (In the Gaussian case $K_\varepsilon = 1$, Laurent–Massart 2000 Lemma 1 gives explicit $c_0 = 10$ for PSD $M$.)

---

## Main Claim

### Observable Quantities on $\mathcal{D}_2$ (Strictly Oracle-Free, $O(n_2 d m)$ Scaling)

At each step $k \in \{0, \dots, K\}$ with $\mathcal{A}_k \neq \emptyset$, compute on $\mathcal{D}_2$ (all quantities require only $(X, y)$ and one forward pass of `LOO1-WLS` on $\mathcal{D}_2$, costing $O(n_2 d m + \sum_{j \in \mathcal{A}_k} |\mathcal{I}_j^{(k)}| m^2)$ arithmetic operations):
1. **Bias-normalized LOO1 risk (`L4`):** With leverage cap $\ell_{\max} \in (0, 1)$,
   $$
   \widehat{R}_k := \frac{F_{\mathrm{LOO1}}^{(k)}(\widehat{B}_k)}{N_{\mathrm{tot}}^{(k)}}, \qquad
   \rho_k := \frac{\operatorname{tr}(M_k(\widehat{B}_k))}{N_{\mathrm{tot}}^{(k)}}, \qquad
   \widetilde{R}_k := \frac{\widehat{R}_k}{\rho_k} \quad (\text{defined when } \rho_k > 0),
   $$
   where $\rho_k$ is computed in $O(\sum_{j \in \mathcal{A}_k} |\mathcal{I}_j^{(k)}| m^2)$ time via the exact 3-term identity of `L4(3)(b)`.
2. **Effective sample size and maximum weight (`L4`):**
   $$
   w_{\cdot i}^{(k)} := \sum_{j \in \mathcal{A}_k} w_{ji}^{(k)} \;\; (i \in \mathcal{D}_2), \qquad
   n_{\mathrm{eff}}^{(k)} := \frac{(N_{\mathrm{tot}}^{(k)})^2}{\sum_{i \in \mathcal{D}_2} (w_{\cdot i}^{(k)})^2} \in [1, n_2], \qquad
   \mu_{\max}^{(k)} := \frac{\max_{i \in \mathcal{D}_2} w_{\cdot i}^{(k)}}{N_{\mathrm{tot}}^{(k)}}.
   $$
3. **Observable slope energy, noise variance factor, and concentration weights (`L5`):** For each $j \in \mathcal{A}_k$ and $a \in \{1, \dots, m\}$, let $v_{j,a} := G_j(\widehat{B}_k)^{-1} e_a$, $q_{j,a} := v_{j,a}^\top \Sigma_j(\widehat{B}_k) v_{j,a} \ge 0$, and $V_j(\widehat{B}_k) := G_j(\widehat{B}_k)^{-1} (Z_j(\widehat{B}_k)^\top W_j^2 Z_j(\widehat{B}_k)) G_j(\widehat{B}_k)^{-1}$. Define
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
4. **Admissible set and oracle-free noise-variance estimator:** Fix user tolerances $\rho_{\min} \in (0, 1)$ (e.g. $0.5$) and $c_{\mathrm{eff}} \in (0, 1)$ (e.g. $0.2$), and set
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
   Fix a weak-axis SNR guard threshold $\tau_{\mathrm{snr}} > 0$ (e.g. $\tau_{\mathrm{snr}} = 2$, requiring $\widehat{F}_{k,m} \ge 3$) and tolerance multiplier $\gamma_n := \frac{2 c_0 K_\varepsilon^2}{1 - \ell_{\max}}$ (in practice a user-chosen confidence multiplier, with $K_\varepsilon = 1$ for Gaussian noise). Define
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

---

### Theorem 1 (Dual-Guard Oracle-Free Step Selection)

Under the two-fold sample-split protocol and homoskedastic $K_\varepsilon \sigma$-sub-Gaussian noise model above, fix $\delta \in (0, 1)$ and assume $\mathcal{K}_{\mathrm{adm}} \neq \emptyset$. For each $k \in \mathcal{K}_{\mathrm{adm}}$, let $\widetilde{S}_k := \frac{S_k(\widehat{B}_k)}{N_{\mathrm{tot}}^{(k)} \rho_k} \ge 0$, $\eta_k(\delta) := \frac{c_0 K_\varepsilon^2}{1 - \ell_{\max}} \psi_k(\delta)$, $\eta_{\max}(\delta) := \max_{k \in \mathcal{K}_{\mathrm{adm}}} \eta_k(\delta)$, $\beta_\star := \min_{r \in \mathcal{K}_{\mathrm{adm}}} \widetilde{S}_r / \sigma^2 \ge 0$, and $\xi_{k,a}(\delta) := c_0 K_\varepsilon^2 \bigl(\zeta_{k,a}^F \sqrt{L_m} + \zeta_{k,a}^{\mathrm{op}} L_m\bigr)$. Assume $\eta_{\max}(\delta) \le \frac{1}{4}$, and define $c_- := 1 - \eta_{\max}(\delta) \in [\frac{3}{4}, 1]$ and $c_+ := 1 + \eta_{\max}(\delta) + \frac{5}{4}\beta_\star$.

Then there exists an event $\mathcal{E}_\delta$ with $\mathbb{P}(\mathcal{E}_\delta \mid X, y_{\mathcal{D}_1}) \ge 1 - \delta$ on which all four of the following hold simultaneously:
1. **Noise-variance sandwich:**
   $$
   c_-\, \sigma^2 \le \hat{\sigma}_{\mathrm{adm}}^2 \le c_+\, \sigma^2.
   $$
   In particular, whenever $\beta_\star \le \frac{1}{4}$, $\frac{3}{4}\sigma^2 \le \hat{\sigma}_{\mathrm{adm}}^2 \le \frac{25}{16}\sigma^2$.
2. **Weak-axis SNR guard soundness (collapse rejection & detection):** For every $k \in \mathcal{K}_{\mathrm{adm}}$:
   - *Guaranteed rejection of weak-axis noise-floor crossing:* Whenever the true weak-axis expected slope SNR satisfies
     $$
     \mathrm{SNR}_{k,m}^2 < \tau_{\mathrm{low}}(k) := \frac{4}{5}\Bigl(c_-(1 + \tau_{\mathrm{snr}}) - 1 - \xi_{k,m}(\delta)\Bigr),
     $$
     we have $\widehat{F}_{k,m} < 1 + \tau_{\mathrm{snr}}$ and thus $k \notin \mathcal{K}_{\mathrm{snr}}$. Consequently, whenever $\mathcal{K}_{\mathrm{snr}} \neq \emptyset$, $\widehat{k}_{\mathrm{safe}}$ cannot select $k$ **even if** strong-axis bias drops at step $k$ exceed $\Delta_{\mathrm{tol}}$.
   - *Guaranteed acceptance of high-SNR scales:* Whenever
     $$
     \mathrm{SNR}_{k,m}^2 \ge \tau_{\mathrm{high}}(k) := \frac{4}{3}\Bigl(c_+(1 + \tau_{\mathrm{snr}}) - 1 + \xi_{k,m}(\delta)\Bigr),
     $$
     we have $\widehat{F}_{k,m} \ge 1 + \tau_{\mathrm{snr}}$ and thus $k \in \mathcal{K}_{\mathrm{snr}}$.
3. **Rejection of pure noise-floor overfitting:** For any $k, k' \in \mathcal{K}_{\mathrm{safe}}$ with $k < k'$, if step $k$ has already reached the noise floor in the sense that
   $$
   \widetilde{S}_k \le \frac{4}{15}\,\Delta_{\mathrm{tol}}(k, k'),
   $$
   then $\widetilde{R}_k \le \widetilde{R}_{k'} + \Delta_{\mathrm{tol}}(k, k')$. In particular, taking $k' = k_{\min}$, $\widehat{k}_{\mathrm{safe}} \le k$ — the rule never advances past $k$ due to empirical noise fluctuations below $\sigma^2$.
4. **Signal-risk oracle inequality:**
   $$
   \widetilde{S}_{\widehat{k}_{\mathrm{safe}}}
   \le \frac{5}{3} \min_{r \in \mathcal{K}_{\mathrm{safe}}} \widetilde{S}_r + \frac{8}{3}(1 + 2 c_+)\,\sigma^2 \eta_{\max}(\delta).
   $$

---

### Theorem 2 (Coupled $(B_k, h_k, \alpha_k, \ell_k)$ Dynamics: Mass–Volume Coupling, Spectrum Contraction/Inflation, and Dual Weak-Axis Thresholds)

Consider the coupled outer-loop dynamics $(B_k, h_k, \alpha_k, \ell_k)$ of `LOO1-WLS-ADP` with geometric bandwidth shrinkage $h_{k+1} = h_k / a$ ($a > 1$), Epanechnikov kernel $K(t) = (1 - t^2)_+$, target mass $N_{\mathrm{loc}} \in (1, n)$, and subcritical spectrum exponent $\beta \in (0, 1)$ with floor $\delta_0 \in (0, 1)$:
1. **Exact Epanechnikov mass–volume coupling & finite-step termination (no small-$h_\perp$ assumption):**
   - Under $X_1, \dots, X_n \stackrel{\text{i.i.d.}}{\sim} N(0, I_d)$ ($1 \le m < d$) with deterministic $B_k$ independent of $X$, expected feasibility $\overline{M}(h_k, \ell_k, 0) \ge N_{\mathrm{loc}}$ requires $h_k \ge h_{\mathrm{feas}}(\ell_k, N_{\mathrm{loc}})$ (`L2(1)`). On the interior feasible region $\alpha_k \in (0, 1)$ solving $\overline{M}(h_k, \ell_k, \alpha_k) = N_{\mathrm{loc}}$, **both** shrinking $h_k$ (at fixed $\ell_k$) and inflating $\ell_{k,m}$ (at fixed $h_k$) **strictly increase** $h_{k,\perp} = h_k / \alpha_k$ and **strictly decrease** $\alpha_k$ (Lemma C).
   - Deterministically, if $\delta_{\min} := \inf_{k \ge 0} \min_{j \in \mathcal{S},\, i \neq j} \|B_k^\top (x_i - c_j)\|_2 > 0$, then `calculate_alpha_k` terminates at `local_mass_limit` in finite steps $K_{\max} \le \lceil \log_a(h_0 / (\delta_{\min} \delta_0^{\beta/2})) \rceil_+ + 1$ (Lemma C).
2. **Signal-dominated contraction vs. noise-induced $\ell_{k,m}$-inflation:**
   In the diagonal expected-energy model of `subcritical_eigenvalues` bridged from `L5(2)–(3)` and `L2(2)` (Lemma D), with $\lambda_1 \ge \lambda_m > 0$ and $\ell_{\star,m} := (\lambda_m / \lambda_1)^{\beta/2} \in (0, 1]$:
   - In the small-window regime $c_K h^2 \le v_{\max} \ell_{\star,m}$ (Regime III), the fixed-$h$ spectrum map $\Phi_h$ maps $[\ell_{\star,m}, 1]$ into itself, is a **strict contraction** in $\log \ell$ with Lipschitz constant $\le \beta/2 < 1/2$, and has a unique globally attracting fixed point $\ell_m^{\mathrm{eq}}(h) \in [\ell_{\star,m}, 1]$.
   - Whenever $\lambda_m < \lambda_1$, $\ell_m^{\mathrm{eq}}(h)$ is **strictly increasing** as $h \downarrow 0$ in Regime III, with $\ell_m^{\mathrm{eq}}(h) = \ell_{\star,m}(1 + O(\sigma^2 \ell_{\star,m} / (N_{\mathrm{loc}} \lambda_m h^2)))$ for $h \gg h_{\mathrm{infl},m} := \sqrt{\frac{c_V \sigma^2 \ell_{\star,m}}{c_K N_{\mathrm{loc}} \lambda_m}}$ (where Fact 3 gives $O(h_k^4)$ population subspace bias), and $\ell_m^{\mathrm{eq}}(h) \to 1$ as $h \downarrow 0$. Inflating $\ell_{k,m} \uparrow 1$ accelerates $h_{k,m} = h_k / \sqrt{\ell_{k,m}} \downarrow 0$ and further drives $h_{k,\perp} \uparrow$ (Part 1).
3. **Exact dual weak-axis degradation thresholds:**
   In the disjoint-cell uniform-weight locally linear Gaussian regime of `L3` (Lemma E), the exact conditional-on-$X$ one-step Grassmannian noise-to-curvature ratio along $u \in S_\star^\perp$ ($\|u\|_2 = 1$) satisfies
   $$
   \mathrm{Ratio}(u)
   := \frac{\mathrm{Var}\!\left(\sum_{j=1}^M D F_{\mathrm{WLS}, j}(B_\star)[u e_m^\top] \,\Big|\, X\right)}{\left(\sum_{j=1}^M D^2 F_{\mathrm{WLS}, j}^{\mathrm{sig}}(B_\star)[u e_m^\top, u e_m^\top]\right)^2}
   = \frac{\sigma^2 \sum_{j=1}^M (N_j^2 / k_j)\, \gamma_{j,m}^2 \bigl(1 + \mathrm{SNR}_{j,m}^{-2}(B_\star)\bigr)\, d_{j,u}}{\left(\sum_{j=1}^M N_j \gamma_{j,m}^2 d_{j,u}\right)^2},
   $$
   where $d_{j,u} := u^\top \Sigma_{j,\perp \mid Z} u$. For boxcar weights ($N_j = k_j$) and constant $\gamma_{j,m} \equiv \gamma_m \neq 0$, `L5(3)(c)` yields $\mathrm{SNR}_{j,m}^{-2}(B_\star) > \frac{\sigma^2 \ell_{k,m}}{k_j \gamma_m^2 h_k^2}$, separating two distinct boundaries:
   - **Variance-doubling / rate-transition & $\ell_{k,m}$-inflation boundary:** $\mathrm{SNR}_{\mathrm{loc},m}^2 \asymp 1 \iff h_k^2 / \ell_{k,m} \asymp \frac{\sigma^2}{k_{\max} \gamma_m^2}$, where `L3(2)` doubles Grassmannian gradient variance and Lemma D initiates $\ell_{k,m}$-inflation.
   - **Local one-step perturbation breakdown:** $\sum_{r=1}^{d-m} \mathrm{Ratio}(u_r) \ge 1$, occurring at $h_k^2 / \ell_{k,m} \lesssim \frac{\sigma^4 (d-m)}{n_{\mathrm{tot}} k_{\max} \gamma_m^4 \bar{d}_{\max}}$ (when the Assouad minimax rate $\frac{\sigma^2 (d-m)}{n_{\mathrm{tot}} \gamma_m^2 \bar{d}_{\max}} < 1$).
   Thus Theorem 1's weak-axis guard $\mathcal{K}_{\mathrm{snr}}$ halts the outer loop **at or above** the variance-doubling boundary, preventing both $\ell_{k,m}$-inflation feedback and downstream weak-axis collapse.

---

## Proof

### Lemma A (Held-Out `LOO1-WLS` Risk Concentration and Noise-Variance Sandwich)

**Statement.** Under the hypotheses of Theorem 1, there exists an event $\mathcal{E}_{\mathrm{risk}}$ with $\mathbb{P}(\mathcal{E}_{\mathrm{risk}} \mid X, y_{\mathcal{D}_1}) \ge 1 - \delta/2$ on which, simultaneously for all $k \in \mathcal{K}_{\mathrm{adm}}$:
1. $\frac{3}{4}\widetilde{S}_k + (1 - \eta_k(\delta))\sigma^2 \le \widetilde{R}_k \le \frac{5}{4}\widetilde{S}_k + (1 + \eta_k(\delta))\sigma^2$.
2. $c_-\, \sigma^2 \le \hat{\sigma}_{\mathrm{adm}}^2 \le c_+\, \sigma^2$, where $c_- = 1 - \eta_{\max}(\delta)$ and $c_+ = 1 + \eta_{\max}(\delta) + \frac{5}{4}\beta_\star$.

**Proof.**
Fix any $k \in \mathcal{K}_{\mathrm{adm}}$ (so $\rho_k \ge \rho_{\min} > 0$). Conditional on $(X, y_{\mathcal{D}_1})$, the $\mathcal{D}_2$-weights $\{w_{ji}^{(k)}\}$, active centers $\mathcal{A}_k$, ridge $\{\tau_j\}$, and basis $\widehat{B}_k$ are deterministic and independent of $\varepsilon_{\mathcal{D}_2}$. Applying `L4(1)` and `L4(3)(b)` on $\mathcal{D}_2$ yields
$$
\widetilde{R}_k
= \frac{F_{\mathrm{LOO1}}^{(k)}(\widehat{B}_k)}{N_{\mathrm{tot}}^{(k)} \rho_k}
= \widetilde{S}_k + \sigma^2 + \frac{2 C_k(\widehat{B}_k)}{N_{\mathrm{tot}}^{(k)} \rho_k} + \frac{Q_k(\widehat{B}_k) - \mathbb{E}[Q_k(\widehat{B}_k) \mid X, y_{\mathcal{D}_1}]}{N_{\mathrm{tot}}^{(k)} \rho_k},
$$
where $Q_k(\widehat{B}_k) = \varepsilon_{\mathcal{D}_2}^\top M_k(\widehat{B}_k) \varepsilon_{\mathcal{D}_2}$ and $\mathbb{E}[Q_k(\widehat{B}_k) \mid X, y_{\mathcal{D}_1}] = \sigma^2 \operatorname{tr}(M_k(\widehat{B}_k)) = \sigma^2 N_{\mathrm{tot}}^{(k)} \rho_k$.

*Step 1 (Quadratic term $Q_k$).* By `L4(2)`,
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

*Step 2 (Cross term $C_k$).* From the proof of `L4(3)(a)`, $C_k(\widehat{B}_k) = (A_k^\top v_k)^\top \varepsilon_{\mathcal{D}_2}$ with deterministic vector $A_k^\top v_k \in \mathbb{R}^{n_2}$ satisfying $\|A_k^\top v_k\|_2^2 \le \|M_k(\widehat{B}_k)\|_{\mathrm{op}} S_k(\widehat{B}_k) \le \frac{\mu_{\max}^{(k)} N_{\mathrm{tot}}^{(k)}}{1 - \ell_{\max}} S_k(\widehat{B}_k)$. By sub-Gaussian Hoeffding's inequality with $t_C = K_\varepsilon \sigma \|A_k^\top v_k\|_2 \sqrt{2 L}$, with conditional probability at least $1 - \frac{\delta}{4(K+1)}$:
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

### Lemma B (PSD Operator Sandwich for Slope-Energy Noise Matrix $P_{k,a}$ and Observable Weak-Axis SNR Concentration)

**Statement.** Fix $k \in \{0, \dots, K\}$ with $\mathcal{A}_k \neq \emptyset$ and any axis $a \in \{1, \dots, m\}$. For each $j \in \mathcal{A}_k$, let $\mu_{k,j,a} := \gamma_{j,a}(\widehat{B}_k) + b_{j,\mathrm{ridge},a} + b_{j,\mathrm{leak},a} + b_{j,\mathrm{curv},a}$ be the deterministic expected slope from `L5(2)(a)`, $\bar{\mu}_{k,a}^2 := \frac{1}{N_{\mathrm{tot}}^{(k)}} \sum_{j \in \mathcal{A}_k} N_j^{(k)} \mu_{k,j,a}^2$, and let $u_{k,j,a} \in \mathbb{R}^{n_2}$ have entries $a_{ji}(v_{j,a}^\top z_{ji}(\widehat{B}_k))$ for $i \in \mathcal{I}_j^{(k)}$ and $0$ otherwise. Define $U_{k,a} \in \mathbb{R}^{|\mathcal{A}_k| \times n_2}$ with rows $\sqrt{N_j^{(k)}} u_{k,j,a}^\top$, $m_{k,a} \in \mathbb{R}^{|\mathcal{A}_k|}$ with entries $\sqrt{N_j^{(k)}} \mu_{k,j,a}$, and $P_{k,a} := U_{k,a}^\top U_{k,a} \in \mathbb{R}^{n_2 \times n_2}$. Then:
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
**Part 1.** By `L5(2)(a)`, $c_{j,a}(\widehat{B}_k) = \mu_{k,j,a} + u_{k,j,a}^\top \varepsilon_{\mathcal{D}_2}$. Multiplying by $\sqrt{N_j^{(k)}}$ and taking the squared Euclidean norm over $j \in \mathcal{A}_k$ gives $N_{\mathrm{tot}}^{(k)} \hat{E}_{k,a} = \|m_{k,a} + U_{k,a}\varepsilon_{\mathcal{D}_2}\|_2^2 = \|m_{k,a}\|_2^2 + 2 m_{k,a}^\top U_{k,a} \varepsilon_{\mathcal{D}_2} + \varepsilon_{\mathcal{D}_2}^\top P_{k,a} \varepsilon_{\mathcal{D}_2}$. By `L5(3)(a)` (with $\sigma_i^2 = 1$), $\|u_{k,j,a}\|_2^2 = \sum_{i \in \mathcal{I}_j^{(k)}} a_{ji}^2 (v_{j,a}^\top z_{ji}(\widehat{B}_k))^2 = [V_j(\widehat{B}_k)]_{aa}$, so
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
proving $0 \preceq P_{k,a} \preceq S := \operatorname{diag}(s_{k,a,1}, \dots, s_{k,a,n_2})$. Immediately $\|P_{k,a}\|_{\mathrm{op}} \le \|S\|_{\mathrm{op}} = \max_{i \in \mathcal{D}_2} s_{k,a,i}$. For the Frobenius norm, $0 \preceq P_{k,a} \preceq S$ implies both $\operatorname{tr}(P_{k,a}^2) \le \operatorname{tr}(S^2) = \|s_{k,a}\|_2^2$ (as in `L4(2)`) and $\operatorname{tr}(P_{k,a}^2) \le \|P_{k,a}\|_{\mathrm{op}} \operatorname{tr}(P_{k,a}) \le (\max_i s_{k,a,i}) N_{\mathrm{tot}}^{(k)} \nu_{k,a}$. Dividing by $N_{\mathrm{tot}}^{(k)} \nu_{k,a} > 0$ gives the stated bounds.

**Part 2.** Fix $k \in \mathcal{K}_{\mathrm{adm}}$ and $a \in \{1, \dots, m\}$ with $\nu_{k,a} > 0$. Conditional on $(X, y_{\mathcal{D}_1})$, $m_{k,a}$, $U_{k,a}$, and $P_{k,a}$ are deterministic and independent of $\varepsilon_{\mathcal{D}_2}$, with $\mathbb{E}[\varepsilon_{\mathcal{D}_2}^\top P_{k,a} \varepsilon_{\mathcal{D}_2} \mid X, y_{\mathcal{D}_1}] = \sigma^2 \operatorname{tr}(P_{k,a}) = N_{\mathrm{tot}}^{(k)} \sigma^2 \nu_{k,a}$. Dividing Part 1 by $N_{\mathrm{tot}}^{(k)} \sigma^2 \nu_{k,a}$ gives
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

Set $\mathcal{E}_\delta := \mathcal{E}_{\mathrm{risk}} \cap \mathcal{E}_{\mathrm{snr}}$. By Lemmas A and B and a union bound, $\mathbb{P}(\mathcal{E}_\delta \mid X, y_{\mathcal{D}_1}) \ge 1 - \delta$. Work on $\mathcal{E}_\delta$ throughout.

1. **Noise-variance sandwich:** Direct from Lemma A(2). When $\eta_{\max}(\delta) \le \frac{1}{4}$ and $\beta_\star \le \frac{1}{4}$, $c_- \ge 1 - \frac{1}{4} = \frac{3}{4}$ and $c_+ \le 1 + \frac{1}{4} + \frac{5}{16} = \frac{25}{16}$.

2. **Weak-axis SNR guard soundness:** For any $k \in \mathcal{K}_{\mathrm{adm}}$, we have $\nu_{k,m} > 0$, so Lemma B(2) and Part 1 ($c_- \sigma^2 \le \hat{\sigma}_{\mathrm{adm}}^2 \le c_+ \sigma^2$, with $c_- \ge \frac{3}{4} > 0$) give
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
   Now let $k, k' \in \mathcal{K}_{\mathrm{safe}}$ ($k < k'$) satisfy $\widetilde{S}_k \le \frac{4}{15}\Delta_{\mathrm{tol}}(k, k')$. By Lemma A(1) and $\widetilde{S}_{k'} \ge 0$, $\sigma^2$ cancels identically in $\widetilde{R}_k - \widetilde{R}_{k'}$:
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
   Applying Lemma A(1) to both sides and cancelling $\sigma^2$ identically yields
   $$
   \frac{3}{4}\widetilde{S}_{\widehat{k}} \le \frac{5}{4}\widetilde{S}_r + \sigma^2(\eta_{\widehat{k}}(\delta) + \eta_r(\delta)) + \Delta_{\mathrm{tol}}(\widehat{k}, k_{\min}).
   $$
   Using $\eta_{\widehat{k}}(\delta) + \eta_r(\delta) \le 2\eta_{\max}(\delta)$ and $\Delta_{\mathrm{tol}}(\widehat{k}, k_{\min}) = 2 \hat{\sigma}_{\mathrm{adm}}^2 (\eta_{\widehat{k}}(\delta) + \eta_{k_{\min}}(\delta)) \le 4 c_+ \sigma^2 \eta_{\max}(\delta)$, multiplying by $\frac{4}{3}$ and minimizing over $r \in \mathcal{K}_{\mathrm{safe}}$ gives
   $$
   \widetilde{S}_{\widehat{k}} \le \frac{5}{3}\min_{r \in \mathcal{K}_{\mathrm{safe}}} \widetilde{S}_r + \frac{8}{3}(1 + 2 c_+)\,\sigma^2 \eta_{\max}(\delta). \qquad \square
   $$

---

### Lemma C (Exact Epanechnikov Mass–Volume Monotonicity, $\alpha$-Inflation, and Finite-Step Termination)

**Statement.** Consider the Epanechnikov kernel $K(t) = (1 - t^2)_+$ and target mass $N_{\mathrm{loc}} \in (1, n)$.
1. **Population monotonicity and orthogonal expansion (all $h_k, h_{k,\perp} > 0$):** Under the assumptions of `L2(1)` ($X_1, \dots, X_n \stackrel{\text{i.i.d.}}{\sim} N(0, I_d)$, $1 \le m < d$, deterministic $B_k$ independent of $X$), let $h_\perp := h / \alpha \in (0, \infty]$ and write $\overline{M}(h, \ell, \alpha)$ for the expected mass from `L2(1)`.
   - Expected feasibility $\overline{M}(h, \ell, 0) \ge N_{\mathrm{loc}}$ requires $h \ge h_{\mathrm{feas}}(\ell, N_{\mathrm{loc}})$ (`L2(1)`).
   - Suppose $(h, \ell, \alpha)$ and $(h', \ell', \alpha')$ both satisfy $\overline{M} = N_{\mathrm{loc}}$ with interior solutions $\alpha, \alpha' \in (0, 1)$.
     - (a) *Shrinking $h$:* If $\ell' = \ell$ and $0 < h' < h$, then $h_\perp' > h_\perp$ and $\alpha' < \alpha$.
     - (b) *Inflating $\ell_m$:* If $h' = h$, $\ell_a' = \ell_a$ for $a < m$, and $0 < \ell_m < \ell_m' \le 1$, then $h_\perp' > h_\perp$ and $\alpha' < \alpha$ (conversely, decreasing $\ell_m$ forces $\alpha' > \alpha$ and $h_\perp' < h_\perp$, matching `L1(4)(b)` for Gaussian kernels).
2. **Deterministic finite-step termination:** For any fixed dataset $X$ with centers $c_j = x_j$ ($j \in \mathcal{S}$), $h_k = h_0 a^{-k}$ ($a > 1$), and spectrum floor $\ell_{k,a} \ge \delta_0^\beta > 0$, if $\delta_{\min} := \inf_{k \ge 0} \min_{j \in \mathcal{S},\, i \neq j} \|B_k^\top (x_i - c_j)\|_2 > 0$, then for every $k \ge K_{\max} := \lceil \log_a(h_0 / (\delta_{\min} \delta_0^{\beta/2})) \rceil_+ + 1$ we have $\frac{1}{|\mathcal{S}|}\sum_{j \in \mathcal{S}} \sum_{i=1}^n w_{ji}^{(k)}(\alpha = 0) = 1 < N_{\mathrm{loc}}$, triggering `local_mass_limit`.

**Proof.**
**Part 1.** The feasibility cutoff $h \ge h_{\mathrm{feas}}(\ell, N_{\mathrm{loc}})$ is `L2(1)`. For monotonicity, define
$$
g(h, \ell, h_\perp) := \mathbb{E}\!\left[K\!\left(\sum_{a=1}^m \frac{2 \ell_a Z_a^2}{h^2} + \frac{2 W_\perp}{h_\perp^2}\right)\right],
$$
where $Z_1, \dots, Z_m \stackrel{\text{i.i.d.}}{\sim} N(0, 1)$ and $W_\perp \sim \chi^2_{d-m}$ ($d - m \ge 1$) are independent, so $\overline{M}(h, \ell, \alpha) = 1 + (n - 1) g(h, \ell, h / \alpha)$ by `L2(1)`. For any $(h, \ell, h_\perp) \in (0, \infty) \times (0, 1]^m \times (0, \infty)$, let $T(h, \ell, h_\perp) := \sum_{a=1}^m \frac{2\ell_a Z_a^2}{h^2} + \frac{2 W_\perp}{h_\perp^2}$. Because $(Z_1, \dots, Z_m, W_\perp)$ has a strictly positive density on $\mathbb{R}^m \times (0, \infty)$, the event $A := \{T(h, \ell, h_\perp) < 1\}$ has $\mathbb{P}(A) > 0$. Since $K(t) = (1 - t^2)_+$ is non-increasing on $[0, \infty)$ and strictly decreasing on $[0, 1]$, any change that strictly increases $T$ a.s. strictly decreases $g$, and any change that strictly decreases $T$ a.s. strictly increases $g$:
- (a) If $0 < h' < h$ and $\ell' = \ell$, then $T(h', \ell, h_\perp) > T(h, \ell, h_\perp)$ a.s., so $g(h', \ell, h_\perp) < g(h, \ell, h_\perp) = g(h', \ell, h_\perp')$. Since $h_\perp \mapsto g(h', \ell, h_\perp)$ is strictly increasing, we must have $h_\perp' > h_\perp$, and therefore $\alpha' = h' / h_\perp' < h / h_\perp = \alpha$.
- (b) If $h' = h$, $\ell_a' = \ell_a$ ($a < m$), and $\ell_m' > \ell_m$, then $T(h, \ell', h_\perp) > T(h, \ell, h_\perp)$ a.s., so $g(h, \ell', h_\perp) < g(h, \ell, h_\perp) = g(h, \ell', h_\perp')$, forcing $h_\perp' > h_\perp$ and $\alpha' = h / h_\perp' < h / h_\perp = \alpha$.

**Part 2.** For $k \ge K_{\max}$, $h_k = h_0 a^{-k} < \delta_{\min} \delta_0^{\beta/2}$. At $\alpha = 0$, for every $j \in \mathcal{S}$ and $i \neq j$,
$$
t_{ji}^{(k)}(0) = \sum_{a=1}^m \frac{\ell_{k,a} \langle b_{k,a}, x_i - c_j\rangle^2}{h_k^2} \ge \frac{\delta_0^\beta \|B_k^\top (x_i - c_j)\|_2^2}{h_k^2} \ge \frac{\delta_0^\beta \delta_{\min}^2}{h_k^2} > 1,
$$
so $w_{ji}^{(k)}(0) = K(t_{ji}^{(k)}(0)) = 0$. Only $i = j$ survives ($w_{jj}^{(k)}(0) = K(0) = 1$), giving average mass $1 < N_{\mathrm{loc}}$. $\square$

---

### Lemma D (Coupled Subcritical Spectrum–Bandwidth–Noise Recursion)

**Motivation / Bridge to `LOO1-WLS-ADP`.** In `subcritical_eigenvalues` (`ADP/engine/common/loo1_wls.py:413-455`), $\ell_{k+1,a} = \max(s_{k,a}/s_{k,1}, \delta_0)^\beta$ where $s_{k,a}^2 / N_{\mathrm{tot}}^{(k)}$ are the eigenvalues of $\frac{1}{N_{\mathrm{tot}}^{(k)}} \sum_{j \in \mathcal{A}_k} N_j^{(k)} c_j(\widehat{B}_k) c_j(\widehat{B}_k)^\top$. By Lemma B(1) (`L5(2)(a), (3)(a)`), its $(a, a)$ expected diagonal entry is $\bar{\mu}_{k,a}^2 + \sigma^2 \nu_{k,a}$, where `L5(3)(b)–(c)` and `L2(2)` give $\Sigma_{j,aa}(B_k) < h_k^2 / \ell_{k,a}$, $\overline{\Sigma}_{mm}^{\mathrm{pop}} \le \min(2, \kappa_m h_k^2 / \ell_{k,m})$, and $\nu_{k,a} \asymp \frac{1}{N_{\mathrm{loc}} \min(v_{\max}, c_K h_k^2 / \ell_{k,a})}$. This motivates the exact diagonal expected-energy map below.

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
- (a) Since $\lambda_m \le \lambda_1$ and $\ell \le 1$, $\frac{\lambda_m + \kappa_h \ell}{\lambda_1 + \kappa_h} \le 1$ (strict if $\lambda_m < \lambda_1$ and $\ell < 1$, and even at $\ell = 1$, $\frac{\lambda_m + \kappa_h}{\lambda_1 + \kappa_h} < 1$ when $\lambda_m < \lambda_1$). Also $\frac{\lambda_m + \kappa_h \ell}{\lambda_1 + \kappa_h} \ge \frac{\lambda_m}{\lambda_1} \iff \kappa_h(\lambda_1 \ell - \lambda_m) \ge 0$, which holds for all $\ell \ge \ell_{\star,m}$ because $\ell_{\star,m} = (\lambda_m/\lambda_1)^{\beta/2} \ge \lambda_m/\lambda_1$ (strictly $>$ when $\lambda_m < \lambda_1$ since $\beta/2 < 1$). Taking the $(\beta/2)$-th power gives $\Phi_h([\ell_{\star,m}, 1]) \subseteq [\ell_{\star,m}, 1]$ (and $\subseteq (\ell_{\star,m}, 1)$ if $\lambda_m < \lambda_1$).
- (b) Differentiating $\log \Phi_h(e^u) = \frac{\beta}{2}\log(\lambda_m + \kappa_h e^u) - \frac{\beta}{2}\log(\lambda_1 + \kappa_h)$ on $u \in [\log \ell_{\star,m}, 0]$ gives $\frac{d}{du}\log\Phi_h(e^u) = \frac{\beta}{2}\frac{\kappa_h e^u}{\lambda_m + \kappa_h e^u} \in (0, \frac{\beta}{2})$. By Banach's fixed-point theorem, $\Phi_h$ has a unique attracting fixed point $\ell_m^{\mathrm{eq}}(h) \in [\ell_{\star,m}, 1]$. Moreover, on the entire half-line $u \in (-\infty, 0]$ ($\ell = e^u \in (0, 1]$), $u \mapsto \log \Phi_h(e^u)$ is continuous, piecewise smooth, and satisfies $0 \le \frac{d}{du}\log \Phi_h(e^u) < \frac{\beta}{2}$ wherever $c_K h^2 / e^u \neq v_{\max}$ (the derivative is $0$ when $c_K h^2 / e^u > v_{\max}$ and $\frac{\beta}{2}\frac{\kappa_h e^u}{\lambda_m + \kappa_h e^u} < \frac{\beta}{2}$ when $c_K h^2 / e^u < v_{\max}$). Hence $u \mapsto \log \Phi_h(e^u)$ is a global contraction on $(-\infty, 0]$ with Lipschitz constant $\le \beta/2 < 1/2$, so $\ell_m^{\mathrm{eq}}(h)$ is the unique globally attracting fixed point on all of $(0, 1]$.
- (c) If $\lambda_m = \lambda_1$, $\ell_{\star,m} = 1$ and $\Phi_h(1) = 1$, so $\ell_m^{\mathrm{eq}}(h) \equiv 1$. If $\lambda_m < \lambda_1$, then $\ell_m^{\mathrm{eq}}(h) \in (\ell_{\star,m}, 1) \subset (\lambda_m/\lambda_1, 1)$. Define $G(\ell, \kappa) := \log \ell - \frac{\beta}{2}\log\frac{\lambda_m + \kappa \ell}{\lambda_1 + \kappa} = 0$. Then
  $$
  \frac{\partial G}{\partial \ell} = \frac{1}{\ell}\left(1 - \frac{\beta}{2}\frac{\kappa \ell}{\lambda_m + \kappa \ell}\right) > \frac{1 - \beta/2}{\ell} > 0,
  \qquad
  \frac{\partial G}{\partial \kappa} = -\frac{\beta}{2}\cdot\frac{\lambda_1 \ell - \lambda_m}{(\lambda_m + \kappa \ell)(\lambda_1 + \kappa)} < 0,
  $$
  since $\lambda_1 \ell > \lambda_m$. By the implicit function theorem, $\frac{d\ell_m^{\mathrm{eq}}}{d\kappa} = -\frac{\partial G/\partial \kappa}{\partial G/\partial \ell} > 0$. Because $\kappa_h \propto h^{-2}$ strictly increases as $h \downarrow 0$, $\ell_m^{\mathrm{eq}}(h)$ is strictly decreasing in $h$. As $\kappa_h \to \infty$, $\ell_m^{\mathrm{eq}}(h) \in [\ell_{\star,m}, 1]$ satisfies $\ell_m^{\mathrm{eq}}(h) = (\ell_m^{\mathrm{eq}}(h))^{\beta/2}(1 + O(\kappa_h^{-1}))$, so $(\ell_m^{\mathrm{eq}}(h))^{1 - \beta/2} \to 1$, whence $\ell_m^{\mathrm{eq}}(h) \to 1$. The small-$\kappa_h$ expansion follows from $\frac{\lambda_m + \kappa_h \ell}{\lambda_1 + \kappa_h} = \frac{\lambda_m}{\lambda_1}(1 + O(\kappa_h \ell / \lambda_m))$. $\square$

---

### Lemma E (Exact Disjoint-Cell Grassmannian One-Step Newton Noise-to-Curvature Ratio)

**Statement.** Consider $M \ge 1$ pairwise disjoint active neighborhoods $\mathcal{I}_1, \dots, \mathcal{I}_M \subset \{1, \dots, n\}$ ($k_j := |\mathcal{I}_j| \ge m + 2$) with uniform positive weights $w_{ji} = w_j \in (0, 1]$ on $\mathcal{I}_j$ (so $N_j = k_j w_j$ and $a_{ji} = 1/k_j$), deterministic given $X$. Assume for every $j \in \{1, \dots, M\}$ that $\tau_j = 0$, $\Sigma_j(B_\star) \succ 0$, the signal is locally linear on $\mathcal{I}_j$ with $\gamma_{j,m} \neq 0$, and conditional on $X$, $\varepsilon_1, \dots, \varepsilon_n \stackrel{\text{i.i.d.}}{\sim} N(0, \sigma^2)$ ($\sigma > 0$). Let $u \in S_\star^\perp$ ($\|u\|_2 = 1$), $d_{j,u} := u^\top \Sigma_{j,\perp \mid Z} u \ge 0$ (`L3(3)`), and assume $\sum_{j=1}^M N_j \gamma_{j,m}^2 d_{j,u} > 0$. Then:
1. **Exact conditional-on-$X$ one-step Newton ratio:**
   $$
   \mathrm{Ratio}(u)
   := \frac{\mathrm{Var}\!\left(\sum_{j=1}^M D F_{\mathrm{WLS}, j}(B_\star)[u e_m^\top] \,\Big|\, X\right)}{\left(\sum_{j=1}^M D^2 F_{\mathrm{WLS}, j}^{\mathrm{sig}}(B_\star)[u e_m^\top, u e_m^\top]\right)^2}
   = \frac{\sigma^2 \sum_{j=1}^M (N_j^2 / k_j)\, \gamma_{j,m}^2 \bigl(1 + \mathrm{SNR}_{j,m}^{-2}(B_\star)\bigr)\, d_{j,u}}{\left(\sum_{j=1}^M N_j \gamma_{j,m}^2 d_{j,u}\right)^2}.
   $$
2. **Non-asymptotic bandwidth lower bound (boxcar weights, constant slope):** If $w_j = 1$ ($N_j = k_j$, $k_{\max} := \max_j k_j$, $n_{\mathrm{tot}} := \sum_{j=1}^M k_j \le n$), $\gamma_{j,m} \equiv \gamma_m \neq 0$, and the neighborhoods are contained in the anisotropic ellipsoid $t_{ji} < 1$ of `L5(1)` at $B_k = B_\star$, then
   $$
   \mathrm{Ratio}(u)
   > \frac{\sigma^2}{\gamma_m^2 \sum_{j=1}^M k_j d_{j,u}} \left(1 + \frac{\sigma^2 \ell_{k,m}}{k_{\max} \gamma_m^2 h_k^2}\right).
   $$
   Summing over any orthonormal basis $\{u_1, \dots, u_{d-m}\}$ of $S_\star^\perp$ with $\bar{d}_{\max} := \max_r \frac{1}{n_{\mathrm{tot}}} \sum_{j=1}^M k_j d_{j,u_r} > 0$:
   $$
   \sum_{r=1}^{d-m} \mathrm{Ratio}(u_r)
   > \frac{\sigma^2 (d - m)}{n_{\mathrm{tot}} \gamma_m^2 \bar{d}_{\max}} \left(1 + \frac{\sigma^2 \ell_{k,m}}{k_{\max} \gamma_m^2 h_k^2}\right).
   $$

**Proof.**
**Part 1.** Since $\mathcal{I}_1, \dots, \mathcal{I}_M$ are pairwise disjoint and $\varepsilon_1, \dots, \varepsilon_n$ are conditionally independent given $X$, the directional derivatives $D F_{\mathrm{WLS}, j}(B_\star)[u e_m^\top]$ are conditionally independent across $j$. For uniform weights $a_{ji} = 1/k_j$, $H_j$ is a symmetric orthogonal projector ($H_j^\top = H_j = H_j^2$), so
$$
\mathrm{Var}(L_{j,u}(\varepsilon) \mid X)
= \frac{\sigma^2}{k_j^2} v_u^\top (I_{k_j} - H_j)^2 v_u
= \frac{\sigma^2}{k_j} \cdot \frac{1}{k_j} v_u^\top (I_{k_j} - H_j) v_u
= \frac{\sigma^2}{k_j}\, d_{j,u}.
$$
When $d_{j,u} = 0$, $L_{j,u}(\varepsilon) = 0$ a.s. and both $D F_{\mathrm{WLS},j}$ and the $j$-th summand vanish. When $d_{j,u} > 0$, `L3(2)` (with exact equality for uniform weights) gives
$$
\mathrm{Var}\!\left(D F_{\mathrm{WLS}, j}(B_\star)[u e_m^\top] \,\Big|\, X\right)
= 4 N_j^2 \gamma_{j,m}^2 \bigl(1 + \mathrm{SNR}_{j,m}^{-2}(B_\star)\bigr) \frac{\sigma^2}{k_j} d_{j,u}.
$$
Summing over $j = 1, \dots, M$ and dividing by the squared total curvature $\bigl(\sum_{j=1}^M 2 N_j \gamma_{j,m}^2 d_{j,u}\bigr)^2 = 4\bigl(\sum_{j=1}^M N_j \gamma_{j,m}^2 d_{j,u}\bigr)^2$ from `L3(3)` cancels the factor $4$ identically and proves Part 1.

**Part 2.** For $w_j = 1$ ($N_j = k_j$, $a_{ji} = 1/k_j$, $\tau_j = 0$), `L5(3)(a)` gives $V_{j,m}(B_\star) = \frac{\sigma^2}{k_j} [\Sigma_j(B_\star)^{-1}]_{mm}$, and `L5(3)(c)` gives $[\Sigma_j(B_\star)^{-1}]_{mm} > \frac{\ell_{k,m}}{h_k^2}$. Hence $\mathrm{SNR}_{j,m}^{-2}(B_\star) = V_{j,m}(B_\star)/\gamma_m^2 > \frac{\sigma^2 \ell_{k,m}}{k_j \gamma_m^2 h_k^2} \ge \frac{\sigma^2 \ell_{k,m}}{k_{\max} \gamma_m^2 h_k^2}$ for every $j$. Substituting into Part 1 with $N_j^2 / k_j = k_j$ and $\gamma_{j,m} \equiv \gamma_m$ cancels one factor of $\gamma_m^2 \sum_j k_j d_{j,u} > 0$, yielding the bound on $\mathrm{Ratio}(u)$. Summing over $\{u_1, \dots, u_{d-m}\}$ and using $\sum_j k_j d_{j,u_r} \le n_{\mathrm{tot}} \bar{d}_{\max}$ gives the final inequality. $\square$

---

### Proof of Theorem 2

1. **Part 1** is Lemma C(1)–(2) combined with `L2(1)`.
2. **Part 2** is Lemma D(2), bridged to `LOO1-WLS-ADP` via `L5(2)–(3)` and `L2(2)`, together with Fact 3 (`problem.md:53-57`) in the signal-dominated basin $h_k \gg h_{\mathrm{infl},m}$ where $\ell_{k,m} \approx \ell_{\star,m} > 0$ keeps local Gram matrices well-conditioned and population bias decays as $O(h_k^4)$. As $h_k$ drops into Regime III below $h_{\mathrm{infl},m}$, Lemma D(2)(c) forces $\ell_m^{\mathrm{eq}}(h) \uparrow 1$, which by Lemma C(1)(b) further increases $h_{k,\perp}$ and shrinks $h_{k,m} = h_k / \sqrt{\ell_{k,m}}$ faster than $h_k$.
3. **Part 3** follows directly from Lemma E(1)–(2): the lower bound on $\sum_{r=1}^{d-m} \mathrm{Ratio}(u_r)$ explicitly separates the variance-doubling / $\ell_{k,m}$-inflation threshold $\frac{\sigma^2 \ell_{k,m}}{k_{\max} \gamma_m^2 h_k^2} = 1$ (where the inflation factor $1 + \mathrm{SNR}_{j,m}^{-2}$ exceeds $2$) from the deeper local perturbation breakdown threshold $\sum_{r=1}^{d-m} \mathrm{Ratio}(u_r) \ge 1$ at $h_k^2 / \ell_{k,m} \lesssim \frac{\sigma^4(d-m)}{n_{\mathrm{tot}} k_{\max} \gamma_m^4 \bar{d}_{\max}}$ (when $\frac{\sigma^2(d-m)}{n_{\mathrm{tot}} \gamma_m^2 \bar{d}_{\max}} < 1$). *(Remark: comparing $B_\star$ directly against a global $\pi/2$ swap $b_{\star,m} \mapsto u \in S_\star^\perp$ balances global signal loss $n_{\mathrm{tot}} \gamma_m^2 \bar{\Sigma}_{mm}$ against $M$-cell noise fitting $\Theta(\sigma^2 \sqrt{M(d-m)})$, giving the intermediate swap scale $\bar{\Sigma}_{mm} \asymp \frac{\sigma^2}{\gamma_m^2}\sqrt{\frac{d-m}{n_{\mathrm{tot}} N_{\mathrm{loc}}}}$ — the exact geometric mean of the variance-doubling and local Newton breakdown scales.)* Because Theorem 1(2) excludes any step whose $\mathrm{SNR}_{k,m}^2 < \tau_{\mathrm{low}}(k)$ (which scales as $\frac{4}{5}\tau_{\mathrm{snr}}$ for large $n_2$), choosing $\tau_{\mathrm{snr}} \ge 2$ halts the outer loop before crossing the variance-doubling boundary. $\square$

---

## Potential Weak Points / Assumptions to Check

1. **Homoskedastic narrowing (`problem.md:9`):** Theorem 1 and Lemmas A, B rely on homoskedastic $\sigma^2$ so that $\sigma^2$ factors out of $\operatorname{tr}(M_k)$ and $\operatorname{tr}(P_{k,a})$. Under strong heteroskedasticity $\sigma_i^2 \in [\sigma_{\min}^2, \sigma_{\max}^2]$, `L5(3)` still bounds $V_{j,a}$, while $\rho_k$ would need local residual-variance weighting.
2. **Sample-splitting overhead & $\gamma_n$ calibration:** Splitting into $\mathcal{D}_1 \sqcup \mathcal{D}_2$ halves the fitting sample size (a $2\times$ constant-factor cost, reversible in practice by refitting at $\widehat{k}_{\mathrm{safe}}$ on all $n$ points, though Theorem 1 applies strictly to the $\mathcal{D}_1$-fitted iterate). In $\Delta_{\mathrm{tol}}(k, r)$, $\gamma_n = \frac{2 c_0 K_\varepsilon^2}{1 - \ell_{\max}}$ involves the sub-Gaussian parameter $K_\varepsilon$ ($= 1$ for Gaussian noise) and universal Hanson–Wright constant $c_0$.
3. **Diagonal & disjoint-cell idealizations in Theorem 2:** Lemma D analyzes the diagonal expected-energy recursion (exact when the slope Gram matrix is aligned and diagonal, omitting off-diagonal cross-axis leakage from misaligned $B_k$), and Lemma E requires disjoint uniform-weight neighborhoods with $\tau_j = 0$ and locally linear signal to invoke `L3(2)–(3)` with exact equality; overlapping Epanechnikov neighborhoods introduce positive cross-center covariance of order $O(N_{\mathrm{loc}})$ in the numerator that scales similarly up to kernel-overlap constants.
4. **Non-emptiness of $\mathcal{K}_{\mathrm{snr}}$:** If the weak axis is globally below the detection threshold at all scales $k \in \mathcal{K}_{\mathrm{adm}}$ (so $\mathcal{K}_{\mathrm{snr}} = \emptyset$), $\widehat{k}_{\mathrm{safe}}$ falls back to $\mathcal{K}_{\mathrm{adm}}$ and retains the global risk oracle inequality (Theorem 1(4)) without weak-axis SNR guarantees.
