# Draft p2 — Round 2
- **Direction:** Question 2 (`problem.md:95-97`): (Part I) Sharp single-kernel impossibility & sign-invariance minimax lower bound; (Part II) Oracle-free per-axis SNR bandwidth freezing (`Algorithm 1`) with high-probability freeze-trigger correctness and non-asymptotic recovery on overlapping, ridge-regularized, leverage-capped `LOO1-WLS`.
- **Method:** (Part I) Exact random-sign mixture Fisher information + orthographic sign-aligned chart + 1D cosine-squared van Trees inequality; (Part II) Sample-split `LOO1-WLS` with $O(k_j m^2)$ exact trace estimator $\hat{\sigma}_k^2$, slope-operator PSD sandwich for SNR concentration, overlap-multiplicity Frobenius control, chromatic weighted Chernoff curvature bound, and dyadic-shell peeling.
- **Dependencies:** `L1`, `L3`, `L4`, `L5` (from `ledger.md`); avoids `D1`–`D3`.
- **Python Checks:** `/home/papayka/Documents/AMI/Vlad_EDR/EDR_code/cogentic_runs/agy-weak-edr/rounds/r02/scripts/check_p2.py` — **PASS** (all Fisher-information, sign-alignment, $O(k_j m^2)$ trace, $Q_{k,a}$ PSD sandwich, rank-deficient $P_{Z,j}$ 2-term identity, leverage-cap $\Delta_j$, polar-chart Lipschitz, overlap Frobenius, and $C(Y)=f^\top M(Y)\varepsilon$ checks verified to machine precision $10^{-14}$–$10^{-16}$).

---

## Notation, Symbol Conventions, and Model Narrowing Disclosures

- **Squared SNR Convention:** Matching `problem.md`, `L3`, and `L5`, we write **squared** local SNR as $\mathrm{SNR}_{\mathrm{loc}, a}^2 := \frac{N_{\mathrm{loc}} \lambda_a v_a}{\sigma^2}$ (and $\mathrm{SNR}_{\mathrm{loc}, m}^2 := \frac{N_{\mathrm{loc}} \varepsilon^2 v_m}{\sigma^2}$ in the weak linear model $\lambda_m = \varepsilon^2$). All rates and thresholds below use this squared convention explicitly.
- **Model Narrowing Disclosure (relative to `problem.md:9`):** While `problem.md:9` permits heteroskedastic errors $\mathrm{Cov}(\varepsilon_i, \varepsilon_r \mid X) = \sigma_i^2 \delta_{ir}$, Theorems 1–3 below assume homoskedastic Gaussian noise $\varepsilon \mid X \sim N(0, \sigma^2 I_n)$. For the minimax lower bound (Theorem 1), restricting to a homoskedastic Gaussian sub-model strictly strengthens the lower bound. For Theorems 2–3, homoskedasticity is required for `L4` Part 3(b)'s $\sigma^2$ factorization and Gaussian Hanson–Wright concentration (the deterministic geometry and PSD/Frobenius bounds in Lemmas B–C hold pathwise without noise assumptions).
- **Multi-Step Conditioning Discipline:** For outer steps $k \ge 1$, data-adaptive $(B_k, \ell_k, \alpha_k)$ depend on $y$. Algorithm 1 enforces explicit **sample splitting** (Fold 1 constructs $(B_k, \ell_k, \alpha_k, h_{\mathrm{freeze}})$ and centers; Fold 2 evaluates the freeze diagnostic and final `LOO1-WLS` objective), so conditional on Fold 1 and $X^{(2)}$, all weights $w_{ji}^{(k)}$, supports $\mathcal{I}_j^{(k)}$, and $B_k$ are strictly deterministic given $X^{(2)}$ and independent of $\varepsilon^{(2)}$.

---

## Main Claim

1. **Theorem 1 (Sign-Invariance Minimax Lower Bound & Single-Kernel Rate Impossibility):**
   Let $1 \le m < d$ and $p := d - m + 1 \ge 2$ be the dimension of the orthogonal complement $S_1^\perp = \mathrm{col}(B_{\star, 1:(m-1)})^\perp$ of $m - 1$ known strong axes. Consider $J \ge 1$ independent local neighborhoods $\mathcal{I}_1, \dots, \mathcal{I}_J$ of size $N_{\mathrm{loc}} \ge 1$ ($n = J N_{\mathrm{loc}}$) with centered covariates $x_{ji} \stackrel{\text{i.i.d.}}{\sim} N(0, v_m I_p)$ ($v_m \in (0, 1]$) and weak linear responses $y_{ji} = \varepsilon b_\star^\top x_{ji} + \xi_{ji}$, $\xi_{ji} \stackrel{\text{i.i.d.}}{\sim} N(0, \sigma^2)$ independent of $X$, $b_\star \in S^{p-1}$. Let $\mathcal{E}_{\mathrm{sign}}$ be the class of all measurable estimators $\widehat{b} \in S^{p-1}$ invariant under per-neighborhood response sign flips $y_j \mapsto s_j y_j$ ($s \in \{\pm 1\}^J$) — which includes all global/local minimizers of `LOO1-WLS` and `WLS`. Setting $\mathrm{SNR}_{\mathrm{loc}, m}^2 := \frac{N_{\mathrm{loc}} \varepsilon^2 v_m}{\sigma^2}$, every $\widehat{b} \in \mathcal{E}_{\mathrm{sign}}$ satisfies
   $$
   \sup_{b_\star \in S^{p-1}} \mathbb{E}_{b_\star}\!\left[\sin^2\theta(\widehat{b}, b_\star)\right]
   \ge \min\!\left(\frac{1}{24\pi^2},\; \frac{\sigma^2 (d - m)}{8\, n \varepsilon^2 v_m} \cdot \max\!\left(1,\; \frac{N_{\mathrm{loc}}}{2(N_{\mathrm{loc}} + 1)\, \mathrm{SNR}_{\mathrm{loc}, m}^2}\right)\right).
   $$
   *Consequences (Corollary 1):*
   - **(i) Rate-transition vs. full-collapse thresholds:** The quadratic variance-inflation boundary $\mathrm{SNR}_{\mathrm{loc}, m}^2 \asymp 1$ (matching `L3`) transitions the minimax rate from $\frac{\sigma^2(d-m)}{n \varepsilon^2 v_m}$ to $\frac{\sigma^4 (d-m)}{n N_{\mathrm{loc}} \varepsilon^4 v_m^2}$, whereas full weak-axis collapse $\sin^2\theta = \Omega(1)$ occurs at the smaller threshold $\mathrm{SNR}_{\mathrm{loc}, m}^2 \lesssim \sqrt{\frac{N_{\mathrm{loc}}(d-m)}{n}} = \sqrt{\frac{d-m}{J}}$, i.e., $v_m \lesssim \frac{\sigma^2}{\varepsilon^2}\sqrt{\frac{d-m}{n N_{\mathrm{loc}}}}$.
   - **(ii) Coupled single-kernel impossibility:** Combining `L1` Part 4(a) with Theorem 1, in the 2-index Gaussian model of `L1` with $\ell_2 = (\varepsilon/\gamma)^\beta$, $\beta \in (0, 1]$, whenever $\frac{\varepsilon^{2-\beta}}{\gamma^{1-\beta}} < \frac{\sigma(1 - \sqrt{2}\sigma/\gamma)}{\sqrt{2} N_{\mathrm{loc}}}$, every scalar $h > 0$ achieving $\mathrm{Bias}_1^2(h) \le \sigma^2$ forces $\mathrm{SNR}_{\mathrm{loc}, 2}^2(h) < 1$ and incurs the quadratically degraded minimax lower bound above; moreover, by `L1` Part 4(b), lowering $\ell_2$ under fixed $N_{\mathrm{loc}}$ with interior $\alpha \in (0, 1)$ strictly increases $\alpha$ and shrinks $v_\perp$.

2. **Algorithm 1 & Theorem 2 (Oracle-Free Per-Axis SNR Bandwidth Freezing — Correct Triggering):**
   We specify **Algorithm 1**, an oracle-free, $O(ndm)$-compatible modification of `LOO1-WLS-ADP` using sample-split diagnostic evaluation at $B_k$, exact $O(k_j m^2)$ trace-corrected noise proxy $\hat{\sigma}_k^2 := F_{\mathrm{LOO1}}^{(k)}(B_k) / (N_{\mathrm{tot}}^{(k)} \rho_k(B_k))$, and observable axis-level SNR statistic $\widehat{\mathrm{SNR}}_{k,a}^2 := \bigl(\frac{\hat{\lambda}_{k,a}}{\hat{\sigma}_k^2 \bar{\nu}_{k,a}} - 1\bigr)_+$. Theorem 2 proves exact non-asymptotic concentration of $\widehat{\mathrm{SNR}}_{k,a}^2$ on arbitrary overlapping, non-uniform cells: with probability $\ge 1 - \delta$, strong axes with $\mathrm{SNR}_{k,a,\mathrm{eff}}^2 \ge 2\kappa_{\mathrm{snr}}(1 + \beta_k) + \Delta_{\mathrm{conc}}$ do **not** freeze, while weak axes with $\mathrm{SNR}_{k,a,\mathrm{eff}}^2 \le \frac{1}{2}\kappa_{\mathrm{snr}} - \Delta_{\mathrm{conc}}$ **provably trigger** the bandwidth freeze (for any $\beta_k \ge 0$).

3. **Theorem 3 (Non-Asymptotic Recovery on Overlapping, Ridge-Regularized, Leverage-Capped `LOO1-WLS`):**
   On an independent evaluation fold of size $n_2$ with arbitrary overlapping, non-uniform cells, ridge $\tau_j \in [\tau_{\min}, \tau_{\max}]$ ($\tau_{\min} > 0$), leverage cap $\ell_{\max} \in (0, 1)$, and overlap-regularity factor $\Omega_{\mathrm{ov}} = \frac{O_{\max}(\mu_{\max} n_2) n_2 N_{\mathrm{loc}}}{N_{\mathrm{tot}} N_{\min}}$ ($O(1)$ in disjoint, local-overlap, and total-overlap regimes), any minimizer $\widehat{B} \in \arg\min_{Y \in \mathcal{B}_{\mathrm{loc}}} F_{\mathrm{LOO1}}(Y)$ satisfies with probability $\ge 1 - \delta$ (on $\mathcal{E}_{\mathrm{des}} \cap \mathcal{E}_{\mathrm{curv}}(\underline{\kappa})$, verified with high probability in Lemma D via chromatic weighted Chernoff bounds and dyadic peeling):
   $$
   D(P_{\widehat{B}}, P_\star)^2
   \le \frac{C_1}{\underline{\kappa}\, m \lambda_m}\!\left(\frac{\overline{\mathrm{Bias}}^2 + \overline{\mathrm{Ridge}}^2}{1 - \ell_{\max}} + \sigma^2 \bar{\Delta}_{\mathrm{LOO1}} + \mathcal{R}_\tau\right)
   + \frac{C_2\, \sigma^2 \Omega_{\mathrm{ov}} (d - m)\log(L M_{\mathrm{net}}/\delta)}{\underline{\kappa}^2 (1 - \ell_{\max})^4\, n_2 \lambda_m} \left(1 + \frac{1}{\min_{1 \le a \le m} \mathrm{SNR}_{\mathrm{loc}, a}^2}\right).
   $$
   When Algorithm 1 freezes weak axes so that $\min_{a} \mathrm{SNR}_{\mathrm{loc}, a}^2 \ge \kappa_{\mathrm{snr}} = \Omega(1)$, the estimator matches the Assouad minimax scaling $\frac{\sigma^2(d-m)}{n_2 \lambda_m}$ up to bias, ridge/leverage-cap, and logarithmic terms.

---

## Proof

### Part I: Sharp Single-Kernel Impossibility and Sign-Invariance Minimax Lower Bound

#### Lemma A (Exact Fisher Information of the Random-Sign Gaussian Mixture)
Fix $p \ge 2$, $N_{\mathrm{loc}} \ge 1$, $\varepsilon > 0$, $\sigma > 0$, $v_m \in (0, 1]$. For $b \in S^{p-1}$, let $P_b$ denote the joint law of $(X_j, y_j)$ where $X_j \in \mathbb{R}^{N_{\mathrm{loc}} \times p}$ has i.i.d. $N(0, v_m I_p)$ rows and $y_j = s_j \varepsilon X_j b + \xi_j$ with $s_j \sim \mathrm{Unif}(\{\pm 1\})$ and $\xi_j \sim N(0, \sigma^2 I_{N_{\mathrm{loc}}})$ mutually independent and independent of $X_j$. Set $\mathrm{SNR}_{\mathrm{loc}, m}^2 := \frac{N_{\mathrm{loc}} \varepsilon^2 v_m}{\sigma^2}$. Then for every $b \in S^{p-1}$ and every unit tangent vector $u \in T_b S^{p-1}$ ($u^\top b = 0$, $\|u\|_2 = 1$), the directional Fisher information $I_{uu}(b)$ of $P_b$ along $b(t) = \cos(t) b + \sin(t) u$ at $t = 0$ satisfies
$$
I_{uu}(b) \le \mathrm{SNR}_{\mathrm{loc}, m}^2 \cdot \min\!\left(1,\; 2\frac{N_{\mathrm{loc}} + 1}{N_{\mathrm{loc}}}\, \mathrm{SNR}_{\mathrm{loc}, m}^2\right).
$$

**Proof of Lemma A.**
Because the marginal law of $X_j$ does not depend on $b$, $I_{uu}(b) = \mathbb{E}_{X_j}[I_{uu}(b \mid X_j)]$. Conditional on $X_j$, the density of $y_j$ under $P_b$ relative to $N(0, \sigma^2 I_{N_{\mathrm{loc}}})$ is $L_b(y_j \mid X_j) = \exp\!\bigl(-\frac{\varepsilon^2 \|X_j b\|_2^2}{2\sigma^2}\bigr) \cosh\!\bigl(\frac{\varepsilon y_j^\top X_j b}{\sigma^2}\bigr)$. Differentiating $\log L_{b(t)}(y_j \mid X_j)$ at $t = 0$ using $\dot{b}(0) = u$ yields the conditional score
$$
S_u(y_j \mid X_j)
= -\frac{\varepsilon^2}{\sigma^2}(X_j b)^\top (X_j u) + \frac{\varepsilon}{\sigma^2}(y_j^\top X_j u)\tanh\!\left(\frac{\varepsilon y_j^\top X_j b}{\sigma^2}\right).
$$
On the full-measure event $\{X_j b \ne 0\}$, set $u_b := \frac{\varepsilon^2 \|X_j b\|_2^2}{\sigma^2} > 0$, $\alpha := \frac{(X_j b)^\top (X_j u)}{\|X_j b\|_2^2}$, and $r_u := X_j u - \alpha X_j b \perp X_j b$. Since $S_u(y_j \mid X_j)^2$ is even in $y_j$ and $\xi_j \stackrel{d}{=} -\xi_j$, we may condition on $s_j = +1$ without changing $\mathbb{E}[S_u^2 \mid X_j]$. Writing $y_j = \varepsilon X_j b + \xi_j$ and $w := \frac{\varepsilon y_j^\top X_j b}{\sigma^2} = u_b + \sqrt{u_b} Z_1$ with $Z_1 := \frac{\xi_j^\top X_j b}{\sigma \|X_j b\|_2} \sim N(0, 1)$, we have $y_j^\top X_j u = \alpha y_j^\top X_j b + \xi_j^\top r_u$, so
$$
S_u(y_j \mid X_j) = \alpha (w \tanh w - u_b) + \frac{\varepsilon}{\sigma^2}(\xi_j^\top r_u) \tanh w.
$$
Because $r_u \perp X_j b$ and $\xi_j \sim N(0, \sigma^2 I_{N_{\mathrm{loc}}})$, $\xi_j^\top r_u \sim N(0, \sigma^2 \|r_u\|_2^2)$ is strictly independent of $w$ given $X_j$. Hence the cross-term vanishes and
$$
I_{uu}(b \mid X_j) = \alpha^2 \mathbb{E}\!\left[(w \tanh w - u_b)^2 \mid X_j\right] + \frac{\varepsilon^2 \|r_u\|_2^2}{\sigma^2} \mathbb{E}[\tanh^2 w \mid X_j].
$$
We bound the two conditional expectations for every $u_b > 0$:
1. Under $s_j \sim \mathrm{Unif}(\{\pm 1\})$, $w$ has density $p(w) = (2\pi u_b)^{-1/2} e^{-(w^2 + u_b^2)/(2 u_b)} \cosh w$, and $w \tanh w$ is even, so $\mathbb{E}[w \tanh w \mid X_j] = \int_{-\infty}^\infty w \tanh(w) p(w)\, dw$. Integrating by parts via $\frac{d}{dw}(e^{-w^2/(2 u_b)}) = -\frac{w}{u_b} e^{-w^2/(2 u_b)}$ yields
   $$
   \mathbb{E}[w \tanh w \mid X_j]
   = \frac{u_b e^{-u_b/2}}{\sqrt{2\pi u_b}} \int_{-\infty}^\infty \frac{w}{u_b} e^{-w^2/(2u_b)} \sinh(w)\, dw
   = \frac{u_b e^{-u_b/2}}{\sqrt{2\pi u_b}} \int_{-\infty}^\infty e^{-w^2/(2u_b)} \cosh(w)\, dw
   = u_b.
   $$
   Consequently, $\mathbb{E}[(w\tanh w - u_b)^2 \mid X_j] = \mathbb{E}[w^2 \tanh^2 w \mid X_j] - u_b^2$. Using $\tanh^2 w \le 1$ gives $\mathbb{E}[w^2 \tanh^2 w \mid X_j] - u_b^2 \le \mathbb{E}[w^2 \mid X_j] - u_b^2 = (u_b^2 + u_b) - u_b^2 = u_b$. Using $\tanh^2 w \le w^2$ gives $\mathbb{E}[w^2 \tanh^2 w \mid X_j] - u_b^2 \le \mathbb{E}[w^4 \mid X_j] - u_b^2 = u_b^4 + 6 u_b^3 + 2 u_b^2$. For $u_b \le 1/4$, $u_b^2 + 6 u_b + 2 \le 1/16 + 3/2 + 2 = 3.5625 < 4$, so for all $u_b > 0$:
   $$
   \frac{1}{u_b} \mathbb{E}\!\left[(w\tanh w - u_b)^2 \mid X_j\right] \le \min(1,\; 4 u_b).
   $$
2. Using $\tanh^2 w \le \min(1, w^2)$ gives $\mathbb{E}[\tanh^2 w \mid X_j] \le \min(1, u_b^2 + u_b)$. For $u_b \le 1/2$, $u_b^2 + u_b \le \frac{3}{2} u_b \le 2 u_b$, so for all $u_b > 0$, $\mathbb{E}[\tanh^2 w \mid X_j] \le \min(1, 2 u_b)$.

Since $u \perp b$ and $X_j$ has i.i.d. $N(0, v_m I_p)$ rows, $X_j u \sim N(0, v_m I_{N_{\mathrm{loc}}})$ is independent of $X_j b$. Taking conditional expectation over $X_j u$ given $X_j b$ gives $\mathbb{E}[\alpha^2 \mid X_j b] = \frac{v_m}{\|X_j b\|_2^2} = \frac{\varepsilon^2 v_m}{\sigma^2 u_b}$ and $\mathbb{E}[\|r_u\|_2^2 \mid X_j b] = (N_{\mathrm{loc}} - 1) v_m$. Taking expectation over $X_j b$ and applying Jensen's inequality to the concave function $x \mapsto \min(1, c x)$ with $\mathbb{E}[u_b] = \mathrm{SNR}_{\mathrm{loc}, m}^2$:
$$
I_{uu}(b)
\le \frac{\varepsilon^2 v_m}{\sigma^2} \min\!\left(1,\; 4\,\mathrm{SNR}_{\mathrm{loc}, m}^2\right)
+ \frac{(N_{\mathrm{loc}} - 1)\varepsilon^2 v_m}{\sigma^2} \min\!\left(1,\; 2\,\mathrm{SNR}_{\mathrm{loc}, m}^2\right).
$$
Bounding both minima by $1$ gives $I_{uu}(b) \le \frac{N_{\mathrm{loc}}\varepsilon^2 v_m}{\sigma^2} = \mathrm{SNR}_{\mathrm{loc}, m}^2$; bounding them by their linear arguments gives $I_{uu}(b) \le \frac{(2 N_{\mathrm{loc}} + 2)\varepsilon^2 v_m}{\sigma^2} \mathrm{SNR}_{\mathrm{loc}, m}^2 = 2\frac{N_{\mathrm{loc}} + 1}{N_{\mathrm{loc}}} (\mathrm{SNR}_{\mathrm{loc}, m}^2)^2$. Taking the minimum proves Lemma A. $\square$

---

#### Proof of Theorem 1 and Corollary 1

Let $Q_b^{\otimes J}$ denote the joint law of $\{(X_j, y_j)\}_{j=1}^J$ under the deterministic-sign model $y_j = \varepsilon X_j b + \xi_j$, and $P_b^{\otimes J}$ the joint law under the random-sign mixture of Lemma A. For any $\widehat{b} \in \mathcal{E}_{\mathrm{sign}}$ and every $s \in \{\pm 1\}^J$, $\sin^2\theta(\widehat{b}(\{(X_j, s_j y_j)\}), b) = \sin^2\theta(\widehat{b}(\{(X_j, y_j)\}), b)$, and since $\xi_j \stackrel{d}{=} s_j \xi_j$, averaging over $s \sim \mathrm{Unif}(\{\pm 1\}^J)$ gives the exact risk identity
$$
\mathbb{E}_{Q_b^{\otimes J}}\!\left[\sin^2\theta(\widehat{b}, b)\right]
= \mathbb{E}_{P_b^{\otimes J}}\!\left[\sin^2\theta(\widehat{b}, b)\right]
\qquad (\forall b \in S^{p-1}).
$$
By independence of the $J$ neighborhoods ($n = J N_{\mathrm{loc}}$) and Lemma A, the total Fisher information of $P_b^{\otimes J}$ in every unit tangent direction $u \in T_b S^{p-1}$ satisfies
$$
I_{\mathrm{tot}, uu}(b) \le I_{\max} := \frac{n \varepsilon^2 v_m}{\sigma^2} \min\!\left(1,\; 2\frac{N_{\mathrm{loc}} + 1}{N_{\mathrm{loc}}}\, \mathrm{SNR}_{\mathrm{loc}, m}^2\right).
$$

**Step 1 (Orthographic chart and sign-alignment):**
Set $q := p - 1 = d - m \ge 1$ and define the smooth orthographic chart $\Phi : \overline{B_q(1/2)} \to S^{p-1}$ by
$$
\Phi(\theta) := \begin{pmatrix} \sqrt{1 - \|\theta\|_2^2} \\ \theta \end{pmatrix},
\qquad
J_\Phi(\theta) := D\Phi(\theta) = \begin{pmatrix} -\theta^\top / \sqrt{1 - \|\theta\|_2^2} \\ I_q \end{pmatrix} \in \mathbb{R}^{p \times q}.
$$
For every $\theta \in \overline{B_q(1/2)}$ and every $v \in \mathbb{R}^q$, $\Phi(\theta)^\top J_\Phi(\theta) v = 0$ (so $J_\Phi(\theta) v \in T_{\Phi(\theta)} S^{p-1}$) and
$$
\|J_\Phi(\theta) v\|_2^2 = \|v\|_2^2 + \frac{(\theta^\top v)^2}{1 - \|\theta\|_2^2} \le \frac{1}{1 - \|\theta\|_2^2}\|v\|_2^2 \le \frac{4}{3}\|v\|_2^2.
$$
Hence the pullback Fisher information matrix $I_\theta(\theta) = J_\Phi(\theta)^\top I_{\mathrm{tot}}(\Phi(\theta)) J_\Phi(\theta)$ satisfies
$$
\operatorname{tr}(I_\theta(\theta)) = \sum_{l=1}^q e_l^\top I_\theta(\theta) e_l \le \frac{4}{3} q I_{\max} \qquad (\forall \theta \in \overline{B_q(1/2)}).
$$
For any estimator $\widehat{b} \in S^{p-1}$, define the sign-aligned representative $\tilde{b} := \operatorname{sign}_+(\widehat{b}_1)\,\widehat{b} \in S^{p-1}$ (where $\operatorname{sign}_+(x) = +1$ for $x \ge 0$ and $-1$ for $x < 0$, so $\tilde{b}_1 \ge 0$) and its coordinate projection $\widehat{\theta} := \tilde{b}_{2:p} \in \overline{B_q(1)}$. We claim that for every $\theta \in \overline{B_q(1/2)}$ with $b = \Phi(\theta)$ ($b_1 \ge \sqrt{3}/2$),
$$
\sin^2\theta(\widehat{b}, \Phi(\theta)) = 1 - (\tilde{b}^\top b)^2 \ge \frac{1}{3} \|\widehat{\theta} - \theta\|_2^2.
$$
Indeed:
- If $\tilde{b}^\top b \ge 0$, then $1 + \tilde{b}^\top b \ge 1$, so $1 - (\tilde{b}^\top b)^2 \ge 1 - \tilde{b}^\top b = \frac{1}{2}\|\tilde{b} - b\|_2^2 \ge \frac{1}{2}\|\widehat{\theta} - \theta\|_2^2 \ge \frac{1}{3}\|\widehat{\theta} - \theta\|_2^2$.
- If $\tilde{b}^\top b < 0$, then since $\tilde{b}_1 b_1 \ge 0$, $\tilde{b}^\top b \ge \widehat{\theta}^\top \theta \ge -\|\widehat{\theta}\|_2 \|\theta\|_2 \ge -\frac{1}{2}$, so $1 - (\tilde{b}^\top b)^2 \ge \frac{3}{4}$. Meanwhile $\|\widehat{\theta} - \theta\|_2 \le 1 + \frac{1}{2} = \frac{3}{2}$, giving $\frac{1}{3}\|\widehat{\theta} - \theta\|_2^2 \le \frac{3}{4} \le 1 - (\tilde{b}^\top b)^2$.

**Step 2 (Explicit cosine-squared prior and coordinate-wise van Trees inequality):**
Set $a := \frac{1}{2\sqrt{q}}$, so the hypercube $[-a, a]^q$ is contained in $\overline{B_q(1/2)}$. Define the product prior $\pi(\theta) := \prod_{l=1}^q \lambda_a(\theta_l)$ on $[-a, a]^q$, where
$$
\lambda_a(t) := \frac{1}{a} \cos^2\!\left(\frac{\pi t}{2 a}\right) \mathbf{1}_{[-a, a]}(t).
$$
Direct integration confirms $\int_{-a}^a \lambda_a(t)\, dt = 1$, $\lambda_a(\pm a) = \lambda_a'(\pm a) = 0$, $\lambda_a \in C^1([-a, a])$, and prior Fisher information
$$
I(\lambda_a) = \int_{-a}^a \frac{\lambda_a'(t)^2}{\lambda_a(t)}\, dt = \int_{-a}^a \frac{\pi^2}{a^3} \sin^2\!\left(\frac{\pi t}{2 a}\right) dt = \frac{\pi^2}{a^2} = 4\pi^2 q.
$$
Fix $l \in \{1, \dots, q\}$ and condition on $\theta_{-l}$. Writing $p_\theta(z)$ for the joint density of $z = \{(X_j, y_j)\}_{j=1}^J$ under $P_{\Phi(\theta)}^{\otimes J}$, the density is $C^\infty$ in $\theta_l \in [-a, a]$ with uniformly bounded second moment $\mathbb{E}_\theta[(\partial_{\theta_l} \log p_\theta(z))^2] = I_{\theta, ll}(\theta) \le \frac{4}{3} I_{\max} < \infty$, and $|\widehat{\theta}_l| \le 1$. Integrating by parts in $\theta_l$ (using $\lambda_a(\pm a) = 0$ and $\int p_\theta(z)\, dz = 1$):
$$
\int_{-a}^a \int (\widehat{\theta}_l(z) - \theta_l)\, \partial_{\theta_l}\bigl(p_\theta(z) \lambda_a(\theta_l)\bigr)\, dz\, d\theta_l
= \int_{-a}^a \int p_\theta(z) \lambda_a(\theta_l)\, dz\, d\theta_l = 1.
$$
By Cauchy–Schwarz,
$$
1 \le \left(\mathbb{E}_{\pi \mid \theta_{-l}}\!\left[(\widehat{\theta}_l - \theta_l)^2\right]\right)^{1/2}
\left(\mathbb{E}_{\pi \mid \theta_{-l}}\!\left[\left(\partial_{\theta_l}\log p_\theta + \frac{\lambda_a'(\theta_l)}{\lambda_a(\theta_l)}\right)^2\right]\right)^{1/2}.
$$
Since $\mathbb{E}_\theta[\partial_{\theta_l} \log p_\theta] = 0$, the cross-term vanishes and the second factor equals $\mathbb{E}_{\pi \mid \theta_{-l}}[I_{\theta, ll}(\theta)] + I(\lambda_a)$. Averaging over $\theta_{-l}$ (and applying Jensen's inequality to $x \mapsto 1/x$), then summing over $l = 1, \dots, q$ and applying Cauchy–Schwarz ($\sum_{l=1}^q x_l^{-1} \ge q^2 / \sum_{l=1}^q x_l$):
$$
\mathbb{E}_\pi\!\left[\|\widehat{\theta} - \theta\|_2^2\right]
\ge \sum_{l=1}^q \frac{1}{\mathbb{E}_\pi[I_{\theta, ll}(\theta)] + 4\pi^2 q}
\ge \frac{q^2}{\mathbb{E}_\pi[\operatorname{tr}(I_\theta(\theta))] + 4\pi^2 q^2}
\ge \frac{q}{\frac{4}{3} I_{\max} + 4\pi^2 q}.
$$
Using $\frac{1}{u + v} \ge \frac{1}{2}\min(u^{-1}, v^{-1})$ for $u, v > 0$, multiplying by $\frac{1}{3}$ from Step 1, and noting that $\sup_{b \in S^{p-1}} \ge \mathbb{E}_\pi$:
$$
\sup_{b_\star \in S^{p-1}} \mathbb{E}_{Q_{b_\star}^{\otimes J}}\!\left[\sin^2\theta(\widehat{b}, b_\star)\right]
\ge \frac{1}{3} \cdot \frac{1}{2} \min\!\left(\frac{1}{4\pi^2},\; \frac{3 q}{4 I_{\max}}\right)
= \min\!\left(\frac{1}{24\pi^2},\; \frac{d - m}{8 I_{\max}}\right).
$$
Substituting $I_{\max}$ completes the proof of Theorem 1.

**Proof of Corollary 1.**
Part (i) follows directly by evaluating the two branches of $\max\!\bigl(1, \frac{N_{\mathrm{loc}}}{2(N_{\mathrm{loc}}+1)\mathrm{SNR}_{\mathrm{loc}, m}^2}\bigr)$: the second branch dominates once $\mathrm{SNR}_{\mathrm{loc}, m}^2 < \frac{N_{\mathrm{loc}}}{2(N_{\mathrm{loc}}+1)} \asymp 1$, and the bound saturates at $\frac{1}{24\pi^2} = \Omega(1)$ once $\frac{\sigma^2(d-m)}{8 n \varepsilon^2 v_m} \cdot \frac{N_{\mathrm{loc}}}{2(N_{\mathrm{loc}}+1)\mathrm{SNR}_{\mathrm{loc}, m}^2} \ge \frac{1}{24\pi^2}$, equivalently $\mathrm{SNR}_{\mathrm{loc}, m}^2 \le \sqrt{\frac{3\pi^2 N_{\mathrm{loc}}^2 (d - m)}{2(N_{\mathrm{loc}} + 1) n}} \asymp \sqrt{\frac{N_{\mathrm{loc}}(d-m)}{n}}$. Part (ii) combines `L1` Part 4(a)–(b) directly with Theorem 1. $\square$

---

### Part II: Oracle-Free Per-Axis SNR Bandwidth Freezing and Non-Asymptotic Recovery

#### Algorithm 1: Sample-Split Oracle-Free Per-Axis SNR Bandwidth Freezing (`LOO1-WLS-ADP`)
Partition $(X, y)$ of size $n$ into a localization fold $\mathcal{D}_1$ of size $n_1 = \lfloor n/2 \rfloor$ and an evaluation/recovery fold $\mathcal{D}_2$ of size $n_2 = n - n_1$ (for $K = O(\log n)$ multi-step freezing diagnostics, further sub-partition $\mathcal{D}_1$ into $K$ independent folds of size $\lfloor n_1 / K \rfloor$, or use $\mathcal{D}_2$ for a single diagnostic + final recovery). Maintain frozen half-axes $h_{\mathrm{freeze}, a} \in [0, \infty]$ initialized to $0$ (unfrozen) for $a \in \{1, \dots, m\}$, threshold $\kappa_{\mathrm{snr}} \ge 2$ (default $\kappa_{\mathrm{snr}} = 4$), ridge $\tau_j \in [\tau_{\min}, \tau_{\max}]$ ($\tau_{\min} > 0$), leverage cap $\ell_{\max} \in (0, 1)$, and shrink factor $a_{\mathrm{shr}} > 1$. At outer iteration $k \ge 0$ with current $(B_k, \ell_k, h_k, \alpha_k)$ determined strictly from prior folds:
1. **Diagnostic Evaluation at $B_k$ (Zero Oracle Parameters, $O(N_{\mathrm{tot}} m^2)$):** On the current independent fold, form active neighborhoods $\mathcal{A}_k$, normalized weights $a_{ji} = w_{ji}^{(k)} / N_j^{(k)}$, local projections $Z_j(B_k)$, Gram matrices $G_j(B_k) = Z_j(B_k)^\top W_j Z_j(B_k) + \tau_j I_m$, local slopes $c_j(B_k)$, and $F_{\mathrm{LOO1}}^{(k)}(B_k)$. For each $j \in \mathcal{A}_k$, compute
   $$
   s_{0,j} := \sum_{i \in \mathcal{I}_j} a_{ji}^2, \qquad
   s_{1,j} := \sum_{i \in \mathcal{I}_j} a_{ji}^2 z_{ji}^c(B_k), \qquad
   S_{2,j} := \sum_{i \in \mathcal{I}_j} a_{ji}^2 z_{ji}^c(B_k) z_{ji}^c(B_k)^\top,
   $$
   $$
   \nu_{j,a} := \bigl[G_j(B_k)^{-1} S_{2,j} G_j(B_k)^{-1}\bigr]_{aa}, \qquad
   \bar{\nu}_{k,a} := \frac{1}{N_{\mathrm{tot}}^{(k)}} \sum_{j \in \mathcal{A}_k} N_j^{(k)} \nu_{j,a}.
   $$
   Compute the exact noise trace factor $\rho_k(B_k) = \operatorname{tr}(M_k(B_k)) / N_{\mathrm{tot}}^{(k)}$ in $O(k_j m^2)$ per center via
   $$
   \rho_k(B_k) = \frac{1}{N_{\mathrm{tot}}^{(k)}} \sum_{j \in \mathcal{A}_k} N_j^{(k)} \sum_{i \in \mathcal{I}_j} \frac{a_{ji}}{1 - \tilde{\ell}_{ji}(B_k)} \Bigl(1 - 2\ell_{ji}(B_k) + s_{0,j} + 2 s_{1,j}^\top G_j(B_k)^{-1} z_{ji}^c(B_k) + z_{ji}^c(B_k)^\top G_j(B_k)^{-1} S_{2,j} G_j(B_k)^{-1} z_{ji}^c(B_k)\Bigr).
   $$
   Whenever $\rho_k(B_k) > 0$ (guaranteed by `L4` Part 3(b) if $\max_i a_{ji} < (m+1)^{-1}$ on some $j \in \mathcal{A}_k$), form the observable noise proxy and axis-level squared SNR statistic:
   $$
   \hat{\sigma}_k^2 := \frac{F_{\mathrm{LOO1}}^{(k)}(B_k)}{N_{\mathrm{tot}}^{(k)} \rho_k(B_k)}, \qquad
   \hat{\lambda}_{k,a} := \frac{1}{N_{\mathrm{tot}}^{(k)}} \sum_{j \in \mathcal{A}_k} N_j^{(k)} c_{j,a}(B_k)^2, \qquad
   \widehat{\mathrm{SNR}}_{k,a}^2 := \left(\frac{\hat{\lambda}_{k,a}}{\hat{\sigma}_k^2 \bar{\nu}_{k,a}} - 1\right)_+.
   $$
2. **Per-Axis Freeze Trigger:** For each unfrozen axis $a$ ($h_{\mathrm{freeze}, a} = 0$) with $h_{k,a} \le h_{\mathrm{loc}}$ (exited global bias regime), if $\widehat{\mathrm{SNR}}_{k,a}^2 < \kappa_{\mathrm{snr}}$, set $h_{\mathrm{freeze}, a} := \infty$ (decouple axis $a$ completely: $\ell_{k+1, a} = 0$); else if $\widehat{\mathrm{SNR}}_{k,a}^2 / a_{\mathrm{shr}}^2 < \kappa_{\mathrm{snr}}$, freeze at $h_{\mathrm{freeze}, a} := h_{k,a}$.
3. **Update Basis, Spectrum, and Monotone $\alpha$-Cap:** Minimize $F_{\mathrm{LOO1}}^{(k)}(Y)$ on $\mathrm{Gr}(d, m)$ to obtain $B_{k+1}$, canonicalize via SVD $\operatorname{diag}(\sqrt{N_j}) C_k(B_{k+1}) = U_k \operatorname{diag}(s_k) V_k^\top$ with right-multiplication $B_{k+1} \leftarrow B_{k+1} V_k$, set $\ell_{k+1,a}^{\mathrm{prop}} = \max(s_{k,a}/s_{k,1}, \ell_{\min})^\beta$, shrink $h_{k+1} = h_k / a_{\mathrm{shr}}$, project
   $$
   \ell_{k+1,a} := \begin{cases} \min\!\bigl(\ell_{k+1,a}^{\mathrm{prop}},\; (h_{k+1}/h_{\mathrm{freeze}, a})^2\bigr) & \text{if } h_{\mathrm{freeze}, a} > 0 \text{ (with } (h_{k+1}/\infty)^2 := 0\text{)}, \\ \ell_{k+1,a}^{\mathrm{prop}} & \text{if } h_{\mathrm{freeze}, a} = 0, \end{cases}
   $$
   and set $\alpha_{k+1} := \min(\alpha_k, \alpha_{k+1}^{\mathrm{mass}})$ (monotone $\alpha$-cap preventing `L1` Part 4(b) $\alpha$-inflation).
4. **Final Recovery:** Using the frozen metric from $\mathcal{D}_1$, minimize $F_{\mathrm{LOO1}}(Y)$ on the independent fold $\mathcal{D}_2$ of size $n_2$.

*Computational complexity:* Computing $s_{0,j}, s_{1,j}, S_{2,j}, \nu_{j,a}, \rho_k(B_k)$ uses already-computed $Z_j(B_k)$ and $G_j(B_k)^{-1}$ in $O(k_j m^2)$ per center ($O(N_{\mathrm{tot}} m^2)$ total), strictly dominated by the $O(n d m)$ projection cost of `LOO1-WLS-ADP`.

---

#### Lemma B (Exact $O(k_j m^2)$ Trace Identity and Slope-Energy Operator PSD Sandwich)
Under the setup of `L4` and `L5` at iteration $k$ on an independent fold of size $n_k$ (so $(B_k, \ell_k, h_k, \alpha_k)$ and $\{w_{ji}^{(k)}\}$ are deterministic given $X$):
1. The $O(k_j m^2)$ formula for $\rho_k(B_k)$ in Algorithm 1 equals $\operatorname{tr}(M_k(B_k)) / N_{\mathrm{tot}}^{(k)}$ identically.
2. For each axis $a \in \{1, \dots, m\}$, let $v_{j,a} := G_j(B_k)^{-1} e_a$, $g_{\max, a} := \max_{j \in \mathcal{A}_k} [G_j(B_k)^{-1}]_{aa}$, and define the slope-noise quadratic-form matrix $Q_{k,a} \in \mathbb{R}^{n_k \times n_k}$ by $\frac{1}{N_{\mathrm{tot}}^{(k)}} \sum_{j \in \mathcal{A}_k} N_j^{(k)} \eta_{j,a}(B_k)^2 = \varepsilon^\top Q_{k,a} \varepsilon$. Then deterministically:
   $$
   0 \preceq Q_{k,a} \preceq \frac{g_{\max, a}}{N_{\mathrm{tot}}^{(k)}} \operatorname{diag}\!\bigl(w_{\cdot 1}^{(k)}, \dots, w_{\cdot n_k}^{(k)}\bigr),
   $$
   and consequently
   $$
   \operatorname{tr}(Q_{k,a}) = \bar{\nu}_{k,a}, \qquad
   \|Q_{k,a}\|_{\mathrm{op}} \le \mu_{\max}^{(k)} g_{\max, a}, \qquad
   \|Q_{k,a}\|_F \le \sqrt{\mu_{\max}^{(k)} g_{\max, a}\, \bar{\nu}_{k,a}}.
   $$

**Proof of Lemma B.**
1. From `L4` (lines 486–490), $\operatorname{tr}(M_k(B_k)) = \sum_{j \in \mathcal{A}_k} N_j^{(k)} \sum_{i \in \mathcal{I}_j} \frac{a_{ji}}{1 - \tilde{\ell}_{ji}}(1 - 2\ell_{ji} + \sum_{l \in \mathcal{I}_j} H_{j, il}^2)$. Since $H_{j, il} = a_{jl}(1 + z_{ji}^c(B_k)^\top G_j(B_k)^{-1} z_{jl}^c(B_k))$, squaring and summing over $l \in \mathcal{I}_j$ yields
   $$
   \sum_{l \in \mathcal{I}_j} H_{j,il}^2
   = \sum_{l} a_{jl}^2 + 2 \Bigl(\sum_l a_{jl}^2 z_{jl}^c\Bigr)^\top G_j^{-1} z_{ji}^c + (z_{ji}^c)^\top G_j^{-1}\Bigl(\sum_l a_{jl}^2 z_{jl}^c (z_{jl}^c)^\top\Bigr) G_j^{-1} z_{ji}^c,
   $$
   matching the Algorithm 1 formula verbatim.
2. By `L5` Part 2(a), $\eta_{j,a}(B_k) = \sum_{i \in \mathcal{I}_j} a_{ji} (v_{j,a}^\top z_{ji}^c(B_k)) \varepsilon_i$, so for any $u \in \mathbb{R}^{n_k}$, Cauchy–Schwarz on $i \in \mathcal{I}_j$ gives
   $$
   u^\top Q_{k,a} u
   = \frac{1}{N_{\mathrm{tot}}^{(k)}} \sum_{j \in \mathcal{A}_k} N_j^{(k)} \left(\sum_{i \in \mathcal{I}_j} a_{ji} (v_{j,a}^\top z_{ji}^c) u_i\right)^2
   \le \frac{1}{N_{\mathrm{tot}}^{(k)}} \sum_{j \in \mathcal{A}_k} N_j^{(k)} \bigl(v_{j,a}^\top \Sigma_j(B_k) v_{j,a}\bigr) \sum_{i \in \mathcal{I}_j} a_{ji} u_i^2.
   $$
   Since $v_{j,a}^\top \Sigma_j(B_k) v_{j,a} \le [G_j(B_k)^{-1}]_{aa} \le g_{\max, a}$ and $\sum_{j \in \mathcal{A}_k} N_j^{(k)} a_{ji} = w_{\cdot i}^{(k)}$, we obtain $0 \preceq Q_{k,a} \preceq \frac{g_{\max, a}}{N_{\mathrm{tot}}^{(k)}} \operatorname{diag}(w_{\cdot i}^{(k)})$, hence $\|Q_{k,a}\|_{\mathrm{op}} \le \mu_{\max}^{(k)} g_{\max, a}$. Next, $\operatorname{tr}(Q_{k,a}) = \frac{1}{N_{\mathrm{tot}}^{(k)}} \sum_{j \in \mathcal{A}_k} N_j^{(k)} \sum_{i \in \mathcal{I}_j} a_{ji}^2 (v_{j,a}^\top z_{ji}^c)^2 = \bar{\nu}_{k,a}$. Finally, since $Q_{k,a} \succeq 0$, $\|Q_{k,a}\|_F^2 = \operatorname{tr}(Q_{k,a}^2) \le \|Q_{k,a}\|_{\mathrm{op}} \operatorname{tr}(Q_{k,a}) \le \mu_{\max}^{(k)} g_{\max, a} \bar{\nu}_{k,a}$. $\square$

---

#### Theorem 2 (High-Probability Correctness of Algorithm 1's Observable SNR Freeze)
Fix iteration $k$ of Algorithm 1 on an independent fold of size $n_k$ with $\varepsilon \mid X \sim N(0, \sigma^2 I_{n_k})$, $\rho_k := \rho_k(B_k) > 0$, and $\bar{\nu}_{k,a} > 0$. By `L5` Part 2(a), write $c_{j,a}(B_k) = \mu_{j,a} + \eta_{j,a}(B_k)$, $\bar{\mu}_{k,a}^2 := \frac{1}{N_{\mathrm{tot}}^{(k)}} \sum_{j \in \mathcal{A}_k} N_j^{(k)} \mu_{j,a}^2$, $\mathrm{SNR}_{k,a,\mathrm{eff}}^2 := \frac{\bar{\mu}_{k,a}^2}{\sigma^2 \bar{\nu}_{k,a}}$, and relative residual signal bias $\beta_k := \frac{S_k(B_k)}{\sigma^2 N_{\mathrm{tot}}^{(k)} \rho_k} \ge 0$. Set $t_\delta := \log(8 m / \delta)$ ($\delta \in (0, 1)$) and define the dimensionless concentration parameters
$$
\gamma_{k,a} := \frac{\mu_{\max}^{(k)} g_{\max, a}}{\bar{\nu}_{k,a}}, \qquad
\eta_{\sigma, k} := \frac{C_{\mathrm{HW}}}{\rho_k(1 - \ell_{\max})} \left(\sqrt{\frac{t_\delta}{n_{\mathrm{eff}}^{(k)}}} + \mu_{\max}^{(k)} t_\delta\right) + \sqrt{\frac{8 \mu_{\max}^{(k)} t_\delta}{\rho_k (1 - \ell_{\max})}} \sqrt{\beta_k},
$$
where $C_{\mathrm{HW}} > 0$ is the universal Hanson–Wright constant (Rudelson & Vershynin 2013). Assume $\eta_{\sigma, k} \le \frac{1}{4}$ and $\gamma_{k,a} t_\delta \le \frac{1}{16}$ for all $a \in \{1, \dots, m\}$, and define $\Delta_a := \bigl(2 C_{\mathrm{HW}} + 2\sqrt{2}\bigr)\sqrt{\gamma_{k,a} t_\delta}\bigl(1 + \sqrt{\mathrm{SNR}_{k,a,\mathrm{eff}}^2}\bigr)$. Then conditional on $X$ (and prior folds), with probability at least $1 - \delta$, simultaneously for every $a \in \{1, \dots, m\}$:
1. **Concentration of $\hat{\sigma}_k^2$:** $\left|\frac{\hat{\sigma}_k^2}{\sigma^2} - (1 + \beta_k)\right| \le \eta_{\sigma, k} \le \frac{1}{4}$.
2. **Guaranteed freeze on weak axes (for any $\beta_k \ge 0$):** If $\mathrm{SNR}_{k,a,\mathrm{eff}}^2 + \Delta_a < \frac{3}{4} \kappa_{\mathrm{snr}} - \frac{1}{4}$, then $\widehat{\mathrm{SNR}}_{k,a}^2 < \kappa_{\mathrm{snr}}$, so Algorithm 1 triggers the freeze on axis $a$.
3. **No false freeze on strong axes:** If $\mathrm{SNR}_{k,a,\mathrm{eff}}^2 - \Delta_a > \bigl(\frac{5}{4} + \beta_k\bigr)(\kappa_{\mathrm{snr}} + 1) - 1$, then $\widehat{\mathrm{SNR}}_{k,a}^2 > \kappa_{\mathrm{snr}}$, so axis $a$ is not frozen.

**Proof of Theorem 2.**
1. By `L4` Part 1 and Part 3(b), $\frac{\hat{\sigma}_k^2}{\sigma^2} - (1 + \beta_k) = \frac{2 C_k(B_k) + (Q_k(B_k) - \sigma^2 N_{\mathrm{tot}}^{(k)} \rho_k)}{\sigma^2 N_{\mathrm{tot}}^{(k)} \rho_k}$. By `L4` Part 3(a), $C_k(B_k) \mid X$ is centered Gaussian with variance $\le \frac{\sigma^2 \mu_{\max}^{(k)} N_{\mathrm{tot}}^{(k)}}{1 - \ell_{\max}} S_k(B_k)$, so since $\log(8/\delta) \le t_\delta$, with probability $\ge 1 - \delta/4$,
   $$
   \frac{2 |C_k(B_k)|}{\sigma^2 N_{\mathrm{tot}}^{(k)} \rho_k}
   \le 2\sqrt{2 t_\delta} \sqrt{\frac{\mu_{\max}^{(k)} S_k(B_k)}{\sigma^2 N_{\mathrm{tot}}^{(k)} \rho_k^2(1 - \ell_{\max})}}
   = \sqrt{\frac{8 \mu_{\max}^{(k)} t_\delta}{\rho_k (1 - \ell_{\max})}} \sqrt{\beta_k}.
   $$
   By `L4` Part 2 ($\|M_k\|_{\mathrm{op}} \le \frac{\mu_{\max}^{(k)} N_{\mathrm{tot}}^{(k)}}{1 - \ell_{\max}}$, $\|M_k\|_F \le \frac{N_{\mathrm{tot}}^{(k)}}{(1-\ell_{\max})\sqrt{n_{\mathrm{eff}}^{(k)}}}$) and the Hanson–Wright inequality, with probability $\ge 1 - \delta/4$,
   $$
   \frac{|Q_k(B_k) - \sigma^2 N_{\mathrm{tot}}^{(k)} \rho_k|}{\sigma^2 N_{\mathrm{tot}}^{(k)} \rho_k}
   \le \frac{C_{\mathrm{HW}}}{\rho_k(1 - \ell_{\max})}\left(\sqrt{\frac{t_\delta}{n_{\mathrm{eff}}^{(k)}}} + \mu_{\max}^{(k)} t_\delta\right).
   $$
   Summing proves Part 1 on an event of probability $\ge 1 - \delta/2$.

2. Fix $a \in \{1, \dots, m\}$. Expanding $\hat{\lambda}_{k,a} = \bar{\mu}_{k,a}^2 + 2 L_{k,a} + \varepsilon^\top Q_{k,a} \varepsilon$, where $L_{k,a} := \frac{1}{N_{\mathrm{tot}}^{(k)}} \sum_{j \in \mathcal{A}_k} N_j^{(k)} \mu_{j,a} \eta_{j,a}(B_k)$:
   - By Lemma B(2), $\mathrm{Var}_\varepsilon(L_{k,a} \mid X) \le \sigma^2 \|Q_{k,a}\|_{\mathrm{op}} \bar{\mu}_{k,a}^2 \le \sigma^2 \mu_{\max}^{(k)} g_{\max, a} \bar{\mu}_{k,a}^2$. By the Gaussian tail bound, with probability $\ge 1 - \delta/(4m)$,
     $$
     \frac{2 |L_{k,a}|}{\sigma^2 \bar{\nu}_{k,a}} \le 2\sqrt{2 t_\delta} \sqrt{\frac{\mu_{\max}^{(k)} g_{\max, a} \bar{\mu}_{k,a}^2}{\sigma^2 \bar{\nu}_{k,a}^2}} = 2\sqrt{2}\, \sqrt{\gamma_{k,a} t_\delta}\, \sqrt{\mathrm{SNR}_{k,a,\mathrm{eff}}^2}.
     $$
   - By Lemma B(2) and Hanson–Wright, with probability $\ge 1 - \delta/(4m)$,
     $$
     \frac{|\varepsilon^\top Q_{k,a} \varepsilon - \sigma^2 \bar{\nu}_{k,a}|}{\sigma^2 \bar{\nu}_{k,a}}
     \le C_{\mathrm{HW}}\left(\sqrt{\gamma_{k,a} t_\delta} + \gamma_{k,a} t_\delta\right)
     \le 2 C_{\mathrm{HW}} \sqrt{\gamma_{k,a} t_\delta}
     $$
     (since $\gamma_{k,a} t_\delta \le \frac{1}{16} < 1 \implies \gamma_{k,a} t_\delta \le \sqrt{\gamma_{k,a} t_\delta}$).
   By a union bound over $a \in \{1, \dots, m\}$, with probability $\ge 1 - \delta$, Part 1 holds and simultaneously for all $a \in \{1, \dots, m\}$:
   $$
   \left|\frac{\hat{\lambda}_{k,a}}{\sigma^2 \bar{\nu}_{k,a}} - \bigl(1 + \mathrm{SNR}_{k,a,\mathrm{eff}}^2\bigr)\right| \le \Delta_a.
   $$
   On this event, $\frac{3}{4} \le \frac{3}{4} + \beta_k \le \frac{\hat{\sigma}_k^2}{\sigma^2} \le \frac{5}{4} + \beta_k$.
   - For Part 2: $\frac{\hat{\lambda}_{k,a}}{\hat{\sigma}_k^2 \bar{\nu}_{k,a}} - 1 \le \frac{1 + \mathrm{SNR}_{k,a,\mathrm{eff}}^2 + \Delta_a}{3/4} - 1 < \kappa_{\mathrm{snr}}$ whenever $\mathrm{SNR}_{k,a,\mathrm{eff}}^2 + \Delta_a < \frac{3}{4}(\kappa_{\mathrm{snr}} + 1) - 1 = \frac{3}{4}\kappa_{\mathrm{snr}} - \frac{1}{4}$, hence $\widehat{\mathrm{SNR}}_{k,a}^2 < \kappa_{\mathrm{snr}}$.
   - For Part 3: $\frac{\hat{\lambda}_{k,a}}{\hat{\sigma}_k^2 \bar{\nu}_{k,a}} - 1 \ge \frac{1 + \mathrm{SNR}_{k,a,\mathrm{eff}}^2 - \Delta_a}{5/4 + \beta_k} - 1 > \kappa_{\mathrm{snr}}$ whenever $\mathrm{SNR}_{k,a,\mathrm{eff}}^2 - \Delta_a > \bigl(\frac{5}{4} + \beta_k\bigr)(\kappa_{\mathrm{snr}} + 1) - 1$, hence $\widehat{\mathrm{SNR}}_{k,a}^2 > \kappa_{\mathrm{snr}}$. $\square$

---

#### Lemma C (Ridge-Regularized `LOO1-WLS` Lipschitz Continuity & Overlap Frobenius Bound)
Work on the independent recovery fold $\mathcal{D}_2$ of size $n_2$ with fixed weights $w_{ji} \in [0, 1]$, active centers $\mathcal{A}$ ($N_j \ge N_{\min} > 0$, $N_{\mathrm{tot}} = \sum_{j \in \mathcal{A}} N_j$), ridge $\tau_j \in [\tau_{\min}, \tau_{\max}]$ ($\tau_{\min} > 0$), and leverage cap $\ell_{\max} \in (0, 1)$. Define the neighborhood overlap multiplicity $O_{\max} := \max_{j \in \mathcal{A}} |\{j' \in \mathcal{A} : \mathcal{I}_j \cap \mathcal{I}_{j'} \neq \emptyset\}| \ge 1$ and $\Sigma_{\max} := \max_{j \in \mathcal{A}} \|\Sigma_j\|_{\mathrm{op}}$. Let $M(Y)$ be the `LOO1-WLS` noise operator from `L4`. Then deterministically:
1. **Exact Bilinear Identities:** For every $Y \in \mathrm{St}(d, m)$, $S(Y) = f^\top M(Y) f$ and $C(Y) = f^\top M(Y) \varepsilon$.
2. **Global Operator-Norm Lipschitz Bound (No Rank-Deficiency Singularity):** For all $Y, Y' \in \mathrm{St}(d, m)$ (even when $Z_j(Y)$ or $Z_j(Y')$ is rank-deficient),
   $$
   \|M(Y) - M(Y')\|_{\mathrm{op}} \le \frac{3 \mu_{\max} N_{\mathrm{tot}}}{(1 - \ell_{\max})^2} \sqrt{\frac{\Sigma_{\max}}{\tau_{\min}}}\, \|Y - Y'\|_{\mathrm{op}}.
   $$
3. **Overlap-Sharp Frobenius Bound:** Assume $\Sigma_j(B_\star) \succeq \frac{1}{2}\Sigma_\parallel$ for all $j \in \mathcal{A}$ where $\Sigma_\parallel = \operatorname{diag}(v_1, \dots, v_m) \succ 0$ ($v_a \in (0, 1]$). Then for every $Y = (B_\star + E)(I_m + E^\top E)^{-1/2} \in \mathrm{St}(d, m)$ ($B_\star^\top E = 0$, columns $e_1, \dots, e_m$):
   $$
   \|M(B_\star) - M(Y)\|_F^2
   \le \frac{9 O_{\max}}{(1 - \ell_{\max})^4} \left[ \frac{8 \mu_{\max} N_{\mathrm{tot}}}{N_{\min}} \|X^{(2)}\|_{\mathrm{op}}^2 \sum_{a=1}^m \frac{\|e_a\|_2^2}{v_a} + 10 |\mathcal{A}| \tau_{\max} \sum_{a=1}^m \frac{1}{v_a} \right].
   $$
4. **Polar-Chart Lipschitz Bound:** On $\mathcal{B}_{\mathrm{loc}} := \{Y = (B_\star + E)(I_m + E^\top E)^{-1/2} : B_\star^\top E = 0,\; \|E \Sigma_\parallel^{-1/2}\|_{\mathrm{op}} \le 1\}$ (where $\Sigma_\parallel \preceq I_m \implies \|E\|_{\mathrm{op}} \le 1$), for all $Y(E), Y(E') \in \mathcal{B}_{\mathrm{loc}}$, $\|Y(E) - Y(E')\|_F \le 2 \|E - E'\|_F$.

**Proof of Lemma C.**
1. Immediate from `L4` Part 1 since $r_j^{\mathrm{sig}}(Y) = (I_{k_j} - H_j(Y)) E_j f$ and $r_j^{\mathrm{noise}}(Y) = (I_{k_j} - H_j(Y)) E_j \varepsilon$.
2. Fix $j \in \mathcal{A}$ and set $A := W_j^{1/2} Z_j(Y)$, $A' := W_j^{1/2} Z_j(Y')$, $P_Z(Y) := A G_j(Y)^{-1} A^\top$, $P_Z(Y') := A' G_j(Y')^{-1} (A')^\top$. Direct expansion verifies the exact 2-term identity
   $$
   P_Z(Y) - P_Z(Y') = (I - P_Z(Y'))(A - A') G_j(Y)^{-1} A^\top + A' G_j(Y')^{-1}(A - A')^\top (I - P_Z(Y)).
   $$
   Since $\|I - P_Z\|_{\mathrm{op}} \le 1$ (`L4` Part 2) and $\|G_j^{-1} A^\top\|_{\mathrm{op}} = \max_r \frac{\sigma_r(A)}{\sigma_r(A)^2 + \tau_j} \le \frac{1}{2\sqrt{\tau_j}}$, we have
   $$
   \|P_Z(Y) - P_Z(Y')\|_{\mathrm{op}} \le \frac{1}{\sqrt{\tau_j}} \|A - A'\|_{\mathrm{op}} \le \sqrt{\frac{\|\Sigma_j\|_{\mathrm{op}}}{\tau_j}} \|Y - Y'\|_{\mathrm{op}}.
   $$
   Let $B_j(Y) := I_{k_j} - P_{0,j} - P_Z(Y)$, $\tilde{D}_j(Y) := \operatorname{diag}((1 - \tilde{\ell}_{ji}(Y))^{-1})$, and $K_j(Y) := B_j(Y) \tilde{D}_j(Y) B_j(Y)$, so $M(Y) = \sum_{j \in \mathcal{A}} N_j E_j^\top W_j^{1/2} K_j(Y) W_j^{1/2} E_j$. Because $|\tilde{\ell}_{ji}(Y) - \tilde{\ell}_{ji}(Y')| \le |\ell_{ji}(Y) - \ell_{ji}(Y')| = |[P_Z(Y) - P_Z(Y')]_{ii}| \le \|P_Z(Y) - P_Z(Y')\|_{\mathrm{op}}$ and $x \mapsto (1 - x)^{-1}$ is $(1 - \ell_{\max})^{-2}$-Lipschitz on $[0, \ell_{\max}]$, we obtain $\|\tilde{D}_j(Y) - \tilde{D}_j(Y')\|_{\mathrm{op}} \le (1 - \ell_{\max})^{-2} \|P_Z(Y) - P_Z(Y')\|_{\mathrm{op}}$. Using $\|B_j\|_{\mathrm{op}} \le 1$ and $\|\tilde{D}_j\|_{\mathrm{op}} \le (1 - \ell_{\max})^{-1}$:
   $$
   \|K_j(Y) - K_j(Y')\|_{\mathrm{op}} \le \left(\frac{2}{1 - \ell_{\max}} + \frac{1}{(1 - \ell_{\max})^2}\right) \|P_Z(Y) - P_Z(Y')\|_{\mathrm{op}} \le \frac{3}{(1 - \ell_{\max})^2} \sqrt{\frac{\Sigma_{\max}}{\tau_{\min}}} \|Y - Y'\|_{\mathrm{op}}.
   $$
   For any $u \in \mathbb{R}^{n_2}$, $|u^\top(M(Y) - M(Y')) u| \le \sum_{j \in \mathcal{A}} N_j \|K_j(Y) - K_j(Y')\|_{\mathrm{op}} \|W_j^{1/2} E_j u\|_2^2 \le \frac{3}{(1-\ell_{\max})^2}\sqrt{\frac{\Sigma_{\max}}{\tau_{\min}}} \|Y - Y'\|_{\mathrm{op}} \sum_{i=1}^{n_2} w_{\cdot i} u_i^2$, proving Part 2.
3. Write $M(B_\star) - M(Y) = \sum_{j \in \mathcal{A}} A_j$ with $A_j := N_j E_j^\top W_j^{1/2} \Delta_j W_j^{1/2} E_j$ and $\Delta_j := K_j(B_\star) - K_j(Y)$. Since $\operatorname{tr}(A_j A_{j'}) = 0$ whenever $\mathcal{I}_j \cap \mathcal{I}_{j'} = \emptyset$, Cauchy–Schwarz and AM–GM give
   $$
   \|M(B_\star) - M(Y)\|_F^2
   = \sum_{j, j' : \mathcal{I}_j \cap \mathcal{I}_{j'} \neq \emptyset} \operatorname{tr}(A_j A_{j'})
   \le \sum_{j, j' : \mathcal{I}_j \cap \mathcal{I}_{j'} \neq \emptyset} \frac{\|A_j\|_F^2 + \|A_{j'}\|_F^2}{2}
   \le O_{\max} \sum_{j \in \mathcal{A}} \|A_j\|_F^2.
   $$
   Moreover, $\|A_j\|_F \le N_j \|W_j^{1/2}\|_{\mathrm{op}}^2 \|\Delta_j\|_F = (\max_{i \in \mathcal{I}_j} w_{ji}) \|\Delta_j\|_F \le \|\Delta_j\|_F$. For each $j$, splitting $\Delta_j$ into projector-difference and leverage-difference terms and noting $\sum_{i \in \mathcal{I}_j} ([P_Z(B_\star) - P_Z(Y)]_{ii})^2 \le \|P_Z(B_\star) - P_Z(Y)\|_F^2$ yields
   $$
   \|\Delta_j\|_F \le \left(\frac{2}{1 - \ell_{\max}} + \frac{1}{(1 - \ell_{\max})^2}\right) \|P_Z(B_\star) - P_Z(Y)\|_F \le \frac{3}{(1 - \ell_{\max})^2} \|P_Z(B_\star) - P_Z(Y)\|_F.
   $$
   Next, set $P_1 := P_{Z,j}(B_\star)$ and $P_2 := P_{Z,j}(Y)$. Since $0 \preceq P_1, P_2 \preceq I$ implies $P_1^2 \preceq P_1$, $P_2^2 \preceq P_2$, and $\operatorname{tr}(P_2) \le m$, while $m - \operatorname{tr}(P_1) = \tau_j \operatorname{tr}(G_j(B_\star)^{-1})$:
   $$
   \|P_1 - P_2\|_F^2 \le \operatorname{tr}(P_1) + \operatorname{tr}(P_2) - 2\operatorname{tr}(P_1 P_2) \le 2\operatorname{tr}(P_1(I - P_2)) + \tau_j \operatorname{tr}(G_j(B_\star)^{-1}).
   $$
   Using $G_j(B_\star)^{-1} \preceq \Sigma_j(B_\star)^{-1} \preceq 2 \Sigma_\parallel^{-1}$, we have $\tau_j \operatorname{tr}(G_j(B_\star)^{-1}) \le 2 \tau_j \sum_{a=1}^m v_a^{-1}$ and
   $$
   \operatorname{tr}(P_1(I - P_2)) \le 2 \sum_{a=1}^m \frac{1}{v_a} \|(I - P_2)^{1/2} W_j^{1/2} X_j^c b_{\star, a}\|_2^2.
   $$
   Decomposing $b_{\star, a} = P_Y b_{\star, a} + (I - P_Y) b_{\star, a}$ and letting $u_a := Y^\top b_{\star, a}$ ($\|u_a\|_2 \le 1$), the ridge identity $A_Y^\top (I - P_2) A_Y = \tau_j A_Y^\top A_Y (A_Y^\top A_Y + \tau_j I)^{-1} \preceq \tau_j I_m$ gives $\|(I - P_2)^{1/2} A_Y u_a\|_2^2 \le \tau_j$. By $\|x + y\|_2^2 \le 2\|x\|_2^2 + 2\|y\|_2^2$,
   $$
   \|P_1 - P_2\|_F^2 \le 8 \sum_{a=1}^m \frac{1}{v_a} \|W_j^{1/2} X_j^c (I - P_Y) b_{\star, a}\|_2^2 + 10 \tau_j \sum_{a=1}^m \frac{1}{v_a}.
   $$
   Summing over $j \in \mathcal{A}$ with $a_{ji} = w_{ji}/N_j \le w_{ji}/N_{\min}$ and $\sum_{i \in \mathcal{I}_j} a_{ji}((x_i - \mu_j)^\top v)^2 \le \sum_{i \in \mathcal{I}_j} a_{ji}(x_i^\top v)^2$:
   $$
   \sum_{j \in \mathcal{A}} \|W_j^{1/2} X_j^c v\|_2^2 \le \frac{1}{N_{\min}} \sum_{i=1}^{n_2} w_{\cdot i} (x_i^\top v)^2 \le \frac{\mu_{\max} N_{\mathrm{tot}}}{N_{\min}} \|X^{(2)}\|_{\mathrm{op}}^2 \|v\|_2^2.
   $$
   Finally, for $Y = (B_\star + E)(I_m + E^\top E)^{-1/2}$, $\|(I - P_Y) b_{\star, a}\|_2 \le \|b_{\star, a} - (B_\star + E) e_a^{\mathrm{std}}\|_2 = \|e_a\|_2$, proving Part 3.
4. Set $R := (I_m + E^\top E)^{1/2} \succeq I_m$ and $R' := (I_m + E'^\top E')^{1/2} \succeq I_m$. Then $Y - Y' = (E - E') R^{-1} + Y'(R' - R) R^{-1}$, so $\|Y - Y'\|_F \le \|E - E'\|_F + \|R' - R\|_F$. Diagonalizing $R$ and $R'$ (with eigenvalues $\ge 1$) shows $\|R' - R\|_F \le \frac{1}{2}\|R'^2 - R^2\|_F = \frac{1}{2}\|E'^\top E' - E^\top E\|_F \le \frac{1}{2}(\|E'\|_{\mathrm{op}} + \|E\|_{\mathrm{op}})\|E' - E\|_F \le \|E' - E\|_F$, giving $\|Y - Y'\|_F \le 2\|E - E'\|_F$. $\square$

---

#### Lemma D (High-Probability Verification of Restricted Curvature on Non-Uniform Overlapping Cells)
Suppose on $\mathcal{D}_2$ ($X^{(2)} \stackrel{\text{i.i.d.}}{\sim} N(0, I_d)$) the frozen kernel from $\mathcal{D}_1$ depends solely on the strong coordinates $B_{\star, 1:m_1}^\top x$ ($\ell_a = 0$ for $a > m_1$, $\alpha = 0$), yielding active centers $\mathcal{A}$ with non-uniform masses $N_j \in [N_{\min}, N_{\max}]$, overlap multiplicity $O_{\max}$, and uniform weights $a_{ji} = 1/k_j$ on each cell ($k_j = N_j$). Assume on cell $j$: $\tilde{f}_j = Z_j(B_\star) g_j^\star + b_j$ with $\frac{1}{N_{\mathrm{tot}}} \sum_{j \in \mathcal{A}} N_j g_j^\star (g_j^\star)^\top = \Lambda = \operatorname{diag}(\lambda_1, \dots, \lambda_m)$, $(g_j^\star)^\top \Lambda^{-1} g_j^\star \le \kappa_g$, and $\mathcal{E}_{\mathrm{des}} := \{\|X^{(2)}\|_{\mathrm{op}}^2 \le 2 n_2,\; \Sigma_j(B_\star) \succeq \frac{1}{2}\Sigma_\parallel\;\forall j \in \mathcal{A}\}$. Fix any target radius $R_0 > 0$, let $L := \lceil \log_2(\sqrt{m\lambda_1} / R_0) \rceil_+ + 1$, and define $\overline{f^2} := \frac{1}{N_{\mathrm{tot}}}\sum_{j \in \mathcal{A}} N_j \|W_j^{1/2}\tilde{f}_j\|_2^2$. If $N_{\min} \ge C_1 (m + \log(4 e \kappa_g))$ and
$$
\frac{N_{\mathrm{tot}} N_{\min}}{O_{\max} N_{\max}} \ge C_2 \kappa_g \left[ m(d - m)\log\!\left(1 + \frac{64 \Sigma_{\max} \overline{f^2}}{\tau_{\min} \lambda_m}\right) + \log(L / \delta) \right],
$$
then on $\mathcal{E}_{\mathrm{des}}$ with probability at least $1 - \delta/2$, **uniformly for all** $Y = Y(E) \in \mathcal{B}_{\mathrm{loc}}$ with $\|E \Lambda^{1/2}\|_F \ge R_0$:
$$
S(Y) \ge \frac{1}{128} N_{\mathrm{tot}} \sum_{a=1}^m \lambda_a \|e_a\|_2^2 - \frac{1}{2} \sum_{j \in \mathcal{A}} N_j \|W_j^{1/2} b_j\|_2^2.
$$

**Proof of Lemma D.**
Cover $\{E \in \mathcal{B}_{\mathrm{loc}} : \|E \Lambda^{1/2}\|_F \ge R_0\}$ by the $L$ dyadic shells $\mathcal{S}_\ell := \{E \in \mathcal{B}_{\mathrm{loc}} : r_\ell / 2 \le \|E \Lambda^{1/2}\|_F \le r_\ell\}$ with $r_\ell = 2^\ell R_0$ ($\ell = 1, \dots, L$). On each shell $\mathcal{S}_\ell$, let $\mathcal{N}_\ell$ be an $(\eta r_\ell)$-net in the Euclidean norm $\|E \Lambda^{1/2}\|_F$ (dimension $m(d-m)$), where $\eta := \min\!\bigl(\frac{1}{16},\; \frac{1}{64}\sqrt{\frac{\tau_{\min} \lambda_m}{\Sigma_{\max} \overline{f^2}}}\bigr)$. By standard volumetric covering, $\log |\mathcal{N}_\ell| \le m(d - m)\log(1 + 2/\eta)$.

**Step 1 (Pointwise curvature on non-uniform, overlapping cells):** Fix $E' \in \mathcal{N}_\ell$ and $Y' = Y(E')$. Write $T_j(Y') := \min_{c \in \mathbb{R}^m} \|W_j^{1/2}(Z_j(B_\star) g_j^\star - Z_j(Y') c)\|_2^2$. Since the cell memberships depend only on $B_{\star, 1:m_1}^\top x$, $V_j = (X_j - \mathbf{1}\mu_j^\top) B_\perp$ is independent of $W_j^{1/2} Z_j(B_\star)$. By thin QR of $B_\perp^\top E'$ and Gaussian singular-value concentration (Vershynin 2018, Thm. 4.6.1), calling cell $j$ *good* if the orthogonal-to-$Z_j(B_\star)$ projection of $V_j$ has $\sigma_{\min}^2 \ge \frac{1}{2} N_j$ and the parallel projection has $\sigma_{\max}^2 \le \frac{1}{4} N_j$, each cell fails with probability $p_0 \le 2 e^{-c_1 N_{\min}}$ for $N_{\min} \ge C_1 m$. On every good cell $j$ (under $\mathcal{E}_{\mathrm{des}}$), applying the deterministic Schur complement $\min_{\delta c}\{\delta c^\top \Sigma_\parallel \delta c + \|E'(g_j^\star + \delta c)\|_2^2\} = (g_j^\star)^\top (E')^\top (I + E'\Sigma_\parallel^{-1}(E')^\top)^{-1} E' g_j^\star \ge \frac{1}{2}\|E' g_j^\star\|_2^2$ (since $\|E' \Sigma_\parallel^{-1/2}\|_{\mathrm{op}} \le 1$) gives $T_j(Y') \ge \frac{1}{8} \|E' g_j^\star\|_2^2$.

Let $I_j := \mathbf{1}\{\text{cell } j \text{ is bad}\}$, $p_j := N_j / N_{\mathrm{tot}}$ ($\sum_j p_j = 1$, $p_{\max} := N_{\max} / N_{\mathrm{tot}}$), and $Z := \sum_{j \in \mathcal{A}} p_j I_j$. By greedy coloring of the intersection graph of $\{\mathcal{I}_j\}_{j \in \mathcal{A}}$ (maximum degree $\le O_{\max} - 1$), partition $\mathcal{A} = \bigsqcup_{c=1}^{O_{\max}} \mathcal{A}_c$ into $O_{\max}$ disjoint classes of pairwise-independent cells, and set $Z_c := \sum_{j \in \mathcal{A}_c} p_j I_j$. By Hölder's inequality for any $\lambda > 0$:
$$
\mathbb{E}[e^{\lambda Z}]
\le \prod_{c=1}^{O_{\max}} \bigl(\mathbb{E}[e^{O_{\max}\lambda Z_c}]\bigr)^{1/O_{\max}}
\le \prod_{c=1}^{O_{\max}} \exp\!\left(\frac{p_0}{O_{\max}} \sum_{j \in \mathcal{A}_c} (e^{O_{\max}\lambda p_j} - 1)\right)
\le \exp\!\left(\frac{p_0}{O_{\max} p_{\max}} (e^{O_{\max}\lambda p_{\max}} - 1)\right),
$$
using $e^{x p_j} - 1 \le \frac{p_j}{p_{\max}}(e^{x p_{\max}} - 1)$ and $\sum_j p_j = 1$. Setting $\eta_g := \frac{1}{2\kappa_g}$ and optimizing $\lambda = \frac{1}{O_{\max} p_{\max}} \log(\eta_g / p_0) > 0$ (as $p_0 < \eta_g / e$ for $N_{\min} \ge C_1 \log(4 e \kappa_g)$):
$$
\mathbb{P}(Z \ge \eta_g) \le \left(\frac{e p_0}{\eta_g}\right)^{\eta_g / (O_{\max} p_{\max})} \le \exp\!\left(-\frac{c_1 \eta_g}{2} \cdot \frac{N_{\mathrm{tot}} N_{\min}}{O_{\max} N_{\max}}\right).
$$
On $\{Z < \eta_g\}$, since $\|E' g_j^\star\|_2^2 \le \kappa_g \|E' \Lambda^{1/2}\|_F^2$, the bad cells contribute $\sum_{j : I_j = 1} N_j \|E' g_j^\star\|_2^2 \le Z \kappa_g N_{\mathrm{tot}} \|E' \Lambda^{1/2}\|_F^2 < \frac{1}{2} N_{\mathrm{tot}} \|E' \Lambda^{1/2}\|_F^2$, so $\sum_{j \in \mathcal{A}} N_j T_j(Y') \ge \frac{1}{16} N_{\mathrm{tot}} \|E' \Lambda^{1/2}\|_F^2$. By the sample-size condition, a union bound over all $E' \in \mathcal{N}_\ell$ and $\ell \in \{1, \dots, L\}$ holds with probability $\ge 1 - \delta/2$.

**Step 2 (Ridge-stabilized snapping on each shell $\mathcal{S}_\ell$):** For any $E \in \mathcal{S}_\ell$ with closest net point $E' \in \mathcal{N}_\ell$ ($\|(E - E')\Lambda^{1/2}\|_F \le \eta r_\ell$), since $c_j^{\mathrm{sig}}(Y)$ minimizes $\|W_j^{1/2}(\tilde{f}_j - Z_j(Y)c)\|_2^2 + \tau_j \|c\|_2^2$, comparing to $c = 0$ gives $\|c_j^{\mathrm{sig}}(Y)\|_2^2 \le \tau_j^{-1} \|W_j^{1/2}\tilde{f}_j\|_2^2$ deterministically (even if $Z_j(Y)$ is singular). Using $D_j(Y) \succeq W_j$ and $\|u + v\|_2^2 \ge \frac{1}{2}\|u\|_2^2 - \|v\|_2^2$ twice:
$$
S(Y)
\ge \sum_{j \in \mathcal{A}} N_j \left(\frac{1}{2}\min_c \|W_j^{1/2}(\tilde{f}_j - Z_j(Y') c)\|_2^2 - \|W_j^{1/2}(Z_j(Y) - Z_j(Y')) c_j^{\mathrm{sig}}(Y)\|_2^2\right)
$$
$$
\ge \frac{1}{4}\sum_{j \in \mathcal{A}} N_j T_j(Y') - \frac{1}{2}\sum_{j \in \mathcal{A}} N_j \|W_j^{1/2} b_j\|_2^2 - \frac{\Sigma_{\max}}{\tau_{\min}} \|Y - Y'\|_F^2 N_{\mathrm{tot}} \overline{f^2}.
$$
By Lemma C(4), $\|Y - Y'\|_F^2 \le 4\|E - E'\|_F^2 \le \frac{4}{\lambda_m}\|(E - E')\Lambda^{1/2}\|_F^2 \le \frac{4\eta^2 r_\ell^2}{\lambda_m}$. Since $\|E'\Lambda^{1/2}\|_F \ge \|E\Lambda^{1/2}\|_F - \eta r_\ell \ge (1 - 2\eta)\|E\Lambda^{1/2}\|_F \ge \frac{7}{8}\|E\Lambda^{1/2}\|_F$ and $\frac{4\eta^2 \Sigma_{\max} \overline{f^2}}{\tau_{\min} \lambda_m} r_\ell^2 \le \frac{1}{256}(r_\ell/2)^2 \le \frac{1}{256}\|E\Lambda^{1/2}\|_F^2$, we obtain
$$
S(Y) \ge \left(\frac{1}{64}\cdot \frac{49}{64} - \frac{1}{256}\right) N_{\mathrm{tot}} \|E\Lambda^{1/2}\|_F^2 - \frac{1}{2}\sum_{j \in \mathcal{A}} N_j \|W_j^{1/2} b_j\|_2^2
\ge \frac{1}{128} N_{\mathrm{tot}} \|E\Lambda^{1/2}\|_F^2 - \frac{1}{2}\sum_{j \in \mathcal{A}} N_j \|W_j^{1/2} b_j\|_2^2,
$$
since $\frac{49}{4096} - \frac{16}{4096} = \frac{33}{4096} > \frac{32}{4096} = \frac{1}{128}$. $\square$

---

#### Theorem 3 (Non-Asymptotic Recovery Bound for Overlapping, Ridge-Regularized, Leverage-Capped `LOO1-WLS`)
Work on the independent fold $\mathcal{D}_2$ of size $n_2$ with $\varepsilon^{(2)} \mid X^{(2)} \sim N(0, \sigma^2 I_{n_2})$ and frozen metric from $\mathcal{D}_1$ satisfying $\mathcal{E}_{\mathrm{des}}$ ($\|X^{(2)}\|_{\mathrm{op}}^2 \le 2 n_2$, $\Sigma_j(B_\star) \succeq \frac{1}{2}\Sigma_\parallel$ for all $j \in \mathcal{A}$). Assume the restricted curvature event $\mathcal{E}_{\mathrm{curv}}(\underline{\kappa}, R_0)$ holds on $\mathcal{D}_2$: for all $Y = Y(E) \in \mathcal{B}_{\mathrm{loc}}$ with $\|E \Lambda^{1/2}\|_F \ge R_0$,
$$
S(Y) \ge \underline{\kappa}\, N_{\mathrm{tot}} \sum_{a=1}^m \lambda_a \|e_a\|_2^2 - \frac{1}{2} \sum_{j \in \mathcal{A}} N_j \|W_j^{1/2} b_j\|_2^2
$$
(verified with $\underline{\kappa} = \frac{1}{128}$ in Lemma D). Define
$$
\overline{\mathrm{Bias}}^2 := \frac{1}{N_{\mathrm{tot}}} \sum_{j \in \mathcal{A}} N_j \|W_j^{1/2} b_j\|_2^2, \qquad
\overline{\mathrm{Ridge}}^2 := \frac{2}{N_{\mathrm{tot}}} \sum_{j \in \mathcal{A}} N_j \tau_j^2 \sum_{a=1}^m \frac{(g_{j,a}^\star)^2}{v_a},
$$
$$
\bar{\Delta}_{\mathrm{LOO1}} := \sup_{Y \in \mathcal{B}_{\mathrm{loc}}} |\rho(B_\star) - \rho(Y)|, \qquad
\Omega_{\mathrm{ov}} := \frac{O_{\max}\,(\mu_{\max} n_2)\, n_2 N_{\mathrm{loc}}}{N_{\mathrm{tot}}\, N_{\min}},
$$
$$
\mathcal{R}_\tau := \frac{\sigma^2 \sqrt{O_{\max} |\mathcal{A}| \tau_{\max} \sum_{a=1}^m v_a^{-1}}}{(1 - \ell_{\max})^2 N_{\mathrm{tot}}} \sqrt{t_{\mathrm{net}}},
$$
where $M_{\mathrm{net}} := \bigl(1 + \frac{2}{\eta_{\mathrm{rec}}}\bigr)^{m(d-m)}$ with $\eta_{\mathrm{rec}} := \min\!\bigl(\frac{1}{4},\; \frac{\underline{\kappa}(1-\ell_{\max})^2 \sqrt{\tau_{\min} \lambda_m} N_{\mathrm{tot}}}{1024\, \mu_{\max} N_{\mathrm{tot}} \sqrt{\Sigma_{\max}}(\|f\|_2 + \sqrt{2\sigma^2 n_2})^2} R_0\bigr)$ and $t_{\mathrm{net}} := \log(16 L M_{\mathrm{net}} / \delta)$, $L := \lceil \log_2(\sqrt{m\lambda_1}/R_0) \rceil_+ + 1$. Then conditional on $\mathcal{D}_1$ and $X^{(2)} \in \mathcal{E}_{\mathrm{des}} \cap \mathcal{E}_{\mathrm{curv}}(\underline{\kappa}, R_0)$, with probability at least $1 - \delta$ (assuming $n_2 \ge 16 \log(8/\delta)$), any global minimizer $\widehat{B} = Y(\widehat{E}) \in \arg\min_{Y \in \mathcal{B}_{\mathrm{loc}}} F_{\mathrm{LOO1}}(Y)$ satisfies
$$
\sum_{a=1}^m \lambda_a \|\hat{e}_a\|_2^2
\le R_0^2 + \frac{C_1}{\underline{\kappa}}\!\left(\frac{\overline{\mathrm{Bias}}^2 + \overline{\mathrm{Ridge}}^2}{1 - \ell_{\max}} + \sigma^2 \bar{\Delta}_{\mathrm{LOO1}} + \mathcal{R}_\tau\right)
+ \frac{C_2\, \sigma^2 \Omega_{\mathrm{ov}} m(d - m)\log(16 L / (\eta_{\mathrm{rec}}\delta))}{\underline{\kappa}^2 (1 - \ell_{\max})^4\, n_2} \left(1 + \frac{1}{\min_{1 \le a \le m} \mathrm{SNR}_{\mathrm{loc}, a}^2}\right),
$$
where $\mathrm{SNR}_{\mathrm{loc}, a}^2 = \frac{N_{\mathrm{loc}} \lambda_a v_a}{\sigma^2}$ and $C_1, C_2$ are universal constants (assuming $\mu_{\max} n_2 \le \Omega_{\mathrm{ov}}$). Dividing by $m \lambda_m$ via $m D(P_{\widehat{B}}, P_\star)^2 \le \sum_{a=1}^m \|\hat{e}_a\|_2^2 \le \frac{1}{\lambda_m}\sum_{a=1}^m \lambda_a \|\hat{e}_a\|_2^2$ gives the claimed projector-distance bound.

**Proof of Theorem 3.**
Let $R_{\mathrm{stat}}^2$ denote the right-hand side of the display above (with explicit universal constants $C_1, C_2$ determined below). If $\|\widehat{E} \Lambda^{1/2}\|_F \le \max(R_0, R_{\mathrm{stat}})$, the claim holds. Suppose toward a contradiction that $\|\widehat{E} \Lambda^{1/2}\|_F > R_{\mathrm{stat}} \ge R_0$. Then $\widehat{E}$ lies in one of the $L$ dyadic shells $\mathcal{S}_\ell = \{E \in \mathcal{B}_{\mathrm{loc}} : r_\ell / 2 \le \|E \Lambda^{1/2}\|_F \le r_\ell\}$ with $r_\ell = 2^\ell R_0$ ($\ell \in \{1, \dots, L\}$).

For each shell $\ell$, let $\mathcal{N}_\ell$ be an $(\eta_{\mathrm{rec}} r_\ell)$-net of $\mathcal{S}_\ell$ in $\|\cdot \Lambda^{1/2}\|_F$-norm ($|\mathcal{N}_\ell| \le M_{\mathrm{net}}$). Define the high-probability event $\mathcal{E}_{\mathrm{noise}}$ on $\varepsilon^{(2)} \sim N(0, \sigma^2 I_{n_2})$ as the intersection of:
1. $\|\varepsilon^{(2)}\|_2^2 \le 2 \sigma^2 n_2$ (by Laurent–Massart $\chi^2_{n_2}$ tail, probability $\ge 1 - \delta/4$ since $n_2 \ge 16 \log(8/\delta)$);
2. $|C(B_\star)| \le \sqrt{2 \log(16/\delta)} \sqrt{\frac{\sigma^2 \mu_{\max} N_{\mathrm{tot}}}{1 - \ell_{\max}} S(B_\star)}$ (`L4` Part 3(a), probability $\ge 1 - \delta/8$);
3. Uniformly over all $\ell \in \{1, \dots, L\}$ and all $Y' \in \mathcal{N}_\ell$:
   $$
   |C(Y')| \le \sqrt{2 t_{\mathrm{net}}} \sqrt{\frac{\sigma^2 \mu_{\max} N_{\mathrm{tot}}}{1 - \ell_{\max}} S(Y')},
   $$
   $$
   \bigl|Q(B_\star) - Q(Y') - \sigma^2 N_{\mathrm{tot}}(\rho(B_\star) - \rho(Y'))\bigr|
   \le C_{\mathrm{HW}} \sigma^2 \left(\|M(B_\star) - M(Y')\|_F \sqrt{t_{\mathrm{net}}} + \frac{\mu_{\max} N_{\mathrm{tot}}}{1 - \ell_{\max}} t_{\mathrm{net}}\right)
   $$
   (using `L4` Parts 2, 3(a), 3(b), Gaussian tail, and Hanson–Wright with $\|M(B_\star) - M(Y')\|_{\mathrm{op}} \le \frac{\mu_{\max} N_{\mathrm{tot}}}{1 - \ell_{\max}}$, combined probability $\ge 1 - 5\delta/8$).

Thus $\mathbb{P}(\mathcal{E}_{\mathrm{noise}} \mid \mathcal{D}_1, X^{(2)}) \ge 1 - \delta$. Work on $\mathcal{E}_{\mathrm{noise}}$ and let $Y' = Y(E') \in \mathcal{N}_\ell$ be the nearest net point to $\widehat{B} = Y(\widehat{E}) \in \mathcal{S}_\ell$.

**Step 1 (Basic inequality and snapping):** By `L4` Part 1 and $F_{\mathrm{LOO1}}(\widehat{B}) \le F_{\mathrm{LOO1}}(B_\star)$,
$$
S(\widehat{B}) \le S(B_\star) + 2 C(B_\star) - 2 C(\widehat{B}) + Q(B_\star) - Q(\widehat{B}).
$$
By Lemma C(1), C(2), and C(4), letting $\delta_{\mathrm{snap}, \ell} := \|M(\widehat{B}) - M(Y')\|_{\mathrm{op}} (\|f\|_2 + \sqrt{2\sigma^2 n_2})^2$:
$$
|S(\widehat{B}) - S(Y')|,\; |C(\widehat{B}) - C(Y')|,\; |Q(\widehat{B}) - Q(Y')| \le \delta_{\mathrm{snap}, \ell}.
$$
Since $\|\widehat{B} - Y'\|_{\mathrm{op}} \le \|\widehat{B} - Y'\|_F \le 2\|\widehat{E} - E'\|_F \le \frac{2 \eta_{\mathrm{rec}} r_\ell}{\sqrt{\lambda_m}}$ and $r_\ell \ge R_0$, the choice of $\eta_{\mathrm{rec}}$ ensures (via $r_\ell / R_0 \ge 1 \implies r_\ell \le r_\ell^2 / R_0$)
$$
\delta_{\mathrm{snap}, \ell} \le \frac{6 \mu_{\max} N_{\mathrm{tot}}}{(1 - \ell_{\max})^2} \sqrt{\frac{\Sigma_{\max}}{\tau_{\min} \lambda_m}} (\|f\|_2 + \sqrt{2\sigma^2 n_2})^2 \eta_{\mathrm{rec}} r_\ell \le \frac{\underline{\kappa}}{128} N_{\mathrm{tot}} (r_\ell / 2)^2 \le \frac{\underline{\kappa}}{128} N_{\mathrm{tot}} \|\widehat{E}\Lambda^{1/2}\|_F^2.
$$

**Step 2 (Signal bias at $B_\star$ and cross-term absorption):** For $S(B_\star)$, each cell has $r_j^{\mathrm{sig}}(B_\star) = (I - H_j(B_\star)) b_j + (I - H_j(B_\star)) Z_j(B_\star) g_j^\star$. Since $D_j(B_\star) \preceq (1 - \ell_{\max})^{-1} W_j$, $\|W_j^{1/2}(I - H_j(B_\star)) W_j^{-1/2}\|_{\mathrm{op}} \le 1$, and $\|W_j^{1/2}(I - H_j(B_\star)) Z_j(B_\star) g_j^\star\|_2^2 = \tau_j^2 (g_j^\star)^\top G_j(B_\star)^{-1} \Sigma_j(B_\star) G_j(B_\star)^{-1} g_j^\star \le 2 \tau_j^2 \sum_{a=1}^m (g_{j,a}^\star)^2 / v_a$:
$$
S(B_\star) \le \frac{2 N_{\mathrm{tot}}}{1 - \ell_{\max}}\bigl(\overline{\mathrm{Bias}}^2 + \overline{\mathrm{Ridge}}^2\bigr).
$$
Applying AM–GM ($2 ab \le \frac{1}{4} a^2 + 4 b^2$) to $2|C(Y')|$ (with $S(Y') \le S(\widehat{B}) + \delta_{\mathrm{snap}, \ell}$) and $2|C(B_\star)|$:
$$
2|C(Y')| \le \frac{1}{4} S(\widehat{B}) + \frac{1}{4}\delta_{\mathrm{snap}, \ell} + \frac{8 \sigma^2 \mu_{\max} N_{\mathrm{tot}} t_{\mathrm{net}}}{1 - \ell_{\max}},
\qquad
2|C(B_\star)| \le \frac{1}{4} S(B_\star) + \frac{8 \sigma^2 \mu_{\max} N_{\mathrm{tot}} t_{\mathrm{net}}}{1 - \ell_{\max}}.
$$
Subtracting $\frac{1}{4} S(\widehat{B})$ from the basic inequality and using $\mathcal{E}_{\mathrm{curv}}(\underline{\kappa}, R_0)$ yields
$$
\frac{3}{4}\underline{\kappa} N_{\mathrm{tot}} \|\widehat{E}\Lambda^{1/2}\|_F^2
\le \frac{5}{4} S(B_\star) + \frac{3}{8} N_{\mathrm{tot}} \overline{\mathrm{Bias}}^2 + \frac{13}{4}\delta_{\mathrm{snap}, \ell}
+ \frac{(16 + C_{\mathrm{HW}})\sigma^2 \mu_{\max} N_{\mathrm{tot}} t_{\mathrm{net}}}{1 - \ell_{\max}}
+ \sigma^2 N_{\mathrm{tot}} \bar{\Delta}_{\mathrm{LOO1}}
+ C_{\mathrm{HW}} \sigma^2 \|M(B_\star) - M(Y')\|_F \sqrt{t_{\mathrm{net}}}.
$$

**Step 3 (Overlap Frobenius & per-axis SNR weighting):** By Lemma C(3) (with $\|X^{(2)}\|_{\mathrm{op}}^2 \le 2 n_2$, $\sqrt{a + b} \le \sqrt{a} + \sqrt{b}$, and $\|E' \Lambda^{1/2}\|_F \le (1 + 2\eta_{\mathrm{rec}})\|\widehat{E}\Lambda^{1/2}\|_F \le \frac{3}{2}\|\widehat{E}\Lambda^{1/2}\|_F$):
$$
\frac{\|M(B_\star) - M(Y')\|_F}{N_{\mathrm{tot}}}
\le \frac{12}{(1 - \ell_{\max})^2} \sqrt{\frac{\Omega_{\mathrm{ov}}}{n_2 N_{\mathrm{loc}}}} \left(\sum_{a=1}^m \frac{\|e_a'\|_2^2}{v_a}\right)^{1/2}
+ \frac{3\sqrt{10}\sqrt{O_{\max}|\mathcal{A}|\tau_{\max}\sum_{a=1}^m v_a^{-1}}}{(1 - \ell_{\max})^2 N_{\mathrm{tot}}}.
$$
Using the exact per-axis SNR weighting
$$
\sum_{a=1}^m \frac{\|e_a'\|_2^2}{v_a}
\le \left(\max_{1 \le a \le m} \frac{1}{\lambda_a v_a}\right) \|E' \Lambda^{1/2}\|_F^2
\le \frac{9}{4 \min_a (\lambda_a v_a)} \|\widehat{E} \Lambda^{1/2}\|_F^2,
$$
and applying AM–GM to the first term of $C_{\mathrm{HW}} \sigma^2 \frac{\|M(B_\star) - M(Y')\|_F}{N_{\mathrm{tot}}} \sqrt{t_{\mathrm{net}}}$ against $\frac{1}{4}\underline{\kappa}\|\widehat{E}\Lambda^{1/2}\|_F^2$:
$$
\frac{18 C_{\mathrm{HW}} \sigma^2}{(1-\ell_{\max})^2} \sqrt{\frac{\Omega_{\mathrm{ov}} t_{\mathrm{net}}}{n_2 N_{\mathrm{loc}} \min_a (\lambda_a v_a)}} \|\widehat{E}\Lambda^{1/2}\|_F
\le \frac{1}{4}\underline{\kappa}\|\widehat{E}\Lambda^{1/2}\|_F^2
+ \frac{324 C_{\mathrm{HW}}^2 \sigma^2 \Omega_{\mathrm{ov}} t_{\mathrm{net}}}{\underline{\kappa}(1 - \ell_{\max})^4 n_2 \min_a \mathrm{SNR}_{\mathrm{loc}, a}^2}.
$$
Dividing the inequality in Step 2 by $N_{\mathrm{tot}}$ and absorbing $\frac{1}{4}\underline{\kappa}\|\widehat{E}\Lambda^{1/2}\|_F^2$ and $\frac{13}{4}\delta_{\mathrm{snap}, \ell}/N_{\mathrm{tot}} \le \frac{1}{32}\underline{\kappa}\|\widehat{E}\Lambda^{1/2}\|_F^2$ into the left-hand side leaves $\frac{15}{32}\underline{\kappa}\|\widehat{E}\Lambda^{1/2}\|_F^2$ on the LHS, while the RHS is strictly bounded by $\frac{15}{32}\underline{\kappa} R_{\mathrm{stat}}^2$ for universal constants $C_1, C_2$. This contradicts $\|\widehat{E}\Lambda^{1/2}\|_F > R_{\mathrm{stat}}$, completing the proof of Theorem 3. $\square$

---

## Potential Weak Points / Assumptions to Check

1. **Lemma D scope vs. general Algorithm 1 output:** Theorem 3 holds for arbitrary overlapping, non-uniform, non-uniformly-weighted cells given $\mathcal{E}_{\mathrm{curv}}(\underline{\kappa}, R_0)$, while Lemma D proves $\mathcal{E}_{\mathrm{curv}}(\frac{1}{128}, R_0)$ specifically when the frozen kernel from $\mathcal{D}_1$ is aligned with the strong subspace $B_{\star, 1:m_1}$ with uniform cell weights $a_{ji} = 1/k_j$. Extending Lemma D to non-uniform Epanechnikov weights $a_{ji}$ and small strong-subspace misalignment $\|\sin\Theta(B_{k, 1:m_1}, B_{\star, 1:m_1})\|_2 > 0$ requires bounding the strong-to-weak leakage inside $Z_j(B_\star) g_j^\star$ via `L5` Part 2(b) and replacing Gaussian singular-value concentration with weighted sub-Gaussian concentration.
2. **Homoskedastic Gaussian noise narrowing:** Explicitly disclosed in the Notation section; extending Theorems 2–3 to heteroskedastic sub-Gaussian noise (`problem.md:9`) requires replacing `L4` Part 3(b)'s $\sigma^2 \rho_k(Y)$ with center-wise $\bar{\sigma}_j^2$ bounds and general sub-Gaussian Hanson–Wright.
3. **Fact-4 bias gap $\bar{\Delta}_{\mathrm{LOO1}}$ in Theorem 3:** For general non-uniform weights and leverage clipping, $\bar{\Delta}_{\mathrm{LOO1}} = \sup_{Y \in \mathcal{B}_{\mathrm{loc}}} |\rho(B_\star) - \rho(Y)|$ is nonzero (quantified exactly by `L4` Part 3(b)); it vanishes identically in the unclipped, uniform-weight, $\tau \to 0$ limit.
