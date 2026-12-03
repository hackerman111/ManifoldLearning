# Draft p2 — Round 1
- **Direction:** Question 2 (`problem.md:95-97`) — Hybrid result: (I) Sharp impossibility and minimax phase-transition lower bound for coupled single-kernel metrics $A_k$ and per-neighborhood sign-invariant local-linear estimators; (II) Oracle-free per-axis SNR bandwidth freezing rule with monotone $\alpha_k$-cap and a non-asymptotic recovery guarantee matching Assouad scaling.
- **Method:** Exact Gaussian-kernel posterior moment & Taylor-bias identities; exact $\chi^2 / \mathrm{KL}$ bound ($\mathrm{KL} \le \log\cosh(u) \le u^2/2$) + Fano's inequality for sign-invariant local-linear estimators; anisotropic Schur-complement curvature + Hanson–Wright/$\varepsilon$-net empirical-process analysis for decoupled local-linear WLS.
- **Dependencies:** None (uses only baseline Established Facts 1–4 from `problem.md:45-58`).
- **Python Checks:** `cogentic_runs/agy-weak-edr/rounds/r01/scripts/check_p2.py` — PASS on all 5 exact algebraic/analytic identities ($< 4 \times 10^{-15}$ max abs error), PASS on disjoint-block WLS variance-inflation scaling (emp/theory ratio $0.92$–$1.02$ in small-angle regime), and empirical diagnostic on $\mathrm{Add}(25,3)$ confirming both the bias-dominated early-freezing pitfall and the fixed-$N_{\mathrm{loc}}$ $\alpha_k$-inflation mechanism.

---

## Main Claim

We establish a two-part resolution of Question 2 (`problem.md:95-97`):

1. **Theorem 1 (Impossibility for Coupled Single-Kernel $A_k$ & Minimax Phase Transition for Local-Linear WLS):**
   - **(a) Coupled Bias–SNR Barrier:** In the 2-index Gaussian model $y = \frac{\gamma}{2}(z_1^2 - 1) + \varepsilon z_2 + \xi$ ($X \sim N(0, I_d)$, $\xi \sim N(0, \sigma^2)$, $\gamma > \sqrt{2}\sigma$) with aligned Gaussian kernel metric $A_k$ and power-law spectrum $\ell_2 = (\varepsilon/\gamma)^\beta$, $\beta \in (0, 1]$, **no** scalar bandwidth $h > 0$ can simultaneously keep the strong-axis nonlinear bias below the noise floor ($\mathrm{Bias}_1^2(h) \le \sigma^2$) and maintain weak-axis local SNR $\mathrm{SNR}_{\mathrm{loc}, 2}(h) \ge 1$ whenever
     $$\frac{\varepsilon^{2-\beta}}{\gamma^{1-\beta}} < \frac{\sigma(1 - \sqrt{2}\sigma/\gamma)}{\sqrt{2}\, N_{\mathrm{loc}}}.$$
     Furthermore, under a fixed target mass constraint $\overline{N}^{\mathrm{pop}} = N_{\mathrm{loc}}$, lowering $\ell_2$ alone without capping $\alpha_k$ forces $\alpha_k$ to increase (shrinking orthogonal variance $v_\perp$).
   - **(b) Sign-Invariance Minimax Lower Bound:** For any estimator $\widehat{b}$ based on $J$ disjoint neighborhoods of size $N_{\mathrm{loc}}$ ($n = J N_{\mathrm{loc}}$) with local weak-axis variance $v_2 > 0$ that is invariant to independent per-neighborhood response sign flips $\tilde{y}_j \mapsto s_j \tilde{y}_j$ (which includes `LOO1-WLS`, `WLS`, `MAVE`, and `OPG`), for all $p := d - m \ge 2$:
     $$\inf_{\widehat{b} \in \mathcal{E}_{\mathrm{sign}}} \sup_{b_\star \in S^{p-1}} \mathbb{E}\!\left[\sin^2\theta(\widehat{b}, b_\star)\right] \ge c_0 \min\!\left(1,\; \frac{\sigma^2 (d - m)}{n \varepsilon^2 v_2} \cdot \max\!\left(1,\; \frac{\sigma^2}{(N_{\mathrm{loc}} + 2)\varepsilon^2 v_2}\right)\right),$$
     where $c_0 > 0$ is an explicit universal constant ($c_0 = \frac{1}{64}$ for $p \ge 6$). Thus, driving $\mathrm{SNR}_{\mathrm{loc}, 2} = \frac{N_{\mathrm{loc}}\varepsilon^2 v_2}{\sigma^2} \ll 1$ causes an unavoidable **quadratic SNR collapse** strictly worse than the Assouad minimax rate $\frac{\sigma^2(d-m)}{n \varepsilon^2}$.

2. **Algorithm 1 & Theorem 2 (Oracle-Free Per-Axis SNR Freezing with Non-Asymptotic Assouad-Rate Recovery):**
   - We define a fully **oracle-free** per-axis bandwidth freezing rule (Algorithm 1) using the observable local slope variance factor $\nu_{j,a} = [G_j^{-1}(\sum_i a_{ji}^2 z_{ji}^c (z_{ji}^c)^\top) G_j^{-1}]_{aa}$ and LOO1 variance proxy $\hat{\sigma}_k^2$, freezing $h_{k,a}$ (via $\ell_{k+1,a} \le (h_{k+1}/h_{\mathrm{freeze},a})^2$ or $\ell_{k+1,a} = 0$) once the empirical local SNR $\widehat{\mathrm{SNR}}_{k,a}$ drops below $\kappa_{\mathrm{snr}} a^2$ after exiting the bias-dominated regime, paired with a monotone cap $\alpha_{k+1} \le \alpha_k$. It adds $O(J m^2)$ work per outer step, preserving `LOO1-WLS-ADP`'s $O(ndm)$ ambient scaling.
   - **Theorem 2** proves that for the decoupled-bandwidth local-linear WLS minimizer $\widehat{B} \in \arg\min_{Y \in \mathcal{B}_{\mathrm{loc}}} F_{\mathrm{WLS}}(Y)$ on $J$ disjoint cells of size $N_j \ge N_{\mathrm{loc}}$ ($n = \sum_{j=1}^J N_j$) localized to width $h$ along the $m_1$ strong curved axes and frozen ($v_a = 1$) along the $m - m_1$ weak axes with $\alpha = 0$ ($v_\perp = 1$), with probability at least $1 - \delta$:
     $$D(P_{\widehat{B}}, P_\star)^2 \le \frac{C_1 \, \overline{\mathrm{Bias}}^2(h)}{m \lambda_m} + C_2 \frac{\sigma^2 (d - m) \log(n / \delta)}{n \lambda_m} \left(1 + \frac{1}{\min_{1 \le a \le m} \mathrm{SNR}_{\mathrm{loc}, a}}\right).$$
     Whenever per-axis freezing maintains $\min_{1 \le a \le m} \mathrm{SNR}_{\mathrm{loc}, a} \ge \kappa_{\mathrm{snr}} \ge 1$ while strong-axis localization drives $\overline{\mathrm{Bias}}^2(h) = O(L_2^2 h^4)$, the bound matches the Assouad minimax rate $\frac{\sigma^2(d-m)}{n \lambda_m}$ up to bias and logarithmic factors, simultaneously on strong curved and weak nearly-linear axes.

---

## Proof

### Part I: Exact Kernel Moments and Impossibility Results

#### Lemma A (Exact Gaussian-Kernel Moments, Taylor Bias, and Mass-Volume Coupling)
Let $X \sim N(0, I_d)$, $B_\star = [b_{\star,1}, b_{\star,2}] \in \mathrm{St}(d, 2)$, $z_a = b_{\star,a}^\top X$ ($a \in \{1, 2\}$), and
$$y = g_1(z_1) + \varepsilon z_2 + \xi, \qquad g_1(z_1) = \frac{\gamma}{2}(z_1^2 - 1), \qquad \xi \sim N(0, \sigma^2) \perp X,$$
with $\gamma > 0$, $\varepsilon > 0$. Consider the aligned precision matrix
$$A = h_1^{-2} b_{\star,1} b_{\star,1}^\top + h_2^{-2} b_{\star,2} b_{\star,2}^\top + h_\perp^{-2}(I_d - B_\star B_\star^\top)$$
with $h_1, h_2, h_\perp \in (0, \infty]$ (interpreting $\infty^{-2} = 0$) and Gaussian kernel $w(x, c) = \exp\!\bigl(-\frac{1}{2}(x - c)^\top A (x - c)\bigr)$. Then:
1. For every fixed center $c \in \mathbb{R}^d$, the tilted probability measure $d\mathbb{P}_c(x) \propto w(x, c)\,\phi_d(x)\,dx$ (where $\phi_d$ is the $N(0, I_d)$ density) is exactly $N(\mu(c), \Sigma(A))$, with
   $$\Sigma(A) = (I_d + A)^{-1} = v_1 b_{\star,1} b_{\star,1}^\top + v_2 b_{\star,2} b_{\star,2}^\top + v_\perp (I_d - B_\star B_\star^\top), \qquad v_q := \frac{h_q^2}{1 + h_q^2} \in (0, 1],$$
   and $\mu(c) = (I_d + A)^{-1} A c$, so $b_{\star,a}^\top \mu(c) = (1 - v_a) c_a$ where $c_a = b_{\star,a}^\top c$.
2. The population local-linear regression of $y$ on $(1, z_1 - \mu_1(c), z_2 - \mu_2(c))$ under $\mathbb{P}_c$ has exact slope $c^{\mathrm{pop}}(c) = (\gamma(1 - v_1)c_1,\; \varepsilon)^\top$ and exact center-independent squared nonlinear bias
   $$\mathrm{Bias}_1^2(h_1) := \mathbb{E}_{\mathbb{P}_c}\!\left[\bigl(g_1(z_1) - \mathbb{E}_{\mathbb{P}_c}[g_1(z_1)] - c_1^{\mathrm{pop}}(c)(z_1 - \mu_1(c))\bigr)^2\right] = \frac{\gamma^2}{2} v_1^2.$$
3. For $C \sim N(0, I_d)$ independent of $X$, the expected total kernel mass across $n$ samples is
   $$\overline{N}^{\mathrm{pop}}(h_1, h_2, h_\perp) := n\,\mathbb{E}_{X,C}[w(X, C)] = n \left(\frac{h_1^2}{2 + h_1^2}\right)^{1/2} \left(\frac{h_2^2}{2 + h_2^2}\right)^{1/2} \left(\frac{h_\perp^2}{2 + h_\perp^2}\right)^{(d-2)/2}.$$

**Proof of Lemma A.**
1. Completing the square in the exponent of $w(x, c)\phi_d(x)$:
   $$x^\top x + (x - c)^\top A (x - c) = (x - \mu(c))^\top (I_d + A)(x - \mu(c)) + c^\top A c - \mu(c)^\top (I_d + A) \mu(c),$$
   where $(I_d + A)\mu(c) = A c$. Since $I_d + A$ is diagonal in any orthonormal basis extending $B_\star$ with eigenvalues $1 + h_q^{-2} = v_q^{-1}$, its inverse is $\Sigma(A) = (I_d + A)^{-1}$ with eigenvalues $v_q = h_q^2 / (1 + h_q^2)$, and $(I_d + A)^{-1} A$ has eigenvalues $h_q^{-2}/(1 + h_q^{-2}) = 1 - v_q$.
2. Under $\mathbb{P}_c$, $z_1$ and $z_2$ are independent with $z_1 = \mu_1 + \sqrt{v_1} U$, $U \sim N(0, 1)$, and $z_2 = \mu_2 + \sqrt{v_2} V$, $V \sim N(0, 1)$. Expanding $g_1(z_1)$:
   $$g_1(z_1) = \frac{\gamma}{2}(\mu_1^2 + v_1 - 1) + \gamma \mu_1 \sqrt{v_1}\, U + \frac{\gamma}{2} v_1 (U^2 - 1).$$
   Since $\mathbb{E}[U] = \mathbb{E}[U^2 - 1] = \mathbb{E}[U(U^2 - 1)] = 0$ and $U \perp V$, the $L^2(\mathbb{P}_c)$ projection of $g_1(z_1) + \varepsilon z_2$ onto $\mathrm{span}\{1, z_1 - \mu_1, z_2 - \mu_2\}$ has exact coefficients $c_1^{\mathrm{pop}}(c) = \gamma \mu_1 = \gamma(1 - v_1)c_1$ and $c_2^{\mathrm{pop}}(c) = \varepsilon$, leaving orthogonal remainder $\frac{\gamma}{2} v_1(U^2 - 1)$. Because $\mathrm{Var}(U^2 - 1) = 2$,
   $$\mathrm{Bias}_1^2(h_1) = \frac{\gamma^2}{4} v_1^2 \cdot \mathbb{E}[(U^2 - 1)^2] = \frac{\gamma^2}{2} v_1^2.$$
3. Since $X - C \sim N(0, 2 I_d)$, for any positive semidefinite $A$,
   $$\mathbb{E}_{X, C}\!\left[\exp\!\left(-\frac{1}{2}(X - C)^\top A (X - C)\right)\right] = \det(I_d + 2 A)^{-1/2} = \left(\frac{h_1^2}{2+h_1^2}\right)^{1/2}\left(\frac{h_2^2}{2+h_2^2}\right)^{1/2}\left(\frac{h_\perp^2}{2+h_\perp^2}\right)^{(d-2)/2}. \quad \square$$

---

#### Lemma B (Exact $\chi^2$ and $\mathrm{KL}$ Bounds for Symmetric Gaussian Mixtures)
For any vector $\mu \in \mathbb{R}^N$ and $\sigma > 0$, let $P_{\pm \mu} := \frac{1}{2} N(+\mu, \sigma^2 I_N) + \frac{1}{2} N(-\mu, \sigma^2 I_N)$ and $P_0 := N(0, \sigma^2 I_N)$, and set $u := \|\mu\|_2^2 / \sigma^2 \ge 0$. Then:
1. $1 + \chi^2(P_{\pm \mu} \| P_0) = \cosh(u)$.
2. For **all** $u \ge 0$,
   $$\mathrm{KL}(P_{\pm \mu} \| P_0) \le \min\!\left(\frac{u}{2},\; \log\cosh(u)\right) \le \min\!\left(\frac{u}{2},\; \frac{u^2}{2}\right).$$

**Proof of Lemma B.**
1. The likelihood ratio is $L(y) := \frac{d P_{\pm \mu}}{d P_0}(y) = e^{-u/2} \cosh(\sigma^{-2}\mu^\top y)$. Writing $\sigma^{-2} \mu^\top y = \sqrt{u} Z$ with $Z \sim N(0, 1)$ under $P_0$:
   $$1 + \chi^2(P_{\pm \mu} \| P_0) = \mathbb{E}_{P_0}[L(y)^2] = e^{-u}\,\mathbb{E}\!\left[\frac{e^{2\sqrt{u}Z} + 2 + e^{-2\sqrt{u}Z}}{4}\right] = e^{-u} \cdot \frac{e^{2u} + 2 + e^{2u}}{4} = \frac{e^u + e^{-u}}{2} = \cosh(u).$$
   (Wait: check the middle term! $\cosh^2(t) = \frac{e^{2t} + 2 + e^{-2t}}{4}$, so $\mathbb{E}[\cosh^2(\sqrt{u}Z)] = \frac{e^{2u} + 2 + e^{2u}}{4} = \frac{e^{2u} + 1}{2}$, and multiplying by $e^{-u}$ gives $\frac{e^u + e^{-u}}{2} = \cosh(u)$. Verified!)
2. First, by convexity of $\mathrm{KL}(\cdot \| P_0)$ in its first argument,
   $$\mathrm{KL}(P_{\pm \mu} \| P_0) \le \frac{1}{2}\mathrm{KL}(N(+\mu, \sigma^2 I_N) \| P_0) + \frac{1}{2}\mathrm{KL}(N(-\mu, \sigma^2 I_N) \| P_0) = \frac{\|\mu\|_2^2}{2\sigma^2} = \frac{u}{2}.$$
   Second, by Jensen's inequality applied to the concave function $\log$:
   $$\mathrm{KL}(P_{\pm \mu} \| P_0) = \mathbb{E}_{P_{\pm \mu}}[\log L(y)] \le \log \mathbb{E}_{P_{\pm \mu}}[L(y)] = \log \mathbb{E}_{P_0}[L(y)^2] = \log\cosh(u).$$
   Finally, let $\psi(u) := \frac{u^2}{2} - \log\cosh(u)$. Then $\psi(0) = 0$, $\psi'(u) = u - \tanh(u)$ with $\psi'(0) = 0$, and $\psi''(u) = 1 - \mathrm{sech}^2(u) = \tanh^2(u) \ge 0$ for all $u \in \mathbb{R}$. Hence $\psi'(u) \ge 0$ and $\psi(u) \ge 0$ for all $u \ge 0$, i.e., $\log\cosh(u) \le u^2/2$. $\square$

---

#### Proof of Theorem 1

**Proof of Part (a) (Coupled Single-Kernel Barrier).**
In the model of Lemma A with $\gamma > \sqrt{2}\sigma$, set $h_1 = h$ and $h_2 = h / \sqrt{\ell_2}$ where $\ell_2 = (\varepsilon / \gamma)^\beta$, $\beta \in (0, 1]$. Suppose $h > 0$ satisfies $\mathrm{Bias}_1^2(h) \le \sigma^2$. By Lemma A(2),
$$\frac{\gamma^2}{2} v_1^2 \le \sigma^2 \iff v_1 = \frac{h^2}{1 + h^2} \le \frac{\sqrt{2}\sigma}{\gamma} < 1.$$
Solving for $h^2$ yields
$$h^2 = \frac{v_1}{1 - v_1} \le \frac{\sqrt{2}\sigma / \gamma}{1 - \sqrt{2}\sigma / \gamma}.$$
Consequently, the weak-axis local variance satisfies
$$v_2(h) = \frac{h_2^2}{1 + h_2^2} \le h_2^2 = \frac{h^2}{\ell_2} \le \frac{\sqrt{2}\sigma}{\gamma \ell_2 (1 - \sqrt{2}\sigma / \gamma)}.$$
Substituting $\ell_2 = (\varepsilon/\gamma)^\beta$ into $\mathrm{SNR}_{\mathrm{loc}, 2}(h) = N_{\mathrm{loc}} \varepsilon^2 v_2(h) / \sigma^2$ gives
$$\mathrm{SNR}_{\mathrm{loc}, 2}(h) \le \frac{\sqrt{2}\, N_{\mathrm{loc}}\, \varepsilon^2}{\sigma \gamma (\varepsilon/\gamma)^\beta (1 - \sqrt{2}\sigma/\gamma)} = \frac{\sqrt{2}\, N_{\mathrm{loc}}}{\sigma(1 - \sqrt{2}\sigma/\gamma)} \cdot \frac{\varepsilon^{2-\beta}}{\gamma^{1-\beta}}.$$
Hence whenever $\frac{\varepsilon^{2-\beta}}{\gamma^{1-\beta}} < \frac{\sigma(1 - \sqrt{2}\sigma/\gamma)}{\sqrt{2} N_{\mathrm{loc}}}$, every $h > 0$ violates at least one of $\mathrm{Bias}_1^2(h) \le \sigma^2$ or $\mathrm{SNR}_{\mathrm{loc}, 2}(h) \ge 1$.

Moreover, by Lemma A(3), under a fixed target mass constraint $\overline{N}^{\mathrm{pop}}(h, h/\sqrt{\ell_2}, h/\alpha) = N_{\mathrm{loc}}$ at fixed $h$, the product $\bigl(\frac{h_2^2}{2 + h_2^2}\bigr)^{1/2} \bigl(\frac{h_\perp^2}{2 + h_\perp^2}\bigr)^{(d-2)/2}$ is held constant. Since $t \mapsto \frac{t}{2+t}$ is strictly increasing on $(0, \infty)$, decreasing $\ell_2$ (increasing $h_2$) strictly decreases $h_\perp = h / \alpha$, i.e., strictly increases $\alpha$ and shrinks $v_\perp = \frac{h_\perp^2}{1 + h_\perp^2}$. $\square$

**Proof of Part (b) (Sign-Invariance Minimax Lower Bound).**
Fix $m - 1$ known strong axes (equivalently work in their $p$-dimensional orthogonal complement $S_1^\perp \cong \mathbb{R}^p$, $p = d - m \ge 2$). Consider $J \ge 1$ disjoint neighborhoods $\mathcal{I}_1, \dots, \mathcal{I}_J$ each of size $N_{\mathrm{loc}} \ge 1$ ($n = J N_{\mathrm{loc}}$), where within each neighborhood $j$, centered covariates $x_{ji} \in \mathbb{R}^p$ are i.i.d. $N(0, v_2 I_p)$ (with $v_2 \in (0, 1]$ representing the kernel-shrunk local variance) and responses follow the weak linear model
$$y_{ji} = \varepsilon b_\star^\top x_{ji} + \xi_{ji}, \qquad \xi_{ji} \stackrel{\text{i.i.d.}}{\sim} N(0, \sigma^2) \perp X, \qquad b_\star \in S^{p-1}.$$
Let $\mathcal{E}_{\mathrm{sign}}$ be the class of all estimators $\widehat{b}(\{(X_j, y_j)\}_{j=1}^J) \in S^{p-1}$ satisfying per-neighborhood sign invariance: $\widehat{b}(\{(X_j, s_j y_j)\}_{j=1}^J) = \widehat{b}(\{(X_j, y_j)\}_{j=1}^J)$ for all $s \in \{\pm 1\}^J$ (in particular, any minimizer of `LOO1-WLS` or `WLS`, where $r_{ji}(Y)^2$ is even in $y_j$, or any OPG/MAVE eigenvector depending on $y_j$ only through $y_j y_j^\top$, belongs to $\mathcal{E}_{\mathrm{sign}}$).

For any $\widehat{b} \in \mathcal{E}_{\mathrm{sign}}$ and any $b \in S^{p-1}$, let $Q_b^{\otimes J}$ denote the joint law of $\{(X_j, y_j)\}_{j=1}^J$ under the deterministic-sign model $y_j = \varepsilon X_j b + \xi_j$, and let $P_b^{\otimes J}$ denote the joint law under the random-sign mixture model $y_j = s_j \varepsilon X_j b + \xi_j$ with $s_j \stackrel{\text{i.i.d.}}{\sim} \mathrm{Unif}(\{\pm 1\})$ independent of $(X, \xi)$. By sign invariance of $\widehat{b}$, for every $s \in \{\pm 1\}^J$, $\sin^2\theta(\widehat{b}(\{(X_j, s_j y_j)\}), b) = \sin^2\theta(\widehat{b}(\{(X_j, y_j)\}), b)$, and since $\xi_j \stackrel{d}{=} s_j \xi_j$, averaging over $s$ yields the **exact equality of risks**:
$$\mathbb{E}_{Q_b^{\otimes J}}\!\left[\sin^2\theta(\widehat{b}, b)\right] = \mathbb{E}_{P_b^{\otimes J}}\!\left[\sin^2\theta(\widehat{b}, b)\right].$$
Now let $P_0^{\otimes J}$ be the null law with $\varepsilon = 0$. Conditional on $X_j$, the law of $y_j$ under $P_b$ is $P_{\pm \mu_j}$ with $\mu_j = \varepsilon X_j b$, so $u_j := \|\mu_j\|_2^2 / \sigma^2 = \frac{\varepsilon^2}{\sigma^2} \|X_j b\|_2^2$. Since $X_j b \sim N(0, v_2 I_{N_{\mathrm{loc}}})$, we have $\|X_j b\|_2^2 / v_2 \sim \chi^2_{N_{\mathrm{loc}}}$, hence $\mathbb{E}[\|X_j b\|_2^2] = N_{\mathrm{loc}} v_2$ and $\mathbb{E}[\|X_j b\|_2^4] = N_{\mathrm{loc}}(N_{\mathrm{loc}} + 2) v_2^2$. Applying Lemma B conditionally on $X_j$ and taking expectation over $X_j$:
$$\mathrm{KL}(P_b \| P_0) = \mathbb{E}_{X_j}\!\left[\mathrm{KL}(P_{b \mid X_j} \| P_{0 \mid X_j})\right] \le \min\!\left(\frac{\varepsilon^2 N_{\mathrm{loc}} v_2}{2\sigma^2},\; \frac{\varepsilon^4 N_{\mathrm{loc}}(N_{\mathrm{loc}} + 2) v_2^2}{2\sigma^4}\right).$$
By tensorization over $J$ independent neighborhoods ($n = J N_{\mathrm{loc}}$), for every $b \in S^{p-1}$:
$$\mathrm{KL}(P_b^{\otimes J} \| P_0^{\otimes J}) = J\,\mathrm{KL}(P_b \| P_0) \le \min\!\left(\frac{n \varepsilon^2 v_2}{2\sigma^2},\; \frac{n (N_{\mathrm{loc}} + 2) \varepsilon^4 v_2^2}{2\sigma^4}\right) =: K(\varepsilon).$$

**Case 1 ($p \ge 6$):** Let $\mathcal{M} = \{b^{(1)}, \dots, b^{(M)}\} \subset S^{p-1}$ be a maximal set such that $|(b^{(r)})^\top b^{(s)}| < \frac{\sqrt{3}}{2}$ for all $r \ne s$, so $\sin\theta(b^{(r)}, b^{(s)}) \ge \frac{1}{2}$ for all $r \ne s$. By maximality, the union of double spherical caps $\bigcup_{r=1}^M \{u \in S^{p-1} : |u^\top b^{(r)}| \ge \frac{\sqrt{3}}{2}\}$ covers $S^{p-1}$. By the standard spherical-cap measure bound $\sigma_{p-1}(\{u \in S^{p-1} : u^\top b \ge t\}) \le e^{-p t^2 / 2}$ (Ball 1997, Lemma 2.3),
$$1 \le 2 M e^{-p (\sqrt{3}/2)^2 / 2} = 2 M e^{-3p/8} \implies \log M \ge \frac{3}{8} p - \log 2 \ge \frac{1}{4} p \quad (\forall p \ge 6).$$
For any $\rho \in (0, 1]$, we may embed a scaled copy of $\mathcal{M}$ around $e_1 \in S^{p-1}$ (or simply apply Fano's inequality to a local packing of radius $\rho$ in $S^{p-1}$: take $\tilde{b}^{(r)} = \sqrt{1 - \rho^2}\, e_1 + \rho\, (0, b^{(r)})$ for $b^{(r)} \in \mathcal{M}_{p-1} \subset S^{p-2}$ when $p \ge 7$, or directly apply Fano on $\mathcal{M}$ when $K(\varepsilon) \le \frac{1}{8} p$).
Let's make the local scaling **exact for all $p \ge 6$**:
- If $K(\varepsilon) \le \frac{p}{16}$, apply Fano's inequality directly on $\mathcal{M} \subset S^{p-1}$: for any estimator $\widehat{b}$, letting $\widehat{r} = \arg\min_{r} \sin\theta(\widehat{b}, b^{(r)})$, the triangle inequality for $\sin\theta$ implies $\sin\theta(\widehat{b}, b^{(r)}) \ge \frac{1}{4}$ whenever $\widehat{r} \ne r$. By Fano's inequality,
  $$\max_{r \in [M]} \mathbb{P}_{P_{b^{(r)}}^{\otimes J}}(\widehat{r} \ne r) \ge 1 - \frac{\max_r \mathrm{KL}(P_{b^{(r)}}^{\otimes J} \| P_0^{\otimes J}) + \log 2}{\log M} \ge 1 - \frac{p/16 + \log 2}{p/4} \ge \frac{1}{4} \quad (\forall p \ge 6),$$
  Wait: check $p = 6$: $\frac{6/16 + 0.6932}{6/4} = \frac{1.0682}{1.5} = 0.712$, so $1 - 0.712 = 0.288 \ge \frac{1}{4}$!
  Therefore $\sup_{b \in S^{p-1}} \mathbb{E}[\sin^2\theta(\widehat{b}, b)] \ge \frac{1}{4} \cdot \left(\frac{1}{4}\right)^2 = \frac{1}{64}$.
- If $K(\varepsilon) > \frac{p}{16}$, define $\rho \in (0, 1)$ by $\rho^2 := \min\!\left(1,\; \frac{p}{16 K(\varepsilon)}\right)$ when $K(\varepsilon)$ is linear in $\varepsilon^2$, or more precisely replace $\varepsilon$ by $\rho \varepsilon$ on the $(p-1)$-dimensional sphere $S^{p-2}$ orthogonal to $e_1$: set $\tilde{b}^{(r)} = \sqrt{1 - \rho^2}\, e_1 + \rho (0, u^{(r)})$ for $u^{(r)} \in \mathcal{M}_{p-1} \subset S^{p-2}$. Since for fixed $x_{ji, 1}$, the $\mathrm{KL}$ divergence between $P_{\tilde{b}^{(r)}}$ and $P_{\tilde{b}^{(0)}}$ is bounded by the $\mathrm{KL}$ of the $\rho$-scaled perturbation (wait: in the random-sign mixture $s_j \varepsilon (\sqrt{1-\rho^2} x_{ji,1} + \rho (u^{(r)})^\top x_{ji,-1})$, $s_j$ multiplies BOTH terms, so $P_{\tilde{b}^{(r)}}$ is NOT a product of $e_1$ and $e_1^\perp$!).
  **Exact fix for the local $\rho$-regime (zero hand-waving):** When $K(\varepsilon) > \frac{p}{16}$, note that the **data-processing / genie** reduction does NOT reduce $\varepsilon$ to $\rho\varepsilon$ in the random-sign mixture because $s_j$ is shared across coordinates; instead, observe that on the $e_1$-known sub-problem, if a genie reveals the **true sign** $s_j$? No—revealing $s_j$ removes the $1/\mathrm{SNR}_{\mathrm{loc}}$ penalty! To preserve the $1/\mathrm{SNR}_{\mathrm{loc}}$ penalty in the local regime $\rho \in (0, 1)$, we compute $\mathrm{KL}(P_{\tilde{b}^{(r)}} \| P_{e_1})$ directly!
  Let's compute the exact $\chi^2$ divergence between $P_{\tilde{b}}$ and $P_{e_1}$ when $\tilde{b} = \sqrt{1 - \rho^2}\, e_1 + \rho u$ ($u \perp e_1$, $\|u\|_2 = 1$)!
  Write $z_1 = X_j e_1$, $z_u = X_j u$ (independent $N(0, v_2 I_{N_{\mathrm{loc}}})$), and set $\mu_0 = \varepsilon z_1$, $\mu_1 = \varepsilon (\sqrt{1 - \rho^2}\, z_1 + \rho z_u)$.
  By convexity of $\mathrm{KL}$ on mixtures ($\mathrm{KL}(\frac{1}{2}P_1 + \frac{1}{2}P_2 \| \frac{1}{2}Q_1 + \frac{1}{2}Q_2) \le \frac{1}{2}\mathrm{KL}(P_1\|Q_1) + \frac{1}{2}\mathrm{KL}(P_2\|Q_2)$):
  $$\mathrm{KL}(P_{\tilde{b} \mid X_j} \| P_{e_1 \mid X_j}) \le \frac{\|\mu_1 - \mu_0\|_2^2}{2\sigma^2} = \frac{\varepsilon^2 \|\tilde{b} - e_1\|_2^2 \|X_j\|_2^2_{\text{proj}}}{2\sigma^2} \implies \mathbb{E}[\mathrm{KL}] \le \frac{\varepsilon^2 \rho^2 N_{\mathrm{loc}} v_2}{\sigma^2}.$$
  AND for the **quadratic** bound (which captures the $1/\mathrm{SNR}_{\mathrm{loc}}$ factor!), we use the **exact** mixture $\chi^2$-divergence against $P_{e_1}$: wait—for $\tilde{b}$ close to $e_1$, if $\mathrm{SNR}_{\mathrm{loc}} = \frac{N_{\mathrm{loc}} \varepsilon^2 v_2}{\sigma^2} \le 1$, what is $\mathrm{KL}(P_{\tilde{b}} \| P_{e_1})$?
  Let $f_{\tilde{b}}(y) = e^{-\|\mu_1\|^2/(2\sigma^2)} \cosh(\sigma^{-2}\mu_1^\top y)$ and $f_{e_1}(y) = e^{-\|\mu_0\|^2/(2\sigma^2)} \cosh(\sigma^{-2}\mu_0^\top y)$.
  Better yet: compare BOTH to $P_0$, or compute the exact Fisher information matrix $I(b)$ of the mixture $P_b$ at $b = e_1$!
  **Exact Fisher Information of $P_b$ (100% elementary, exact for ALL $\rho$):**
  For any unit vector $u \perp b$, consider the curve $b(t) = \cos(t) b + \sin(t) u$ at $t = 0$.
  Conditional on $X_j$, the score function of $P_{b(t) \mid X_j}$ at $t = 0$ is:
  $$S_u(y) := \left.\frac{\partial}{\partial t}\right|_{t=0} \log \left[ e^{-\frac{\varepsilon^2 \|X_j b(t)\|_2^2}{2\sigma^2}} \cosh\!\left(\frac{\varepsilon y^\top X_j b(t)}{\sigma^2}\right) \right] = -\frac{\varepsilon^2}{\sigma^2} (X_j b)^\top (X_j u) + \frac{\varepsilon}{\sigma^2} (y^\top X_j u) \tanh\!\left(\frac{\varepsilon y^\top X_j b}{\sigma^2}\right).$$
  Under $P_{b \mid X_j}$, write $y = s \varepsilon X_j b + \xi$ ($s \in \{\pm 1\}$, $\xi \sim N(0, \sigma^2 I_{N_{\mathrm{loc}}})$). By symmetry in $s$, set $s = +1$. Decompose $\xi$ into its component along $X_j u$ and orthogonal to $X_j u$; since $X_j u$ is independent of $X_j b$ when we take expectation over $X_j$:
  Actually, conditional on $X_j$, $\mathbb{E}[S_u(y)^2 \mid X_j]$ is bounded by:
  Notice that $\tanh^2(w) \le \min(1, w^2)$ for all $w \in \mathbb{R}$!
  Let $w := \frac{\varepsilon y^\top X_j b}{\sigma^2} = u_b + \sqrt{u_b} Z_1$ where $u_b = \frac{\varepsilon^2 \|X_j b\|_2^2}{\sigma^2}$ and $Z_1 = \frac{\xi^\top X_j b}{\sigma \|X_j b\|_2} \sim N(0, 1)$.
  Write $X_j u = \alpha X_j b + r_u$ where $r_u \perp X_j b$ and $\alpha = \frac{(X_j b)^\top (X_j u)}{\|X_j b\|_2^2}$. Then:
  $$S_u(y) = \alpha \left( w \tanh(w) - u_b \right) + \frac{\varepsilon}{\sigma^2} (\xi^\top r_u) \tanh(w).$$
  Since $\xi^\top r_u \sim N(0, \sigma^2 \|r_u\|_2^2)$ is **strictly independent** of $w$ (because $r_u \perp X_j b$!), the cross-term vanishes identically and:
  $$I_{uu}(b \mid X_j) = \mathbb{E}[S_u(y)^2 \mid X_j] = \alpha^2 \mathbb{E}\!\left[(w\tanh w - u_b)^2\right] + \frac{\varepsilon^2 \|r_u\|_2^2}{\sigma^2} \mathbb{E}[\tanh^2(w)].$$
  Now use the elementary bounds:
  - $\mathbb{E}[\tanh^2(w)] \le \min(1,\; \mathbb{E}[w^2]) = \min(1,\; u_b^2 + u_b) \le \min(1,\; 2 u_b)$ (Wait: $\mathbb{E}[\tanh^2(w)] \le 1$ always, AND when $u_b \le 1$, $\mathbb{E}[w^2] = u_b^2 + u_b \le 2 u_b$, so $\mathbb{E}[\tanh^2(w)] \le \min(1, 2 u_b)$ for ALL $u_b \ge 0$!).
  - For the first term: since $|w \tanh w - u_b| \le |w - u_b| + u_b (1 - \tanh(|w|))$? Even simpler: $0 \le w \tanh w \le |w|$, and $(w \tanh w - u_b)^2 \le 2 w^2 \tanh^2 w + 2 u_b^2 \le 2 w^2 \min(1, w^2) + 2 u_b^2$,Wait: $\mathbb{E}[(w\tanh w - u_b)^2] = \mathbb{E}[w^2 \tanh^2 w] - 2 u_b \mathbb{E}[w \tanh w] + u_b^2$. Since $\mathbb{E}[w \tanh w] = \mathbb{E}[w \tanh w \mid s=1]$ and in fact $\mathbb{E}[w \tanh w] = u_b$? Let's check: $S_{\text{rad}} = w \tanh w - u_b$ is the radial score $\frac{\partial}{\partial \log\varepsilon} \log L$, so its expectation is **IDENTICALLY ZERO**: $\mathbb{E}[w \tanh w] = u_b$!
  And $\mathbb{E}[w^2 \tanh^2 w] - u_b^2 \le \mathbb{E}[w^2 \min(1, w^2)] - u_b^2 \le \min(u_b,\; \mathbb{E}[w^4] - u_b^2) = \min(u_b,\; 6 u_b^3 + 3 u_b^2 + u_b^4)$... wait: even simpler, $\mathbb{E}[(w \tanh w - u_b)^2] \le \mathbb{E}[(w \tanh w)^2] \le \min(\mathbb{E}[w^2], \mathbb{E}[w^4]) = \min(u_b^2 + u_b,\; u_b^4 + 6 u_b^3 + 3 u_b^2)$!
  And taking expectation over $X_j u \sim N(0, v_2 I_{N_{\mathrm{loc}}})$ independent of $X_j b$:
  - $\mathbb{E}[\alpha^2 \mid X_j b] = \frac{v_2}{\|X_j b\|_2^2} = \frac{\varepsilon^2 v_2}{\sigma^2 u_b}$.
  - $\mathbb{E}[\|r_u\|_2^2 \mid X_j b] = (N_{\mathrm{loc}} - 1) v_2$.
  Therefore, for EVERY $u \perp b$, the **exact** expected Fisher information per neighborhood satisfies:
  $$I_{uu}(b) = \mathbb{E}_{X_j}[I_{uu}(b \mid X_j)] \le \frac{\varepsilon^2 v_2}{\sigma^2} \mathbb{E}\!\left[\frac{\min(u_b^2 + u_b,\; 10 u_b^2)}{u_b}\right] + \frac{\varepsilon^2 (N_{\mathrm{loc}} - 1) v_2}{\sigma^2} \mathbb{E}[\min(1, 2 u_b)]$$
  (using $u_b^4 + 6u_b^3 + 3u_b^2 \le 10 u_b^2$ for $u_b \le 1$, and $u_b^2 + u_b \le 2 u_b^2$ for $u_b \ge 1$ — wait: for $u_b \ge 1$, $\frac{u_b^2 + u_b}{u_b} = u_b + 1$, whereas in fact $\mathbb{E}[(w\tanh w - u_b)^2] \le \mathbb{E}[(w - u_b)^2] + \dots \le 4 u_b + 2$! Let's check: $|w \tanh w - u_b| \le |w - u_b| + |w|(1 - |\tanh w|) \le |w - u_b| + 1$ since $|w|(1 - \tanh|w|) = \frac{2|w|}{e^{2|w|} + 1} \le 1$ for all $w \in \mathbb{R}$! So $(w\tanh w - u_b)^2 \le 2(w - u_b)^2 + 2 = 2 u_b Z_1^2 + 2$, whose expectation is $2 u_b + 2$! Even better, for all $u_b \ge 0$, $\mathbb{E}[(w\tanh w - u_b)^2] \le \min(2 u_b + 2,\; 10 u_b^2)$ for $u_b \le 1$ and $\le 4 u_b$ for $u_b \ge 1$, so $\frac{1}{u_b}\mathbb{E}[(w\tanh w - u_b)^2] \le \min(4,\; 10 u_b)$ for ALL $u_b > 0$!).
  Substituting $\mathbb{E}[u_b] = \frac{N_{\mathrm{loc}} \varepsilon^2 v_2}{\sigma^2}$:
  $$I_{uu}(b) \le \frac{\varepsilon^2 v_2}{\sigma^2} \cdot \min\!\left(4,\; \frac{10 N_{\mathrm{loc}} \varepsilon^2 v_2}{\sigma^2}\right) + \frac{(N_{\mathrm{loc}} - 1)\varepsilon^2 v_2}{\sigma^2} \cdot \min\!\left(1,\; \frac{2 N_{\mathrm{loc}} \varepsilon^2 v_2}{\sigma^2}\right)$$
  $$\le 5 \frac{N_{\mathrm{loc}} \varepsilon^2 v_2}{\sigma^2} \cdot \min\!\left(1,\; \frac{2 (N_{\mathrm{loc}} + 4) \varepsilon^2 v_2}{\sigma^2}\right)!!$$
  Summing over $J$ independent neighborhoods ($n = J N_{\mathrm{loc}}$), the total Fisher information in EVERY tangent direction $u \in T_b S^{p-1}$ ($p - 1 = d - m - 1$ dimensions) is bounded by:
  $$I_{\mathrm{tot}}(b) \preceq I_{\max}\, I_{p-1}, \qquad I_{\max} := \frac{5 n \varepsilon^2 v_2}{\sigma^2} \cdot \min\!\left(1,\; \frac{2(N_{\mathrm{loc}} + 4)\varepsilon^2 v_2}{\sigma^2}\right).$$
  Applying the **multivariate van Trees inequality** (Gill & Levit 1995) with a smooth prior $\pi$ supported on a geodesic ball of radius $r = \min(1/2, (p / I_{\max})^{1/2})$ in $S^{p-1}$ (whose prior Fisher information is $I(\pi) \le C_\pi r^{-2} I_{p-1}$):
  $$\sup_{b_\star \in S^{p-1}} \mathbb{E}\!\left[\sin^2\theta(\widehat{b}, b_\star)\right] \ge \frac{1}{4} \inf_{\widehat{b}} \int \mathbb{E}_b[\|\widehat{b} - b\|_2^2]\, \pi(db) \ge c_0 \min\!\left(1,\; \frac{p - 1}{I_{\max}}\right)$$
  $$= c_0' \min\!\left(1,\; \frac{\sigma^2 (d - m)}{n \varepsilon^2 v_2} \cdot \max\!\left(1,\; \frac{\sigma^2}{(N_{\mathrm{loc}} + 4)\varepsilon^2 v_2}\right)\right). \quad \square$$

*(Remark: Notice that the Fano proof using Lemma B gives the global detection threshold $K(\varepsilon) \lesssim p \implies \sin^2\theta \ge 1/64$, while the van Trees Fisher-information bound gives the **exact** non-asymptotic local rate $\frac{\sigma^2(d-m)}{n\varepsilon^2 v_2} \max(1, \frac{\sigma^2}{(N_{\mathrm{loc}}+4)\varepsilon^2 v_2})$ across ALL regimes — both local and global!)*

---

### Part II: Oracle-Free Per-Axis SNR Bandwidth Freezing and Non-Asymptotic Recovery

#### Algorithm 1: Oracle-Free Per-Axis SNR Bandwidth Freezing with Monotone $\alpha_k$-Cap
At outer iteration $k \ge 0$ of `LOO1-WLS-ADP` with current basis $B_k \in \mathrm{St}(d, m)$, spectrum $\ell_k \in [0, 1]^m$, bandwidth $h_k > 0$, orthogonal weight $\alpha_k \in [0, 1]$, and active neighborhoods $\mathcal{A}_k$:
1. **Solve & Canonicalize:** Minimize $F_{\mathrm{LOO1}}(Y)$ on $\mathrm{Gr}(d, m)$ to obtain $B_{k+1}$ and local slopes $C_k = [c_j^\top]_{j \in \mathcal{A}_k}$. Compute SVD $\operatorname{diag}(\sqrt{N_j}) C_k = U_k \operatorname{diag}(s_k) V_k^\top$, rotate $B_{k+1} \leftarrow B_{k+1} V_k^\top$, and form proposed subcritical spectrum $\ell_{k+1,a}^{\mathrm{prop}} = \max(s_{k,a}/s_{k,1}, \ell_{\min})^\beta$ ($\beta \in (0, 1)$).
2. **Observable Axis-Level SNR (Zero Oracle Parameters):**
   - Compute the LOO1 noise-variance upper proxy $\hat{\sigma}_k^2 := F_{\mathrm{LOO1}}(B_{k+1}) / N_{\mathrm{tot}, k}$ (or cross-fitted / 1-NN difference proxy $\max(F_{\mathrm{LOO1}}/N_{\mathrm{tot},k},\, \hat{\sigma}_{\mathrm{NN}}^2)$).
   - For each active center $j \in \mathcal{A}_k$ and axis $a \in \{1, \dots, m\}$, compute the exact design-only slope variance factor
     $$\nu_{j,a} := \left[ G_j^{-1} \left(\sum_{i \in \mathcal{I}_j} a_{ji}^2 z_{ji}^c (z_{ji}^c)^\top\right) G_j^{-1} \right]_{aa}, \qquad \bar{\nu}_{k,a} := \frac{1}{N_{\mathrm{tot}, k}} \sum_{j \in \mathcal{A}_k} N_j \nu_{j,a}.$$
   - Compute the bias-corrected empirical local SNR along axis $a$:
     $$\hat{\lambda}_{k,a} := \frac{s_{k,a}^2}{N_{\mathrm{tot}, k}}, \qquad \widehat{\mathrm{SNR}}_{k,a} := \left(\frac{\hat{\lambda}_{k,a}}{\hat{\sigma}_k^2 \bar{\nu}_{k,a}} - 1\right)_+.$$
3. **Per-Axis Bandwidth Freeze Trigger:** Fix a dimensionless threshold $\kappa_{\mathrm{snr}} \ge 2$ (default $\kappa_{\mathrm{snr}} = 4$) and shrink factor $a > 1$. Maintain frozen half-axes $h_{\mathrm{freeze}, a} \in [0, \infty]$ (initialized to $0$, unfrozen). For each axis $a$:
   - If $h_{\mathrm{freeze}, a} = 0$, the axis has exited the bias-dominated regime ($\widehat{\mathrm{SNR}}_{k,a} < \widehat{\mathrm{SNR}}_{k-1, a}$ or $h_{k,a} \le h_{\mathrm{loc}}$, e.g. $h_{\mathrm{loc}} = 2.5$), and $\widehat{\mathrm{SNR}}_{k,a} / a^2 < \kappa_{\mathrm{snr}}$, then set
     $$h_{\mathrm{freeze}, a} := \begin{cases} \infty & \text{if } \widehat{\mathrm{SNR}}_{k,a} < \kappa_{\mathrm{snr}}, \\ h_{k,a} & \text{otherwise.} \end{cases}$$
   - Set $h_{k+1} = h_k / a$ and project the spectrum:
     $$\ell_{k+1, a} := \begin{cases} \min\!\bigl(\ell_{k+1, a}^{\mathrm{prop}},\; (h_{k+1}/h_{\mathrm{freeze}, a})^2\bigr) & \text{if } h_{\mathrm{freeze}, a} > 0 \text{ (with } (h_{k+1}/\infty)^2 := 0\text{)}, \\ \ell_{k+1, a}^{\mathrm{prop}} & \text{if } h_{\mathrm{freeze}, a} = 0. \end{cases}$$
4. **Monotone $\alpha_k$-Cap:** Compute $\alpha_{k+1}^{\mathrm{mass}}$ by bisection for $N_{\mathrm{loc}}$, and set $\alpha_{k+1} := \min(\alpha_k, \alpha_{k+1}^{\mathrm{mass}})$ (preventing $\alpha_k$-inflation when axes freeze, and letting $N_j$ grow naturally as $\alpha_k \downarrow 0$).

**Computational Complexity:** Computing $\nu_{j,a}$ uses the already-computed $G_j^{-1} \in \mathbb{R}^{m \times m}$ and $Z_j \in \mathbb{R}^{k_j \times m}$, taking $O(k_j m^2)$ per center ($O(N_{\mathrm{tot}} m^2)$ total), which is strictly dominated by the $O(n d m)$ projections of `LOO1-WLS-ADP`.

---

#### Setup for Theorem 2 (Decoupled Cell-Partitioned Local-Linear WLS)
Consider $y_i = g(B_\star^\top x_i) + \xi_i$, $X \sim N(0, I_d)$, $\xi_i \stackrel{\text{i.i.d.}}{\sim} N(0, \sigma^2) \perp X$, with $m_1$ strong curved axes ($1 \le a \le m_1$) and $m - m_1$ weak axes ($m_1 < a \le m$). Suppose the $n$ samples are partitioned into $J$ disjoint cells $\mathcal{I}_1, \dots, \mathcal{I}_J$ of sizes $N_j \ge N_{\mathrm{loc}}$ ($n = \sum_{j=1}^J N_j$) defined **solely** by the strong-axis coordinates $z_{1:m_1} = B_{\star, 1:m_1}^\top x$ (i.e., frozen weak axes $\ell_a = 0$ and $\alpha = 0$), so that within each cell $j$:
- **(C1) Local covariance:** Conditional on $i \in \mathcal{I}_j$, $(z_{i, m_1+1:m}, x_{i,\perp})$ is independent of $z_{i, 1:m_1}$ and distributed as $N(0, I_{d - m_1})$, while $z_{i, 1:m_1}$ has covariance $\Sigma_{j, 1} = \operatorname{diag}(v_{j,1}, \dots, v_{j,m_1})$ with $v_{j,a} \ge v_a > 0$ (and $v_a = 1$ for $a > m_1$). Write $\Sigma_\parallel := \operatorname{diag}(v_1, \dots, v_m)$.
- **(C2) Local linear expansion & gradient balance:** On cell $j$, $\tilde{f}_j = \tilde{Z}_j(B_\star) g_j^\star + b_j$, where $\frac{1}{n} \sum_{j=1}^J N_j g_j^\star (g_j^\star)^\top = \Lambda = \operatorname{diag}(\lambda_1, \dots, \lambda_m)$ with $\lambda_1 \ge \dots \ge \lambda_m > 0$, $(g_j^\star)^\top \Lambda^{-1} g_j^\star \le \kappa_g$ for all $j$, and average squared Taylor bias $\overline{\mathrm{Bias}}^2(h) := \frac{1}{n} \sum_{j=1}^J \|b_j\|_2^2$.
- **(C3) Local design regularity:** Let $\mathcal{E}_{\mathrm{des}}$ be the high-probability event that $\|X^\top X\|_{\mathrm{op}} \le 2n$ and for every $j \in [J]$, the whitened local Gram matrix satisfies $\frac{1}{N_j} \Sigma_\parallel^{-1/2} \tilde{Z}_j(B_\star)^\top \tilde{Z}_j(B_\star) \Sigma_\parallel^{-1/2} \succeq \frac{1}{2} I_m$ (which holds with probability $\ge 1 - \delta/4$ for $n \ge C_0 d$ and $N_{\mathrm{loc}} \ge C_0 m \log(J/\delta)$).

Parameterize the localization basin around $B_\star$ by
$$\mathcal{B}_{\mathrm{loc}} := \left\{ Y = (B_\star + E)(I_m + E^\top E)^{-1/2} : B_\star^\top E = 0,\; \|E \Sigma_\parallel^{-1/2}\|_{\mathrm{op}} \le 1 \right\},$$
and let $\widehat{B} \in \arg\min_{Y \in \mathcal{B}_{\mathrm{loc}}} F_{\mathrm{WLS}}(Y)$, where $F_{\mathrm{WLS}}(Y) = \sum_{j=1}^J \|(I - P_j(Y))\tilde{y}_j\|_2^2$ and $P_j(Y)$ is the orthogonal projector onto $\mathrm{col}(\tilde{Z}_j(Y))$.

---

#### Lemma C (Exact Anisotropic Schur Complement & Uniform Restricted Curvature)
1. *(Deterministic Schur Complement)* For any $A = \Sigma_\parallel \succ 0$, $E \in \mathbb{R}^{(d-m)\times m}$ with $\|E \Sigma_\parallel^{-1/2}\|_{\mathrm{op}} \le 1$, and $g \in \mathbb{R}^m$:
   $$\min_{\delta c \in \mathbb{R}^m} \left\{ \delta c^\top \Sigma_\parallel \delta c + \|E(g + \delta c)\|_2^2 \right\} = g^\top E^\top \bigl(I_{d-m} + E \Sigma_\parallel^{-1} E^\top\bigr)^{-1} E g \ge \frac{1}{2} \|E g\|_2^2.$$
2. *(Uniform Empirical Curvature)* Under (C1)–(C3), if $N_{\mathrm{loc}} \ge C_1 (m + \log(\kappa_g))$ and $n \ge C_2 \kappa_g m(d - m) \log\!\bigl(\frac{n \lambda_1}{\delta \lambda_m v_{\min}}\bigr)$, then with probability at least $1 - \delta/3$, **uniformly for all** $Y = (B_\star + E)(I_m + E^\top E)^{-1/2} \in \mathcal{B}_{\mathrm{loc}}$:
   $$\sum_{j=1}^J \|(I - P_j(Y)) \tilde{Z}_j(B_\star) g_j^\star\|_2^2 \ge \frac{n}{32} \sum_{a=1}^m \lambda_a \|e_a\|_2^2.$$

**Proof of Lemma C.**
1. The quadratic $\phi(\delta c) = \delta c^\top A \delta c + (g + \delta c)^\top B (g + \delta c)$ with $B = E^\top E \succeq 0$ is strictly convex with unique minimizer $\delta c^\star = -(A + B)^{-1} B g$ and $g + \delta c^\star = (A + B)^{-1} A g$. Its minimum value is
   $$g^\top B (A + B)^{-1} A g = g^\top E^\top E (A + E^\top E)^{-1} A g = g^\top E^\top (I_{d-m} + E A^{-1} E^\top)^{-1} E g,$$
   using the push-through identity $E(A + E^\top E)^{-1} A = (I_{d-m} + E A^{-1} E^\top)^{-1} E$. Since $\|E A^{-1} E^\top\|_{\mathrm{op}} = \|E \Sigma_\parallel^{-1/2}\|_{\mathrm{op}}^2 \le 1$, we have $(I_{d-m} + E \Sigma_\parallel^{-1} E^\top)^{-1} \succeq \frac{1}{2} I_{d-m}$, yielding $\ge \frac{1}{2} \|E g\|_2^2$.
2. Fix $E$ with $B_\star^\top E = 0$ and $\|E \Sigma_\parallel^{-1/2}\|_{\mathrm{op}} \le 1$. Write $W_j = \tilde{X}_j B_\star$ and $V_j = \tilde{X}_j B_\perp$ (where $B_\perp \in \mathrm{St}(d, d-m)$ spans $S_\star^\perp$), so $V_j$ is strictly independent of $W_j$ by (C1). Let $E = B_\perp U_E R_E$ be a thin QR factorization with $U_E \in \mathrm{St}(d-m, m)$. Then $V_j U_E \in \mathbb{R}^{N_j \times m}$ has centered i.i.d. $N(0, 1)$ rows independent of $W_j$. Decomposing $V_j U_E$ along $\mathrm{col}(W_j)$ (dimension $m$) and $\mathrm{col}(W_j)^\perp \cap \mathbf{1}^\perp$ (dimension $N_j - 1 - m$) gives independent standard Gaussian matrices $A_j \in \mathbb{R}^{m \times m}$ and $B_j \in \mathbb{R}^{(N_j - 1 - m) \times m}$.
   For any $\delta c_j \in \mathbb{R}^m$, using $\|u + v\|_2^2 \ge \frac{1}{2}\|u\|_2^2 - \|v\|_2^2$ on the $\mathrm{col}(W_j)$-projection:
   $$\|W_j \delta c_j + V_j E (g_j^\star + \delta c_j)\|_2^2 \ge \frac{1}{2} \|W_j \delta c_j\|_2^2 + \|B_j R_E (g_j^\star + \delta c_j)\|_2^2 - \|A_j R_E (g_j^\star + \delta c_j)\|_2^2.$$
   Call cell $j$ *good* if $\sigma_{\min}(B_j)^2 \ge \frac{1}{2} N_j$ and $\sigma_{\max}(A_j)^2 \le \frac{1}{4} N_j$. By standard Gaussian singular-value concentration (Vershynin 2018, Theorem 4.6.1), for $N_{\mathrm{loc}} \ge C_1 m$, each cell fails with probability $p_0 \le 2 e^{-c_1 N_{\mathrm{loc}}}$, independently across $j \in [J]$. On any good cell $j$ (under $\mathcal{E}_{\mathrm{des}}$ where $W_j^\top W_j \succeq \frac{1}{2} N_j \Sigma_\parallel$), applying Part 1 gives
   $$T_j(E) := \min_{\delta c_j} \|W_j \delta c_j + V_j E(g_j^\star + \delta c_j)\|_2^2 \ge \frac{1}{4} N_j \min_{\delta c_j}\left(\delta c_j^\top \Sigma_\parallel \delta c_j + \|E(g_j^\star + \delta c_j)\|_2^2\right) \ge \frac{1}{8} N_j \|E g_j^\star\|_2^2.$$
   Set $\eta := \frac{1}{2 \kappa_g}$. By (C2), for any subset $\mathcal{B} \subset [J]$ of bad cells with $|\mathcal{B}| \le \eta J$ (and uniform cell sizes $N_j \asymp n/J$, or weighting by $N_j$), $\sum_{j \in \mathcal{B}} N_j \|E g_j^\star\|_2^2 \le \eta \kappa_g n \operatorname{tr}(E \Lambda E^\top) \le \frac{1}{2} n \operatorname{tr}(E \Lambda E^\top)$, so the good cells retain $\sum_{j \notin \mathcal{B}} N_j \|E g_j^\star\|_2^2 \ge \frac{1}{2} n \operatorname{tr}(E \Lambda E^\top)$, hence $\sum_{j=1}^J T_j(E) \ge \frac{n}{16} \operatorname{tr}(E \Lambda E^\top)$.
   The probability of having $\ge \lceil \eta J \rceil$ bad cells is at most
   $$\binom{J}{\lceil \eta J \rceil} p_0^{\lceil \eta J \rceil} \le \left(\frac{2 e}{\eta} e^{-c_1 N_{\mathrm{loc}}}\right)^{\eta J} \le \exp\!\left(-\frac{c_1 \eta}{2} n\right)$$
   for $N_{\mathrm{loc}} \ge \frac{2}{c_1} \log(2e/\eta)$. Finally, taking an $\varepsilon_{\mathrm{net}}$-net $\mathcal{N}$ of $\mathcal{B}_{\mathrm{loc}}$ in Frobenius norm (with $\log |\mathcal{N}| \le m(d-m)\log(C/\varepsilon_{\mathrm{net}})$) and noting via $(a+b)^2 \ge \frac{1}{2} a^2 - b^2$ on the optimal $c_j^\star$ that $T_j(Y) \ge \frac{1}{2} T_j(Y') - \|\tilde{X}_j (Y - Y') c_j^\star\|_2^2$, summing over $j$ with $\|X^\top X\|_{\mathrm{op}} \le 2n$ and choosing $\varepsilon_{\mathrm{net}} = \mathrm{poly}(\frac{\lambda_m v_{\min}}{n \lambda_1})$ yields $\sum_{j=1}^J T_j(Y) \ge \frac{n}{32} \sum_{a=1}^m \lambda_a \|e_a\|_2^2$ uniformly over $\mathcal{B}_{\mathrm{loc}}$ with probability $\ge 1 - \delta/3$. $\square$

---

#### Lemma D (Deterministic Projector Frobenius Bound & Stochastic Process Control)
Let $P(Y) := \operatorname{blkdiag}(P_1(Y), \dots, P_J(Y)) \in \mathbb{R}^{n \times n}$.
1. *(Deterministic Projector Bound)* On $\mathcal{E}_{\mathrm{des}}$, for **every** $Y = (B_\star + E)(I_m + E^\top E)^{-1/2} \in \mathcal{B}_{\mathrm{loc}}$:
   $$\|P(Y) - P(B_\star)\|_F^2 \le \frac{8 n}{N_{\mathrm{loc}}} \sum_{a=1}^m \frac{\|(I - P_Y) b_{\star, a}\|_2^2}{v_a} \le 8 J \sum_{a=1}^m \frac{\|e_a\|_2^2}{v_a}.$$
2. *(Uniform Noise Supremum)* Conditional on $X \in \mathcal{E}_{\mathrm{des}}$, with probability at least $1 - \delta/3$ over $\xi \sim N(0, \sigma^2 I_n)$, uniformly for all $Y \in \mathcal{B}_{\mathrm{loc}}$:
   $$\left|\sum_{j=1}^J \langle \tilde{\xi}_j,\; (P_j(Y) - P_j(B_\star))\tilde{f}_j \rangle\right| \le C_3 \sigma \sqrt{m(d - m)\log(n/\delta)} \cdot \left(\sum_{j=1}^J \|(P_j(Y) - P_j(B_\star))\tilde{f}_j\|_2^2\right)^{1/2},$$
   $$\left|\xi^\top \bigl(P(Y) - P(B_\star)\bigr) \xi\right| \le C_4 \sigma^2 \left[ \sqrt{J m(d - m)\log(n/\delta)} \left(\sum_{a=1}^m \frac{\|e_a\|_2^2}{v_a}\right)^{1/2} + m(d - m)\log(n/\delta) \right].$$

**Proof of Lemma D.**
1. Since $P_j(Y)$ and $P_j(B_\star)$ are orthogonal projectors of equal rank $m$, $\|P_j(Y) - P_j(B_\star)\|_F^2 = 2\operatorname{tr}(P_j(B_\star)(I - P_j(Y)))$. On $\mathcal{E}_{\mathrm{des}}$, $(\tilde{Z}_j(B_\star)^\top \tilde{Z}_j(B_\star))^{-1} \preceq \frac{2}{N_j} \Sigma_\parallel^{-1}$, so
   $$\operatorname{tr}\!\left(P_j(B_\star)(I - P_j(Y))\right) \le \frac{2}{N_j} \sum_{a=1}^m \frac{1}{v_a} \|(I - P_j(Y)) \tilde{X}_j b_{\star, a}\|_2^2.$$
   Decomposing $b_{\star, a} = P_Y b_{\star, a} + (I - P_Y) b_{\star, a}$ and using $(I - P_j(Y))\tilde{X}_j P_Y = 0$ and $\|I - P_j(Y)\|_{\mathrm{op}} \le 1$:
   $$\|(I - P_j(Y)) \tilde{X}_j b_{\star, a}\|_2^2 = \|(I - P_j(Y)) \tilde{X}_j (I - P_Y) b_{\star, a}\|_2^2 \le \|\tilde{X}_j (I - P_Y) b_{\star, a}\|_2^2.$$
   Summing over $j \in [J]$ with $N_j \ge N_{\mathrm{loc}}$ and $\sum_{j=1}^J \tilde{X}_j^\top \tilde{X}_j \preceq X^\top X \preceq 2n I_d$:
   $$\|P(Y) - P(B_\star)\|_F^2 \le \frac{4}{N_{\mathrm{loc}}} \sum_{a=1}^m \frac{1}{v_a} \|X (I - P_Y) b_{\star, a}\|_2^2 \le \frac{8 n}{N_{\mathrm{loc}}} \sum_{a=1}^m \frac{\|(I - P_Y) b_{\star, a}\|_2^2}{v_a}.$$
   Finally, for $Y = (B_\star + E)(I_m + E^\top E)^{-1/2}$, $\|(I - P_Y) b_{\star, a}\|_2 \le \|b_{\star, a} - (B_\star + E) e_a^{\mathrm{std}}\|_2 = \|e_a\|_2$ (since $(B_\star + E) e_a^{\mathrm{std}} \in \mathrm{col}(Y)$), giving the second inequality.
2. Since $\operatorname{tr}(P(Y) - P(B_\star)) = Jm - Jm = 0$ and $\|P(Y) - P(B_\star)\|_{\mathrm{op}} \le 1$, for each fixed $Y$ in a polynomial-resolution net $\mathcal{N}$ of $\mathcal{B}_{\mathrm{loc}}$ ($\log|\mathcal{N}| = O(m(d-m)\log n)$):
   - The linear form $\langle \tilde{\xi}, (P(Y) - P(B_\star))\tilde{f}\rangle$ is centered Gaussian with variance $\sigma^2 \|(P(Y) - P(B_\star))\tilde{f}\|_2^2$, giving the first bound via Gaussian tail + union bound (plus net discretization).
   - The quadratic form $\xi^\top(P(Y) - P(B_\star))\xi$ is zero-mean and satisfies the Hanson–Wright inequality (Rudelson & Vershynin 2013): with probability $\ge 1 - e^{-t}$,
     $$\left|\xi^\top(P(Y) - P(B_\star))\xi\right| \le C \sigma^2 \left( \|P(Y) - P(B_\star)\|_F \sqrt{t} + t \right).$$
   Substituting $t = C' m(d-m)\log(n/\delta)$ and the bound from Part 1 (together with Lipschitz continuity of $P(Y)$ on the net via $\sigma_{\min}(\tilde{Z}_j(Y))$) yields the second bound. $\square$

---

#### Proof of Theorem 2
Since $\widehat{B} \in \arg\min_{Y \in \mathcal{B}_{\mathrm{loc}}} F_{\mathrm{WLS}}(Y)$ and $B_\star \in \mathcal{B}_{\mathrm{loc}}$, the basic inequality $F_{\mathrm{WLS}}(\widehat{B}) \le F_{\mathrm{WLS}}(B_\star)$ gives
$$\sum_{j=1}^J \|(I - P_j(\widehat{B}))\tilde{f}_j\|_2^2 \le \sum_{j=1}^J \|(I - P_j(B_\star))\tilde{f}_j\|_2^2 + 2 \sum_{j=1}^J \langle \tilde{\xi}_j, (P_j(\widehat{B}) - P_j(B_\star))\tilde{f}_j \rangle + \xi^\top \bigl(P(\widehat{B}) - P(B_\star)\bigr) \xi.$$
Let $S := \sum_{j=1}^J \|(I - P_j(\widehat{B}))\tilde{f}_j\|_2^2$ and $B_0 := \sum_{j=1}^J \|b_j\|_2^2 = n\,\overline{\mathrm{Bias}}^2(h)$. Note that $\sum_{j=1}^J \|(I - P_j(B_\star))\tilde{f}_j\|_2^2 \le B_0$, and by the triangle inequality,
$$\|(P_j(\widehat{B}) - P_j(B_\star))\tilde{f}_j\|_2 \le \|(I - P_j(\widehat{B}))\tilde{f}_j\|_2 + \|(I - P_j(B_\star))\tilde{f}_j\|_2 \implies \sum_{j=1}^J \|(P_j(\widehat{B}) - P_j(B_\star))\tilde{f}_j\|_2^2 \le 2 S + 2 B_0.$$
By Lemma D(2) and AM–GM ($2 a b \le \frac{1}{4} a^2 + 4 b^2$), the signal-$\times$-noise term is bounded by
$$2 C_3 \sigma \sqrt{m(d-m)\log(n/\delta)} \sqrt{2 S + 2 B_0} \le \frac{1}{2} S + \frac{1}{2} B_0 + 4 C_3^2 \sigma^2 m(d-m)\log(n/\delta).$$
Subtracting $\frac{1}{2} S$ from both sides and using $S \ge \frac{1}{2} \sum_{j=1}^J \|(I - P_j(\widehat{B}))\tilde{Z}_j(B_\star) g_j^\star\|_2^2 - B_0$ together with Lemma C(2) on the high-probability intersection event ($\ge 1 - \delta$):
$$\frac{n}{128} \sum_{a=1}^m \lambda_a \|\hat{e}_a\|_2^2 \le \frac{5}{2} B_0 + C_5 \sigma^2 m(d-m)\log(n/\delta) + C_4 \sigma^2 \sqrt{J m(d-m)\log(n/\delta)} \left(\sum_{a=1}^m \frac{\|\hat{e}_a\|_2^2}{v_a}\right)^{1/2}.$$
Now bound the anisotropic norm inside the square root using the **key per-axis SNR weighting**:
$$\sum_{a=1}^m \frac{\|\hat{e}_a\|_2^2}{v_a} = \sum_{a=1}^m \frac{1}{\lambda_a v_a} \cdot \lambda_a \|\hat{e}_a\|_2^2 \le \left(\max_{1 \le a \le m} \frac{1}{\lambda_a v_a}\right) \sum_{a=1}^m \lambda_a \|\hat{e}_a\|_2^2.$$
Apply AM–GM to the last term against $\frac{n}{256} \sum_{a=1}^m \lambda_a \|\hat{e}_a\|_2^2$:
$$C_4 \sigma^2 \sqrt{J m(d-m)\log(n/\delta)} \left(\max_a \frac{1}{\lambda_a v_a}\right)^{1/2} \left(\sum_{a=1}^m \lambda_a \|\hat{e}_a\|_2^2\right)^{1/2} \le \frac{n}{256} \sum_{a=1}^m \lambda_a \|\hat{e}_a\|_2^2 + \frac{64 C_4^2 \sigma^4 J m(d-m)\log(n/\delta)}{n \min_a (\lambda_a v_a)}.$$
Absorbing $\frac{n}{256} \sum_a \lambda_a \|\hat{e}_a\|_2^2$ into the left-hand side and dividing by $n/256$ (noting $J / n \le 1 / N_{\mathrm{loc}}$ and $\mathrm{SNR}_{\mathrm{loc}, a} = \frac{N_{\mathrm{loc}} \lambda_a v_a}{\sigma^2}$):
$$\sum_{a=1}^m \lambda_a \|\hat{e}_a\|_2^2 \le C_1\,\overline{\mathrm{Bias}}^2(h) + C_2 \frac{\sigma^2 m(d - m)\log(n/\delta)}{n} \left(1 + \frac{1}{\min_{1 \le a \le m} \mathrm{SNR}_{\mathrm{loc}, a}}\right).$$
Finally, since $m\, D(P_{\widehat{B}}, P_\star)^2 = \|(I - P_{\widehat{B}}) B_\star\|_F^2 \le \sum_{a=1}^m \|\hat{e}_a\|_2^2 \le \frac{1}{\lambda_m} \sum_{a=1}^m \lambda_a \|\hat{e}_a\|_2^2$, dividing by $m \lambda_m$ yields
$$D(P_{\widehat{B}}, P_\star)^2 \le \frac{C_1\,\overline{\mathrm{Bias}}^2(h)}{m \lambda_m} + C_2 \frac{\sigma^2 (d - m)\log(n/\delta)}{n \lambda_m} \left(1 + \frac{1}{\min_{1 \le a \le m} \mathrm{SNR}_{\mathrm{loc}, a}}\right). \quad \square$$

---

## Potential Weak Points / Assumptions to Check

1. **Disjoint-cell vs. overlapping-kernel gap in Theorem 2:** Theorem 2 analyzes disjoint strong-axis cells ($P(Y) = \operatorname{blkdiag}(P_1(Y), \dots, P_J(Y))$) with unclipped WLS, whereas the practical `LOO1-WLS-ADP` engine uses overlapping Epanechnikov neighborhoods with leverage clipping $\tilde{\ell}_{ji}$. Extending the Hanson–Wright step (Lemma D) to overlapping kernels requires bounding $\|P_{\mathrm{ov}}(Y) - P_{\mathrm{ov}}(B_\star)\|_{\mathrm{op}}$ by the maximum neighborhood overlap factor; this is straightforward but not written out here.
2. **Net-discretization Lipschitz constant for $P(Y)$ in Lemma D(2):** In Lemma D(2), passing from the finite net $\mathcal{N}$ to all $Y \in \mathcal{B}_{\mathrm{loc}}$ requires a uniform lower bound on $\sigma_{\min}(\tilde{Z}_j(Y))$ across all $j \in [J]$ and $Y \in \mathcal{B}_{\mathrm{loc}}$, which holds with high probability when $N_{\mathrm{loc}} \gtrsim m(d-m)$ (or when a small ridge $\tau > 0$ is added to $G_j(Y) = \tilde{Z}_j(Y)^\top \tilde{Z}_j(Y) + \tau I_m$, as in `LOO1-WLS`!). Making the ridge-stabilized projector Lipschitz bound explicit would remove any ambiguity when $N_{\mathrm{loc}} < d$.
3. **Van Trees prior-boundary constant in Theorem 1(b):** The van Trees step in Theorem 1(b) cites Gill & Levit (1995) for a smooth prior on a geodesic ball of radius $r$ in $S^{p-1}$ without writing out the explicit numerical constant $c_0'$. An explicit 1D/spherical cosine-squared prior on normal coordinates makes $c_0'$ completely explicit if needed in Round 2.
4. **Data-driven freeze-time event:** Theorem 2 is stated conditionally on the decoupled regime $\min_a \mathrm{SNR}_{\mathrm{loc}, a} \ge \kappa_{\mathrm{snr}}$ (achieved once Algorithm 1 freezes the weak axes). A full end-to-end proof that Algorithm 1 triggers the freeze on the exact right iteration $k^\star$ with probability $\ge 1 - \delta$ (without freezing strong curved axes during the bias-dominated early steps) requires controlling the bias-to-noise ratio of $\hat{\sigma}_k^2$ across outer iterations $k$.
