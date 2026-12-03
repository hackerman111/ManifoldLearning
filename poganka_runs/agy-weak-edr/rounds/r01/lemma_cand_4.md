# Candidate Lemma 4: Exact Gaussian-Kernel Moments, Mass–Volume Coupling, and Coupled Single-Kernel Bias–SNR Barrier

## Assumptions and Notation

Let $X \sim N(0, I_d)$ ($d \ge 2$) with density $\phi_d(x)$, $B_\star = [b_{\star,1}, b_{\star,2}] \in \mathrm{St}(d, 2)$, $z_a = b_{\star,a}^\top X$ ($a \in \{1, 2\}$), and consider the 2-index Gaussian model
$$
y = g_1(z_1) + \varepsilon z_2 + \xi, \qquad g_1(z_1) = \frac{\gamma}{2}(z_1^2 - 1), \qquad \xi \sim N(0, \sigma^2) \text{ independent of } X,
$$
with $\gamma > 0$, $\varepsilon > 0$, $\sigma > 0$. Consider the aligned precision matrix
$$
A = h_1^{-2} b_{\star,1} b_{\star,1}^\top + h_2^{-2} b_{\star,2} b_{\star,2}^\top + h_\perp^{-2}(I_d - B_\star B_\star^\top)
$$
with $h_1, h_2 \in (0, \infty)$ and $h_\perp \in (0, \infty]$ (interpreting $\infty^{-2} = 0$ and $\frac{\infty^2}{2 + \infty^2} = \frac{\infty^2}{1 + \infty^2} = 1$), and Gaussian kernel $w(x, c) := \exp\!\bigl(-\frac{1}{2}(x - c)^\top A (x - c)\bigr)$. For any fixed center $c \in \mathbb{R}^d$, define the tilted probability measure $d\mathbb{P}_c(x) \propto w(x, c)\,\phi_d(x)\, dx$, write $c_a := b_{\star,a}^\top c$, $\mu_a(c) := \mathbb{E}_{\mathbb{P}_c}[z_a]$, and let $c^{\mathrm{pop}}(c) \in \mathbb{R}^2$ be the slope vector minimizing $\mathbb{E}_{\mathbb{P}_c}\!\bigl[(g_1(z_1) + \varepsilon z_2 - \alpha_0 - \sum_{a=1}^2 c_a (z_a - \mu_a(c)))^2\bigr]$ over $(\alpha_0, c_1, c_2) \in \mathbb{R}^3$.

---

## Statement

1. **Exact Tilted Posterior Moments:**
   For every fixed $c \in \mathbb{R}^d$, $\mathbb{P}_c = N(\mu(c), \Sigma(A))$, where
   $$
   \Sigma(A) = (I_d + A)^{-1} = v_1 b_{\star,1} b_{\star,1}^\top + v_2 b_{\star,2} b_{\star,2}^\top + v_\perp (I_d - B_\star B_\star^\top),
   \qquad v_q := \frac{h_q^2}{1 + h_q^2} \in (0, 1] \quad (q \in \{1, 2, \perp\}),
   $$
   and $\mu(c) = (I_d + A)^{-1} A c$, so $\mu_a(c) = b_{\star,a}^\top \mu(c) = (1 - v_a) c_a$ for $a \in \{1, 2\}$.

2. **Exact Population Local-Linear Slope and Nonlinear Bias:**
   Under $\mathbb{P}_c$, the population local-linear regression of $y$ on $(1, z_1 - \mu_1(c), z_2 - \mu_2(c))$ has exact slope $c^{\mathrm{pop}}(c) = \bigl(\gamma(1 - v_1)c_1,\; \varepsilon\bigr)^\top$ and exact center-independent squared nonlinear bias
   $$
   \mathrm{Bias}_1^2(h_1) := \mathbb{E}_{\mathbb{P}_c}\!\left[\bigl(g_1(z_1) - \mathbb{E}_{\mathbb{P}_c}[g_1(z_1)] - c_1^{\mathrm{pop}}(c)(z_1 - \mu_1(c))\bigr)^2\right] = \frac{\gamma^2}{2} v_1^2.
   $$

3. **Exact Mass–Volume Coupling:**
   For $C \sim N(0, I_d)$ independent of $X$ and any $n \ge 1$, the expected total kernel mass across $n$ samples is
   $$
   \overline{N}^{\mathrm{pop}}(h_1, h_2, h_\perp) := n\,\mathbb{E}_{X,C}[w(X, C)]
   = n \left(\frac{h_1^2}{2 + h_1^2}\right)^{1/2} \left(\frac{h_2^2}{2 + h_2^2}\right)^{1/2} \left(\frac{h_\perp^2}{2 + h_\perp^2}\right)^{(d-2)/2}.
   $$

4. **Coupled Single-Kernel Bias–SNR Barrier and $\alpha$-Inflation:**
   Set $h_1 = h > 0$, $h_2 = h / \sqrt{\ell_2}$ with $\ell_2 = (\varepsilon / \gamma)^\beta$ ($\beta \in (0, 1]$), and $h_\perp = h / \alpha$ ($\alpha \in [0, 1]$). Assume $\gamma > \sqrt{2}\sigma$, and for $N_{\mathrm{loc}} > 0$ define $\mathrm{SNR}_{\mathrm{loc}, 2}(h) := \frac{N_{\mathrm{loc}} \varepsilon^2 v_2(h)}{\sigma^2}$ where $v_2(h) = \frac{h_2^2}{1 + h_2^2}$. Then:
   - (a) Whenever
     $$
     \frac{\varepsilon^{2-\beta}}{\gamma^{1-\beta}} < \frac{\sigma(1 - \sqrt{2}\sigma/\gamma)}{\sqrt{2}\, N_{\mathrm{loc}}},
     $$
     **no** scalar bandwidth $h > 0$ can simultaneously satisfy $\mathrm{Bias}_1^2(h) \le \sigma^2$ and $\mathrm{SNR}_{\mathrm{loc}, 2}(h) \ge 1$.
   - (b) If $d \ge 3$, fix $h > 0$ and $N_{\mathrm{loc}} \in (0, n)$. For any two anisotropy values $0 < \ell_2' < \ell_2 \le 1$ that admit interior solutions $\alpha(\ell_2), \alpha(\ell_2') \in (0, 1)$ to the mass constraint $\overline{N}^{\mathrm{pop}}(h, h/\sqrt{\ell}, h/\alpha) = N_{\mathrm{loc}}$, we necessarily have $\alpha(\ell_2') > \alpha(\ell_2)$ and $v_\perp(\ell_2') < v_\perp(\ell_2)$.

---

## Proof

**Part 1.**
Completing the square in the log-density of $w(x, c)\,\phi_d(x) \propto \exp\bigl(-\frac{1}{2}[x^\top x + (x - c)^\top A (x - c)]\bigr)$,
$$
x^\top x + (x - c)^\top A (x - c) = (x - \mu(c))^\top (I_d + A)(x - \mu(c)) + c^\top A c - \mu(c)^\top (I_d + A)\mu(c),
$$
where $(I_d + A)\mu(c) = A c$, so $\mu(c) = (I_d + A)^{-1} A c$. Extending $B_\star$ to an orthonormal basis of $\mathbb{R}^d$ diagonalizes $I_d + A$ with eigenvalues $1 + h_q^{-2} = v_q^{-1}$ ($1$ with multiplicity $1$ each for $b_{\star,1}, b_{\star,2}$, and $1 + h_\perp^{-2}$ with multiplicity $d - 2$ on $S_\star^\perp$). Thus $\Sigma(A) = (I_d + A)^{-1}$ has the stated spectral decomposition, and $(I_d + A)^{-1} A$ has eigenvalues $h_q^{-2}/(1 + h_q^{-2}) = 1 - v_q$, giving $b_{\star,a}^\top \mu(c) = (1 - v_a) c_a$.

**Part 2.**
Under $\mathbb{P}_c$, $(z_1, z_2)$ are independent Gaussian with $z_1 = \mu_1(c) + \sqrt{v_1} U$, $U \sim N(0, 1)$, and $z_2 = \mu_2(c) + \sqrt{v_2} V$, $V \sim N(0, 1)$. Expanding $g_1(z_1)$ gives
$$
g_1(z_1) = \frac{\gamma}{2}\bigl(\mu_1(c)^2 + v_1 - 1\bigr) + \gamma \mu_1(c) \sqrt{v_1}\, U + \frac{\gamma}{2} v_1 (U^2 - 1).
$$
Note that $\mathbb{E}[U] = \mathbb{E}[U^2 - 1] = \mathbb{E}[U(U^2 - 1)] = 0$ and $U$ is independent of $V$. Since $z_1 - \mu_1(c) = \sqrt{v_1} U$ and $z_2 - \mu_2(c) = \sqrt{v_2} V$, the orthogonal $L^2(\mathbb{P}_c)$ projection of $g_1(z_1) + \varepsilon z_2$ onto $\mathrm{span}\{1, z_1 - \mu_1(c), z_2 - \mu_2(c)\}$ has coefficients $c_1^{\mathrm{pop}}(c) = \gamma \mu_1(c) = \gamma(1 - v_1)c_1$ and $c_2^{\mathrm{pop}}(c) = \varepsilon$, leaving the orthogonal remainder $\frac{\gamma}{2} v_1 (U^2 - 1)$. Because $\mathbb{E}[(U^2 - 1)^2] = \mathrm{Var}(\chi^2_1) = 2$,
$$
\mathrm{Bias}_1^2(h_1) = \frac{\gamma^2}{4} v_1^2 \cdot \mathbb{E}[(U^2 - 1)^2] = \frac{\gamma^2}{2} v_1^2.
$$

**Part 3.**
Since $X - C \sim N(0, 2 I_d)$, for any positive semidefinite matrix $A$, a standard Gaussian integral gives
$$
\mathbb{E}_{X,C}\!\left[\exp\!\left(-\frac{1}{2}(X - C)^\top A (X - C)\right)\right]
= \det(I_d + 2 A)^{-1/2}
= \left(\frac{h_1^2}{2 + h_1^2}\right)^{1/2} \left(\frac{h_2^2}{2 + h_2^2}\right)^{1/2} \left(\frac{h_\perp^2}{2 + h_\perp^2}\right)^{(d-2)/2},
$$
multiplying by $n$ gives $\overline{N}^{\mathrm{pop}}(h_1, h_2, h_\perp)$.

**Part 4.**
- (a) Suppose $h > 0$ satisfies $\mathrm{Bias}_1^2(h) \le \sigma^2$. By Part 2 and $\gamma > \sqrt{2}\sigma$,
  $$
  \frac{\gamma^2}{2} v_1^2 \le \sigma^2
  \iff v_1 = \frac{h^2}{1 + h^2} \le \frac{\sqrt{2}\sigma}{\gamma} < 1.
  $$
  Solving for $h^2$ yields
  $$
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
  = \frac{\sqrt{2}\, N_{\mathrm{loc}}}{\sigma(1 - \sqrt{2}\sigma/\gamma)} \cdot \frac{\varepsilon^{2-\beta}}{\gamma^{1-\beta}}.
  $$
  Under the stated inequality, $\mathrm{SNR}_{\mathrm{loc}, 2}(h) < 1$ for every $h > 0$ satisfying $\mathrm{Bias}_1^2(h) \le \sigma^2$.
- (b) By Part 3, at fixed $h > 0$ and $N_{\mathrm{loc}} \in (0, n)$, the mass constraint holds $\bigl(\frac{h_2^2}{2 + h_2^2}\bigr)^{1/2} \bigl(\frac{h_\perp^2}{2 + h_\perp^2}\bigr)^{(d-2)/2}$ constant. Since $\ell_2' < \ell_2$ gives $h_2' = h/\sqrt{\ell_2'} > h/\sqrt{\ell_2} = h_2$, and $t \mapsto \frac{t}{2+t}$ is strictly increasing on $(0, \infty)$ while $d - 2 \ge 1$, holding the product constant forces $h_\perp(\ell_2') < h_\perp(\ell_2)$ (where $h_\perp(\ell) = h/\alpha(\ell) \in (h, \infty)$). Hence $\alpha(\ell_2') > \alpha(\ell_2)$ and $v_\perp(\ell_2') = \frac{h_\perp(\ell_2')^2}{1 + h_\perp(\ell_2')^2} < v_\perp(\ell_2)$. $\square$
