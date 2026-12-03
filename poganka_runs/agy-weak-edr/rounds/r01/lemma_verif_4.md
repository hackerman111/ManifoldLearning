# Isolated Lemma Re-Verification: `lemma_cand_4.md`

**VERDICT: PASS**

## Summary
Candidate Lemma 4 is completely self-contained, consistent with `problem.md` notation, and mathematically valid across all four parts. Every assumption, boundary convention ($d = 2$, $h_\perp = \infty$, $\gamma > \sqrt{2}\sigma$), constant, and algebraic step was checked analytically and spot-checked numerically in Python.

## Line-by-Line Audit

1. **Assumptions and Notation (L3–L13):**
   - Well-posed: $X \sim N(0, I_d)$ ($d \ge 2$), $B_\star \in \mathrm{St}(d, 2)$, $A \succeq 0$ so $I_d + A \succeq I_d \succ 0$ and $d\mathbb{P}_c(x) \propto w(x,c)\phi_d(x)\,dx$ is a valid Gaussian probability measure for all $c \in \mathbb{R}^d$, $h_1, h_2 \in (0, \infty)$, $h_\perp \in (0, \infty]$.
   - Boundary conventions ($\infty^{-2} = 0$, $\frac{\infty^2}{2+\infty^2} = \frac{\infty^2}{1+\infty^2} = 1$) match the limit $h_\perp \to \infty$ ($\alpha \to 0$).
   - When $d = 2$, $I_d - B_\star B_\star^\top = 0$ and $(d-2)/2 = 0$, so Parts 1–3 remain exact with no $0^0$ ambiguity since $\frac{h_\perp^2}{2+h_\perp^2} \in (0, 1]$.
   - *Non-blocking stylistic nit (L13):* $c_a$ is used both for $b_{\star,a}^\top c$ and as the dummy slope variable inside the minimization defining $c^{\mathrm{pop}}(c)$; the statement and proof use $c_1^{\mathrm{pop}}(c)$ vs. $c_1$ unambiguously.

2. **Part 1 — Exact Tilted Posterior Moments (L19–L25, L53–L58):**
   - Completing the square for $x^\top x + (x-c)^\top A(x-c)$ is exact: with $\mu(c) = (I_d + A)^{-1}Ac$, the quadratic form equals $(x-\mu(c))^\top(I_d+A)(x-\mu(c)) + c^\top Ac - \mu(c)^\top(I_d+A)\mu(c)$.
   - Spectral decomposition of $(I_d + A)^{-1}$ gives eigenvalues $(1 + h_q^{-2})^{-1} = \frac{h_q^2}{1+h_q^2} = v_q \in (0,1]$ ($q \in \{1, 2, \perp\}$), and $(I_d+A)^{-1}A$ has eigenvalues $\frac{h_q^{-2}}{1+h_q^{-2}} = 1 - v_q$, yielding $\mu_a(c) = (1 - v_a)c_a$.
   - *Non-blocking prose typo (L58):* `($1$ with multiplicity $1$ each for $b_{\star,1}, b_{\star,2}$...)` should read `($1 + h_1^{-2}, 1 + h_2^{-2}$ with multiplicity $1$ each...)`. The mathematical formulas are unaffected.

3. **Part 2 — Exact Population Local-Linear Slope and Nonlinear Bias (L27–L31, L60–L68):**
   - Under $\mathbb{P}_c$, $z_1 \sim N(\mu_1(c), v_1)$ and $z_2 \sim N(\mu_2(c), v_2)$ are independent with $v_1, v_2 > 0$.
   - Since $\xi \sim N(0, \sigma^2)$ is independent of $X$ with mean $0$, regressing $y$ on $(1, z_1 - \mu_1(c), z_2 - \mu_2(c))$ has the same population minimizer as regressing $g_1(z_1) + \varepsilon z_2$.
   - Writing $z_1 = \mu_1(c) + \sqrt{v_1} U$ ($U \sim N(0,1)$), the Hermite expansion $g_1(z_1) = \frac{\gamma}{2}(\mu_1(c)^2 + v_1 - 1) + \gamma\mu_1(c)\sqrt{v_1}U + \frac{\gamma}{2}v_1(U^2 - 1)$ is exact.
   - Orthogonality $\mathbb{E}[U^2-1] = \mathbb{E}[U(U^2-1)] = \mathbb{E}[V(U^2-1)] = 0$ uniquely identifies $c^{\mathrm{pop}}(c) = (\gamma(1-v_1)c_1, \varepsilon)^\top$ and $\mathrm{Bias}_1^2(h_1) = \frac{\gamma^2}{4}v_1^2 \mathbb{E}[(U^2-1)^2] = \frac{\gamma^2}{2}v_1^2$, independent of $c$.

4. **Part 3 — Exact Mass–Volume Coupling (L33–L38, L70–L77):**
   - $X - C \sim N(0, 2I_d)$, so $\mathbb{E}[\exp(-\frac{1}{2}(X-C)^\top A(X-C))] = \det(I_d + 2A)^{-1/2}$.
   - Eigenvalues of $I_d + 2A$ are $\frac{2+h_q^2}{h_q^2}$ with multiplicities $1, 1, d-2$, giving the stated formula upon multiplying by $n$.

5. **Part 4 — Coupled Single-Kernel Bias–SNR Barrier and $\alpha$-Inflation (L40–L47, L79–L100):**
   - **(a)** $\mathrm{Bias}_1^2(h) \le \sigma^2 \iff v_1 \le \frac{\sqrt{2}\sigma}{\gamma} < 1$ (using $\gamma > \sqrt{2}\sigma$). Monotonicity of $t \mapsto \frac{t}{1-t}$ on $[0,1)$ gives $h^2 \le \frac{\sqrt{2}\sigma/\gamma}{1 - \sqrt{2}\sigma/\gamma}$. Then $v_2(h) = \frac{h_2^2}{1+h_2^2} \le h_2^2 = h^2/\ell_2$ and substituting $\ell_2 = (\varepsilon/\gamma)^\beta$ yields $\mathrm{SNR}_{\mathrm{loc},2}(h) \le \frac{\sqrt{2} N_{\mathrm{loc}}}{\sigma(1 - \sqrt{2}\sigma/\gamma)} \cdot \frac{\varepsilon^{2-\beta}}{\gamma^{1-\beta}} < 1$ under the stated inequality. All constants and exponents verified.
   - **(b)** For $d \ge 3$ and fixed $h > 0$, $N_{\mathrm{loc}} \in (0, n)$, the mass constraint fixes $\bigl(\frac{h_2^2}{2+h_2^2}\bigr)^{1/2}\bigl(\frac{h_\perp^2}{2+h_\perp^2}\bigr)^{(d-2)/2}$. Strict monotonicity of $t \mapsto \frac{t}{2+t}$ on $(0,\infty)$ and $u \mapsto u^{(d-2)/2}$ (since $d-2 \ge 1$) forces $h_\perp(\ell_2') < h_\perp(\ell_2)$ when $\ell_2' < \ell_2$ (hence $h_2' > h_2$). For interior solutions $\alpha \in (0,1)$, this implies $\alpha(\ell_2') > \alpha(\ell_2)$ and $v_\perp(\ell_2') < v_\perp(\ell_2)$.

## Numerical Sanity Check
Verified via Python (`numpy`): exact linear algebra for Part 1, Monte Carlo ($N = 5 \times 10^5$) agreement for Parts 2 and 3, dense grid check over $h \in [10^{-4}, 10^2]$ for Part 4(a) ($\beta \in \{0.25, 0.5, 1.0\}$), and exact root inversion for Part 4(b). All checks passed.
