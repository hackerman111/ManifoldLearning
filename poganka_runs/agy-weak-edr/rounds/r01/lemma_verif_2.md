# Isolated Lemma Re-Verification: `lemma_cand_2.md`

VERDICT: PASS

## Audit Summary

`lemma_cand_2.md` is completely self-contained, consistent with `problem.md` notation, and every algebraic, probabilistic, and edge-case step in Parts 1 and 2 is rigorous and verified (including a Monte Carlo sanity check across $m \in \{1,2,3,5\}$, $h_k \in \{0.2, 1.0, 3.0\}$, $\ell_{k,m} \in \{0.05, 0.5, 1.0\}$, and $\alpha_k \in \{0, 0.5, 1\}$).

## Line-by-Line Verification

1. **Assumptions & Well-Posedness (L5–L25):**
   - $X_1,\dots,X_n \stackrel{\text{i.i.d.}}{\sim} N(0, I_d)$, $1 \le m < d$, $n \ge 2$, deterministic $\mathcal{S} \subset \{1,\dots,n\}$ with $c_j = X_j$, and deterministic $B_k \in \mathrm{St}(d,m)$ independent of $X$ are explicitly stated.
   - Kernel $K(t) = (1 - t^2)_+$ is explicitly specified; $t_{jj} = 0 \implies K(t_{jj}) = 1 \implies N_j \ge 1$.
   - For every $C \in \mathbb{R}^d$, $\{x : t(x,C) < 1\}$ is a non-empty open neighborhood of $C$ and $N(0,I_d)$ has strictly positive density everywhere, so $N^{\mathrm{pop}}(C) = \mathbb{E}_X[w(X,C)\mid C] > 0$ everywhere and $\mathbb{E}_C[N^{\mathrm{pop}}(C)] > 0$. Moments are finite since $0 \le w \le 1$ and $X$ is Gaussian.

2. **Part 1 — Exact Expected Mass (L31–L37, L61–L62):**
   - For $i = j$, $K(t_{jj}) = 1$. For $i \neq j$, $X_i - X_j \sim N(0, 2I_d)$. By orthogonal invariance and independence of $B_k$ from $X$, $Z_a = \langle b_{k,a}, X_i - X_j\rangle / \sqrt{2} \stackrel{\text{i.i.d.}}{\sim} N(0, 1)$ and $W_\perp = \|P_{B_k}^\perp(X_i - X_j)\|_2^2 / 2 \sim \chi^2_{d-m}$ (valid since $d - m \ge 1$) are mutually independent.
   - Linearity of expectation over $i \in \{1,\dots,n\}$ and averaging over $j \in \mathcal{S}$ gives the exact formula for $\overline{M}(h_k, \ell_k, \alpha_k)$.

3. **Part 1 — $\alpha_k = 0$ Bounds & Feasibility Boundary (L37–L47, L64–L75):**
   - Change of variables $u_a = \sqrt{2} Z_a / h_{k,a}$ gives Jacobian $2^{-m/2}\prod_a h_{k,a}$; combined with $(2\pi)^{-m/2}$ this yields $(4\pi)^{-m/2}\prod_a h_{k,a}$. The integrand becomes $(1 - \|u\|_2^4)_+ \exp(-\frac{1}{4}\sum_a h_{k,a}^2 u_a^2)$ supported on $\|u\|_2 \le 1$.
   - On $\|u\|_2 \le 1$, $\exp(-\frac{1}{4}\max_a h_{k,a}^2) \le \exp(-\frac{1}{4}\sum_a h_{k,a}^2 u_a^2) \le 1$.
   - Polar integration: $\int_{\|u\|_2 \le 1}(1 - \|u\|_2^4)\,du = m\,\mathrm{Vol}(B_m)\int_0^1 (r^{m-1} - r^{m+3})\,dr = \frac{\pi^{m/2}}{\Gamma(m/2+1)}\cdot \frac{4}{m+4}$. Dividing by $(4\pi)^{m/2} = 2^m \pi^{m/2}$ gives $C_m = \frac{4}{(m+4)2^m\Gamma(m/2+1)}$. (Valid for all $m \ge 1$, including $m=1$.)
   - For $N_{\mathrm{loc}} \in (1, n]$ and $n \ge 2$, substituting $\prod_a h_{k,a} = h_k^m / \prod_a \sqrt{\ell_{k,a}}$ into $N_{\mathrm{loc}} \le \overline{M}(h_k,\ell_k,0) \le 1 + (n-1)C_m\prod_a h_{k,a}$ yields $h_k \ge h_{\mathrm{feas}}(\ell_k, N_{\mathrm{loc}})$ with no division-by-zero issues.

4. **Part 2 — Variational & Marginal Chebyshev Bound $\le 2$ (L78–L94):**
   - For every $C$, minimizing $\mathbb{E}_X[w(X,C)(\langle b_{k,m}, X\rangle - c)^2 \mid C]$ at $c = \langle b_{k,m}, \mu^{\mathrm{pop}}(C)\rangle$ and comparing with $c = \langle b_{k,m}, C\rangle$ gives $\overline{\Sigma}_{mm}^{\mathrm{pop}} \le \mathbb{E}[K(t)\Delta_m^2] / \mathbb{E}[K(t)]$ with $\Delta = X - C \sim N(0, 2I_d)$.
   - Conditioning on $(\Delta_{-m}, P_{B_k}^\perp \Delta)$ (or just $P_{B_k}^\perp \Delta$ when $m=1$), $\Delta_m \sim N(0,2)$ is independent of the conditioning variables, $|\Delta_m| \mapsto \Delta_m^2$ is increasing, and $|\Delta_m| \mapsto K(t)$ is non-increasing. Chebyshev's association inequality gives $\mathbb{E}[K(t)\Delta_m^2] / \mathbb{E}[K(t)] \le \mathbb{E}[\Delta_m^2] = 2$.

5. **Part 2 — Anisotropic Coordinate Ordering & Radial Chebyshev Bound $\le \kappa_m h_k^2/\ell_{k,m}$ (L96–L123):**
   - Setting $u_a = \Delta_a / h_{k,a}$ and $s^2 = \frac{\alpha_k^2}{h_k^2}\|P_{B_k}^\perp \Delta\|_2^2$ (with $s$ independent of $u$, and $s = 0 \in [0,1)$ a.s. when $\alpha_k = 0$), $K(t) = 0$ for $s \ge 1$ and $\mu_s$ is well-defined on $B_m(\sqrt{1-s^2})$ for every $s \in [0,1)$.
   - *Step 2a:* For $m = 1$, $\mathbb{E}_{\mu_s}[u_m^2] = \frac{1}{m}\mathbb{E}_{\mu_s}[\|u\|_2^2]$ is immediate. For $m \ge 2$ and $q < m$, $\ell_{k,q} \ge \ell_{k,m} \implies h_{k,m}^2 \ge h_{k,q}^2$. Swapping $u_q \leftrightarrow u_m$ preserves the ball and kernel weight and gives integrand proportional to $(u_q^2 - u_m^2)(e^{-\frac{1}{4}(h_{k,q}^2 u_q^2 + h_{k,m}^2 u_m^2)} - e^{-\frac{1}{4}(h_{k,m}^2 u_q^2 + h_{k,q}^2 u_m^2)}) \ge 0$ pointwise (since $(h_{k,m}^2 - h_{k,q}^2)(u_q^2 - u_m^2)$ shares the sign of $u_q^2 - u_m^2$). Thus $\mathbb{E}_{\mu_s}[u_m^2] \le \frac{1}{m}\mathbb{E}_{\mu_s}[\|u\|_2^2]$.
   - *Step 2b:* Rescaling $u = \sqrt{1-s^2}\, r\theta$ ($r \in [0,1)$, $\theta \in S^{m-1}$, including $S^0 = \{\pm 1\}$ for $m=1$) yields conditional radial weight $\phi_{s,\theta}(r)$ against $r^{m-1}(1 - r^4)\,dr$. With $x = r^2 \in [0,1)$,
     $$
     \frac{1 - (s^2 + (1-s^2)x)^2}{1 - x^2} = (1-s^2)\left(1 - s^2 + \frac{2s^2}{1+x}\right)
     $$
     is verified algebraically and is strictly positive and non-increasing in $r$, as is the Gaussian factor. Chebyshev's association inequality gives
     $$
     \frac{\int_0^1 r^{m+1}(1-r^4)\,dr}{\int_0^1 r^{m-1}(1-r^4)\,dr} = \frac{4/[(m+2)(m+6)]}{4/[m(m+4)]} = \frac{m(m+4)}{(m+2)(m+6)} = m\kappa_m.
     $$
     Integrating over $\theta$, combining with Step 2a, taking expectation over $s$, and scaling by $h_{k,m}^2 = h_k^2/\ell_{k,m}$ gives $\mathbb{E}[K(t)\Delta_m^2]/\mathbb{E}[K(t)] \le \kappa_m h_k^2/\ell_{k,m}$.

6. **Parenthetical $C = 0$ Bound (L55, L125):**
   - With $C = 0$ and $\Delta = X \sim N(0, I_d)$, $\mathbb{E}[\Delta_m^2] = 1$ replaces $2$, and the exponent coefficient $\frac{1}{2}$ replaces $\frac{1}{4}$ without altering monotonicity or coordinate ordering, giving $\Sigma_{mm}^{\mathrm{pop}}(0; B_k) \le \min(1, \kappa_m h_k^2/\ell_{k,m})$.
