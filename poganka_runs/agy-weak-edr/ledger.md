# Verified Ledger

Only isolated re-verified lemmas (`L#`) and verified dead ends (`D#`) belong here.
Promote entries exclusively via `cogentic_cli.py promote-lemma` or `record-dead-end`.

## Verified Lemmas

### L1: Gaussian-Kernel Moments & Coupled Single-Kernel Bias-SNR Barrier
- **Verified Evidence:** `/home/papayka/Documents/AMI/Vlad_EDR/EDR_code/cogentic_runs/agy-weak-edr/rounds/r01/lemma_verif_4.md`
- **Promoted At:** 2026-11-30T01:00:09.630792+00:00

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

### L2: Gaussian-Design Expected Mass, Feasibility Boundary & Weak-Axis Chebyshev Variance
- **Verified Evidence:** `/home/papayka/Documents/AMI/Vlad_EDR/EDR_code/cogentic_runs/agy-weak-edr/rounds/r01/lemma_verif_2.md`
- **Promoted At:** 2026-11-30T01:00:23.034633+00:00

# Candidate Lemma 2: Gaussian-Design Expected Mass, Feasibility Boundary, and Non-Asymptotic Weak-Axis Chebyshev Variance Bound

## Assumptions and Notation

Let $X_1, \dots, X_n \stackrel{\text{i.i.d.}}{\sim} N(0, I_d)$ ($1 \le m < d$, $n \ge 2$). Fix a deterministic index subset $\mathcal{S} \subset \{1, \dots, n\}$ of size $J := |\mathcal{S}| \ge 1$ with data centers $c_j = X_j$ ($j \in \mathcal{S}$), a deterministic basis $B_k = [b_{k,1}, \dots, b_{k,m}] \in \mathrm{St}(d, m)$ independent of $(X_1, \dots, X_n)$ with $P_{B_k}^\perp = I_d - B_k B_k^\top$, deterministic spectrum $1 = \ell_{k,1} \ge \ell_{k,2} \ge \dots \ge \ell_{k,m} > 0$, bandwidth $h_k > 0$ with $h_{k,a} := h_k / \sqrt{\ell_{k,a}}$ ($a \in \{1, \dots, m\}$), and $\alpha_k \in [0, 1]$. Use the kernel $K(t) = (1 - t^2)_+$ evaluated at
$$
t_{ji} := \sum_{a=1}^m \frac{\langle b_{k,a}, X_i - c_j\rangle^2}{h_{k,a}^2} + \frac{\alpha_k^2}{h_k^2} \|P_{B_k}^\perp (X_i - c_j)\|_2^2,
\qquad
N_j := \sum_{i=1}^n K(t_{ji}) \ge 1.
$$
Define the dimension-dependent constants
$$
C_m := \frac{4}{(m+4)\, 2^m\, \Gamma(m/2 + 1)},
\qquad
\kappa_m := \frac{m+4}{(m+2)(m+6)}.
$$
For an independent off-diagonal pair $X, C \stackrel{\text{i.i.d.}}{\sim} N(0, I_d)$, write $t(X, C)$ for the same quadratic form with $X_i - c_j$ replaced by $X - C$, $w(X, C) := K(t(X, C))$, $N^{\mathrm{pop}}(C) := \mathbb{E}_X[w(X, C) \mid C] > 0$, $\mu^{\mathrm{pop}}(C) := \mathbb{E}_X[w(X, C) X \mid C] / N^{\mathrm{pop}}(C)$, and
$$
\Sigma_{mm}^{\mathrm{pop}}(C; B_k) := \frac{\mathbb{E}_X\!\left[w(X, C) \langle b_{k,m}, X - \mu^{\mathrm{pop}}(C)\rangle^2 \mid C\right]}{N^{\mathrm{pop}}(C)}.
$$
Define the mass-weighted population weak-axis local variance
$$
\overline{\Sigma}_{mm}^{\mathrm{pop}}(h_k, \ell_k, \alpha_k)
:= \frac{\mathbb{E}_C\!\left[N^{\mathrm{pop}}(C)\, \Sigma_{mm}^{\mathrm{pop}}(C; B_k)\right]}{\mathbb{E}_C\!\left[N^{\mathrm{pop}}(C)\right]}.
$$

---

## Statement

1. **Exact Expected Mass and $\alpha_k = 0$ Feasibility Boundary:**
   $$
   \overline{M}(h_k, \ell_k, \alpha_k)
   := \mathbb{E}\!\left[\frac{1}{J}\sum_{j \in \mathcal{S}} N_j\right]
   = 1 + (n - 1)\, \mathbb{E}\!\left[K\!\left(\sum_{a=1}^m \frac{2 Z_a^2}{h_{k,a}^2} + \frac{2 \alpha_k^2}{h_k^2} W_\perp\right)\right],
   $$
   where $Z_1, \dots, Z_m \stackrel{\text{i.i.d.}}{\sim} N(0, 1)$ and $W_\perp \sim \chi^2_{d-m}$ are independent. At $\alpha_k = 0$,
   $$
   C_m \Bigl(\prod_{a=1}^m h_{k,a}\Bigr) \exp\!\left(-\frac{1}{4}\max_{1\le a \le m} h_{k,a}^2\right)
   \le \mathbb{E}\!\left[K\!\left(\sum_{a=1}^m \frac{2 Z_a^2}{h_{k,a}^2}\right)\right]
   \le C_m \prod_{a=1}^m h_{k,a}.
   $$
   Consequently, for any target mass $N_{\mathrm{loc}} \in (1, n]$, expected feasibility $\overline{M}(h_k, \ell_k, 0) \ge N_{\mathrm{loc}}$ necessarily requires
   $$
   h_k \ge h_{\mathrm{feas}}(\ell_k, N_{\mathrm{loc}})
   := \left(\frac{N_{\mathrm{loc}} - 1}{(n - 1)\, C_m} \prod_{a=1}^m \sqrt{\ell_{k,a}}\right)^{1/m}.
   $$

2. **Exact Non-Asymptotic Chebyshev Bound on Weak-Axis Local Variance:**
   For **all** $h_k > 0$, **all** $\alpha_k \in [0, 1]$, and **all** $1 = \ell_{k,1} \ge \dots \ge \ell_{k,m} > 0$,
   $$
   \overline{\Sigma}_{mm}^{\mathrm{pop}}(h_k, \ell_k, \alpha_k)
   \le \min\!\left(2,\; \kappa_m \frac{h_k^2}{\ell_{k,m}}\right).
   $$
   (Moreover, at the deterministic origin center $C = 0$ with $X \sim N(0, I_d)$, the identical argument yields $\Sigma_{mm}^{\mathrm{pop}}(0; B_k) \le \min(1,\; \kappa_m h_k^2/\ell_{k,m})$.)

---

## Proof

**Part 1.**
For $i = j$, $t_{jj} = 0$ so $K(t_{jj}) = K(0) = 1$. For any $i \neq j$, $X_i - X_j \sim N(0, 2 I_d)$. By orthogonal invariance of $N(0, 2 I_d)$ and independence of $B_k$ from $X$, $Z_a := \langle b_{k,a}, X_i - X_j\rangle / \sqrt{2}$ ($a = 1, \dots, m$) and $W_\perp := \|P_{B_k}^\perp(X_i - X_j)\|_2^2 / 2$ are independent with $Z_1, \dots, Z_m \stackrel{\text{i.i.d.}}{\sim} N(0, 1)$ and $W_\perp \sim \chi^2_{d-m}$. Summing over $i \in \{1, \dots, n\}$ and averaging over $j \in \mathcal{S}$ yields the exact formula for $\overline{M}(h_k, \ell_k, \alpha_k)$.

At $\alpha_k = 0$, substitute $u_a = \sqrt{2} Z_a / h_{k,a}$ (so $dZ_a = \frac{h_{k,a}}{\sqrt{2}}\, du_a$):
$$
\mathbb{E}\!\left[K\!\left(\sum_{a=1}^m \frac{2 Z_a^2}{h_{k,a}^2}\right)\right]
= \frac{\prod_{a=1}^m h_{k,a}}{(4\pi)^{m/2}} \int_{\|u\|_2 \le 1} (1 - \|u\|_2^4) \exp\!\left(-\frac{1}{4}\sum_{a=1}^m h_{k,a}^2 u_a^2\right) du.
$$
On the unit ball $\|u\|_2 \le 1$, $\exp(-\frac{1}{4}\max_{1\le a\le m} h_{k,a}^2) \le \exp(-\frac{1}{4}\sum_{a=1}^m h_{k,a}^2 u_a^2) \le 1$. In polar coordinates (with $\mathrm{Vol}(B_m) = \pi^{m/2}/\Gamma(m/2 + 1)$),
$$
\int_{\|u\|_2 \le 1} (1 - \|u\|_2^4)\, du
= \mathrm{Vol}(B_m) \cdot m \int_0^1 (1 - r^4) r^{m-1}\, dr
= \frac{\pi^{m/2}}{\Gamma(m/2 + 1)} \cdot \frac{4}{m + 4}.
$$
Dividing by $(4\pi)^{m/2} = 2^m \pi^{m/2}$ yields both bounds with $C_m = \frac{4}{(m+4) 2^m \Gamma(m/2+1)}$. Substituting $\prod_{a=1}^m h_{k,a} = h_k^m / \prod_{a=1}^m \sqrt{\ell_{k,a}}$ into $1 + (n-1) C_m \prod_{a=1}^m h_{k,a} \ge \overline{M}(h_k, \ell_k, 0) \ge N_{\mathrm{loc}}$ gives $h_k \ge h_{\mathrm{feas}}(\ell_k, N_{\mathrm{loc}})$.

**Part 2.**
For every $C \in \mathbb{R}^d$, because the conditional mean $\langle b_{k,m}, \mu^{\mathrm{pop}}(C)\rangle$ minimizes $\mathbb{E}_X[w(X, C)(\langle b_{k,m}, X\rangle - c)^2 \mid C]$ over $c \in \mathbb{R}$, choosing $c = \langle b_{k,m}, C\rangle$ gives
$$
N^{\mathrm{pop}}(C)\, \Sigma_{mm}^{\mathrm{pop}}(C; B_k)
\le \mathbb{E}_X\!\left[w(X, C) \langle b_{k,m}, X - C\rangle^2 \mid C\right].
$$
Taking expectations over $C \sim N(0, I_d)$ and writing $\Delta := X - C \sim N(0, 2 I_d)$, $t := t(X, C)$, and $\Delta_a := \langle b_{k,a}, \Delta\rangle$, we obtain
$$
\overline{\Sigma}_{mm}^{\mathrm{pop}}(h_k, \ell_k, \alpha_k)
\le \frac{\mathbb{E}[K(t) \Delta_m^2]}{\mathbb{E}[K(t)]}.
$$
First, conditioned on $(\Delta_1, \dots, \Delta_{m-1}, P_{B_k}^\perp \Delta)$, the function $\Delta_m \mapsto \Delta_m^2$ is increasing in $|\Delta_m|$ whereas $\Delta_m \mapsto K(t)$ is non-increasing in $|\Delta_m|$. By Chebyshev's association inequality applied to the conditional Gaussian distribution of $\Delta_m \sim N(0, 2)$ (independent of $(\Delta_{-m}, P_{B_k}^\perp \Delta)$),
$$
\mathbb{E}[K(t) \Delta_m^2 \mid \Delta_{-m}, P_{B_k}^\perp \Delta]
\le \mathbb{E}[K(t) \mid \Delta_{-m}, P_{B_k}^\perp \Delta] \cdot \mathbb{E}[\Delta_m^2]
= 2\, \mathbb{E}[K(t) \mid \Delta_{-m}, P_{B_k}^\perp \Delta].
$$
Taking expectations over $(\Delta_{-m}, P_{B_k}^\perp \Delta)$ gives $\mathbb{E}[K(t)\Delta_m^2] / \mathbb{E}[K(t)] \le 2$.

Second, change variables to $u_a = \Delta_a / h_{k,a}$ ($a \in \{1, \dots, m\}$) and $s^2 := \frac{\alpha_k^2}{h_k^2}\|P_{B_k}^\perp \Delta\|_2^2$. Since $K(t) = (1 - (s^2 + \|u\|_2^2)^2)_+$ vanishes identically when $s \ge 1$, fix any $s \in [0, 1)$. Conditioned on $s$ (which depends only on $P_{B_k}^\perp \Delta$, independent of $\Delta_1, \dots, \Delta_m$), let $\mu_s$ be the probability measure on $B_m(\sqrt{1 - s^2}) := \{u \in \mathbb{R}^m : \|u\|_2^2 < 1 - s^2\}$ with density proportional to
$$
\bigl(1 - (s^2 + \|u\|_2^2)^2\bigr) \exp\!\left(-\frac{1}{4}\sum_{a=1}^m h_{k,a}^2 u_a^2\right).
$$
- *Step 2a (Coordinate ordering):* For any $q \in \{1, \dots, m - 1\}$, $\ell_{k,q} \ge \ell_{k,m}$ implies $h_{k,m}^2 \ge h_{k,q}^2$. Symmetrizing by swapping $u_q \leftrightarrow u_m$ gives
  $$
  \mathbb{E}_{\mu_s}[u_q^2 - u_m^2]
  \propto \int_{B_m(\sqrt{1-s^2})} \bigl(1 - (s^2 + \|u\|_2^2)^2\bigr) \frac{u_q^2 - u_m^2}{2} \Bigl(e^{-\frac{1}{4}(h_{k,q}^2 u_q^2 + h_{k,m}^2 u_m^2)} - e^{-\frac{1}{4}(h_{k,m}^2 u_q^2 + h_{k,q}^2 u_m^2)}\Bigr) e^{-\frac{1}{4}\sum_{r \neq q, m} h_{k,r}^2 u_r^2}\, du \ge 0,
  $$
  because $(h_{k,m}^2 - h_{k,q}^2)(u_q^2 - u_m^2)$ has the same sign as the difference of exponentials, making the integrand pointwise nonnegative. Hence $\mathbb{E}_{\mu_s}[u_m^2] \le \mathbb{E}_{\mu_s}[u_q^2]$ for all $q \in \{1, \dots, m\}$, so $\mathbb{E}_{\mu_s}[u_m^2] \le \frac{1}{m}\mathbb{E}_{\mu_s}[\|u\|_2^2]$.
- *Step 2b (Radial Chebyshev bound):* Rescale $u = \sqrt{1 - s^2}\, r \theta$ with $r \in [0, 1)$ and $\theta \in S^{m-1}$. For each fixed $\theta \in S^{m-1}$, the conditional radial density of $r$ on $[0, 1)$ relative to the base measure $r^{m-1}(1 - r^4)\, dr$ is proportional to
  $$
  \phi_{s,\theta}(r) := \frac{1 - \bigl(s^2 + (1 - s^2) r^2\bigr)^2}{1 - r^4} \cdot \exp\!\left(-\frac{1 - s^2}{4} r^2 \sum_{a=1}^m h_{k,a}^2 \theta_a^2\right).
  $$
  Setting $x = r^2 \in [0, 1)$, algebraic factorization yields
  $$
  \frac{1 - (s^2 + (1 - s^2)x)^2}{1 - x^2}
  = \frac{(1 - s^2)(1 - x)\bigl(1 + s^2 + (1 - s^2)x\bigr)}{(1 - x)(1 + x)}
  = (1 - s^2)\left(1 - s^2 + \frac{2 s^2}{1 + x}\right),
  $$
  which is positive and non-increasing in $x = r^2$ for every $s \in [0, 1)$. The exponential factor is likewise non-increasing in $r$, so $\phi_{s,\theta}(r)$ is non-increasing in $r$ while $r^2$ is increasing in $r$. Applying Chebyshev's association inequality on $[0, 1)$ with base measure $r^{m-1}(1 - r^4)\, dr$ gives
  $$
  \mathbb{E}_{\mu_s}[\|u\|_2^2 \mid \theta]
  = (1 - s^2)\, \frac{\int_0^1 r^2 \phi_{s,\theta}(r) r^{m-1}(1 - r^4)\, dr}{\int_0^1 \phi_{s,\theta}(r) r^{m-1}(1 - r^4)\, dr}
  \le (1 - s^2)\, \frac{\int_0^1 r^{m+1}(1 - r^4)\, dr}{\int_0^1 r^{m-1}(1 - r^4)\, dr}
  = (1 - s^2)\, \frac{m(m + 4)}{(m + 2)(m + 6)}.
  $$
  Integrating over $\theta \in S^{m-1}$ and combining with Step 2a gives $\mathbb{E}_{\mu_s}[u_m^2] \le (1 - s^2)\kappa_m \le \kappa_m$ for every $s \in [0, 1)$. Hence $\mathbb{E}[K(t) u_m^2 \mid s] = \mathbb{E}[K(t) \mid s]\, \mathbb{E}_{\mu_s}[u_m^2] \le \kappa_m \mathbb{E}[K(t) \mid s]$ for $s \in [0, 1)$ (and both sides vanish for $s \ge 1$). Taking expectation over $s$ and multiplying by $h_{k,m}^2 = h_k^2 / \ell_{k,m}$ gives $\mathbb{E}[K(t) \Delta_m^2]/\mathbb{E}[K(t)] \le \kappa_m h_k^2 / \ell_{k,m}$.

For the parenthetical bound at $C = 0$, $\Delta = X \sim N(0, I_d)$ replaces $\mathbb{E}[\Delta_m^2] = 2$ by $1$ and replaces $\frac{1}{4}$ in the exponent by $\frac{1}{2}$ (which remains non-increasing in $r$). $\square$

### L3: Grassmannian Noise-Gradient Variance Inflation (1 + 1/SNR^2 Law)
- **Verified Evidence:** `/home/papayka/Documents/AMI/Vlad_EDR/EDR_code/cogentic_runs/agy-weak-edr/rounds/r01/lemma_verif_3.md`
- **Promoted At:** 2026-11-30T01:00:35.146978+00:00

# Candidate Lemma 3: Exact Grassmannian Noise-Gradient Variance Inflation ($1 + 1/\mathrm{SNR}_{j,a}^2$ Law)

## Assumptions and Notation

Let $X = (x_1, \dots, x_n)^\top \in \mathbb{R}^{n \times d}$ and $y_i = g(B_\star^\top x_i) + \varepsilon_i$, where $B_\star \in \mathrm{St}(d, m)$ ($1 \le m < d$) spans $S_\star = \mathrm{col}(B_\star)$ and $g \in C^2(\mathbb{R}^m)$. Fix an active center $j$ with support $\mathcal{I}_j \subset \{1, \dots, n\}$ ($k_j := |\mathcal{I}_j| \ge 1$), positive weights $\{w_{ji}\}_{i \in \mathcal{I}_j}$, $N_j := \sum_{i \in \mathcal{I}_j} w_{ji} > 0$, and normalized weights $a_{ji} := w_{ji}/N_j > 0$ ($\sum_{i \in \mathcal{I}_j} a_{ji} = 1$, vector $a_j := (a_{ji})_{i \in \mathcal{I}_j} \in \mathbb{R}^{k_j}$). Assume:
1. The support $\mathcal{I}_j$ and weights $\{w_{ji}\}_{i \in \mathcal{I}_j}$ are **deterministic given $X$** (independent of $\varepsilon$ conditional on $X$, e.g., $k=0$ or sample-split).
2. Conditional on $X$, the noise on $\mathcal{I}_j$ is homoskedastic Gaussian: $\varepsilon_{\mathcal{I}_j} \mid X \sim N(0, \sigma^2 I_{k_j})$ with $\sigma > 0$.
3. Ridge is $\tau_j = 0$, $\mu_j := \sum_{i \in \mathcal{I}_j} a_{ji} x_i$, $Z_j(Y) := (X_{\mathcal{I}_j} - \mathbf{1}\mu_j^\top) Y \in \mathbb{R}^{k_j \times m}$, $\Sigma_j(Y) := Z_j(Y)^\top \operatorname{diag}(a_j) Z_j(Y)$, and $\Sigma_j(B_\star) \succ 0$.
4. The signal is locally linear on $\mathcal{I}_j$: setting $\bar{z}_j^\star := B_\star^\top \mu_j$ and $\gamma_j := \nabla g(\bar{z}_j^\star) \in \mathbb{R}^m$, $g(B_\star^\top x_i) = g(\bar{z}_j^\star) + \gamma_j^\top B_\star^\top(x_i - \mu_j)$ for all $i \in \mathcal{I}_j$ (zero Taylor curvature remainder on $\mathcal{I}_j$).

For any $Y \in \mathrm{St}(d, m)$ in a neighborhood of $B_\star$ where $\Sigma_j(Y) \succ 0$, let $\bar{y}_j := \sum_{i \in \mathcal{I}_j} a_{ji} y_i$, $\tilde{y}_{ji} := y_i - \bar{y}_j$, $c_j(Y) := \Sigma_j(Y)^{-1} Z_j(Y)^\top \operatorname{diag}(a_j) \tilde{y}_j$, $r_j(Y) := \tilde{y}_j - Z_j(Y) c_j(Y)$, and
$$
F_{\mathrm{WLS}, j}(Y) := N_j \sum_{i \in \mathcal{I}_j} a_{ji} r_{ji}(Y)^2 = N_j \min_{c \in \mathbb{R}^m} \sum_{i \in \mathcal{I}_j} a_{ji} \bigl(\tilde{y}_{ji} - z_{ji}(Y)^\top c\bigr)^2.
$$
Let $H_j := \mathbf{1} a_j^\top + Z_j(B_\star) \Sigma_j(B_\star)^{-1} Z_j(B_\star)^\top \operatorname{diag}(a_j) \in \mathbb{R}^{k_j \times k_j}$ be the local-linear hat matrix at $B_\star$. For axis $a \in \{1, \dots, m\}$, let $\eta_{j,a}(B_\star) := e_a^\top \Sigma_j(B_\star)^{-1} Z_j(B_\star)^\top \operatorname{diag}(a_j) \varepsilon_{\mathcal{I}_j}$, $V_{j,a}(B_\star) := \mathrm{Var}(\eta_{j,a}(B_\star) \mid X)$, and $\mathrm{SNR}_{j,a}^2(B_\star) := \gamma_{j,a}^2 / V_{j,a}(B_\star)$ (when $V_{j,a}(B_\star) > 0$). Consider any unit vector $u \in S_\star^\perp$ ($\|u\|_2 = 1$, $B_\star^\top u = 0$), tangent direction $\Delta = u e_a^\top \in T_{B_\star}\mathrm{St}(d, m)$, $v_u := (X_{\mathcal{I}_j} - \mathbf{1}\mu_j^\top) u \in \mathbb{R}^{k_j}$, and the linear noise functional
$$
L_{j,u}(\varepsilon) := \sum_{i \in \mathcal{I}_j} a_{ji} \bigl((I_{k_j} - H_j)\varepsilon_{\mathcal{I}_j}\bigr)_i \, u^\top (x_i - \mu_j) = v_u^\top \operatorname{diag}(a_j) (I_{k_j} - H_j) \varepsilon_{\mathcal{I}_j}.
$$

---

## Statement

Let $Y(t) \in \mathrm{St}(d, m)$ be any $C^2$ curve with $Y(0) = B_\star$ and $\dot{Y}(0) = u e_a^\top$, and write $D F_{\mathrm{WLS}, j}(B_\star)[u e_a^\top] := \left.\frac{d}{dt}\right|_{t=0} F_{\mathrm{WLS}, j}(Y(t))$. Conditioned on $X$:

1. **Exact Directional Derivative:**
   $$
   D F_{\mathrm{WLS}, j}(B_\star)[u e_a^\top]
   = \underbrace{-2 N_j \gamma_{j,a} L_{j,u}(\varepsilon)}_{T_{j,1}\text{ (linear in }\varepsilon\text{)}}
   \underbrace{- 2 N_j \eta_{j,a}(B_\star) L_{j,u}(\varepsilon)}_{T_{j,2}\text{ (quadratic in }\varepsilon\text{)}}.
   $$

2. **Exact Variance Inflation:** $\mathrm{Cov}(T_{j,1}, T_{j,2} \mid X) = 0$. Moreover, whenever $\gamma_{j,a} \neq 0$, $V_{j,a}(B_\star) > 0$, and $\mathrm{Var}(L_{j,u}(\varepsilon) \mid X) > 0$,
   $$
   \frac{\mathrm{Var}\!\left(D F_{\mathrm{WLS}, j}(B_\star)[u e_a^\top] \mid X\right)}{\mathrm{Var}(T_{j,1} \mid X)}
   = 1 + \frac{1}{\mathrm{SNR}_{j,a}^2(B_\star)} + \frac{\mathrm{Cov}\bigl(\eta_{j,a}(B_\star), L_{j,u}(\varepsilon) \mid X\bigr)^2}{\gamma_{j,a}^2\, \mathrm{Var}(L_{j,u}(\varepsilon) \mid X)}
   \ge 1 + \frac{1}{\mathrm{SNR}_{j,a}^2(B_\star)},
   $$
   with **equality** whenever the weights $a_{ji} = 1/k_j$ are uniform on $\mathcal{I}_j$.

3. **Exact Noiseless Signal Curvature:** In the noiseless case ($\varepsilon_{\mathcal{I}_j} = 0$), writing $F_{\mathrm{WLS}, j}^{\mathrm{sig}}$ for $F_{\mathrm{WLS}, j}$ evaluated at $y_{\mathcal{I}_j} = g(B_\star^\top X_{\mathcal{I}_j})$,
   $$
   D^2 F_{\mathrm{WLS}, j}^{\mathrm{sig}}(B_\star)[u e_a^\top, u e_a^\top]
   := \left.\frac{d^2}{dt^2}\right|_{t=0} F_{\mathrm{WLS}, j}^{\mathrm{sig}}(Y(t))
   = 2 N_j \gamma_{j,a}^2\, u^\top \Sigma_{j,\perp \mid Z} u,
   $$
   where $\tilde{X}_j^\perp := (I_{k_j} - H_j)(X_{\mathcal{I}_j} - \mathbf{1}\mu_j^\top) \in \mathbb{R}^{k_j \times d}$ and $\Sigma_{j,\perp \mid Z} := (\tilde{X}_j^\perp)^\top \operatorname{diag}(a_j) \tilde{X}_j^\perp \in \mathbb{R}^{d \times d}$.

---

## Proof

**Part 1.**
Because $\Sigma_j(B_\star) \succ 0$, by continuity $\Sigma_j(Y(t)) \succ 0$ for small $t$, so $c_j(Y(t))$ is $C^2$ near $t = 0$ and minimizes $c \mapsto N_j \sum_{i \in \mathcal{I}_j} a_{ji}(\tilde{y}_{ji} - z_{ji}(Y(t))^\top c)^2$. By the first-order optimality condition $\sum_{i \in \mathcal{I}_j} a_{ji} r_{ji}(B_\star) z_{ji}(B_\star) = 0$ (envelope theorem), differentiating at $t = 0$ holds $c_j(B_\star)$ fixed and uses $\dot{z}_{ji}(0) = \dot{Y}(0)^\top (x_i - \mu_j) = e_a u^\top(x_i - \mu_j)$:
$$
D F_{\mathrm{WLS}, j}(B_\star)[u e_a^\top]
= -2 N_j \sum_{i \in \mathcal{I}_j} a_{ji} r_{ji}(B_\star)\, c_{j,a}(B_\star)\, u^\top (x_i - \mu_j).
$$
Since the signal is locally linear on $\mathcal{I}_j$, $\tilde{y}_j = Z_j(B_\star) \gamma_j + (I_{k_j} - \mathbf{1} a_j^\top)\varepsilon_{\mathcal{I}_j}$. Observe that $H_j Z_j(B_\star) = \mathbf{1}(a_j^\top Z_j(B_\star)) + Z_j(B_\star) \Sigma_j(B_\star)^{-1}\Sigma_j(B_\star) = Z_j(B_\star)$ (as $a_j^\top Z_j(B_\star) = 0$) and $H_j \mathbf{1} = \mathbf{1}(a_j^\top \mathbf{1}) + 0 = \mathbf{1}$. Hence $(I_{k_j} - H_j) Z_j(B_\star) = 0$ and $(I_{k_j} - H_j)(I_{k_j} - \mathbf{1} a_j^\top) = I_{k_j} - H_j$, which gives
$$
r_j(B_\star) = (I_{k_j} - H_j)\varepsilon_{\mathcal{I}_j},
\qquad
c_j(B_\star) = \gamma_j + \Sigma_j(B_\star)^{-1} Z_j(B_\star)^\top \operatorname{diag}(a_j) \varepsilon_{\mathcal{I}_j}.
$$
In particular, $c_{j,a}(B_\star) = \gamma_{j,a} + \eta_{j,a}(B_\star)$. Substituting $r_j(B_\star)$ and $c_{j,a}(B_\star)$ into the directional derivative yields $T_{j,1} + T_{j,2}$.

**Part 2.**
Conditioned on $X$, $(A, B) := (\eta_{j,a}(B_\star), L_{j,u}(\varepsilon))$ is bivariate centered Gaussian. By symmetry of a centered Gaussian vector, all third moments vanish ($\mathbb{E}[A B^2 \mid X] = 0$), so
$$
\mathrm{Cov}(T_{j,1}, T_{j,2} \mid X) = 4 N_j^2 \gamma_{j,a}\, \mathbb{E}[A B^2 \mid X] = 0.
$$
By Isserlis's (Wick's) theorem for centered bivariate Gaussians, $\mathbb{E}[A B \mid X]^2$ and $\mathbb{E}[A^2 B^2 \mid X] = \mathbb{E}[A^2 \mid X]\mathbb{E}[B^2 \mid X] + 2\,\mathbb{E}[AB \mid X]^2$ give $\mathrm{Var}(A B \mid X) = \mathrm{Var}(A \mid X)\mathrm{Var}(B \mid X) + \mathrm{Cov}(A, B \mid X)^2$. Therefore,
$$
\mathrm{Var}(T_{j,1} + T_{j,2} \mid X)
= 4 N_j^2 \Bigl(\gamma_{j,a}^2 \mathrm{Var}(B \mid X) + \mathrm{Var}(A \mid X)\mathrm{Var}(B \mid X) + \mathrm{Cov}(A, B \mid X)^2\Bigr).
$$
Dividing by $\mathrm{Var}(T_{j,1} \mid X) = 4 N_j^2 \gamma_{j,a}^2 \mathrm{Var}(B \mid X) > 0$ and substituting $\mathrm{SNR}_{j,a}^2(B_\star) = \gamma_{j,a}^2 / \mathrm{Var}(A \mid X)$ proves the identity and lower bound.

When weights are uniform ($a_{ji} = 1/k_j$, so $\operatorname{diag}(a_j) = \frac{1}{k_j} I_{k_j}$), note that $Z_j(B_\star)^\top \operatorname{diag}(a_j) H_j = 0 + \Sigma_j(B_\star)\Sigma_j(B_\star)^{-1} Z_j(B_\star)^\top \operatorname{diag}(a_j) = Z_j(B_\star)^\top \operatorname{diag}(a_j)$, so $Z_j(B_\star)^\top \operatorname{diag}(a_j)(I_{k_j} - H_j) = 0$ holds identically. Thus, under $\operatorname{Cov}(\varepsilon_{\mathcal{I}_j} \mid X) = \sigma^2 I_{k_j}$,
$$
\mathrm{Cov}(A, B \mid X)
= \sigma^2 e_a^\top \Sigma_j(B_\star)^{-1} Z_j(B_\star)^\top \operatorname{diag}(a_j)^2 (I_{k_j} - H_j) v_u
= \frac{\sigma^2}{k_j} e_a^\top \Sigma_j(B_\star)^{-1} \underbrace{Z_j(B_\star)^\top \operatorname{diag}(a_j)(I_{k_j} - H_j)}_{= 0} v_u = 0.
$$

**Part 3.**
When $\varepsilon_{\mathcal{I}_j} = 0$, local linearity gives $\tilde{y}_j^{\mathrm{sig}} = Z_j(B_\star) \gamma_j$. Along $Y(t) = B_\star + t u e_a^\top + O(t^2)$, we have $Z_j(Y(t)) = Z_j(B_\star) + t v_u e_a^\top + O(t^2)$, so
$$
\tilde{y}_j^{\mathrm{sig}} = Z_j(B_\star)\gamma_j = Z_j(Y(t))\gamma_j - t \gamma_{j,a} v_u + O(t^2).
$$
Let $H_j(Y(t)) := \mathbf{1} a_j^\top + Z_j(Y(t)) \Sigma_j(Y(t))^{-1} Z_j(Y(t))^\top \operatorname{diag}(a_j)$. Since $(I_{k_j} - H_j(Y(t))) Z_j(Y(t)) = 0$ and $H_j(Y(t)) = H_j + O(t)$, we have
$$
r_j^{\mathrm{sig}}(Y(t)) = (I_{k_j} - H_j(Y(t))) \tilde{y}_j^{\mathrm{sig}} = -t \gamma_{j,a} (I_{k_j} - H_j(Y(t))) v_u + O(t^2) = -t \gamma_{j,a} (I_{k_j} - H_j) v_u + O(t^2).
$$
Wait: note that $(I_{k_j} - H_j(Y(t))) \tilde{y}_j^{\mathrm{sig}} = (I_{k_j} - H_j(Y(t)))(I_{k_j} - \mathbf{1}a_j^\top)\tilde{y}_j^{\mathrm{sig}}$ holds because $\mathbf{1}a_j^\top \tilde{y}_j^{\mathrm{sig}} = 0$. Therefore,
$$
F_{\mathrm{WLS}, j}^{\mathrm{sig}}(Y(t))
= N_j\, r_j^{\mathrm{sig}}(Y(t))^\top \operatorname{diag}(a_j)\, r_j^{\mathrm{sig}}(Y(t))
= t^2 N_j \gamma_{j,a}^2 \sum_{i \in \mathcal{I}_j} a_{ji} \bigl((I_{k_j} - H_j) v_u\bigr)_i^2 + O(t^3)
= t^2 N_j \gamma_{j,a}^2\, (u^\top \Sigma_{j,\perp \mid Z} u) + O(t^3).
$$
Differentiating twice at $t = 0$ yields $D^2 F_{\mathrm{WLS}, j}^{\mathrm{sig}}(B_\star)[u e_a^\top, u e_a^\top] = 2 N_j \gamma_{j,a}^2\, u^\top \Sigma_{j,\perp \mid Z} u$. $\square$

### L4: LOO1-WLS Decomposition, PSD Operator Sandwich, Cross-Term Variance & Fact-4 Positivity
- **Verified Evidence:** `/home/papayka/Documents/AMI/Vlad_EDR/EDR_code/cogentic_runs/agy-weak-edr/rounds/r01/lemma_verif_5.md`
- **Promoted At:** 2026-11-30T01:00:45.936532+00:00

# Candidate Lemma 5: Exact `LOO1-WLS` Quadratic-Form Decomposition, Uniform PSD Operator Sandwich, Cross-Term Variance Bound, and Fact-4 Noise-Factor Positivity

## Assumptions and Notation

Let $X = (x_1, \dots, x_n)^\top \in \mathbb{R}^{n \times d}$ and $y = f + \varepsilon \in \mathbb{R}^n$, where $f_i = g(B_\star^\top x_i)$ ($B_\star \in \mathrm{St}(d, m)$, $1 \le m < d$). Fix an iteration $k$ with active center set $\mathcal{A}_k \neq \emptyset$, kernel weights $w_{ji}^{(k)} \in [0, 1]$ supported on $\mathcal{I}_j^{(k)} := \{i \in \{1, \dots, n\} : w_{ji}^{(k)} > 0\}$ ($k_j := |\mathcal{I}_j^{(k)}| \ge 1$), center masses $N_j^{(k)} := \sum_{i \in \mathcal{I}_j^{(k)}} w_{ji}^{(k)} > 0$, total active mass $N_{\mathrm{tot}}^{(k)} := \sum_{j \in \mathcal{A}_k} N_j^{(k)} > 0$, ridge parameters $\tau_j \ge 0$, and leverage cap $\ell_{\max} \in (0, 1)$.

Define normalized center weights $a_{ji} := w_{ji}^{(k)} / N_j^{(k)} > 0$ on $\mathcal{I}_j^{(k)}$ ($\sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} = 1$, vector $a_j := (a_{ji})_{i \in \mathcal{I}_j^{(k)}}$), $W_j := \operatorname{diag}(a_j)$, local mean $\mu_j := \sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} x_i$, and restriction operator $E_j : \mathbb{R}^n \to \mathbb{R}^{k_j}$ onto $\mathcal{I}_j^{(k)}$. Define the aggregated observation weights and effective sample size
$$
w_{\cdot i}^{(k)} := \sum_{j \in \mathcal{A}_k} w_{ji}^{(k)} \quad (\text{setting } w_{ji}^{(k)} = 0 \text{ for } i \notin \mathcal{I}_j^{(k)}),
\qquad
n_{\mathrm{eff}}^{(k)} := \frac{(N_{\mathrm{tot}}^{(k)})^2}{\sum_{i=1}^n (w_{\cdot i}^{(k)})^2} \in [1, n],
\qquad
\mu_{\max}^{(k)} := \frac{\max_{1 \le i \le n} w_{\cdot i}^{(k)}}{N_{\mathrm{tot}}^{(k)}}.
$$
For any $Y \in \mathrm{St}(d, m)$, let $Z_j(Y) := (E_j X - \mathbf{1}\mu_j^\top) Y \in \mathbb{R}^{k_j \times m}$ with rows $z_{ji}^c(Y)^\top$ ($i \in \mathcal{I}_j^{(k)}$), $G_j(Y) := Z_j(Y)^\top W_j Z_j(Y) + \tau_j I_m$, and let $G_j(Y)^+$ denote $G_j(Y)^{-1}$ if $G_j(Y) \succ 0$ or its Moore–Penrose pseudoinverse when $\tau_j = 0$ and $Z_j(Y)$ is rank-deficient. Define the local-linear hat matrix, leverages, and capped leverage weights
$$
H_j(Y) := \mathbf{1} a_j^\top + Z_j(Y) G_j(Y)^+ Z_j(Y)^\top W_j \in \mathbb{R}^{k_j \times k_j},
\qquad
\ell_{ji}(Y) := [H_j(Y)]_{ii} = a_{ji} + a_{ji}\, z_{ji}^c(Y)^\top G_j(Y)^+ z_{ji}^c(Y),
$$
$$
\tilde{\ell}_{ji}(Y) := \min\bigl(\ell_{ji}(Y), \ell_{\max}\bigr),
\qquad
D_j(Y) := \operatorname{diag}\!\left(\frac{a_{ji}}{1 - \tilde{\ell}_{ji}(Y)}\right)_{i \in \mathcal{I}_j^{(k)}}.
$$
Note that $W_j^{1/2} H_j(Y) W_j^{-1/2} = P_{0,j} + P_{Z,j}(Y)$ is symmetric PSD with $0 \preceq P_{0,j} + P_{Z,j}(Y) \preceq I_{k_j}$ (proved in Part 2), so $0 \le \ell_{ji}(Y) \le 1$ and $0 \le \tilde{\ell}_{ji}(Y) \le \ell_{\max} < 1$. Define residuals $r_j(Y) := (I_{k_j} - H_j(Y)) E_j y = r_j^{\mathrm{sig}}(Y) + r_j^{\mathrm{noise}}(Y)$, where $r_j^{\mathrm{sig}}(Y) := (I_{k_j} - H_j(Y)) E_j f$ and $r_j^{\mathrm{noise}}(Y) := (I_{k_j} - H_j(Y)) E_j \varepsilon$, and define the `LOO1-WLS` objective and noise operator
$$
F_{\mathrm{LOO1}}^{(k)}(Y) := \sum_{j \in \mathcal{A}_k} N_j^{(k)} r_j(Y)^\top D_j(Y) r_j(Y),
\qquad
M_k(Y) := \sum_{j \in \mathcal{A}_k} N_j^{(k)} E_j^\top (I_{k_j} - H_j(Y))^\top D_j(Y) (I_{k_j} - H_j(Y)) E_j \in \mathbb{R}^{n \times n}.
$$

For Part 3 only, assume additionally that the weights $\{w_{ji}^{(k)}\}$, active centers $\mathcal{A}_k$, ridge $\{\tau_j\}$, and evaluation basis $Y \in \mathrm{St}(d, m)$ are **deterministic given $X$** (independent of $\varepsilon$ conditional on $X$, e.g., $k = 0$ or sample-split), and that conditional on $X$, $\varepsilon_1, \dots, \varepsilon_n$ are uncorrelated with mean zero and homoskedastic variance $\mathrm{Cov}(\varepsilon \mid X) = \sigma^2 I_n$ ($\sigma > 0$). (Parts 1 and 2 hold pathwise/deterministically for any fixed realization.)

---

## Statement

1. **Exact Quadratic-Form Decomposition:** For every $Y \in \mathrm{St}(d, m)$,
   $$
   F_{\mathrm{LOO1}}^{(k)}(Y) = S_k(Y) + 2 C_k(Y) + Q_k(Y),
   $$
   where
   $$
   S_k(Y) := \sum_{j \in \mathcal{A}_k} N_j^{(k)} r_j^{\mathrm{sig}}(Y)^\top D_j(Y) r_j^{\mathrm{sig}}(Y) \ge 0,
   \qquad
   C_k(Y) := \sum_{j \in \mathcal{A}_k} N_j^{(k)} r_j^{\mathrm{sig}}(Y)^\top D_j(Y) r_j^{\mathrm{noise}}(Y),
   \qquad
   Q_k(Y) := \varepsilon^\top M_k(Y) \varepsilon.
   $$

2. **Uniform PSD Operator Sandwich:** Deterministically for all $Y \in \mathrm{St}(d, m)$, $\tau_j \ge 0$, and $\ell_{\max} \in (0, 1)$,
   $$
   0 \preceq M_k(Y) \preceq \frac{1}{1 - \ell_{\max}} \operatorname{diag}\!\bigl(w_{\cdot 1}^{(k)}, \dots, w_{\cdot n}^{(k)}\bigr),
   $$
   and consequently
   $$
   \|M_k(Y)\|_{\mathrm{op}} \le \frac{\max_{1 \le i \le n} w_{\cdot i}^{(k)}}{1 - \ell_{\max}} = \frac{\mu_{\max}^{(k)} N_{\mathrm{tot}}^{(k)}}{1 - \ell_{\max}},
   \qquad
   \|M_k(Y)\|_F \le \frac{\|w_\cdot^{(k)}\|_2}{1 - \ell_{\max}} = \frac{N_{\mathrm{tot}}^{(k)}}{(1 - \ell_{\max})\sqrt{n_{\mathrm{eff}}^{(k)}}}.
   $$

3. **Conditional Cross-Term Variance Bound and Homoskedastic Noise-Factor Identity/Positivity:**
   Under the additional conditional-noise assumptions above:
   - (a) *Exact cross-term variance bound:*
     $$
     \mathrm{Var}_\varepsilon\bigl(C_k(Y) \mid X\bigr)
     \le \sigma^2 \|M_k(Y)\|_{\mathrm{op}}\, S_k(Y)
     \le \frac{\sigma^2 \mu_{\max}^{(k)} N_{\mathrm{tot}}^{(k)}}{1 - \ell_{\max}} S_k(Y).
     $$
   - (b) *Exact noise expectation and Fact-4 3-term identity:* $\mathbb{E}_\varepsilon[Q_k(Y) / N_{\mathrm{tot}}^{(k)} \mid X] = \sigma^2 \rho_k(Y)$, where $\rho_k(Y) := \operatorname{tr}(M_k(Y)) / N_{\mathrm{tot}}^{(k)} \in [0, (1 - \ell_{\max})^{-1}]$ satisfies
     $$
     \rho_k(Y) = 1 + \frac{1}{N_{\mathrm{tot}}^{(k)}} \sum_{j \in \mathcal{A}_k} N_j^{(k)} \!\left[ -\sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} \frac{\ell_{ji} - \tilde{\ell}_{ji}}{1 - \tilde{\ell}_{ji}} - \tau_j \sum_{i \in \mathcal{I}_j^{(k)}} a_{ji}^2 \|G_j(Y)^+ z_{ji}^c(Y)\|_2^2 + \sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} \frac{\tilde{\ell}_{ji}}{1 - \tilde{\ell}_{ji}} \Bigl(\sum_{l \in \mathcal{I}_j^{(k)}} H_{j,il}^2 - \ell_{ji}\Bigr) \right]
     $$
     (suppressing argument $Y$ inside the brackets). Moreover,
     $$
     \rho_k(Y) \ge \frac{1}{N_{\mathrm{tot}}^{(k)}} \sum_{j \in \mathcal{A}_k} N_j^{(k)} \Bigl(1 - \sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} \ell_{ji}(Y)\Bigr)_+^2,
     $$
     which is strictly positive whenever at least one active center $j \in \mathcal{A}_k$ satisfies $\max_{i \in \mathcal{I}_j^{(k)}} a_{ji} < (m + 1)^{-1}$.

---

## Proof

**Part 1.**
Note that the WLS residual is indeed $(I_{k_j} - H_j(Y)) E_j y$: since $a_j^\top \mathbf{1} = 1$ and $a_j^\top Z_j(Y) = 0$, the centered response is $E_j y - \mathbf{1}(a_j^\top E_j y) = (I_{k_j} - \mathbf{1} a_j^\top) E_j y$, and $Z_j(Y) G_j(Y)^+ Z_j(Y)^\top W_j (I_{k_j} - \mathbf{1} a_j^\top) = Z_j(Y) G_j(Y)^+ Z_j(Y)^\top W_j$. By linearity of $I_{k_j} - H_j(Y)$ on $E_j y = E_j f + E_j \varepsilon$, $r_j(Y) = r_j^{\mathrm{sig}}(Y) + r_j^{\mathrm{noise}}(Y)$. Expanding $r_j(Y)^\top D_j(Y) r_j(Y)$ and summing over $j \in \mathcal{A}_k$ gives $F_{\mathrm{LOO1}}^{(k)}(Y) = S_k(Y) + 2 C_k(Y) + Q_k(Y)$ with $S_k(Y) \ge 0$ (since $N_j^{(k)} > 0$ and $D_j(Y) \succ 0$).

**Part 2.**
Fix $j \in \mathcal{A}_k$ and write $W_j^{1/2} H_j(Y) W_j^{-1/2} = P_{0,j} + P_{Z,j}(Y)$, where
$$
P_{0,j} := (W_j^{1/2} \mathbf{1})(W_j^{1/2}\mathbf{1})^\top,
\qquad
P_{Z,j}(Y) := W_j^{1/2} Z_j(Y) \bigl(Z_j(Y)^\top W_j Z_j(Y) + \tau_j I_m\bigr)^+ Z_j(Y)^\top W_j^{1/2}.
$$
- Since $\|W_j^{1/2}\mathbf{1}\|_2^2 = \mathbf{1}^\top W_j \mathbf{1} = 1$, $P_{0,j}$ is a rank-1 orthogonal projector ($0 \preceq P_{0,j} \preceq I_{k_j}$).
- Since $Z_j(Y)$ is $W_j$-centered ($\mathbf{1}^\top W_j Z_j(Y) = 0$), $(W_j^{1/2}\mathbf{1})^\top (W_j^{1/2} Z_j(Y)) = 0$, so $P_{0,j} P_{Z,j}(Y) = P_{Z,j}(Y) P_{0,j} = 0$.
- Taking the thin SVD $W_j^{1/2} Z_j(Y) = U \Sigma V^\top$ with singular values $\sigma_r \ge 0$, we obtain $P_{Z,j}(Y) = U \operatorname{diag}\bigl(\frac{\sigma_r^2}{\sigma_r^2 + \tau_j}\bigr) U^\top$ (interpreting $0/0 := 0$ when $\tau_j = \sigma_r = 0$), so $0 \preceq P_{Z,j}(Y) \preceq I_{k_j}$.

Because $P_{0,j}$ and $P_{Z,j}(Y)$ are symmetric PSD contractions with orthogonal ranges, $0 \preceq P_{0,j} + P_{Z,j}(Y) \preceq I_{k_j}$, which also confirms $\ell_{ji}(Y) = [(P_{0,j} + P_{Z,j}(Y))]_{ii} \in [0, 1]$ and $0 \le \tilde{\ell}_{ji}(Y) \le \ell_{\max} < 1$. Hence $0 \preceq I_{k_j} - P_{0,j} - P_{Z,j}(Y) \preceq I_{k_j}$ and $W_j \preceq D_j(Y) \preceq (1 - \ell_{\max})^{-1} W_j$. For any $v \in \mathbb{R}^{k_j}$, setting $u := W_j^{1/2} v$ gives
$$
v^\top (I_{k_j} - H_j(Y))^\top D_j(Y) (I_{k_j} - H_j(Y)) v
\le \frac{1}{1 - \ell_{\max}} \bigl\|\bigl(I_{k_j} - P_{0,j} - P_{Z,j}(Y)\bigr) u\bigr\|_2^2
\le \frac{1}{1 - \ell_{\max}} \|u\|_2^2
= \frac{1}{1 - \ell_{\max}} v^\top W_j v.
$$
Since $N_j^{(k)} E_j^\top W_j E_j = \operatorname{diag}(w_{j1}^{(k)}, \dots, w_{jn}^{(k)})$, multiplying by $N_j^{(k)} > 0$ and summing over $j \in \mathcal{A}_k$ yields
$$
0 \preceq M_k(Y) \preceq \frac{1}{1 - \ell_{\max}} \operatorname{diag}\bigl(w_{\cdot 1}^{(k)}, \dots, w_{\cdot n}^{(k)}\bigr) =: B.
$$
Immediately $\|M_k(Y)\|_{\mathrm{op}} \le \|B\|_{\mathrm{op}} = \frac{\max_i w_{\cdot i}^{(k)}}{1 - \ell_{\max}} = \frac{\mu_{\max}^{(k)} N_{\mathrm{tot}}^{(k)}}{1 - \ell_{\max}}$. Furthermore, $0 \preceq M_k(Y) \preceq B$ implies $\operatorname{tr}(M_k(Y)^2) = \operatorname{tr}(M_k(Y)^{1/2} M_k(Y) M_k(Y)^{1/2}) \le \operatorname{tr}(M_k(Y)^{1/2} B M_k(Y)^{1/2}) = \operatorname{tr}(B^{1/2} M_k(Y) B^{1/2}) \le \operatorname{tr}(B^2)$, so $\|M_k(Y)\|_F \le \|B\|_F = \frac{\|w_\cdot^{(k)}\|_2}{1 - \ell_{\max}} = \frac{N_{\mathrm{tot}}^{(k)}}{(1 - \ell_{\max})\sqrt{n_{\mathrm{eff}}^{(k)}}}$. (Also $n_{\mathrm{eff}}^{(k)} \in [1, n]$ follows from $\sum_i (w_{\cdot i}^{(k)})^2 \le (\sum_i w_{\cdot i}^{(k)})^2 \le n \sum_i (w_{\cdot i}^{(k)})^2$.)

**Part 3.**
- (a) For each $j \in \mathcal{A}_k$, set $v_j := \sqrt{N_j^{(k)}} D_j(Y)^{1/2} r_j^{\mathrm{sig}}(Y) \in \mathbb{R}^{k_j}$ and $A_j := \sqrt{N_j^{(k)}} D_j(Y)^{1/2} (I_{k_j} - H_j(Y)) E_j \in \mathbb{R}^{k_j \times n}$. Stacking $v := [v_j]_{j \in \mathcal{A}_k}$ and $A := [A_j]_{j \in \mathcal{A}_k}$, we have $S_k(Y) = \|v\|_2^2$, $C_k(Y) = v^\top A \varepsilon = (A^\top v)^\top \varepsilon$, and
  $$
  A^\top A = \sum_{j \in \mathcal{A}_k} A_j^\top A_j = M_k(Y).
  $$
  Since $\mathrm{Cov}(\varepsilon \mid X) = \sigma^2 I_n$ and $(A, v)$ are deterministic given $X$,
  $$
  \mathrm{Var}_\varepsilon\bigl(C_k(Y) \mid X\bigr)
  = \sigma^2 \|A^\top v\|_2^2
  \le \sigma^2 \|A\|_{\mathrm{op}}^2 \|v\|_2^2
  = \sigma^2 \|M_k(Y)\|_{\mathrm{op}}\, S_k(Y),
  $$
  and Part 2 gives the second inequality.
- (b) Since $\mathrm{Cov}(\varepsilon \mid X) = \sigma^2 I_n$ and $M_k(Y)$ is deterministic given $X$, $\mathbb{E}_\varepsilon[Q_k(Y) \mid X] = \sigma^2 \operatorname{tr}(M_k(Y)) = \sigma^2 N_{\mathrm{tot}}^{(k)} \rho_k(Y)$. From Part 2, $0 \le \operatorname{tr}(M_k(Y)) \le \frac{1}{1-\ell_{\max}} \sum_{i=1}^n w_{\cdot i}^{(k)} = \frac{N_{\mathrm{tot}}^{(k)}}{1-\ell_{\max}}$, so $\rho_k(Y) \in [0, (1 - \ell_{\max})^{-1}]$.

  To derive the 3-term identity for $\operatorname{tr}(M_k(Y))$, fix $j \in \mathcal{A}_k$ and decompose $D_j(Y) = W_j + \widetilde{D}_j(Y)$, where $\widetilde{D}_j(Y) := \operatorname{diag}\bigl(a_{ji} \frac{\tilde{\ell}_{ji}}{1 - \tilde{\ell}_{ji}}\bigr)$. First, using $W_j^{1/2} H_j W_j^{-1/2} = P_{0,j} + P_{Z,j}$, $P_{0,j}^2 = P_{0,j}$, $P_{0,j} P_{Z,j} = 0$, and $P_{Z,j} - P_{Z,j}^2 = W_j^{1/2} Z_j (G_j^+ - G_j^+ (Z_j^\top W_j Z_j) G_j^+) Z_j^\top W_j^{1/2} = \tau_j W_j^{1/2} Z_j (G_j^+)^2 Z_j^\top W_j^{1/2}$ (verified from the thin SVD of $W_j^{1/2} Z_j$, including $\tau_j = 0$ where both sides vanish), we get
  $$
  \operatorname{tr}\!\bigl((I_{k_j} - H_j)^\top W_j (I_{k_j} - H_j)\bigr)
  = \operatorname{tr}\!\bigl(W_j(I_{k_j} - P_{0,j} - P_{Z,j}) - W_j(P_{Z,j} - P_{Z,j}^2)\bigr)
  = 1 - \sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} \ell_{ji} - \tau_j \sum_{i \in \mathcal{I}_j^{(k)}} a_{ji}^2 \|G_j^+ z_{ji}^c\|_2^2.
  $$
  Second, since $\sum_l (I_{k_j} - H_j)_{il}^2 = 1 - 2 H_{j,ii} + \sum_l H_{j,il}^2 = 1 - 2 \ell_{ji} + \sum_l H_{j,il}^2$,
  $$
  \operatorname{tr}\!\bigl((I_{k_j} - H_j)^\top \widetilde{D}_j (I_{k_j} - H_j)\bigr)
  = \sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} \frac{\tilde{\ell}_{ji}}{1 - \tilde{\ell}_{ji}} (1 - \ell_{ji})
  + \sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} \frac{\tilde{\ell}_{ji}}{1 - \tilde{\ell}_{ji}} \Bigl(\sum_{l \in \mathcal{I}_j^{(k)}} H_{j,il}^2 - \ell_{ji}\Bigr).
  $$
  Combining $\frac{\tilde{\ell}_{ji}(1 - \ell_{ji})}{1 - \tilde{\ell}_{ji}} - \ell_{ji} = -\frac{\ell_{ji} - \tilde{\ell}_{ji}}{1 - \tilde{\ell}_{ji}}$, multiplying by $N_j^{(k)} / N_{\mathrm{tot}}^{(k)}$, and summing over $j \in \mathcal{A}_k$ proves the 3-term identity.

  Finally, for the lower bound on $\rho_k(Y)$, $D_j(Y) \succeq W_j$ implies
  $$
  \operatorname{tr}(M_k(Y))
  \ge \sum_{j \in \mathcal{A}_k} N_j^{(k)} \operatorname{tr}\!\bigl(W_j^{1/2} A_j(Y)^2 W_j^{1/2}\bigr)
  = \sum_{j \in \mathcal{A}_k} N_j^{(k)} \|A_j(Y) W_j^{1/2}\|_F^2,
  $$
  where $A_j(Y) := I_{k_j} - P_{0,j} - P_{Z,j}(Y) \succeq 0$. By Cauchy–Schwarz in the Frobenius inner product and $\|W_j^{1/2}\|_F^2 = \operatorname{tr}(W_j) = 1$,
  $$
  \|A_j(Y) W_j^{1/2}\|_F
  = \|A_j(Y) W_j^{1/2}\|_F \|W_j^{1/2}\|_F
  \ge \langle A_j(Y) W_j^{1/2}, W_j^{1/2}\rangle_F
  = \operatorname{tr}\!\bigl(W_j (I_{k_j} - P_{0,j} - P_{Z,j}(Y))\bigr)
  = 1 - \sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} \ell_{ji}(Y).
  $$
  Squaring the nonnegative part and dividing by $N_{\mathrm{tot}}^{(k)}$ proves the lower bound. Since $\operatorname{rank}(P_{0,j} + P_{Z,j}(Y)) \le m + 1$ and $P_{0,j} + P_{Z,j}(Y) \preceq I_{k_j}$, we have $\sum_{i \in \mathcal{I}_j^{(k)}} \ell_{ji}(Y) = \operatorname{tr}(P_{0,j} + P_{Z,j}(Y)) \le m + 1$, whence $\sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} \ell_{ji}(Y) \le (m + 1) \max_i a_{ji} < 1$ whenever $\max_i a_{ji} < (m + 1)^{-1}$. $\square$

### L5: Ellipsoid Geometry, 5-Term Slope Decomposition & Bias-Variance Bounds
- **Verified Evidence:** `/home/papayka/Documents/AMI/Vlad_EDR/EDR_code/cogentic_runs/agy-weak-edr/rounds/r01/lemma_verif_1.md`
- **Promoted At:** 2026-11-30T01:00:54.026915+00:00

# Candidate Lemma 1: Finite-Sample Anisotropic Ellipsoid Geometry, 5-Term Slope Decomposition, and Per-Axis Bias–Variance Bounds

## Assumptions and Notation

Let $X = (x_1, \dots, x_n)^\top \in \mathbb{R}^{n \times d}$ be covariates and $y_i = f(x_i) + \varepsilon_i$ with $f(x) = g(B_\star^\top x)$, where $B_\star \in \mathrm{St}(d, m) = \{Y \in \mathbb{R}^{d \times m} : Y^\top Y = I_m\}$ ($1 \le m < d$) and $g \in C^2(\mathbb{R}^m)$.

Fix a radial kernel $K : [0, \infty) \to [0, 1]$ satisfying $K(0) = 1$, $K$ non-increasing, and $K(t) = 0$ for all $t \ge 1$ (e.g., $K(t) = (1 - t^2)_+$). Fix a basis $B_k = [b_{k,1}, \dots, b_{k,m}] \in \mathrm{St}(d, m)$ with projectors $P_{B_k} = B_k B_k^\top$ and $P_{B_k}^\perp = I_d - P_{B_k}$, anisotropy spectrum $1 = \ell_{k,1} \ge \dots \ge \ell_{k,m} > 0$, scalar bandwidth $h_k > 0$, orthogonal weight $\alpha_k \in [0, 1]$, and effective half-axes
$$
h_{k,a} := \frac{h_k}{\sqrt{\ell_{k,a}}} \quad (a \in \{1, \dots, m\}),
\qquad
h_{k,\perp} := \begin{cases} h_k / \alpha_k & \text{if } \alpha_k > 0, \\ +\infty & \text{if } \alpha_k = 0. \end{cases}
$$
For a center $c_j \in \mathbb{R}^d$, define the anisotropic squared Mahalanobis argument and kernel weights
$$
t_{ji} := \sum_{a=1}^m \frac{\langle b_{k,a}, x_i - c_j\rangle^2}{h_{k,a}^2} + \frac{\alpha_k^2}{h_k^2} \|P_{B_k}^\perp (x_i - c_j)\|_2^2,
\qquad
w_{ji} := K(t_{ji}) \in [0, 1].
$$
Assume center $j$ is active: $\mathcal{I}_j := \{i \in \{1, \dots, n\} : w_{ji} > 0\}$ has $k_j := |\mathcal{I}_j| \ge 1$ and $N_j := \sum_{i \in \mathcal{I}_j} w_{ji} > 0$. Define normalized weights $a_{ji} := w_{ji}/N_j > 0$ ($\sum_{i \in \mathcal{I}_j} a_{ji} = 1$), $a_{j,\max} := \max_{i \in \mathcal{I}_j} a_{ji}$, local mean $\mu_j := \sum_{i \in \mathcal{I}_j} a_{ji} x_i$, and local covariance $\Sigma_j := \sum_{i \in \mathcal{I}_j} a_{ji}(x_i - \mu_j)(x_i - \mu_j)^\top$.

For any $Y \in \mathrm{St}(d, m)$ and ridge $\tau_j \ge 0$, define $z_{ji}(Y) := Y^\top(x_i - \mu_j)$, $\Sigma_j(Y) := Y^\top \Sigma_j Y = \sum_{i \in \mathcal{I}_j} a_{ji} z_{ji}(Y) z_{ji}(Y)^\top$, and $G_j(Y) := \Sigma_j(Y) + \tau_j I_m$. Assume $G_j(Y) \succ 0$. Let $\bar{y}_j := \sum_{i \in \mathcal{I}_j} a_{ji} y_i$, $\tilde{y}_{ji} := y_i - \bar{y}_j$, and define the local-linear slope vector
$$
c_j(Y) := G_j(Y)^{-1} \sum_{i \in \mathcal{I}_j} a_{ji} z_{ji}(Y) \tilde{y}_{ji} \in \mathbb{R}^m.
$$
Let $\bar{z}_j^\star := B_\star^\top \mu_j$, $\Delta_{ji}^\star := B_\star^\top(x_i - \mu_j)$, $\gamma_j(Y) := Y^\top B_\star \nabla g(\bar{z}_j^\star)$, and define the integral Taylor remainder
$$
\rho_{ji} := g(B_\star^\top x_i) - g(\bar{z}_j^\star) - \nabla g(\bar{z}_j^\star)^\top \Delta_{ji}^\star
= \int_0^1 (1 - s)\, (\Delta_{ji}^\star)^\top \nabla^2 g(\bar{z}_j^\star + s \Delta_{ji}^\star)\, \Delta_{ji}^\star \, ds.
$$
Write $\|\sin\Theta(Y, B_\star)\|_2 := \|P_Y^\perp B_\star\|_2$ where $P_Y^\perp = I_d - Y Y^\top$, and let $e_a \in \mathbb{R}^m$ be the $a$-th standard basis vector.

For Part 3 only, assume additionally that $(c_j, B_k, \ell_k, h_k, \alpha_k, \tau_j, Y)$ — and hence $\{w_{ji}\}$ and $\mathcal{I}_j$ — are deterministic functions of $X$ (independent of $\varepsilon$ conditional on $X$), and that conditional on $X$, $\mathbb{E}[\varepsilon_i \mid X] = 0$ and $\mathrm{Cov}(\varepsilon_i, \varepsilon_r \mid X) = \sigma_i^2 \delta_{ir}$ with $0 < \sigma_{j,\min}^2 \le \sigma_i^2 \le \sigma_{j,\max}^2$ for all $i \in \mathcal{I}_j$. (Parts 1 and 2 hold pathwise for any fixed realization.)

---

## Statement

1. **Deterministic Ellipsoid Geometry and Effective Sample Size:**
   - (a) $N_j \le n_{\mathrm{eff}, j} := \bigl(\sum_{i \in \mathcal{I}_j} a_{ji}^2\bigr)^{-1} \le k_j$.
   - (b) For every $i \in \mathcal{I}_j$ and $a \in \{1, \dots, m\}$,
     $$
     |\langle b_{k,a}, x_i - c_j\rangle| < h_{k,a}, \qquad
     |z_{ji,a}(B_k)| = |\langle b_{k,a}, x_i - \mu_j\rangle| < 2 h_{k,a},
     $$
     and if $\alpha_k > 0$, $\|P_{B_k}^\perp (x_i - c_j)\|_2 < h_{k,\perp}$ and $\|P_{B_k}^\perp (x_i - \mu_j)\|_2 < 2 h_{k,\perp}$.
   - (c) $\sum_{a=1}^m \frac{\Sigma_{j,aa}(B_k)}{h_{k,a}^2} + \frac{\alpha_k^2}{h_k^2} \operatorname{tr}\!\bigl(P_{B_k}^\perp \Sigma_j\bigr) < 1$. In particular, $\Sigma_{j,aa}(B_k) < h_{k,a}^2 = h_k^2 / \ell_{k,a}$ for every $a \in \{1, \dots, m\}$.

2. **Exact 5-Term Decomposition and Coordinate-Wise Bias Bounds:**
   - (a) For any $Y \in \mathrm{St}(d, m)$ with $G_j(Y) \succ 0$,
     $$
     c_j(Y) = \gamma_j(Y) + b_{j,\mathrm{ridge}} + b_{j,\mathrm{leak}} + b_{j,\mathrm{curv}} + \eta_j(Y),
     $$
     where $g_{j,\perp} := P_Y^\perp B_\star \nabla g(\bar{z}_j^\star)$ and
     $$
     b_{j,\mathrm{ridge}} := -\tau_j G_j(Y)^{-1} \gamma_j(Y), \qquad
     b_{j,\mathrm{leak}} := G_j(Y)^{-1} \sum_{i \in \mathcal{I}_j} a_{ji} z_{ji}(Y)\, g_{j,\perp}^\top (x_i - \mu_j),
     $$
     $$
     b_{j,\mathrm{curv}} := G_j(Y)^{-1} \sum_{i \in \mathcal{I}_j} a_{ji} z_{ji}(Y)\, \rho_{ji}, \qquad
     \eta_j(Y) := G_j(Y)^{-1} \sum_{i \in \mathcal{I}_j} a_{ji} z_{ji}(Y)\, \varepsilon_i.
     $$
   - (b) For every axis $a \in \{1, \dots, m\}$ with $v_{j,a} := G_j(Y)^{-1} e_a$:
     - *Ridge bias:* $|b_{j,\mathrm{ridge}, a}| \le \tau_j \sqrt{[G_j(Y)^{-1}]_{aa}}\, \|G_j(Y)^{-1/2} \gamma_j(Y)\|_2 \le \frac{\tau_j}{\lambda_{\min}(G_j(Y))} \|\gamma_j(Y)\|_2$.
     - *Misalignment leakage bias:*
       $$
       |b_{j,\mathrm{leak}, a}| \le \sqrt{[G_j(Y)^{-1}]_{aa}}\, \sqrt{g_{j,\perp}^\top \Sigma_j g_{j,\perp}}.
       $$
       In particular, for $Y = B_k$ and $\alpha_k > 0$, $g_{j,\perp}^\top \Sigma_j g_{j,\perp} \le \|g_{j,\perp}\|_2^2 h_{k,\perp}^2 \le \|\sin\Theta(B_k, B_\star)\|_2^2 \|\nabla g(\bar{z}_j^\star)\|_2^2\, h_{k,\perp}^2$.
     - *Local-linear curvature bias:*
       $$
       |b_{j,\mathrm{curv}, a}| \le \sqrt{v_{j,a}^\top \Sigma_j(Y) v_{j,a}} \sqrt{\sum_{i \in \mathcal{I}_j} a_{ji} \rho_{ji}^2}
       \le \sqrt{[G_j(Y)^{-1}]_{aa}} \sqrt{\sum_{i \in \mathcal{I}_j} a_{ji} \rho_{ji}^2}.
       $$
       When $Y = B_k = B_\star$:
       - If $\|\nabla^2 g(z)\|_2 \le L_2$ on $\mathrm{conv}\{B_\star^\top x_i : i \in \mathcal{I}_j\}$ ($L_2 \ge 0$), then
         $$
         |b_{j,\mathrm{curv}, a}| \le L_2 \sqrt{[G_j(B_k)^{-1}]_{aa}} \sum_{q=1}^m h_{k,q} \sqrt{\Sigma_{j,qq}(B_k)}
         \le L_2 \sqrt{[G_j(B_k)^{-1}]_{aa}} \sum_{q=1}^m h_{k,q}^2.
         $$
       - If $g(z) = \sum_{q=1}^m g_q(z_q)$ is additive with $\sup_{z_q \in \mathrm{conv}\{b_{\star,q}^\top x_i : i \in \mathcal{I}_j\}} |g_q''(z_q)| \le L_{2,q}$ ($L_{2,q} \ge 0$), then
         $$
         |b_{j,\mathrm{curv}, a}| \le \sqrt{[G_j(B_k)^{-1}]_{aa}} \sum_{q=1}^m L_{2,q}\, h_{k,q}\, \sqrt{\Sigma_{j,qq}(B_k)}
         \le \sqrt{[G_j(B_k)^{-1}]_{aa}} \sum_{q=1}^m L_{2,q}\, h_{k,q}^2.
         $$

3. **Finite-Sample Conditional Slope Variance and Gram-Inverse Bounds:**
   Under the additional conditional-noise assumptions above, define $V_{j,a}(Y) := \mathrm{Var}(c_{j,a}(Y) \mid X)$ and $\mathrm{SNR}_{j,a}^2(Y) := \gamma_{j,a}(Y)^2 / V_{j,a}(Y)$ (whenever $V_{j,a}(Y) > 0$). Then:
   - (a) *Exact variance and upper bound:*
     $$
     V_{j,a}(Y) = \sum_{i \in \mathcal{I}_j} a_{ji}^2 \sigma_i^2 (v_{j,a}^\top z_{ji}(Y))^2
     \le \sigma_{j,\max}^2\, a_{j,\max}\, v_{j,a}^\top \Sigma_j(Y) v_{j,a}
     \le \frac{\sigma_{j,\max}^2}{N_j} [G_j(Y)^{-1}]_{aa}.
     $$
   - (b) *Deterministic lower bounds on variance:*
     - Whenever $v_{j,a}^\top \Sigma_j(Y) v_{j,a} > 0$ (equivalently $\sum_{i \in \mathcal{I}_j} (v_{j,a}^\top z_{ji}(Y))^2 > 0$),
       $$
       V_{j,a}(Y) \ge \sigma_{j,\min}^2 \frac{(v_{j,a}^\top \Sigma_j(Y) v_{j,a})^2}{\sum_{i \in \mathcal{I}_j} (v_{j,a}^\top z_{ji}(Y))^2}.
       $$
     - For any $\delta \in (0, 1)$, letting $\mathcal{S}_j(\delta) := \{i \in \mathcal{I}_j : w_{ji} \ge \delta\}$,
       $$
       V_{j,a}(Y) \ge \frac{\sigma_{j,\min}^2\, \delta}{N_j} \left(v_{j,a}^\top \Sigma_j(Y) v_{j,a} - \sum_{i \in \mathcal{I}_j \setminus \mathcal{S}_j(\delta)} a_{ji} (v_{j,a}^\top z_{ji}(Y))^2\right).
       $$
   - (c) *Deterministic Gram-inverse lower bounds at $Y = B_k$:*
     $$
     [G_j(B_k)^{-1}]_{aa} \ge \frac{1}{\Sigma_{j,aa}(B_k) + \tau_j} > \frac{\ell_{k,a}}{h_k^2 + \tau_j \ell_{k,a}},
     $$
     and
     $$
     v_{j,a}^\top \Sigma_j(B_k) v_{j,a}
     \ge \frac{\lambda_{\min}(\Sigma_j(B_k))}{\lambda_{\min}(\Sigma_j(B_k)) + \tau_j} \cdot \frac{1}{\Sigma_{j,aa}(B_k) + \tau_j}
     \ge \frac{\lambda_{\min}(\Sigma_j(B_k))}{\lambda_{\min}(\Sigma_j(B_k)) + \tau_j} \cdot \frac{\ell_{k,a}}{h_k^2 + \tau_j \ell_{k,a}},
     $$
     where when $\tau_j = 0$, $G_j(B_k) = \Sigma_j(B_k) \succ 0$ implies $\lambda_{\min}(\Sigma_j(B_k)) > 0$ and the ratio equals $1$.

---

## Proof

**Part 1.**
- (a) Since $0 < w_{ji} \le 1$ on $\mathcal{I}_j$, we have $w_{ji}^2 \le w_{ji}$, so $\sum_{i \in \mathcal{I}_j} w_{ji}^2 \le \sum_{i \in \mathcal{I}_j} w_{ji} = N_j$. Dividing by $N_j^2$ gives $\sum_{i \in \mathcal{I}_j} a_{ji}^2 \le 1/N_j$, hence $n_{\mathrm{eff}, j} \ge N_j$. By Cauchy–Schwarz, $1 = (\sum_{i \in \mathcal{I}_j} a_{ji})^2 \le k_j \sum_{i \in \mathcal{I}_j} a_{ji}^2$, giving $n_{\mathrm{eff}, j} \le k_j$.
- (b) For every $i \in \mathcal{I}_j$, $w_{ji} = K(t_{ji}) > 0$ implies $t_{ji} < 1$ because $K(t) = 0$ for $t \ge 1$. Since every summand in $t_{ji}$ is nonnegative, $\langle b_{k,a}, x_i - c_j\rangle^2 / h_{k,a}^2 \le t_{ji} < 1$ and (when $\alpha_k > 0$) $\|P_{B_k}^\perp(x_i - c_j)\|_2^2 / h_{k,\perp}^2 \le t_{ji} < 1$, proving the bounds centered at $c_j$. Because $\mu_j = \sum_{i \in \mathcal{I}_j} a_{ji} x_i$ is a convex combination of $\{x_i : i \in \mathcal{I}_j\}$, $|\langle b_{k,a}, \mu_j - c_j\rangle| \le \sum_{i \in \mathcal{I}_j} a_{ji} |\langle b_{k,a}, x_i - c_j\rangle| < h_{k,a}$, and similarly $\|P_{B_k}^\perp(\mu_j - c_j)\|_2 < h_{k,\perp}$ when $\alpha_k > 0$. By the triangle inequality, $|z_{ji,a}(B_k)| \le |\langle b_{k,a}, x_i - c_j\rangle| + |\langle b_{k,a}, \mu_j - c_j\rangle| < 2 h_{k,a}$ and $\|P_{B_k}^\perp(x_i - \mu_j)\|_2 < 2 h_{k,\perp}$.
- (c) For any vector sequence $\{u_i\}_{i \in \mathcal{I}_j}$ with $\bar{u} = \sum_{i \in \mathcal{I}_j} a_{ji} u_i$, $\sum_{i \in \mathcal{I}_j} a_{ji}\|u_i - \bar{u}\|_2^2 = \sum_{i \in \mathcal{I}_j} a_{ji}\|u_i\|_2^2 - \|\bar{u}\|_2^2 \le \sum_{i \in \mathcal{I}_j} a_{ji}\|u_i\|_2^2$. Applying this to $u_i = \langle b_{k,a}, x_i - c_j\rangle$ ($a \in \{1, \dots, m\}$) and $u_i = P_{B_k}^\perp(x_i - c_j)$ gives
  $$
  \sum_{a=1}^m \frac{\Sigma_{j,aa}(B_k)}{h_{k,a}^2} + \frac{\alpha_k^2}{h_k^2}\operatorname{tr}(P_{B_k}^\perp \Sigma_j)
  \le \sum_{i \in \mathcal{I}_j} a_{ji} t_{ji}
  < \sum_{i \in \mathcal{I}_j} a_{ji} = 1,
  $$
  since $t_{ji} < 1$ for every $i \in \mathcal{I}_j$ and $\sum_{i \in \mathcal{I}_j} a_{ji} = 1$. As every term on the left is nonnegative, $\Sigma_{j,aa}(B_k) < h_{k,a}^2$ follows.

**Part 2.**
- (a) Since $\sum_{i \in \mathcal{I}_j} a_{ji} z_{ji}(Y) = Y^\top \sum_{i \in \mathcal{I}_j} a_{ji}(x_i - \mu_j) = 0$, any constant independent of $i$ drops out of $\sum_{i \in \mathcal{I}_j} a_{ji} z_{ji}(Y) \tilde{y}_{ji}$; in particular, writing $\bar{f}_j := \sum_{i \in \mathcal{I}_j} a_{ji} g(B_\star^\top x_i)$ and $\bar{\varepsilon}_j := \sum_{i \in \mathcal{I}_j} a_{ji} \varepsilon_i$, the constant $g(\bar{z}_j^\star) - \bar{f}_j - \bar{\varepsilon}_j$ cancels. Substituting $g(B_\star^\top x_i) = g(\bar{z}_j^\star) + \nabla g(\bar{z}_j^\star)^\top \Delta_{ji}^\star + \rho_{ji}$ and decomposing $I_d = P_Y + P_Y^\perp$ so that $\Delta_{ji}^\star = B_\star^\top Y z_{ji}(Y) + B_\star^\top P_Y^\perp(x_i - \mu_j)$ gives
  $$
  \sum_{i \in \mathcal{I}_j} a_{ji} z_{ji}(Y) \tilde{y}_{ji}
  = \Sigma_j(Y) \gamma_j(Y) + \sum_{i \in \mathcal{I}_j} a_{ji} z_{ji}(Y)\bigl(g_{j,\perp}^\top(x_i - \mu_j) + \rho_{ji} + \varepsilon_i\bigr).
  $$
  Left-multiplying by $G_j(Y)^{-1}$ and using $G_j(Y)^{-1} \Sigma_j(Y) = I_m - \tau_j G_j(Y)^{-1}$ yields the 5-term decomposition.
- (b) For $b_{j,\mathrm{ridge}, a} = -\tau_j e_a^\top G_j(Y)^{-1} \gamma_j(Y)$, Cauchy–Schwarz in the $G_j(Y)^{-1}$ inner product gives
  $$
  |b_{j,\mathrm{ridge}, a}|
  \le \tau_j \sqrt{e_a^\top G_j(Y)^{-1} e_a} \sqrt{\gamma_j(Y)^\top G_j(Y)^{-1} \gamma_j(Y)}
  = \tau_j \sqrt{[G_j(Y)^{-1}]_{aa}}\, \|G_j(Y)^{-1/2} \gamma_j(Y)\|_2,
  $$
  and $\|G_j(Y)^{-1}\|_2 = \lambda_{\min}(G_j(Y))^{-1}$ yields $\le \frac{\tau_j}{\lambda_{\min}(G_j(Y))} \|\gamma_j(Y)\|_2$.

  Next, for any scalar sequence $\{u_i\}_{i \in \mathcal{I}_j}$, Cauchy–Schwarz under probability weights $\{a_{ji}\}$ gives
  $$
  \left|\sum_{i \in \mathcal{I}_j} a_{ji} (v_{j,a}^\top z_{ji}(Y)) u_i\right|
  \le \sqrt{\sum_{i \in \mathcal{I}_j} a_{ji} (v_{j,a}^\top z_{ji}(Y))^2} \sqrt{\sum_{i \in \mathcal{I}_j} a_{ji} u_i^2}
  = \sqrt{v_{j,a}^\top \Sigma_j(Y) v_{j,a}} \sqrt{\sum_{i \in \mathcal{I}_j} a_{ji} u_i^2}.
  $$
  Since $0 \preceq \Sigma_j(Y) \preceq G_j(Y)$, we have $v_{j,a}^\top \Sigma_j(Y) v_{j,a} \le v_{j,a}^\top G_j(Y) v_{j,a} = [G_j(Y)^{-1}]_{aa}$.
  - Taking $u_i = g_{j,\perp}^\top(x_i - \mu_j)$ yields $\sum_{i \in \mathcal{I}_j} a_{ji} u_i^2 = g_{j,\perp}^\top \Sigma_j g_{j,\perp}$, proving the leakage bound. For $Y = B_k$ and $\alpha_k > 0$, $g_{j,\perp} \in \mathrm{ran}(P_{B_k}^\perp)$, so
    $$
    g_{j,\perp}^\top \Sigma_j g_{j,\perp}
    = g_{j,\perp}^\top (P_{B_k}^\perp \Sigma_j P_{B_k}^\perp) g_{j,\perp}
    \le \|g_{j,\perp}\|_2^2 \operatorname{tr}(P_{B_k}^\perp \Sigma_j)
    \le \|g_{j,\perp}\|_2^2 h_{k,\perp}^2
    $$
    by Part 1(c), and $\|g_{j,\perp}\|_2 = \|P_{B_k}^\perp B_\star \nabla g(\bar{z}_j^\star)\|_2 \le \|P_{B_k}^\perp B_\star\|_2 \|\nabla g(\bar{z}_j^\star)\|_2 = \|\sin\Theta(B_k, B_\star)\|_2 \|\nabla g(\bar{z}_j^\star)\|_2$.
  - Taking $u_i = \rho_{ji}$ gives the general curvature bound. When $Y = B_k = B_\star$, we have $\Delta_{ji}^\star = z_{ji}(B_k)$. In the additive case, $|\rho_{ji}| \le \frac{1}{2}\sum_{q=1}^m L_{2,q} z_{ji,q}(B_k)^2$, so by Minkowski's inequality in $L^2(a_j)$ and Part 1(b) ($|z_{ji,q}(B_k)| < 2 h_{k,q} \implies z_{ji,q}(B_k)^4 \le 4 h_{k,q}^2 z_{ji,q}(B_k)^2$),
    $$
    \sqrt{\sum_{i \in \mathcal{I}_j} a_{ji} \rho_{ji}^2}
    \le \frac{1}{2} \sum_{q=1}^m L_{2,q} \sqrt{\sum_{i \in \mathcal{I}_j} a_{ji} z_{ji,q}(B_k)^4}
    \le \sum_{q=1}^m L_{2,q}\, h_{k,q} \sqrt{\Sigma_{j,qq}(B_k)}
    \le \sum_{q=1}^m L_{2,q}\, h_{k,q}^2,
    $$
    using Part 1(c) ($\Sigma_{j,qq}(B_k) < h_{k,q}^2$). The general $L_2$ case follows identically from $|\rho_{ji}| \le \frac{L_2}{2}\|z_{ji}(B_k)\|_2^2 = \frac{L_2}{2}\sum_{q=1}^m z_{ji,q}(B_k)^2$.

**Part 3.**
- (a) By Part 2(a), $c_{j,a}(Y) - \mathbb{E}[c_{j,a}(Y) \mid X] = \eta_{j,a}(Y) = \sum_{i \in \mathcal{I}_j} a_{ji} (v_{j,a}^\top z_{ji}(Y)) \varepsilon_i$ (as weights and $z_{ji}(Y)$ are deterministic given $X$). By conditional uncorrelatedness of $\{\varepsilon_i\}$,
  $$
  V_{j,a}(Y) = \sum_{i \in \mathcal{I}_j} a_{ji}^2 \sigma_i^2 (v_{j,a}^\top z_{ji}(Y))^2
  \le \sigma_{j,\max}^2 a_{j,\max} \sum_{i \in \mathcal{I}_j} a_{ji} (v_{j,a}^\top z_{ji}(Y))^2
  = \sigma_{j,\max}^2 a_{j,\max} (v_{j,a}^\top \Sigma_j(Y) v_{j,a}).
  $$
  Since $w_{ji} \le 1$, $a_{j,\max} = \max_i w_{ji}/N_j \le 1/N_j$, and $v_{j,a}^\top \Sigma_j(Y) v_{j,a} \le [G_j(Y)^{-1}]_{aa}$, giving the upper bound.
- (b) Whenever $v_{j,a}^\top \Sigma_j(Y) v_{j,a} > 0$, Cauchy–Schwarz on $\mathcal{I}_j$ yields
  $$
  \bigl(v_{j,a}^\top \Sigma_j(Y) v_{j,a}\bigr)^2
  = \left(\sum_{i \in \mathcal{I}_j} \bigl(a_{ji} |v_{j,a}^\top z_{ji}(Y)|\bigr) \cdot |v_{j,a}^\top z_{ji}(Y)|\right)^2
  \le \left(\sum_{i \in \mathcal{I}_j} a_{ji}^2 (v_{j,a}^\top z_{ji}(Y))^2\right)\left(\sum_{i \in \mathcal{I}_j} (v_{j,a}^\top z_{ji}(Y))^2\right),
  $$
  where the second factor on the right is $> 0$ because $\sum_{i \in \mathcal{I}_j} a_{ji}(v_{j,a}^\top z_{ji}(Y))^2 = v_{j,a}^\top \Sigma_j(Y) v_{j,a} > 0$. Multiplying by $\sigma_{j,\min}^2$ gives the first lower bound. For the second, on $\mathcal{S}_j(\delta)$ we have $a_{ji} = w_{ji}/N_j \ge \delta/N_j$, so
  $$
  V_{j,a}(Y)
  \ge \sigma_{j,\min}^2 \sum_{i \in \mathcal{S}_j(\delta)} a_{ji}^2 (v_{j,a}^\top z_{ji}(Y))^2
  \ge \frac{\sigma_{j,\min}^2 \delta}{N_j} \left(v_{j,a}^\top \Sigma_j(Y) v_{j,a} - \sum_{i \in \mathcal{I}_j \setminus \mathcal{S}_j(\delta)} a_{ji} (v_{j,a}^\top z_{ji}(Y))^2\right).
  $$
- (c) Since $G_j(B_k) \succ 0$, Cauchy–Schwarz gives
  $$
  1 = \bigl(e_a^\top G_j(B_k)^{1/2} G_j(B_k)^{-1/2} e_a\bigr)^2 \le \bigl(e_a^\top G_j(B_k) e_a\bigr)\bigl(e_a^\top G_j(B_k)^{-1} e_a\bigr) = (\Sigma_{j,aa}(B_k) + \tau_j)[G_j(B_k)^{-1}]_{aa}.
  $$
  Because $G_j(B_k) \succ 0$, $\Sigma_{j,aa}(B_k) + \tau_j > 0$, and by Part 1(c), $\Sigma_{j,aa}(B_k) + \tau_j < h_k^2/\ell_{k,a} + \tau_j$, giving $[G_j(B_k)^{-1}]_{aa} \ge (\Sigma_{j,aa}(B_k)+\tau_j)^{-1} > \ell_{k,a}/(h_k^2 + \tau_j \ell_{k,a})$. Finally, if $\tau_j = 0$, then $G_j(B_k) = \Sigma_j(B_k) \succ 0$ and $v_{j,a}^\top \Sigma_j(B_k) v_{j,a} = [G_j(B_k)^{-1}]_{aa}$, matching the bound with ratio $1$. If $\tau_j > 0$, write $G_j(B_k)^{-1} \Sigma_j(B_k) G_j(B_k)^{-1} = G_j(B_k)^{-1} - \tau_j G_j(B_k)^{-2}$. Since $G_j(B_k)^{-2} \preceq \lambda_{\min}(G_j(B_k))^{-1} G_j(B_k)^{-1}$ and $\lambda_{\min}(G_j(B_k)) = \lambda_{\min}(\Sigma_j(B_k)) + \tau_j > 0$,
  $$
  G_j(B_k)^{-1} \Sigma_j(B_k) G_j(B_k)^{-1}
  \succeq \left(1 - \frac{\tau_j}{\lambda_{\min}(\Sigma_j(B_k)) + \tau_j}\right) G_j(B_k)^{-1}
  = \frac{\lambda_{\min}(\Sigma_j(B_k))}{\lambda_{\min}(\Sigma_j(B_k)) + \tau_j} G_j(B_k)^{-1}.
  $$
  Taking the $(a, a)$ diagonal entry and applying the bound on $[G_j(B_k)^{-1}]_{aa}$ (noting equality $0 \ge 0$ when $\lambda_{\min}(\Sigma_j(B_k)) = 0$) completes the proof. $\square$

## Excluded Dead Ends & Counterexamples

### D1: Unregularized single-scale Gr(d,m) epsilon-net fails when d-m > 2*N_loc or ||E||_F -> 0
- **Summary:** When d-m > 2*N_loc, Z_j(Y0) can be rank-deficient (sigma_min=0) breaking unregularized Lipschitz nets; a single fixed-scale eps-net cannot prove homogeneous ||E||_F -> 0 bounds.
- **Evidence:** `/home/papayka/Documents/AMI/Vlad_EDR/EDR_code/cogentic_runs/agy-weak-edr/rounds/r01/scripts/verify_p2.py`
- **Recorded At:** 2026-11-30T00:58:10.963160+00:00

### D2: Fixed-N_loc orthogonal bandwidth h_perp << 1 assumption is false
- **Summary:** Under Gaussian design at fixed N_loc, shrinking h_k forces alpha_k -> 0 and h_{k,perp} = h_k/alpha_k >= 1 (often >> 1), refuting h_perp << 1 expansions.
- **Evidence:** `/home/papayka/Documents/AMI/Vlad_EDR/EDR_code/cogentic_runs/agy-weak-edr/rounds/r01/scripts/verify_p3.py`
- **Recorded At:** 2026-11-30T00:58:11.011283+00:00

### D3: O(1/n) Frobenius bound on rank-1 mean-subtraction difference M_k^(0)/N_tot^(k) - M_r^(0)/N_tot^(r) is false
- **Summary:** With omega_{k,r}=0 and mu_max=1/n, ||M_k^(0)/N_tot^(k) - M_r^(0)/N_tot^(r)||_F = Theta(1/sqrt(n)), violating O(1/n) by Theta(sqrt(n)).
- **Evidence:** `/home/papayka/Documents/AMI/Vlad_EDR/EDR_code/cogentic_runs/agy-weak-edr/rounds/r01/scripts/verify_p3.py`
- **Recorded At:** 2026-11-30T00:58:11.056130+00:00

