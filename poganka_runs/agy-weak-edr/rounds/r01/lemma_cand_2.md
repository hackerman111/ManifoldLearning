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
