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
