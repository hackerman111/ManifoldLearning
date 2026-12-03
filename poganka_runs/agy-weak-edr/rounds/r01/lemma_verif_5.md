# Isolated Lemma Re-Verification: `lemma_cand_5.md`

VERDICT: PASS

## Audit Summary
`lemma_cand_5.md` is completely self-contained, aligns with the notation of `problem.md`, and every statement and proof step in Parts 1, 2, 3(a), and 3(b) is mathematically rigorous. All identities, PSD inequalities, norm bounds, and edge cases ($\tau_j = 0$, rank-deficient $Z_j(Y)$, $k_j = 1$, mixed ridge parameters) were verified analytically and cross-checked numerically in Python across 60 random and degenerate test instances (max error $< 10^{-10}$).

## Line-by-Line Verification

1. **Assumptions & Notation (L5–L33):**
   - All quantities ($N_j^{(k)}, N_{\mathrm{tot}}^{(k)}, W_j, \mu_j, E_j, w_{\cdot i}^{(k)}, n_{\mathrm{eff}}^{(k)}, \mu_{\max}^{(k)}, Z_j(Y), G_j(Y), G_j(Y)^+, H_j(Y), \ell_{ji}(Y), \tilde{\ell}_{ji}(Y), D_j(Y), M_k(Y)$) are explicitly defined with no hidden context.
   - Because $a_{ji} > 0$ on $\mathcal{I}_j^{(k)}$ with $\sum_{i \in \mathcal{I}_j^{(k)}} a_{ji} = 1$, $W_j \succ 0$ is invertible, so $W_j^{\pm 1/2}$ are well-defined.
   - Since $w_{\cdot i}^{(k)} \ge 0$ and $\sum_{i=1}^n w_{\cdot i}^{(k)} = N_{\mathrm{tot}}^{(k)} > 0$, $\sum_i (w_{\cdot i}^{(k)})^2 \le (N_{\mathrm{tot}}^{(k)})^2 \le n \sum_i (w_{\cdot i}^{(k)})^2$, confirming $n_{\mathrm{eff}}^{(k)} \in [1, n]$.
   - Conditional independence of $\{w_{ji}^{(k)}\}, \mathcal{A}_k, \{\tau_j\}, Y$ from $\varepsilon$ given $X$, plus $\mathbb{E}[\varepsilon \mid X] = 0$ and $\mathrm{Cov}(\varepsilon \mid X) = \sigma^2 I_n$, are explicitly isolated to Part 3; Parts 1–2 are purely deterministic/pathwise.

2. **Part 1 — Exact Quadratic-Form Decomposition (L39–L50, L85–L86):**
   - Verified $a_j^\top Z_j(Y) = 0$, so $Z_j(Y) G_j(Y)^+ Z_j(Y)^\top W_j (I_{k_j} - \mathbf{1} a_j^\top) = Z_j(Y) G_j(Y)^+ Z_j(Y)^\top W_j$, confirming the WLS residual is $(I_{k_j} - H_j(Y)) E_j y$ and matches `problem.md` (L28–L40).
   - Linearity of $I_{k_j} - H_j(Y)$ and symmetry/positivity of $D_j(Y)$ yield $F_{\mathrm{LOO1}}^{(k)}(Y) = S_k(Y) + 2 C_k(Y) + Q_k(Y)$ with $S_k(Y) \ge 0$ and $Q_k(Y) = \varepsilon^\top M_k(Y) \varepsilon$. Valid.

3. **Part 2 — Uniform PSD Operator Sandwich (L52–L61, L88–L110):**
   - Similarity transform $W_j^{1/2} H_j(Y) W_j^{-1/2} = P_{0,j} + P_{Z,j}(Y)$ is exact.
   - $P_{0,j}$ is a rank-1 orthogonal projector, $P_{0,j} P_{Z,j}(Y) = P_{Z,j}(Y) P_{0,j} = 0$ by centering, and via thin SVD of $W_j^{1/2} Z_j(Y)$ (including $\tau_j = 0$ and rank-deficient $Z_j(Y)$), $0 \preceq P_{Z,j}(Y) \preceq I_{k_j}$.
   - Orthogonality of ranges gives $0 \preceq P_{0,j} + P_{Z,j}(Y) \preceq I_{k_j}$, which implies $\ell_{ji}(Y) = [P_{0,j} + P_{Z,j}(Y)]_{ii} \in [0, 1]$, $\tilde{\ell}_{ji}(Y) \in [0, \ell_{\max}]$, and $W_j \preceq D_j(Y) \preceq (1 - \ell_{\max})^{-1} W_j$.
   - The quadratic form bound $(I_{k_j} - H_j)^\top D_j (I_{k_j} - H_j) \preceq (1 - \ell_{\max})^{-1} W_j$ follows from $0 \preceq I_{k_j} - P_{0,j} - P_{Z,j}(Y) \preceq I_{k_j}$. Summing $N_j^{(k)} E_j^\top (\cdot) E_j$ over $j \in \mathcal{A}_k$ yields $0 \preceq M_k(Y) \preceq B := (1 - \ell_{\max})^{-1} \operatorname{diag}(w_{\cdot 1}^{(k)}, \dots, w_{\cdot n}^{(k)})$.
   - Operator and Frobenius norm bounds follow directly from $0 \preceq M_k(Y) \preceq B$ (including the trace monotonicity proof $\operatorname{tr}(M^2) \le \operatorname{tr}(B^2)$). Valid.

4. **Part 3(a) — Cross-Term Variance Bound (L65–L70, L113–L124):**
   - Stacking $v = [v_j]$ and $A = [A_j]$ gives $S_k(Y) = \|v\|_2^2$, $C_k(Y) = (A^\top v)^\top \varepsilon$, and $A^\top A = M_k(Y)$.
   - Under $\mathrm{Cov}(\varepsilon \mid X) = \sigma^2 I_n$ with $(A, v)$ deterministic given $X$, $\mathrm{Var}_\varepsilon(C_k(Y) \mid X) = \sigma^2 \|A^\top v\|_2^2 \le \sigma^2 \|A\|_{\mathrm{op}}^2 \|v\|_2^2 = \sigma^2 \|M_k(Y)\|_{\mathrm{op}} S_k(Y)$, and Part 2 yields the second inequality. Valid.

5. **Part 3(b) — Exact Noise Expectation, 3-Term Identity, and Positivity Lower Bound (L71–L79, L125–L155):**
   - $\mathbb{E}_\varepsilon[Q_k(Y) \mid X] = \sigma^2 \operatorname{tr}(M_k(Y)) = \sigma^2 N_{\mathrm{tot}}^{(k)} \rho_k(Y)$, and $0 \preceq M_k(Y) \preceq B$ gives $\rho_k(Y) \in [0, (1 - \ell_{\max})^{-1}]$.
   - Splitting $D_j = W_j + \widetilde{D}_j$ with $\widetilde{D}_{j,ii} = a_{ji} \frac{\tilde{\ell}_{ji}}{1 - \tilde{\ell}_{ji}}$:
     - First trace: $\operatorname{tr}((I_{k_j} - H_j)^\top W_j (I_{k_j} - H_j)) = \operatorname{tr}(W_j(I_{k_j} - P_{0,j} - P_{Z,j}) - W_j(P_{Z,j} - P_{Z,j}^2)) = 1 - \sum_i a_{ji} \ell_{ji} - \tau_j \sum_i a_{ji}^2 \|G_j^+ z_{ji}^c\|_2^2$. Verified via thin SVD for all $\tau_j \ge 0$ and singular $G_j$.
     - Second trace: $\operatorname{tr}((I_{k_j} - H_j)^\top \widetilde{D}_j (I_{k_j} - H_j)) = \sum_i a_{ji} \frac{\tilde{\ell}_{ji}}{1 - \tilde{\ell}_{ji}} (1 - 2 \ell_{ji} + \sum_l H_{j,il}^2)$, which splits cleanly into $\sum_i a_{ji} \frac{\tilde{\ell}_{ji}(1 - \ell_{ji})}{1 - \tilde{\ell}_{ji}} + \sum_i a_{ji} \frac{\tilde{\ell}_{ji}}{1 - \tilde{\ell}_{ji}}(\sum_l H_{j,il}^2 - \ell_{ji})$.
     - Algebraic cancellation $\frac{\tilde{\ell}_{ji}(1 - \ell_{ji})}{1 - \tilde{\ell}_{ji}} - \ell_{ji} = -\frac{\ell_{ji} - \tilde{\ell}_{ji}}{1 - \tilde{\ell}_{ji}}$ is exact.
   - Lower bound: $D_j \succeq W_j$ gives $\operatorname{tr}(M_k(Y)) \ge \sum_j N_j^{(k)} \|A_j(Y) W_j^{1/2}\|_F^2$ with $A_j(Y) = I_{k_j} - P_{0,j} - P_{Z,j}(Y) \succeq 0$. Frobenius Cauchy–Schwarz with $\|W_j^{1/2}\|_F = 1$ yields $\|A_j(Y) W_j^{1/2}\|_F \ge (1 - \sum_i a_{ji} \ell_{ji}(Y))_+$. Squaring and normalizing gives the stated lower bound.
   - Positivity: $\sum_i \ell_{ji}(Y) = \operatorname{tr}(P_{0,j} + P_{Z,j}(Y)) \le \operatorname{rank}(P_{0,j} + P_{Z,j}(Y)) \le m + 1$, so $\max_i a_{ji} < (m + 1)^{-1} \implies \sum_i a_{ji} \ell_{ji}(Y) < 1 \implies \rho_k(Y) > 0$. Valid.

## Minor Non-Blocking Note
- The proof reuses the local symbol $A_j$ in Part 3(a) (L113) and $A_j(Y)$ in Part 3(b) (L144) for two distinct temporary matrices; both are locally defined right before use, so there is no ambiguity or mathematical error.
