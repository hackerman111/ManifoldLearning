# Round 2 Briefing — Prover `p2`

## Assigned Direction & Scope
**Question 2** (`problem.md:95-97`, constraints `problem.md:105-107`): Design an **oracle-free** per-axis bandwidth freezing / decoupled anisotropy rule (estimating $\sigma^2$, curvature, and SNR solely from $(X,y)$, compatible with `LOO1-WLS-ADP` and $O(ndm)$ scaling) with a **non-asymptotic recovery guarantee** (matching Assouad scaling $\frac{\sigma^2(d-m)}{n\lambda_m}$ up to bias/log terms), **OR** prove a **sharp single-kernel impossibility result** (or both, clearly separated). Keep symbol conventions explicit (`problem.md` and `p1` write $\mathrm{SNR}^2$ where `p2`/`p3` Round 1 wrote $\mathrm{SNR}$ for $N_{\mathrm{loc}}\lambda_m v_m/\sigma^2$).

---

## Verified Ledger (`L1`–`L5`) & Excluded Dead Ends (`D1`–`D3`)
- **`L1`** (`ledger.md:8-111`): Exact Gaussian-kernel posterior moments, bias $\frac{\gamma^2}{2}v_1^2$, mass–volume formula $\overline{N}^{\mathrm{pop}}$, coupled Bias–SNR barrier (Part 4a), and fixed-mass $\alpha$-inflation (Part 4b, requiring $\alpha \in (0,1)$).
- **`L2`** (`ledger.md:113-241`): Exact $K(t)=(1-t^2)_+$ expected mass, $\alpha_k=0$ feasibility threshold $h_{\mathrm{feas}}$, and Chebyshev weak-axis variance $\overline{\Sigma}_{mm}^{\mathrm{pop}} \le \min(2, \kappa_m h_k^2/\ell_{k,m})$.
- **`L3`** (`ledger.md:243-348`): Exact Grassmannian noise-gradient variance inflation ($1 + 1/\mathrm{SNR}_{j,a}^2$); requires weights/supports deterministic given $X$.
- **`L4`** (`ledger.md:350-508`): Exact `LOO1-WLS` decomposition $S_k + 2C_k + Q_k$, PSD sandwich $0 \preceq M_k(Y) \preceq (1-\ell_{\max})^{-1}\mathrm{diag}(w_{\cdot i}^{(k)})$, cross-term variance bound, and Fact-4 $\rho_k(Y)$ positivity.
- **`L5`** (`ledger.md:510-712`): Ellipsoid geometry, 5-term slope decomposition ($b_{\mathrm{ridge}}, b_{\mathrm{leak}}, b_{\mathrm{curv}}, \eta_j$), and Gram-inverse / heteroskedastic slope-variance bounds.
- **Avoid `D1`** (`ledger.md:716-719`): Unregularized single-scale $\mathrm{Gr}(d,m)$ $\varepsilon$-nets fail when $d-m > 2 N_{\mathrm{loc}}$ (singular $Z_j(Y_0)$) and cannot give homogeneous $\|E\|_F \to 0$ bounds.
- **Avoid `D2`** (`ledger.md:721-724`): Do not assume $h_{\perp} = h_k/\alpha_k \ll 1$ at fixed $N_{\mathrm{loc}}$; shrinking $h_k$ forces $\alpha_k \to 0$ and $h_\perp \ge 1$.
- **Avoid `D3`** (`ledger.md:726-729`): Rank-1 mean-subtraction difference $\|M_k^{(0)}/N_{\mathrm{tot}}^{(k)} - M_r^{(0)}/N_{\mathrm{tot}}^{(r)}\|_F$ is $\Theta(1/\sqrt{n})$, not $O(1/n)$.

---

## Selective Prior-Attempt Lessons & Round 1 Defects
1. **Round 1 `p2` Theorem 1(b) — Sign-Invariance Lower Bound** (`rounds/r01/draft_p2.md:93-151`, `rounds/r01/verdict_ind_p2.json:24-25,34`):
   - *Valid core:* Symmetric-mixture $\chi^2$/KL lemma (`draft_p2.md:60-75`) and Fano global threshold $K(\varepsilon) \le p/16$.
   - *Defects to repair:* Statement claims $c_0 = 1/64$ ($p \ge 6$) and $N_{\mathrm{loc}}+2$, but proof switches to uncomputed van Trees $c_0'$ and $N_{\mathrm{loc}}+4$; sets $p = d-m$ instead of $\dim(S_1^\perp) = d-m+1$; omits sign-alignment $\tilde{b} = \operatorname{sign}(\hat{b}^\top e_1)\hat{b}$ before $\sin^2\theta \ge \frac{1}{4}\|\hat{b}-b\|_2^2$ and omits explicit normal-coordinate chart/Jacobian for Gill–Levit; fix `L143` via $\mathbb{E}[w\tanh w] = u_b$.
2. **Round 1 `p2` Theorem 2 & Lemmas C(2)/D — Recovery & Discretization** (`rounds/r01/draft_p2.md:179-253`, `rounds/r01/verdict_ind_p2.json:8-20,28-30`):
   - *Valid core:* Deterministic Schur complement (`draft_p2.md:191-200`) and first inequality of Lemma D(1) (`draft_p2.md:215-228` without `<= 8J`).
   - *Defects to repair:* (i) Singular $Z_j(Y_0)$ when $d-m > 2N_{\mathrm{loc}}$ and broken single-scale $\varepsilon_{\mathrm{net}}$ as $\|E\|_F \to 0$ (`D1`); (ii) Reversed $n/N_{\mathrm{loc}} \ge J$ inequality and implicit uniform $N_j \asymp n/J$ assumption; (iii) **Spec-fidelity gap**: Theorem 2 analyzes oracle $B_{\star,1:m_1}$-cells, known $m_1$, $\alpha=0$, and unclipped WLS instead of oracle-free Algorithm 1 (`draft_p2.md:160-173`, fix $B_{k+1}V_k^\top \to B_{k+1}V_k$); (iv) Cross-term net errors must control $\|f\|_2$ (`verdict_cross.json:5`).
3. **Cross-Draft Findings** (`rounds/r01/verdict_cross.json:4-9`, `rounds/r01/draft_p3.md:169-187`):
   - *Multi-step noise dependence:* For $k \ge 1$, data-adaptive $(B_k, \ell_k, \alpha_k)$ and weights $w_{ji}^{(k)}$ depend on $\varepsilon$; conditional-on-$X$ concentration fails without sample splitting or uniform-over-$(B,\ell,\alpha)$ bounds.
   - *Spectrum noise inflation:* `draft_p3.md:169-187` proves slope noise drives $\ell_m^{\mathrm{eq}}(h) \to 1$ as $h \downarrow 0$ unless frozen/decoupled.
   - *Heteroskedasticity & $F_{\mathrm{LOO1}}$:* `problem.md:9` allows heteroskedastic $\sigma_i^2$; flag any homoskedastic narrowing explicitly.

---

## Standing Rules (`advisor_rules.md:3-10`)
- Cite `L#` instead of re-deriving; avoid `D#`; strip scratchpad notes.
- Match statements and proofs verbatim (constants, denominators, quantifiers) and flag any narrowing vs. `problem.md`.
- Audit $k \ge 1$ adaptive $y$-dependence explicitly; verify limits/constants via Python.

---

## Starting Options
- **Option A (Impossibility Repair):** Fix Theorem 1(b) with $p=d-m+1$, explicit sign-aligned chart/Jacobian and smooth prior for an explicit $c_0'$, separating the rate-transition threshold ($\mathrm{SNR}_{\mathrm{loc}} \asymp 1$) from full collapse ($\sin\theta_m = \Theta(1)$).
- **Option B (Oracle-Free Freezing & Recovery):** Use ridge $\tau_j > 0$ (`L4`, avoiding `D1`), peeling/shell bounds, and sample-split or uniform concentration to prove high-probability triggering of Algorithm 1's observable SNR freeze (`L5` $\nu_{j,a}$, `L4` $\hat{\sigma}_k^2$) and recovery on `LOO1-WLS` with overlapping, non-uniform cells.
