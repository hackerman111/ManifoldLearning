# Draft p1 — Round 2

- **Direction:** Goal 1. Bound directional local WLS error at any response-selected ADP window, and resolve the mass-only phase question at every prescribed finite shrink factor.
- **Method:** Simultaneous control in observation space and an explicit pair of equal-mass paths.
- **Dependencies:** L1 for the earlier infinitesimal result and its scope.
- **Python Checks:** rounds/r02/scripts/check_p1.py passed for factors \(1.01,\sqrt2,2,10\) and ridges \(0,0.4\).

## Main Claim

Condition on any finite design \(X\) for which the problem's conditional mean and diagonal finite covariance assumptions hold. For \(0<\delta<1\), one event of conditional probability \(\ge1-\delta\) controls the error of every eligible local WLS directional coefficient, including every coefficient selected by fitting the same responses, at any finite selected iteration. The target is \(t=(Ye)^\top\nabla f(\mu)\), the derivative in the selected unit direction at the selected weighted mean. Lemmas A–B give its curvature, misalignment, ridge and noise terms. Lemma C identifies exactly what two frozen geometries can compare and shows why the selected law generally requires more information than the conditional moments. Lemma D extends L1 to any fixed finite decrease \(h\mapsto h/a\), for two prespecified aligned windows on each of two fixed designs. The statements concern local coefficients.

## Proof

### Lemma A. The selected target and its noise-free discrepancy

On any realized geometry, extend the weights by zero to all \(n\) observations. Write \(a_i\ge0,\sum_i a_i=1,\ \mu=\sum_i a_ix_i,\ d_i=x_i-\mu,\ z_i=Y^\top d_i,\ G=\sum_i a_iz_iz_i^\top+\tau I\succ0\). Here \(Y^\top Y=I,\ \|e\|=1,\ \tau\ge0\). Define the row as a column \(p\in\mathbb R^n\) by \(p_i=a_i e^\top G^{-1}z_i\). These choices, the metric, centers, active indices, previous fits, orientation and stopping time may all be measurable functions of \((X,y)\). For randomized choices the same simultaneous pathwise result applies. Denote \(F_i=f(x_i),\ u=\nabla f(\mu),\ b=Y^\top u,\ R_i=F_i-f(\mu)-d_i^\top u\). Then the fitted coefficient \(C=e^\top c(Y)\) satisfies
\[
 C-t=Q+p^\top\varepsilon,\qquad
 Q=p^\top F-t=-\tau e^\top G^{-1} b+\sum_i p_i d_i^\top(I-YY^\top)u+\sum_i p_i R_i.
\]
Indeed \(\sum_i p_i=0\), so \(\bar y\) drops out, and \(\sum_i p_i z_i^\top=e^\top G^{-1}(G-\tau I)\). Applying this row identity to the linear Taylor term proves the display for every realization.

Let \(B_\star=[v_1,\ldots,v_m]\) and \(d_{ir}=v_r^\top d_i\). Take \(L_{rs}\) to bound \(|\partial^2_{rs}g|\) along the projected segments from \(\mu\) to the positive-weight observations. The following bound holds with \(U\) equal to the displayed right side:
\[
 |Q|\le \tau |e^\top G^{-1}b|
 +\left|\sum_i p_i d_i^\top(I-YY^\top)u\right|
 +\tfrac12\sum_{r,s}L_{rs}\sum_i |p_i d_{ir}d_{is}|.
\]
The integral Taylor remainder has weight \(1-t'\) on \(t'\in[0,1]\), giving the factor \(1/2\). A uniform alternative for the last term is \(\frac12 H\sum_i |p_i|\|d_i\|^2\) with \(H=\sup_{x\in{\rm conv}\{x_i\}}\|\nabla^2 f(x)\|_{\rm op}<\infty\) by continuity on a compact set. The latter design multiplier needs no true basis. For a compact unit ellipsoid-profile kernel with precision \(A\), if \(v_r\in{\rm range}(A)\), positive weight gives \(|v_r^\top(x_i-c)|\le(v_r^\top A^\dagger v_r)^{1/2}=\rho_r\) by Cauchy–Schwarz in the eigenbasis of \(A\). Its weighted mean obeys the same bound and hence \(|d_{ir}|\le2\rho_r\) on support. For an aligned axis this gives \(\rho_r=h/\sqrt{\ell_r}\), also when \(\alpha=0\). If all true directions lie in the range, the last term is bounded by \(2\|p\|_1\sum_{rs} L_{rs}\rho_r\rho_s\). All these choices are theoretical bounds. \(B_\star,u,L_{rs},H\) can be unknown. For \(Ye=v_a\), \(t=\partial_a g(B_\star^\top\mu)\). For estimating the latter with a differently oriented row, add \(|(Ye-v_a)^\top u|\) after fixing the orientation. Across windows even the target for the same axis may move with \(\mu\).

### Lemma B. Simultaneous directional control and adaptive conditional moments

Let \(D={\rm diag}(\sigma_i)\), \(S=\{i:\sigma_i>0\}\). Let \(\mathcal H\) be an \(X\)-measurable linear subspace of the coordinate space on \(S\), containing every possible \(Dp\) in the family being compared (identified with its restriction to \(S\)); take the whole space if needed. Put \(r=\dim\mathcal H\). On \(S\) put \(\xi_i=\varepsilon_i/\sigma_i\), so its conditional mean and covariance are zero and identity respectively. Off \(S\) the errors vanish almost surely by the zero second moment. With \(\Pi\) the orthogonal projector onto \(\mathcal H\), \(\mathbb E[\|\Pi\xi\|^2\mid X]={\rm tr}(\Pi)=r\). Thus with conditional probability at least \(1-\delta\), \(\|\Pi\xi\|\le\sqrt{r/\delta}\) by Markov (identically zero if \(r=0\)). Simultaneously, Cauchy–Schwarz and Lemma A give
\[
 |p^\top\varepsilon|\le\|Dp\|\sqrt{r/\delta},\qquad
 |C-t|\le U+\|Dp\|\sqrt{r/\delta}.
\]
There is no conditional-independence step involving the chosen row. For any two such rows \(p_1,p_2\), even jointly selected on the same path, the corresponding errors satisfy
\[
 |(C_2-t_2)-(C_1-t_1)|\le |Q_2-Q_1|+\|D(p_2-p_1)\|\sqrt{r/\delta}
\]
on that very event, since the difference stays in \(\mathcal H\). The difference \(C_2-C_1\) additionally contains \(t_2-t_1\).

For a design-measurable finite menu of \(K\ge1\) possible rows, union-bound conditional Chebyshev instead gives \(|p^\top\varepsilon|\le\|Dp\|\sqrt{K/\delta}\) simultaneously (zero-variance rows are exact). The menu must contain the rows themselves, including their basis and weights; a menu of response-selected candidates of cardinality \(K\) does not suffice. For all pair differences use their design-measurable difference menu or the subspace event above. Neither argument assumes independent errors or disjoint neighborhoods.

There are also bounds on the actual conditional moments. Suppose \(\|Dp\|\le M(X)<\infty\) for all selectable rows and \(U\in L^2(\cdot\mid X)\) for the selection of interest. With \(\|\cdot\|_{2|X}\) the conditional root mean square, define \(E_*=\|U\|_{2|X}+M\sqrt r\). Then
\[
 |\mathbb E[C-t\mid X]|\le\mathbb E[U\mid X]+M\sqrt r,\quad
 \sqrt{{\rm Var}(C-t\mid X)}\le\|C-t\|_{2|X}\le E_*,
 \quad \sqrt{{\rm Var}(C\mid X)}\le\sqrt{{\rm Var}(t\mid X)}+E_*.
\]
Indeed \(|p^\top\varepsilon|\le M\|\Pi\xi\|\) pathwise; take second moments and use the triangle inequality before and after centering as appropriate. The directional derivative \(t\) is bounded at fixed finite \(X\) by continuity of the gradient on the design hull. No finite envelope for near-singular fits is implicit in these optional moment bounds. A positive deterministic ridge floor gives such envelopes at fixed \(X\) by the operator bound for \(G^{-1}\), bounded design hull and continuous derivatives there (the ridge product \(\tau G^{-1}\) has operator norm \(\le1\)). The simultaneous probability bound needs no floor beyond invertibility. The noise scales in it are unknown population quantities.

### Lemma C. Frozen-window comparisons and nonidentifiability after selection

At a design-fixed row its conditional variance is \(V(p)=\|Dp\|^2\). Its fitted-mean SNR for \(V(p)>0\) is \(|t+Q|/\sqrt{V(p)}\), between \((|t|-U)_+/\sqrt{V(p)}\) and \((|t|+U)/\sqrt{V(p)}\). Under two models with equal noise covariance and means \(F^0\) and \(F^0+\gamma Xv\), \(\gamma\ne0\) and \(\|v\|=1\), the fixed-row mean shift is \(\gamma L(p)\), where \(L(p)=\sum_i p_i v^\top d_i\) by centering. The squared standardized weak shift is \(I=\gamma^2L(p)^2/V(p)\). At windows 1 and 2 with positive variances it strictly decreases **if and only if** \(L(p_2)^2V(p_1)<L(p_1)^2V(p_2)\), with equality giving the boundary. For fitted-mean SNR under one link use its respective mean \(p_j^\top F\) in place of \(\gamma L(p_j)\). If \(V=0\), frozen observations of this contrast are deterministic and two means are separated precisely when their contrast shift is nonzero. These formulas can be evaluated on realized geometries as frozen counterfactuals. Re-running the selector after the perturbation can change \(p\).

Even all conditional first and second noise moments fail to determine the actual SNR or actual conditional bias of a general response-selected directional coefficient. In \(d=2,m=1\) take the two design rows \((-1,0),(1,0)\), equal weights, \(Y=e_1\), zero ridge and \(f(x)=x_1^2\). Their mean is zero, so both oriented target slopes vanish. The un-oriented signed fit on the fixed positive axis is \(T=(\varepsilon_2-\varepsilon_1)/2\); select orientation \(+1\) for \(T\ge0\) and \(-1\) otherwise, yielding \(C=|T|\). Under independent standard Rademacher errors this has mean \(1/2\), variance \(1/4\), and SNR \(1\). Under independent standard Gaussian errors it has mean \(1/\sqrt\pi\) and variance \(1/2-1/\pi\) by integrating the centered Gaussian density of variance \(1/2\). The latter squared SNR equals \(2/(\pi-2)\). Both laws have identical conditional covariance and the same frozen \(V(p)=1/2\) at either orientation. This example permits any count threshold up to two; to meet a larger finite threshold repeat each design row equally often and assign each of the two original errors the replication factor times its previous value, with other errors zero, obtaining exactly the same fit and equal conditional moments between experiments. It disproves a moment-only identity valid for arbitrary response-dependent direction selection, without asserting that this selector is a prescribed optimizer.

### Lemma D. Opposite weak-slope SNR changes for each prescribed finite shrink factor

For **every** \(a>1\), \(\gamma>0,\sigma>0\) there are two deterministic 33-point designs, depending on \(a\), with common \(h_0,\ell,\alpha_0\), initial weak-slope SNR and exact single-center mass 30. Use fixed localization and fitting basis \([e_1,e_2]\), \(\ell=(1,1/2)\), center zero, profile \(w=(1-q^2)_+\), \(q=t(x_1^2+x_2^2/2)+sx_3^2\), \(t=h^{-2},s=t\alpha^2\). Use the same \(f=x_1^2/2+\gamma x_2\) and independent \(N(0,\sigma^2)\) errors in both designs. Along the exact mass roots for \(h_0\ge h\ge h_0/a\), the positive-oriented weak slope's frozen squared SNR is strictly increasing with shrinkage in one design and strictly decreasing in the other. Allow any finite nonnegative design-fixed ridge at each window.

To prove it take \(t_0=1/10,\ s_0=1/250,\ T=a^2t_0,\ (q_A^0,q_B^0)=(3,\sqrt3)/8\). One point is at zero. Each of two groups has two copies of all eight sign choices of one positive coordinate triple. Set \((c_A,c_B)=(1,2)\) or \((2,1)\) to specify the two designs, and define
\[
 u_i=q_i^0 c_i/(32T),\quad v_i=(q_i^0-t_0u_i)/s_0,\quad b=q_B^0/(128T),\quad
 d_A=4b,\ d_B=b .
\]
The squared coordinates in group \(i\) are \((u_i-d_i/2,d_i,v_i)\), all positive: \(u_i\ge q_B^0/(32T)=4b\) and \(t_0u_i\le q_i^0/16\). Write \(q_i(t,s)=tu_i+sv_i\).

For every \(t\in[t_0,T]\), solve \(q_A^2+q_B^2=3/16=\sum_i(q_i^0)^2\) in the interval \([7s_0/8,s_0]\). At the lower endpoint \(q_i\le(1/16+7/8)q_i^0<q_i^0\); at the upper endpoint \(q_i\ge q_i^0\). Strict positive derivative in \(s\) gives a unique solution; at \(t_0\) it is \(s_0\). On this interval
\[
 (105/128)q_i^0\le q_i \le (17/16)q_i^0 .
\]
Thus \(0<q_B<q_A<1\), since \((105/128)\sqrt3>17/16\). The kernel is interior throughout and the corresponding total mass equals \(1+16(2-3/16)=30\). Since \(0<s(t)\le s_0<t\), the exact root corresponds to an interior \(\alpha=\sqrt{s/t}\). It is also unique on \([0,1]\) because the full compact-kernel mass is nonincreasing in \(\alpha\) and strictly decreasing near the root. All 33 points are eligible neighbors for an active-count threshold at most 33.

By sign symmetry the weighted mean and the projected cross covariance are zero and the strong quadratic makes no contribution to the weak coefficient. Its weak linear mean is \(\gamma\sum w x_2^2/(\sum w x_2^2+\tau\sum w)\), and variance is \(\sigma^2\sum w^2x_2^2/(\sum w x_2^2+\tau\sum w)^2\) with sums over observations. Both projected Gram diagonals are positive. After canceling the ridge and setting \(w_i=1-q_i^2,\ R=w_A/w_B\), the squared SNR equals
\[
 I=\frac{16 b\gamma^2}{\sigma^2}\frac{(4R+1)^2}{4R^2+1}.
\]
Its initial value agrees between designs. The factor in \(R\) has derivative \(8(4R+1)(1-R)/(4R^2+1)^2>0\) on \(0<R<1\). Along the differentiable mass root (positive derivative in \(s\)), \(w_A+w_B\) is constant, so \(R'\) has the sign of \(w_A'=-2q_Aq_A'\). Implicit differentiation gives
\[
 q_A'=\frac{q_B(u_Av_B-u_Bv_A)}{q_Av_A+q_Bv_B},\qquad
 u_Av_B-u_Bv_A=\frac{q_A^0q_B^0(c_A-c_B)}{32T s_0}.
\]
Consequently \(I\) increases for \((1,2)\) and decreases for \((2,1)\) over the entire interval, proving the strict endpoint comparison. For \(a=\sqrt2,\gamma=\sigma=1\) the observation-level Python check gives \(0.6753507197\) initially and \(0.6754108247,\ 0.6752890236\) respectively at the endpoint.

## Potential Weak Points / Assumptions to Check

The conditional event in Lemma B applies along the actual response-adaptive path whenever its fits exist. It can cost \(\sqrt{n/\delta}\), and supplies neither a variance estimate nor a data-driven stopping threshold. L1 concerns infinitesimal steps for a fixed pair of designs. Lemma D uses a potentially different pair for each prescribed finite factor and may have different complement scales after the start. It refutes any necessary direction of change from the initial scalar controls, fixed mass and shrink factor alone in the admissible fixed-window experiment. It does not show either trajectory is generated by a full LOO1 outer optimization, predict behavior for Gaussian design with the canonical additive link, or imply a projector recovery bound. The exact comparison in Lemma C depends on directional design information and unknown noise or link quantities. The post-selection counterexample applies to the class of measurable selectors and makes no law-specific claim for a uniquely implemented ADP path.
