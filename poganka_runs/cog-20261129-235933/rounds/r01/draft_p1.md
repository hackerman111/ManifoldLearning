# Draft p1 — Round 1

- **Direction:** Finite-sample directional local-linear bias, variance and the fixed-mass phase question.
- **Method:** Conditional linear contrasts and two explicit fixed-mass compact-kernel paths with opposite signs.
- **Dependencies:** None.
- **Python Checks:** rounds/r01/scripts/check_p1.py passed. Both paths have mass 30. At \(t=0.10000,0.10001\), the two squared SNRs in units of \((\varepsilon/\sigma)^2\) change from 79.85437077 to 79.85442242 and 79.85421415 respectively.

## Main Claim

For every fixed design and design-measurable window and fitting basis satisfying the invertibility condition below, the local coefficient in *each* chosen fitting direction has an exact finite-sample bias and noise variance, including ridge and projected-out slope. We give a computable-from-design multiplier on each unknown directional curvature and explicit bounds on detectability. For a specified weak linear perturbation superimposed on an arbitrary fixed link, there is an exact, design-dependent information comparison between two windows. Even with a single center, target mass exactly 30, the same initial \(h,\ell,\alpha\), an exactly aligned basis, the same smooth strong-plus-weak link, and homoskedastic Gaussian errors, reducing \(h\) can strictly improve or strictly degrade weak-slope SNR. Consequently the specified assumptions imply no universal scalar critical bandwidth or inevitable direction of SNR change under fixed mass alone.

## Proof

### Lemma A. Local coefficient contrast

Fix any eligible center with positive total weight, and suppress its index. Condition on \(X\). Require that its weights \(a_i\ge0,\sum_i a_i=1\), indices, ridge \(\tau\ge0\), fitting basis \(Y\in{\rm St}(d,m)\), and unit direction \(e\in\mathbb R^m\) are design-measurable. A constant unknown \(B_\star\) can enter a theoretical choice of \(Y\). Write \(D_i=x_i-\mu\), \(\mu=\sum a_i x_i\), \(z_i=Y^\top D_i\), \(W=\operatorname{diag}(a_i)\), \(Z_{i:}=z_i^\top\), \(G=Z^\top WZ+\tau I\succ0\). Then \(C_e=e^\top c(Y)=\sum_i p_i y_i\), with \(p_i=a_i e^\top G^{-1} z_i\). For \(u=\nabla f(\mu), b=Y^\top u,\ t_e=e^\top b\), define \(R_i=f(x_i)-f(\mu)-D_i^\top u\). The exact conditional bias relative to \(t_e\) and variance are
\[
 B_e=-\tau e^\top G^{-1}b+\sum_i p_i D_i^\top(I-YY^\top)u+\sum_i p_iR_i,
 \qquad V_e=\sum_i p_i^2\sigma_i^2.
\]
Indeed \(\sum_i p_i=0\) by weighted centering and \(\sum_i p_i z_i^\top=e^\top G^{-1}(G-\tau I)\). Apply the row to the Taylor expansion of the conditional mean response. The variance identity follows by expanding the quadratic form using diagonal conditional covariance. These formulas apply jointly to any finite set of prechosen contrasts, but overlapping windows reuse errors.

With \(B_\star=[v_1,\ldots,v_m]\), set \(d_{ir}=v_r^\top D_i\) and take \(L_{rs}\) upper bounds for \(|\partial_{rs}g|\) on the union of the projected line segments from \(\mu\) to each used \(x_i\). Such finite bounds exist for a globally \(C^2\) link and finite design. Integral Taylor expansion gives \(|R_i|\le\tfrac12\sum_{rs}L_{rs}|d_{ir}d_{is}|\), since \(\int_0^1(1-t)dt=1/2\). Thus
\[
 |B_e|\le U_e:=
 \tau |e^\top G^{-1}b|+
 \left|\sum_i p_iD_i^\top(I-YY^\top)u\right|
 +\tfrac12\sum_{rs}L_{rs}\sum_i|p_i d_{ir} d_{is}|.
\]
For the compact kernel and metric \(A_k\), a positive-weight \(x_i\) satisfies \((x_i-c)^\top A_k(x_i-c)<1\). For each \(v_r\) in the range of \(A_k\), weighted Cauchy–Schwarz in its eigenbasis yields \(|v_r^\top(x_i-c)|\le \rho_r=(v_r^\top A_k^\dagger v_r)^{1/2}\). Weighted averaging gives the same bound at \(\mu\), so \(|d_{ir}|\le2\rho_r\). For aligned \(v_r=B_k[:,r]\), \(\rho_r=h_k/\sqrt{\ell_{k,r}}\), including \(\alpha_k=0\). When all these \(\rho_r\) apply, the Taylor part is at most \(2\|p\|_1\sum_{rs}L_{rs}\rho_r\rho_s\). For directions outside the metric range the empirical Taylor bound above remains valid. All design multipliers \(p_i,d_{ir}\) use the actual (possibly anisotropic) window and weighted centering; the latter projections require knowledge of the true directions for numerical evaluation. In particular coefficient bias includes the inverse Gram, even when response approximation bias scales quadratically in the widths.

For \(V_e>0\), define fitted-mean SNR by \(S_e=|\mathbb E(C_e\mid X)|/\sqrt{V_e}\). The triangle inequality gives \((|t_e|-U_e)_+/\sqrt{V_e}\le S_e\le(|t_e|+U_e)/\sqrt{V_e}\). If a common upper variance \(\bar\sigma^2\) is available in a theoretical bound, \(V_e\le \bar\sigma^2\max_i a_i\,e^\top G^{-1}(G-\tau I)G^{-1}e\), by \(a_i^2\le (\max a_i)a_i\). For any \(0<\delta<1\), conditional Chebyshev gives \(|C_e-t_e|\le U_e+\sqrt{V_e/\delta}\) with probability at least \(1-\delta\). If \(V_e=0\), \(C_e\) equals its mean almost surely, and this last bound holds deterministically with just \(U_e\). A zero mean and zero variance supplies no ratio. For simultaneous bounds on \(K\) prechosen contrasts use \(\delta/K\) and the union bound, with no independence across centers required.

When \(Y=B_\star\) and \(e\) is a coordinate axis this targets the corresponding link derivative at \(B_\star^\top\mu\). For another fitting basis it targets \(u^\top Ye\), with the explicit omitted-direction term. At different centers or widths the target can move through \(\mu\). Fitted-mean SNR includes any curvature or nuisance contribution to the coefficient.

### Lemma B. Exact direction of change for detection of a specified perturbation

To isolate the weak signal, compare mean functions \(f_0\) and \(f_0+\gamma v^\top x\), for fixed unit \(v\) and fixed nonzero \(\gamma\), under the same design, weights and conditional variances. Put \(L=\sum_i p_i v^\top D_i\). The mean shift of \(C_e\) equals \(\gamma L\) by centering. Define squared weak-signal SNR relative to the null mean by \(I=\gamma^2 L^2/V_e\) when \(V_e>0\). This is the standardized shift squared, and is the Gaussian one-dimensional noncentrality when errors are jointly Gaussian. It does not give a calibrated test against an unknown composite nuisance. If \(v=Ye\), \(L=1-\tau e^\top G^{-1}e\), by the identity in Lemma A. For steps 1 and 2 with \(V_1,V_2>0\) and the same perturbation, degradation occurs **if and only if** \(L_2^2 V_1<L_1^2 V_2\); equality is the comparison boundary. At any prespecified threshold \(c>0\) for standardized shift, the one-window boundary is \(\gamma^2L^2=c^2V_e\). Both follow by multiplication by positive variances. A zero variance gives deterministic separation if \(\gamma L\ne0\), otherwise this contrast has identical deterministic means. For fitted-mean SNR of a general nonlinear link, replace \(\gamma L\) by \(t_e+B_e\) separately at each step in these comparisons. These conditional boundaries involve squared weights, local moments and sometimes unknown link/noise quantities. Target mass alone does not determine them.

### Lemma C. Opposite slopes at identical starting parameters and target mass 30

Take \(d=3,m=2,\ B_k=Y=B_\star=[e_1,e_2],\ \ell=(1,1/2)\), center at zero, and one point at the center. Set \(t=h^{-2},s=t\alpha^2\). There are two additional groups \(A,B\), each with 16 observations, two copies of all eight independent sign choices of a triple with given positive magnitudes. Let \(z_{2,A}^2=4,z_{2,B}^2=1\). Write \(v_i=x_{\perp,i}^2\) within each group and \(u_i=z_{1,i}^2+z_{2,i}^2/2\). For each of the two designs set
\[
 t_0=1/10,\quad s_0=1/250,\quad q_A=3/8,\quad q_B=\sqrt3/8,\quad
 u_i=(q_i-s_0v_i)/t_0,\qquad z_{1,i}^2=u_i-z_{2,i}^2/2.
\]
Use \((v_A,v_B)=(16,1)\) in the first design and \((1,16)\) in the second. The coordinates exist because \(q_A-16s_0>2t_0\) and \(q_B-16s_0>t_0/2\). Normalize neither group internally. The raw weight for one point is \(w_i=1-(tu_i+sv_i)^2\) wherever \(0<tu_i+sv_i<1\). This holds at the start, with the stated values of \(q_A,q_B\). Total mass is \(1+16(2-q_A^2-q_B^2)=30\), as \(q_A^2+q_B^2=3/16\). The center is active for any count threshold at most 33.

Use the same link \(g(z)=z_1^2/2+\varepsilon z_2\) in both designs, and the same independent Gaussian errors of variance \(\sigma^2>0\), \(\varepsilon>0\). This smooth link has minimal structural dimension two on any open domain, since its gradients \((z_1,\varepsilon)\) span two as \(z_1\) varies. The strong derivative energy can be made arbitrarily large relative to the weak derivative energy by choosing small \(\varepsilon\). Equivalently the fixed arrays are admissible conditional designs in the stated fixed-design calculations.

Symmetry gives \(\mu=0\), zero Gram cross term and zero weak covariance with \(z_1^2/2\) at every feasible point on the path. Thus the fitted-mean and perturbation SNR agree; applying Lemma A with \(e=(0,1)\) shows that for any finite nonnegative ridge, the squared SNR is
\[
 I=\frac{16\varepsilon^2}{\sigma^2}\frac{(4w_A+w_B)^2}{4w_A^2+w_B^2}.
\]
Indeed the coefficient mean is \(\varepsilon\sum w_i z_{2i}^2 /(\sum w_i z_{2i}^2+\tau\sum w_i)\) with sums over observations, and its noise variance has the identical denominator squared with numerator \(\sigma^2\sum w_i^2 z_{2i}^2\). Full sign symmetry gives a positive definite two-dimensional Gram, so zero ridge is allowed too.

Write \(q_i(t)=tu_i+s(t)v_i\) locally. The mass constraint is \(q_A(t)^2+q_B(t)^2=3/16\). At the start its partial derivative in \(s\) is \(2(q_Av_A+q_Bv_B)>0\), hence a unique differentiable local path exists by implicit differentiation, with \(0<s(t)<t\), both radii strictly between zero and one, and \(q_A(t)>q_B(t)>0\) by continuity. The exact bisection root on \([0,1]\) for \(\alpha\) is unique since the mass is nonincreasing and is strictly decreasing near this interior root. Differentiating gives
\[
 q_A'(t_0)=\frac{q_B(u_Av_B-u_Bv_A)}{q_Av_A+q_Bv_B},
 \quad
 u_Av_B-u_Bv_A=(q_Av_B-q_Bv_A)/t_0.
\]
The derivative is negative for \((16,1)\) and positive for \((1,16)\). Since \(w_A+w_B\) is constant and \(w_A'=-2q_A q_A'\), the ratio \(r=w_A/w_B\) has derivative of sign opposite to \(q_A'\). At the common starting point \(0<r<1\). The derivative of \((4r+1)^2/(4r^2+1)\) equals \(8(4r+1)(1-r)/(4r^2+1)^2>0\). Thus both designs undergo strictly decreasing \(h\) for increasing \(t\) and the squared weak SNR increases in the first and decreases in the second for sufficiently small increments. The check script evaluates the explicit positive root of the mass quadratic; the derivative proof establishes the strict inequalities independently of numerical precision.

## Potential Weak Points / Assumptions to Check

- Conditional statements hold for fixed or design-measurable choices. Obtaining them for the response-adaptive ADP path requires new uniformity arguments or a split preserving held-out conditional noise moments.
- The compact-kernel counterexample uses one eligible center, an exact mass root, and constructed designs. It addresses an implication of the assumptions, not the frequency of deterioration under Gaussian sampling or any particular finite geometric step multiplier. Local strict monotonicity suffices to refute a universal sign. It does not assert the entire iteration visits these states.
- This result concerns local slopes for a specified fitting basis and an oracle-theoretical SNR. It neither chooses a bandwidth from observations alone nor implies recovery of a Grassmann minimizer; alignment, rank across centers and fluctuations of the coupled LOO1 optimization are separate issues.
