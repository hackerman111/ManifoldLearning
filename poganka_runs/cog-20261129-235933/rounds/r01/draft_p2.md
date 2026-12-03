# Draft p2 — Round 1

- **Direction:** Goal 2, a finite-sample oracle-free width rule for an identifiable quadratic multi-index model.
- **Method:** Estimate common center gradients with candidate-specific linear contrasts, then simultaneously certify directional SNR and subspace error.
- **Dependencies:** None.
- **Python Checks:** None. The rate example below has explicit design matrices.

## Main Claim

The following rule freezes a pilot-coordinate width when the next narrowing fails a directional signal test. Other widths can continue shrinking. It returns a fitted subspace with a computable simultaneous upper confidence bound for the actual sum of squared principal sines. In the strong-quadratic/weak-linear example below it achieves a high-probability upper bound of order \(\sigma^2[d+\log(L/\delta)]/(n\lambda_m)\) under the displayed design and signal condition, for bounded noise-calibration quantile ratio, where \(L\) counts tested functionals. The result applies to an explicit variant of ADP, with exact ambient slope fits, a pilot frame fixed for the grid, and SVD aggregation. It makes no empirical-LOO1 minimizer claim.

## Model, observations and algorithm

Let \(1\le m<d\). Conditional on a fixed design, or on all covariates of an independent fitting sample and an independent pilot sample, observe \(y_i=f(x_i)+\sigma Z_i\), \(Z\sim N(0,I_n)\), unknown \(\sigma>0\). Take \(f(x)=b_0+b^\top x+x^\top Hx/2\), symmetric \(H\), with \(S=\operatorname{span}(b,\operatorname{im}H)\) of known dimension \(m\). This is the minimal global EDR subspace since the span of \(b+Hx\) over all \(x\in\mathbb R^d\) equals \(S\). All coefficients and \(S\) are unknown. Choose centers \(c_1,\ldots,c_J\), optional predetermined observation blocks per center, an orthonormal pilot frame \(p_1,\ldots,p_m\), and finite descending positive width lists using only the conditioning information. Without a pilot the first \(m\) coordinate vectors suffice to define the procedure. Approximate alignment affects which coordinates pass the tests. The coverage statement requires no alignment. Assume the matrix \(M=[b+Hc_1,\ldots,b+Hc_J]/\sqrt J\) has rank \(m\) for the population-denominator rate.

A width vector \(w\) defines a centered even kernel in the tensor with principal precisions \(w_a^{-2}\) and orthogonal precision \(v^{-2}\) where \(v\ge\max_{a,t}w_{a,t}\) (including infinity). In problem notation set \(h=\min_a w_a,\ell_a=h^2/w_a^2,\alpha=h/v\), permuting axis labels when sorting. The kernel can be the compact profile in the problem. A design-only mass policy may instead pick \(\alpha\) for each vector; declare infeasible grid points unavailable. This is optional. Blocks, if used, limit a center to its assigned observations.

**Local fit.** At each center/grid point regress \(y\) by weighted least squares on \(1,u=x-c_j\) and all quadratic monomials in \(u\). Denote the linear-coefficient extraction map on all responses by \(D_{jw}\in\mathbb R^{d\times n}\), padding with zeros. Allow rank-deficient nuisance columns whenever the linear coefficient is uniquely estimable: equivalently, if \(T\) is the local polynomial design, \(W\) the nonnegative diagonal weights and \(E\) selects the linear coordinates, require \(\ker(W^{1/2}T)\subseteq\ker E\). Then use \(E(W^{1/2}T)^+W^{1/2}\). A point is available only if every center passes. On antipodally paired designs with equal weights within each center's pairs, the linear block is orthogonal to all intercept/quadratic columns, so the ordinary local **affine** WLS slopes are exactly these maps if the linear block has full rank. Distinct pairs may carry different weights.

Set \(\widehat M_w=[D_{1w}y,\ldots,D_{Jw}y]/\sqrt J\). Write \(T_w y=\operatorname{vec}\widehat M_w\) (column stacking) and \(T_{wa}y=\widehat M_w^\top p_a\). Include all these linear maps for all available points in a list of size \(L\). Conditional on the pilot and design the list is fixed. Blocks and windows may overlap arbitrarily. The full stacking preserves all such noise dependence.

**Noise calibration.** Let \(Q\) project orthogonally onto the column space of the unweighted global design of all monomials through degree two, and \(\nu=n-\operatorname{rank}Q\). When \(\nu>0\) set \(\bar\sigma=\|(I-Q)y\|/\sqrt{\chi^2_{\nu,\delta/3}}\) using the lower quantile and a chosen \(0<\delta<1\). With replicated covariates one can instead use the orthogonal projection onto vectors constant within each distinct covariate group (or within each preassigned group of replicates); it also contains the noise-free response vector. This removes the global polynomial fit. For each listed map \(T\), set
\[
 r(T)=\bar\sigma\{\|T\|_F+\sqrt{2\log(3L/\delta)}\|T\|_{\rm op}\}.
\]
If \(\nu=0\), the initial point is unavailable, or \(L=0\), return the pilot projector with the trivial bound \(b_*:=\min(m,d-m)\) on loss.

**Freeze rule.** Start at the widest widths. In repeated scans through axes in increasing order, propose moving just that coordinate down one level, fixing all others at their current widths. Freeze it permanently if the proposal is unavailable, the list is exhausted, or
\[
 \|\widehat M_{w'}^\top p_a\|_2\le 2 r(T_{w'a}).
\]
Otherwise accept the move and proceed. All tests terminate since each move consumes a finite level or freezes an axis. The tested signal is the RMS derivative at the centers along the pilot coordinate, with a simultaneous noise radius. If \(r=0\) the same non-strict rule applies. The accepted widths constitute the actual shrinking path. Among its visited points (including its starting point), return a point minimizing
\[
 U_w=\min\{b_*,[r(T_w)/s_m(\widehat M_w)]^2\}.
\]
Use the trivial value for zero denominator, with missing singular values counted as zero. Break ties by earliest visit. Output its top \(m\) left singular subspace; any nonunique subspace is selected deterministically, e.g. by projecting the coordinate basis onto tied singular spaces and applying Gram–Schmidt in index order. The optional final selection can be omitted for a predetermined terminal width, with that width's certificate. No slope magnitude, curvature value, variance, EDR basis or weak eigenvalue enters this algorithm.

## Proof

**Lemma A (common exact target).** At each available fit the exact quadratic expansion in \(u\) has linear coefficient \(b+Hc_j\). The given null-space condition ensures every minimizer for noiseless data has that same coefficient. The linear map specified above therefore sends \(f(X)\) to \(b+Hc_j\). Pairwise contributions to every linear–even cross term cancel on the paired design, proving the affine simplification. In particular all candidate means target the *same matrix*, even for an inaccurate pilot and asymmetric unpaired covariates with quadratic adjustment.

**Lemma B (simultaneous radii).** Conditional on the design and pilot, \(\|(I-Q)y\|^2/\sigma^2\sim\chi^2_\nu\), since \(f(X)\in\mathrm{im}Q\). Hence, except with probability \(2\delta/3\),
\[
 \sigma\le\bar\sigma\le A_\nu\sigma,\qquad A_\nu=\sqrt{\chi^2_{\nu,1-\delta/3}/\chi^2_{\nu,\delta/3}} .
\]
For each map, diagonalize \(T^\top T\). The Gaussian weighted chi-square upper-tail inequality (Laurent–Massart, Lemma 1, cited in the run literature) at \(t=\log(3L/\delta)\) bounds \(\|TZ\|^2\) above by \(\|T\|_F^2+2\|T^\top T\|_F\sqrt t+2\|T\|_{\rm op}^2t\) except with probability \(e^{-t}\). Using \(\|T^\top T\|_F\le\|T\|_F\|T\|_{\rm op}\), this is at most the square of the displayed radius divided by \(\bar\sigma^2\). A union bound for the maps and calibration gives probability at least \(1-\delta\) for the joint event including \(\|T(y-f(X))\|\le r(T)\) for all maps. No independence between the calibration and estimates, nor between windows, is used.

**Lemma C (directional decisions and recovery).** On this event, writing \(\mu_a=\|M^\top p_a\|\), every available proposal with \(\mu_a\le r(T_{w'a})\) freezes, and every available proposal with \(\mu_a>3r(T_{w'a})\) shrinks. The triangle inequality proves both assertions. Other axes retain their independent proposals; a weak coordinate freezing imposes no restriction on their widths.

Let \(P\) project onto \(S\), and write \(\widehat P_w\) for the fitted subspace. Since \((I-P)M=0\), the full noise radius bounds \(\|(I-P)\widehat M_w\|_F\). By the SVD its square dominates \(s_m(\widehat M_w)^2\|(I-P)\widehat P_w\|_F^2\). Also \(\|(I-P)\widehat P_w\|_F^2=mD^2\le b_*\) (at least \(2m-d\) dimensions intersect when \(2m>d\)). Consequently the returned loss is at most \(\min_{w\text{ visited}}U_w\). Weyl's inequality gives \(s_m(\widehat M_w)\ge s_m(M)-r(T_w)\). Thus any visited point yields the additional comparison bound
\[
 mD^2(\widehat P,P)\le
 \min\{b_*,[r(T_w)/(s_m(M)-r(T_w))]^2\}
 \quad\text{if } r(T_w)<s_m(M).
\]
This also protects the result against a narrow terminal fit whose information is poor. Inadequate signal may yield just the trivial bound; a failed test is a decision to preserve width, not proof that the population signal is exactly zero.

**Concrete nonvacuous rate.** Take \(m=2,d\ge3\), \(f(x)=\kappa(u^\top x)^2/2+\epsilon v^\top x\), \(u,v\) unknown orthonormal, \(\epsilon>0\), and fix two centers \(c,-c\) without knowing \(u,v\). Assume \(|\kappa u^\top c|\ge\epsilon\); otherwise these two centers may reveal too little of the strong component. In each center's own block take offsets \(\pm\sqrt d\,e_i\) for every \(i\le d\), each replicated \(k\ge2\) times, so \(n=4kd\). At the initial point choose a common finite isotropic width \(>\sqrt d\) including its orthogonal width, with a positive kernel value at that radius. All offsets in each block have identical initial weight; blocks are disjoint. Each initial local slope has conditional noise covariance \((2\sigma^2/n)I_d\), since its unweighted Gram is \((n/2)I_d\). Therefore \(T_0T_0^\top=I_{2d}/n\). The two center slopes are \(\pm\kappa(u^\top c)u+\epsilon v\); division by \(\sqrt2\) gives \(s_2(M)=\epsilon\). Under the uniform distribution on the designed observations the gradient second moment is \(\kappa^2[(u^\top c)^2+1]uu^\top+\epsilon^2vv^\top\), so \(\lambda_m=\epsilon^2\). Within-replicate calibration has \(\nu=4d(k-1)\). Set
\[
 R=A_\nu\sigma(\sqrt{2d}+\sqrt{2\log(3L/\delta)})/\sqrt n.
\]
If \(R\le\epsilon/2\), the returned loss is at most \(\min\{b_*,4R^2/\epsilon^2\}\) with probability \(1-\delta\), because the initial width is always visited. For all SNRs at \(m=2\), the slightly looser bound \(\min\{b_*,4b_* R^2/\epsilon^2\}\) follows by the trivial bound when \(R>\epsilon/2\). Here \(d\le3(d-m)\). This is a high-probability rate in a fixed-design experiment, not a claim of minimax equivalence for the Gaussian random-design experiment in problem §2. The geometry was chosen to make the conditioning and nonzero center signal verifiable on paper; accuracy for arbitrary finite designs follows instead from their actual certificate.

**A genuinely decoupled path with informative recovery.** For a second explicit instance take the same two-center model, preset \(c=e_1\), preset the pilot to \((e_1,e_2)\), and consider the parameter value \(u=e_1,v=e_2\). In each center's block take \(k\ge2\) repeats at each offset \(\pm R_0e_i,\pm \rho e_i\), \(0<\rho<R_0\), \(n=8kd\). Use the indicator of the unit ellipsoid as kernel. Start with all widths (including the orthogonal width) equal to \(W>R_0\); give each pilot axis one narrower proposal \(w\in(\rho,R_0)\). Once coordinate \(a\) narrows, only its small-radius pairs contribute to that slope. By the same diagonal WLS computation, \(T_{w'a}T_{w'a}^\top=I_2/(4k\rho^2)\) at its proposed move, regardless of the other coordinate's width. Initially \(T_0T_0^\top=I_{2d}/[4k(R_0^2+\rho^2)]\). Let \(t=\log(3L/\delta)\), \(C=\sqrt2+\sqrt{2t}\), \(\nu=8d(k-1)\), and use Lemma B's joint event. If
\[
 \epsilon\le\sigma C/(2\sqrt k\rho),\qquad
 |\kappa|>3 A_\nu\sigma C/(2\sqrt k\rho),\qquad
 R_{\rm init}=\frac{A_\nu\sigma(\sqrt{2d}+\sqrt{2t})}{2\sqrt{k(R_0^2+\rho^2)}}<\epsilon/2,
\]
then coordinate 1 shrinks and coordinate 2 freezes at its wide value, with returned loss at most \(4R_{\rm init}^2/\epsilon^2\). These inequalities coexist: at fixed \((d,\delta,\epsilon,\sigma)\), set \(R_0=\sqrt{2d}\), first take \(k\) large for the third inequality (the chi-square quantile ratio tends to one), then take \(\rho\) sufficiently small and \(|\kappa|\) sufficiently large. Equivalently the exact three inequalities themselves give a finite certificate for every parameter configuration satisfying them. Only the example's parameter happens to align with the preset coordinates. The procedure and the general coverage guarantee apply to every rotation.

## Potential Weak Points / Assumptions to Check

- The exact certificate assumes quadratic means. The unadjusted affine version additionally requires moment cancellation, supplied here by paired design. For unpaired generic data the quadratic adjustment can need \(\binom{d+2}{2}\) points per window and uses quadratic ambient features. A compact neighborhood of 30 generic points in dimension 25 cannot typically support that fit. This result gives no certificate on the canonical sine/tanh benchmark or the production ADP implementation.
- The model is homoskedastic conditionally Gaussian and has a positive calibration residual degree count. Diagonal covariance alone cannot justify the quantiles used here. Unknown pilot directions are permissible; a pilot coordinate tests a mixture of true directions until it aligns.
- The rate example certifies the selected output through an available starting estimator. It does not assert that a frozen candidate strictly improves on that estimator, or that all strong curved axes must shrink. A strong coordinate passes whenever the displayed directional signal margin holds. Compact masks can cause rank loss; those proposals are frozen.
