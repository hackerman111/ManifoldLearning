# Verified Ledger

Only isolated re-verified lemmas (`L#`) and verified dead ends (`D#`) belong here.
Promote entries exclusively via `cogentic_cli.py promote-lemma` or `record-dead-end`.

## Verified Lemmas

### L1: Opposite weak-slope SNR changes at identical initial metric and exact mass 30
- **Verified Evidence:** `/home/papayka/Documents/AMI/Vlad_EDR/EDR_code/cogentic_runs/cog-20261129-235933/rounds/r01/lemma_verify_1.md`
- **Promoted At:** 2026-11-30T00:14:57.646591+00:00

# Equal-mass compact-kernel windows can have opposite weak-slope SNR changes

Fix \(d=3\), fitting and localization basis \(B=[e_1,e_2]\), anisotropy \((1,1/2)\), and a single center at zero. Here \(e_j\) denotes the \(j\)-th coordinate vector in \(\mathbb R^3\). For \(h>0\) and \(\alpha\in[0,1]\), put \(t=h^{-2}\), \(s=t\alpha^2\), and assign a design point \(x=(x_1,x_2,x_3)\) raw weight
\[
w(x;t,s)=\max\bigl\{0,1-[t(x_1^2+x_2^2/2)+s x_3^2]^2\bigr\}.
\]
Choose \(\alpha\) by exact mass matching, \(\sum_i w(x_i;t,t\alpha^2)=30\). At each resulting window, fit weighted least squares with a free intercept, covariates \((x_1,x_2)\), normalized weights \(w_i/\sum_j w_j\), and a ridge penalty \(\tau\ge 0\) on the two slopes. Equivalently, the fit minimizes the normalized weighted residual sum of squares plus \(\tau\) times the squared Euclidean slope norm.

Let the response mean be \(f(x)=x_1^2/2+\varepsilon x_2\), with \(\varepsilon>0\), and let the errors be independent \(N(0,\sigma^2)\), with \(\sigma>0\). For the fitted second slope \(\widehat b_2\) and fixed design \(X\), define the squared weak-slope SNR by
\[
I=\frac{\mathbb E[\widehat b_2\mid X]^2}{\operatorname{Var}(\widehat b_2\mid X)}.
\]

**Claim.** There are two fixed designs with 33 observations each and a common initial bandwidth \(h_0=\sqrt{10}\), initial complement scale \(\alpha_0=1/5\), and initial positive \(I\). There is a \(\delta>0\) such that for every common increment \(0<\eta<\delta\), shrinking the bandwidth to \((h_0^{-2}+\eta)^{-1/2}\) and matching mass exactly increases \(I\) in one design and decreases it in the other. Both conclusions hold for any finite \(\tau\ge 0\). Thus the initial bandwidth and its shrinkage, target mass, initial complement scale, and anisotropy together do not determine the sign of the local SNR change in this fixed-design experiment.

## Proof

Set \(t_0=1/10\) and \(s_0=1/250\). Each design has one observation at zero and two groups \(A,B\) of 16 observations each. In a group \(j\), use all eight independent sign choices of one triple of positive coordinate magnitudes, with each choice repeated twice. Write \(b_j=x_2^2\), \(v_j=x_3^2\), and \(u_j=x_1^2+x_2^2/2\) for their common values in that group. Set
\[
(b_A,b_B)=(4,1),\qquad (q_A^0,q_B^0)=(3/8,\sqrt{3}/8),
\qquad u_j=(q_j^0-s_0v_j)/t_0.
\]
Use \((v_A,v_B)=(16,1)\) in the first design and \((1,16)\) in the second. Both designs have positive \(x_1^2=u_j-b_j/2\) because \(q_A^0-16s_0>2t_0\) and \(q_B^0-16s_0>t_0/2\). At \((t_0,s_0)\), the two kernel arguments \(t_0u_j+s_0v_j=q_j^0\) lie in \((0,1)\). The mass is
\[
1+16\bigl(2-(q_A^0)^2-(q_B^0)^2\bigr)=30,
\]
since \((q_A^0)^2+(q_B^0)^2=3/16\). The initial value of \(\alpha\) is \(\sqrt{s_0/t_0}=1/5\).

Near \((t_0,s_0)\), the mass equation is
\[
(tu_A+sv_A)^2+(tu_B+sv_B)^2=3/16.
\]
Its left-hand side has positive \(s\)-derivative \(2(q_A^0v_A+q_B^0v_B)\) at the initial point. The implicit function theorem gives a differentiable \(s(t)\) there. By continuity, on an open interval around \(t_0\), \(0<s(t)<t\) and \(0<q_B(t)<q_A(t)<1\), where \(q_j(t)=tu_j+s(t)v_j\). For each \(t\) in this interval, the mass is nonincreasing in \(\alpha\) on \([0,1]\) and strictly decreasing near the interior root \(\sqrt{s(t)/t}\), where both groups are active. These properties imply uniqueness of the mass root on \([0,1]\).

For a fixed \(t\) in that interval, write \(w_j(t)=1-q_j(t)^2\) for the common weight in group \(j\). Sign symmetry gives weighted means zero for the two covariates, a diagonal slope Gram matrix with positive diagonal entries before adding the ridge, and \(\sum_i w_i x_{i2}x_{i1}^2=0\). The normal equation for the second slope therefore gives
\[
\widehat b_2=\frac{\sum_i w_i x_{i2}y_i}{\sum_i w_i x_{i2}^2+30\tau}.
\]
The numerator has mean \(\varepsilon\sum_i w_i x_{i2}^2\) and variance \(\sigma^2\sum_i w_i^2x_{i2}^2\). The squared SNR is
\[
I(t)=\frac{16\varepsilon^2}{\sigma^2}\frac{(4w_A(t)+w_B(t))^2}{4w_A(t)^2+w_B(t)^2}.
\]
The ridge cancels, and the initial value is identical and positive in both designs. The quadratic strong component contributes zero to the expected weak slope, so this also equals the squared standardized mean shift relative to the response mean \(x_1^2/2\).

Differentiating \(q_A(t)^2+q_B(t)^2=3/16\) at \(t_0\) and substituting \(q_j'(t_0)=u_j+s'(t_0)v_j\) gives
\[
q_A'(t_0)=\frac{q_B^0(u_Av_B-u_Bv_A)}{q_A^0v_A+q_B^0v_B},
\qquad u_Av_B-u_Bv_A=\frac{q_A^0v_B-q_B^0v_A}{t_0}.
\]
The sign of \(q_A'(t_0)\) is negative for the first design, since \(3-16\sqrt3<0\), and positive for the second, since \(48-\sqrt3>0\). The sum \(w_A+w_B\) is constant. For \(r=w_A/w_B\), this gives \(r'=(w_A+w_B)w_A'/w_B^2\), where \(w_A'=-2q_A q_A'\). Thus \(r'(t_0)\) has the opposite sign from \(q_A'(t_0)\). At the common initial point \(0<r<1\) and
\[
\frac{d}{dr}\frac{(4r+1)^2}{4r^2+1}=\frac{8(4r+1)(1-r)}{(4r^2+1)^2}>0 .
\]
Therefore \(I'(t_0)>0\) in the first design and \(I'(t_0)<0\) in the second. By the definition of these strict derivatives, the signs of the changes persist for every sufficiently small common positive increment in \(t\), which strictly decreases \(h=t^{-1/2}\). \(\square\)

Source fragments are Lemma C of [draft p1](draft_p1.md) and its two audits ([individual](verdict_ind_p1.json), [cross-draft](verdict_cross.json)).

## Excluded Dead Ends & Counterexamples

### D1: Universal SNR direction from shared bandwidth shrinkage and fixed local mass
- **Summary:** L1 supplies two independently verified counterexamples to a universal direction under a common initial metric, exact mass, the same smooth link, and the same noise.
- **Evidence:** `/home/papayka/Documents/AMI/Vlad_EDR/EDR_code/cogentic_runs/cog-20261129-235933/rounds/r01/lemma_verify_1.md`
- **Recorded At:** 2026-11-30T00:14:57.724669+00:00

