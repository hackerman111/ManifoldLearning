# Draft p3 — Round 1

- **Direction:** Goal 3, certified changes of the returned projector and stability up to mass failure.
- **Method:** Gaussian characteristic moments, deterministic comparison of quadratic forms on a confidence set, and a finite-design slab bound.
- **Dependencies:** None.
- **Python Checks:** None. All statements below are proved analytically.

## Main Claim

For independent identically distributed observations with standard Gaussian predictors and conditional response law depending only on the index, one can accept an adaptive ADP proposal only when its improvement in capture is certified simultaneously for **every** unit vector in the true EDR space. No noise variance, weak eigenvalue, separate validation data, or independence between ADP neighborhoods is needed. With probability at least $1-\delta$, every accepted change increases all these captures, including the benchmark coordinate $B_\star e_3$, and the total operator-norm movement of the accepted projectors is bounded. The proposed safeguard can abstain. Its computable certificate need not be informative at $n=1000$. A different readout from the same reference gives a worst-principal-angle oracle inequality. Uniform oracle selection with vanishing projector risk is impossible over all smooth links even for two explicit candidates and a fixed positive weak gradient eigenvalue. Under the default compact kernel, affine general position and $N_{\rm loc}>d$, continued geometric bandwidth shrinkage must eventually fail the mass test.

## Proof

### Lemma A. An observable, simultaneous radius for the true projector

Assume $1\le m<d$, $X\sim N(0,I_d)$, and $Y\mid X$ has a law depending only on $P_*X$ for an orthogonal rank-$m$ projector $P_*$. This holds for the model with independent additive errors. Take $n\ge1$ iid copies, $0<\delta<1$. Pick a deterministic finite list $(t_j,s_j)\in\mathbb R^d\times\mathbb R$, $1\le j\le r$, and deterministic weights $a_j>0$. Write
\[
V_j=a_j(X-i t_j)\exp(i t_j^T X+i s_jY),\qquad C^2=\sum_{j=1}^r a_j^2(d+\|t_j\|^2).
\]
Form the real matrix $H$ with paired columns $\Re\mathbb E V_j,\Im\mathbb E V_j$, and its sample-mean version $\widehat H$. Let $Q$ be its top $m$ left singular projector, with deterministic measurable completion/tie breaking (e.g. use coordinate projections and Gram–Schmidt within tied eigenspaces). Write $\hat s_m$ for its $m$-th singular value, padding by zeros. Put
\[
b=C/\sqrt{n\delta},\quad \rho=\min(1,b/\hat s_m),
\]
with $\rho=1$ at zero denominator. Then $\Pr(\|Q-P_*\|_{\rm op}\le\rho)\ge1-\delta$.

Indeed, conditional on $P_*X,Y$, the vector $X_\perp=(I-P_*)X$ has its unconditional Gaussian law by the stated regression assumption and Gaussian independence. Differentiating its Gaussian characteristic function gives $\mathbb E[X_\perp e^{it^TX_\perp}]=i(I-P_*)t\,\mathbb E[e^{it^TX_\perp}]$. This makes $(I-P_*)H=0$. Independence across observations, the real/imaginary norm identity and the unit modulus of the phase give $\mathbb E\|\widehat H-H\|_F^2\le C^2/n$. Markov's inequality bounds the Frobenius error by $b$ on one event of probability at least $1-\delta$. If $\hat s_m>0$, multiply $\widehat H$ by its first $m$ right singular vectors and then by the inverse leading singular diagonal. The projection of this orthonormal left basis onto $S_*^\perp$ has operator norm at most $b/\hat s_m$. For two equal-rank orthogonal projectors this norm equals their operator-norm difference (the largest principal sine, by the two-dimensional principal-angle blocks). The projector difference is always at most one. The event controls comparisons involving **all** projectors, including those computed on these same observations.

A specific tuning-free dictionary apart from the confidence level is the first $r=\lceil\log_2(n+1)\rceil$ entries of a fixed enumeration of $\mathbb Q^{d+1}$, with $a_j=2^{-j}/\sqrt{1+\|t_j\|^2}$. Any fixed enumeration suffices for the asymptotic statement, e.g. order rational vectors written in reduced form by the largest absolute numerator or denominator, then lexicographically in each finite shell. Then $C^2\le d/3$. For a fixed identifiable model, the following argument shows that such a dictionary eventually has full population rank. It gives no model-independent lower bound on that rank's smallest nonzero singular value.

Suppose $\mathbb E|Y|<\infty$, $f(x)=\mathbb E[Y\mid X=x]$ is $C^1$ and $G=\mathbb E[\nabla f\nabla f^T]$ is finite of rank $m$. If a unit $w$ annihilates the real and imaginary population columns at all rational pairs, it annihilates them at all real pairs by dominated convergence on bounded frequency sets (divide out each positive weight first). For $\phi(t,s)=\mathbb E e^{i(t^TX+sY)}$, differentiation under the expectation gives $\partial_w\phi=-(w^Tt)\phi$. At $t=t_0+uw$ with $t_0\perp w$, its solution is $e^{-u^2/2}\phi(t_0,s)$. Uniqueness of characteristic functions implies $w^TX$ is independent of $((I-ww^T)X,Y)$. Consequently the regression mean is a function of $(I-ww^T)X$ almost surely. For almost every perpendicular coordinate the regression is constant almost everywhere along its line, hence constant on the line by continuity. These perpendicular coordinates are dense by full Gaussian support, and continuity of $\partial_w f$ gives $\partial_w f=0$ everywhere. Thus $w\in\ker G=S_*^\perp$, where the last equality uses the index representation and rank $m$. The full list therefore spans $S_*$; finite dimension supplies a finite full-rank prefix, with $m$-th singular value $s>0$. Larger prefixes have singular value at least $s$ by positive semidefinite ordering of their column Gram sums $HH^T$. The uniform second-moment bound and the singular-value perturbation inequality give $\hat s_m\ge s/2$ with probability tending to one. Hence $\rho=O_{\Pr}(n^{-1/2})$ for each such fixed model at fixed $d,\delta$, with model-dependent constants. An economical finite predeclared dictionary also gives Lemma A; it may fail to span the signal.

### Lemma B. A safeguard for every true-axis capture

Start with any fitted rank-$m$ projector $P$ and propose $P'$ by any measurable rule. Use the same $Q,\rho$ at every iteration, and a fixed dimensionless $c\in(0,1)$, e.g. $c=1/10$. Set $\Delta=P'-P$, and let $U$ be any orthonormal basis for $Q$. Accept a nonzero change exactly when
\[
\lambda_{\min}(U^T\Delta U)\ \ge\ (2\rho+c)\|\Delta\|_{\rm op}. \tag{1}
\]
Otherwise return the incumbent and stop. An identical proposal may also terminate. Other natural ADP termination events return the last accepted state. All quantities in (1) are computable using bases and matrices of order $O(m)$, since the range of $\Delta$ is in the span of the two candidate bases.

On Lemma A's event, for a unit $v\in S_*$, let $q=Qv/\|Qv\|$ when nonzero. The principal sine between $q,v$ is $\|(I-Q)v\|\le\rho$. When $Qv=0$, choose any unit $q\in\operatorname{col}Q$; now the principal sine is one and necessarily $\rho=1$. In both cases $\|vv^T-qq^T\|_*=2\sin\angle(v,q)\le 2\rho$, by diagonalizing on the span. Thus an accepted change satisfies
\[
v^T(P'-P)v\ge q^T\Delta q-2\rho\|\Delta\|_{\rm op}\ge c\|\Delta\|_{\rm op}.
\]
This single event controls all choices of $v,P,P'$ and all times, without a union bound. In particular $A_v=v^TPv$ never falls relative to its initial value. For every finite path of accepted steps, summing for one fixed unit $v\in S_*$ bounds $\sum_k\|P_{k+1}-P_k\|_{\rm op}\le (1-A_v(P_0))/c\le1/c$. A hypothetical infinite sequence therefore converges in operator norm to a rank-$m$ projector, since the rank-$m$ orthogonal projector identities $P^2=P=P^T,\,\operatorname{tr}P=m$ are closed. This is bounded variation, with no identification of its limit as $P_*$. Indeed the test can reject all proposals; if $2\rho+c>1$, no nonzero change qualifies. The rule never uses loss changes of order $\sigma^2/n$ or any proposed universal noise-floor fluctuation scale. Given actual proposals including a final accepted state, an observable absolute bound for it is $\sin\theta_{\max}(P,P_*)\le\min(1,\|P-Q\|_{\rm op}+\rho)$, by the triangle inequality.

The rule admits nonzero changes. For example, if $d\ge2m$, the incumbent is orthogonal to $\operatorname{col}Q$ and the proposal equals $Q$, then the left side of (1) and $\|\Delta\|_{\rm op}$ both equal one. Acceptance occurs whenever $2\rho+c\le1$. Conversely, when $2m>d$, the incumbent necessarily meets $\operatorname{col}Q$ nontrivially. A unit vector in their intersection already has incumbent capture one, so (1) rejects every nonzero change. These examples quantify a cost of simultaneous strict improvement in every direction.

For an alternative **finite-list** readout choose the earliest minimum of $\|P_k-Q\|_{\rm op}$ over available candidates. On the same event, the selected projector has largest principal sine at most $\min_k\|P_k-P_*\|_{\rm op}+2\rho$ by two triangle inequalities. Thus any available competitive step gives an absolute bound for every weak-axis miss $1-v^TPv\le\|P-P_*\|_{\rm op}^2$. This second rule does not imply individual-axis monotonicity; (1) does. Computing moments costs $O(ndr)$ and obtaining reference left vectors from the skinny matrix costs $O(dr^2+r^3)$ for $2r\le d$; no $d\times d$ covariance is required.

### Lemma C. A finite-design obstruction to coupled continuation

For the default kernel $K(u)=(1-u^2)_+$, assume $n>d$, $d\ge1$, and every $d+1$ observed predictors are affinely independent (almost surely under an iid Lebesgue density). Define
\[
b_X=\tfrac12\min_{|I|=d+1}\min_{\|u\|=1}\big(\max_{i\in I}u^Tx_i-\min_{i\in I}u^Tx_i\big)>0.
\]
For each subset the range is continuous on a compact sphere and could vanish only if its points lay on an affine hyperplane. There are finitely many subsets. Every slab of half-width $h<b_X$ consequently contains at most $d$ data points, uniformly in its orientation and center. For any allowed metric state, the leading unit basis vector $u$ has normalized eigenvalue one, so $(x-c)^TA_k(x-c)\ge |u^T(x-c)|^2/h_k^2$. Kernel weight is zero outside this slab and at most one everywhere. Thus every center mass and the average center mass are at most $d$ for $h_k<b_X$, for arbitrary centers, bases, spectra and bisection values. If $N_{\rm loc}>d$, bisection cannot succeed at any such scale. A geometric schedule $h_k=h_0/a^k,\ a>1$, must therefore stop no later than the first $k\ge0$ with $h_k<b_X$, unless a floor or another stopping condition terminates it sooner. This applies to $d=25,N_{\rm loc}=30$, with no assertion that $b_X$ exceeds the benchmark floor $0.5$. Any numerical mass tolerance requires $N_{\rm loc}-\mathrm{tol}>d$ for the same infeasibility conclusion. On a path formally forced to continue shrinking with feasible or infeasible states, $\|A_k\|_{\rm op}=h_k^{-2}\to\infty$ by spectrum normalization. Thus full finite-metric convergence cannot accompany this unbounded schedule. Returning and then holding the last complete tuple makes the accepted finite path stationary after termination by definition; no convergence theorem for the original solver or for freely evolving $\alpha,\ell$ follows.

### Lemma D. Fixed weak gradient energy does not ensure competitive step selection

For each $n\ge1$, $1\le m<d$, $\sigma,\lambda>0$, let $W$ comprise $m-1$ orthonormal fixed strong axes $w_j$, and take orthonormal $u,v\perp W$. Use iid standard Gaussian predictors, independent $N(0,\sigma^2)$ errors and either conditional mean
\[
f_e(x)=\frac{K}{2}\sum_{j=1}^{m-1}(w_j^Tx)^2+a_\omega\sin(\omega e^Tx),\quad e\in\{u,v\},\quad a_\omega^2=\frac{2\lambda}{\omega^2(1+e^{-2\omega^2})},\quad K^2>\lambda,\quad \omega>0.
\]
The gradient moment has block eigenvalues $K^2$ (multiplicity $m-1$) and $\lambda$: mean-zero independent strong coordinates give vanishing off-diagonal entries; $\mathbb E\cos^2(\omega Z)=(1+e^{-2\omega^2})/2$. Its range is the exact minimal EDR space since the smooth regression under full support cannot be constant along a direction with nonzero gradient energy (the line argument of Lemma A applies). Supply the deterministic two-candidate list $P_u=P_W+uu^T,P_v=P_W+vv^T$ to the selector. Each distribution has an exactly correct candidate. Selecting the wrong one gives weak-axis capture zero and $mD^2=1$.

Writing $M=\mathbb E(f_u-f_v)^2=2\lambda\tanh(\omega^2)/\omega^2$, since the two centered sine terms are independent, the two sample-law densities $p,q$ have affinity
\[
R=\int\sqrt{pq}=\mathbb E_X\exp[-\textstyle\sum_{i=1}^n(f_u(x_i)-f_v(x_i))^2/(8\sigma^2)]\ge e^{-nM/(8\sigma^2)}.
\]
This follows by completing the square for the pair of Gaussian response densities and applying Jensen. Cauchy–Schwarz applied to $|\sqrt p-\sqrt q|(\sqrt p+\sqrt q)$ gives $\mathrm{TV}(p,q)\le\sqrt{1-R^2}$. Any selector (also randomized) has sum of its two error probabilities at least $\int\min(p,q)=1-\mathrm{TV}$ by integrating its conditional probabilities of choosing each candidate. Thus the worst probability of entirely missing the weak axis is at least
\[
\tfrac12\big[1-\sqrt{1-\exp(-nM/(4\sigma^2))}\big]\longrightarrow\tfrac12\quad(\omega\to\infty).
\]
In fact an arbitrary rank-$m$ estimator $P$ obeys $mD(P,P_u)^2+mD(P,P_v)^2=2m-\operatorname{tr}(P(P_u+P_v))\ge1$, since $P_u+P_v$ has top $m$ eigenvalues summing to $2m-1$. Integrating pointwise against $\min(p,q)$ gives the same lower bound for the worst expected $mD^2$. The two-candidate minimax error over unrestricted $\omega$ is exactly $1/2$ if fair independent randomization is allowed, by uniform guessing. The candidate list is an explicit testing experiment, not a claim that both subspaces arise on a particular ADP trajectory. The nonuniformity uses unbounded curvature across the family, since $a_\omega\omega^2$ grows with $\omega$; the link of each individual experiment is smooth with bounded Hessian.

## Potential Weak Points / Assumptions to Check

The model's conditional-mean and uncorrelated-noise assumptions alone do not imply iid observations, Gaussian predictors, or an index-structured conditional response law; Lemmas A–B explicitly add these. The reference estimates projector geometry and does not need the coordinate $B_\star e_3$ to be an eigenvector of $G$. The algorithm uses a deterministic dictionary and an observable singular value, which can be very small. Neither Lemma A nor the radius can promise the seed-7 change is actually certified or rejected without applying the rule to those data (the monotonicity statement is probabilistic). The error bound can be vacuous and the monotonic safeguard sacrifices improvements that leave even one strong direction exactly unchanged. An oracle guarantee for the second readout relies on the existence of a good candidate. Lemma D gives a lower bound even with perfect candidate availability; it does not exclude rates with explicit uniform curvature or signal-strength conditions. Lemma C applies only under its compact-support, normalisation, general position and target assumptions. It supplies a stopping obstruction, without an attractive full coupled fixed point.
