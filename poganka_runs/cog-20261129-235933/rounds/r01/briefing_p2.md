# P2 briefing · Goal 2 · Round 1

## Direction and scope

Give either an oracle-free rule that decides when to preserve a weak effective width while shrinking strong curved widths, together with finite-sample projector recovery, or a sharp impossibility for a precisely specified metric and estimator class. Name the design, link class, noise law, permitted observations and optimization assumptions. The benchmark loss is \(mD^2\); the Assouad comparison \(\sigma^2(d-m)/(n\lambda_m)\) is for the weak-linear subclass, with the lower bound truncated at constant loss. [Problem](../../problem.md#4-target-mathematical--algorithmic-questions)

## Evidence and prior attempts

There are no verified L# or D# entries and no recorded rounds. Use the stipulated baselines in `problem.md:45–58` under the hypotheses summarized in `literature.md:5–11`.

- `dbcc3ea:docs/tex/ADP_LOO1_WLS.tex:222–244,693–725`. Subcritical exponent gives a positive attracting scalar fixed point for a weak quadratic under aligned Gaussian localization at fixed \(h,s_1\). Positivity controls neither absolute width across shrinking \(h\) nor sample error and direction rotation.
- `dbcc3ea:docs/tex/ADP_LOO1_WLS.tex:1073–1108`. Fixed-mass bandwidth shrinkage hurt weak-axis capture despite lower empirical loss; sequential deflation inherited strong-axis angle error. The empirical objection is that neither mass nor residual loss measures identifiable weak information. The coordinate \(z_3\) of the example differs from the weakest eigenvector of the gradient moment (`literature.md:12`).
- `dbcc3ea:docs/tex/ADP_LOO1_WLS.tex:574–646`. The global population WLS comparison translates curvature and local spread into projector error. Its population eigengap and unpenalized global minimization supply no empirical selection, concentration or finite-solver certificate.

## Standing rules

Justify inequalities, quantifiers, edge cases and citations. Keep oracle parameters in assumptions or bounds only. In response-adaptive windows, justify uniform concentration or split i.i.d. samples before using fixed-window noise laws. State what happens at ties, infeasible mass, singular information and inadequate signal. [Advisor rules](../../advisor_rules.md)

## Starting angles

- **Window certification.** Consider a finite width grid and sample-split localization. Pilot axes determine candidate windows, preserving the absolute candidate weak width across strong-axis shrinkage. Evaluate with a projected Gram or Schur complement after adjustment for the other coordinates, squared-weight noise covariance, and a bias allowance. Under a specified Gaussian model, an independent residual variance estimate may be feasible. Freeze when a narrower candidate loses a prespecified confidence margin or has a worse error certificate. A useful test class is Gaussian design with strong even quadratic signal plus a weak linear term. Symmetry at a centered Gaussian window separates the population odd slope from quadratic nuisance. Recovery also requires a rank-revealing statistic for strong axes and a finite-sample control of nuisance leakage, including any loss from rotated pilot axes. See `literature.md:18–20`.
- **Restricted impossibility.** Arbitrary positive within-basis widths already fit a single tensor by setting \(h=\min_a h_a\) and \(\ell_a=(h/h_a)^2\). Any geometric lower bound must identify a coupling restriction, such as bounded anisotropy ratios or a mandatory positive spectrum floor. For an aligned compact-window subclass with orthogonal precision zero, weak local-linear information is bounded by the number of sampled observations in the window times its squared weak width. Design a two-point weak-axis rotation with likelihoods compared on the information actually available to the restricted estimator, and exhibit decoupled widths attaining the contrasting rate. Control possible information from overlapping windows, pilots, and response-adaptive selection. A bound for one local slope alone does not establish a projector lower bound for a multiwindow estimator.
