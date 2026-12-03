# Round 2 briefing for p2

## Assigned direction and scope

Work on Goal 2 (`problem.md:95–96`). Seek a nonvacuous projector recovery guarantee attributable to freezing relative to a specified synchronous shrink comparator, or an estimator-independent impossibility under the original model with a genuinely linear weak axis and a curved strong axis. The loss is $mD^2$. Specify the exact estimator and design, the statistical quantifiers, and whether the result applies to the production LOO1 output. An identifiability obstruction addresses uniform recovery under the original assumptions. A sharp bandwidth tradeoff would require a separate statement about jointly attainable rates for a defined kernel estimator class.

## Ledger and prior attempts

- L1 and D1 (`ledger.md:8–25,69–74`). Fixed mass 30, a common initial metric and the same smooth weak-linear link permit opposite weak-slope SNR responses to shrinkage. A freezing trigger based only on mass and metric parameters has no universal justification.
- `rounds/r01/draft_p2.md:28–56,64–76`. The fixed-menu procedure certifies actual coordinate decisions and an SVD projector on a quadratic Gaussian model. Its displayed rate follows already from the initial wide candidate, so this example gives no recovery improvement attributable to freezing.
- `rounds/r01/verdict_ind_p2.json:7–16`. Paired offsets cancel even terms, but a cubic aliases a linear fit even on replicated designs with positive center-gradient rank. The perturbation in this audit is in the weak link. A follow-up can keep that link exactly linear under both hypotheses and put the interpolation in the strong nuisance link.
- `rounds/r01/draft_p3.md:58–74` and `rounds/r01/verdict_cross.json:3–9`. The Gaussian testing argument keeps weak derivative energy fixed by increasing its frequency. That hypothesis family leaves the weak-linear class. A testing bound involving $mD^2$ needs no claim that exact candidates occur along ADP.

## Starting options

- **Exact fixed-design obstruction.** In $d=3,m=2$, consider equally represented design sites $(-3,0,0),(-1,1,0),(1,0,1),(3,0,0)$, which affinely span the ambient space. Compare $q(x_1)+\varepsilon x_2$ and $q(x_1)+\varepsilon p(x_1)+\varepsilon x_3$, where $q(t)=\kappa t^2/2$ and smooth disjoint bumps give $(p(-3),p(-1),p(1),p(3))=(0,1,-1,0)$ with zero derivatives at these knots. Check equality of the observed laws with identical Gaussian errors, bounded Hessians, and gradient energies $5\kappa^2,\varepsilon^2$ under the uniform design. Even knowing the strong axis does not resolve aliasing. For the two orthogonal weak alternatives, pointwise summed $mD^2$ loss is at least one. Consider whether fair randomization attains the resulting lower bound.
- **Full-support alternative.** With a common quadratic strong link and Gaussian $X\sim N(0,\operatorname{diag}(1,\eta^2,\eta^2))$, put the same weak linear slope on $e_2$ or $e_3$. Test whether the joint KL $n\varepsilon^2\eta^2/\sigma^2$ yields a uniform obstruction as $\eta\downarrow0$ despite fixed gradient energies. Identify what quantitative design condition would rule out this example.
- **Positive comparison.** The replicated two-radius example suggests comparing frozen and synchronized terminal fits with identical strong and complement widths. An observable margin should produce different decisions. Recovery needs a bound for the output after the decision and a lower bound or strict risk comparison for the synchronized fit. Allowing both methods to return the starting fit can eliminate the improvement.

## Standing rules and ADD

Follow `advisor_rules.md:6–12` on conditional measurability, comparator, no-freeze branch and estimator/output traceability. See `literature.md:6,9–12,18–21` for the standard-Gaussian Assouad scale, mass and LOO1 contracts, and the distinction between ADD’s $z_3$ and the weakest gradient eigenvector. The original assumptions permit weak-design aliasing or small design spread. Neither mechanism establishes a failure for isotropic Gaussian ADD with its sine, quadratic and tanh link. State the ADD scope explicitly.
