# Round 2 briefing for p1

## Direction and scope

Advance Goal 1 under problem.md:5–11,21–41,90–94. Give finite-sample directional error control conditional on \(X\) when the local WLS metric, centers, basis, direction, ridge, and stopping time may all depend on the fitting responses. Define the selected directional target and distinguish the noise-free coefficient discrepancy, actual conditional bias and variance, and a frozen-window SNR comparison. Give any negative phase claim with exact design, kernel, step-size and trajectory quantifiers.

## Ledger and prior attempts

- **L1 and D1** (ledger.md). The same starting metric, initial SNR, exact mass 30, compact kernel, smooth link, and homoskedastic Gaussian errors allow opposite SNR changes for every sufficiently small common positive step. The two constructed designs may have different subsequent complement scales. This verifies a local fixed-design impossibility and admits any finite nonnegative ridge.
- rounds/r01/draft_p1.md:14–38 and rounds/r01/verdict_ind_p1.json:5–27. Centered contrast algebra and the perturbation boundary pass for fixed choices. The variance calculation breaks after selecting the row with the same responses. Projection-based Taylor multipliers require true directions, so indicate their oracle inputs and consider ambient empirical distances as an envelope.
- rounds/r01/draft_p1.md:40–69 and rounds/r01/verdict_cross.json:3–14. The construction follows a local mass root at fixed alignment. The p2 pilot menu and p3 conditional-law reference give guarantees in their stated experiments. The same-response ADP path still needs its own argument.
- literature.md:9–11,19–20. Kernel weights use the squared-distance profile, and mass is an average across centers. The conditional fixed-objective identity and Gaussian fluctuation bounds require separate justification at adaptive iterates under second moments alone.

## Starting options

- For each realized row \(p\), the decomposition \(p^\top y-t=(p^\top f-t)+p^\top\varepsilon\) and the ridge, omitted-direction, and Taylor bounds are pathwise. Let \(D=\operatorname{diag}(\sigma_i)\) and whiten on its positive support, treating zero-variance coordinates as zero almost surely. If a design-measurable subspace of dimension \(r\) contains all possible \(Dp\), Markov on the squared projected whitened noise gives \(|p^\top\varepsilon|\le\|Dp\|\sqrt{r/\delta}\) simultaneously, including random rows. The full positive support always works. A finite predeclared menu admits Chebyshev plus union, including overlap and zero rows. Compare two selected contrasts on the same event using their difference row. Check whether the targets move with the weighted mean, and identify unknown variance or curvature inputs.
- \(\|Dp\|^2\) is the frozen-row variance evaluated at the selected geometry. Selecting the sign of a fixed contrast gives an absolute value whose conditional mean and variance can differ under equal first two moments. A linear perturbation shifts any frozen contrast by its design gain. For a selector run in both experiments the chosen row can change as well. Specify which comparisons concern the realized, frozen geometry and which concern the law of the selected estimate.
- A given geometric factor \(a>1\) requires extending L1. One option retains \(q_A^0,q_B^0,t_0,s_0\) and chooses both projected squared radii \(u_j\) small relative to \(1/(a^2t_0)\), with opposite orderings of \(u_A/q_A^0\) and \(u_B/q_B^0\) between designs. Set \(v_j=(q_j^0-t_0u_j)/s_0\), and rescale the weak squared coordinates together to fit below \(2u_j\) with their ratio still four. Verify the interior mass root, unchanged active groups and \(0<q_B<q_A<1\) throughout \([t_0,a^2t_0]\). The derivative numerator has a constant determinant sign on that interval. This would concern two prescribed windows with a fixed fitting basis. A claim about iterates actually produced by the adaptive optimizer needs its own argument.

## Standing rules

Declare the estimator, model, measurability and probability event. Mark added hypotheses and partial conclusions. Keep local directional error separate from returned-projector recovery. Identify every unknown used in a data-driven decision.
