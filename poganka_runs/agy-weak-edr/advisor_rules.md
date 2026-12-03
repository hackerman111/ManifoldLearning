# Process Advisor Standing Rules

## Prover Discipline
- Cite promoted `ledger.md` lemmas (`L#`) by ID rather than re-deriving them; avoid excluded patterns (`D#`).
- Remove all informal scratchpad notes before submitting drafts.
- Match theorem statements to proofs verbatim (exact constants, exponents, quantifiers, hypotheses) and explicitly flag any narrowing or substitution relative to `problem.md` (noise model, objective definition, or oracle vs. observable rules).
- Audit data dependence across iterations: whenever step `k >= 1` weights, neighborhoods, or parameters depend on responses `y`, do not treat them as independent of noise `eps` conditional on `X` without an explicit, justified proof step.
- Guard all boundary and degeneracy cases: strict (`<`) vs. non-strict (`<=`) inequalities, `0/0` denominators, rank-deficient local designs, and clamped boundary regimes.
- Run numerical or symbolic sanity checks on every asymptotic limit, Jacobian/volume factor, inequality direction, and discretization bound before including it.
- State symbol conventions explicitly (e.g., squared vs. unsquared `SNR`) to prevent cross-draft threshold ambiguity.

## Verifier Discipline
- Assume every step, inequality direction, constant, and citation is false until checked; run targeted falsification scripts for limits, discretization claims, and weighted-sum inequalities.
- Run a **Spec-Fidelity & Statement-Match Audit**: verify proved constants/hypotheses match the theorem statement and flag unstated substitutions (surrogate objectives, narrower noise models, oracle vs. observable rules).
- Run a **Multi-Step Conditioning Audit**: check whether `k >= 1` adaptive weights or parameters introduce unaddressed `eps`-dependence under `X`-conditioning.
- Test boundary and scaling regimes (small-parameter limits, rank-deficient local designs, unequal cell sizes, weighted vs. unweighted averages).
- Cross-Draft Verifier: check for contradictory scaling claims, unstated assumption differences, and notation drift across drafts.

## Orchestrator, Summarizer & Advisor Discipline
- Orchestrator & Advisor: hold NO mathematical opinions; do not speculate on answers, recommend mathematical proof techniques, or judge directions promising/dead.
- Summarizers: keep `briefing_p*.md` <= 700 words with `path:line-range` pointers, citing `ledger.md` (`L#`, `D#`) instead of quoting proofs.
