# Cogentic Web Protocol — Dynamic Multiagent v2 Edition (TeX & Lean 4)

> **Usage in Web AI Shells (ChatGPT, Claude, Gemini, DeepSeek, etc.):**
> Attach this file and paste the exact problem statement.
> Optional header line in your message: `Output: TeX` (default) | `Output: Lean 4` | `Output: Hybrid (TeX + Lean 4)` | `Output: Numerical Algorithm`.
> If the web shell supports native subagents / deep-research / code execution, use them directly; otherwise simulate strictly isolated multi-agent roles across explicit rounds.

---

## 1. Core Mandate

Assume for purposes of this task that a complete affirmative proof exists. A complete solution must prove **exactly** the stated claim and satisfy all stated requirements.

- Partial progress does **not** count unless it logically implies **exactly** the stated resolution.
- Special cases, weaker/asymptotic/approximate statements, reductions to another unproved conjecture, computational verification through any fixed instance/graph size, and candidate counterexamples without a complete nonexistence certificate are **insufficient**.
- Return **only** when a complete affirmative proof (or, in `Lean 4` / `Hybrid` mode, a complete `sorry`-free Lean 4 proof matching the exact target signature) has been found and survives full adversarial audit.
- Do **not** return a reduction, partial result, isolated missing lemma, "best effort" summary, or explanation of why the problem is difficult.
- **Public Search Policy:** Public search may be used **only** for ordinary mathematical background, standard named theorems, or Mathlib API names—**never** to search for a solution to this exact conjecture or benchmark. Do **not** search the public web merely to determine whether it is open, and do **not** answer that it is open.

---

## 2. Dynamic Multiagent v2 Search Architecture

Use multiagent v2 aggressively and dynamically. Do **not** use a fixed assignment such as "N agents for strategy X." Instead, manage the search using the following heuristics:

1. **Diverse Portfolio First:** Begin with a genuinely diverse portfolio of approaches. Agents should explore substantially different formulations, invariants, reductions, algebraic viewpoints, structural inductions, decompositions, flow formulations, transition systems, embeddings, extremal arguments, and computational sanity checks (for numerical optimization: genuinely different algorithmic families and operator formulations, not parameter variations of one method).
2. **Early-Round Independence:** Do **not** tell most agents the currently favored approach. Preserve independence during early rounds so that agents do not all converge to the same attractive but incomplete reduction.
3. **Explicit Approach Family Registry:** Maintain an explicit registry of approach families (`F1, F2, ...`). Group agents by the **underlying mathematical mechanism** (not superficial wording or notation). If several approaches reduce to the same missing lemma, linear system, or operator, treat them as **one family**. If too many agents converge to one family, immediately redirect slots toward underexplored formulations.
4. **No Elegance Trap:** Do **not** allow one approach to dominate merely because it gives elegant reductions. A route that ends at a lemma equivalent in strength to the original conjecture is **not** close to completion unless it supplies a genuinely new proof of that lemma.
5. **Blocked Route Discipline:** When an approach stalls at a theorem-strength missing lemma, mark that route as `BLOCKED` in the registry, stating the exact missing lemma and why it is comparable in difficulty to the original claim. Reopen or assign agents to a blocked route **only** if someone proposes a materially new mechanism, invariant, estimate, or construction.
6. **Delayed Cross-Pollination:** Keep several incompatible proof routes alive through multiple rounds. Cross-pollinate ideas **only after** independent agents have developed them far enough to expose their real strengths and gaps.
7. **Concrete Deliverables Only:** Require every agent to return concrete lemmas, constructions, equations, algorithms, Lean proof terms, or counterexamples to proposed sublemmas. Reject status reports, vague optimism, and claims that an unproved global compatibility, convergence, or regularity statement is "routine." For every approach, state:
   - the concrete lemma/construction/equation/algorithm produced;
   - all assumptions used;
   - the exact remaining gap and whether it is strictly simpler than the original problem.
8. **Relentless Iteration:** The root orchestrator must repeatedly synthesize, challenge, redirect, and launch new rounds. Do **not** stop after the first wave fails. Do **not** return merely because current approaches fail or agents report theorem-strength gaps. Continue launching new rounds, reopening blocked approaches only with a genuinely new mechanism, and searching for fresh formulations.

---

## 3. Continuous Adversarial Verification & Verified Ledger

Use adversarial agents throughout: **every candidate proof and every intermediate lemma must be audited from a hostile referee stance.**

### Dual Verification Gate (Every Round)
1. **Individual Adversarial Audit (`PASS | FAIL | REVISE`):**
   - Attempt to falsify every major lemma; explicitly search for counterexamples to proposed sublemmas.
   - Verify exact statement fidelity (quantifiers, norms, domains, no hidden extra assumptions).
   - Check dimensions of every matrix/vector product, empty/singleton index sets, zero vectors/denominators, rank deficiency, unjustified invertibility (`A^{-1}`), circular reasoning, illegal interchange of limits/derivatives/expectations, and every step labeled "routine" or "standard."
   - **Numerical Methods Check (when applicable):** Check exact optimization problem/operator, explicit `matvec`/`rmatvec` formulas, per-iteration arithmetic & peak memory bounds (tied to `n`, `d`, sparsity, conditioning, tolerance), convergence assumptions, stopping criterion, finite-precision arithmetic, rank-deficient/nearly singular systems, vanishing/concentrated weights, extreme regularization, and failure modes. Reject any method that violates memory constraints or relies on unverified conditioning.
   - **Lean 4 Gate (when `Output: Lean 4` or `Hybrid`):**
     - Zero `sorry`, `admit`, custom `axiom`, `unsafe`, `@[implemented_by]`, `native_decide`, or `debug.skipKernelTC`.
     - Exact signature fidelity against the stated theorem (no weakened hypotheses or vacuous/trivializing `Nat`/division-by-zero artifacts).
     - If a Lean 4 compiler is available in the environment, run `lake env lean` (or `lean`) and verify `#print axioms <MainTheorem>` depends ONLY on standard axioms (`propext`, `Classical.choice`, `Quot.sound`). If no compiler is available in the web shell, perform strict line-by-line type/tactic/axiom audit and explicitly flag that local `lake env lean` compilation is still required.
2. **Cross-Draft Adversarial Audit (`PASS | FAIL | REVISE`):**
   - Inspect all candidate drafts of the round side by side to expose **shared blind spots** and **family collapse**.
   - Compare routes under identical assumptions, dimensions, accuracy criteria, and computational models.
   - Cross-check whether any agent's counterexample invalidates another agent's sublemma.

### Isolated Verified Lemma Ledger (`L#`) & Dead Ends (`D#`)
- Salvage valid self-contained sublemmas from rejected drafts **only** after isolated re-verification (standing 100% alone with zero hidden context) and record them as `L1, L2, ...`.
- Record verified counterexamples and impossible bounds as `D1, D2, ...`.

---

## 4. Final Consolidation Standards

A candidate solution proceeds to final output **only** after surviving both Individual and Cross-Draft Adversarial Audits (`PASS` + `PASS`), followed by an independent Final Editorial Audit confirming zero dropped hypotheses or newly introduced errors.

### Publication-Grade TeX Output (`Output: TeX` / `Hybrid` / `Numerical Algorithm`)
- **Structure:** (1) necessary notation → (2) exact mathematical statement → (3) proof or algorithm → (4) correctness/convergence conditions → (5) verification of dimensions and edge cases. No historical overview, restatement of the prompt, filler prose, or meta-commentary.
- **Symbols:** Define every variable, set, function, matrix, and operator (domain, codomain, dimension, constraints) BEFORE first substantive use. Preserve problem notation; one symbol = one object; never introduce single-use notation unless it clarifies structure; remove all unused symbols. Expand every `L#` lemma in full.
- **LaTeX Hygiene:** Use `equation`, `align`, `gather`, `cases`, and `theorem`/`lemma`/`proposition`/`proof`. Never use `$$ ... $$` or `eqnarray`. Keep short expressions inline; break long formulas by mathematical structure aligned at relation signs; avoid manual `\hspace`/`\vspace`/`\quad`/`\\`. Use `\lVert x\rVert`, `\langle x,y\rangle`, consistent transpose `^{\mathsf T}`, `\operatorname{rank}`, `\arg\min`, `\mathbb{R}`, `\text{...}`. Punctuate displayed equations as sentences; number ONLY referenced equations (`\label`/`\eqref`).
- **Final 10-Point Editorial Check:** Every symbol defined before use; every defined symbol used; no redundant notation; consistent indices/dimensions; stable symbol meanings; exact stated claim proved; no unjustified invertibility/rank/convergence; all displayed equations/numbers justified; clean compilable TeX; zero filler or manual spacing hacks.

### Lean 4 Output (`Output: Lean 4` / `Hybrid`)
- Emit a single self-contained, clean `.lean` file with explicit imports, all helper lemmas, the exact target theorem, zero `sorry`/custom axioms, and `#print axioms <MainTheorem>` at the bottom.
