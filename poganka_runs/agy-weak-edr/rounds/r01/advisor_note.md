# Round 1 Process Review & Round 2 Note

- **Budget & Tokens:** 18/120 calls used (`rem=102`, 12 reserved for consolidate); prompts stayed 1008–1739 chars (`max=3500`) and briefings stayed 562–586 words (`<=700`). Round 1 yielded `L1`–`L5` and `D1`–`D3` in `ledger.md`.
- **Verifier Blind Spot:** All 3 provers and Individual Verifiers missed `eps`-dependence of `k >= 1` adaptive weights under `X`-conditioning; only Cross-Draft Verifier caught it, plus homoskedastic narrowing and `SNR` vs. `SNR^2` drift.
- **Recurring Prover Shortcuts:** Unproved theorem-to-algorithm links, surrogate-for-target substitutions, statement-proof mismatches, missing degeneracy/boundary guards, unchecked asymptotic/weighted-sum bounds, and leftover scratchpad notes (`p2`).
- **Effective Practice:** Verifier scripts (`rounds/r01/scripts/verify_p*.py`) caught concrete scaling/algebra failures (`D1`–`D3`) and should remain mandatory.
- **Round 2 Slot Allocation:** Keep 3 non-overlapping slots (`p1` -> Q1, `p2` -> Q2, `p3` -> Q3), each addressing its Round 1 `REVISE` blockers while citing `L1`–`L5` and respecting `D1`–`D3`.
- **Round 2 Process Focus:** Enforce the updated `advisor_rules.md` multi-step conditioning and spec-fidelity audits in provers and Individual Verifiers; keep briefings <= 700 words via `ledger.md` IDs and `path:line-range` pointers.
