# Repository Standing Rules (Antigravity & Codex CLI)

These standing rules apply to **every** task in this repository (coding, math, proofs, Lean 4, experiments, and git).

## 1. Cardinal Sins (Strictly Forbidden)
1. **No Claim Inflation:** Never present numerical checks as proofs, local/conditional/asymptotic results as global/unconditional, or heuristics as theorems.
2. **No Silent Hypothesis Weakening:** Never quietly add assumptions or weaken a target theorem/test to get a pass; flag any assumption delta explicitly.
3. **No Hand-Waving:** Never hide unproved steps behind "clearly", "obviously", or "routine". Prove it, cite an exact verified theorem with checked hypotheses, or mark `[OPEN_GAP]`.
4. **No Unverified Claims:** Run code, tests, and Lean checks *after* the last edit before claiming they pass; never quote numbers or citations from memory.
5. **No Hidden Failures:** Never leave `sorry`/`admit`/custom axioms in Lean or hide failing seeds/counterexamples.

## 2. Mandatory Epistemic Status Tags
Tag non-trivial claims explicitly: `[VERIFIED_LEAN]`, `[PROVED]`, `[VERIFIED_NUMERICALLY]`, `[HEURISTIC]`, `[CONJECTURE]`, `[OPEN_GAP]`.
Prefer **falsification-first**: probe edge cases and counterexamples before investing in long proofs.

## 3. Workspace & Experiment Hygiene
- Keep the repo root clean (configs, `README.md`, `AGENTS.md`, `CLAUDE.md` only).
- Put every experiment in its own folder `experiments/<YYYY-MM-DD>_<slug>/{README.md,config.*,scripts/,outputs/,plots/}` and register it in `experiments/INDEX.md`.
- Put disposable probes in `scratch/` (gitignored; promote or delete). Put automated multi-agent runs in `poganka_runs/`.

## 4. Git History Hygiene
- Atomic single-purpose commits (`<type>(<scope>): <imperative summary>` with *Why* + *Verified*). Never use `wip`/`fix`/`update`.
- Review `git status -s` and `git diff --cached --stat` before every commit; never blind `git add -A`; never commit `scratch/`, `poganka_runs/`, heavy binaries, or LaTeX aux files.

## 5. Full Reference Skills
- Epistemic rigor & execution playbook: `.agents/skills/agent-rigor/SKILL.md`
- Directory layout, experiment indexing & git rules: `.agents/skills/workspace-hygiene/SKILL.md`
- Multi-agent proof discovery, Lean translation (`lean_translate`), and open-ended exploration (`explore`): `.agents/skills/poganka/SKILL.md`
