# FerroFlow Agent Execution Contract

Follow [ROADMAP.md](ROADMAP.md) §7 on every task. If the file is absent from this checkout, read the contract with `git show 80bfc79:ROADMAP.md`.

## Autonomous Engineering

### Align before acting
- Before writing code for a nontrivial task, restate the user's goal, the core problem and the observable conditions for completion.
- Surface invariants, edge cases and architectural boundaries up front. Check the repository for answers and ask focused questions when missing information could change the result.

### Aim high and simplify
- Look for opportunities to improve speed, simplicity and clarity by 10×–100×. Treat these as ambitions. Measure actual effects against a reproducible baseline.
- Remove dead code and collapse redundant abstractions within scope while preserving behavior, reference implementations and portable fallbacks.
- Respect module boundaries between environment collection, policy definitions, training, kernels and serving. Comment on non-obvious constraints and decisions. Omit comments that merely repeat the code.

### Verify and learn
- Verify end-to-end behavior with relevant tests, benchmarks, type checks or UI simulations before claiming completion. Report evidence, failures and unverified cases.
- Add an automated regression or property test for every bug fixed. Demonstrate that the test detects the original failure.
- When corrected, propose a deterministic guardrail such as a lint, type constraint, CI check or skill update.
- Run training on the user's Colab CPU through the Colab CLI. Keep local training off unless the user changes this instruction. Verify the session hardware and executable hash before running, then retrieve and validate the results. Keep learning evidence separate from performance claims.

## Before Coding
1. Read `ROADMAP.md`, `STATUS.md`, and `experiments/index.jsonl`.
2. Claim **one** task ID (`PE-XX`) in `STATUS.md` and work on a branch/worktree `perf/PE-XX-short-name`.
3. Record baseline SHA (`Bprev`), hypothesis, target workload (`W0`–`W7`), primary metric, and acceptance threshold.
4. If a required benchmark, GPU, or MuJoCo fixture is unavailable, mark `BLOCKED`—never fabricate a pass.

## During Coding
- Keep the default CPU build (`cargo test --workspace`) green and dependency-light; feature-gate optional backends (`mujoco`, `gpu`).
- Never silently change seeds, physics, network dimensions, or evaluation budgets when claiming systems speedup.
- Keep `unsafe` small and documented behind safe APIs.
- Do not commit large run artifacts or checkpoints; write run manifests under `artifacts/runs/<run_id>/` (gitignored) and record experiment summaries in `experiments/index.jsonl`.

## Before Merge
Run:
```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```
Attach the PR handoff summary (`ROADMAP.md` §7) with raw metrics, hardware fingerprint, exact reproduce command, and rollback path.
