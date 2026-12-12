# FerroFlow Agent Execution Contract

Follow [ROADMAP.md](ROADMAP.md) §7 on every task.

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
