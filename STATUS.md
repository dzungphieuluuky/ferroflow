# FerroFlow Status (`ROADMAP.md` Work-Package Tracker)

Last updated: 2026-12-12

## Gate A: Foundation (P0–P3)
| ID | Task | Status | Notes / Evidence |
|---|---|---|---|
| PE-00 | Workspace scaffold, pinned toolchain, CI, `STATUS.md`, `xtask` | **Done** | Root workspace `Cargo.toml`, `rust-toolchain.toml` (`1.100.1`), `xtask`, `AGENTS.md`, `experiments/index.jsonl`, `.github/workflows/ci.yml`; `fmt`/`clippy -D warnings`/`test --workspace` green |
| PE-01 | Workload registry, benchmark runner and comparator | **Done** | `benchmarks/workloads/w0..w7.toml`, `xtask` W0/W4 cold+steady runner, FNV-1a config hash, paired bootstrap 95% CI comparator (`PASS`/`FAIL`/`INCONCLUSIVE`) |
| PE-02 | Backend feasibility spike (`EXP-001`) | Not started | Prior informal spikes exist in `kaggle/phase4b/` and `rust/src/gpu_backend.rs`; formal W3/W4 parity + ≥5 paired runs pending PE-01 |
| PE-03 | Profiling/telemetry integration | Not started | Depends on PE-01 |
| PE-04 | Typed tensor/shape and trajectory storage contract | Not started | Depends on PE-00 |
| PE-05 | Preallocated trajectory + GAE/minibatch scratch (`EXP-002`) | Not started | Depends on PE-04 |
| PE-06 | MuJoCo serial FFI baseline, deterministic reset and step | Not started | Prototype exists in `rust/src/hopper.rs`; formal 1,000-step replay parity + W1 B0 pending |
| PE-07 | Parallel simulator worker pool and batching (`EXP-003`) | Not started | Prototype exists in `rust/src/vec_env.rs` (`VecEnvPool`); formal W1 scaling sweep pending |
| PE-08 | Bounded rollout transport | Not started | Depends on PE-05, PE-07, PE-02 |

## Gate B: Reference Policies & Generative RL (P4–P5)
| ID | Task | Status | Notes |
|---|---|---|---|
| PE-09 | Gaussian actor/critic PPO FP32 reference (`W2`/`W7` B0) | Not started | Prototype exists in `rust/src/ppo.rs` |
| PE-10 | BC dataset and action-chunk data pipeline | Not started | — |
| PE-11 | Diffusion BC policy and reference sampler | Not started | — |
| PE-12 | Flow-matching policy and reference ODE sampler | Not started | Flow RL prototype exists in `rust/src/fpo.rs` |
| PE-13 | DPPO reference training | Not started | — |

## Gate C–E (P6–P10)
`PE-14` through `PE-27`: **Not started** (see [ROADMAP.md](ROADMAP.md) §6).
