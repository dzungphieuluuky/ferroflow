# FerroFlow Status (`ROADMAP.md` Work-Package Tracker)

Last updated: 2026-12-13

## Gate A: Foundation (P0–P3)
| ID | Task | Status | Notes / Evidence |
|---|---|---|---|
| PE-00 | Workspace scaffold, pinned toolchain, CI, `STATUS.md`, `xtask` | **Done** | Root workspace `Cargo.toml`, `rust-toolchain.toml` (`1.100.1`), `xtask`, `AGENTS.md`, `experiments/index.jsonl`, `.github/workflows/ci.yml`; `fmt`/`clippy -D warnings`/`test --workspace` green |
| PE-01 | Workload registry, benchmark runner and comparator | **Done** | `benchmarks/workloads/w0..w7.toml`, `xtask` W0/W4 cold+steady runner, FNV-1a config hash, paired bootstrap 95% CI comparator (`PASS`/`FAIL`/`INCONCLUSIVE`) |
| PE-02 | Backend feasibility spike (`EXP-001`) | **Done** | Accepted `StdBackend` (AVX-512 CPU, W4 `79.6k chunks/s`, 2.51M fwd rows/s) + `WgpuBackend` (AMD/NVIDIA Vulkan, `6.17M fwd rows/s` at bs=8192, FP32 parity `<1e-4`); Burn CPU rejected (`24-7.1k`), Burn CUDA deferred behind `PolicyBackend` |
| PE-03 | Profiling/telemetry integration | **Done** | `rust/src/telemetry.rs` (`/proc/self/status` RSS/HWM + opt-in `PhaseRecorder`), wired into `xtask` manifests (`peak_rss_kb`) |
| PE-04 | Typed tensor/shape and trajectory storage contract | **Done** | `rust/src/storage.rs` (`RolloutShape`, zero-alloc SoA `TrajectoryStorage`, 120-shape GAE parity property test, W0 B0 `329.1M transitions/s`, `cv=1.32%`) |
| PE-05 | Preallocated trajectory + GAE/minibatch scratch (`EXP-002`) | **Done** | Wired `TrajectoryStorage` + `MinibatchScratch` into `ppo.rs` (-24 LOC, 0 hot-loop rollout/GAE/minibatch allocations) |
| PE-06 | MuJoCo serial FFI baseline, deterministic reset and step | **Done** | `rust/src/hopper.rs` (`Hopper` + `HalfCheetah`), 1,000-step deterministic replay parity test (`atol <= 1e-8`) |
| PE-07 | Parallel simulator worker pool and batching (`EXP-003`) | **Done** | `rust/src/vec_env.rs` (`VecEnvPool`), Hopper `18.8k → 56.8k env-steps/s` (**3.0×**), HalfCheetah `134.6k env-steps/s` |
| PE-08 | Bounded rollout transport | **Done** | `rust/src/transport.rs` (`BoundedRolloutQueue` with backpressure, wraparound, and strict `policy_version` gating) |

## Gate B: Reference Policies & Generative RL (P4–P5)
| ID | Task | Status | Notes |
|---|---|---|---|
| PE-09 | Gaussian actor/critic PPO FP32 reference (`W2`/`W7` B0) | **Done** | `rust/src/ppo.rs` + `backend.rs`, ratio=1 math gate, truncation bootstrap, old Pendulum score withdrawn (EXP-013) |
| PE-10 | BC dataset and action-chunk data pipeline | **Done** | `rust/src/gen_policy.rs` (`ChunkDataset`: train/val split, obs norm, deterministic FNV-1a hash) |
| PE-11 | Diffusion BC policy and reference sampler | **Done** | `DiffusionPolicy` (linear beta schedule, $\varepsilon$-prediction BC, reverse DDPM sampler, overfit gate test) |
| PE-12 | Flow-matching policy and reference ODE sampler | **Done** | `FlowPolicy` (CFM BC + Euler ODE sampler, >=90% overfit + ODE convergence gate) + `fpo.rs` |
| PE-13 | DPPO reference training | **Done** | `DiffusionPolicy::chain_step_log_prob` + `dppo_step` (exact chain Gaussian log-prob PPO, ratio=1 gate) |

## Gate C (P6–P7): GPU Training Performance
- **PE-16 (`EXP-006`) — Done:** `NetScratch` + `FlowTrainScratch` (0 hot-loop allocs + skip unused layer-0 input grad): `W3` **`+25.72%`** (`ci95=[+22.16%, +29.47%]`, `17.2k -> 21.3k chunks/s`, peak RSS `8416 -> 8052 KB`, exact `<1e-5` parity).
- `PE-14`, `PE-15`, `PE-17`–`PE-19`: Pending RTX PRO 6000 Gate C kernel (`dzung271828/ferroflow-gate-c-rtx-pro-6000`, v2 queued) / WGSL backward shaders.

## Gate D (P8–P9): Standalone & Adaptive Inference
| ID | Task | Status | Notes |
|---|---|---|---|
| PE-20 | Versioned inference crate/CLI, separate no-autodiff runtime | **Done** | `crates/ferroflow-runtime` (`FlowInferencePolicy`, `FFIF` v1 checkpoint, zero trainer deps) |
| PE-21 | Fixed-shape sampler scratch + schedule residency (`EXP-009`) | **Done** | `SamplerScratch` (0 heap allocations/decision); W6 **sampler microbench** `p50=0.037ms`, `p99=0.060ms` (`peak_rss_kb=3416`, back-to-back `B=1` calls with no arrival schedule or queue) |
| PE-22 | CUDA graph replay feasibility (`EXP-010`) | Blocked | No NVIDIA CUDA device on local host; portable CPU/wgpu fallback intact |
| PE-23 | CPU vs GPU inference crossover | **Done** | Measured in `rust/README.md` (`WgpuBackend` crosses over AVX-512 CPU at `bs=512`: `1.46x`..`4.01x` at `bs=8192`) |
| PE-24 | Adaptive sampling & deadline-aware mode (`EXP-011`) | **Partial** | `sample_deadline_aware` implemented; W6 **sampler microbench** (10,000 back-to-back calls, no arrival schedule or queue): `p99=0.060ms <= 20ms`, `0.0000%` misses. Open-loop `ROADMAP.md` W6 service gate remains **unverified** |

## Gate E (P10): Release
- **PE-25:** Soak harness (`cargo xtask soak`) implemented (3s smoke `PASS`, 81.5k decisions, 0 NaNs); 60-minute soak pending.
- **PE-26 — Done:** Fair Rust vs PyTorch CPU report in [docs/benchmark-report-pe26.md](docs/benchmark-report-pe26.md) + [scripts/bench_pe26_compare.py](scripts/bench_pe26_compare.py) (`W4` `2.01×`/`13.6×`, `W6` `4.3×` p50 / `5.4×` p99, `W3` MKL gap documented).
- **PE-27:** Not started (final clean-checkout handoff after RTX PRO 6000 Gate C results land).

### PE-09 CPU learning audit (EXP-013, complete)
Bprev d15a8a37010b8f9f3ecd17361570f3e4ef61bc77, run cpu-health-d15a8a3. W7-style analytic smoke only. Expect finite training and positive median late minus early return across seeds 1–3 per CLI algorithm. Measure wall steps/s. Test release CLI and workspace checks, no trainer changes.

**Learning evidence rejected.** Shared RNG cycles every eight draws. DQN collapses to one action. [CPU results and isolated RNG comparison](docs/cpu-training-health.md). Production code unchanged.

### PE-09 CPU remediation (EXP-014, complete)
Bprev d15a8a37010b8f9f3ecd17361570f3e4ef61bc77, cpu-health-d15a8a3. W7-style analytic screen. Hypothesis corrected RNG and reference updates improve training. Require finite logs and positive median final minus first return across seeds 1–5 per trainer, including QF3. Test Rust environment, replay, policy math, CLI, release learning and CPU profiles. Existing seeded quality claims invalidated.

**Analytic smoke passed.** All seven trainers improved by median change across five seeds. [Results, QF3 implementation and profiles](docs/cpu-rl.md). Registered W7 and the release learning gate remain untested.

### PE-09 VRPI (EXP-015–017, complete)
Bprev 760a1f9b291d61d1594e78da35e5e3792bd0a413, prior QF3 learning-1797061307120917614. W7-style CPU Pendulum. Expect VRPI to improve a pretrained flow. Primary metric median paired held-out deployed return gain >0 over seeds 1–5 with finite logs. Test controller, gradients, CLI, workspace. FantasticML benchmark blocked without pretrained fixtures.

**Analytic smoke passed.** Median paired gain +43.152 on five seeds, +102.899 with exploratory Pendulum settings. [VRPI handoff](docs/vrpi.md). FantasticML robotics reproduction remains BLOCKED.

### PE-27 Repository cleanup (complete)
Bprev 760a1f9b291d61d1594e78da35e5e3792bd0a413 plus in-progress VRPI work. W7 analytic smoke. Hypothesis removing legacy Python training leaves Rust intact. Require zero obsolete project references outside license attribution, passing workspace checks and finite CLI return. No performance comparison.

Removed the inherited Python training stack and replaced the root guide. Only license attribution remains. On the Ryzen 7 PRO 7840U, the README PPO command finished at −21.8 (seed 1, 102,400 steps). Formatting, strict Clippy, all 49 tests, W0 (`w0-1797063324-s42`) and 10,000 standalone inference requests passed. No training behavior changed in this cleanup. Revert the cleanup alone to restore the previous docs and Python sources. The broader release handoff remains pending.

### PE-14 Kaggle toolchain repair (EXP-018, GPU validation BLOCKED)
Bprev 7149a24b9c10492ca7cd4bb04b756bf2f7699ab6. Gate C failed before compilation (rustc EACCES). Hypothesis local executable staging enables W2/W3/W4 CUDA smoke. Target 14 valid rows plus checkpoint parity. Validate offline bootstrap, Rust build and remote logs.

Version 1 failed on rustc permissions. Staged Rust compiled a local smoke program, and the private LLVM cache helper completed. Version 2 submitted with internet disabled. Waiting for GPU allocation. See `artifacts/runs/gate-c-v2/manifest.json` for reproduction.

### PE-21 Research API (EXP-019, CPU smoke passed)
Bprev 7149a24b9c10492ca7cd4bb04b756bf2f7699ab6. No prior run for this interface. Hypothesis reusable solver and network buffers improve CPU W4 flow chunks/s by >=15% over FlowPolicy::sample_chunk with identical weights, noise and steps. Compare paired runs, parity within 1e-5, workspace tests, reference learning and Python smoke. New gen-* crates and opt-in adapters. GPU validation BLOCKED without CUDA hardware.

Default release at W4 dimensions improved from 31,809 to 55,395 chunks/s on the Ryzen 7 PRO 7840U. Paired median +73.8%, 95% CI [+72.7%, +76.3%], max error 7.16e−7. All 30 conditional bandit pairs improved. Formatting, Clippy, 69 workspace tests, research AddressSanitizer tests and Python wheel smoke passed. [Handoff, reproduction and limits](docs/generative-api.md#cpu-measurements). Existing CLI and default sampler unchanged. CUDA and robot evaluation BLOCKED without fixtures.

### PE-28 PyTorch research frontend (EXP-020, CPU passed)
Bprev c10eabc0c6ed342156d89b4168c68cc5a242c9aa. No prior PyTorch frontend run. W3-style flow loss and W4-style sampling. Hypothesis native tensor expressions support autograd while matching Rust. Primary gate max absolute error <=1e-5 on fixed FP32 primitive fixtures, plus gradient checks and positive held-out improvements for BC and FPO on seeds 1–3. Measure eager/compiled/Rust timings without a speedup claim. Scope Python package, reference fixtures, examples, benchmarks, CI and docs. CUDA tests BLOCKED on this CPU-only machine.

Maximum FP32 fixture error 1.91e−6. Shared PyTorch/Rust trajectory error ≤2.99e−7. Three seeds improved in both examples. W3-shaped masked loss and output gradient medians were 140.67 µs eager, 70.63 µs compiled and 16.43 µs Rust. 70 Rust tests and 11 frontend CPU tests passed. CUDA test skipped. [Handoff, limits, commands and rollback](docs/pytorch.md#pe-28-measurements).

### PE-29 Continuous batching (EXP-021, Vulkan target passed)
Bprev c10eabc0c6ed342156d89b4168c68cc5a242c9aa, no previous scheduler run. W4-shaped FFIF Euler flow, W6-style request lifecycle. Hypothesis refilling each step improves geometric mean Vulkan requests/s by ≥30% over fixed admission waves with finished rows compacted. Identical 16-slot runner, fixed noise, 16/32/64/128/256 closed-loop environments, mixed 4/8/16/32 steps plus homogeneous controls. Require CPU parity ≤1e-5 and GPU ≤1e-4 against single-request sampling, bounded pool, exactly one terminal result per accepted request including cancellation. Verify queue pressure, long reuse, failure recovery, paired timings and workspace gates. Scope ferroflow-runtime, optional gpu feature, benchmark and docs.

Paired mixed-length geometric mean throughput gain +102.65% on Radeon 780M Vulkan (95% CI +100.74 to +105.73%), CPU +0.04% (−1.34 to +2.09%). CPU was faster in absolute terms. All 166,656 measured requests per backend matched reference within tolerance. 100,000-request cancellation/reuse stress passed. 76 workspace tests and all eight explicit runtime tests including Vulkan passed. [Handoff, raw metrics, reproduction and rollback](docs/continuous-batching.md). Fixed-length gains varied and no deadline guarantee is claimed.

### PE-30 GPU-resident sampling (EXP-022, Vulkan target passed)
Bprev 5d68db5c06deef11e84959c8e8ce43e144b9393b, PE-29 baseline pe29-1797067362. Hypothesis GPU-resident FFIF state and integration reduce synchronization and transfers. Target ≥15% geometric mean mixed W4-shaped requests/s improvement vs continuous Vulkan runner on identical closed-loop traces, FP32 max abs ≤1e-4, bounded request state, no lost completions. Repeat 16–256 envs, mixed and fixed K=4/8/16/32, paired throughput/p99, hardware parity, cancellation and workspace tests. Scope optional runtime Vulkan path, benchmark, docs. Keep existing runner as fallback.

Radeon 780M mixed throughput improved +192.33% (95% CI +186.78% to +197.73%) when advancing to the next completion and +20.50% (+19.08% to +22.67%) with step-level cancellation. All 333,312 measured requests passed, max error 7.15e−7. Opt-in two-hidden-layer Euler only. [Results, reproduction and rollback](docs/resident-vulkan.md).

### PE-31 Optional Burn training (EXP-023, CPU and WGPU passed, CUDA BLOCKED)
Bprev 2ddd113f81010bd36765e86a203b540094cc60fe, PE-30 run pe30-1797068108. Hypothesis backend-generic training matches reference values and gradients while preserving the CPU default and resident fast path. W3 objective and W4 sampling. Primary metric max absolute FP32 error vs PyTorch ≤1e-5 CPU and ≤1e-4 GPU. Check optimizer loss decreases, fixed noise continuous vs FFIF ≤1e-4, workspace gates, CPU/WGPU throughput and CUDA where available. No speedup claim. Scope optional gen-burn, tests, benchmarks and docs.

W3/W4 smoke passed on Flex and Radeon WGPU. Maximum FP32 error vs PyTorch 1.19e−7 / 2.38e−7, final FFIF action error ≤1.35e−7. Both reduced MSE from 0.334 to 0.211 on one synthetic batch. WGPU autotuning improved median paired update throughput +56.6% with substantial startup cost. 76 workspace tests, seven optional tests including resident Vulkan, format and lint passed. [Measurements and rollback](docs/burn-training.md). Private CUDA v1 queued for GPU allocation. No CUDA result yet.

### PE-32 Trainer deduplication (EXP-024, size target missed)
Bprev 2ddd113f81010bd36765e86a203b540094cc60fe plus pending PE-14/28/31 work. Hypothesis sharing scalar and vector update code reduces maintenance without changing learning. Target 50% fewer hand-written source lines if compatible with public behavior, preserve tests and interfaces. W0/W7 fixed seed scalar/vector CPU smoke with identical telemetry excluding timing, workspace checks. No performance claim.

Measured on `perf/PE-32-trainer-dedup` with the pending work present on both sides. Source fell from 17,803 to 16,895 lines (5.1%), counting newlines in tracked and nonignored untracked Rust, Python and WGSL files including tests. Trainer bodies from the first public run function through the start of tests in PPO, FPO, SAC and TD3 fell from 1,370 to 848 lines including both new shared modules. No statistical interval applies to line counts.

AMD Ryzen 7 PRO 7840U / Linux x86_64 / Rust 1.100.1 / MuJoCo 3.17.0. All 36 seeded CLI outputs matched after stripping elapsed time. Eight checkpoints and 8,192 MuJoCo transitions matched byte for byte. Formatting, Clippy, 76 workspace tests, 50 all-feature trainer tests and 45 sanitizer tests passed. A stale shared target needed a rebuild of gen-objectives. Full learning and performance gates remain unmeasured.

Run `cargo build --locked --release -p ferroflow && python3 artifacts/runs/pe32-1797070001/compare.py target/release/ferroflow after && cmp artifacts/runs/pe32-1797070001/before.json artifacts/runs/pe32-1797070001/after.json` with the local run files. See `artifacts/runs/pe32-1797070001/manifest.json` for configuration 55eba242b8476b490debeea0d186d29688cc51f7c6b913157a29bf59cf34f8ab, replay and hashes. Revert the PE-32 commit to roll back the refactor.


### PE-33 Roadmap recovery and CPU baseline (screen complete; release gates open)

Bprev `310ca883ca86304a1c57abae1e9b5f1fa5a6e140`. Restored the original roadmap from historical branch commit `4a4c524` and added follow-on tasks. Native release build: Rust 1.100.1, Ryzen 7 PRO 7840U, `RUSTFLAGS=-C target-cpu=native`, workspace-root invocation, locked offline dependencies. Seven within-process repetitions, seed 42. Raw artifacts are local to the PE-33 worktree under `artifacts/runs/pe33-baseline-1797080303/` and these individual manifests:

| Workload | Run ID | Median | CV |
| - | - | - | - |
| W0 | w0-1797080311-s42 | 336976923.745 transitions/s | 0.367% |
| W2 | w2-1797080311-s42 | 261271.545 transitions/s | 0.477% |
| W3 | w3-1797080311-s42 | 25203.130 chunks/s | 0.490% |
| W4 | w4-1797080311-s42 | 101084.447 chunks/s | 1.796% |
| W6 | w6-1797080311-s42 | 0.034 ms p99 | 0.307% |

These are legacy microbenchmark measurements, not formal release gates. W2 is a synthetic PPO update, W3 includes stochastic CFM target generation, W4 uses VelocityNet and ignores the registered horizon, W6 measures consecutive requests instead of open-loop arrival-to-completion latency. The older PyTorch report is not semantically equivalent for W2/W3 and must not be used as proof of a matched speedup. Throughput repetitions are shorter than the roadmap contract. No new speedup or learning claim is made. Historical EXP-012 on commit 4a4c524 reported +248.22% W3 throughput with matrixmultiply, but that commit is not an ancestor of Bprev and must be revalidated before adoption.


### PE-34 CPU GEMM (in progress)

Bprev: PE-33 documentation commit, with implementation baseline 310ca88. Recover the CPU SGEMM approach from historical commit 4a4c524 without reverting PE-32 deduplication. Target W3 >=2x native release baseline throughput, no material protected W2/W4/W6 regression. Optional default-off gemm and gemm-threaded features; retain scalar path for batches below 16 or small matrices. Validate forward, accumulated weight/bias gradients, input gradients, Adam and malformed slice handling against independent fixtures; run workspace tests and paired benchmarks. Learning and full release gates remain open. No measured improvement yet.

**PE-34 decision: INCONCLUSIVE.** Optional implementation and numerical tests complete; screening W3 up to 2.514x and W2 up to 1.923x. All protected gates inconclusive and all A/A controls noisy. See docs/cpu-gemm-pe34.md. Preserve default scalar backend. Formal performance and learning gates remain open.

### PE-35 W7 HalfCheetah learning (in progress)

Implement exact-budget observed PPO while preserving legacy entry points. W7 configuration: 64 environments, 128 rollout steps, 256 minibatch, 4 epochs, 1000000 transitions, training seeds 1-5. Compare default and single-threaded GEMM builds. Independent evaluation environments and fixed evaluation seeds, 30 episodes per checkpoint. Evaluation and checkpoint time excluded from training duration. Record actual steps and update counts. Quality target and scale must be frozen before full runs. No W7 results yet.

**PE-35 W7 screen completed: INCONCLUSIVE.** Ten valid runs, 10M training transitions, 3300 evaluation episodes. Median paired training speedup 1.880x (95% bootstrap CI 1.805–2.163x). Mean final return difference -224.357 (95% CI -526.410 to +25.849); 50-point non-inferiority gate not passed. See docs/w7-learning-results.md. Preserve default backend; diagnose numerical reproducibility.

**PE-35 phase ablation completed.** Eight valid diagnostic runs; all four control trajectories reproduced exactly. Update-only GEMM retained ~1.65x throughput but neither selective mode recovered reference quality on both selected seeds. No promotion. Next: order-preserving CPU optimization with bitwise parity.

**PE-35 exact AVX2 screen:** bitwise learning parity on diagnostic seeds 1 and 4; median speedup 1.1873x, below 1.20x screening target. Preserve optional feature and investigate PPO scratch reuse.

**PE-35 scratch screen:** PASS (exploratory), 1.253870x median combined speedup, 1.102695x incremental speedup, all six trajectories bitwise identical to reference. Retain optional exact-cpu and ppo-scratch. Formal acceptance remains open; defer further Gaussian PPO tuning and proceed to PE-36 real generative-policy RL.

### PE-36 Shared generative RL driver (in progress)

Bprev `07af584`. PE-35 screen EXP-029 is recorded but not a generative RL baseline. Hypothesis: share native FPO/FPO++ rollout orchestration with optional Burn actor/critic training while preserving the native reference. Target W3-shaped objective/optimizer parity and W7-style environment-driven learning. First gate: exact native minibatch inputs, parameters, gradients, Adam state and returns before/after extraction on fixed seeded Pendulum probes. Subsequent Burn FP32 gates: max absolute output/gradient error <=1e-5 CPU and <=1e-4 WGPU, identical sampling/target semantics, joint gradient clipping and matched Adam. Learning validation and throughput measured separately, no speedup claim from unit fixtures. Keep native default, CUDA hardware validation blocked locally. Scope fpo.rs, optional gen-burn RL adapter, tests and reproducible benchmark/evaluation harness.

**PE-36 stage A:** Native shared-driver extraction passed 12 fixed trajectory probes and all 288 update trace comparisons. Production workspace formatting, strict Clippy and tests passed. Burn backend not yet integrated.

**PE-36 stage B objective:** CPU scalar-oracle screen passed all 30 FPO++ configurations, including explicit clamp/tie derivatives and stop-gradient checks. Optional rl feature only; full actor-critic and device-resident optimizer integration pending.

**PE-36 stage C:** Burn FPO++ actor-critic adapter passed CPU fixed-batch gradient/Adam parity and actual vectorized Pendulum smoke. Optional feature only. WGPU hardware parity, matched multi-seed learning and sustained throughput remain open.

**PE-36 stage D:** Integrated WGPU fixed-batch numerical parity and real environment smoke passed. Matched independent multi-seed learning, performance profiling and CUDA validation remain open.

**PE-36 stage E:** EXP-030 completed all seven diagnostic cases. At 64 lanes, Flex 14,712/s vs native 9,793/s and unfenced WGPU 6,568/s. Flex is the leading experimental backend; no promotion or accepted speedup. Proceed to independent held-out learning evaluation.

**PE-36 stage F:** EXP-031 completed and independently reparsed 15/15 runs. Flex median 1.4096x native, WGPU 0.5934x; both pass preregistered analytic learning screen. Absolute target unmet. PE-36 implementation and diagnostic screen complete; release promotion deferred. Next: PE-37 device-resident training optimization.

### PE-37 GPU training (in progress)

Bprev `05e90a4`, EXP-030 phase diagnosis and EXP-031 learning screen. Stage A: optional batched action/value readback, timeout bootstrap, bounded deferred old CFM losses and one inference model per rollout. Hypothesis reduced synchronization improves 64-lane W5 WGPU end-to-end throughput by >=15% (exploratory median across five alternating pairs, positive paired bootstrap lower bound). FP32 absolute parity <=1e-5 Flex / <=1e-4 WGPU, unchanged native fallback and RNG order, finite environment smoke and matched learning before promotion. Measure Flex as a control. Short diagnostic windows are not formal performance acceptance. Scope shared FPO driver, gen-burn RL adapter, profile harness, tests and docs. W2/W3 update-cost benchmarks and CUDA hardware validation remain open.

**PE-37 stage A:** EXP-032 WGPU rollout screen passed, median 1.1802x (95% CI 1.1329–1.2213x). Flex inconclusive. Correctness passed; no formal performance or learning acceptance. Next: device-resident update inputs.

**PE-37 Stage B:** EXP-033 median WGPU 1.0112x vs Stage A, exploratory pass=False. Correctness passed. Learning candidate: wgpu-batched.
### PE-38 Burn flow consolidation (EXP-038, CPU and WGPU parity passed, CUDA BLOCKED)
Bprev 3d11f8d15d3dbd4f82413663734e76cfd56d5396. EXP-023 covered smaller fixtures, no matched W4 run. Hypothesis sharing FFIF layout, extracting portable kernels and preparing Burn Euler time features preserves fixed-noise W4 actions. Primary metric max absolute FP32 error against direct Burn Flex ≤1e-4 across all 2,048 outputs, finite results required. Test gen-burn, ferroflow-runtime and ferroflow-kernels, compare pre-change native output and run workspace gates. Timing diagnostic only.

Prepared vs direct max error 0 on Flex, CubeCL CPU and integrated WGPU. Native vs Flex 1.79e-7, byte-identical to Bprev. CUDA unavailable. [Reproduction, gates and rollback](docs/burn-flow-pe38.md). No performance or learning claim.

### PE-39 Learning health (EXP-039–041, local Pendulum passed)
Bprev 3d11f8d15d3dbd4f82413663734e76cfd56d5396 plus uncommitted PE-38. Prior EXP-014 training-only and sibling PE-36 EXP-031. W7-style Pendulum screen, registered HalfCheetah learning unmeasured, MuJoCo fixtures verified. Hypothesis Burn Flex FPO++ and Gaussian PPO improve held-out return. Require positive median final minus initial return, at least 4/5 improving, finite updates, and parity tests. Report first mean return >= -50 or censored. Five screening seeds 11–15, reserve 101–110 for independent confirmation. Test gen-burn objectives, native update parity, rollout observations, workspace gates. No performance adoption.

PE-39 diagnostic EXP-040. No PPO seed reached −50 with 256-row minibatches. Test whether native PPO also misses this target and whether restoring the EXP-014 minibatch of 64 improves median held-out return by at least 20 points on training seeds 21–25. Same 102400 transitions, epochs and LR. Smaller batches allow four times as many Adam updates. No speed claim.

PE-39 EXP-041. Native PPO recovered at minibatch 64 in EXP-040. Freeze minibatch 64 for PPO and FPO++ with all other EXP-039 settings fixed. Independent seeds 201–210 and fresh evaluation streams. Require ≥8/10 final held-out means at or above −50 for each configuration plus the prior progress and finite gates. Increased update budget is explicit. No compute speed claim.

Local trials completed before the switch to Colab. EXP-039 both improved but only 5/10 FPO++ and 0/10 PPO reached −50 on confirmation. EXP-040 paired gains +73.84 native and +76.09 Burn with four times as many PPO updates. EXP-041 both cleared −50 on all ten independent seeds. [Handoff and evidence](docs/learning-health-pe39.md). Local training stopped. Further training uses Colab CPU only.

PE-39 EXP-042. Reproduce EXP-041 (pe39-screen) on the user's Colab CPU with the same Burn Flex release executable, Bprev 3d11f8d15d3dbd4f82413663734e76cfd56d5396 plus PE-38/39. W7-style Pendulum, confirm-64, seeds 201–210. Require ≥8/10 final means ≥−50 per algorithm, positive median gain, ≥8/10 improving, all monitored values finite. Verify binary and artifact hashes, episode means, updates and the local reference. No local training or cross-host speed claim.

EXP-042 passed on Colab Standard CPU. Both algorithms finished above −50 on all 10 seeds. All 3,520 evaluation episodes and 223,824 optimizer update rows matched EXP-041 byte for byte. [Remote evidence](docs/learning-health-pe39.md#colab-cpu-results). Dedicated session released after verification.

### PE-40 Cross-framework policy quality audit (EXP-043, implementation parity BLOCKED)
Bprev 3d11f8d15d3dbd4f82413663734e76cfd56d5396 plus uncommitted PE-38/39. Reference EXP-042 pe39-colab-042. W7-style Pendulum continuous PPO. Hypothesis the existing Burn configuration matches the three upstream trainers. Require matching task dynamics, preprocessing, update semantics and evaluation budget before comparing trained returns. Primary metric paired final return difference. Proposed equivalence gate is a paired 95% interval wholly inside ±5 FerroFlow return points over at least ten held-out seeds per reference. Check pinned upstream sources and fixed fixtures. Missing matched trained reference runs block acceptance. No local training.

[EXP-043 results and reproduction](docs/ppo-parity-pe40.md). All 30 external Colab CPU runs finished. Rust reproduced PyTorch actor means within 4.77e-7. Burn minus SB3 −0.2401 [−3.1866, 3.3158] meets the proposed ±5 return margin. LeanRL +87.2737 and CleanRL +80.6005 are outside it. The comparisons are exploratory because update semantics differ. No backend superiority or universal parity claim. Dedicated session released.

### PE-41: Rust/Burn baseline algorithm coverage (IN PROGRESS)
Baseline: 3d11f8d (with pre-existing uncommitted PE-38/39/40 work). Hypothesis: share typed Burn objectives, replay and optimizer building blocks across missing classical RL families without changing existing trainers. Workloads W2/W7; correctness gates: strict Clippy, workspace tests, Burn CPU RL gradient and deterministic reference tests; full learned-performance claims require remote Colab seeds. Branch: perf/PE-41-burn-baselines. No local training. Quantitative performance metric and acceptance require independent seeded training and are not yet claimed.


PE-41 EXP-044: Colab Tesla T4 CUDA prototype **executed** with all nine algorithms producing finite collection returns on seeds 11 and 12. Off-policy replay learners ran 530/600 steps beyond their 500-step warm-up, but optimizer counters and held-out learning gains were not independently measured. CUDA teardown warnings remain; learned-performance and robotics acceptance stay OPEN. Verified executable SHA-256 and archived T4 logs; see [Colab T4 evidence](docs/pe41-colab-t4.md).

PE-41 EXP-045: **Limited held-out learning-health PASS** on Colab T4 for QDagger and PPG at 2048 training steps across ten independent seeds (11–20): 10/10 strictly positive return gains for both; median +421.3125 QDagger (heuristic teacher) and +14.6875 PPG (CartPole). All 20 runs recorded optimizer updates and policy-output probe changes; 16 new runs used a corrected five-checkpoint observer and all exited 0. The other seven algorithms remain OPEN for ten-seed learning validation; no robotics, model-parity or throughput claim. See [EXP-045 evidence and reproduction](docs/pe41-learning-health.md).

PE-41 EXP-046: **TQC and RND-PPO ten-seed learning-health FAIL at 2048 steps** on Colab Tesla T4. Each improved on 7/10 seeds, below the >=8/10 gate, with median gains +2.199655 TQC and +0.331273 RND-PPO; exploratory 95% mean-gain intervals overlap zero. All 16 new GPU runs completed with finite metrics, policy-output changes and nonzero updates. Preserve this failed gate; test longer budgets as a new experiment only. Four of nine PE-41 algorithms now have ten-seed evidence (two pass, two fail), five remain unvalidated. [EXP-046 evidence](docs/pe41-learning-health-rnd-tqc.md).

PE-41 EXP-047 (completed, verified in EXP-050) — Preregistered fresh TQC and RND-PPO 8,192-step ten-seed Colab T4 training with unchanged configs and held-out Pendulum evaluator; evaluate at steps 0/2048/4096/6144/8192, require >=8/10 positive gains and positive median per algorithm. Retain failed EXP-046 unchanged; longer budget is a separate experiment.

PE-41 review follow-up (claimed on perf/PE-41-burn-baselines). Bprev 3d11f8d plus working tree snapshot artifacts/runs/pe41-review/before.tar.gz. W2/W7 correctness hypothesis — explicit objective selection and replay validation eliminate silent incorrect updates. Primary metric is failing regression cases, target zero across CPU workspace and Burn RL tests. No speed or learning claim.

PE-41 review follow-up (EXP-048) — correctness PASS. Default workspace 95 passed, Burn CPU feature suite 56 passed including nine observed training loops on Colab CPU. Formatting and strict Clippy passed with default and CPU RL features. PE-40 scoring regenerated four identical CSVs. See artifacts/runs/pe41-review/handoff.md. No change to EXP-046/047 learning decisions.

### PE-48 Main integration (claimed on perf/PE-48-main-integration)

Bprev 3d11f8d, PE-41 snapshot 034f496, PE-37 tip fcfa5d8, reference EXP-048. W2/W7 correctness hypothesis — retaining the current trainer and default-off CPU options preserves both branches’ correctness tests. Primary metric is failing tests, target zero on default, Burn CPU and optional CPU paths. PE-38 was renumbered EXP-038 to resolve the EXP-025 collision with PE-34.

PE-48 EXP-049 integration correctness PASS. The default workspace passed 98 tests, Burn CPU passed 56, and four native CPU feature configurations passed 59, 59, 59 and 65 library tests. Four MuJoCo environment tests, two W7 evaluation tests, seven diffusion tests and five targeted sanitizer tests passed. WGPU and Vulkan compile checks passed. Hardware execution on GPU remains BLOCKED here. The optional optimizations remain off by default. No performance promotion or change to learning gates. Evidence is in artifacts/runs/pe42-merge, the initial run directory created before the PE-42 roadmap reservation was recovered.

### PE-53 Shared trainer speed and held-out health (claimed on perf/PE-53-health-speed)

Bprev 7fe236c, prior EXP-042/045/046/047/049. W2/W3/W4 and analytic W7-style screens. Hypothesis — skipping unused derivatives, buffer reuse and batching independent inference will reduce fixed-work wall time. Primary metric is paired end-to-end speedup on Colab CPU, requested target 100× for each path. No changes to training seeds, budgets, physics or shapes for speed comparisons. Compare reference and candidate outputs and retain the portable path. Screen all trainers separately. PE-41 gate uses seeds 11–20, 2048 steps, at least eight positive paired held-out gains and positive median. Native probes use seeds 11–13 at 4096 steps, diagnostic only. Reference bandits retain their own five-seed protocol.

PE-53 EXP-050 completed. The 100× target failed. Across 34 fixed-work CPU pairs the median speedup was 1.38× and 32 pairs were faster. All reported checkpoints matched. Keep native CPU features optional. Five of nine Burn policies passed at 2,048 steps. The remaining four met the positive-gain screen at longer budgets, including the recovered EXP-047 T4 logs for RND and TQC. Native QF3 and VRPI remain inconclusive beyond the short runs. Workspace 99 passed, Burn CPU 56 plus two example tests passed, all four native feature configurations passed. See [evidence, reproduction and rollback](docs/pe53-health.md).

PE-53 review follow-up on perf/PE-53-health-speed. Bprev 7fe236c with EXP-050 working tree, snapshot in artifacts/runs/pe53-review/before.tar. W2/W4 and analytic W7 checks. Hypothesis — shared clock frequencies and single-pass RND statistics preserve FPO inputs and pre-step bonuses. Require zero mismatches against direct clock math, full-batch VRPI gradients, RND pre-step rewards and EXP-047 evidence. Verify with CPU tests, Clippy and ledger replay.

PE-53 review passed on Colab CPU, Intel Xeon 2.20 GHz, Linux 6.6.159+ x86_64. Workspace 101, Burn CPU RL 56 plus two health example tests and native exact-cpu,ppo-scratch 63 passed. Formatting and strict Clippy passed. The VRPI test detected skipped hidden-row compaction. The RND test detected the former post-step mean. Public novelty_mean now uses pre-step observations and predictor weights. The FPO clock matched the direct formula. Replaying `python3 scripts/pe53_health.py artifacts/runs/pe53 /tmp` rejected the stale EXP-047 status and reproduced both archived CSVs after correction. No new speed measurement. Test manifests and rollback snapshot are under artifacts/runs/pe53-review.

### PE-54 Algorithm correctness audit (perf/PE-54-algorithm-audit)

Claimed at Bprev f86cd995d04032b24a9158b20166c22a70adf4ef, prior EXP-050. Hypothesis — native, Burn CPU and reference algorithms satisfy their numerical and rollout contracts. W0–W7 component checks, primary metric zero failed assertions including independent checks. Run workspace and optional CPU suites on hash-verified Colab CPU, inspect updates and report missing evidence separately.

EXP-051 **FAIL**. [CPU audit and reproduction](docs/pe54-audit.md) records five findings despite green standard suites. Workspace 101 (79 Colab, 22 local AMD Ryzen 7), Burn CPU 56 plus two example tests, native optional configurations 63 and 64 passed. No algorithm changes. GPU and MuJoCo remain unverified.

### PE-55 Audit fixes (perf/PE-55-audit-fixes)

EXP-052 **ACCEPT** for W2/W3/W5/W6/W7 CPU component correctness. Bprev f86cd995d04032b24a9158b20166c22a70adf4ef, PE-54 audit EXP-051. Hypothesis — bounding PPO log ratios at 20, matching DPPO sampling to its scored variance and checking reductions, checkpoints, budgets and CLI inputs eliminate audit failures. Target zero. All 13 CPU stress tests and three CLI tests failed before and passed after. Both missing Burn workflow paths matched locally. DPPO now adds noise at the final step. Partial vector steps and partial FPO rollouts fail before collection.

Workspace 114, Burn CPU 57 plus two example tests, native exact-cpu,ppo-scratch 71 and gemm-threaded,gemm-diagnostics 72 passed. Formatting and strict Clippy passed. Colab CPU Intel Xeon 2.20 GHz Linux 6.6.159+ ran hash-verified training tests. Local AMD Ryzen 7 PRO 7840U Linux 7.0.0-48-generic ran CLI and nontraining checks. No speed or learning claim. GPU, MuJoCo and hosted workflow dispatch unverified.

Reproduce on CPU with Rust 1.100.1 using the Colab CLI for training tests. Run `cargo test --workspace`, `cargo test -p gen-burn --features rl,cpu`, `cargo test -p gen-burn --features rl,cpu --example pe41_health` and `cargo test -p ferroflow --lib --features FEATURES` for each native pair above with `MATMUL_NUM_THREADS=4`. Logs, SHA-256 manifests and the Colab runner are under `artifacts/runs/pe55/`. Roll back with `git revert <PE-55 commit>`.

### PE-57 Benchmark integrity (perf/PE-57-benchmark-integrity)

EXP-053 **ACCEPT** for W0/W6/W7 component correctness. Bprev 26bef22753e920fda6a03a97583315fb4c5382e5 plus the working tree saved as `before.patch` and `initial.tgz` under `artifacts/runs/pe57/`. Strict comparisons, exclusive run directories, full precision deadlines and paired training budgets should eliminate the review failures. Target zero failing regressions, observed zero. The CLI rejected 11 invalid manifest pairs and retained three consecutive W0 runs. The adaptive sampler used K=2 for a 20 μs budget with a maximum of 16,777,216 steps. W6 remains a sampler microbenchmark.

Formatting, strict workspace Clippy and 126 workspace tests passed. Colab CPU (Intel Xeon 2.20 GHz, Linux 6.6.159+) ran hash-verified training binaries. Local nontraining checks used AMD Ryzen 7 PRO 7840U, Linux 7.0.0-48-generic. The [notebook](benchmarks/kaggle_cpu_rust_vs_python.ipynb) workers completed 21 smoke trials plus eight trials with pinned packages. Each of 12 pairs matched transition and optimizer counts. DQN ran 1,200 steps and 20 updates, PPO 1,024 and 160, TD3 2,048 and 24 actor/48 critic, SAC 1,100 and 100 actor/100 critic. Seeds 1–2 used Colab Python packages and seed 3 used the pinned environment. The five separate Rust workloads ran on seed 1. The portable smoke executable and native-CPU build were checked separately. No full Kaggle run, speedup or learning claim.

Reproduce with `cargo test --locked -p xtask -p ferroflow-runtime`, `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace` using the Colab CPU runner for training. Raw logs, checksums, smoke programs and results are in `artifacts/runs/pe57/`. Roll back the PE-57 changes and reapply the saved working tree if needed. The removed untracked Python scaffold is backed up in `initial.tgz`.

### PE-58 Trial recovery (perf/PE-58-trial-recovery)

ACCEPT for correctness. Bprev 823d5ee4d90c9efc4714be7037aee200d6b75f09, EXP-054. W0/W7 component checks. Fingerprint only the trainer, journal completed workers and reject invalid sample lengths at the comparator boundary. Failing regressions fell from 3 to 0 (target 0). Pinned and attached training digests match. The attached worker built, 3/3 rows survived worker four failing and 16/16 saved rows matched both output files. Reruns append attempts. No new Kaggle training, speed or learning claim.

On Ryzen 7 PRO 7840U (Linux 7.0.0-48-generic) and Colab CPU Xeon 2.20 GHz (Linux 6.6.159+), 2 notebook tests and 126 workspace tests passed. Reproduce with `python3 benchmarks/test_cpu_notebook.py`, `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings` and `CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="python3 $PWD/artifacts/runs/pe58/batch_runner.py" cargo test --workspace` after running `batch.py` on the verified pe58 CPU session and downloading `results.json` for the five matching binaries. Logs, runner and digest manifest in `artifacts/runs/pe58/`. Roll back with `git revert <PE-58-commit>`.

### PE-59 Learning stabilization across PPO, off-policy, and Burn baselines (perf/PE-59-ppo-learning-fixes)

ACCEPT for learning and CPU correctness (EXP-055). Bprev `4ce217c2845cc154b91a12176a17787f859a3b5e`. Added `ObsNormalizer` (Welford f64 running mean/var, frozen at eval), per-action-dim `log_std` (`Vec<f32>`, v2 checkpoint with v1 read compatibility) across native and Burn PPO, modified Gram-Schmidt orthogonal initialization (`--ortho-init`), off-policy `utd_ratio` scaling (`--utd`) and `--hidden` CLI support for SAC/TD3/QF3, automatic entropy temperature tuning + deterministic eval in Burn TQC, and running-std intrinsic return normalization in Burn RND-PPO.

Colab Standard CPU (Intel Xeon 2.20 GHz, 2 vCPU, Linux 6.6.159+ x86_64, hash-verified binaries) results:
- **W7 HalfCheetah PPO (1M steps, 30 held-out eval episodes/seed, 5 seeds)**: mean return rose from **~975** (base: seed 1 `794.85`, seed 2 `838.94`, seed 3 `1039.62`; EXP-026 seeds 4–5 `1181.68`, `1021.58`) to **3,158.67** (`4823.99`, `1929.00`, `1798.64`, `4015.55`, `3226.19`, 5/5 seeds improved, **3.2×** mean).
- **MuJoCo Hopper PPO (300k steps, 8×256 rollout, 64 minibatch, 10 epochs)**: `1475.6`–`2128.1` rolling return.
- **MuJoCo HalfCheetah vectorized SAC (50k steps, 4 envs, `utd=1`, `hidden=128`)**: **`3,274.1`** rolling return.
- **Burn TQC (8,192 steps, Pendulum, seeds 11–13)**: mean held-out return **`-14.72`** (`-14.21`, `-14.30`, `-15.66`; median gain **`+114.51`** vs `+95.12` in EXP-050).
- **Burn RND-PPO (8,192 steps, Pendulum, seeds 11–13)**: 3/3 positive, median gain **`+5.87`** (vs `+3.14` in EXP-050).
- **Burn A2C (32,768 steps, Pendulum, seeds 11–13)**: 256 updates (`8×16`) still update-starved (`+1.58`, `-3.12`, `+9.14`); shorter `n_steps` (e.g. `5`) needed for A2C.
- **Tests**: 67 `ferroflow` + 62 `gen-burn` CPU RL + 26 `gen-reference` passed on Colab CPU, plus `fmt`, strict `clippy`, and local non-training crates. Artifacts under `artifacts/runs/pe59/`, `artifacts/runs/pe59-v2/`, `artifacts/runs/pe59-t23/`. Roll back with `git revert <PE-59-commit>`.

### PE-60 Remaining algorithm stabilization (perf/PE-60-remaining-algos-debug)

ACCEPT for learning and CPU correctness (EXP-056). Bprev `af2a9ff`. Fixed remaining weak learners directly on local workstation (AMD Ryzen 7 PRO 7840U, 8C/16T, capped to ~60% CPU):
- **Burn PPG (`ppg_backend.rs`)**: added per-rollout advantage normalization and separate actor/trunk/aux vs critic gradient clipping (`max_norm=1.0`, `lr=5e-4`). CartPole (20,480 steps, seeds 11–13) jumped to **`230.44` / `295.44` / `129.94`** (mean **`218.6`**, vs `37–105` with combined grad clipping).
- **Burn Recurrent PPO (`recurrent_ppo.rs`)**: added per-rollout advantage normalization, separate GRU+actor vs critic gradient clipping (`max_norm=1.0`), 2-layer critic head, `value_weight=0.05`, `lr=1e-3`, and 32-step truncated BPTT rollouts. CartPole (20,480 steps, seeds 11–13) improved on 3/3 seeds (`72.50`, `29.88`, `23.19`).
- **Burn RND-PPO (`pe41_health.rs`)**: restored 128-step Pendulum rollout horizon (`8×128`, `minibatch=64`, `epochs=10`, `lr=5e-4`, `intrinsic_weight=0.01`). Solved Pendulum at 102,400 steps: **`-15.77`** (seed 11, `+107.13`) and **`-18.15`** (seed 12, `+99.66`).
- **Native FPO++ (`fpo.rs`, `main.rs`)**: added `norm_obs` (`ObsNormalizer` including timeout obs) and `--norm-obs` CLI flag. HalfCheetah-v4 (204,800 steps, seed 1) jumped from **`-39.3`** to **`+474.9`**.
- **Native HalfCheetah-v4 TD3** (100k steps, 4 envs, `utd=1`, `hidden=128`, `lr=1e-3`, `--features mujoco,gemm`): reached **`1,067.1`**.
- **Tests**: `cargo fmt --check`, strict `clippy` (workspace + `gen-burn --features cpu,rl`), `cargo test --locked --workspace`, `cargo test --locked -p gen-burn --features cpu,rl --all-targets`, and `cargo test --locked -p ferroflow --features mujoco` (71/71) all passed. Roll back with `git revert <PE-60-commit>`.

### PE-61 RSL-RL PPO parity: KL-adaptive LR and asymmetric privileged critic (perf/PE-61-rslrl-features)

ACCEPT for correctness and local learning verification (EXP-057). Bprev `44ffe2e5b822e5310532ead763aade1c6d7d54f7`. Added the two RSL-RL PPO features:
- **KL-adaptive LR (`desired_kl: Option<f32>`, CLI `--desired-kl`)**: per-minibatch adaptive LR (`kl > 2 * desired_kl => lr /= 1.5` clamped `>= 1e-5`, `0 < kl < 0.5 * desired_kl => lr *= 1.5` clamped `<= 1e-2`), overriding linear LR decay when enabled.
- **Asymmetric privileged critic observations**: added `Env::critic_obs_dim` / `Env::critic_obs`, `PrivilegedPendulum` (2D actor obs, 3D privileged critic obs, CLI `--env privileged_pendulum`), `ActorCritic::new_asymmetric`, `StdBackend` + `BurnPpoBackend` + `VecEnv` + `Collector` asymmetric paths, separate `critic_obs_norm`, and asymmetric checkpoint roundtrip.
- **Local verification** (AMD Ryzen 7 PRO 7840U, ~60% CPU cap): HalfCheetah-v4 with `--desired-kl 0.01` at 500k steps reached `1609.2` / `2877.8` / `756.0` (17s/seed); `privileged_pendulum` ran cleanly with `v_mse 0.0`. `cargo fmt --check`, strict `clippy`, `--workspace`, `gen-burn --features cpu,rl`, and `ferroflow --features mujoco` (73/73) all passed. Roll back with `git revert <PE-61-commit>`.

### PE-62 RSL-RL architecture & fast rollout simulation engine (perf/PE-62-rslrl-fast-sim)

ACCEPT for W1 simulation throughput and RSL-RL architecture correctness (EXP-058). Bprev `3cc9138faa866155fa9e061e796f0c4a84af8fec`.
- **Fast simulation engine**:
  - Added zero-alloc `Env::reset_into` / `Env::step_ex_into` (implemented on `Pendulum`, `PrivilegedPendulum`, and all 4 MuJoCo locomotion envs).
  - Shared one read-only `Arc<MjModel>` (`MjData<Arc<MjModel>>`, `load_shared_model` / `from_shared`) across all `N` vectorized MuJoCo envs in `hopper.rs` and `main.rs` (1× XML parse instead of `N`×, improved L2/L3 cache locality).
  - Replaced `mpsc`-channel `VecEnvPool` in `vec_env.rs` with a lock-free atomic-epoch spin-barrier `SharedBuffers` (`SyncBuf<T>` over `Vec<UnsafeCell<T>>`), zero per-step worker allocations, coordinator stepping chunk 0 inline (no idle spinning thread), and default physical-core thread count (`available_parallelism / 2`, overridable via `FERROFLOW_SIM_THREADS`).
- **RSL-RL architecture**:
  - Added `Activation::ELU` (forward/backward + finite-difference gradient test), configurable multi-layer `ActorCritic::new_with_arch` & `StdBackend::new_with_arch`, checkpoint `VERSION = 3` (persisting per-net `Activation` with v1/v2 read compatibility + roundtrip test), `ppo::Config` (`actor_hidden`, `critic_hidden`, `activation`), and CLI flags `--rslrl` (`[512, 256, 128]`, `ELU`, `desired_kl=0.01`, `norm_obs=true`, `ortho_init=true`, `clip_vloss=true`), `--hidden-dims`, and `--activation`.
- **W1 simulation throughput** (AMD Ryzen 7 PRO 7840U 8C/16T, Linux x86_64, release `--features mujoco,gemm`, `--vec-bench-par 2000 --seed 42`, default 8 threads vs Bprev):
  - `pendulum`: `N=16` `610k → 18.96M` env-steps/s (**31.1×**), `N=64` `2.37M → 61.60M` (**25.9×**), `N=256` `10.33M → 124.15M` (**12.0×**).
  - `hopper`: `N=16` `76.4k → 100.0k` (**+31.0%**), `N=64` `85.1k → 102.1k` (**+19.9%**), `N=256` `86.7k → 89.8k` (**+3.5%**).
  - `halfcheetah`: `N=16` `125.1k → 223.7k` (**+78.8%**), `N=64` `230.1k` (>1.15M MuJoCo substeps/s), `N=256` `161.3k → 207.9k` (**+28.9%**).
- **RSL-RL end-to-end learning verification** (HalfCheetah-v4, `--envs 16 --par --rslrl --rollout 128 --minibatch 256 --epochs 5 --seed 1`): `[256, 128, 64]` ELU reached `2,220.0` in 500k steps (48.7s, ~10.3k env-steps/s); `[512, 256, 128]` ELU reached `660.2` in 200k steps (54.1s). Roll back with `git revert <PE-62-commit>`.

### PE-63 Stronger default architecture: LayerNorm + ELU MLP (perf/PE-63-layernorm-elu-default)

ACCEPT for correctness and local learning verification (EXP-059). Bprev `5913512`.
- **Native `LayerNorm`** (`rust/src/mlp.rs`, `backend.rs`, `checkpoint.rs`):
  - Added per-hidden-layer learnable `LayerNorm` (`gamma`, `beta`, Adam moments, Polyak/copy/grad-clip/finite validation) wired through `forward`/`backprop`, `forward_with_scratch`/`backward_with_scratch` (`NetScratch`), and `forward_eval`.
  - Verified analytic gradients (`w`, `gamma`, `beta`, `dx`, `forward_eval`, and `NetScratch` parity) against finite differences across all 4 activations (`Tanh`, `ReLU`, `SiLU`, `ELU`).
  - Bumped checkpoint `VERSION = 4` to persist per-hidden-layer `LayerNorm` parameters and Adam moments while preserving v1/v2/v3 read compatibility.
- **New default architectures** (`ppo.rs`, `sac.rs`, `td3.rs`, `critics.rs`, `dqn.rs`, `main.rs`, `crates/gen-burn`):
  - **PPO**: `[256, 128, 64]` LayerNorm + ELU (CLI `--layer-norm` / `--no-layer-norm`).
  - **SAC / TD3 / QF3 (`TwinQ`)**: `[256, 256]` LayerNorm + ELU.
  - **DQN**: `[128, 128]` LayerNorm + ELU.
  - **Burn backends**: `hidden = 256` (TQC) and `hidden = 128` (PPG, Recurrent PPO, C51, QDagger, RND predictor).
- **Local verification** (AMD Ryzen 7 PRO 7840U 8C/16T, release `mujoco,gemm`, seed 1):
  - Default PPO HalfCheetah-v4 (500k steps, 16 envs, `--par`): **`1,919.6`** (peak `2,014.2`, `v_mse 0.0`) in **33.4s** (~15.0k env-steps/s).
  - Default SAC HalfCheetah-v4 (50k steps, 4 envs, `--par`, `utd=1`): **`3,640.4`** (vs `3,274.1` ReLU `[128, 128]` in EXP-055).
  - Default DQN CartPole (50k steps): peaked at **`401.8`** (final `245.1`) in **3.7s**.
  - All workspace, `mujoco`, `exact-cpu,ppo-scratch`, and `gen-burn --features cpu,rl` tests + strict `clippy` passed. Roll back with `git revert <PE-63-commit>`.

### PE-64 Fused LayerNorm+Activation, Clip+Adam+Zero, and Adam+Polyak kernels (perf/PE-64-fused-kernels)

ACCEPT for end-to-end CPU training speedup and correctness (EXP-060). Bprev `7bf835f`.
- **Fused kernels** (`rust/src/mlp.rs`, `backend.rs`, `critics.rs`, `sac.rs`, `td3.rs`, `dqn.rs`):
  - Fused `LayerNorm + Activation` forward (`forward_act_inplace`, `forward_act_cached`) and backward (`backward_act_inplace`) with `match act` hoisted outside row loops for full LLVM auto-vectorization.
  - Replaced scalar `f32::exp` in `ELU` with branchless zero-libm `fast_exp_neg` (`<1e-6` error on `[-20, 0]`, using `(x * INV_LN2 - 0.5) as i32` instead of `roundf`).
  - Fused `ScaleGrad + AdamStep + ZeroGrad` (`clip_adam_zero`, `adam_zero`) with hoisted bias-correction constants (`step_lr = lr * sqrt(bc2) / bc1`, `eps_hat = eps * sqrt(bc2)`) and `.zip()` bounds-check elimination.
  - Fused `AdamStep + ZeroGrad + PolyakTargetUpdate` (`adam_zero_polyak`, `TwinQ::update_and_polyak`) for off-policy critics.
- **Paired CPU wall-time speedup** (AMD Ryzen 7 PRO 7840U 8C/16T, release `mujoco,gemm`, default LN+ELU architectures, seed 1):
  - **PPO HalfCheetah-v4 200k steps** (`[256, 128, 64]` LN+ELU, 16 envs `--par`): `13.19s → 8.57s` (**1.54× faster**, **-35.0% wall time**, **23.3k end-to-end env-steps/s**).
  - **SAC HalfCheetah-v4 8k steps** (`[256, 256]` LN+ELU, 4 envs `--par`, `utd=1`): `51.73s → 32.72s` (**1.58× faster**, **-36.7% wall time**).
- **Tests**: `fused_adam_and_polyak_match_unfused`, `layernorm_backward_matches_finite_differences`, `fmt`, strict `clippy`, `--workspace`, `mujoco`, `exact-cpu,ppo-scratch`, and `gen-burn --features cpu,rl` all passed. Roll back with `git revert <PE-64-commit>`.

### PE-65 Async ping-pong rollouts, idle worker parking, zero-alloc replay sampling, and parallel TwinQ (perf/PE-65-async-pingpong-prefetch)

ACCEPT for end-to-end CPU speedup and correctness (EXP-061). Bprev `3300caa`.
- **Async ping-pong rollout sim ↔ policy inference** (`vec_env.rs`, `collector.rs`, `ppo.rs`):
  - Added dual-group atomic epochs (`epoch[2]`, `done_count[2]`) with `begin_step_half_b` / `step_half_a_and_finish_b` on `VecEnvPool`, overlapping Half A policy inference with Half B MuJoCo physics when both halves stay `>= 16` rows (keeping SGEMM active on both halves, zero policy staleness, deterministic).
  - Added `Condvar` idle parking after 4,000 spins so idle sim workers consume 0% CPU during PPO/SAC learner updates while keeping W1 back-to-back wakeup in the spin window (`pendulum N=256` **143.9M env-steps/s**, `halfcheetah N=16` **241.1k env-steps/s**).
- **Zero-alloc replay sampling & parallel `TwinQ`** (`replay.rs`, `critics.rs`, `sac.rs`, `td3.rs`):
  - Added `ReplayBatch::with_capacity` and `ReplayBuffer::sample_into` to eliminate per-step replay batch allocations in SAC and TD3.
  - Parallelized independent `TwinQ` target evaluations, online forward/backward/Adam+Polyak updates, and SAC actor-step critic forward/backward passes via `std::thread::scope` (`hidden >= 128`, bit-identical weights).
- **Paired CPU wall-time speedup** (AMD Ryzen 7 PRO 7840U 8C/16T, release `mujoco,gemm`, default LN+ELU, seed 1):
  - **PPO HalfCheetah-v4 200k (`N=16`)**: `8.57s → 7.00s` (**1.22×** vs PE-64, **1.88×** vs PE-63, **28.6k end-to-end env-steps/s**, bit-identical return `578.1`); `N=32` ping-pong (`16+16`): `7.63s` (`761.0`).
  - **SAC HalfCheetah-v4 8k (`N=4`, `utd=1`)**: `32.72s → 27.58s` (**1.19×** vs PE-64, **1.88×** vs PE-63, bit-identical return `-270.5`).
- **Tests**: `pingpong_async_step_shapes_and_deterministic`, `fmt`, strict `clippy`, `--workspace`, `mujoco`, `exact-cpu,ppo-scratch`, and `gen-burn --features cpu,rl` all passed. Roll back with `git revert <PE-65-commit>`.

### PE-66 Cache-line alignment, default-on PpoScratch, and zero-alloc TwinQ + pre-packed ReplayBatch (perf/PE-66-cache-zeroalloc-scratch)

ACCEPT for W1 cache-line speedup, zero-alloc scratch memory pooling, and correctness (EXP-062). Bprev `8324a10`.
- **64-byte cache-line alignment (`CachePadded` / `GroupSync`)** (`rust/src/vec_env.rs`):
  - Isolated per-group sync atomics (`cmd`, `epoch`, `done_count`, `parked`, `park_lock`, `park_cv`) and per-worker `trunc_obs`/`trunc_crit` slots on separate 64-byte cache lines (`#[repr(align(64))]`) to eliminate cross-group/cross-worker false sharing.
  - W1 `pendulum N=256` jumped from `143.9M → 167.6M env-steps/s` (**+16.5%**, `0.0015 ms`/batch-step); `halfcheetah N=16` `229.9k env-steps/s`.
- **Zero-copy & memory pooling** (`rust/Cargo.toml`, `replay.rs`, `critics.rs`):
  - Enabled `ppo-scratch` in `default` features (`default = ["ppo-scratch"]`, keeping `--no-default-features` green) so PPO minibatches run zero-alloc by default (`200k` HalfCheetah `7.26s`, bit-identical return `578.1`).
  - Added pre-packed `ReplayBatch::sa` (`[obs | act]`) populated directly inside `ReplayBuffer::sample_into`, and persistent `[NetScratch; 2]` + `next_sa` + `grads` buffers inside `TwinQ` (`SAC 8k` HalfCheetah `27.58s → 27.36s`, bit-identical return `-270.5`; SGEMM now dominates >90% of wall time).
- **Tests**: `fmt`, strict `clippy` (default, `mujoco,gemm`, `--no-default-features`), `--workspace`, `mujoco` (79/79), and `gen-burn --features cpu,rl` all passed. Roll back with `git revert <PE-66-commit>`.

### PE-67 Runtime AVX-512F / AVX2+FMA SIMD, 4x32 register-tiled SGEMM, 4-way ILP LayerNorm, and branchless ELU (perf/PE-67-simd-avx-ilp-branchless)

ACCEPT for multi-algorithm end-to-end CPU speedup and correctness (EXP-063). Bprev `176539a`.
- **Compute & ILP optimizations** (`rust/src/mlp.rs`):
  - Added portable runtime-dispatched `#[target_feature(enable = "avx512f")]` / `#[target_feature(enable = "avx2,fma")]` kernels (with portable fallback on non-x86_64) for `adam_apply_scaled_zero`, `adam_apply_zero_polyak`, `LayerNorm` forward/backward, and small-batch `forward_rows`.
  - Added 4-way ILP unrolled reductions (`sum_4way`, `var_4way`) in `LayerNorm` and branchless `elu_scalar` predication (`fast_exp_neg(z.min(0.0)) - 1.0`, lowering to `vblendvps`).
  - Added 4×32 register-tiled AVX-512 SGEMM microkernel (`sgemm_4x32_avx512`) inside `checked_sgemm` for `nn`/`tn` backward passes (`n % 32 == 0`).
- **Paired 5-workload CPU benchmark** (AMD Ryzen 7 PRO 7840U Zen 4, release `mujoco,gemm`, default LN+ELU, seed 1, `<= 8` cores):
  - **PPO HalfCheetah-v4 200k**: `7.23s → 6.45s` (**1.12×**, **31.0k env-steps/s**, **2.04×** vs PE-63).
  - **PPO Hopper-v4 200k**: `9.52s → 8.45s` (**1.13×**, **23.7k env-steps/s**).
  - **SAC HalfCheetah-v4 8k**: `27.22s → 23.20s` (**1.17×**, **2.23×** vs PE-63).
  - **TD3 Hopper-v4 12k**: `35.55s → 29.45s` (**1.21×**).
  - **DQN CartPole 50k**: `3.30s → 2.33s` (**1.42×**, **21.5k env-steps/s**).
- **Tests**: `gemm_forward_backward_adam_parity`, `layernorm_backward_matches_finite_differences`, `fused_adam_and_polyak_match_unfused`, `fmt`, strict `clippy`, `--workspace`, `mujoco`, `exact-cpu`, and `gen-burn --features cpu,rl` all passed. Roll back with `git revert <PE-67-commit>`.

### PE-68 Linux physical-core CPU affinity pinning & lock-free persistent PairRunner for TwinQ (perf/PE-68-affinity-lockfree-twinq)

ACCEPT for off-policy speedup, W1 pinned throughput, and correctness (EXP-064). Bprev `9d5f57f` (code baseline `6c699e0`).
- **Physical-core CPU affinity (`sched_setaffinity`)** (`rust/src/vec_env.rs`):
  - Parses Linux `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list` (zero external crates, opt-out via `FERROFLOW_NO_PIN=1`) and pins each `VecEnvPool` worker thread to a distinct physical core (skipping SMT siblings).
  - W1 `pendulum N=256` reached **`170.4M env-steps/s`** (`0.0015 ms`/batch-step); paired thermal-steady `halfcheetah N=16` improved **+9.8%** (`183.8k → 201.8k env-steps/s`).
- **Lock-free persistent `PairRunner` worker** (`rust/src/critics.rs`, `rust/src/sac.rs`):
  - Replaced per-step `std::thread::scope` spawns in `TwinQ` and `sac.rs` with a single 64-byte aligned atomic-epoch persistent worker (`PairRunner`, spin + `Condvar` idle park, unwind-safe `WaitGuard`).
  - **SAC HalfCheetah-v4 8k** (`[256, 256]` LN+ELU): `23.20s → 16.77s` (**1.38×** vs PE-67, **3.08×** vs PE-63's `51.73s`, bit-identical return `-218.4`).
  - **TD3 Hopper-v4 12k** (`[256, 256]` LN+ELU): `29.45s → 25.20s` (**1.17×** vs PE-67, **1.41×** vs PE-66's `35.55s`, bit-identical return `280.8`).
  - **PPO HalfCheetah 200k**: `6.67s` (bit-identical `1255.8`), **PPO Hopper 200k**: `8.59s` (`1100.9`), **DQN CartPole 50k**: `2.46s` (`285.4`).
- **Tests**: `fmt`, strict `clippy`, `--workspace`, `ferroflow --features mujoco,gemm`, and `gen-burn --features cpu,rl` all passed. Roll back with `git revert <PE-68-commit>`.

### PE-69 Burn/CubeCL RL pipeline optimization: flush elimination, on-device sorting/clipping, and single-transfer H2D staging (perf/PE-69-burn-rl-opt)

ACCEPT for Burn Flex CPU and WGPU Radeon 780M speedup and numerical parity (EXP-065). Bprev `0ca43cc`.
- **5-iteration benchmark-driven optimization loop** (`crates/gen-burn/src/{ppo_backend,tqc_backend,ppg_backend,recurrent_ppo}.rs`, `examples/burn_rl_bench.rs`):
  - **Iter 1**: Collapsed 12 synchronous `.into_scalar()` / `read()` flushes in `BurnPpoBackend` and `UpdateHealth::measure` (also used by `BurnFpoBackend`) into a single batched tensor readback with on-device `outside_clip` and symmetric `obs` reuse.
  - **Iter 2**: Moved TQC target critic quantile concatenation, sorting, and truncation 100% on-device (`all_q.sort(1).slice(...)`), cached `bound_t` on device, and collapsed 13 flushes → 1 batched 3-float readback.
  - **Iter 3**: Packed 6–7 separate H2D `upload()` calls per minibatch into 1 contiguous H2D upload via reusable host staging buffers in `BurnPpoBackend` and `BurnTqc`.
  - **Iter 4**: Moved gradient clipping 100% on-device in `BurnPpoBackend` (keeping forward + backward + clip + Adam in one unbroken fusion stream before end-of-step readback) and eliminated per-layer `.into_scalar()` loops in `ppg_backend.rs` and `recurrent_ppo.rs`.
  - **Iter 5**: Added `BurnPpoBackend::without_health()` for zero-flush minibatch updates (syncing only at rollout boundaries).
- **Cumulative benchmark delta** (`burn_rl_bench`, AMD Ryzen 7 PRO 7840U Flex CPU & Radeon 780M WGPU, release):
  - **PPO `wgpu`**: `7,771.7 → 12,907.8 SPS` (**+66.1%** with full `UpdateHealth`) and **`16,069.1 SPS`** (**2.07×** with `without_health()`, identical return `-112.64`).
  - **PPO `flex`**: `50,637.1 → 56,541.7 SPS` (**+11.7%**).
  - **TQC `wgpu`**: `93.3 → 117.0–119.1 UPS` (**+27.7%**); **TQC `flex`**: `195.4 → 211.6–214.1 UPS`, `p99 9.97 ms → 5.05 ms` (**1.98× lower p99**).
  - **FPO++ `wgpu`**: `4,438.6 → 6,139.7–6,172.4 SPS` (**+39.1%**); **FPO++ `flex`**: `10,903.3 → 11,811.2–11,898.6 SPS` (**+9.1%**).
- **Tests**: `fmt`, strict `clippy`, `--workspace`, and `gen-burn --features rl,cpu` (all 62 tests) passed. Roll back with `git revert <PE-69-commit>`.

### PE-70 Lean Core codebase pruning: remove 9 unused research crates, legacy backends/examples, and ablation scaffolding (perf/PE-70-lean-core)

ACCEPT for codebase simplification with zero correctness or performance regression (EXP-066). Bprev `cc27da5`.
- **Workspace & crate pruning** (**28,478 → 17,731 Rust LOC, -37.7% / -10,747 LOC**, **14 → 5 workspace crates**, 42 files removed):
  - Inlined `ddim_step` into `crates/ferroflow-runtime/src/ddim.rs` (preserving `--features diffusion`) and removed all 9 unused `crates/gen-{core,data,objectives,samplers,guidance,distill,eval,control,reference}` crates.
  - Pruned 8 prototype `gen-burn` backends (`c51`, `ddpg`, `her`, `ppg`, `qdagger`, `recurrent_ppo`, `rnd`, `classic_losses`) and 6 historical `gen-burn` examples (`burn_lab`, `fpo_gpu_learning`, `fpo_resident_profile`, `learning_health`, `pe41_baselines`, `pe41_health`), retaining `PPO`, `TQC`, `FPO++`, `A2C`, `FlowMlp`, `burn_rl_bench`, and core test suites.
  - Removed `rust/src/{vrpi,qf3}.rs`, `rust/examples/native_{health,screen}.rs`, and `exact-cpu` / `gemm-diagnostics` ablation scaffolding; collapsed repetitive AVX-512F / AVX2+FMA dispatch wrappers in `rust/src/mlp.rs` via a single `dispatch_simd!` macro with identical runtime target-feature codegen.
  - Updated `.github/workflows/{ci,burn}.yml` to match the lean workspace and smoke `burn_rl_bench flex ppo`.
- **Verification**: All strict `clippy -D warnings` configs, `cargo fmt --check`, full `--workspace` / `--no-default-features` / `gemm` / `gemm-threaded` / `ferroflow-runtime --features diffusion` / `mujoco,gemm` (74 tests) / `gen-burn --features rl,cpu` (30 tests), and `xtask bench run --workload W0` passed. Paired release benchmarks confirmed bit-identical returns (`SAC -218.4`, `TD3 280.8`, `DQN 285.4`, Burn `PPO -112.64`, Burn `TQC loss 0.0375`) and intact throughput (`Burn PPO flex 53.5k SPS`, `wgpu 14.7k SPS`, `W1 Pendulum 136M env-steps/s`, `W1 HalfCheetah 178k env-steps/s`). Roll back with `git revert <PE-70-commit>`.

### PE-71 — Changelog

Done against d7379af. Documentation only, W0–W7 unaffected. Checked CHANGELOG.md against Git history and workspace files. No removed trainers listed as current. `git diff --check` passed.

### PE-72 — Regression coverage (done)

Bprev d7379af, W0–W7. Seeded parity and learning checks should catch regressions across native and optional builds. Require zero matrix failures, unit tests under 1 s and debug learning suite under 5 s. Verify each phase with fmt, strict Clippy and workspace tests, then cargo xtask check.

Added 22 tests. Both `cargo xtask check` and `cargo xtask check --full` passed on Linux x86_64, Ryzen 7 PRO 7840U. The local debug bandit suite took 0.56 s in the native run. All four failed with inverted rewards. Regression tests reproduced terminal replay divergence, invalid learning rate acceptance and ignored FPO update flags before correction. Logs in `artifacts/runs/pe72/`. Roll back the PE-72 diff independently of PE-71.

### PE-73 — Rollout and serving correctness (focused CPU gates passed)

Bprev `0a0f9196528b3f17086b54c3b3bc0cac2c862235`, local audit plus the PE-72 regression baseline. W0 deterministic rollout and W6 sampler error-contract fixtures only; no throughput comparison. Hypothesis: per-worker borrows and an enforced split phase eliminate overlapping access; panic completion and typed sampler failures preserve liveness and reject unusable results. Acceptance: zero incorrect outcomes in phase/termination/worker-failure and sampler layout/numerics regressions, with existing CPU parity preserved. Scope: VecEnv/Collector/PPO and the runtime sampler. Disable automatic PPO ping-pong pending a dedicated integrated split-path gate. No local learning runs.

- Baseline red: the bounded worker-failure test timed out on an archived Bprev; the two deadline-sampler regression tests failed on the original sampler. Candidate: 58 focused test passes across the default and no-default-feature rollout suites, collector/replay/GAE, runtime unit and continuous tests (including diffusion), and Burn Flex PPO/FPO parity. Formatting and strict default-workspace and Burn CPU Clippy passed.
- PPO uses joined rollouts, retaining the configured parallel simulator pool. The explicit split API remains available and is phase-checked. Before re-enabling automatic PPO split, require an observed split at 32+ supported lanes, fixed actions and controlled per-lane reset randomness against the joined reference, then a seeded learning and separate throughput comparison. Miri/sanitizers, GPU, MuJoCo, and full learning/throughput gates were not run. Revert the PE-73 commit to roll back.

### PE-74 — Typed environment transitions (EXP-068 accepted)
Bprev e82c67d68a000755458ff7c2aa583f444bb10d41, PE-73 joined reference. W0/W1 deterministic fixtures. Explicit observation specs and termination flags should eliminate lost critic and final states. Target zero transition mismatches across scalar, inline and pooled paths. Check DQN, TQC and continuous callers plus the workspace gates.

The two-worker regression returned an empty critic slice on Bprev instead of two values of 42. Explicit critic presence fixed reset and step outputs. Zero mismatches across 20 eight-lane pooled versus inline steps and four scalar versus one-lane transitions. Both termination and truncation retain final actor and critic states. The collector now drives DQN and Burn TQC. Float DQN replay and legacy on-policy masks remain at storage boundaries.

On AMD Ryzen 7 PRO 7840U, Linux 7.0.0-48-generic x86_64, rustc 1.100.1, all 124 workspace tests and seven optional tests passed. Logs in `artifacts/runs/pe74/{workspace,optional}.log`. Reproduce with
```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
export MUJOCO_DOWNLOAD_DIR="$PWD/.mujoco-dl" LD_LIBRARY_PATH="$PWD/.mujoco-dl/mujoco-3.17.0/lib"
cargo test -p ferroflow --features mujoco --lib hopper::
cargo test -p ferroflow --features mujoco --example w7_ppo
cargo check -p gen-burn --features rl,cpu --all-targets
cargo test -p gen-burn --features rl,cpu --test loops tqc_loop
```
Correctness only. No standalone training, GPU, sanitizer or throughput runs. Roll back with `git revert <PE-74-commit>`.

### PE-75 — Rollout storage and normalization (EXP-069 accepted)
Bprev c3177b6337b62d3fad8504d65a47d141f043e8e3, EXP-068. W0/W1 deterministic fixtures. Backend-owned moments and explicit ending flags should preserve policy outputs and GAE. Target maximum absolute error ≤ 1e-6 across mixed GAE, exact checkpoint outputs, typed replay, PPO/FPO and Burn CPU tests.

Bprev returned value 0.2655302 for a raw observation whose normalized reference was -0.4454815. The policy now matches the reference exactly before and after FFCK reload. Actor and privileged critic Welford statistics are stored in an optional v4 NORM extension. Pre-extension files remain readable. Older loaders reject files containing NORM. PPO and FPO use the inputs recorded at collection time for updates. Mixed termination, truncation and simultaneous flags matched the reward-adjusted GAE reference within 1e-6. DQN preserved index 16777217 with zero packed-row capacity.

On AMD Ryzen 7 PRO 7840U, Linux 7.0.0-48-generic x86_64, rustc 1.100.1, 129 workspace and 34 optional tests passed. Logs in `artifacts/runs/pe75/{workspace,optional}.log`. Reproduce with
```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
export MUJOCO_DOWNLOAD_DIR="$PWD/.mujoco-dl" LD_LIBRARY_PATH="$PWD/.mujoco-dl/mujoco-3.17.0/lib"
cargo test -p ferroflow --features mujoco --example w7_ppo
cargo test -p ferroflow --no-default-features --lib raw_observations_roundtrip
cargo clippy -p gen-burn --features rl,cpu --all-targets -- -D warnings
cargo test -p gen-burn --features rl,cpu
```
Correctness only. No standalone training, GPU, sanitizer or throughput runs. Roll back with `git revert <PE-75-commit>` and keep a pre-extension checkpoint for older readers.

### PE-76 — Algorithm and action boundaries (EXP-070 accepted)
Bprev 63119f44ab86df60cd41ef156fc4716184f76456, EXP-069. W0/W1 CPU fixtures. Typed update modes, algorithm-specific CLI parsing and a shared action codec should prevent ignored options and divergent scaling. Target zero parser and mapping mismatches across seven algorithms, native and Burn CPU tests.

Baseline DQN accepted `--epochs 2` and collected a transition. All eight incompatible option cases now fail before collection. The parser preserved each of seven algorithms and the `fpo_pp` alias. A2C update counts were 0, 1, 2, 3 at transitions 0, 2, 4, 5. FPO, TD3 and SAC produced zero per-axis error under bounds [2, 0.25] against seeded unit-bound controls. Flow losses retain the original latent samples and replay critics retain physical units.

AMD Ryzen 7 PRO 7840U, Linux 7.0.0-48-generic x86_64, rustc 1.100.1. Passed 134 workspace and 33 optional tests. Logs in `artifacts/runs/pe76/{workspace,optional}.log`. Reproduce with
```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
export MUJOCO_DOWNLOAD_DIR="$PWD/.mujoco-dl" LD_LIBRARY_PATH="$PWD/.mujoco-dl/mujoco-3.17.0/lib"
cargo clippy -p gen-burn --features rl,cpu --all-targets -- -D warnings
cargo test -p gen-burn --features rl,cpu
cargo test -p ferroflow --features mujoco --example w7_ppo
cargo test -p ferroflow --no-default-features --lib continuous_policies_scale_once_per_axis
```
Correctness only. No standalone training, GPU or performance runs. Roll back with `git revert <PE-76-commit>`.

### PE-77 — Model, Adam and checkpoint interoperability (EXP-071 accepted)
Bprev 4b4e616055b6de2551481946cbf095d70bf2944e, EXP-070. W2/W3/W4 CPU. Shared model specs and weight tables should preserve model outputs across native, Burn and runtime. Target maximum ELU with LayerNorm error below 1e-5, true gradients, scalar and matrix Adam reference agreement, FFCK and FFIF round trips and legacy readers.

The previous Gaussian forward calculation on the same deterministic fixture had a maximum absolute error of 0.5317655. Burn Flex now matches native ELU and LayerNorm to 2.9802322e-7 forward and 3.5762787e-7 for input gradients. All four activation cases passed the finite difference check. Scalar and six-element Adam matched an independent f64 reference within 1e-6 over four steps. TQC temperature autotuning and normalized cross-backend flow sampling passed.

Native FFCK v5 includes Adam state when present. Burn restores the policy, LayerNorm and observation statistics with fresh device Adam state. FFIF v2 contains inference tensors and optional statistics. The runtime dependency tree contains only ferroflow-kernels. FFCK v1–4, FFVW v1–2 and FFIF v1 migration tests passed. Preserve older files when older binaries must still read them.

AMD Ryzen 7 PRO 7840U, Linux 7.0.0-48-generic x86_64, rustc 1.100.1. Passed 138 workspace and 68 optional test runs. Logs in `artifacts/runs/pe77/{comparison,parity,workspace,optional}.log`. Reproduce with
```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
export MUJOCO_DOWNLOAD_DIR="$PWD/.mujoco-dl" LD_LIBRARY_PATH="$PWD/.mujoco-dl/mujoco-3.17.0/lib"
cargo clippy -p gen-burn --features rl,cpu --all-targets -- -D warnings
cargo test -p gen-burn --features rl,cpu
cargo test -p gen-burn --features rl,cpu --lib native_forward_and_autograd_agree -- --nocapture
cargo test -p ferroflow --features mujoco --example w7_ppo
cargo test -p ferroflow --no-default-features --lib checkpoint::
cargo test -p ferroflow --features gemm --lib adam
cargo test -p ferroflow-runtime --features diffusion
cargo tree -p ferroflow-runtime
```
Correctness only. No standalone training, GPU, sanitizer or throughput runs. Roll back with `git revert <PE-77-commit>` and use the pre-upgrade checkpoints.

### PE-78 — Execution and residency (EXP-072 accepted)

Bprev 7bd7b08f7adc3756fb11e092520208b9135de97d. W2/W3/W4 CPU. Explicit rollout snapshots and optional metrics should keep PPO decisions tied to actual measurements. Both KL controls now reject disabled health before collection. Burn FPO++ shares its gradient path between host and resident updates. The 64 MiB cache limit still triggers host fallback. Each resident minibatch receives indices and normalized advantages. The frozen losses and other rollout tensors remain on device.

The previous Burn runner uploaded and read back each Euler tick by inspection. Target and observed counts were one input and one output per equal-step batch at K = 1, 4, 17 with two rows, within 1e-5 of native output. These are Flex API counts. The first tick performs the integration, so cancellation can suppress delivery but cannot recover that compute. Mixed step counts and other sampling rules retain single-step evaluation. Host and resident health, gradients and parameters agreed within 1e-5 in 16 Flex cases.

AMD Ryzen 7 PRO 7840U, Linux 7.0.0-48-generic x86_64, rustc 1.100.1. Passed 138 workspace tests and 56 optional test runs. Logs in `artifacts/runs/pe78/{workspace,verified}.log`. Reproduce with

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
export MUJOCO_DOWNLOAD_DIR="$PWD/.mujoco-dl" LD_LIBRARY_PATH="$PWD/.mujoco-dl/mujoco-3.17.0/lib"
cargo clippy -p gen-burn --features rl,cpu --all-targets -- -D warnings
cargo test -p gen-burn --features rl,cpu
cargo test -p ferroflow --features mujoco --example w7_ppo
cargo test -p ferroflow-runtime --features diffusion
cargo tree -p ferroflow-runtime
```

Correctness only. No standalone training, hardware GPU profiling, sanitizer or throughput runs. Roll back with `git revert <PE-78-commit>`.
