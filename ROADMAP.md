**Objective.** Build a research-grade, high-performance Rust repository for training and serving generative robotics policies. Optimize the entire path from simulation and rollout collection through policy updates to deadline-aware action generation. The guiding principle is evidence-driven performance engineering: every optimization must preserve the algorithm, pass correctness gates and improve a measured workload. The repository should be implementable by independent coding agents, not depend on a single agent's implicit context.

**Scope and assumptions.** Carry forward the December 12 discussion in *Compare Pi and Oh My Pi*: Linux, one NVIDIA GPU, MuJoCo state observations, Rust-first runtime, Burn/CubeCL as the initial backend candidate with empirical selection, Gaussian PPO as the reference, behavior cloning (BC), diffusion policies, flow policies and diffusion policy policy optimization (DPPO). Include standalone inference and adaptive sampling as later milestones. Exclude multi-GPU/distributed RL, vision-language-action models, physical robot deployment and full GPU simulation from the initial release. Python/PyTorch may be used only as an offline numerical/reference and comparison harness. Hardware, model checkpoints and baseline measurements are not yet specified; numerical goals below are proposed gates, not observed results.

# 1. Performance contract

Use two baselines: **B0**, an immutable, correct Rust implementation with default backend settings; and **Bprev**, the latest accepted commit for incremental regression checking. Compare only runs with the same hardware fingerprint, environment/config hash, model, observation/action dimensions, precision, sampler steps, seed set and measurement boundary. Never overwrite B0. Optimize useful work, not the number of asynchronous launches.

| Metric / fixed workload | Release goal vs B0 | Guardrail / evidence |
| - | - | - |
| MuJoCo rollout throughput (env transitions/s, fixed physics and policy) | ≥1.5× | Report sim-only and policy-inclusive separately; no changed physics settings |
| PPO update throughput (transitions processed/s; fixed minibatch, epochs) | ≥1.5× | Include forward, backward, optimizer; same update count |
| Generative training throughput (action chunks/s) | ≥1.5× | Fixed model, loss, noise distribution and precision regime; separate BC/DPPO |
| Full train loop (env transitions/s, rollout + update) | ≥1.3× | Same algorithm, logging cadence, evaluation excluded and reported separately |
| Time to target quality | ≤0.8× B0 | Fixed task target; include wall time and environment interactions; report censored runs |
| B=1 inference p50 / p99 | ≤0.75× / ≤0.80× | End-to-end request to ready action chunk; same K and H |
| Batched inference (B=64) | ≥1.5× chunks/s | Include completion, not enqueue; report per-request latency |
| Peak GPU live allocated bytes | ≤0.75× | Also report reserved pool and process/device usage, same workload |
| Peak CPU RSS | ≤0.8× | Same env count and rollout length; log allocator statistics separately |
| Steady-state allocations | 0 application heap allocations/decision on fixed-shape inference fast path | Measure after initialization; backend allocations tracked separately |
| 60-minute soak | No crash, NaN, unbounded queue or leak; post-warmup memory slope <1% of peak/hour | Fixed workload, report high-water mark and periodic samples |

**Proposed latency service level (not a hardware claim):** design for a simulated 20 Hz policy request stream (50 ms period). Budget B=1 observation-to-action-chunk p99 ≤20 ms and deadline miss rate ≤0.1% over ≥10,000 requests on the registered reference machine. Preserve at least 30 ms for the rest of a hypothetical control cycle; no claim about real robot safety. Report compute-only latency separately, and cold initialization/JIT/first request separately. Also test 10 Hz and 50 Hz without promising those budgets. The adaptive sampler may use a different number of steps only as an explicitly labeled quality–latency trade-off; never compare it to a fixed-step result as if it were the same workload.

**Gate hierarchy.** A candidate must pass all semantic tests, satisfy the task-specific improvement, and show no material regression on protected Bprev workloads. For higher-is-better metrics, reject if the paired-run 95% confidence interval demonstrates a loss >3%; for lower-is-better latency and memory use, reject a demonstrated increase >5%. An inconclusive interval overlapping the regression margin is not a pass: gather more data or mark inconclusive. For claimed improvements, the point estimate must reach the task target and the 95% lower confidence bound on the improvement must be positive. For a no-regression claim, require the confidence bound on loss to be within the margin; deterministic memory/allocation limits are hard bounds. On noisy or unavailable hardware, mark BLOCKED/INCONCLUSIVE, never fabricate a pass. Compare end-to-end metrics even when a microbenchmark improves. Changes that intentionally trade one metric for another require a separately approved configuration and a recorded Pareto trade-off.

# 2. Benchmark architecture and protocol

## 2.1 Frozen workload registry

Register each workload in `benchmarks/workloads/*.toml` with a schema version, exact dimensions, seeds, simulator XML/checkpoint/data hashes, backend, dtype and timing boundary. The following fixtures are proposed; freeze their exact architecture and configs before the first B0 measurement. Synthetic cases isolate performance; real MuJoCo tasks establish end-to-end validity.

| ID | Workload | Fixed parameters / sweep |
| - | - | - |
| W0 | CPU storage, batching, normalization, GAE | Synthetic obs 64, action 16, rollout T=128; N=1/32/256/1024; seeded inputs |
| W1 | Simulator only | MuJoCo Pendulum-like smoke fixture and one locomotion task (e.g. HalfCheetah); no rendering; fixed action trace, physics timestep and frame skip; N=1/16/64/256, thread sweep |
| W2 | Gaussian PPO | Same locomotion task, frozen actor/critic architecture, N=64/256, T=128, minibatch 256; fixed epochs; record exact task dims |
| W3 | Generative BC / update | Fixed state-action-chunk dataset; synthetic obs=64, action=16, H=16, width=256; freeze network depth, schedule, normalization; B=32/128/256 |
| W4 | Diffusion / flow sampling | Same frozen policy and checkpoint, B=1/8/64/256, H=16, K=4/8/16/32 denoiser or velocity evaluations; injected noise; report actual NFE |
| W5 | Generative RL / DPPO | Frozen environment and algorithm config; same rollout and minibatch budget; fixed diffusion schedule and denoising-chain semantics |
| W6 | End-to-end inference service | B=1 open-loop request arrivals at 10/20/50 Hz; ≥10,000 decisions, H=16 and fixed K=8; plus sustained batch B=64 and cold-start cases |
| W7 | Full training & evaluation | Gaussian PPO, BC and then DPPO; task-specific seeds, same interaction/data budget; report learning curves, time-to-target and time breakdown |

Do not substitute easier environment states, fewer solver iterations, smaller networks, shorter action horizons or cheaper noise schedules when claiming systems speedup. For fixed K diffusion and flow, log network function evaluations (NFE), action chunks/s and generated actions/s independently. An action chunk is one H-step prediction, not H environment transitions. Freeze dataset split, normalization, sampling policy and action bounds; evaluation uses the same action-execution/replanning convention in every comparison.

## 2.2 Reproducibility and measurement

1. Pin Rust toolchain, `Cargo.lock`, build profile and features; record Git SHA, dirty flag, OS/kernel, CPU/topology, thread count/affinity, RAM, GPU model/SM architecture/VRAM, driver/CUDA, backend and MuJoCo version, power mode, clocks and temperature, and exact command. Hash all configs and fixture assets. A different hardware/config fingerprint is a separate baseline.

2. Build release with symbols for profiling; record flags such as LTO, target CPU and codegen units. Benchmark pinned portable and host-specific builds separately. Use one GPU with no other heavy processes; stable CPU governor and GPU power/thermal conditions where permitted. Do not use profiler-instrumented runs as final latency results.

3. Warm up for ≥100 operations and ≥10 seconds (or until compilation and memory pools stabilize, whichever is longer). Report compile/JIT, checkpoint load and first request as separate cold metrics. Measure CPU stages with monotonic wall clock, GPU device regions with events on the correct streams and end-to-end with host clock including the required synchronization/completion. For GPU throughput, synchronize at window boundaries; for latency, wait for the output of each request, not the entire device unnecessarily.

4. Run ≥5 independent paired process-level repetitions, alternating baseline and candidate order (AB/BA). Each throughput repeat covers ≥30 seconds of steady-state work or a preregistered fixed work count lasting ≥30 seconds. Inference tail tests collect ≥10,000 requests per repeat using intended arrival times; include waiting, queueing, batching, H2D/D2H, sampling and output readiness. Count dropped, late and failed requests in the denominator; do not hide coordinated omission.

5. Keep raw per-run counters and per-request timestamps; report median and paired bootstrap 95% intervals on run-level effects; for tail latency report p50/p95/p99, worst case, sample count and miss rate per run plus across-run variability. Record baseline CV; if throughput CV >3% or p99 CV >5%, diagnose noise, increase repetitions and defer acceptance until uncertainty is resolved. Report outliers and any preregistered invalidation reason; never silently discard slow valid runs.

6. Record peak CPU RSS, allocator calls/bytes, GPU live/reserved memory, process VRAM, H2D/D2H bytes, launches, synchronization points, GPU kernel active time and phase times. GPU active time and overlapping CPU/GPU phase times are diagnostic, not additive wall-clock accounting. Capture energy/transition optionally when reliable hardware telemetry exists.

## 2.3 Proposed developer interface

Implement these commands in P0; names are contracts for the future CLI, not existing commands. Every run writes an immutable manifest and raw results under `artifacts/runs/<run_id>/`.

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo bench --bench micro
cargo xtask bench run --workload W4 --config configs/bench/w4.toml --seed 42
cargo xtask bench compare --baseline <run_id> --candidate <run_id>
cargo xtask validate --suite numerical
cargo xtask validate --suite learning
cargo xtask profile --workload W6 --tool nsys
```

`compare` must refuse incompatible fingerprints/configs and emit both machine-readable JSON and a human-readable summary with direction, effect, CI and PASS/FAIL/INCONCLUSIVE. Profiles and learning runs reference the same run ID and commit. On ordinary CPU CI, run formatting, lint, deterministic tests and microbench smoke; run protected GPU performance and longer learning suites on a dedicated reproducible runner before merging affected fast paths. Do not treat shared CI timings as authoritative.

# 3. Runtime and optimization strategies

## CPU simulation and memory

Use fixed-shape buffers and capacity planning; prefer contiguous field-major/structure-of-arrays storage where measured access patterns favor it, with checked shape/stride contracts. Reserve rollout, GAE and minibatch scratch once; borrow views and copy only required fields. Avoid per-step cloning, boxed hot-path dispatch and transient Vec allocation. Compare layouts with realistic strides and gather patterns; do not assume AoS or SoA wins universally. Keep unsafe blocks small, document ownership/alignment and validate non-contiguous and odd dimensions. Use worker-local buffers, static partitioning or measured work-stealing and padding only for demonstrated false sharing; avoid oversubscription. Pin workers only when measured, and never change simulation semantics for speed.

For MuJoCo, start with a read-only model and independent mutable simulation data per environment; each data instance has one owner at a time. Compare serial, fixed worker pools and any supported batched API of the pinned MuJoCo version only after trajectory parity. Avoid accidentally sharing mutable data or changing reset/terminal behavior. Use double-buffered bounded queues for batched observations/actions with backpressure; explicitly associate env ID, episode ID, timestep and policy version with every record. Do not introduce asynchronous stale-policy rollouts into on-policy PPO.

## GPU memory and data movement

Keep model parameters, optimizer state, training minibatches, advantages and recurrent sampler intermediates on device where practical. Preallocate scratch keyed by shape/dtype/device; track logical live bytes vs reserved allocator memory, and cap pools. Use lifetime-aware buffer reuse only when autograd no longer references tensors. Evaluate pinned host staging and asynchronous copies with explicit event dependencies, bounded buffers and ownership until completion; overlap CPU simulation with transfers and independent GPU work, not with a conflicting on-policy update. Batch small transfers, remove scalar `.to_data()`-style host reads from the inner loop where the pinned backend permits, and keep diagnostic readbacks on an explicit cadence. Track bytes per transition and transfers per update. Handle OOM and unsupported shapes with clear errors or tested fallbacks.

## GPU compute and precision

Profile Burn's existing fusion and vendor/library operations first. Compare contiguous layouts, aligned dimensions, vectorization, batched GEMM, fused pointwise ops and reductions, with an unfused reference. Rank candidate kernels by total critical-path contribution and roofline diagnosis, not occupancy alone. Prefer FP32 reference; test BF16/FP16 activations and matmul independently, keeping numerically sensitive loss, reduction, normalization, log-prob, value/advantage and optimizer state in FP32 as needed. Use scaling/overflow handling for FP16 when required. Validate model-level, gradient and learning parity before enabling reduced precision. Do not assume CUDA graph capture or custom CubeCL kernels are supported by the pinned versions: verify capability in P1, provide fallback, and measure graph capture/compile costs separately. Use graph replay only for stable shapes, memory lifetimes, and RNG semantics.

## Inference and sampler execution

Separate inference from trainer/autodiff, load a versioned checkpoint and normalization contract, and expose a batch-capable, allocation-free fixed-shape interface. Reuse denoising/ODE scratch, keep schedules and sampler state on GPU, avoid host synchronization per denoising step and preserve exact noise injection, timestep order and action constraints. Evaluate CPU fallback for tiny batches and GPU dispatch overhead empirically. Use fused or captured fixed-step loops only after correctness parity, including odd dimensions, batch=1 and deterministic injected-noise fixtures. Adaptive K/early exit is an experimental policy mode; compare quality vs latency independently, record chosen K/NFE and use a bounded, explicit deadline failure/fallback response. No claim of real-time guarantees or physical robot readiness.

# 4. Profiling and observability

| Tool | Purpose | Required output |
| - | - | - |
| Criterion.rs | CPU microbenchmarks and comparisons | Raw benchmark estimates and confidence intervals |
| Linux perf stat / perf record; cargo-flamegraph | Cycles, instructions, cache misses, branch misses; CPU hotspots | Counters with multiplexing notes, flamegraph, build symbols |
| Rust tracing + NVTX | Correlate sim, encode, transfer, policy sample, GAE, update, optimizer and checkpoint | Named per-phase spans; GPU timeline aligned with CPU |
| Nsight Systems (nsys) | Launch overhead, stream gaps, copy overlap, host synchronization and GPU idle time | Representative timeline and phase attribution |
| Nsight Compute (ncu) | Kernel bottleneck, bandwidth/compute limits, occupancy and roofline | Top kernel metrics, source correlation when available |
| Allocator instrumentation / heaptrack; /proc RSS | Allocations, retained memory, hot-path churn | Count, bytes, live and peak RSS; tracing overhead isolated |
| Backend allocator counters + nvidia-smi / NVML | Device live/reserved and process memory, clocks, temperature | High-water marks and hardware telemetry; note sampling granularity |
| Compute Sanitizer | GPU memory hazards and synchronization checks | Clean memcheck; targeted racecheck/initcheck/synccheck for custom kernels |
| Miri, property tests, CPU sanitizers where applicable | Rust unsafe invariants and FFI boundaries | Clean pure-Rust checks; native/FFI sanitizer coverage separately |

**Triage rule:** capture an end-to-end timeline → identify the largest controllable bottleneck → isolate it with a microbenchmark → test one change → re-profile → compare full workloads → keep, revert or record inconclusive. Do not enable expensive tracing by default in release inference. Preserve raw profile reports for each accepted experiment; include hotspot and causal interpretation in the PR.

# 5. Correctness and regression test matrix

| Suite | Required checks / initial acceptance |
| - | - |
| Unit + properties | Shapes, strides, bounds, masks, zero/one/odd sizes, invalid configs, finite numbers, normalization, serialization; deterministic seed fixtures; ≥100 generated valid cases for new buffer/shape logic |
| MuJoCo parity | Same initial state and fixed action trace over ≥1,000 steps including resets; compare observations, rewards, terminal/truncated masks and state; exact discrete fields, floating agreement with pinned serial reference (atol 1e-8, rtol 1e-7 for float64 pre-chaos short traces; document longer-horizon drift separately) |
| RL math | Hand-computable GAE/returns including timeout bootstrap, advantage normalization, PPO clipped objective, entropy, value loss, tanh change of variables where used, old-policy ratio=1 at unchanged parameters; finite-difference gradients on small deterministic CPU examples |
| FP32 numerical parity | Fixed weights/input/noise vs simple CPU/PyTorch reference: elementwise atol=1e-5, rtol=1e-4 for typical forward/loss; gradients atol=1e-4, rtol=1e-3; check finite values, near-zero cases and worst error. Calibrate per op before B0; no post-hoc tolerance widening |
| Mixed precision | On frozen representative inputs, initial normalized RMS output error ≤1%, gradient cosine ≥0.99 for nonzero gradients, FP32-reference loss relative difference ≤1% away from zero; explicit absolute tolerances near zero. Must also pass learning gate; stricter per-op bounds if needed |
| Generative policies | Forward noising/target/schedule consistency, fixed injected-noise reverse steps, flow interpolation/velocity and integration convention, action chunk ordering, normalization/denormalization, seeded sample parity; distributional comparisons with matched NFE |
| DPPO semantics | Validate the exact selected objective against an independent reference: chain timestep log-prob, old/new policy versions, denoising masks, credit assignment and clipping. Never substitute final-action Gaussian PPO log-prob for chain likelihood without deriving/validating the objective |
| Concurrency / memory | Env IDs and policy-version consistency, no lost/duplicated transitions, queue wraparound, reset races, backpressure, cancellation, OOM, restart; sanitizer checks and 60-minute fixed-shape soak. No use-after-free when asynchronous transfers reuse buffers |
| Checkpoint and inference | Roundtrip weights, optimizer, normalization, RNG/config as supported; resume training from same state and compare next steps within documented determinism; incompatible schemas rejected; serving vs trainer eval-mode output parity |
| Learning quality | Fixed environment interaction/dataset budget; ≥5 paired seeds for screening, ≥10 for release claims (increase if underpowered). Preregister normalized return or success metric, eval episode count (≥30/seed), seed set and 5% non-inferiority margin on a fixed meaningful scale. Use paired seed-level bootstrap CI: lower bound on candidate−baseline ≥−margin; for success rate use 5 percentage points. Also report return dispersion, failure rate, learning AUC and time to target; do not claim equivalence when inconclusive |

Separate deterministic unit-level reproducibility from stochastic GPU learning reproducibility. Require exact agreement for integer metadata and seeded paths where deterministic; use calibrated tolerances/distributional and learning checks elsewhere. Fail fast on NaN/Inf, gradient explosion, invalid actions or a new environment warning. Mark missing GPU or MuJoCo coverage BLOCKED. Add a failing regression test for each bug before the fix when feasible.

# 6. Independently executable agent tasks

All tasks start **Not started**. P0–P10 reflect the earlier implementation sequence. IDs below are work-package identifiers for agents. A dependency means its acceptance artifacts are available; unrelated tasks can run in parallel in separate worktrees. Each task changes only its named boundary and includes a reproducible command, tests and an evidence record. Task-specific improvements are proposed thresholds vs its accepted pre-change baseline, not cumulative promises. An optimization that does not meet its threshold may be rejected without blocking the repository release if the original path is correct; record the negative result.

## P0–P1: Bootstrap, measurement and backend feasibility

| ID / depends | Deliverable | Acceptance criteria |
| - | - | - |
| PE-00 / none | Workspace scaffold, pinned toolchain, CI, `STATUS.md`, xtask | Clean clone builds and tests on CPU; feature-gated GPU path; missing GPU reported as blocked; artifact schema and README run instructions committed |
| PE-01 / 00 | Workload registry, benchmark runner and comparator | W0/W4 smoke produces schema-valid raw JSON; mismatched config rejected; paired synthetic regression and inconclusive fixtures classified correctly; cold vs steady timing separate |
| PE-02 / 01 | Backend feasibility spike: Burn/CubeCL CUDA + CPU reference; optional alternative Rust backend | Forward/backward/optimizer and sampler prototype passes FP32 parity; measure W3/W4 with ≥5 pairs; record support matrix for fusion, custom kernels, events, async copy and graphs; select backend with evidence, not name preference |
| PE-03 / 01 | Profiling/telemetry integration | CPU spans, allocation counters, memory high water, GPU events/NVTX or documented unsupported fallback; one W4 trace with synchronization points; instrumentation off by default and <2% throughput overhead when disabled |

## P2–P3: Runtime, storage and rollouts

| ID / depends | Deliverable | Acceptance criteria |
| - | - | - |
| PE-04 / 00 | Typed tensor/shape and trajectory storage contract; baseline AoS/SoA fixtures | W0 shape and property tests pass; exact field order/masks; malformed sizes fail safely; publish B0 storage timings and bytes |
| PE-05 / 04 | Preallocated trajectory + GAE/minibatch scratch, benchmark layout variants | ≥20% fewer peak CPU bytes or ≥15% W0 throughput gain; 0 hot-loop allocations after initialization for fixed-size storage; all layout/GAE tests pass |
| PE-06 / 04 | MuJoCo serial FFI baseline, deterministic reset and step | ≥1,000-step action replay parity; terminal/truncated behavior verified; explicit safe ownership and FFI lifetime docs; W1 B0 recorded |
| PE-07 / 06,03 | Parallel simulator worker pool and batching | ≥1.5× sim-only W1 throughput on reference multicore CPU at preregistered N; report scaling across threads, no data races; identical per-env trajectories on deterministic fixtures |
| PE-08 / 05,07,02 | Bounded rollout transport with reusable observation/action batches | ≥15% policy-inclusive rollout throughput or ≥20% transfer/packing time reduction with no E2E loss; queue wraparound, shutdown, env IDs and policy-version tests; no stale on-policy samples |

## P4–P5: Reference policies and generative RL

| ID / depends | Deliverable | Acceptance criteria |
| - | - | - |
| PE-09 / 04,06,02 | Gaussian actor/critic PPO FP32 reference, GAE, optimizer | Math/gradient tests and old-policy ratio fixture pass; smoke training finite and learns on easy task; freeze W2/W7 B0, seed and eval protocol |
| PE-10 / 02,04 | BC dataset and action-chunk data pipeline | Dataset hash and fixed split; normalization and sequence/mask parity; train/validation separation; deterministic minibatch ordering; W3 reference recorded |
| PE-11 / 10 | Diffusion BC policy and reference sampler | Fixed-noise forward/reverse step and gradient parity; tiny-data overfit gate (preregistered loss reduction ≥90% on learnable fixture); W4 K-sweep B0 with quality and NFE recorded |
| PE-12 / 10 | Flow-matching policy and reference ODE sampler | Interpolation/velocity/solver parity, analytic simple ODE convergence check and tiny-data overfit gate; W3/W4 B0 recorded separately from diffusion |
| PE-13 / 09,11 | DPPO reference training | Objective/log-prob and chain gradient parity on tiny fixture; on-policy versioning and rollout tests pass; freeze W5/W7 baseline, ≥5 seed screening learning runs; flow RL only as a separate derived and validated objective |

## P6–P7: Training performance

| ID / depends | Deliverable | Acceptance criteria |
| - | - | - |
| PE-14 / 09,03 | Device-resident PPO minibatches, GAE/normalization path | ≥15% W2 update throughput or ≥30% H2D/D2H bytes reduction with no end-to-end regression; FP32 objective/gradient and learning gate pass |
| PE-15 / 08,14 | Pinned staging + async transfers, explicit streams/events | ≥20% transfer/idle critical-path reduction or ≥10% W2 end-to-end improvement; timeline confirms overlap, no use-before-ready/reuse-before-complete; bounded pinned memory and clean stress checks |
| PE-16 / 11,12,03 | Generative update buffer lifetime/scratch reuse | ≥20% peak live VRAM reduction at fixed W3 batch or ≥10% update throughput; autograd parity; no growth over soak; report reserved pool separately |
| PE-17 / 14,16 | Mixed precision BF16/FP16 experiment | ≥20% update throughput or ≥20% live VRAM reduction on supported GPU; mixed-precision numerical/learning gates pass; FP32 fallback and overflow tests |
| PE-18 / 03,14,16 | Profile-driven fusion / custom CubeCL kernel, one hotspot per PR | Hotspot ≥5% of relevant critical path before work; ≥20% kernel speedup and ≥5% protected update or sampler improvement; FP32 parity, gradient tests when relevant, clean Compute Sanitizer; portable fallback |
| PE-19 / 13,15,16 | End-to-end train scheduling and batch sweep | ≥10% W5 or W7 E2E throughput gain at matched algorithm work; no stale policy, no queue growth; learning gate; batch/epoch changes labeled algorithm experiments, not implementation speedups |

## P8–P9: Standalone and adaptive inference

| ID / depends | Deliverable | Acceptance criteria |
| - | - | - |
| PE-20 / 11,12 | Versioned inference crate/CLI, separate no-autodiff runtime | W4/W6 checkpoint parity and invalid schema tests; cold and steady metrics; batch=1 and batch=64 outputs; no trainer dependency in serving path where feasible |
| PE-21 / 20,03 | Fixed-shape sampler scratch + schedule residency | ≥20% W6 p50 or ≥15% W4 throughput gain; 0 application allocations/decision after warmup; fixed noise/K parity and p99 no-regression gate |
| PE-22 / 21,02 | CUDA graph replay or equivalent launch amortization feasibility | If supported: ≥20% launches or ≥10% W6 p99 reduction; identical per-request RNG semantics, fixed addresses/lifetimes and invalidation tests; otherwise document blocker, leave fallback intact |
| PE-23 / 21 | CPU vs GPU inference crossover / batch strategy | Publish W4 B=1/8/64/256 matrix; select backend/batch configuration using measured p99/throughput; ≥10% latency or throughput gain on targeted workload; no hidden batching delay; parity |
| PE-24 / 21,23 | Adaptive sampling, bounded request queue and deadline-aware mode | Compare K/NFE–quality–p99 frontier on same request trace; p99 ≤20 ms and misses ≤0.1% at 20 Hz target on reference hardware, or report unmet; noninferior task quality on paired seeds; explicit timeout/failure path and no unsafe claim |

## P10: Research-ready release

| ID / depends | Deliverable | Acceptance criteria |
| - | - | - |
| PE-25 / 09,13,20, accepted fast paths | Protected regression suite and 60-minute soak | All protected semantic suites pass; no material throughput/p99/memory regressions vs Bprev; no OOM/NaN/leak/queue growth; candidate status backed by artifacts |
| PE-26 / 25 | Fair external baseline and release benchmark report | Compare optional Python/PyTorch baseline at identical model/algorithm/device/dtype/semantics and both cold/steady boundaries; ≥10 seeds for learning claims, CIs, raw results, Pareto curves, reproducible commands; explicitly report goals met/unmet, no blanket SOTA claims |
| PE-27 / 26 | Release reproducibility and agent handoff | Clean checkout reproduces CPU smoke; registered GPU runner reproduces benchmark within gate uncertainty; docs for build, feature flags, reference configs, known limitations, rollback and archived experiment index |

## Follow-on performance work (PE-33 onward)

The historical plan above is retained as the original performance contract. Consult STATUS.md for actual completion and blockers. Subsequent research API work, continuous batching, resident Vulkan, Burn training and trainer deduplication are tracked there as PE-28 through PE-32.

| ID | Deliverable | Acceptance criteria |
| - | - | - |
| PE-33 | Restore roadmap and refresh current CPU baseline | Immutable manifests, explicit compiler flags, measured workload limitations, no release claim from microbenchmarks |
| PE-34 | Optional optimized CPU GEMM | At least 2x W3 throughput; preserve numerical semantics, default backend and protected workloads; compare single-threaded and threaded variants |
| PE-35 | Full MuJoCo learning validation | Registered W7 five-seed screen with fixed independent evaluation resets; release gate remains separate |
| PE-36 | Integrate Burn into real RL training | Numerical and learning parity; device-resident update path |
| PE-37 | GPU-resident backward and optimizer | Measure full W2/W3 update and transfer costs; preserve CPU fallback |
| PE-38 | Burn flow consolidation | Fixed-noise parity and bounded Euler preparation |
| PE-39 | Learning health | Held-out returns across independent seeds |
| PE-40 | Cross-framework policy quality audit | Matched evaluation and recorded implementation differences |
| PE-41 | Rust/Burn baseline coverage | Tested objectives, trainer loops and held-out learning screens |
| PE-42 | Resident DDIM and Heun | Numerical parity, same NFE and measured performance |
| PE-43 | Deadline-aware continuous batching | Open-loop latency and miss-rate gates at specified offered load |
| PE-44 | Few-step distillation | Quality non-inferiority at reduced NFE |
| PE-45 | Larger model support | Reproducible scaling matrix |
| PE-46 | Robotics benchmark integration | Reproducible task success and return metrics |
| PE-47 | Deployment soak and release | Protected gates and 60-minute soak |
| PE-48 | Integrate the CPU and Burn development branches | Default, optional CPU and Burn CPU correctness suites pass |
| PE-49 | Allocation-free replay and rollout collection | Zero application allocations on targeted steady-state paths |
| PE-50 | Deployment export interoperability | Fixed-noise trajectory parity and validated preprocessing/action semantics |
| PE-51 | Hardware-aware backend dispatch | Shape-dependent crossover measurements and protected latency |
| PE-52 | Asynchronous inference execution | At least 15% targeted throughput gain and bounded completion state |

The original proposals numbered PE-38 through PE-41 on the GPU branch are preserved as PE-49 through PE-52. The intervening work uses the identifiers already recorded in STATUS.md.

# 7. Agent execution contract

**Before coding:** Read `AGENTS.md`, `STATUS.md`, workload registry and the task's dependencies. Claim exactly one task ID in `STATUS.md`; use a separate branch/worktree `perf/PE-XX-short-name`. Record Bprev SHA and baseline run IDs. Write a hypothesis, target workload, one primary metric, acceptance threshold, affected modules and test plan. If the benchmark or reference is missing, implement that prerequisite or mark BLOCKED rather than guessing.

**During coding:** Preserve reference implementation or feature-flag fallback. Prefer narrow, reviewable changes. No unrelated refactors, hidden changes to seeds/model/physics/training budget, changed tolerances after observing failure, or unbounded queues. Keep unsafe code behind a documented safe API. Verify dependency pins and avoid committing large artifacts/checkpoints; store references and hashes. A task may be implemented in parallel, but final validation must be rerun on the actual merge base and after integrating interacting optimizations.

**Before merge:** Run formatting, lint, unit/property/reference tests, targeted sanitizer checks, Bprev comparison and applicable learning gate. Attach raw evidence, profile before/after, hardware fingerprint, exact config, reproduction command and rollback path. Include results for protected workload(s), not just favorable ones. No merge for failed correctness or inconclusive regression unless explicitly accepted as a disabled experimental path. Do not replace the accepted default with an unvalidated path.

**Suggested PR handoff template**

```text
Task: PE-XX | Experiment: EXP-YYYYMMDD-XXX
Hypothesis / baseline bottleneck:
Scope, files and fallback:
Baseline SHA / candidate SHA / workload hash:
Primary metric, target, observed paired effect and 95% CI:
Protected metrics / gate verdicts:
Correctness and learning suite results:
Profile and raw artifact paths:
Reproduce command:
Decision: ACCEPT | REJECT | INCONCLUSIVE | BLOCKED
Rollback:
Next task / remaining limitation:
```

# 8. Experiment tracker

Use this Page as the human-readable index and an append-only `experiments/index.jsonl` in the repository as the source of measurement truth. The initial rows are planned experiments, not executed runs. Update the status after verified evidence; never record an unmeasured result as zero. Link immutable run artifacts/PRs when they exist. Suggested states: Planned → Running → Accepted / Rejected / Inconclusive / Blocked. Record one experiment per hypothesis; variants get separate IDs.

| Experiment | Task | Hypothesis / primary workload | Target | Status | Result / evidence |
| - | - | - | - | - | - |
| EXP-001 | PE-02 | Backend choice from W3/W4 parity + performance | Correctness and measured selection | Planned | — |
| EXP-002 | PE-05 | Reusable storage reduces allocation and bytes (W0) | ≥20% memory or ≥15% throughput | Planned | — |
| EXP-003 | PE-07 | Parallel MuJoCo rollouts scale (W1) | ≥1.5× sim-only throughput | Planned | — |
| EXP-004 | PE-14 | GPU residency cuts update overhead (W2) | ≥15% throughput or ≥30% copy bytes | Planned | — |
| EXP-005 | PE-15 | Pinned async staging overlaps copies (W2) | ≥20% critical-path copy/idle time or ≥10% E2E | Planned | — |
| EXP-006 | PE-16 | Scratch reuse lowers generative VRAM (W3) | ≥20% live VRAM or ≥10% throughput | Planned | — |
| EXP-007 | PE-17 | BF16/FP16 improves update efficiency (W3/W5) | ≥20% throughput or memory gain | Planned | — |
| EXP-008 | PE-18 | Fusion removes hot-path memory/launch cost | ≥20% kernel and ≥5% workload gain | Planned | — |
| EXP-009 | PE-21 | Sampler reuse reduces inference latency (W6) | ≥20% p50 or ≥15% W4 throughput | Planned | — |
| EXP-010 | PE-22 | Graph replay amortizes dispatch (W6) | ≥20% launches or ≥10% p99 reduction | Planned | — |
| EXP-011 | PE-24 | Adaptive sampling meets quality/deadline frontier (W6/W7) | p99 ≤20 ms, misses ≤0.1%, quality gate | Planned | — |

**Experiment record schema.** Implement as versioned JSONL (one summary per experiment) plus per-run manifests and raw samples. Store actual values rather than this placeholder schema.

```json
{
  "schema_version": 1,
  "experiment_id": "EXP-001",
  "task_id": "PE-02",
  "status": "planned",
  "hypothesis": "",
  "baseline_sha": null,
  "candidate_sha": null,
  "hardware_fingerprint": null,
  "workload_id": "W4",
  "config_hash": null,
  "seed_set": [],
  "repetitions": null,
  "primary_metric": null,
  "target": null,
  "baseline_run_ids": [],
  "candidate_run_ids": [],
  "effect_percent": null,
  "ci95_percent": null,
  "correctness": "not_run",
  "learning_gate": "not_run",
  "regression_gate": "not_run",
  "artifact_paths": [],
  "decision_reason": null,
  "rollback_sha": null
}
```

Record baseline and candidate absolute metrics with units, p50/p95/p99, memory counters, noise and exact measurement boundary in run manifests; include per-metric effect direction and CI in comparison output. `null` means not measured. Each run manifest also contains timestamp, hardware/software metadata, full config, fixture hashes, seed, warmup/measurement counts, exit code and artifact checksums. Keep rejected experiments so future agents do not repeat dead ends.

# 9. Release gates and immediate work

**Gate A: Foundation (P0–P3).** Reproducible benchmark tool, selected backend, serial/parallel parity, baseline memory and throughput. **Gate B: Correct algorithms (P4–P5).** Gaussian PPO, diffusion/flow BC and validated DPPO reference with frozen fixtures and learning curves. **Gate C: Optimized training (P6–P7).** Accepted optimizations with profile evidence and no regression. **Gate D: Serving (P8–P9).** Standalone inference, fixed-step parity, service workload and explicitly qualified adaptive quality–latency tradeoffs. **Gate E: Release (P10).** Reproducible performance report, protected tests, quality evidence and documented unmet targets. No phase advances on fabricated or missing evidence.

The immediate critical path is PE-00 → PE-01 → PE-02/03; PE-04 can begin after scaffold, PE-06 after the storage contract, and reference policy work can follow backend/fixtures. Do not write custom kernels or turn on mixed precision before the baseline and profile identify a real bottleneck. Do not prioritize speculative optimizations over validated Gaussian PPO and the reference generative sampler.

# Technical references

Use the exact installed version's documentation when implementing. The following official docs are starting points, not a guarantee of backend feature support or benchmark outcomes: [Burn Rust API and backends](https://burn.dev/docs/burn/index.html); [MuJoCo simulation and threading](https://mujoco.readthedocs.io/en/latest/programming/simulation.html); [MuJoCo benchmark samples](https://mujoco.readthedocs.io/en/stable/programming/samples.html); [Criterion.rs](https://criterion-rs.github.io/book/); [cargo-flamegraph](https://github.com/flamegraph-rs/flamegraph); [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/); [Nsight Compute profiling](https://docs.nvidia.com/nsight-compute/ProfilingGuide/); [NVIDIA Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/).
