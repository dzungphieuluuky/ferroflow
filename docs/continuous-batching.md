# Continuous batching for rollout collection

PE-29 · EXP-021 · CPU and historical Radeon Vulkan · base `c10eabc0c6ed342156d89b4168c68cc5a242c9aa`

> **Historical note** — `c10eabc` is the baseline. Commit `5d68db5` introduced the [Vulkan runner](https://github.com/dzungphieuluuky/ferroflow/blob/5d68db5/crates/ferroflow-runtime/src/vulkan.rs) and continuous benchmark. EXP-021 did not record the exact candidate revision. The current standalone example runs on CPU.

**The historical mixed-length Vulkan throughput target passed.** The geometric mean gain was **102.65%** (paired bootstrap 95% interval +100.74% to +105.73%). CPU gain was +0.04% (−1.34% to +2.09%), inconclusive. On this machine the small CPU model still served more requests per second than Vulkan. For rollout collection at this model size, start with CPU.

[Runtime usage and API](../crates/ferroflow-runtime/README.md) · [scheduler](../crates/ferroflow-runtime/src/batching.rs) · [benchmark](../crates/ferroflow-runtime/examples/continuous.rs)

## What was measured

Each simulated environment maintains one outstanding request and issues the next immediately after reading its result. Each environment submits eight jobs. Mixed traces contain two independently shuffled permutations of 4, 8, 16 and 32 steps per environment. Each mode sees the same per-environment sequences, weights, observations and explicit Gaussian initial noise. The generated conditions simulate arrivals without physics, environment stepping or learning. Scheduling changes the interleaving of those sequences across environments.

Both modes use the same FFIF Euler runner with a maximum of 16 active lanes. Static admission drains a wave before admitting another wave. Both modes compact finished rows and skip their remaining evaluations. Continuous admission reuses vacancies at the next step. At 256 environments both evaluated 30,720 model rows. The number of batched model calls fell from 4,080 to 1,928. This saves GPU dispatch and synchronization overhead. The Vulkan implementation transfers packed inputs to the GPU and reads predictions back each tick. This comparison isolates admission policy on that runner. It does not compare against a GPU-resident unrolled solver or an offline queue pre-sorted by length.

The W4-shaped network uses 64 observation features, 16 × 16 action chunks, two 64-wide SiLU layers, seeded weights and FP32. Seed 42. One warm-up pair per case, nine alternating pairs for mixed lengths and three for each fixed-length control. Timing covers submission through final result copy, including packing, forward computation, synchronization, queueing and refills. Model construction, fixture preparation, allocation of the engine and parity checks are outside the timer. The tables show medians of requests/s and per-run p99 submission-to-consumption latency in milliseconds. Gains use the median paired rate ratio, so they can differ from ratios of the displayed medians. The aggregate weights the five environment counts equally. The interval uses 10,000 paired resamples stratified by count and measures within-run variation.

## Mixed lengths (Vulkan numbers historical)

| Environments | Vulkan static req/s | Vulkan continuous req/s | Paired gain | Static p99 ms | Continuous p99 ms |
|---:|---:|---:|---:|---:|---:|
| 16 | 1,852 | 3,982 | +109.9% | 16.83 | 9.78 |
| 32 | 1,966 | 3,820 | +93.7% | 25.21 | 14.94 |
| 64 | 1,750 | 3,529 | +102.2% | 46.57 | 25.96 |
| 128 | 1,699 | 3,476 | +102.2% | 86.41 | 45.98 |
| 256 | 1,702 | 3,552 | +105.7% | 163.21 | 84.16 |

| Environments | CPU static req/s | CPU continuous req/s | Paired gain | Static p99 ms | Continuous p99 ms |
|---:|---:|---:|---:|---:|---:|
| 16 | 9,657 | 9,687 | +0.3% | 3.20 | 3.56 |
| 32 | 14,253 | 14,253 | −1.5% | 3.50 | 4.19 |
| 64 | 14,195 | 14,130 | +1.7% | 5.90 | 6.64 |
| 128 | 14,045 | 14,051 | +0.05% | 10.94 | 11.88 |
| 256 | 14,045 | 14,061 | −0.3% | 20.04 | 20.79 |

CPU p99 increased at all five sizes. At saturation the Vulkan p99 exceeded 20 ms from 64 environments onward. This is a throughput experiment. The W6 deadline gate and W7 learning gate remain unevaluated.

## Fixed-length controls (historical Vulkan)

When every lane finishes together there are no holes to refill. Paired changes on Vulkan were small or negative. With three pairs per cell, treat these as descriptive measurements.

| Environments | K=4 | K=8 | K=16 | K=32 |
|---:|---:|---:|---:|---:|
| 16 | +2.2% | −0.3% | −1.6% | +1.3% |
| 32 | +2.9% | +1.5% | −1.7% | +0.7% |
| 64 | +1.6% | +3.7% | +4.0% | +4.6% |
| 128 | +0.2% | +2.8% | +1.6% | +2.7% |
| 256 | −1.5% | +1.4% | −6.7% | −1.5% |

## Correctness and memory

Each backend completed 166,656 measured requests across both admission modes. Every terminal ID, step count, total row count and final action was checked against the original single-request CPU sampler. CPU was bit-identical. Maximum Vulkan absolute difference was 7.15e−7 against a 1e−4 limit. The optional deterministic DDIM rule has separate mixed-level CPU parity tests. Throughput figures apply to Euler flow only.

The [churn test](../crates/ferroflow-runtime/tests/continuous.rs) reused four slots over 100,000 accepted requests including cancellations. Every handle received one terminal event, numeric buffer capacity stayed constant, and all slots returned to the free list. Unread results occupy slots and produce backpressure. Separate tests cover failed model evaluation and retry, stale handles, invalid shapes and nonfinite rows. The numeric pool ranged from 57,872 bytes at 16 environments to 365,072 bytes at 256. Peak process RSS including the benchmark fixtures was 73,948 KiB on Vulkan and 11,548 KiB on CPU. Driver allocations are outside the pool. These are bounded stress runs, not a long-duration deployment soak.

## Reproduce (CPU on current main)

Historical hardware (PE-29): Linux x86_64, AMD Ryzen 7 PRO 7840U, single CPU thread, AMD Radeon 780M Graphics (RADV PHOENIX), Mesa 26.0.8-1ubuntu0.3, rustc 1.100.1. The Vulkan `--features gpu` runner was removed after PE-29; only the CPU continuous-batching benchmark is reproducible on current `main`:

```bash
cargo build --locked --release -p ferroflow-runtime --example continuous
run="artifacts/runs/pe29-$(date +%s)"
mkdir -p "$run"
/usr/bin/time -v target/release/examples/continuous > "$run/cpu.csv" 2> "$run/cpu.log"
cargo test --locked -p ferroflow-runtime --test continuous
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Local evidence is under `artifacts/runs/pe29-1797067362/` in `cpu.csv`, `vulkan.csv`, their time logs and `manifest.json`. A zero `fixed_steps` field denotes a mixed trace. The manifest contains source hashes, hardware, settings and summaries. Raw artifacts are gitignored. For rollback, choose `Admission::Static` or continue to use the unchanged `FlowInferencePolicy::sample_batch_in_place` and CLI.
