# GPU-resident Vulkan flow sampling

PE-30 · EXP-022 · W4-shaped inference · baseline `5d68db5c06deef11e84959c8e8ce43e144b9393b`

[Runtime usage](../crates/ferroflow-runtime/README.md#gpu-resident-euler-sampling) · [Runner](../crates/ferroflow-runtime/src/batching/resident.rs) · [Shader](../crates/ferroflow-runtime/src/batching/resident.wgsl)

## Results

**Accept as an opt-in path.** Both modes exceeded the 15% throughput target against continuous Vulkan. For closed-loop rollouts, advance to the next completion. For latency-sensitive admission and cancellation, choose a one-step limit. The first run of the multi-step comparison measured +200.82% (`artifacts/runs/pe30-1797068020`). The tables use a fresh run of both comparisons after adding the one-step benchmark option.

Across both comparisons all 333,312 measured requests returned the expected ID and step count. Maximum absolute error against the serial CPU sampler was 7.15e−7 with a 1e−4 limit. Peak process RSS including both runners and benchmark fixtures was 75,996 KiB. The nine runtime tests include hardware cancellation and slot reuse over 64 cycles. The six CPU scheduler tests also passed under AddressSanitizer. The shared workspace passed formatting, both Clippy commands and 76 tests including one unrelated work-in-progress test.

### Advance to the next completion

Geometric mean mixed throughput gain **+192.33%** (95% CI +186.78% to +197.73%). Each row shows median requests/s and median per-run p99 latency in milliseconds. Gains use paired ratios.

| Envs | Prior req/s | Resident req/s | Gain | Prior p99 | Resident p99 |
|---:|---:|---:|---:|---:|---:|
| 16 | 3,564 | 10,340 | +186.4% | 10.49 | 3.67 |
| 32 | 3,574 | 9,877 | +179.2% | 16.40 | 5.73 |
| 64 | 3,675 | 10,692 | +188.2% | 24.78 | 8.55 |
| 128 | 3,949 | 11,511 | +199.3% | 40.35 | 14.26 |
| 256 | 3,775 | 11,673 | +209.4% | 79.32 | 25.70 |

Fixed-length controls (K = 4, 8, 16, 32) ranged from +126.2% to +661.6% across 20 cells.

### Allow cancellation after every step

Geometric mean mixed throughput gain **+20.50%** (95% CI +19.08% to +22.67%). Each row shows median requests/s and median per-run p99 latency in milliseconds. Gains use paired ratios.

| Envs | Prior req/s | Resident req/s | Gain | Prior p99 | Resident p99 |
|---:|---:|---:|---:|---:|---:|
| 16 | 3,195 | 3,962 | +23.6% | 11.43 | 9.17 |
| 32 | 3,260 | 4,058 | +24.9% | 17.75 | 13.99 |
| 64 | 3,443 | 4,105 | +20.1% | 27.22 | 22.06 |
| 128 | 3,520 | 4,178 | +17.6% | 45.84 | 39.07 |
| 256 | 3,874 | 4,665 | +16.7% | 79.10 | 62.18 |

Fixed-length controls (K = 4, 8, 16, 32) ranged from +6.9% to +23.1% across 20 cells.

## What changed

The baseline sends a packed model input, launches three layer dispatches, reads the prediction and integrates on the CPU every step. The candidate assigns a 64-thread workgroup to each active request. Input-major weights allow adjacent lanes to read contiguous outputs. Workgroup memory holds the conditioned input and hidden activations. The shader computes time features and integrates Euler updates. A scheduler slot identifies the same device storage across all dispatches until that request retires. Newly admitted requests overwrite both noise and observation. The host gathers only finished actions into one mapped readback per completion group.

At 256 environments, both runners evaluate 30,720 rows for 2,048 mixed requests. Advancing to the next completion cuts host submissions from 1,928 to 477. A one-step caller still waits for each submission, with no readback on intermediate steps. The logical action readback drops from 30 MiB of predictions to 2 MiB of final actions with either resident mode. Device buffers hold 327,680 bytes of slot state at capacity 256, 256 bytes of descriptors and 16,384 bytes of readback scratch, plus model weights and biases. The host numeric pool scales from 57,872 to 365,072 bytes. These counts exclude driver allocations.

## Measurement and limitations

Both arms use continuous admission with 16 active requests, identical FFIF weights, explicit Gaussian noise and per-environment job sequences. The [PE-29 protocol](continuous-batching.md#what-was-measured) applies, including nine alternating mixed pairs, three per fixed K, one warm-up pair, and 10,000 paired bootstrap samples. Seed 42, FP32, observation width 64, chunk 16 × 16, hidden widths 64 and 64. The timer includes submission, GPU waits, result copy and resubmission. CSV ticks count host advances. Each comparison has its own paired baseline. Confidence intervals measure variation within that run.

The benchmark uses simulated arrivals. It excludes robot physics, training, model compilation and engine creation. No W6 deadline or W7 learning claim. For real-time systems, measure latency on the actual policy, step distribution and hardware. The fused path requires two hidden layers, a Vulkan hardware adapter and sufficient workgroup storage. DDIM and custom rules remain available through the existing per-tick runner. For rollback select `VulkanRunner` and `InferenceEngine::tick` or return to the baseline SHA. The CPU default is unchanged.

## Reproduce

AMD Ryzen 7 PRO 7840U, Radeon 780M Graphics (RADV PHOENIX), Mesa 26.0.8-1ubuntu0.3, Linux x86_64, rustc 1.100.1. Raw paired rows, time logs, source hashes and configuration are local under `artifacts/runs/pe30-1797068108/`.

```bash
cargo build --locked --offline --release -p ferroflow-runtime --features gpu --example continuous
run="artifacts/runs/pe30-$(date +%s)"
mkdir -p "$run"
/usr/bin/time -v target/release/examples/continuous --resident > "$run/resident.csv" 2> "$run/resident.log"
/usr/bin/time -v target/release/examples/continuous --resident-step > "$run/resident_step.csv" 2> "$run/resident_step.log"
python3 scripts/continuous_report.py "$run"
cargo test --locked -p ferroflow-runtime --all-features --test continuous -- --include-ignored
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p ferroflow-runtime --all-features --all-targets -- -D warnings
cargo test --workspace
```
