# Burn training and export measurements

PE-31 · EXP-023 · base `2ddd113f81010bd36765e86a203b540094cc60fe` · [API and quick start](../crates/gen-burn/README.md)

**CPU and Radeon parity passed.** Use Flex first for this particular 64-wide model and small batches. Choose the WGPU autotuning feature when running enough updates to absorb kernel selection. Use FFIF export for the existing native deployment paths. The [resident Vulkan test](../crates/gen-burn/tests/training.rs) updates a model with Adam, transfers its weights into the GPU-resident sampler and checks mixed 4, 8 and 5-step requests against Burn.

## Numerical checks

The primary gate compares 12 FP32 arrays to an independent [PyTorch reference](../scripts/burn_parity.py), including gradients with respect to both the prediction and the target of a composite objective. The fixture checks paths, VP noising, clean reconstruction, masked weighted and per-row MSE, transition and joint densities, importance and FPO surrogate ratios, and PPO clipping. Separate Rust tests isolate masking, detached targets and old policies, VP conversions, action gradients, training and malformed checkpoints.

| Metric | Burn Flex | Burn WGPU |
|---|---:|---:|
| Max absolute error vs PyTorch | 1.19e−7 | 2.38e−7 |
| Acceptance threshold | 1e−5 | 1e−4 |
| Initial fixed-noise sampler and scheduler vs FFIF | 4.47e−8 | 4.47e−8 |
| Eight-step trained export vs FFIF | 1.34e−7 | 1.19e−7 |
| MSE before Adam | 0.33378825 | 0.33378828 |
| MSE after 20 updates | 0.21058147 | 0.21058123 |

This is a deterministic overfit check on a single synthetic batch with noise equal to the negative of the clean actions. It provides evidence of gradient flow and parameter updates. Generalization, robot performance, W6 deadlines and W7 learning were outside this experiment.

## Throughput

W3/W4-shaped smoke measurements use two 64-wide SiLU layers, 64 observation features, a 16 × 16 action chunk, FP32 and seed 42. W3 uses batch 32, Adam at 0.001, five warm-up updates and three timed blocks of five updates. W4 uses batch 16, explicit fixed inputs, one warm-up trajectory per K and three timed blocks of five trajectories. The timer includes a device synchronization per block. Observations and inputs are already on device. There is no queueing or per-request host transfer. Avoid comparing these rates directly to [PE-30 closed-loop results](resident-vulkan.md).

| Metric | Flex | WGPU | WGPU autotune | Paired WGPU gain (95% interval) |
|---|---:|---:|---:|---:|
| Flow updates/s | 2,021 | 447 | 748 | +56.6% (+7.8 to +84.5%) |
| Chunks/s at K=4 | 96,654 | 4,333 | 9,878 | +126.2% (+111.4 to +136.2%) |
| K=8 | 48,098 | 3,912 | 5,457 | +42.6% (+34.2 to +75.4%) |
| K=16 | 24,299 | 2,764 | 3,680 | +30.3% (+27.2 to +87.4%) |
| K=32 | 12,109 | 1,303 | 1,809 | +39.7% (+24.2 to +42.7%) |

Flex reports one process median. The WGPU columns report medians of five process medians per arm. Gains use median paired ratios with alternating run order and 10,000 bootstrap resamples of pairs, seed 42. Five pairs give limited precision. All ten processes passed the same numerical gates. Separate startup-inclusive invocations took 1.18 s without tuning and 17.15 s with tuning, peaking at 126,128 and 194,448 KiB RSS respectively. These include compilation of device programs, all checks and checkpoint export. CPU peak was 14,672 KiB.

A separate CubeCL profile assigned 90.8% of summed baseline kernel duration to MatmulEntry. Profiling changes synchronization and includes initial fixtures. These timings do not partition end-to-end wall time. The optional `autotune` feature uses Burn's existing kernel selection. No custom backward kernel or changes to the default trainer are required.

## Reproduce

Linux x86_64, Ryzen 7 PRO 7840U, Radeon 780M integrated adapter zero, RADV PHOENIX Mesa 26.0.8-1ubuntu0.3, rustc 1.100.1, PyTorch 2.15.0+cpu. Workspace lockfile with Burn 0.22.0, Burn components 0.22.1 and CubeCL 0.11.4. Run from the repository root using a Python environment with PyTorch. The first Cargo build needs access to crates.io.

```bash
run="artifacts/runs/pe31-$(date +%s)"
mkdir -p "$run/pairs" "$run/tuned"
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
cargo build --release --locked -j 8 -p gen-burn --features cpu,wgpu --example burn_lab
cp target/release/examples/burn_lab "$run/baseline"
/usr/bin/time -v "$run/baseline" cpu bench "$run/cpu.ffif" > "$run/cpu.txt" 2> "$run/cpu.log"
/usr/bin/time -v "$run/baseline" integrated bench "$run/wgpu.ffif" > "$run/wgpu.txt" 2> "$run/wgpu.log"
CUBECL_DEBUG_LOG="$run/cubecl.log" CUBECL_DEBUG_OPTION=profile-medium "$run/baseline" integrated bench > "$run/profile.txt"
cargo build --release --locked -j 8 -p gen-burn --features cpu,wgpu,autotune --example burn_lab
cp target/release/examples/burn_lab "$run/autotune"
/usr/bin/time -v "$run/autotune" integrated bench "$run/tuned/wgpu.ffif" > "$run/tuned/wgpu.txt" 2> "$run/tuned/wgpu.log"
for i in 1 2 3 4 5; do
    modes="baseline autotune"
    if [ $((i%2)) -eq 0 ]; then modes="autotune baseline"; fi
    for mode in $modes; do
        "$run/$mode" integrated bench > "$run/pairs/$mode-$i.txt" 2> "$run/pairs/$mode-$i.log" || exit 1
    done
done
python scripts/burn_report.py "$run"
python scripts/burn_report.py "$run/tuned"
cargo test --locked -p gen-burn --features cpu
cargo test --locked -p gen-burn --features cpu,resident --test training -- --include-ignored
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --locked -p gen-burn --features cpu,wgpu,autotune,resident --all-targets -- -D warnings
cargo test --workspace
```

Raw logs, fixture arrays, profiles, checkpoint hashes and manifests are local in `artifacts/runs/pe31-1797069121/`. For rollback, disable the optional features and use the original CPU or Vulkan runtime. The existing training CLI and scheduler are unchanged.

## CUDA

The [private Kaggle benchmark](https://www.kaggle.com/code/dzung271828/ferroflow-burn-resident-lab/versions/1) requests an RTX PRO 6000. CUDA validation is blocked pending GPU allocation. No CUDA measurement is included. The submitted version predates the extra post-training snapshot check. It includes the initial FFIF sampler and gradient checks. The [bundle generator](../scripts/burn_kaggle.py) stages an offline workspace with the attached vendor tree's Burn 0.22 patch version and saves its resolved Cargo.lock. It accepts either flat or nested Kaggle mounts for the LLVM cache. Running `python scripts/burn_kaggle.py /tmp/ferroflow-cuda-bundle` only writes local files. Review the account, private input attachments and GPU quota before submitting.
