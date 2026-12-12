# FerroFlow `PE-26` External Baseline & Release Benchmark Report

**Date:** 2026-12-12  
**Commit:** `1bfcefb` (Rust `1.100.1`, release LTO + `-C target-cpu=native`)  
**Hardware Fingerprint:** `linux-x86_64-16t-vulkan` — AMD Ryzen 7 PRO 7840U (16 threads, Zen 4 AVX-512) + AMD Radeon 780M (RADV PHOENIX, Vulkan)  
**External Baseline:** Python `3.12.14` + PyTorch `2.15.0+cpu` (both `1` thread matched to single-threaded Rust and default `16` threads)

## 1. Apples-to-Apples CPU Comparison (FP32, Identical Shapes & Budgets)

| Workload | FerroFlow Rust (1T, `std`-only) | PyTorch 2.15 (1T MKL) | PyTorch 2.15 (16T default) | Rust vs PyTorch (1T / 16T) |
|---|---:|---:|---:|---:|
| **`W2` PPO Update** (`17-64-64-6` + `17-64-64-1`, Tanh, Adam, `mb=256`) | `226,668 /s` (`cold 1.18ms`) | `337,109 /s` (`cold 2.61ms`) | `64,592 /s` (`cold 193.3ms`) | `0.67×` / **`3.51×`** |
| **`W3` Gen BC Update** (`328-256-256-256`, SiLU, Adam, `B=128`) | `21,000 /s` (`cold 7.28ms`) | `62,938 /s` (`cold 4.54ms`) | `101,648 /s` (`cold 41.3ms`) | `0.33×` / `0.21×` |
| **`W4` Flow Sampling** (`B=8, K=8`, `width=64`, SiLU ODE) | **`79,891 /s`** (`cold 0.28ms`) | `39,762 /s` (`cold 0.43ms`) | `5,861 /s` (`cold 1.33ms`) | **`2.01×`** / **`13.63×`** |
| **`W6` Serve (`B=1, K=8`)** `p50` / `p99` / `worst` | **`0.034 / 0.047 / 0.336 ms`** (`cold 0.15ms`) | `0.147 / 0.253 / 1.431 ms` (`cold 0.23ms`) | `0.149 / 0.280 / 1.244 ms` (`cold 0.60ms`) | **`4.3×` p50 / `5.4×` p99** |
| **Peak CPU RSS (`W6` / `W4`)** | **`3.4 MB`** | ~300 MB (Python+Torch runtime) | ~300 MB | **~88× smaller** |

## 2. Portable GPU Forward Crossover (`WgpuBackend`, AMD Radeon 780M Vulkan)

| Batch (`11-64-64-3`, FP32) | Radeon 780M GPU fwd | AVX-512 CPU fwd | GPU / CPU |
|---:|---:|---:|---:|
| 64 | `676,217 /s` (`0.095ms`) | `2,493,772 /s` (`0.026ms`) | `0.27×` |
| 512 | `3,668,222 /s` (`0.140ms`) | `2,511,858 /s` (`0.204ms`) | **`1.46×`** |
| 2048 | `4,301,114 /s` (`0.476ms`) | `1,699,190 /s` (`1.205ms`) | **`2.53×`** |
| 8192 | **`6,174,442 /s`** (`1.327ms`) | `1,540,763 /s` (`5.317ms`) | **`4.01×`** |

## 3. `ROADMAP.md` §1 Goals — Met vs Unmet (Honest Assessment)

- **Met:**
  - **MuJoCo parallel rollout scaling (`W1`, `EXP-003`):** `3.02×` Hopper (`18.8k → 56.8k env-steps/s`), `134.6k` HalfCheetah (`≥1.5×` goal met).
  - **Generative update scratch reuse (`W3`, `EXP-006`):** `+25.72%` (`95% CI: [+22.16%, +29.47%]`, `≥10%` goal met).
  - **Standalone `B=1` 20 Hz serving (`W6`, `EXP-009`/`EXP-011`):** `p50=0.034ms`, `p99=0.047ms` (`≤20ms` goal met by ~425×), `0/10,000` misses (`≤0.1%` met), `0` hot-loop heap allocations.
  - **Small-batch flow ODE sampling (`W4`):** `2.01×` faster than 1T PyTorch, `13.63×` faster than default 16T PyTorch.
- **Unmet / Pending:**
  - **Large-GEMM CPU training (`W3`, `256×256`, `B=128`):** PyTorch's MKL/oneDNN multi-threaded GEMM (`101.6k chunks/s`) beats our single-threaded pure-`std` Rust loop (`21.0k chunks/s`) by `4.8×`. Closing this gap requires either GPU training (`dzung271828/ferroflow-gate-c-rtx-pro-6000` queued on RTX PRO 6000 / WGSL backward shaders) or a Rust BLAS/GEMM backend (`faer`).
  - **60-minute soak (`PE-25`) & ≥10-seed learning curves:** Only 3s soak smoke (`81.5k` decisions, 0 NaNs) and 3-seed Pendulum runs have been executed so far.

## 4. Exact Reproduce Commands

```bash
# PyTorch baseline (16T and 1T)
python3 scripts/bench_pe26_compare.py  # requires PyTorch

# FerroFlow Rust workloads + standalone server
cargo run --release --package xtask -- bench run --workload W2 --seed 42 --reps 5
cargo run --release --package xtask -- bench run --workload W3 --seed 42 --reps 5
cargo run --release --package xtask -- bench run --workload W4 --seed 42 --reps 5
cargo run --release --bin ferroflow-serve -- --requests 10000 --k-steps 8
```
