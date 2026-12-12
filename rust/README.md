# ferroflow

High-performance training and inference for reinforcement learning agents in Rust.

Status: version 0.0.1 under active development.
Default build is **100% `std`-only** (zero external dependencies) with optional features for MuJoCo (`--features mujoco`) and hardware-agnostic GPU compute (`--features gpu`, powered by `wgpu` on AMD Vulkan, NVIDIA Vulkan, Apple Metal, and DX12).

Sub-crates (namespace reservations): `ferroflow-core`, `ferroflow-envs`, `ferroflow-algos`, `ferroflow-runtime`.

## Layout

- `src/env.rs` - SplitMix64-seeded xorshift64* RNG, `Env` trait (`step` + `step_ex` terminated/truncated), analytic `Pendulum` (`[cos, sin, omega/8]`) and `CartPole`.
- `src/hopper.rs` - MuJoCo `Hopper` and `HalfCheetah` via `mujoco-rs` (`--features mujoco`).
- `src/vec_env.rs` - vectorized env wrapper (`VecEnv`) with autoreset and lazy persistent worker thread pool (`VecEnvPool`) for `--par`.
- `src/mlp.rs` - hand-written MLP (`Tanh` / `ReLU` / `SiLU`), 8-wide SIMD dot products, 4-row blocked matmul, Padé `[7/6]` `fast_tanh`, stack-buffered `forward_eval`, Adam.
- `src/backend.rs` - `PolicyBackend` trait decoupling PPO from the NN/optimizer implementation, plus `StdBackend`.
- `src/gpu_backend.rs` - hardware-agnostic `WgpuBackend` (`--features gpu`, WGSL compute shaders for AMD/NVIDIA/Apple GPUs).
- `src/replay.rs` - flat ring-buffer `ReplayBuffer` for off-policy algorithms.
- `src/checkpoint.rs` - binary checkpoint save/load (weights, Adam moments, `adam_t`).
- `src/ppo.rs` - PPO (single-env & `VecEnv`, truncation bootstrapping, running return norm, `target_kl` early stopping, generic over `PolicyBackend`).
- `src/dqn.rs` - DQN (discrete control, CartPole).
- `src/td3.rs` - TD3 (twin Q critics, target policy smoothing, delayed actor updates).
- `src/sac.rs` - SAC (squashed Gaussian actor with analytic tanh-Jacobian backprop, twin soft Q critics, autotuned alpha).
- `src/vrpi.rs` - [VRPI](../docs/vrpi.md) fine-tuning, decoder selection and verified deployment.
- `src/qf3.rs` - QF3 with a flow actor, filtered Q-gradients and TD3 replay and critics.
- `src/fpo.rs` - FPO & FPO++ (SiLU `VelocityNet`, Euler sampler, Beta flow-time sampling, CFM Huber/MSE loss, PPO/SPO/ASPO surrogates, `run` & `run_vec`).
- `src/main.rs` - CLI (`--algo ppo|dqn|td3|sac|qf3|vrpi|fpo|fpo++`, `--env pendulum|hopper|halfcheetah`, `--backend cpu|gpu`, `--vec-train`, `--par`, `--bench`, `--vec-bench`, `--vec-bench-par`, `--gpu-bench`, `--bench-suite`, `--save`, `--load`).

## CPU learning screen

From the workspace root, run the following commands. The screen uses the Rust trainers and a standard-library Python harness for logging and checking results.

```bash
cargo build --release --locked -p ferroflow
target/release/ferroflow --algo qf3 --env pendulum --steps 20480 --seed 1
target/release/ferroflow --algo vrpi --env pendulum --steps 24000 --seed 1
python3 scripts/cpu_learning.py --jobs 5
```

## Build and Run

```bash
export PATH="$HOME/.cargo/bin:$PATH"

# Zero-dep CPU build (uses rust/.cargo/config.toml -C target-cpu=native)
(cd rust && cargo test --release && cargo build --release)

# Full build with MuJoCo + hardware-agnostic wgpu GPU backend
export MUJOCO_DOWNLOAD_DIR="$PWD/.mujoco-dl"
export LD_LIBRARY_PATH="$PWD/.mujoco-dl/mujoco-3.17.0/lib"
(cd rust && cargo test --release --features "mujoco,gpu" && cargo build --release --features "mujoco,gpu")

# Examples
./target/release/ferroflow --algo ppo --env pendulum --vec-train --envs 8 --rollout 128 --steps 512000 --lr 0.0005
./target/release/ferroflow --algo dqn --steps 50000
./target/release/ferroflow --algo td3 --env pendulum --steps 50000
./target/release/ferroflow --algo sac --env pendulum --steps 50000
./target/release/ferroflow --algo fpo++ --env halfcheetah --vec-train --par --envs 8 --rollout 128 --steps 16384
./target/release/ferroflow --vec-train --backend gpu --envs 64 --rollout 32 --steps 16384
./target/release/ferroflow --gpu-bench
./target/release/ferroflow --bench-suite --env pendulum --steps 16384 --seeds 3
```

## Measured Results (AMD Ryzen 7 PRO 7840U Zen 4 AVX-512 + Radeon 780M Vulkan)

### Single-Env & Vectorized CPU Throughput
- **Single-env Pendulum loop (`--bench 100000`):** `1,087,064 steps/s` (`0.0009 ms/step`, **11.2×** over pre-SIMD `97k steps/s`).
- **Persistent `VecEnvPool` (`--vec-bench-par`, 8 envs):**
  - Pendulum: `577,822 env-steps/s` (**14.2×** over spawn-per-step `40.6k`).
  - Hopper: `56,770 env-steps/s` (**2.6×** over spawn-per-step, **3.0×** over sequential `18.8k`).
  - HalfCheetah: `134,627 env-steps/s` (`0.0594 ms/batch-step`).
- Previous learning scores are invalid because the old RNG cycled after eight draws. See the [CPU learning report](../docs/cpu-rl.md) for current results and reproduction.
- **Multi-algorithm `--bench-suite` (Pendulum, 8192 steps, 1 seed):**
  - `ppo`: `42,391 steps/s` | `fpo++`: `8,171 steps/s` | `fpo`: `6,147 steps/s` | `td3`: `1,869 steps/s` | `sac`: `1,282 steps/s`.

### Hardware-Agnostic GPU Backend (`--gpu-bench`, MLP `11-64-64-3`)
Measured on **AMD Radeon 780M Graphics (RADV PHOENIX, Vulkan)** vs Zen 4 AVX-512 CPU (`StdBackend`):

| Batch | GPU fwd (rows/s) | GPU (ms) | AVX-512 CPU fwd (rows/s) | CPU (ms) | GPU / CPU |
|---:|---:|---:|---:|---:|---:|
| 64 | 676,217 | 0.0946 | 2,493,772 | 0.0257 | 0.27× |
| 512 | 3,668,222 | 0.1396 | 2,511,858 | 0.2038 | **1.46×** |
| 2048 | 4,301,114 | 0.4762 | 1,699,190 | 1.2053 | **2.53×** |
| 8192 | **6,174,442** | 1.3268 | 1,540,763 | 5.3168 | **4.01×** |

End-to-end PPO with `--backend gpu --envs 64 --rollout 32 --steps 16384`: `0.7s` (`~23,400 steps/s`).

## Tests

22 tests pass with default features (`0.04s`), 24 with `--features mujoco` (`0.05s`), and 25 with `--features "mujoco,gpu"` (`0.14s`), covering RNG determinism, Pendulum/CartPole/Hopper/HalfCheetah dynamics, Tanh/ReLU/SiLU finite-difference gradients, checkpoint round-trip & corruption handling, `VecEnvPool` determinism, GPU-vs-CPU forward numerical parity (`< 1e-4`), and smoke tests for PPO, DQN, TD3, SAC, FPO, and FPO++.
