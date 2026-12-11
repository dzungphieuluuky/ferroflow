# ferroflow

High-performance training and inference for reinforcement learning agents in Rust.

Status: version 0.0.1 namespace reservation release. Under active development.
Current contents: analytic Pendulum env, hand-written MLP with manual backprop,
and a PPO trainer. GPU backends and MuJoCo environments arrive in later phases.

Sub-crates (namespace reservations): ferroflow-core, ferroflow-envs, ferroflow-algos, ferroflow-runtime.

## Layout

- `src/env.rs` - splitmix64 RNG, analytic Pendulum environment, observation normalization.
- `src/mlp.rs` - hand-written MLP, manual backprop, Adam. Actor output layer uses gain 0.01 init.
- `src/ppo.rs` - rollout storage, GAE, clipped surrogate, clipped value loss, bench mode.
- `src/checkpoint.rs` - binary checkpoint save/load (weights, Adam moments, adam_t).
- `src/vec_env.rs` - vectorized env wrapper: N envs stepped as one batch, autoreset on done.
- `src/main.rs` - CLI: `--steps`, `--seed`, `--lr`, `--gamma`, `--rollout`, `--epochs`, `--bench`, `--probe`, `--save`, `--load`.

## Build and run

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo test --release --manifest-path rust/Cargo.toml
cargo build --release --manifest-path rust/Cargo.toml
./rust/target/release/ferroflow --steps 204800 --seed 1
./rust/target/release/ferroflow --bench 50000
```

## Measured results (this machine, CPU)

- Single-env loop: 174k-197k steps/s (about 0.005 ms/step).
- Python gymnasium plus torch loop, same machine: 29,299 steps/s. Ratio: about 6x.
- Kaggle GPU python loop measured 0.140 ms/step. Cross-device ratio is indicative only.

Learning (reward scaled by 0.1, 200 steps per episode):

- Seed 1, 200k steps: episodic return -113.9. Seed 1, 1M steps: -85.6.
- Seed 2, 200k steps: -70.7.
- Random policy: about -140. Solved threshold is about -20.

Tests: RNG determinism, Pendulum dynamics, GAE hand case, finite-difference gradient check, checkpoint round-trip and corrupt-file errors, VecEnv shapes, determinism, autoreset, and bench smoke. 13 tests pass (default features), 14 with mujoco.

## Known limits

- PPO learns but does not solve Pendulum in 1M steps on seed 1. Seed variance is high.
- CPU only. GPU backend deferred after spike measurement (see GPU backend spike below).
- Checkpoint saves policy and Adam state only. Env state, RNG state, and the LR schedule restart on resume. adam_t is restored.

## Phase 2: Hopper via mujoco-rs (feature `mujoco`)

Build and run (MuJoCo library downloads on first build):

```bash
export PATH="$HOME/.cargo/bin:$PATH"
export MUJOCO_DOWNLOAD_DIR="$PWD/.mujoco-dl"
export LD_LIBRARY_PATH="$PWD/.mujoco-dl/mujoco-3.17.0/lib"
cargo test --release --features mujoco --manifest-path rust/Cargo.toml
cargo build --release --features mujoco --manifest-path rust/Cargo.toml
./rust/target/release/ferroflow --env hopper --bench 5000
./rust/target/release/ferroflow --env hopper --steps 204800 --seed 1
```

Measured: Hopper single-env loop 21,821 steps/s. Hopper smoke train runs end to end.
Default build (no features) needs no MuJoCo and no download directory.
## Checkpointing

Save at end of training. Resume with weights and Adam moments intact:

```bash
./rust/target/release/ferroflow --steps 204800 --seed 1 --save ckpt.bin
./rust/target/release/ferroflow --steps 204800 --seed 1 --load ckpt.bin
```

Format v1, little-endian, std-only (no serde). Contents: actor and critic weights and biases, per-layer Adam moments, log_std and its moments, act_bound, adam_t. Loaded dims must match the env obs and act dims. Corrupt or truncated files return an error instead of partial state.

## GPU backend spike (2026-12-11)

Question: replace hand loops with a framework backend (candle) now?
Scratch benchmark (not shipped): actor MLP shape 11-64-64-3, Hopper dims, std loops vs candle-core 0.11 CPU, release build, this machine (AMD Phoenix1 iGPU, no NVIDIA GPU, 16 threads).

| Batch | std rows/s | candle CPU rows/s | candle/std |
|---|---|---|---|
| 1 | 353,119 | 1,313 | 0.00 |
| 64 | 371,706 | 71,248 | 0.19 |
| 512 | 344,371 | 369,769 | 1.07 |
| 2048 | 313,421 | 770,590 | 2.46 |
| 8192 | 336,106 | 2,234,499 | 6.65 |

Decision: keep the std backend. Current PPO acts at batch 1 and updates at batch 64, where candle is 5 to 270 times slower. Candle wins only at batch 512 and up, which needs vectorized envs first. GPU path also blocked locally: candle GPU backends are CUDA and Metal; this machine has an AMD Vulkan iGPU only, so local GPU work means custom wgpu kernels.

Revisit after vectorized envs land (batch 2048 and up rollouts): candle CUDA on Kaggle, or a wgpu Vulkan spike. Regression after checkpointing: Pendulum 20480 steps return -145.4 (unchanged), single-env bench 181,886 steps/s.
## Vectorized envs (Phase 2 continued)

VecEnv steps N envs as one batch (`reset_all`, `step_batch` with flat row-major obs and actions). Obs dims, act dims, and act bounds must match across envs. On done, the terminal reward is kept and the returned obs is the first obs of the auto-reset next episode.

Measured env-only stepping (zero actions, this machine): Pendulum 62M env-steps/s at 8 and at 64 envs (2M batch steps at 8 envs took 0.27s user time). Hopper 17,710 env-steps/s at 8 envs; the single-env loop with policy act measures 21,514 steps/s.

Reading: for Pendulum, env stepping is not the bottleneck. Policy forward and update dominate the single-env loop (171k steps/s with policy act vs 62M env-only). For Hopper, MuJoCo stepping dominates both paths. VecEnv stepping is sequential inside the batch today; it pays off once policy acts are batched at scale and envs run in parallel. PPO training still uses the single-env path. Regressions unchanged: Pendulum 20480 steps return -145.4, Hopper smoke train return 10.1.

CLI bench: `./rust/target/release/ferroflow --env hopper --vec-bench 2000 --envs 8`
