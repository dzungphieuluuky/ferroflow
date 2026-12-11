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
- `src/main.rs` - CLI: `--steps`, `--seed`, `--lr`, `--gamma`, `--rollout`, `--epochs`, `--bench`, `--probe`.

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

Tests: RNG determinism, Pendulum dynamics, GAE hand case, finite-difference gradient check. 6 tests pass.

## Known limits

- PPO learns but does not solve Pendulum in 1M steps on seed 1. Seed variance is high.
- CPU only. GPU backends are Phase 2 work.
- No checkpoint save or load yet.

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
