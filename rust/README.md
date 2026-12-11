# rust-generative-rl

Phase 1 prototype: PPO for continuous control in pure Rust (std only, zero dependencies).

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
./rust/target/release/rust-generative-rl --steps 204800 --seed 1
./rust/target/release/rust-generative-rl --bench 50000
```

## Measured results (this machine, CPU, 2026-12-11)

- Single-env loop: 196,886 steps/s (0.0051 ms/step).
- Python gymnasium plus torch loop, same machine: 29,299 steps/s (0.0341 ms/step).
- Ratio: 6.7x on equal hardware.
- Kaggle GPU python loop measured 0.140 ms/step. Cross-device ratio is indicative only.

Learning (reward scaled by 0.1, 200 steps per episode):

- Seed 1, 200k steps: episodic return -113.9. Seed 1, 1M steps: -85.6.
- Seed 2, 200k steps: -70.7.
- Random policy: about -140. Solved threshold is about -20.
- Variants tested and worse: lr 0.001, gamma 0.99, rollout 512, epochs 4.

Tests: RNG determinism, Pendulum dynamics, GAE hand case, finite-difference gradient check. 6 tests pass.

## Known limits

- PPO learns but does not solve Pendulum in 1M steps on seed 1. Seed variance is high.
- CPU backend only. GPU backends (Burn wgpu, candle, custom CUDA kernels) are Phase 2.
- No MuJoCo env yet. Hopper support is Phase 2 work.
- No checkpoint save or load yet.
