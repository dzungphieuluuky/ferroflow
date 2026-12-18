# FerroFlow

FerroFlow is a pure-Rust workspace for training reinforcement learning agents, fine-tuning generative flow policies, and serving low-latency action chunks across CPU and GPU backends (AMD Radeon via WGPU/Vulkan, NVIDIA CUDA, and portable CPU via [Burn](https://burn.dev)).

## Learning health

See the [multi-algorithm health and CPU speed audit](docs/pe53-health.md) for per-seed returns, training budgets and paired timings.

Run the [Burn FPO++ and PPO audit](docs/learning-health-pe39.md) before evaluating execution changes. It records held-out returns, optimizer diagnostics and time to a fixed return on analytic Pendulum.

Use the [Colab CPU procedure](docs/learning-health-pe39.md#colab-cpu-reproduction) to train remotely with the Rust release executable.
See the [PPO comparison](docs/ppo-parity-pe40.md) for the pinned LeanRL, CleanRL and Stable-Baselines3 implementations and the Rust return check.

## Train with Burn (CPU / AMD Radeon / NVIDIA CUDA)

`crates/gen-burn` provides differentiable flow, diffusion, and policy objectives on Burn 0.22 with runtime device dispatch and FFIF export for native rollout collection. See [crates/gen-burn/README.md](crates/gen-burn/README.md).

```bash
# Portable CPU (Burn Flex)
cargo test --locked -p gen-burn --features cpu
cargo run --locked -p gen-burn --features cpu --example burn_lab -- cpu bench /tmp/flow.ffif

# Hardware-agnostic GPU via WGPU (AMD Radeon, NVIDIA, Apple Metal, DX12)
cargo run --locked -p gen-burn --features wgpu --example burn_lab -- wgpu bench /tmp/flow.ffif

# AMD Radeon (Vulkan or ROCm)
cargo run --locked -p gen-burn --features vulkan --example burn_lab -- vulkan bench /tmp/flow.ffif
cargo run --locked -p gen-burn --features rocm --example burn_lab -- rocm bench /tmp/flow.ffif

# NVIDIA CUDA
cargo run --locked -p gen-burn --features cuda --example burn_lab -- cuda bench /tmp/flow.ffif
```

## Generative robotics API

[Start with the research guide](docs/generative-api.md) for Rust examples, tensor layouts, equations, and gradient conventions. Supply exact latent noise, compare solvers on a frozen flow, or replan an action chunk while preserving committed commands.

```bash
cargo run --release -p gen-reference --example replan
cargo run --release -p gen-reference --example learning
```

## Serve mixed sampling budgets

The [continuous batching runtime](crates/ferroflow-runtime/README.md) accepts a different step count per environment and refills freed lanes every tick, using `CpuRunner` or `gen_burn::BurnRunner` on any Burn backend. See [docs/continuous-batching.md](docs/continuous-batching.md).

```bash
cargo run --release -p ferroflow-runtime --example continuous
```

## Train a reinforcement learning policy

Run these commands from the repository root with Rust installed through rustup. The [toolchain file](rust-toolchain.toml) pins the compiler version.

```bash
cargo build --release --locked -p ferroflow
target/release/ferroflow --algo ppo --env pendulum --seed 1 \
  --vec-train --envs 8 --rollout 128 --steps 102400 --lr 0.0005
```

### Built-in trainers

| CLI option | Use case | Implementation |
|---|---|---|
| `--algo dqn` | Discrete actions on built-in CartPole | [Deep Q-network](rust/src/dqn.rs) |
| `--algo ppo` | On-policy continuous control with a Gaussian actor | [PPO](rust/src/ppo.rs) |
| `--algo td3` | Off-policy control with a deterministic actor and twin critics | [TD3](rust/src/td3.rs) |
| `--algo sac` | Off-policy control with a stochastic actor and learned entropy temperature | [SAC](rust/src/sac.rs) |
| `--algo fpo` | On-policy flow training with one ratio per action | [FPO](rust/src/fpo.rs) |
| `--algo fpo++` | Flow training with per-sample ratios and asymmetric clipping | [FPO++](rust/src/fpo.rs) |
| `--algo qf3` | Learn a flow from replay with filtered critic gradients | [QF3](rust/src/qf3.rs) |
| `--algo vrpi` | Fine-tune a flow and select deployments using rollout returns | [VRPI](rust/src/vrpi.rs) |

## Benchmarks and checks

```bash
# Workspace formatting, lint, and tests
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# CPU storage, batching, and advantage calculation
cargo xtask bench run --workload W0 --seed 42

# Standalone flow inference benchmark
cargo run --release -p ferroflow-runtime --bin ferroflow-serve -- --requests 10000 --k-steps 8
```

The serving benchmark measures back-to-back sampler calls. It uses fixed K by default. For a single lane, `--adaptive --deadline-us 40 --k-steps 8` selects K=4 using the 10 μs step estimate for cold start, warm-up and timed requests. This estimate does not guarantee a deadline.

The [Kaggle CPU notebook](benchmarks/kaggle_cpu_rust_vs_python.ipynb) checks transition and optimizer budgets before comparing Rust and Stable-Baselines3 throughput.

## Optional features

- `ferroflow` with `--features mujoco` enables Hopper, HalfCheetah, Walker2d, and Ant (see [rust/README.md](rust/README.md#build-and-run)).
- `gen-burn` exposes Burn backends via `--features cpu`, `wgpu`, `vulkan`, `rocm`, `cuda`, `metal`, and `autotune`.

See [Contributing](CONTRIBUTING.md) for local checks and [Status](STATUS.md) for measured results.

[MIT license](LICENSE)
