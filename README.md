# FerroFlow

FerroFlow is a Rust workspace for training reinforcement learning agents, fine-tuning flow policies, and measuring inference latency. The default CPU trainer uses the Rust standard library, with hand-written neural networks, backpropagation, and Adam. MuJoCo and GPU support are optional.

## PyTorch research frontend

Use [FerroFlow with a PyTorch policy](docs/pytorch.md) to train a flow, compare Euler and Heun sampling, or fine-tune with a flow-loss surrogate. Install the tensor frontend from this checkout without building Rust.

```bash
python -m pip install -e '.[torch]'
python python/examples/flow_bc.py
python python/examples/fpo.py
```

The examples train on synthetic action chunks. The optional [Rust replay example](python/examples/replay_rust.py) compares full trajectories using the same weights and externally supplied noise across both runtimes.

## Generative robotics API

[Start with the research guide](docs/generative-api.md) for Rust examples, Python installation, tensor layouts, equations, gradient conventions, and [CPU benchmark results](docs/generative-api.md#cpu-measurements). Supply exact latent noise, compare solvers on a frozen flow, or replan an action chunk while preserving committed commands.

```bash
cargo run --release -p gen-reference --example replan
cargo run --release -p gen-reference --example learning
python3 scripts/research_smoke.py
```

The learning example runs six small conditional bandit experiments. The optional Python wheel exposes CPU inference and low-dimensional dataset readers. The examples use synthetic inputs and require no robot or GPU.

## Train a policy with Burn

The optional [Burn training layer](crates/gen-burn/README.md) supports differentiable flow, diffusion and policy objectives. Train on CPU, WGPU or CUDA, then export an FFIF snapshot for native rollout collection. The smoke example uses explicit noise and a synthetic training batch.

```bash
cargo run --locked -p gen-burn --features cpu --example burn_lab -- cpu bench /tmp/flow.ffif
```

## Serve mixed sampling budgets

The [continuous batching runtime](crates/ferroflow-runtime/README.md) accepts a different step count per environment and refills freed lanes every tick. Use `CpuRunner` or the optional Vulkan runner. See the [paired CPU and Radeon results](docs/continuous-batching.md) before choosing a backend.

```bash
cargo run --release -p ferroflow-runtime --example continuous
cargo run --release -p ferroflow-runtime --features gpu --example continuous -- --gpu
```

## Train your first policy

Run these commands from the repository root with Rust installed through rustup. The [toolchain file](rust-toolchain.toml) pins the compiler version.

```bash
cargo build --release --locked -p ferroflow
target/release/ferroflow --algo ppo --env pendulum --seed 1 \
  --vec-train --envs 8 --rollout 128 --steps 102400 --lr 0.0005
```

This trains PPO on eight Pendulum environments for 100 updates of 1,024 transitions each. Watch `ep_return`, the average return over the most recent 20 completed episodes. Higher is better. FerroFlow scales Pendulum costs by 0.1, so compare scores with runs using the same environment.

## Choose a trainer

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

Continuous-control trainers default to Pendulum. PPO, TD3, SAC, FPO, FPO++ and QF3 support `--vec-train`. Add `--par` to step the environments on worker threads. VRPI verifies snapshots on one environment.

## Fine-tune a flow policy

Train a starting policy with QF3, fine-tune it with VRPI, then evaluate the selected deployment on 32 fixed resets.

```bash
mkdir -p artifacts/runs/demo
target/release/ferroflow --algo qf3 --seed 1 --steps 8192 \
  --save artifacts/runs/demo/base.bin
target/release/ferroflow --algo vrpi --seed 1 --steps 24000 \
  --load artifacts/runs/demo/base.bin --save artifacts/runs/demo/deployed.bin
target/release/ferroflow --algo vrpi --eval-only \
  --load artifacts/runs/demo/deployed.bin
```

Without `--load`, VRPI first runs 8,192 additional QF3 steps. The [VRPI report](docs/vrpi.md) explains decoder selection, rollback, and the Pendulum tuning experiments.

## Check learning and performance

```bash
# Five training seeds per selected algorithm
python3 scripts/cpu_learning.py --algos dqn ppo --jobs 5

# CPU storage, batching, and advantage calculation
cargo xtask bench run --workload W0 --seed 42

# Standalone flow inference benchmark
cargo run --release -p ferroflow-runtime --bin ferroflow-serve -- --requests 10000 --k-steps 8
```

The learning harness uses only the Python standard library and launches the release binary. Omit `--algos` to run all eight trainers. Logs and manifests go under `artifacts/runs/`. See the [CPU learning report](docs/cpu-rl.md) for training scores and the [workload registry](benchmarks/workloads) for benchmark definitions.

The standalone runtime uses its own FFIF checkpoint format. QF3 and VRPI exchange FFVW flow checkpoints. These formats are separate.

## Optional backends

- Build with `cargo build --release -p ferroflow --features mujoco` for Hopper, HalfCheetah, Walker2d, and Ant. See the [build notes](rust/README.md#build-and-run) for the MuJoCo library paths.
- Build with `cargo build --release -p ferroflow --features gpu` for the wgpu backend. Use `--algo ppo --vec-train --backend gpu` on a supported device.

## Development

The [trainer crate](rust/src) includes the environments, replay buffer, and policy updates. [Generative policy code](rust/src/gen_policy.rs) provides library APIs for diffusion and flow behavior cloning and DPPO. The [inference runtime](crates/ferroflow-runtime) and [benchmark tooling](xtask) are separate workspace packages.

See [Contributing](CONTRIBUTING.md) for local checks and [Status](STATUS.md) for measured results and open work.

[MIT license](LICENSE)
