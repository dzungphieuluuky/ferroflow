# Learning health on analytic control

PE-39 covers the initial learning audit and a PPO minibatch diagnostic. The
reference workload is Pendulum with 200-step timeouts. Its reward is the
negative post-step cost scaled by 0.1. Results are specific to this
environment. The registered W7 HalfCheetah learning gate remains open.

## Protocol

[EXP-039 settings](../benchmarks/workloads/pe39.toml) describe the fixed
Rust example. The file records settings for review. To change a setting,
edit the example as well and use a new run directory. Screen with training
seeds 11–15. Confirm the same settings with 101–110, separate reset states
and a separate evaluation noise stream. Training, screening, tuning and
confirmation have disjoint RNG streams. Each evaluation replays 16 paired
episodes with stochastic actions from the initial policy and every 10,240
transitions through 102,400. Both algorithms receive the same initial
states. PPO sends its raw Gaussian sample to the torque-clipping environment.
FPO++ uses the unclipped latent for training and scales the clipped sample
by the torque bound for execution.

The progress gate requires finite updates and returns, positive median
within-seed gain, at least 80% improving and passing parity checks.
The quality diagnostic is the first evaluation mean at or above −50.
A miss is right-censored at 102,400 transitions. A hit does not require
sustained performance. Each seed summary gives the first crossing and
cumulative training seconds, equivalent to transitions divided by average
training throughput up to the crossing. The resolution is one evaluation
interval. The training timer includes synchronous health readbacks and
excludes evaluation and CSV logging. Wall time includes both. Jobs ran
concurrently under variable host load. Use these timings for diagnostics
only.

Both use Burn Flex FP32 for training with Adam, epsilon 1e-5, linearly
decayed learning rates and joint gradient norm clipping at 0.5.
FPO++ uses Burn rollout inference. PPO exports current weights for native
Gaussian sampling and value inference after each update. The same collector
handles timeouts and GAE. PPO normalizes discounted rewards. FPO++ uses raw
rewards. This comparison characterizes the configurations, including these
differences. It cannot isolate the effect of the objective.

## Five-seed screen

| Seed | FPO++ final | First hit, steps / training s | PPO final | PPO hit |
|---|---:|---:|---:|---|
| 11 | −88.06 | censored | −92.82 | censored |
| 12 | −49.68 | 102400 / 109.85 | −94.72 | censored |
| 13 | −53.34 | censored | −85.67 | censored |
| 14 | −45.67 | 92160 / 106.15 | −94.65 | censored |
| 15 | −35.13 | 92160 / 106.49 | −92.59 | censored |

Median held-out gain was +63.48 for FPO++ and +15.76 for PPO. All ten
runs improved. Median final training returns over the last 20 completed
episodes were −52.14 and −98.30. Seed 11 FPO++ regressed from −67.98
at 71,680 transitions to −88.06 at the end. This variation matters when
choosing a deployment checkpoint.

| Screen statistic | FPO++ | PPO |
|---|---:|---:|
| Updates checked | 8000 | 20000 |
| Mean actor / weighted critic loss | −0.00167 / 1.7910 | −0.00324 / 0.01020 |
| Max actor / critic gradient L2 before clipping | 10.317 / 33.509 | 1.567 / 2.253 |
| Max actor / critic parameter L2 before update | 20.123 / 20.964 | 13.799 / 12.946 |
| Mean fraction of ratios outside [0.8, 1.2] | 1.90% | 2.51% |
| Mean Gaussian entropy / approximate KL | unavailable | 1.2874 / 0.00230 |
| Nonfinite monitored values | 0 | 0 |

FPO++ uses grouped flow-loss ratios. Reporting them as action likelihood
ratios or interpreting the out-of-band fraction as the fraction of gradients
zeroed by ASPO would be misleading. Actor losses are surrogate objectives,
and critic targets differ in scale. The largest PPO minibatch KL was
0.01721. All seeds took all 4,000 updates, ruling out early KL stopping as
the explanation for weak PPO progress in this screen.

## Other algorithms

Five seeds per row. The native CLI rows compare the first printed and final
rolling training score. They are exploratory evidence and lack independent
evaluation and per-update gradient telemetry. Use the held-out rows for
their stated tasks only. Median changes are computed within seeds.

| Algorithm and task | Budget | Metric | Median early → final | Median change |
|---|---:|---|---:|---:|
| DQN CartPole | 51200 | training return | 18.0 → 381.2 | +343.8 |
| SAC Pendulum | 20480 | training return | −115.1 → −13.6 | +99.5 |
| TD3 Pendulum | 20480 | training return | −133.8 → −13.4 | +121.3 |
| FPO Pendulum | 102400 | training return | −128.2 → −17.3 | +107.9 |
| QF3 Pendulum | 20480 | training return | −125.2 → −57.3 | +65.1 |
| VRPI Pendulum | 8192 QF3 + 24000 | 32 held-out episodes | −120.469 → −78.086 | +42.383 |
| Flow BC | 128000 examples | nearest-mode MAE ↓ | 0.487 → 0.194 | −0.293 |
| Diffusion BC | 128000 examples | nearest-mode MAE ↓ | 1.302 → 0.141 | −1.128 |
| DPPO conditional bandit | 2000 updates | held-out reward | −1.179 → −0.176 | +1.003 |

BC samples uniform contexts in [−1,1] and two equiprobable targets
0.5 × context ± 0.75. Each held-out sample is compared to the nearest
mode. A predictor collapsed to one mode can score well, so also inspect
the fraction above the midpoint. It ranged from 50.2–57.0% for flow and
48.8–53.5% for diffusion across five seeds. This is a marginal coverage
check. The DPPO row uses the small gen-reference conditional bandit
(seeds 1–5, 512 evaluation samples), separate from the neural diffusion
trainer. Conditional FQL and DSRL also improved on all five seeds.
Acrobot and robotics demonstrations are unavailable. MuJoCo fixture tests
cover Hopper, HalfCheetah, Walker2d and Ant. Full locomotion training,
robotics evaluation and additional Burn trainer ports remain open.

## Diagnosing the PPO result

EXP-040 held the 102,400 transitions, learning rate, rollout, architecture
and maximum epochs constant. On tuning seeds 21–25 each backend saw the
same reset and evaluation streams for both minibatches. All five native
and all five Burn runs missed −50 at 256 rows. All ten reached it at
64 rows. Smaller batches changed both the gradient estimates and the
number of optimizer steps from 4,000 to 16,000. This experiment does
not separate those two effects.

| Backend | Median final at 256 | Median final at 64 | Median paired gain | Paired bootstrap 95% interval |
|---|---:|---:|---:|---:|
| Native PPO | −94.76 | −21.29 | +73.84 | +67.16 to +77.32 |
| Burn PPO | −96.16 | −20.07 | +76.09 | +65.13 to +82.60 |

The percentile intervals use all 3,125 ordered resamples of the five
paired differences. These are exploratory tuning results. Under the same
budget the native implementation reproduced the learning problem. A
backend-specific fault is unlikely to explain the full gap.

## Independent confirmation

EXP-039 repeats the 256-row baseline with seeds 101–110 and reset seeds
700001–700016. EXP-041 fixes the 64-row candidate with seeds 201–210
and reset seeds 1300001–1300016. For each cohort the shared evaluation
noise RNG starts 100000 above the first reset seed. These cohorts use
different training and evaluation seeds. Only EXP-040 supports a
paired minibatch comparison. The stricter EXP-041 quality gate requires
at least eight of ten final means at or above −50 and the progress gate.

| Algorithm | Batch | Median final | Median gain | First hit by budget | Final ≥ −50 | Median steps to hit |
|---|---:|---:|---:|---:|---:|---:|
| FPO++ | 256 | −49.16 | +77.03 | 5/10 | 5/10 | censored |
| PPO | 256 | −97.05 | +30.07 | 0/10 | 0/10 | censored |
| FPO++ | 64 | −13.70 | +100.91 | 10/10 | 10/10 | 61440 |
| PPO | 64 | −16.84 | +97.36 | 10/10 | 10/10 | 61440 |

Use 64-row minibatches as the local Pendulum reference for each algorithm.
All 20 final policies cleared the quality threshold. The median training
time to first crossing was 57.76 seconds for FPO++ and 37.85 seconds for
PPO. Timing varied with concurrent work. FPO++ used 6,400 updates per seed.
PPO used 159,824 updates across ten seeds, with KL early stopping enabled.
These are local results. No Colab timing is included.

![Measured learning curves for FPO++ and PPO](pe39-learning.svg)

[Seed-level results](pe39-seeds.csv) include first crossings, pre-clip
gradient peaks, parameter norms, entropy, KL and elapsed seconds.
[Learning curves](pe39-curves.csv) give the minimum, median and maximum
held-out mean across training seeds at each checkpoint.

## Colab CPU results

EXP-042 replayed EXP-041 with the same release binary, seeds 201–210,
64-row minibatches and 102,400 transitions per seed. The Colab Standard
CPU session used two AMD EPYC 7B12 vCPUs on Linux 6.6.159+ x86_64.
The training job ran for 350 seconds including initialization and evaluation.

| Algorithm | Final ≥ −50 | Median final return | Median gain | Median first crossing | Median training seconds to crossing |
|---|---:|---:|---:|---:|---:|
| FPO++ | 10/10 | −13.70 | +100.91 | 61,440 | 60.87 |
| PPO | 10/10 | −16.84 | +97.36 | 61,440 | 42.43 |

The downloaded archive passed SHA-256 verification. All 220 held-out
means matched recomputation from 3,520 episodes. All 64,000 FPO++ and
159,824 PPO updates had finite monitored values. Each seed's episode and
update CSV matched the local reference byte for byte. This establishes
cross-host reproducibility on the same seeds. The timing includes health
readbacks and concurrent jobs. No speedup or new independent cohort is claimed.

[Remote per-seed results](pe39-colab-seeds.csv) include timing and parity
flags. Raw logs, manifest and verification code are in the ignored local
directory `artifacts/runs/pe39-colab-042/`. The runtime was released after
verification. There is no deployment change to roll back.

## Colab CPU reproduction

Use a fresh standard CPU session and a Linux x86_64 release build.
Only the compiled Rust/Burn trainer is uploaded. The executable contains
project code. Use a destination approved for that code. No training
runs on the workstation. The Colab cell uses Bash for orchestration.

```bash
set -euo pipefail
session=ferroflow-pe39-cpu
d=artifacts/runs/pe39-colab-042
mkdir -p "$d"
cargo build --locked --release -p gen-burn --features cpu,rl --example learning_health
exe=target/release/examples/learning_health
digest=$(sha256sum "$exe" | cut -d' ' -f1)
colab new -s "$session"
colab sessions
colab upload -s "$session" "$exe" /content/learning_health
cat > "$d/train.ipy" <<EOF_CELL
%%bash
set -euo pipefail
cd /content
echo '$digest  learning_health' | sha256sum --check
chmod u+x learning_health
mkdir -p pe39-colab-042
{ uname -smr; nproc; grep -m1 'model name' /proc/cpuinfo; grep MemTotal /proc/meminfo; sha256sum learning_health; date -u; } | tee pe39-colab-042/host.txt
./learning_health pe39-colab-042 confirm-64 | tee pe39-colab-042/training.log
date -u >>pe39-colab-042/host.txt
tar -czf pe39-colab-042.tar.gz pe39-colab-042
sha256sum pe39-colab-042.tar.gz
EOF_CELL
colab exec -s "$session" --timeout 1800 -f "$d/train.ipy" | tee "$d/exec.log"
colab download -s "$session" /content/pe39-colab-042.tar.gz "$d/pe39-colab-042.tar.gz"
(cd "$d" && grep -E '^[0-9a-f]{64}  pe39-colab-042.tar.gz$' exec.log | sha256sum --check)
```

Confirm the archive contains both 10-seed cohorts before releasing the
dedicated runtime. If the connection drops, inspect the remote log and
check for a running job before retrying. Never start two writers on
the same directory.

## Historical local audit commands

Use a fresh output directory when the source, settings or build profile
change. All examples are Rust. The native screen calls the sibling
`ferroflow` executable built by the first command. The run includes the
existing PE-38 changes on top of Bprev
`3d11f8d15d3dbd4f82413663734e76cfd56d5396` on
`perf/PE-39-learning-health`. The checkout lacks ROADMAP.md, so §7 was
read from `80bfc79`. Hardware was AMD Ryzen 7 PRO 7840U, 8 cores and
16 threads, Linux x86_64, Rust 1.100.1 and Burn 0.22.0.

```sh
d=artifacts/runs/pe39-screen
mkdir -p "$d"
cargo build --locked --release -p ferroflow --bin ferroflow --examples
target/release/examples/native_screen "$d"
target/release/examples/multimodal > "$d/modes.csv"
target/release/examples/ppo_control "$d"
cargo run --locked --release -p gen-reference --example learning > "$d/conditional.csv"
cargo build --locked --release -p gen-burn --features cpu,rl --example learning_health
target/release/examples/learning_health "$d" screen
target/release/examples/learning_health "$d" confirm
target/release/examples/learning_health "$d" ppo-control
target/release/examples/learning_health "$d" confirm-64
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo clippy --locked -p gen-burn --features cpu,rl --all-targets -- -D warnings
cargo test --locked -p gen-burn --features cpu,rl --all-targets
MUJOCO_DOWNLOAD_DIR="$PWD/.mujoco-dl" LD_LIBRARY_PATH="$PWD/.mujoco-dl/mujoco-3.17.0/lib" cargo test --locked -p ferroflow --features mujoco
```

The Burn runner writes `curve.csv`, `episodes.csv`, `updates.csv` and
`summary.csv` under each trial. It publishes a completion marker by rename
after writing the data. Rerunning resumes at completed seed boundaries.
Interrupted seeds restart with the same RNG. There is no mid-rollout
optimizer or simulator restoration. Use one writer per directory.
Training diagnostics check parameter and gradient norms, objectives and
ratios for nonfinite values. A failure aborts the cohort. Only the scalar
values exposed by each native CLI can be checked in that screen.

For tuning use `grid`, `random` or `halve` instead of `screen`. Grid tries
128 or 256 rows at half or full baseline learning rate. Random draws
two rates per batch size uniformly from 0.4–1.2 times baseline with RNG
seed 739. Halving starts from the grid and doubles seed count from 5 to
10 to 20 while halving candidate count. This preserves each training
trajectory and its learning rate schedule. Rank eligible trials by the
median trapezoidal mean held-out return across the full interaction budget.
Tuning uses seeds starting at 21 and reset seed 1000001. These modes
do not automatically promote a winner. Broader architecture and schedule
sweeps are pending.

The numerical suite compares Gaussian losses, entropy, approximate KL,
log standard deviation and every actor and critic parameter across four
Adam updates with both value clipping settings at absolute tolerance 1e-4.
The fully clipped critic fixture must have zero gradient. FPO++ tests cover
grouped loss values and gradients, clamp boundaries, native model gradients,
joint norm clipping and Adam. The suite also covers Gaussian moments and
lag-one correlation, deterministic replay, timeout bootstrap, GAE, flow
targets and diffusion chain ratios. These checks cannot prove convergence.

Roll back by removing the PE-39 example targets, RL backend additions,
diagnostics, PPO observer and RNG test together. Preserve PE-38. Existing
native trainer entry points and defaults remain available.
