# PE-53 learning and CPU performance audit

More training changed the diagnosis for DDPG, DQN and TD3. All three had
negative median gains in the short screen and improved on every seed in
their longer runs. A2C and RND made much smaller gains. Positive return
change alone does not establish that a policy solves its task.

[All endpoints](pe53-health.csv) include initial and final held-out returns.
[All timing pairs](pe53-speed.csv) use fixed work within a pair. Each gain
below is the median of per-seed final minus initial returns. Do not compare
magnitudes across tasks.

## Burn

EXP-050 used Colab CPU for the nine PE-41 algorithms with training seeds
11–20 and 16 held-out episodes per checkpoint. The short gate requires a
positive median and at least eight improvements. Only the first five rows
passed at 2,048 steps. Every final snapshot showed optimizer updates and
movement on the policy probes. Longer runs are separate experiments.
Schedules such as the annealed PPO learning rate can depend on the budget.

| Policy | Task | Positive at 2,048 | Median gain | Longer run |
|---|---|---:|---:|---|
| C51 | CartPole | 10/10 | +164.31 | |
| QDagger | CartPole | 10/10 | +421.31 | |
| PPG | CartPole | 10/10 | +14.69 | |
| Recurrent PPO | CartPole | 10/10 | +10.47 | |
| HER with DDPG | ToyReach | 10/10 | +36.19 | |
| A2C | Pendulum | 7/10 | +0.16 | 7/10 and +0.45 at 8,192. 8/10 and +0.73 at 32,768 |
| DDPG | Pendulum | 3/10 | −4.75 | 10/10 and +109.59 at 8,192 |
| RND with PPO | Pendulum | 7/10 | +0.33 | 10/10 and +3.14 at 8,192 on T4 |
| TQC | Pendulum | 7/10 | +1.90 | 10/10 and +95.12 at 8,192 on T4 |

The archival EXP-047 T4 logs pass their 8,192-step gate. All 20 checksums
matched. All 100 checkpoints had finite diagnostics, consistent gains and
16 episodes each. Each run exited successfully. EXP-046 remains a failed
2,048-step T4 screen. The two devices are not a controlled budget comparison.
The earlier T4 launcher checked executable SHA-256
`6d75e19e6195838d38565477776c2afb3fc584b277b2b2c9fb6f78435c7477b8`.
Its hardware record lists a Tesla T4 with 15,360 MiB and driver 580.82.07.
No new GPU timing was collected.

The [EXP-042 Colab CPU records](learning-health-pe39.md#colab-cpu-results)
for Burn PPO and FPO++ each show 10/10 gains at 102,400 transitions with
64-row minibatches. Medians were +97.36 and +100.91. These rows use
seeds 201–210 and the historical build. They were rechecked from CSV.

## Native policies and reference objectives

The new native example uses independent evaluation environments and
replays the same reset and noise streams at both endpoints. DQN uses
greedy CartPole actions. TD3 and SAC use the deterministic action and
squashed mean respectively. PPO and the flows use stochastic actions on
Pendulum. All use 16 episodes except VRPI, whose existing evaluator
uses 32. The three seeds 11–13 provide diagnostics only.

| Policy | Positive at 4,096 | Median gain | Additional evidence |
|---|---:|---:|---|
| DQN | 0/3 | −0.50 | 310 updates at the short budget. 3/3 and +231.25 at 50,000 with 4,900 updates and a longer exploration schedule |
| TD3 | 0/3 | −13.85 | 1,048 actor updates after warmup. 3/3 and +113.32 at 8,192 with 3,096 updates |
| QF3 | 0/3 | −4.47 | Same actor update counts as TD3. 1/3 and −0.89 at 8,192 |
| SAC | 3/3 | +108.52 | Strong early gains on all three seeds |
| PPO | 2/3 | +0.66 | Seed 12 declined |
| FPO | 3/3 | +2.48 | Small gains on all three seeds |
| FPO++ | 2/3 | +1.16 | Seed 12 declined |
| VRPI | 0/3 | 0.00 | Two unchanged deployments and one decline of 3.39 |

VRPI starts from 8,192 extra QF3 steps. Calibration took 1,000 steps
and left only two complete six-episode verification windows. The collector
in the first window still holds the base weights. An acceptance can thus
count a repeat of the base. Seeds 11 and 12 held twice. Seed 13 accepted
twice but lost held-out return. The controller uses noisy training windows.
Keep the held-out evaluation independent of acceptance decisions.

The six reference objectives each improved on 5/5 seeds after 2,000
updates. Median gains were +1.000 for diffusion, +1.000 for flow BC,
+1.003 for DPPO, +0.978 for FPO, +0.996 for FQL and +0.916 for DSRL.
These are conditional bandit checks with 512 evaluation samples.
Native diffusion BC, flow BC and DPPO also have tiny overfit or ratio
checks in the test suite. No robotics, MuJoCo or full W7 result follows
from these analytic tasks.

Two longer seed-11 probes improved. QF3 gained +96.88 at 20,480 steps.
The replay and critic phase consumed 106.16 of 130.15 training seconds.
VRPI gained +9.36 with two accepts at 12,288 steps after pretraining.
These single-seed checks leave reliability open. Default hyperparameters,
physics, seeds and acceptance rules remain unchanged.

## Fixed-work CPU timing

The requested 100× target failed on every measured path. The timings cover
process startup, training and evaluation. The native candidate includes
the existing optional `exact-cpu,ppo-scratch` features. The baseline uses
neither. These ratios measure the combined build, so they cannot isolate
the effect of an individual edit. The Burn pair used `cpu,rl` on both sides.

| Policy | Steps | Median reference s | Median candidate s | Median paired speedup | Range |
|---|---:|---:|---:|---:|---:|
| c51 | 2048 | 2.784 | 2.240 | 1.14× | 1.09–1.24× |
| dqn | 2048 | 0.152 | 0.124 | 1.23× | 1.15–1.42× |
| fpo | 2048 | 2.571 | 1.891 | 1.27× | 0.88–1.43× |
| fpo++ | 2048 | 3.025 | 1.739 | 1.74× | 1.33–1.84× |
| ppo | 2048 | 0.456 | 0.292 | 1.56× | 1.47–1.83× |
| qdagger | 2048 | 1.483 | 0.964 | 1.54× | 1.42–1.79× |
| qf3 | 2560 | 5.992 | 5.379 | 1.11× | 0.92–1.77× |
| rnd | 2048 | 2.061 | 1.689 | 1.22× | 1.05–1.41× |
| sac | 2560 | 8.762 | 4.706 | 1.62× | 1.39–1.92× |
| td3 | 2560 | 2.693 | 2.129 | 1.46× | 1.26–1.52× |
| tqc | 2048 | 11.058 | 9.887 | 1.12× | 1.01–1.23× |
| vrpi | 4096 | 76.475 | 56.175 | 1.36× | one pair |

There were 34 pairs with a median ratio of 1.38×. All printed health
checkpoints matched within each pair, including the update counts or
deployment acceptance count. This tests observable behavior at the
printed precision. No full parameter comparison was performed. Two pairs
slowed down, FPO seed 11 and QF3 seed 13. VRPI includes pretraining.
For the other policies the paired seeds were 11, 12 and 13, alternating
reference first, candidate first, reference first. Timings came from
sequential runs within a pair pinned to the same vCPU. Other work shared
the Colab host. For three pairs the exact percentile bootstrap 95% interval
for the median spans the displayed range. With such small samples and
shared infrastructure the numbers are exploratory. VRPI has no interval.
No default feature promotion or broader speed claim is warranted.

The native trainer skips unused input and parameter gradients, compacts
winning critic rows for VRPI, and shares Euler time features across a batch.
The optional AVX2 path uses the portable eight-lane reduction order.
Burn RND reuses the pre-update errors for bonuses. TQC reuses a quantile
buffer. C51 and QDagger batch only stateless greedy evaluation, so those
gains depend on evaluation frequency. The stateful and stochastic
evaluators keep their episode and random draw order.

## Reproduction and rollback

PE-53, EXP-050. Baseline `7fe236c00e7c2be07d4b19108c53134ea4cc61a8`.
The native reference includes only endpoint instrumentation on top of that
revision. The candidate source digest for changed Rust files is
`23146ac767ad97eadbe588f84ecd814c99db9ebb2acdf64f0e04553807eeb28b`.
The timing workload SHA-256 is
`11000f2248df726562edce0bd5ae175850cf36f4727127a93ee20ae57e8ba444`.
The local run directory `artifacts/runs/pe53` contains the observer patch,
source manifest, launchers, raw logs, SHA-256 lists and test reports.
The experiment used Rust 1.100.1 and a Colab CPU session with two Intel
Xeon vCPUs at 2.20 GHz, Linux 6.6.159+ x86_64. The launcher verified CPU
hardware and executable hashes before training. The uploaded loader and
libraries allowed the host builds to run on Colab's older glibc.

Build commands from the repository root follow. Build the baseline Burn
and reference examples at the baseline revision. Apply the observer patch
there before compiling the native baseline without CPU features. Keep each
binary before building the next configuration.

```bash
cargo build --locked --release -p gen-reference --example learning
cargo build --locked --release -p gen-burn --features cpu,rl --example pe41_health
cargo build --locked --release -p ferroflow --example native_health
cargo build --locked --release -p ferroflow --features exact-cpu,ppo-scratch --example native_health
```

For a fresh screen use the [Colab upload and verification procedure](learning-health-pe39.md#colab-cpu-reproduction).
Run the commands below only in the verified remote session. The examples
assume binaries and their loader are available under the current directory.
Repeat the native call for each native CSV row with the indicated algorithm,
seed and number of steps. For Burn use the corresponding CPU rows with
intervals 1,024, 2,048 and 8,192 for budgets 2,048, 8,192 and 32,768.

```bash
export RAYON_NUM_THREADS=1 FERROFLOW_PROFILE=1
./learning
./native_health qf3 11 20480
./pe41_health --algo ddpg --seed 11 --steps 8192 --eval-every 2048 --device cpu
```

To validate the archived logs and regenerate both CSV files locally run

```bash
sha256sum -c artifacts/runs/pe41-learning-health-t4/exp047-log-checksums.txt
python3 scripts/pe53_health.py artifacts/runs/pe53 docs
```

Formatting and strict workspace Clippy passed. The workspace passed 99
tests with training routed through the Colab runner. The Burn CPU RL suite
passed 56 tests plus two health example tests. Native library counts were
60 for GEMM, 60 for threaded GEMM, 61 for exact CPU with PPO scratch and
67 with GEMM diagnostics added. Feature-specific strict Clippy passed for
Burn CPU RL and native exact CPU with PPO scratch.

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p gen-burn --features cpu,rl --all-targets -- -D warnings
cargo clippy -p ferroflow --features exact-cpu,ppo-scratch --all-targets -- -D warnings
CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="python3 $PWD/artifacts/runs/pe53/tests/runner.py" cargo test --workspace
```

The runner requires a live Colab session populated with the verified test
bundle. Restore the baseline revision to roll back all trainer changes.
Omit the native feature flags to use the portable path on this revision.
