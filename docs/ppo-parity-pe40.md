# Continuous PPO on analytic Pendulum

PE-40 / EXP-043 tests how close trained policies come on one control task.
The baseline is [EXP-042](learning-health-pe39.md#colab-cpu-results) from
3d11f8d15d3dbd4f82413663734e76cfd56d5396 plus PE-38/39. Training used
Colab Standard CPU, two vCPUs on AMD EPYC 7B12 for Burn Flex 0.22.0 and
two vCPUs on Intel Xeon at 2.20 GHz for the external trainers. The Burn run
uses Rust for collection, action sampling and GAE, with Burn autodiff and
Adam for PPO updates. No inference or training speed comparison is intended.

## Decision

**Implementation parity is blocked.** The three upstream implementations
have different update rules. Changing one set of command-line flags cannot
reproduce all three. The return comparison below is an exploratory check
of the existing baseline under a shared task and interaction budget.
No training defaults change. The result applies only to Gaussian PPO on
this Pendulum variant. FPO++, MuJoCo W7 and robotics remain untested here.

| Trainer | Mean final return | Burn minus reference, 95% interval | Within ±5 | Optimizer steps per seed |
|---|---:|---:|---|---:|
| Burn | −17.4925 | — | — | 15,824–16,000 |
| LeanRL | −104.7662 | +87.2737 [80.2875, 95.2117] | No | 15,909–16,000 |
| CleanRL | −98.0929 | +80.6005 [77.4203, 84.7790] | No | 16,000 |
| SB3 | −17.2524 | −0.2401 [−3.1866, 3.3158] | Yes | 15,848–16,000 |

Higher is better. All 30 reference exports had distinct hashes. The largest
absolute difference between Rust and the original PyTorch actor means was
4.77 × 10⁻⁷ across 120 probes. All 640 final episodes passed coverage and
finite-value checks. See the [seed means and update counts](pe40-seeds.csv).
The overall return gate fails because two intervals exceed the margin.
The large differences cannot be attributed to the backend. A useful next
experiment would isolate timeout bootstrapping with the same initial
weights, rollout tensors and optimizer state on each side.

## Source audit

| Implementation | Time-limit bootstrap | Minibatch advantage std | Value loss before coefficient | KL early stop at configured target 0.02 |
|---|---|---|---|---|
| [FerroFlow](../rust/src/ppo.rs) / [Burn](../crates/gen-burn/src/ppo_backend.rs) | Yes | Population | ½ MSE | After epoch, mean over minibatches |
| [LeanRL](https://github.com/meta-pytorch/LeanRL/blob/760837e0844e32bb5e1b06afb612ac694f7240ca/leanrl/ppo_continuous_action_torchcompile.py) | No | Sample | ½ MSE | After each minibatch |
| [CleanRL](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_continuous_action.py) | No | Sample | ½ MSE | After epoch, last minibatch |
| [SB3](https://github.com/DLR-RM/stable-baselines3/blob/928637704bac7a3334a82c5f01b5f022d514384c/stable_baselines3/ppo/ppo.py) / [collection](https://github.com/DLR-RM/stable-baselines3/blob/928637704bac7a3334a82c5f01b5f022d514384c/stable_baselines3/common/on_policy_algorithm.py) | Yes | Sample | MSE | Before each step at 1.5 times target |

The value coefficient is 0.5 throughout, so SB3 doubles the effective
squared-error weight. The references use orthogonal initialization and
PyTorch tanh. FerroFlow uses scaled Gaussian initialization, a rational
tanh approximation and a log standard deviation bounded to [−4, 1].
Its shared log standard deviation is one scalar on this one-action task.
Rust and PyTorch use different RNGs and floating-point reductions. Matching
seed IDs cannot synchronize their training trajectories.

[Gymnasium Pendulum](https://github.com/Farama-Foundation/Gymnasium/blob/87e6a07ddda432501f58c50c830cd0c6bb68f19b/gymnasium/envs/classic_control/pendulum.py)
uses the pre-step cost and unscaled angular velocity. Comparing its published
scores to FerroFlow returns would mix reward units and state conventions.
The [Colab reference adapter](../benchmarks/references/ppo_colab.py) uses
FerroFlow's post-step reward scaled by 0.1, angular velocity divided by 8,
torque clipped to ±2 and shared running statistics for discounted reward.
Python simulation uses double-precision intermediates and separate NumPy
reset streams. Rust simulation uses f32. The evaluation environment is
always Rust.

LeanRL and CleanRL normally use HalfCheetah, observation and reward wrappers,
one 2,048-step rollout and value clipping. Here the adapter supplies the
environment and PPO arguments while retaining each upstream update loop.
TensorDict 0.15 enabled gradients on LeanRL inference parameters. The
adapter explicitly detaches the inference module and asserts shared weight
storage and trainable optimizer parameters. The absent Gym episode logger
leaves LeanRL's optional training-return statistic empty and produces a
NumPy warning. It is excluded from scoring. SB3 uses its PPO class with
a one-rollout offset so the linear learning-rate schedule starts at 0.0005.

## Measurement

The [protocol](../benchmarks/fixtures/pe40/protocol.toml) records the common
settings and known differences. Each policy sees 102,400 transitions in
100 rollouts of 8 lanes × 128 steps, minibatches of 64 and up to 10 epochs.
The actor and critic have separate 64 × 64 hidden layers. No validation
checkpoint selection is allowed. Only the final stochastic policy counts.

The [shared evaluator](../rust/src/evaluation.rs) uses 16 fixed resets
starting at 1300001, a separate noise stream seeded with 1400001 and 200
steps per episode. Burn returns come from the archived EXP-042 final rows.
Rust evaluates the references from exported PyTorch linear weights and
biases in output-major order with f32 tanh and Gaussian action noise.

Average the 16 raw returns for each training seed. Pair by seed label
201–210 and resample the ten differences 20,000 times with replacement.
The proposed practical margin was recorded before the reference runs.
Each individual percentile 95% interval must fall strictly within ±5
FerroFlow points to support return equivalence. The interval quantifies
training-seed variability conditional on these evaluation episodes.
There is no simultaneous coverage adjustment or guarantee for new seeds.
A wide interval can leave equivalence unresolved even at zero mean difference.
The validator checks declared protocol text and episode coverage. Provenance
and training semantics require separate source and run-log review.

## Reproduce

Review the small per-episode fixture without training. A nonzero exit means
missing or invalid data, or at least one interval outside the margin.

```bash
cargo xtask validate --suite learning --runs benchmarks/fixtures/pe40
```

Use the [Burn Colab procedure](learning-health-pe39.md#colab-cpu-reproduction)
for the baseline. Use a fresh Colab CPU session for the external references.
The reference environment included PyTorch 2.14.1+cpu, Gymnasium 1.4.0,
NumPy 2.4.6, TensorDict 0.15.7, TensorBoard 2.21.0 and wandb 0.31.3.
The driver checks the source hashes, total transitions, optimizer steps,
parameter layout and finite weights. Run only in a new output directory
unless resuming the same experiment after verifying the workers have stopped.

```bash
set -euo pipefail
s=ferroflow-pe40-refs
d=artifacts/runs/pe40-ppo-parity
mkdir -p "$d"
colab new -s "$s"
colab sessions
colab exec -s "$s" --timeout 300 <<'CELL'
%%bash
set -eu
mkdir -p /content/pe40/out
cd /content/pe40
curl -fsSL https://raw.githubusercontent.com/meta-pytorch/LeanRL/760837e0844e32bb5e1b06afb612ac694f7240ca/leanrl/ppo_continuous_action_torchcompile.py -o lean.py
curl -fsSL https://raw.githubusercontent.com/vwxyzjn/cleanrl/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_continuous_action.py -o clean.py
pip install -q --no-deps https://github.com/DLR-RM/stable-baselines3/archive/928637704bac7a3334a82c5f01b5f022d514384c.zip
pip install -q tyro tensordict==0.15.7
CELL
colab upload -s "$s" benchmarks/references/ppo_colab.py /content/pe40/reference.py
colab upload -s "$s" benchmarks/references/ppo_probes.py /content/pe40/probes.py
colab exec -s "$s" --timeout 0 <<'CELL' | tee "$d/job.log"
%%bash
set -eu
cd /content/pe40
sha256sum reference.py
python -u reference.py cleanrl:201:1024 leanrl:201:1024 sb3:201:1024 >smoke.log 2>&1
for worker in 0 1; do
  ( jobs=""
    for seed in $(seq $((201+worker)) 2 210); do
      for algo in leanrl cleanrl sb3; do jobs="$jobs $algo:$seed:102400"; done
    done
    python -u reference.py $jobs > worker-$worker.log 2>&1 ) &
done
wait
grep -h '^DONE' worker-*.log
test "$(ls out/*-102400.bin | wc -l)" -eq 30
tar -czf trained.tar.gz out/*-102400.bin worker-*.log
sha256sum trained.tar.gz
python probes.py
tar -czf probes.tar.gz out/*.probe
sha256sum probes.tar.gz
CELL
for archive in trained.tar.gz probes.tar.gz; do
  colab download -s "$s" "/content/pe40/$archive" "$d/$archive"
  (cd "$d" && grep -E "^[0-9a-f]{64}  $archive$" job.log | sha256sum --check)
  tar -xzf "$d/$archive" -C "$d"
done
mkdir "$d/scores"
cp benchmarks/fixtures/pe40/protocol.toml "$d/scores/"
cargo run --locked --release -p xtask -- score-ppo --actors "$d/out" \
  --burn-results artifacts/runs/pe39-colab-042/results --runs "$d/scores" > "$d/seeds.csv"
colab stop -s "$s"
cargo xtask validate --suite learning --runs "$d/scores"
```

Formatting, Clippy, workspace test compilation and targeted Rust tests
passed. The full workspace test run remains outstanding because it includes
local training. The [Burn gradient fixture](../crates/gen-burn/tests/training.rs)
checks both advantage signs inside and outside the PPO clip range.
The ignored run directory contains the archives, logs and manifest.

Rollback by reverting PE-40's evaluator extraction, CLI changes, fixtures,
test and reference adapter together. Preserve PE-38/39 and the EXP-042 archive.
