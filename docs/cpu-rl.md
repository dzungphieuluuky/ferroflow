# CPU reinforcement learning checks

**PE-09 · EXP-014 · December 12, 2026**

The [previous audit](cpu-training-health.md) found that the RNG repeated every eight draws. The corrected xorshift64* generator changes seeded trajectories, network initialization, shuffling and replay. Discard previous Rust learning scores and regenerate any seeded fixtures before making comparisons. The original revision remains available for reproducing old runs.

## Reproduce

Run from the workspace root on the default CPU build. For serial execution omit `--jobs 5`. Five concurrent seeds make wall times sensitive to other work on the host.

```bash
cargo build --release --locked -p ferroflow
python3 scripts/cpu_learning.py --jobs 5 --algos fpo fpo++ dqn ppo
FERROFLOW_PROFILE=1 python3 scripts/cpu_learning.py --jobs 5 --algos qf3 td3 sac
```

The harness stores logs, exact commands, seeds, elapsed times, exit codes and checksums in `artifacts/runs/learning-*/`. It rejects incomplete runs, nonfinite logged metrics and nonpositive median progress. Progress is the final logged rolling return minus the first, computed separately per seed before taking the median. This is a smoke check. It does not measure deterministic policy evaluation, generalization, time to a fixed quality target or the registered W7 HalfCheetah workload.

## Five-seed results

| Trainer | Steps | Final training returns by seed | Median | Median change | Steps/s |
|---|---:|---|---:|---:|---:|
| DQN | 51,200 | 323.5, 153.6, 484.9, 210.4, 485.8 | 323.5 | +288.2 | 16,318 |
| PPO | 102,400 | -21.8, -11.6, -19.7, -19.6, -20.8 | -19.7 | +105.9 | 7,186 |
| TD3 | 20,480 | -15.4, -20.6, -15.9, -16.4, -23.7 | -16.4 | +118.7 | 543 |
| SAC | 20,480 | -14.4, -13.8, -15.6, -12.3, -15.7 | -14.4 | +97.0 | 501 |
| FPO | 102,400 | -26.8, -35.3, -13.0, -50.8, -15.4 | -26.8 | +110.3 | 1,785 |
| FPO++ | 102,400 | -18.8, -24.0, -18.3, -18.3, -14.1 | -18.3 | +103.4 | 1,866 |
| QF3 | 20,480 | -21.1, -44.3, -30.1, -31.9, -31.9 | -31.9 | +94.9 | 188 |

Scores are mean training returns over the last 20 completed episodes for seeds 1 through 5. Higher is better. CartPole has a 500-step limit. Pendulum has a 200-step limit and multiplies negative cost by 0.1. A uniform random policy averaged about −128 in the earlier corrected-generator diagnostic. Exploration stays on during training. The first printed return is at 10,240 steps for DQN and PPO, 5,120 for FPO variants and 4,096 for SAC, TD3 and QF3. PPO uses learning rate 0.0005. PPO and the FPO variants collect eight environments × 128 steps per rollout. Off-policy training here uses one environment.

## Reference decisions

- [CleanRL DQN](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/dqn.py) and [continuous PPO](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py) informed the review of replay targets, epsilon scheduling and Gaussian policy ratios. Both trainers recovered with the shared RNG correction. Their update equations and existing network sizes were retained.
- Following [CleanRL TD3](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/td3_continuous_action.py) and [SAC](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/sac_continuous_action.py), vector replay saves the final observation on timeouts and masks only true terminations. Collection continues from the reset observation. The one-lane tests compare the two training paths across repeated timeouts. The vector trainers perform one critic update per eligible vector step, so changing lane count changes the update ratio.
- [FPO](https://github.com/akanazawa/fpo) averages losses before the ratio. [FPO++](https://hongsukchoi.github.io/fpo-control/) uses per-sample ratios and asymmetric clipping. The CLI selects PPO clipping for FPO and ASPO for FPO++. The trainers keep the sampled latent action for flow matching and bound the executed action. Gradients stop at saturated loss and log-ratio clamps. Both use squared error by default. The library retains an optional Huber loss for FPO.
- The Pendulum CLI uses learning rate 0.002 for both flow trainers. On seed 1, at rates 0.0003, 0.001 and 0.002, final FPO scores were −98.8, −21.5 and −26.8. FPO++ scored −119.9, −42.0 and −18.8. We chose a common rate that worked for both. Seed 1 is part of the five-seed screen, so the screen includes tuning data. Other environments keep 0.0003. Use `--lr` to override.

A seed-1 diagnostic counted out-of-bounds latent samples just before scaling by the torque limit. At rollout 5, FPO clipped 353 of 1,024 actions and FPO++ clipped 318. Training on those clipped values would discard information for about a third of the rollout. The learning-rate and loss changes were tested together, so their individual effects are uncertain. Local diagnostic source and logs are in `artifacts/runs/pe09-fix/`.

## QF3

```bash
target/release/ferroflow --algo qf3 --env pendulum --seed 1 --steps 20480 \
  --qf3-alpha 1 --cfm-weight 0.1 --integration-steps 5
```

[Kim et al., QF3](https://arxiv.org/abs/2610.08789) and the [authors’ paper, equations 3–5 and appendix A.3](https://qf3-rl.github.io/data/qf3.pdf) specify the filtered update. For each replay action, interpolate Gaussian noise toward the normalized action at a uniform time. Subtract the target velocity from the prediction to get a residual. The critic sees the replay action plus the remaining time times the coordinate-wise clipped residual, converted to environment units. Only coordinates strictly inside the clip interval receive a critic gradient. All receive the full flow-matching gradient.

The CPU implementation shares TD3’s two scalar critics, target smoothing, delayed actor and Polyak updates. It uses the local three-layer width-64 SiLU velocity model, eight time features and five Euler steps. The actor update takes one velocity evaluation. Rollouts and target sampling integrate the flow. This is a compact state-only implementation. It omits the paper’s larger networks, distributional locomotion critic, demonstration fine-tuning and GPU training stack. The CLI also accepts `--vec-train --envs 4 --par` and includes QF3 in `--bench-suite`.

## CPU profile and handoff

Training-loop seconds at seed 1 for 20,480 steps, with five seeds running concurrently. The two screen commands overlapped. Steps/s above uses median per-process wall throughput including startup.

| Algorithm | Total | Replay and critic | Actor |
|---|---:|---:|---:|
| QF3 | 109.728 | 83.813 (76.4%) | 24.352 (22.2%) |
| TD3 | 37.705 | 27.761 (73.6%) | 9.816 (26.0%) |
| SAC | 40.882 | 26.665 (65.2%) | 14.053 (34.4%) |

The profile timer starts immediately before training. Replay/critic includes replay sampling, next-action sampling, target computation, both critic forward/backward passes and Adam. Actor includes the critic input gradient and, for SAC, temperature tuning. Collection, logging and target-network averaging are outside those two spans. Prioritize the critic path when profiling kernels. No speedup or paired regression CI is claimed.

Bprev `d15a8a37010b8f9f3ecd17361570f3e4ef61bc77`, baseline run `cpu-health-d15a8a3`. Hardware was an AMD Ryzen 7 PRO 7840U, 8 cores and 16 threads, Linux x86_64, Rust 1.100.1. Candidate runs used the working tree on `perf/PE-09-cpu-health`. Roll back the trainer changes together and use Bprev only for historical replay. Reverting restores the RNG defect.

All 35 integrated training curves matched the previous screen at every printed point (0.1 return precision). Formatting, strict Clippy and 44 workspace tests passed. The two final local manifests are `artifacts/runs/learning-1797061296978720198/manifest.json` and `artifacts/runs/learning-1797061307120917614/manifest.json`.
