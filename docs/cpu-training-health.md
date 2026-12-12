# CPU training health, 2026-12-12

> Historical audit of d15a8a3. The [follow-up changes and new scores](cpu-rl.md) supersede the baseline below.

**PE-09 · EXP-013 · Reject the current seeded learning evidence.** The shared random number generator repeats after eight draws. This invalidates assumptions about independent initial states, network weights, exploration and replay. Historical learning scores need reruns. No production source or training defaults changed in this audit.

## Finding

In [Rng::next_u64](../rust/src/env.rs#L24), all three XOR shifts go right. Over bits, each update factor is a power of the same shift operator plus identity. Applying it eight times turns a shift by k into a shift by 8k because the cross terms cancel under XOR. Even the smallest shift then exceeds 64 bits. The state returns to its start, and multiplying the output cannot extend the period.

For seeds 1, 2, 3 and 777, all 4,096 draws repeated at lag eight. A 128-sample replay draw modulo 10,000 visited just eight indices for each seed. Changing only the middle shift to `x ^= x << 25;` in a separate build yielded 4,096 distinct outputs and 127, 126, 127 and 128 distinct indices. Correcting the stream changes seeded trajectories. Preserve the old SHA for replay and record the RNG version in new baselines.

**CartPole cross-check.** A separate diagnostic compiled the DQN training function with greedy evaluation after each log point. Each evaluation restarted a separate corrected RNG at 777 and drew 100 initial states uniformly from the environment's reset range. At 51,200 steps all three original networks picked action 1 on every one of 931 decisions apiece, averaging 9.31 per episode. The corrected runs averaged 408.90, 153.27 and 466.08. A uniform-action reference averaged 22.74 over 100 episodes using a shared reset/action stream. No evaluation draws touched training.

## Training observations

| Trainer | Steps | Original returns | Change | Original steps/s | Corrected RNG returns |
|---|---:|---|---:|---:|---|
| DQN | 51,200 | 10.0, 9.3, 9.4 | -28.0 | 17,297 | 323.5, 153.6, 484.9 |
| PPO | 102,400 | -112.8, -26.1, -126.9 | +17.4 | 25,859 | -21.8, -11.6, -19.7 |
| SAC | 20,480 | -126.5, -97.9, -112.7 | +0.4 | 933 | -14.4, -13.8, -15.6 |
| TD3 | 20,480 | -138.2, -150.5, -136.5 | -8.2 | 966 | -15.4, -20.6, -15.9 |
| FPO | 102,400 | -137.8, -130.7, -113.4 | +11.9 | 2,199 | -148.4, -155.9, -147.3 |
| FPO++ | 102,400 | -133.4, -143.8, -137.6 | -6.5 | 2,032 | -106.6, -115.0, -113.9 |
| PPO | 512,000 | -97.0, -49.9, -141.7 | +35.4 | 45,919 | — |
| SAC | 51,200 | -126.5, -89.9, -11.5 | +49.6 | 503 | — |
| TD3 | 51,200 | -138.2, -140.2, -10.6 | +3.6 | 627 | — |

Each score is the mean of the last 20 completed training episodes, in seed order 1, 2, 3. Higher is better. Pendulum uses the repo's post-step cost scaled by 0.1. DQN uses CartPole with a 500-step cap. The change column is the median within-seed final minus first logged return for the original build. First logs occur at 20% for DQN, SAC and TD3, 10% for PPO and 5% for the flow trainers. Seed processes ran concurrently with other work, so median process-wall transitions/s include startup, training and logging under varying load. No isolated speed comparison, paired performance CI or release gate is claimed.

With the corrected stream, FPO worsened on all seeds (median change −25.2) and FPO++ improved modestly (+10.4). For context, uniform random torque averaged −127.73 over 100 episodes with the corrected generator seeded at 777. This is a rough reference since training used different resets. Investigate action saturation and surrogate gradients before drawing conclusions about the flow trainers.

The longer runs were fresh launches. PPO anneals its learning rate over the requested budget. The README’s seed-1 PPO score of −23.5 did not reproduce here (−97.0). TD3 and SAC each had one strong seed at 51,200 steps, with large differences across seeds. The RNG change improved all nine matched PPO, SAC and TD3 results at the shorter budgets.

## Reproduce

Bprev `d15a8a37010b8f9f3ecd17361570f3e4ef61bc77`, AMD Ryzen 7 PRO 7840U (8 cores, 16 threads), Linux 7.0.0-44-generic x86_64, Rust 1.100.1, default CPU features from the workspace root. W7-style analytic smoke only. The registered HalfCheetah workload and formal learning gate remain untested.

```bash
cargo build --release --locked -p ferroflow
for seed in 1 2 3; do
  train=(target/release/ferroflow --backend cpu --seed "$seed")
  "${train[@]}" --algo dqn --steps 51200
  for algo in sac td3; do
    for n in 20480 51200; do
      "${train[@]}" --algo "$algo" --env pendulum --steps "$n"
    done
  done
  vec=(--env pendulum --vec-train --envs 8 --rollout 128)
  for n in 102400 512000; do
    "${train[@]}" --algo ppo "${vec[@]}" --lr 0.0005 --steps "$n"
  done
  for algo in fpo fpo++; do
    "${train[@]}" --algo "$algo" "${vec[@]}" --steps 102400
  done
done
```

For the diagnostic variant, repeat the shorter budgets and DQN in a separate copy with the middle shift changed. The commands above serialize runs for convenience. Local evidence in `artifacts/runs/cpu-health-d15a8a3/` includes the actual concurrent launchers, `manifest.json`, logs, timing, `cycle.rs`, `fixed.rs`, `fixed-*.txt`, `control/` and an unapplied `rng.patch`.

Workspace formatting, strict Clippy and 35 tests passed on Bprev. All 31 existing ferroflow library tests passed on the variant. The proposed regression test fails on draw index 8 on Bprev and passes on the variant. The existing determinism test checks too few draws to detect the cycle. Rollback requires no runtime change. To remove the audit, revert its report and tracker entries.
