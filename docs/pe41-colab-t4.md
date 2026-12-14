# PE-41 Colab Tesla T4 Rust/Burn prototype

## Scope and result

All nine PE-41 Rust/Burn RL baseline algorithms executed on a verified Google Colab Tesla T4 CUDA device. Each returned finite collection metrics on seeds 11 and 12. This validates GPU execution and finite prototype rollout/training pipelines, **not** learned-policy quality, algorithm superiority, throughput, or a robotics benchmark. A subset of CUDA processes emits CUDA_ERROR_DEINITIALIZED worker-thread panics during teardown despite exit code zero.

## Exact evidence

- Baseline SHA: `3d11f8d15d3dbd4f82413663734e76cfd56d5396` plus pre-existing uncommitted PE-38 through PE-40 and PE-41 work; branch `perf/PE-41-burn-baselines`.
- GPU: NVIDIA Tesla T4, 15,360 MiB, driver 580.82.07; Colab glibc 2.39.
- Burn CUDA release executable SHA-256: `e089b2df7e1efb7bce372df1aec4c016db188408bee0e3fe2e68293cb790a149`.
- Private glibc 2.43 runtime archive SHA-256: `df44e410b77d31806e6c4c55e949bf4171c946dc78f32b14a11f5bc32e8801da`.
- Downloaded raw Colab evidence tar SHA-256: `66eae91b2f19106a62bb1b0c69fdeb47bdefa3c92f0da7a5bdbef7809deb0a10`.
- Raw logs: `artifacts/runs/pe41-colab-t4/evidence/pe41-colab-t4/`; parsed results: `artifacts/runs/pe41-colab-t4/results.csv`; manifest: `artifacts/runs/pe41-colab-t4/manifest.json`.

## Seeded results (mean **collection** return, not independent evaluation)

| Algorithm | Seed 11 (steps, return) | Seed 12 (steps, return) | Task |
| --- | --- | --- | --- |
| a2c | 128, 0.000 | 512, -104.261 | Pendulum |
| c51 | 530, 13.436 | 600, 14.225 | CartPole |
| ddpg | 530, -148.318 | 600, -144.590 | Pendulum |
| her | 530, -36.143 | 600, -46.417 | Synthetic ToyReach |
| ppg | 128, 29.750 | 512, 26.778 | CartPole |
| qdagger | 530, 134.667 | 600, 12.891 | CartPole, heuristic teacher |
| recurrent-ppo | 128, 15.571 | 512, 20.400 | CartPole |
| rnd | 128, 0.000 | 512, -88.838 | Pendulum |
| tqc | 530, -139.445 | 600, -125.427 | Pendulum |

All nine algorithms also ran 128-step CUDA smoke tests on seed 11. Off-policy DDPG, C51, QDagger, HER and TQC used `learning_starts=steps.min(500)` and `batch_size=64`; at 128 steps they collected data **without optimizer updates**. We subsequently ran each at 530 steps (seed 11) and 600 steps (seed 12), crossing warm-up and enabling replay-based updates. This is a control-flow inference from inspected source, not an independently measured update-count or weight-delta assertion. A2C, PPG, RND-PPO and recurrent PPO also ran at 512 steps (seed 12).

## Reproduction on a T4 Colab session

Build the CUDA-enabled example on a compatible Linux host (`cargo build -p gen-burn --features cpu,rl,cuda --release --example pe41_baselines --locked`). A native binary was built against host glibc 2.43, so Colab Ubuntu glibc 2.39 required the private loader bundle from this run. Upload both `target/release/examples/pe41_baselines` to `/content/pe41_baselines` and the verified `glibc-runtime.tar.gz` to `/content/pe41-runtime.tar.gz`; extract the runtime into `/content/pe41_runtime`. The original Colab launch files are in `artifacts/runs/pe41-colab-t4/*.ipy`.

Example command **inside Colab**, with `/content` as working directory:

```bash
P="/content/pe41_runtime:/usr/lib/x86_64-linux-gnu:/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/cuda/compat"
env LD_LIBRARY_PATH=/usr/local/cuda/compat /content/pe41_runtime/ld-linux-x86-64.so.2 \
  --library-path "$P" /content/pe41_baselines \
  --algo ddpg --seed 11 --steps 530 --device cuda
```

The `\` characters above are shell line continuations. Do **not** export the glibc 2.43 paths globally: doing so crashed Colab system tools. Keep the newer runtime isolated to the Rust executable.

## Known limitations and next gates

1. Fix and regression-test CUDA teardown (`CUDA_ERROR_DEINITIALIZED`) in Burn/CubeCL interactions or shutdown ordering. The affected logs include the 128-step suite, seed-12 off-policy, and seed-12 on-policy runs.
2. Add optimizer update counters, finite loss/gradient checks, parameter deltas and checkpoints; current returns alone do not prove successful parameter learning.
3. Measure independent held-out returns before and after adequate training, across >=10 fixed independent seeds with identical budgets. Include random/heuristic and established baseline comparisons.
4. Replace the QDagger heuristic teacher with a trained frozen expert; replace ToyReach HER with a real goal-conditioned robotics benchmark before any robotics claims.
5. Benchmark throughput only with matched, sustained workloads, warmed-up kernels and synchronized CUDA timings; no speed claims here.

## Rollback and handoff

No commits or resets were performed. PE-41 modules and harness remain in the worktree; the original tracked baseline is `3d11f8d15d3dbd4f82413663734e76cfd56d5396`. Revert only PE-41-specific additions to abandon this prototype; do not reset the pre-existing PE-38/39/40 changes. The original T4 session can be stopped after evidence verification; all raw logs were downloaded and their archive checksum verified.
