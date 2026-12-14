# PE-41 TQC and RND-PPO learning-health audit (EXP-046)

## Decision

**FAILED at the predefined 2,048-training-step learning-health gate for both algorithms.** Ten independent training seeds (11–20) were evaluated for each algorithm, with 16 held-out fixed evaluation episodes at five checkpoints (0, 512, 1024, 1536, 2048). Each algorithm improved on 7/10 seeds; the predeclared gate was at least 8/10 strictly positive final-minus-initial gains and a positive median. A failed gate means inconclusive/inconsistent learning under this particular budget, not a demonstrated algorithmic bug or a universal learning failure.

| Algorithm | Positive seeds | Median gain | Mean gain | 95% t interval for mean gain | Result |
| --- | ---: | ---: | ---: | --- | --- |
| tqc | 7/10 | +2.199655 | +1.332015 | [-2.964784, +5.628814] | FAIL |
| rnd | 7/10 | +0.331273 | +0.383251 | [-1.447391, +2.213893] | FAIL |

The t intervals are exploratory (ten seeds, normality approximation), cross zero, and do **not** demonstrate a positive expected gain. Differences between a small positive median and large between-seed variance must not be mistaken for a learning pass. There is no cross-implementation comparison or real robotics claim.

## Per-seed final return gains

| Seed | TQC gain | RND-PPO gain |
| ---: | ---: | ---: |
| 11 | +1.393913 | -0.963236 |
| 12 | +5.599415 | +4.029523 |
| 13 | +4.954608 | +0.233098 |
| 14 | +11.661850 | +0.125540 |
| 15 | -7.632959 | +2.077873 |
| 16 | +2.395183 | +0.429447 |
| 17 | -3.931499 | -2.765631 |
| 18 | -7.050846 | -4.314649 |
| 19 | +2.004128 | +2.450570 |
| 20 | +3.926355 | +2.529977 |

## Integrity and methodology

- Verified 16 new Tesla T4 runs (seeds 13–20 for both algorithms): each log contains all five evaluation checkpoints, nonzero optimizer updates, finite evaluation values/losses, nonzero fixed-input policy-output probe change, `PE41_HEALTH_DONE`, and `PE41_MORE_EXIT ... status=0`.
- Earlier seeds 11–12 are independently preserved in the verified `extended-evidence.tar.gz`. Both algorithms have complete five-checkpoint traces on all ten seeds.
- Every TQC run reports 1,548 optimizer updates and every RND-PPO run reports 2,368 counted updates under this harness. RND-PPO counting includes the PPO and predictor steps; counts are **not** directly comparable between algorithms.
- The policy-output probe difference is not a raw weight norm; it does not independently prove parameter gradient correctness.
- Held-out episode RNG is separated from training RNG, but the same fixed evaluation seeds are reused across learning checkpoints; the ten **training seeds** are the unit of replication.
- GPU: Tesla T4, 580.82.07, 15360 MiB. The corrected CUDA binary SHA-256 is `6d75e19e6195838d38565477776c2afb3fc584b277b2b2c9fb6f78435c7477b8`; isolated runtime archive SHA-256 is `df44e410b77d31806e6c4c55e949bf4171c946dc78f32b14a11f5bc32e8801da`.
- Existing baseline `3d11f8d15d3dbd4f82413663734e76cfd56d5396` plus uncommitted PE-38/39/40/41 changes; branch `perf/PE-41-burn-baselines`.

## Reproduction

Build `cargo build --release --locked -p gen-burn --example pe41_health --features cpu,rl,cuda`, then upload this binary and `glibc-runtime.tar.gz` into a Colab Tesla T4 session. Extract the glibc archive into `/content/pe41_runtime` and use the isolated loader rather than overriding the Colab OS loader globally. The original session script is at `artifacts/runs/pe41-learning-health-t4/tqc-rnd-tenseed-v2.ipy`. The per-run command is:

```bash
P="/content/pe41_runtime:/usr/lib/x86_64-linux-gnu:/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/cuda/compat"
env LD_LIBRARY_PATH=/usr/local/cuda/compat /content/pe41_runtime/ld-linux-x86-64.so.2 \
  --library-path "$P" /content/pe41_health --algo tqc --seed 13 \
  --steps 2048 --eval-every 512 --device cuda
```

Change `--algo` to `rnd` and seed to cover 13–20, plus reuse the earlier 11–12 pilot run logs. No local training was performed.

## SHA-256 evidence manifest

- `artifacts/runs/pe41-learning-health-t4/extended-evidence.tar.gz`: `8853018ccd0801c7e97e12141ce2da6bc6068f3f2ce06ac2c6d5b1f7cfbbc6e3`
- `artifacts/runs/pe41-learning-health-t4/extended-metrics.csv`: `9ae94f937c11cb92cf1df5590d6004d39d0b28071a0fee2cea5fbc8b1e5c434a`
- `artifacts/runs/pe41-learning-health-t4/tenseed-rnd-tqc-evidence.tar.gz`: `f86f2609e47788666f268bf46c47d563fe8b59ff2d3b5c921289ee47c67dd899`
- `artifacts/runs/pe41-learning-health-t4/tenseed-rnd-tqc-metrics.csv`: `72b92d5d2a34ff5d1c63e6f02293d9c157547b67f94b999149340376a21c1406`
- `artifacts/runs/pe41-learning-health-t4/tenseed-rnd-tqc-all-metrics.csv`: `91a833985e4636fc382891869fe9074ffa5da97117fa0a4ad1af2bbe53422d60`
- `artifacts/runs/pe41-learning-health-t4/hardware-rnd-tqc.txt`: `e2aec87f4a2bfb16a6029693b126aa27a93459ae3dd523c15d1d026c30997582`
- `artifacts/runs/pe41-learning-health-t4/binary-hashes-rnd-tqc.txt`: `98f828b875fa918e54d0e7a2884464d65f34530a1bb0ec4520cc9c3da9593da4`

## Next diagnosis

1. Inspect per-checkpoint return curves for instability, reward/observation scaling, replay warmup, learning rates, policy normalization and critic/predictor gradients; write CPU reference tests if a concrete bug is identified.
2. Use a **separately registered longer-budget** experiment if investigating whether 2048 steps are simply insufficient. Keep the failed EXP-046 gate unchanged; do not adjust its threshold post hoc.
3. Compare matched implementations and baselines before claiming algorithmic correctness or robotics quality.

## Scope and rollback

EXP-045 remains valid only for QDagger and PPG. After this run, four of the nine PE-41 algorithms have ten-seed health results: two pass and two fail; five have only two-seed screens. No source changes, commits, or merges were required for EXP-046. Preserve the uncommitted PE-38/39/40 worktree.
