# PE-35: reusable PPO scratch screen

Optional ppo-scratch feature uses the existing NetScratch API for actor and critic training. Allocate lazily, reuse compatible buffers, grow when required, invalidate on checkpoint load. Eliminate per-sample mean allocation and skip unused input gradients. No changes to PPO hyperparameters, reduction order or checkpoint format. Rollout and environment allocations are outside this experiment.

Compare reference, exact-cpu and exact-cpu+ppo-scratch using the same source commit, native compiler flags and W7 protocol. Diagnostic seeds 1 and 4; sequential reversed order across seeds. Require all checkpoint hashes and individual episode returns to match historical reference. Combined screening target >=1.20x median paired training speedup versus reference, with positive median incremental speedup versus AVX2 alone. This is an exploratory screen, not sustained performance acceptance or independent learning certification. No feature promotion.

## Results

All six runs completed exactly 1,000,000 training transitions each. All 66 checkpoints and 1,980 evaluation episode returns matched historical reference. Median combined speedup: 1.253870x. Median incremental speedup over AVX2 alone: 1.102695x. Both diagnostic seeds pass the combined 1.20x target. This is a screening pass only; no formal sustained throughput, regression, or independent multi-seed acceptance claim. Both features remain default-off. Artifacts: artifacts/runs/pe35-ppo-scratch-1797083115/results/.

| Seed | Reference transitions/s | AVX2 transitions/s | Combined transitions/s | Combined speedup |
|---|---:|---:|---:|---:|
| 1 | 47472.47 | 52630.83 | 58590.91 | 1.234208x |
| 4 | 46293.32 | 53981.79 | 58956.02 | 1.273532x |
