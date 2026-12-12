# PE-35: reusable PPO scratch screen

Optional ppo-scratch feature uses the existing NetScratch API for actor and critic training. Allocate lazily, reuse compatible buffers, grow when required, invalidate on checkpoint load. Eliminate per-sample mean allocation and skip unused input gradients. No changes to PPO hyperparameters, reduction order or checkpoint format. Rollout and environment allocations are outside this experiment.

Compare reference, exact-cpu and exact-cpu+ppo-scratch using the same source commit, native compiler flags and W7 protocol. Diagnostic seeds 1 and 4; sequential reversed order across seeds. Require all checkpoint hashes and individual episode returns to match historical reference. Combined screening target >=1.20x median paired training speedup versus reference, with positive median incremental speedup versus AVX2 alone. This is an exploratory screen, not sustained performance acceptance or independent learning certification. No feature promotion.
