# W7 phase-specific GEMM diagnostic

Hypothesis: separating rollout inference from PPO update acceleration identifies a more favorable speed-quality tradeoff. Compare off, update-only, rollout-only and full GEMM using the same diagnostic executable. The scope covers rollout actions, values and bootstrap values, or all PPO update forward/backward operations respectively. Scalar evaluation remains below the GEMM dispatch threshold.

Diagnostic seeds 1 and 4 are selected because they had the largest negative paired return differences in EXP-026. This is exploratory, not an independent non-inferiority experiment. Preserve all eight results. Keep the exact existing W7 training budget, hyperparameters, evaluation seeds and checkpoints. Compare off/full checkpoint hashes to the historical binaries; report any compiler-induced divergence and use the within-binary controls for comparisons. Do not promote a mode based on these two selected seeds. Any promising mode requires a frozen independent validation protocol and new training seeds.

The gemm-diagnostics Cargo feature adds scoped thread-local routing. Ordinary default and gemm builds do not include the diagnostic routing check. No production dispatch or default-backend change.
