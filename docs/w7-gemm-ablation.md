# W7 phase-specific GEMM diagnostic

Hypothesis: separating rollout inference from PPO update acceleration identifies a more favorable speed-quality tradeoff. Compare off, update-only, rollout-only and full GEMM using the same diagnostic executable. The scope covers rollout actions, values and bootstrap values, or all PPO update forward/backward operations respectively. Scalar evaluation remains below the GEMM dispatch threshold.

Diagnostic seeds 1 and 4 are selected because they had the largest negative paired return differences in EXP-026. This is exploratory, not an independent non-inferiority experiment. Preserve all eight results. Keep the exact existing W7 training budget, hyperparameters, evaluation seeds and checkpoints. Compare off/full checkpoint hashes to the historical binaries; report any compiler-induced divergence and use the within-binary controls for comparisons. Do not promote a mode based on these two selected seeds. Any promising mode requires a frozen independent validation protocol and new training seeds.

The gemm-diagnostics Cargo feature adds scoped thread-local routing. Ordinary default and gemm builds do not include the diagnostic routing check. No production dispatch or default-backend change.

## Completed ablation results

All eight runs completed, each with 1M training transitions, 330 independent evaluation episodes and 15628 optimizer updates. All four reference/full controls reproduced all historical checkpoint hashes exactly.

| Seed | Mode | Final return | Return difference | Steps/s | Speedup | Normalized AUC |
| - | - | -: | -: | -: | -: | -: |
| 1 | off | 1489.483 | +0.000 | 49303 | 1.000x | 718.027 |
| 1 | update | 826.432 | -663.051 | 81224 | 1.647x | 396.330 |
| 1 | rollout | 611.604 | -877.879 | 41653 | 0.845x | 399.676 |
| 1 | full | 750.524 | -738.960 | 86629 | 1.757x | 530.642 |
| 4 | off | 1181.681 | +0.000 | 49631 | 1.000x | 714.449 |
| 4 | update | 1099.627 | -82.054 | 82387 | 1.660x | 602.338 |
| 4 | rollout | 716.344 | -465.337 | 48617 | 0.980x | 639.537 |
| 4 | full | 748.007 | -433.674 | 85096 | 1.715x | 561.849 |

Update-only retains most acceleration but does not recover reference quality on both selected seeds. Rollout-only provides no compelling speed gain. These selected-seed diagnostics are not confirmatory evidence of general inferiority. No mode is promoted.

Artifacts: artifacts/runs/pe35-ablation-1797082415/results/.

## Follow-up decision

Prioritize order-preserving CPU optimizations over further GEMM phase tuning. Any candidate must pass bitwise forward, backward and optimizer-state parity before a W7 trajectory equivalence experiment. Do not use fast-math, reassociation or unchecked approximate arithmetic. Keep the original GEMM feature optional and retain all negative results.
