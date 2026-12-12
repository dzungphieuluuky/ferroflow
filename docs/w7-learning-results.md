# PE-35: W7 HalfCheetah learning results

Decision: INCONCLUSIVE for preregistered learning non-inferiority. All ten runs valid. Retain GEMM as experimental, disabled by default.

Experiment source: e4a2f084e6191b5f96e8d50693bd2723d63541f7. Runner: d48d7f9. Protocol: docs/w7-learning-protocol.md.

Local artifacts: artifacts/runs/pe35-w7-full-1797081957/.

| Seed | Default return | GEMM return | Difference | Default steps/s | GEMM steps/s | Speedup |
| - | -: | -: | -: | -: | -: | -: |
| 1 | 1489.48 | 750.52 | -738.96 | 50845 | 95587 | 1.880x |
| 2 | 1059.43 | 1119.32 | +59.89 | 49325 | 91806 | 1.861x |
| 3 | 1175.88 | 1148.34 | -27.55 | 51660 | 93238 | 1.805x |
| 4 | 1181.68 | 748.01 | -433.67 | 46820 | 91933 | 1.964x |
| 5 | 1021.58 | 1040.08 | +18.50 | 42485 | 91909 | 2.163x |

## Preregistered analysis

- Mean paired return difference: -224.357; 95% bootstrap CI [-526.410165609, 25.849401490800027].
- Median paired return difference: -27.547.
- Non-inferiority requires lower bound >= -50; not satisfied.
- Median paired speedup: 1.880x; 95% bootstrap CI [1.8048207015679545, 2.1633280979274065].
- Median normalized learning AUC difference: -30.214.
- Median learning gain: {'default': 1176.354276854, 'gemm': 1040.5407181609999}.
- Leave-one-seed-out mean differences: {'1': -95.7059938235, '2': -295.41965331225003, '3': -273.55912199474994, '4': -172.02744827425002, '5': -285.07146000025}.
- 1,000,000 training transitions, 15,628 optimizer updates and 330 independent evaluation episodes per run.
- All five default policies and three GEMM policies reached return 1000. GEMM was faster to the target in all three jointly successful pairs. Two GEMM runs were censored.
- Training throughput excludes evaluation, checkpoint serialization and observer diagnostics.
- Identical initial checkpoint hashes were verified within each pair.
- Five-seed screen only; no release claim, no confirmed learning non-inferiority, no completed formal PE-34 protected-workload acceptance.

## Follow-up diagnostic

Repeat seed 1 on both original binaries with unchanged training configuration. Compare every checkpoint hash and evaluation point against the original run. Seed 1 is selected for diagnosis because it has the largest observed return difference; it is not a new confirmatory sample. Investigate rollout versus update numerical differences only after assessing reproducibility.

## Reproducibility diagnostic result

Both original seed-1 binaries reproduced all 11 checkpoint hashes and all 330 episode returns exactly. Original and repeated final returns were 1489.483401185 (default) and 750.523699074 (GEMM). Same-binary nondeterminism was not observed. Artifacts: artifacts/runs/pe35-repro-1797082270/. This is one selected diagnostic seed, not a general determinism guarantee.
