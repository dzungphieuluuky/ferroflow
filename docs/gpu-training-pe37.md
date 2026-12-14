# PE-37 GPU training optimization

Baseline 05e90a4: EXP-030 and EXP-031. The WGPU rollout performs separate action and value readbacks, one value readback for each timeout, per-step cached CFM readback, and repeated autodiff-to-inference module conversion. Stage A introduces an opt-in batching path. Native and default Burn behavior remain unchanged. Draw all CFM time/noise values at their original locations in the shared driver, then compute old losses before any optimizer update using at most 4096 MC samples per chunk (or one transition if its MC count exceeds the cap). Preserve transition-major order, raw latent actions and timeout bootstrap semantics. Cache valid inference modules only during collection and clear the cache before updates.

Preregistered diagnostic: same 64-lane, seed-42, four-rollout FPO++ configuration as EXP-030, unfenced updates, first rollout excluded. Five independent process pairs per device, alternating reference/candidate order. WGPU primary target median >=1.15x with positive paired 95% bootstrap lower bound on gain; report Flex control, CV, timings and counts. No formal performance claim from these short windows. Require CPU/GPU fixed input parity, including combined sampling, timeout order, deferred CFM and updated policy freshness, plus real environment smoke. Formal learning and performance gates remain open. Reuse the existing local compilation cache to avoid another multi-gigabyte build tree; new example name preserves the PE-36 learning/profile executables.

## Stage A results (EXP-032)

All 20 process runs reparsed successfully. Numerical checks and hardware smoke passed.

| Backend | Median paired speedup | 95% CI | Reference CV | Candidate CV | Screen |
|---|---:|---|---:|---:|---|
| wgpu | 1.1802x | [1.1329030508781095, 1.2213275748771852] | 3.50% | 1.94% | True |
| flex | 1.0937x | [0.8648033213299625, 1.1679136502284007] | 8.97% | 10.74% | False |

Separate critic calls reduced from 259 to 4 and old-CFM calls from 192 to 24 over three measured rollouts. WGPU median critic time 194.39 to 2.65 ms; old CFM 153.89 to 39.87 ms. Update time remains the largest measured phase. This is a short exploratory screen, not a release gate. Preserve the native and unbatched Burn paths. Full learning revalidation remains outstanding.

Artifacts: `artifacts/runs/pe37-batched-rollout-1797088514`.

## Stage B: resident update inputs (preregistered)

Keep one immutable prepared rollout on the training device, including packed CFM path/time/observation features, velocity targets, original observations, old losses and returns. Gather rows by the shared driver's shuffled indices. Keep minibatch advantage normalization on the CPU in its existing arithmetic and order. Never reuse a cache across rollouts; clear it after the final epoch. Opt-in constructor enables Stage A and Stage B together. The logical persistent tensor byte budget is 64 MiB (not a claim about backend allocator or temporary peak usage); unsupported sizes fall back to ordinary uploads. No changes to FP32 optimizer, update count, sampling, RNG draws or policy version. Fixed-input indexed selection, gradient and parameter parity <=1e-5 Flex and <=1e-4 WGPU, including shuffled/duplicate indices, short minibatches and cache invalidation. Real environment smoke on both devices. Primary exploratory metric: median WGPU throughput >=1.10x Stage A, positive paired bootstrap lower bound, same five independent alternating pairs and short diagnostic configuration as EXP-032. Flex reported separately. Learning and formal performance gates remain outstanding.

### Stage B results (EXP-033)

All 20 runs independently reparsed. Workspace 81/81, Flex 13/13, hardware WGPU 3/3 tests passed. All 672 resident GPU gradient/parameter comparisons had zero absolute error.

- wgpu: median 1.011157x, CI [0.9787973085351245, 1.060306430856362], CV 0.0314/0.0250, screen pass False.
- flex: median 0.848010x, CI [0.7524962611767095, 0.9507282871948162], CV 0.0546/0.0624, screen pass False.

Selected learning candidate: `wgpu-batched`. Artifacts: `artifacts/runs/pe37-resident-updates-1797089058`. Neither Stage A nor B is promoted to default.

## PE-37 learning validation (preregistered)

Reuse PE-36: five paired seeds, 204800 training transitions, 1600 updates, 11 snapshots, 30 held-out episodes per snapshot. Compare contemporary unbatched WGPU against Stage A and, only if Stage B passed its incremental performance screen, Stage B. Alternate pair order or balance three-mode order. Require identical initial actor hash and initial episode returns, finite snapshots, exact budgets, positive median learning gain, and paired final-return lower confidence bound >= minus the original fixed margin of 16.2736044. Report AUC, throughput, time-to-target censoring and snapshot parity. Stage B must also pass learning against Stage A. Pendulum screening only, not release or robotics validation.
