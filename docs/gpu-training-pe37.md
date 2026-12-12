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
