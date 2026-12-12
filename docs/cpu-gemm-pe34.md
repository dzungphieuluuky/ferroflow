# PE-34: Optional CPU SGEMM backend

Decision: INCONCLUSIVE for formal performance acceptance; retain disabled-by-default experimental implementation. Baseline implementation 310ca88; baseline documentation 1e276ac; candidate 61ef3b2; sustained benchmark harness df9ed73.

The matrixmultiply 0.3.11 backend accelerates shared forward, accumulated weight gradients and input gradients. Dispatch requires batch >=16 and input*output >=1024. The dependency-free path remains available. Optional features: gemm and gemm-threaded. Default, GEMM and threaded workspace suites passed 76, 80 and 80 tests respectively, including 121 shape fixtures, accumulation and Adam state comparisons. These do not establish learning non-inferiority.

## Screening results

| Configuration | W3 chunks/s | W2 transitions/s |
| - | -: | -: |
| Default | 23933.6 | 255383.3 |
| GEMM single-threaded | 54735.9 | 486408.8 |
| Threaded GEMM, 1 thread | 55419.8 | 491048.1 |
| Threaded GEMM, 2 threads | 59126.2 | 453201.6 |
| Threaded GEMM, 4 threads | 60167.7 | 460417.7 |

Medians of three independent screening rounds. Best ratios of medians: W3 2.514x and W2 1.923x. Short windows and high variance preclude formal acceptance. Single-threaded GEMM selected for the next learning experiment to avoid simulator-worker oversubscription; not declared globally optimal.

## Protected workload screening

Positive effects represent improvement, including latency reduction.

| Workload | Paired median effect | 95% bootstrap CI | Verdict |
| - | -: | - | - |
| W4 | +4.92% | [-3.74%, +19.74%] | Inconclusive |
| W6 | -15.22% | [-27.91%, +12.77%] | Inconclusive |
| W0 | -0.40% | [-14.87%, -0.12%] | Inconclusive |

## Identical-binary A/A controls

Both arms ran the default binary pinned to CPU 7, SMT siblings 6 and 7. All A/A controls failed the preregistered CV or interval stability requirements. Conditional A/B repetitions were therefore deferred.

| Workload | Median effect | 95% CI | Process CV A/B |
| - | -: | - | - |
| W0 | -1.43% | [-2.52%, +11.16%] | 4.46% / 1.64% |
| W4 | -0.41% | [-1.63%, +0.77%] | 3.49% / 3.17% |
| W6 | -16.67% | [-20.00%, +8.47%] | 13.90% / 3.33% |

CPU frequency variation and environmental load are plausible contributors, not proven causes. Hardware counters unavailable with perf_event_paranoid=4. No system settings modified. W6 remains a consecutive-request microbenchmark, not open-loop serving. Formal 30-second paired throughput campaign and learning gate remain unexecuted.

## Artifacts

Paths relative to the PE-34 worktree (local ignored artifacts):

- artifacts/runs/pe34-screen-1797080620/
- artifacts/runs/pe34-sustained-1797080806/
- artifacts/runs/pe34-protected-1797080907/
- artifacts/runs/pe34-controlled-1797081079/

Build with `cargo build --locked --release -p ferroflow --features gemm`. Threaded variant uses `--features gemm-threaded` and MATMUL_NUM_THREADS. Rollback by omitting both features, or return to 1e276ac. No default change or release speedup claim.
