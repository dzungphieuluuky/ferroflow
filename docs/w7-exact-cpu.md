# PE-35: order-preserving CPU kernel screen

The optional exact-cpu feature accelerates additive weight and input gradients with AVX2 on supported x86_64 hosts. The vector lanes represent independent destination elements. Each destination retains the original accumulation order and separate rounded multiplication/addition. No FMA substitution or fast-math is permitted. Noneligible shapes and unsupported architectures retain reference kernels. Existing GEMM dispatch has precedence when explicitly enabled.

Correctness gates: finite-input bitwise parity for 234 width/row/stride combinations, repeated accumulation with nonzero initial gradients and scalar tails; checked bounds; existing regression tests; identical full W7 checkpoint bytes and episode returns versus both current and historical reference binaries on diagnostic seeds 1 and 4.

Screening target: median paired training throughput speedup >= 1.20x, exact numerical parity required. Four sequential runs in AB/BA order, using the existing W7 budget and independent evaluation protocol. These selected seeds and short training durations are not formal release acceptance or a new independent learning screen. Preserve all results, regardless of outcome. Default feature set unchanged.

## AVX2 screen results

All four runs valid. Both candidates reproduced every historical checkpoint and episode return exactly. Median paired speedup 1.187306x, below the 1.20x target. Individual speedups 1.102301x and 1.272311x. The feature remains optional. Next isolate reusable PPO scratch buffers. Artifacts: artifacts/runs/pe35-exact-avx2-1797082862/results/.
