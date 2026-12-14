# PE-38 · Burn flow inference parity

EXP-038 uses `3d11f8d15d3dbd4f82413663734e76cfd56d5396` as Bprev and
the working tree on `perf/PE-38-burn-flow` as candidate. The checkout
omits ROADMAP.md. The handoff follows §7 from `80bfc79`.

## Scope and decision rule

Burn owns trainable weights, autodiff, optimization and device selection.
The prepared inference path takes a frozen snapshot of that same FlowMlp
and caches sine and cosine tensors across requests. Direct Euler evaluates
the clock at each step. Both paths pack latent, time and observation in
FFIF order. Native inference retains the original eight-lane FP32 reduction
and SiLU in the dependency-free ferroflow-kernels crate. Both imports check
the same layer geometry.

Accept numerical parity if every value is finite and maximum absolute
error against direct Burn Flex is at most 1e-4. Other devices compare with
their own direct Burn output. The native result provides a common reference.
Keep prepared inference opt-in. No speed or learning decision follows from
a single process. No custom hardware path was selected.

## Fixture and reproduction

W4 SHA-256 `81aaddf56d1ce89f27ed7773184239fd8975acd4d9a2695af09fef473aff554f`.
The diagnostic reads the registry dimensions at compile time. Seed 42,
64 observations, two hidden layers of width 64, 8 rows, 16 steps of 16
actions each and 8 Euler evaluations. Both observation and injected noise
arrays use `(i % 101) as f32 / 50.0 - 1.0` in row-major order. The existing
xtask velocity benchmark uses only act_dim for the output. Its timings are
incompatible with this full-horizon fixture.

```sh
cargo run --release --locked -p gen-burn --features cpu --example burn_lab -- cpu w4 /tmp/pe38-native.bin
sha256sum /tmp/pe38-native.bin
cargo run --locked -p gen-burn --features wgpu --example burn_lab -- integrated w4
cargo run --locked -p gen-burn --features cubecl-cpu --example burn_lab -- cubecl-cpu w4
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo clippy -p gen-burn --features cpu,rl --all-targets -- -D warnings
cargo test --locked -p gen-burn --features cpu,rl
RUSTC_BOOTSTRAP=1 RUSTFLAGS="-Zsanitizer=address" cargo test --target x86_64-unknown-linux-gnu -p ferroflow-kernels -p ferroflow-runtime --quiet
```

## Evidence

AMD Ryzen 7 PRO 7840U, Radeon 780M, Linux 7.0.0-44-generic x86_64,
29 GiB RAM, CPUs 0–15, Rust 1.100.1, Burn 0.22.0. Native output SHA-256
before and after extraction was
`f6120b2c65b3e152e0de698be291aacd71493cab2238cc36352b9a4bf70f14b1`.
Local run directory `artifacts/runs/pe38-3d11f8d/` contains raw CSV host
times for six requests per path and the manifest. First calls include
lazy execution setup. Schedule preparation is timed separately. No
paired confidence interval, utilization profile or tail gate was measured.

| Backend | Profile | Prepared vs direct max abs | Native vs direct max abs | Schedule prep ns |
|---|---|---:|---:|---:|
| Flex | release | 0 | 1.7881393e-7 | 10049 |
| CubeCL CPU | dev | 0 | 1.1920929e-7 | 14612464 |
| Integrated WGPU | dev | 0 | 1.7881393e-7 | 6713409 |

**ACCEPT for parity only.** All 2,048 values were finite per request.
CUDA BLOCKED on this host. Formatting and both Clippy checks passed,
along with 79 workspace tests, 14 Burn CPU/RL tests and 9 sanitizer tests.
The RL tests cover gradient and optimizer parity. Paired learning quality
remains unmeasured. Next measure paired release performance and profile
end-to-end time before choosing a specialized path.

For immediate fallback use `sample_from_noise`. To roll back the full change,
revert PE-38 as a unit to the Bprev versions, including the workspace and lockfile.
