# Contributing to FerroFlow

Use rustup with the [pinned toolchain](rust-toolchain.toml). Run the following checks from the workspace root before opening a pull request.

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo xtask bench run --workload W0 --seed 42
```

Keep the default CPU build dependency-light. Gate simulator or GPU changes behind the corresponding Cargo feature. Include a focused regression test with a bug fix.

For training changes, rebuild the release binary and verify the affected algorithms across seeds, plus the Burn backend checks:

```bash
cargo build --release --locked -p ferroflow
cargo test --locked -p gen-burn --features cpu
```

For performance changes, identify the baseline revision, [workload](benchmarks/workloads), hardware, seeds, measurement boundary, and acceptance criteria. Include the reproduction commands, raw results, and limitations in the pull request. Keep generated logs and checkpoints under `artifacts/runs/`.

Follow the [code of conduct](CODE_OF_CONDUCT.md).
