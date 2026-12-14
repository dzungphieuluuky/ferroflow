# PE-41 CUDA learning-health validation (EXP-045)

## Decision and boundaries

**Pass: narrow 2048-step, ten-seed held-out learning-health gate for QDagger and PPG on CartPole.** Both have 10/10 positive final-minus-initial evaluation return gains, with positive medians. **Not a PE-41-wide learning pass**: A2C, C51, DDPG, HER, recurrent PPO, RND and TQC have no ten-seed learning validation. This does not establish robotics generalization, wall-clock performance, algorithmic parity, or superiority over a matched baseline. QDagger uses a hand-coded heuristic teacher, not a frozen learned expert. HER evaluates on synthetic ToyReach, not a robotics goal benchmark.

## Ten independent training seeds (2048 steps each)

| Algorithm | Positive final gains | Median gain | Mean gain | Minimum gain | Maximum gain | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| qdagger | 10/10 | +421.312500 | +384.256250 | +133.125000 | +490.625000 | PASS (narrow gate) |
| ppg | 10/10 | +14.687500 | +16.687500 | +7.687500 | +35.812500 | PASS (narrow gate) |

Each evaluation uses 16 fixed held-out episode seeds separate from the training RNG; held-out episodes are reused between checkpoints for a given training seed. Return gain compares the same evaluation setup at step 0 and step 2048. Each logged trainer reports nonzero optimizer updates, finite losses and a nonzero fixed-input policy-output probe difference; the probe is **not a raw parameter norm**, and does not independently establish gradient correctness. Positive return gain alone is not a reliable improvement significance test. The acceptance rule for this *exploratory* gate was at least 8/10 strictly positive final gains and positive median gain, not statistical equivalence or environment score thresholds.

| Training seed | QDagger gain | PPG gain | QDagger updates | PPG updates |
| ---: | ---: | ---: | ---: | ---: |
| 11 | +431.875000 | +13.000000 | 1548 | 76 |
| 12 | +410.750000 | +19.312500 | 1548 | 76 |
| 13 | +490.437500 | +12.062500 | 1548 | 76 |
| 14 | +490.375000 | +10.750000 | 1548 | 76 |
| 15 | +332.187500 | +35.812500 | 1548 | 76 |
| 16 | +490.625000 | +16.250000 | 1548 | 76 |
| 17 | +224.812500 | +13.125000 | 1548 | 76 |
| 18 | +464.187500 | +17.562500 | 1548 | 76 |
| 19 | +374.187500 | +21.312500 | 1548 | 76 |
| 20 | +133.125000 | +7.687500 | 1548 | 76 |

## All-nine short health screen, 512 training steps

| Algorithm | Seed 11 gain | Seed 12 gain | Positive seeds |
| --- | ---: | ---: | ---: |
| a2c | +0.358644 | -0.296337 | 1/2 |
| c51 | +0.000000 | +1.312500 | 1/2 |
| ddpg | -2.414353 | -2.400053 | 0/2 |
| her | -3.375000 | -0.750000 | 0/2 |
| ppg | +8.000000 | +3.625000 | 2/2 |
| qdagger | +184.062500 | -0.125000 | 1/2 |
| recurrent-ppo | +1.937500 | +0.000000 | 1/2 |
| rnd | +1.084485 | +2.267254 | 2/2 |
| tqc | +1.103019 | +2.872873 | 2/2 |

At 512 steps, two-seed screening is a **pipeline sanity test only**. It does not support a learning-health pass for the seven algorithms without ten-seed confirmation; the negative DDPG and HER short-run gains warrant additional diagnosis.

## Two-seed extended probes, 2048 training steps

| Algorithm | Seed 11 gain | Seed 12 gain | Validation status |
| --- | ---: | ---: | --- |
| ppg | +13.000000 | +19.312500 | 10-seed pass with follow-up |
| qdagger | +431.875000 | +410.750000 | 10-seed pass with follow-up |
| rnd | -0.963236 | +4.029523 | Only two seeds, no gate |
| tqc | +1.393913 | +5.599415 | Only two seeds, no gate |

## Binary provenance and checkpoint correction

- Git baseline `3d11f8d15d3dbd4f82413663734e76cfd56d5396` plus pre-existing uncommitted PE-38/39/40 and current PE-41 changes; branch `perf/PE-41-burn-baselines`.
- GPU: Tesla T4, 15,360 MiB, NVIDIA driver 580.82.07, Google Colab; Rust/Burn CUDA binary launched through an isolated glibc 2.43 loader on the older Colab system runtime.
- Seeds 11 and 12 use the first 2048-step CUDA binary and have full intermediate checkpoints for PPG but only initial and final for QDagger: a missing-parentheses observer cadence error suppressed QDagger middle observations.
- Seeds 13–20 use verified corrected CUDA binary SHA-256 `6d75e19e6195838d38565477776c2afb3fc584b277b2b2c9fb6f78435c7477b8`, with all 5 requested checkpoints for QDagger and PPG. The checkpoint fix changes observation scheduling, not the intended gradient updates; nevertheless mixing two binary builds is a comparability limitation.
- Corrected checkpoint condition is centralized in `should_observe_checkpoint`; deterministic unit test covers 512-step spacing, final-only evaluation, and a non-multiple final step. A regression to the previous cadence expression would fail that test.
- Source checks: `cargo fmt --all -- --check`, focused `cargo test --locked -p gen-burn --features cpu,rl qdagger_backend`, and `cargo clippy --locked -p gen-burn --features cpu,rl --all-targets -- -D warnings` passed before full regression.

## Reproduction

Build on a CUDA-capable Linux toolchain:

```bash
cargo build --release --locked -p gen-burn --example pe41_health --features cpu,rl,cuda
```

On Colab T4, upload `pe41_health` and `glibc-runtime.tar.gz` to `/content/` and extract the latter into `/content/pe41_runtime`. Run this command inside Colab (do **not** globally override glibc paths):

```bash
P="/content/pe41_runtime:/usr/lib/x86_64-linux-gnu:/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/cuda/compat"
env LD_LIBRARY_PATH=/usr/local/cuda/compat /content/pe41_runtime/ld-linux-x86-64.so.2 \
  --library-path "$P" /content/pe41_health --algo qdagger --seed 13 \
  --steps 2048 --eval-every 512 --device cuda
```

Run `--algo ppg` and seeds 11–20 likewise. Original Colab launcher: `artifacts/runs/pe41-learning-health-t4/ten-seed-v2.ipy`. All 16 new logs have final `PE41_TENSEED_EXIT ... status=0`; first 8 extended and 18 initial logs were also preserved. The previous Colab session expired; the new session was independently verified inactive after evidence retrieval.

## SHA-256 evidence manifest

- `artifacts/runs/pe41-learning-health-t4/screen-evidence.tar.gz`: `415ea7b8b981dfe9614695b3c1d6d8a54031d9f93a1185cc3f4c57f0c9da5286`
- `artifacts/runs/pe41-learning-health-t4/screen-metrics.csv`: `08b35e86c79f76af8fe174b6b68a9d88a6f78f0d5e7461abc13878baa9c3245b`
- `artifacts/runs/pe41-learning-health-t4/extended-evidence.tar.gz`: `8853018ccd0801c7e97e12141ce2da6bc6068f3f2ce06ac2c6d5b1f7cfbbc6e3`
- `artifacts/runs/pe41-learning-health-t4/extended-metrics.csv`: `9ae94f937c11cb92cf1df5590d6004d39d0b28071a0fee2cea5fbc8b1e5c434a`
- `artifacts/runs/pe41-learning-health-t4/tenseed-v2-evidence.tar.gz`: `0538a8ca0135487565ac2a805953167406e2567301486c8d9fa1b3d440b115fe`
- `artifacts/runs/pe41-learning-health-t4/tenseed-v2-metrics.csv`: `6c2aecef5a49c9fc3982b453bb940665aa9e116bc4db8c430d118fd6c733ee13`
- `artifacts/runs/pe41-learning-health-t4/tenseed-all-metrics.csv`: `1e64c457666462cb381b23780277d79d5f1d793e08da335e2dcec340b0c78f41`
- `artifacts/runs/pe41-learning-health-t4/hardware-v2.txt`: `e2aec87f4a2bfb16a6029693b126aa27a93459ae3dd523c15d1d026c30997582`
- `artifacts/runs/pe41-learning-health-t4/remote-sha256-v2.txt`: `98f828b875fa918e54d0e7a2884464d65f34530a1bb0ec4520cc9c3da9593da4`

Evidence is saved locally in gitignored `artifacts/runs/`, not committed as checkpoints or heavy archives. `tenseed-all-metrics.csv` is the 20-row consolidated summary. CUDA teardown warnings from the earlier prototype EXP-044 remain an independent lifecycle concern, not evidence of a learning pass.

## Final regression verification

- `cargo fmt --all -- --check`: pass.
- `cargo clippy --workspace --all-targets -- -D warnings`: pass.
- `cargo test --workspace`: pass, including documentation tests.
- `cargo test --locked -p gen-burn --features cpu,rl`: pass, 30 unit and 8 integration tests.
- QDagger observer cadence regression: pass, verifying interval and final-step checkpoints; no local training was run.
- EXP-045 JSON record validated; the Colab T4 session was confirmed inactive after retrieval.

## Pending gates

1. Expand A2C, C51, DDPG, HER, recurrent PPO, RND and TQC to at least ten independent seeds and realistic convergence budgets. Investigate the DDPG and HER early negative gains before accepting learning health.
2. Match environment dynamics, budgets, observation/action conventions, baselines and confidence intervals before cross-implementation comparisons.
3. Replace heuristic QDagger expert with trained frozen expert, and synthetic HER goal task with robotics benchmarks before robotics claims.
4. Investigate the previously observed CUDA teardown failures and verify synchronized sustained throughput separately.

## Rollback

Only revert PE-41-specific instrumentation and test changes if abandoning this experiment. Do not reset or overwrite the pre-existing PE-38/39/40 worktree. No commit or merge performed.
