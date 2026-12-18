# PE-54 CPU algorithm audit

EXP-051 · 2026-12-15 · **FAIL** against the zero-failure target. Source and candidate both use f86cd995d04032b24a9158b20166c22a70adf4ef. Only the audit records changed. No performance comparison, policy promotion or W7 learning decision.

## Reproduced findings

1. **Native PPO and DPPO can corrupt training state on a clipped positive advantage.** In [PPO](https://github.com/dzungphieuluuky/ferroflow/blob/f86cd995d04032b24a9158b20166c22a70adf4ef/rust/src/backend.rs#L230) and [DPPO](https://github.com/dzungphieuluuky/ferroflow/blob/f86cd995d04032b24a9158b20166c22a70adf4ef/rust/src/gen_policy.rs#L288), an f32 exponential overflows before clipping. Multiplying infinity by the zero activity mask produces NaN. With advantage 1, clip 0.2, learning rate 0.0003 and old log probability set to current minus 100, both reported infinite KL and failed their parameter and optimizer finiteness checks after one update. PPO still reported loss −1.2. A gap of 5 gave KL 142.41316 and finite state in both. This stress input was injected. The short training runs did not demonstrate its frequency. Reject invalid updates before mutating optimizer state and branch on the clipped region before exponentiation. Code inspection shows the same unbounded exponential in Burn: [Gaussian PPO](https://github.com/dzungphieuluuky/ferroflow/blob/f86cd995d04032b24a9158b20166c22a70adf4ef/crates/gen-burn/src/ppo_backend.rs#L190) exponentiates delta before clipping, and the same gap of 100 makes KL infinite and trips the finiteness assert at lines 225-230. [PPG](https://github.com/dzungphieuluuky/ferroflow/blob/f86cd995d04032b24a9158b20166c22a70adf4ef/crates/gen-burn/src/ppg_backend.rs#L226) and [recurrent PPO](https://github.com/dzungphieuluuky/ferroflow/blob/f86cd995d04032b24a9158b20166c22a70adf4ef/crates/gen-burn/src/recurrent_ppo.rs#L271) also exponentiate before clipping. These Burn stress inputs were not executed.
2. **Native DPPO scores impossible final transitions.** [Sampling](https://github.com/dzungphieuluuky/ferroflow/blob/f86cd995d04032b24a9158b20166c22a70adf4ef/rust/src/gen_policy.rs#L228) uses zero noise at index 0. [Scoring](https://github.com/dzungphieuluuky/ferroflow/blob/f86cd995d04032b24a9158b20166c22a70adf4ef/rust/src/gen_policy.rs#L248) and [updating](https://github.com/dzungphieuluuky/ferroflow/blob/f86cd995d04032b24a9158b20166c22a70adf4ef/rust/src/gen_policy.rs#L279) use variance 0.0001. A one-step policy with seed 11, dimensions 1/1, width 8, observation 0.2 and initial noise 0.3 gave the same output on all 1,024 repeats. Its log density was 3.6862316 and shifting that output by 0.01 still gave 3.1862326. Exclude deterministic steps from likelihood updates or use a consistent stochastic rollout. The existing ratio test checks index 3. The separate reference bandit uses stochastic transitions.
3. **Vector TD3, QF3 and SAC silently round up budgets.** [TD3 and QF3](https://github.com/dzungphieuluuky/ferroflow/blob/f86cd995d04032b24a9158b20166c22a70adf4ef/rust/src/td3.rs#L180) and [SAC](https://github.com/dzungphieuluuky/ferroflow/blob/f86cd995d04032b24a9158b20166c22a70adf4ef/rust/src/sac.rs#L155) execute full batches. Two counting environments recorded four steps for a budget of four and six for five on each trainer. Reject nondivisible budgets as PPO does or account for a partial batch. Use divisible budgets for comparisons.
4. **[Masked reduction](https://github.com/dzungphieuluuky/ferroflow/blob/f86cd995d04032b24a9158b20166c22a70adf4ef/crates/gen-objectives/src/lib.rs#L253) overflows before averaging.** Two valid 2e38 values returned positive infinity. The mean fits in f32. Divide in f64 before casting. The control with two ones returned one. Code inspection shows [Burn masked_reduce](https://github.com/dzungphieuluuky/ferroflow/blob/f86cd995d04032b24a9158b20166c22a70adf4ef/crates/gen-burn/src/lib.rs#L213) also sums in f32 and returns infinity for the same two 2e38 values. This Burn input was not executed.
5. **[Gaussian MMD](https://github.com/dzungphieuluuky/ferroflow/blob/f86cd995d04032b24a9158b20166c22a70adf4ef/crates/gen-eval/src/lib.rs#L28) can report identical distributions for distinct points.** For singletons [0] and [1], dimension 1, bandwidth 1 gave 0.8870956434. Bandwidth 1e-200 gave zero instead of approximately √2. Squaring the bandwidth underflows, the diagonal kernel becomes NaN and the final maximum hides it. Scale distances before squaring or reject unsupported bandwidths.

## Coverage and evidence

Two Colab CLI CPU kernels, Intel Xeon 2.20 GHz, Linux 6.6.159+ x86_64, glibc 2.39. Rust 1.100.1. Checked CPU device and SHA-256 before execution. Both sessions were released. Formatting and strict workspace Clippy passed. The workspace passed 101 tests. A first remote CLI test failed to find the Cargo-built binary at its absolute path. The workspace rerun routed 79 tests to Colab (`ferroflow` 58, `math` 9, `policies` 4, `robotics` 8) and ran 22 locally (`continuous` 6, `ferroflow_runtime` 5, `ferroflow_kernels` 3, `xtask` 7, `target_kl` 1) on an AMD Ryzen 7 PRO 7840U. The runner routes binaries by name prefix, not only training tests. Burn CPU RL passed 56 plus two example tests. Native exact-cpu with ppo-scratch passed 63 and gemm-threaded with gemm-diagnostics passed 64. These counts overlap.

The suites include GAE and timeout handling, replay, policy gradients, Bellman targets, projection, quantile trimming, recurrent resets, relabeling, FPO surrogate derivatives, diffusion and flow BC, ODE/SDE and DDPM/DDIM sampling, guidance, distillation, evaluation, robotics transforms, runtime parity and batching. Coverage varies from smoke checks to independent numerical references. No exhaustive proof, GPU, MuJoCo, external Python comparisons, sanitizer run or full training gate.

### Held-out return changes

All 19 processes exited successfully. Checked endpoint arithmetic and finiteness separately. Training diagnostics use seed 11 unless specified. Scores across tasks have different scales.

| Implementation | Budget | Final minus initial |
|---|---|---|
| Native | 4,096 steps | DQN −59.1875, TD3 −17.9053, SAC +107.6593, QF3 −7.6855, PPO +0.6630, FPO +1.4274, FPO++ +5.0799 |
| VRPI | 8,192 pretraining then 4,096 | 0.0000, zero accepts |
| Burn CPU | 2,048 steps | A2C +0.6668, HER +35.1250, DDPG −3.7461, C51 +55.4375, recurrent PPO +22.9375, PPG +13.0000, QDagger +431.8750, RND −0.9632, TQC +1.5465 |
| Burn FPO++ | 8,192 steps, two evaluation episodes | −0.4323 |
| Reference bandits | 2,000 updates, 512 evaluations, seeds 1–5 | All 30 improved. Median changes for diffusion +1.0000, flow BC +1.0000, DPPO +1.0032, FPO +0.9776, FQL +0.9964, DSRL +0.9158 |

Burn Gaussian PPO was checked through native parity and update tests. Single-seed declines alone cannot establish an implementation bug.

## Local evidence and replay

The ignored directory below holds the exact probes, manifests, builds, raw logs and checks. These commands use the retained bundles in this checkout with two fresh CPU sessions. The first bundle includes the path-dependent CLI test described above. Run the workspace with the recorded Cargo runner while the first session is live.

```bash
d=artifacts/runs/pe54
colab new -s pe54
colab new -s pe54-health
colab upload -s pe54 "$d/tests.tar.gz" /content/tests.tar.gz
colab exec -s pe54 --timeout 1200 -f "$d/run.py"
CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="python3 $PWD/$d/runner.py" cargo test --workspace
for name in probe extra; do
  colab upload -s pe54 "$d/$name" "/content/pe54/$name"
  colab exec -s pe54 -f "$d/$name.py"
done
colab upload -s pe54-health "$d/health.tgz" /content/health.tgz
colab exec -s pe54-health --timeout 1200 -f "$d/launch.py"
colab download -s pe54-health /content/health.jsonl "$d/health.jsonl"
(cd "$d" && python3 check.py)
colab stop -s pe54
colab stop -s pe54-health
```

Rollback requires dropping only the PE-54 report and tracker entries. Preserve the raw evidence for comparison when repairing these failures.
