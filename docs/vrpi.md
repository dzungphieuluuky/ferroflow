# VRPI on CPU

[FantasticML’s VRPI](https://fantastic-ml.com/tasks/rl-for-flow-policies/claude-opus-5-5/) fine-tunes a flow policy using a clipped critic gradient and an anchor to a verified policy. This Rust adaptation uses one continuous action per decision and the existing state-based velocity network.

## Run

From the workspace root, train a starting policy, fine-tune it and evaluate the saved deployment.

```bash
cargo build --release --locked -p ferroflow
mkdir -p artifacts/runs/vrpi-demo
d=artifacts/runs/vrpi-demo
target/release/ferroflow --algo qf3 --seed 1 --steps 8192 --save "$d/base.bin"
target/release/ferroflow --algo vrpi --seed 1 --steps 24000 --load "$d/base.bin" --save "$d/deployed.bin"
target/release/ferroflow --algo vrpi --load "$d/deployed.bin" --eval-only
python3 scripts/cpu_learning.py --jobs 5 --algos vrpi
```

The CLI defaults to Pendulum. Without `--load`, VRPI runs 8,192 additional QF3 steps before the specified fine-tuning budget. The five-seed harness does this automatically. Single-environment QF3 and VRPI write FFVW flow weights and decoder scale. Matching observation and action dimensions are required. Loading starts a fresh optimizer, replay and verification history. Use the same environment and action bounds. The training CLI uses five Euler steps.

## What is verified

- Replay holds normalized actions. Ten width-32 critics use a mean bootstrap with moving targets. The actor differentiates the minimum critic separately for each row. The velocity residual is clipped at 0.12 and the anchor penalty sums over action coordinates with coefficient 12.5/28. The anchor replaces replay flow matching.
- While calibrating, one episode in four tests the alternative decoder (unit or zero initial noise). With at least three alternative episodes, a two-standard-error difference stops the test early. At 20% of the budget or eight alternative episodes, a half-standard-error advantage suffices. `--keep-decoder` runs the same probes and ignores the switch.
- A frozen collector owns six whole episodes while the learner continues updating. Only a winning collector becomes the deployment. The acceptance threshold is half a standard error and the comparison mean rises a quarter of the winning gap. The critic multiplier starts at 0.5, recovers by 1.5× up to 1 and halves on sustained degradation down to 0.05. A CUSUM restart restores the verified actor, resets its optimizer and remeasures the reference. A partial final window cannot replace the deployment.
- The continuous-return path uses empirical standard errors. `--success-metric` requires binary episode outcomes, bounds the critic target and requires stronger evidence to move the anchor. Pendulum uses continuous returns. The default reward scale is 5 and the learner updates every other step with batches of 64. These CPU settings replace wall-clock scheduling. The CLI accepts `--lr`, `--reward-scale` and `--vrpi-alpha`.

## CPU learning check

The primary metric is median within-seed change in mean return on 32 paired evaluation episodes, using reset seeds 900000–900031 before and after fine-tuning. These episodes never enter replay or the controller. Higher is better. The deployment may differ from the most recent learner. This check measures final returns. The original robotics success-rate AUC benchmark is blocked by missing task environments and pretrained checkpoints.

| Seed | Starting QF3 | VRPI default | Clip 0.5 | Clip 0.5 and keep decoder |
|---|---:|---:|---:|---:|
| 1 | −94.713 | −67.373 | −50.904 | −15.102 |
| 2 | −117.881 | −74.729 | −14.982 | −14.982 |
| 3 | −120.197 | −74.878 | −77.260 | −14.888 |
| 4 | −128.777 | −74.136 | −15.901 | −15.901 |
| 5 | −112.489 | −77.132 | −75.393 | −16.644 |
| Median | −117.881 | −74.729 | −50.904 | −15.102 |

All five defaults improved, with a median paired gain of 43.152. The narrow clip admitted the critic gradient on a median 18.6% of coordinates across logged windows. Widening it raised that fraction to 55.9%. Seeds 1, 3 and 5 switched to zero noise during calibration. At clip 0.5, keeping the original stochastic decoder improved all three while leaving seeds 2 and 4 unchanged. No run triggered a restart. Unit tests cover the restart path.

For this Pendulum setup, the strongest exploratory run used the following command. The settings were chosen on these five seeds, so they need independent validation before generalizing. The comparison measures fine-tuning against the same frozen base. It does not establish an advantage over spending the additional budget on QF3.

```bash
target/release/ferroflow --algo vrpi --seed 1 --steps 24000 --vrpi-alpha 0.5 --keep-decoder
```

## Handoff

PE-09, EXP-015–017. Bprev `760a1f9b291d61d1594e78da35e5e3792bd0a413`, Linux x86_64, Ryzen 7 PRO 7840U, 8 cores and 16 threads, Rust 1.100.1, default CPU release. Repeat the commands above for seeds 1–5, omitting `--keep-decoder` for the middle variant. Local evidence is in `artifacts/runs/vrpi-760a1f9/manifest.json` and `artifacts/runs/learning-1797063048751368710/manifest.json`. The integrated default screen reproduced the pilot scores. Reloading all 15 deployed models reproduced the reported evaluation scores to three decimals. Formatting, strict Clippy and 49 workspace tests passed. No speed comparison or release gate is claimed. The trainer is opt-in. For rollback use the prior revision and its original seven-trainer screen.
