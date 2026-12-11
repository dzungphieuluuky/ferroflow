# 06 — Experimental Landscape: Benchmarks, Metrics, Scaling, and Efficiency

*For a graduate researcher in RL for robotics/scientific discovery. Question: **when a paper claims a policy is better, faster, or more scalable, what was measured, under what protocol, at what cost — and how much should you believe it?** Algorithms evolved (Gaussian PPO $\rightarrow$ diffusion/flow $\rightarrow$ VLAs) faster than measurement practice; most disputes are about saturated benchmarks, underpowered seed counts, untuned baselines, and inference costs reported in the wrong currency.*

**Thesis.** (i) No universal benchmark: each suite tests one competence slice and saturates on it. (ii) Claimed effects are often smaller than evaluation noise unless trials are counted, paired, and aggregated correctly. (iii) Returns to steps/data/compute diminish and can go negative (instability, plateau, collapse), while inference cost scales predictably with NFE — the real frontier is *performance per millisecond and per demonstration*. (iv) This repo's local benchmark (§7) is a microcosm: more expressive, yet worse and slower than repaired PPO on the measured axis.

---

## 1. Benchmark map: what each suite actually tests

Table 1 is the core reference for this slice. Read the "what it tests" column before the "metric" column: most miscomparisons come from importing a conclusion from a suite that does not measure the claimed capability.

**Table 1 — Major benchmarks for RL and robot learning.** Horizon/protocol details are suite conventions, not universal constants; papers vary them (see §3). "Saturation" means reported scores cluster near ceiling so that differences no longer discriminate.

| Benchmark (origin) | Setting / interface | Primary metric(s) | What it actually tests | Known failure modes / limits |
|---|---|---|---|---|
| **MuJoCo/Gymnasium locomotion** (Hopper, HalfCheetah, Ant…; Farama) | State $\rightarrow$ continuous action; dense reward | Return vs. env steps | Online RL efficiency/stability | Reward/version sensitivity; tuned PPO/SAC strong; returns incomparable across tasks |
| **Meta-World** (Yu et al. 2020, arXiv:1910.10897) | MuJoCo Sawyer, 50 tasks; MT50 / ML45/ML10 | Per-task success | Fast acquisition of new short skills | Version drift (fix: Meta-World+ 2025, arXiv:2505.11289); scripted success; short horizon |
| **robosuite/RoboMimic** (Zhu et al. 2020, arXiv:2009.12293) | MuJoCo tasks + human-demo datasets, fixed protocol | Success; offline$\rightarrow$online gap | Reproducible sim manipulation; demo-distribution sensitivity | Sim-specific contact/rendering; demo quality confounds rankings |
| **LIBERO** (Liu et al. NeurIPS 2023, arXiv:2306.03310) | robosuite Franka, language; Goal/Spatial/Object/Long + lifelong | Suite success; fwd/bwd transfer | Transfer across related tasks | Saturates for strong VLAs (§3.3); sim flatters vs. real |
| **CALVIN** (Mees et al. 2022, arXiv:2112.03227) | Language-conditioned chained instructions; ABC$\rightarrow$D | Avg. chain length completed (/5) | Long-horizon composition + new-environment (D) generalization | One failure truncates chain; narrow scene shift |
| **D4RL** (Fu et al. 2020, arXiv:2004.07219) | Fixed offline datasets (MuJoCo, AntMaze, Kitchen…) | Normalized score vs. random/expert | Offline RL: stitching, conservatism | Easy splits saturate; reference expert dataset-specific; offline validation $\neq$ online return |
| **Real-robot protocols** (Diffusion Policy, ACT, SIMPLER…) | Physical arms, scripted initial conditions | Success over $n$ trials; cycle time | Deployment ground truth: contact+latency+safety | Tiny $n$ $\Rightarrow$ wide CIs (§2.2); initial sets rarely shared; hardware drift |

**Complementary suites worth knowing** (not treated in depth here because this slice prioritizes the assigned set): RLBench (100 vision-based tasks with demonstrations), ManiSkill (GPU-parallel manipulation), and Bridge/OXE-style real datasets (§4) used less as benchmarks than as training corpora with held-out robot evaluations.

### 1.1 How to read these suites as a researcher

- **MuJoCo/Gymnasium:** cleanest test of *online RL algorithmics* (dense-reward stability); poor evidence for perception/language/deployment. Winning here shows stability, not generality.
- **Meta-World:** *task-distribution* axis (acquire a new short skill fast); breadth (50 tasks) over realism; version-drift cautionary tale (§3.3).
- **robosuite/RoboMimic** tests *protocol* sensitivity. RoboMimic's contribution is as much methodological (fixed splits, fixed evaluation counts, distribution-shifted test sets) as algorithmic.
- **LIBERO** tests *within-family transfer* (goal/spatial/object, lifelong). **CALVIN** tests *sequential composition under shift* (ABC$\rightarrow$D): with per-instruction success $p$ and absorbing failures, expected chain length $\approx p/(1-p)$ — unforgiving below $p\to1$. Hence strong LIBERO $\neq$ strong CALVIN.
- **D4RL** tests *data reuse*: what a fixed dataset affords, confounded by provenance (agent/human/scripted).
- **Real-robot evaluation** is the only suite that measures the deployment conjunction: perception + contact + latency + safety. Its weakness is statistical (§2), which is why paired sim-and-real protocols matter (§3.2).

---

## 2. Metrics and protocols: the measurement stack

### 2.1 The four currencies

Every robot-learning result spends in four currencies, and papers routinely report only one:

1. **Task performance** — success rate (binary per episode) or return (scalar reward). Success is interpretable and robot-relevant but statistically expensive; return is dense and cheap but reward-definition-dependent.
2. **Interaction/sample cost** — environment steps (online RL), demonstrations (imitation), or gradient steps (offline). These are *not* interchangeable: 500k MuJoCo steps, 500k gradient steps on fixed data, and 500 demonstrations are different resources with different prices.
3. **Compute/wall-clock** — training time and throughput (fps = env steps/second, including learning). Two methods at equal steps can differ by $4\times$ in wall-clock (see §7).
4. **Inference cost/latency** — milliseconds per action (chunk), NFE $\times$ per-forward cost. On a real robot this is a hard constraint coupled to control frequency, not a cosmetic number (§4.3).

"More sample-efficient" is meaningless until the currency is named: diffusion/flow policies often win on demonstrations-to-success while losing on latency; Gaussian PPO often wins wall-clock/latency while needing more dense-reward interaction.

### 2.2 Success rates are binomial experiments — price them correctly

For $n$ independent trials with success probability $p$, the standard error of the observed rate is $\mathrm{SE} = \sqrt{p(1-p)/n}$. At $p=0.8$:

- $n=20 \Rightarrow \mathrm{SE}\approx 0.09$, i.e. a $\approx\pm17$ percentage-point 95% interval;
- $n=50 \Rightarrow \pm11$ points; $n=200 \Rightarrow \pm5.5$ points.

Hence 10–20-trial real-robot comparisons cannot resolve $<$20-point deltas, and *paired* designs (identical initial conditions/objects/resets per method; *Robot Learning as an Empirical Science*, arXiv:2409.09491) are force multipliers: pairing removes scene-difficulty variance even when absolute rates stay noisy.

**Protocol minimums a graduate researcher should demand (of others and of themselves):**

- Report $n$ trials per condition, not just percentages; state what counts as success *per task*, including partial credit and failure taxonomy (no-grasp, slip, timeout, collision, out-of-distribution confusion).
- Fix and publish the initial-condition set (objects, poses, lighting, distractors); use matched pairs across methods.
- Report timing: when evaluation happens relative to training (final checkpoint vs. best checkpoint), how many checkpoints were screened.
- For sim: state simulator + version, physics timestep, control frequency, observation/action spaces and normalization, reward version, seed list, and evaluation episode count.
- For real: state hardware, camera/control rates, latency budget, safety stops, and who/what judged success.

### 2.3 Seeds, variance, and the reproducibility findings

The empirical-science literature on deep RL evaluation is unusually consistent:

- **Henderson et al. (2018), Deep RL That Matters (AAAI, doi:10.1609/aaai.v32i1.11694).** Varying only seed (10 trials, fixed hyperparameters) could reverse group-average conclusions; codebase/hyperparameter/reward-scaling details mattered as much as algorithm. Single-seed curves are anecdotes.
- **Islam et al. (2017), Reproducibility of Benchmarked DRL for Continuous Control (arXiv:1708.04133).** DDPG/TRPO: averages over 5 runs did not reliably reproduce across independent groupings; between-group variance rivalled claimed gaps. Prescription: more runs, distributions, shared codebases.
- **Colas et al. (2018), How Many Random Seeds? (arXiv:1806.08295).** Most reviewed papers used $\le$5 seeds, some averaged only best runs — inflating and destabilizing estimates. Choose seed counts from the claimed effect size (power analysis), not convention.
- **Agarwal et al. (2021), Deep RL at the Edge of the Statistical Precipice (NeurIPS 2021, arXiv:2108.13264) + `rliable`.** Single mean/median leaderboards are fragile. Aggregate *all* runs across tasks; report IQM (mean of middle 50\%) with stratified-bootstrap CIs and performance profiles — robust to catastrophic-run outliers that dominate means.

$$\mathrm{IQM} = \frac{1}{\lfloor M/2 \rfloor}\sum_{i} x_{(i)} \quad \text{over the central 50\% of sorted runs across tasks.}$$

**Practice:** below $\sim$5 seeds (sim) or $\sim$20 paired trials (real), treat deltas as hypotheses; prefer IQM/distributions over mean$\pm$std of 3 runs; never compare a best-seed/best-checkpoint against a baseline's final checkpoint (cf. §7's eval-grid asymmetry).

### 2.4 Which improvements are actually supported? A sceptic's checklist

Apply these questions to any benchmark claim in this review's other slices:

1. **Baseline tuning symmetry.** Was the baseline (e.g., PPO, BC, diffusion policy) tuned with a comparable budget, or imported from a paper tuned for a different reward/version? Untuned baselines are the single most common source of inflated gains.
2. **Checkpoint selection.** Final vs. best-on-eval? How many evals were run, and would the claimed gap survive using last-10-eval mean instead of max?
3. **Seed/trial count vs. effect size.** Is $|\Delta|$ larger than $\sim$2 SEs under the *paired* design actually used?
4. **Normalization hiding.** Are normalized scores (D4RL) or suite averages (LIBERO) accompanied by raw per-task numbers? Averages hide catastrophic per-task failures.
5. **Cost accounting.** Steps, wall-clock, demos, NFE, latency — which currencies were held equal, and which were allowed to float?
6. **Ablation honesty.** Does removing the proposed component (under matched budget) actually remove the gain, or was the ablation run at a disadvantaged setting?

---

## 3. Failure cases: sim-to-real gap and covariate shift

### 3.1 Mechanisms

Two distinct failure families recur across the suites in Table 1:

**Sim-to-real gap.** The simulator's contact model, friction, actuator dynamics, camera pipeline, and latency differ from hardware — simultaneously. Policies overfit to simulator idiosyncrasies (e.g., exact contact timing, absence of sensor noise) in proportion to how long and how precisely they are optimized. This is why *more* sim training can *reduce* real performance past a point: the policy exploits the model, not the task.

**Covariate shift (compounding error).** In imitation and offline RL, the training state distribution $d_{\text{train}}(s)$ differs from the states the learned policy visits, $d_{\pi}(s)$. Small errors move the robot off-distribution, where predictions are worse, which compounds. Action chunking (ACT, Zhao et al., RSS 2023, arXiv:2304.13705) and receding-horizon diffusion policies (Chi et al., RSS 2023, arXiv:2303.04137) are both, in part, covariate-shift mitigations: committing to a coherent $k$-step action sequence (then re-planning) reduces the frequency of compounding decisions and smooths mode-switching, at the price of open-loop staleness.

Deployment incurs $\mathbb{E}_{s\sim d_\pi}[\ell]$ vs. training's $\mathbb{E}_{s\sim d_{\text{train}}}[\ell]$; the gap grows with horizon/error — why CALVIN chaining and LIBERO-Long discriminate where short-horizon suites cannot.

### 3.2 When simulation *does* predict reality

Not nihilistic: **SIMPLER** (Li et al., CoRL 2024, PMLR v270) ran $>$1500 paired sim-and-real evaluations (2 embodiments, 8 task families) with strong sim$\leftrightarrow$real correlation — *when sim is aligned* to the real scene/camera/control. AutoEval (2025, arXiv:2503.24278) finds this matching task-dependent (e.g. drawer yes, others no). Lesson: calibrated sim is a good *relative* instrument, a misleading *absolute* one.

### 3.3 Benchmark-specific failure exhibits

- **Meta-World version drift.** Undocumented changes across versions made published numbers incomparable; Meta-World+ (arXiv:2505.11289) exists precisely to pin versions and disambiguate which results used which code. Lesson: a benchmark is a *pinned artifact*, not a task name.
- **LIBERO saturation.** OpenVLA-OFT (RSS 2025): 76.5\% $\rightarrow$ 97.1\% average success via fine-tuning protocol. At 97\%, remaining deltas need far larger $n$ to resolve (§2.2); the suite no longer discriminates frontier methods (still useful for regression testing).
- **D4RL saturation/divergence.** On several D4RL datasets, tuned simple methods match sophisticated offline RL, and normalized scores compress real differences; conversely on stitching-demanding data (AntMaze-style), method choice matters enormously. Report per-dataset raw returns alongside normalized scores.

---

## 4. Scaling: compute, steps, data, and model size

### 4.1 Online RL: steps $\neq$ progress

The canonical learning curve in dense-reward sim is: rapid climb $\rightarrow$ noisy ascent $\rightarrow$ plateau, with occasional regressions. §7 exhibits this in miniature (PPO climbs then settles; the flow-PG variant plateaus early and dips twice). Two scaling facts follow:

1. **Diminishing returns are the norm.** Doubling steps rarely doubles return; beyond a task-dependent point, extra steps buy variance (more chances to dip and recover) rather than mean improvement. Report area-under-curve and last-$k$ mean, not only final/max.
2. **Stability is a scaling property.** Methods whose updates can drift (e.g., surrogate-gradient flow policies, §7) may *degrade* with more steps. A scaling claim ("better at 10M steps") must be supported at multiple budgets, not extrapolated from one.

### 4.2 Imitation/VLA data scaling: diversity beats raw count

The most useful controlled evidence comes from manipulation data-scaling studies:

- **Lin et al. (2025), Data Scaling Laws (ICLR 2025, arXiv:2410.18647).** Controlled study: with environments/objects *fixed*, no clear power law links demo count to generalization; *diversity* (new environments/objects/scenes) drives gains. Limit: single task family; extrapolation across orders of magnitude unproven.
- **Sartor & Thompson (2024), Neural Scaling Laws in Robotics (arXiv:2405.14005).** Meta-analysis of 131 studies: average loss-vs-data exponent gradient $-0.276$ (95% CI $-0.317$ to $-0.236$), with wide heterogeneity. Any exponent quoted without task/data specification is non-transferable.
- **Open X-Embodiment (2023, arXiv:2310.08864).** $>$1M trajectories, 22 embodiments, $>$500 skills; RT-X trained on the mixture showed positive cross-robot transfer — the canonical diversity existence proof (mixture composition is itself a modelling choice).
- **RT-2 (2023, arXiv:2307.15818).** 5B/55B VLAs co-fine-tuned on web + robot data; 55B runs at $\sim$1–3 Hz — capability and latency scale in opposite directions (§4.3).
- **OpenVLA (2024, arXiv:2406.09246).** 7B open VLA on $\sim$970k demos; a public substrate that made fine-tuning-protocol effects (OpenVLA-OFT) measurable.
- **$\pi_0$ (2024, arXiv:2410.24164).** Flow-matching VLA pretrained at very large scale ($\sim$903M timesteps from its own datasets plus public corpora) for dexterous general control — the frontier bet: generative action heads + heterogeneous pretraining + fine-tuning.

**Synthesis.** Scaling is *diversity-limited before count-limited*: near-duplicate demos add little once a family is covered (Lin et al.); new environments/objects/embodiments (OXE, RT-2, $\pi_0$) change what the policy can do. Model size helps only if the backbone absorbs diversity within the latency budget (§4.3) — the frontier is jointly constrained by curation and inference economics.

### 4.3 Inference cost: NFE is the exchange rate

For a generative policy, per-chunk latency is approximately

$$T_{\text{chunk}} \;\approx\; \mathrm{NFE} \times t_{\text{fwd}} \;+\; T_{\text{overhead}}, \qquad f_{\text{eff}} \;\approx\; \frac{h}{T_{\text{chunk}}}$$

where NFE is the number of network evaluations per generated action chunk, $t_{\text{fwd}}$ is one forward-pass time (backbone-size dependent), and $h$ is the executed prefix length (action chunking horizon actually rolled out before re-planning). This single formula explains most of the table below: you can cut latency by cutting NFE (distillation/consistency), cutting $t_{\text{fwd}}$ (smaller backbone/quantization), or increasing $h$ (longer open-loop chunks — trading reactivity for throughput).

**Table 2 — Inference-cost comparison across policy classes.** NFE/latency figures are representative reported values from the cited works on their hardware; absolute ms do not transfer across machines, but NFE ratios do.

| Policy class | NFE per chunk | Latency behaviour | Speed mitigations | Cost of mitigation |
|---|---|---|---|---|
| Gaussian MLP (PPO/SAC) | 1 | Minimal latency | — | Unimodal; may average modes |
| ACT | 1 per chunk | 1 forward per $k$-step chunk | Temporal ensembling | Open-loop staleness; ensemble blur |
| Diffusion DDPM | $\sim$100 | Highest; OneDP reports 660 ms (DDPM-100) vs. 66 ms (DDIM-10) vs. 7 ms (1-step), their setup | DDIM, partial denoising | NFE cuts risk quality/smoothness |
| Diffusion DDIM | $\sim$10 | $\sim$10$\times$ cheaper than DDPM-100 | — | Task-dependent drop (Consistency Policy: DDIM-9 $\ll$ DDPM-27 on ToolHang/Push-T, near-parity elsewhere) |
| Consistency Policy (RSS 2024) | 1–3 | Near-DDPM success on several tasks; ToolHang reduced | Distillation; optional refinement | Task-dependent distillation gap |
| OneDP (PMLR 267, 2025) | 1 | 7 ms vs. 66 ms DDIM-10 (authors' timing); success maintained on reported tasks | 1-step distillation | Extreme frontier point — re-audit per task |
| Flow VLA ($\pi_0$-style) | Multi-step ODE ($\sim$10 typical) | Backbone $t_{\text{fwd}}\times$steps dominates; RT-2-55B-class at 1–3 Hz unchunked | Chunking; smaller backbones; caching | Size $\leftrightarrow$ latency trade; open-loop commit |

**Reading Table 2 as a frontier, not a ranking.** The multi-step diffusion/flow row is not "worse" — it buys multimodal, temporally coherent action distributions that matter for dexterous/contact-rich tasks. The one-step row is not "free" — distillation moves cost into training and risks quiet quality erosion (smoothness, mode coverage) that success-rate-only reporting can miss; recent controlled few-step audits explicitly warn that success + NFE reporting is insufficient without trajectory-quality metrics. The engineering question is always: *at my control frequency, latency budget, and task contact richness, which point on the (NFE, $t_{\text{fwd}}$, $h$) simplex meets the deadline with margin?*

### 4.4 Parallelism and memory: where throughput actually comes from

Training-step throughput is $ \text{fps} = \frac{\text{env steps}}{\text{wall time}}$, bounded by whichever of {simulator stepping, policy forward, gradient update, rendering/sensing} is slowest. Three parallelism regimes dominate the current literature:

1. **CPU vector envs (Gymnasium/`forkserver`, CleanRL-style PPO).** $N$ env processes; cheap, scaling limited by cores/IPC. This repo's PPO uses `forkserver` at $\sim$10$^3$ fps on CPU (§7).
2. **GPU-resident sim (MJX/MuJoCo Playground, RSS 2025; Isaac Lab, arXiv:2511.04831).** Physics compiled to GPU kernels; thousands of envs stepped on-device with policy+optimizer co-located (no per-step host transfer). Throughputs far above CPU for locomotion-class tasks; costs: JIT compile time, VRAM $\propto N_{\text{env}}$, rendering/sensing bottleneck with cameras. Isaac Lab reports fps-vs-$N_{\text{env}}$ across GPU generations — throughput *and* memory, the right reporting form.
3. **End-to-end on-device pipelines (MuJoCo Playground).** Setup, rollout, and optimization all on GPU; the *learning* loop, not just physics, benefits. Cost: JAX/XLA lock-in, less flexibility for unusual sensors.

**Memory rule:** VRAM $\approx$ fixed costs (kernels, render targets) $+\;O(N_{\text{env}})$ per-env state/contacts. Doubling envs does not double useful learning once gradient steps bottleneck. Always report $N_{\text{env}}$, device, peak memory with fps (GPUSimBench-style comparisons make memory a first-class axis); a bare fps is uninterpretable.

**Determinism.** GPU/JAX pipelines trade bitwise reproducibility for speed (parallel reductions, TF32). This repo opts the other way — strict fp32, TF32 disabled in every `run_metadata.json` — buying deterministic CPU reruns (§7) at throughput cost. Either choice is defensible; *not recording it* is not.

---

## 5. Acceleration techniques: buying back the deadline

| Technique | Mechanism (in the $T_{\text{chunk}}$ formula) | Representative evidence | Failure mode to audit |
|---|---|---|---|
| **Action chunking** (ACT) | Increases $h$: fewer policy calls per executed second | ACT (RSS 2023): $k$-step chunks cut effective decision horizon $k$-fold and improved bimanual success at 50 Hz-class control | Open-loop staleness during contact; chunk-boundary discontinuities (mitigated by temporal ensembling) |
| **Distillation to one/few steps** (Consistency Policy; OneDP) | Cuts NFE: 100 $\rightarrow$ 1–10 | Consistency Policy (RSS 2024) 1–3 NFE competitive on several tasks; OneDP order-of-magnitude latency cut with maintained success on reported tasks | Task-dependent quality drop (ToolHang-type precision tasks suffer first); smoothness/mode-coverage erosion invisible to success rate |
| **Fewer ODE steps** (DDIM, flow solvers, partial denoising) | Cuts NFE moderately (100 $\rightarrow$ 10) | DDIM generally $\sim$10$\times$ cheaper than DDPM at modest success cost; partial-denoising/warm-start variants (Falcon, STEP) push further | Non-uniform degradation: easy tasks unaffected, precision/multimodal tasks degrade first |
| **Caching / warm-start / reuse** | Cuts effective NFE per step by seeding from previous chunk's plan | Receding-horizon reuse is standard in diffusion-policy deployments; warm-started variants denoise from the previous solution | Plan lock-in: stale modes persist through scene changes; must force re-planning on perception shocks |
| **Smaller student / backbone diet** | Cuts $t_{\text{fwd}}$ | Distilling large VLAs into small deployable policies; OpenVLA-OFT shows fine-tuning protocol (not just size) dominates LIBERO speed/success trade-offs | Capability cliff below a size threshold; distillation inherits teacher's blind spots |
| **Systems: compilation, quantization, co-location** | Cuts $t_{\text{fwd}}$ and $T_{\text{overhead}}$ | MJX/Isaac Lab on-device training (Table in §4.4); standard inference optimizations (batching, fp16/int8 where precision allows) | Precision-sensitive control loops may not tolerate aggressive quantization; compile time penalizes short runs |

**Design principle.** Acceleration claims should be reported as a *Pareto point* — (success, latency ms, NFE, $t_{\text{fwd}}$ hardware) — not a single success number at an unstated operating point. A one-step policy at 7 ms and a 100-step policy at 660 ms are not alternatives on the same frontier unless their success is compared on the same tasks, trials, and hardware.

---

## 6. Evidence-quality critique: where the literature overclaims

Synthesizing §§2–5, the recurring evidence defects, in rough order of prevalence:

1. **Underpowered comparisons.** Real-robot deltas of 5–15 points at $n\le20$/condition are within binomial noise (§2.2); sim deltas at 1–3 seeds are within seed variance (Henderson; Islam; Colas). *Remedy:* paired designs, $n$ reported, IQM + bootstrap CIs (`rliable`).
2. **Asymmetric tuning.** Proposed method tuned; baseline imported or run at defaults. In dense-reward sim this alone can reverse rankings — tuned PPO/SAC are formidable baselines (§7's PPO is itself a *repaired* baseline, which is the minimum honest standard).
3. **Checkpoint/eval-grid cherry-picking.** Best-eval $\gg$ last-10 mean when curves are spiky. Denser eval grids flatter max-statistics. *Remedy:* pre-commit to final/last-$k$ reporting; disclose eval frequency.
4. **Saturated benchmarks reported as discrimination.** LIBERO at 97% (OpenVLA-OFT), easy D4RL splits: ceiling effects convert real differences into noise and noise into rankings. *Remedy:* harder held-out suites (CALVIN-D chaining, LIBERO-Long, OOD objects) + raw per-task tables.
5. **Cost-free success claims.** Success without NFE/latency/steps/wall-clock is half a result (§4.3, §5). Generative-policy papers that report success gains at 10–100$\times$ inference cost have usually moved along the frontier, not out.
6. **Version/protocol opacity.** Meta-World drift; simulator/reward version unspecified; success definitions implicit. *Remedy:* pin artifacts (code commit, sim version, seed list, initial-condition set) — the standard this repository attempts with `run_metadata.json` + eval CSVs, however minimal (§7).
7. **Few-step quality blindness.** Success + NFE hides trajectory smoothness/mode loss. *Remedy:* report action jerk/smoothness, mode-coverage probes, and per-task (not just averaged) success for distilled policies.

None of this implies the field's progress is illusory — Diffusion Policy's gains on multimodal demonstration tasks, ACT's low-cost bimanual results, OXE/RT-X transfer, and $\pi_0$-class generality are supported by multiple independent lines of evidence. It implies that *marginal* claims (the typical 3–10 point benchmark delta) require the protocol machinery of §2 to be believed.

---

## 7. Local evidence: this repository's Hopper-v5 benchmark (honest summary)

*Sources: `FINDINGS.md` (2026-11-17/18 snapshot, HEAD `a09d016` at time of writing) and `docs/benchmark-2026-11-17/*/run_metadata.json` + eval CSVs. All runs: single seed (`--seed 0`), CPU, strict fp32. Numbers below are taken verbatim from `FINDINGS.md`'s results table; the metadata JSONs record only `tf32_enabled: false`, `tf32_matmul_precision: "highest"` (all runs) and `vector_env: "forkserver"` (PPO runs) — hardware/seed/config provenance lives in `FINDINGS.md`, not in the JSONs, which is itself a reproducibility lesson (§6, item 6).*

**Table 3 — Local results (Hopper-v5, seed 0, 50-episode evals; eval every $\sim$8192 steps for flow-PG vs. $\sim$2048 for PPO).**

| Run | Steps | Mean last-10 eval | Median last-10 | Best eval | Throughput | Wall time |
|---|---|---|---|---|---|---|
| Flow-PG (FPO++) reimpl. | 100,141 | 160.8 | 174.4 | 200.6 | 439 fps | 242 s |
| Flow-PG (FPO++) reimpl. | 500,038 | 156.9 | 156.5 | 208.9 (@ $\sim$369k) | 387 fps | 1308 s |
| PPO (repaired baseline) | 100,032 | 327.0 | 334.1 | 353.4 | 1688 fps | 75 s |
| PPO (repaired baseline) | 500,032 | 597.8 | 608.3 | 799.9 (@ $\sim$227k) | 985 fps | 525 s |

**Curves (per `FINDINGS.md`).** Flow-PG climbs to $\sim$100k steps, then plateaus at $\sim$150–210 for 400k steps (slope $\approx +0.08$/1k steps), with two partial collapses ($\sim$254k: 207$\rightarrow$122; $\sim$443–467k: 115–146) and bimodal eval outcomes (instant-fail $\sim$1–5 return in $\sim$3–5\% of episodes; survivors at 180–310). PPO climbs steadily (dips at $\sim$123k, $\sim$232k, $\sim$460k) into a $\sim$600 regime. Gaps: $\sim$2$\times$ return and $\sim$2.3–4.3$\times$ throughput for PPO at 100k (per `FINDINGS.md`); $\sim$3.2$\times$ return at 500k. The 100k/500k flow-PG runs share a deterministic seed-0 prefix (bitwise-identical at matched steps) — not an independent replication.

**Caveats (from `FINDINGS.md`).** Single seed, no replications. The flow-PG implementation *deviates* from published FPO++ (token-level ratios, per-step Polyak, V-head baseline, Hopper-v5 defaults, $\sim$8 denoise steps) — a datapoint on *this variant*. PPO's 4$\times$ denser eval grid slightly favours its best-checkpoint (last-10 means unaffected). CUDA paths verified on CPU only. Hopper-v5 defaults here are not comparable to tuned published PPO ($\sim$3000 in cited post-release literature, where FPO variants trail PPO/SAC at 11M steps). `FINDINGS.md` links the plateau/collapse shape to post-release diagnoses (double drift, DiPOD; FlowRL collapse) — a hypothesis, not a conclusion from $n=1$.

**Why include it here.** A compact, fully-costed negative result: equal steps, unequal wall-clock ($\sim$2.5$\times$ at 500k) and return ($\sim$3.2$\times$), and a failure *shape* (plateau + collapse) that endpoint tables erase. The plateau is the finding; the fps gap is the deployment argument; the eval-grid asymmetry is the protocol warning.

---

## 8. Practical protocol for your own experiments

1. **Pick the suite that tests your claim** (Table 1, column 4). Locomotion stability $\rightarrow$ MuJoCo/Gymnasium; data reuse $\rightarrow$ D4RL; new-skill acquisition $\rightarrow$ Meta-World; language composition $\rightarrow$ CALVIN; transfer $\rightarrow$ LIBERO; deployment $\rightarrow$ paired real trials.
2. **Pre-commit the measurement:** seeds ($n\ge5$ sim; paired $n\ge20$–50 real/condition for $\sim$10–17 pt resolution), final/last-$k$ checkpoint rule, eval frequency, success definitions, initial-condition set.
3. **Tune baselines symmetrically** and say what budget you spent tuning each.
4. **Report distributions:** IQM + bootstrap CI (`rliable`), per-task raw numbers, learning curves (not endpoints).
5. **Report all four currencies:** performance, steps/demos, wall-clock+hardware, NFE+latency at stated control frequency.
6. **Pin artifacts:** simulator/code versions, reward version, observation/action normalization, precision flags (fp32/TF32), `vector_env` mode, seeds — minimally, a `run_metadata.json` richer than §7's.
7. **Stress the failure axes:** OOD objects/scenes, latency injection, chunk-horizon ablation, NFE ablation (success-vs-NFE curve, not a point).
8. **For real claims:** paired sim-and-real where possible (SIMPLER lesson); publish trial counts and failure taxonomy, not just rates.

## 9. Open problems (benchmarks & scaling)

- **Discriminating frontier benchmarks.** LIBERO/D4RL-easy saturation leaves no trusted instrument at the top end; CALVIN-D and OOD-heavy suites exist but lack adoption. The field needs benchmarks whose difficulty scales with method capability (adaptive/harder splits) without becoming un-auditable.
- **Scaling laws that predict transfer.** Data-scaling exponents vary by task/architecture (Sartor & Thompson; Lin et al. diversity effect). A law predicting *real-robot* success from (demo diversity, model size, fine-tuning protocol) with stated error bars does not yet exist.
- **Latency-quality frontier metrology.** Few-step/distilled policies need standard trajectory-quality metrics (smoothness, mode coverage, recovery) alongside success/NFE, audited per task class (contact-rich vs. free-space).
- **Paired sim-real at scale.** SIMPLER-style calibrated sim is proven in principle; making calibrated digital twins cheap enough for every lab is an infrastructure problem, not an algorithm problem.
- **Statistical practice.** $n$-seed/$n$-trial norms, IQM reporting, and tuning-budget disclosure remain voluntary. Reviewers, not benchmarks, are the bottleneck here.

---

## Slice references

- Agarwal, R. et al. (2021). Deep Reinforcement Learning at the Edge of the Statistical Precipice. *NeurIPS 2021*. arXiv:2108.13264. (`rliable` library.)
- Belkhale, S. et al. (2024). Robot Learning as an Empirical Science: Best Practices for Policy Evaluation. arXiv:2409.09491.
- Black, K. et al. (2024). $\pi_0$: A Vision-Language-Action Flow Model for General Robot Control. arXiv:2410.24164.
- Brohan, A. et al. (2023). RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control. arXiv:2307.15818.
- Chi, C. et al. (2023). Diffusion Policy: Visuomotor Policy Learning via Action Diffusion. *RSS 2023*. arXiv:2303.04137.
- Colas, C. et al. (2018). How Many Random Seeds? Statistical Power Analysis in Deep Reinforcement Learning Experiments. arXiv:1806.08295.
- Fu, J. et al. (2020). D4RL: Datasets for Deep Data-Driven Reinforcement Learning. arXiv:2004.07219.
- Henderson, P. et al. (2018). Deep Reinforcement Learning That Matters. *AAAI 2018*. doi:10.1609/aaai.v32i1.11694.
- Islam, R. et al. (2017). Reproducibility of Benchmarked Deep Reinforcement Learning Tasks for Continuous Control. arXiv:1708.04133.
- Kim, M. J. et al. (2024). OpenVLA: An Open-Source Vision-Language-Action Model. arXiv:2406.09246. See also OpenVLA-OFT, *RSS 2025*, doi:10.15607/rss.2025.xxi.017 (LIBERO 76.5% $\rightarrow$ 97.1% via fine-tuning protocol).
- Li, C. et al. (2024). Evaluating Real-World Robot Manipulation Policies in Simulation (SIMPLER). *CoRL 2024*, PMLR v270.
- Lin, F. et al. (2025). Data Scaling Laws in Imitation Learning for Robotic Manipulation. *ICLR 2025*. arXiv:2410.18647.
- Liu, B. et al. (2023). LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning. *NeurIPS 2023 (Datasets & Benchmarks)*. arXiv:2306.03310.
- Mees, O. et al. (2022). CALVIN: A Benchmark for Language-Conditioned Policy Learning for Long-Horizon Robot Manipulation Tasks. arXiv:2112.03227.
- Open X-Embodiment Collaboration (2023). Open X-Embodiment: Robotic Learning Datasets and RT-X Models. arXiv:2310.08864.
- Prasad, A. et al. (2024). Consistency Policy: Accelerated Visuomotor Policies via Consistency Distillation. *RSS 2024*.
- Sartor, S. & Thompson, N. (2024). Neural Scaling Laws in Robotics. arXiv:2405.14005.
- Wang, et al. (2025). One-Step Diffusion Policy: Fast Visuomotor Policies via Diffusion Distillation. PMLR v267. arXiv:2410.21257.
- Yu, T. et al. (2020). Meta-World: A Benchmark and Evaluation for Multi-Task and Meta Reinforcement Learning. arXiv:1910.10897. See also Meta-World+ (2025), arXiv:2505.11289.
- Zhao, T. Z. et al. (2023). Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT). *RSS 2023*. arXiv:2304.13705.
- Zhu, Y. et al. (2020). robosuite: A Modular Simulation Framework and Benchmark for Robot Learning. arXiv:2009.12293.
- Isaac Lab (2025). Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning. arXiv:2511.04831.
- MuJoCo Playground (2025). Demonstrating MuJoCo Playground. *RSS 2025*. doi:10.15607/rss.2025.xxi.020.
- Local: `FINDINGS.md`; `docs/benchmark-2026-11-17/{ppo,flow_policy_optimization}_{100k,500k}/run_metadata.json` + `eval_history.csv`; `README.md` (Hopper-v5 results table).

## Handoff notes

- **Dependencies:** §1's suite taxonomy must align with the Taxonomy/Robotics slice's task categories and the Reading-Order slice's prerequisite graph (e.g., Diffusion Policy/ACT before Consistency/OneDP; Henderson/Agarwal before any empirical claim). §4.3's NFE formula is the quantitative backbone for the Generative Policies slice's diffusion-vs-flow comparison — reuse it rather than restating latency folklore. §7's local numbers must not be re-quoted without their caveats (single seed, variant deviation, eval-grid asymmetry, CPU-only verification).
- **Candidate reading-list entries (prerequisite rank):** (1) Henderson et al. 2018 — *first*: calibrate scepticism. (2) Agarwal et al. 2021 (`rliable`/IQM) — *first*: how to aggregate. (3) Fu et al. 2020 (D4RL) — *core*: offline protocol. (4) Liu et al. 2023 (LIBERO) + Mees et al. 2022 (CALVIN) — *core*: transfer/composition suites. (5) Belkhale et al. 2024 (Empirical Science) — *core*: real-robot protocol design. (6) Lin et al. 2025 (Data Scaling Laws) — *advanced*: diversity-vs-count. (7) Li et al. 2024 (SIMPLER) — *advanced*: calibrated sim$\leftrightarrow$real. (8) Prasad et al. 2024 + Wang et al. 2025 (Consistency/OneDP) — *advanced*: latency frontier, pair with §5's audit questions.
- **Consensus/disagreement flags for synthesis:** consensus — seed/trial underpowering is endemic; diversity $>$ raw demo count for generalization; latency is a hard deployment constraint. Live disagreement — whether saturated sim suites (LIBERO $\sim$97%) still rank frontier VLAs, and whether few-step distillation preserves trajectory quality beyond success rate; this slice reports both positions with their evidence (§§3.3, 5, 9) rather than resolving them.
