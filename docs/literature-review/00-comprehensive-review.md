# Reinforcement Learning for Robotics and Scientific Discovery — Comprehensive Literature Review

> Synthesis of seven evidence slices (`01`–`07` in this directory, each with its own
> verified references). This file is the narrative §§1–11 requested in the brief;
> the slices carry the per-paper detail, derivations, and full bibliographies.
> Labels: `[ESTABLISHED]` = settled/quantified, `[CONTESTED]` = active debate,
> `[SPECULATIVE]` = plausible but unproven. No empirical number below is asserted
> beyond what its slice verified.

## Thesis in one paragraph

RL for robotics and discovery is one problem wearing three costumes: **credit
assignment under expensive, noisy, non-resettable feedback**. Games (AlphaZero)
hid all three costs — a perfect simulator, free resets, dense-enough reward.
Robotics reinstates them (contact, safety, human time), and science reinstates
them differently (a wet-lab run costs hours and cannot be repeated identically).
Every paradigm below is a trade among the same currencies: samples, compute at
train time, compute at decision time, and guarantees. The 2023–25 shift was not a
new algorithm but a new *substrate*: pre-trained generative policies (diffusion /
flow / VLA) turned "learn a controller from scratch" into "post-train a sampler",
moving the hard part from exploration to fine-tuning without destroying what
pre-training bought `[ESTABLISHED]` (Slices 03, 07).

---

## 1. Historical development

Full narrative: `01-history-and-foundations.md`. Compressed arc, each step defined
by the insufficiency it removed and the one it created:

| Era | Milestone | Removed | Created |
|---|---|---|---|
| 1957 | Bellman dynamic programming | ad-hoc control heuristics | needs a known model; exact DP intractable |
| 1988–92 | TD learning; Q-learning (Watkins & Dayan) | needs model: incremental, sample-based credit assignment | tabular only; exploration still hand-made |
| 1992–2000s | Policy gradient / actor–critic (Sutton; Williams) | discrete-action restriction of Q-learning | high-variance gradients |
| 2013–18 | DQN (pixels), DDPG, TRPO→PPO, SAC | function approximation at scale; instability → trust regions; sample waste → off-policy + entropy | **sample-complexity crisis** when exported to robots |
| 2011–17 (parallel) | DAgger; QT-Opt; domain randomization | covariate shift; data scarcity recipes | human/sim fidelity becomes the bottleneck |
| 2016–20 | AlphaGo Zero / AlphaZero / MuZero | hand-crafted knowledge; fixed search | assumes a perfect, resettable simulator — the template science/robotics cannot copy verbatim (Slice 05) |
| 2020–25 | DDPM → Diffusion Policy; Flow Matching; RT-2/Open X → OpenVLA/π₀; DreamerV3, TD-MPC2; DDPO → FPO | Gaussian policies average modes away; from-scratch learning too sample-hungry | post-training a generative sampler with RL: likelihood-free credit assignment (§4) |

The pattern: each generation fixes the previous one's *computational* failure and
exposes a *feedback* failure. Robotics (§§2–3) and discovery (§5-slice) are where
feedback is expensive, so both fields now organize around **reusing supervision**
(demos, simulators, priors, pre-training) and spending RL only where it is cheap
and safe.

## 2. Taxonomy of methods

Detail + master table + diagram: `02-taxonomy-robotics-rl.md`. Seven axes define
the space; families are points, deployed systems are usually *compositions*
(e.g. pre-train VLA → offline RL → safety shield):

- **Policy class:** exact-likelihood (Gaussian/categorical/mixture) · generative
  sampler (diffusion/flow/token) · energy/GFlowNet sampler ∝ reward.
- **Learning signal:** simulator reward · demonstrations (BC/DAgger/offline) ·
  preferences (RLHF/DPO) · generated/learned reward (Eureka, VLM critics).
- **Model use:** model-free · world-model imagination (Dreamer) · decision-time
  planning (TD-MPC2, MPC/search).
- **Data regime:** on-policy · off-policy · offline · online-after-offline.
- **Constraints:** reward penalty · CMDP/Lagrangian (CPO) · shields/certificates (CBF/Lyapunov).
- **Scope:** single-task from scratch · pre-train → post-train · continual/multi-task.

Why each family emerged (one line each): on-policy PG — stability first;
off-policy (DDPG/TD3/SAC) — robots cannot afford on-policy sample counts;
model-based — sample efficiency via a learned simulator, paid for in model bias;
offline RL (CQL/IQL) — learn from fixed clinical/robot logs without querying the
world; imitation+RL — demos are cheap to collect relative to reward engineering;
hierarchical/skills — long horizons defeat flat credit assignment;
sim-to-real/domain randomization — randomization buys robustness cheaper than
real-world trials; safe RL — constraints are not negotiable on hardware.

## 3. Representative papers

Per-paper problem/contribution/math/limits/influence live in the slices; the
load-bearing set (full citations in each slice's `## Slice references`):

| Paper | Problem | Core contribution | Key limitation |
|---|---|---|---|
| Watkins & Dayan 1992, *Q-learning* | model-free control | TD backup, off-policy optimality | tabular; no generalization |
| Schulman et al. 2015/17, TRPO/PPO | stable PG | trust region / clipped surrogate | PPO clip is not a trust region (§4) |
| Haarnoja et al. 2018, SAC | sample-efficient continuous control | max-entropy actor–critic | entropy tuning; still sim-hungry |
| Ross et al. 2011, DAgger | BC covariate shift | expert relabels learner's states | expert queries costly |
| Tobin et al. 2017, Domain Randomization | sim-to-real | randomize renders/physics, hope reality is in-distribution | unverifiable coverage |
| Chi et al. 2023, Diffusion Policy (RSS) | multimodal visuomotor control | diffusion action chunks, receding horizon | NFE latency; BC-bound |
| Lipman et al. 2023, Flow Matching (ICLR) | likelihood-free generative training | CFM gradient identity, OT paths | marginals only; no likelihood |
| Hafner et al. 2023, DreamerV3 | imagination at scale | RSSM world model, one agent many domains | model bias compounds |
| Hansen et al. 2024, TD-MPC2 (ICLR) | latent planning | MPPI in learned latent space | planner cost per step |
| Brohan et al. 2023, RT-2; Kim et al. 2024, OpenVLA | generalist robot policy | actions as VLM tokens; open 7B recipe | serial decoding; data-bound |
| Black et al. 2024, π₀ | flow VLA | VLM backbone + flow-matching action expert | post-training = §4 problem |
| Malkin et al. 2022; Jain et al. 2023, GFlowNets | diverse good candidates, not argmax | sampler $p(x)\propto R(x)$ via trajectory balance | discrete DAG structure assumed |
| Black et al. 2024 (ICLR), DDPO | RL-tune diffusion samplers | diffusion-as-MDP policy gradient | per-step variance |
| FPO 2025 (arXiv:2507.21053) | RL-tune flow policies online | CFM-difference surrogate ratio | surrogate ≠ likelihood ratio; drift-prone (§4) |

## 4. Mathematical foundations

Derivations, pseudocode, established-vs-heuristic ledger: `04-math-foundations-flow-rl.md`.
The five families, compared on what is actually proved:

- **Score diffusion (SDE/ODE).** Forward SDE $dx=f\,dt+g\,dw$; learned score
  $\nabla\log p_t$ via denoising score matching; sampling by reverse SDE or the
  probability-flow ODE (same marginals). Guarantee: marginals match *if* score is
  exact — in practice, discretization + estimation error, no finite-sample certificate.
- **Flow matching / OT-CFM.** Learn velocity $v_\theta(x_t,t)$ regressing
  $u_t(x\mid x_1)$; CFM gradient equals FM gradient (true theorem, Slice 04 §4.2).
  OT coupling $x_t=(1-t)x_0+tx_1$ straightens paths → few-step sampling; minibatch-OT
  bias is real and usually ignored.
- **Policy gradient / PPO.** $\nabla J=\mathbb E[\nabla\log\pi_\theta(a\mid s)\hat A]$
  (policy-gradient theorem — exact under exact likelihood). TRPO bounds performance
  loss; PPO's clip is a heuristic surrogate, *not* a trust region `[ESTABLISHED]`.
- **Why naive PPO breaks for flows.** Deterministic ODE sampling makes
  $\pi_\theta$ a Dirac pushforward: $\log\pi$ undefined, ratio solver-dependent
  (Slice 04 §4.4). Three repairs, in increasing honesty: (i) convert ODE→SDE
  (marginal-preserving drift correction, verified formula in Flow-GRPO) and take
  per-step ratios — exact likelihood, high variance, DDPO-style; (ii) ELBO/CFM-difference
  surrogate ratio (FPO) — biased, low variance, drift-prone (double-drift, ASPO fixes
  target the loss, not the sampler); (iii) preference/regularized fine-tuning (DPO-class)
  — avoids likelihoods by changing the objective.
- **GFlowNets.** Trajectory balance: flow conservation forces terminal sampling
  $\propto R(x)$ (fixed-point theorem on a DAG). The right objective when diversity
  of good candidates matters (discovery, §5-slice) and the wrong one when you need argmax control.

**Trade-off in one line:** exact likelihood ⇒ variance and $O(\text{NFE})$ ratios;
surrogate ratio ⇒ bias and drift, but cheap. Nobody gets both for free `[ESTABLISHED]`.

## 5. Methodological comparison

| Dimension | Gaussian PPO/SAC | Diffusion/flow BC | Flow-PG (FPO-class) | World-model (Dreamer/TD-MPC2) | VLA + RL post-train | GFlowNet |
|---|---|---|---|---|---|---|
| Likelihood | exact | surrogate | surrogate ratio | actor-local | flow/token head | flow-balance |
| Train cost | env-bound | demo-bound | env + $N_{mc}$ CFM evals | imagination-cheap | pre-train-bound | oracle-bound |
| Inference cost | 1 fwd | NFE fwd passes | NFE fwd passes | actor or planner/step | NFE or serial tokens | 1 trajectory |
| Data efficiency | low (on) / high (off) | demo-bound | post-train only | high in sim | pre-training-bound | query-efficient |
| Robustness story | penalty/CPO | none native | KL/trust-region | model-bias risk | reward-model risk | reward hacking risk |
| Maturity | mature | mature (imitation) | emerging | emerging→mature in sim | emerging | emerging |

Design decisions follow from which currency is scarce: scarce *samples* → off-policy/
model-based/offline; scarce *supervision* → demos + BC; scarce *guarantees* → exact
likelihoods and shields; scarce *latency* → chunking, few-step samplers, distillation (Slice 06).

## 6. Experimental landscape

Benchmarks, metrics, evidence critique, local results: `06-benchmarks-scaling-efficiency.md`.

- **Benchmarks:** MuJoCo/Gymnasium (control fundamentals), Meta-World (multi-task
  manipulation), robosuite/RoboMimic (demo learning), LIBERO/CALVIN (language-conditioned
  lifelong manipulation), D4RL (offline), real-robot protocols. Each tests a different
  slice of §2; cross-suite claims without a common protocol are not comparable.
- **Metrics that matter:** success rate with trial counts ($\mathrm{SE}=\sqrt{p(1-p)/n}$ —
  20 trials cannot resolve ±10%), sample efficiency, wall-clock, inference latency,
  and *reported variance across seeds* (IQM/`rliable`, Agarwal et al.). Return-only
  reporting hides collapse modes.
- **Reproducibility `[ESTABLISHED]`:** Henderson et al. 2018; Islam et al. 2017;
  Colas et al. 2018 — seed variance and tuning asymmetry routinely exceed claimed
  algorithmic gains. Typical failures: sim-to-real gap, covariate shift, checkpoint
  cherry-picking, cost-free success claims (Slice 06 §6 checklist).
- **Local evidence (honest, narrow):** this repo's Hopper-v5 study (FINDINGS.md,
  1 seed, CPU-only): flow-PG variants plateau/collapse well below Gaussian PPO at
  100k/500k steps. That evidences *this from-scratch variant*, not flow-PG as a
  family — post-training results reported there point the other way. Do not generalize.

## 7. Scaling and efficiency

Analysis: `06-benchmarks-scaling-efficiency.md` §§4–5.

- **Inference:** $T_{\text{chunk}}\approx\mathrm{NFE}\times t_{\text{fwd}}$ (+ planning
  if used). DDPM (many steps) ≫ DDIM > OT-flow (few) > consistency/one-step ≈ ACT;
  autoregressive VLAs pay serial token decoding. Action chunking amortizes NFE over
  a horizon — the cheapest latency win, bought with open-loop risk.
- **Training:** vector envs (CPU) vs GPU sim (MJX/Isaac) trades determinism/debug-ability
  for throughput; world models trade env steps for imagination compute; flow-PG pays
  $N_{mc}$ CFM evaluations per ratio — a real cost rarely reported alongside returns.
- **Scaling evidence:** Open X-Embodiment/RT-2/OpenVLA/π₀ — cross-embodiment data
  *diversity* beats raw count (Lin et al.; Sartor & Thompson exponent, Slice 06 §4);
  LIBERO saturation and Meta-World drift show benchmark half-lives are short.
- **Pareto rule:** report (success, latency, train wall-clock, NFE) jointly; a
  success claim without its inference budget is incomplete `[ESTABLISHED]` consensus.

## 8. Open problems

Labels and attempted solutions: `07-frontier-open-problems-roadmap.md` §1, `05-scientific-discovery-rl.md` §8.

- **Flow-policy credit assignment `[OPEN]`:** surrogate-ratio drift vs exact-ratio
  variance (ASPO/SPO-class patches target symptoms). Decisive test: from-scratch
  flow-PG beating tuned PPO/SAC on dense locomotion at equal compute `[CONTESTED]`.
- **Safety `[OPEN]`:** CPO/Lagrangian and CBF shields exist; no method certifies
  real-robot behaviour under sim-to-real gap `[ESTABLISHED]`.
- **Exploration & long horizon `[OPEN]`:** entropy, skills, and test-time search help;
  sparse-reward robotics remains demo-bound.
- **Evaluation `[ESTABLISHED problem]`:** trials/seeds too few; LIBERO saturation;
  no shared real-robot protocol. SIMPLER/AutoEval-style correlative evals are a patch.
- **Discovery-specific `[OPEN]`:** expensive, noisy, nonstationary oracles; surrogate
  hacking; information-seeking (active learning) vs reward-maximizing (RL) objectives
  are conflated in much of the literature (Slice 05 §4).
- **Continual/forgetting `[CONTESTED]`:** RL post-training of VLAs vs catastrophic
  forgetting of pre-trained skills; mitigations immature.

## 9. Connections to other fields

Detail: `07-frontier-open-problems-roadmap.md` §2.

- **Optimal control/MPC ↔ model-based RL:** TD-MPC2 is MPC with a learned latent model;
  control-as-inference (Levine) makes trajectory optimization and PG two views of one posterior.
- **Probabilistic inference ↔ generative policies:** score/flow samplers, GFlowNet flows,
  and control-as-inference share the "sample ∝ exp(score)" skeleton — unification is
  `[CONTESTED]` (theorem-in-waiting vs metaphor).
- **Bayesian optimization/active learning ↔ discovery:** GP-UCB/EI and BALD price
  information; RL prices return. Hybrids (surrogate + acquisition + occasional wet-lab
  batch) dominate real self-driving labs (A-Lab, Ada, mobile chemist — Slice 05).
- **Control theory ↔ safety:** Lyapunov/CBF certificates are the only safety language
  with guarantees; learned certificates are the credible path `[SPECULATIVE]`.
- **Preferences/second-order:** DPO/RLHF connect robotics fine-tuning to LLM alignment;
  reward-code generation (Eureka) connects to program synthesis (FunSearch/AlphaEvolve).

## 10. Current research frontier

Detail, debate table, mature-vs-emerging split: `07-frontier-open-problems-roadmap.md` §3.

- **Mature:** exact-likelihood PG (PPO/SAC), diffusion/flow BC, DAgger-style correction,
  offline RL defaults (IQL-class), domain randomization.
- **Emerging `[CONTESTED]`:** world-model RL at hardware scale; VLA+RL post-training
  (which fine-tuner? FPO vs SDE-PPO vs DPO is unsettled); test-time search over policies;
  foundation critics/reward models gating RL (reward overoptimization is quantified,
  trust is not); GFlowNet/diffusion/flow unification.
- **Speculative bets `[SPECULATIVE]`:** hybrid sampler+scorer control with calibrated
  critics; RL post-training as the *default* deployment recipe; learned safety certificates.

## 11. Research roadmap

### 11.1 Timeline

| Year | Milestone | Downstream role |
|---|---|---|
| 1957 | Bellman, dynamic programming | optimality equations underlie all value methods |
| 1989–92 | TD(λ); Q-learning | model-free credit assignment |
| 2011 | DAgger | covariate shift formalized |
| 2013/15 | DQN (*Nature* 2015) | deep RL from pixels |
| 2015–18 | TRPO→PPO; SAC; GAE (2016) | stable PG; max-entropy control |
| 2017 | Domain randomization; CPO | sim-to-real recipe; constrained RL |
| 2019–22 | BCQ/CQL/IQL | offline RL |
| 2020–21 | DDPM; Decision Transformer | diffusion mainstream; RL-as-sequence-modeling |
| 2023 | Flow Matching; Diffusion Policy; RT-2; DreamerV3; GFlowNet-discovery; Eureka; DDPO; Open X | generative policies + VLAs + world models converge |
| 2024 | OpenVLA; π₀; TD-MPC2 | open generalist policies; latent planning |
| 2025 | FPO (arXiv:2507.21053) | RL fine-tuning of flow policies — this repo's subject |

### 11.2 Dependency graph

```mermaid
flowchart LR
  B[Bellman DP] --> Q[Q-learning / TD]
  Q --> DQN[DQN] --> DDPG[DDPG]
  Q --> SAC[SAC / control-as-inference]
  PG[Policy gradient / actor-critic] --> TRPO[TRPO] --> PPO[PPO]
  GAE[GAE] --> PPO
  DAgger[DAgger] --> BC[BC + human-in-the-loop]
  DR[Domain randomization] --> S2R[Sim-to-real]
  Offline[BCQ / CQL / IQL] --> VLApost[VLA offline post-training]
  DDPM[DDPM] --> DP[Diffusion Policy] --> DDPO[DDPO]
  FM[Flow Matching] --> Pi0[pi0 action expert]
  FM --> FPO[FPO / flow-PG]
  DDPO --> FPO
  DT[Decision Transformer] --> RT[RT-1 / RT-2] --> OX[Open X-Embodiment]
  OX --> OVLA[OpenVLA] --> Pi0
  Dyna[Dyna] --> Dreamer[DreamerV3]
  MuZero[MuZero / PlaNet] --> TDPC[TD-MPC2]
  GFlow[GFlowNet foundations] --> Disc[Discovery GFlowNets]
  Eureka[Eureka reward code] --> Critics[Foundation critics / reward models]
```

### 11.3 Taxonomy diagram

```text
RL for robotics & discovery
├─ Policy class: exact-likelihood (Gaussian/PPO/SAC) · generative sampler (diffusion/flow/token)
│                · energy/GFlowNet sampler ∝ reward
├─ Learning signal: simulator · demos (BC/DAgger/offline) · preferences (DPO) · generated reward
├─ Model use: model-free · world-model imagination (DreamerV3) · planning (TD-MPC2/MPC)
├─ Constraints: penalty · CMDP/Lagrangian (CPO) · shields/certificates (CBF/Lyapunov)
└─ Scope: from scratch · pre-train→post-train (VLA+RL) · continual/multi-task
```

(Full diagram with composed stacks: `02-taxonomy-robotics-rl.md` §2.2.)

### 11.4 Comparison table of major approaches

See §5 table above; evidence-backed version with costs: `06-benchmarks-scaling-efficiency.md`,
`07-frontier-open-problems-roadmap.md` §4.4.

### 11.5 Reading roadmap — 27 papers by prerequisite (not date)

Full annotations: `07-frontier-open-problems-roadmap.md` §4.5. Order and unlocks:

1. Bellman 1957 — optimality equations. 2. Watkins & Dayan 1992 — model-free TD control.
3. Schulman et al. 2016 GAE — bias–variance knob. 4. Mnih et al. 2015 DQN — approximation breaks guarantees.
5. Haarnoja et al. 2018 SAC — max-entropy actor–critic. 6. Schulman et al. 2015/17 TRPO/PPO — trust regions/clipping.
7. Ross et al. 2011 DAgger — covariate shift. 8. Tobin et al. 2017 domain randomization — sim-to-real baseline.
9. Achiam et al. 2017 CPO — CMDP safety formalism. 10. Fujimoto et al. 2019 BCQ — offline RL begins.
11. Kumar et al. 2020 CQL — conservative values. 12. Kostrikov et al. 2022 IQL — implicit offline default.
13. Ho et al. 2020 DDPM — diffusion prerequisite. 14. Lipman et al. 2023 Flow Matching — CFM prerequisite.
15. Chi et al. 2023 Diffusion Policy — generative manipulation. 16. Hafner et al. 2023 DreamerV3 — world-model imagination.
17. Hansen et al. 2024 TD-MPC2 — latent planning contrast. 18. Chen et al. 2021 Decision Transformer — RL as sequence modeling.
19. Brohan et al. 2023 RT-2 — actions-as-tokens. 20. Open X-Embodiment 2023 — the dataset caveats.
21. Kim et al. 2024 OpenVLA — open VLA recipe. 22. Black et al. 2024 π₀ — flow action expert.
23. Malkin et al. 2022 GFlowNet foundations. 24. Jain et al. 2023 GFlowNets for discovery.
25. Ma et al. 2023 Eureka — generated rewards. 26. Black et al. 2023/24 DDPO — diffusion-as-MDP PG.
27. FPO 2025 (arXiv:2507.21053) — capstone; assumes 3, 6, 14, 26. *(Optional 28th: Rafailov et al. 2023 DPO.)*

Load-bearing links: #6, #14, #26 — cut them and the flow-PG capstone is unreadable.

### 11.6 Consensus, disagreements, outlook

- **Consensus `[ESTABLISHED]`:** exact-likelihood PG is the from-scratch reference;
  generative policies win on multimodal demos; covariate shift, reward overoptimization,
  and seed variance are real failure modes; pre-training scale changed robotics more
  (2023–24) than any single algorithm; no safety method certifies hardware under sim-to-real gap.
- **Disagreements `[CONTESTED]`:** from-scratch vs post-training; exact vs surrogate
  likelihood; imagination vs planning; end-to-end vs modular; trust in foundation critics;
  GFlowNet/diffusion/flow unification.
- **Outlook:** what would settle it — a from-scratch flow-PG beating tuned PPO/SAC on
  dense locomotion at equal compute, or a certified-safe real-robot RL deployment with a
  stated model-error bound. Until then: pre-train generative, post-train carefully, measure honestly.

---

## Slice map (where the detail lives)

| § | Slice | Words |
|---|---|---|
| 1, 4 (foundations) | `01-history-and-foundations.md` | ~3.9k |
| 2, 5 | `02-taxonomy-robotics-rl.md` | ~6.0k |
| 3 (generative), 10 | `03-generative-robot-policies.md` | ~4.1k |
| 4 (math) | `04-math-foundations-flow-rl.md` | ~4.4k |
| 1/8/9 (discovery) | `05-scientific-discovery-rl.md` | ~4.6k |
| 6, 7 | `06-benchmarks-scaling-efficiency.md` | ~5.0k |
| 8, 9, 10, 11 | `07-frontier-open-problems-roadmap.md` | ~4.7k |

Caveats preserved from slices: FPO venue is repo-reported (arXiv:2507.21053 verified);
flagged 2026 arXiv IDs from `FINDINGS.md` were not independently re-verified;
Octo first-authorship and PopArt venue form flagged in-slice. Check those before citing formally.
