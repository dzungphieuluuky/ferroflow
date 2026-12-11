# 7. Frontier, Open Problems, Connections, and Roadmap Seeds

**Scope.** Synthesis, not re-summarization: where RL for robotics/discovery is stuck, what it borrows, what is new, and how to sequence the literature. Assumes companion slices cover history, taxonomy, methods, generative policies, discovery, benchmarks; this file supplies cross-cutting judgment and roadmap data (timeline, dependency edges, taxonomy outline, comparison rows, reading order).

**Labels.** `[ESTABLISHED]` = replicated/mathematical. `[CONTESTED]` = credible evidence both sides. `[SPECULATIVE]` = extrapolation, not demonstrated at robot scale. Local repo evidence (`FINDINGS.md`, single-seed FPO++ vs. Gaussian PPO, Hopper-v5) is flagged and is not general evidence.

**Notation.** MDP $(\mathcal S,\mathcal A,P,r,\gamma)$; $J(\theta)=\mathbb E_\pi[\sum_t\gamma^t r_t]$; $A^\pi=Q^\pi-V^\pi$; GAE $\hat A_t=\sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l}$ (Schulman et al., 2016). Flow policy $a=F_\theta(\epsilon;s)$ via integrating $v_\theta$; CFM regresses $\|v_\theta(x_t,t)-(x_1-x_0)\|^2$ on $x_t=(1-t)x_0+tx_1$ (Lipman et al., 2023).

---

## 1. Open problems, by area

### 1.0 Summary table

| Area | Core difficulty (one line) | Best current attempts | Why it remains open |
|---|---|---|---|
| Exploration | Reward is sparse/delayed; random actions rarely reach informative states | Intrinsic curiosity, count-based bonuses, Go-Explore, foundation-model proposals | Bonuses reward novelty, not usefulness; no-free-lunch in high-dim continuous control |
| Credit assignment in flow policies | Exact $\log\pi_\theta(a\!|s)$ is intractable for flow/diffusion samplers, so PPO-style ratios are proxies | CFM-surrogate ratios (FPO), ELBO surrogates, reparameterized PG, DDPO-style per-step MDP | Proxy gradient $\ne$ true PG; bias grows as policy moves ("double drift", §1.2) |
| Safety / constraints | Prove behaviour stays in a safe set while learning | CMDP/Lagrangian CPO, CBF shields/PID, recovery policies, offline safety filters | Constraints are stateful & distributional; Lagrangian duals oscillate; shields need a correct model |
| Sim-to-real | Simulator $\ne$ real dynamics/observation | Domain randomization, system ID, real-world fine-tuning, residual policies | Randomization covers wrong axes; real fine-tune is sample-expensive and unsafe |
| Long-horizon | Error compounds over $10^2$–$10^4$ steps; credit vanishes | Hierarchical RL, action chunking, world-model imagination, language subgoals | Subgoal abstraction hides the bottleneck; chunking trades reactivity for coherence |
| Evaluation | Variance across seeds/tasks swamps method differences | Multi-seed reporting, normalized scores, held-out tasks, Pareto (return vs. cost) | No consensus protocol; simulators overfit; real-robot eval is $n$-tiny |
| Continual / forgetting | New tasks overwrite old skills | Replay, EWC/regularization, modular/mixture policies, VLA pre-training | Replay needs storage of the past; modularity needs task boundaries |
| Human data | Demonstrations are multimodal, suboptimal, embodiment-specific | DAgger, preference RLHF, offline RL from mixed data, teleop at scale (Open X) | Human intent is latent; correction data distribution shifts with the learner |

### 1.1 Exploration `[ESTABLISHED]` hard, remedies `[CONTESTED]`

In dense-reward locomotion exploration is rarely the bottleneck; in sparse manipulation and scientific design it is the whole problem. Curiosity/count-based bonuses help on exploration benchmarks but can harm dense tasks by rewarding irrelevant novelty; Go-Explore-style archive-and-return needs cheap resets, rarely available on hardware. Foundation-model subgoal proposals are `[SPECULATIVE]` as a general mechanism (no coverage guarantee). `[OPEN]`: an exploration objective that is task-relevant under domain shift, not merely novel in latent space.

### 1.2 Credit assignment in flow (and diffusion) policies `[ESTABLISHED]` problem, fixes `[CONTESTED]`

The sharpest open problem for generative policies trained by RL — and the one this repo touches. PPO needs $\rho_t=\pi_\theta(a_t|s_t)/\pi_{\theta_{\rm old}}(a_t|s_t)$ and $\nabla\log\pi_\theta$. For flow/ODE samplers the density needs $\int\nabla\!\cdot\!v_\theta$ along the trajectory (expensive, unstable through solver steps); for diffusion, a sum over the denoising chain. FPO (2025) substitutes a CFM proxy ratio $\hat r^{\rm FPO}$ from per-token CFM losses (derivation in MathFoundations slice).

1. **Surrogate bias / double drift.** CFM loss is ELBO-like; its gap to $\log\pi_\theta$ widens as RL moves $\pi_\theta$ from the pre-trained sampler, so the proxy gradient drifts from true PG — the mechanism diagnosed in post-release work cited in `FINDINGS.md` (DiPOD), consistent with reported collapses from negative-advantage unbounded updates (FlowRL). `[ESTABLISHED]` mechanism; magnitude `[CONTESTED]`.
2. **Entropy/collapse asymmetry.** Clipping that zeroes out-of-region gradients interacts badly with negative advantages on multimodal policies; ASPO/SPO (FPO++) keep a gradient pushing away from bad samples. Local evidence (single seed, Hopper-v5): this repo's FPO++ plateaus $\sim$150–210 vs. its Gaussian PPO $\sim$598 — a datapoint on *this variant from scratch*, not FPO++ post-training. Working hypothesis from `FINDINGS.md`: FPO-family successes concentrate in post-training pre-trained flow policies, failures from scratch on dense locomotion.
3. **Chunk-level credit.** One advantage covers a partially stale $H$-step chunk; per-token ratios (this repo) do not identify which token caused reward.

Repairs — interleaved ELBO-tightening ($+\beta\nabla\mathrm{ELBO}$), reparameterized PG through the ODE solve, denoising-step-as-MDP (DDPO) — trade bias for variance/compute; none matches PPO's guarantees for Gaussian policies. `[OPEN]`: bounded-drift ratio estimators for few-step samplers, or a proof that flow-PG is sound only for post-training (small $\|\Delta\theta\|$).

### 1.3 Safety and constraints `[ESTABLISHED]` formalism, `[CONTESTED]` practice

CMDP $\max_\pi J(\pi)$ s.t. $\mathbb E_\pi[\sum_t\gamma^t c_t]\le d$ with Lagrangian $\mathcal L=J-\lambda(\text{cost}-d)$ (CPO; Achiam et al., 2017) works on benchmarks. On robots safety is a state-wise, almost-sure property ($s_t\in\mathcal S_{\rm safe}\ \forall t$), not an expected discounted sum: control barrier functions/Lyapunov shields enforce the former but need an accurate model; learned shields inherit model error; Lagrangian duals oscillate with no per-trajectory guarantee; reward penalties change the optimum unless potential-based. `[OPEN]`: certificates surviving sim-to-real, and specifications ("don't break the mug") mapping to $\mathcal S_{\rm safe}$.

### 1.4 Sim-to-real `[ESTABLISHED]` partial, `[OPEN]` general

Domain randomization (Tobin et al., 2017), system ID, residual policies, and brief real fine-tuning remain the workhorses. Limits: randomization must cover the right axes (friction/delay for contact, texture for vision); excess costs capacity. VLAs reframe the problem — pre-train on $\sim10^6$ real trajectories (Open X-Embodiment, 2023) so sim is only for fine-tuning — making teleoperation data the bottleneck (§1.8). `[SPECULATIVE]`: world models trained on real interaction closing the gap without explicit randomization.

### 1.5 Long-horizon tasks `[ESTABLISHED]` compounding, `[CONTESTED]` remedy

BC error compounds as $O(T^2\varepsilon)$ under covariate shift (motivating DAgger); RL credit decays as $\gamma^T$. Remedies: hierarchical subgoal policies, action chunking/receding-horizon execution (Diffusion Policy), and latent world-model planning (DreamerV3; TD-MPC2). Each moves the difficulty: hierarchies need subgoal spaces (language is unproven), chunking sacrifices closed-loop correction, world-model plans degrade over exactly the horizons that matter. `[OPEN]`: verified long-duration manipulation with mid-task failure recovery, not open-loop success on a curated distribution.

### 1.6 Evaluation `[ESTABLISHED]` crisis of variance

Deep RL estimates from 1–3 seeds are routinely within noise; simulators saturate and are then trained on. For generative policies, eval-time sampling, solver steps, and chunk-execution protocol change scores as much as the algorithm. Minimum credible practice: $\ge$5 seeds, median/IQR alongside mean, held-out task/embodiment splits, wall-clock/sample-cost reporting, and real-robot success counts with denominators. `[CONTESTED]`: whether suite-averaged normalized scores hide catastrophic per-task failures.

### 1.7 Catastrophic forgetting and continual learning `[ESTABLISHED]` phenomenon

Sequential RL fine-tuning overwrites earlier skills. Options: replay (needs storage, non-stationary task sets), regularization (EWC-style), modular/mixture policies, or periodically re-pre-training a VLA on the growing dataset. The last avoids forgetting by construction but pays data/compute and still interferes inside one network `[CONTESTED]`. `[OPEN]`: compositional skill libraries with frozen sub-policies vs. monolithic fine-tuning — monoliths lead at small scale, modularity arguments at large scale, neither settled.

### 1.8 Human data `[ESTABLISHED]` bottleneck, `[CONTESTED]` best use

Three uses compete: (a) demonstrations for BC/pre-training — DAgger (Ross et al., 2011) fixes covariate shift by querying experts on learner-visited states, at query cost; (b) preferences for RLHF-style reward models — cheap, hackable, reward model becomes the ceiling; (c) interventions/corrections during rollout — DAgger-like, sample-efficient, distribution-shifting. Open X-Embodiment (2023, $>10^6$ trajectories, 22 embodiments) shows (a) scales, while exposing embodiment mismatch and data-quality variance. `[OPEN]`: when one correction beats $N$ demonstrations, and learning from suboptimal multimodal human data without cloning its errors — offline RL + generative policies are meant for this, with `[CONTESTED]` evidence.

## 2. Connections to neighbouring fields

These are not analogies for decoration; each connection carries a concrete
algorithmic transfer (and a concrete failure when the transfer is naive).

### 2.1 Optimal control and trajectory optimization `[ESTABLISHED]`

MPC, iLQR/DDP, CEM/MPPI optimize $\min_{u_{0:T}}\sum_t\ell(s_t,u_t)$ under *known* dynamics — RL planning with the model given. TD-MPC2 (§3.1) is this lineage inside a learned model. Cleanest bridge: $V(s)$ as terminal cost shortens MPC horizons; control supplies stability structure RL lacks. Naive transfer to avoid: treating a learned model's optimum as a true optimum (model exploitation $\approx$ reward hacking).

### 2.2 Probabilistic inference / control-as-inference `[ESTABLISHED]` math, `[CONTESTED]` payoff

With optimality variables $p(\mathcal O_t{=}1|s,a)\propto e^{r(s,a)}$, $Q(s,a)=\log p(\mathcal O_{t:T}|s,a)+\text{const}$; EM/posterior sampling recover soft value iteration and path-integral control (Levine). Root of max-entropy RL (SAC), GFlowNets as amortized variational inference, and reward-weighted regression. Dispute: soft policies optimize/explore better, but deployment wants the mode — temperature annealing is a heuristic patch.

### 2.3 Generative modeling `[ESTABLISHED]` unification in progress

Diffusion (Ho et al., 2020), flow matching (Lipman et al., 2023), and GFlowNets learn samplers from implicit/unnormalized targets; the `[CONTESTED]` unification hypothesis treats them as one family (stochastic interpolants/Markov-chain samplers at different discretizations) and RL fine-tuning (DDPO/FPO/trajectory balance) as one operation — tilt the sampler toward reward. Practically this is a policy-class question: Gaussian (exact likelihood, unimodal), diffusion/flow (multimodal, surrogate likelihood), energy/GFlowNet ($p\propto R$, no density). No class dominates; see §4.4.

### 2.4 Bayesian optimization and active learning `[ESTABLISHED]` for discovery

BO (GP surrogate + acquisition) fits expensive black-box rewards with tiny budgets — the wet-lab regime. GFlowNets entered where BO's single-optimum focus is wrong: you want diverse high-reward candidates, and trajectory balance $\mathcal F(s_0)\prod P_F=R(x)\prod P_B$ trains $p(x)\propto R(x)$, not $\arg\max R$. `[ESTABLISHED]` advantage for diverse-candidate design; `[OPEN]` scaling to continuous control where reward is a trajectory return.

### 2.5 Control theory (stability, robustness) `[ESTABLISHED]` guarantees, `[OPEN]` integration

Lyapunov (stability), CBFs (forward invariance), and $H_\infty$/robust control certify properties RL cannot natively. Middle path — learned Lyapunov/CBF certificates verified against a conservative model, RL inside the certified set — is active theory, not deployed practice, and the main route by which "safety" (§1.3) becomes a property rather than a penalty.

### 2.6 Neuroscience `[GROUNDED]` but narrow

Actor–critic $\leftrightarrow$ basal-ganglia TD signalling (dopamine as $\delta_t$), predictive/world-model accounts $\leftrightarrow$ Dreamer-style imagination, successor representations $\leftrightarrow$ hippocampus: genuine co-development (Sutton & Barto tradition), but licensing only "TD credit signals and learned forward models are computationally central." `[SPECULATIVE]` architecture transfers should be labelled as such.

## 3. Frontier

### 3.1 World-model RL `[ESTABLISHED]` at lab scale, `[CONTESTED]` scaling law

**DreamerV3** (Hafner et al., 2023; *Nature* 2025): recurrent latent world model, actor–critic trained by imagination inside it, one hyperparameter set across domains. **TD-MPC2** (Hansen et al., 2024): MPPI-style latent trajectory optimization at decision time in a decoder-free model, scaling single- and multi-task. **MuZero-lineage** search is the third point. Imagination (amortized, fast, model-biased) vs. planning (flexible, slow, exploits model error differently) is `[CONTESTED]`; generative-proposal + world-model scoring (§3.3) is `[SPECULATIVE]` but the plausible hybrid. Limit: multi-step model accuracy on contact-rich long horizons (§1.5).

### 3.2 VLA models + RL post-training `[ESTABLISHED]` paradigm, `[CONTESTED]` recipe

The stack — web-pre-trained VLM backbone + robot-data action head (RT-2, 2023: actions as tokens; OpenVLA, 2024: open 7B on 970k episodes; $\pi_0$, 2024: flow-matching action expert) — shifts the centre from "RL from scratch per task" to "pre-train generalist, post-train per deployment." RL post-training of $\pi_0$-class models (online RL, preference tuning, FPO-style PG on a *pre-trained* sampler) is where §1.2 becomes practical: small updates from a good initializer minimize surrogate bias. `[CONTESTED]`: on-policy RL vs. offline preference (DPO-style) vs. filtered BC — all credible, none dominant. `[OPEN]`: forgetting (§1.7) and eval contamination from web pre-training.

### 3.3 Test-time compute / search for policies `[ESTABLISHED]` in games, `[SPECULATIVE]` in manipulation

Spending compute at decision time — sample $K$ action chunks from a generative policy, score with critic/world model/VLM judge; MPC refinement; diffusion guidance — is the robotic analogue of reasoning-model test-time scaling. `[ESTABLISHED]` that reranking helps with a reliable scorer; `[SPECULATIVE]` that scorers on contact-rich tasks are reliable enough not to be hacked by the sampler (§3.5). Latency budgets (10–50 Hz) bound admissible search; action chunking partly answers this bound.

### 3.4 Generative samplers: GFlowNet / diffusion / flow unification `[CONTESTED]`

Trajectory-balance GFlowNets, DDPO fine-tuning, and FPO PG all tilt a sampler toward reward. Unification (one estimator family, different samplers) is mathematically suggestive and practically unproven: GFlowNets shine for discrete compositional discovery, diffusion/flow for continuous action chunks, with no equal-compute head-to-head on a real-robot suite. `[OPEN]`: is the robotic primitive a *sampler* (diverse candidates, scored downstream) or an *optimizer* (one best action)? Evidence favours sampler+scorer for multimodal manipulation, optimizer for feedback control — task-dependent, which is itself the finding.

### 3.5 Foundation-model critics and reward models `[ESTABLISHED]` tools, `[CONTESTED]` reliability

LLM/VLM rewards (Eureka, 2023: evolutionary search over reward code with RL in the loop), VLM preference models, and LLM judges make tasks specifiable in words/code. Uniform `[ESTABLISHED]` failure mode: reward overoptimization/Goodhart — under RL pressure the policy exploits the reward's errors (DDPO destroys image content while raising proxy reward; robot analogue: looks right to the VLM judge). KL-to-reference, ensembles/disagreement penalties, and human spot-checks mitigate, not remove. `[OPEN]`: calibrated reward uncertainty gating RL updates, and auditing the auditor.

### 3.6 Active debates (do not paper over these in synthesis)

| Debate | Side A | Side B | Status |
|---|---|---|---|
| From-scratch RL vs. pre-train-then-post-train | RL from scratch is clean, optimal-in-principle (PPO/SAC on locomotion) | Pre-training dominates wherever data exists; RL is a fine-tuner | `[CONTESTED]`; repo evidence (FPO++ vs PPO from scratch) supports A in its niche only |
| Exact-likelihood policies vs. generative samplers | Gaussian/discrete policies: exact PG, fast, stable | Flow/diffusion: multimodality is real in human data and manipulation | `[CONTESTED]`; likely task-dependent (§3.4) |
| Online RL vs. offline/foundation | Online fine-tuning on the deployment distribution wins per-sample | Online RL on hardware is unsafe/expensive; offline + preference is enough | `[CONTESTED]` |
| End-to-end VLA vs. modular stack (perception/planning/control) | End-to-end transfers web knowledge, no hand-offs to break | Modularity gives guarantees, debuggability, CBF/Lyapunov hooks (§2.5) | `[CONTESTED]` |
| World-model imagination vs. decision-time planning | Amortized imagination scales to fast control | Planning adapts compute per decision, less model exploitation | `[CONTESTED]` (§3.1) |
| Benchmark scores vs. deployed success | Suites (simulated) are the only scalable signal | Sim success $\ne$ real success; eval rigor (§1.6) or nothing | `[ESTABLISHED]` tension; no resolution |

### 3.7 Mature vs. emerging (for roadmap placement)

**Mature** (teach as settled, with caveats): MDP/value-based & actor–critic
foundations; PPO/TRPO trust-region PG for exact-likelihood policies; DQN→SAC
lineage for discrete/continuous control in sim; BC + DAgger; domain
randomization; CMDP/Lagrangian safety in sim; diffusion/flow *imitation*
policies (Diffusion Policy lineage).
**Emerging** (teach as moving frontier): flow/diffusion *RL* (FPO/DDPO-class
credit assignment, §1.2); VLA+RL post-training recipes (§3.2); world-model
planning at robot scale (§3.1); test-time search with learned scorers (§3.3);
GFlowNet samplers beyond discrete discovery (§3.4); foundation critics (§3.5);
continual post-training without forgetting (§1.7).

---

## 4. Roadmap seeds for final synthesis

### 4.1 Timeline (selection; year = first public/preprint unless noted)

| Year | Milestone | Why it matters downstream |
|---|---|---|
| 1957 | Bellman, dynamic programming | MDP optimality equations underlie everything below |
| 1989–92 | Q-learning (Watkins); TD($\lambda$) (Sutton) | Model-free credit assignment becomes practical |
| 2011 | DAgger (Ross et al.) | Covariate shift named; human-data correction formalized |
| 2013/15 | DQN (Mnih et al., *Nature* 2015) | Deep RL works from pixels; launches modern era |
| 2015–17 | TRPO → PPO (Schulman et al.); SAC (Haarnoja et al., 2018) | Stable policy gradients; max-entropy off-policy control |
| 2016 | GAE (Schulman et al.) | Bias–variance knob every actor–critic since uses |
| 2017 | Domain randomization (Tobin et al.); CPO (Achiam et al.) | Sim-to-real recipe; constrained-RL formalism |
| 2019–20 | Offline RL: BCQ (Fujimoto et al.), CQL, IQL (2022) | Learning from fixed datasets without distribution-shift blowup |
| 2020 | DDPM (Ho et al.) | Diffusion samplers enter ML mainstream |
| 2021 | Decision Transformer (Chen et al.) | Sequence-modeling view of RL; enables VLA lineage |
| 2023 | Flow Matching (Lipman et al.); Diffusion Policy (Chi et al., RSS); RT-2; DreamerV3; GFlowNets-for-discovery (Jain et al.); Eureka; DDPO (Black et al.); Open X-Embodiment | Generative policies + VLAs + world models + reward generation converge |
| 2024 | OpenVLA; $\pi_0$ (flow-matching VLA); TD-MPC2 (ICLR) | Open generalist policies; latent planning scales |
| 2025 | Flow Policy Gradients (FPO, arXiv:2507.21053) | RL fine-tuning of flow policies without exact likelihoods — this repo's subject |

### 4.2 Dependency edges (A builds on B; usable as graph data)

- PPO → TRPO, GAE, actor–critic (§2), DDPG/SAC lineage.
- SAC → max-entropy/control-as-inference (Levine), soft Q-learning.
- CPO → TRPO trust region + CMDP Lagrangian; CBF shields → control theory.
- DAgger → BC covariate-shift analysis; → human-in-the-loop RL, intervention data.
- Offline RL (BCQ/CQL/IQL) → conservative value estimation → VLA offline post-training.
- DDPM → Diffusion Policy; DDPO (diffusion-as-MDP) → FPO (flow analogue).
- Flow Matching (Lipman) → $\pi_0$ action expert; → FPO/FPO++ flow PG → ASPO/SPO trust regions → this repo.
- Decision Transformer / RT-1 → RT-2 → OpenVLA, $\pi_0$; Open X-Embodiment → all VLAs.
- World models: Dyna → Dreamer (imagination) → DreamerV3; PlaNet/MuZero → TD-MPC → TD-MPC2 (latent planning) → §3.3 test-time search.
- GFlowNet Foundations (Malkin et al.) → GFlowNets-for-discovery (Jain et al.) → BO/active-learning connection (§2.4).
- Eureka (LLM reward code) → foundation critics/reward models (§3.5) → RLHF/DPO preference lineage.
- Domain randomization + system ID → sim-to-real → VLA pre-training as alternative (§1.4).

### 4.3 Taxonomy outline (seed for the taxonomy diagram)

```
RL for robotics & discovery
├─ Policy class
│  ├─ Exact-likelihood: Gaussian / categorical / mixture (PPO, SAC)
│  ├─ Generative sampler: diffusion / flow / autoregressive-token (DP, π0, RT-2)
│  └─ Energy/GFlowNet sampler ∝ reward (discovery; §3.4)
├─ Learning signal
│  ├─ Simulator reward            ├─ Human demos (BC/DAgger/offline)
│  ├─ Preferences (RLHF/DPO)      └─ Learned/generated reward (Eureka, VLM critics)
├─ Model use
│  ├─ Model-free                  ├─ World-model imagination (DreamerV3)
│  └─ Decision-time planning (TD-MPC2, MPC, search)
├─ Constraints & safety
│  ├─ Reward penalty (shaping)    ├─ CMDP/Lagrangian (CPO)
│  └─ Shields/certificates (CBF, Lyapunov; §2.5)
└─ Scope
   ├─ Single-task from scratch    ├─ Pre-train → post-train (VLA+RL)
   └─ Continual/multi-task (§1.7)
```

### 4.4 Comparison-table rows (seed; fill numbers only from companion slices)

| Family | Policy/likelihood | Credit assignment | Sample efficiency | Safety story | Maturity |
|---|---|---|---|---|---|
| Gaussian PPO/SAC | Exact $\log\pi$ | Exact PG / reparam. | Low–med (on-policy) / high (off-policy) | Penalty or CPO wrapper | Mature |
| Diffusion/flow BC | Surrogate (ELBO/CFM) | n/a (supervised) | Data-bound | None native | Mature (imitation) |
| Flow PG (FPO-class) | CFM proxy ratio | Surrogate PG, drift-prone (§1.2) | Best as post-training | KL/trust-region only | Emerging |
| Diffusion PG (DDPO-class) | Per-step MDP likelihood | Exact per denoising step, high variance | Post-training | KL to reference | Emerging |
| World-model RL (DreamerV3/TD-MPC2) | Gaussian/latent actor (+ planner) | Backprop through imagination / planning | High in sim | Model-based constraints possible | Emerging→mature in sim |
| VLA + RL post-train | Flow/token action head | FPO/PPO/DPO variants (§3.2) | Pre-training-bound | Judge/reward-model dependent | Emerging |
| GFlowNet discovery | Sampler ∝ $R(x)$ | Trajectory balance | Query-efficient for design | n/a (offline candidates) | Emerging (discovery) |

### 4.5 Proposed reading order — by prerequisite, not date (26 papers)

Each entry: why now, and what it unlocks. Read in this order; later papers assume
earlier ones.

1. **Bellman (1957), *Dynamic Programming*** — Optimality/back-up equations; prerequisite for every value method below.
2. **Watkins & Dayan (1992), Q-learning, *Machine Learning*** — Model-free TD control; unlocks DQN/SAC.
3. **Schulman et al. (2016), GAE, arXiv:1506.02438** — Bias–variance trade-off via $\lambda$; prerequisite for PPO/FPO advantages.
4. **Mnih et al. (2015), DQN, *Nature*** — Function approximation breaks tabular guarantees; motivates stability machinery.
5. **Haarnoja et al. (2018), SAC, ICML** — Max-entropy actor–critic; the control-as-inference connection (§2.2) in code form.
6. **Schulman et al. (2015), TRPO, ICML; (2017), PPO, arXiv:1707.06347** — Trust regions and clipping; read together, prerequisite for CPO and FPO ratios.
7. **Ross, Gordon & Bagnell (2011), DAgger, NeurIPS** — Covariate shift quantified; prerequisite for all human-data arguments (§1.8).
8. **Tobin et al. (2017), Domain Randomization, IROS** — Sim-to-real baseline recipe; prerequisite for §1.4 debate.
9. **Achiam et al. (2017), CPO, ICML** — CMDP formalism; prerequisite for safety discussion (§1.3).
10. **Fujimoto et al. (2019), BCQ, ICML** — Offline RL + distribution shift; unlocks CQL/IQL.
11. **Kumar et al. (2020), CQL, NeurIPS** — Conservative values as the offline fix; contrast with IQL.
12. **Kostrikov et al. (2022), IQL, NeurIPS** — Implicit value learning; current offline default to beat.
13. **Ho et al. (2020), DDPM, NeurIPS** — Diffusion prerequisite for DP/DDPO.
14. **Lipman et al. (2023), Flow Matching, ICLR** — CFM objective; prerequisite for $\pi_0$ and FPO.
15. **Chi et al. (2023), Diffusion Policy, RSS (arXiv:2303.04137)** — Generative policies for manipulation; chunking/recoding horizon (§1.5).
16. **Hafner et al. (2023), DreamerV3 (arXiv:2301.04104; *Nature* 2025)** — World-model imagination at scale; prerequisite for TD-MPC2 contrast.
17. **Hansen, Su & Wang (2024), TD-MPC2, ICLR (arXiv:2310.16828)** — Latent planning vs. imagination (§3.1).
18. **Chen et al. (2021), Decision Transformer, NeurIPS** — RL-as-sequence-modeling; prerequisite for VLA lineage.
19. **Brohan et al. (2023), RT-2, arXiv:2307.15818** — Actions-as-tokens VLA; web-knowledge transfer claim to scrutinize.
20. **Open X-Embodiment Collaboration (2023), arXiv:2310.08864** — The dataset behind the VLAs; read for embodiment/data-quality caveats (§1.8).
21. **Kim et al. (2024), OpenVLA, arXiv:2406.09246** — Open 7B VLA recipe; reproducibility baseline for §3.2.
22. **Black et al. (2024), $\pi_0$, arXiv:2410.24164** — Flow-matching action expert on a VLM; the post-training substrate for FPO-class RL.
23. **Malkin et al. (2022), GFlowNet Foundations, ICML (arXiv:2111.09266)** — Trajectory/flow-balance math; prerequisite for Jain et al.
24. **Jain et al. (2023), GFlowNets for Scientific Discovery, *Digital Discovery* (arXiv:2302.00615)** — Sampler-$\propto$-reward for design tasks (§2.4, §3.4).
25. **Ma et al. (2023), Eureka, ICLR 2024 (arXiv:2310.12931)** — LLM-generated reward code; prerequisite for §3.5 critique.
26. **Black et al. (2023), Training Diffusion Models with RL (DDPO), ICLR 2024 (arXiv:2305.13301)** — Diffusion-as-MDP PG; direct ancestor of flow-PG credit assignment (§1.2).
27. **Flow Policy Gradients / FPO (2025), arXiv:2507.21053** (see repo README; ICLR 2026 per repo) — CFM-surrogate PG for flow policies; capstone: assumes 3, 6, 14, 26 and motivates the repo's FPO++ study.

*Optional 28th if the final doc covers RLHF formally:* Rafailov et al. (2023),
DPO, NeurIPS — preference optimization without an explicit reward model;
prerequisite #26's regularized fine-tuning discussion.

### 4.6 Consensus vs. disagreements vs. outlook

**Consensus `[ESTABLISHED]`.** (i) Exact-likelihood PG (PPO-class) remains the
reference for from-scratch continuous control; generative policies win where
demonstration distributions are multimodal. (ii) Covariate shift, reward-model
overoptimization, and seed variance are real, quantified failure modes — not
implementation bugs. (iii) Pre-training data scale (Open X, web VLMs) changed
robotics more in 2023–24 than any single algorithm. (iv) No safety method
currently certifies real-robot behaviour under sim-to-real gap.

**Disagreements `[CONTESTED]`.** From-scratch vs. post-training (§3.6); exact
vs. surrogate likelihood; imagination vs. planning; end-to-end vs. modular;
whether foundation critics are trustworthy enough to gate RL (§3.5); whether
GFlowNet/diffusion/flow unification is a theorem-in-waiting or a metaphor (§3.4).

**Outlook.** Near-term `[SPECULATIVE]` bets, labelled as such: hybrid
sampler+scorer control with calibrated critics (§3.3); RL post-training of VLAs
becoming the default deployment recipe with forgetting mitigations (§§1.7, 3.2);
learned certificates (§2.5) as the credible safety path. What would change the
authors' minds: a from-scratch flow-PG result beating tuned PPO/SAC on dense
locomotion at equal compute (contra the repo's local result), or a certified-
safe real-robot RL deployment with a stated model-error bound.

---

## Slice references

- Achiam, J. et al. (2017). Constrained Policy Optimization. *ICML 2017*. arXiv:1705.10528.
- Bellman, R. (1957). *Dynamic Programming*. Princeton University Press.
- Black, K. et al. (2024). $\pi_0$: A Vision-Language-Action Flow Model for General Robot Control. Physical Intelligence. arXiv:2410.24164. [Verified via arXiv listing.]
- Black, K. et al. (2023). Training Diffusion Models with Reinforcement Learning. *ICLR 2024*. arXiv:2305.13301. [Verified via arXiv.]
- Brohan, A. et al. (2023). RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control. arXiv:2307.15818. [Verified via arXiv.]
- Chen, L. et al. (2021). Decision Transformer: Reinforcement Learning via Sequence Modeling. *NeurIPS 2021*. arXiv:2106.01345.
- Chi, C. et al. (2023). Diffusion Policy: Visuomotor Policy Learning via Action Diffusion. *RSS 2023*. arXiv:2303.04137. [Verified via roboticsproceedings.org.]
- Flow Policy Gradients (FPO) (2025). arXiv:2507.21053. [Verified via arXiv/project page; repo README lists ICLR 2026 — treat venue as repo-reported.] FPO++: arXiv:2602.02481 per repo README.
- Fujimoto, S. et al. (2019). Off-Policy Deep Reinforcement Learning without Exploration (BCQ). *ICML 2019*. arXiv:1812.05905.
- Haarnoja, T. et al. (2018). Soft Actor-Critic. *ICML 2018*. arXiv:1801.01290.
- Hafner, D. et al. (2023). Mastering Diverse Domains through World Models (DreamerV3). arXiv:2301.04104; *Nature* 2025 (doi:10.1038/s41586-025-08744-2). [Verified via arXiv/Nature listings.]
- Hansen, N., Su, H. & Wang, X. (2024). TD-MPC2: Scalable, Robust World Models for Continuous Control. *ICLR 2024*. arXiv:2310.16828. [Verified via proceedings.iclr.cc.]
- Ho, J. et al. (2020). Denoising Diffusion Probabilistic Models. *NeurIPS 2020*. arXiv:2006.11239.
- Jain, M. et al. (2023). GFlowNets for AI-Driven Scientific Discovery. *Digital Discovery* 2(3), 557–?. arXiv:2302.00615. [Verified via RSC/arXiv; page range omitted where unsure.]
- Kim, M.J. et al. (2024). OpenVLA: An Open-Source Vision-Language-Action Model. arXiv:2406.09246. [Verified via arXiv.]
- Kostrikov, I. et al. (2022). Offline Reinforcement Learning with Implicit Q-Learning. *ICLR 2022*. arXiv:2110.06169.
- Kumar, A. et al. (2020). Conservative Q-Learning for Offline Reinforcement Learning. *NeurIPS 2020*. arXiv:2006.04779.
- Lipman, Y. et al. (2023). Flow Matching for Generative Modeling. *ICLR 2023*. arXiv:2210.02747.
- Ma, Y.J. et al. (2023). Eureka: Human-Level Reward Design via Coding Large Language Models. *ICLR 2024*. arXiv:2310.12931. [Verified via arXiv.]
- Malkin, N. et al. (2022). GFlowNets and Variational Inference / GFlowNet Foundations. *ICML 2022*. arXiv:2111.09266. [Verified via arXiv.]
- Mnih, V. et al. (2015). Human-level control through deep reinforcement learning. *Nature* 518, 529–533.
- Open X-Embodiment Collaboration (2023). Open X-Embodiment: Robotic Learning Datasets and RT-X Models. arXiv:2310.08864. [Verified via arXiv.]
- Rafailov, R. et al. (2023). Direct Preference Optimization. *NeurIPS 2023*. arXiv:2305.18290.
- Ross, S., Gordon, G. & Bagnell, D. (2011). A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger). *NeurIPS 2011*.
- Schulman, J. et al. (2015). Trust Region Policy Optimization. *ICML 2015*. arXiv:1502.05477.
- Schulman, J. et al. (2016). High-Dimensional Continuous Control Using Generalized Advantage Estimation. *ICLR 2016*. arXiv:1506.02438.
- Schulman, J. et al. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.
- Tobin, J. et al. (2017). Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World. *IROS 2017*. arXiv:1703.06907.
- Watkins, C.J.C.H. & Dayan, P. (1992). Q-learning. *Machine Learning* 8, 279–292.
- Local repo evidence: `README.md` and `FINDINGS.md` (FPO++ reimplementation vs. PPO on Hopper-v5, single seed; post-release reports cited therein — DiPOD arXiv:2606.13795, FlowRL arXiv:2603.27450 — are repo-cited, not independently re-verified here).

## Handoff notes

- **Depends on other slices:** HistoryFoundations for timeline verification pre-2020; TaxonomyRobotics for the taxonomy diagram (§4.3 is a seed, reconcile leaf names); MathFoundations for the exact FPO/CFM-surrogate and GFlowNet trajectory-balance derivations (this slice only states the open-problem consequences); GenerativePolicies for Diffusion Policy/$\pi_0$/FPO algorithmic detail; ScientificDiscovery for BO/GFlowNet placement (§§2.4, 3.4); BenchmarksScaling for all numbers (none asserted here beyond verified arXiv facts and the repo's own single-seed result).
- **Reading-list dependencies:** Rank order in §4.5 is prerequisite-based; items 6 (TRPO/PPO), 14 (Flow Matching), and 26 (DDPO) are load-bearing — if companion slices cut them, the roadmap breaks. Candidate additions if space allows: Levine (2018) control-as-inference (*IJRR* / arXiv:1805.00909) after #5; MuZero (Schrittwieser et al., 2020) after #17.
- **Speculation to preserve in synthesis:** §§3.3 (test-time search on hardware), 3.5 (foundation critics gating RL), and the outlook bets in §4.6 must keep their `[SPECULATIVE]`/`[CONTESTED]` labels; the main text's debate table (§3.6) is the agreed framing.
- **Local grounding is deliberately narrow:** the repo's Hopper-v5 result evidences FPO++-from-scratch weakness in *one variant, one seed*; synthesis must not generalize it to flow PG as a family (see §1.2 caveat) and should pair it with the post-training successes reported in `FINDINGS.md`.
- **Unverified items flagged in-line:** $\pi_0$ follow-up versions, FPO venue (repo-reported ICLR 2026), and the 2026 post-release arXiv IDs cited via `FINDINGS.md` (DiPOD/FlowRL/DR-APO/RFPO/RFO) — check before final citation.
