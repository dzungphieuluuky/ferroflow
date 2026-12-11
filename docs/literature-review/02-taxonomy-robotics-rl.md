# 2. A Taxonomy of Reinforcement Learning for Robotics, by Methodology

## 2.0 Scope and reading guide

This slice classifies robotics RL by **methodology — what is learned, what data may be
reused, where supervision comes from, and what is assumed at deployment** — not by date
or by benchmark. Dates appear only where they explain why a family emerged.

The categories below are routinely treated as a partition. They are not. In current
practice they are **orthogonal axes that compose**: a system may be off-policy *and*
model-based *and* trained in randomized simulation *and* fine-tuned from demonstrations
with a safety filter. A useful taxonomy therefore separates the axes before comparing
the families that fix one axis and vary the others:

- **(A) Data regime.** Can past transitions be revisited? (on-policy vs off-policy vs
  fixed offline dataset)
- **(B) Use of dynamics.** Is a model of $p(s'\mid s,a)$ learned, and if so is it used
  for planning, for generating synthetic rollouts, or not at all?
- **(C) Source of supervision.** A scalar reward, a demonstrator, a human preference,
  a task distribution, or a constraint?
- **(D) Temporal abstraction.** One reactive policy, or a hierarchy of skills/options?
- **(E) Train–deploy mismatch.** Is training done on the deployment robot, in
  simulation, or offline — and what bridges the gap?
- **(F) Safety specification.** Is safety a soft reward term, an expected-cost
  constraint, a per-step constraint, or an external shield?

The nine families in §2.2 each fix a position on one or two of these axes. Section 2.4
gives the composed "stacks" actually deployed. Throughout, notation is standard:
$M=(\mathcal S,\mathcal A,p,r,\gamma)$, $J(\pi)=\mathbb E_\pi[\sum_t \gamma^t r_t]$,
$Q^\pi(s,a)$, $A^\pi=Q^\pi-V^\pi$.

**Local grounding.** This repository (`flow-policy-optimization`) implements an
on-policy, model-free method whose actor is a flow-matching (generative) policy over
action chunks, updated with a PPO/ASPO-style trust-region surrogate built from CFM
ratios rather than exact likelihoods (FPO, arXiv:2507.21053; FPO++, arXiv:2602.02481).
It is a useful reminder that *policy parameterization* (Gaussian, deterministic,
diffusion/flow, autoregressive) is yet another axis, independent of every family below:
the same on/off-policy or offline machinery can wrap any of them, and most of the
instability specific to generative actors comes from the parameterization, not from
the family.

## 2.1 Master table

| Family | Fixes axis | Core object learned | Data reuse | Dynamics model? | Supervision | Robotics sweet spot | Characteristic failure |
|---|---|---|---|---|---|---|---|
| Model-free on-policy | A | $\pi_\theta$, $V$ | No (fresh rollouts) | No | Reward | Parallel simulation (locomotion, quadrotors) | Sample hunger; unsafe exploration on hardware |
| Model-free off-policy | A | $\pi$, $Q$ (often 2 critics) | Yes (replay) | No | Reward | Real-robot fine-tuning, grasping/manipulation | Extrapolation error, bootstrapping instability |
| Model-based | B | Dynamics model (+ reward/value) | Yes | Yes — planning or synthetic data | Reward (+ model loss) | Scarce real interaction, pixel observations | Model bias compounding over horizon |
| Offline RL | A, E | $\pi$, $Q$ from a fixed dataset | Fixed dataset only | Optional | Reward in logged data | Logged fleet/teleop data, no live exploration | Out-of-distribution action overestimation |
| Imitation + RL | C | $\pi$ from expert/preferences, then improved | Demonstrations + optionally online | Optional | Expert actions or preferences | No reward specification available | Compounding error (BC); preference misspecification |
| Hierarchical / skill | D | High-level policy over options/subgoals + low-level controllers | Either | Optional | Reward at both levels | Long-horizon manipulation, reuse of skills | Non-stationary subproblem; unaligned levels |
| Sim-to-real / DR | E | Policy robust to a parameter distribution | Simulation (unlimited) | Simulator itself | Reward in sim | Hardware too costly/slow/dangerous to train on | Randomization misses the real gap dimension |
| Multi-task / meta | E (task axis) | Task-conditioned or rapidly adaptable $\pi$ | Across tasks | Optional | Reward per task in a task distribution | Skill libraries, new-object/new-room deployment | Negative transfer; task-inference ambiguity |
| Safe RL | F | $\pi$ with constraint/cost critics or shields | Either | Optional | Reward + cost/constraint | Contact, human proximity, hardware protection | Soft guarantees; constraint vs return trade-off |

## 2.2 Taxonomy diagram

```mermaid
flowchart TD
    subgraph DATA["A. Data regime"]
        ON["On-policy<br/>TRPO · PPO"] -->|fresh rollouts only| POL[(policy)]
        OFF["Off-policy + replay<br/>DDPG · TD3 · SAC"] -->|reuse all transitions| POL
        OFFL["Offline RL<br/>CQL · IQL"] -->|fixed dataset, no interaction| POL
    end
    subgraph SUP["C. Supervision"]
        REW["Scalar reward"] --> POL
        DEMO["Demonstrations<br/>BC · DAgger"] --> POL
        PREF["Preferences<br/>PbRL / RLHF-style"] -->|learned reward| REW
    end
    subgraph MODEL["B. Dynamics use"]
        MB["Model-based<br/>PETS · MBPO · Dreamer · TD-MPC2"] -->|planned / imagined rollouts| POL
        MF["Model-free<br/>(no model)"] -.-> POL
    end
    subgraph STACK["Composed axes (any base learner)"]
        HIER["Hierarchical / options / skills"]
        S2R["Sim-to-real<br/>domain randomization"]
        MT["Multi-task / meta"]
        SAFE["Safe RL<br/>constraints + shields"]
    end
    POL -->|deploy| ROBOT["Robot<br/>contact · partial obs. · safety · sample cost"]
    HIER -.-> POL
    S2R -.->|"train in sim, deploy on hardware"| ROBOT
    MT -.-> POL
    SAFE -.->|"constrain / filter actions"| ROBOT
    ROBOT -->|logged data| OFFL
    ROBOT -->|teleoperation| DEMO
```

Reading the diagram: solid arrows are the learning signal; dashed arrows are axes that
wrap any base learner. Almost every modern robotics system is a path through this
graph, not a single node (see §2.4).

## 2.3 The families

### 2.3.1 Model-free, on-policy: policy gradients with a trust region

**Central idea.** Improve $\pi_\theta$ only on trajectories generated by (a recent
version of) itself, using the policy-gradient theorem
$\nabla_\theta J = \mathbb E_\pi[\nabla_\theta \log \pi_\theta(a\mid s)\, A^\pi(s,a)]$,
estimated with GAE and a learned $V$. Fresh data each iteration is the price of an
unbiased-ish gradient; stability is bought by limiting how far the update moves.

**Key papers.**
- *TRPO* (Schulman et al., ICML 2015) — problem: vanilla policy gradients oscillate
  destructively. Core idea: maximize the surrogate
  $\mathbb E[\frac{\pi}{\pi_{old}} A]$ subject to a KL constraint, solved approximately
  with conjugate gradient + line search. Strength: monotonic-improvement motivation.
  Limit: second-order machinery, awkward with large nets. Influence: every clipped
  trust-region method since.
- *PPO* (Schulman et al., arXiv 2017) — same surrogate with clipping,
  $L^{CLIP}=\mathbb E[\min(\rho A,\ \mathrm{clip}(\rho,1\pm\epsilon)A)]$, $\rho=\pi/\pi_{old}$.
  First-order, minibatch epochs over one rollout batch. Strength: simple, robust,
  and — crucially for robotics — trivially parallelizable over thousands of simulated
  environments. Limit: discards data between iterations.
- *FPO/FPO++* (arXiv:2507.21053 / 2602.02481; local repo) — the on-policy idea with a
  **flow-matching policy** that has no tractable density: CFM losses stand in for
  log-ratios. This repo's honest negative result (Gaussian PPO $\gg$ flow-PG from
  scratch on Hopper-v5, with late-training collapse) matches the published diagnosis
  of "double drift" between the CFM surrogate and the true policy gradient. The lesson
  generalizes: expressiveness of the actor is not free under on-policy reuse limits.

**Assumptions.** Differentiable (usually Gaussian or categorical) policy; reward
observable online; exploration noise is safe enough to execute.

**Advantages / limits.** Most stable and reproducible family in massively parallel
simulation; handles contact-rich locomotion and whole-body control well precisely
because it never has to extrapolate a $Q$-function to unseen actions. It is
sample-*inefficient* in environment steps, so on real hardware it is rarely viable
from scratch, and stochastic exploration around a legged robot or a gripper near
fragile objects is itself a safety problem.

**When to use / not.** Use when a fast simulator with many parallel instances exists
and a dense, well-shaped reward can be written. Avoid when interaction is on the real
robot, data must be reused, or only logged data exists.

**Relations.** The trust-region view reappears in §2.3.9 (CPO); the on-policy gradient
is the base learner inside most sim-to-real (§2.3.7) and multi-task (§2.3.8) stacks.

**Why it emerged.** Deep policy gradients were too brittle to tune; TRPO/PPO traded
sample efficiency for reliability, which is exactly the trade robotics (expensive
failures, parallelizable sim) prefers.

### 2.3.2 Model-free, off-policy: actor–critic with replay

**Central idea.** Learn $Q(s,a)$ by bootstrapped TD on *any* stored transitions,
$\mathcal L_Q = \mathbb E[(r+\gamma Q_{target}(s',\pi(s'))-Q(s,a))^2]$, and improve a
separate actor against $Q$. Reusing every transition is what makes real-robot learning
conceivable at all.

**Key papers.**
- *DDPG* (Lillicrap et al., ICLR 2016) — deterministic policy gradient
  $\nabla_\theta J \approx \mathbb E_s[\nabla_a Q(s,a)\nabla_\theta \pi_\theta(s)]$ with
  target networks and replay, porting DQN to continuous actions. Strength: first
  general continuous-control deep RL. Limit: brittle — $Q$ overestimation and actor
  exploitation of critic errors.
- *TD3* (Fujimoto et al., ICML 2018) — problem diagnosed in DDPG's function-
  approximation error. Fixes: twin critics $\min(Q_1,Q_2)$ in the target, delayed
  actor updates, target-policy smoothing noise. Cheap, largely removes the blow-ups.
- *SAC* (Haarnoja et al., ICML 2018) — maximum-entropy objective
  $J=\mathbb E[\sum_t r_t + \alpha \mathcal H(\pi(\cdot\mid s_t))]$ with a stochastic
  actor and automatic temperature. Entropy gives principled, state-dependent
  exploration and robustness to reward scale; SAC is the default off-policy baseline
  in most robotics codebases and the base learner for PEARL (§2.3.8) and SERL below.
- *R2D2* (Kapturowski et al., ICLR 2019) and *Agent57* (Badia et al., ICML 2020) —
  not robotics papers, but included because they mark the scaling extreme of the
  off-policy idea: recurrent replay (R2D2) makes off-policy $Q$-learning work under
  partial observability with stored recurrent states and burn-in; Agent57 shows what
  massive distributed off-policy training plus exploration bonuses can buy on Atari.
  Their robotics relevance is methodological (memory for POMDPs; exploration
  bonuses), and their limits are equally instructive: neither transfers to contact
  dynamics or safety constraints without substantial change.
- *QT-Opt* (Kalashnikov et al., CoRL 2018) and *SERL* (Luo et al., ICRA 2024) — the
  robotics-native endpoints. QT-Opt: large-scale offline pretraining on logged robot
  grasps, then *online* fine-tuning on hardware with a $Q$-function trained by
  CEM-style action optimization ($\max_a Q(s,a)$ via sampling, no actor). SERL: a
  software suite packaging sample-efficient off-policy algorithms (SAC/RLPD-style with
  demonstration seeding) so that sparse-reward manipulation can be trained on a real
  robot in a lab session rather than a data-center run. Both show off-policy's real
  robotics value: demonstrations seed the replay buffer, real transitions keep
  arriving, and every one is reused many times.

**Assumptions.** The replay distribution covers enough of state–action space that TD
targets are not pure extrapolation; actions are continuous and $Q$ is smooth enough
in $a$ for actor gradients (or sampling-based maximization).

**Advantages / limits.** Best sample efficiency among model-free families; natural
fit for teleoperation-seeded real-robot learning. The failure mode is the mirror
image: the actor seeks $\arg\max_a Q(s,a)$ precisely where $Q$ is least trustworthy
(unseen actions, contacts never experienced), producing optimistic, sometimes violent
actions. Partial observability must be handled by architecture (frame stacks,
recurrence — cf. R2D2), not by the algorithm.

**When to use / not.** Use when interaction is expensive but permissible, demonstrations
or logs exist to seed/anchor the buffer, and rewards (even sparse/binary) can be
computed. Avoid when no safe exploration is possible at all (→ offline, §2.3.4) or
when a trusted simulator makes on-policy parallelism essentially free (§2.3.1).

**Relations.** Offline RL (§2.3.4) is off-policy RL with the data-collection policy
frozen and the OOD problem made explicit; model-based methods (§2.3.3) can be read as
off-policy RL over a *learned* replay generator.

**Why it emerged.** DQN showed replay + targets stabilize value learning; robotics
needed the continuous-action analogue, and real robots supplied the sample-cost
pressure.

### 2.3.3 Model-based: learn the dynamics, plan or imagine

**Central idea.** Learn $\hat p(s'\mid s,a)$ (and reward) from transitions, then either
(a) plan at decision time (MPC/CEM over imagined rollouts), or (b) generate synthetic
rollouts to train a model-free policy against. The model converts *computation* into
*sample efficiency*: expensive real transitions are amortized over unlimited imagined ones.

**Key papers.**
- *PETS* (Chua et al., NeurIPS 2018) — problem: deterministic dynamics nets are
  overconfident and wrong in exactly the states planning visits. Core: ensemble of
  probabilistic dynamics models; propagate particles through the ensemble
  (trajectory sampling) and score action sequences by MPC/CEM. Strength: uncertainty
  awareness, strong results from few real rollouts. Limit: planning cost per step.
- *MBPO* (Janner et al., NeurIPS 2019) — problem: how *much* model data is safe?
  Core: short model rollouts branched from real states, "trust region" annealing by
  rollout length, fed to SAC. Shows the quantity of imagined data, not just model
  quality, governs success — model bias compounds with horizon, so short rollouts +
  many real anchors win.
- *PlaNet / Dreamer line* (Hafner et al., ICML 2019 / ICLR 2020 et seq.) — problem:
  planning in pixel space is intractable; learning behaviors by backpropagating
  through a latent world model is not. Core: recurrent state-space model,
  $z_t \sim p(z_t\mid h_{t-1},a_{t-1})$, with actor–critic trained purely in latent
  imagination. Strength: learns from images, extreme sample efficiency. Limit: the
  latent model's errors are invisible until deployment; contact events are hard to
  predict in latent space.
- *TD-MPC2* (Hansen et al., ICLR 2024) — decoder-free, control-centric implicit world
  model (joint-embedding prediction + reward + TD loss, no reconstruction), with
  latent trajectory optimization at each step. Removing the decoder removes the
  incentive to model irrelevant pixels — directly relevant to robotics, where most
  of an image is not dynamics.
- *DayDreamer* (Wu et al., CoRL 2023) — the robotics proof of concept for the Dreamer
  line: world-model RL (DreamerV2/V3 backbones) applied *on physical robots*
  (quadruped, arm) from scratch, showing the imagined-rollout machinery survives real
  sensors, real contact, and real latency constraints.

**Assumptions.** Dynamics are learnable and sufficiently stationary; the model class
(can represent contact discontinuities, or is ensembled/uncertain enough to admit it);
planning compute fits the control loop.

**Advantages / limits.** Highest sample efficiency; models double as simulators for
safety checking and counterfactual evaluation. The tax is bias: every imagined step
drifts from reality, and the policy/planner will find and exploit model errors
(the planning analogue of critic exploitation). Contact — friction transitions,
impact, slip — is exactly where smooth learned models are worst, and partial
observability forces the model to also learn inference.

**When to use / not.** Use when real interaction is the bottleneck and a GPU at
control time (or offline imagination) is available. Avoid when a high-fidelity
simulator already exists (then the simulator *is* the model, §2.3.7) or when
decision-time latency forbids planning.

**Relations.** MBPO $\subset$ off-policy (§2.3.2) with synthetic replay; Dreamer-style
imagination is an actor–critic method whose critic never touches real data directly.
Generative policy classes (diffusion/flow actors) compose freely with any of these.

**Why it emerged.** Model-free mastery of MuJoCo-scale tasks needed orders of
magnitude more real steps than a robot can take; learning the model from the same
steps and reusing them *inside* imagination was the only way to close that gap.

### 2.3.4 Offline RL: learn from a fixed dataset, no interaction

**Central idea.** Given a static dataset $\mathcal D$ (logs, teleoperation, prior
runs), learn a policy that is *better than* the behavior policy without ever querying
the environment. The central pathology is distribution shift: $\max_a Q(s,a)$ selects
actions absent from $\mathcal D$, where $Q$ is unconstrained and typically
overestimated. Offline algorithms differ in how they forbid or penalize that query.

**Key papers.**
- *CQL* (Kumar et al., NeurIPS 2020) — Conservative Q-Learning: add a penalty that
  pushes down $Q(s,a)$ for out-of-data actions and up for in-data ones,
  $\mathcal L_{CQL} = \mathcal L_{TD} + \alpha\big(\mathbb E_{a\sim\mu}Q(s,a) -
  \mathbb E_{a\sim\mathcal D}Q(s,a)\big)$. A lower-bound-corrected critic; the actor
  never needs to leave the data support to find good actions.
- *IQL* (Kostrikov et al., ICLR 2022) — Implicit Q-Learning: never query OOD actions
  at all. Fit $V$ by expectile regression to in-data $Q$ values ($\tau\to1$ recovers
  an in-support max), fit $Q$ against $V$, then extract the policy by
  advantage-weighted regression, $\pi \propto \exp(A/\beta)$. No actor–critic
  maximization loop to exploit.

**Assumptions.** Dataset coverage is adequate (the desired behavior is *in* the data,
possibly stitched across trajectories); rewards in the log are trustworthy.

**Advantages / limits.** Zero interaction risk and cost; can stitch together the best
segments of mediocre trajectories. But performance is capped by dataset support and
quality, hyperparameter $\alpha/\beta/\tau$ sensitivity is notorious, and there is
no corrective feedback when the learned policy drifts to uncovered states — on a
robot, that drift usually means contact configurations nobody logged.

**When to use / not.** Use when logs/teleoperation exist and live exploration is
unsafe or prohibited, or as pretraining before online fine-tuning (the QT-Opt
pattern). Do not expect it to discover behaviors absent from the data.

**Relations.** Imitation (§2.3.5) is offline RL restricted to *copying* the behavior
policy; offline RL is off-policy RL with pessimism added. This is the family that
absorbs most real fleet data in practice.

**Why it emerged.** Robotics (and recommender/healthcare systems) accumulate logs
whether or not anyone designed them for learning; CQL/IQL turned "learn from logs
without blowing up" into a well-posed problem.

### 2.3.5 Imitation + RL: demonstrations, DAgger, preferences, then improvement

**Central idea.** When specifying $r$ is harder than showing the behavior, learn from
demonstrations first and improve with RL second — or replace $r$ entirely with human
judgment over trajectories.

**Key papers.**
- *DAgger* (Ross et al., AISTATS 2011) — problem: behavior cloning (BC),
  $\min_\pi \mathbb E_{(s,a^*)\sim\mathcal D}\ell(\pi(s),a^*)$, suffers covariate
  shift: small errors put the robot in states the expert never visited, where its
  errors compound. Core: iteratively roll out the *learner*, label visited states
  with the expert, aggregate (Dataset Aggregation), retrain — a no-regret reduction
  with guarantees under the learner's own state distribution. Strength: fixes the
  compounding-error pathology in principle. Limit: needs an expert available for
  labeling on learner-visited states, forever.
- *Guided Policy Search* (Levine & Koltun, ICML 2013) — the bridge to RL: local
  trajectory optimization produces expert-like data *conditioned on the current
  policy's distribution*, supervised updates distill it into a global policy, repeat.
  Conceptually DAgger with the model-based optimizer playing the expert.
- *Deep RL from Human Preferences* (Christiano et al., NeurIPS 2017) — problem:
  rewards for dexterous or human-facing behavior are unwritable. Core: humans label
  *which of two trajectory segments is better*; a reward model
  $\hat r_\phi$ is trained on preferences (Bradley–Terry likelihood over return sums),
  and RL proceeds against $\hat r_\phi$. This is the template for all RLHF-style and
  preference-based robot RL since (including recent diffusion-policy fine-tuning with
  human preference, e.g. FDPP, 2025): separate *goal specification* from *behavior
  optimization*.
- *Diffusion Policy* (Chi et al., RSS 2023) — modern BC with a generative actor:
  $\pi(a_{t:t+H}\mid o_t)$ as a conditional denoising diffusion process over action
  chunks, receding-horizon control. Not RL, but it reset what imitation can express
  (multimodal demonstrations, chunked open-loop segments) and is now the standard
  initialization that offline/online RL fine-tuning (§2.3.2, §2.3.3) starts from —
  the same structural role the flow actor plays in this repo's on-policy setting.

**Assumptions.** Demonstrations are (near-)expert and cover the needed state
distribution, or an expert/preference labeler remains available; preferences are
transitive enough to fit a reward.

**Advantages / limits.** No reward engineering; demonstrations encode safety and
style implicitly. BC has a hard ceiling at expert performance and fails
catastrophically off its distribution (the original DAgger critique); preference
reward models can be hacked (the policy finds trajectories humans would rate highly
only if shown the reward model's blind spots); expert labeling is the bottleneck
DAgger never removed.

**When to use / not.** Use whenever a reward cannot be written but demonstrations or
judgments can be obtained — most manipulation. Add RL fine-tuning only with a
verification path, because improvement steps leave the demonstrated (hence trusted)
region.

**Relations.** BC $\subset$ offline RL with improvement forbidden; DAgger $\approx$
offline RL with an interactive expert; preference learning *creates* the reward that
every other family in this taxonomy consumes.

**Why it emerged.** Reward specification, not optimization, was the binding
constraint for real manipulation; imitation moved the bottleneck to data collection,
which robots are comparatively good at.

### 2.3.6 Hierarchical RL and skills

**Central idea.** Factor a long-horizon policy into a high-level policy over
temporally extended actions (options, skills, subgoals) and low-level controllers
that execute them. This shortens the effective horizon, reuses skills across tasks,
and matches how manipulation decomposes (approach → grasp → transport → place).

**Key papers.**
- *Options framework* (Sutton, Precup & Singh, Artificial Intelligence 1999) — an
  option $(I,\pi,\beta)$: initiation set, intra-option policy, termination condition;
  option-level Bellman equations over semi-MDPs. The formal backbone: options make
  multi-timescale value learning well-defined.
- *Option-Critic* (Bacon et al., AAAI 2017) — learn options end-to-end with policy
  gradients over both intra-option policies and terminations. Strength: no hand
  design. Limit: option collapse and credit-assignment pathology are persistent.
- *HIRO* (Nachum et al., ICML 2018) — two-level off-policy actor–critic for
  goal-conditioned control: a high-level policy proposes subgoal states some steps
  ahead; low-level policy is goal-conditioned. Key trick: *hindsight relabeling* of
  low-level goals from achieved trajectories to defuse non-stationarity (the low
  level's effective goal changes as the high level learns). Strength: works in raw
  state spaces without hand-designed skills. Limit: subgoal space and relabeling
  heuristics remain task-sensitive.

**Assumptions.** The task decomposes at a timescale where subgoals are meaningful
and (nearly) Markov; low-level skills are either learnable under relabeling or
pre-existing.

**Advantages / limits.** Exploration happens in subgoal space (far more sample-
efficient for long horizons); skills transfer. The joint system's failure mode is
misalignment: the high level commands subgoals the low level cannot reach, or
relabeling teaches the low level to reach goals the high level never intends.

**When to use / not.** Use for long-horizon, multi-stage tasks and wherever a skill
library (pick, push, pour) will be reused. Avoid for single, short, reactive skills
(locomotion gaits) where hierarchy adds variance without horizon to amortize.

**Relations.** Composes with every base learner; the low level is commonly a
demonstration-trained policy (§2.3.5), the high level an off-policy or offline
learner (§2.3.2/§2.3.4). VLA-style foundation policies are, functionally, learned
high-level policies over pretrained low-level skills.

**Why it emerged.** Flat RL's horizon problem is exponential in task length, while
robots quite literally are hierarchies (motion planners, impedance controllers,
task planners) already.

### 2.3.7 Sim-to-real and domain randomization

**Central idea.** Train in simulation, where interaction is free and safe, and make
the policy survive the sim–real gap: either randomize the simulator so reality looks
like just another sample, adapt, or identify the real dynamics.

**Key papers.**
- *Domain Randomization* (Tobin et al., IROS 2017; dynamics variant: Peng et al.,
  ICRA 2018) — problem: a policy fit to one simulator exploits its artifacts. Core:
  randomize rendering/physics parameters (friction, mass, latency, textures) over a
  wide distribution during training; optimize expected return over that distribution,
  $\max_\pi \mathbb E_{\xi\sim\Xi}[J_\xi(\pi)]$. If reality lies within $\Xi$'s support,
  robustness is bought without ever touching hardware. Peng et al.'s dynamics
  randomization showed the same trick robustifies locomotion policies against
  unmodeled actuation and contact effects.
- *Sim-to-Real: Learning Agile Locomotion* (Peng et al., RSS 2018) — the canonical
  quadruped result: PPO (§2.3.1) in a randomized simulator transfers zero-shot to a
  real quadruped performing agile gaits, with randomization over dynamics and
  *adversarial* progression of difficulty. It established the now-standard recipe —
  massively parallel sim + DR + on-policy learner — that most legged/humanoid
  deployments still follow.

**Assumptions.** The real parameter vector lies inside (or near) the randomized
support; the simulator captures the *qualitative* contact structure even if its
numbers differ.

**Advantages / limits.** Unlimited safe interaction; failure is free and parallel.
The gap that remains is structural, not parametric: deformable objects, cable
dynamics, sensor artifacts, and contact phenomena absent from the simulator cannot
be randomized into existence — widening $\Xi$ trades peak performance for robustness
and can make the optimization problem itself harder (the policy must satisfy the
worst sampled world, not the real one).

**When to use / not.** Use whenever a decent simulator exists and hardware trials
are expensive or dangerous. Budget real-robot time for identifying *which* parameters
matter (system ID) rather than for policy training.

**Relations.** Orthogonal to §2.3.1–2.3.4 (simulator choice $\times$ learner choice);
model-based methods (§2.3.3) are the alternative answer to the same gap (learn the
real dynamics instead of randomizing the fake ones); safe training (§2.3.9) is
trivially available in sim and must be re-earned on hardware.

**Why it emerged.** GPU physics made parallel simulation cheaper than robot hours by
orders of magnitude; DR was the cheapest available insurance policy for the gap.

### 2.3.8 Multi-task and meta-RL: many tasks, fast adaptation

**Central idea.** Train across a distribution of tasks so that either (a) one
conditioned policy solves all of them, or (b) a few interactions suffice to infer a
new task. Robotics encounters this as new objects, rooms, payloads, and terrains —
not as new games.

**Key papers.**
- *PopArt multi-task RL* (Parisotto & Ba, 2018) — problem: tasks with wildly
  different reward scales destroy shared-trunk training. Core: output-preserving
  value normalization (PopArt) making updates scale-invariant, within an
  IMPALA-style actor–critic. Methodological point: much of "multi-task failure" was
  an optimization pathology, not a representational one.
- *PEARL* (Rakelly et al., ICML 2019) — problem: gradient-based meta-RL (MAML-style)
  is sample-hungry on-policy. Core: amortized *probabilistic context inference* — an
  encoder infers a latent task embedding from transitions; a SAC (§2.3.2) actor–critic
  conditioned on samples from that posterior acts. Off-policy, and it quantifies
  task uncertainty. Strength: adapts from a handful of transitions. Limit: tasks must
  be inferable from the transition distribution — invisible task variables (changed
  friction that only reveals itself under specific contacts) defeat the encoder.

**Assumptions.** Deployment tasks are drawn from (or near) the training task
distribution; task identity is inferable from interaction history, in principle.

**Advantages / limits.** Amortizes learning across the task family; zero/few-shot
deployment becomes plausible. Negative transfer when tasks conflict; conditioning
variables can be ignored by the policy (posterior collapse) or, worse, exploited
(shortcut features that identify the training task but not the deployment one).

**When to use / not.** Use when the deployment variation is enumerable (object sets,
payloads, terrains) and training tasks can be sampled broadly — in sim (§2.3.7) this
is almost free. Avoid when the "task distribution" is a fiction (one real task,
unknown variations).

**Relations.** Multi-task training is the training-side twin of domain randomization
(randomize over tasks instead of physics parameters — often the same code);
meta-learned adaptation is a principled alternative to online fine-tuning (§2.3.2).

**Why it emerged.** Robots are deployed into variation, not into a benchmark MDP;
a policy that must be retrained per kitchen is not a product.

### 2.3.9 Safe RL: constraints as first-class objectives

**Central idea.** Replace the scalar reward with a constrained problem — maximize
return subject to expected (or per-step) cost limits, or act only inside a verified
safe set. Safety in robotics is not a preference among returns; it is a precondition.

**Key papers.**
- *Survey* (Garcia & Fernandez, JMLR 2015) — the field's framing: safe exploration,
  safe learning rates, and safety during *and after* learning are distinct problems,
  and most "safe" claims in practice address only one of them. Still the right
  checklist before claiming a robotics method is safe.
- *CPO* (Achiam et al., ICML 2017) — Constrained Policy Optimization: TRPO with cost
  constraints, $\max_\pi \mathbb E[A^r]$ s.t. $\mathbb E[A^c]\le d$ and a KL trust
  region, solved via approximate Newton steps with backtracking that *guarantees*
  constraint satisfaction of each iterate (under its assumptions). Strength: safety
  built into the update rule rather than the reward. Limit: expensive, and its
  guarantees are about expected discounted cost under the learned model of the
  constraint — not about a single real trajectory breaking a joint limit.

**Assumptions.** Costs are observable/learnable, constraints are correctly specified,
and (for guarantees) the constraint value function generalizes to visited states.

**Advantages / limits.** Forced trade-offs become explicit and tunable ($d$ is a
knob). But expected-cost constraints are the wrong shape for hard limits (a policy
can satisfy $\mathbb E[\text{cost}]\le d$ while violating catastrophically once);
per-step chance constraints are far harder; and every learned constraint model is
itself a generalization risk exactly where it matters.

**When to use / not.** Use constrained formulations when costs are quantifiable
(torque limits, collision proximity, human distance) *in addition to* — never instead
of — runtime safety mechanisms (action filters, workspace limits, human-rated stops).
Do not use as the sole safety argument for hardware near people.

**Relations.** CPO = TRPO (§2.3.1) + cost critic; shields/filters wrap any family;
model-based planning (§2.3.3) gives constraints a simulator to be checked in before
execution.

**Why it emerged.** Reward-shaping safety ("big negative reward for crashing") was
empirically inadequate: agents learned to trade crash probability against return,
and on hardware the bill arrives in broken equipment.

## 2.4 Cross-cutting robotics constraints and composed stacks

Four physical facts cut across all nine families and explain most taxonomy-driven
choices in practice:

1. **Contact is discontinuous.** Friction cones, impact, and stick–slip violate the
   smoothness assumptions of learned models (§2.3.3), the $Q$-smoothness exploited
   by deterministic actors (§2.3.2), and simulator fidelity (§2.3.7) simultaneously.
   Methods that work on free-space motion routinely fail at first contact unless
   contact-rich data (real or well-simulated) is in the training distribution.
2. **Partial observability is the default.** Occlusion, unobserved payload/friction,
   and latency make the problem a POMDP; recurrence/memory (§2.3.2, R2D2), history
   conditioning, and belief/context inference (§2.3.8, PEARL) are the standard
   answers, and any family's MDP assumption should be read as "after a suitable
   observation/history construction."
3. **Sample cost is asymmetric.** A failed simulated episode costs nothing; a failed
   real episode costs time, hardware wear, and possibly safety. Families differ
   mainly in *where* they spend their error budget: on-policy spends it in sim
   steps, off-policy in critic extrapolation, model-based in model bias, offline in
   coverage (§2.2 table, characteristic-failure column).
4. **Safety is layered, not learned (§2.3.9).** Learned constraints guide behavior;
   hard guarantees on hardware come from mechanisms outside the learner (limits,
   filters, planning-time checks). A taxonomy that places "safe RL" as one more
   algorithm family understates this: it is a *requirement on the composed system*.

Deployed systems therefore look like paths through the diagram in §2.2, e.g.:

- **Legged locomotion:** DR over physics parameters (§2.3.7) × PPO (§2.3.1) in
  massively parallel sim → zero-shot hardware; runtime joint/torque limits outside the learner.
- **Manipulation:** demonstrations → BC/offline pretraining (§2.3.5/§2.3.4) → online
  off-policy fine-tuning on the real robot with the buffer seeded by demonstrations
  (§2.3.2, QT-Opt/SERL pattern), under task success detectors rather than shaped rewards.
- **Long-horizon tasks:** skill library trained by imitation (§2.3.5), sequenced by a
  hierarchical policy (§2.3.6), adapted per deployment by context inference (§2.3.8).

## 2.5 Decision guide (one paragraph per situation)

Parallel simulator + writable reward → on-policy (§2.3.1) with DR (§2.3.7). Real
robot available, sparse success signal, some demonstrations → off-policy seeded
replay (§2.3.2). Interaction prohibitively expensive, data already logged →
offline (§2.3.4) or model-based (§2.3.3) if a model can also be learned from those
logs. No writable reward → imitation/preferences (§2.3.5) first, RL second.
Long-horizon composition → hierarchy over skills (§2.3.6). Deployment variation
enumerable → multi-task/meta (§2.3.8). Quantifiable harm → constrained objective
(§2.3.9) *plus* runtime limits, always.

## Slice references

- Achiam, J., Held, D., Tamar, A. & Abbeel, P. (2017). Constrained Policy Optimization. *ICML 2017* (PMLR 70).
- Bacon, P.-L., Harb, J. & Precup, D. (2017). The Option-Critic Architecture. *AAAI 2017*.
- Badia, A. P. et al. (2020). Agent57: Outperforming the Atari Human Benchmark. *ICML 2020* (PMLR 119).
- Chi, C., Feng, S., Du, Y., Xu, Z., Cousineau, E., Burchfiel, B. & Song, S. (2023). Diffusion Policy: Visuomotor Policy Learning via Action Diffusion. *RSS 2023*. arXiv:2303.04137.
- Christiano, P. F. et al. (2017). Deep Reinforcement Learning from Human Preferences. *NeurIPS 2017*.
- Chua, K., Calandra, R., McAllister, R. & Levine, S. (2018). Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models (PETS). *NeurIPS 2018*.
- Finn, C., Abbeel, P. & Levine, S. (2017). Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks. *ICML 2017* (PMLR 70). [cited via PEARL discussion]
- Fujimoto, S., van Hoof, H. & Meger, D. (2018). Addressing Function Approximation Error in Actor-Critic Methods (TD3). *ICML 2018* (PMLR 80).
- Garcia, J. & Fernández, F. (2015). A Comprehensive Survey on Safe Reinforcement Learning. *Journal of Machine Learning Research* 16.
- Haarnoja, T., Zhou, A., Abbeel, P. & Levine, S. (2018). Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor. *ICML 2018* (PMLR 80).
- Hafner, D., Lillicrap, T., Fischer, I., Villegas, R., Ha, D., Ong, H. & Norouzi, M. (2019). Learning Latent Dynamics for Planning from Pixels (PlaNet). *ICML 2019* (PMLR 97).
- Hafner, D., Lillicrap, T., Ba, J. & Norouzi, M. (2020). Dream to Control: Learning Behaviors by Latent Imagination (Dreamer). *ICLR 2020*.
- Hansen, N., Su, H. & Wang, X. (2024). TD-MPC2: Scalable, Robust World Models for Continuous Control. *ICLR 2024*.
- Janner, M., Fu, J., Zhang, M. & Levine, S. (2019). When to Trust Your Model: Model-Based Policy Optimization (MBPO). *NeurIPS 2019*.
- Kalashnikov, D. et al. (2018). QT-Opt: Scalable Deep Reinforcement Learning for Vision-Based Robotic Manipulation. *CoRL 2018* (PMLR 87).
- Kapturowski, S., Ostrovski, G., Quan, J., Munos, R. & Dabney, W. (2019). Recurrent Experience Replay in Distributed Reinforcement Learning (R2D2). *ICLR 2019*.
- Kostrikov, I., Nair, A. & Levine, S. (2022). Offline Reinforcement Learning with Implicit Q-Learning (IQL). *ICLR 2022*. arXiv:2110.06169.
- Kumar, A., Zhou, A., Tucker, G. & Levine, S. (2020). Conservative Q-Learning for Offline Reinforcement Learning (CQL). *NeurIPS 2020*.
- Levine, S. & Koltun, V. (2013). Guided Policy Search. *ICML 2013* (PMLR 28).
- Lillicrap, T. P. et al. (2016). Continuous Control with Deep Reinforcement Learning (DDPG). *ICLR 2016*. arXiv:1509.02971.
- Luo, J. et al. (2024). SERL: A Software Suite for Sample-Efficient Robotic Reinforcement Learning. *ICRA 2024*. arXiv:2401.16013.
- Nachum, O., Gu, S., Lee, H. & Levine, S. (2018). Data-Efficient Hierarchical Reinforcement Learning (HIRO). *ICML 2018* (PMLR 80).
- Parisotto, E. & Ba, J. (2018). Multi-task Deep Reinforcement Learning with PopArt. *NeurIPS 2018 Workshop on Multi-task and Meta-learning* / arXiv:1809.10206. [venue as workshop paper; see handoff notes]
- Peng, X. B., Andrychowicz, M., Zaremba, W. & Abbeel, P. (2018). Sim-to-Real Transfer of Robotic Control with Dynamics Randomization. *ICRA 2018*.
- Peng, X. B., Berseth, G., Kumar, K., Lu, M. & van de Panne, M. (2018). Sim-to-Real: Learning Agile Locomotion For Quadruped Robots. *RSS 2018*. arXiv:1804.10332.
- Rakelly, K., Zhou, A., Finn, C., Levine, S. & Quillen, D. (2019). Efficient Off-Policy Meta-Reinforcement Learning via Probabilistic Context Variables (PEARL). *ICML 2019* (PMLR 97).
- Ross, S., Gordon, G. J. & Bagnell, J. A. (2011). A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger). *AISTATS 2011* (PMLR 15).
- Schulman, J., Levine, S., Abbeel, P., Jordan, M. & Moritz, P. (2015). Trust Region Policy Optimization. *ICML 2015* (PMLR 37).
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A. & Klimov, O. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.
- Sutton, R. S., Precup, D. & Singh, S. (1999). Between MDPs and Semi-MDPs: A Framework for Temporal Abstraction in Reinforcement Learning. *Artificial Intelligence* 112.
- Tobin, J., Fong, R., Ray, A., Schneider, J., Zaremba, W. & Abbeel, P. (2017). Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World. *IROS 2017*.
- Wu, P., Escontrela, A., Hafner, D., Abbeel, P. & Goldberg, K. (2023). DayDreamer: World Models for Physical Robot Learning. *CoRL 2023* (PMLR 205).
- Local repo: Flow Policy Gradients for Robot Control (FPO), arXiv:2507.21053; FPO++, arXiv:2602.02481 (`README.md`, `FINDINGS.md`).

## Handoff notes

- **Dependencies:** §2.3.1–2.3.9 assume the MDP/objective notation and benchmark
  landscapes covered by the History and Benchmarks/Experiments slices; the
  generative-policy axis (diffusion/flow actors, FPO-style surrogates) should be
  cross-linked to the Generative Policies slice, and Dreamer/TD-MPC2 numerical
  claims to the Scaling slice — this slice deliberately makes no empirical-magnitude
  claims beyond the qualitative patterns supported by the cited papers.
- **Composed stacks (§2.4):** the final synthesis/roadmap slice should reuse the
  three stack archetypes here (locomotion, manipulation fine-tuning, hierarchical
  skills) rather than inventing new ones.
- **Candidate reading-list entries (prerequisite rank):** *Tier 0 (prerequisites for
  all):* Sutton et al. 1999 (options/MDP framing), Garcia & Fernandez 2015 (safety
  checklist). *Tier 1 (core algorithms):* PPO; TD3; SAC; MBPO; Dreamer; CQL; IQL;
  DAgger; Tobin et al. 2017 + Peng et al. 2018 (×2). *Tier 2 (robotics systems):*
  QT-Opt; DayDreamer; SERL; HIRO; PEARL. *Tier 3 (frontier/bridge):* TD-MPC2;
  Diffusion Policy; Christiano et al. 2017 (preference template); R2D2/Agent57
  (scaling/POMDP extremes, read critically for robotics transfer).
- **Verification caveat for main agent:** Parisotto & Ba (PopArt) is frequently cited
  as a NeurIPS 2018 workshop paper / arXiv:1809.10206; confirm preferred citation
  form against the final reading list before publication. All other venues above
  were checked against publisher/proceedings pages during drafting; no quantitative
  results are quoted in this slice.
- **Open boundary worth flagging in synthesis:** "model-based" vs "sim-to-real" is
  increasingly a continuum (learned models used as simulators for DR-style
  robustness training); the taxonomy keeps them separate because their failure
  modes (model bias vs support mismatch) remain distinct.
