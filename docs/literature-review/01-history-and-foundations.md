# 1. History and Foundations: From Optimal Control to Deep Reinforcement Learning

## 1.0 Scope and thesis

This slice traces one continuous line of descent: **optimal control / dynamic programming → Markov decision processes (MDPs) and bandits → temporal-difference (TD) learning and Q-learning → policy gradients and actor–critic → deep RL (DQN, DDPG, TRPO, PPO, SAC) → model-free control in robots and self-play search systems that later became templates for scientific discovery.**

The organizing claim is that each generation did not merely add a trick; it removed a specific insufficiency that the previous generation could not remove in principle:

| Transition | Insufficiency removed | New insufficiency created |
|---|---|---|
| Dynamic programming → TD/Q-learning | DP needs a known model ($P, r$) and sweeps all states; TD/Q learn incrementally from samples, no model | Tabular/noisy updates; exploration must be designed |
| Value methods → policy gradients | $Q$-learning maximises over actions (hard in continuous spaces) and is unstable with function approximation | REINFORCE has very high variance |
| Monte Carlo PG → actor–critic | Critic/baseline reduces variance using bootstrapped values | Bias from approximate critic; two coupled approximators |
| Tabular → deep RL | Neural nets generalise over high-dimensional states (pixels, torques) | Deadly triad (bootstrapping + off-policy + function approximation), sample hunger |
| Discrete $Q$ → DDPG | Deterministic actors handle continuous actions | Still brittle, exploration by injected noise only |
| Vanilla PG → TRPO/PPO | Trust region / clipping prevents destructive oversized steps | On-policy: data discarded, sample-inefficient for real robots |
| Maximum-reward → maximum-entropy (SAC) | Stochasticity is rewarded, not just tolerated: exploration and robustness built into objective | Temperature tuning; entropy objective differs from task return |

Two later transfers matter for the rest of this review. First, **robotics** inherited deep RL but collided with its sample complexity: a simulator step is cheap, a robot step is slow, wears hardware, and can be unsafe — so off-policy reuse, offline pretraining, and parallel fleets became central (Section 1.6). Second, **scientific discovery** inherited from AlphaGo/AlphaZero not mainly the algorithms but a *pattern*: a perfect (or learned) simulator + self-generated experience + search/planning at decision time. Where no such simulator exists (wet labs, novel materials), that pattern breaks, and RL reduces to expensive black-box optimisation (Section 1.7).

A brief local anchor: the `flow-policy-optimization` repository in this workspace is a late descendant of the policy-gradient line — it replaces the usual Gaussian policy with a flow-matching policy and keeps PPO-style trust-region machinery (with an ASPO variant). Its own benchmarks report plain Gaussian PPO ahead of the flow variant on Hopper-v5 from scratch. That is exactly the kind of result this history predicts is possible: a more expressive policy class does not remove the variance/optimisation problems policy gradients were invented to manage, it re-encounters them in a new form.

## 1.1 The mathematical core (used throughout)

**MDP.** An agent interacts with an MDP $(\mathcal{S}, \mathcal{A}, P, r, \gamma)$: at state $s_t$ it takes action $a_t \sim \pi(\cdot|s_t)$, receives reward $r_t$, and transitions $s_{t+1}\sim P(\cdot|s_t,a_t)$. The objective is

$$J(\pi) = \mathbb{E}_\pi\left[\sum_{t\ge 0} \gamma^t r_t\right], \qquad 0\le \gamma \le 1.$$

A **bandit** is the degenerate one-step case (no state transition to learn about); an **episode** is the finite-horizon case. Almost every later idea is a choice of *what to estimate* ($V$, $Q$, or $\pi$ directly), *what data to use* (on-policy vs. replay/off-policy), and *what constraint to impose* (none, trust region, entropy bonus).

**Values and Bellman equations.** For policy $\pi$:

$$V^\pi(s) = \mathbb{E}_\pi[G_t \mid s_t=s], \qquad Q^\pi(s,a) = \mathbb{E}_\pi[G_t \mid s_t=s, a_t=a],$$

with $G_t = \sum_{k\ge t}\gamma^{k-t} r_k$. Bellman's equations decompose these recursively:

$$V^\pi(s) = \mathbb{E}[r + \gamma V^\pi(s')], \qquad Q^\pi(s,a) = \mathbb{E}[r + \gamma\, \mathbb{E}_{a'\sim\pi} Q^\pi(s',a')],$$

and the optimal value functions satisfy the **Bellman optimality equations**, e.g.

$$Q^*(s,a) = \mathbb{E}\left[r + \gamma \max_{a'} Q^*(s',a')\right], \qquad \pi^*(s) \in \arg\max_a Q^*(s,a).$$

Dynamic programming (DP) is the family of algorithms that solve these by *sweeping* — value/policy iteration repeatedly applying the Bellman operator with the known model until convergence (contraction factor $\gamma$ guarantees a unique fixed point). DP's strength is exactness; its weakness, decisive for everything after, is that it requires $P$ and $r$ and enumerates $\mathcal{S}\times\mathcal{A}$.

**TD learning** replaces the sweep with a sample: after one transition, compare the prediction with a one-step bootstrapped target and nudge:

$$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t), \qquad V(s_t) \leftarrow V(s_t) + \alpha\,\delta_t .$$

**Q-learning** (Watkins) applies the same idea to $Q^*$ with a $\max$ in the target, making it *off-policy*: the target does not depend on the behaviour policy that generated the data:

$$Q(s,a) \leftarrow Q(s,a) + \alpha\big[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\big].$$

**Policy-gradient theorem** (Sutton et al.): for a parametrised stochastic policy $\pi_\theta$,

$$\nabla_\theta J(\theta) = \mathbb{E}_\pi\left[\nabla_\theta \log \pi_\theta(a|s)\, Q^\pi(s,a)\right] = \mathbb{E}_\pi\left[\nabla_\theta \log \pi_\theta(a|s)\, A^\pi(s,a)\right],$$

where the advantage $A^\pi = Q^\pi - V^\pi$ subtracts a state-dependent baseline that does not change the expected gradient but reduces variance. REINFORCE is this theorem used with Monte Carlo returns; **actor–critic** inserts a learned critic $\hat V$ (or $\hat Q$) so the gradient uses bootstrapped advantages instead of whole-episode returns.

**TRPO/PPO intuition.** Vanilla policy gradient can take one bad step and destroy the policy (after which data distribution shifts and recovery is slow). TRPO constrains the update: maximise the surrogate advantage subject to $\mathbb{E}[\mathrm{KL}(\pi_{\text{old}} \| \pi_\theta)] \le \delta$. PPO approximates the same idea far more cheaply by clipping the probability ratio $r_t(\theta)=\pi_\theta(a_t|s_t)/\pi_{\text{old}}(a_t|s_t)$:

$$L^{\text{CLIP}}(\theta) = \mathbb{E}\left[\min\big(r_t(\theta)\hat A_t,\ \mathrm{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t\big)\right].$$

**Entropy / SAC.** Maximum-entropy RL augments the objective with policy entropy $\mathcal{H}(\pi(\cdot|s)) = -\mathbb{E}[\log\pi(a|s)]$:

$$J_{\text{soft}}(\pi) = \mathbb{E}_\pi\left[\sum_t \gamma^t \big(r_t + \alpha \mathcal{H}(\pi(\cdot|s_t))\big)\right],$$

so the agent is paid to succeed *while staying as random as possible*. Soft value iteration then uses $\log\sum_a \exp Q$ (discrete) or an expected-$Q$-minus-entropy soft value (continuous, SAC), and the temperature $\alpha$ trades reward against stochasticity.

## 1.2 Optimal control and dynamic programming (1950s–1970s): exact, but model-hungry

Bellman (1957), *Dynamic Programming* (Princeton University Press), reframed sequential decision-making as recursive optimisation: an optimal trajectory is one whose tail is optimal from wherever it lands. In parallel, the optimal-control community formalised continuous-time control with known dynamics — the controller is *derived* from a model, not learned from interaction.

**Why this generation was insufficient for learning.** DP assumes the model is known and the state space is enumerable. Real systems violate both: transition probabilities are unknown, state spaces are continuous or combinatorial, and rewards are observed only through interaction. Sutton & Barto's history (2018, Ch. 1.6) stresses that the RL problem is precisely what remains when you *remove* the model assumption from DP: the agent must learn values/policies from experience. This is not a small perturbation — it changes the algorithm class from linear-algebra sweeps to stochastic approximation.

## 1.3 Bandits and MDPs (1952–1980s): the problem gets a name and a sampling theory

The multi-armed bandit (Robbins, 1952, in the literature Sutton & Barto survey) isolates the exploration–exploitation dilemma in its purest form: with no state, every pull is information about future pulls. The MDP formalism then merges the two threads — bandit exploration *dynamics* with DP's sequential structure.

**Why this mattered.** Once the problem is stated as "learn from sampled transitions $(s,a,r,s')$ instead of known $P$", two questions dominate for the next forty years: (i) how to propagate reward information backwards through time efficiently (credit assignment), and (ii) how to balance trying actions to learn their values against exploiting current estimates. Every algorithm below is an answer to one or both.

## 1.4 TD learning and Q-learning (1988–1992): incremental DP

Sutton (1988) introduced TD($\lambda$) in *"Learning to predict by the methods of temporal differences"* (*Machine Learning*), learning state values from one-step predictions rather than only complete returns. Watkins (1989, Cambridge PhD thesis; journal form Watkins & Dayan, 1992, *Machine Learning*) introduced **Q-learning**: learn $Q^*$ directly with the off-policy max-target above. Watkins explicitly framed Q-learning as *incremental dynamic programming* — DP's backward propagation, but driven by experienced transitions instead of a model sweep.

- **Problem:** learn optimal values without a model, online, from a single trajectory.
- **Core idea:** one-step TD update; the $\max_{a'}$ makes learning target the optimal policy regardless of the (exploratory) behaviour policy.
- **Strengths:** model-free; off-policy in principle (any exploratory data can be used); converges almost surely in the tabular case under standard Robbins–Monro conditions.
- **Limits:** tabular only — each $(s,a)$ needs many visits; exploration is external (e.g. $\epsilon$-greedy); with function approximation the max-operator, bootstrapping, and off-policy data can diverge (the "deadly triad", formalised later). Credit assignment over long horizons is slow because reward propagates one step per visit.

The insufficiency is now clear: *tabular* methods cannot generalise across similar states, and real states (images, continuous joint angles) are never repeated exactly. The field needed function approximation **and** a way to handle continuous actions, where $\max_a Q(s,a)$ is an optimisation problem inside every update.

## 1.5 Policy gradients and actor–critic (1992–2000s): optimise the policy directly

Williams (1992, *Machine Learning*) proposed REINFORCE: $\theta \leftarrow \theta + \alpha\, G_t\, \nabla_\theta \log\pi_\theta(a_t|s_t)$ — follow the sampled gradient of expected return. Sutton et al. (1999, NeurIPS) proved the policy-gradient theorem in a form usable with function approximation and compatible critics: the gradient needs only local information ($\nabla\log\pi$) times an action-value estimate, with the environment's dynamics cancelling out. Konda & Tsitsiklis (2000) analysed actor–critic as two-timescale stochastic approximation (fast critic, slow actor) — the template for nearly all later actor–critic systems.

- **Problem:** directly parametrise $\pi_\theta$ (e.g. a neural net outputting a Gaussian) so continuous actions and structured policies are native, and $\max_a$ is never needed.
- **Core idea:** ascend $\nabla J$ estimated from trajectories; use $A^\pi$ (via a critic) to cut variance versus raw returns.
- **Strengths:** handles continuous/stochastic policies; optimises the true objective smoothly; naturally multimodal if $\pi_\theta$ is expressive.
- **Limits:** REINFORCE variance grows with horizon; gradients do not know how *far* they may safely move (destructive steps); on-policy data is used once then discarded — a fatal flaw when data comes from a robot.

The next decade is a negotiation between these two families: value methods are sample-efficient but awkward in continuous action spaces; policy methods are flexible but data-hungry and unstable. Deep RL's contribution was not resolving this tension but industrialising both sides with neural networks, replay, and trust regions.

## 1.6 Deep RL (2013–2018): function approximation at scale, three answers to three failures

### DQN — value methods meet pixels (Mnih et al., 2015)

Mnih et al. (2015, *Nature*, "Human-level control through deep reinforcement learning") fed raw Atari pixels into a convolutional network $Q(s,a;\theta)$ trained with two stabilisers: **experience replay** (store transitions, sample decorrelated minibatches — reuse data many times) and a **target network** (freeze the bootstrap target for stretches of updates). 

- **Math:** minimise $\mathbb{E}[(r + \gamma\max_{a'}Q(s',a';\theta^-) - Q(s,a;\theta))^2]$ over replayed transitions.
- **Influence:** proved a single architecture could learn many tasks from pixels alone; replay made DQN *off-policy and sample-reusing* in a way tabular Q-learning never practically was.
- **Limits:** discrete actions only ($\max$ over output heads); overestimation bias from the max; still unstable in general despite the stabilisers; millions of frames per game.

### DDPG — continuous actions via a deterministic actor (Lillicrap et al., 2016)

Lillicrap et al. (2016, arXiv:1509.02971; ICLR 2016) grafted DQN's replay/target machinery onto a deterministic actor $\mu_\theta(s)$ (Deep Deterministic Policy Gradient): the critic $Q(s,a)$ is trained by TD, the actor by ascending $Q(s,\mu_\theta(s))$ via the chain rule (deterministic policy gradient).

- **Math:** $\nabla_\theta J \approx \mathbb{E}_{s\sim\mathcal{D}}[\nabla_a Q(s,a)|_{a=\mu_\theta(s)}\nabla_\theta\mu_\theta(s)]$.
- **Strengths:** continuous torque/velocity control; off-policy reuse.
- **Limits:** exploration is bolted on (correlated noise added to $\mu$), so the policy itself is not stochastic and cannot express "stay random where unsure"; brittle to hyperparameters; inherits critic overestimation.

### TRPO → PPO — making policy gradients survivable (Schulman et al., 2015, 2017)

Schulman et al. (2015, ICML, PMLR 37) introduced TRPO: natural-gradient steps constrained by a KL trust region, with monotonic-improvement theory (via the Kakade–Langford bound). Schulman et al. (2017, arXiv:1707.06347 — widely adopted as a preprint rather than a conference paper) replaced the constrained second-order machinery with PPO's clipped surrogate: first-order, simple, and robust enough to become the default on-policy algorithm (also the backbone of RLHF). A3C (Mnih et al., 2016, arXiv:1602.01783) sits alongside: asynchronous parallel actors cutting variance and decorrelating updates without replay.

- **Insufficiency addressed:** vanilla PG's catastrophic single steps. PPO's clip is a cheap proxy for "do not move the policy too far on this batch".
- **Limits:** on-policy by construction — each batch is spent once (a few epochs), so interaction counts stay in the millions. For a simulator this is fine; for hardware it is the central problem (next section).

### SAC — entropy as part of the objective (Haarnoja et al., 2018)

Haarnoja et al. (2018, ICML, PMLR 80; extended version arXiv:1812.05905) defined soft actor–critic: off-policy maximum-entropy actor–critic with twin critics (to curb overestimation), a stochastic Gaussian actor trained to maximise $\mathbb{E}[Q] + \alpha\mathcal{H}$, and automatic temperature tuning in the later version.

- **Insufficiency addressed:** DDPG's deterministic actor + external noise. In SAC, exploration and multimodal behaviour are *in the objective*: where $Q$ is flat, the optimal soft policy stays spread out rather than collapsing to a point.
- **Limits:** entropy-regularised optimum is not the pure-return optimum (by design); extra critic machinery and temperature sensitivity; still needs very many environment steps.

**Comparative summary.**

| Method | Policy class | Data reuse | Key stabiliser | Main cost |
|---|---|---|---|---|
| DQN (2015) | Implicit, discrete $\arg\max_a Q$ | Replay (off-policy) | Target network + replay | Discrete actions; overestimation |
| DDPG (2016) | Deterministic continuous $\mu(s)$ | Replay (off-policy) | Target actor/critic | Brittle; ad-hoc exploration |
| TRPO (2015) | Stochastic $\pi_\theta$ | On-policy | KL trust region | Second-order cost, complexity |
| PPO (2017) | Stochastic $\pi_\theta$ | On-policy (few epochs) | Ratio clipping | Sample-inefficient |
| SAC (2018) | Stochastic Gaussian $\pi_\theta$ | Replay (off-policy) | Twin critics + entropy | Complexity; $\alpha$ tuning |

The pattern: **on-policy methods bought stability with samples; off-policy methods bought sample reuse with instability.** Robotics felt both prices immediately.

## 1.7 Entry into robotics: the sample-complexity crisis

Deep RL's flagship results were in simulators where a "frame" costs microseconds. A robot frame costs wall-clock time, battery, human supervision, and possibly a broken gripper. Ibarz et al. (2021, *International Journal of Robotics Research*, "How to train your robot with deep reinforcement learning: lessons we have learned", DOI 10.1177/0278364920987859) document the practical consequence: popular algorithms need millions of steps, so real-robot learning must (a) prefer **off-policy methods** that reuse every transition many times, (b) parallelise across many robots, (c) pretrain offline on logged data then fine-tune online, and (d) restrict action spaces (e.g. task-space motions instead of raw torques) so the MDP is learnable at all.

Kalashnikov et al. (2018, RSS; PMLR 87, "Scalable Deep Reinforcement Learning for Vision-Based Robotic Manipulation", the QT-Opt system) is the canonical case study: vision-based grasping learned with a QT-Opt-style DQN variant (continuous actions handled by sampling + cross-entropy refinement of the $\max$), trained first offline on previously collected fleet data and then improved with fresh online data, reaching high grasp success at fleet scale. The lesson generalised across the field: **robot RL progressed less by new algorithms than by new data logistics** — simulation pretraining, fleets, offline logs, demonstration seeding, and safety constraints layered onto the 2015–2018 algorithm stack.

This is also where the policy-gradient lineage re-enters locally: expressive policies (diffusion/flow-matching actors, action chunking) are attractive for robots because manipulation behaviour is multimodal (many good grasps), but they inherit PG's variance and trust-region problems in a harder form — there is often no tractable $\log\pi(a|s)$ to form the PPO ratio. The workspace repository's honest result (Gaussian PPO > flow-PG from scratch on Hopper) is a miniature of the field-wide pattern: expressiveness alone does not beat a well-conditioned likelihood.

## 1.8 Bridge to scientific discovery: AlphaGo/AlphaZero as a template, not an algorithm

Silver et al. (2016, *Nature*, AlphaGo) combined deep policy/value networks with Monte Carlo tree search (MCTS) and self-play reinforcement learning to defeat a Go champion. Silver et al. (2018, *Science*, "A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play", AlphaZero) removed domain knowledge: from random play, self-play + search + value/policy learning alone reached superhuman strength in three games. The components are by now familiar RL objects — $V$, $Q$, $\pi$, TD targets, replay — but composed with **planning at inference time**: the search uses the networks as a learned prior/model and returns an improved policy.

Why this became the bridge to discovery: many scientific search problems have AlphaZero's *shape* even when they lack its perfect simulator —

1. a **generator** of candidates (moves, molecules, reaction steps),
2. a fast **evaluator/score** for candidates (win/loss, binding affinity, yield),
3. the ability to **self-generate** training experience cheaply, and
4. search (MCTS/beam/rollout) that amplifies a weak learned prior.

Systems in the AlphaZero style for chemistry/materials (e.g. self-play retrosynthetic planning, arXiv:1901.06569; `rlmolecule`, 2020, an AlphaZero-style library for material/molecular optimisation) copy exactly this composition: the "environment" is a simulator or scoring function, self-play generates candidate trajectories, and search improves on the network's raw proposals. 

**The caveat that defines the discovery slice:** AlphaZero's sample efficiency comes from a *perfect, free, resettable* simulator with a known terminal reward. Most real science has none of these — experiments are slow, noisy, irreversible, and the reward (does this material work?) is exactly what is unknown. Two consequences follow and recur throughout this review: (i) in discovery settings RL is usually **simulator-in-the-loop search**, and its results are only as trustworthy as the simulator; (ii) headline "RL for science" systems built on learned simulators or surrogate scores inherit model bias that pure RL theory does not warn about. (For orientation only: AlphaFold is a supervised/structural prediction system, not an RL system; grouping it with AlphaZero conflates two different templates.)

## 1.9 Synthesis: what actually changed minds, era by era

1. **Model → samples (DP → TD/Q):** the field accepted that the model would be learned implicitly through values, trading exactness for applicability. Convergence guarantees survived only in the tabular case.
2. **Values → policies (Q → PG/actor–critic):** continuous control forced direct policy parametrisation; the price was variance, later managed by baselines, critics, and natural gradients.
3. **Tables/linear → deep networks (2015):** generalisation over raw sensory input became the bottleneck-breaker; replay and target networks made bootstrapped deep Q-learning stable enough to demo, not stable enough to trust blindly.
4. **Unconstrained → constrained updates (TRPO/PPO):** monotonic-improvement theory was traded for a clipping heuristic that practitioners could actually run; PPO's dominance is an engineering fact as much as a theoretical one.
5. **Deterministic → entropy-regularised stochastic (DDPG → SAC):** exploration was moved from an external noise process into the objective, improving robustness on continuous control benchmarks.
6. **Algorithms → data logistics (robotics) and → search composition (discovery):** after 2018, progress in applications depended less on new update rules than on fleets, simulators, offline datasets, and embedding RL inside search/planning systems.

The through-line for a graduate researcher: **every method in this history is a point in the space (what is estimated) × (which data is reused) × (how far the policy may move)**. Later slices on generative policies and benchmarks are best read as new points in that same space, not as escapes from it.

## Slice references

- Bellman, R. (1957). *Dynamic Programming*. Princeton University Press.
- Robbins, H. (1952). Some aspects of the sequential design of experiments. *Bulletin of the American Mathematical Society*, 58(6). [Bandit formulation surveyed in Sutton & Barto (2018), Ch. 1–2.]
- Sutton, R. S. (1988). Learning to predict by the methods of temporal differences. *Machine Learning*, 3.
- Watkins, C. J. C. H. (1989). *Learning from Delayed Rewards*. PhD thesis, University of Cambridge.
- Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning*, 8, 145–169.
- Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, 8, 221–232.
- Sutton, R. S., McAllester, D. A., Singh, S. P., & Mansour, Y. (1999). Policy gradient methods for reinforcement learning with function approximation. *Advances in Neural Information Processing Systems*, 12.
- Konda, V. R., & Tsitsiklis, J. N. (2000). Actor-critic algorithms. *Advances in Neural Information Processing Systems*, 12.
- Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533.
- Schulman, J., Levine, S., Abbeel, P., Jordan, M., & Moritz, P. (2015). Trust region policy optimization. *Proceedings of ICML 2015* (PMLR 37).
- Lillicrap, T. P., et al. (2016). Continuous control with deep reinforcement learning. *ICLR 2016* (arXiv:1509.02971).
- Mnih, V., et al. (2016). Asynchronous methods for deep reinforcement learning. arXiv:1602.01783 (A3C).
- Silver, D., et al. (2016). Mastering the game of Go with deep neural networks and tree search. *Nature*, 529, 484–489.
- Schulman, J., et al. (2017). Proximal policy optimization algorithms. arXiv:1707.06347.
- Haarnoja, T., Zhou, A., Abbeel, P., & Levine, S. (2018). Soft actor-critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor. *Proceedings of ICML 2018* (PMLR 80).
- Haarnoja, T., et al. (2018). Soft actor-critic algorithms and applications. arXiv:1812.05905.
- Silver, D., et al. (2018). A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play. *Science*, 362(6419), 1140–1144.
- Kalashnikov, D., et al. (2018). Scalable deep reinforcement learning for vision-based robotic manipulation. *Proceedings of Robotics: Science and Systems 2018* (PMLR 87). [QT-Opt.]
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press. [Historical account: Ch. 1.6; DP: Ch. 4; TD/Q: Ch. 6; PG: Ch. 13.]
- "Learning retrosynthetic planning through self-play" (2019). arXiv:1901.06569. [Author list omitted here pending verification against the arXiv record; do not cite by author until checked.]
- Ibarz, J., Tan, J., Finn, C., Kalakrishnan, M., Pastor, P., & Levine, S. (2021). How to train your robot with deep reinforcement learning: Lessons we have learned. *The International Journal of Robotics Research*. DOI:10.1177/0278364920987859.

## Handoff notes

- **Prerequisite rank 1 (read first):** Sutton & Barto (2018) Ch. 1–6 (MDP, Bellman, DP, TD, Q-learning) and Ch. 13 (policy gradients). Everything in the MathFoundations and GenerativePolicies slices assumes this vocabulary.
- **Prerequisite rank 2:** Mnih et al. (2015) DQN; Lillicrap et al. (2016) DDPG; Schulman et al. (2015) TRPO; Schulman et al. (2017) PPO; Haarnoja et al. (2018) SAC — in this order, each paper's "limits" section motivates the next paper. The TaxonomyRobotics slice should reuse the comparison table in §1.6 rather than re-deriving it.
- **Prerequisite rank 3:** Silver et al. (2016, 2018) for the self-play + search template; Kalashnikov et al. (2018) and Ibarz et al. (2021) for robotics data logistics. The ScientificDiscovery slice depends on §1.8's caveat (perfect vs. learned/absent simulator) — do not let it cite AlphaZero as evidence that RL works without a simulator.
- **Dependency note for FrontierRoadmap:** the "estimated × reused × movement" framing (§1.9) is the intended shared axis for the taxonomy diagram; generative policies (diffusion/flow actors) are new policy classes inside PG/actor–critic, not a break from this history — the local FPO++ experience (§1.7) is the cautionary example.
- **Verified vs. unverified:** venues/arXiv IDs above were checked against publisher/arXiv records during drafting; the retrosynthesis citation's author list is flagged inline as needing verification before the final consolidated bibliography. No empirical numbers from these papers are reproduced in this slice, by design — BenchmarksScaling owns quantitative claims.
