# Reinforcement Learning and Sequential Decision-Making for Scientific Discovery

## Thesis in one paragraph

Scientific discovery is often described as reinforcement learning (RL) because an agent proposes an experiment, observes a result, and chooses the next proposal. That analogy is useful only after specifying *what is sequential, what is expensive, and what is unknown*. In games, millions of cheap simulated episodes make trial-and-error RL sample-feasible. In a wet lab, one episode may cost hours, reagents, and instrument time; the dynamics are noisy and drifting; safety constraints forbid many actions; and success is sparse. Consequently, the empirically dominant tools are often not return-maximizing RL but **Bayesian optimization (BO), active learning / optimal experimental design, supervised/generative inverse design, evolutionary program search, and GFlowNet-style proportional sampling** — or hybrids that use RL only inside a cheap simulator or surrogate. The right question is not “RL or not?” but: *Is the feedback cheap and repeatable enough to learn a policy by interaction, is the object constructed sequentially enough for credit assignment to matter, and do we want the single best candidate or a diverse set of good candidates?*

## 1. From games to science: what transferred and what did not

### 1.1 AlphaGo Zero / AlphaZero / MuZero: the sequential-search template

Silver et al., *Mastering the game of Go without human knowledge* (AlphaGo Zero, *Nature*, 2017), and Silver et al., *A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play* (AlphaZero, *Science*, 2018), showed that a single loop — neural policy/value network + Monte Carlo tree search (MCTS) at decision time + self-play episodes as training data — could reach superhuman play from rules alone. Schrittwieser et al., *Mastering Atari, Go, chess and shogi by planning with a learned model* (MuZero, *Nature*, 2020), removed even the known rules/dynamics by learning a model in latent space and planning inside it.

Three ideas transferred to science:

1. **Search at test time, amortize with learning.** MCTS/tree search explores candidate constructions; a learned value/policy biases search toward promising branches. This maps naturally to building a molecule atom-by-atom, a proof step-by-step, or a program token-by-token.
2. **Self-generated curriculum.** Self-play generates data on the current policy's distribution, avoiding a fixed human dataset.
3. **Learned models enable planning without a perfect simulator** (MuZero's lesson) — relevant where physics simulators are approximate or expensive.

What did *not* transfer automatically: games provide a perfect, resettable, zero-marginal-cost simulator with dense rules and a crisp terminal win/loss. Scientific oracles rarely do. A synthesis reaction cannot be rewound; a protein assay is stochastic; a materials lab drifts as instruments age. Most “RL for discovery” successes therefore occur where the oracle is *simulated, learned, or computable* (a scoring function, a docking program, a geometry verifier, a code executor) — not where every action touches the physical world.

### 1.2 AlphaFold is not RL: a necessary clarification

AlphaFold 2 (Jumper et al., *Nature*, 2021) is routinely grouped with AlphaGo in popular accounts, but methodologically it is primarily **supervised learning on experimentally determined structures**, not reinforcement learning from self-play interaction with an environment.

- **Problem:** predict a protein's 3D structure from its amino-acid sequence (and evolutionary homologs).
- **Core idea:** the Evoformer iteratively refines representations of the multiple-sequence alignment and pairwise residues; a structure module then places residues in 3D with frame-aligned losses; recycling re-feeds predictions for refinement. Training minimizes geometric losses (e.g., frame-aligned point error and aligned errors) against PDB structures, plus confidence (pLDDT) heads. Self-distillation on unlabeled sequences augments training data in later variants.
- **Why it is not RL:** there is no reward-maximizing policy interacting with a sequential environment, no exploration–exploitation tradeoff over costly trials, and no credit assignment over actions in the world. “Recycling” is iterative inference/refinement of a fixed network, not policy improvement from returns. AlphaFold's data bottleneck was *curated experimental structures*, the opposite of AlphaGo Zero's tabula-rasa self-play.
- **Influence on this slice:** AlphaFold is best understood as a *learned oracle / world model* for downstream design: once structure prediction is cheap and reliable, designers can score or condition generative models (diffusion, inverse folding) on predicted structure. RL enters only at that downstream layer, if at all.

> **Rule of thumb for this review:** if a system is trained on a fixed dataset of (input → measured output) pairs with a supervised or generative loss, call it supervised/generative — even if it is used inside a search loop. Reserve “RL” for systems that improve a *policy for sequential decisions* from reward feedback generated by interaction (simulated or real).

## 2. Taxonomy

Discovery systems vary along three axes that matter more than the algorithm's brand name.

### 2.1 By feedback source (the oracle)

| Feedback source | Examples | Cost per query | Noise / drift | Typical methods |
|---|---|---|---|---|
| **Simulator / computable oracle** | Game/rules engine; docking score; geometry prover; code evaluator; DFT calculation | Low–medium, parallelizable | Deterministic given code; but *simulator bias* (model ≠ world) | RL + search (MCTS), evolutionary search, GFlowNets, BO on surrogate |
| **Surrogate (learned) oracle** | ML model trained on past assays (e.g., binding predictor, stability classifier) | Very low | Inherits dataset bias; exploitable adversarially | RL/GFlowNet against surrogate + uncertainty penalties; offline RL; BO |
| **Wet-lab oracle** | Synthesis robot, assay plate, spectrometer; A-Lab, mobile chemist, Ada | High (minutes–days), often serial, safety-constrained | Stochastic, nonstationary (calibration, batch effects) | BO, active learning, batch experimental design; rarely model-free RL |
| **Literature / historical data** | Papers, patents, materials databases (Materials Project), PDB, PubChem assay archives | Already paid; sunk cost | Selection bias, missing negatives, publication bias | Supervised/generative models, offline RL, retrieval + LLM agents |

Most practical systems are **stacks**: literature-trained surrogate → in-silico search (RL/GFlowNet/evolution) → small number of wet-lab validations → retrain surrogate. Calling the whole stack “RL” obscures where RL actually operates.

### 2.2 By decision structure

1. **Sequential-constructive MDP.** An object (molecule graph, sequence, synthesis route, proof, program) is built by a sequence of actions; reward arrives at completion. This is the natural home of policy-gradient RL, MCTS, and GFlowNets. Credit assignment over partial constructions is the core difficulty.
2. **One-shot black-box optimization.** Choose experimental conditions $x$ (temperature, composition, dose), observe scalar $f(x)$. There is little sequential structure within one trial; the sequence is *across trials*. BO and bandits fit; deep RL is usually overkill.
3. **Batch experimental design / active learning.** Choose a *batch* of experiments to maximize information about an unknown model, or to improve it fastest. The objective is information gain, not immediate reward.
4. **Program / hypothesis search.** Search over code, equations, or proofs evaluated by execution/verifiers. Evolutionary methods with LLM mutation (FunSearch, AlphaEvolve) and neuro-symbolic systems (AlphaGeometry) fit here; the “policy” is implicit in the search distribution.

### 2.3 By exploration objective

- **Maximize expected reward** (standard RL/BO exploitation): return the single best candidate.
- **Optimize an acquisition function** (BO): trade off predicted mean and uncertainty, e.g., GP-UCB or expected improvement.
- **Reduce model uncertainty** (active learning): query where the model is most ignorant *and* the answer will change future decisions.
- **Sample proportionally to reward** (GFlowNets): $P(x) \propto R(x)$. The goal is a *diverse portfolio* of high-reward candidates, hedging against oracle error — crucial when the scoring function is a surrogate that will be wrong in places.
- **Entropy-regularized maximization** (soft RL): $\max_\pi \mathbb{E}\big[\sum_t \gamma^t (r_t + \alpha \mathcal{H}(\pi(\cdot|s_t)))\big]$. Entropy bonuses keep options open but do not guarantee proportional-to-reward terminal sampling.

### 2.4 By constraints, safety, and cost

Scientific actions differ from game moves in kind, not degree: some are **unsafe** (explosive intermediates, toxic compounds, pathogen-relevant sequences), some are **irreversible** (consumed samples, booked instrument time), and costs are **heterogeneous** (a DFT calculation vs. a three-week synthesis). Well-posed formulations therefore need constrained MDPs ($\max J(\pi)$ s.t. $J_c(\pi) \le d$ for cost/safety), cost-aware acquisitions ($a(x)/c(x)$), batch-diversity constraints, and human-in-the-loop vetoes. A policy that maximizes a surrogate reward without a validity/safety shield is usually not deployable — a point where BO's explicit constraint handling and wet-lab robotics engineering matter more than RL sample efficiency in simulation.

## 3. Mathematical foundations (compact)

**MDP / RL.** Maximize $J(\pi)=\mathbb{E}_{\tau\sim\pi}\big[\sum_t \gamma^t r_t\big]$ over trajectories $\tau=(s_0,a_0,\dots)$. Policy-gradient methods use $\nabla J = \mathbb{E}\big[\sum_t \nabla_\theta \log \pi_\theta(a_t|s_t)\, \hat A_t\big]$. In discovery, episodes are constructions (SMILES tokens, graph edits) and reward is usually terminal and sparse — hence high-variance gradients and heavy reliance on pretrained generative policies plus fine-tuning.

**Bayesian optimization.** Model $f$ with a Gaussian process; after data $\mathcal D$, the posterior $p(f(x)\mid\mathcal D)$ gives mean $\mu(x)$ and variance $\sigma^2(x)$. Acquisitions such as GP-UCB, $\alpha(x)=\mu(x)+\beta_t\sigma(x)$ (Srinivas et al., ICML 2010), or expected improvement select the next query. BO is *myopic sequential design* optimized for expensive evaluations (typically tens to thousands), not for learning a reusable policy over an episode.

**Active learning.** Choose queries to reduce uncertainty about parameters/model class, e.g., by BALD-style mutual information $I(y;\theta\mid x,\mathcal D)$ or predictive variance. The deliverable is a better model, not necessarily a better molecule today.

**GFlowNets.** Learn a stochastic policy $P_F$ over constructive trajectories such that terminating objects satisfy $P_F^\top(x) \propto R(x)$ for a given non-negative reward $R$. Flow-matching/trajectory-balance losses enforce consistency, e.g. trajectory balance (Malkin et al., 2022; Bengio et al., *JMLR* 2023):

$$\mathcal L_{TB}(\tau)=\Big(\log \hat Z + \sum_t \log P_F(s_{t+1}|s_t) - \log R(x) - \sum_t \log P_B(s_t|s_{t+1})\Big)^2.$$

Unlike reward-maximizing RL, a perfectly trained GFlowNet *does not* collapse to the argmax; it returns a calibrated diverse set — arguably the right output when $R$ is an imperfect surrogate.

**Evolutionary program search.** Maintain a population of programs, score by execution, mutate/crossover (LLM-proposed edits in FunSearch/AlphaEvolve), keep elites. No gradient or value function is required; the evaluator must be cheap, deterministic, and hard to game.

## 4. RL vs. BO vs. active learning vs. supervised/generative design

| Dimension | RL (policy optimization) | Bayesian optimization | Active learning / design | Supervised / generative inverse design | GFlowNet / evolutionary search |
|---|---|---|---|---|---|
| Primary output | Policy mapping state→action | Next-best single (batch) query | Most informative queries | Candidate(s) conditioned on target property | Diverse set ∝ reward / elite programs |
| Feedback needed | Many episodes (cheap simulator or surrogate) | Few expensive evaluations | Unlabeled pool + oracle labels | Large labeled dataset upfront | Cheap computable reward/evaluator |
| Sequential structure | Essential (credit assignment) | Across trials only | Across rounds | Usually one-shot generation | Constructive trajectories or program edits |
| Handles nonstationarity | Poorly without continual learning | Retrain GP each round; still assumes smoothness | Retrains model; robust if pool refreshed | Retrains on new data | Retrains reward/flow; evaluator drift is a risk |
| Constraint/safety handling | Constrained MDPs exist, rarely validated wet-lab | Mature (constrained EI, cost-aware) | Batch diversity, safety filters | Validity by construction (e.g., SELFIES, constrained decoding) | Reward shaping / rejection; needs external shields |
| Characteristic failure | Reward hacking of surrogate; collapse to one mode | GP misfit in high dimensions; acquisition myopia | Informative but useless queries | Dataset bias; no guarantee of optimality | Reward mis-specification; mode coverage vs. quality tradeoff |
| Best regime | Cheap simulator, sequential construction, want reusable policy | ≤ ~10³ expensive black-box evals, low–moderate dim | Model improvement is the bottleneck | Abundant historical data + structure predictor/synthesizability filters | Need diverse top candidates under imperfect oracle |

**Key distinction.** BO answers *“which experiment next, given what we have measured?”* RL answers *“what strategy for building/testing objects, learned from many simulated episodes?”* Active learning answers *“which measurement most reduces our ignorance?”* Supervised inverse design answers *“given past successes, generate more like them (but new)”*. Confusing these objectives produces category errors — e.g., evaluating an active-learning method by best-found reward alone, or an RL method by wet-lab sample efficiency it was never designed to have.

## 5. Representative papers

Each entry: problem, core idea, math/objective in brief, strengths/limits, influence.

### 5.1 Silver et al. — AlphaGo Zero (2017) and AlphaZero (2018)
- **Problem:** master Go (then chess/shogi) from rules only. **Core idea:** policy+value network guided by MCTS; self-play generates training targets; iterate. **Objective:** cross-entropy to MCTS-improved policies + value regression to game outcome. **Strengths:** tabula-rasa, general across games, search amortized into network. **Limits:** needs perfect simulator and millions of self-play games; no cost/safety/noise. **Influence:** template for “learned heuristic + search” in molecule/proof/program search; also a cautionary tale about oracle cheapness.

### 5.2 Schrittwieser et al. — MuZero (Nature, 2020)
- **Problem:** planning without known dynamics. **Core idea:** learn latent dynamics/reward/value models; plan with MCTS in latent space. **Strengths:** transfers where simulator is learned/approximate. **Limits:** latent model exploits become policy exploits; wet-lab validation still required. **Influence:** justifies surrogate/world-model-based planning pipelines in discovery.

### 5.3 Jumper et al. — AlphaFold 2 (Nature, 2021)
- **Problem:** protein structure from sequence. **Core idea:** Evoformer + structure module, trained supervised on PDB with geometric losses and confidence heads (see §1.2). **Strengths:** accuracy unlocked downstream design; confidence enables filtering. **Limits:** not a discovery *policy*; depends on experimental database; static predictor, no experimental feedback loop. **Influence:** canonical example that a supervised breakthrough can matter more than RL for a scientific task, and can serve as oracle for later RL/generative design.

### 5.4 Trinh et al. — AlphaGeometry (Nature, 2024)
- **Problem:** olympiad geometry theorem proving. **Core idea:** neuro-symbolic split — a transformer proposes auxiliary constructions (creativity), a symbolic deduction engine verifies/proves (rigor); trained on large-scale synthetic problems. **Objective:** language-modeling on synthetic proof traces; correctness by construction of the verifier. **Strengths:** verifiable output, no reward hacking. **Limits:** narrow domain, synthetic-data generation is the real engine. **Influence:** shows “search + verifier” can beat pure RL when a sound checker exists — a pattern repeated in FunSearch/AlphaEvolve.

### 5.5 Romera-Paredes et al. — FunSearch (Nature, 2024)
- **Problem:** discover new constructions/programs for open math/combinatorics problems. **Core idea:** LLM proposes program variants; deterministic evaluator scores them; evolutionary loop keeps best. **Objective:** implicit — maximize evaluator score over program space; LLM is a mutation operator, not a gradient policy. **Strengths:** interpretable code, finds genuinely new constructions (e.g., improved cap-set constructions reported in the paper). **Limits:** requires fast, trustworthy evaluator; no uncertainty modeling. **Influence:** legitimized LLM-driven evolutionary discovery where verification is cheap.

### 5.6 Novikov et al. — AlphaEvolve (arXiv:2506.13131, 2025) *[white paper / preprint — not peer-reviewed at time of writing]*
- **Problem:** algorithmic/scientific optimization broadly (algorithms, infrastructure kernels, math). **Core idea:** ensemble of LLMs proposes code edits; automated evaluators score; evolutionary database retains diverse elites (MAP-Elites-style). **Objective:** maximize task-specific evaluators over code space. **Strengths:** generality across domains with evaluators; verifiable gains per task. **Limits:** *[speculative]* claims of broad scientific impact rest largely on internal/selected benchmarks in the white paper; evaluator gaming and reproducibility need independent scrutiny. **Influence:** if results hold, it generalizes FunSearch from math constructions to arbitrary code-level optimization. Treat as a strong preprint signal, not settled evidence. *[speculative — flagged]*

### 5.7 Bengio et al. — GFlowNet Foundations (JMLR, 2023); Jain et al. — Biological Sequence Design with GFlowNets (ICML, 2022)
- **Problem:** generate diverse high-reward molecules/sequences when many distinct solutions are valuable (drug candidates, binders) and the oracle is imperfect. **Core idea:** train constructive policy so terminal sampling is proportional to reward (flow matching / trajectory balance, §3); active-learning loop retrains oracle on labeled batches. **Strengths:** mode-covering by design; empirically more diverse/novel high scorers than reward-maximizing RL in reported biological sequence tasks. **Limits:** reward still must be computable; proportional sampling wastes samples if only the argmax matters; training can be unstable in large graph spaces. **Influence:** reframed molecular RL from “maximize score” to “sample a portfolio ∝ score”, directly relevant to flow-based policies (see §7).

### 5.8 Olivecrona et al. (2017, REINVENT line) and You et al. — GCPN (NeurIPS, 2018)
- **Problem:** de novo molecule generation optimizing computed properties (e.g., docking/logP-like scores, validity). **Core idea:** pretrain RNN/graph policy by likelihood on molecules, then RL-fine-tune with augmented episodic likelihood / actor-critic on property rewards. **Strengths:** pioneered SMILES/graph RL; validity handling via grammar/graph constraints. **Limits:** surrogate properties (docking on crystal structures) are hackable; synthesized-and-tested validation is rare; benchmark overfitting to a single scoring function. **Influence:** established the pretrain-then-RL recipe and its pathologies; later benchmarks (e.g., sample-efficiency-aware molecular optimization benchmarks) exist largely to correct its evaluation habits.

### 5.9 King et al. — Robot Scientist “Adam” (Science, 2009) and successors (Eve)
- **Problem:** automate hypothesis generation, experiment design, execution, and analysis in yeast genomics. **Core idea:** closed loop — logic-based hypothesis proposer → statistically designed experiments on robotic hardware → ML analysis → revised hypotheses. **Objective:** information gain / hypothesis discrimination, not cumulative game reward. **Strengths:** first end-to-end robotic scientist; reproducibility by construction. **Limits:** domain-specific, slow, brittle to hardware; decision logic hand-engineered. **Influence:** template for all self-driving labs; BO/active learning, not deep RL, sit at its decision core.

### 5.10 Burger et al. — Mobile Robotic Chemist (Nature, 2020)
- **Problem:** search photocatalyst mixtures for hydrogen production — multi-component, constrained, expensive. **Core idea:** mobile robot executes batches; Bayesian-search strategy proposes next formulations from all prior results. **Strengths:** sustained autonomous operation over many days; clear cost accounting. **Limits:** search space hand-bounded; BO assumes smooth response surface. **Influence:** demonstrated that the bottleneck is *experimental throughput + principled sequential design*, with manipulation robotics as enabling infrastructure.

### 5.11 MacLeod et al. — Ada self-driving lab (Nature Communications, 2022)
- **Problem:** map Pareto front of conductivity vs. processing temperature for thin films. **Core idea:** autonomous lab with Bayesian optimization over processing conditions, multi-objective acquisition. **Strengths:** explicitly multi-objective/Pareto formulation; realistic cost/noise. **Limits:** GP-based BO scales poorly to very high-dimensional/combinatorial spaces. **Influence:** reference design for multi-objective SDLs; shows objective choice (Pareto vs. scalarized reward) precedes algorithm choice.

### 5.12 Szymanski et al. — A-Lab (Nature, 2023)
- **Problem:** accelerated synthesis of novel inorganic materials from computational predictions. **Core idea:** computation (DFT convex hulls, ML synthesis-recipe models trained on literature) proposes targets/recipes; robotic synthesis + characterization executes; results feed back. **Strengths:** closes compute→experiment loop at scale; ML recipe models mined from literature are key. **Limits:** many proposed targets fail synthesis/characterization; success depends on recipe-model coverage; not policy-gradient RL — planning + ML + robotics. **Influence:** modern SDL archetype: *literature-trained supervised models + robotic execution + structured feedback*, with BO/heuristics rather than deep RL at the center.

### 5.13 Merchant et al. — GNoME (Nature, 2023) *[contrast case: supervised screening, not RL]*
- **Problem:** find stable crystals among vast composition/structure space. **Core idea:** graph networks trained at scale on DFT data predict stability; active-learning rounds add DFT-verified candidates to training data; iterate. **Strengths:** scale (millions of candidates screened computationally). **Limits:** “stable” by DFT hull ≠ synthesizable/useful; experimental realization gap remains (cf. A-Lab). **Influence:** shows supervised learning + active data generation, without any RL policy, can drive large-scale discovery — and defines the candidate pool that SDLs like A-Lab then test.

### 5.14 Dauparas et al. — ProteinMPNN (Science, 2022); Watson et al. — RFdiffusion (Nature, 2023); Lutz et al. — top-down RL protein design (Science, 2023)
- **Problem:** inverse design — generate sequences/structures with desired backbone, motif, or binder function. **Core ideas:** ProteinMPNN is supervised message-passing for sequence design given backbone; RFdiffusion is a diffusion generator over protein structures, conditioned/filtered by structure predictors; Lutz et al. use MCTS/RL-style search over conformers to assemble architectures under functional constraints. **Strengths:** wet-lab validated designs in the diffusion/MPNN line; RL/MCTS line shows search helps when architecture-level constraints are combinatorial. **Limits:** predictor-in-the-loop filtering can bias toward predictor-preferred (not necessarily realizable) designs; experimental validation remains the true oracle. **Influence:** protein design is now *generative model + predictor filter + occasional search*, with RL as one search component — not the backbone. Claims of fully autonomous RL-driven protein discovery remain *[speculative]* without wet-lab-closed-loop evidence at scale.

## 6. Why RL fits, and why it often doesn't

**RL fits when:** (i) the oracle is a cheap simulator or fast learned surrogate that can be queried millions of times; (ii) objects are built sequentially with exploitable intermediate structure (partial molecules, proof states, synthesis routes); (iii) a reusable policy amortizes search across many future tasks; (iv) reward/verifier is trustworthy enough that optimizing it is optimizing the real goal (games, code execution, geometry proof).

**RL does not fit (or fits poorly) when:** (i) each real experiment is expensive, serial, and noisy — sample complexity of model-free RL is then prohibitive, and BO's GP posterior extracts far more per observation; (ii) feedback is sparse and delayed (weeks for assay/synthesis outcome) with nonstationarity (reagent lots, instrument drift) violating the stationary MDP assumption; (iii) safety/validity constraints are hard and violation costs dominate — unconstrained exploration is unacceptable; (iv) the deliverable is *understanding* (which hypothesis is true, which parameters matter) rather than reward; (v) the reward is a surrogate (docking score, predicted binding) — RL is an excellent surrogate optimizer, which is precisely the problem: it finds adversarial maxima of a wrong function faster than competitors.

**Practical synthesis.** The dominant credible architecture is hybrid: supervised/generative proposal models trained on literature/data → search against surrogate with diversity (GFlowNet, evolutionary, BO acquisitions) → uncertainty/safety filtering → small wet-lab batch chosen by BO/active learning → retrain. RL typically lives in the middle layer, against the surrogate/simulator, and must be audited for reward hacking before any wet-lab exposure.

## 7. Connection to generative/flow policies for control

This repo's flow-matching PPO/FPO line (see `README.md`) trains multimodal flow policies by RL-style advantage-weighted updates without explicit action likelihoods. The scientific-discovery analogue clarifies a design choice:

- **Reward-maximizing flow policies** (FPO/PPO style) sharpen toward high-return modes — right for control where one good action chunk suffices, risky for molecular portfolios where surrogate error demands hedging.
- **GFlowNet flow policies** match a target distribution $P(x)\propto R(x)$ — right when diversity under an imperfect oracle is the point, wasteful when only the argmax counts.

Both use flows to represent multimodal distributions that Gaussians cannot; they differ in *what distribution they aim at*. Transferring control-RL machinery to discovery without this distinction invites mode collapse onto surrogate artifacts. Conversely, GFlowNet training objectives (trajectory/flow balance) are a candidate alternative loss when the task is portfolio generation rather than control.

## 8. Open problems

1. **Surrogate fidelity and reward hacking.** How to certify that optimizing a learned oracle improves real outcomes? Uncertainty-aware rewards, ensembles, and held-out wet-lab audits are partial fixes; formal guarantees are lacking.
2. **Nonstationarity and drift.** Lab dynamics change (calibration, supply, personnel, season). Continual/offline RL with drift detection is immature relative to stationary-MDP theory.
3. **Cost- and safety-aware sequential design.** Principled batch BO/active learning under heterogeneous costs, hard safety constraints, and catastrophic-failure avoidance.
4. **Credit assignment over long constructions.** Synthesis routes and multi-step assays have dozens–hundreds of steps with terminal-only feedback; exploration bonuses rarely capture chemical validity.
5. **Benchmarks that count wet-lab cost.** In-silico leaderboards ignoring synthesis cost, assay noise, and reproducibility misrank methods. Sample-efficiency-aware molecular benchmarks are a start.
6. **Negative and failed data.** Literature/data oracles omit failures; models trained without them overestimate success rates everywhere.
7. **Evaluator gaming in program search.** As LLM-evolution systems (FunSearch/AlphaEvolve) optimize evaluators, evaluator overfitting becomes the central risk.
8. **Human oversight and accountability.** Autonomous labs need auditable decision trails; a black-box policy proposing experiments is a regulatory and scientific problem, not just an engineering one.

## 9. Frontier (with speculation flags)

- **LLM-evolutionary discovery** (FunSearch → AlphaEvolve): verifiable today for code/math with executors; extension to wet-lab sciences depends entirely on evaluator trustworthiness. Broad claims for AlphaEvolve await peer review and independent replication. *[speculative beyond evaluator-verifiable domains]*
- **Foundation-model oracles + GFlowNet/RL fine-tuning** for molecules/materials/proteins: plausible and active, but wet-lab-closed-loop demonstrations at scale are still scarce relative to in-silico results. *[partly speculative]*
- **Self-driving labs as infrastructure:** A-Lab/Ada/mobile-chemist lineage is real and maturing; the open question is generality (new chemistries, new failure modes) and throughput economics, not feasibility. The decision layer there remains BO/active-learning-centric rather than deep-RL-centric in published systems.
- **World-model planning (MuZero-style) for labs:** attractive where simulators are poor, but latent-model exploitation in physical systems is dangerous without safety shields. *[speculative for wet-lab deployment]*

## Slice references

- Bengio, Y., Lahlou, S., Deleu, T., Hu, E. J., Tiwari, M., & Bengio, E. (2023). GFlowNet Foundations. *Journal of Machine Learning Research*, 24(210), 1–55.
- Burger, B., et al. (2020). A mobile robotic chemist. *Nature*, 583, 237–241.
- Dauparas, J., et al. (2022). Robust deep learning–based protein sequence design using ProteinMPNN. *Science*, 378, 49–56.
- Jain, M., Bengio, E., Hernandez-Garcia, A., et al. (2022). Biological Sequence Design with GFlowNets. *Proceedings of ICML 2022* (PMLR 162).
- Jumper, J., et al. (2021). Highly accurate protein structure prediction with AlphaFold 2. *Nature*, 596, 583–589.
- King, R. D., et al. (2009). The Automation of Science. *Science*, 324, 85–89.
- Lutz, I. D., et al. (2023). Top-down design of protein architectures with reinforcement learning. *Science*, 380. doi:10.1126/science.adf6591.
- MacLeod, B. P., et al. (2022). A self-driving laboratory advances the Pareto front for material properties. *Nature Communications*, 13, 995.
- Malkin, H., et al. (2022). Trajectory Balance: Improved Credit Assignment in GFlowNets. *NeurIPS 2022*.
- Merchant, A., et al. (2023). Scaling deep learning for materials discovery. *Nature*, 624, 80–85.
- Novikov, A., et al. (2025). AlphaEvolve: A coding agent for scientific and algorithmic discovery. arXiv:2506.13131. *[Preprint/white paper]*
- Olivecrona, M., Blaschke, T., Engkvist, O., & Chen, H. (2017). Molecular de-novo design through deep reinforcement learning. *Journal of Cheminformatics*, 9, 48.
- Romera-Paredes, B., et al. (2024). Mathematical discoveries from program search with large language models. *Nature*, 625, 468–475.
- Schrittwieser, J., et al. (2020). Mastering Atari, Go, chess and shogi by planning with a learned model. *Nature*, 588, 604–609.
- Shahriari, B., Swersky, K., Wang, Z., Adams, R. P., & de Freitas, N. (2016). Taking the Human Out of the Loop: A Review of Bayesian Optimization. *Proceedings of the IEEE*, 104(1), 148–175.
- Silver, D., et al. (2017). Mastering the game of Go without human knowledge. *Nature*, 550, 354–359.
- Silver, D., et al. (2018). A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play. *Science*, 362, 1140–1144.
- Srinivas, N., Krause, A., Kakade, S., & Seeger, M. (2010). Gaussian Process Optimization in the Bandit Setting: Exploration–Exploitation with Bayesian Regret Bounds. *Proceedings of ICML 2010*, 1015–1022.
- Szymanski, N. J., et al. (2023). An autonomous laboratory for the accelerated synthesis of inorganic materials. *Nature*, 624, 86–91.
- Trinh, T. H., et al. (2024). Solving olympiad geometry without human demonstrations. *Nature*, 625, 476–482.
- Watson, J. L., et al. (2023). De novo design of protein structure and function with RFdiffusion. *Nature*, 620, 1089–1100.
- You, J., Liu, B., Ying, R., Pande, V., & Leskovec, J. (2018). Graph Convolutional Policy Network for Goal-Directed Molecular Graph Generation. *NeurIPS 2018*.

## Handoff notes

- **Depends on MathFoundations** for MDP/policy-gradient and exploration–exploitation formalism; compresses GP-UCB/trajectory-balance here to discovery-specific use. If MathFoundations defines regret/BALD differently, align terminology there.
- **Depends on GenerativePolicies** for diffusion/flow background: §7's GFlowNet-vs-FPO distinction assumes flow policies represent multimodal distributions; coordinate wording on proportional sampling vs. reward maximization.
- **Depends on BenchmarksScaling** for sample-efficiency and wet-lab-cost benchmarking caveats (§6, §8); avoid duplicating benchmark tables — cross-reference instead.
- **Candidate reading-list entries (prerequisite rank):** *Essential, early:* Silver et al. 2017/2018 (games template), Jumper et al. 2021 (supervised-oracle clarification), Bengio et al. 2023 GFlowNet Foundations (proportional sampling), Shahriari et al. 2016 (BO review). *Essential, mid:* Romera-Paredes et al. 2024 FunSearch, Trinh et al. 2024 AlphaGeometry, Szymanski et al. 2023 A-Lab, Burger et al. 2020 mobile chemist. *Advanced/frontier:* Jain et al. 2022 GFlowNet biology, Lutz et al. 2023 RL protein architectures, Novikov et al. 2025 AlphaEvolve (flag preprint status in final reading order).
- **Consensus to carry forward:** discovery ≠ single MDP; BO/active learning dominate wet-lab decision layers in published SDLs; RL/GFlowNet/evolution dominate cheap-oracle construction/search layers. **Live disagreement:** whether LLM-evolutionary systems generalize beyond executor-verifiable domains, and whether surrogate-trained RL policies transfer to wet-lab outcomes.
