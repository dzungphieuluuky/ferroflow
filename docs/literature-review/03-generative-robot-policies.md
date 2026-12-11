# 3. Generative Policies for Robotics: From Gaussian Action Heads to Diffusion, Flow Matching, and Vision-Language-Action Models

## 3.1 Why this slice exists: control is conditional density estimation

A robot policy is usually written as if the problem were regression: map observation $o_t$ (images, proprioception, language) to one action $a_t$. Generative policies reframe it as density estimation over *action sequences* conditioned on observation:

$$\pi_\theta(A_{t:t+H}\mid o_t),\qquad A_{t:t+H}=(a_t,\dots,a_{t+H-1}).$$

That reframing matters because demonstrations are not functions. The same observation admits several valid continuations — grasp the mug by handle or rim, pass left or right of an obstacle, pause or push through contact — and the demonstrator's choice is path-dependent, stochastic, and often only revealed over a horizon. A policy class must (a) represent multiple modes without averaging them into an invalid mean, (b) keep those modes temporally coherent over a chunk, and (c) be samplable fast enough for closed-loop control. The history of this subfield is largely the search for a representation satisfying all three at once, first in imitation learning, then in generalist vision-language-action (VLA) models, and most recently inside online reinforcement learning (RL).

## 3.2 Why Gaussian policies fail

The default policy head in both behavior cloning (BC) and actor-critic RL (e.g. PPO) is a diagonal Gaussian:

$$\pi_\theta(a\mid o)=\mathcal N\!\big(\mu_\theta(o),\,\Sigma_\theta(o)\big),$$

trained by maximum likelihood. With fixed $\Sigma$, MLE is exactly squared-error regression to the conditional mean $\mathbb E[a\mid o]$. Three failures follow:

1. **Mode averaging.** If $p(a\mid o)$ has modes at left and right with a low-probability valley between them (the obstacle), the mean sits in the valley. The policy outputs the obstacle collision, a grasp through the object, or a force halfway between "push" and "retreat."
2. **Temporal incoherence.** Independent per-step sampling can switch modes every timestep — left, right, left — producing dithering that no single demonstration contains. Even deterministic mean policies can chatter where modes are close.
3. **Variance conflation.** A learned $\Sigma_\theta(o)$ absorbs multimodality as spread, so exploration and execution noise grow exactly where the task is ambiguous, rather than committing to a coherent alternative.

Mixture-density and discretized heads soften (1) but not (2): sampling a mode per step still switches modes. Two classical fixes anticipate the generative turn: predict *chunks* of actions jointly (so coherence is inside one sample), and model the chunk distribution with a flexible sampler rather than a parametric family. That is the design space occupied by ACT, Diffusion Policy, flow-matching policies, and modern VLAs.

## 3.3 Diffusion policies: mathematics

Diffusion models (Ho et al., *Denoising Diffusion Probabilistic Models*, NeurIPS 2020; Song et al., score-SDE formulation, ICLR 2021) define generation as learned iterative denoising. Forward corruption of a clean chunk $x_0\equiv A_{t:t+H}$:

$$q(x_k\mid x_{k-1})=\mathcal N\!\big(\sqrt{1-\beta_k}\,x_{k-1},\,\beta_k I\big),\qquad
x_k=\sqrt{\bar\alpha_k}\,x_0+\sqrt{1-\bar\alpha_k}\,\epsilon,\ \ \epsilon\sim\mathcal N(0,I),$$

with $\bar\alpha_k=\prod_{i\le k}(1-\beta_i)$, $\alpha_k=1-\beta_k$. The network $\epsilon_\theta(x_k,k,c)$ (condition $c$ = encoded observations/language) is trained with the simplified objective

$$\mathcal L_{\text{simple}}=\mathbb E_{x_0,k,\epsilon}\big\|\epsilon-\epsilon_\theta(x_k,k,c)\big\|^2,$$

equivalently learning the score $\nabla_{x_k}\log p_k(x_k\mid c)\approx -\epsilon_\theta/\sqrt{1-\bar\alpha_k}$. Sampling runs the learned reverse chain from $x_K\sim\mathcal N(0,I)$ to $x_0$; DDIM (Song et al., ICLR 2021) makes the sampler a deterministic, non-Markovian ODE-like update that tolerates far fewer steps at some quality cost. The cost structure is intrinsic: one chunk ≈ $K$ full network evaluations ($K\sim 10$–$100$ in practice, fewer with DDIM/distillation), each at control rate or amortized over a chunk.

**Diffusion Policy** (Chi et al., RSS 2023) ports this to visuomotor control. Core idea: model $p(A_{t:t+H}\mid O_{t-T_o+1:t})$ directly, execute the first $h\ll H$ actions, re-observe, re-sample (receding horizon). The denoising objective above applies verbatim with $x_0$ the demonstrated chunk; the condition is a short observation window (CNN or ViT image encoder + optional low-dim proprioception). Architecture in the original work: a 1D temporal U-Net (or a Transformer variant) with FiLM conditioning on observation features and diffusion step $k$.

- *Strengths:* genuinely multimodal and temporally coherent samples; stable training (regression to noise, no adversarial min-max); the receding-horizon loop re-plans around the sampled mode, limiting compounding error relative to open-loop BC.
- *Limits:* iterative sampling latency; sampling stochasticity can still flip modes between replans (mitigated by executing several steps per plan and by warm-starting/low-temperature sampling); no likelihood — hard to use in likelihood-ratio RL without extra machinery (see §3.8); behavior is bounded by demonstration coverage.
- *Influence:* the reference implementation of "policy as conditional generative model over chunks"; subsequent work (DP3, Octo's diffusion head, Consistency Policy, diffusion-for-RL such as Diffuser-style planning) inherits its problem statement even when replacing the sampler.

**Planning with diffusion** (Janner et al., NeurIPS 2022, Diffuser) is the sibling formulation: diffuse over *state-action trajectories* and guide sampling toward high return/reward at inference. It clarifies the taxonomy — Diffusion Policy conditions on observations and needs no reward guidance; Diffuser makes the generative model a prior over futures and steers it. Guidance-based steering reappears in §3.7 as a way to impose costs/constraints on flow/diffusion policies without retraining.

**3D Diffusion Policy (DP3)** (Ze et al., RSS 2024) changes the condition, not the sampler. Problem: image-based policies need large demonstration sets to learn 3D spatial understanding implicitly. Core idea: condition the same diffusion-over-chunks objective on a compact 3D representation derived from point clouds (a lightweight point-cloud encoder over downsampled/cropped clouds) plus proprioception. Strengths: much better sample efficiency and generalization to novel poses/backgrounds in the reported settings, because geometry is given rather than learned. Limits: depends on depth/point-cloud sensing and calibration; the point encoder is a bottleneck that can discard fine contact/appearance cues images carry. Influence: established "representation first, generative head second" as a separable design axis — the same axis along which VLAs later substitute web-scale visual encoders.

## 3.4 Flow matching and conditional flow matching: mathematics

Flow matching (Lipman et al., ICLR 2023) and rectified flow (Liu et al., ICLR 2023) replace iterative denoising with a learned ODE. Let $p_0=\mathcal N(0,I)$ (noise) and $p_1$ be the data distribution (action chunks). A velocity field $v_\theta(x,t,c)$ defines a flow $\dot x=v_\theta(x,t,c)$ transporting $p_0\to p_1$. The flow-matching loss regresses $v_\theta$ onto the *marginal* velocity, which is intractable; conditional flow matching (CFM) makes it tractable by conditioning the path on a data point $x_1$:

$$\mathcal L_{\text{CFM}}=\mathbb E_{t,\,x_1\sim p_1,\,x_0\sim p_0}\big\|v_\theta(x_t,t,c)-u_t(x_t\mid x_1)\big\|^2,$$

with a chosen conditional path $p_t(x\mid x_1)$ and its vector field $u_t$. For the (optimal-transport) straight path — the path used by $\pi_0$, SmolVLA, and this repository —

$$x_t=(1-t)\,x_0+t\,x_1,\qquad u_t=x_1-x_0,\qquad t\in[0,1].$$

Sampling is ODE integration, typically explicit Euler with $N$ steps:

$$x\leftarrow x+\tfrac{1}{N}v_\theta(x,t_k,c),\qquad t_k=k/N,\quad k=0,\dots,N-1,\qquad x_0\sim\mathcal N(0,I).$$

Why prefer this to diffusion for control? (a) Training is simulation-free regression to a known target velocity — no noise schedule to tune. (b) Straight OT paths have nearly constant velocity along a trajectory, so few integration steps (experiences range from ~10 down to 1–4 with distillation) incur little discretization error; diffusion paths curve, so aggressive DDIM sparsification bends samples. (c) The objective is a *likelihood-free surrogate* that turns out to be usable as a pseudo-log-likelihood ratio in RL (§3.8, FPO), whereas a diffusion sampler's exact likelihood requires integrating over the whole chain.

Rectified flow adds the observation that straightening paths by re-training on model-generated pairs ("reflow") makes samples traversable in one Euler step. That line of work is the principled ancestor of the one/few-step successors in §3.7.

**Action chunking** predates both. ACT (Zhao et al., 2023, the ALOHA low-cost bimanual system) predicts a chunk with a conditional variational autoencoder: an encoder maps a demonstrated chunk to a latent (regularized toward $\mathcal N(0,I)$ by a KL term), and a Transformer decoder reconstructs the chunk from the latent and current images; at test time the latent is fixed (typically $z=0$) and the decoder's chunk is executed with *temporal ensembling* — overlapping chunks from successive timesteps are averaged with exponential weights. ACT's contribution was not density modeling but the chunk+ensemble control loop, which Diffusion Policy and flow VLAs retained. Its limit is the mirror of the Gaussian's: a unimodal latent/decoder tends to commit to one behavior and can average conflicting demonstrations; generative heads exist to fix exactly that.

## 3.5 Autoregressive VLA policies: actions as tokens

RT-1 (Brohan et al., RSS 2023) showed a single Transformer trained on large-scale real robot data (EfficientNet image features tokenized with language, a Transformer backbone, and a discrete action head over 256 bins per dimension for a 6-DoF + gripper command) generalizes across tasks and is robust to distribution shift in proportion to data scale. Its head is classification, not regression — an early, quiet rejection of the Gaussian mean.

RT-2 (Brohan et al., CoRL 2023) is the founding VLA paper: co-train a web-scale vision-language model (PaLI-X / PaLM-E class backbones) on Internet vision-language data plus robot data, where actions are encoded as text tokens. The policy is literally next-token prediction,

$$p_\theta(y_{1:n}\mid \text{image},\text{instruction})=\prod_i p_\theta(y_i\mid y_{\lt i})$$

Vocabulary includes ordinary language tokens, so action tokens share the pretrained LM's representations and co-training on web data is natural. Strengths: inherits web-scale semantic knowledge and emergent reasoning reported by RT-2; a single cross-entropy objective needs no sampler hyperparameters; KV-cached decoding is well optimized. Limits, decisive for control: (i) *quantization* — 256 bins per dimension cap precision and create a discontinuity for contact-rich control; (ii) *sequential decoding cost* — an action chunk of $H$ steps $\times$ $d_a$ dims is $H d_a$ autoregressive steps (mitigated by frequency-domain tokenization, parallel decoding heads, and chunking, but never free); (iii) *exposure to token-level mode mixing* — the model can choose different modes for different dimensions/timesteps within one chunk, reintroducing a discrete analogue of mode averaging; (iv) high-frequency control (50–500 Hz) is awkward when every action is a serial LM decode. RT-2's influence is nonetheless foundational: it defined the VLA problem (web knowledge $\rightarrow$ robot control) that every later system, including flow-based ones, is measured against.

**Open X-Embodiment / RT-X** (O'Neill et al., 2023) supplied the data substrate: ~1M+ real trajectories from 22 robots across 21 institutions, and a single RT-1-class model (RT-X) trained on the mixture that outperformed robot-specific models on held-out embodiments. Its lesson for generative policies is empirical: the binding constraint shifted from policy-head expressiveness to *data diversity and cross-embodiment action normalization*, making generic heads (diffusion, flow, tokens) trainable at scale.

**Octo** (Octo Model Team / Ghosh et al., RSS 2024) is the open bridge between Diffusion Policy and VLAs: a Transformer backbone pretrained on 800k Open X-Embodiment trajectories with a *diffusion head* over action chunks, supporting language or goal-image conditioning and flexible observation/action spaces via tokenizers/readout heads, fine-tunable in hours on a new embodiment. It demonstrates that the Diffusion Policy objective survives transplant onto a generalist backbone — and previews the split that $\pi_0$ exploits: keep the pretrained transformer for perception/language, attach a continuous generative head for actions.

**OpenVLA** (Kim et al., 2024) made the RT-2 recipe open and reproducible: a 7B-parameter model (Llama-2 backbone + fused visual encoder) trained on 970k real demonstrations, actions as discrete tokens decoded autoregressively, with parameter-efficient fine-tuning. Its influence is infrastructural — a check-pointable baseline that subsequent head-replacement studies (discrete vs. flow vs. diffusion) could be compared against — and it exposed the cost side clearly: serial token decoding at useful control rates, plus the precision ceiling, motivate a continuous head.

## 3.6 Flow-matching VLAs: $\pi_0$, $\pi_{0.5}$, SmolVLA, and the Diffusion Transformer pattern

**$\pi_0$** (Black et al., Physical Intelligence, 2024) grafts a flow-matching *action expert* onto a pretrained VLM (PaliGemma): the VLM processes images/language/proprioception as discrete tokens, while a smaller Transformer action expert, conditioned on the VLM's activations, learns the CFM velocity $v_\theta(x_t,t,c)$ over an action chunk. Training loss is exactly $\mathcal L_{\text{CFM}}$ of §3.4 on the continuous head plus next-token loss on the VLM side; inference integrates the ODE for a few steps, executes a prefix of the chunk, and repeats. Strengths: high-frequency, dexterous, multimodal chunk generation with web-scale semantic conditioning; no quantization ceiling; integration step count is a tunable speed/quality knob. Limits: training requires the flow head to be co-trained without destroying VLM knowledge (the motivation for $\pi_{0.5}$'s "knowledge insulation" study), and the ODE sampler still costs several action-expert evaluations per chunk. Influence: $\pi_0$ reset the frontier definition of a VLA from "LM that emits action tokens" to "VLM + continuous generative action expert," and is the direct template for SmolVLA and most 2025 successors.

**$\pi_{0.5}$** (Physical Intelligence, 2025) keeps $\pi_0$'s hybrid design (discrete tokens for high-level subtask reasoning, flow matching for low-level action chunks) and adds: co-training on heterogeneous robot data plus web/VLM data, and knowledge-insulation techniques (e.g. stopping gradients from the action expert into the pretrained backbone in ways that preserve its representations) so that grafting a continuous expert no longer erodes semantic generalization. The reported claim is open-world generalization to unseen homes/tasks from the same recipe. For this review the relevant point is methodological: discrete-text and continuous-flow pathways are complementary, not rivals — language-level planning wants tokens, motor control wants flows.

**SmolVLA** (Shukor et al., 2025) is the compact, open evidence that the $\pi_0$ pattern scales *down*: a small VLM backbone plus a compact flow-matching Transformer action expert generating chunks, trained on community (LeRobot) data, with an asynchronous inference stack that decouples chunk prediction from chunk execution to sustain higher effective control rates. Its lesson is systems-level: once the head is a few-step flow, latency engineering (async execution, chunk overlap) matters as much as the ODE solver.

**Diffusion Transformer (DiT)** (Peebles & Xie, ICCV 2023) is the architectural ancestor shared by the Transformer variants above. DiT replaces U-Net backbones with Transformers using adaptive layer norm conditioned on timestep/class, and shows diffusion quality scales predictably with model size. For robotics its contribution is a conditioning pattern — inject $t$ (and $c$) via AdaLN/FiLM into every block rather than concatenating at the input — adopted by Octo-style diffusion heads, $\pi_0$'s action expert, and this repository's per-token time embeddings. The U-Net (Diffusion Policy) vs. Transformer (DiT/Octo/$\pi_0$) choice is secondary to the sampler; Transformers win when conditioning is heterogeneous (images + language + proprioception as tokens), U-Nets when the chunk is a short smooth time series.

## 3.7 One-step and few-step successors

Iterative sampling is the tax every diffusion/flow policy pays $(N$ network evaluations per chunk). Three responses are real and in use:

- **Consistency Policy** (Prasad et al., RSS 2024): distill a trained Diffusion Policy teacher into a *consistency model* $f_\theta(x_k,k,c)$ constrained to map any point on a probability-flow trajectory to its endpoint $x_0$. Inference is one evaluation (single-step) or a few re-noising/refinement steps, trading accuracy for latency at test time without retraining. This is rectified-flow "reflow" logic applied to diffusion teachers. Limit: distillation inherits teacher errors and needs the teacher first; single-step samples are measurably less faithful on highly multimodal data.
- **Few-step flow integration + chunk amortization** ($\pi_0$, SmolVLA, this repo): straight OT-CFM paths make 4–10 Euler steps adequate where diffusion needed tens, and executing $h$ steps per sampled chunk amortizes that cost by $h$. Asymptotic control rate is then about the *ratio* of execution horizon to integration steps, not raw sampler speed.
- **Asynchronous / real-time chunking** (SmolVLA's inference stack and related systems work): predict the next chunk while executing the current one, blending at the boundary. This hides latency rather than removing it and trades reactivity for smoothness — acceptable for manipulation, dangerous for contact transients.

No verified successor removes the fundamental trade: fewer evaluations $\Rightarrow$ less faithful transport of a multimodal distribution. Consistency/distillation move the cost to training; chunking moves it to reactivity.

## 3.8 Generative policies inside online RL, and this repository

Imitation-trained generative policies cannot improve beyond demonstrations, explore, or assign credit. Two bridges exist. (a) *Diffusion/flow as the actor in offline or guided RL*: sample chunks from the generative prior and reweight/guide by a learned $Q$ or reward model (Diffuser-style guidance; diffusion-QL-type methods). (b) *Flow Policy Optimization* (McAllister et al., ICLR 2026): formulate PPO-style trust-region updates for a flow actor *without explicit likelihoods*. The trick: the CFM loss difference between new and behavior policies on the same $(t,\epsilon)$ draw serves as a pseudo-log-ratio,

$$r_\theta \;\approx\; \exp\!\big(\mathcal L_{\text{CFM}}^{\text{old}}-\mathcal L_{\text{CFM}}^{\text{new}}\big),$$

clipped in the PPO/SPO/ASPO manner with advantages from a chunk critic. FPO's claim is that this surrogate retains PPO's stability while the actor gains expressiveness (multimodal, chunk-level actions) that a Gaussian cannot represent.

**Grounding in this repo.** `src/flow_policy_optimization/` implements exactly that pattern for low-dimensional state-based control: `objective.py` forms $x_t=\mathrm{lerp}(\epsilon,a,t)$ over Monte-Carlo $(t,\epsilon)$ draws, regresses a velocity head onto $a-\epsilon$ (per-token CFM loss, optional Huber), builds the ratio $\exp(\mathrm{clamp}(\mathcal L_{\text{old}}-\mathcal L_{\text{new}}))$ with a straight-through cap, and applies PPO/SPO/ASPO trust-region surrogates with chunk-GAE advantages; `policy.py` samples by explicit Euler integration of the velocity field over a configurable step grid, rescales by `actor_scale`, clamps to $[-1,1]$, executes a short open-loop prefix (default 4 steps per README), and unscales into environment bounds; `networks.py` provides a causal-mask observation encoder (last-token readout), a flat-MLP `FlowMLP` velocity head with sinusoidal per-token-time embeddings and zero-initialized output, and a cross-attention TD-MPC2-style chunk critic. The README's honest benchmark is instructive for the whole field: on Hopper-v5 this flow-PG trails its own Gaussian PPO baseline from scratch, consistent with reported post-release diagnoses of flow-PG instability ("double drift" between behavior and update flows). Expressiveness is not free in online RL — the surrogate ratio is a biased likelihood proxy, integration multiplies actor cost per environment step, and chunked open-loop execution fights the per-step feedback RL assumes. This repo is therefore best read as a careful instrument for studying *when* generative actors beat Gaussians in RL, not as evidence that they always do.

## 3.9 Comparison

| Family (representative) | Distribution over chunks | Inference per chunk | Multimodality | Precision / control rate | RL compatibility | Main failure mode |
|---|---|---|---|---|---|---|
| Gaussian head (PPO/BC default) | $\mathcal N(\mu_\theta,\Sigma_\theta)$ per step | 1 eval, per step | No (mean averaging) | High rate, smooth | Native (exact log-prob) | Invalid mean between modes; mode switching |
| ACT / CVAE chunk | Diagonal-Gaussian latent + decoder | 1 decode per chunk | Weak (commits to one mode) | Good (chunk + ensembling) | Awkward (latent unobserved at test time) | Averaging conflicting demos |
| Diffusion Policy (Chi 2023) | Denoising chain over $p(A\mid O)$ | $K\sim10$–$100$ evals | Strong, temporally coherent | Rate $\propto h/K$; receding horizon | No exact likelihood; guidance needed | Latency; mode flips between replans |
| DP3 (Ze 2024) | Same, conditioned on point clouds | $K$ evals | Strong | As DP + depth sensing | As DP | Sensor/calibration dependence |
| Autoregressive VLA (RT-2, OpenVLA) | Token sequence, cross-entropy | $H d_a$ serial decodes (KV-cached) | Per-token; can mix modes across dims | Quantization-capped; low Hz per chunk | Token log-probs usable; costly | Precision ceiling; serial latency |
| Flow VLA (Octo* / $\pi_0$ / $\pi_{0.5}$ / SmolVLA) | CFM velocity field, ODE | $\sim$4–10 evals | Strong, coherent chunks | High, dexterous; async possible | Surrogate ratios (FPO) | Co-training can erode VLM knowledge; ODE cost |
| Consistency Policy (Prasad 2024) | Distilled one-step map | 1–few evals | Inherited from teacher | Highest rate | As teacher | Distillation error; needs teacher |
| Flow PG in RL (FPO, this repo) | CFM actor + PPO-style surrogate | $N$ Euler evals per rollout chunk | Strong in principle | Amortized by open-loop prefix | Designed for it (biased ratio) | Surrogate bias; instability vs. Gaussian PPO |

*Octo uses a diffusion (not flow) head on a Transformer backbone; grouped here as the generalist-backbone + generative-head pattern.

Reading the table column-wise explains the field's trajectory: multimodality forced coverage of the chunk distribution (diffusion $\rightarrow$ flow $\rightarrow$ distilled one-step); precision and rate then forced continuous heads over tokens for the motor pathway while keeping tokens for language; and RL compatibility remains the open column — only Autoregressive VLAs (exact token log-probs) and FPO-style surrogates (biased but usable) operate there natively.

## 3.10 Open problems specific to generative policies

1. **Likelihoods for control.** Diffusion/flow policies have no cheap exact $\log\pi_\theta(A\mid o)$, blocking principled importance weighting, entropy bonuses, and off-policy correction. FPO's CFM-difference ratio is a surrogate with known bias; unbiased, low-variance estimators (or tractable-flow actors) are missing.
2. **Latency vs. reactivity.** Every amortization (chunking, async inference, ensembling) trades feedback bandwidth for sampler cost. There is no theory relating chunk horizon, integration steps, and closed-loop stability/contact success.
3. **Mode commitment across replans.** Receding-horizon resampling can flip modes mid-task. Warm-starting, latent persistence, or plan-level (hierarchical) commitment mechanisms are heuristic.
4. **Guidance without distortion.** Steering generative policies with $Q$/cost models (Diffuser-style) risks leaving the data manifold; constrained guidance that preserves multimodality while enforcing safety is unsolved.
5. **Token vs. flow division of labor.** $\pi_{0.5}$'s hybrid is empirical. When should reasoning be discrete and action continuous, and how should gradients flow between them without knowledge erosion, lacks a principled answer.
6. **Evaluation.** Success-rate benchmarks rarely report sampler steps, wall-clock latency, or mode-coverage/diversity of sampled chunks, making "generative vs. Gaussian" comparisons confound policy class with compute.

## Slice references

- Ho, J., Jain, A., & Abbeel, P. (2020). Denoising Diffusion Probabilistic Models. *NeurIPS 2020*. arXiv:2005.11401.
- Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., & Poole, B. (2021). Score-Based Generative Modeling through Stochastic Differential Equations. *ICLR 2021*. arXiv:2011.13456.
- Song, J., Meng, C., & Ermon, S. (2021). Denoising Diffusion Implicit Models. *ICLR 2021*. arXiv:2010.02502.
- Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2023). Flow Matching for Generative Modeling. *ICLR 2023*. arXiv:2210.02747.
- Liu, X., Gong, C., & Liu, Q. (2023). Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow. *ICLR 2023*. arXiv:2209.03003.
- Peebles, W., & Xie, S. (2023). Scalable Diffusion Models with Transformers. *ICCV 2023*. arXiv:2212.09748.
- Janner, M., Du, Y., Tenenbaum, J. B., & Levine, S. (2022). Planning with Diffusion for Flexible Behavior Synthesis. *NeurIPS 2022*. arXiv:2205.09991.
- Chi, C., Feng, S., Du, Y., et al. (2023). Diffusion Policy: Visuomotor Policy Learning via Action Diffusion. *RSS 2023*. arXiv:2303.04137.
- Zhao, T. Z., Kumar, V., Levine, S., & Finn, C. (2023). Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT/ALOHA). arXiv:2304.13705.
- Brohan, A., et al. (2023). RT-1: Robotics Transformer for Real-World Control at Scale. *RSS 2023*. arXiv:2212.06817.
- Brohan, A., et al. (2023). RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control. *CoRL 2023*. arXiv:2307.15818.
- O'Neill, A., et al. (2024). Open X-Embodiment: Robotic Learning Datasets and RT-X Models. arXiv:2310.08864.
- Ze, Y., Zhang, G., Zhang, K., Hu, C., Wang, M., & Xu, H. (2024). 3D Diffusion Policy: Generalizable Visuomotor Policy Learning via Simple 3D Representations. *RSS 2024*. arXiv:2403.03954.
- Ghosh, D., et al. / Octo Model Team (2024). Octo: An Open-Source Generalist Robot Policy. *RSS 2024*. arXiv:2405.12213.
- Kim, M. J., et al. (2024). OpenVLA: An Open-Source Vision-Language-Action Model. arXiv:2406.09246.
- Prasad, A., et al. (2024). Consistency Policy: Accelerated Visuomotor Policies via Consistency Distillation. *RSS 2024*. arXiv:2405.07503.
- Black, K., et al. (2024). $\pi_0$: A Vision-Language-Action Flow Model for General Robot Control. Physical Intelligence. arXiv:2410.24164.
- Physical Intelligence (2025). $\pi_{0.5}$: a Vision-Language-Action Model with Open-World Generalization. arXiv:2504.16054.
- Shukor, M., et al. (2025). SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics. arXiv:2506.01844.
- McAllister, D., Ge, S., Yi, B., et al. (2026). Flow Matching Policy Gradients (Flow Policy Optimization). *ICLR 2026*. arXiv:2507.21053.

## Handoff notes

- **Dependencies:** This slice supplies the sampler/head taxonomy presupposed by the Taxonomy and Methodological-comparison slices; the Benchmarks/Scaling slice should use §3.9's inference-cost column (not success rates alone) when comparing diffusion vs. flow vs. autoregressive VLAs, and the History slice should date the Gaussian $\rightarrow$ chunk $\rightarrow$ diffusion $\rightarrow$ flow $\rightarrow$ hybrid-VLA progression from §3.2–3.6.
- **Math slice dependency:** DDPM/score-SDE/CFM derivations here are stated at policy level; the Foundations slice should supply the CNF change-of-variables and marginal-vs-conditional velocity proofs behind $\mathcal L_{\text{CFM}}$.
- **Candidate reading-list entries (prerequisite rank):** (1) Chi et al. 2023 Diffusion Policy — rank 1, no prerequisites beyond BC; (2) Lipman et al. 2023 Flow Matching + Liu et al. 2023 Rectified Flow — rank 2, after basic diffusion; (3) Zhao et al. 2023 ACT — rank 1 (parallel with Diffusion Policy); (4) Brohan et al. 2023 RT-2 — rank 2, after RT-1; (5) Black et al. 2024 $\pi_0$ — rank 3, after Flow Matching and RT-2; (6) Ze et al. 2024 DP3 and Prasad et al. 2024 Consistency Policy — rank 3, after Diffusion Policy; (7) Ghosh et al. 2024 Octo + Kim et al. 2024 OpenVLA — rank 3, open generalist baselines; (8) Physical Intelligence 2025 $\pi_{0.5}$ + Shukor et al. 2025 SmolVLA — rank 4, frontier systems; (9) McAllister et al. 2026 FPO — rank 4, after PPO and CFM, connects directly to this repo.
- **Local relevance:** `src/flow_policy_optimization/{policy,objective,networks}.py` is a concrete OT-CFM actor (lerp path, Euler sampling, flat-MLP velocity head, chunk execution) with an FPO-style surrogate ratio — use §3.8 to cite it as the RL instance of the $\pi_0$-pattern, with the caveat (README benchmark) that it currently trails Gaussian PPO on Hopper-v5.
