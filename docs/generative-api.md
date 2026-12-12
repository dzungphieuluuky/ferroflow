# Generative policies for robotics

This CPU research API works from a checkout. The Rust crates use path dependencies and the standard library. The simulator and Python are optional. Start with [a complete replanning loop](../crates/gen-reference/examples/replan.rs) or [the training example](../crates/gen-reference/examples/learning.rs).

## First experiment

Run from the repository root.

```bash
cargo run --release -p gen-reference --example replan
cargo run --release -p gen-reference --example learning > learning.csv
cargo doc -p gen-reference --open
```

For a separate Rust project, add local dependencies on `crates/gen-core`, `crates/gen-samplers`, `crates/gen-reference` and `rust` (package `ferroflow`). This example compares solvers with the same weights, conditions and noise.

```rust
use ferroflow::{env, gen_policy::FlowPolicy};
use gen_core::{Inference, Shape, Rng, sample_noise};
use gen_reference::flow::{Flow, Workspace};
use gen_samplers::{Method, SamplingConfig};

fn main() -> gen_core::Result<()> {
    let model = FlowPolicy::new(&mut env::Rng::new(42), 64, 256, 64);
    let policy = Flow(&model);
    let mut scratch = Workspace::for_method(&model, 8, Method::Rk4);
    let mut z = [0.0; 2048];
    sample_noise(&mut Rng::new(5), &mut z, Rng::normal);
    let mut output = [0.0; 2048];
    for method in [Method::Euler, Method::Heun, Method::Rk4,
                   Method::Adaptive { atol: 1e-4, rtol: 1e-3 }] {
        let cfg = SamplingConfig { max_nfe: 128, ..SamplingConfig::unit(method, 8) };
        let d = policy.sample_into(&[0.; 512], Shape(8, 16, 16), &z, &cfg,
                                   &mut output, &mut scratch)?;
        println!("{method:?} {d:?}");
    }
    Ok(())
}
```

### Contracts

- [gen-core](../crates/gen-core/src/lib.rs) uses contiguous FP32 row-major tensors. `Shape(B,H,A)` indexes scalar `(b*H+h)*A+a`. The adapters take observations `[B,O]`, actions and initial noise `[B,H,A]`. Pass a **valid** mask `[B,H]` to sequence reductions. A controller chunk represents one batch row. No implicit rescaling, units, clipping or padding.
- Implement `GenerativePolicy` for a sampling-only model. Implement `Inference` for caller-owned output and reusable scratch, `VelocityField` for an ODE, `StochasticTransition` for diagonal Gaussian statistics or `DifferentiablePolicy` for latent gradients. A closure can capture the condition. The CPU solvers share one scalar clock across the batch. Evaluate examples independently when times differ.
- [Flow](../crates/gen-reference/src/flow.rs) exposes traced sampling and the Euler adjoint. For upstream gradient g, every reverse update is `g <- g + h J_v^T g`. This recomputes caches on a private model copy. It never updates the original network. Other solvers return `Unsupported` for this gradient. The training path uses manual derivatives. Arbitrary Python models do not acquire gradients through the Rust boundary.
- [Diffusion](../crates/gen-reference/src/diffusion.rs) takes the existing epsilon network. Pass eta as the config and independent Gaussian innovations in execution order `[K,B,H,A]` for eta > 0. The deterministic last step ignores its innovation. Eta zero accepts an empty slice. The original trainer uses a different reverse variance. Do not combine likelihoods from different schedules.
- Store the actual observations, noise, innovations, weights, dtype and schedule for exact replay. The helper RNG uses SplitMix64 and Box–Muller with a cached second draw. A seed alone need not yield matching normals across frameworks. SIMD, FMA and math libraries can change last bits. Discard output on error. In-place solvers can leave a partial trajectory.

## Python

For differentiable tensor operations and PyTorch training, see the [PyTorch frontend](pytorch.md). The instructions below install the separate native CPU package.

Install from the repository root in a virtual environment with a Rust toolchain. Omit `[datasets]` if only inference is needed.

```bash
python -m pip install './bindings/python[datasets]'
python bindings/python/test_smoke.py
```

```python
import numpy as np
import ferroflow_lab as ff

model = ff.FlowRuntime(obs_dim=64, chunk_dim=256, width=64, batch=8, seed=42)
obs = np.zeros((8, 64), np.float32)
z = np.random.default_rng(7).standard_normal((8, 16, 16), dtype=np.float32)
actions, info = ff.sample_from_noise(model, obs, z, steps=8, trace=True)
out = np.empty_like(z)
stats = model.sample_into(obs, z, out, method="heun", steps=4, max_nfe=8)
np.savez("replay.npz", obs=obs, z=z, times=info["times"], states=info["states"])
```

The constructor creates a random SiLU MLP. Load each trained layer with `model.set_layer(index, weight, bias)` for indices 0–2, FP32 weights `[out,in]` and biases `[out]`. The input is action, eight [time features](../rust/src/gen_policy.rs) and observation in that order. Use `model.noise_vjp(obs, z, steps, upstream, grad)` for Euler. The wheel also exports `ppo_clip_loss`, `compute_action_jerk` and `compute_mmd`.

[The Python adapter](../bindings/python/python/ferroflow_lab/__init__.py) borrows contiguous FP32 CPU tensors using [NumPy DLPack](https://numpy.org/doc/stable/reference/generated/numpy.from_dlpack.html). The array retains the managed capsule. Keep inputs immutable throughout inference and supply disjoint writable NumPy output. Use a detached CPU tensor for PyTorch. GPU capsules are rejected. No CUDA stream transfer is implemented. `openpi_sample(policy, observation, noise)` forwards directly to an [OpenPI](https://github.com/Physical-Intelligence/openpi) style `infer(observation, noise=...)` method and extracts actions. Noise shape and preprocessing belong to that policy. A custom wrapper can supply the same signature. No pretrained weights are bundled.

| Reader | Required inputs | Episode boundaries |
|---|---|---|
| `lerobot(root)` | Ordered [LeRobot](https://huggingface.co/docs/lerobot/en/api/datasets) data shards with `episode_index`, `timestamp`, `observation.state`, `action` | Carries the last episode across Parquet files |
| `robomimic(path, observation_keys, hz)` | [robomimic HDF5](https://robomimic.github.io/docs/datasets/overview.html) groups `data/demo_N/obs` and `actions` | Each demo, concatenated features in key order |
| `offline_episodes(dataset, hz)` | Aligned observations, actions, terminals and optional timeouts | Split on either flag, retain final partial episode |

Readers yield low-dimensional FP32 data and monotone `timestamp_s` in seconds. Convert to integer nanoseconds before Rust windowing. Supply the recording rate for files without clocks. Video, camera calibration and robot-specific normalization are outside the readers.

## Mathematical reference

Here N is the number of scalar coordinates, D the features per example, K the number of steps and F the cost of one model call. Unless stated otherwise, coordinate kernels take O(N) time with caller-owned output. Inputs are detached except for explicitly returned derivatives.

### Paths, predictions and loss

[gen-objectives](../crates/gen-objectives/src/lib.rs) follows [flow matching](https://arxiv.org/abs/2210.02747), [DDPM](https://arxiv.org/abs/2006.11239), [score models](https://arxiv.org/abs/2011.13456) and [consistency models](https://arxiv.org/abs/2303.01469).

| API | Equation and behavior |
|---|---|
| `sample_timesteps`, `sample_noise` | Uniform, beta via independent gamma draws, sigmoid of a normal, or bin masses p with uniform-target weight 1/(bins × pᵢ). The direct bin implementation scans the bins. Precompute `ImportanceSampler` for O(log bins) draws. A custom noise callback receives the seeded RNG. |
| `interpolate_path`, `add_noise`, `compute_target_velocity` | x = a(t) clean + b(t) z and u = a′ clean + b′ z. Linear flow runs noise to data with a=t, b=1−t. Forward diffusion usually uses a=√ᾱ, b=√(1−ᾱ). |
| `compute_snr` | a²/b². At b=0 it can be infinite. Choose explicit interior times or finite weights. |
| `predict_x0`, `convert_prediction` | Invert the two rows (a,b) and prediction coefficients (c,d) using determinant ad−bc. Clean (1,0), noise (0,1), conditional score (0,−1/b), diffusion V (−b,a), flow velocity (a′,b′). Singular inversions fail. |
| `masked_reduce` | Mean over valid scalars, equal row width. All-padding inputs fail. Invalid rows may contain NaNs. |
| `flow_matching_loss`, `diffusion_loss`, `consistency_loss`, `distillation_loss` | Supply u, a matching prediction target, a detached adjacent-level prediction, or a teacher as target. Weighted MSE w Σvalid (prediction−target)² / n. Gradient 2w(prediction−target)/n, zero on padding. Call per sample for distinct weights. |
| `advantage_weighted_loss`, `polyak_update` | Weight min(cap, exp(A/T)) with a detached advantage. Target interpolation (1−τ)target + τ source. |

Use `Registry.paths.insert(name, schedule)` and `Registry.weights.insert(name, fn_ptr)` for scalar schedules and loss weights. Store a boxed custom `ConditionalPath` under `conditional` for nonlinear paths and a boxed `TimeSampler` under `times` for proposals. Resolve once outside the training loop. The [tests](../crates/gen-reference/tests/math.rs) show registrations.

### Integration

[gen-samplers](../crates/gen-samplers/src/lib.rs) uses [DDIM](https://arxiv.org/abs/2010.02502), [DDPM](https://arxiv.org/abs/2006.11239), classical [Runge–Kutta methods](https://doi.org/10.1007/978-3-540-78862-1) and [Euler–Maruyama](https://doi.org/10.1137/S0036144500378302). Each solve costs O(NFE × (F+N)), with O(N) scratch. Tracing retains O(KN) values. Diagnostics count numeric buffer capacity in bytes, excluding model parameters, caller buffers, allocator overhead and process RSS. Elapsed time is wall time. Fixed solvers leave error absent.

| Routine | Rule |
|---|---|
| `ddim_step`, `ddpm_step` | Current cumulative alpha a, cleaner destination p > a. σ² = η²(1−p)(1−a/p)/(1−a). Return √p x₀ + √(1−p−σ²) ε + σz. Fixed-small DDPM uses η=1. |
| `euler_step`, `heun_step`, `rk4_step`, `solve_ode` | Euler uses h k₁, Heun averages initial and predicted endpoint slopes, RK4 uses h(k₁+2k₂+2k₃+k₄)/6 with two midpoint evaluations. Costs 1, 2, 4 field calls per step. |
| `adaptive_solve` | Embedded Euler–Heun. Accept when RMS of local differences divided by atol+rtol max(absolute old, absolute new) is ≤1. Rejections count toward NFE. Report maximum accepted unscaled RMS estimate. |
| `euler_maruyama_step`, `solve_sde` | Add drift × h + g(t) √abs(h) z for isotropic additive diffusion. Supply independent standard normals `[K,N]` and the drift for the desired direction. |
| `sample_with_trace`, `resume_sampling`, `sample_with_budget` | Store the initial and accepted states and times. Resume deterministic integration from an index using a remaining grid. Adaptive restart resets step-size history. Budgeted fixed solves reduce step count to fit. Adaptive solves can return `Budget` before completion. |

### Reinforcement learning

[RL helpers](../crates/gen-objectives/src/rl.rs) use distinct Rust types for conditional transition, joint path and marginal action log densities. Only compare densities with the same support, variables, units, conditioning and base measure. Types cannot verify those assumptions for you.

- `transition_log_prob` sums −½((x−μ)/σ)²−log σ−½log(2π) for positive diagonal standard deviations. Deterministic endpoints have no such density. `path_log_prob` adds the initial log density and transition terms in O(K). `estimate_marginal_log_prob` computes log-mean-exp of conditional densities for **one fixed endpoint** given independent latent draws. This estimates a mixture likelihood. Its logarithm has finite-sample bias. A sampled chain's joint log density cannot replace it.
- `estimate_entropy` uses Σ log(σ√(2πe)) or the mean negative sampled log density. `estimate_kl` averages log p−log q on paired p draws. These estimates take linear time and a sampled KL may be negative.
- [DPPO](https://arxiv.org/abs/2409.00588) uses stochastic denoising transitions. `compute_importance_ratio` exponentiates new minus old log density. `compute_denoising_advantage` assigns γᵈ A at distance d from the final transition. [FPO](https://arxiv.org/abs/2507.21053) uses `compute_flow_surrogate_ratio` = exp(old loss−new loss) with shared action, time and noise. This is a surrogate. `ppo_clip_loss` returns −min(rA,clip(r,1−ε,1+ε)A) and its log-ratio derivative. Negate that derivative for new flow loss. See [PPO](https://arxiv.org/abs/1707.06347).
- `compute_chunk_returns` adds discounted executed rewards and γᵏ bootstrap. [GAE](https://arxiv.org/abs/1506.02438) uses δ = discounted reward + γᵏ V(next) − V(now), and `compute_chunk_gae` adds (γλ)ᵏ A(next). Termination removes bootstrap. Truncation retains final-state bootstrap. Either ends recursion. k counts executed ticks. Runtime is linear in rewards or chunks.
- [FQL](https://seohong.me/projects/fql/) combines a one-step actor's detached-teacher MSE with −Q. `compute_q_guidance` asks the critic callback for Q and ∂Q/∂action. Ascend the latter and descend the MSE. [DSRL](https://arxiv.org/abs/2506.15799) can train a latent policy with score gradients while the generator stays frozen.

### Guidance, control and data

[gen-guidance](../crates/gen-guidance/src/lib.rs) accepts explicit noise. `freeze_policy` exposes a shared sampling interface. `optimize_noise` takes gradient ascent steps z ← z + η∇J and reevaluates the final objective. Compose the action gradient with `noise_vjp` for a differentiable generator. `apply_guidance` and `residual_action` add scaled directions, `energy_guidance` subtracts the energy gradient, [classifier-free guidance](https://arxiv.org/abs/2207.12598) uses u + s(c−u). `inpaint_actions` overwrites true mask rows and `condition_on_prefix` copies a fixed prefix. During denoising supply known values at the current noise level. `sample_candidates` reuses scratch across candidates. Ranking M candidates costs O(M log M) plus evaluation, best-of-N selection O(M).

[gen-control](../crates/gen-control/src/lib.rs) applies [action chunking and temporal ensembling](https://arxiv.org/abs/2304.13705). All starts are integer ticks on one clock. Windows are half-open. `chunk_actions` yields borrowed strided windows. `pad_action_chunk` zero fills invalid tails and `slice_execution_horizon` stops at the first invalid row. `align_chunks` computes offsets and intersection in O(1). `temporal_ensemble` normalizes exp(−decay × age) relative to the newest covering prediction. `merge_action_chunks` costs O(H × chunks × A). Missing ticks return false. `warm_start_chunk` copies available predictions and preserves tail noise. `compute_overlap_mask` marks valid ticks before the exclusive commit boundary. `compute_prefix_weights` holds committed ticks at one then linearly decays through the overlap toward zero.

`replan_chunk` samples with a new condition. `async_replan` runs a persistent single-flight worker. Poll once per controller tick and carry start ticks in requests and replies. Drop stale results and provide an application-specific fallback for exhausted buffers. `simulate_inference_delay` adds discrete uniform jitter with saturating tick arithmetic. `compute_action_jerk` reports RMS third position difference divided by Δt³. Use consistent units and equally spaced positions. This library provides no hard real-time scheduling guarantees.

[gen-data](../crates/gen-data/src/lib.rs) samples episode-contained windows by reservoir sampling in O(T), including the current observation and action. Normalization is (x−center)/scale, with positive scales. Denormalization reverses it. [Goal relabeling](https://arxiv.org/abs/1707.01495) selects an achieved goal from the current or future rows in that episode. Recompute rewards for the new goal. Mixed replay samples with replacement using an offline Bernoulli probability per output row.

[Geometry](../crates/gen-data/src/geometry.rs) uses FP64 active right-handed rotations, row-major matrices acting on column vectors, metres, radians and scalar-first quaternions. `absolute_to_delta` computes base⁻¹ target in body coordinates or target base⁻¹ in world coordinates. `delta_to_absolute` multiplies on the corresponding side. `convert_action_space` validates both rigid poses. SO(3) exp uses Rodrigues' formula. Log returns the principal vector with a separate near-π branch. SE(3) exp maps [ρ,ω] to (exp ω, J(ω)ρ) with the left Jacobian. Log uses its inverse. SLERP takes the shortest arc. [6D conversion](https://arxiv.org/abs/1812.07035) orthonormalizes the first two columns. All pose operations are constant size. See [Solà et al.](https://arxiv.org/abs/1812.01537) for conventions.

### Distillation and evaluation

[gen-distill](../crates/gen-distill/src/lib.rs) passes paired teacher targets and identical noise to the student callback. [Progressive distillation](https://arxiv.org/abs/2202.00512) halves steps with upward rounding until one. The callback trains and promotes each student. Score distillation here is supervised score MSE. Distribution matching uses Gaussian MMD² with the exact student derivative, O(n(n+m)D + m²D) time. For grids differing by a factor of two, Richardson error is RMS(fine−coarse)/(2ᵖ−1). Uncertainty is mean coordinate sample variance. Step selection counts crossed thresholds plus one, bounded by integer NFE/cost. Early exit requires minimum steps and finite error within tolerance. The quality/latency frontier sorts by latency and retains increasing quality in O(n log n).

[gen-eval](../crates/gen-eval/src/lib.rs) uses rows of flattened action chunks. [Gaussian MMD](https://jmlr.org/papers/v13/gretton12a.html) returns √(mean kXX + mean kYY − 2 mean kXY) including diagonal pairs. Energy distance uses √(2 mean dXY − mean dXX − mean dYY) with Euclidean d. Both cost O((n+m)²D). Diversity averages off-diagonal distances. Sensitivity divides action displacement by latent displacement. Synthetic modes are equal-weight spherical Gaussian mixtures. Coverage counts prototypes hit within a supplied radius and valid samples assigned to the nearest prototype. On recorded data these are measurable proxies dependent on your prototypes and units.

Sweep callbacks return the score for each perturbation, latency, horizon pair or NFE budget. Hold seeds and evaluation episodes fixed. Pareto selection maximizes quality and minimizes latency, bytes and joules by pairwise dominance in O(n²). Bootstrap intervals resample independent runs and report percentiles of means. Sample efficiency divides trapezoidal return area by interaction span. None of these metrics differentiates through the environment.

## CPU measurements

PE-21, EXP-019, base `7149a24b9c10492ca7cd4bb04b756bf2f7699ab6`. AMD Ryzen 7 PRO 7840U, Linux x86_64, Rust 1.100.1, single thread. The new [benchmark](../crates/gen-reference/examples/w4.rs) uses [W4 dimensions](../benchmarks/workloads/w4.toml), seed 42, eight examples, 64 observations, 16 ticks × 16 action coordinates, two width-64 SiLU layers and eight Euler steps. It compares eight calls to the unmodified `FlowPolicy::sample_chunk` against one batched `Flow::sample_into` with identical model, inputs and initial noise. It excludes RNG and model initialization. The historical xtask W4 uses a different velocity network and omits the horizon. Its scores are not comparable.

| Build | Reference median chunks/s | Batched median chunks/s | Paired median gain | Bootstrap 95% CI |
|---|---:|---:|---:|---:|
| Release | 31,809 | 55,395 | +73.8% | +72.7 to +76.3% |
| Release, target-cpu=native | 45,620 | 107,665 | +135.7% | +133.1 to +138.0% |

Each arm executes 32 batches per pair after warm-up, alternating order over 21 pairs. Percentile intervals use 10,000 resamples of paired gains. These describe within-run variation on one host. Maximum absolute action difference was 7.16e−7 versus a 1e−5 threshold. Scratch occupied 39,680 bytes, NFE 8, no trace. The opt-in CPU comparison passed the +15% throughput target. On x86_64 the eight-row SiLU path uses AVX/FMA when every layer output is divisible by eight. Other shapes and CPUs use the existing batched scratch kernel. There is no throughput claim for those configurations.

```bash
python3 scripts/research_smoke.py
RUSTFLAGS="-C target-cpu=native" python3 scripts/research_smoke.py
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
RUSTC_BOOTSTRAP=1 RUSTFLAGS="-Zsanitizer=address" cargo test --target x86_64-unknown-linux-gnu -p gen-reference --quiet
```

Local runs `research-1797065407751616346` and `research-1797065413025901441` under `artifacts/runs/` contain the compiler and hardware manifest, source hashes, seed sets, raw paired rates, action error and learning CSV. The latter includes all final scalar model parameters, so each row can reconstruct a `Model`. The script creates a fresh run per invocation. To roll back use the existing `FlowPolicy::sample_chunk` or the original training CLI. No existing default sampler or checkpoint format changed.

### Training health

[Six minimal references](../crates/gen-reference/src/lib.rs) train on a one-decision bandit with context c ∈ {−1,1} and reward −(action−c)². Each uses 2,000 updates for seeds 1–5 and 512 evaluation draws per checkpoint with seed 1000 + training seed. All 30 paired scores improved. The references exercise mathematical interfaces and do not reproduce paper-scale models or physical robot results.

| Reference | Median initial return | Median final return | Interface exercised |
|---|---:|---:|---|
| [Diffusion Policy](https://arxiv.org/abs/2303.04137) | −1.000 | ≈0 | Epsilon regression, two planned actions, one executed |
| Flow Matching BC | −1.000 | ≈0 | Conditional velocity regression, Euler |
| DPPO | −1.179 | −0.176 | Two Gaussian steps, joint ratio and discounted credit |
| FPO | −1.037 | −0.059 | Matched flow losses, surrogate clipping |
| FQL | −1.000 | −0.0036 | Quadratic terminal critic, flow teacher, one-step actor |
| DSRL | −0.919 | −0.0027 | Latent REINFORCE on a frozen toy DDIM generator |

DPPO here is a joint-ratio variant. FPO stops at t=0.8 to retain noise. FQL's teacher learns the suboptimal demonstration 0.7c. DSRL uses a synthetic fixed generator. Return magnitudes depend on these choices. These experiments cannot rank the original methods. Full robotics learning, live OpenPI checkpoint integration, GPU stream interoperability and CUDA performance remain unverified.
