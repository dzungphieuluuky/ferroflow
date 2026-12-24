# Train with Burn and deploy through FerroFlow

Enable one or more backends in `gen-burn`. Burn 0.22 uses `Tensor<D>` and chooses the backend dynamically from the tensor's `Device`. The default workspace compiles this crate with no dependencies.

| Feature | Device | Use |
|---|---|---|
| `cpu` | `Device::flex()` | Portable CPU training and inference |
| `cubecl-cpu` | `Device::cpu()` | CubeCL CPU with the Tracel LLVM bundle |
| `wgpu` | `Device::wgpu(DeviceKind::DefaultDevice)` | Cross-vendor GPU (AMD Radeon, NVIDIA, Metal, DX12) |
| `vulkan` | `Device::vulkan(DeviceKind::DefaultDevice)` | Direct Vulkan backend (AMD Radeon, NVIDIA, Intel) |
| `rocm` | `Device::rocm(0)` | Native AMD ROCm/HIP backend |
| `cuda` | `Device::cuda(0)` | Native NVIDIA CUDA backend |
| `metal` | `Device::metal(DeviceKind::DefaultDevice)` | Native Apple Metal backend |
| `autotune` | Combine with a GPU feature | Let Burn benchmark kernel choices at runtime |

## First run

From the repository root:

```bash
cargo test --locked -p gen-burn --features cpu
cargo run --locked -p gen-burn --features cpu --example burn_lab -- cpu bench /tmp/policy.ffif
```

For a GPU, replace the feature and first argument with `wgpu` or `cuda`. The `integrated` argument selects WGPU integrated adapter zero. The [example](examples/burn_lab.rs) exercises fixed-noise sampling, masked objectives, gradient comparisons, continuous batching, Adam updates and trained export. Omitting `bench` runs only the numerical fixtures and sampler check.

## Training a conditional flow

This function accepts real observations, actions, times and initial noise. Reuse the model and optimizer between updates as in the example. Create inputs on the same autodiff device, for example `Device::flex().autodiff()`.

```rust
use gen_burn::{burn::prelude::*, compute_target_velocity, flow_matching_loss,
               interpolate_path, FlowMlp, VelocityField};

fn objective(model: &FlowMlp, obs: &Tensor<2>, actions: Tensor<3>,
             noise: Tensor<3>, times: Tensor<1>, valid: Tensor<2, Bool>) -> Tensor<1> {
    let x = interpolate_path(noise.clone(), actions.clone(), times.clone());
    let target = compute_target_velocity(noise, actions);
    let prediction = model.velocity(x, times, obs);
    flow_matching_loss(prediction, target, Some(valid), None)
}
```

Import a seeded model or existing weights with `FlowMlp::from_ffif(&policy, &device)?.train()`. Call `loss.backward()` once per forward graph and use Burn's `GradientsParams` and optimizer. The example starts with seed 42. FFIF v2 records FP32 inference parameters and optional observation statistics. `BurnPpoBackend` reads and writes portable FFCK v5 policy snapshots with activation, LayerNorm and normalization state. Loading a snapshot starts fresh Burn Adam moments. For resumable training, save optimizer state, data position, masks, configuration and RNG state separately.

## Tensor and gradient contracts

- All action tensors use FP32 [B,H,D]. Observations are [B,O]. Times, cumulative alphas, loss weights, advantages, Q values and scalar log densities are [B]. Use one device throughout. Shape checks run on host metadata. Validate value domains before constructing batches to avoid synchronizing the accelerator on every call.
- The straight path is (1−t)z + tx with velocity x−z. `linear_combination` also takes custom coefficients or their derivatives. VP diffusion uses a = √ᾱ, b = √(1−ᾱ), state ax+bz, velocity az−bx and score −z/b. Use 0 < ᾱ < 1 for all conversions. The VP velocity differs from the straight flow velocity.
- A boolean [B,H] mask selects whole action steps. Losses zero masked differences before squaring and detach targets. Divide the weighted sum by the valid scalar count. Provide finite nonnegative weights and at least one valid step, per row for `per_example_loss`. Empty means yield NaN. Use finite padding for network inputs even when target padding is masked.
- For FPO, reuse identical noise and times across policies. Pass the matched per-example losses to `compute_flow_surrogate_ratio` then `ppo_clip_loss`. The surrogate is exp(old loss − new loss). For PPO with stochastic transitions, `transition_log_prob` sums diagonal Gaussian terms over valid elements with positive [B,H,D] standard deviations. `path_log_prob` adds [B,K] terms to the initial log density. Compare matching paths with `compute_importance_ratio`. This API makes no marginal likelihood claim. Old policy terms and advantages are detached.
- `fql_actor_loss` minimizes weighted teacher MSE minus mean Q. Freeze critic parameters while retaining the gradient through its input actions. `advantage_weighted_loss` uses capped exponential weights with detached advantages.
- Elementwise transformations and reductions take O(BHD), path summation O(BK). Euler uses K field evaluations. Autodiff retains intermediate activations across the trajectory. For inference call `valid()` and supply ordinary device tensors.

## Rollout collection

`GenerativePolicy`, `VelocityField` and `StochasticTransition` expose independent capabilities. A black-box sampler can implement only `sample_from_noise`. The differentiable Euler solver accepts any velocity field. The FFIF adapter flattens H × D and concatenates eight sinusoidal features and the observation.

For mixed K, pass `model.runner(batch)?` to the [continuous scheduler](../ferroflow-runtime/README.md). This freezes a snapshot on the model's Burn device. For dependency-free CPU serving, call `model.valid().to_ffif()` and load the `FFIF` policy in `ferroflow-runtime`. Never change the model of an in-flight request.

See [PE-31 measurements and reproduction](../../docs/burn-training.md).

## Repeated flow inference

Use `FlowMlp` for both differentiable training and fixed-step deployment.
For changing clocks or gradients, call `sample_from_noise`. For repeated
inference with fixed batch and step counts, freeze a snapshot once.

```rust
let sampler = model.prepare_euler(batch, steps)?;
let actions = sampler.sample(&observations, noise);
```

Keep inputs on the snapshot device. The sampler caches eight FP32 time
features per row per step. Refresh it after updating the weights or changing
the device, batch size or step count. Export `model.to_ffif()` to serve
through the standalone runtime without linking Burn.

### W4 parity diagnostic

```sh
cargo run --release --locked -p gen-burn --features cpu --example burn_lab -- cpu w4
cargo run --locked -p gen-burn --features cubecl-cpu --example burn_lab -- cubecl-cpu w4
cargo run --locked -p gen-burn --features wgpu --example burn_lab -- integrated w4
cargo run --locked -p gen-burn --features cuda --example burn_lab -- cuda w4
```

The first CubeCL CPU build may download LLVM. Each command runs one device
and compares its direct and prepared Burn paths with the portable CPU
runtime using the same deterministic FFIF policy and external noise.
The optional argument after `w4` saves the native output as little-endian FP32.
Request 0 is the first call for each path. CSV times include host inputs
through output readback and exclude weight import and schedule preparation.
These six requests per path are a correctness smoke test. Use separate
paired release runs before making performance decisions.
