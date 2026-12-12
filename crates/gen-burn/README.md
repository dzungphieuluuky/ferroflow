# Train with Burn and deploy through FerroFlow

Enable a backend in `gen-burn`. Burn 0.22 uses `Tensor<D>` and chooses the backend from the tensor's `Device`. The default workspace compiles this crate with no dependencies. The native Rust trainers, CPU inference and resident Vulkan execution remain available independently.

| Feature | Device | Use |
|---|---|---|
| `cpu` | `Device::flex()` | Portable CPU training and testing |
| `wgpu` | `Device::wgpu(DeviceKind::DefaultDevice)` | WGPU training or inference |
| `cuda` | `Device::cuda(0)` | NVIDIA backend, requires CUDA and the CubeCL LLVM toolchain |
| `autotune` | Combine with a GPU feature | Let Burn benchmark kernel choices at runtime |
| `resident` | Combine with `cpu` for the deployment test | Enable the native runtime's GPU feature |

## First run

From the repository root, use a Python environment with PyTorch for the independent reference check.

```bash
cargo test --locked -p gen-burn --features cpu
cargo run --locked -p gen-burn --features cpu --example burn_lab -- cpu bench /tmp/policy.ffif > /tmp/cpu.txt
python scripts/burn_parity.py cpu /tmp/cpu.txt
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

Import a seeded model or existing weights with `FlowMlp::from_ffif(&policy, &device)?.train()`. Call `loss.backward()` once per forward graph and use Burn's `GradientsParams` and optimizer. The example starts with seed 42. FFIF records FP32 inference parameters. For resumable training, save optimizer state, data position, masks, configuration and RNG state separately.

## Tensor and gradient contracts

- All action tensors use FP32 [B,H,D]. Observations are [B,O]. Times, cumulative alphas, loss weights, advantages, Q values and scalar log densities are [B]. Use one device throughout. Shape checks run on host metadata. Validate value domains before constructing batches to avoid synchronizing the accelerator on every call.
- The straight path is (1−t)z + tx with velocity x−z. `linear_combination` also takes custom coefficients or their derivatives. VP diffusion uses a = √ᾱ, b = √(1−ᾱ), state ax+bz, velocity az−bx and score −z/b. Use 0 < ᾱ < 1 for all conversions. The VP velocity differs from the straight flow velocity.
- A boolean [B,H] mask selects whole action steps. Losses zero masked differences before squaring and detach targets. Divide the weighted sum by the valid scalar count. Provide finite nonnegative weights and at least one valid step, per row for `per_example_loss`. Empty means yield NaN. Use finite padding for network inputs even when target padding is masked.
- For FPO, reuse identical noise and times across policies. Pass the matched per-example losses to `compute_flow_surrogate_ratio` then `ppo_clip_loss`. The surrogate is exp(old loss − new loss). For PPO with stochastic transitions, `transition_log_prob` sums diagonal Gaussian terms over valid elements with positive [B,H,D] standard deviations. `path_log_prob` adds [B,K] terms to the initial log density. Compare matching paths with `compute_importance_ratio`. This API makes no marginal likelihood claim. Old policy terms and advantages are detached.
- `fql_actor_loss` minimizes weighted teacher MSE minus mean Q. Freeze critic parameters while retaining the gradient through its input actions. `advantage_weighted_loss` uses capped exponential weights with detached advantages.
- Elementwise transformations and reductions take O(BHD), path summation O(BK). Euler uses K field evaluations. Autodiff retains intermediate activations across the trajectory. For inference call `valid()` and supply ordinary device tensors.

## Rollout collection

`GenerativePolicy`, `VelocityField` and `StochasticTransition` expose independent capabilities. A black-box sampler can implement only `sample_from_noise`. The differentiable Euler solver accepts any velocity field. The FFIF adapter flattens H × D and concatenates eight sinusoidal features and the observation.

For mixed K, pass `model.runner(batch)?` to the [continuous scheduler](../ferroflow-runtime/README.md). This takes a frozen snapshot. Each tick crosses the host boundary. To keep sampling on the GPU, call `model.valid().to_ffif()` once per refresh and use [ResidentRunner](../ferroflow-runtime/README.md#gpu-resident-euler-sampling) with a compatible two-hidden-layer SiLU model. This copies weights between runtimes once per refresh. Never change the model of an in-flight request.

```bash
cargo test --locked -p gen-burn --features cpu,resident --test training -- --include-ignored
```

See [PE-31 measurements and reproduction](../../docs/burn-training.md).
