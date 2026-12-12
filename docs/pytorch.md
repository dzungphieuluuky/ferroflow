# PyTorch frontend

Install from the checkout with Python 3.10 or newer. The frontend uses native PyTorch operations and works without a Rust build. The optional CPU runtime has a separate wheel. If your lab has a pinned PyTorch build, install that first.

```bash
python -m pip install -e '.[torch]'
python python/examples/flow_bc.py
python python/examples/fpo.py
```

The first example saves an MLP checkpoint under `artifacts/runs/torch-bc/`. The second reads it, fine-tunes the policy, and writes to `artifacts/runs/torch-fpo/`. Supply your own paths using `--output` and `--checkpoint` to keep independent runs. Both accept `--seed` and `--device`.

## Train and sample with an existing velocity network

The model receives `(state, time, condition)` and returns a velocity with the same shape, dtype and device as state. Wrap an existing model in a function to adapt its argument order. This minimal example uses an unconditional linear layer and an empty condition.

```python
import torch
import ferroflow as ff

net = torch.nn.Linear(8, 7)
optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)

def velocity(x, t, condition):
    clock = t[:, None, None].expand(-1, x.size(1), 1)
    return net(torch.cat((x, clock), dim=-1))

actions = torch.randn(64, 16, 7)
valid = torch.ones(64, 16, dtype=torch.bool)
z = ff.sample_noise(actions)
t = ff.sample_timesteps(len(actions), device=actions.device)
x = ff.interpolate_path(z, actions, t)
target = ff.compute_target_velocity(z, actions, t)
optimizer.zero_grad(set_to_none=True)
loss = ff.flow_matching_loss(velocity(x, t, None), target, mask=valid)
loss.backward()
optimizer.step()

with torch.inference_mode():
    result = ff.solve_ode(velocity, noise=z, solver="heun", steps=4, return_trace=True)
assert result.trace.shape == (64, 5, 16, 7)
assert result.diagnostics.nfe == 8
```

### Tensor contracts

| Value | Shape | Semantics |
|---|---|---|
| Condition | e.g. [B,O] | Passed through unchanged. Can be a dictionary. |
| Action, noise, prediction | [B,H,A] | Floating point. Match dtype, shape and device. |
| Time or cumulative alpha | scalar or [B] | Broadcast across ticks and action coordinates. |
| Mask | [B,H] | True includes every coordinate at that tick. |
| Integration trace | [B,K+1,H,A] | Initial state followed by each accepted fixed step. |
| Gaussian log densities | [B,K] | One conditional log density per stochastic transition. |
| Advantage, ratio, per-action loss | [B] | One value per generated action chunk. |

Pointwise outputs preserve action dtype. FP16 and BF16 loss arithmetic, SNR and log densities promote to FP32. Double precision stays double for gradient checking. Masks exclude padded NaNs from the loss and its gradient. A global mean can include empty examples when other examples have valid rows. A per-example mean needs at least one valid tick per example.

Shape errors raise exceptions. Eager CPU checks also reject invalid coefficients, singular conversions and empty means. To avoid GPU-to-host reads, compiled and accelerator arithmetic can return NaNs for invalid values. Validate schedules and masks before entering a training loop. Use finite, positive proposal masses. No automatic device transfer or implicit fallback to Rust occurs.

## API conventions

See the [mathematical guide](generative-api.md#mathematical-reference) for equations and sources. The PyTorch argument order below is also exercised in the [test suite](../python/tests/test_primitives.py).

| Group | Usage |
|---|---|
| Randomness | `sample_noise(like, generator=g)` accepts a custom `distribution(like, generator=g)`. `sample_timesteps(B, distribution, device=..., generator=g)` supports `uniform`, `beta`, `logit_normal`, and `importance`. Supply positive bin `masses` and `return_weights=True` for importance sampling with a uniform target. Pass the returned weights into the loss. |
| Paths | `interpolate_path(noise, clean, t)` and `compute_target_velocity(noise, clean, t)` use a straight line by default. A custom `path(t)` returns a,b,da/dt,db/dt for state a × clean + b × noise. |
| Diffusion | `add_noise(clean, noise, alpha_bar)`, `compute_snr(alpha_bar)`, `predict_x0(x, prediction, alpha_bar, source)` and `convert_prediction(x, prediction, alpha_bar, source, target)` use cumulative alpha. Supported prediction names are `clean`, `noise`, `score`, and diffusion `v`. The flow velocity is a separate path derivative. |
| Training | `flow_matching_loss`, `diffusion_loss` and `consistency_loss` take prediction, detached target, optional mask, and scalar or per-example weight. Like `masked_reduce`, they support `mean`, `sum`, `batch` (per-example mean), and `none`. Means divide by valid scalar count. Weights multiply errors before reduction. |
| ODE | `euler_step(x, velocity, dt)`, `heun_step(model, x, t, dt, condition)` and `solve_ode(model, noise, condition, steps=..., solver=...)` preserve gradients through the solver. The solve runs from 0 to 1. The default skips trace allocation. Diagnostics expose NFE and trace payload bytes. |
| Reverse diffusion | `ddim_step(x, noise_prediction, alpha_bar, prev_alpha_bar, eta=..., noise=...)` requires 0 < current < previous ≤ 1. Supply fresh noise when eta > 0. `ddpm_step(x, noise_prediction, alpha_bar, prev_alpha_bar, noise)` uses fixed-small variance. |
| Stochastic paths | `transition_log_prob(x, mean, std, mask)` sums diagonal Gaussian log densities over valid coordinates. Use positive scalar, per-example or full-shape standard deviations. `path_log_prob(initial, transitions)` adds the initial log density and stochastic transition terms. **This joint density does not give the final action's marginal likelihood.** |
| FPO and PPO | `compute_flow_surrogate_ratio(new_loss, old_loss)` returns exp(detached old − new). Use identical action, times and noise for both losses. This is a surrogate. `ppo_clip_loss(ratio, advantage, epsilon=0.2)` minimizes a clipped objective with detached advantages. |

For replay, preserve explicit noise tensors, times, conditions, dtype, model state, schedules and per-step innovations. Seeds alone do not align PyTorch and Rust RNGs. Use a generator on the sampling device. The beta sampler uses PyTorch's internal generator-aware gamma operation. Test it when changing PyTorch versions. Compile a deterministic training function with `torch.compile(fn, fullgraph=True)` and keep explicit random draws outside it when exact replay is required.

## Optional Rust CPU comparison

```bash
python -m pip install ./bindings/python
python python/examples/replay_rust.py
python -m unittest discover -s python/tests -v
python scripts/torch_bench.py
```

The parity test invokes Cargo for the live [Rust fixture](../crates/gen-reference/examples/torch_parity.rs). The [replay example](../python/examples/replay_rust.py) copies PyTorch weights to the three-layer SiLU FlowPolicy architecture, shares CPU inputs through DLPack, and checks full trajectories. Its time features must match the Rust checkpoint layout. The MLP in the BC example has a different layout. The native `ferroflow_lab.flow_matching_loss_into(prediction, target, mask, gradient)` takes contiguous FP32 NumPy arrays and a boolean mask. It writes an explicit gradient into the supplied array. Use the tensor frontend for autograd.

## PE-28 measurements

EXP-020 on AMD Ryzen 7 PRO 7840U, Linux x86_64, one CPU thread, Python 3.12.14, PyTorch 2.15.0+cpu, Rust 1.100.1. Base `c10eabc0c6ed342156d89b4168c68cc5a242c9aa`. The FP32 parity gate was maximum absolute difference ≤1e−5. The largest fixture difference was 1.91e−6. For W4-shaped sampling (8×16×16, width 64, 8 steps, seed 42) Euler and Heun trace errors were 2.98e−7 and 2.38e−7 respectively.

### Training smoke

The [BC example](../python/examples/flow_bc.py) learns synthetic demonstrations reaching 60% of a two-axis goal. [FPO](../python/examples/fpo.py) then optimizes reward for reaching the full goal. The score is negative mean squared error on 512 held-out examples, fixed evaluation seed 123456, six Euler steps. Each row uses its own target. These are synthetic learning checks.

| Stage | Median before | Median after | Seeds improved |
|---|---:|---:|---:|
| BC, 500 updates | −1.191156 | −0.002121 | 3/3 |
| FPO, 150 rollouts × 2 updates | −0.093583 | −0.001328 | 3/3 |

An initial FPO run with a global reward baseline degraded seed 1 from −0.0936 to −2.3550. The final example centers rewards within groups of four actions for each of 32 conditions per rollout. It uses eight matched flow draws per action and keeps the total batch at 128. Both the baseline and grouping changed. Seed 1 informed the adjustment.

```bash
for seed in 1 2 3; do
  python python/examples/flow_bc.py --seed "$seed" --output "artifacts/runs/torch-example/bc$seed.pt"
  python python/examples/fpo.py --seed "$seed" --checkpoint "artifacts/runs/torch-example/bc$seed.pt" --output "artifacts/runs/torch-example/fpo$seed.pt"
done
```

### Loss benchmark

Median microseconds per masked FP32 MSE and output gradient. Each worker uses seed 42, six warmups and 51 measured calls. Input generation, compilation and weight updates are outside the timer. Rust uses preallocated gradient storage. PyTorch uses autograd. The compiled column uses Inductor. This measures a single objective, excluding the network and optimizer.

| B × H × A | Eager | Compiled | Rust |
|---|---:|---:|---:|
| 1 × 16 × 7 | 63.56 | 55.90 | 0.51 |
| 64 × 16 × 7 | 84.84 | 67.06 | 4.88 |
| 128 × 16 × 16 | 140.67 | 70.63 | 16.43 |
| 256 × 16 × 14 | 199.08 | 114.67 | 30.37 |
| 1024 × 32 × 14 | 4959.92 | 575.60 | 267.05 |
| 256 × 50 × 32 | 2555.40 | 191.64 | 211.10 |

At the W3 shape (128 × 16 × 16), throughput was 0.91M, 1.81M and 7.79M chunks/s respectively. Each backend runs in a separate process. Peak resident memory includes interpreter, libraries and compilation. All workers import PyTorch. Observed peaks were 226–249 MiB eager, 401–405 MiB compiled and 223–229 MiB Rust. This is process memory, not operator scratch.

The initial Rust running sum accumulated 2.58e−4 loss error at 1024 × 32 × 14. Summing short FP32 blocks into FP64 cut that error to 4.55e−8. Across all final cases the maximum loss and gradient errors against FP64 were 1.06e−6 and 4.79e−9. Raw samples, throughput, error and peak memory are under `artifacts/runs/torch-1797066559940346378/manifest.json`. Training checkpoints and logs are under `artifacts/runs/torch-learning-1797066645/`. These local artifacts are gitignored. Rerunning the benchmark creates a new directory.

The CPU milestone passed. CUDA parity, GPU peak memory and speed remain **BLOCKED** without a CUDA device. The benchmark accepts `--device cuda` for eager and compiled PyTorch on compatible hosts. The native bridge remains CPU-only. Existing Rust training entry points are unchanged. To roll back the frontend, uninstall the local Python package. To restore the previous accumulator, revert the PE-28 change to `crates/gen-objectives/src/lib.rs`.
