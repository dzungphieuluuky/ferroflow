# FerroFlow inference runtime

The standalone runtime loads FFIF checkpoints and supports fixed batches and bounded continuous batching. The default build uses the Rust standard library. Enable `gpu` for Vulkan or `diffusion` for deterministic DDIM.

## One step per tick

Use one engine per model snapshot, tensor layout and sampling rule. A tick packs active rows, evaluates the model once, advances each request on its own clock and queues terminal events. A newly available lane accepts the oldest pending job on the next tick. Submit fresh observations between ticks.

```rust
use ferroflow_runtime::{Admission, CpuRunner, EngineError, FlowInferencePolicy,
                         InferenceEngine, Outcome};

fn main() -> Result<(), EngineError> {
    let policy = FlowInferencePolicy::new_seeded(3, 8, 32, 42);
    let runner = CpuRunner::new(&policy, 2)?;
    let mut engine = InferenceEngine::new(runner, 4, Admission::Continuous)?;
    for (env, steps) in [4, 32, 8, 16].into_iter().enumerate() {
        engine.submit(env as u64, &[0.2, 0.3, 0.4], &[0.5; 8], steps)?;
    }
    let mut action = [0.; 8];
    let mut done = 0;
    while done < 4 {
        engine.tick()?;
        while let Some(event) = engine.poll(&mut action)? {
            assert_eq!(event.outcome, Outcome::Completed);
            println!("environment {} received {:?}", event.tag, action);
            done += 1;
        }
    }
    Ok(())
}
```

- `RequestScheduler` maintains FIFO pending IDs, dense active rows, reusable slots and unread terminal events. The engine returns a distinct engine-local handle per successful submission. The caller's tag can identify a simulator or rollout. Route results by handle or tag. Completion order can differ from submission order.
- `GenerativeStatePool` owns the observation and latent for each slot, plus input and prediction scratch for one active batch. A pool with C slots, B lanes, observation width O and flattened chunk width D stores 4 × [C(O+D) + B(2D+O+8) + 4] bytes of FP32 payload. Queue metadata, model storage and backend buffers are additional. Input slices are copied on submission.
- `ModelRunner` evaluates dense FP32 rows packed as latent, eight sinusoidal time features and observation. It writes one D-wide prediction per input row. The CPU implementation reuses FFIF scratch. The optional `VulkanRunner::new(&policy, batch)` uploads transposed weights once and reuses device buffers and bind groups. One GPU submission and blocking readback occur per tick. Software adapters are excluded.
- `InferenceEngine` owns these components. Capacity includes pending, active and unread events. Retry a `Full` submission after draining results. `cancel(id)` works between ticks, immediately removes a pending or active job and queues exactly one cancellation. Only a completed event writes actions. A nonfinite row produces a failure event. A runner error leaves clocks and latents unchanged for retry or cancellation. A wrong output length leaves a completed event queued. Drain terminal events even when `tick()` reports zero active rows.
- `InferenceEngine::new` uses Euler velocity predictions, with t = index/K and step size 1/K. `InferenceEngine::with_rule(runner, capacity, admission, Ddim::new(&alpha_bars)?)` uses epsilon predictions and eta zero. Supply the corresponding trained epsilon model and strictly decreasing cumulative alphas in (0,1), cleanest first. K ≤ N training levels. K=1 goes directly from the noisiest level to clean. Otherwise the level indices are floor((K−1−index)(N−1)/(K−1)), with network time level/N. Stochastic DDPM is outside this scheduler. Implement `SamplingRule` for custom one-call updates.

For closed-loop rollout collection, see the [benchmark driver](examples/continuous.rs). It submits the next job for an environment only after consuming its preceding result. The [experiment report](../../docs/continuous-batching.md) covers throughput, latency, parity and limitations.

## GPU-resident Euler sampling

Enable `gpu` and use a hardware Vulkan adapter. The fused runner supports FFIF models with two SiLU hidden layers and a linear output. For other architectures, DDIM or custom sampling rules, use the per-tick runners above.

```rust
use ferroflow_runtime::{Admission, EngineError, FlowInferencePolicy, Outcome, ResidentRunner};

fn main() -> Result<(), EngineError> {
    let policy = FlowInferencePolicy::new_seeded(64, 256, 64, 42);
    let runner = ResidentRunner::new(&policy, 16, 256)?;
    let mut engine = runner.engine(256, Admission::Continuous)?;
    for (tag, k) in [4, 32, 8, 16].into_iter().enumerate() {
        engine.submit(tag as u64, &[0.2; 64], &[0.5; 256], k)?;
    }
    let mut action = [0.; 256];
    while engine.advance(32)? > 0 {
        while let Some(event) = engine.poll(&mut action)? {
            assert_eq!(event.outcome, Outcome::Completed);
            println!("{} received {:?}", event.tag, action);
        }
    }
    println!("{:?}", engine.resident_stats());
    Ok(())
}
```

Choose `advance(1)` for step-level cancellation and admission. For closed-loop rollouts, `advance(32)` stops at the first completion or 32 steps, whichever comes first. The return value counts model row evaluations. Each call waits for the GPU. New arrivals and cancellations take effect between calls. Poll after cancelling even if the engine is idle.

Weights, observations and evolving latents stay on device. Each dispatch sends a 16-byte descriptor per active request. Only newly admitted rows upload noise and observations. Only finished rows return actions. The engine checks finiteness at completion. A failed readback makes the device state unusable. Cancel and drain outstanding requests and construct a new runner. Stats report logical transfers since engine creation. Use `into_runner()` after draining to reuse allocations.

See [Radeon results and reproduction](../../docs/resident-vulkan.md) for the throughput and cancellation trade-off.
