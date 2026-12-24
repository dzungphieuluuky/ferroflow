# FerroFlow inference runtime

The standalone runtime reads FFIF v1 and v2 and writes v2. The v2 tensor table stores row-major flow weights and optional observation statistics. Supply raw observations when the bundle contains statistics. The runtime excludes optimizer state and supports fixed batches and bounded continuous batching. The default build uses the Rust standard library. Enable `diffusion` for deterministic DDIM, or plug in `gen_burn::BurnRunner` for Burn CPU/GPU execution.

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
- `ModelRunner` evaluates dense FP32 rows packed as latent, eight sinusoidal time features and observation. It writes one D-wide prediction per input row. `CpuRunner` reuses FFIF scratch, and `gen_burn::BurnRunner` evaluates batches on any Burn CPU or GPU device.
- `InferenceEngine` owns these components. Capacity includes pending, active and unread events. Retry a `Full` submission after draining results. `cancel(id)` works between ticks, immediately removes a pending or active job and queues exactly one cancellation. Only a completed event writes actions. A nonfinite row produces a failure event. A runner error leaves clocks and latents unchanged for retry or cancellation. A wrong output length leaves a completed event queued. Drain terminal events even when `tick()` reports zero active rows.
- `InferenceEngine::new` uses Euler velocity predictions, with t = index/K and step size 1/K. `InferenceEngine::with_rule(runner, capacity, admission, Ddim::new(&alpha_bars)?)` uses epsilon predictions and eta zero. Supply the corresponding trained epsilon model and strictly decreasing cumulative alphas in (0,1), cleanest first. K ≤ N training levels. K=1 goes directly from the noisiest level to clean. Otherwise the level indices are floor((K−1−index)(N−1)/(K−1)), with network time level/N. Stochastic DDPM is outside this scheduler. Implement `SamplingRule` for custom one-call updates.

For closed-loop rollout collection, see the [benchmark driver](examples/continuous.rs). It submits the next job for an environment only after consuming its preceding result.
