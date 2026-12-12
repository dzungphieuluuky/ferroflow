//! Closed-loop environments. Each gets a new job only after consuming its result.
use ferroflow_runtime::*;
use std::time::Instant;
const BATCH: usize = 16;
const ROUNDS: usize = 8;
const OBS: usize = 64;
const LATENT: usize = 256;
const SEED: u64 = 42;

struct Job {
    obs: [f32; OBS],
    noise: [f32; LATENT],
    steps: usize,
    expected: [f32; LATENT],
}
fn trace(model: &FlowInferencePolicy, envs: usize, fixed: usize) -> Vec<Job> {
    let mut seed = SEED;
    let mut uniform = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 + 0.5) / 16777216.
    };
    let mut jobs = Vec::with_capacity(envs * ROUNDS);
    let mut sc = SamplerScratch::new(model, 1);
    for _ in 0..envs {
        for _ in 0..ROUNDS / 4 {
            let mut lengths = [4, 8, 16, 32];
            for j in (1..4).rev() {
                lengths.swap(j, ((j + 1) as f32 * uniform()) as usize % (j + 1));
            }
            for k in lengths {
                let steps = if fixed == 0 { k } else { fixed };
                let obs = std::array::from_fn(|_| 2. * uniform() - 1.);
                let noise = std::array::from_fn(|_| {
                    (-2. * uniform().ln()).sqrt() * (std::f32::consts::TAU * uniform()).cos()
                });
                let mut expected = [0.; LATENT];
                model.sample_batch_in_place(&obs, &noise, 1, steps, &mut expected, &mut sc);
                jobs.push(Job {
                    obs,
                    noise,
                    steps,
                    expected,
                });
            }
        }
    }
    jobs
}
fn submit<R>(
    engine: &mut InferenceEngine<R>,
    jobs: &[Job],
    i: usize,
) -> Result<RequestId, EngineError> {
    let j = &jobs[i];
    engine.submit(i as u64, &j.obs, &j.noise, j.steps)
}
fn run<R>(
    mut engine: InferenceEngine<R>,
    step: impl Fn(&mut InferenceEngine<R>) -> Result<usize, EngineError>,
    mode: &str,
    jobs: &[Job],
    pair: usize,
    fixed: usize,
    tolerance: f32,
) -> Result<R, EngineError> {
    let envs = jobs.len() / ROUNDS;

    let mut outputs = vec![[0.; LATENT]; jobs.len()];
    let mut ids = vec![None; jobs.len()];
    let mut timestamps = vec![Instant::now(); jobs.len()];
    let mut latencies = vec![0u128; jobs.len()];
    let mut action = [0.; LATENT];
    let (mut completed, mut ticks, mut rows) = (0, 0, 0);
    let start = Instant::now();
    for i in (0..jobs.len()).step_by(ROUNDS) {
        timestamps[i] = Instant::now();
        ids[i] = Some(submit(&mut engine, jobs, i)?);
    }
    while completed < jobs.len() {
        let n = step(&mut engine)?;
        assert!(n > 0, "request drain stalled");
        ticks += 1;
        rows += n;
        while let Some(result) = engine.poll(&mut action)? {
            let i = result.tag as usize;
            assert_eq!(ids[i].take(), Some(result.id));
            assert_eq!(result.outcome, Outcome::Completed);
            assert_eq!(result.steps, jobs[i].steps);
            outputs[i] = action;
            latencies[i] = timestamps[i].elapsed().as_nanos();
            completed += 1;
            if !(i + 1).is_multiple_of(ROUNDS) {
                timestamps[i + 1] = Instant::now();
                ids[i + 1] = Some(submit(&mut engine, jobs, i + 1)?);
            }
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    assert_eq!(completed, jobs.len());
    assert_eq!(engine.scheduler().available(), envs);
    assert_eq!(rows, jobs.iter().map(|j| j.steps).sum::<usize>());
    let mut err = 0f32;
    for (y, j) in outputs.iter().zip(jobs) {
        for (&a, &b) in y.iter().zip(&j.expected) {
            assert!(a.is_finite() && b.is_finite());
            err = err.max((a - b).abs())
        }
    }
    assert!(err <= tolerance, "max_abs {err}");
    latencies.sort_unstable();
    if pair != 0 {
        let p99 = latencies[(99 * completed).div_ceil(100) - 1] as f64 / 1e6;
        println!("{envs},{fixed},{pair},{mode},{completed},{rows},{ticks},{elapsed:.9},{:.3},{p99:.4},{err:.9},{}",completed as f64/elapsed,engine.pool().bytes());
    }
    Ok(engine.into_runner())
}
fn bench<R: ModelRunner>(
    mut runner: R,
    model: &FlowInferencePolicy,
    tolerance: f32,
    #[cfg(feature = "gpu")] mut resident: Option<(ResidentRunner, usize)>,
) -> Result<(), EngineError> {
    println!("envs,fixed_steps,pair,admission,completed,row_evals,ticks,seconds,requests_s,p99_ms,max_abs,pool_bytes");
    for envs in [16, 32, 64, 128, 256] {
        for fixed in [0, 4, 8, 16, 32] {
            let jobs = trace(model, envs, fixed);
            let pairs = if fixed == 0 { 9 } else { 3 };
            for pair in 0..=pairs {
                let mut modes = [true, false];
                if pair % 2 == 0 {
                    modes.reverse()
                }
                for first in modes {
                    #[cfg(feature = "gpu")]
                    if first {
                        if let Some((r, limit)) = resident.take() {
                            resident = Some((
                                run(
                                    r.engine(envs, Admission::Continuous)?,
                                    |e| e.advance(limit),
                                    if limit == 1 {
                                        "ResidentStep"
                                    } else {
                                        "Resident"
                                    },
                                    &jobs,
                                    pair,
                                    fixed,
                                    tolerance,
                                )?,
                                limit,
                            ));
                            continue;
                        }
                    }
                    let (mode, label) = if first {
                        (Admission::Static, "Static")
                    } else {
                        (Admission::Continuous, "Continuous")
                    };
                    runner = run(
                        InferenceEngine::new(runner, envs, mode)?,
                        InferenceEngine::tick,
                        label,
                        &jobs,
                        pair,
                        fixed,
                        tolerance,
                    )?
                }
            }
        }
    }
    Ok(())
}
fn main() -> Result<(), EngineError> {
    let policy = FlowInferencePolicy::new_seeded(OBS, LATENT, 64, SEED);
    let single = std::env::args().any(|a| a == "--resident-step");
    let resident = single || std::env::args().any(|a| a == "--resident");
    if resident || std::env::args().any(|a| a == "--gpu") {
        #[cfg(feature = "gpu")]
        {
            let runner = VulkanRunner::new(&policy, BATCH)?;
            eprintln!("Vulkan {}", runner.adapter());
            let other = if resident {
                let r = ResidentRunner::new(&policy, BATCH, 256)?;
                assert_eq!(r.adapter(), runner.adapter());
                Some((r, if single { 1 } else { 32 }))
            } else {
                None
            };
            return bench(runner, &policy, 1e-4, other);
        }
        #[cfg(not(feature = "gpu"))]
        return Err(EngineError::Runner("rebuild with --features gpu".into()));
    }
    eprintln!("CPU single thread");
    bench(
        CpuRunner::new(&policy, BATCH)?,
        &policy,
        1e-5,
        #[cfg(feature = "gpu")]
        None,
    )
}
