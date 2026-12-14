//! Diagnostic profiling, not a statistically accepted performance benchmark.
//! The shared driver owns RNG, environment interactions, CFM targets and updates.
use burn::prelude::*;
use ferroflow::{
    env::{Env, Pendulum},
    fpo::{
        run_vec_with_backend, Config, FpoBackend, FpoBatch, FpoSamples, NativeFpoBackend,
        VelocityNet,
    },
    mlp::Net,
    vec_env::VecEnv,
};
use gen_burn::BurnFpoBackend;
use std::{cell::Cell, time::Instant};

const PHASES: usize = 6;
const PREPARE: usize = 5;
const SAMPLE: usize = 0;
const VALUE: usize = 1;
const CFM: usize = 2;
const UPDATE: usize = 3;
const BOUNDARY: usize = 4;

#[derive(Clone, Copy, Default)]
struct Phase {
    calls: usize,
    seconds: f64,
}
struct Profiled<B> {
    inner: B,
    phases: Cell<[Phase; PHASES]>,
    fenced: bool,
    batched: bool,
}
impl<B> Profiled<B> {
    fn new(inner: B, fenced: bool, batched: bool) -> Self {
        Self {
            inner,
            phases: Cell::new([Phase::default(); PHASES]),
            fenced,
            batched,
        }
    }
    fn record(&self, phase: usize, start: Instant) {
        let elapsed = start.elapsed().as_secs_f64();
        let mut counters = self.phases.get();
        counters[phase].calls += 1;
        counters[phase].seconds += elapsed;
        self.phases.set(counters);
    }
}
impl<B: FpoBackend> FpoBackend for Profiled<B> {
    fn prepare_updates(
        &mut self,
        cfg: &Config,
        samples: FpoSamples<'_>,
        old: &[f32],
        returns: &[f32],
    ) -> bool {
        let start = Instant::now();
        let active = self.inner.prepare_updates(cfg, samples, old, returns);
        self.record(PREPARE, start);
        active
    }
    fn update_indexed(&mut self, cfg: &Config, indices: &[usize], adv: &[f32], lr: f32) {
        let start = Instant::now();
        self.inner.update_indexed(cfg, indices, adv, lr);
        if self.fenced {
            self.inner.synchronize();
        }
        self.record(UPDATE, start);
    }
    fn finish_updates(&mut self) {
        let start = Instant::now();
        self.inner.finish_updates();
        self.record(PREPARE, start);
    }
    fn begin_rollout(&mut self) {
        self.inner.begin_rollout();
    }
    fn deferred_cfm_batch_size(&self, cfg: &Config) -> Option<usize> {
        self.inner.deferred_cfm_batch_size(cfg)
    }
    fn sample_and_values(
        &self,
        obs: &[f32],
        noise: Vec<f32>,
        batch: usize,
        steps: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        if !self.batched {
            return (
                self.sample_from_noise(obs, noise, batch, steps),
                self.values(obs, batch),
            );
        }
        let start = Instant::now();
        let out = self.inner.sample_and_values(obs, noise, batch, steps);
        self.record(SAMPLE, start);
        out
    }
    fn bootstrap_timeouts(&self, timeouts: &[(usize, Vec<f32>)], rewards: &mut [f32], gamma: f32) {
        if !self.batched {
            for (i, last) in timeouts {
                rewards[*i] += gamma * self.values(last, 1)[0];
            }
            return;
        }
        if !timeouts.is_empty() {
            let start = Instant::now();
            self.inner.bootstrap_timeouts(timeouts, rewards, gamma);
            self.record(VALUE, start);
        }
    }
    fn sample_from_noise(
        &self,
        obs: &[f32],
        noise: Vec<f32>,
        batch: usize,
        steps: usize,
    ) -> Vec<f32> {
        let start = Instant::now();
        let out = self.inner.sample_from_noise(obs, noise, batch, steps);
        self.record(SAMPLE, start);
        out
    }
    fn values(&self, obs: &[f32], batch: usize) -> Vec<f32> {
        let start = Instant::now();
        let out = self.inner.values(obs, batch);
        self.record(VALUE, start);
        out
    }
    fn cfm_losses(&self, cfg: &Config, samples: FpoSamples<'_>, frozen: bool) -> Vec<f32> {
        let start = Instant::now();
        let out = self.inner.cfm_losses(cfg, samples, frozen);
        self.record(CFM, start);
        out
    }
    fn freeze_old(&mut self) {
        self.inner.freeze_old();
    }
    fn synchronize(&self) {
        let start = Instant::now();
        self.inner.synchronize();
        self.record(BOUNDARY, start);
    }
    fn update(&mut self, cfg: &Config, batch: FpoBatch<'_>, lr: f32) {
        let start = Instant::now();
        self.inner.update(cfg, batch, lr);
        if self.fenced {
            self.inner.synchronize();
        }
        self.record(UPDATE, start);
    }
}
fn profile<B: FpoBackend>(
    cfg: &Config,
    lanes: usize,
    fenced: bool,
    batched: bool,
    create: impl FnOnce(VelocityNet, Net) -> B,
    finite: impl Fn(&B) -> bool,
) {
    let mut env = VecEnv::new(
        (0..lanes)
            .map(|_| Box::new(Pendulum::new(200)) as Box<dyn Env>)
            .collect(),
    );
    let mut previous_steps = 0;
    let mut previous_updates = 0;
    let mut started = Instant::now();
    let report = run_vec_with_backend(
        cfg,
        &mut env,
        true,
        |vel, critic| Profiled::new(create(vel, critic), fenced, batched),
        |backend, steps, updates, avg| {
            let elapsed = started.elapsed().as_secs_f64();
            let p = backend.phases.replace([Phase::default(); PHASES]);
            assert!(avg.is_finite());
            if steps == 0 || steps == cfg.total_steps {
                assert!(finite(&backend.inner));
            }
            if steps > 0 {
                print!(
                    "PE36_POINT,{steps},{updates},{},{},{elapsed:.9},{avg:.9}",
                    steps - previous_steps,
                    updates - previous_updates
                );
                for phase in p {
                    print!(",{},{:.9}", phase.calls, phase.seconds);
                }
                println!();
            }
            previous_steps = steps;
            previous_updates = updates;
            started = Instant::now();
        },
    );
    assert_eq!(report.transitions, cfg.total_steps);
    let updates = cfg.epochs
        * (lanes * cfg.rollout_steps).div_ceil(cfg.minibatch)
        * (cfg.total_steps / (lanes * cfg.rollout_steps));
    assert_eq!(report.updates, updates);
    assert!(report.average_return.is_finite() && report.training_seconds > 0.);
    println!(
        "PE36_DONE,{},{},{:.9},{:.9}",
        report.transitions, report.updates, report.training_seconds, report.average_return
    );
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(
        args.len(),
        4,
        "usage: fpo_resident_profile native|flex|wgpu|flex-batched|wgpu-batched|flex-resident|wgpu-resident lanes fenced|unfenced"
    );
    let mode = args[1].as_str();
    let lanes: usize = args[2].parse().expect("lanes");
    assert!(lanes == 16 || lanes == 64);
    let fenced = match args[3].as_str() {
        "fenced" => true,
        "unfenced" => false,
        _ => panic!("invalid fencing mode"),
    };
    let cfg = Config {
        seed: 42,
        total_steps: lanes * 64 * 4,
        rollout_steps: 64,
        minibatch: 256,
        epochs: 2,
        num_mc: 8,
        group_size: 2,
        integration_steps: 10,
        hidden_dim: 64,
        lr: 2e-3,
        fpo_pp: true,
        ..Config::default()
    };
    println!(
        "PE36_CONFIG,{mode},{lanes},{fenced},{},{},{},{},{},{},{},{}",
        cfg.seed,
        cfg.total_steps,
        cfg.rollout_steps,
        cfg.minibatch,
        cfg.epochs,
        cfg.num_mc,
        cfg.integration_steps,
        cfg.hidden_dim
    );
    let resident = mode.ends_with("-resident");
    let batched = resident || mode.ends_with("-batched");
    match mode
        .trim_end_matches("-resident")
        .trim_end_matches("-batched")
    {
        "native" => profile(&cfg, lanes, fenced, false, NativeFpoBackend::new, |b| {
            b.velocity
                .net
                .layers
                .iter()
                .chain(b.critic.layers.iter())
                .all(|l| l.w.iter().chain(&l.b).all(|v| v.is_finite()))
        }),
        "flex" => {
            let device = Device::flex();
            profile(
                &cfg,
                lanes,
                fenced,
                batched,
                |v, c| {
                    let b = BurnFpoBackend::new(&cfg, v, c, &device);
                    if resident {
                        b.with_resident_updates()
                    } else if batched {
                        b.with_batched_rollout()
                    } else {
                        b
                    }
                },
                BurnFpoBackend::parameters_are_finite,
            );
        }
        #[cfg(feature = "wgpu")]
        "wgpu" => {
            let device = Device::wgpu(DeviceKind::IntegratedGpu(0));
            profile(
                &cfg,
                lanes,
                fenced,
                batched,
                |v, c| {
                    let b = BurnFpoBackend::new(&cfg, v, c, &device);
                    if resident {
                        b.with_resident_updates()
                    } else if batched {
                        b.with_batched_rollout()
                    } else {
                        b
                    }
                },
                BurnFpoBackend::parameters_are_finite,
            );
        }
        _ => panic!("unsupported backend: {mode}"),
    }
}
