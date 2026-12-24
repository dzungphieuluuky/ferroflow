//! Deterministic SPS & p99 update-latency benchmark for Burn RL backends (Flex CPU & WGPU GPU).
use burn::prelude::*;
use ferroflow::{
    backend::StdBackend,
    collector::{Collector, Envs},
    env::{Env, Pendulum, Rng},
    fpo::{run_vec_with_backend as run_fpo_vec, FpoPpConfig as FpoConfig},
    ppo::{run_vec_with_backend as run_ppo_vec, Config as PpoConfig},
    replay::ReplayBuffer,
    vec_env::ActionBatch,
    vec_env::VecEnv,
};
use gen_burn::{BurnFpoBackend, BurnPpoBackend, BurnTqc, TqcConfig};
use std::time::Instant;

fn device_for(name: &str) -> Device {
    match name {
        "flex" => Device::flex(),
        #[cfg(feature = "wgpu")]
        "wgpu" => Device::wgpu(burn::tensor::DeviceKind::DefaultDevice),
        other => panic!("unsupported device {other} (use flex or wgpu)"),
    }
}

fn bench_ppo(dev_name: &str, device: &Device) {
    let n_envs = 16;
    let total_steps = 8192;
    let mut cfg = PpoConfig {
        seed: 42,
        total_steps,
        rollout_steps: 128,
        parallel_steps: true,
        actor_hidden: vec![64, 64],
        critic_hidden: vec![64, 64],
        layer_norm: false,
        update: ferroflow::backend::PpoHyperparams {
            minibatch: 256,
            epochs: 4,
            ..Default::default()
        },
        ..Default::default()
    };
    cfg.norm_reward = false;
    let envs: Vec<Box<dyn Env>> = (0..n_envs)
        .map(|_| Box::new(Pendulum::new(200)) as _)
        .collect();
    let mut venv = VecEnv::new(envs);
    let mut rng = Rng::new(cfg.seed);
    let init = StdBackend::new(&mut rng, venv.obs_dim(), venv.act_dim(), venv.act_bound());
    let mut backend = BurnPpoBackend::new(init, device);

    // Warmup 1 iteration (2048 steps) so WGPU pipelines / autotune are warm.
    let mut warm_cfg = cfg.clone();
    warm_cfg.total_steps = 2048;
    let _ = run_ppo_vec(&warm_cfg, &mut venv, &mut backend, &mut rng);
    let _ = backend.take_health();

    let t0 = Instant::now();
    let ret = run_ppo_vec(&cfg, &mut venv, &mut backend, &mut rng);
    let dt = t0.elapsed().as_secs_f64();
    let health = backend.take_health();
    let sps = total_steps as f64 / dt;
    println!(
        "BENCH ppo  dev={dev_name:<4} steps={total_steps} updates={} wall={dt:.4}s sps={sps:.1} ret={ret:.2}",
        health.len()
    );

    // Zero-flush fast path (without per-minibatch diagnostic health readbacks).
    let mut cfg_fast = cfg.clone();
    cfg_fast.update.target_kl = None;
    let envs_f: Vec<Box<dyn Env>> = (0..n_envs)
        .map(|_| Box::new(Pendulum::new(200)) as _)
        .collect();
    let mut venv_f = VecEnv::new(envs_f);
    let mut rng_f = Rng::new(cfg_fast.seed);
    let init_f = StdBackend::new(
        &mut rng_f,
        venv_f.obs_dim(),
        venv_f.act_dim(),
        venv_f.act_bound(),
    );
    let mut backend_f = BurnPpoBackend::new(init_f, device).without_health();
    let _ = run_ppo_vec(&warm_cfg, &mut venv_f, &mut backend_f, &mut rng_f);
    let t0 = Instant::now();
    let ret_f = run_ppo_vec(&cfg_fast, &mut venv_f, &mut backend_f, &mut rng_f);
    let dt_f = t0.elapsed().as_secs_f64();
    let sps_f = total_steps as f64 / dt_f;
    println!(
        "BENCH ppof dev={dev_name:<4} steps={total_steps} wall={dt_f:.4}s sps={sps_f:.1} ret={ret_f:.2}"
    );
}

fn bench_tqc(dev_name: &str, device: &Device) {
    let cfg = TqcConfig {
        hidden: 128,
        batch_size: 128,
        ..Default::default()
    };
    let mut rng = Rng::new(42);
    let mut tqc = BurnTqc::new(&mut rng, 3, vec![2.0], &cfg, device);
    let mut rb = ReplayBuffer::new(2048, 3, 1);
    let mut env = Pendulum::new(200);
    let mut rollout = Collector::start(Envs::Single(&mut env), &mut rng);
    let mut obs = rollout.obs().actor.to_vec();
    for _ in 0..1024 {
        let act = vec![rng.uniform(-2.0, 2.0)];
        let transition = rollout.step(ActionBatch::Continuous(&act), &mut rng);
        rb.push_batch(&obs, &act, &transition);
        obs.copy_from_slice(transition.obs.actor);
    }
    let mut batch = ferroflow::replay::ReplayBatch::with_capacity(cfg.batch_size, 3, 1);
    // Warmup 5 updates
    for _ in 0..5 {
        rb.sample_into(cfg.batch_size, &mut rng, &mut batch);
        let _ = tqc.update(&batch, &mut rng);
    }
    let updates = 40;
    let mut lats = Vec::with_capacity(updates);
    let mut last_loss = 0.0f32;
    let t0 = Instant::now();
    for _ in 0..updates {
        rb.sample_into(cfg.batch_size, &mut rng, &mut batch);
        let u0 = Instant::now();
        let report = tqc.update(&batch, &mut rng);
        lats.push(u0.elapsed().as_secs_f64() * 1000.0);
        last_loss = report.critic_loss;
    }
    let dt = t0.elapsed().as_secs_f64();
    lats.sort_by(|a, b| a.total_cmp(b));
    let p99 = lats[(lats.len() * 99 / 100).min(lats.len() - 1)];
    let ups = updates as f64 / dt;
    println!(
        "BENCH tqc  dev={dev_name:<4} updates={updates} wall={dt:.4}s ups={ups:.1} p99_ms={p99:.3} loss={last_loss:.4}"
    );
}

fn bench_fpo(dev_name: &str, device: &Device) {
    let n_envs = 64;
    let mut cfg = FpoConfig {
        lr: 2e-3,
        ..Default::default()
    };
    cfg.seed = 42;
    cfg.total_steps = 8192;
    cfg.rollout_steps = 64;
    cfg.minibatch = 256;
    cfg.epochs = 2;
    let envs: Vec<Box<dyn Env>> = (0..n_envs)
        .map(|_| Box::new(Pendulum::new(200)) as _)
        .collect();
    let mut venv = VecEnv::new(envs);
    let t0 = Instant::now();
    let dev = device.clone();
    let report = run_fpo_vec(
        &cfg,
        &mut venv,
        true,
        |vel, crit| BurnFpoBackend::new(&cfg, vel, crit, &dev).with_resident_updates(),
        |_, _, _, _| {},
    );
    let dt = t0.elapsed().as_secs_f64();
    let sps = cfg.total_steps as f64 / dt;
    println!(
        "BENCH fpo  dev={dev_name:<4} steps={} wall={dt:.4}s sps={sps:.1} ret={:.2}",
        cfg.total_steps, report.average_return
    );
}

fn main() {
    let dev_name = std::env::args().nth(1).unwrap_or_else(|| "flex".into());
    let device = device_for(&dev_name);
    bench_ppo(&dev_name, &device);
    bench_tqc(&dev_name, &device);
    bench_fpo(&dev_name, &device);
}
