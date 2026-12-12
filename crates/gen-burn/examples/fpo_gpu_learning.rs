//! Matched FPO++ learning screen using one native held-out evaluator.
use burn::prelude::*;
use ferroflow::{
    env::{Env, Pendulum, Rng},
    fpo::{run_vec_with_backend, Config, FpoBackend, NativeFpoBackend, VelocityNet},
    mlp::Net,
    vec_env::VecEnv,
};
use ferroflow_runtime::FlowInferencePolicy;
use gen_burn::BurnFpoBackend;
use std::{
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};

const LANES: usize = 64;
const HORIZON: usize = 200;
const RESET_SEED: u64 = 100001;
const NOISE_SEED: u64 = 200001;

fn import_actor(p: FlowInferencePolicy, cfg: &Config) -> VelocityNet {
    let mut actor = VelocityNet::new(&mut Rng::new(0), p.obs_dim, p.chunk_dim, cfg.hidden_dim);
    assert_eq!(actor.net.layers.len(), p.layers.len());
    for (dst, src) in actor.net.layers.iter_mut().zip(p.layers) {
        assert_eq!((dst.in_dim, dst.out_dim), (src.in_dim, src.out_dim));
        assert_eq!(dst.w.len(), src.w.len());
        assert_eq!(dst.b.len(), src.b.len());
        dst.w = src.w;
        dst.b = src.b;
    }
    actor
}

fn save_actor(actor: &VelocityNet, path: &Path) {
    let mut file = BufWriter::new(std::fs::File::create(path).expect("create actor snapshot"));
    file.write_all(b"FFP1").unwrap();
    for n in [actor.obs_dim, actor.act_dim, actor.net.layers.len()] {
        file.write_all(&(n as u64).to_le_bytes()).unwrap();
    }
    for l in &actor.net.layers {
        for n in [l.in_dim, l.out_dim] {
            file.write_all(&(n as u64).to_le_bytes()).unwrap();
        }
        for &x in l.w.iter().chain(&l.b) {
            assert!(x.is_finite());
            file.write_all(&x.to_le_bytes()).unwrap();
        }
    }
    file.flush().unwrap();
}

fn evaluate(actor: &VelocityNet, cfg: &Config, episodes: usize) -> Vec<f64> {
    let mut envs: Vec<_> = (0..episodes)
        .map(|_| Pendulum::new(HORIZON as u32))
        .collect();
    let mut obs = Vec::with_capacity(episodes * actor.obs_dim);
    let mut noise_rng: Vec<_> = (0..episodes)
        .map(|i| Rng::new(NOISE_SEED + i as u64))
        .collect();
    let mut returns = vec![0.; episodes];
    for (i, env) in envs.iter_mut().enumerate() {
        obs.extend(Env::reset(env, &mut Rng::new(RESET_SEED + i as u64)));
        assert_eq!(env.obs_dim(), actor.obs_dim);
        assert_eq!(env.act_dim(), actor.act_dim);
    }
    let bounds = envs[0].act_bound();
    for step in 1..=HORIZON {
        let mut noise = Vec::with_capacity(episodes * actor.act_dim);
        for rng in &mut noise_rng {
            for _ in 0..actor.act_dim {
                noise.push(rng.normal());
            }
        }
        assert!(obs.iter().all(|x| x.is_finite()));
        let raw = actor.decode_from_noise(&obs, episodes, cfg.integration_steps, noise);
        assert_eq!(raw.len(), episodes * actor.act_dim);
        obs.clear();
        for (i, env) in envs.iter_mut().enumerate() {
            let action: Vec<_> = raw[i * actor.act_dim..(i + 1) * actor.act_dim]
                .iter()
                .zip(&bounds)
                .map(|(&a, &b)| {
                    assert!(a.is_finite());
                    a.clamp(-1., 1.) * b
                })
                .collect();
            let (next, reward, terminated, truncated) = env.step_ex(&action);
            assert!(!terminated && truncated == (step == HORIZON));
            assert!(reward.is_finite() && next.iter().all(|x| x.is_finite()));
            returns[i] += f64::from(reward);
            obs.extend(next);
        }
    }
    returns
}

fn native_finite(b: &NativeFpoBackend) -> bool {
    b.velocity
        .net
        .layers
        .iter()
        .chain(&b.critic.layers)
        .all(ferroflow::mlp::Lin::training_state_is_finite)
}

fn train<B: FpoBackend>(
    cfg: &Config,
    episodes: usize,
    eval_every: usize,
    out: &Path,
    create: impl FnOnce(VelocityNet, Net) -> B,
    snapshot: impl Fn(&B) -> VelocityNet,
    finite: impl Fn(&B) -> bool,
) {
    let mut env = VecEnv::new(
        (0..LANES)
            .map(|_| Box::new(Pendulum::new(HORIZON as u32)) as Box<dyn Env>)
            .collect(),
    );
    let mut last_boundary = Instant::now();
    let mut cumulative_train = 0.;
    let mut point_count = 0;
    let report = run_vec_with_backend(
        cfg,
        &mut env,
        true,
        create,
        |backend, steps, updates, average| {
            if steps > 0 {
                cumulative_train += last_boundary.elapsed().as_secs_f64();
            }
            assert!(average.is_finite());
            if steps.is_multiple_of(eval_every) {
                assert!(finite(backend), "nonfinite backend at {steps}");
                let checkpoint_start = Instant::now();
                let actor = snapshot(backend);
                save_actor(&actor, &out.join(format!("actor-{steps}.bin")));
                let checkpoint_s = checkpoint_start.elapsed().as_secs_f64();
                let eval_start = Instant::now();
                let returns = evaluate(&actor, cfg, episodes);
                let eval_s = eval_start.elapsed().as_secs_f64();
                let mean = returns.iter().sum::<f64>() / episodes as f64;
                for (i, r) in returns.iter().enumerate() {
                    println!(
                        "PE36_LEARN_EP,{steps},{},{},{HORIZON},{r:.9},false,true",
                        RESET_SEED + i as u64,
                        NOISE_SEED + i as u64
                    );
                }
                println!("PE36_LEARN_POINT,{steps},{updates},{cumulative_train:.9},{eval_s:.9},{checkpoint_s:.9},{mean:.9}");
                point_count += 1;
            }
            std::io::stdout().flush().unwrap();
            last_boundary = Instant::now();
        },
    );
    assert_eq!(report.transitions, cfg.total_steps);
    assert_eq!(
        report.updates,
        cfg.epochs
            * (LANES * cfg.rollout_steps).div_ceil(cfg.minibatch)
            * (cfg.total_steps / (LANES * cfg.rollout_steps))
    );
    assert_eq!(point_count, cfg.total_steps / eval_every + 1);
    assert!(report.training_seconds > 0. && report.average_return.is_finite());
    println!(
        "PE36_LEARN_DONE,{},{},{point_count},{:.9},{:.9}",
        report.transitions, report.updates, report.training_seconds, report.average_return
    );
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    assert!(
        args.len() == 3 || (args.len() == 4 && args[3] == "--smoke"),
        "usage: fpo_gpu_learning native|flex|wgpu|wgpu-batched|wgpu-resident SEED OUT [--smoke]"
    );
    let mode = &args[0];
    let seed: u64 = args[1].parse().unwrap();
    let out = Path::new(&args[2]);
    std::fs::create_dir_all(out).unwrap();
    let smoke = args.len() == 4;
    let total_steps = if smoke { 8192 } else { 204800 };
    let episodes = if smoke { 2 } else { 30 };
    let eval_every = if smoke { 4096 } else { 20480 };
    let cfg = Config {
        seed,
        total_steps,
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
    println!("PE36_LEARN_CONFIG,{mode},{seed},{total_steps},{episodes},{eval_every},{LANES},{},{},{},{},{},{},{},{:?}",cfg.rollout_steps,cfg.minibatch,cfg.epochs,cfg.num_mc,cfg.group_size,cfg.integration_steps,cfg.hidden_dim,cfg.surrogate);
    match mode.as_str() {
        "native" => train(
            &cfg,
            episodes,
            eval_every,
            out,
            NativeFpoBackend::new,
            |b| b.velocity.clone(),
            native_finite,
        ),
        "flex" => {
            let d = Device::flex();
            train(
                &cfg,
                episodes,
                eval_every,
                out,
                |v, c| BurnFpoBackend::new(&cfg, v, c, &d),
                |b| import_actor(b.actor_snapshot(), &cfg),
                BurnFpoBackend::parameters_are_finite,
            );
        }
        #[cfg(feature = "wgpu")]
        "wgpu" | "wgpu-batched" | "wgpu-resident" => {
            let d = Device::wgpu(DeviceKind::IntegratedGpu(0));
            train(
                &cfg,
                episodes,
                eval_every,
                out,
                |v, c| {
                    let backend = BurnFpoBackend::new(&cfg, v, c, &d);
                    match mode.as_str() {
                        "wgpu-batched" => backend.with_batched_rollout(),
                        "wgpu-resident" => backend.with_resident_updates(),
                        _ => backend,
                    }
                },
                |b| import_actor(b.actor_snapshot(), &cfg),
                BurnFpoBackend::parameters_are_finite,
            );
        }
        _ => panic!("unsupported backend {mode}"),
    }
}
