use ferroflow::env::{Env, Pendulum, Rng};
use ferroflow::mlp::ActorCritic;
use ferroflow::ppo::{self, Config};

fn has_flag(name: &str) -> bool {
    std::env::args().skip(1).any(|a| a == name)
}

fn arg_value(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1usize;
    while i != args.len() {
        if args[i] == name && i + 1 != args.len() {
            return Some(args[i + 1].clone());
        }
        i += 1;
    }
    None
}

fn boxed_env(name: &str) -> Box<dyn Env> {
    match name {
        "hopper" => {
            #[cfg(feature = "mujoco")]
            {
                let xml = arg_value("--xml")
                    .unwrap_or_else(|| format!("{}/assets/hopper.xml", env!("CARGO_MANIFEST_DIR")));
                Box::new(ferroflow::hopper::Hopper::new(&xml).expect("load hopper xml"))
            }
            #[cfg(not(feature = "mujoco"))]
            {
                panic!("hopper env needs build with --features mujoco")
            }
        }
        "halfcheetah" => {
            #[cfg(feature = "mujoco")]
            {
                let xml = arg_value("--xml").unwrap_or_else(|| {
                    format!("{}/assets/half_cheetah.xml", env!("CARGO_MANIFEST_DIR"))
                });
                Box::new(ferroflow::hopper::HalfCheetah::new(&xml).expect("load halfcheetah xml"))
            }
            #[cfg(not(feature = "mujoco"))]
            {
                panic!("halfcheetah env needs build with --features mujoco")
            }
        }
        "walker2d" => {
            #[cfg(feature = "mujoco")]
            {
                let xml = arg_value("--xml").unwrap_or_else(|| {
                    format!("{}/assets/walker2d.xml", env!("CARGO_MANIFEST_DIR"))
                });
                Box::new(ferroflow::hopper::Walker2d::new(&xml).expect("load walker2d xml"))
            }
            #[cfg(not(feature = "mujoco"))]
            {
                panic!("walker2d env needs build with --features mujoco")
            }
        }
        "ant" => {
            #[cfg(feature = "mujoco")]
            {
                let xml = arg_value("--xml")
                    .unwrap_or_else(|| format!("{}/assets/ant.xml", env!("CARGO_MANIFEST_DIR")));
                Box::new(ferroflow::hopper::Ant::new(&xml).expect("load ant xml"))
            }
            #[cfg(not(feature = "mujoco"))]
            {
                panic!("ant env needs build with --features mujoco")
            }
        }
        _ => Box::new(Pendulum::new(200)),
    }
}

fn main() {
    let mut cfg = Config::default();
    if let Some(s) = arg_value("--steps") {
        cfg.total_steps = s.parse().unwrap_or(cfg.total_steps);
    }
    if let Some(s) = arg_value("--seed") {
        cfg.seed = s.parse().unwrap_or(cfg.seed);
    }
    if let Some(s) = arg_value("--lr") {
        cfg.lr = s.parse().unwrap_or(cfg.lr);
    }
    if let Some(s) = arg_value("--gamma") {
        cfg.gamma = s.parse().unwrap_or(cfg.gamma);
    }
    if let Some(s) = arg_value("--rollout") {
        cfg.rollout_steps = s.parse().unwrap_or(cfg.rollout_steps);
    }
    if let Some(s) = arg_value("--epochs") {
        cfg.epochs = s.parse().unwrap_or(cfg.epochs);
    }
    if let Some(s) = arg_value("--minibatch") {
        cfg.minibatch = s.parse().unwrap_or(cfg.minibatch);
    }
    if let Some(s) = arg_value("--ent-coef") {
        cfg.ent_coef = s.parse().unwrap_or(cfg.ent_coef);
    }
    if has_flag("--clip-vloss") {
        cfg.clip_vloss = true;
    }
    if let Some(s) = arg_value("--target-kl") {
        cfg.target_kl = s.parse::<f32>().ok().filter(|v| *v > 0.0);
    }
    cfg.load_checkpoint = arg_value("--load");
    cfg.save_checkpoint = arg_value("--save");
    let env_name = arg_value("--env").unwrap_or_else(|| "pendulum".to_string());
    if has_flag("--gpu-bench") {
        #[cfg(feature = "gpu")]
        {
            ferroflow::gpu_backend::run_gpu_bench();
            return;
        }
        #[cfg(not(feature = "gpu"))]
        {
            panic!("--gpu-bench requires build with --features gpu");
        }
    }
    let algo = arg_value("--algo").unwrap_or_else(|| "ppo".to_string());
    match algo.as_str() {
        "dqn" => {
            let mut dcfg = ferroflow::dqn::Config::default();
            if let Some(s) = arg_value("--steps") {
                dcfg.total_steps = s.parse().unwrap_or(dcfg.total_steps);
            }
            if let Some(s) = arg_value("--seed") {
                dcfg.seed = s.parse().unwrap_or(dcfg.seed);
            }
            if let Some(s) = arg_value("--lr") {
                dcfg.lr = s.parse().unwrap_or(dcfg.lr);
            }
            let ret = ferroflow::dqn::run_cartpole(&dcfg);
            println!("final avg episodic return: {:.1}", ret);
            return;
        }
        "td3" | "qf3" => {
            let mut tcfg = ferroflow::td3::Config::default();
            if let Some(s) = arg_value("--steps") {
                tcfg.total_steps = s.parse().unwrap_or(tcfg.total_steps);
            }
            if let Some(s) = arg_value("--seed") {
                tcfg.seed = s.parse().unwrap_or(tcfg.seed);
            }
            if let Some(s) = arg_value("--lr") {
                tcfg.lr = s.parse().unwrap_or(tcfg.lr);
            }
            let flow = (algo == "qf3").then(|| {
                let mut q = ferroflow::qf3::Config {
                    td3: tcfg.clone(),
                    ..Default::default()
                };
                if let Some(v) = arg_value("--qf3-alpha") {
                    q.alpha = v.parse().expect("invalid --qf3-alpha");
                }
                if let Some(v) = arg_value("--cfm-weight") {
                    q.cfm_weight = v.parse().expect("invalid --cfm-weight");
                }
                if let Some(v) = arg_value("--integration-steps") {
                    q.integration_steps = v.parse().expect("invalid --integration-steps");
                }
                q
            });
            let ret = if has_flag("--vec-train") {
                let n_envs: usize = arg_value("--envs")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(8);
                let envs: Vec<Box<dyn Env>> = (0..n_envs).map(|_| boxed_env(&env_name)).collect();
                let mut venv = ferroflow::vec_env::VecEnv::new(envs);
                if let Some(q) = flow {
                    ferroflow::qf3::run_vec(&q, &mut venv, has_flag("--par"))
                } else {
                    ferroflow::td3::run_vec(&tcfg, &mut venv, has_flag("--par"))
                }
            } else {
                let mut env = boxed_env(&env_name);
                if let Some(q) = flow {
                    ferroflow::qf3::run(&q, &mut *env)
                } else {
                    ferroflow::td3::run(&tcfg, &mut *env)
                }
            };
            println!("final avg episodic return: {:.1}", ret);
            return;
        }
        "sac" => {
            let mut scfg = ferroflow::sac::Config::default();
            if let Some(s) = arg_value("--steps") {
                scfg.total_steps = s.parse().unwrap_or(scfg.total_steps);
            }
            if let Some(s) = arg_value("--seed") {
                scfg.seed = s.parse().unwrap_or(scfg.seed);
            }
            if let Some(s) = arg_value("--lr") {
                scfg.policy_lr = s.parse().unwrap_or(scfg.policy_lr);
            }
            let ret = if has_flag("--vec-train") {
                let n_envs: usize = arg_value("--envs")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(8);
                let envs: Vec<Box<dyn Env>> = (0..n_envs).map(|_| boxed_env(&env_name)).collect();
                let mut venv = ferroflow::vec_env::VecEnv::new(envs);
                ferroflow::sac::run_vec(&scfg, &mut venv, has_flag("--par"))
            } else {
                let mut env = boxed_env(&env_name);
                ferroflow::sac::run(&scfg, &mut *env)
            };
            println!("final avg episodic return: {:.1}", ret);
            return;
        }
        "fpo" | "fpo_pp" | "fpo++" => {
            let mut fcfg = ferroflow::fpo::Config::for_env(algo != "fpo", env_name == "pendulum");
            if let Some(s) = arg_value("--steps") {
                fcfg.total_steps = s.parse().unwrap_or(fcfg.total_steps);
            }
            if let Some(s) = arg_value("--seed") {
                fcfg.seed = s.parse().unwrap_or(fcfg.seed);
            }
            if let Some(s) = arg_value("--lr") {
                fcfg.lr = s.parse().unwrap_or(fcfg.lr);
            }
            if let Some(s) = arg_value("--rollout") {
                fcfg.rollout_steps = s.parse().unwrap_or(fcfg.rollout_steps);
            }
            let ret = if has_flag("--vec-train") {
                let n_envs: usize = arg_value("--envs")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(8);
                let envs: Vec<Box<dyn Env>> = (0..n_envs).map(|_| boxed_env(&env_name)).collect();
                let mut venv = ferroflow::vec_env::VecEnv::new(envs);
                ferroflow::fpo::run_vec(&fcfg, &mut venv, has_flag("--par"))
            } else {
                let mut env = boxed_env(&env_name);
                ferroflow::fpo::run(&fcfg, &mut *env)
            };
            println!("final avg episodic return: {:.1}", ret);
            return;
        }
        _ => {}
    }
    if has_flag("--bench-suite") {
        let steps: usize = arg_value("--steps")
            .and_then(|v| v.parse().ok())
            .unwrap_or(16_384);
        let seeds: usize = arg_value("--seeds")
            .and_then(|v| v.parse().ok())
            .unwrap_or(3);
        println!("algo,env,seed,steps,return,elapsed_s,steps_per_s");
        for algo_name in ["ppo", "td3", "sac", "qf3", "fpo", "fpo++"] {
            for s in 1..=(seeds as u64) {
                let t0 = std::time::Instant::now();
                let ret = match algo_name {
                    "ppo" => {
                        let c = Config {
                            seed: s,
                            total_steps: steps,
                            rollout_steps: 128,
                            parallel_steps: env_name != "pendulum",
                            ..Default::default()
                        };
                        let envs: Vec<Box<dyn Env>> =
                            (0..8).map(|_| boxed_env(&env_name)).collect();
                        let mut venv = ferroflow::vec_env::VecEnv::new(envs);
                        ppo::run_vec(&c, &mut venv)
                    }
                    "td3" => {
                        let c = ferroflow::td3::Config {
                            seed: s,
                            total_steps: steps,
                            ..Default::default()
                        };
                        let mut env = boxed_env(&env_name);
                        ferroflow::td3::run(&c, &mut *env)
                    }
                    "qf3" => {
                        let c = ferroflow::qf3::Config {
                            td3: ferroflow::td3::Config {
                                seed: s,
                                total_steps: steps,
                                ..Default::default()
                            },
                            ..Default::default()
                        };
                        ferroflow::qf3::run(&c, &mut *boxed_env(&env_name))
                    }
                    "sac" => {
                        let c = ferroflow::sac::Config {
                            seed: s,
                            total_steps: steps,
                            ..Default::default()
                        };
                        let mut env = boxed_env(&env_name);
                        ferroflow::sac::run(&c, &mut *env)
                    }
                    "fpo" | "fpo++" => {
                        let c = ferroflow::fpo::Config {
                            seed: s,
                            total_steps: steps,
                            rollout_steps: 128,
                            ..ferroflow::fpo::Config::for_env(
                                algo_name == "fpo++",
                                env_name == "pendulum",
                            )
                        };
                        let envs: Vec<Box<dyn Env>> =
                            (0..8).map(|_| boxed_env(&env_name)).collect();
                        let mut venv = ferroflow::vec_env::VecEnv::new(envs);
                        ferroflow::fpo::run_vec(&c, &mut venv, env_name != "pendulum")
                    }
                    _ => 0.0,
                };
                let dt = t0.elapsed().as_secs_f64();
                println!(
                    "{},{},{},{},{:.2},{:.2},{:.0}",
                    algo_name,
                    env_name,
                    s,
                    steps,
                    ret,
                    dt,
                    steps as f64 / dt
                );
            }
        }
        return;
    }
    if has_flag("--probe") {
        let mut rng = Rng::new(cfg.seed);
        let net = ActorCritic::new(&mut rng, 3, 1, vec![2.0]);
        let mut env = Pendulum::new(200);
        let mut obs = env.reset(&mut rng);
        for i in 0..12 {
            let (a, _lp, mean, val) = net.act(&mut rng, &obs);
            println!(
                "step{} obs={:?} mean={:.3} act={:.3} val={:.3} raw_theta={:.3} raw_omega={:.3}",
                i, obs, mean[0], a[0], val, env.theta, env.omega
            );
            let (next, _r, _d) = env.step(a[0]);
            obs = next;
        }
        return;
    }
    if let Some(s) = arg_value("--vec-bench-par") {
        let batch_steps: usize = s.parse().unwrap_or(10_000);
        let n_envs: usize = arg_value("--envs")
            .and_then(|v| v.parse().ok())
            .unwrap_or(8);
        let mut envs: Vec<Box<dyn Env>> = Vec::new();
        for _ in 0..n_envs {
            envs.push(boxed_env(&env_name));
        }
        let (sps, ms) = ferroflow::vec_env::bench_batch_par(envs, batch_steps, cfg.seed);
        println!(
            "vec-env-par {} envs: {:.0} env-steps/s {:.4} ms/batch-step ({} batch steps)",
            n_envs, sps, ms, batch_steps
        );
        return;
    }
    if let Some(s) = arg_value("--vec-bench") {
        let batch_steps: usize = s.parse().unwrap_or(10_000);
        let n_envs: usize = arg_value("--envs")
            .and_then(|v| v.parse().ok())
            .unwrap_or(8);
        let mut envs: Vec<Box<dyn Env>> = Vec::new();
        for _ in 0..n_envs {
            envs.push(boxed_env(&env_name));
        }
        let (sps, ms) = ferroflow::vec_env::bench_batch(envs, batch_steps, cfg.seed);
        println!(
            "vec-env {} envs: {:.0} env-steps/s {:.4} ms/batch-step ({} batch steps)",
            n_envs, sps, ms, batch_steps
        );
        return;
    }
    if has_flag("--vec-train") {
        cfg.parallel_steps = has_flag("--par");
        let n_envs: usize = arg_value("--envs")
            .and_then(|v| v.parse().ok())
            .unwrap_or(8);
        let mut envs: Vec<Box<dyn Env>> = Vec::new();
        for _ in 0..n_envs {
            envs.push(boxed_env(&env_name));
        }
        let mut venv = ferroflow::vec_env::VecEnv::new(envs);
        let final_ret = if arg_value("--backend").as_deref() == Some("gpu") {
            #[cfg(feature = "gpu")]
            {
                let mut rng = Rng::new(cfg.seed);
                let mut gbe = ferroflow::gpu_backend::WgpuBackend::new(
                    &mut rng,
                    venv.obs_dim(),
                    venv.act_dim(),
                    venv.act_bound(),
                )
                .expect("init WgpuBackend");
                println!("using gpu backend: {}", gbe.device_summary());
                ppo::run_vec_with_backend(&cfg, &mut venv, &mut gbe, &mut rng)
            }
            #[cfg(not(feature = "gpu"))]
            {
                panic!("--backend gpu requires build with --features gpu")
            }
        } else {
            ppo::run_vec(&cfg, &mut venv)
        };
        println!("final avg episodic return: {:.1}", final_ret);
        return;
    }
    let mut env = boxed_env(&env_name);
    if let Some(s) = arg_value("--bench") {
        let steps: usize = s.parse().unwrap_or(10_000);
        let (sps, ms) = ppo::bench_single_env(&mut *env, steps, cfg.seed);
        println!(
            "single-env loop: {:.0} steps/s {:.4} ms/step ({} steps)",
            sps, ms, steps
        );
        return;
    }
    let final_ret = ppo::run(&cfg, &mut *env);
    println!("final avg episodic return: {:.1}", final_ret);
}
