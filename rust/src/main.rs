use ferroflow::env::{Env, Pendulum, Rng};
use ferroflow::mlp::ActorCritic;
use ferroflow::ppo::{self, Config};

fn has_flag(name: &str) -> bool {
    std::env::args().skip(1).any(|a| a == name)
}

fn arg_value(name: &str) -> Option<String> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == name {
            return Some(
                args.next()
                    .unwrap_or_else(|| panic!("missing value for {name}")),
            );
        }
        if let Some(value) = arg.strip_prefix(name).and_then(|s| s.strip_prefix('=')) {
            return Some(value.to_owned());
        }
    }
    None
}

fn option<T: std::str::FromStr>(name: &str, default: T) -> T {
    arg_value(name)
        .map(|v| {
            v.parse()
                .unwrap_or_else(|_| panic!("invalid value for {name}"))
        })
        .unwrap_or(default)
}

fn environments(name: &str, count: usize) -> Vec<Box<dyn Env>> {
    #[cfg(feature = "mujoco")]
    if matches!(name, "hopper" | "halfcheetah" | "walker2d" | "ant") {
        use ferroflow::hopper::{load_shared_model, Ant, HalfCheetah, Hopper, Walker2d};
        let xml = arg_value("--xml").unwrap_or_else(|| {
            let asset = if name == "halfcheetah" {
                "half_cheetah"
            } else {
                name
            };
            format!("{}/assets/{asset}.xml", env!("CARGO_MANIFEST_DIR"))
        });
        let model = load_shared_model(&xml).expect("load shared mujoco xml");
        return (0..count)
            .map(|_| match name {
                "hopper" => Box::new(Hopper::from_shared(model.clone())) as Box<dyn Env>,
                "halfcheetah" => Box::new(HalfCheetah::from_shared(model.clone())) as Box<dyn Env>,
                "walker2d" => Box::new(Walker2d::from_shared(model.clone())) as Box<dyn Env>,
                "ant" => Box::new(Ant::from_shared(model.clone())) as Box<dyn Env>,
                _ => unreachable!(),
            })
            .collect();
    }
    (0..count).map(|_| boxed_env(name)).collect()
}

fn train(
    name: &str,
    scalar: impl FnOnce(&mut dyn Env) -> f32,
    vector: impl FnOnce(&mut ferroflow::vec_env::VecEnv, bool) -> f32,
) {
    let ret = if has_flag("--vec-train") {
        let mut env = ferroflow::vec_env::VecEnv::new(environments(name, option("--envs", 8)));
        vector(&mut env, has_flag("--par"))
    } else {
        scalar(&mut *boxed_env(name))
    };
    println!("final avg episodic return: {:.1}", ret);
}

fn boxed_env(name: &str) -> Box<dyn Env> {
    if name == "pendulum" {
        return Box::new(Pendulum::new(200));
    }
    if name == "privileged_pendulum" {
        return Box::new(ferroflow::env::PrivilegedPendulum::new(200));
    }
    #[cfg(not(feature = "mujoco"))]
    panic!("{name} env needs build with --features mujoco");
    #[cfg(feature = "mujoco")]
    {
        use ferroflow::hopper::{Ant, HalfCheetah, Hopper, Walker2d};
        let xml = arg_value("--xml").unwrap_or_else(|| {
            let asset = if name == "halfcheetah" {
                "half_cheetah"
            } else {
                name
            };
            format!("{}/assets/{asset}.xml", env!("CARGO_MANIFEST_DIR"))
        });
        match name {
            "hopper" => Box::new(Hopper::new(&xml).expect("load hopper xml")),
            "halfcheetah" => Box::new(HalfCheetah::new(&xml).expect("load halfcheetah xml")),
            "walker2d" => Box::new(Walker2d::new(&xml).expect("load walker2d xml")),
            "ant" => Box::new(Ant::new(&xml).expect("load ant xml")),
            _ => unreachable!(),
        }
    }
}

const BOOL_FLAGS: &[&str] = &[
    "--bench-suite",
    "--clip-vloss",
    "--eval-only",
    "--keep-decoder",
    "--norm-obs",
    "--layer-norm",
    "--no-layer-norm",
    "--ortho-init",
    "--par",
    "--probe",
    "--rslrl",
    "--vec-train",
];

const VALUE_FLAGS: &[&str] = &[
    "--activation",
    "--algo",
    "--bench",
    "--cfm-weight",
    "--desired-kl",
    "--ent-coef",
    "--env",
    "--envs",
    "--epochs",
    "--gamma",
    "--hidden",
    "--hidden-dims",
    "--integration-steps",
    "--load",
    "--lr",
    "--minibatch",
    "--qf3-alpha",
    "--reward-scale",
    "--rollout",
    "--save",
    "--seed",
    "--seeds",
    "--steps",
    "--success-metric",
    "--target-kl",
    "--utd",
    "--vec-bench",
    "--vec-bench-par",
    "--vrpi-alpha",
    "--xml",
];

fn validate_cli_args() {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if BOOL_FLAGS.contains(&arg.as_str()) {
            continue;
        }
        if VALUE_FLAGS.contains(&arg.as_str()) {
            let value = args
                .next()
                .unwrap_or_else(|| panic!("missing value for {arg}"));
            assert!(
                !value.starts_with("--"),
                "missing value for {arg} (got flag {value})"
            );
            continue;
        }
        if let Some((flag, _)) = arg.split_once('=') {
            if VALUE_FLAGS.contains(&flag) {
                continue;
            }
        }
        panic!("unknown CLI flag: {arg}");
    }
}

fn main() {
    validate_cli_args();
    let mut cfg = Config::default();
    cfg.total_steps = option("--steps", cfg.total_steps);
    cfg.seed = option("--seed", cfg.seed);
    cfg.lr = option("--lr", cfg.lr);
    cfg.gamma = option("--gamma", cfg.gamma);
    cfg.rollout_steps = option("--rollout", cfg.rollout_steps);
    cfg.epochs = option("--epochs", cfg.epochs);
    cfg.minibatch = option("--minibatch", cfg.minibatch);
    cfg.ent_coef = option("--ent-coef", cfg.ent_coef);
    if has_flag("--rslrl") {
        cfg.actor_hidden = vec![512, 256, 128];
        cfg.critic_hidden = vec![512, 256, 128];
        cfg.activation = ferroflow::mlp::Activation::ELU;
        cfg.desired_kl = Some(0.01);
        cfg.target_kl = None;
        cfg.norm_obs = true;
        cfg.norm_reward = false;
        cfg.ortho_init = true;
        cfg.clip_vloss = true;
    }
    if let Some(s) = arg_value("--hidden-dims") {
        let dims: Vec<usize> = s
            .split(',')
            .map(|p| p.trim().parse::<usize>().expect("invalid --hidden-dims"))
            .collect();
        assert!(!dims.is_empty() && dims.iter().all(|&d| d > 0));
        cfg.actor_hidden = dims.clone();
        cfg.critic_hidden = dims;
    }
    if let Some(s) = arg_value("--activation") {
        cfg.activation = match s.as_str() {
            "tanh" => ferroflow::mlp::Activation::Tanh,
            "relu" => ferroflow::mlp::Activation::ReLU,
            "silu" => ferroflow::mlp::Activation::SiLU,
            "elu" => ferroflow::mlp::Activation::ELU,
            _ => panic!("unknown --activation {s}"),
        };
    }
    if has_flag("--layer-norm") {
        cfg.layer_norm = true;
    }
    if has_flag("--no-layer-norm") {
        cfg.layer_norm = false;
    }
    if has_flag("--clip-vloss") {
        cfg.clip_vloss = true;
    }
    if has_flag("--norm-obs") {
        cfg.norm_obs = true;
    }
    if has_flag("--ortho-init") {
        cfg.ortho_init = true;
    }
    if let Some(s) = arg_value("--target-kl") {
        let value = s
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite() && *v > 0.)
            .expect("--target-kl requires a finite positive value");
        cfg.target_kl = Some(value);
    }
    if let Some(s) = arg_value("--desired-kl") {
        let value = s
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite() && *v > 0.)
            .expect("--desired-kl requires a finite positive value");
        cfg.desired_kl = Some(value);
    }
    cfg.load_checkpoint = arg_value("--load");
    cfg.save_checkpoint = arg_value("--save");
    let algo = arg_value("--algo").unwrap_or_else(|| "ppo".to_string());
    let env_name = arg_value("--env").unwrap_or_else(|| {
        if algo == "dqn" {
            "cartpole"
        } else {
            "pendulum"
        }
        .to_owned()
    });
    let valid_env = if algo == "dqn" {
        env_name == "cartpole"
    } else {
        matches!(
            env_name.as_str(),
            "pendulum" | "privileged_pendulum" | "hopper" | "halfcheetah" | "walker2d" | "ant"
        )
    };
    assert!(valid_env, "invalid --env {env_name} for --algo {algo}");
    match algo.as_str() {
        "vrpi" => {
            use ferroflow::{fpo::VelocityNet, vrpi};
            assert!(
                !has_flag("--vec-train"),
                "VRPI uses single-environment verification windows"
            );
            let mut env = boxed_env(&env_name);
            let mut c = vrpi::Config {
                seed: cfg.seed,
                ..Default::default()
            };
            if let Some(v) = arg_value("--steps") {
                c.steps = v.parse().expect("invalid steps");
            }
            if let Some(v) = arg_value("--lr") {
                c.lr = v.parse().expect("invalid lr");
            }
            if let Some(v) = arg_value("--vrpi-alpha") {
                c.alpha = v.parse().expect("invalid clip");
            }
            if let Some(v) = arg_value("--reward-scale") {
                c.reward_scale = v.parse().expect("invalid reward scale");
            }
            c.allow_decoder_switch = !has_flag("--keep-decoder");
            c.success_metric = has_flag("--success-metric");
            let (base, scale) = if let Some(path) = cfg.load_checkpoint {
                VelocityNet::load_flow(std::path::Path::new(&path), env.obs_dim(), env.act_dim())
                    .expect("load pretrained flow")
            } else {
                let mut warm = ferroflow::qf3::Config::default();
                warm.td3.seed = c.seed;
                warm.td3.total_steps = 8192;
                println!("Pretraining QF3 for 8192 additional steps");
                (ferroflow::qf3::train_flow(&warm, &mut *env).1, 1.)
            };
            c.initial_scale = scale;
            let before = vrpi::evaluate(&c, &mut *env, &base, scale, 32);
            if has_flag("--eval-only") {
                println!("vrpi heldout {before:.3} scale {scale}");
                return;
            }
            let result = vrpi::train(&c, &mut *env, &base);
            let after = vrpi::evaluate(&c, &mut *env, &result.flow, result.noise_scale, 32);
            println!("vrpi steps {} heldout before {before:.3} after {after:.3} gain {:.3} accepts {} restarts {} scale {}",c.steps,after-before,result.accepts,result.restarts,result.noise_scale);
            if let Some(path) = cfg.save_checkpoint {
                result
                    .flow
                    .save_flow(std::path::Path::new(&path), result.noise_scale)
                    .expect("save deployment");
            }
            return;
        }
        "dqn" => {
            let mut dcfg = ferroflow::dqn::Config::default();
            dcfg.total_steps = option("--steps", dcfg.total_steps);
            dcfg.seed = option("--seed", dcfg.seed);
            dcfg.lr = option("--lr", dcfg.lr);
            dcfg.hidden = option("--hidden", dcfg.hidden);
            if has_flag("--no-layer-norm") {
                dcfg.layer_norm = false;
            }
            let ret = ferroflow::dqn::run_cartpole(&dcfg);
            println!("final avg episodic return: {:.1}", ret);
            return;
        }
        "td3" | "qf3" => {
            let mut tcfg = ferroflow::td3::Config::default();
            tcfg.total_steps = option("--steps", tcfg.total_steps);
            tcfg.seed = option("--seed", tcfg.seed);
            tcfg.lr = option("--lr", tcfg.lr);
            tcfg.hidden = option("--hidden", tcfg.hidden);
            tcfg.utd_ratio = option("--utd", tcfg.utd_ratio);
            if has_flag("--no-layer-norm") {
                tcfg.layer_norm = false;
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
            train(
                &env_name,
                |env| {
                    if let Some(q) = &flow {
                        let (score, policy) = ferroflow::qf3::train_flow(q, env);
                        if let Some(path) = arg_value("--save") {
                            policy
                                .save_flow(std::path::Path::new(&path), 1.)
                                .expect("save QF3 flow");
                        }
                        score
                    } else {
                        ferroflow::td3::run(&tcfg, env)
                    }
                },
                |env, par| match &flow {
                    Some(q) => ferroflow::qf3::run_vec(q, env, par),
                    None => ferroflow::td3::run_vec(&tcfg, env, par),
                },
            );
            return;
        }
        "sac" => {
            let mut scfg = ferroflow::sac::Config::default();
            scfg.total_steps = option("--steps", scfg.total_steps);
            scfg.seed = option("--seed", scfg.seed);
            scfg.policy_lr = option("--lr", scfg.policy_lr);
            scfg.hidden = option("--hidden", scfg.hidden);
            scfg.utd_ratio = option("--utd", scfg.utd_ratio);
            if has_flag("--no-layer-norm") {
                scfg.layer_norm = false;
            }
            train(
                &env_name,
                |env| ferroflow::sac::run(&scfg, env),
                |env, par| ferroflow::sac::run_vec(&scfg, env, par),
            );
            return;
        }
        "fpo" | "fpo_pp" | "fpo++" => {
            let mut fcfg = ferroflow::fpo::Config::for_env(algo != "fpo", env_name == "pendulum");
            fcfg.total_steps = option("--steps", fcfg.total_steps);
            fcfg.seed = option("--seed", fcfg.seed);
            fcfg.lr = option("--lr", fcfg.lr);
            fcfg.rollout_steps = option("--rollout", fcfg.rollout_steps);
            if has_flag("--norm-obs") {
                fcfg.norm_obs = true;
            }
            train(
                &env_name,
                |env| ferroflow::fpo::run(&fcfg, env),
                |env, par| ferroflow::fpo::run_vec(&fcfg, env, par),
            );
            return;
        }
        "ppo" => {}
        _ => panic!("unknown --algo {algo}"),
    }
    if has_flag("--bench-suite") {
        let steps: usize = option("--steps", 16_384);
        let seeds: usize = option("--seeds", 3);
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
                        let envs = environments(&env_name, 8);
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
                        let envs = environments(&env_name, 8);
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
    for (flag, label, bench) in [
        (
            "--vec-bench-par",
            "vec-env-par",
            ferroflow::vec_env::bench_batch_par as fn(_, _, _) -> _,
        ),
        ("--vec-bench", "vec-env", ferroflow::vec_env::bench_batch),
    ] {
        if let Some(s) = arg_value(flag) {
            let steps = s
                .parse()
                .unwrap_or_else(|_| panic!("invalid value for {flag}"));
            let n = option("--envs", 8);
            let (sps, ms) = bench(environments(&env_name, n), steps, cfg.seed);
            println!("{label} {n} envs: {sps:.0} env-steps/s {ms:.4} ms/batch-step ({steps} batch steps)");
            return;
        }
    }
    if has_flag("--vec-train") {
        cfg.parallel_steps = has_flag("--par");
        let count: usize = option("--envs", 8);
        cfg.validate(count)
            .unwrap_or_else(|e| panic!("invalid PPO config: {e}"));
        let envs = environments(&env_name, count);
        let mut venv = ferroflow::vec_env::VecEnv::new(envs);
        let final_ret = ppo::run_vec(&cfg, &mut venv);
        println!("final avg episodic return: {:.1}", final_ret);
        return;
    }
    let mut env = boxed_env(&env_name);
    if let Some(s) = arg_value("--bench") {
        let steps: usize = s
            .parse()
            .unwrap_or_else(|_| panic!("invalid value for --bench"));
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
