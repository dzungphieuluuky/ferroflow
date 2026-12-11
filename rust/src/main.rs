use ferroflow::env::{Env, Pendulum, Rng};
use ferroflow::mlp::ActorCritic;
use ferroflow::ppo::{self, Config};

fn arg_value(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1usize;
    while i != args.len() {
        if args[i] == name {
            if i + 1 != args.len() {
                return Some(args[i + 1].clone());
            }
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
    cfg.load_checkpoint = arg_value("--load");
    cfg.save_checkpoint = arg_value("--save");
    let env_name = arg_value("--env").unwrap_or_else(|| "pendulum".to_string());
    if arg_value("--probe").is_some() {
        let mut rng = Rng::new(cfg.seed);
        let net = ActorCritic::new(&mut rng, 2, 1, vec![2.0]);
        let mut env = Pendulum::new(200);
        let mut obs = env.reset(&mut rng);
        for i in 0..12 {
            let (a, _lp, mean, val) = net.act(&mut rng, &obs);
            println!("step{} obs={:?} mean={:.3} act={:.3} val={:.3} raw_theta={:.3} raw_omega={:.3}", i, obs, mean[0], a[0], val, env.theta, env.omega);
            let (next, _r, _d) = env.step(a[0]);
            obs = next;
        }
        return;
    }
    if let Some(s) = arg_value("--vec-bench-par") {
        let batch_steps: usize = s.parse().unwrap_or(10_000);
        let n_envs: usize = arg_value("--envs").and_then(|v| v.parse().ok()).unwrap_or(8);
        let mut envs: Vec<Box<dyn Env>> = Vec::new();
        for _ in 0..n_envs {
            envs.push(boxed_env(&env_name));
        }
        let (sps, ms) = ferroflow::vec_env::bench_batch_par(envs, batch_steps, cfg.seed);
        println!("vec-env-par {} envs: {:.0} env-steps/s {:.4} ms/batch-step ({} batch steps)", n_envs, sps, ms, batch_steps);
        return;
    }
    if let Some(s) = arg_value("--vec-bench") {
        let batch_steps: usize = s.parse().unwrap_or(10_000);
        let n_envs: usize = arg_value("--envs").and_then(|v| v.parse().ok()).unwrap_or(8);
        let mut envs: Vec<Box<dyn Env>> = Vec::new();
        for _ in 0..n_envs {
            envs.push(boxed_env(&env_name));
        }
        let (sps, ms) = ferroflow::vec_env::bench_batch(envs, batch_steps, cfg.seed);
        println!("vec-env {} envs: {:.0} env-steps/s {:.4} ms/batch-step ({} batch steps)", n_envs, sps, ms, batch_steps);
        return;
    }
    if arg_value("--vec-train").is_some() {
        cfg.parallel_steps = arg_value("--par").is_some();
        let n_envs: usize = arg_value("--envs").and_then(|v| v.parse().ok()).unwrap_or(8);
        let mut envs: Vec<Box<dyn Env>> = Vec::new();
        for _ in 0..n_envs {
            envs.push(boxed_env(&env_name));
        }
        let mut venv = ferroflow::vec_env::VecEnv::new(envs);
        let final_ret = ppo::run_vec(&cfg, &mut venv);
        println!("final avg episodic return: {:.1}", final_ret);
        return;
    }
    let mut env = boxed_env(&env_name);
    if let Some(s) = arg_value("--bench") {
        let steps: usize = s.parse().unwrap_or(10_000);
        let (sps, ms) = ppo::bench_single_env(&mut *env, steps, cfg.seed);
        println!("single-env loop: {:.0} steps/s {:.4} ms/step ({} steps)", sps, ms, steps);
        return;
    }
    let final_ret = ppo::run(&cfg, &mut *env);
    println!("final avg episodic return: {:.1}", final_ret);
}
