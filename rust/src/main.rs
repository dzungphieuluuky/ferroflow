use ferroflow::env::{ActionRef, Env, ObsMut, Pendulum, Rng};
use ferroflow::mlp::ActorCritic;
use ferroflow::ppo::{self, Config};
use ferroflow::{dqn, fpo, sac, td3};

enum Algorithm {
    Ppo(Config),
    A2c(ppo::A2cConfig),
    Dqn(dqn::Config),
    Td3(td3::Config),
    Sac(sac::Config),
    Fpo(fpo::Config),
}
fn flow_mode(name: &str) -> fpo::FpoMode {
    match name {
        "fpo" => fpo::FpoMode::Standard(Default::default()),
        "fpo_pp" | "fpo++" => fpo::FpoMode::PlusPlus(Default::default()),
        _ => unreachable!(),
    }
}
const BOOL_FLAGS: &[&str] = &[
    "--bench-suite",
    "--clip-vloss",
    "--norm-obs",
    "--layer-norm",
    "--no-layer-norm",
    "--ortho-init",
    "--par",
    "--probe",
    "--rslrl",
    "--vec-train",
];

struct Args(std::collections::BTreeMap<String, String>);
impl Args {
    fn parse(mut args: impl Iterator<Item = String>) -> Self {
        let mut fields = std::collections::BTreeMap::new();
        while let Some(arg) = args.next() {
            let (flag, value) = if BOOL_FLAGS.contains(&arg.as_str()) {
                (arg, String::new())
            } else if let Some((flag, value)) = arg.split_once('=') {
                assert!(!BOOL_FLAGS.contains(&flag), "unexpected value for {flag}");
                (flag.to_owned(), value.to_owned())
            } else {
                let value = args
                    .next()
                    .filter(|s| !s.starts_with("--"))
                    .unwrap_or_else(|| panic!("missing value or unknown flag {arg}"));
                (arg, value)
            };
            fields.entry(flag).or_insert(value);
        }
        Self(fields)
    }
    fn has_flag(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }
    fn flag(&mut self, name: &str) -> bool {
        self.0.remove(name).is_some()
    }
    fn arg_value(&mut self, name: &str) -> Option<String> {
        self.0.remove(name)
    }
    fn option<T: std::str::FromStr>(&mut self, name: &str, default: T) -> T {
        self.arg_value(name)
            .map(|v| {
                if matches!(name, "--lr" | "--clip-eps") {
                    assert!(
                        v.parse::<f32>().is_ok_and(|x| x.is_finite() && x > 0.),
                        "{name} requires a finite positive value"
                    );
                }
                v.parse()
                    .unwrap_or_else(|_| panic!("invalid value for {name}"))
            })
            .unwrap_or(default)
    }
    fn environments(&self, name: &str, count: usize) -> Vec<Box<dyn Env>> {
        #[cfg(feature = "mujoco")]
        if matches!(name, "hopper" | "halfcheetah" | "walker2d" | "ant") {
            use ferroflow::hopper::{load_shared_model, Ant, HalfCheetah, Hopper, Walker2d};
            let xml = self.0.get("--xml").cloned().unwrap_or_else(|| {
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
                    "halfcheetah" => {
                        Box::new(HalfCheetah::from_shared(model.clone())) as Box<dyn Env>
                    }
                    "walker2d" => Box::new(Walker2d::from_shared(model.clone())) as Box<dyn Env>,
                    "ant" => Box::new(Ant::from_shared(model.clone())) as Box<dyn Env>,
                    _ => unreachable!(),
                })
                .collect();
        }
        (0..count).map(|_| self.boxed_env(name)).collect()
    }

    fn train(
        &mut self,
        name: &str,
        scalar: impl FnOnce(&mut dyn Env) -> f32,
        vector: impl FnOnce(&mut ferroflow::vec_env::VecEnv, bool) -> f32,
    ) {
        let ret = if self.has_flag("--vec-train") {
            let count = self.option("--envs", 8);
            let mut env = ferroflow::vec_env::VecEnv::new(self.environments(name, count));
            vector(&mut env, self.has_flag("--par"))
        } else {
            scalar(&mut *self.boxed_env(name))
        };
        println!("final avg episodic return: {:.1}", ret);
    }

    fn boxed_env(&self, name: &str) -> Box<dyn Env> {
        if name == "cartpole" {
            return Box::new(ferroflow::env::CartPole::new(500));
        }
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
            let xml = self.0.get("--xml").cloned().unwrap_or_else(|| {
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

    fn layer_norm(&mut self, enabled: &mut bool) {
        if self.flag("--layer-norm") {
            *enabled = true;
        }
        if self.flag("--no-layer-norm") {
            *enabled = false;
        }
    }
    fn on_policy<M>(&mut self, cfg: &mut ppo::PolicyConfig<M>, rslrl: bool) {
        cfg.total_steps = self.option("--steps", cfg.total_steps);
        cfg.seed = self.option("--seed", cfg.seed);
        cfg.lr = self.option("--lr", cfg.lr);
        cfg.gamma = self.option("--gamma", cfg.gamma);
        cfg.rollout_steps = self.option("--rollout", cfg.rollout_steps);
        cfg.ent_coef = self.option("--ent-coef", cfg.ent_coef);
        if rslrl {
            cfg.actor_hidden = vec![512, 256, 128];
            cfg.critic_hidden = vec![512, 256, 128];
            cfg.activation = ferroflow::mlp::Activation::Elu;
            cfg.norm_obs = true;
            cfg.norm_reward = false;
            cfg.ortho_init = true;
        }
        if let Some(s) = self.arg_value("--hidden-dims") {
            let dims: Vec<usize> = s
                .split(',')
                .map(|p| p.trim().parse::<usize>().expect("invalid --hidden-dims"))
                .collect();
            assert!(!dims.is_empty() && dims.iter().all(|&d| d > 0));
            cfg.actor_hidden = dims.clone();
            cfg.critic_hidden = dims;
        }
        if let Some(s) = self.arg_value("--activation") {
            cfg.activation = match s.as_str() {
                "tanh" => ferroflow::mlp::Activation::Tanh,
                "relu" => ferroflow::mlp::Activation::Relu,
                "silu" => ferroflow::mlp::Activation::Silu,
                "elu" => ferroflow::mlp::Activation::Elu,
                _ => panic!("unknown --activation {s}"),
            };
        }
        self.layer_norm(&mut cfg.layer_norm);

        if self.flag("--norm-obs") {
            cfg.norm_obs = true;
        }
        if self.flag("--ortho-init") {
            cfg.ortho_init = true;
        }
        cfg.load_checkpoint = self.arg_value("--load");
        cfg.save_checkpoint = self.arg_value("--save");
    }
    // Each parser consumes its options. Only execution flags may remain.
    fn algorithm(&mut self, algo: &str, env_name: &str) -> Algorithm {
        let selected = match algo {
            "dqn" => {
                let mut dcfg = ferroflow::dqn::Config::default();
                dcfg.total_steps = self.option("--steps", dcfg.total_steps);
                dcfg.seed = self.option("--seed", dcfg.seed);
                dcfg.gamma = self.option("--gamma", dcfg.gamma);
                dcfg.lr = self.option("--lr", dcfg.lr);
                dcfg.hidden = self.option("--hidden", dcfg.hidden);
                self.layer_norm(&mut dcfg.layer_norm);
                Algorithm::Dqn(dcfg)
            }
            "td3" => {
                let mut tcfg = ferroflow::td3::Config::default();
                tcfg.total_steps = self.option("--steps", tcfg.total_steps);
                tcfg.seed = self.option("--seed", tcfg.seed);
                tcfg.gamma = self.option("--gamma", tcfg.gamma);
                tcfg.lr = self.option("--lr", tcfg.lr);
                tcfg.hidden = self.option("--hidden", tcfg.hidden);
                tcfg.utd_ratio = self.option("--utd", tcfg.utd_ratio);
                self.layer_norm(&mut tcfg.layer_norm);
                Algorithm::Td3(tcfg)
            }
            "sac" => {
                let mut scfg = ferroflow::sac::Config::default();
                scfg.total_steps = self.option("--steps", scfg.total_steps);
                scfg.seed = self.option("--seed", scfg.seed);
                scfg.gamma = self.option("--gamma", scfg.gamma);
                scfg.policy_lr = self.option("--lr", scfg.policy_lr);
                scfg.hidden = self.option("--hidden", scfg.hidden);
                scfg.utd_ratio = self.option("--utd", scfg.utd_ratio);
                self.layer_norm(&mut scfg.layer_norm);
                Algorithm::Sac(scfg)
            }
            "fpo" | "fpo_pp" | "fpo++" => {
                let mut fcfg =
                    ferroflow::fpo::Config::for_env(flow_mode(algo), env_name == "pendulum");
                fcfg.total_steps = self.option("--steps", fcfg.total_steps);
                fcfg.seed = self.option("--seed", fcfg.seed);
                fcfg.gamma = self.option("--gamma", fcfg.gamma);
                fcfg.lr = self.option("--lr", fcfg.lr);
                fcfg.rollout_steps = self.option("--rollout", fcfg.rollout_steps);
                fcfg.hidden_dim = self.option("--hidden", fcfg.hidden_dim);
                fcfg.clip = self.option("--clip-eps", fcfg.clip);
                fcfg.epochs = self.option("--epochs", fcfg.epochs);
                fcfg.minibatch = self.option("--minibatch", fcfg.minibatch);
                if self.flag("--norm-obs") {
                    fcfg.norm_obs = true;
                }
                Algorithm::Fpo(fcfg)
            }
            "a2c" => {
                let mut cfg = ppo::A2cConfig::default();
                self.on_policy(&mut cfg, false);
                Algorithm::A2c(cfg)
            }
            "ppo" => {
                let mut cfg = Config::default();
                let preset = self.flag("--rslrl");
                self.on_policy(&mut cfg, preset);
                if preset {
                    cfg.update.desired_kl = Some(0.01);
                    cfg.update.target_kl = None;
                    cfg.update.clip_vloss = true;
                }
                cfg.update.clip_vloss |= self.flag("--clip-vloss");
                cfg.update.epochs = self.option("--epochs", cfg.update.epochs);
                cfg.update.minibatch = self.option("--minibatch", cfg.update.minibatch);
                cfg.update.clip = self.option("--clip-eps", cfg.update.clip);
                if let Some(s) = self.arg_value("--target-kl") {
                    let value = s
                        .parse::<f32>()
                        .ok()
                        .filter(|v| v.is_finite() && *v > 0.)
                        .expect("--target-kl requires a finite positive value");
                    cfg.update.target_kl = Some(value);
                }
                if let Some(s) = self.arg_value("--desired-kl") {
                    let value = s
                        .parse::<f32>()
                        .ok()
                        .filter(|v| v.is_finite() && *v > 0.)
                        .expect("--desired-kl requires a finite positive value");
                    cfg.update.desired_kl = Some(value);
                }
                Algorithm::Ppo(cfg)
            }
            _ => panic!("unknown --algo {algo}"),
        };
        for key in self.0.keys() {
            let valid = match key.as_str() {
                "--xml" => matches!(env_name, "hopper" | "halfcheetah" | "walker2d" | "ant"),
                "--vec-train" => algo != "dqn",
                "--par" => self.has_flag("--vec-train"),
                "--envs" => {
                    self.has_flag("--vec-train")
                        || self.has_flag("--vec-bench")
                        || self.has_flag("--vec-bench-par")
                }
                "--seeds" => self.has_flag("--bench-suite"),
                "--bench-suite" | "--probe" | "--bench" | "--vec-bench" | "--vec-bench-par" => {
                    algo == "ppo"
                }
                _ => false,
            };
            assert!(
                valid,
                "unknown or incompatible flag {key} for --algo {algo}"
            );
        }
        selected
    }
}
fn main() {
    let mut args = Args::parse(std::env::args().skip(1));
    let algo = args
        .arg_value("--algo")
        .unwrap_or_else(|| "ppo".to_string());
    let env_name = args.arg_value("--env").unwrap_or_else(|| {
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

    let explicit_steps = args.has_flag("--steps");
    let cfg = match args.algorithm(&algo, &env_name) {
        Algorithm::Ppo(cfg) => cfg,
        Algorithm::A2c(cfg) => return run_policy(&mut args, &env_name, cfg),
        Algorithm::Dqn(cfg) => {
            let ret = dqn::run(&cfg, args.boxed_env(&env_name).as_mut());
            println!("final avg episodic return: {ret:.1}");
            return;
        }
        Algorithm::Td3(cfg) => {
            return args.train(
                &env_name,
                |env| td3::run(&cfg, env),
                |env, par| td3::run_vec(&cfg, env, par),
            )
        }
        Algorithm::Sac(cfg) => {
            return args.train(
                &env_name,
                |env| sac::run(&cfg, env),
                |env, par| sac::run_vec(&cfg, env, par),
            )
        }
        Algorithm::Fpo(cfg) => {
            return args.train(
                &env_name,
                |env| fpo::run(&cfg, env),
                |env, par| fpo::run_vec(&cfg, env, par),
            )
        }
    };
    let seed = cfg.seed;
    if args.has_flag("--bench-suite") {
        let steps: usize = if explicit_steps {
            cfg.total_steps
        } else {
            16_384
        };
        let seeds: usize = args.option("--seeds", 3);
        println!("algo,env,seed,steps,return,elapsed_s,steps_per_s");
        for algo_name in ["ppo", "td3", "sac", "fpo", "fpo++"] {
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
                        let envs = args.environments(&env_name, 8);
                        let mut venv = ferroflow::vec_env::VecEnv::new(envs);
                        ppo::run_vec(&c, &mut venv)
                    }
                    "td3" => {
                        let c = ferroflow::td3::Config {
                            seed: s,
                            total_steps: steps,
                            ..Default::default()
                        };
                        let mut env = args.boxed_env(&env_name);
                        ferroflow::td3::run(&c, &mut *env)
                    }
                    "sac" => {
                        let c = ferroflow::sac::Config {
                            seed: s,
                            total_steps: steps,
                            ..Default::default()
                        };
                        let mut env = args.boxed_env(&env_name);
                        ferroflow::sac::run(&c, &mut *env)
                    }
                    "fpo" | "fpo++" => {
                        let c = ferroflow::fpo::Config {
                            seed: s,
                            total_steps: steps,
                            rollout_steps: 128,
                            ..ferroflow::fpo::Config::for_env(
                                flow_mode(algo_name),
                                env_name == "pendulum",
                            )
                        };
                        let envs = args.environments(&env_name, 8);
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
    if args.has_flag("--probe") {
        let mut rng = Rng::new(seed);
        let net = ActorCritic::new(&mut rng, 3, 1, vec![2.0]);
        let mut env = Pendulum::new(200);
        let mut obs = [0.; 3];
        env.reset(&mut rng, ObsMut::actor_only(&mut obs));
        for i in 0..12 {
            let (a, _lp, mean, val) = net.act(&mut rng, &obs);
            println!(
                "step{} obs={:?} mean={:.3} act={:.3} val={:.3} raw_theta={:.3} raw_omega={:.3}",
                i, obs, mean[0], a[0], val, env.theta, env.omega
            );
            env.step(ActionRef::Continuous(&a), ObsMut::actor_only(&mut obs));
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
        if let Some(s) = args.arg_value(flag) {
            let steps = s
                .parse()
                .unwrap_or_else(|_| panic!("invalid value for {flag}"));
            let n = args.option("--envs", 8);
            let (sps, ms) = bench(args.environments(&env_name, n), steps, seed);
            println!("{label} {n} envs: {sps:.0} env-steps/s {ms:.4} ms/batch-step ({steps} batch steps)");
            return;
        }
    }
    if let Some(s) = args.arg_value("--bench") {
        let mut env = args.boxed_env(&env_name);
        let steps: usize = s
            .parse()
            .unwrap_or_else(|_| panic!("invalid value for --bench"));
        let (sps, ms) = ppo::bench_single_env(&mut *env, steps, seed);
        println!(
            "single-env loop: {:.0} steps/s {:.4} ms/step ({} steps)",
            sps, ms, steps
        );
        return;
    }

    run_policy(&mut args, &env_name, cfg);
}
fn run_policy(
    args: &mut Args,
    env_name: &str,
    mut cfg: ppo::PolicyConfig<impl Copy + Into<ferroflow::backend::OnPolicyUpdate>>,
) {
    if args.has_flag("--vec-train") {
        cfg.parallel_steps = args.has_flag("--par");
        let count: usize = args.option("--envs", 8);
        cfg.validate(count)
            .unwrap_or_else(|e| panic!("invalid PPO config: {e}"));
        let envs = args.environments(env_name, count);
        let mut venv = ferroflow::vec_env::VecEnv::new(envs);
        let final_ret = ppo::run_vec(&cfg, &mut venv);
        println!("final avg episodic return: {:.1}", final_ret);
        return;
    }
    let mut env = args.boxed_env(env_name);
    let final_ret = ppo::run(&cfg, &mut *env);
    println!("final avg episodic return: {:.1}", final_ret);
}

#[cfg(test)]
mod tests {
    use super::*;
    fn parse(algo: &str, flags: &str) -> Algorithm {
        Args::parse(flags.split_whitespace().map(str::to_owned)).algorithm(
            algo,
            if algo == "dqn" {
                "cartpole"
            } else {
                "pendulum"
            },
        )
    }
    #[test]
    fn typed_options_reach_each_algorithm() {
        assert!(
            matches!(parse("ppo","--clip-eps=0.13 --epochs 3"),Algorithm::Ppo(c) if c.update.clip==0.13 && c.update.epochs==3)
        );
        assert!(matches!(parse("a2c","--rollout 7"),Algorithm::A2c(c) if c.rollout_steps==7));
        assert!(
            matches!(parse("fpo","--clip-eps 0.1"),Algorithm::Fpo(c) if matches!(c.mode,fpo::FpoMode::Standard(_)) && c.clip==0.1)
        );
        for name in ["fpo++", "fpo_pp"] {
            assert!(
                matches!(parse(name,"--minibatch 8"),Algorithm::Fpo(c) if matches!(c.mode,fpo::FpoMode::PlusPlus(_)) && c.minibatch==8)
            );
        }
        assert!(matches!(parse("sac","--utd 4"),Algorithm::Sac(c) if c.utd_ratio==4));
        assert!(matches!(parse("td3","--hidden 8"),Algorithm::Td3(c) if c.hidden==8));
        assert!(matches!(parse("dqn","--gamma 0.8"),Algorithm::Dqn(c) if c.gamma==0.8));
    }
}
