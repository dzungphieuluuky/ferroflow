mod env;
mod mlp;
mod ppo;

use ppo::Config;
use crate::env::{Pendulum, Rng};
use crate::mlp::ActorCritic;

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
    if arg_value("--probe").is_some() {
        let mut rng = Rng::new(cfg.seed);
        let net = ActorCritic::new(&mut rng);
        let mut env = Pendulum::new(200);
        let mut obs = env.reset(&mut rng);
        for i in 0..12 {
            let (a, _lp, mean, val) = net.act(&mut rng, obs);
            println!("step{} obs={:?} mean={:.3} act={:.3} val={:.3} raw_theta={:.3} raw_omega={:.3}", i, obs, mean, a, val, env.theta, env.omega);
            let (next, _r, _d) = env.step(a);
            obs = next;
        }
        return;
    }
    if let Some(s) = arg_value("--bench") {
        let steps: usize = s.parse().unwrap_or(10_000);
        let (sps, ms) = ppo::bench_single_env(steps, cfg.seed);
        println!("single-env loop: {:.0} steps/s {:.4} ms/step ({} steps)", sps, ms, steps);
        return;
    }
    let final_ret = ppo::run(&cfg);
    println!("final avg episodic return: {:.1}", final_ret);
}
