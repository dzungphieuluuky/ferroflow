//! W7 paired learning evaluation. Training and evaluation use independent RNGs.
//! Run with the mujoco feature. Arguments: SEED XML OUTPUT_DIR [--smoke].
use ferroflow::{
    backend::{PolicyBackend, StdBackend},
    env::{Env, Rng},
    hopper::HalfCheetah,
    ppo::{self, Config},
    vec_env::VecEnv,
};
use std::{path::Path, time::Instant};

const EVAL_SEED_START: u64 = 100001;
const EVAL_HORIZON: usize = 1000;
const EVAL_INTERVAL: usize = 100000;

#[derive(Debug, PartialEq)]
struct Episode {
    seed: u64,
    steps: usize,
    reward: f64,
    terminated: bool,
    truncated: bool,
}

fn evaluate(policy: &StdBackend, env: &mut dyn Env, seed: u64) -> Episode {
    let mut rng = Rng::new(seed);
    let mut obs = env.reset(&mut rng);
    let bounds = env.act_bound();
    assert_eq!(policy.obs_dim(), env.obs_dim());
    assert_eq!(policy.act_dim(), env.act_dim());
    assert_eq!(policy.act_bound(), bounds.as_slice());
    assert!(bounds.iter().all(|v| v.is_finite() && *v > 0.0));
    let mut reward = 0.0f64;
    for steps in 1..=EVAL_HORIZON {
        assert!(
            obs.iter().all(|v| v.is_finite()),
            "invalid evaluation observation"
        );
        let input = if let Some(norm) = &policy.obs_norm {
            norm.normalize(&obs)
        } else {
            obs.clone()
        };
        let mut action = policy.net.actor.forward_eval(&input, 1);
        assert_eq!(action.len(), bounds.len());
        assert!(
            action.iter().all(|v| v.is_finite()),
            "invalid evaluation action"
        );
        for (a, &bound) in action.iter_mut().zip(&bounds) {
            *a = a.clamp(-bound, bound);
        }
        let (next, r, terminated, truncated) = env.step_ex(&action);
        assert!(
            r.is_finite() && next.iter().all(|v| v.is_finite()),
            "invalid evaluation transition"
        );
        reward += r as f64;
        obs = next;
        if terminated || truncated || steps == EVAL_HORIZON {
            assert!(reward.is_finite());
            return Episode {
                seed,
                steps,
                reward,
                terminated,
                truncated: truncated || (!terminated && steps == EVAL_HORIZON),
            };
        }
    }
    unreachable!()
}

fn check_policy(policy: &StdBackend) {
    assert!(policy.adam_t.is_finite() && policy.adam_t >= 1.0);
    assert!(
        policy.net.parameters_and_optimizer_are_finite(),
        "nonfinite policy or optimizer state"
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(
        args.len() >= 3,
        "usage: w7_ppo SEED XML OUTPUT_DIR [--smoke] [--improved]"
    );
    let seed: u64 = args[0].parse().expect("training seed");
    let xml = &args[1];
    let out = Path::new(&args[2]);
    std::fs::create_dir_all(out).expect("create checkpoint directory");
    let flags = &args[3..];
    for flag in flags {
        assert!(
            matches!(flag.as_str(), "--smoke" | "--improved"),
            "unknown flag: {flag}"
        );
    }
    let smoke = flags.iter().any(|f| f == "--smoke");
    let improved = flags.iter().any(|f| f == "--improved");
    let total_steps = if smoke { 8320 } else { 1000000 };
    let episodes = if smoke { 2 } else { 30 };
    let (n_envs, rollout_steps, minibatch, epochs, target_kl) = if improved {
        (8, 256, 64, 10, None)
    } else {
        (64, 128, 256, 4, Some(0.02))
    };
    let cfg = Config {
        seed,
        total_steps,
        rollout_steps,
        minibatch,
        epochs,
        target_kl,
        norm_obs: improved,
        ortho_init: improved,
        clip_vloss: improved,
        parallel_steps: true,
        ..Default::default()
    };
    let envs: Vec<Box<dyn Env>> = (0..n_envs)
        .map(|_| {
            Box::new(HalfCheetah::new(xml).expect("load training environment")) as Box<dyn Env>
        })
        .collect();
    let mut train_env = VecEnv::new(envs);
    let mut eval_env = HalfCheetah::new(xml).expect("load evaluation environment");
    let mut train_rng = Rng::new(seed);
    let mut policy = if cfg.ortho_init {
        StdBackend::new_orthogonal(
            &mut train_rng,
            train_env.obs_dim(),
            train_env.act_dim(),
            train_env.act_bound(),
        )
    } else {
        StdBackend::new(
            &mut train_rng,
            train_env.obs_dim(),
            train_env.act_dim(),
            train_env.act_bound(),
        )
    };
    #[cfg(feature = "gemm-diagnostics")]
    {
        let mode = std::env::var("FERROFLOW_W7_GEMM_PHASE").unwrap_or_else(|_| "full".into());
        let (rollout, update) = match mode.as_str() {
            "off" => (false, false),
            "update" => (false, true),
            "rollout" => (true, false),
            "full" => (true, true),
            _ => panic!("unknown GEMM diagnostic mode: {mode}"),
        };
        policy.set_gemm_phases(rollout, update);
        println!("W7_DIAG_MODE,{mode}");
    }
    let mut next_eval = EVAL_INTERVAL;
    let mut last_steps = 0usize;
    let mut points = 0usize;
    println!(
        "W7_CONFIG,{seed},{total_steps},{n_envs},{},{},{},{episodes},{}",
        cfg.rollout_steps,
        cfg.minibatch,
        cfg.epochs,
        cfg!(feature = "gemm")
    );
    let rolling_return = ppo::run_vec_timed(
        &cfg,
        &mut train_env,
        &mut policy,
        &mut train_rng,
        |policy, steps, train_s| {
            check_policy(policy);
            last_steps = steps;
            if steps != 0 && steps < next_eval && steps != total_steps {
                return;
            }
            while next_eval <= steps {
                next_eval += EVAL_INTERVAL;
            }
            let t = Instant::now();
            let mut sum = 0.0;
            for j in 0..episodes {
                let ep = evaluate(policy, &mut eval_env, EVAL_SEED_START + j as u64);
                sum += ep.reward;
                println!(
                    "W7_EP,{steps},{},{},{:.9},{},{}",
                    ep.seed, ep.steps, ep.reward, ep.terminated, ep.truncated
                );
            }
            let mean = sum / episodes as f64;
            let eval_s = t.elapsed().as_secs_f64();
            let checkpoint_start = Instant::now();
            let checkpoint = out.join(format!("checkpoint-{steps}.bin"));
            assert!(!checkpoint.exists(), "refusing to overwrite checkpoint");
            policy
                .save_checkpoint(&checkpoint)
                .expect("save evaluation checkpoint");
            let checkpoint_s = checkpoint_start.elapsed().as_secs_f64();
            println!(
                "W7_POINT,{steps},{train_s:.9},{eval_s:.9},{checkpoint_s:.9},{mean:.9},{:.0}",
                policy.adam_t - 1.0
            );
            points += 1;
        },
    );
    assert_eq!(last_steps, total_steps);
    assert!(rolling_return.is_finite());
    println!(
        "W7_DONE,{last_steps},{points},{rolling_return:.9},{:.0}",
        policy.adam_t - 1.0
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferroflow::env::Pendulum;

    #[test]
    fn halfcheetah_evaluation_is_repeatable() {
        let xml = format!("{}/assets/half_cheetah.xml", env!("CARGO_MANIFEST_DIR"));
        let mut env = HalfCheetah::new(&xml).expect("load evaluation environment");
        let mut rng = Rng::new(42);
        let policy = StdBackend::new(&mut rng, env.obs_dim(), env.act_dim(), env.act_bound());
        let first = evaluate(&policy, &mut env, EVAL_SEED_START);
        let _ = evaluate(&policy, &mut env, EVAL_SEED_START + 1);
        let repeated = evaluate(&policy, &mut env, EVAL_SEED_START);
        assert_eq!(first, repeated);
        assert_eq!(first.steps, 1000);
        assert!(!first.terminated && first.truncated);
    }

    #[test]
    fn evaluation_is_repeatable_with_independent_reset_seeds() {
        let mut env = Pendulum::new(200);
        let mut rng = Rng::new(42);
        let policy = StdBackend::new(&mut rng, env.obs_dim(), env.act_dim(), env.act_bound());
        let first = evaluate(&policy, &mut env, EVAL_SEED_START);
        let _ = evaluate(&policy, &mut env, EVAL_SEED_START + 1);
        let repeated = evaluate(&policy, &mut env, EVAL_SEED_START);
        assert_eq!(first, repeated);
        assert_eq!(first.steps, 200);
        assert!(first.reward.is_finite());
    }
}
