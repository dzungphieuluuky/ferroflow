//! PE-41 Rust/Burn RL baseline trainer harness for Colab CPU.
//! --list is safe to run locally. Every algorithm selection starts learning.
//! Metrics are collection-episode return, NOT held-out evaluation.
use burn::prelude::Device;
use ferroflow::{
    env::{Env, Pendulum},
    vec_env::VecEnv,
};
use gen_burn::{
    run_burn_a2c, run_burn_c51_cartpole, run_burn_ddpg, run_burn_her_ddpg, run_burn_ppg_cartpole,
    run_burn_qdagger_cartpole, run_burn_recurrent_ppo_cartpole, run_burn_rnd_ppo, run_burn_tqc,
    C51Config, HerConfig, PpgConfig, QdaggerConfig, RecurrentPpoConfig, RndPpoConfig, TqcConfig,
};

const ALGORITHMS: [&str; 9] = [
    "a2c",
    "ddpg",
    "c51",
    "ppg",
    "rnd",
    "qdagger",
    "her",
    "tqc",
    "recurrent-ppo",
];

fn pendulum_vec() -> VecEnv {
    let env: Vec<Box<dyn Env>> = vec![Box::new(Pendulum::new(200))];
    VecEnv::new(env)
}

#[path = "shared/toy_reach.rs"]
mod toy_reach;
use toy_reach::ToyReach;

fn train(algo: &str, seed: u64, steps: usize, device: &Device) -> f32 {
    match algo {
        "a2c" => {
            let cfg = ferroflow::ppo::Config {
                seed,
                total_steps: steps,
                rollout_steps: 128,
                norm_reward: false,
                ..Default::default()
            };
            let mut env = pendulum_vec();
            run_burn_a2c(&cfg, &mut env, device)
        }
        "ddpg" => {
            let cfg = ferroflow::td3::Config {
                seed,
                total_steps: steps,
                learning_starts: 500,
                batch_size: 64,
                ..Default::default()
            };
            let mut env = Pendulum::new(200);
            run_burn_ddpg(&cfg, &mut env, device)
        }
        "c51" => run_burn_c51_cartpole(
            &C51Config {
                seed,
                total_steps: steps,
                learning_starts: 500,
                batch_size: 64,
                ..Default::default()
            },
            device,
        ),
        "ppg" => run_burn_ppg_cartpole(
            &PpgConfig {
                seed,
                total_steps: steps,
                ..Default::default()
            },
            device,
        ),
        "rnd" => {
            let cfg = RndPpoConfig {
                ppo: ferroflow::ppo::Config {
                    seed,
                    total_steps: steps,
                    rollout_steps: 128,
                    minibatch: 64,
                    norm_reward: false,
                    ..Default::default()
                },
                ..Default::default()
            };
            run_burn_rnd_ppo(&cfg, &mut pendulum_vec(), device)
        }
        "qdagger" => {
            // Stabilization heuristic for pipeline demonstration only.
            // Replace with an independently trained/frozen expert for QDagger
            // learning-quality validation.
            let teacher = |obs: &[f32]| {
                let control = 2.0 * obs[2] + 0.4 * obs[3] + 0.05 * obs[0] + 0.1 * obs[1];
                [-control, control]
            };
            run_burn_qdagger_cartpole(
                &QdaggerConfig {
                    seed,
                    total_steps: steps,
                    learning_starts: 500,
                    batch_size: 64,
                    ..Default::default()
                },
                device,
                teacher,
            )
        }
        "her" => {
            let cfg = HerConfig {
                ddpg: ferroflow::td3::Config {
                    seed,
                    total_steps: steps,
                    learning_starts: 500,
                    batch_size: 64,
                    ..Default::default()
                },
                future_goals_per_transition: 4,
            };
            run_burn_her_ddpg(&cfg, &mut ToyReach::new(), device)
        }
        "tqc" => {
            let cfg = TqcConfig {
                seed,
                total_steps: steps,
                learning_starts: 500,
                batch_size: 64,
                ..Default::default()
            };
            run_burn_tqc(&cfg, &mut Pendulum::new(200), device)
        }
        "recurrent-ppo" => run_burn_recurrent_ppo_cartpole(
            &RecurrentPpoConfig {
                seed,
                total_steps: steps,
                ..Default::default()
            },
            device,
        ),
        _ => panic!("unknown PE41 algorithm {algo}; use --list"),
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut algo = String::new();
    let (mut seed, mut steps) = (1u64, 50_000usize);
    let mut device_name = String::from("cpu");
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--list" => {
                println!("{}", ALGORITHMS.join("\n"));
                return;
            }
            "--algo" => algo = args.next().expect("--algo requires a name"),
            "--device" => device_name = args.next().expect("--device requires cpu or cuda"),
            "--seed" => {
                seed = args
                    .next()
                    .expect("--seed requires an integer")
                    .parse()
                    .expect("invalid seed")
            }
            "--steps" => {
                steps = args
                    .next()
                    .expect("--steps requires a positive integer")
                    .parse()
                    .expect("invalid step count")
            }
            _ => panic!("unknown argument {arg}; use --list"),
        }
    }
    assert!(steps > 0, "step budget must be positive");
    if matches!(algo.as_str(), "ddpg" | "her" | "c51" | "qdagger" | "tqc") {
        assert!(steps > 500, "replay algorithms require --steps > 500");
    }
    assert!(
        ALGORITHMS.contains(&algo.as_str()),
        "choose --algo from --list"
    );
    let device = match device_name.as_str() {
        "cpu" => Device::flex(),
        #[cfg(feature = "cuda")]
        "cuda" => Device::cuda(0),
        #[cfg(not(feature = "cuda"))]
        "cuda" => panic!("CUDA support not compiled; enable feature cuda"),
        _ => panic!("unknown device {device_name}; use cpu or cuda"),
    };
    println!("PE41_START algorithm={algo} seed={seed} steps={steps} device={device_name}");
    let mean_training_return = train(&algo, seed, steps, &device);
    assert!(
        mean_training_return.is_finite(),
        "nonfinite training return"
    );
    println!("PE41_RESULT algorithm={algo} seed={seed} steps={steps} mean_collection_return={mean_training_return:.6}");
}
