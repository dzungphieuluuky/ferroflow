//! Matched native PPO diagnostic. The minibatch changes optimizer steps per rollout.
use ferroflow::{
    backend::StdBackend,
    env::{Env, Pendulum, Rng},
    ppo,
    vec_env::VecEnv,
};
use std::{fs, path::Path};
fn main() {
    let out = std::env::args().nth(1).expect("output directory");
    let out = Path::new(&out);
    fs::create_dir_all(out).unwrap();
    std::thread::scope(|scope| {
        for seed in 21..=25 {
            scope.spawn(move || {
                for mb in [256, 64] {
                    let cfg = ppo::Config {
                        seed,
                        lr: 0.0005,
                        total_steps: 102400,
                        rollout_steps: 128,
                        update: ferroflow::backend::PpoHyperparams {
                            minibatch: mb,
                            ..Default::default()
                        },
                        ..Default::default()
                    };
                    let mut env = VecEnv::new(
                        (0..8)
                            .map(|_| Box::new(Pendulum::new(200)) as Box<dyn Env>)
                            .collect(),
                    );
                    let mut rng = Rng::new(seed);
                    let mut backend = StdBackend::new(&mut rng, 3, 1, env.act_bound());
                    let mut csv = String::from("steps,updates,training,heldout\n");
                    ppo::run_vec_observed(&cfg, &mut env, &mut backend, &mut rng, |b, s, avg| {
                        if !s.is_multiple_of(10240) {
                            return;
                        }
                        let returns = ferroflow::evaluation::evaluate(1000001, |obs, noise| {
                            ferroflow::backend::ActBatchOut::sample(
                                b,
                                noise,
                                ferroflow::env::ObsBatch {
                                    actor: obs,
                                    critic: None,
                                    batch_size: ferroflow::evaluation::EPISODES,
                                },
                            )
                            .actions
                        });
                        let heldout = returns.iter().sum::<f64>() / returns.len() as f64;
                        assert!(heldout.is_finite() && avg.is_finite());
                        csv.push_str(&format!("{s},{},{avg},{heldout}\n", b.optimizer.steps()));
                    });
                    fs::write(out.join(format!("control-{seed}-{mb}.csv")), csv).unwrap();
                }
            });
        }
    });
}
