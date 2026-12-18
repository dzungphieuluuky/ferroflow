//! PE-41 independent learning-health screen. Run training on the approved Colab host.
//! Fixed evaluation seeds do not touch the training RNG. No throughput claim.
use burn::prelude::Device;
use ferroflow::{
    backend::PolicyBackend,
    env::{CartPole, Env, Pendulum, Rng},
    evaluation,
    vec_env::VecEnv,
};
use gen_burn::{
    run_burn_a2c_observed, run_burn_c51_cartpole_observed, run_burn_ddpg_observed,
    run_burn_her_ddpg_observed, run_burn_ppg_cartpole_observed, run_burn_qdagger_cartpole_observed,
    run_burn_recurrent_ppo_cartpole_observed, run_burn_rnd_ppo_observed, run_burn_tqc_observed,
    C51Config, GoalEnv, HerConfig, PpgConfig, QdaggerConfig, RecurrentPpoConfig, RndPpoConfig,
    TqcConfig,
};

const ALGORITHMS: [&str; 9] = [
    "a2c",
    "c51",
    "ddpg",
    "her",
    "ppg",
    "qdagger",
    "recurrent-ppo",
    "rnd",
    "tqc",
];
const CARTPOLE_EPISODES: usize = 16;
const EVAL_SEED_BASE: u64 = 10_000_000;
const CARTPOLE_PROBES: [[f32; 4]; 4] = [
    [0., 0., 0., 0.],
    [0.01, -0.04, 0.03, -0.02],
    [-0.05, 0.08, -0.02, 0.09],
    [0.2, -0.2, 0.1, -0.1],
];
const PENDULUM_PROBES: [[f32; 3]; 4] = [[1., 0., 0.], [0., 1., 0.], [-1., 0., 0.], [0.6, 0.8, -3.]];
const REACH_PROBES: [[f32; 2]; 4] = [[0., 0.], [0.5, -0.5], [-0.5, 0.5], [0.75, -0.25]];

fn eval_cartpole(offset: u64, mut act: impl FnMut(&[f32], &mut Rng, bool) -> usize) -> Vec<f64> {
    (0..CARTPOLE_EPISODES)
        .map(|i| {
            let mut env = CartPole::new(500);
            let mut init = Rng::new(offset + i as u64);
            let mut actor_rng = Rng::new(offset + 100_000 + i as u64);
            let mut obs = env.reset(&mut init);
            let mut score = 0.;
            for t in 0..500 {
                let action = act(&obs, &mut actor_rng, t == 0);
                assert!(action < 2);
                let (next, reward, done, trunc) = env.step_discrete(action);
                assert!(reward.is_finite() && next.iter().all(|v| v.is_finite()));
                score += f64::from(reward);
                obs = next;
                if done || trunc {
                    break;
                }
            }
            score
        })
        .collect()
}

// Only stateless greedy policies can share this batch without changing RNG order.
fn eval_greedy(offset: u64, mut values: impl FnMut(&[f32]) -> Vec<f32>) -> Vec<f64> {
    let mut lanes: Vec<_> = (0..CARTPOLE_EPISODES)
        .map(|i| {
            let mut env = CartPole::new(500);
            let obs = env.reset(&mut Rng::new(offset + i as u64));
            (i, env, obs)
        })
        .collect();
    let mut scores = vec![0.; CARTPOLE_EPISODES];
    let mut packed = Vec::with_capacity(4 * CARTPOLE_EPISODES);
    while !lanes.is_empty() {
        packed.clear();
        for (_, _, obs) in &lanes {
            packed.extend_from_slice(obs);
        }
        let q = values(&packed);
        assert_eq!(q.len(), 2 * lanes.len());
        assert!(q.iter().all(|v| v.is_finite()));
        let mut rows = q.as_chunks::<2>().0.iter();
        lanes.retain_mut(|(i, env, obs)| {
            let row = rows.next().unwrap();
            let (next, r, term, trunc) = env.step_discrete(usize::from(row[1] > row[0]));
            assert!(r.is_finite() && next.iter().all(|v| v.is_finite()));
            scores[*i] += f64::from(r);
            *obs = next;
            !term && !trunc
        });
    }
    scores
}

#[test]
fn greedy_keeps_episode_order_across_early_exits() {
    let scalar = eval_cartpole(77, |x, _, _| usize::from(x[2] > 0.));
    assert!(scalar.windows(2).any(|p| p[0] != p[1]));
    assert_eq!(
        scalar,
        eval_greedy(77, |xs| xs
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|x| [0., x[2]])
            .collect())
    );
}

fn eval_pendulum(offset: u64, mut act: impl FnMut(&[f32], &mut Rng) -> Vec<f32>) -> Vec<f64> {
    evaluation::evaluate(offset, |obs, rng| act(obs, rng))
}

fn eval_reach(offset: u64, mut act: impl FnMut(&[f32]) -> Vec<f32>) -> Vec<f64> {
    (0..16)
        .map(|i| {
            let mut rng = Rng::new(offset + i);
            let mut env = ToyReach::new();
            let mut state = env.reset_goal(&mut rng);
            let mut score = 0.;
            for _ in 0..50 {
                let packed = [state.observation[0], state.desired_goal[0]];
                let action = act(&packed);
                assert!(action.len() == 1 && action[0].is_finite());
                let next = env.step_goal(&action);
                assert!(next.reward.is_finite());
                score += f64::from(next.reward);
                state = next.state;
                if next.terminated || next.truncated {
                    break;
                }
            }
            score
        })
        .collect()
}

#[path = "shared/toy_reach.rs"]
mod toy_reach;
use toy_reach::ToyReach;

fn mean(v: &[f64]) -> f64 {
    assert!(!v.is_empty() && v.iter().all(|x| x.is_finite()));
    v.iter().sum::<f64>() / v.len() as f64
}

fn probe_l2(a: &[f32], b: &[f32]) -> f64 {
    assert!(!a.is_empty() && a.len() == b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| f64::from(x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}

struct Snapshot {
    steps: usize,
    updates: usize,
    last_loss: f32,
    episodes: Vec<f64>,
    probe: Vec<f32>,
}

#[derive(Default)]
struct Record {
    initial: Option<(f64, Vec<f32>)>,
    final_step: usize,
    final_updates: usize,
}

impl Record {
    fn report(&mut self, algorithm: &str, seed: u64, snapshot: Snapshot) {
        let Snapshot {
            steps,
            updates,
            last_loss,
            episodes,
            probe,
        } = snapshot;
        assert!(last_loss.is_finite());
        assert!(!probe.is_empty() && probe.iter().all(|p| p.is_finite()));
        let value = mean(&episodes);
        let (initial_return, initial_probe) =
            self.initial.get_or_insert_with(|| (value, probe.clone()));
        let delta = probe_l2(initial_probe, &probe);
        let gain = value - *initial_return;
        let variance =
            episodes.iter().map(|v| (v - value).powi(2)).sum::<f64>() / episodes.len() as f64;
        assert!(variance.is_finite() && delta.is_finite());
        println!("PE41_HEALTH algorithm={algorithm} seed={seed} steps={steps} updates={updates} eval_return={value:.6} eval_gain={gain:.6} eval_sd={:.6} probe_l2={delta:.8} last_loss={last_loss:.6} episodes={}", variance.sqrt(), episodes.len());
        self.final_step = steps;
        self.final_updates = updates;
    }
    fn done(&self, algorithm: &str, seed: u64, steps: usize) {
        assert_eq!(self.final_step, steps, "missing final health checkpoint");
        assert!(self.final_updates > 0, "no optimizer steps recorded");
        println!(
            "PE41_HEALTH_DONE algorithm={algorithm} seed={seed} steps={steps} updates={}",
            self.final_updates
        );
    }
}

fn qdagger_teacher(obs: &[f32]) -> [f32; 2] {
    let control = 2.0 * obs[2] + 0.4 * obs[3] + 0.05 * obs[0] + 0.1 * obs[1];
    [-control, control]
}

fn health(algo: &str, seed: u64, steps: usize, eval_every: usize, device: &Device) {
    let heldout_seed = EVAL_SEED_BASE + seed * 1_000;
    let mut record = Record::default();
    match algo {
        "ddpg" => {
            let cfg = ferroflow::td3::Config {
                seed,
                total_steps: steps,
                learning_starts: 500,
                batch_size: 64,
                ..Default::default()
            };
            run_burn_ddpg_observed(
                &cfg,
                &mut Pendulum::new(200),
                device,
                eval_every,
                |m, t, updates, loss| {
                    let episodes = eval_pendulum(heldout_seed, |obs, _| m.actions(obs));
                    let probe = m.actions(&PENDULUM_PROBES.concat());
                    record.report(
                        algo,
                        seed,
                        Snapshot {
                            steps: t,
                            updates,
                            last_loss: loss,
                            episodes,
                            probe,
                        },
                    );
                },
            );
        }
        "tqc" => {
            let cfg = TqcConfig {
                seed,
                total_steps: steps,
                learning_starts: 500,
                batch_size: 64,
                ..Default::default()
            };
            run_burn_tqc_observed(
                &cfg,
                &mut Pendulum::new(200),
                device,
                eval_every,
                |m, t, updates, loss| {
                    let episodes =
                        eval_pendulum(heldout_seed, |obs, _| m.deterministic_actions(obs));
                    let probe = m.deterministic_actions(&PENDULUM_PROBES.concat());
                    record.report(
                        algo,
                        seed,
                        Snapshot {
                            steps: t,
                            updates,
                            last_loss: loss,
                            episodes,
                            probe,
                        },
                    );
                },
            );
        }
        "c51" => {
            let cfg = C51Config {
                seed,
                total_steps: steps,
                learning_starts: 500,
                batch_size: 64,
                ..Default::default()
            };
            run_burn_c51_cartpole_observed(&cfg, device, eval_every, |m, t, updates, loss| {
                let episodes = eval_greedy(heldout_seed, |obs| m.values(obs));
                let probe = m.values(&CARTPOLE_PROBES.concat());
                record.report(
                    algo,
                    seed,
                    Snapshot {
                        steps: t,
                        updates,
                        last_loss: loss,
                        episodes,
                        probe,
                    },
                );
            });
        }
        "qdagger" => {
            let cfg = QdaggerConfig {
                seed,
                total_steps: steps,
                learning_starts: 500,
                batch_size: 64,
                ..Default::default()
            };
            run_burn_qdagger_cartpole_observed(
                &cfg,
                device,
                qdagger_teacher,
                eval_every,
                |m, t, updates, loss| {
                    let episodes = eval_greedy(heldout_seed, |obs| m.q_values(obs));
                    let probe = m.q_values(&CARTPOLE_PROBES.concat());
                    record.report(
                        algo,
                        seed,
                        Snapshot {
                            steps: t,
                            updates,
                            last_loss: loss,
                            episodes,
                            probe,
                        },
                    );
                },
            );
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
            run_burn_her_ddpg_observed(
                &cfg,
                &mut ToyReach::new(),
                device,
                eval_every,
                |m, t, updates, loss| {
                    let episodes = eval_reach(heldout_seed, |obs| m.actions(obs));
                    let probe = m.actions(&REACH_PROBES.concat());
                    record.report(
                        algo,
                        seed,
                        Snapshot {
                            steps: t,
                            updates,
                            last_loss: loss,
                            episodes,
                            probe,
                        },
                    );
                },
            );
        }
        "ppg" => {
            let cfg = PpgConfig {
                seed,
                total_steps: steps,
                ..Default::default()
            };
            run_burn_ppg_cartpole_observed(&cfg, device, eval_every, |m, t, updates, loss| {
                let episodes = eval_cartpole(heldout_seed, |obs, rng, _| m.act(obs, rng).0);
                let mut rng = Rng::new(0xabc123);
                let probe = CARTPOLE_PROBES
                    .iter()
                    .flat_map(|o| {
                        let (a, lp, v) = m.act(o, &mut rng);
                        [a as f32, lp, v]
                    })
                    .collect();
                record.report(
                    algo,
                    seed,
                    Snapshot {
                        steps: t,
                        updates,
                        last_loss: loss,
                        episodes,
                        probe,
                    },
                );
            });
        }
        "recurrent-ppo" => {
            let cfg = RecurrentPpoConfig {
                seed,
                total_steps: steps,
                ..Default::default()
            };
            run_burn_recurrent_ppo_cartpole_observed(
                &cfg,
                device,
                eval_every,
                |m, t, updates, loss| {
                    let mut hidden = m.zero_hidden();
                    let episodes = eval_cartpole(heldout_seed, |obs, rng, reset| {
                        if reset {
                            hidden = m.zero_hidden();
                        }
                        let (a, _, _, next) = m.act(obs, &hidden, reset, rng);
                        hidden = next;
                        a
                    });
                    let mut rng = Rng::new(0xabc123);
                    let probe = CARTPOLE_PROBES
                        .iter()
                        .flat_map(|o| {
                            let (_, lp, v, h) = m.act(o, &m.zero_hidden(), true, &mut rng);
                            [lp, v, h[0]]
                        })
                        .collect();
                    record.report(
                        algo,
                        seed,
                        Snapshot {
                            steps: t,
                            updates,
                            last_loss: loss,
                            episodes,
                            probe,
                        },
                    );
                },
            );
        }
        "a2c" => {
            let cfg = ferroflow::ppo::Config {
                seed,
                total_steps: steps,
                lr: 1e-3,
                rollout_steps: 32,
                minibatch: 64,
                norm_reward: false,
                ortho_init: true,
                ..Default::default()
            };
            let envs: Vec<Box<dyn Env>> = (0..2)
                .map(|_| Box::new(Pendulum::new(200)) as Box<dyn Env>)
                .collect();
            let mut env = VecEnv::new(envs);
            run_burn_a2c_observed(&cfg, &mut env, device, |m, t, updates, loss| {
                if t == 0 || t == steps || (eval_every > 0 && t.is_multiple_of(eval_every)) {
                    let episodes = eval_pendulum(heldout_seed, |obs, rng| {
                        m.act_batch(rng, obs, evaluation::EPISODES).0
                    });
                    let mut rng = Rng::new(0xabc123);
                    let probe = PENDULUM_PROBES
                        .iter()
                        .flat_map(|o| {
                            let (a, lp, _, v) = m.act(&mut rng, o);
                            [a[0], lp, v]
                        })
                        .collect();
                    record.report(
                        algo,
                        seed,
                        Snapshot {
                            steps: t,
                            updates,
                            last_loss: loss,
                            episodes,
                            probe,
                        },
                    );
                }
            });
        }
        "rnd" => {
            let cfg = RndPpoConfig {
                ppo: ferroflow::ppo::Config {
                    seed,
                    total_steps: steps,
                    lr: 5e-4,
                    rollout_steps: 128,
                    minibatch: 64,
                    epochs: 10,
                    norm_reward: true,
                    ortho_init: true,
                    ..Default::default()
                },
                intrinsic_weight: 0.01,
                ..Default::default()
            };
            let envs: Vec<Box<dyn Env>> = (0..8)
                .map(|_| Box::new(Pendulum::new(200)) as Box<dyn Env>)
                .collect();
            let mut env = VecEnv::new(envs);
            run_burn_rnd_ppo_observed(&cfg, &mut env, device, |m, t, updates, loss| {
                if t == 0 || t == steps || (eval_every > 0 && t.is_multiple_of(eval_every)) {
                    let episodes = eval_pendulum(heldout_seed, |obs, rng| {
                        m.act_batch(rng, obs, evaluation::EPISODES).0
                    });
                    let mut rng = Rng::new(0xabc123);
                    let probe = PENDULUM_PROBES
                        .iter()
                        .flat_map(|o| {
                            let (a, lp, _, v) = m.act(&mut rng, o);
                            [a[0], lp, v]
                        })
                        .collect();
                    record.report(
                        algo,
                        seed,
                        Snapshot {
                            steps: t,
                            updates,
                            last_loss: loss,
                            episodes,
                            probe,
                        },
                    );
                }
            });
        }
        _ => panic!("unknown PE41 algorithm: {algo}"),
    }
    record.done(algo, seed, steps);
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (mut algo, mut device_name) = (String::new(), String::from("cpu"));
    let (mut seed, mut steps, mut eval_every) = (11_u64, 2_048_usize, 1_024_usize);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--list" => {
                println!("{}", ALGORITHMS.join("\n"));
                return;
            }
            "--algo" => algo = args.next().expect("--algo value"),
            "--device" => device_name = args.next().expect("--device value"),
            "--seed" => {
                seed = args
                    .next()
                    .expect("--seed value")
                    .parse()
                    .expect("seed integer")
            }
            "--steps" => {
                steps = args
                    .next()
                    .expect("--steps value")
                    .parse()
                    .expect("steps integer")
            }
            "--eval-every" => {
                eval_every = args
                    .next()
                    .expect("--eval-every value")
                    .parse()
                    .expect("checkpoint integer")
            }
            _ => panic!("unknown arg {arg}"),
        }
    }
    assert!(ALGORITHMS.contains(&algo.as_str()) && steps > 500);
    let device = match device_name.as_str() {
        "cpu" => Device::flex(),
        #[cfg(feature = "cuda")]
        "cuda" => Device::cuda(0),
        #[cfg(not(feature = "cuda"))]
        "cuda" => panic!("compile --features cuda"),
        _ => panic!("unknown device {device_name}"),
    };
    println!("PE41_HEALTH_START algorithm={algo} seed={seed} steps={steps} eval_every={eval_every} device={device_name}");
    health(&algo, seed, steps, eval_every, &device);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn probe_requires_equal_shapes_and_measures_change() {
        assert_eq!(probe_l2(&[1., -2.], &[1., -2.]), 0.);
        assert!((probe_l2(&[1., -2.], &[2., -2.]) - 1.).abs() < 1e-10);
    }
}
