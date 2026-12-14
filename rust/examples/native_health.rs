//! Run on Colab. Each endpoint uses independent environments and identical evaluation noise.
use ferroflow::{
    backend::{PolicyBackend, StdBackend},
    dqn,
    env::{CartPole, Pendulum, Rng},
    evaluation::{evaluate, EPISODES},
    fpo::{self, NativeFpoBackend, VelocityNet},
    mlp::Net,
    ppo, qf3, sac, td3, vrpi,
};

fn mean(values: Vec<f64>) -> f64 {
    assert_eq!(values.len(), EPISODES);
    assert!(values.iter().all(|v| v.is_finite()));
    values.iter().sum::<f64>() / EPISODES as f64
}

fn cartpole(net: &Net, offset: u64) -> f64 {
    mean(
        (0..EPISODES)
            .map(|i| {
                let mut env = CartPole::new(500);
                let mut obs = env.reset(&mut Rng::new(offset + i as u64));
                let mut total = 0.;
                loop {
                    let q = net.forward_eval(&obs, 1);
                    assert!(q.iter().all(|x| x.is_finite()));
                    let (next, r, term, trunc) = env.step_discrete(usize::from(q[1] > q[0]));
                    total += f64::from(r);
                    if term || trunc {
                        break total;
                    }
                    obs = next;
                }
            })
            .collect(),
    )
}

fn flow_score(flow: &VelocityNet, steps: usize, offset: u64) -> f64 {
    mean(evaluate(offset, |x, r| {
        flow.euler_sample_batch(x, EPISODES, steps, r)
            .into_iter()
            .map(|u| u * 2.)
            .collect()
    }))
}

fn main() {
    let mut args = std::env::args().skip(1);
    let algo = args.next().expect("algorithm");
    let seed: u64 = args.next().expect("seed").parse().unwrap();
    let total_steps: usize = args.next().expect("steps").parse().unwrap();
    assert!(args.next().is_none());
    let offset = 10_000_000 + seed * 1000;
    let mut env = Pendulum::new(200);
    let mut scores = Vec::new();
    let mut record = |score: f64, updates: usize| {
        assert!(score.is_finite());
        scores.push((score, updates));
    };
    match algo.as_str() {
        "dqn" => {
            dqn::run_cartpole_observed(
                &dqn::Config {
                    seed,
                    total_steps,
                    ..Default::default()
                },
                |q, n| record(cartpole(q, offset), n),
            );
        }
        "td3" | "sac" => {
            // Greedy TD3 or the squashed Gaussian mean for SAC (first output).
            let mut observe = |net: &Net, n| {
                record(
                    mean(evaluate(offset, |x, _| {
                        let out = net.forward_eval(x, EPISODES);
                        out.chunks_exact(out.len() / EPISODES)
                            .map(|row| row[0].tanh() * 2.)
                            .collect()
                    })),
                    n,
                )
            };
            if algo == "sac" {
                sac::run_observed(
                    &sac::Config {
                        seed,
                        total_steps,
                        ..Default::default()
                    },
                    &mut env,
                    &mut observe,
                );
            } else {
                td3::run_observed(
                    &td3::Config {
                        seed,
                        total_steps,
                        ..Default::default()
                    },
                    &mut env,
                    &mut observe,
                );
            }
        }
        "qf3" => {
            let cfg = qf3::Config {
                td3: td3::Config {
                    seed,
                    total_steps,
                    ..Default::default()
                },
                ..Default::default()
            };
            qf3::train_flow_observed(&cfg, &mut env, |f, n| {
                record(flow_score(f, cfg.integration_steps, offset), n)
            });
        }
        "ppo" => {
            let cfg = ppo::Config {
                seed,
                total_steps,
                ..Default::default()
            };
            let mut rng = Rng::new(seed);
            let mut policy = StdBackend::new(&mut rng, 3, 1, vec![2.]);
            let eval =
                |m: &StdBackend| mean(evaluate(offset, |x, r| m.act_batch(r, x, EPISODES).0));
            record(eval(&policy), 0);
            ppo::run_with_backend(&cfg, &mut env, &mut policy, &mut rng);
            record(eval(&policy), (policy.adam_t - 1.) as usize);
        }
        "fpo" | "fpo++" => {
            let cfg = fpo::Config {
                seed,
                total_steps,
                ..fpo::Config::for_env(algo == "fpo++", true)
            };
            fpo::run_with_backend(&cfg, &mut env, NativeFpoBackend::new, |b, t, n, _| {
                if t == 0 || t == total_steps {
                    record(flow_score(&b.velocity, cfg.integration_steps, offset), n);
                }
            });
        }
        "vrpi" => {
            let warm = qf3::Config {
                td3: td3::Config {
                    seed,
                    total_steps: 8192,
                    ..Default::default()
                },
                ..Default::default()
            };
            let base = qf3::train_flow(&warm, &mut env).1;
            let cfg = vrpi::Config {
                seed,
                steps: total_steps,
                ..Default::default()
            };
            let before = vrpi::evaluate(&cfg, &mut env, &base, 1., 32);
            let deployment = vrpi::train(&cfg, &mut env, &base);
            let after =
                vrpi::evaluate(&cfg, &mut env, &deployment.flow, deployment.noise_scale, 32);
            assert!(before.is_finite() && after.is_finite());
            println!("NATIVE_HEALTH algorithm=vrpi seed={seed} steps={total_steps} warmup=8192 initial={before} final={after} gain={} accepts={}",after-before,deployment.accepts);
            return;
        }
        _ => panic!("expected dqn, td3, sac, qf3, ppo, fpo, fpo++ or vrpi"),
    }
    let [(before, 0), (after, updates)] = scores[..] else {
        panic!("missing endpoint")
    };
    assert!(updates > 0, "no policy updates");
    println!("NATIVE_HEALTH algorithm={algo} seed={seed} steps={total_steps} initial={before} final={after} gain={} updates={updates}",after-before);
}
