//! Paired Pendulum learning screen. Evaluation uses isolated RNG streams.
use burn::prelude::Device;
use ferroflow::{
    backend::{PolicyBackend, StdBackend},
    env::{Env, Pendulum, Rng},
    evaluation::{evaluate, EPISODES},
    fpo::{self, FpoBackend},
    ppo,
    vec_env::VecEnv,
};
use gen_burn::{BurnFpoBackend, BurnPpoBackend, UpdateHealth};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};

const INTERVAL: usize = 10240;

#[derive(Clone, Copy, Debug)]
struct Trial {
    ppo: bool,
    lr: f32,
    mb: usize,
    steps: usize,
}
impl Trial {
    fn baseline(ppo: bool) -> Self {
        Self {
            ppo,
            lr: if ppo { 0.0005 } else { 0.002 },
            mb: 256,
            steps: 102400,
        }
    }
    fn name(self) -> String {
        format!(
            "{}-{}-{}-{}",
            if self.ppo { "ppo" } else { "fpopp" },
            self.lr,
            self.mb,
            self.steps
        )
    }
}
fn run(dir: &Path, c: Trial, seed: u64, offset: u64) -> f64 {
    assert!(c.steps.is_multiple_of(INTERVAL));
    let dest = dir.join(format!("{}-{seed}-{offset}", c.name()));
    fs::create_dir_all(&dest).unwrap();
    let done = dest.join("complete");
    if let Ok(s) = fs::read_to_string(&done) {
        let value = s.parse::<f64>().expect("invalid seed checkpoint");
        assert!(value.is_finite());
        for name in ["curve.csv", "episodes.csv", "updates.csv"] {
            assert!(dest.join(name).is_file(), "incomplete seed checkpoint");
        }
        return value;
    }
    let mut curves = BufWriter::new(File::create(dest.join("curve.csv")).unwrap());
    let mut health = BufWriter::new(File::create(dest.join("updates.csv")).unwrap());
    let mut episodes = BufWriter::new(File::create(dest.join("episodes.csv")).unwrap());
    writeln!(
        curves,
        "steps,updates,training_s,wall_s,train_return,heldout_return"
    )
    .unwrap();
    writeln!(episodes, "steps,episode,return").unwrap();
    writeln!(health,"steps,update,actor_loss,weighted_critic_loss,actor_grad,critic_grad,actor_norm,critic_norm,outside_clip,entropy,approx_kl").unwrap();
    let mut env = VecEnv::new(
        (0..8)
            .map(|_| Box::new(Pendulum::new(200)) as Box<dyn Env>)
            .collect(),
    );
    let device = Device::flex();
    let mut count = 0;
    let start = Instant::now();
    let mut last = start;
    let mut train = 0.;
    let mut score = f64::NAN;
    let mut point = |steps: usize,
                     average: f32,
                     updates: Vec<UpdateHealth>,
                     eval: &mut dyn FnMut() -> Vec<f64>| {
        if steps > 0 {
            train += last.elapsed().as_secs_f64();
            assert!(!updates.is_empty());
        }
        assert!(average.is_finite());
        for h in updates {
            count += 1;
            let opt = |x: Option<f32>| x.map(|v| v.to_string()).unwrap_or_default();
            writeln!(
                health,
                "{steps},{count},{},{},{},{},{},{},{},{},{}",
                h.actor,
                h.critic,
                h.actor_grad,
                h.critic_grad,
                h.actor_norm,
                h.critic_norm,
                h.outside_clip,
                opt(h.entropy),
                opt(h.kl)
            )
            .unwrap();
        }
        if steps.is_multiple_of(INTERVAL) {
            let returns = eval();
            score = returns.iter().sum::<f64>() / EPISODES as f64;
            assert!(score.is_finite());
            for (i, r) in returns.iter().enumerate() {
                writeln!(episodes, "{steps},{i},{r}").unwrap();
            }
            let avg = if steps == 0 {
                String::new()
            } else {
                average.to_string()
            };
            writeln!(
                curves,
                "{steps},{count},{train},{},{avg},{score}",
                start.elapsed().as_secs_f64()
            )
            .unwrap();
            curves.flush().unwrap();
        }
        last = Instant::now();
    };
    if c.ppo {
        let cfg = ppo::Config {
            seed,
            total_steps: c.steps,
            lr: c.lr,
            rollout_steps: 128,
            minibatch: c.mb,
            ..Default::default()
        };
        let mut rng = Rng::new(seed);
        let mut model =
            BurnPpoBackend::new(StdBackend::new(&mut rng, 3, 1, env.act_bound()), &device);
        ppo::run_vec_observed(&cfg, &mut env, &mut model, &mut rng, |b, s, a| {
            point(s, a, b.take_health(), &mut || {
                evaluate(offset, |x, r| b.act_batch(r, x, EPISODES).0)
            })
        });
    } else {
        let cfg = fpo::Config {
            seed,
            total_steps: c.steps,
            lr: c.lr,
            rollout_steps: 128,
            minibatch: c.mb,
            group_size: 2,
            ..Default::default()
        };
        let bound = env.act_bound()[0];
        let report = fpo::run_vec_with_backend(
            &cfg,
            &mut env,
            false,
            |v, q| BurnFpoBackend::new(&cfg, v, q, &device).with_health(),
            |b, s, _, a| {
                assert!(b.parameters_are_finite());
                point(s, a, b.take_health(), &mut || {
                    evaluate(offset, |x, r| {
                        let z = (0..EPISODES).map(|_| r.normal()).collect();
                        b.sample_from_noise(x, z, EPISODES, cfg.integration_steps)
                            .into_iter()
                            .map(|v| {
                                assert!(v.is_finite());
                                v.clamp(-1., 1.) * bound
                            })
                            .collect()
                    })
                })
            },
        );
        assert_eq!(report.transitions, c.steps);
    }
    for file in [&mut curves, &mut health, &mut episodes] {
        file.flush().unwrap();
    }
    assert!(score.is_finite());
    fs::write(dest.join("score.tmp"), score.to_string()).unwrap();
    fs::rename(dest.join("score.tmp"), done).unwrap();
    score
}

fn median(mut v: Vec<f64>) -> f64 {
    assert!(v.iter().all(|x| x.is_finite()));
    v.sort_by(f64::total_cmp);
    (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.
}

fn cohort(dir: &Path, c: Trial, seeds: std::ops::Range<u64>, offset: u64) -> f64 {
    for batch in seeds.clone().collect::<Vec<_>>().chunks(5) {
        std::thread::scope(|scope| {
            for &seed in batch {
                scope.spawn(move || run(dir, c, seed, offset));
            }
        });
    }
    let mut gains = Vec::new();
    let mut areas = Vec::new();
    let mut scores = Vec::new();
    let mut hits = 0;
    for seed in seeds {
        let dest = dir.join(format!("{}-{seed}-{offset}", c.name()));
        let data = fs::read_to_string(dest.join("curve.csv")).unwrap();
        let rows: Vec<_> = data
            .lines()
            .skip(1)
            .map(|line| {
                let fields: Vec<_> = line.split(',').collect();
                assert_eq!(fields.len(), 6);
                (
                    fields[0].parse::<usize>().unwrap(),
                    fields[2].parse::<f64>().unwrap(),
                    fields[5].parse::<f64>().unwrap(),
                )
            })
            .collect();
        assert_eq!(rows.len(), 1 + c.steps / INTERVAL);
        assert!(rows
            .iter()
            .enumerate()
            .all(|(i, &(step, t, r))| step == i * INTERVAL && r.is_finite() && t.is_finite()));
        let last = rows.last().unwrap().2;
        let checkpoint = fs::read_to_string(dest.join("complete"))
            .unwrap()
            .parse::<f64>()
            .unwrap();
        assert_eq!(last, checkpoint);
        let gain = last - rows[0].2;
        let auc = rows
            .windows(2)
            .map(|p| 0.5 * (p[0].2 + p[1].2))
            .sum::<f64>()
            / (rows.len() - 1) as f64;
        let hit = rows.iter().find(|r| r.2 >= -50.);
        hits += usize::from(hit.is_some());
        let (steps, time) = hit.map_or((String::new(), String::new()), |r| {
            (r.0.to_string(), r.1.to_string())
        });
        fs::write(dest.join("summary.csv"),format!("initial,final,gain,mean_curve,first_steps_ge_minus50,training_s_to_target\n{},{last},{gain},{auc},{steps},{time}\n",rows[0].2)).unwrap();
        gains.push(gain);
        scores.push(last);
        areas.push(auc);
    }
    let improved = gains.iter().filter(|&&g| g > 0.).count();
    let n = gains.len();
    let area = median(areas);
    let gain = median(gains);
    let score = median(scores);
    let passed = gain > 0. && 5 * improved >= 4 * n;
    fs::write(dir.join(format!("{}-{offset}-{n}.csv",c.name())),format!("seeds,median_final,median_gain,improved,hits,median_curve_mean,progress_gate\n{n},{score},{gain},{improved},{hits},{area},{passed}\n")).unwrap();
    println!(
        "HEALTH,{},{offset},{n},{},{},{improved},{hits},{area}",
        c.name(),
        score,
        gain
    );
    if passed {
        area
    } else {
        f64::NEG_INFINITY
    }
}

fn candidates(mode: &str, ppo: bool) -> Vec<Trial> {
    let base = Trial::baseline(ppo);
    let mut grid = Vec::new();
    let mut rng = Rng::new(739);
    for mb in [128, 256] {
        for factor in [0.5, 1.] {
            let scale = if mode == "random" {
                rng.uniform(0.4, 1.2)
            } else {
                factor
            };
            grid.push(Trial {
                lr: base.lr * scale,
                mb,
                ..base
            });
        }
    }
    grid
}

fn main() {
    let mut args = std::env::args().skip(1);
    let dir = args.next().expect("output directory");
    let dir = Path::new(&dir);
    let mode = args.next().unwrap_or_else(|| "screen".into());
    assert!(args.next().is_none());
    for ppo in [false, true] {
        let base = Trial::baseline(ppo);
        match mode.as_str() {
            "ppo-control" => {
                if ppo {
                    for mb in [256, 64] {
                        cohort(dir, Trial { mb, ..base }, 21..26, 1000001);
                    }
                }
            }
            "screen" => {
                cohort(dir, base, 11..16, 300001);
            }
            "confirm-64" => {
                cohort(dir, Trial { mb: 64, ..base }, 201..211, 1300001);
            }
            "confirm" => {
                cohort(dir, base, 101..111, 700001);
            }
            "grid" | "random" | "halve" => {
                let mut trials = candidates(&mode, ppo);
                // Resource is independent seeds. Existing trajectories and LR schedules stay intact.
                for n in [5, 10, 20] {
                    let mut ranked: Vec<_> = trials
                        .iter()
                        .map(|&c| (c, cohort(dir, c, 21..21 + n, 1000001)))
                        .collect();
                    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
                    if !ranked[0].1.is_finite() {
                        println!("NO_HEALTHY_CANDIDATE,{}", base.name());
                        break;
                    }
                    println!("BEST,{},{}", ranked[0].0.name(), ranked[0].1);
                    if mode != "halve" || trials.len() == 1 {
                        break;
                    }
                    trials = ranked
                        .into_iter()
                        .take(trials.len() / 2)
                        .map(|r| r.0)
                        .collect();
                }
            }
            _ => panic!("expected screen, confirm, confirm-64, ppo-control, grid, random or halve"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fixed_reset_and_noise_do_not_consume_training_rng() {
        let rollout = || {
            evaluate(300001, |_, rng| {
                (0..EPISODES).map(|_| rng.normal()).collect()
            })
        };
        assert_eq!(rollout(), rollout());
        assert_ne!(
            rollout(),
            evaluate(700001, |_, rng| (0..EPISODES)
                .map(|_| rng.normal())
                .collect())
        );
    }
    #[test]
    fn ranking_is_seed_balanced_and_reproducible() {
        assert_eq!(median(vec![20., 1., 2., 0.]), 1.5);
        for mode in ["grid", "random", "halve"] {
            let keys = || {
                candidates(mode, false)
                    .into_iter()
                    .map(Trial::name)
                    .collect::<Vec<_>>()
            };
            let mut v = keys();
            assert_eq!(v, keys());
            v.sort();
            v.dedup();
            assert_eq!(v.len(), 4);
        }
    }
}
