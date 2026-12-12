//! TD3 (Twin Delayed DDPG) for continuous control over any `Env`.
//! Rust port of `leanrl/td3_continuous_action.py`. Std-only.

use crate::env::{Env, Rng};
use crate::mlp::{Activation, Net};
use crate::replay::ReplayBuffer;
use std::time::Instant;

#[derive(Clone)]
pub struct Config {
    pub seed: u64,
    pub total_steps: usize,
    pub lr: f32,
    pub buffer_size: usize,
    pub gamma: f32,
    pub tau: f32,
    pub batch_size: usize,
    pub policy_noise: f32,
    pub exploration_noise: f32,
    pub learning_starts: usize,
    pub policy_frequency: usize,
    pub noise_clip: f32,
    pub hidden: usize,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            seed: 1,
            total_steps: 50_000,
            lr: 3e-4,
            buffer_size: 100_000,
            gamma: 0.99,
            tau: 0.005,
            batch_size: 128,
            policy_noise: 0.2,
            exploration_noise: 0.1,
            learning_starts: 2_000,
            policy_frequency: 2,
            noise_clip: 0.5,
            hidden: 64,
        }
    }
}

fn concat_obs_act(obs: &[f32], act: &[f32], batch: usize, od: usize, ad: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * (od + ad)];
    for k in 0..batch {
        let base = k * (od + ad);
        out[base..base + od].copy_from_slice(&obs[k * od..(k + 1) * od]);
        out[base + od..base + od + ad].copy_from_slice(&act[k * ad..(k + 1) * ad]);
    }
    out
}

pub fn run(cfg: &Config, env: &mut dyn Env) -> f32 {
    let od = env.obs_dim();
    let ad = env.act_dim();
    let bound = env.act_bound();
    let mut rng = Rng::new(cfg.seed);

    let mut actor = Net::new_with_act(
        &mut rng,
        &[od, cfg.hidden, cfg.hidden, ad],
        Activation::ReLU,
    );
    let mut qf1 = Net::new_with_act(
        &mut rng,
        &[od + ad, cfg.hidden, cfg.hidden, 1],
        Activation::ReLU,
    );
    let mut qf2 = Net::new_with_act(
        &mut rng,
        &[od + ad, cfg.hidden, cfg.hidden, 1],
        Activation::ReLU,
    );
    let mut target_actor = actor.clone();
    let mut target_qf1 = qf1.clone();
    let mut target_qf2 = qf2.clone();

    let mut rb = ReplayBuffer::new(cfg.buffer_size, od, ad);
    let mut obs = env.reset(&mut rng);
    let mut ep_ret = 0.0f32;
    let mut recent: Vec<f32> = Vec::new();
    let mut q_adam_t = 1.0f32;
    let mut a_adam_t = 1.0f32;
    let start = Instant::now();

    for step in 0..cfg.total_steps {
        let mut action = vec![0.0f32; ad];
        if step < cfg.learning_starts {
            for d in 0..ad {
                action[d] = rng.uniform(-bound[d], bound[d]);
            }
        } else {
            let raw = actor.forward_eval(&obs, 1);
            for d in 0..ad {
                let mu = raw[d].tanh() * bound[d];
                let noise = rng.normal() * cfg.exploration_noise * bound[d];
                action[d] = (mu + noise).clamp(-bound[d], bound[d]);
            }
        }

        let (next_obs, rew, terminated, truncated) = env.step_ex(&action);
        let done = terminated || truncated;
        rb.push(&obs, &action, rew, &next_obs, terminated);
        ep_ret += rew;
        obs = if done {
            recent.push(ep_ret);
            if recent.len() > 20 {
                recent.remove(0);
            }
            ep_ret = 0.0;
            env.reset(&mut rng)
        } else {
            next_obs
        };

        if step >= cfg.learning_starts {
            let batch = rb.sample(cfg.batch_size, &mut rng);
            let b = cfg.batch_size;

            // Target policy smoothing
            let next_raw = target_actor.forward_eval(&batch.next_obs, b);
            let mut next_act = vec![0.0f32; b * ad];
            for k in 0..b {
                for (d, &bd) in bound.iter().enumerate() {
                    let idx = k * ad + d;
                    let noise = (rng.normal() * cfg.policy_noise * bd)
                        .clamp(-cfg.noise_clip * bd, cfg.noise_clip * bd);
                    next_act[idx] = (next_raw[idx].tanh() * bd + noise).clamp(-bd, bd);
                }
            }
            let next_sa = concat_obs_act(&batch.next_obs, &next_act, b, od, ad);
            let tq1 = target_qf1.forward_eval(&next_sa, b);
            let tq2 = target_qf2.forward_eval(&next_sa, b);

            let sa = concat_obs_act(&batch.obs, &batch.act, b, od, ad);
            let (q1, c1) = qf1.forward(&sa, b);
            let (q2, c2) = qf2.forward(&sa, b);
            let mut gq1 = vec![0.0f32; b];
            let mut gq2 = vec![0.0f32; b];
            for k in 0..b {
                let target = batch.rew[k] + cfg.gamma * (1.0 - batch.done[k]) * tq1[k].min(tq2[k]);
                gq1[k] = 2.0 * (q1[k] - target) / b as f32;
                gq2[k] = 2.0 * (q2[k] - target) / b as f32;
            }
            qf1.zero_grad();
            let _ = qf1.backward(&c1, b, &gq1, false);
            qf1.adam_step(cfg.lr, q_adam_t);

            qf2.zero_grad();
            let _ = qf2.backward(&c2, b, &gq2, false);
            qf2.adam_step(cfg.lr, q_adam_t);
            q_adam_t += 1.0;

            if step % cfg.policy_frequency == 0 {
                let (raw, acache) = actor.forward(&batch.obs, b);
                let mut pi_act = vec![0.0f32; b * ad];
                let mut t_val = vec![0.0f32; b * ad];
                for k in 0..b {
                    for (d, &bd) in bound.iter().enumerate() {
                        let idx = k * ad + d;
                        let t = raw[idx].tanh();
                        t_val[idx] = t;
                        pi_act[idx] = t * bd;
                    }
                }
                let pi_sa = concat_obs_act(&batch.obs, &pi_act, b, od, ad);
                let (_q1_pi, q1_cache) = qf1.forward(&pi_sa, b);
                let neg_inv_b = vec![-1.0f32 / b as f32; b];
                qf1.zero_grad();
                let grad_sa = qf1.backward(&q1_cache, b, &neg_inv_b, false);
                qf1.zero_grad();

                let mut grad_raw = vec![0.0f32; b * ad];
                for k in 0..b {
                    for d in 0..ad {
                        let idx = k * ad + d;
                        let da = grad_sa[k * (od + ad) + od + d];
                        let t = t_val[idx];
                        grad_raw[idx] = da * bound[d] * (1.0 - t * t);
                    }
                }
                actor.zero_grad();
                let _ = actor.backward(&acache, b, &grad_raw, false);
                actor.adam_step(cfg.lr, a_adam_t);
                a_adam_t += 1.0;

                target_actor.polyak_from(&actor, cfg.tau);
                target_qf1.polyak_from(&qf1, cfg.tau);
                target_qf2.polyak_from(&qf2, cfg.tau);
            }
        }

        if (step + 1) % (cfg.total_steps / 5).max(1) == 0 {
            let avg = if recent.is_empty() {
                0.0
            } else {
                recent.iter().sum::<f32>() / recent.len() as f32
            };
            println!(
                "td3 step {}/{} ep_return {:.1} elapsed {:.1}s",
                step + 1,
                cfg.total_steps,
                avg,
                start.elapsed().as_secs_f64()
            );
        }
    }
    if recent.is_empty() {
        0.0
    } else {
        recent.iter().sum::<f32>() / recent.len() as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::Pendulum;

    #[test]
    fn td3_pendulum_smoke() {
        let mut env = Pendulum::new(200);
        let cfg = Config {
            total_steps: 600,
            learning_starts: 200,
            batch_size: 32,
            hidden: 32,
            ..Default::default()
        };
        let ret = run(&cfg, &mut env);
        assert!(ret.is_finite());
    }
}
