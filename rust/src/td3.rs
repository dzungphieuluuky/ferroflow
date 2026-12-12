//! TD3 (Twin Delayed DDPG) for continuous control over any `Env`.
//! Rust port of `leanrl/td3_continuous_action.py`. Std-only.

use crate::env::{Env, Rng};
use crate::mlp::{Activation, Net};
use crate::replay::{ReplayBatch, ReplayBuffer};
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

pub(crate) fn concat_obs_act(
    obs: &[f32],
    act: &[f32],
    batch: usize,
    od: usize,
    ad: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * (od + ad)];
    for k in 0..batch {
        let base = k * (od + ad);
        out[base..base + od].copy_from_slice(&obs[k * od..(k + 1) * od]);
        out[base + od..base + od + ad].copy_from_slice(&act[k * ad..(k + 1) * ad]);
    }
    out
}

pub(crate) trait Policy: Clone {
    const NAME: &'static str;
    fn sample(&self, obs: &[f32], b: usize, rng: &mut Rng) -> Vec<f32>;
    fn update(
        &mut self,
        batch: &ReplayBatch,
        bound: &[f32],
        critic: &mut Net,
        rng: &mut Rng,
        lr: f32,
        t: f32,
    );
    fn polyak_from(&mut self, src: &Self, tau: f32);
}

/// Gradient of negative mean Q with respect to actions in physical units.
pub(crate) fn action_gradient(critic: &mut Net, batch: &ReplayBatch, act: &[f32]) -> Vec<f32> {
    let b = batch.rew.len();
    let od = batch.obs.len() / b;
    let ad = act.len() / b;
    let sa = concat_obs_act(&batch.obs, act, b, od, ad);
    let (_, cache) = critic.forward(&sa, b);
    critic.zero_grad();
    let grad = critic.backward(&cache, b, &vec![-1.0 / b as f32; b], false);
    critic.zero_grad();
    grad.chunks_exact(od + ad)
        .flat_map(|row| row[od..].iter().copied())
        .collect()
}

impl Policy for Net {
    const NAME: &'static str = "td3";
    fn sample(&self, obs: &[f32], b: usize, _: &mut Rng) -> Vec<f32> {
        self.forward_eval(obs, b)
            .into_iter()
            .map(f32::tanh)
            .collect()
    }
    fn update(
        &mut self,
        batch: &ReplayBatch,
        bound: &[f32],
        critic: &mut Net,
        _: &mut Rng,
        lr: f32,
        t: f32,
    ) {
        let b = batch.rew.len();
        let (mut raw, cache) = self.forward(&batch.obs, b);
        for x in &mut raw {
            *x = x.tanh();
        }
        let act: Vec<_> = raw
            .iter()
            .zip(bound.iter().cycle())
            .map(|(x, s)| x * s)
            .collect();
        let mut grad = action_gradient(critic, batch, &act);
        for ((g, x), s) in grad.iter_mut().zip(raw).zip(bound.iter().cycle()) {
            *g *= *s * (1. - x * x);
        }
        self.zero_grad();
        self.backward(&cache, b, &grad, false);
        self.adam_step(lr, t);
    }
    fn polyak_from(&mut self, src: &Self, tau: f32) {
        Net::polyak_from(self, src, tau);
    }
}

fn deterministic(rng: &mut Rng, od: usize, ad: usize, cfg: &Config) -> Net {
    Net::new_with_act(rng, &[od, cfg.hidden, cfg.hidden, ad], Activation::ReLU)
}

pub fn run(cfg: &Config, env: &mut dyn Env) -> f32 {
    train(cfg, env, |rng, od, ad| deterministic(rng, od, ad, cfg)).0
}
pub(crate) fn train<P: Policy>(
    cfg: &Config,
    env: &mut dyn Env,
    make: impl FnOnce(&mut Rng, usize, usize) -> P,
) -> (f32, P) {
    let od = env.obs_dim();
    let ad = env.act_dim();
    let bound = env.act_bound();
    let mut rng = Rng::new(cfg.seed);

    let mut actor = make(&mut rng, od, ad);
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

    let mut profile = crate::telemetry::UpdateProfile::new();
    for step in 0..cfg.total_steps {
        let mut action = vec![0.0f32; ad];
        if step < cfg.learning_starts {
            for d in 0..ad {
                action[d] = rng.uniform(-bound[d], bound[d]);
            }
        } else {
            let raw = actor.sample(&obs, 1, &mut rng);
            for d in 0..ad {
                let mu = raw[d] * bound[d];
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
            let tick = profile.now();
            let batch = rb.sample(cfg.batch_size, &mut rng);
            let b = cfg.batch_size;

            // Target policy smoothing
            let next_raw = target_actor.sample(&batch.next_obs, b, &mut rng);
            let mut next_act = vec![0.0f32; b * ad];
            for k in 0..b {
                for (d, &bd) in bound.iter().enumerate() {
                    let idx = k * ad + d;
                    let noise = (rng.normal() * cfg.policy_noise * bd)
                        .clamp(-cfg.noise_clip * bd, cfg.noise_clip * bd);
                    next_act[idx] = (next_raw[idx] * bd + noise).clamp(-bd, bd);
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
            profile.critic(tick);

            if step % cfg.policy_frequency == 0 {
                let tick = profile.now();
                actor.update(&batch, &bound, &mut qf1, &mut rng, cfg.lr, a_adam_t);
                a_adam_t += 1.0;
                profile.actor(tick);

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
                "{} step {}/{} ep_return {:.1} elapsed {:.1}s",
                P::NAME,
                step + 1,
                cfg.total_steps,
                avg,
                start.elapsed().as_secs_f64()
            );
        }
    }
    profile.report();
    let score = if recent.is_empty() {
        0.0
    } else {
        recent.iter().sum::<f32>() / recent.len() as f32
    };
    (score, actor)
}

/// Vectorized TD3 over `VecEnv` (supports persistent thread pool with `parallel_steps`).
pub fn run_vec(cfg: &Config, venv: &mut crate::vec_env::VecEnv, parallel_steps: bool) -> f32 {
    train_vec(cfg, venv, parallel_steps, |rng, od, ad| {
        deterministic(rng, od, ad, cfg)
    })
}
pub(crate) fn train_vec<P: Policy>(
    cfg: &Config,
    venv: &mut crate::vec_env::VecEnv,
    parallel_steps: bool,
    make: impl FnOnce(&mut Rng, usize, usize) -> P,
) -> f32 {
    let (od, ad, bound, n_envs) = (
        venv.obs_dim(),
        venv.act_dim(),
        venv.act_bound(),
        venv.num_envs(),
    );
    let mut rng = Rng::new(cfg.seed);
    let mut actor = make(&mut rng, od, ad);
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
    let (mut target_actor, mut target_qf1, mut target_qf2) =
        (actor.clone(), qf1.clone(), qf2.clone());
    let mut rb = ReplayBuffer::new(cfg.buffer_size, od, ad);
    let mut obs = venv.reset_all(&mut rng);
    let mut ep_ret = vec![0.0f32; n_envs];
    let mut recent: Vec<f32> = Vec::new();
    let (mut q_adam_t, mut a_adam_t) = (1.0f32, 1.0f32);
    let iters = cfg.total_steps.div_ceil(n_envs);

    for step in 0..iters {
        let global = step * n_envs;
        let mut actions = vec![0.0f32; n_envs * ad];
        if global < cfg.learning_starts {
            for e in 0..n_envs {
                for (d, &bd) in bound.iter().enumerate() {
                    actions[e * ad + d] = rng.uniform(-bd, bd);
                }
            }
        } else {
            let raw = actor.sample(&obs, n_envs, &mut rng);
            for e in 0..n_envs {
                for (d, &bd) in bound.iter().enumerate() {
                    let idx = e * ad + d;
                    actions[idx] =
                        (raw[idx] * bd + rng.normal() * cfg.exploration_noise * bd).clamp(-bd, bd);
                }
            }
        }
        let (next, rews, dones, truncs) = if parallel_steps {
            venv.step_batch_par_ex(&actions, &mut rng)
        } else {
            venv.step_batch_ex(&actions, &mut rng)
        };
        rb.push_vector(&obs, &actions, &rews, &next, &dones, &truncs);
        for e in 0..n_envs {
            ep_ret[e] += rews[e];
            if dones[e] == 1.0 {
                recent.push(ep_ret[e]);
                if recent.len() > 20 {
                    recent.remove(0);
                }
                ep_ret[e] = 0.0;
            }
        }
        obs = next;

        if global >= cfg.learning_starts && rb.len() >= cfg.batch_size {
            let batch = rb.sample(cfg.batch_size, &mut rng);
            let b = cfg.batch_size;
            let next_raw = target_actor.sample(&batch.next_obs, b, &mut rng);
            let mut next_act = vec![0.0f32; b * ad];
            for k in 0..b {
                for (d, &bd) in bound.iter().enumerate() {
                    let idx = k * ad + d;
                    let noise = (rng.normal() * cfg.policy_noise * bd)
                        .clamp(-cfg.noise_clip * bd, cfg.noise_clip * bd);
                    next_act[idx] = (next_raw[idx] * bd + noise).clamp(-bd, bd);
                }
            }
            let next_sa = concat_obs_act(&batch.next_obs, &next_act, b, od, ad);
            let (tq1, tq2) = (
                target_qf1.forward_eval(&next_sa, b),
                target_qf2.forward_eval(&next_sa, b),
            );
            let sa = concat_obs_act(&batch.obs, &batch.act, b, od, ad);
            let ((q1, c1), (q2, c2)) = (qf1.forward(&sa, b), qf2.forward(&sa, b));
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
                actor.update(&batch, &bound, &mut qf1, &mut rng, cfg.lr, a_adam_t);
                a_adam_t += 1.0;
                target_actor.polyak_from(&actor, cfg.tau);
                target_qf1.polyak_from(&qf1, cfg.tau);
                target_qf2.polyak_from(&qf2, cfg.tau);
            }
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
    fn one_lane_matches_scalar_across_timeouts() {
        let cfg = Config {
            hidden: 8,
            batch_size: 8,
            learning_starts: 16,
            total_steps: 256,
            ..Default::default()
        };
        let ret = run(&cfg, &mut Pendulum::new(32));
        let mut env = crate::vec_env::VecEnv::new(vec![Box::new(Pendulum::new(32))]);
        assert_eq!(ret, run_vec(&cfg, &mut env, false));
    }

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
        let envs: Vec<Box<dyn Env>> = (0..4)
            .map(|_| Box::new(Pendulum::new(200)) as Box<dyn Env>)
            .collect();
        let mut venv = crate::vec_env::VecEnv::new(envs);
        assert!(run_vec(&cfg, &mut venv, false).is_finite());
    }
}
