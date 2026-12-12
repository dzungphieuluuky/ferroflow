//! SAC (Soft Actor-Critic) for continuous control over any `Env`.
//! Rust port of `leanrl/sac_continuous_action.py`: squashed Gaussian policy,
//! twin Q critics, target networks, and automatic entropy temperature tuning.
//! Std-only.

use crate::env::{Env, Rng};
use crate::mlp::{Activation, Net};
use crate::replay::ReplayBuffer;
use std::time::Instant;

const LOG_STD_MIN: f32 = -5.0;
const LOG_STD_MAX: f32 = 2.0;
const HALF_LN_2PI: f32 = 0.918_938_5;

#[derive(Clone)]
pub struct Config {
    pub seed: u64,
    pub total_steps: usize,
    pub buffer_size: usize,
    pub gamma: f32,
    pub tau: f32,
    pub batch_size: usize,
    pub learning_starts: usize,
    pub policy_lr: f32,
    pub q_lr: f32,
    pub policy_frequency: usize,
    pub target_network_frequency: usize,
    pub alpha: f32,
    pub autotune: bool,
    pub hidden: usize,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            seed: 1,
            total_steps: 50_000,
            buffer_size: 100_000,
            gamma: 0.99,
            tau: 0.005,
            batch_size: 128,
            learning_starts: 1_000,
            policy_lr: 3e-4,
            q_lr: 1e-3,
            policy_frequency: 2,
            target_network_frequency: 1,
            alpha: 0.2,
            autotune: true,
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

struct SampledBatch {
    action: Vec<f32>,
    log_prob: Vec<f32>,
    eps: Vec<f32>,
    std: Vec<f32>,
    y_t: Vec<f32>,
    ls_tanh: Vec<f32>,
    cache: Vec<Vec<f32>>,
}

fn sample_actor(
    actor: &Net,
    obs: &[f32],
    batch: usize,
    bound: &[f32],
    rng: &mut Rng,
) -> SampledBatch {
    let ad = bound.len();
    let (out, cache) = actor.forward(obs, batch);
    let mut action = vec![0.0f32; batch * ad];
    let mut log_prob = vec![0.0f32; batch];
    let mut eps = vec![0.0f32; batch * ad];
    let mut std_v = vec![0.0f32; batch * ad];
    let mut y_t = vec![0.0f32; batch * ad];
    let mut ls_tanh = vec![0.0f32; batch * ad];

    for k in 0..batch {
        let mut lp = 0.0f32;
        for d in 0..ad {
            let idx = k * ad + d;
            let mean = out[k * 2 * ad + d];
            let raw_ls = out[k * 2 * ad + ad + d];
            let lt = raw_ls.tanh();
            let log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (lt + 1.0);
            let std = log_std.exp();
            let e = rng.normal();
            let xt = mean + std * e;
            let yt = xt.tanh();
            let a = yt * bound[d];
            let jac = (bound[d] * (1.0 - yt * yt) + 1e-6).ln();
            lp += -0.5 * e * e - log_std - HALF_LN_2PI - jac;

            action[idx] = a;
            eps[idx] = e;
            std_v[idx] = std;
            y_t[idx] = yt;
            ls_tanh[idx] = lt;
        }
        log_prob[k] = lp;
    }
    SampledBatch {
        action,
        log_prob,
        eps,
        std: std_v,
        y_t,
        ls_tanh,
        cache,
    }
}

pub fn run(cfg: &Config, env: &mut dyn Env) -> f32 {
    let od = env.obs_dim();
    let ad = env.act_dim();
    let bound = env.act_bound();
    let mut rng = Rng::new(cfg.seed);

    let mut actor = Net::new_with_act(
        &mut rng,
        &[od, cfg.hidden, cfg.hidden, 2 * ad],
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
    let mut target_qf1 = qf1.clone();
    let mut target_qf2 = qf2.clone();

    let target_entropy = -(ad as f32);
    let mut log_alpha = cfg.alpha.ln();
    let mut m_alpha = 0.0f32;
    let mut v_alpha = 0.0f32;
    let mut alpha = cfg.alpha;

    let mut rb = ReplayBuffer::new(cfg.buffer_size, od, ad);
    let mut obs = env.reset(&mut rng);
    let mut ep_ret = 0.0f32;
    let mut recent: Vec<f32> = Vec::new();
    let mut q_adam_t = 1.0f32;
    let mut a_adam_t = 1.0f32;
    let start = Instant::now();

    let mut profile = crate::telemetry::UpdateProfile::new();
    for step in 0..cfg.total_steps {
        let action = if step < cfg.learning_starts {
            (0..ad)
                .map(|d| rng.uniform(-bound[d], bound[d]))
                .collect::<Vec<f32>>()
        } else {
            sample_actor(&actor, &obs, 1, &bound, &mut rng).action
        };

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

            // Critic update
            let next_pi = sample_actor(&actor, &batch.next_obs, b, &bound, &mut rng);
            let next_sa = concat_obs_act(&batch.next_obs, &next_pi.action, b, od, ad);
            let tq1 = target_qf1.forward_eval(&next_sa, b);
            let tq2 = target_qf2.forward_eval(&next_sa, b);

            let sa = concat_obs_act(&batch.obs, &batch.act, b, od, ad);
            let (q1, c1) = qf1.forward(&sa, b);
            let (q2, c2) = qf2.forward(&sa, b);
            let mut gq1 = vec![0.0f32; b];
            let mut gq2 = vec![0.0f32; b];
            for k in 0..b {
                let min_tq = tq1[k].min(tq2[k]) - alpha * next_pi.log_prob[k];
                let target = batch.rew[k] + cfg.gamma * (1.0 - batch.done[k]) * min_tq;
                gq1[k] = 2.0 * (q1[k] - target) / b as f32;
                gq2[k] = 2.0 * (q2[k] - target) / b as f32;
            }
            qf1.zero_grad();
            let _ = qf1.backward(&c1, b, &gq1, false);
            qf1.adam_step(cfg.q_lr, q_adam_t);

            qf2.zero_grad();
            let _ = qf2.backward(&c2, b, &gq2, false);
            qf2.adam_step(cfg.q_lr, q_adam_t);
            q_adam_t += 1.0;
            profile.critic(tick);

            // Delayed policy + alpha update
            if step % cfg.policy_frequency == 0 {
                let tick = profile.now();
                let pi = sample_actor(&actor, &batch.obs, b, &bound, &mut rng);
                let pi_sa = concat_obs_act(&batch.obs, &pi.action, b, od, ad);
                let (q1_pi, q1_c) = qf1.forward(&pi_sa, b);
                let (q2_pi, q2_c) = qf2.forward(&pi_sa, b);

                let mut mask1 = vec![0.0f32; b];
                let mut mask2 = vec![0.0f32; b];
                for k in 0..b {
                    if q1_pi[k] <= q2_pi[k] {
                        mask1[k] = -1.0 / b as f32;
                    } else {
                        mask2[k] = -1.0 / b as f32;
                    }
                }
                qf1.zero_grad();
                let grad_sa1 = qf1.backward(&q1_c, b, &mask1, false);
                qf1.zero_grad();
                qf2.zero_grad();
                let grad_sa2 = qf2.backward(&q2_c, b, &mask2, false);
                qf2.zero_grad();

                let mut grad_out = vec![0.0f32; b * 2 * ad];
                let ls_scale = 0.5 * (LOG_STD_MAX - LOG_STD_MIN);
                for k in 0..b {
                    for d in 0..ad {
                        let idx = k * ad + d;
                        let sa_idx = k * (od + ad) + od + d;
                        let dq_da = grad_sa1[sa_idx] + grad_sa2[sa_idx];
                        let yt = pi.y_t[idx];
                        let one_m_y2 = 1.0 - yt * yt;
                        let sc = bound[d];
                        // d(alpha * log_prob / B) / d(x_t) via tanh Jacobian term
                        let djac_dxt = (2.0 * sc * yt * one_m_y2) / (sc * one_m_y2 + 1e-6);
                        let dl_dxt = dq_da * sc * one_m_y2 + (alpha / b as f32) * djac_dxt;
                        let dl_dmean = dl_dxt;
                        let dl_dlog_std = dl_dxt * (pi.std[idx] * pi.eps[idx]) - (alpha / b as f32);
                        let lt = pi.ls_tanh[idx];
                        let dl_draw_ls = dl_dlog_std * ls_scale * (1.0 - lt * lt);

                        grad_out[k * 2 * ad + d] = dl_dmean;
                        grad_out[k * 2 * ad + ad + d] = dl_draw_ls;
                    }
                }
                actor.zero_grad();
                let _ = actor.backward(&pi.cache, b, &grad_out, false);
                actor.adam_step(cfg.policy_lr, a_adam_t);

                if cfg.autotune {
                    let g_la: f32 = -pi
                        .log_prob
                        .iter()
                        .map(|lp| lp + target_entropy)
                        .sum::<f32>()
                        / b as f32;
                    m_alpha = 0.9 * m_alpha + 0.1 * g_la;
                    v_alpha = 0.999 * v_alpha + 0.001 * g_la * g_la;
                    let bc1 = 1.0 - 0.9f32.powf(a_adam_t);
                    let bc2 = 1.0 - 0.999f32.powf(a_adam_t);
                    log_alpha -= cfg.q_lr * (m_alpha / bc1) / ((v_alpha / bc2).sqrt() + 1e-5);
                    log_alpha = log_alpha.clamp(-5.0, 2.0);
                    alpha = log_alpha.exp();
                }
                a_adam_t += 1.0;
                profile.actor(tick);
            }

            if step % cfg.target_network_frequency == 0 {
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
                "sac step {}/{} ep_return {:.1} alpha {:.3} elapsed {:.1}s",
                step + 1,
                cfg.total_steps,
                avg,
                alpha,
                start.elapsed().as_secs_f64()
            );
        }
    }
    profile.report();
    if recent.is_empty() {
        0.0
    } else {
        recent.iter().sum::<f32>() / recent.len() as f32
    }
}

/// Vectorized SAC over `VecEnv` (supports persistent thread pool with `parallel_steps`).
pub fn run_vec(cfg: &Config, venv: &mut crate::vec_env::VecEnv, parallel_steps: bool) -> f32 {
    let (od, ad, bound, n_envs) = (
        venv.obs_dim(),
        venv.act_dim(),
        venv.act_bound(),
        venv.num_envs(),
    );
    let mut rng = Rng::new(cfg.seed);
    let mut actor = Net::new_with_act(
        &mut rng,
        &[od, cfg.hidden, cfg.hidden, 2 * ad],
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
    let (mut target_qf1, mut target_qf2) = (qf1.clone(), qf2.clone());
    let target_entropy = -(ad as f32);
    let (mut log_alpha, mut m_alpha, mut v_alpha, mut alpha) =
        (cfg.alpha.ln(), 0.0f32, 0.0f32, cfg.alpha);
    let mut rb = ReplayBuffer::new(cfg.buffer_size, od, ad);
    let mut obs = venv.reset_all(&mut rng);
    let mut ep_ret = vec![0.0f32; n_envs];
    let mut recent: Vec<f32> = Vec::new();
    let (mut q_adam_t, mut a_adam_t) = (1.0f32, 1.0f32);
    let iters = cfg.total_steps.div_ceil(n_envs);

    for step in 0..iters {
        let global = step * n_envs;
        let actions = if global < cfg.learning_starts {
            (0..n_envs * ad)
                .map(|i| rng.uniform(-bound[i % ad], bound[i % ad]))
                .collect::<Vec<f32>>()
        } else {
            sample_actor(&actor, &obs, n_envs, &bound, &mut rng).action
        };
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
            let next_pi = sample_actor(&actor, &batch.next_obs, b, &bound, &mut rng);
            let next_sa = concat_obs_act(&batch.next_obs, &next_pi.action, b, od, ad);
            let (tq1, tq2) = (
                target_qf1.forward_eval(&next_sa, b),
                target_qf2.forward_eval(&next_sa, b),
            );
            let sa = concat_obs_act(&batch.obs, &batch.act, b, od, ad);
            let ((q1, c1), (q2, c2)) = (qf1.forward(&sa, b), qf2.forward(&sa, b));
            let mut gq1 = vec![0.0f32; b];
            let mut gq2 = vec![0.0f32; b];
            for k in 0..b {
                let target = batch.rew[k]
                    + cfg.gamma
                        * (1.0 - batch.done[k])
                        * (tq1[k].min(tq2[k]) - alpha * next_pi.log_prob[k]);
                gq1[k] = 2.0 * (q1[k] - target) / b as f32;
                gq2[k] = 2.0 * (q2[k] - target) / b as f32;
            }
            qf1.zero_grad();
            let _ = qf1.backward(&c1, b, &gq1, false);
            qf1.adam_step(cfg.q_lr, q_adam_t);
            qf2.zero_grad();
            let _ = qf2.backward(&c2, b, &gq2, false);
            qf2.adam_step(cfg.q_lr, q_adam_t);
            q_adam_t += 1.0;

            if step % cfg.policy_frequency == 0 {
                let pi = sample_actor(&actor, &batch.obs, b, &bound, &mut rng);
                let pi_sa = concat_obs_act(&batch.obs, &pi.action, b, od, ad);
                let ((q1_pi, q1_c), (q2_pi, q2_c)) =
                    (qf1.forward(&pi_sa, b), qf2.forward(&pi_sa, b));
                let mut m1 = vec![0.0f32; b];
                let mut m2 = vec![0.0f32; b];
                for k in 0..b {
                    if q1_pi[k] <= q2_pi[k] {
                        m1[k] = -1.0 / b as f32;
                    } else {
                        m2[k] = -1.0 / b as f32;
                    }
                }
                qf1.zero_grad();
                let gs1 = qf1.backward(&q1_c, b, &m1, false);
                qf1.zero_grad();
                qf2.zero_grad();
                let gs2 = qf2.backward(&q2_c, b, &m2, false);
                qf2.zero_grad();
                let mut grad_out = vec![0.0f32; b * 2 * ad];
                let ls_scale = 0.5 * (LOG_STD_MAX - LOG_STD_MIN);
                for k in 0..b {
                    for (d, &sc) in bound.iter().enumerate() {
                        let idx = k * ad + d;
                        let dq_da = gs1[k * (od + ad) + od + d] + gs2[k * (od + ad) + od + d];
                        let yt = pi.y_t[idx];
                        let omy2 = 1.0 - yt * yt;
                        let djac = (2.0 * sc * yt * omy2) / (sc * omy2 + 1e-6);
                        let dl_dxt = dq_da * sc * omy2 + (alpha / b as f32) * djac;
                        let dl_dls = dl_dxt * (pi.std[idx] * pi.eps[idx]) - (alpha / b as f32);
                        let lt = pi.ls_tanh[idx];
                        grad_out[k * 2 * ad + d] = dl_dxt;
                        grad_out[k * 2 * ad + ad + d] = dl_dls * ls_scale * (1.0 - lt * lt);
                    }
                }
                actor.zero_grad();
                let _ = actor.backward(&pi.cache, b, &grad_out, false);
                actor.adam_step(cfg.policy_lr, a_adam_t);
                if cfg.autotune {
                    let g_la = -pi
                        .log_prob
                        .iter()
                        .map(|lp| lp + target_entropy)
                        .sum::<f32>()
                        / b as f32;
                    m_alpha = 0.9 * m_alpha + 0.1 * g_la;
                    v_alpha = 0.999 * v_alpha + 0.001 * g_la * g_la;
                    log_alpha = (log_alpha
                        - cfg.q_lr * (m_alpha / (1.0 - 0.9f32.powf(a_adam_t)))
                            / ((v_alpha / (1.0 - 0.999f32.powf(a_adam_t))).sqrt() + 1e-5))
                        .clamp(-5.0, 2.0);
                    alpha = log_alpha.exp();
                }
                a_adam_t += 1.0;
            }
            if step % cfg.target_network_frequency == 0 {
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
    fn sac_pendulum_smoke() {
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
