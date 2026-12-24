//! SAC (Soft Actor-Critic) for continuous control over any `Env`.
//! Squashed Gaussian policy,
//! twin Q critics, target networks, and automatic entropy temperature tuning.
//! Std-only.

use crate::collector::{Collector, Envs};
use crate::env::{Env, Rng};
use crate::mlp::{Activation, Net};
use crate::replay::ReplayBuffer;
use crate::vec_env::ActionBatch;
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
    pub layer_norm: bool,
    pub utd_ratio: usize,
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
            hidden: 256,
            layer_norm: true,
            utd_ratio: 1,
        }
    }
}

impl Config {
    pub fn validate(&self) {
        assert!(
            self.total_steps > 0
                && self.buffer_size > 0
                && self.batch_size > 0
                && self.hidden > 0
                && self.utd_ratio > 0
                && self.policy_frequency > 0
                && self.target_network_frequency > 0
                && self.gamma.is_finite()
                && (0.0..=1.0).contains(&self.gamma)
                && self.tau.is_finite()
                && self.tau > 0.0
                && self.tau <= 1.0
                && self.policy_lr.is_finite()
                && self.policy_lr > 0.0
                && self.q_lr.is_finite()
                && self.q_lr > 0.0
                && self.alpha.is_finite()
                && self.alpha > 0.0,
            "invalid SAC configuration"
        );
    }
}

use crate::critics::{concat_obs_act, TwinQ};

struct SampledBatch {
    action: Vec<f32>,
    log_prob: Vec<f32>,
    eps: Vec<f32>,
    std: Vec<f32>,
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
            let jac = (bound[d] * (1.0 - yt * yt) + 1e-6).ln();
            lp += -0.5 * e * e - log_std - HALF_LN_2PI - jac;

            action[idx] = yt;
            eps[idx] = e;
            std_v[idx] = std;
            ls_tanh[idx] = lt;
        }
        log_prob[k] = lp;
    }
    SampledBatch {
        action,
        log_prob,
        eps,
        std: std_v,
        ls_tanh,
        cache,
    }
}

pub fn run(cfg: &Config, env: &mut dyn Env) -> f32 {
    run_observed(cfg, env, |_, _| {})
}

/// Inspect the Gaussian actor before and after training, with its optimizer step count.
pub fn run_observed(cfg: &Config, env: &mut dyn Env, observe: impl FnMut(&Net, usize)) -> f32 {
    train(cfg, Envs::Single(env), observe)
}

/// Vectorized SAC over `VecEnv` (supports persistent thread pool with `parallel_steps`).
pub fn run_vec(cfg: &Config, venv: &mut crate::vec_env::VecEnv, parallel_steps: bool) -> f32 {
    train(cfg, Envs::Batch(venv, parallel_steps), |_, _| {})
}
fn train(cfg: &Config, envs: Envs<'_>, mut observe: impl FnMut(&Net, usize)) -> f32 {
    let single = envs.single();
    let (od, ad, n_envs) = envs.shape();
    let iters = crate::collector::complete_batches(cfg.total_steps, n_envs);
    let bound = envs.bounds();
    let mut rng = Rng::new(cfg.seed);
    let mut actor = Net::new_with_act(
        &mut rng,
        &[od, cfg.hidden, cfg.hidden, 2 * ad],
        Activation::ELU,
    )
    .with_layer_norm(cfg.layer_norm);
    observe(&actor, 0);
    let mut critics = TwinQ::new_with_arch(
        &mut rng,
        od + ad,
        cfg.hidden,
        Activation::ELU,
        cfg.layer_norm,
    );
    let target_entropy = -(ad as f32);
    let (mut log_alpha, mut m_alpha, mut v_alpha, mut alpha) = {
        cfg.validate();
        (cfg.alpha.ln(), 0.0f32, 0.0f32, cfg.alpha)
    };
    let mut rb = ReplayBuffer::new(cfg.buffer_size, od, ad);
    let mut batch = crate::replay::ReplayBatch::with_capacity(cfg.batch_size, od, ad);
    let mut rollout = Collector::start(envs, &mut rng);
    let mut obs = rollout.obs().actor.to_vec();
    let start = Instant::now();
    let mut profile = if single {
        crate::telemetry::UpdateProfile::new()
    } else {
        Default::default()
    };
    let mut a_adam_t = 1.0f32;
    let mut grad_step = 0usize;
    let updates_per_iter = n_envs * cfg.utd_ratio;

    for step in 0..iters {
        let global = step * n_envs;
        let mut actions = if global < cfg.learning_starts {
            (0..n_envs * ad)
                .map(|_| rng.uniform(-1., 1.))
                .collect::<Vec<f32>>()
        } else {
            sample_actor(&actor, &obs, n_envs, &bound, &mut rng).action
        };
        crate::env::scale_to_env(&mut actions, &bound);
        let transition = rollout.step(ActionBatch::Continuous(&actions), &mut rng);
        rb.push_batch(&obs, &actions, &transition);
        obs.copy_from_slice(transition.obs.actor);
        // Scalar sampling uses replacement even if there are fewer rows than a batch.
        if global >= cfg.learning_starts && (single || rb.len() >= cfg.batch_size) {
            for _ in 0..updates_per_iter {
                let tick = profile.now();
                rb.sample_into(cfg.batch_size, &mut rng, &mut batch);
                let b = cfg.batch_size;

                // Critic update (fused with Polyak target blend when updating targets this step)
                let mut next_pi = sample_actor(&actor, &batch.next_obs, b, &bound, &mut rng);
                crate::env::scale_to_env(&mut next_pi.action, &bound);
                let do_polyak = grad_step.is_multiple_of(cfg.target_network_frequency);
                if do_polyak {
                    critics.update_and_polyak(
                        &batch,
                        &next_pi.action,
                        cfg.gamma,
                        cfg.q_lr,
                        cfg.tau,
                        |i, q| q - alpha * next_pi.log_prob[i],
                    );
                } else {
                    critics.update(&batch, &next_pi.action, cfg.gamma, cfg.q_lr, |i, q| {
                        q - alpha * next_pi.log_prob[i]
                    });
                }
                profile.critic(tick);

                // Delayed policy + alpha update
                if grad_step.is_multiple_of(cfg.policy_frequency) {
                    let tick = profile.now();
                    let pi = sample_actor(&actor, &batch.obs, b, &bound, &mut rng);
                    let mut physical = pi.action.clone();
                    crate::env::scale_to_env(&mut physical, &bound);
                    let pi_sa = concat_obs_act(&batch.obs, &physical, b, od, ad);
                    let [qf1, qf2] = &mut critics.online;
                    let ((q1_pi, q1_c), (q2_pi, q2_c)) =
                        if let Some(runner) = critics.runner.as_mut() {
                            runner.join(|| qf1.forward(&pi_sa, b), || qf2.forward(&pi_sa, b))
                        } else {
                            (qf1.forward(&pi_sa, b), qf2.forward(&pi_sa, b))
                        };

                    let mut mask1 = vec![0.0f32; b];
                    let mut mask2 = vec![0.0f32; b];
                    for k in 0..b {
                        if q1_pi[k] <= q2_pi[k] {
                            mask1[k] = -1.0 / b as f32;
                        } else {
                            mask2[k] = -1.0 / b as f32;
                        }
                    }
                    let (grad_sa1, grad_sa2) = if let Some(runner) = critics.runner.as_mut() {
                        runner.join(
                            || qf1.backward_input(&q1_c, b, &mask1),
                            || qf2.backward_input(&q2_c, b, &mask2),
                        )
                    } else {
                        (
                            qf1.backward_input(&q1_c, b, &mask1),
                            qf2.backward_input(&q2_c, b, &mask2),
                        )
                    };

                    let mut grad_out = vec![0.0f32; b * 2 * ad];
                    let ls_scale = 0.5 * (LOG_STD_MAX - LOG_STD_MIN);
                    for k in 0..b {
                        for d in 0..ad {
                            let idx = k * ad + d;
                            let sa_idx = k * (od + ad) + od + d;
                            let dq_da = grad_sa1[sa_idx] + grad_sa2[sa_idx];
                            let yt = pi.action[idx];
                            let one_m_y2 = 1.0 - yt * yt;
                            let sc = bound[d];
                            // d(alpha * log_prob / B) / d(x_t) via tanh Jacobian term
                            let djac_dxt = (2.0 * sc * yt * one_m_y2) / (sc * one_m_y2 + 1e-6);
                            let dl_dxt = dq_da * sc * one_m_y2 + (alpha / b as f32) * djac_dxt;
                            let dl_dmean = dl_dxt;
                            let dl_dlog_std =
                                dl_dxt * (pi.std[idx] * pi.eps[idx]) - (alpha / b as f32);
                            let lt = pi.ls_tanh[idx];
                            let dl_draw_ls = dl_dlog_std * ls_scale * (1.0 - lt * lt);

                            grad_out[k * 2 * ad + d] = dl_dmean;
                            grad_out[k * 2 * ad + ad + d] = dl_draw_ls;
                        }
                    }
                    actor.backward_parameters(&pi.cache, b, &grad_out);
                    actor.adam_zero(cfg.policy_lr, a_adam_t);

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

                grad_step += 1;
            }
        }

        if single && (step + 1) % (cfg.total_steps / 5).max(1) == 0 {
            let avg = rollout.average();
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
    observe(&actor, (a_adam_t - 1.) as usize);
    rollout.average()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::Pendulum;

    #[test]
    #[should_panic(expected = "total_steps")]
    fn rejects_partial_vector_step() {
        let mut env = crate::vec_env::VecEnv::new(vec![
            Box::new(Pendulum::new(32)),
            Box::new(Pendulum::new(32)),
        ]);
        run_vec(
            &Config {
                total_steps: 5,
                ..Default::default()
            },
            &mut env,
            false,
        );
    }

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
