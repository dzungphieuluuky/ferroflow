//! TD3 (Twin Delayed DDPG) for continuous control over any `Env`.

use crate::collector::{Collector, Envs};
use crate::env::{Env, Rng};
use crate::mlp::{Activation, Net};
use crate::replay::{ReplayBatch, ReplayBuffer};
use crate::vec_env::ActionBatch;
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
    pub layer_norm: bool,
    pub utd_ratio: usize,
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
                && self.lr.is_finite()
                && self.lr > 0.0
                && self.gamma.is_finite()
                && (0.0..=1.0).contains(&self.gamma)
                && self.tau.is_finite()
                && self.tau > 0.0
                && self.tau <= 1.0
                && self.policy_noise.is_finite()
                && self.policy_noise >= 0.0
                && self.exploration_noise.is_finite()
                && self.exploration_noise >= 0.0
                && self.noise_clip.is_finite()
                && self.noise_clip >= 0.0,
            "invalid TD3 configuration"
        );
    }
}

use crate::critics::{concat_obs_act, TwinQ};

/// Gradient of negative mean Q with respect to actions in physical units.
pub(crate) fn action_gradient(critic: &mut Net, batch: &ReplayBatch, act: &[f32]) -> Vec<f32> {
    let b = batch.rew.len();
    let od = batch.obs.len() / b;
    let ad = act.len() / b;
    let sa = concat_obs_act(&batch.obs, act, b, od, ad);
    let (_, cache) = critic.forward(&sa, b);
    let grad = critic.backward_input(&cache, b, &vec![-1.0 / b as f32; b]);
    grad.chunks_exact(od + ad)
        .flat_map(|row| row[od..].iter().copied())
        .collect()
}

fn sample(actor: &Net, obs: &[f32], b: usize) -> Vec<f32> {
    actor
        .forward_eval(obs, b)
        .into_iter()
        .map(f32::tanh)
        .collect()
}
fn update_actor(
    actor: &mut Net,
    batch: &ReplayBatch,
    bound: &[f32],
    critic: &mut Net,
    lr: f32,
    optimizer: &mut crate::mlp::Adam,
) {
    let b = batch.rew.len();
    let (mut raw, cache) = actor.forward(&batch.obs, b);
    for x in &mut raw {
        *x = x.tanh();
    }
    let mut act = raw.clone();
    crate::env::scale_to_env(&mut act, bound);
    let mut grad = action_gradient(critic, batch, &act);
    for ((g, x), s) in grad.iter_mut().zip(raw).zip(bound.iter().cycle()) {
        *g *= *s * (1. - x * x);
    }
    actor.backward_parameters(&cache, b, &grad);
    optimizer.step_zero(actor, lr, 0.);
}

fn deterministic(rng: &mut Rng, od: usize, ad: usize, cfg: &Config) -> Net {
    Net::new_with_act(rng, &[od, cfg.hidden, cfg.hidden, ad], Activation::Elu)
        .with_layer_norm(cfg.layer_norm)
}

pub fn run(cfg: &Config, env: &mut dyn Env) -> f32 {
    run_observed(cfg, env, |_, _| {})
}

/// Inspect the deterministic actor before and after training, with its optimizer step count.
pub fn run_observed(cfg: &Config, env: &mut dyn Env, observe: impl FnMut(&Net, usize)) -> f32 {
    learn(cfg, Envs::Single(env), observe)
}
/// Vectorized TD3 over `VecEnv` (supports persistent thread pool with `parallel_steps`).
pub fn run_vec(cfg: &Config, venv: &mut crate::vec_env::VecEnv, parallel_steps: bool) -> f32 {
    learn(cfg, Envs::Batch(venv, parallel_steps), |_, _| {})
}
fn learn(cfg: &Config, envs: Envs<'_>, mut observe: impl FnMut(&Net, usize)) -> f32 {
    let single = envs.single();
    let (od, ad, n_envs) = envs.shape();
    let iters = crate::collector::complete_batches(cfg.total_steps, n_envs);
    let bound = envs.bounds();
    let mut rng = Rng::new(cfg.seed);
    let mut actor = deterministic(&mut rng, od, ad, cfg);
    observe(&actor, 0);
    cfg.validate();
    let mut critics = TwinQ::new_with_arch(
        &mut rng,
        od + ad,
        cfg.hidden,
        Activation::Elu,
        cfg.layer_norm,
    );
    let mut target_actor = actor.clone();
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
    let mut optimizer = crate::mlp::Adam::default();
    let mut grad_step = 0usize;
    let updates_per_iter = n_envs * cfg.utd_ratio;

    for step in 0..iters {
        let global = step * n_envs;
        let mut actions = if global < cfg.learning_starts {
            (0..n_envs * ad).map(|_| rng.uniform(-1., 1.)).collect()
        } else {
            let mut actions = sample(&actor, &obs, n_envs);
            for x in &mut actions {
                *x += rng.normal() * cfg.exploration_noise;
            }
            actions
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

                // Target policy smoothing
                let mut next_act = sample(&target_actor, &batch.next_obs, b);
                for x in &mut next_act {
                    *x += (rng.normal() * cfg.policy_noise).clamp(-cfg.noise_clip, cfg.noise_clip);
                }
                crate::env::scale_to_env(&mut next_act, &bound);
                critics.update(&batch, &next_act, cfg.gamma, cfg.lr, |_, q| q);
                profile.critic(tick);

                if grad_step.is_multiple_of(cfg.policy_frequency) {
                    let tick = profile.now();
                    update_actor(
                        &mut actor,
                        &batch,
                        &bound,
                        &mut critics.online[0],
                        cfg.lr,
                        &mut optimizer,
                    );

                    profile.actor(tick);

                    target_actor.polyak_from(&actor, cfg.tau);
                    critics.polyak(cfg.tau);
                }
                grad_step += 1;
            }
        }

        if single && (step + 1) % (cfg.total_steps / 5).max(1) == 0 {
            let avg = rollout.average();
            println!(
                "td3 step {}/{} ep_return {:.1} elapsed {:.1}s",
                step + 1,
                cfg.total_steps,
                avg,
                start.elapsed().as_secs_f64()
            );
        }
    }
    profile.report();
    observe(&actor, optimizer.steps());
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
