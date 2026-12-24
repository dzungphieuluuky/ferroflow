//! DQN (Deep Q-Network) for discrete-action environments (e.g. CartPole).

use crate::mlp::{Activation, Net};
use crate::replay::ReplayBuffer;
use crate::{
    collector::{Collector, Envs},
    env::{ActionSpace, Env, Rng},
    vec_env::ActionBatch,
};
use std::time::Instant;

#[derive(Clone)]
pub struct Config {
    pub seed: u64,
    pub total_steps: usize,
    pub lr: f32,
    pub buffer_size: usize,
    pub gamma: f32,
    pub tau: f32,
    pub target_network_frequency: usize,
    pub batch_size: usize,
    pub start_e: f32,
    pub end_e: f32,
    pub exploration_fraction: f32,
    pub learning_starts: usize,
    pub train_frequency: usize,
    pub hidden: usize,
    pub layer_norm: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            seed: 1,
            total_steps: 50_000,
            lr: 2.5e-4,
            buffer_size: 10_000,
            gamma: 0.99,
            tau: 1.0,
            target_network_frequency: 500,
            batch_size: 128,
            start_e: 1.0,
            end_e: 0.05,
            exploration_fraction: 0.5,
            learning_starts: 1_000,
            train_frequency: 10,
            hidden: 128,
            layer_norm: true,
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
                && self.train_frequency > 0
                && self.target_network_frequency > 0
                && self.lr.is_finite()
                && self.lr > 0.0
                && self.gamma.is_finite()
                && (0.0..=1.0).contains(&self.gamma)
                && self.tau.is_finite()
                && self.tau > 0.0
                && self.tau <= 1.0
                && self.start_e.is_finite()
                && self.end_e.is_finite()
                && self.exploration_fraction.is_finite()
                && self.exploration_fraction >= 0.0,
            "invalid DQN configuration"
        );
    }
}

fn linear_schedule(start_e: f32, end_e: f32, duration: usize, t: usize) -> f32 {
    if duration == 0 {
        return end_e;
    }
    let slope = (end_e - start_e) / duration as f32;
    (slope * t as f32 + start_e).max(end_e)
}

fn argmax(vals: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = vals[0];
    for (i, &v) in vals.iter().enumerate().skip(1) {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best
}

pub fn run(cfg: &Config, env: &mut dyn Env) -> f32 {
    run_observed(cfg, env, |_, _| {})
}

/// Inspect initial and final Q networks and the completed optimizer step count.
pub fn run_observed(cfg: &Config, env: &mut dyn Env, mut observe: impl FnMut(&Net, usize)) -> f32 {
    cfg.validate();
    let mut rng = Rng::new(cfg.seed);
    let od = env.obs_spec().actor_dim;
    let ActionSpace::Discrete { n: n_act } = env.action_space() else {
        panic!("DQN requires discrete actions")
    };
    assert!(n_act > 0);
    let mut q_net = Net::new_with_act(
        &mut rng,
        &[od, cfg.hidden, cfg.hidden, n_act],
        Activation::ELU,
    )
    .with_layer_norm(cfg.layer_norm);
    observe(&q_net, 0);
    let mut target_net = q_net.clone();
    let mut rb = ReplayBuffer::<usize>::new(cfg.buffer_size, od, 1);
    let mut batch = crate::replay::ReplayBatch::<usize>::with_capacity(cfg.batch_size, od, 1);

    let mut rollout = Collector::start(Envs::Single(env), &mut rng);
    let mut obs = rollout.obs().actor.to_vec();
    let mut adam_t = 1.0f32;
    let exp_dur = (cfg.exploration_fraction * cfg.total_steps as f32) as usize;
    let start = Instant::now();

    for step in 0..cfg.total_steps {
        let eps = linear_schedule(cfg.start_e, cfg.end_e, exp_dur, step);
        let action = if rng.next_f32() < eps {
            (rng.next_u64() as usize) % n_act
        } else {
            let q = q_net.forward_eval(&obs, 1);
            argmax(&q)
        };
        let transition = rollout.step(ActionBatch::Discrete(&[action]), &mut rng);
        rb.push_batch(&obs, &[action], &transition);
        obs.copy_from_slice(transition.obs.actor);

        if step >= cfg.learning_starts && step % cfg.train_frequency == 0 {
            rb.sample_into(cfg.batch_size, &mut rng, &mut batch);
            let b = cfg.batch_size;
            let next_q = target_net.forward_eval(&batch.next_obs, b);
            let (cur_q, cache) = q_net.forward(&batch.obs, b);
            let mut grad_q = vec![0.0f32; b * n_act];
            for k in 0..b {
                let mut max_nq = next_q[k * n_act];
                for a in 1..n_act {
                    max_nq = max_nq.max(next_q[k * n_act + a]);
                }
                let td_target = batch.rew[k] + cfg.gamma * (1.0 - batch.done[k]) * max_nq;
                let a_idx = batch.act[k];
                let diff = cur_q[k * n_act + a_idx] - td_target;
                grad_q[k * n_act + a_idx] = 2.0 * diff / b as f32;
            }
            q_net.backward_parameters(&cache, b, &grad_q);
            q_net.clip_adam_zero(10.0, cfg.lr, adam_t);
            adam_t += 1.0;
        }

        if step > 0 && step % cfg.target_network_frequency == 0 {
            target_net.polyak_from(&q_net, cfg.tau);
        }

        if (step + 1) % (cfg.total_steps / 5).max(1) == 0 {
            let avg = rollout.average();
            println!(
                "dqn step {}/{} ep_return {:.1} eps {:.2} elapsed {:.1}s",
                step + 1,
                cfg.total_steps,
                avg,
                eps,
                start.elapsed().as_secs_f64()
            );
        }
    }
    observe(&q_net, (adam_t - 1.) as usize);
    rollout.average()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dqn_uses_env_dimensions_and_discrete_actions() {
        use crate::env::{ActionRef, ObsMut, ObsSpec, Termination};
        struct ThreeActions(usize);
        impl Env for ThreeActions {
            fn obs_spec(&self) -> ObsSpec {
                ObsSpec {
                    actor_dim: 1,
                    critic_dim: None,
                }
            }
            fn action_space(&self) -> ActionSpace {
                ActionSpace::Discrete { n: 3 }
            }
            fn reset(&mut self, _: &mut Rng, out: ObsMut<'_>) {
                out.actor[0] = 0.;
            }
            fn step(&mut self, action: ActionRef<'_>, out: ObsMut<'_>) -> (f32, Termination) {
                assert!(matches!(action, ActionRef::Discrete(0..=2)));
                self.0 += 1;
                out.actor[0] = 1.;
                (
                    2.,
                    Termination {
                        terminated: true,
                        truncated: false,
                    },
                )
            }
        }
        let mut env = ThreeActions(0);
        let cfg = Config {
            total_steps: 3,
            ..Config::default()
        };
        let score = run_observed(&cfg, &mut env, |q, _| {
            assert_eq!(q.layers[0].in_dim, 1);
            assert_eq!(q.layers.last().unwrap().out_dim, 3);
        });
        assert_eq!(env.0, 3);
        assert_eq!(score, 2.);
    }

    #[test]
    fn dqn_cartpole_smoke() {
        let cfg = Config {
            total_steps: 1_500,
            learning_starts: 200,
            batch_size: 32,
            hidden: 32,
            ..Default::default()
        };
        let ret = run(&cfg, &mut crate::env::CartPole::new(500));
        assert!(ret.is_finite() && ret > 0.0);
    }
}
