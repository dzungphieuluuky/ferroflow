//! Continuous-action DDPG: Burn actor/critic, autodiff, Adam, target networks.
//! The host collects transitions; only policy inference and gradient updates
//! use Burn. Timeouts keep their final observation and bootstrap correctly.
use crate::fpo_backend::{import_linear, read, upload};
use burn::{
    nn::Linear,
    optim::{AdamConfig, GradientsParams, ModuleOptimizer},
    prelude::*,
    tensor::activation::relu,
};
use ferroflow::{
    env::{Env, Rng},
    mlp::{Activation, Net},
    replay::{ReplayBatch, ReplayBuffer},
    td3::Config,
};

#[derive(Module, Debug)]
pub(crate) struct Network {
    pub(crate) layers: Vec<Linear>,
}

impl Network {
    pub(crate) fn new(rng: &mut Rng, dims: &[usize], device: &Device) -> Self {
        let net = Net::new_with_act(rng, dims, Activation::ReLU);
        Self {
            layers: net
                .layers
                .iter()
                .map(|l| import_linear(l, device))
                .collect(),
        }
    }

    pub(crate) fn forward(&self, mut x: Tensor<2>) -> Tensor<2> {
        let (last, hidden) = self.layers.split_last().expect("at least one layer");
        for layer in hidden {
            x = relu(layer.forward(x));
        }
        last.forward(x)
    }

    pub(crate) fn polyak_from(&mut self, online: &Self, tau: f32) {
        assert!(tau.is_finite() && (0.0..=1.0).contains(&tau));
        assert_eq!(self.layers.len(), online.layers.len());
        for (dst, src) in self.layers.iter_mut().zip(&online.layers) {
            let next = src.weight.val().detach();
            dst.weight = dst
                .weight
                .clone()
                .map(|x| (x * (1. - tau) + next * tau).detach());
            let next_b = src.bias.as_ref().expect("bias").val().detach();
            let bias = dst.bias.take().expect("bias");
            dst.bias = Some(bias.map(|x| (x * (1. - tau) + next_b * tau).detach()));
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DdpgHealth {
    pub actor_loss: f32,
    pub critic_loss: f32,
}

/// DDPG model with independently optimized actor and single critic.
/// Public API supports fully deterministic one-step and replay training.
pub struct BurnDdpg {
    actor: Network,
    critic: Network,
    target_actor: Network,
    target_critic: Network,
    actor_optimizer: ModuleOptimizer,
    critic_optimizer: ModuleOptimizer,
    device: Device,
    obs_dim: usize,
    act_dim: usize,
    bound: Vec<f32>,
}

impl BurnDdpg {
    pub fn new(
        rng: &mut Rng,
        obs_dim: usize,
        bound: Vec<f32>,
        hidden: usize,
        device: &Device,
    ) -> Self {
        assert!(obs_dim > 0 && hidden > 0 && !bound.is_empty());
        assert!(bound.iter().all(|b| b.is_finite() && *b > 0.));
        let act_dim = bound.len();
        let d = device.clone().autodiff();
        let actor = Network::new(rng, &[obs_dim, hidden, hidden, act_dim], &d).train();
        let critic = Network::new(rng, &[obs_dim + act_dim, hidden, hidden, 1], &d).train();
        let target_actor = actor.valid();
        let target_critic = critic.valid();
        Self {
            actor,
            critic,
            target_actor,
            target_critic,
            actor_optimizer: AdamConfig::new().init(),
            critic_optimizer: AdamConfig::new().init(),
            device: d,
            obs_dim,
            act_dim,
            bound,
        }
    }

    fn bounds(&self, batch: usize) -> Tensor<2> {
        upload(&self.bound, [1, self.act_dim], &self.device)
            * Tensor::ones([batch, self.act_dim], &self.device)
    }

    pub fn actions(&self, observations: &[f32]) -> Vec<f32> {
        assert_eq!(observations.len() % self.obs_dim, 0);
        let b = observations.len() / self.obs_dim;
        assert!(b > 0);
        let x = upload(observations, [b, self.obs_dim], &self.device);
        read(self.actor.valid().forward(x).tanh() * self.bounds(b))
    }

    pub fn update(&mut self, data: &ReplayBatch, gamma: f32, tau: f32, lr: f32) -> DdpgHealth {
        let b = data.rew.len();
        assert!(b > 0 && data.obs.len() == b * self.obs_dim);
        assert_eq!(data.next_obs.len(), b * self.obs_dim);
        assert_eq!(data.act.len(), b * self.act_dim);
        assert_eq!(data.done.len(), b);
        assert!(gamma.is_finite() && (0.0..=1.0).contains(&gamma));
        assert!(tau.is_finite() && (0.0..=1.0).contains(&tau));
        assert!(lr.is_finite() && lr > 0.);
        assert!(data
            .obs
            .iter()
            .chain(&data.next_obs)
            .chain(&data.act)
            .chain(&data.rew)
            .chain(&data.done)
            .all(|v| v.is_finite()));
        assert!(data.done.iter().all(|d| *d == 0. || *d == 1.));
        let d = &self.device;
        let obs = upload(&data.obs, [b, self.obs_dim], d);
        let next = upload(&data.next_obs, [b, self.obs_dim], d);
        let action = upload(&data.act, [b, self.act_dim], d);
        let target_act = self.target_actor.forward(next.clone()).tanh() * self.bounds(b);
        let tq = self
            .target_critic
            .forward(Tensor::cat(vec![next, target_act], 1))
            .reshape([b]);
        let q = self
            .critic
            .forward(Tensor::cat(vec![obs.clone(), action], 1))
            .reshape([b]);
        let critic_loss = crate::ddpg_critic_loss(
            q,
            upload(&data.rew, [b], d),
            upload(&data.done, [b], d),
            tq,
            gamma,
        );
        let c_value = critic_loss.clone().into_scalar::<f32>();
        assert!(c_value.is_finite(), "nonfinite DDPG critic loss");
        let critic_grads = GradientsParams::from_grads(critic_loss.backward(), &self.critic);
        self.critic = self
            .critic_optimizer
            .step(lr as f64, self.critic.clone(), critic_grads);

        let pi = self.actor.forward(obs.clone()).tanh() * self.bounds(b);
        let q_pi = self
            .critic
            .forward(Tensor::cat(vec![obs, pi], 1))
            .reshape([b]);
        let actor_loss = crate::ddpg_actor_loss(q_pi);
        let a_value = actor_loss.clone().into_scalar::<f32>();
        assert!(a_value.is_finite(), "nonfinite DDPG actor loss");
        let actor_grads = GradientsParams::from_grads(actor_loss.backward(), &self.actor);
        self.actor = self
            .actor_optimizer
            .step(lr as f64, self.actor.clone(), actor_grads);
        self.target_actor.polyak_from(&self.actor, tau);
        self.target_critic.polyak_from(&self.critic, tau);
        DdpgHealth {
            actor_loss: a_value,
            critic_loss: c_value,
        }
    }
}

/// Online DDPG. This is a learning run and belongs on the approved Colab host.
pub fn run_burn_ddpg(cfg: &Config, env: &mut dyn Env, device: &Device) -> f32 {
    run_burn_ddpg_observed(cfg, env, device, 0, |_, _, _, _| {})
}

/// Observe snapshots without consuming the trainer RNG; checkpoints are optional.
pub fn run_burn_ddpg_observed(
    cfg: &Config,
    env: &mut dyn Env,
    device: &Device,
    eval_every: usize,
    mut observe: impl FnMut(&BurnDdpg, usize, usize, f32),
) -> f32 {
    crate::validate_replay(
        cfg.total_steps,
        cfg.learning_starts,
        cfg.buffer_size,
        cfg.batch_size,
        1,
    )
    .expect("invalid replay budget");
    assert!(cfg.exploration_noise.is_finite() && cfg.exploration_noise >= 0.);
    let mut rng = Rng::new(cfg.seed);
    let od = env.obs_dim();
    let ad = env.act_dim();
    let bound = env.act_bound();
    assert_eq!(ad, bound.len());
    let mut policy = BurnDdpg::new(&mut rng, od, bound.clone(), cfg.hidden, device);
    let mut replay = ReplayBuffer::new(cfg.buffer_size, od, ad);
    let mut obs = env.reset(&mut rng);
    let mut update_count = 0usize;
    let mut last_loss = 0.0f32;
    observe(&policy, 0, update_count, last_loss);
    let mut episode_return = 0.0;
    let mut completed_sum = 0.0_f64;
    let mut completed_count = 0usize;
    for step in 0..cfg.total_steps {
        let mut actions = if step < cfg.learning_starts {
            bound
                .iter()
                .map(|&b| rng.uniform(-b, b))
                .collect::<Vec<_>>()
        } else {
            policy.actions(&obs)
        };
        if step >= cfg.learning_starts {
            for (a, &b) in actions.iter_mut().zip(&bound) {
                *a = (*a + rng.normal() * cfg.exploration_noise * b).clamp(-b, b);
            }
        }
        let (next, reward, terminated, truncated) = env.step_ex(&actions);
        replay.push(&obs, &actions, reward, &next, terminated);
        episode_return += reward;
        if terminated || truncated {
            completed_sum += f64::from(episode_return);
            completed_count += 1;
            episode_return = 0.;
            obs = env.reset(&mut rng);
        } else {
            obs = next;
        }
        if step >= cfg.learning_starts && replay.len() >= cfg.batch_size {
            let batch = replay.sample(cfg.batch_size, &mut rng);
            let health = policy.update(&batch, cfg.gamma, cfg.tau, cfg.lr);
            assert!(health.actor_loss.is_finite() && health.critic_loss.is_finite());
            last_loss = health.actor_loss + health.critic_loss;
            update_count += 1;
        }
        if crate::should_observe_checkpoint(step + 1, cfg.total_steps, eval_every) {
            observe(&policy, step + 1, update_count, last_loss);
        }
    }
    assert!(
        update_count > 0,
        "replay training completed without an update"
    );
    if completed_count == 0 {
        0.
    } else {
        (completed_sum / completed_count as f64) as f32
    }
}

#[cfg(all(test, feature = "cpu"))]
mod tests {
    use super::*;

    #[test]
    fn ddpg_updates_burn_weights_and_polyak_targets() {
        let mut rng = Rng::new(123);
        let mut m = BurnDdpg::new(&mut rng, 2, vec![2.], 8, &Device::flex());
        let before = m.actions(&[0.4, -0.2]);
        let target_before = read(m.target_actor.layers[0].weight.val());
        let batch = ReplayBatch {
            obs: vec![0.4, -0.2, -0.5, 0.3, 0.1, 0.1],
            next_obs: vec![0.1, 0.2, 0.2, 0.1, -0.3, 0.4],
            act: vec![0.5, -0.5, 0.1],
            sa: Vec::new(),
            rew: vec![0.8, -0.3, 0.5],
            done: vec![0., 1., 0.],
        };
        for _ in 0..4 {
            let report = m.update(&batch, 0.99, 0.1, 1e-3);
            assert!(report.actor_loss.is_finite() && report.critic_loss.is_finite());
        }
        let after = m.actions(&[0.4, -0.2]);
        assert!((after[0] - before[0]).abs() > 1e-7);
        let target_after = read(m.target_actor.layers[0].weight.val());
        assert!(target_after
            .iter()
            .zip(target_before)
            .any(|(a, b)| (a - b).abs() > 1e-8));
        assert!(after.iter().all(|v| v.is_finite() && v.abs() <= 2.));
    }
}
