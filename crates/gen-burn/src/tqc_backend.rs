//! Truncated Quantile Critics (TQC): Burn reparameterized stochastic actor,
//! independent distributional critics and target-truncated entropy Bellman
//! backups. Training is invoked explicitly on the approved remote host.
use crate::{
    ddpg_backend::Network,
    fpo_backend::{read, upload},
    tqc_quantile_loss,
};
use burn::{
    optim::{AdamConfig, GradientsParams, ModuleOptimizer},
    prelude::*,
};
use ferroflow::{
    env::{Env, Rng},
    replay::{ReplayBatch, ReplayBuffer},
};

#[derive(Clone, Debug)]
pub struct TqcConfig {
    pub seed: u64,
    pub total_steps: usize,
    pub capacity: usize,
    pub batch_size: usize,
    pub learning_starts: usize,
    pub hidden: usize,
    pub critics: usize,
    pub quantiles: usize,
    pub drop_per_critic: usize,
    pub gamma: f32,
    pub tau: f32,
    pub learning_rate: f32,
    pub entropy_alpha: f32,
    pub autotune_alpha: bool,
    pub exploration_stdev: f32,
}
impl Default for TqcConfig {
    fn default() -> Self {
        Self {
            seed: 1,
            total_steps: 50_000,
            capacity: 100_000,
            batch_size: 128,
            learning_starts: 1000,
            hidden: 256,
            critics: 2,
            quantiles: 25,
            drop_per_critic: 2,
            gamma: 0.99,
            tau: 0.005,
            learning_rate: 3e-4,
            entropy_alpha: 0.2,
            autotune_alpha: true,
            exploration_stdev: 1.,
        }
    }
}
impl TqcConfig {
    pub fn validate(&self) -> Result<(), &'static str> {
        crate::validate_replay(
            self.total_steps,
            self.learning_starts,
            self.capacity,
            self.batch_size,
            1,
        )?;
        if self.hidden == 0
            || self.critics == 0
            || self.quantiles < 2
            || self.drop_per_critic >= self.quantiles
            || self.critics.checked_mul(self.quantiles).is_none()
            || !self.gamma.is_finite()
            || !(0. ..=1.).contains(&self.gamma)
            || !self.tau.is_finite()
            || !(0. ..=1.).contains(&self.tau)
            || !self.learning_rate.is_finite()
            || self.learning_rate <= 0.
            || !self.entropy_alpha.is_finite()
            || self.entropy_alpha < 0.
            || !self.exploration_stdev.is_finite()
            || self.exploration_stdev <= 0.
        {
            Err("invalid TQC config")
        } else {
            Ok(())
        }
    }
}

/// Drop the globally highest N*drop_per_critic target quantile values,
/// retaining a single sorted distribution for each transition.
pub fn truncate_quantiles(
    values: &[f32],
    critics: usize,
    quantiles: usize,
    drop: usize,
) -> Vec<f32> {
    assert!(critics > 0 && quantiles > 1 && drop < quantiles);
    assert_eq!(values.len(), critics * quantiles);
    let mut sorted = values.to_vec();
    sort_and_trim(&mut sorted, critics * (quantiles - drop));
    sorted
}

fn sort_and_trim(pool: &mut Vec<f32>, retained: usize) {
    assert!(pool.iter().all(|x| x.is_finite()));
    pool.sort_unstable_by(f32::total_cmp);
    pool.truncate(retained);
}

#[derive(Debug, Clone, Copy)]
pub struct TqcHealth {
    pub actor_loss: f32,
    pub critic_loss: f32,
    pub target_quantiles: usize,
}

pub struct BurnTqc {
    actor: Network,
    critics: Vec<Network>,
    targets: Vec<Network>,
    actor_optimizer: ModuleOptimizer,
    critic_optimizers: Vec<ModuleOptimizer>,
    device: Device,
    observation: usize,
    action: usize,
    bounds: Vec<f32>,
    config: TqcConfig,
    alpha: f32,
    log_alpha: f32,
    m_alpha: f32,
    v_alpha: f32,
    alpha_t: f32,
    target_entropy: f32,
}
impl BurnTqc {
    pub fn new(
        rng: &mut Rng,
        observation: usize,
        bounds: Vec<f32>,
        config: &TqcConfig,
        device: &Device,
    ) -> Self {
        config.validate().expect("valid TQC configuration");
        assert!(
            observation > 0
                && !bounds.is_empty()
                && bounds.iter().all(|b| b.is_finite() && *b > 0.)
        );
        let d = device.clone().autodiff();
        let action = bounds.len();
        let actor = Network::new(
            rng,
            &[observation, config.hidden, config.hidden, action * 2],
            &d,
        )
        .train();
        let critics = (0..config.critics)
            .map(|_| {
                Network::new(
                    rng,
                    &[
                        observation + action,
                        config.hidden,
                        config.hidden,
                        config.quantiles,
                    ],
                    &d,
                )
                .train()
            })
            .collect::<Vec<_>>();
        let targets = critics.iter().map(|c| c.valid()).collect();
        let critic_optimizers = (0..config.critics)
            .map(|_| AdamConfig::new().init())
            .collect();
        let alpha = config.entropy_alpha;
        let log_alpha = if alpha > 0. { alpha.ln() } else { -5. };
        Self {
            actor,
            critics,
            targets,
            actor_optimizer: AdamConfig::new().init(),
            critic_optimizers,
            device: d,
            observation,
            action,
            bounds,
            config: config.clone(),
            alpha,
            log_alpha,
            m_alpha: 0.,
            v_alpha: 0.,
            alpha_t: 1.,
            target_entropy: -(action as f32),
        }
    }
    fn sampled_policy(
        &self,
        net: &Network,
        obs: Tensor<2>,
        noise: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>) {
        let b = obs.dims()[0];
        assert_eq!(noise.dims(), [b, self.action]);
        let output = net.forward(obs);
        let mean = output.clone().slice([0..b, 0..self.action]);
        let raw_log_std = output.slice([0..b, self.action..2 * self.action]);
        let log_std = raw_log_std.clamp(-5., 2.);
        let std = log_std.clone().exp();
        let raw = mean + std * noise.clone();
        let normalized = raw.tanh();
        let bound = upload(&self.bounds, [1, self.action], &self.device)
            * Tensor::ones([b, self.action], &self.device);
        let action = normalized.clone() * bound.clone();
        let jac = (bound * (normalized.square().neg() + 1.) + 1e-6).log();
        let gaussian_lp = (noise.square() * -0.5 - log_std - 0.918_938_5).sum_dim(1);
        let logp = (gaussian_lp - jac.sum_dim(1)).reshape([b]);
        (action, logp)
    }
    pub fn actions(&self, observations: &[f32], rng: &mut Rng) -> Vec<f32> {
        assert!(observations.len().is_multiple_of(self.observation) && !observations.is_empty());
        let b = observations.len() / self.observation;
        let stdev = self.config.exploration_stdev;
        let noise: Vec<f32> = (0..b * self.action).map(|_| rng.normal() * stdev).collect();
        read(
            self.sampled_policy(
                &self.actor.valid(),
                upload(observations, [b, self.observation], &self.device),
                upload(&noise, [b, self.action], &self.device),
            )
            .0,
        )
    }
    /// Deterministic squashed-mean actions for held-out evaluation.
    pub fn deterministic_actions(&self, observations: &[f32]) -> Vec<f32> {
        assert!(observations.len().is_multiple_of(self.observation) && !observations.is_empty());
        let b = observations.len() / self.observation;
        let output =
            self.actor
                .valid()
                .forward(upload(observations, [b, self.observation], &self.device));
        let mean = output.slice([0..b, 0..self.action]).tanh();
        let bound = upload(&self.bounds, [1, self.action], &self.device)
            * Tensor::ones([b, self.action], &self.device);
        read(mean * bound)
    }
    pub fn alpha(&self) -> f32 {
        self.alpha
    }
    pub fn update(&mut self, batch: &ReplayBatch, rng: &mut Rng) -> TqcHealth {
        let b = batch.rew.len();
        assert!(
            b > 0
                && batch.obs.len() == b * self.observation
                && batch.next_obs.len() == b * self.observation
                && batch.act.len() == b * self.action
                && batch.done.len() == b
        );
        assert!(batch.done.iter().all(|v| *v == 0. || *v == 1.));
        assert!(
            batch
                .obs
                .iter()
                .chain(&batch.next_obs)
                .chain(&batch.act)
                .chain(&batch.rew)
                .all(|v| v.is_finite()),
            "nonfinite TQC replay batch"
        );
        let d = &self.device;
        let x = upload(&batch.obs, [b, self.observation], d);
        let next = upload(&batch.next_obs, [b, self.observation], d);
        let actions = upload(&batch.act, [b, self.action], d);
        let target_noise: Vec<f32> = (0..b * self.action).map(|_| rng.normal()).collect();
        let target_eps = upload(&target_noise, [b, self.action], d);
        let (next_action, next_logp) =
            self.sampled_policy(&self.actor.valid(), next.clone(), target_eps);
        let next_sa = Tensor::cat(vec![next, next_action], 1);
        let target_dist = self
            .targets
            .iter()
            .map(|t| read(t.forward(next_sa.clone())))
            .collect::<Vec<_>>();
        let retained = self.config.critics * (self.config.quantiles - self.config.drop_per_critic);
        let mut labels = Vec::with_capacity(b * retained);
        let next_lp = read(next_logp.detach());
        let mut pool = Vec::with_capacity(self.config.critics * self.config.quantiles);
        for i in 0..b {
            pool.clear();
            for c in &target_dist {
                pool.extend_from_slice(
                    &c[i * self.config.quantiles..(i + 1) * self.config.quantiles],
                );
            }
            sort_and_trim(&mut pool, retained);
            labels.extend(pool.iter().map(|&z| {
                batch.rew[i]
                    + self.config.gamma * (1. - batch.done[i]) * (z - self.alpha * next_lp[i])
            }));
        }
        let target = upload(&labels, [b, retained], d);
        let sa = Tensor::cat(vec![x.clone(), actions], 1);
        let mut critic_sum = 0.;
        for (network, opt) in self.critics.iter_mut().zip(&mut self.critic_optimizers) {
            let current = network.forward(sa.clone());
            let loss = tqc_quantile_loss(current, target.clone(), 1.);
            let loss_value = loss.clone().into_scalar::<f32>();
            assert!(loss_value.is_finite(), "nonfinite TQC critic loss");
            critic_sum += loss_value;
            let grad = GradientsParams::from_grads(loss.backward(), network);
            *network = opt.step(self.config.learning_rate as f64, network.clone(), grad);
        }
        let actor_noise: Vec<f32> = (0..b * self.action).map(|_| rng.normal()).collect();
        let actor_eps = upload(&actor_noise, [b, self.action], d);
        let (current_actions, current_lp) = self.sampled_policy(&self.actor, x.clone(), actor_eps);
        let policy_sa = Tensor::cat(vec![x, current_actions], 1);
        let q = self
            .critics
            .iter()
            .map(|c| c.forward(policy_sa.clone()).mean_dim(1))
            .reduce(|a, b| a + b)
            .expect("nonempty critics")
            / self.config.critics as f32;
        let lp_detached = read(current_lp.clone().detach());
        let actor_loss = (current_lp * self.alpha - q.reshape([b])).mean();
        // Equivalent to E[alpha*logpi - mean Q], but avoids losing the
        // action derivative through the critic (no detach on Q).
        let actor_value = actor_loss.clone().into_scalar::<f32>();
        assert!(actor_value.is_finite(), "nonfinite TQC actor loss");
        let grad = GradientsParams::from_grads(actor_loss.backward(), &self.actor);
        self.actor =
            self.actor_optimizer
                .step(self.config.learning_rate as f64, self.actor.clone(), grad);
        if self.config.autotune_alpha && self.config.entropy_alpha > 0. {
            let g_la: f32 = -lp_detached
                .iter()
                .map(|lp| lp + self.target_entropy)
                .sum::<f32>()
                / b as f32;
            self.m_alpha = 0.9 * self.m_alpha + 0.1 * g_la;
            self.v_alpha = 0.999 * self.v_alpha + 0.001 * g_la * g_la;
            let bc1 = 1.0 - 0.9f32.powf(self.alpha_t);
            let bc2 = 1.0 - 0.999f32.powf(self.alpha_t);
            self.log_alpha -= self.config.learning_rate * (self.m_alpha / bc1)
                / ((self.v_alpha / bc2).sqrt() + 1e-5);
            self.log_alpha = self.log_alpha.clamp(-5.0, 2.0);
            self.alpha = self.log_alpha.exp();
            self.alpha_t += 1.0;
        }
        for (target, online) in self.targets.iter_mut().zip(&self.critics) {
            target.polyak_from(online, self.config.tau);
        }
        TqcHealth {
            actor_loss: actor_value,
            critic_loss: critic_sum / self.config.critics as f32,
            target_quantiles: retained,
        }
    }
}

pub fn run_burn_tqc(cfg: &TqcConfig, env: &mut dyn Env, device: &Device) -> f32 {
    run_burn_tqc_observed(cfg, env, device, 0, |_, _, _, _| {})
}

/// Observe snapshots without consuming the trainer RNG; checkpoints are optional.
pub fn run_burn_tqc_observed(
    cfg: &TqcConfig,
    env: &mut dyn Env,
    device: &Device,
    eval_every: usize,
    mut observe: impl FnMut(&BurnTqc, usize, usize, f32),
) -> f32 {
    cfg.validate().expect("valid TQC configuration");
    let mut rng = Rng::new(cfg.seed);
    let od = env.obs_dim();
    let bounds = env.act_bound();
    let mut learner = BurnTqc::new(&mut rng, od, bounds.clone(), cfg, device);
    let mut replay = ReplayBuffer::new(cfg.capacity, od, bounds.len());
    let mut obs = env.reset(&mut rng);
    let mut update_count = 0usize;
    let mut last_loss = 0.0f32;
    observe(&learner, 0, update_count, last_loss);
    let mut current = 0.;
    let mut completed_sum = 0.0_f64;
    let mut completed_count = 0usize;
    for step in 0..cfg.total_steps {
        let actions = if step < cfg.learning_starts {
            bounds
                .iter()
                .map(|&b| rng.uniform(-b, b))
                .collect::<Vec<_>>()
        } else {
            learner.actions(&obs, &mut rng)
        };
        let (next, reward, terminated, truncated) = env.step_ex(&actions);
        replay.push(&obs, &actions, reward, &next, terminated);
        current += reward;
        if terminated || truncated {
            completed_sum += f64::from(current);
            completed_count += 1;
            current = 0.;
            obs = env.reset(&mut rng);
        } else {
            obs = next;
        }
        if step >= cfg.learning_starts && replay.len() >= cfg.batch_size {
            let batch = replay.sample(cfg.batch_size, &mut rng);
            let health = learner.update(&batch, &mut rng);
            assert!(health.actor_loss.is_finite() && health.critic_loss.is_finite());
            last_loss = health.actor_loss + health.critic_loss;
            update_count += 1;
        }
        if crate::should_observe_checkpoint(step + 1, cfg.total_steps, eval_every) {
            observe(&learner, step + 1, update_count, last_loss);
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
    fn target_truncation_discards_maximum_mass() {
        assert_eq!(
            truncate_quantiles(&[4., -2., 7., 1., 3., 8.], 2, 3, 1),
            [-2., 1., 3., 4.]
        );
    }
    #[test]
    fn zero_entropy_alpha_still_updates_actor_via_critic() {
        let cfg = TqcConfig {
            hidden: 8,
            critics: 2,
            quantiles: 5,
            drop_per_critic: 1,
            entropy_alpha: 0.,
            ..Default::default()
        };
        let mut rng = Rng::new(113);
        let mut model = BurnTqc::new(&mut rng, 2, vec![2.], &cfg, &Device::flex());
        let before = read(model.actor.layers[0].weight.val());
        let batch = ReplayBatch {
            obs: vec![0.2, 0.3, -0.3, 0.4, 0.5, -0.2],
            next_obs: vec![0.1, 0.4, 0.4, -0.5, -0.3, 0.6],
            act: vec![0.2, -0.2, 0.5],
            sa: Vec::new(),
            rew: vec![1., 0.3, -0.5],
            done: vec![0., 0., 1.],
        };
        for _ in 0..6 {
            let stats = model.update(&batch, &mut rng);
            assert!(stats.actor_loss.is_finite() && stats.critic_loss.is_finite());
        }
        let after = read(model.actor.layers[0].weight.val());
        assert!(
            after.iter().zip(before).any(|(a, b)| (a - b).abs() > 1e-8),
            "At alpha=0 the actor must still maximize the critic"
        );
    }
    #[test]
    fn autotune_updates_alpha_and_deterministic_actions_are_repeatable() {
        let cfg = TqcConfig {
            hidden: 8,
            critics: 2,
            quantiles: 5,
            drop_per_critic: 1,
            entropy_alpha: 0.2,
            autotune_alpha: true,
            ..Default::default()
        };
        let mut rng = Rng::new(71);
        let mut model = BurnTqc::new(&mut rng, 2, vec![2.], &cfg, &Device::flex());
        let alpha_before = model.alpha();
        let obs = [0.2, -0.3, 0.5, 0.1];
        assert_eq!(
            model.deterministic_actions(&obs),
            model.deterministic_actions(&obs)
        );
        let batch = ReplayBatch {
            obs: vec![0.2, 0.3, -0.3, 0.4, 0.5, -0.2],
            next_obs: vec![0.1, 0.4, 0.4, -0.5, -0.3, 0.6],
            act: vec![0.2, -0.2, 0.5],
            sa: Vec::new(),
            rew: vec![1., 0.3, -0.5],
            done: vec![0., 0., 1.],
        };
        for _ in 0..4 {
            let _ = model.update(&batch, &mut rng);
        }
        assert!(
            (model.alpha() - alpha_before).abs() > 1e-6 && model.alpha().is_finite(),
            "autotuned alpha should move from {alpha_before}, got {}",
            model.alpha()
        );
    }

    #[test]
    fn tqc_updates_actor_and_critics() {
        let cfg = TqcConfig {
            hidden: 8,
            critics: 2,
            quantiles: 5,
            drop_per_critic: 1,
            ..Default::default()
        };
        let mut rng = Rng::new(19);
        let mut tqc = BurnTqc::new(&mut rng, 2, vec![2.], &cfg, &Device::flex());
        let before = read(tqc.actor.layers[0].weight.val());
        let q_before = read(tqc.critics[0].layers[0].weight.val());
        let data = ReplayBatch {
            obs: vec![0.2, -0.3, -0.4, 0.2],
            next_obs: vec![0.1, 0.2, 0.4, -0.1],
            act: vec![0.1, -0.2],
            sa: Vec::new(),
            rew: vec![1., -0.5],
            done: vec![0., 1.],
        };
        for _ in 0..3 {
            let h = tqc.update(&data, &mut rng);
            assert!(h.actor_loss.is_finite() && h.critic_loss.is_finite());
            assert_eq!(h.target_quantiles, 8);
        }
        assert!(read(tqc.actor.layers[0].weight.val())
            .iter()
            .zip(before)
            .any(|(a, b)| (a - b).abs() > 1e-8));
        assert!(read(tqc.critics[0].layers[0].weight.val())
            .iter()
            .zip(q_before)
            .any(|(a, b)| (a - b).abs() > 1e-8));
    }

    #[test]
    fn tqc_exploration_stdev_scales_sampled_actions() {
        let low = TqcConfig {
            hidden: 8,
            critics: 2,
            quantiles: 3,
            drop_per_critic: 1,
            exploration_stdev: 0.05,
            ..Default::default()
        };
        let high = TqcConfig {
            exploration_stdev: 2.0,
            ..low
        };
        let mut r1 = Rng::new(7);
        let t1 = BurnTqc::new(&mut r1, 2, vec![2.], &low, &Device::flex());
        let mut r2 = Rng::new(7);
        let t2 = BurnTqc::new(&mut r2, 2, vec![2.], &high, &Device::flex());
        let obs = vec![0.3, -0.2];
        let mut s1 = Rng::new(99);
        let mut s2 = Rng::new(99);
        let a1 = t1.actions(&obs, &mut s1);
        let a2 = t2.actions(&obs, &mut s2);
        assert!((a1[0] - a2[0]).abs() > 1e-3);
    }

    #[test]
    #[should_panic(expected = "nonfinite TQC replay batch")]
    fn tqc_update_rejects_nonfinite_batch() {
        let cfg = TqcConfig {
            hidden: 8,
            critics: 2,
            quantiles: 3,
            drop_per_critic: 1,
            ..Default::default()
        };
        let mut rng = Rng::new(11);
        let mut tqc = BurnTqc::new(&mut rng, 2, vec![2.], &cfg, &Device::flex());
        let bad = ReplayBatch {
            obs: vec![f32::NAN, 0.0],
            next_obs: vec![0.0, 0.0],
            act: vec![0.0],
            sa: Vec::new(),
            rew: vec![0.0],
            done: vec![0.0],
        };
        let _ = tqc.update(&bad, &mut rng);
    }
}
