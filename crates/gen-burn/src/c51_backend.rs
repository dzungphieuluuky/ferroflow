//! Categorical DQN (C51): Burn network/optimizer, fixed-support Bellman
//! projection and target critic. Discrete-only; CartPole collection is native.
use crate::{
    c51_project,
    ddpg_backend::Network,
    fpo_backend::{read, upload},
};
use burn::{
    optim::{AdamConfig, GradientsParams, ModuleOptimizer},
    prelude::*,
};
use ferroflow::{
    env::{CartPole, Rng},
    replay::{ReplayBatch, ReplayBuffer},
};

#[derive(Debug, Clone)]
pub struct C51Config {
    pub seed: u64,
    pub total_steps: usize,
    pub learning_starts: usize,
    pub batch_size: usize,
    pub capacity: usize,
    pub target_frequency: usize,
    pub hidden: usize,
    pub atoms: usize,
    pub v_min: f32,
    pub v_max: f32,
    pub gamma: f32,
    pub learning_rate: f32,
    pub start_epsilon: f32,
    pub end_epsilon: f32,
}
impl Default for C51Config {
    fn default() -> Self {
        Self {
            seed: 1,
            total_steps: 50_000,
            learning_starts: 1000,
            batch_size: 128,
            capacity: 10_000,
            target_frequency: 500,
            hidden: 128,
            atoms: 51,
            v_min: -10.,
            v_max: 500.,
            gamma: 0.99,
            learning_rate: 2.5e-4,
            start_epsilon: 1.,
            end_epsilon: 0.05,
        }
    }
}
impl C51Config {
    pub fn validate(&self) -> Result<(), &'static str> {
        crate::validate_replay(
            self.total_steps,
            self.learning_starts,
            self.capacity,
            self.batch_size,
            1,
        )?;
        if self.target_frequency == 0
            || self.hidden == 0
            || self.atoms < 2
            || self.atoms > 1024
            || !self.v_min.is_finite()
            || !self.v_max.is_finite()
            || self.v_min >= self.v_max
            || !self.gamma.is_finite()
            || !(0.0..=1.0).contains(&self.gamma)
            || !self.learning_rate.is_finite()
            || self.learning_rate <= 0.
            || !self.start_epsilon.is_finite()
            || !self.end_epsilon.is_finite()
            || !(0.0..=1.0).contains(&self.start_epsilon)
            || !(0.0..=1.0).contains(&self.end_epsilon)
        {
            return Err("invalid C51 configuration");
        }
        Ok(())
    }
}

pub struct BurnC51 {
    online: Network,
    target: Network,
    optimizer: ModuleOptimizer,
    device: Device,
    obs_dim: usize,
    n_actions: usize,
    atoms: usize,
    v_min: f32,
    v_max: f32,
}
impl BurnC51 {
    pub fn new(
        rng: &mut Rng,
        obs_dim: usize,
        n_actions: usize,
        cfg: &C51Config,
        device: &Device,
    ) -> Self {
        cfg.validate().expect("valid C51 config");
        assert!(obs_dim > 0 && n_actions > 1);
        let d = device.clone().autodiff();
        let output = n_actions
            .checked_mul(cfg.atoms)
            .expect("C51 width overflow");
        let online = Network::new(rng, &[obs_dim, cfg.hidden, cfg.hidden, output], &d).train();
        let target = online.valid();
        Self {
            online,
            target,
            optimizer: AdamConfig::new().init(),
            device: d,
            obs_dim,
            n_actions,
            atoms: cfg.atoms,
            v_min: cfg.v_min,
            v_max: cfg.v_max,
        }
    }
    fn probabilities(&self, model: &Network, x: Tensor<2>) -> Tensor<3> {
        let b = x.dims()[0];
        let logits = model.forward(x).reshape([b, self.n_actions, self.atoms]);
        let centered = logits.clone() - logits.clone().detach().max_dim(2);
        let probs = centered.exp();
        probs.clone() / probs.sum_dim(2)
    }
    fn q_values(&self, model: &Network, obs: &[f32]) -> Vec<f32> {
        let b = obs.len() / self.obs_dim;
        assert!(b > 0 && obs.len() == b * self.obs_dim);
        let p = read(self.probabilities(model, upload(obs, [b, self.obs_dim], &self.device)));
        let delta = (self.v_max - self.v_min) / (self.atoms - 1) as f32;
        p.chunks_exact(self.atoms)
            .map(|row| {
                row.iter()
                    .enumerate()
                    .map(|(i, &x)| x * (self.v_min + i as f32 * delta))
                    .sum()
            })
            .collect()
    }
    pub fn values(&self, observations: &[f32]) -> Vec<f32> {
        self.q_values(&self.online.valid(), observations)
    }
    pub fn update(&mut self, data: &ReplayBatch, gamma: f32, learning_rate: f32) -> f32 {
        let b = data.rew.len();
        assert!(
            b > 0 && data.obs.len() == b * self.obs_dim && data.next_obs.len() == b * self.obs_dim
        );
        assert!(data.act.len() == b && data.done.len() == b);
        assert!(gamma.is_finite() && (0.0..=1.0).contains(&gamma));
        assert!(learning_rate.is_finite() && learning_rate > 0.);
        let d = &self.device;
        let next_online = self.q_values(&self.online.valid(), &data.next_obs);
        let next_target =
            read(self.probabilities(&self.target, upload(&data.next_obs, [b, self.obs_dim], d)));
        let mut projected = vec![0.; b * self.n_actions * self.atoms];
        for i in 0..b {
            let raw = data.act[i];
            assert!(
                raw.is_finite() && raw.fract() == 0. && raw >= 0. && raw < self.n_actions as f32
            );
            let action = raw as usize;
            let chosen = next_online[i * self.n_actions..(i + 1) * self.n_actions]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .expect("actions")
                .0;
            let start = (i * self.n_actions + chosen) * self.atoms;
            let end = start + self.atoms;
            let dist = c51_project(
                &next_target[start..end],
                data.rew[i],
                data.done[i] == 1.,
                gamma,
                self.v_min,
                self.v_max,
            )
            .expect("valid C51 projection");
            let dst = (i * self.n_actions + action) * self.atoms;
            projected[dst..dst + self.atoms].copy_from_slice(&dist);
        }
        let logits = self
            .online
            .forward(upload(&data.obs, [b, self.obs_dim], d))
            .reshape([b, self.n_actions, self.atoms]);
        let centered = logits.clone() - logits.clone().detach().max_dim(2);
        let logp = centered.clone() - centered.exp().sum_dim(2).log();
        let loss = (logp * upload(&projected, [b, self.n_actions, self.atoms], d))
            .sum_dim(2)
            .sum_dim(1)
            .mean()
            .neg();
        let reported = loss.clone().into_scalar::<f32>();
        assert!(reported.is_finite(), "nonfinite C51 update");
        let gradients = GradientsParams::from_grads(loss.backward(), &self.online);
        self.online = self
            .optimizer
            .step(learning_rate as f64, self.online.clone(), gradients);
        reported
    }
    pub fn sync_target(&mut self) {
        self.target = self.online.valid();
    }
}

/// C51 on analytic CartPole. Learning runs must execute on the approved Colab host.
pub fn run_burn_c51_cartpole(cfg: &C51Config, device: &Device) -> f32 {
    run_burn_c51_cartpole_observed(cfg, device, 0, |_, _, _, _| {})
}

/// Observe snapshots without consuming the trainer RNG; checkpoints are optional.
pub fn run_burn_c51_cartpole_observed(
    cfg: &C51Config,
    device: &Device,
    eval_every: usize,
    mut observe: impl FnMut(&BurnC51, usize, usize, f32),
) -> f32 {
    cfg.validate().expect("valid C51 config");
    let mut rng = Rng::new(cfg.seed);
    let mut env = CartPole::new(500);
    let mut model = BurnC51::new(&mut rng, 4, 2, cfg, device);
    let mut replay = ReplayBuffer::new(cfg.capacity, 4, 1);
    let mut obs = env.reset(&mut rng);
    let mut update_count = 0usize;
    let mut last_loss = 0.0f32;
    observe(&model, 0, update_count, last_loss);
    let mut episode_return = 0.;
    let mut completed_sum = 0.0_f64;
    let mut completed_count = 0usize;
    for step in 0..cfg.total_steps {
        let fraction = step as f32 / cfg.total_steps as f32;
        let epsilon = cfg.start_epsilon + (cfg.end_epsilon - cfg.start_epsilon) * fraction.min(1.);
        let action = if rng.next_f32() < epsilon {
            (rng.next_u64() % 2) as usize
        } else {
            let values = model.values(&obs);
            if values[1] > values[0] {
                1
            } else {
                0
            }
        };
        let (next, rew, terminated, truncated) = env.step_discrete(action);
        replay.push(&obs, &[action as f32], rew, &next, terminated);
        episode_return += rew;
        if terminated || truncated {
            completed_sum += f64::from(episode_return);
            completed_count += 1;
            episode_return = 0.;
            obs = env.reset(&mut rng);
        } else {
            obs = next;
        }
        if step >= cfg.learning_starts && replay.len() >= cfg.batch_size {
            let data = replay.sample(cfg.batch_size, &mut rng);
            last_loss = model.update(&data, cfg.gamma, cfg.learning_rate);
            assert!(last_loss.is_finite());
            update_count += 1;
        }
        if (step + 1) % cfg.target_frequency == 0 {
            model.sync_target();
        }
        if crate::should_observe_checkpoint(step + 1, cfg.total_steps, eval_every) {
            observe(&model, step + 1, update_count, last_loss);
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
    fn invalid_c51_configuration_rejected() {
        let invalid_atoms = C51Config {
            atoms: 1,
            ..Default::default()
        };
        assert!(invalid_atoms.validate().is_err());
        let invalid_support = C51Config {
            v_min: 500.,
            ..Default::default()
        };
        assert!(invalid_support.validate().is_err());
    }
    #[test]
    fn categorical_dqn_updates_online_and_preserves_target_until_sync() {
        let cfg = C51Config {
            atoms: 5,
            v_min: -2.,
            v_max: 2.,
            hidden: 8,
            ..Default::default()
        };
        let mut rng = Rng::new(42);
        let mut model = BurnC51::new(&mut rng, 2, 2, &cfg, &Device::flex());
        let obs = [0.3, -0.2];
        let before = model.values(&obs);
        let target_before = model.q_values(&model.target, &obs);
        let batch = ReplayBatch {
            obs: vec![0.3, -0.2, -0.2, 0.5],
            next_obs: vec![-0.1, 0.7, 0.4, 0.2],
            act: vec![0., 1.],
            sa: Vec::new(),
            rew: vec![1., -1.],
            done: vec![0., 1.],
        };
        for _ in 0..4 {
            assert!(model.update(&batch, 0.9, 0.002).is_finite());
        }
        let after = model.values(&obs);
        assert!(after.iter().zip(before).any(|(a, b)| (a - b).abs() > 1e-7));
        assert_eq!(model.q_values(&model.target, &obs), target_before);
        model.sync_target();
        let synced = model.q_values(&model.target, &obs);
        assert!(synced.iter().zip(after).all(|(a, b)| (a - b).abs() < 1e-5));
    }
}
