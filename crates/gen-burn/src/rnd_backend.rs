//! Random Network Distillation: frozen target, trainable predictor and
//! intrinsic novelty scores. This component can be attached to on-policy
//! reward collection; it is not itself a complete actor-critic algorithm.
use crate::{
    classic_losses::rnd_squared_error,
    ddpg_backend::Network,
    fpo_backend::{read, upload},
};
use burn::{
    optim::{AdamConfig, GradientsParams, ModuleOptimizer},
    prelude::*,
};
use ferroflow::env::Rng;

#[derive(Debug, Clone, Copy)]
pub struct RndHealth {
    pub predictor_mse: f32,
    /// Mean per-state novelty before the predictor step, as used by the PPO bonus.
    pub novelty_mean: f32,
}
pub struct BurnRnd {
    predictor: Network,
    fixed_target: Network,
    optimizer: ModuleOptimizer,
    device: Device,
    obs_dim: usize,
    feature_dim: usize,
}
impl BurnRnd {
    pub fn new(
        rng: &mut Rng,
        obs_dim: usize,
        features: usize,
        hidden: usize,
        device: &Device,
    ) -> Self {
        assert!(obs_dim > 0 && features > 0 && hidden > 0);
        let d = device.clone().autodiff();
        let predictor = Network::new(rng, &[obs_dim, hidden, hidden, features], &d).train();
        let fixed_target = Network::new(rng, &[obs_dim, hidden, hidden, features], &d).valid();
        Self {
            predictor,
            fixed_target,
            optimizer: AdamConfig::new().init(),
            device: d,
            obs_dim,
            feature_dim: features,
        }
    }
    /// Mean squared feature surprise for each state (nonnegative, unnormalized).
    pub fn intrinsic_rewards(&self, observations: &[f32]) -> Vec<f32> {
        assert!(!observations.is_empty() && observations.len().is_multiple_of(self.obs_dim));
        let b = observations.len() / self.obs_dim;
        let x = upload(observations, [b, self.obs_dim], &self.device);
        let prediction = self.predictor.valid().forward(x.clone());
        let fixed = self.fixed_target.forward(x);
        let novelty = (prediction - fixed).square().sum_dim(1) / self.feature_dim as f32;
        read(novelty.reshape([b]))
    }
    /// Update predictor only. The target's parameter IDs and values never change.
    pub fn update(&mut self, observations: &[f32], learning_rate: f32) -> RndHealth {
        let (predictor_mse, novel) = self.update_predictor(observations, learning_rate);
        RndHealth {
            predictor_mse,
            novelty_mean: novel.iter().sum::<f32>() / novel.len() as f32,
        }
    }
    fn update_predictor(&mut self, observations: &[f32], learning_rate: f32) -> (f32, Vec<f32>) {
        assert!(learning_rate.is_finite() && learning_rate > 0.);
        assert!(!observations.is_empty() && observations.len().is_multiple_of(self.obs_dim));
        let b = observations.len() / self.obs_dim;
        let x = upload(observations, [b, self.obs_dim], &self.device);
        let fixed = self.fixed_target.forward(x.clone());
        let predicted = self.predictor.forward(x);
        let error = rnd_squared_error(predicted, fixed);
        // Freeze the per-state bonuses before the optimizer changes the predictor.
        let bonus =
            read((error.clone().detach().sum_dim(1) / self.feature_dim as f32).reshape([b]));
        let loss = error.mean();
        let loss_value = loss.clone().into_scalar::<f32>();
        assert!(loss_value.is_finite(), "RND predictor MSE nonfinite");
        let grads = GradientsParams::from_grads(loss.backward(), &self.predictor);
        self.predictor = self
            .optimizer
            .step(learning_rate as f64, self.predictor.clone(), grads);
        (loss_value, bonus)
    }
}

/// PPO with trainable RND predictor, frozen novelty target, and positive
/// intrinsic bonus added to each collected transition before GAE.
#[derive(Clone)]
pub struct RndPpoConfig {
    pub ppo: ferroflow::ppo::Config,
    pub predictor_hidden: usize,
    pub feature_dim: usize,
    pub predictor_learning_rate: f32,
    pub intrinsic_weight: f32,
    pub max_intrinsic_reward: f32,
}
impl Default for RndPpoConfig {
    fn default() -> Self {
        Self {
            ppo: ferroflow::ppo::Config::default(),
            predictor_hidden: 128,
            feature_dim: 32,
            predictor_learning_rate: 3e-4,
            intrinsic_weight: 0.05,
            max_intrinsic_reward: 10.,
        }
    }
}

/// Online RND + continuous PPO. Learning is reserved for the Colab CPU run.
pub fn run_burn_rnd_ppo(
    cfg: &RndPpoConfig,
    venv: &mut ferroflow::vec_env::VecEnv,
    device: &Device,
) -> f32 {
    run_burn_rnd_ppo_observed(cfg, venv, device, |_, _, _, _| {})
}

/// RND-PPO snapshots report observed PPO plus predictor optimizer calls.
pub fn run_burn_rnd_ppo_observed(
    cfg: &RndPpoConfig,
    venv: &mut ferroflow::vec_env::VecEnv,
    device: &Device,
    mut observe: impl FnMut(&crate::BurnPpoBackend, usize, usize, f32),
) -> f32 {
    assert!(cfg.predictor_hidden > 0 && cfg.feature_dim > 0);
    assert!(cfg.predictor_learning_rate.is_finite() && cfg.predictor_learning_rate > 0.);
    assert!(cfg.intrinsic_weight.is_finite() && cfg.intrinsic_weight >= 0.);
    assert!(cfg.max_intrinsic_reward.is_finite() && cfg.max_intrinsic_reward > 0.);
    let mut rng = Rng::new(cfg.ppo.seed);
    let rollout = if cfg.ppo.ortho_init {
        ferroflow::backend::StdBackend::new_orthogonal(
            &mut rng,
            venv.obs_dim(),
            venv.act_dim(),
            venv.act_bound(),
        )
    } else {
        ferroflow::backend::StdBackend::new(
            &mut rng,
            venv.obs_dim(),
            venv.act_dim(),
            venv.act_bound(),
        )
    };
    let mut backend = crate::BurnPpoBackend::new(rollout, device);
    let mut rnd = BurnRnd::new(
        &mut rng,
        venv.obs_dim(),
        cfg.feature_dim,
        cfg.predictor_hidden,
        device,
    );
    let predictor_updates = std::cell::Cell::new(0usize);
    let predictor_loss = std::cell::Cell::new(0.0f32);
    let mut ppo_updates = 0usize;
    let mut ppo_loss = 0.0f32;
    // Running discounted intrinsic return std (Burda et al. 2018) so novelty stays on a stable scale.
    let mut int_ret = vec![0.0f64; venv.num_envs()];
    let mut int_mean = 0.0f64;
    let mut int_m2 = 1e-4f64;
    let mut int_count = 1e-4f64;
    let gamma_i = f64::from(cfg.ppo.gamma);
    ferroflow::ppo::run_vec_with_backend_and_intrinsic_observed(
        &cfg.ppo,
        venv,
        &mut backend,
        &mut rng,
        |observations, count| {
            let (loss, novelty) = rnd.update_predictor(observations, cfg.predictor_learning_rate);
            assert_eq!(novelty.len(), count);
            for (i, &n) in novelty.iter().enumerate() {
                int_ret[i] = int_ret[i] * gamma_i + f64::from(n);
                int_count += 1.0;
                let delta = int_ret[i] - int_mean;
                int_mean += delta / int_count;
                let delta2 = int_ret[i] - int_mean;
                int_m2 += delta * delta2;
            }
            let std = ((int_m2 / int_count).max(1e-8)).sqrt() as f32 + 1e-8;
            let bonuses = novelty
                .iter()
                .map(|x| ((x / std) * cfg.intrinsic_weight).clamp(0., cfg.max_intrinsic_reward))
                .collect();
            predictor_loss.set(loss);
            predictor_updates.set(predictor_updates.get() + 1);
            bonuses
        },
        |backend, steps, _| {
            for health in backend.take_health() {
                assert!(health.actor.is_finite() && health.critic.is_finite());
                assert!(health.actor_grad.is_finite() && health.critic_grad.is_finite());
                ppo_loss = health.actor + health.critic;
                ppo_updates += 1;
            }
            observe(
                backend,
                steps,
                ppo_updates + predictor_updates.get(),
                ppo_loss + predictor_loss.get(),
            );
        },
    )
}

#[cfg(all(test, feature = "cpu"))]
mod tests {
    use super::*;
    #[test]
    fn rnd_predictor_trains_and_frozen_target_does_not_change() {
        let mut r = Rng::new(23);
        let mut rnd = BurnRnd::new(&mut r, 3, 8, 16, &Device::flex());
        let observations = [0.3, -0.2, 1., 0.1, 0.6, -0.7, -0.8, 0.2, 0.4];
        let before = rnd.intrinsic_rewards(&observations);
        let old = read(rnd.fixed_target.layers[0].weight.val());
        let (_, bonus) = rnd.update_predictor(&observations, 1e-3);
        assert_eq!(before, bonus);
        for _ in 0..18 {
            let pre = rnd.intrinsic_rewards(&observations);
            let health = rnd.update(&observations, 1e-3);
            assert_eq!(
                health.novelty_mean,
                pre.iter().sum::<f32>() / pre.len() as f32
            );
            assert!(health.predictor_mse.is_finite() && health.novelty_mean.is_finite());
        }
        let after = rnd.intrinsic_rewards(&observations);
        assert!(after.iter().sum::<f32>() < before.iter().sum::<f32>());
        assert_eq!(read(rnd.fixed_target.layers[0].weight.val()), old);
        assert!(after.iter().all(|v| *v >= 0.));
    }
}
