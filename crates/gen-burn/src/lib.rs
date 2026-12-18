//! Burn 0.22 dispatches tensors through their device. Enable cpu, wgpu or cuda.
//! Actions are FP32 [batch, horizon, action], clocks and weights are [batch].
//! Keep all arguments on one device. Invalid shapes panic before broadcasting.
#![cfg(feature = "training")]
pub use burn;
use burn::prelude::*;
mod policy;
pub use policy::*;
#[cfg(feature = "rl")]
mod fpo_objective;
#[cfg(feature = "rl")]
pub use fpo_objective::fpo_pp_loss;
#[cfg(feature = "rl")]
mod fpo_backend;
#[cfg(feature = "rl")]
pub use fpo_backend::BurnFpoBackend;

fn column(x: Tensor<1>, batch: usize) -> Tensor<3> {
    assert_eq!(x.dims(), [batch]);
    x.reshape([batch, 1, 1])
}

/// a * clean + b * noise, also accepts path derivatives for velocity targets.
pub fn linear_combination(
    clean: Tensor<3>,
    noise: Tensor<3>,
    a: Tensor<1>,
    b: Tensor<1>,
) -> Tensor<3> {
    assert_eq!(clean.dims(), noise.dims());
    let n = clean.dims()[0];
    clean * column(a, n) + noise * column(b, n)
}
/// Straight flow from noise at t=0 to clean at t=1.
pub fn interpolate_path(noise: Tensor<3>, clean: Tensor<3>, t: Tensor<1>) -> Tensor<3> {
    linear_combination(clean, noise, t.clone(), t.neg() + 1.)
}
pub fn compute_target_velocity(noise: Tensor<3>, clean: Tensor<3>) -> Tensor<3> {
    assert_eq!(clean.dims(), noise.dims());
    clean - noise
}
/// Variance-preserving diffusion with cumulative alpha in [0,1].
pub fn add_noise(clean: Tensor<3>, noise: Tensor<3>, alpha: Tensor<1>) -> Tensor<3> {
    linear_combination(
        clean,
        noise,
        alpha.clone().sqrt(),
        (alpha.neg() + 1.).sqrt(),
    )
}
pub fn compute_snr(alpha: Tensor<1>) -> Tensor<1> {
    alpha.clone() / (alpha.neg() + 1.)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Prediction {
    Clean,
    Noise,
    Velocity,
    Score,
}
/// VP velocity is a * noise - b * clean. Use interior alpha for singular conversions.
pub fn convert_prediction(
    x: Tensor<3>,
    y: Tensor<3>,
    alpha: Tensor<1>,
    from: Prediction,
    to: Prediction,
) -> Tensor<3> {
    use Prediction::*;
    assert_eq!(x.dims(), y.dims());
    let ab = column(alpha, x.dims()[0]);
    if from == to {
        return y;
    }
    let a = ab.clone().sqrt();
    let b = (ab.neg() + 1.).sqrt();
    let (clean, noise) = match from {
        Clean => (y.clone(), (x - a.clone() * y) / b.clone()),
        Noise | Score => {
            let eps = if from == Score {
                y.neg() * b.clone()
            } else {
                y
            };
            if to == Noise {
                return eps;
            }
            if to == Score {
                return eps.neg() / b;
            }
            ((x - b.clone() * eps.clone()) / a.clone(), eps)
        }
        Velocity => (
            a.clone() * x.clone() - b.clone() * y.clone(),
            b.clone() * x + a.clone() * y,
        ),
    };
    match to {
        Clean => clean,
        Noise => noise,
        Score => noise.neg() / b,
        Velocity => a * noise - b * clean,
    }
}

pub type Mask = Tensor<2, Bool>;
fn masked(x: Tensor<3>, mask: &Option<Mask>, fill: f32) -> Tensor<3> {
    let [n, h, _] = x.dims();
    if let Some(m) = mask {
        assert_eq!(m.dims(), [n, h]);
        x.mask_fill(m.clone().bool_not().reshape([n, h, 1]), fill)
    } else {
        x
    }
}
fn rows(x: Tensor<3>) -> Tensor<1> {
    let [n, h, d] = x.dims();
    x.reshape([n, h * d]).sum_dim(1).reshape([n])
}
fn errors(
    pred: Tensor<3>,
    target: Tensor<3>,
    mask: &Option<Mask>,
    weight: Option<Tensor<1>>,
) -> Tensor<3> {
    assert_eq!(pred.dims(), target.dims());
    let n = pred.dims()[0];
    let e = masked(pred - target.detach(), mask, 0.).square();
    if let Some(w) = weight {
        e * column(w, n)
    } else {
        e
    }
}
/// Global weighted MSE divided by valid scalar count. Require nonempty mask.
/// Mask before squaring to keep gradients finite on NaN padding.
pub fn diffusion_loss(
    pred: Tensor<3>,
    target: Tensor<3>,
    mask: Option<Mask>,
    weight: Option<Tensor<1>>,
) -> Tensor<1> {
    valid_mean(errors(pred, target, &mask, weight), mask)
}
pub use diffusion_loss as flow_matching_loss;
pub use diffusion_loss as consistency_loss;
pub use diffusion_loss as distillation_loss;

/// Per-example MSE for paired FPO losses. Require a valid timestep per row.
pub fn per_example_loss(pred: Tensor<3>, target: Tensor<3>, mask: Option<Mask>) -> Tensor<1> {
    let [n, h, d] = pred.dims();
    let total = rows(errors(pred, target, &mask, None));
    match mask {
        None => total / (h * d) as f32,
        Some(m) => total / (m.float().sum_dim(1).reshape([n]) * d as f32),
    }
}
/// Diagonal Gaussian with full [B,H,D] standard deviations, positive on valid steps.
pub fn transition_log_prob(
    x: Tensor<3>,
    mean: Tensor<3>,
    std: Tensor<3>,
    mask: Option<Mask>,
) -> Tensor<1> {
    assert_eq!(x.dims(), mean.dims());
    assert_eq!(x.dims(), std.dims());
    let s = masked(std, &mask, 1.);
    let z = masked(x - mean, &mask, 0.) / s.clone();
    rows(masked(
        z.square() * -0.5 - s.log() - 0.5 * std::f32::consts::TAU.ln(),
        &mask,
        0.,
    ))
}
/// Joint log density including the initial draw and [B,K] step terms.
pub fn path_log_prob(initial: Tensor<1>, steps: Tensor<2>) -> Tensor<1> {
    let n = steps.dims()[0];
    assert_eq!(initial.dims(), [n]);
    initial + steps.sum_dim(1).reshape([n])
}
/// Use only matching events and measures. A path density is not an action marginal.
pub fn compute_importance_ratio(new: Tensor<1>, old: Tensor<1>) -> Tensor<1> {
    assert_eq!(new.dims(), old.dims());
    (new - old.detach()).exp()
}
/// FPO surrogate exp(old_loss - new_loss) for identical noise and times.
pub fn compute_flow_surrogate_ratio(new: Tensor<1>, old: Tensor<1>) -> Tensor<1> {
    assert_eq!(new.dims(), old.dims());
    (old.detach() - new).exp()
}
#[cfg(feature = "rl")]
fn bounded_log_ratio(delta: Tensor<1>) -> Tensor<1> {
    delta.clamp_max(ferroflow::backend::MAX_LOG_RATIO)
}

pub fn ppo_clip_loss(ratio: Tensor<1>, advantage: Tensor<1>, epsilon: f32) -> Tensor<1> {
    assert!((0.0..1.0).contains(&epsilon));
    assert_eq!(ratio.dims(), advantage.dims());
    let a = advantage.detach();
    (ratio.clone() * a.clone())
        .min_pair(ratio.clamp(1. - epsilon, 1. + epsilon) * a)
        .mean()
        .neg()
}

/// Recover clean actions from a VP prediction. See convert_prediction for domains.
pub fn predict_x0(x: Tensor<3>, y: Tensor<3>, alpha: Tensor<1>, from: Prediction) -> Tensor<3> {
    convert_prediction(x, y, alpha, from, Prediction::Clean)
}

/// Average over valid scalar elements. Empty masks yield NaN.
pub fn masked_reduce(values: Tensor<3>, mask: Option<Mask>) -> Tensor<1> {
    valid_mean(masked(values, &mask, 0.), mask)
}

fn valid_mean(values: Tensor<3>, mask: Option<Mask>) -> Tensor<1> {
    let [n, h, d] = values.dims();
    // Scale before summing so a representable mean can survive an f32 sum.
    match mask {
        Some(m) => (values / (m.float().sum() * d as f32).reshape([1, 1, 1])).sum(),
        None => (values / (n * h * d) as f32).sum(),
    }
}

/// Exponential advantage weighting with constant advantages and an upper bound.
pub fn advantage_weighted_loss(
    pred: Tensor<3>,
    target: Tensor<3>,
    mask: Option<Mask>,
    advantage: Tensor<1>,
    temperature: f32,
    cap: f32,
) -> Tensor<1> {
    assert!(temperature.is_finite() && temperature > 0. && cap.is_finite() && cap > 0.);
    let weights = (advantage.detach() / temperature).clamp_max(cap.ln()).exp();
    diffusion_loss(pred, target, mask, Some(weights))
}

/// One-step FQL actor objective. Compute q from student actions with a frozen critic.
/// Keep the critic's action derivative and detach teacher targets.
pub fn fql_actor_loss(
    actions: Tensor<3>,
    teacher: Tensor<3>,
    q: Tensor<1>,
    distill_weight: f32,
) -> Tensor<1> {
    assert_eq!(q.dims(), [actions.dims()[0]]);
    assert!(distill_weight.is_finite() && distill_weight >= 0.);
    distillation_loss(actions, teacher, None, None) * distill_weight - q.mean()
}

#[cfg(feature = "rl")]
mod classic_losses;
#[cfg(feature = "rl")]
pub use classic_losses::{
    c51_project, ddpg_actor_loss, ddpg_critic_loss, her_future_relabel, ppg_aux_loss,
    qdagger_distillation_loss, rnd_prediction_loss, tqc_quantile_loss, GoalTransition,
};

#[cfg(feature = "rl")]
mod recurrent_ppo;
#[cfg(feature = "rl")]
pub use recurrent_ppo::{
    run_burn_recurrent_ppo_cartpole, run_burn_recurrent_ppo_cartpole_observed, BurnRecurrentPpo,
    RecurrentHealth, RecurrentPpoConfig, RecurrentRollout,
};

#[cfg(feature = "rl")]
mod ppg_backend;
#[cfg(feature = "rl")]
pub use ppg_backend::{
    run_burn_ppg_cartpole, run_burn_ppg_cartpole_observed, BurnPpg, PpgBatch, PpgConfig,
};

#[cfg(feature = "rl")]
mod tqc_backend;
#[cfg(feature = "rl")]
pub use tqc_backend::{
    run_burn_tqc, run_burn_tqc_observed, truncate_quantiles, BurnTqc, TqcConfig, TqcHealth,
};

#[cfg(feature = "rl")]
mod her_backend;
#[cfg(feature = "rl")]
pub use her_backend::{
    run_burn_her_ddpg, run_burn_her_ddpg_observed, GoalEnv, GoalState, GoalStep, HerConfig,
    HerReplay,
};

#[cfg(feature = "rl")]
mod rnd_backend;
#[cfg(feature = "rl")]
pub use rnd_backend::{
    run_burn_rnd_ppo, run_burn_rnd_ppo_observed, BurnRnd, RndHealth, RndPpoConfig,
};
#[cfg(feature = "rl")]
mod qdagger_backend;
#[cfg(feature = "rl")]
pub use qdagger_backend::{
    run_burn_qdagger_cartpole, run_burn_qdagger_cartpole_observed, BurnQdagger, QdaggerConfig,
};

#[cfg(feature = "rl")]
mod c51_backend;
#[cfg(feature = "rl")]
pub use c51_backend::{run_burn_c51_cartpole, run_burn_c51_cartpole_observed, BurnC51, C51Config};

#[cfg(feature = "rl")]
mod ddpg_backend;
#[cfg(feature = "rl")]
pub use ddpg_backend::{run_burn_ddpg, run_burn_ddpg_observed, BurnDdpg, DdpgHealth};

#[cfg(feature = "rl")]
mod ppo_backend;
#[cfg(feature = "rl")]
pub use ppo_backend::{BurnPpoBackend, UpdateHealth};

/// Adapt the common PPO hyperparameter container to A2C's synchronous
/// one-epoch, full-rollout, unclipped optimization semantics.
#[cfg(feature = "rl")]
pub fn a2c_configuration(
    cfg: &ferroflow::ppo::Config,
    environments: usize,
) -> ferroflow::ppo::Config {
    assert!(environments > 0);
    let mut config = cfg.clone();
    config.epochs = 1;
    config.minibatch = config
        .rollout_steps
        .checked_mul(environments)
        .expect("A2C rollout size overflow");
    config.target_kl = None;
    config.clip_vloss = false;
    config
}

/// Run continuous-action A2C with Burn trainable weights and Adam, while the
/// existing native collector handles deterministic environment interaction.
#[cfg(feature = "rl")]
pub fn run_burn_a2c(
    cfg: &ferroflow::ppo::Config,
    venv: &mut ferroflow::vec_env::VecEnv,
    device: &Device,
) -> f32 {
    run_burn_a2c_observed(cfg, venv, device, |_, _, _, _| {})
}

/// A2C learning-health snapshots measure real Burn optimizer updates.
#[cfg(feature = "rl")]
pub fn run_burn_a2c_observed(
    cfg: &ferroflow::ppo::Config,
    venv: &mut ferroflow::vec_env::VecEnv,
    device: &Device,
    mut observe: impl FnMut(&BurnPpoBackend, usize, usize, f32),
) -> f32 {
    let a2c_cfg = a2c_configuration(cfg, venv.num_envs());
    let mut rng = ferroflow::env::Rng::new(a2c_cfg.seed);
    let rollout = if a2c_cfg.ortho_init {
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
    let mut backend = BurnPpoBackend::new(rollout, device);
    let mut updates = 0usize;
    let mut last_loss = 0.0f32;
    ferroflow::ppo::run_vec_a2c_observed(
        &a2c_cfg,
        venv,
        &mut backend,
        &mut rng,
        |backend, steps, _| {
            for health in backend.take_health() {
                assert!(health.actor.is_finite() && health.critic.is_finite());
                assert!(health.actor_grad.is_finite() && health.critic_grad.is_finite());
                last_loss = health.actor + health.critic;
                updates += 1;
            }
            observe(backend, steps, updates, last_loss);
        },
    )
}

#[cfg(all(test, feature = "cpu", feature = "rl"))]
mod a2c_config_tests {
    #[test]
    fn ppo_defaults_are_adapted_to_a2c_full_batch_update() {
        let ppo = ferroflow::ppo::Config::default();
        let cfg = super::a2c_configuration(&ppo, 4);
        assert_eq!(cfg.epochs, 1);
        assert_eq!(cfg.minibatch, cfg.rollout_steps * 4);
        assert_eq!(cfg.target_kl, None);
        assert!(!cfg.clip_vloss);
        assert_eq!(cfg.lr, ppo.lr);
        assert_eq!(cfg.total_steps, ppo.total_steps);
        assert_eq!(cfg.gamma, ppo.gamma);
        assert!(cfg.validate(4).is_ok());
    }
}

#[cfg(all(test, feature = "rl"))]
#[test]
fn replay_requires_an_attainable_update() {
    for (total_steps, learning_starts, capacity, valid) in [
        (500, 500, 64, false),
        (501, 500, 63, false),
        (63, 0, 64, false),
        (501, 500, 64, true),
    ] {
        macro_rules! check {
            ($ty:ident) => {
                assert_eq!(
                    $ty {
                        total_steps,
                        learning_starts,
                        capacity,
                        batch_size: 64,
                        ..Default::default()
                    }
                    .validate()
                    .is_ok(),
                    valid
                );
            };
        }
        check!(C51Config);
        check!(QdaggerConfig);
        check!(TqcConfig);
    }
}

#[cfg(feature = "rl")]
fn validate_replay(
    steps: usize,
    warmup: usize,
    capacity: usize,
    batch: usize,
    rows_per_step: usize,
) -> Result<(), &'static str> {
    if warmup >= steps {
        return Err("learning_starts must be below total_steps");
    }
    if batch == 0 || batch > capacity || batch > steps.saturating_mul(rows_per_step) {
        return Err("replay must be able to fill a nonempty batch");
    }
    Ok(())
}

#[cfg(feature = "rl")]
fn should_observe_checkpoint(step: usize, total_steps: usize, eval_every: usize) -> bool {
    step == total_steps || (eval_every > 0 && step.is_multiple_of(eval_every))
}
