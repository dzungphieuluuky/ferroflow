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
    let d = pred.dims()[2];
    let e = errors(pred, target, &mask, weight);
    match mask {
        None => e.mean(),
        Some(m) => e.sum() / (m.float().sum() * d as f32),
    }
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
    let d = values.dims()[2];
    let valid = masked(values, &mask, 0.);
    match mask {
        Some(m) => valid.sum() / (m.float().sum() * d as f32),
        None => valid.mean(),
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
