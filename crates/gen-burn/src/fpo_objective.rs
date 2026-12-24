//! FPO++ objective matching the native driver's sample-major MC groups.
use burn::prelude::*;
use ferroflow::fpo::{FpoPpConfig as Config, Surrogate};

/// Predictions and paired targets are [batch, num_mc, action_dim]; old losses
/// are [batch, num_mc], and normalized advantages are [batch]. The forward
/// value is a bounded surrogate. Its derivative explicitly follows the native
/// clamp and PPO tie conventions rather than backend-dependent subgradients.
/// No readback or host-side gradient computation is needed.
pub fn fpo_pp_loss(
    cfg: &Config,
    prediction: Tensor<3>,
    target: Tensor<3>,
    old_losses: Tensor<2>,
    advantages: Tensor<1>,
) -> Tensor<1> {
    loss_and_ratio(cfg, prediction, target, old_losses, advantages).0
}

pub(crate) fn loss_and_ratio(
    cfg: &Config,
    prediction: Tensor<3>,
    target: Tensor<3>,
    old_losses: Tensor<2>,
    advantages: Tensor<1>,
) -> (Tensor<1>, Tensor<2>) {
    let [b, m, ad] = prediction.dims();
    assert!(b > 0 && m > 0 && ad > 0);
    assert_eq!(m, cfg.num_mc);
    assert_eq!(target.dims(), [b, m, ad]);
    assert_eq!(old_losses.dims(), [b, m]);
    assert_eq!(advantages.dims(), [b]);
    assert!(cfg.clip > 0. && cfg.clip < 1.);
    assert!(cfg.cfm_clamp.is_finite() && cfg.cfm_clamp > 0.);
    assert!(cfg.mode.neg_adv_clamp.is_finite() && cfg.mode.neg_adv_clamp > 0.);
    assert!(cfg.cfm_diff_clamp.is_finite() && cfg.cfm_diff_clamp > 0.);
    let group = cfg.mode.group_size.max(1).min(m);
    assert_eq!(m % group, 0, "group_size must divide num_mc");
    let ng = m / group;
    let device = prediction.device();
    let grouped =
        |x: Tensor<2>| (x.reshape([b * ng, group]).sum_dim(1) / group as f32).reshape([b, ng]);
    let row_losses =
        ((prediction - target.detach()).square().sum_dim(2) / (ad as f32).sqrt()).reshape([b, m]);
    let new = grouped(row_losses);
    let old = grouped(old_losses.detach()).clamp_max(cfg.cfm_clamp);
    let advantage = Tensor::ones([b, ng], &device) * advantages.detach().reshape([b, 1]);
    let positive = advantage.clone().greater_elem(0.);
    let limit = Tensor::full([b, ng], cfg.cfm_clamp, &device).mask_fill(
        positive.clone().bool_not(),
        cfg.cfm_clamp.min(cfg.mode.neg_adv_clamp),
    );
    let raw_delta = old.clone() - new.clone();
    // FPO++ has no lower clamp on the log-ratio.
    let ratio = (old - new.clone().min_pair(limit.clone()))
        .clamp_max(cfg.cfm_diff_clamp)
        .exp();
    let unclipped = ratio.clone() * advantage.clone();
    let clipped = ratio.clone().clamp(1. - cfg.clip, 1. + cfg.clip) * advantage.clone();
    let ppo = unclipped.clone().min_pair(clipped.clone()).neg();
    let diff = ratio.clone() - 1.;
    let spo =
        unclipped.clone().neg() + advantage.clone().abs() * diff.clone().square() / (2. * cfg.clip);
    // dL/d(new group loss), before division by batch * num_groups.
    // Preserve native strict comparisons: equality is not clipped away.
    let ppo_grad = unclipped
        .clone()
        .mask_fill(unclipped.clone().greater(clipped), 0.);
    let spo_grad = ratio.clone() * (advantage.clone() - advantage.abs() / cfg.clip * diff);
    let (value, slope) = match cfg.surrogate {
        Surrogate::Ppo => (ppo, ppo_grad),
        Surrogate::Spo => (spo, spo_grad),
        Surrogate::Aspo => (
            ppo.mask_fill(positive.clone().bool_not(), 0.) + spo.mask_fill(positive.clone(), 0.),
            ppo_grad.mask_fill(positive.clone().bool_not(), 0.) + spo_grad.mask_fill(positive, 0.),
        ),
    };
    let slope = slope
        .mask_fill(new.clone().greater(limit), 0.)
        .mask_fill(raw_delta.greater_elem(cfg.cfm_diff_clamp), 0.)
        .detach();
    // Exact forward surrogate value, explicit native derivative. Autodiff still
    // propagates through the CFM residuals and every network parameter.
    (
        (value.detach() + (new.clone() - new.detach()) * slope).mean(),
        ratio.detach(),
    )
}

#[cfg(all(test, feature = "cpu"))]
mod tests {
    use super::*;

    fn flat<const D: usize>(x: Tensor<D>) -> Vec<f32> {
        x.into_data().try_into_vec::<f32>().unwrap()
    }

    // Independent scalar oracle, including both clamps and surrogate branches.
    fn oracle(
        cfg: &Config,
        pred: &[f32],
        target: &[f32],
        old: &[f32],
        adv: &[f32],
        ad: usize,
    ) -> (f32, Vec<f32>) {
        let b = adv.len();
        let m = cfg.num_mc;
        let group = cfg.mode.group_size.max(1).min(m);
        let ng = m / group;
        let denom = (ad as f32).sqrt();
        let mut total = 0.;
        let mut gradients = vec![0.; pred.len()];
        for (k, &a) in adv.iter().enumerate() {
            let limit = if a <= 0. {
                cfg.cfm_clamp.min(cfg.mode.neg_adv_clamp)
            } else {
                cfg.cfm_clamp
            };
            for g in 0..ng {
                let first = k * m + g * group;
                let mut lo = 0.;
                let mut ln = 0.;
                for (row, &old_loss) in old.iter().enumerate().skip(first).take(group) {
                    lo += old_loss;
                    let mut loss = 0.;
                    for d in 0..ad {
                        let i = row * ad + d;
                        let e = pred[i] - target[i];
                        loss += e * e;
                    }
                    ln += loss / denom;
                }
                lo = (lo / group as f32).min(cfg.cfm_clamp);
                ln /= group as f32;
                let delta = lo - ln;
                let ratio = (lo - ln.min(limit)).min(cfg.cfm_diff_clamp).exp();
                let u = ratio * a;
                let c = ratio.clamp(1. - cfg.clip, 1. + cfg.clip) * a;
                let ppo =
                    cfg.surrogate == Surrogate::Ppo || (cfg.surrogate == Surrogate::Aspo && a > 0.);
                total += if ppo {
                    -u.min(c)
                } else {
                    -u + a.abs() * (ratio - 1.).powi(2) / (2. * cfg.clip)
                };
                let slope = if ln > limit || delta > cfg.cfm_diff_clamp || (ppo && u > c) {
                    0.
                } else if ppo {
                    ratio * a
                } else {
                    ratio * (a - a.abs() / cfg.clip * (ratio - 1.))
                };
                for row in first..first + group {
                    for d in 0..ad {
                        let i = row * ad + d;
                        gradients[i] =
                            slope / (b * ng) as f32 / group as f32 * 2. * (pred[i] - target[i])
                                / denom;
                    }
                }
            }
        }
        (total / (b * ng) as f32, gradients)
    }

    fn compare(
        cfg: &Config,
        pred: Vec<f32>,
        target: Vec<f32>,
        old: Vec<f32>,
        adv: Vec<f32>,
        ad: usize,
    ) {
        let b = adv.len();
        let m = cfg.num_mc;
        let (expected, gradient) = oracle(cfg, &pred, &target, &old, &adv, ad);
        let d = &Device::flex().autodiff();
        let pred = Tensor::from_data(TensorData::new(pred, [b, m, ad]), d).require_grad();
        let target = Tensor::from_data(TensorData::new(target, [b, m, ad]), d).require_grad();
        let old = Tensor::from_data(TensorData::new(old, [b, m]), d).require_grad();
        let adv = Tensor::from_data(TensorData::new(adv, [b]), d).require_grad();
        let loss = fpo_pp_loss(cfg, pred.clone(), target.clone(), old.clone(), adv.clone());
        let actual = loss.clone().into_scalar::<f32>();
        let grads = loss.backward();
        let g = flat(pred.grad(&grads).unwrap());
        assert!(
            (actual - expected).abs() <= 1e-5,
            "loss {actual} != {expected}"
        );
        for (i, (a, b)) in g.iter().zip(gradient).enumerate() {
            assert!(
                a.is_finite() && (a - b).abs() <= 1e-5,
                "gradient {i}: {a} != {b}"
            );
        }
        assert!(target.grad(&grads).is_none());
        assert!(old.grad(&grads).is_none());
        assert!(adv.grad(&grads).is_none());
    }

    #[test]
    fn grouped_mc_and_surrogate_gradients_match_scalar_oracle() {
        for surrogate in [Surrogate::Ppo, Surrogate::Spo, Surrogate::Aspo] {
            for group_size in [1, 2, 4] {
                for ad in [1, 3, 6] {
                    let cfg = Config {
                        surrogate,
                        mode: ferroflow::fpo::FpoPpParams {
                            group_size,
                            neg_adv_clamp: 0.75,
                            ..Default::default()
                        },
                        num_mc: 4,
                        cfm_clamp: 2.,

                        cfm_diff_clamp: 0.4,
                        ..Config::default()
                    };
                    let pred = (0..20 * ad)
                        .map(|i| ((i * 7 + 3) % 19) as f32 / 8. - 1.)
                        .collect();
                    let target = (0..20 * ad)
                        .map(|i| ((i * 3 + 2) % 13) as f32 / 10. - 0.6)
                        .collect();
                    let old = (0..20).map(|i| ((i * 11 + 1) % 23) as f32 / 9.).collect();
                    compare(&cfg, pred, target, old, vec![1.2, -0.7, 0., -1.5, 0.3], ad);
                }
            }
        }
    }

    #[test]
    fn strict_clamp_boundaries_and_unbounded_negative_log_ratio() {
        for surrogate in [Surrogate::Ppo, Surrogate::Spo, Surrogate::Aspo] {
            let cfg = Config {
                surrogate,
                num_mc: 1,
                mode: ferroflow::fpo::FpoPpParams {
                    group_size: 1,
                    neg_adv_clamp: 1.,
                    ..Default::default()
                },
                cfm_clamp: 2.,

                cfm_diff_clamp: 0.5,
                ..Config::default()
            };
            compare(
                &cfg,
                vec![1., 1., 1., 1., 1.5, 1.5],
                vec![0.; 6],
                vec![0., 1., 1.5, 1.6, 0., 2.],
                vec![1., -1., 1., 1., -1., 1.],
                1,
            );
        }
    }
}
