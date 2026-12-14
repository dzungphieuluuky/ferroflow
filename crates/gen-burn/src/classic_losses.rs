//! FP32 objectives shared by Burn-backed classical RL trainers.
//! Every trainable quantity remains on the Burn device; targets are detached.
use burn::prelude::*;

fn same(a: &Tensor<1>, b: &Tensor<1>) {
    assert_eq!(a.dims(), b.dims());
    assert!(a.dims()[0] > 0);
}

/// Deterministic policy gradient: critic is frozen but dQ/da must flow to actor.
pub fn ddpg_actor_loss(q_from_policy_action: Tensor<1>) -> Tensor<1> {
    assert!(q_from_policy_action.dims()[0] > 0);
    q_from_policy_action.mean().neg()
}

/// One-step Bellman regression; terminal mask means actual termination, not timeout.
pub fn ddpg_critic_loss(
    predicted_q: Tensor<1>,
    reward: Tensor<1>,
    terminated: Tensor<1>,
    target_next_q: Tensor<1>,
    gamma: f32,
) -> Tensor<1> {
    same(&predicted_q, &reward);
    same(&reward, &terminated);
    same(&reward, &target_next_q);
    assert!(gamma.is_finite() && (0.0..=1.0).contains(&gamma));
    let boot = reward + (terminated.neg() + 1.) * target_next_q.detach() * gamma;
    (predicted_q - boot.detach()).square().mean()
}

/// Cross-entropy distillation from a fixed teacher distribution, optionally softened.
/// Teacher probabilities must be normalized and nonnegative, across dimension 1.
pub fn qdagger_distillation_loss(
    student_logits: Tensor<2>,
    teacher_probabilities: Tensor<2>,
    temperature: f32,
) -> Tensor<1> {
    let [batch, actions] = student_logits.dims();
    assert!(batch > 0 && actions > 1 && teacher_probabilities.dims() == [batch, actions]);
    assert!(temperature.is_finite() && temperature > 0.);
    let logits = student_logits / temperature;
    let shifted = logits.clone() - logits.clone().detach().max_dim(1);
    let log_z = shifted.clone().exp().sum_dim(1).log();
    let log_probs = shifted - log_z;
    (teacher_probabilities.detach() * log_probs)
        .sum_dim(1)
        .mean()
        .neg()
        * (temperature * temperature)
}

/// Random-network distillation prediction error; fixed target receives no gradient.
pub fn rnd_prediction_loss(predictor: Tensor<2>, fixed_target: Tensor<2>) -> Tensor<1> {
    rnd_squared_error(predictor, fixed_target).mean()
}

pub(crate) fn rnd_squared_error(predictor: Tensor<2>, fixed_target: Tensor<2>) -> Tensor<2> {
    assert_eq!(predictor.dims(), fixed_target.dims());
    assert!(predictor.dims()[0] > 0);
    (predictor - fixed_target.detach()).square()
}

/// PPG auxiliary critic regression and policy anchoring to the pre-auxiliary snapshot.
pub fn ppg_aux_loss(
    predicted_value: Tensor<1>,
    return_target: Tensor<1>,
    old_policy_probabilities: Tensor<2>,
    current_policy_logits: Tensor<2>,
    beta: f32,
) -> Tensor<1> {
    same(&predicted_value, &return_target);
    assert_eq!(
        old_policy_probabilities.dims(),
        current_policy_logits.dims()
    );
    assert_eq!(
        old_policy_probabilities.dims()[0],
        predicted_value.dims()[0]
    );
    assert!(beta.is_finite() && beta >= 0.);
    let current = current_policy_logits.clone();
    let shifted = current.clone() - current.detach().max_dim(1);
    let logp = shifted.clone() - shifted.exp().sum_dim(1).log();
    let policy_anchor = (old_policy_probabilities.detach() * logp)
        .sum_dim(1)
        .mean()
        .neg();
    (predicted_value - return_target.detach()).square().mean() * 0.5 + policy_anchor * beta
}

/// Quantile Huber loss for TQC, with quantile levels tau_i=(i+0.5)/N.
/// Truncating the largest target quantiles is done before passing target_quantiles.
pub fn tqc_quantile_loss(current: Tensor<2>, target_quantiles: Tensor<2>, kappa: f32) -> Tensor<1> {
    let [batch, n] = current.dims();
    let [tb, m] = target_quantiles.dims();
    assert!(batch > 0 && n > 0 && m > 0 && tb == batch);
    assert!(kappa.is_finite() && kappa > 0.);
    let d = target_quantiles.detach().reshape([batch, 1, m]) - current.reshape([batch, n, 1]);
    let abs = d.clone().abs();
    let small = abs.clone().clamp_max(kappa);
    let huber = small.clone().square() * 0.5 + (abs - small) * kappa;
    let taus: Vec<f32> = (0..n).map(|i| (i as f32 + 0.5) / n as f32).collect();
    let tau = Tensor::from_data(TensorData::new(taus, [1, n, 1]), &huber.device());
    let negative: Tensor<3> = (d.detach().sign().neg() + 1.0) * 0.5;
    ((tau - negative).abs() * huber / kappa).mean()
}

/// C51 categorical Bellman projection onto a fixed support. The host-side
/// replay target is immutable; gradients flow only through Burn's online logits.
pub fn c51_project(
    next_probs: &[f32],
    reward: f32,
    terminated: bool,
    gamma: f32,
    v_min: f32,
    v_max: f32,
) -> Result<Vec<f32>, &'static str> {
    let atoms = next_probs.len();
    if atoms < 2
        || !reward.is_finite()
        || !gamma.is_finite()
        || !(0.0..=1.0).contains(&gamma)
        || !v_min.is_finite()
        || !v_max.is_finite()
        || v_min >= v_max
        || next_probs.iter().any(|p| !p.is_finite() || *p < 0.)
    {
        return Err("invalid C51 distribution or support");
    }
    let mass = next_probs.iter().sum::<f32>();
    if (mass - 1.).abs() > 1e-4 {
        return Err("C51 input probabilities must sum to one");
    }
    let delta = (v_max - v_min) / (atoms - 1) as f32;
    let mut projected = vec![0.; atoms];
    for (j, &p) in next_probs.iter().enumerate() {
        let z = v_min + j as f32 * delta;
        let target = (reward + if terminated { 0. } else { gamma * z }).clamp(v_min, v_max);
        let bj = ((target - v_min) / delta).clamp(0., (atoms - 1) as f32);
        let lo = bj.floor() as usize;
        let hi = bj.ceil() as usize;
        if lo == hi {
            projected[lo] += p;
        } else {
            projected[lo] += p * (hi as f32 - bj);
            projected[hi] += p * (bj - lo as f32);
        }
    }
    Ok(projected)
}

/// Goal-conditioned transition for HER. Never infer reward from state equality;
/// callers supply the environment's exact achieved-goal reward function.
#[derive(Clone, Debug, PartialEq)]
pub struct GoalTransition {
    pub observation: Vec<f32>,
    pub next_observation: Vec<f32>,
    pub action: Vec<f32>,
    pub achieved_goal: Vec<f32>,
    pub next_achieved_goal: Vec<f32>,
    pub desired_goal: Vec<f32>,
    pub reward: f32,
    /// The original done flag, which can include desired-goal success.
    pub terminated: bool,
    /// Termination independent of the original desired goal (e.g. collision).
    /// Relabeled transitions keep this but recompute goal-dependent success.
    pub physical_terminated: bool,
    pub truncated: bool,
}

/// Relabel transition i with a future achieved goal from the same episode.
/// Never copy a future reward or termination flag into the original transition.
pub fn her_future_relabel(
    episode: &[GoalTransition],
    index: usize,
    future_index: usize,
    reward_fn: impl Fn(&[f32], &[f32]) -> f32,
) -> Result<GoalTransition, &'static str> {
    if index >= episode.len() || future_index < index || future_index >= episode.len() {
        return Err("HER future index outside episode");
    }
    let mut relabeled = episode[index].clone();
    relabeled.desired_goal = episode[future_index].next_achieved_goal.clone();
    if relabeled.next_achieved_goal.len() != relabeled.desired_goal.len() {
        return Err("HER achieved/desired goal dimensions differ");
    }
    relabeled.reward = reward_fn(&relabeled.next_achieved_goal, &relabeled.desired_goal);
    if !relabeled.reward.is_finite() {
        return Err("HER relabeled reward must be finite");
    }
    Ok(relabeled)
}

#[cfg(all(test, feature = "cpu"))]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    #[test]
    fn c51_projection_preserves_mass_and_terminal_reward() {
        let p = [0.25, 0.5, 0.25];
        let a = c51_project(&p, 0.3, false, 0.9, -1., 1.).unwrap();
        assert!((a.iter().sum::<f32>() - 1.).abs() < 1e-6);
        let done = c51_project(&p, 0., true, 0.9, -1., 1.).unwrap();
        assert_eq!(done, [0., 1., 0.]);
        let clipped = c51_project(&p, 4., true, 0.9, -1., 1.).unwrap();
        assert_eq!(clipped, [0., 0., 1.]);
        assert!(c51_project(&[0.2, 0.2], 0., false, 0.9, -1., 1.).is_err());
    }

    #[test]
    fn her_relabel_preserves_timeouts_and_actions() {
        let build = |v: f32| GoalTransition {
            observation: vec![v],
            next_observation: vec![v + 1.],
            action: vec![0.2],
            achieved_goal: vec![v],
            next_achieved_goal: vec![v + 1.],
            desired_goal: vec![99.],
            reward: -1.,
            terminated: false,
            physical_terminated: false,
            truncated: true,
        };
        let episode = [build(1.), build(2.), build(3.)];
        let out = her_future_relabel(&episode, 0, 2, |a, g| if a == g { 0. } else { -1. }).unwrap();
        assert_eq!(out.desired_goal, [4.]);
        assert_eq!(out.reward, -1.);
        assert_eq!(out.observation, [1.]);
        assert_eq!(out.action, [0.2]);
        assert!(out.truncated && !out.terminated);
        assert!(her_future_relabel(&episode, 1, 0, |_, _| 0.).is_err());
    }

    #[test]
    fn burn_losses_have_finite_gradients() {
        let d = Device::flex().autodiff();
        let vals = Tensor::<2>::from_data(TensorData::new(vec![0.2, -0.3, 0.7, -0.5], [2, 2]), &d);
        let variable = vals.clone().detach().require_grad();
        let fixed = vals.detach();
        let l1 = rnd_prediction_loss(variable.clone(), fixed.clone());
        let l2 = qdagger_distillation_loss(
            variable.clone(),
            Tensor::from_data(TensorData::new(vec![0.6, 0.4, 0.1, 0.9], [2, 2]), &d),
            1.,
        );
        let l3 = tqc_quantile_loss(variable.clone(), fixed.clone(), 1.);
        let l4 = ppg_aux_loss(
            variable.clone().sum_dim(1).reshape([2]),
            Tensor::zeros([2], &d),
            Tensor::from_data(TensorData::new(vec![0.5; 4], [2, 2]), &d),
            variable.clone(),
            0.1,
        );
        let total = l1 + l2 + l3 + l4;
        let grads = total.backward();
        let g = variable
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(g.iter().all(|v| v.is_finite()));
        assert!(g.iter().any(|v| v.abs() > 1e-6));
    }

    #[test]
    fn burn_actor_critic_losses_bootstrap_only_nonterminal() {
        let d = Device::flex().autodiff();
        let pred = Tensor::<1>::from_data(TensorData::new(vec![0., 0.], [2]), &d).require_grad();
        let rewards = Tensor::from_data(TensorData::new(vec![1., 1.], [2]), &d);
        let done = Tensor::from_data(TensorData::new(vec![0., 1.], [2]), &d);
        let next = Tensor::from_data(TensorData::new(vec![10., 10.], [2]), &d);
        let c = ddpg_critic_loss(pred.clone(), rewards.clone(), done, next, 0.5);
        assert!((c.clone().into_scalar::<f32>() - 18.5).abs() < 1e-4);
        let g = pred
            .grad(&c.backward())
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!((g[0] + 6.).abs() < 1e-5 && (g[1] + 1.).abs() < 1e-5);
        let actor = ddpg_actor_loss(pred.clone());
        assert!((actor.into_scalar::<f32>()).abs() < 1e-6);
    }
}

#[test]
fn c51_upper_endpoint_rounding_stays_on_support() {
    let mut p = [0.; 38];
    p[0] = 1.;
    let out = c51_project(&p, 600., true, 0.99, -22.04, 585.44).unwrap();
    assert_eq!(out[37], 1.);
    assert_eq!(out.iter().sum::<f32>(), 1.);
}

#[cfg(all(test, feature = "cpu"))]
mod golden {
    use super::*;
    #[test]
    fn qdagger_scales_cross_entropy_by_temperature_squared() {
        let d = Device::flex();
        let loss = qdagger_distillation_loss(
            Tensor::zeros([1, 2], &d),
            Tensor::from_data([[1., 0.]], &d),
            2.,
        );
        assert!((loss.into_scalar::<f32>() - 4. * 2f32.ln()).abs() < 1e-6);
    }
    #[test]
    fn ppg_adds_anchor_to_half_squared_error() {
        let d = Device::flex();
        let loss = ppg_aux_loss(
            Tensor::from_data([2.], &d),
            Tensor::zeros([1], &d),
            Tensor::from_data([[1., 0.]], &d),
            Tensor::from_data([[0., 3f32.ln()]], &d),
            0.5,
        );
        assert!((loss.into_scalar::<f32>() - (2. + 0.5 * 4f32.ln())).abs() < 1e-6);
    }
    #[test]
    fn quantile_huber_weights_both_tails() {
        let d = Device::flex().autodiff();
        for target in [2f32, -2.] {
            let x = Tensor::zeros([1, 3], &d).require_grad();
            let loss = tqc_quantile_loss(x.clone(), Tensor::from_data([[target]], &d), 1.);
            assert!((loss.clone().into_scalar::<f32>() - 0.75).abs() < 1e-6);
            let grads = x
                .grad(&loss.backward())
                .unwrap()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            for (g, tau) in grads.iter().zip([1. / 6., 0.5, 5. / 6.]) {
                let expected = if target > 0. {
                    -tau / 3.
                } else {
                    (1. - tau) / 3.
                };
                assert!((g - expected).abs() < 1e-6);
            }
        }
    }
}
