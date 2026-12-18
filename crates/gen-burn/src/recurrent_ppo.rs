//! Recurrent PPO with a Burn GRU, sequence-wise backpropagation and a
//! categorical actor-critic. Each rollout carries its initial recurrent
//! memory, reset masks and cached old log probabilities into PPO epochs.
use crate::{
    ddpg_backend::Network,
    fpo_backend::{read, upload},
    ppo_clip_loss,
};
use burn::{
    optim::{AdamConfig, GradientsParams, ModuleOptimizer},
    prelude::*,
    tensor::activation::sigmoid,
};
use ferroflow::env::{CartPole, Rng};

#[derive(Debug, Clone)]
pub struct RecurrentPpoConfig {
    pub seed: u64,
    pub total_steps: usize,
    pub rollout_steps: usize,
    pub hidden: usize,
    pub epochs: usize,
    pub learning_rate: f32,
    pub gamma: f32,
    pub gae_lambda: f32,
    pub clip: f32,
    pub value_weight: f32,
    pub entropy_weight: f32,
}
impl Default for RecurrentPpoConfig {
    fn default() -> Self {
        Self {
            seed: 1,
            total_steps: 50_000,
            rollout_steps: 32,
            hidden: 128,
            epochs: 4,
            learning_rate: 1e-3,
            gamma: 0.99,
            gae_lambda: 0.95,
            clip: 0.2,
            value_weight: 0.05,
            entropy_weight: 0.01,
        }
    }
}
impl RecurrentPpoConfig {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.total_steps == 0
            || self.rollout_steps == 0
            || self.hidden == 0
            || self.epochs == 0
            || !self.learning_rate.is_finite()
            || self.learning_rate <= 0.
            || !self.gamma.is_finite()
            || !(0. ..=1.).contains(&self.gamma)
            || !self.gae_lambda.is_finite()
            || !(0. ..=1.).contains(&self.gae_lambda)
            || !self.clip.is_finite()
            || !(0. ..1.).contains(&self.clip)
            || !self.value_weight.is_finite()
            || self.value_weight < 0.
            || !self.entropy_weight.is_finite()
            || self.entropy_weight < 0.
        {
            Err("invalid recurrent PPO configuration")
        } else {
            Ok(())
        }
    }
}

#[derive(Module, Debug)]
struct GruActorCritic {
    reset: Network,
    update: Network,
    candidate: Network,
    actor: Network,
    critic: Network,
}
impl GruActorCritic {
    fn step(
        &self,
        obs: Tensor<2>,
        hidden: Tensor<2>,
        episode_reset: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>, Tensor<2>) {
        let [batch, h] = hidden.dims();
        assert_eq!(obs.dims()[0], batch);
        assert_eq!(episode_reset.dims(), [batch, 1]);
        let previous = hidden * (episode_reset.neg() + 1.);
        let gate_input = Tensor::cat(vec![obs.clone(), previous.clone()], 1);
        let reset_gate = sigmoid(self.reset.forward(gate_input.clone()));
        let update_gate = sigmoid(self.update.forward(gate_input));
        let candidate = self
            .candidate
            .forward(Tensor::cat(vec![obs, previous.clone() * reset_gate], 1))
            .tanh();
        let updated = previous * update_gate.clone() + candidate * (update_gate.neg() + 1.);
        let logits = self.actor.forward(updated.clone());
        let value = self.critic.forward(updated.clone()).reshape([batch]);
        assert_eq!(updated.dims(), [batch, h]);
        (logits, value, updated)
    }
}

#[derive(Clone)]
pub struct RecurrentRollout {
    pub initial_hidden: Vec<f32>,
    pub observations: Vec<f32>,
    pub reset_before: Vec<f32>,
    pub actions: Vec<usize>,
    pub old_logp: Vec<f32>,
    pub advantages: Vec<f32>,
    pub returns: Vec<f32>,
}
impl RecurrentRollout {
    fn validate(&self, observation: usize, hidden: usize, actions: usize) {
        let b = self.actions.len();
        assert!(
            b > 0
                && self.initial_hidden.len() == hidden
                && self.observations.len() == b * observation
                && self.reset_before.len() == b
                && self.old_logp.len() == b
                && self.advantages.len() == b
                && self.returns.len() == b
        );
        assert!(self.actions.iter().all(|x| *x < actions));
        assert!(self.reset_before.iter().all(|r| *r == 0. || *r == 1.));
        assert!(self
            .initial_hidden
            .iter()
            .chain(&self.observations)
            .chain(&self.old_logp)
            .chain(&self.advantages)
            .chain(&self.returns)
            .all(|x| x.is_finite()));
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RecurrentHealth {
    pub policy_loss: f32,
    pub value_loss: f32,
}
pub struct BurnRecurrentPpo {
    model: GruActorCritic,
    optimizer: ModuleOptimizer,
    device: Device,
    observation: usize,
    hidden: usize,
    actions: usize,
    config: RecurrentPpoConfig,
}
impl BurnRecurrentPpo {
    pub fn new(
        rng: &mut Rng,
        observation: usize,
        actions: usize,
        cfg: &RecurrentPpoConfig,
        device: &Device,
    ) -> Self {
        cfg.validate().expect("valid recurrent PPO config");
        assert!(observation > 0 && actions > 1);
        let d = device.clone().autodiff();
        let gate = observation
            .checked_add(cfg.hidden)
            .expect("GRU width overflow");
        let model = GruActorCritic {
            reset: Network::new(rng, &[gate, cfg.hidden], &d),
            update: Network::new(rng, &[gate, cfg.hidden], &d),
            candidate: Network::new(rng, &[gate, cfg.hidden], &d),
            actor: Network::new(rng, &[cfg.hidden, actions], &d),
            critic: Network::new(rng, &[cfg.hidden, cfg.hidden, 1], &d),
        }
        .train();
        Self {
            model,
            optimizer: AdamConfig::new().init(),
            device: d,
            observation,
            hidden: cfg.hidden,
            actions,
            config: cfg.clone(),
        }
    }
    pub fn zero_hidden(&self) -> Vec<f32> {
        vec![0.; self.hidden]
    }
    /// Burn GRU state after this observation and a sampled categorical action.
    /// Set episode_reset=true for observations after termination or truncation.
    pub fn act(
        &self,
        obs: &[f32],
        prior_hidden: &[f32],
        episode_reset: bool,
        rng: &mut Rng,
    ) -> (usize, f32, f32, Vec<f32>) {
        let (logits, value, h) = self.step_valid(obs, prior_hidden, episode_reset);
        let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs = logits.iter().map(|z| (z - m).exp()).collect::<Vec<_>>();
        let z = probs.iter().sum::<f32>();
        for p in &mut probs {
            *p /= z;
        }
        let log_z = z.ln();
        let mut draw = rng.next_f32();
        let mut chosen = self.actions - 1;
        for (a, &p) in probs.iter().enumerate() {
            draw -= p;
            if draw <= 0. {
                chosen = a;
                break;
            }
        }
        (chosen, logits[chosen] - m - log_z, value, h)
    }
    fn step_valid(
        &self,
        obs: &[f32],
        prior_hidden: &[f32],
        reset: bool,
    ) -> (Vec<f32>, f32, Vec<f32>) {
        assert_eq!(obs.len(), self.observation);
        assert_eq!(prior_hidden.len(), self.hidden);
        let d = &self.device;
        let (l, v, h) = self.model.valid().step(
            upload(obs, [1, self.observation], d),
            upload(prior_hidden, [1, self.hidden], d),
            upload(&[if reset { 1. } else { 0. }], [1, 1], d),
        );
        (read(l), read(v)[0], read(h))
    }
    pub fn value_after(&self, obs: &[f32], hidden: &[f32]) -> f32 {
        self.step_valid(obs, hidden, false).1
    }
    pub fn update(&mut self, batch: &RecurrentRollout) -> RecurrentHealth {
        batch.validate(self.observation, self.hidden, self.actions);
        let n = batch.actions.len();
        let d = &self.device;
        let mut state = upload(&batch.initial_hidden, [1, self.hidden], d);
        let mut logits = Vec::with_capacity(n);
        let mut values = Vec::with_capacity(n);
        for t in 0..n {
            let start = t * self.observation;
            let obs = upload(
                &batch.observations[start..start + self.observation],
                [1, self.observation],
                d,
            );
            let (lp, v, next) =
                self.model
                    .step(obs, state, upload(&batch.reset_before[t..t + 1], [1, 1], d));
            logits.push(lp);
            values.push(v);
            state = next;
        }
        let logits = Tensor::cat(logits, 0);
        let values = Tensor::cat(values, 0);
        let centered = logits.clone() - logits.clone().detach().max_dim(1);
        let logp = centered.clone() - centered.clone().exp().sum_dim(1).log();
        let prob = logp.clone().exp();
        let entropy = (prob * logp.clone()).sum_dim(1).mean().neg();
        let mut mask = vec![0.; n * self.actions];
        for (i, &a) in batch.actions.iter().enumerate() {
            mask[i * self.actions + a] = 1.;
        }
        let selected = (logp * upload(&mask, [n, self.actions], d))
            .sum_dim(1)
            .reshape([n]);
        let ratio = crate::bounded_log_ratio(selected - upload(&batch.old_logp, [n], d)).exp();
        let pg = ppo_clip_loss(ratio, upload(&batch.advantages, [n], d), self.config.clip);
        let v = (values - upload(&batch.returns, [n], d)).square().mean() * 0.5;
        let policy_value = pg.clone().into_scalar::<f32>();
        let critic_value = v.clone().into_scalar::<f32>();
        let loss = pg + v * self.config.value_weight - entropy * self.config.entropy_weight;
        assert!(
            policy_value.is_finite() && critic_value.is_finite(),
            "nonfinite recurrent PPO loss"
        );
        let mut gradients = GradientsParams::from_grads(loss.backward(), &self.model);
        // Clip GRU+actor and critic separately so large CartPole value losses don't shrink policy updates.
        for group in [
            vec![
                &self.model.reset,
                &self.model.update,
                &self.model.candidate,
                &self.model.actor,
            ],
            vec![&self.model.critic],
        ] {
            let mut norm_sq = 0.0f32;
            for net in &group {
                for l in &net.layers {
                    let w = l.weight.id;
                    let b = l.bias.as_ref().unwrap().id;
                    norm_sq += gradients
                        .get::<2>(w)
                        .unwrap()
                        .square()
                        .sum()
                        .into_scalar::<f32>()
                        + gradients
                            .get::<1>(b)
                            .unwrap()
                            .square()
                            .sum()
                            .into_scalar::<f32>();
                }
            }
            let norm = norm_sq.sqrt();
            assert!(norm.is_finite(), "nonfinite recurrent PPO gradient");
            if norm > 1.0 {
                let scale = 1.0 / norm;
                for net in &group {
                    for l in &net.layers {
                        let w = l.weight.id;
                        let b = l.bias.as_ref().unwrap().id;
                        let gw = gradients.remove::<2>(w).unwrap();
                        let gb = gradients.remove::<1>(b).unwrap();
                        gradients.register(w, gw * scale);
                        gradients.register(b, gb * scale);
                    }
                }
            }
        }
        self.model = self.optimizer.step(
            self.config.learning_rate as f64,
            self.model.clone(),
            gradients,
        );
        RecurrentHealth {
            policy_loss: policy_value,
            value_loss: critic_value,
        }
    }
}

/// Single-environment recurrent PPO on analytic CartPole. The on-policy full
/// sequence is the update unit; there is no cross-episode hidden state leak.
pub fn run_burn_recurrent_ppo_cartpole(cfg: &RecurrentPpoConfig, device: &Device) -> f32 {
    run_burn_recurrent_ppo_cartpole_observed(cfg, device, 0, |_, _, _, _| {})
}

/// Opt-in learning-health snapshots; must not consume the training RNG.
pub fn run_burn_recurrent_ppo_cartpole_observed(
    cfg: &RecurrentPpoConfig,
    device: &Device,
    eval_every: usize,
    mut observe: impl FnMut(&BurnRecurrentPpo, usize, usize, f32),
) -> f32 {
    cfg.validate().expect("valid recurrent PPO config");
    let mut rng = Rng::new(cfg.seed);
    let mut env = CartPole::new(500);
    let mut learner = BurnRecurrentPpo::new(&mut rng, 4, 2, cfg, device);
    let mut obs = env.reset(&mut rng);
    let mut update_count = 0usize;
    let mut last_loss = 0.0f32;
    observe(&learner, 0, update_count, last_loss);
    let mut hidden = learner.zero_hidden();
    let mut reset = true;
    let mut episode_return = 0.;
    let mut completed_sum = 0.0_f64;
    let mut completed_count = 0usize;
    let mut global = 0usize;
    while global < cfg.total_steps {
        let steps = cfg.rollout_steps.min(cfg.total_steps - global);
        let mut batch = RecurrentRollout {
            initial_hidden: hidden.clone(),
            observations: Vec::with_capacity(steps * 4),
            reset_before: Vec::with_capacity(steps),
            actions: Vec::with_capacity(steps),
            old_logp: Vec::with_capacity(steps),
            advantages: Vec::new(),
            returns: Vec::new(),
        };
        let mut rewards = Vec::with_capacity(steps);
        let mut boundaries = Vec::with_capacity(steps);
        let mut old_values = Vec::with_capacity(steps);
        for _ in 0..steps {
            batch.observations.extend_from_slice(&obs);
            batch.reset_before.push(if reset { 1. } else { 0. });
            let (action, old_logp, value, next_hidden) =
                learner.act(&obs, &hidden, reset, &mut rng);
            batch.actions.push(action);
            batch.old_logp.push(old_logp);
            old_values.push(value);
            hidden = next_hidden;
            let (next, reward, terminated, truncated) = env.step_discrete(action);
            let adjusted = if truncated {
                reward + cfg.gamma * learner.value_after(&next, &hidden)
            } else {
                reward
            };
            rewards.push(adjusted);
            boundaries.push(terminated || truncated);
            episode_return += reward;
            reset = terminated || truncated;
            if reset {
                completed_sum += f64::from(episode_return);
                completed_count += 1;
                episode_return = 0.;
                obs = env.reset(&mut rng);
            } else {
                obs = next;
            }
        }
        let mut future_value = if reset {
            0.
        } else {
            learner.value_after(&obs, &hidden)
        };
        let mut gae = 0.;
        batch.advantages = vec![0.; steps];
        for t in (0..steps).rev() {
            let continuation = if boundaries[t] { 0. } else { 1. };
            let delta = rewards[t] + cfg.gamma * continuation * future_value - old_values[t];
            gae = delta + cfg.gamma * cfg.gae_lambda * continuation * gae;
            batch.advantages[t] = gae;
            future_value = old_values[t];
        }
        batch.returns = batch
            .advantages
            .iter()
            .zip(old_values)
            .map(|(a, v)| a + v)
            .collect();
        if batch.advantages.len() > 1 {
            let mean = batch.advantages.iter().sum::<f32>() / batch.advantages.len() as f32;
            let var = batch
                .advantages
                .iter()
                .map(|a| (a - mean) * (a - mean))
                .sum::<f32>()
                / batch.advantages.len() as f32;
            let std = var.sqrt() + 1e-8;
            for a in &mut batch.advantages {
                *a = (*a - mean) / std;
            }
        }
        for _ in 0..cfg.epochs {
            let health = learner.update(&batch);
            assert!(health.policy_loss.is_finite() && health.value_loss.is_finite());
            last_loss = health.policy_loss + health.value_loss;
            update_count += 1;
        }
        let prev_global = global;
        global += steps;
        if global == cfg.total_steps
            || (eval_every > 0 && prev_global / eval_every < global / eval_every)
        {
            observe(&learner, global, update_count, last_loss);
        }
    }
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
    fn gru_resets_hidden_state_at_episode_boundaries() {
        let cfg = RecurrentPpoConfig {
            hidden: 7,
            ..Default::default()
        };
        let mut rng = Rng::new(4);
        let policy = BurnRecurrentPpo::new(&mut rng, 2, 2, &cfg, &Device::flex());
        let obs = [0.2, -0.1];
        let fresh = policy.step_valid(&obs, &[0.; 7], true);
        let stale = policy.step_valid(&obs, &[3.; 7], true);
        assert_eq!(fresh, stale, "GRU reset must erase previous episode memory");
        let carried = policy.step_valid(&obs, &[3.; 7], false);
        assert_ne!(
            fresh.2, carried.2,
            "without reset, hidden memory must carry"
        );
    }
    #[test]
    fn recurrent_ppo_updates_gru_gate_and_actor_parameters() {
        let cfg = RecurrentPpoConfig {
            hidden: 7,
            rollout_steps: 4,
            epochs: 2,
            ..Default::default()
        };
        let mut rng = Rng::new(5);
        let mut model = BurnRecurrentPpo::new(&mut rng, 2, 2, &cfg, &Device::flex());
        let before = read(model.model.reset.layers[0].weight.val());
        let old_actor = read(model.model.actor.layers[0].weight.val());
        let observations = [0.2, 0.3, -0.2, 0.4, 0.3, -0.2, 0.2, 0.1];
        let mut prior = vec![0.; 7];
        let mut old_logp = Vec::new();
        for (i, obs) in observations.as_chunks::<2>().0.iter().enumerate() {
            let (_, lp, _, h) = model.act(obs, &prior, i == 0 || i == 2, &mut rng);
            old_logp.push(lp);
            prior = h;
        }
        let mut batch = RecurrentRollout {
            initial_hidden: vec![0.; 7],
            observations: observations.to_vec(),
            reset_before: vec![1., 0., 1., 0.],
            actions: vec![0, 1, 0, 1],
            old_logp,
            advantages: vec![1., -1., 0.7, -0.4],
            returns: vec![1., 0., 0.3, -1.],
        };
        for _ in 0..3 {
            let h = model.update(&batch);
            assert!(h.policy_loss.is_finite() && h.value_loss.is_finite());
        }
        assert!(read(model.model.reset.layers[0].weight.val())
            .iter()
            .zip(before)
            .any(|(a, b)| (a - b).abs() > 1e-8));
        assert!(read(model.model.actor.layers[0].weight.val())
            .iter()
            .zip(old_actor)
            .any(|(a, b)| (a - b).abs() > 1e-8));
        batch.old_logp[1] -= 100.;
        assert!(model.update(&batch).policy_loss.is_finite());
    }

    #[test]
    fn recurrent_ppo_observes_nondivisible_eval_every() {
        let cfg = RecurrentPpoConfig {
            hidden: 8,
            rollout_steps: 16,
            total_steps: 48,
            epochs: 1,
            ..Default::default()
        };
        let mut seen = Vec::new();
        let _ =
            run_burn_recurrent_ppo_cartpole_observed(&cfg, &Device::flex(), 20, |_, s, _, _| {
                seen.push(s);
            });
        assert_eq!(seen, vec![0, 32, 48]);
    }
}
