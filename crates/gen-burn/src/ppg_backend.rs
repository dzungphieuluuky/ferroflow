//! Phasic Policy Gradient: on-policy PPO-style policy phase followed by
//! auxiliary value distillation with an old-policy KL anchor. Burn optimizes
//! the shared actor trunk, policy head, auxiliary head and separate critic.
use crate::{
    ddpg_backend::Network,
    fpo_backend::{read, upload},
    ppg_aux_loss, ppo_clip_loss,
};
use burn::{
    optim::{AdamConfig, GradientsParams, ModuleOptimizer},
    prelude::*,
};
use ferroflow::env::{CartPole, Rng};

#[derive(Clone, Debug)]
pub struct PpgConfig {
    pub seed: u64,
    pub total_steps: usize,
    pub hidden: usize,
    pub rollout_steps: usize,
    pub policy_epochs: usize,
    pub aux_every: usize,
    pub aux_epochs: usize,
    pub lr: f32,
    pub gamma: f32,
    pub gae_lambda: f32,
    pub clip: f32,
    pub value_weight: f32,
    pub entropy_weight: f32,
    pub aux_beta: f32,
}
impl Default for PpgConfig {
    fn default() -> Self {
        Self {
            seed: 1,
            total_steps: 50_000,
            hidden: 128,
            rollout_steps: 128,
            policy_epochs: 4,
            aux_every: 8,
            aux_epochs: 6,
            lr: 5e-4,
            gamma: 0.99,
            gae_lambda: 0.95,
            clip: 0.2,
            value_weight: 0.5,
            entropy_weight: 0.01,
            aux_beta: 1.,
        }
    }
}
impl PpgConfig {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.total_steps == 0
            || self.hidden == 0
            || self.rollout_steps == 0
            || self.policy_epochs == 0
            || self.aux_every == 0
            || self.aux_epochs == 0
            || !self.lr.is_finite()
            || self.lr <= 0.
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
            || !self.aux_beta.is_finite()
            || self.aux_beta < 0.
        {
            Err("invalid PPG config")
        } else {
            Ok(())
        }
    }
}
#[derive(Module, Debug)]
struct PpgModel {
    trunk: Network,
    policy: Network,
    auxiliary: Network,
    critic: Network,
}
impl PpgModel {
    fn features(&self, x: Tensor<2>) -> Tensor<2> {
        self.trunk.forward(x).tanh()
    }
    fn logits(&self, x: Tensor<2>) -> Tensor<2> {
        self.policy.forward(self.features(x))
    }
    fn value(&self, x: Tensor<2>) -> Tensor<1> {
        let batch = x.dims()[0];
        self.critic.forward(x).reshape([batch])
    }
    fn auxiliary_value(&self, x: Tensor<2>) -> Tensor<1> {
        let batch = x.dims()[0];
        self.auxiliary.forward(self.features(x)).reshape([batch])
    }
}
fn categorical(logits: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
    let shift = logits.clone() - logits.clone().detach().max_dim(1);
    let lp = shift.clone() - shift.clone().exp().sum_dim(1).log();
    (lp.clone(), lp.exp())
}

fn clip_net_grads(nets: &[&Network], g: &mut GradientsParams, max_norm: f32) {
    let mut norm_sq: Option<Tensor<1>> = None;
    let mut add = |v: Tensor<1>| {
        norm_sq = Some(match norm_sq.take() {
            Some(acc) => acc + v,
            None => v,
        });
    };
    for net in nets {
        for l in &net.layers {
            if let Some(gw) = g.get::<2>(l.weight.id) {
                add(gw.square().sum());
            }
            if let Some(gb) = g.get::<1>(l.bias.as_ref().unwrap().id) {
                add(gb.square().sum());
            }
        }
    }
    let Some(norm_sq) = norm_sq else { return };
    let grad_dev = norm_sq.device();
    let scale_1d = Tensor::full([1], max_norm, &grad_dev) / norm_sq.sqrt().clamp_min(max_norm);
    let scale_2d = scale_1d.clone().reshape([1, 1]);
    for net in nets {
        for l in &net.layers {
            let w = l.weight.id;
            let b = l.bias.as_ref().unwrap().id;
            if let Some(gw) = g.remove::<2>(w) {
                g.register(w, gw * scale_2d.clone());
            }
            if let Some(gb) = g.remove::<1>(b) {
                g.register(b, gb * scale_1d.clone());
            }
        }
    }
}

fn clip_ppg_grads(model: &PpgModel, g: &mut GradientsParams, max_norm: f32) {
    // Clip actor/trunk/aux and critic separately so large critic errors never shrink policy gradients.
    clip_net_grads(
        &[&model.trunk, &model.policy, &model.auxiliary],
        g,
        max_norm,
    );
    clip_net_grads(&[&model.critic], g, max_norm);
}

#[derive(Clone)]
pub struct PpgBatch {
    pub observations: Vec<f32>,
    pub actions: Vec<usize>,
    pub old_logp: Vec<f32>,
    pub advantages: Vec<f32>,
    pub returns: Vec<f32>,
}
impl PpgBatch {
    fn count(&self) -> usize {
        self.actions.len()
    }
    fn validate(&self, observation: usize, actions: usize) {
        let b = self.count();
        assert!(
            b > 0
                && self.observations.len() == b * observation
                && self.old_logp.len() == b
                && self.advantages.len() == b
                && self.returns.len() == b
        );
        assert!(self.actions.iter().all(|a| *a < actions));
        assert!(self
            .observations
            .iter()
            .chain(&self.old_logp)
            .chain(&self.advantages)
            .chain(&self.returns)
            .all(|v| v.is_finite()));
    }
}
pub struct BurnPpg {
    model: PpgModel,
    optimizer: ModuleOptimizer,
    device: Device,
    observation: usize,
    actions: usize,
    config: PpgConfig,
}
impl BurnPpg {
    pub fn new(
        rng: &mut Rng,
        observation: usize,
        actions: usize,
        cfg: &PpgConfig,
        device: &Device,
    ) -> Self {
        cfg.validate().expect("valid PPG config");
        assert!(observation > 0 && actions > 1);
        let d = device.clone().autodiff();
        let model = PpgModel {
            trunk: Network::new(rng, &[observation, cfg.hidden, cfg.hidden], &d),
            policy: Network::new(rng, &[cfg.hidden, actions], &d),
            auxiliary: Network::new(rng, &[cfg.hidden, 1], &d),
            critic: Network::new(rng, &[observation, cfg.hidden, cfg.hidden, 1], &d),
        }
        .train();
        Self {
            model,
            optimizer: AdamConfig::new().init(),
            device: d,
            observation,
            actions,
            config: cfg.clone(),
        }
    }
    fn distribution(&self, obs: &[f32]) -> (Vec<f32>, Vec<f32>) {
        assert!(obs.len().is_multiple_of(self.observation) && !obs.is_empty());
        let b = obs.len() / self.observation;
        let logits = self
            .model
            .valid()
            .logits(upload(obs, [b, self.observation], &self.device));
        let (lp, prob) = categorical(logits);
        (read(lp), read(prob))
    }
    pub fn act(&self, obs: &[f32], rng: &mut Rng) -> (usize, f32, f32) {
        assert_eq!(obs.len(), self.observation);
        let (lp, p) = self.distribution(obs);
        let mut u = rng.next_f32();
        let mut action = self.actions - 1;
        for (i, &v) in p.iter().enumerate() {
            u -= v;
            if u <= 0. {
                action = i;
                break;
            }
        }
        let value = read(self.model.valid().value(upload(
            obs,
            [1, self.observation],
            &self.device,
        )))[0];
        (action, lp[action], value)
    }
    pub fn value(&self, obs: &[f32]) -> f32 {
        assert_eq!(obs.len(), self.observation);
        read(
            self.model
                .valid()
                .value(upload(obs, [1, self.observation], &self.device)),
        )[0]
    }
    pub fn policy_update(&mut self, b: &PpgBatch) -> f32 {
        b.validate(self.observation, self.actions);
        let n = b.count();
        let d = &self.device;
        let x = upload(&b.observations, [n, self.observation], d);
        let (lp, p) = categorical(self.model.logits(x.clone()));
        let mut onehot = vec![0.; n * self.actions];
        for (i, &a) in b.actions.iter().enumerate() {
            onehot[i * self.actions + a] = 1.;
        }
        let selected = (lp.clone() * upload(&onehot, [n, self.actions], d))
            .sum_dim(1)
            .reshape([n]);
        let ratio = crate::bounded_log_ratio(selected - upload(&b.old_logp, [n], d)).exp();
        let pg = ppo_clip_loss(ratio, upload(&b.advantages, [n], d), self.config.clip);
        let entropy = (p * lp).sum_dim(1).mean().neg();
        let v = self.model.value(x);
        let err = (v - upload(&b.returns, [n], d)).square().mean();
        let loss =
            pg + err * (0.5 * self.config.value_weight) - entropy * self.config.entropy_weight;
        let value = loss.clone().into_scalar::<f32>();
        assert!(value.is_finite(), "nonfinite PPG policy loss");
        let mut g = GradientsParams::from_grads(loss.backward(), &self.model);
        clip_ppg_grads(&self.model, &mut g, 1.0);
        self.model = self
            .optimizer
            .step(self.config.lr as f64, self.model.clone(), g);
        value
    }
    pub fn aux_update(&mut self, observations: &[f32], returns: &[f32], old_policy: &[f32]) -> f32 {
        let n = returns.len();
        assert!(
            n > 0
                && observations.len() == n * self.observation
                && old_policy.len() == n * self.actions
        );
        for dist in old_policy.chunks(self.actions) {
            assert!(dist.iter().all(|p| p.is_finite() && *p >= 0.));
            assert!((dist.iter().sum::<f32>() - 1.).abs() < 1e-4);
        }
        let d = &self.device;
        let obs = upload(observations, [n, self.observation], d);
        let loss = ppg_aux_loss(
            self.model.auxiliary_value(obs.clone()),
            upload(returns, [n], d),
            upload(old_policy, [n, self.actions], d),
            self.model.logits(obs),
            self.config.aux_beta,
        );
        let value = loss.clone().into_scalar::<f32>();
        assert!(value.is_finite(), "nonfinite PPG aux loss");
        let mut g = GradientsParams::from_grads(loss.backward(), &self.model);
        clip_ppg_grads(&self.model, &mut g, 1.0);
        self.model = self
            .optimizer
            .step(self.config.lr as f64, self.model.clone(), g);
        value
    }
    pub fn auxiliary_phase(&mut self, history: &[PpgBatch]) -> f32 {
        assert!(!history.is_empty());
        let mut observations = Vec::new();
        let mut returns = Vec::new();
        for batch in history {
            observations.extend_from_slice(&batch.observations);
            returns.extend_from_slice(&batch.returns);
        }
        // A single snapshot must stay frozen for every auxiliary epoch.
        let (_, snapshot) = self.distribution(&observations);
        let mut aux = 0.;
        for _ in 0..self.config.aux_epochs {
            aux = self.aux_update(&observations, &returns, &snapshot);
        }
        aux
    }
}

/// Categorical PPG on CartPole. No training occurs until explicitly called.
pub fn run_burn_ppg_cartpole(cfg: &PpgConfig, device: &Device) -> f32 {
    run_burn_ppg_cartpole_observed(cfg, device, 0, |_, _, _, _| {})
}

/// Opt-in learning-health snapshots; must not consume the training RNG.
pub fn run_burn_ppg_cartpole_observed(
    cfg: &PpgConfig,
    device: &Device,
    eval_every: usize,
    mut observe: impl FnMut(&BurnPpg, usize, usize, f32),
) -> f32 {
    cfg.validate().expect("valid PPG config");
    let mut rng = Rng::new(cfg.seed);
    let mut env = CartPole::new(500);
    let mut learner = BurnPpg::new(&mut rng, 4, 2, cfg, device);
    let mut obs = env.reset(&mut rng);
    let mut update_count = 0usize;
    let mut last_loss = 0.0f32;
    observe(&learner, 0, update_count, last_loss);
    let mut ep_return = 0.;
    let mut completed_sum = 0.0_f64;
    let mut completed_count = 0usize;
    let mut history = Vec::<PpgBatch>::new();
    let mut global = 0usize;
    while global < cfg.total_steps {
        let n = cfg.rollout_steps.min(cfg.total_steps - global);
        let mut old_obs = Vec::with_capacity(n * 4);
        let mut actions = Vec::with_capacity(n);
        let mut old_logp = Vec::with_capacity(n);
        let mut rewards = Vec::with_capacity(n);
        let mut old_values = Vec::with_capacity(n);
        let mut boundaries = Vec::with_capacity(n);
        for _ in 0..n {
            let (action, logp, value) = learner.act(&obs, &mut rng);
            old_obs.extend_from_slice(&obs);
            actions.push(action);
            old_logp.push(logp);
            old_values.push(value);
            let (next, reward, terminated, truncated) = env.step_discrete(action);
            ep_return += reward;
            // Time-limit transitions bootstrap from final observation but
            // reset the recurrent discount chain at the new episode.
            let adjusted = if truncated {
                reward + cfg.gamma * learner.value(&next)
            } else {
                reward
            };
            rewards.push(adjusted);
            boundaries.push(terminated || truncated);
            if terminated || truncated {
                completed_sum += f64::from(ep_return);
                completed_count += 1;
                ep_return = 0.;
                obs = env.reset(&mut rng);
            } else {
                obs = next;
            }
        }
        let mut adv = vec![0.; n];
        let mut last_gae = 0.;
        let mut next_value = learner.value(&obs);
        for i in (0..n).rev() {
            let continuation = if boundaries[i] { 0. } else { 1. };
            let delta = rewards[i] + cfg.gamma * continuation * next_value - old_values[i];
            last_gae = delta + cfg.gamma * cfg.gae_lambda * continuation * last_gae;
            adv[i] = last_gae;
            next_value = old_values[i];
        }
        let returns = adv.iter().zip(&old_values).map(|(a, v)| a + v).collect();
        if adv.len() > 1 {
            let mean = adv.iter().sum::<f32>() / adv.len() as f32;
            let var = adv.iter().map(|a| (a - mean) * (a - mean)).sum::<f32>() / adv.len() as f32;
            let std = var.sqrt() + 1e-8;
            for a in &mut adv {
                *a = (*a - mean) / std;
            }
        }
        let rollout = PpgBatch {
            observations: old_obs,
            actions,
            old_logp,
            advantages: adv,
            returns,
        };
        for _ in 0..cfg.policy_epochs {
            last_loss = learner.policy_update(&rollout);
            assert!(last_loss.is_finite());
            update_count += 1;
        }
        history.push(rollout);
        let prev_global = global;
        global += n;
        if history.len() == cfg.aux_every || global == cfg.total_steps {
            last_loss = learner.auxiliary_phase(&history);
            assert!(last_loss.is_finite());
            update_count += cfg.aux_epochs;
            history.clear();
        }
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
    fn ppg_policy_and_aux_update_parameters() {
        let cfg = PpgConfig {
            hidden: 8,
            rollout_steps: 4,
            aux_epochs: 3,
            ..Default::default()
        };
        let mut r = Rng::new(15);
        let mut net = BurnPpg::new(&mut r, 2, 2, &cfg, &Device::flex());
        let before = read(net.model.policy.layers[0].weight.val());
        let old_aux = read(net.model.auxiliary.layers[0].weight.val());
        let obs = vec![0.2, -0.4, -0.1, 0.7, 0.1, 0.3];
        let (logp, old_probs) = net.distribution(&obs);
        let mut batch = PpgBatch {
            observations: obs,
            actions: vec![0, 1, 0],
            old_logp: vec![logp[0], logp[3], logp[4]],
            advantages: vec![1., -1., 0.5],
            returns: vec![1., 0.5, -0.3],
        };
        assert!(net.policy_update(&batch).is_finite());
        assert!(read(net.model.policy.layers[0].weight.val())
            .iter()
            .zip(before)
            .any(|(a, b)| (a - b).abs() > 1e-8));
        assert!(net
            .aux_update(&batch.observations, &batch.returns, &old_probs)
            .is_finite());
        assert!(read(net.model.auxiliary.layers[0].weight.val())
            .iter()
            .zip(old_aux)
            .any(|(a, b)| (a - b).abs() > 1e-8));
        batch.old_logp[1] -= 100.;
        assert!(net.policy_update(&batch).is_finite());
    }

    #[test]
    fn ppg_observes_nondivisible_eval_every() {
        let cfg = PpgConfig {
            hidden: 8,
            rollout_steps: 16,
            total_steps: 48,
            policy_epochs: 1,
            aux_epochs: 1,
            aux_every: 2,
            ..Default::default()
        };
        let mut seen = Vec::new();
        let _ = run_burn_ppg_cartpole_observed(&cfg, &Device::flex(), 20, |_, s, _, _| {
            seen.push(s);
        });
        assert_eq!(seen, vec![0, 32, 48]);
    }
}
