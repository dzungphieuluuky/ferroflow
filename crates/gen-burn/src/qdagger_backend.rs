//! QDagger: behavior-cloned expert Q policy combined with student Bellman
//! regression. Burn owns student gradients and optimizer; the teacher is read-only.
use crate::{
    ddpg_backend::Network,
    fpo_backend::{read, upload},
    qdagger_distillation_loss,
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
pub struct QdaggerConfig {
    pub seed: u64,
    pub total_steps: usize,
    pub learning_starts: usize,
    pub capacity: usize,
    pub batch_size: usize,
    pub hidden: usize,
    pub target_frequency: usize,
    pub learning_rate: f32,
    pub gamma: f32,
    pub distill_weight: f32,
    pub td_weight: f32,
    pub temperature: f32,
    pub initial_teacher_fraction: f32,
}
impl Default for QdaggerConfig {
    fn default() -> Self {
        Self {
            seed: 1,
            total_steps: 50_000,
            learning_starts: 1_000,
            capacity: 20_000,
            batch_size: 128,
            hidden: 128,
            target_frequency: 500,
            learning_rate: 3e-4,
            gamma: 0.99,
            distill_weight: 1.,
            td_weight: 1.,
            temperature: 1.,
            initial_teacher_fraction: 0.5,
        }
    }
}
impl QdaggerConfig {
    pub fn validate(&self) -> Result<(), &'static str> {
        crate::validate_replay(
            self.total_steps,
            self.learning_starts,
            self.capacity,
            self.batch_size,
            1,
        )?;
        if self.hidden == 0
            || self.target_frequency == 0
            || !self.learning_rate.is_finite()
            || self.learning_rate <= 0.
            || !self.gamma.is_finite()
            || !(0. ..=1.).contains(&self.gamma)
            || !self.distill_weight.is_finite()
            || self.distill_weight < 0.
            || !self.td_weight.is_finite()
            || self.td_weight < 0.
            || self.td_weight + self.distill_weight <= 0.
            || !self.temperature.is_finite()
            || self.temperature <= 0.
            || !self.initial_teacher_fraction.is_finite()
            || !(0. ..=1.).contains(&self.initial_teacher_fraction)
        {
            Err("invalid QDagger config")
        } else {
            Ok(())
        }
    }
}

fn stable_softmax(input: &[f32], temperature: f32) -> Vec<f32> {
    assert!(temperature.is_finite() && temperature > 0.);
    assert!(!input.is_empty() && input.iter().all(|x| x.is_finite()));
    let max = input.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut values: Vec<_> = input
        .iter()
        .map(|x| ((x - max) / temperature).exp())
        .collect();
    let sum = values.iter().sum::<f32>();
    for x in &mut values {
        *x /= sum;
    }
    values
}

pub struct BurnQdagger {
    student: Network,
    target: Network,
    optimizer: ModuleOptimizer,
    device: Device,
    observation: usize,
    actions: usize,
}
impl BurnQdagger {
    pub fn new(
        rng: &mut Rng,
        observation: usize,
        actions: usize,
        cfg: &QdaggerConfig,
        device: &Device,
    ) -> Self {
        cfg.validate().expect("valid QDagger config");
        assert!(observation > 0 && actions > 1);
        let d = device.clone().autodiff();
        let student =
            Network::new(rng, &[observation, cfg.hidden, cfg.hidden, actions], &d).train();
        let target = student.valid();
        Self {
            student,
            target,
            optimizer: AdamConfig::new().init(),
            device: d,
            observation,
            actions,
        }
    }
    pub fn q_values(&self, observations: &[f32]) -> Vec<f32> {
        assert!(!observations.is_empty() && observations.len().is_multiple_of(self.observation));
        let b = observations.len() / self.observation;
        read(self.student.valid().forward(upload(
            observations,
            [b, self.observation],
            &self.device,
        )))
    }
    pub fn update(
        &mut self,
        batch: &ReplayBatch,
        teacher_probabilities: &[f32],
        cfg: &QdaggerConfig,
    ) -> f32 {
        cfg.validate().expect("valid QDagger config");
        let b = batch.rew.len();
        assert!(
            b > 0
                && batch.obs.len() == b * self.observation
                && batch.next_obs.len() == b * self.observation
                && batch.act.len() == b
                && batch.done.len() == b
                && teacher_probabilities.len() == b * self.actions
        );
        for row in teacher_probabilities.chunks_exact(self.actions) {
            assert!(row.iter().all(|x| x.is_finite() && *x >= 0.));
            assert!((row.iter().sum::<f32>() - 1.).abs() < 1e-4);
        }
        let next = read(self.target.forward(upload(
            &batch.next_obs,
            [b, self.observation],
            &self.device,
        )));
        let mut target_q = Vec::with_capacity(b);
        let mut selectors = vec![0f32; b * self.actions];
        for i in 0..b {
            let a = batch.act[i];
            assert!(a.is_finite() && a.fract() == 0. && a >= 0. && a < self.actions as f32);
            assert!(batch.done[i] == 0. || batch.done[i] == 1.);
            selectors[i * self.actions + a as usize] = 1.;
            let maximum = next[i * self.actions..(i + 1) * self.actions]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            target_q.push(batch.rew[i] + cfg.gamma * (1. - batch.done[i]) * maximum);
        }
        let d = &self.device;
        let q = self
            .student
            .forward(upload(&batch.obs, [b, self.observation], d));
        let selected = (q.clone() * upload(&selectors, [b, self.actions], d))
            .sum_dim(1)
            .reshape([b]);
        let td = (selected - upload(&target_q, [b], d)).square().mean();
        let imitation = qdagger_distillation_loss(
            q,
            upload(teacher_probabilities, [b, self.actions], d),
            cfg.temperature,
        );
        let loss = td * cfg.td_weight + imitation * cfg.distill_weight;
        let value = loss.clone().into_scalar::<f32>();
        assert!(value.is_finite(), "nonfinite QDagger loss");
        let grads = GradientsParams::from_grads(loss.backward(), &self.student);
        self.student = self
            .optimizer
            .step(cfg.learning_rate as f64, self.student.clone(), grads);
        value
    }
    pub fn sync_target(&mut self) {
        self.target = self.student.valid();
    }
}

/// Expert callback yields read-only Q values for one CartPole state.
/// Teacher queries occur only for action selection and student replay labels.
/// Online learning runs belong on the user's approved Colab execution host.
pub fn run_burn_qdagger_cartpole(
    cfg: &QdaggerConfig,
    device: &Device,
    teacher: impl Fn(&[f32]) -> [f32; 2],
) -> f32 {
    run_burn_qdagger_cartpole_observed(cfg, device, teacher, 0, |_, _, _, _| {})
}

/// Opt-in learning-health snapshots, never consuming the trainer RNG.
pub fn run_burn_qdagger_cartpole_observed(
    cfg: &QdaggerConfig,
    device: &Device,
    teacher: impl Fn(&[f32]) -> [f32; 2],
    eval_every: usize,
    mut observe: impl FnMut(&BurnQdagger, usize, usize, f32),
) -> f32 {
    cfg.validate().expect("valid QDagger config");
    let mut rng = Rng::new(cfg.seed);
    let mut env = CartPole::new(500);
    let mut student = BurnQdagger::new(&mut rng, 4, 2, cfg, device);
    let mut replay = ReplayBuffer::new(cfg.capacity, 4, 1);
    let mut obs = env.reset(&mut rng);
    let mut update_count = 0usize;
    let mut last_loss = 0.0f32;
    observe(&student, 0, update_count, last_loss);
    let mut ep_return = 0.;
    let mut completed_sum = 0.0_f64;
    let mut completed_count = 0usize;
    for t in 0..cfg.total_steps {
        let fraction = t as f32 / cfg.total_steps as f32;
        let expert_fraction = cfg.initial_teacher_fraction * (1. - fraction);
        let action = if rng.next_f32() < expert_fraction {
            let q = teacher(&obs);
            if q[1] > q[0] {
                1
            } else {
                0
            }
        } else {
            let q = student.q_values(&obs);
            if q[1] > q[0] {
                1
            } else {
                0
            }
        };
        let (next, reward, terminated, truncated) = env.step_discrete(action);
        replay.push(&obs, &[action as f32], reward, &next, terminated);
        ep_return += reward;
        if terminated || truncated {
            completed_sum += f64::from(ep_return);
            completed_count += 1;
            ep_return = 0.;
            obs = env.reset(&mut rng);
        } else {
            obs = next;
        }
        if t >= cfg.learning_starts && replay.len() >= cfg.batch_size {
            let batch = replay.sample(cfg.batch_size, &mut rng);
            let mut labels = Vec::with_capacity(cfg.batch_size * 2);
            for x in batch.obs.as_chunks::<4>().0 {
                labels.extend(stable_softmax(&teacher(x), cfg.temperature));
            }
            last_loss = student.update(&batch, &labels, cfg);
            assert!(last_loss.is_finite());
            update_count += 1;
        }
        if (t + 1) % cfg.target_frequency == 0 {
            student.sync_target();
        }
        if crate::should_observe_checkpoint(t + 1, cfg.total_steps, eval_every) {
            observe(&student, t + 1, update_count, last_loss);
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
    fn teacher_distillation_with_td_updates_student_and_preserves_target() {
        let cfg = QdaggerConfig {
            hidden: 8,
            ..Default::default()
        };
        let mut rng = Rng::new(31);
        let mut m = BurnQdagger::new(&mut rng, 2, 2, &cfg, &Device::flex());
        let obs = [0.1, -0.8];
        let before = m.q_values(&obs);
        let old_target = read(m.target.forward(upload(&obs, [1, 2], &m.device)));
        let batch = ReplayBatch {
            obs: vec![0.1, -0.8, 0.2, 0.3],
            next_obs: vec![0.4, 0.2, -0.2, -0.1],
            act: vec![0., 1.],
            sa: Vec::new(),
            rew: vec![1., 0.],
            done: vec![0., 1.],
        };
        let probs = [0.85, 0.15, 0.2, 0.8];
        for _ in 0..4 {
            assert!(m.update(&batch, &probs, &cfg).is_finite());
        }
        let after = m.q_values(&obs);
        assert!(after.iter().zip(before).any(|(a, b)| (a - b).abs() > 1e-7));
        assert_eq!(
            read(m.target.forward(upload(&obs, [1, 2], &m.device))),
            old_target
        );
        m.sync_target();
        let now_target = read(m.target.forward(upload(&obs, [1, 2], &m.device)));
        assert!(now_target
            .iter()
            .zip(after)
            .all(|(a, b)| (a - b).abs() < 1e-6));
    }
    #[test]
    fn observed_checkpoints_follow_exact_intervals_and_final_step() {
        let checkpoints: Vec<_> = (1..=2048)
            .filter(|&step| crate::should_observe_checkpoint(step, 2048, 512))
            .collect();
        assert_eq!(checkpoints, [512, 1024, 1536, 2048]);

        let final_only: Vec<_> = (1..=2048)
            .filter(|&step| crate::should_observe_checkpoint(step, 2048, 0))
            .collect();
        assert_eq!(final_only, [2048]);

        let non_multiple_final: Vec<_> = (1..=2050)
            .filter(|&step| crate::should_observe_checkpoint(step, 2050, 512))
            .collect();
        assert_eq!(non_multiple_final, [512, 1024, 1536, 2048, 2050]);
    }

    #[test]
    fn teacher_probabilities_are_normalized_and_stable() {
        let prob = stable_softmax(&[1100., 1101.], 0.3);
        assert!(prob[0] < prob[1]);
        assert!((prob.iter().sum::<f32>() - 1.).abs() < 1e-6);
    }
}
