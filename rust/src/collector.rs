//! Auto-reset rollout collection with raw episodic returns.
use crate::{
    env::{ActionSpace, Env, ObsBatch, ObsSpec, Rng},
    vec_env::{ActionBatch, Buffers, StepBatch, VecEnv},
};

pub enum Envs<'a> {
    Single(&'a mut dyn Env),
    Batch(&'a mut VecEnv, bool),
}
impl Envs<'_> {
    pub fn obs_spec(&self) -> ObsSpec {
        match self {
            Self::Single(e) => e.obs_spec(),
            Self::Batch(e, _) => e.obs_spec(),
        }
    }
    pub fn action_space(&self) -> ActionSpace {
        match self {
            Self::Single(e) => e.action_space(),
            Self::Batch(e, _) => e.action_space().clone(),
        }
    }
    pub(crate) fn shape(&self) -> (usize, usize, usize) {
        let n = match self {
            Self::Single(_) => 1,
            Self::Batch(e, _) => e.num_envs(),
        };
        (self.obs_spec().actor_dim, self.bounds().len(), n)
    }
    pub(crate) fn bounds(&self) -> Vec<f32> {
        self.action_space().bounds()
    }
    pub(crate) fn single(&self) -> bool {
        matches!(self, Self::Single(_))
    }
}

pub(crate) fn complete_batches(total_steps: usize, batch: usize) -> usize {
    assert!(
        batch > 0 && total_steps > 0 && total_steps.is_multiple_of(batch),
        "total_steps must be positive and divisible by the collection batch size ({batch})"
    );
    total_steps / batch
}

/// Track raw returns before normalization or timeout bootstrapping.
pub struct Collector<'a> {
    envs: Envs<'a>,
    scalar: Option<(ActionSpace, Buffers)>,
    returns: Vec<f32>,
    recent: Vec<f32>,
    completed_sum: f64,
    completed_count: usize,
}
impl<'a> Collector<'a> {
    pub fn start(mut envs: Envs<'a>, rng: &mut Rng) -> Self {
        let (scalar, n) = match &mut envs {
            Envs::Single(e) => {
                let mut buf = Buffers::new(e.obs_spec(), 1);
                buf.single(*e, None, rng);
                (Some((e.action_space(), buf)), 1)
            }
            Envs::Batch(e, _) => {
                e.reset_all(rng);
                (None, e.num_envs())
            }
        };
        Self {
            envs,
            scalar,
            returns: vec![0.; n],
            recent: Vec::with_capacity(21),
            completed_sum: 0.,
            completed_count: 0,
        }
    }
    pub fn obs(&self) -> ObsBatch<'_> {
        match &self.envs {
            Envs::Single(_) => self.scalar.as_ref().unwrap().1.view().obs,
            Envs::Batch(e, _) => e.obs(),
        }
    }
    /// Mean across the full run, as used by TQC.
    pub fn overall_average(&self) -> f32 {
        (self.completed_sum / self.completed_count.max(1) as f64) as f32
    }
    pub fn average(&self) -> f32 {
        if self.recent.is_empty() {
            return 0.;
        }
        self.recent.iter().sum::<f32>() / self.recent.len() as f32
    }
    pub fn step(&mut self, actions: ActionBatch<'_>, rng: &mut Rng) -> StepBatch<'_> {
        let step = match &mut self.envs {
            Envs::Single(e) => {
                let (space, buf) = self.scalar.as_mut().unwrap();
                actions.validate(space, 1);
                let ad = match space {
                    ActionSpace::Continuous { bounds } => bounds.len(),
                    ActionSpace::Discrete { .. } => 1,
                };
                buf.single(*e, Some(actions.lane(0, ad)), rng);
                buf.view()
            }
            Envs::Batch(e, parallel) => e.step_batch(actions, rng, *parallel),
        };
        for (i, ret) in self.returns.iter_mut().enumerate() {
            *ret += step.rewards[i];
            if step.termination(i).is_done() {
                self.completed_sum += f64::from(*ret);
                self.completed_count += 1;
                self.recent.push(*ret);
                if self.recent.len() > 20 {
                    self.recent.remove(0);
                }
                *ret = 0.;
            }
        }
        step
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vec_env::tests::Asymmetric;

    #[test]
    fn single_vs_batch_one_lane_parity_on_termination_and_truncation() {
        let mut env = Asymmetric::default();
        let mut vec = VecEnv::new(vec![Box::<Asymmetric>::default()]);
        let (mut ra, mut rb) = (Rng::new(3), Rng::new(3));
        let mut a = Collector::start(Envs::Single(&mut env), &mut ra);
        let mut b = Collector::start(Envs::Batch(&mut vec, false), &mut rb);
        assert_eq!(a.obs(), b.obs());
        let (mut left, mut right) = (
            crate::replay::ReplayBuffer::new(1, 1, 1),
            crate::replay::ReplayBuffer::new(1, 1, 1),
        );
        for i in 1..=4 {
            let prev = a.obs().actor.to_vec();
            let actions = ActionBatch::Continuous(&[0.5]);
            let x = a.step(actions, &mut ra);
            let y = b.step(actions, &mut rb);
            assert_eq!(x, y);
            assert_eq!(x.terminated, [i == 2]);
            assert_eq!(x.truncated, [i == 4]);
            let last = (i % 2 == 0).then_some(i as f32 + 0.5);
            assert_eq!(x.final_obs[0], last.map(|v| vec![v]));
            assert_eq!(x.final_critic_obs.unwrap()[0], last.map(|v| vec![-v]));
            if last.is_some() {
                assert_eq!(x.obs.actor, [0.]);
                assert_eq!(x.obs.critic.unwrap(), [42.]);
            }
            left.push_vector(&prev, &[0.5], &x);
            right.push_vector(&prev, &[0.5], &y);
            let l = left.sample(1, &mut ra);
            let r = right.sample(1, &mut rb);
            assert_eq!(l.done, r.done);
            assert_eq!(l.done, [f32::from(i == 2)]);
            assert_eq!(l.next_obs, r.next_obs);
            assert_eq!(l.next_obs, [i as f32 + 0.5]);
            assert_eq!(a.average(), b.average());
        }
        assert_eq!(a.average(), 6.);
    }
    #[test]
    fn complete_batches_counts_whole_batches() {
        assert_eq!(complete_batches(16, 4), 4);
    }
    #[test]
    #[should_panic(expected = "total_steps must be positive")]
    fn complete_batches_rejects_zero_batch() {
        complete_batches(16, 0);
    }
    #[test]
    #[should_panic(expected = "total_steps must be positive")]
    fn complete_batches_rejects_zero_steps() {
        complete_batches(0, 4);
    }
    #[test]
    #[should_panic(expected = "total_steps must be positive")]
    fn complete_batches_rejects_indivisible() {
        complete_batches(15, 4);
    }
}
