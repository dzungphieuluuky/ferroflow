//! Keep scalar Env reset semantics and VecEnv auto-reset behind one rollout loop.
use crate::{
    env::{Env, Rng},
    replay::ReplayBuffer,
    vec_env::VecEnv,
};

pub(crate) enum Envs<'a> {
    Single(&'a mut dyn Env),
    Batch(&'a mut VecEnv, bool),
}
impl Envs<'_> {
    pub fn shape(&self) -> (usize, usize, usize) {
        match self {
            Self::Single(e) => (e.obs_dim(), e.act_dim(), 1),
            Self::Batch(e, _) => (e.obs_dim(), e.act_dim(), e.num_envs()),
        }
    }
    pub fn critic_obs_dim(&self) -> usize {
        match self {
            Self::Single(e) => e.critic_obs_dim(),
            Self::Batch(e, _) => e.critic_obs_dim(),
        }
    }
    pub fn bounds(&self) -> Vec<f32> {
        match self {
            Self::Single(e) => e.act_bound(),
            Self::Batch(e, _) => e.act_bound(),
        }
    }
    pub fn single(&self) -> bool {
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
pub(crate) struct Collector<'a> {
    envs: Envs<'a>,
    returns: Vec<f32>,
    recent: Vec<f32>,
    pub rewards: Vec<f32>,
    pub dones: Vec<f32>,
    pub timeouts: Vec<(usize, Vec<f32>)>,
    pub critic_obs: Option<Vec<f32>>,
    pub critic_timeouts: Vec<(usize, Vec<f32>)>,
}
impl<'a> Collector<'a> {
    pub fn start(mut envs: Envs<'a>, rng: &mut Rng) -> (Self, Vec<f32>) {
        let (n, obs, critic_obs) = match &mut envs {
            Envs::Single(e) => {
                let o = e.reset(rng);
                (1, o, e.critic_obs())
            }
            Envs::Batch(e, _) => {
                let (o, co) = e.reset_all_with_critic(rng);
                (e.num_envs(), o, co)
            }
        };
        (
            Self {
                envs,
                returns: vec![0.; n],
                recent: Vec::with_capacity(21),
                rewards: vec![0.; n],
                dones: vec![0.; n],
                timeouts: Vec::new(),
                critic_obs,
                critic_timeouts: Vec::new(),
            },
            obs,
        )
    }
    pub fn average(&self) -> f32 {
        if self.recent.is_empty() {
            return 0.;
        }
        self.recent.iter().sum::<f32>() / self.recent.len() as f32
    }
    pub fn pingpong_split(&mut self) -> Option<usize> {
        match &mut self.envs {
            Envs::Batch(env, true) => env.pingpong_split(),
            _ => None,
        }
    }
    pub fn begin_step_half_b(&mut self, actions_b: &[f32], rng: &mut Rng) {
        match &mut self.envs {
            Envs::Batch(env, true) => env.begin_step_half_b(actions_b, rng),
            _ => panic!("begin_step_half_b requires parallel VecEnv"),
        }
    }
    pub fn finish_step_pingpong(&mut self, actions_a: &[f32], rng: &mut Rng) -> Vec<f32> {
        let next = match &mut self.envs {
            Envs::Batch(env, true) => {
                let ((next, rewards, dones, timeouts), next_crit, trunc_crit) =
                    env.step_half_a_and_finish_b(actions_a, rng);
                self.rewards = rewards;
                self.dones = dones;
                self.timeouts = timeouts;
                self.critic_obs = next_crit;
                self.critic_timeouts = trunc_crit;
                next
            }
            _ => panic!("finish_step_pingpong requires parallel VecEnv"),
        };
        for (i, ret) in self.returns.iter_mut().enumerate() {
            *ret += self.rewards[i];
            if self.dones[i] == 1. {
                self.recent.push(*ret);
                if self.recent.len() > 20 {
                    self.recent.remove(0);
                }
                *ret = 0.;
            }
        }
        next
    }
    pub fn step(
        &mut self,
        actions: &[f32],
        rng: &mut Rng,
        replay: Option<(&mut ReplayBuffer, &[f32])>,
    ) -> Vec<f32> {
        let next = match &mut self.envs {
            Envs::Single(env) => {
                let (last, r, terminated, truncated) = env.step_ex(actions);
                self.rewards[0] = r;
                self.dones[0] = if terminated || truncated { 1. } else { 0. };
                self.timeouts.clear();
                self.critic_timeouts.clear();
                let next_o = if terminated || truncated {
                    if truncated && !terminated {
                        if let Some(co) = env.critic_obs() {
                            self.critic_timeouts.push((0, co));
                        }
                        self.timeouts.push((0, last));
                    }
                    env.reset(rng)
                } else {
                    last
                };
                if let Some((rb, obs)) = replay {
                    // Match VecEnv auto-reset. Only timeouts bootstrap from the final state.
                    let next = self.timeouts.first().map_or(&next_o, |(_, last)| last);
                    rb.push(obs, actions, r, next, terminated);
                }
                self.critic_obs = env.critic_obs();
                next_o
            }
            Envs::Batch(env, parallel) => {
                let ((next, rewards, dones, timeouts), next_crit, trunc_crit) =
                    env.step_batch_with_critic(actions, rng, *parallel);
                if let Some((rb, obs)) = replay {
                    rb.push_vector(obs, actions, &rewards, &next, &dones, &timeouts);
                }
                self.rewards = rewards;
                self.dones = dones;
                self.timeouts = timeouts;
                self.critic_obs = next_crit;
                self.critic_timeouts = trunc_crit;
                next
            }
        };
        for (i, ret) in self.returns.iter_mut().enumerate() {
            *ret += self.rewards[i];
            if self.dones[i] == 1. {
                self.recent.push(*ret);
                if self.recent.len() > 20 {
                    self.recent.remove(0);
                }
                *ret = 0.;
            }
        }
        next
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
        let (mut a, mut x) = Collector::start(Envs::Single(&mut env), &mut ra);
        let (mut b, mut y) = Collector::start(Envs::Batch(&mut vec, false), &mut rb);
        let (mut left, mut right) = (ReplayBuffer::new(1, 1, 1), ReplayBuffer::new(1, 1, 1));
        for step in 1..=4 {
            x = a.step(&[0.5], &mut ra, Some((&mut left, &x)));
            y = b.step(&[0.5], &mut rb, Some((&mut right, &y)));
            assert_eq!(x, y);
            assert_eq!(a.rewards, b.rewards);
            assert_eq!(a.dones, b.dones);
            assert_eq!(a.timeouts, b.timeouts);
            assert_eq!(a.critic_obs, b.critic_obs);
            assert_eq!(a.critic_timeouts, b.critic_timeouts);
            assert_eq!(a.average(), b.average());
            let l = left.sample(1, &mut ra);
            let r = right.sample(1, &mut rb);
            assert_eq!(l.obs, r.obs);
            assert_eq!(l.act, r.act);
            assert_eq!(l.rew, r.rew);
            assert_eq!(l.done, r.done);
            assert_eq!(l.done, [if step == 2 { 1. } else { 0. }]);
            assert_eq!(l.next_obs, r.next_obs);
            if step == 4 {
                assert_eq!(l.next_obs, [4.5]);
                assert_eq!(a.critic_timeouts, [(0, vec![4.5, 4.])]);
                assert_eq!(a.average(), 6.);
            }
        }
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
