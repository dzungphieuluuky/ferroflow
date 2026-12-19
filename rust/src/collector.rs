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
                if let Some((rb, obs)) = replay {
                    rb.push(obs, actions, r, &last, terminated);
                }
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
