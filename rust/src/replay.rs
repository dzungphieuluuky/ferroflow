//! Flat ring-buffer ReplayBuffer for off-policy algorithms (DQN, TD3, SAC).
//! Std-only, deterministic sampling via `crate::env::Rng`.

use crate::env::Rng;

pub struct ReplayBatch {
    pub obs: Vec<f32>,
    pub next_obs: Vec<f32>,
    pub act: Vec<f32>,
    /// Pre-packed `[obs | act]` rows for zero-copy Q-network input.
    pub sa: Vec<f32>,
    pub rew: Vec<f32>,
    pub done: Vec<f32>,
}

pub struct ReplayBuffer {
    cap: usize,
    obs_dim: usize,
    act_dim: usize,
    obs: Vec<f32>,
    next_obs: Vec<f32>,
    act: Vec<f32>,
    rew: Vec<f32>,
    done: Vec<f32>,
    pos: usize,
    size: usize,
}

impl ReplayBatch {
    pub fn with_capacity(batch_size: usize, obs_dim: usize, act_dim: usize) -> Self {
        Self {
            obs: vec![0.0; batch_size * obs_dim],
            next_obs: vec![0.0; batch_size * obs_dim],
            act: vec![0.0; batch_size * act_dim],
            sa: vec![0.0; batch_size * (obs_dim + act_dim)],
            rew: vec![0.0; batch_size],
            done: vec![0.0; batch_size],
        }
    }
}

impl ReplayBuffer {
    pub fn new(cap: usize, obs_dim: usize, act_dim: usize) -> Self {
        assert!(cap > 0);
        ReplayBuffer {
            cap,
            obs_dim,
            act_dim,
            obs: vec![0.0; cap * obs_dim],
            next_obs: vec![0.0; cap * obs_dim],
            act: vec![0.0; cap * act_dim],
            rew: vec![0.0; cap],
            done: vec![0.0; cap],
            pos: 0,
            size: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.size
    }

    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    pub fn push(&mut self, obs: &[f32], act: &[f32], rew: f32, next_obs: &[f32], done: bool) {
        let p = self.pos;
        self.obs[p * self.obs_dim..(p + 1) * self.obs_dim].copy_from_slice(obs);
        self.next_obs[p * self.obs_dim..(p + 1) * self.obs_dim].copy_from_slice(next_obs);
        self.act[p * self.act_dim..(p + 1) * self.act_dim].copy_from_slice(act);
        self.rew[p] = rew;
        self.done[p] = if done { 1.0 } else { 0.0 };
        self.pos = (p + 1) % self.cap;
        if self.size < self.cap {
            self.size += 1;
        }
    }

    /// VecEnv auto-resets before returning. Bootstrap timeouts from the final
    /// observation, while the collector continues from the reset observation.
    pub fn push_vector(
        &mut self,
        obs: &[f32],
        actions: &[f32],
        step: &crate::vec_env::StepBatch<'_>,
    ) {
        let (od, ad) = (self.obs_dim, self.act_dim);
        assert_eq!(obs.len(), step.obs.batch_size * od);
        assert_eq!(actions.len(), step.obs.batch_size * ad);
        for e in 0..step.obs.batch_size {
            self.push(
                &obs[e * od..(e + 1) * od],
                &actions[e * ad..(e + 1) * ad],
                step.rewards[e],
                step.final_obs[e]
                    .as_deref()
                    .unwrap_or(&step.obs.actor[e * od..(e + 1) * od]),
                step.terminated[e],
            );
        }
    }

    pub fn sample(&self, batch_size: usize, rng: &mut Rng) -> ReplayBatch {
        let mut out = ReplayBatch::with_capacity(batch_size, self.obs_dim, self.act_dim);
        self.sample_into(batch_size, rng, &mut out);
        out
    }

    /// Zero-allocation sampling into a preallocated `ReplayBatch`.
    pub fn sample_into(&self, batch_size: usize, rng: &mut Rng, out: &mut ReplayBatch) {
        assert!(self.size > 0, "cannot sample from empty replay buffer");
        let od = self.obs_dim;
        let ad = self.act_dim;
        let sad = od + ad;
        debug_assert_eq!(out.obs.len(), batch_size * od);
        debug_assert_eq!(out.next_obs.len(), batch_size * od);
        debug_assert_eq!(out.act.len(), batch_size * ad);
        debug_assert_eq!(out.sa.len(), batch_size * sad);
        debug_assert_eq!(out.rew.len(), batch_size);
        debug_assert_eq!(out.done.len(), batch_size);
        for k in 0..batch_size {
            let idx = (rng.next_u64() as usize) % self.size;
            let obs_src = &self.obs[idx * od..(idx + 1) * od];
            let act_src = &self.act[idx * ad..(idx + 1) * ad];
            out.obs[k * od..(k + 1) * od].copy_from_slice(obs_src);
            out.next_obs[k * od..(k + 1) * od]
                .copy_from_slice(&self.next_obs[idx * od..(idx + 1) * od]);
            out.act[k * ad..(k + 1) * ad].copy_from_slice(act_src);
            let sa_base = k * sad;
            out.sa[sa_base..sa_base + od].copy_from_slice(obs_src);
            out.sa[sa_base + od..sa_base + sad].copy_from_slice(act_src);
            out.rew[k] = self.rew[idx];
            out.done[k] = self.done[idx];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn timeout_uses_final_state_and_keeps_bootstrap() {
        let mut replay = ReplayBuffer::new(3, 2, 1);
        replay.push_vector(
            &[0.; 6],
            &[1.; 3],
            &crate::vec_env::StepBatch {
                obs: crate::env::ObsBatch {
                    actor: &[0., 0., 3., 4., 5., 6.],
                    critic: None,
                    batch_size: 3,
                },
                rewards: &[0.; 3],
                terminated: &[true, false, false],
                truncated: &[false, false, true],
                final_obs: &[Some(vec![1., 2.]), None, Some(vec![7., 8.])],
                final_critic_obs: None,
            },
        );
        assert_eq!(replay.next_obs, [1., 2., 3., 4., 7., 8.]);
        assert_eq!(replay.done, [1., 0., 0.]);
    }
}
