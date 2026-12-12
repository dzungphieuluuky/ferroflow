//! Flat ring-buffer ReplayBuffer for off-policy algorithms (DQN, TD3, SAC).
//! Std-only, deterministic sampling via `crate::env::Rng`.

use crate::env::Rng;

pub struct ReplayBatch {
    pub obs: Vec<f32>,
    pub next_obs: Vec<f32>,
    pub act: Vec<f32>,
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

    pub fn sample(&self, batch_size: usize, rng: &mut Rng) -> ReplayBatch {
        assert!(self.size > 0, "cannot sample from empty replay buffer");
        let od = self.obs_dim;
        let ad = self.act_dim;
        let mut obs = vec![0.0f32; batch_size * od];
        let mut next_obs = vec![0.0f32; batch_size * od];
        let mut act = vec![0.0f32; batch_size * ad];
        let mut rew = vec![0.0f32; batch_size];
        let mut done = vec![0.0f32; batch_size];
        for k in 0..batch_size {
            let idx = (rng.next_u64() as usize) % self.size;
            obs[k * od..(k + 1) * od].copy_from_slice(&self.obs[idx * od..(idx + 1) * od]);
            next_obs[k * od..(k + 1) * od]
                .copy_from_slice(&self.next_obs[idx * od..(idx + 1) * od]);
            act[k * ad..(k + 1) * ad].copy_from_slice(&self.act[idx * ad..(idx + 1) * ad]);
            rew[k] = self.rew[idx];
            done[k] = self.done[idx];
        }
        ReplayBatch {
            obs,
            next_obs,
            act,
            rew,
            done,
        }
    }
}
