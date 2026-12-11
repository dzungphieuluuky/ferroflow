//! Vectorized environments: N independent envs stepped as one batch.
//! Stepping is sequential inside the batch for now, so throughput matches
//! N single steps. The batch interface is the prerequisite for batched
//! policy inference and for GPU backends, which only win at large batch
//! (see the GPU backend spike in rust/README.md).
//! Done handling follows the Gymnasium convention: the terminal reward is
//! kept, and the returned obs for that slot is the first obs of the
//! auto-reset next episode.

use crate::env::{Env, Rng};
use std::time::Instant;

pub struct VecEnv {
    envs: Vec<Box<dyn Env>>,
}

impl VecEnv {
    pub fn new(envs: Vec<Box<dyn Env>>) -> Self {
        assert!(!envs.is_empty(), "VecEnv needs at least one env");
        let od = envs[0].obs_dim();
        let ad = envs[0].act_dim();
        let ab = envs[0].act_bound();
        for e in envs.iter().skip(1) {
            assert_eq!(e.obs_dim(), od, "VecEnv obs dims must match");
            assert_eq!(e.act_dim(), ad, "VecEnv act dims must match");
            assert_eq!(e.act_bound(), ab, "VecEnv act bounds must match");
        }
        VecEnv { envs }
    }
    pub fn num_envs(&self) -> usize {
        self.envs.len()
    }
    pub fn obs_dim(&self) -> usize {
        self.envs[0].obs_dim()
    }
    pub fn act_dim(&self) -> usize {
        self.envs[0].act_dim()
    }
    pub fn act_bound(&self) -> Vec<f32> {
        self.envs[0].act_bound()
    }
    pub fn reset_all(&mut self, rng: &mut Rng) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.num_envs() * self.obs_dim());
        for e in self.envs.iter_mut() {
            out.extend_from_slice(&e.reset(rng));
        }
        out
    }
    // One batched step. actions is flat num_envs by act_dim, row-major.
    // Returns flat next obs, rewards, and dones as 0.0 or 1.0 per env.
    pub fn step_batch(&mut self, actions: &[f32], rng: &mut Rng) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let n = self.num_envs();
        let od = self.obs_dim();
        let ad = self.act_dim();
        assert_eq!(actions.len(), n * ad, "VecEnv action batch size mismatch");
        let mut next_obs = vec![0.0f32; n * od];
        let mut rewards = vec![0.0f32; n];
        let mut dones = vec![0.0f32; n];
        for i in 0..n {
            let a = &actions[i * ad..(i + 1) * ad];
            let (mut obs, rew, done) = self.envs[i].step(a);
            rewards[i] = rew;
            dones[i] = if done { 1.0 } else { 0.0 };
            if done {
                obs = self.envs[i].reset(rng);
            }
            next_obs[i * od..(i + 1) * od].copy_from_slice(&obs);
        }
        (next_obs, rewards, dones)
    }
    // Parallel batched step: envs split into chunks, one scoped thread per chunk.
    // Chunk RNG seeds are drawn sequentially from rng before spawning, so results
    // are deterministic for a given rng state.
    pub fn step_batch_par(&mut self, actions: &[f32], rng: &mut Rng) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let n = self.num_envs();
        let od = self.obs_dim();
        let ad = self.act_dim();
        assert_eq!(actions.len(), n * ad, "VecEnv action batch size mismatch");
        let threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1).min(n);
        let chunk = n.div_ceil(threads);
        let n_chunks = n.div_ceil(chunk);
        let mut seeds = Vec::with_capacity(n_chunks);
        for _ in 0..n_chunks {
            seeds.push(rng.next_u64());
        }
        let results: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = std::thread::scope(|s| {
            let mut handles = Vec::new();
            for (ci, (ech, ach)) in self.envs.chunks_mut(chunk).zip(actions.chunks(chunk * ad)).enumerate() {
                let seed = seeds[ci];
                handles.push(s.spawn(move || {
                    let mut crng = Rng::new(seed);
                    let m = ech.len();
                    let mut next_obs = vec![0.0f32; m * od];
                    let mut rewards = vec![0.0f32; m];
                    let mut dones = vec![0.0f32; m];
                    for (i, e) in ech.iter_mut().enumerate() {
                        let a = &ach[i * ad..(i + 1) * ad];
                        let (mut o, r, d) = e.step(a);
                        rewards[i] = r;
                        dones[i] = if d { 1.0 } else { 0.0 };
                        if d {
                            o = e.reset(&mut crng);
                        }
                        next_obs[i * od..(i + 1) * od].copy_from_slice(&o);
                    }
                    (next_obs, rewards, dones)
                }));
            }
            handles.into_iter().map(|h| h.join().expect("vec env worker panicked")).collect()
        });
        let mut next_obs = Vec::with_capacity(n * od);
        let mut rewards = Vec::with_capacity(n);
        let mut dones = Vec::with_capacity(n);
        for (o, r, d) in results.into_iter() {
            next_obs.extend_from_slice(&o);
            rewards.extend_from_slice(&r);
            dones.extend_from_slice(&d);
        }
        (next_obs, rewards, dones)
    }
}

pub fn bench_batch(envs: Vec<Box<dyn Env>>, batch_steps: usize, seed: u64) -> (f64, f64) {
    let mut ve = VecEnv::new(envs);
    let mut rng = Rng::new(seed);
    let mut _obs = ve.reset_all(&mut rng);
    let zero = vec![0.0f32; ve.num_envs() * ve.act_dim()];
    let t0 = Instant::now();
    let mut sink = 0.0f32;
    for _ in 0..batch_steps {
        let (next, _, _) = ve.step_batch(&zero, &mut rng);
        _obs = next;
        sink += _obs[0];
    }
    let _ = std::hint::black_box(sink);
    let elapsed = t0.elapsed().as_secs_f64();
    let env_steps = (batch_steps * ve.num_envs()) as f64;
    (env_steps / elapsed, elapsed / batch_steps as f64 * 1000.0)
}
pub fn bench_batch_par(envs: Vec<Box<dyn Env>>, batch_steps: usize, seed: u64) -> (f64, f64) {
    let mut ve = VecEnv::new(envs);
    let mut rng = Rng::new(seed);
    let mut _obs = ve.reset_all(&mut rng);
    let zero = vec![0.0f32; ve.num_envs() * ve.act_dim()];
    let t0 = Instant::now();
    let mut sink = 0.0f32;
    for _ in 0..batch_steps {
        let (next, _, _) = ve.step_batch_par(&zero, &mut rng);
        _obs = next;
        sink += _obs[0];
    }
    let _ = std::hint::black_box(sink);
    let elapsed = t0.elapsed().as_secs_f64();
    let env_steps = (batch_steps * ve.num_envs()) as f64;
    (env_steps / elapsed, elapsed / batch_steps as f64 * 1000.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::Pendulum;

    fn pendulums(n: usize, max_steps: u32) -> Vec<Box<dyn Env>> {
        (0..n).map(|_| Box::new(Pendulum::new(max_steps)) as Box<dyn Env>).collect()
    }

    #[test]
    fn reset_and_step_shapes() {
        let mut ve = VecEnv::new(pendulums(4, 200));
        assert_eq!(ve.num_envs(), 4);
        assert_eq!(ve.obs_dim(), 2);
        assert_eq!(ve.act_dim(), 1);
        let mut rng = Rng::new(7);
        let obs = ve.reset_all(&mut rng);
        assert_eq!(obs.len(), 8);
        let actions = vec![0.0f32; 4];
        let (next, rew, dones) = ve.step_batch(&actions, &mut rng);
        assert_eq!(next.len(), 8);
        assert_eq!(rew.len(), 4);
        assert_eq!(dones.len(), 4);
        for d in dones.iter() {
            assert!(*d == 0.0 || *d == 1.0);
        }
    }

    #[test]
    fn deterministic_given_seed() {
        let mut a = VecEnv::new(pendulums(3, 200));
        let mut b = VecEnv::new(pendulums(3, 200));
        let mut ra = Rng::new(11);
        let mut rb = Rng::new(11);
        assert_eq!(a.reset_all(&mut ra), b.reset_all(&mut rb));
        let actions = vec![0.5f32, -0.5, 0.25];
        let (oa, wa, da) = a.step_batch(&actions, &mut ra);
        let (ob, wb, db) = b.step_batch(&actions, &mut rb);
        assert_eq!(oa, ob);
        assert_eq!(wa, wb);
        assert_eq!(da, db);
    }

    #[test]
    fn done_autoresets() {
        let mut ve = VecEnv::new(pendulums(2, 2));
        let mut rng = Rng::new(3);
        let _ = ve.reset_all(&mut rng);
        let actions = vec![0.0f32; 2];
        let _ = ve.step_batch(&actions, &mut rng);
        let (obs, _rew, dones) = ve.step_batch(&actions, &mut rng);
        assert_eq!(obs.len(), 4);
        assert_eq!(dones, vec![1.0f32, 1.0]);
        let (obs2, _r2, dones2) = ve.step_batch(&actions, &mut rng);
        assert_eq!(obs2.len(), 4);
        assert_eq!(dones2, vec![0.0f32, 0.0]);
    }

    #[test]
    fn step_batch_par_shapes_and_deterministic() {
        let mut a = VecEnv::new(pendulums(4, 200));
        let mut b = VecEnv::new(pendulums(4, 200));
        let mut ra = Rng::new(21);
        let mut rb = Rng::new(21);
        assert_eq!(a.reset_all(&mut ra), b.reset_all(&mut rb));
        let actions = vec![0.1f32, -0.2, 0.3, -0.4];
        let (oa, wa, da) = a.step_batch_par(&actions, &mut ra);
        let (ob, wb, db) = b.step_batch_par(&actions, &mut rb);
        assert_eq!(oa.len(), 8);
        assert_eq!(wa.len(), 4);
        assert_eq!(da.len(), 4);
        assert_eq!(oa, ob);
        assert_eq!(wa, wb);
        assert_eq!(da, db);
    }
    #[test]
    fn bench_batch_runs() {
        let (sps, ms) = bench_batch(pendulums(4, 200), 20, 5);
        assert!(sps > 0.0);
        assert!(ms > 0.0);
    }
}
