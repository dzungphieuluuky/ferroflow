//! Vectorized environments: N independent envs stepped as one batch.
//! Sequential stepping (`step_batch`) runs inline with zero thread overhead.
//! Parallel stepping (`step_batch_par`) lazily promotes envs into a persistent
//! std-only worker thread pool, eliminating per-step thread spawn overhead.
//! Done handling follows the Gymnasium convention: the terminal reward is
//! kept, and the returned obs for that slot is the first obs of the
//! auto-reset next episode.

use crate::env::{Env, Rng};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::JoinHandle;
use std::time::Instant;

pub type StepBatchEx = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<(usize, Vec<f32>)>);
pub type StepBatchCritic = (StepBatchEx, Option<Vec<f32>>, Vec<(usize, Vec<f32>)>);

enum WorkerCmd {
    Reset { seed: u64 },
    Step { actions: Vec<f32>, seed: u64 },
    Shutdown,
}

enum WorkerResp {
    Reset(Vec<f32>, Option<Vec<f32>>),
    Step(StepBatchCritic),
    Envs(Vec<Box<dyn Env>>),
}

struct WorkerHandle {
    tx: Sender<WorkerCmd>,
    rx: Receiver<WorkerResp>,
    join: Option<JoinHandle<()>>,
    chunk_len: usize,
}

struct VecEnvPool {
    workers: Vec<WorkerHandle>,
}

impl VecEnvPool {
    fn new(
        mut envs: Vec<Box<dyn Env>>,
        od: usize,
        cod: usize,
        ad: usize,
        n_threads: usize,
    ) -> Self {
        let n = envs.len();
        let chunk = n.div_ceil(n_threads);
        let mut workers = Vec::new();
        while !envs.is_empty() {
            let take = chunk.min(envs.len());
            let mut my_envs: Vec<Box<dyn Env>> = envs.drain(..take).collect();
            let chunk_len = my_envs.len();
            let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
            let (resp_tx, resp_rx) = mpsc::channel::<WorkerResp>();
            let join = std::thread::spawn(move || {
                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        WorkerCmd::Reset { seed } => {
                            let mut crng = Rng::new(seed);
                            let mut out = Vec::with_capacity(my_envs.len() * od);
                            let mut crit: Option<Vec<f32>> = None;
                            for e in my_envs.iter_mut() {
                                out.extend_from_slice(&e.reset(&mut crng));
                                if let Some(co) = e.critic_obs() {
                                    crit.get_or_insert_with(|| Vec::with_capacity(chunk_len * cod))
                                        .extend_from_slice(&co);
                                }
                            }
                            if resp_tx.send(WorkerResp::Reset(out, crit)).is_err() {
                                break;
                            }
                        }
                        WorkerCmd::Step { actions, seed } => {
                            let mut crng = Rng::new(seed);
                            let res = step_envs_with_critic(
                                &mut my_envs,
                                &actions,
                                &mut crng,
                                od,
                                cod,
                                ad,
                            );
                            if resp_tx.send(WorkerResp::Step(res)).is_err() {
                                break;
                            }
                        }
                        WorkerCmd::Shutdown => {
                            let _ = resp_tx.send(WorkerResp::Envs(my_envs));
                            break;
                        }
                    }
                }
            });
            workers.push(WorkerHandle {
                tx: cmd_tx,
                rx: resp_rx,
                join: Some(join),
                chunk_len,
            });
        }
        VecEnvPool { workers }
    }

    fn reset_all(
        &mut self,
        rng: &mut Rng,
        n: usize,
        od: usize,
        cod: usize,
    ) -> (Vec<f32>, Option<Vec<f32>>) {
        for w in self.workers.iter() {
            let seed = rng.next_u64();
            w.tx.send(WorkerCmd::Reset { seed })
                .expect("vec env worker dead");
        }
        let mut out = Vec::with_capacity(n * od);
        let mut crit: Option<Vec<f32>> = None;
        for w in self.workers.iter() {
            match w.rx.recv().expect("vec env worker panicked") {
                WorkerResp::Reset(obs, co) => {
                    out.extend_from_slice(&obs);
                    if let Some(c) = co {
                        crit.get_or_insert_with(|| Vec::with_capacity(n * cod))
                            .extend_from_slice(&c);
                    }
                }
                _ => panic!("unexpected worker response to Reset"),
            }
        }
        (out, crit)
    }

    fn step_batch(
        &mut self,
        actions: &[f32],
        rng: &mut Rng,
        n: usize,
        od: usize,
        cod: usize,
        ad: usize,
    ) -> StepBatchCritic {
        let mut offset = 0usize;
        for w in self.workers.iter() {
            let seed = rng.next_u64();
            let end = offset + w.chunk_len * ad;
            let chunk_act = actions[offset..end].to_vec();
            offset = end;
            w.tx.send(WorkerCmd::Step {
                actions: chunk_act,
                seed,
            })
            .expect("vec env worker dead");
        }
        let mut next_obs = Vec::with_capacity(n * od);
        let mut rewards = Vec::with_capacity(n);
        let mut dones = Vec::with_capacity(n);
        let mut trunc_obs: Vec<(usize, Vec<f32>)> = Vec::new();
        let mut next_crit: Option<Vec<f32>> = None;
        let mut trunc_crit: Vec<(usize, Vec<f32>)> = Vec::new();
        let mut base_env = 0usize;
        for w in self.workers.iter() {
            match w.rx.recv().expect("vec env worker panicked") {
                WorkerResp::Step(((o, r, d, t), co, ct)) => {
                    next_obs.extend_from_slice(&o);
                    rewards.extend_from_slice(&r);
                    dones.extend_from_slice(&d);
                    for (local_i, fobs) in t {
                        trunc_obs.push((base_env + local_i, fobs));
                    }
                    if let Some(c) = co {
                        next_crit
                            .get_or_insert_with(|| Vec::with_capacity(n * cod))
                            .extend_from_slice(&c);
                    }
                    for (local_i, fc) in ct {
                        trunc_crit.push((base_env + local_i, fc));
                    }
                    base_env += w.chunk_len;
                }
                _ => panic!("unexpected worker response to Step"),
            }
        }
        ((next_obs, rewards, dones, trunc_obs), next_crit, trunc_crit)
    }

    fn into_envs(mut self) -> Vec<Box<dyn Env>> {
        for w in self.workers.iter() {
            let _ = w.tx.send(WorkerCmd::Shutdown);
        }
        let mut envs = Vec::new();
        for w in self.workers.iter_mut() {
            if let Ok(WorkerResp::Envs(mut chunk)) = w.rx.recv() {
                envs.append(&mut chunk);
            }
            if let Some(j) = w.join.take() {
                let _ = j.join();
            }
        }
        envs
    }
}

impl Drop for VecEnvPool {
    fn drop(&mut self) {
        for w in self.workers.iter() {
            let _ = w.tx.send(WorkerCmd::Shutdown);
        }
        for w in self.workers.iter_mut() {
            if let Some(j) = w.join.take() {
                let _ = j.join();
            }
        }
    }
}

enum EnvStorage {
    Inline(Vec<Box<dyn Env>>),
    Pooled(VecEnvPool),
}

pub struct VecEnv {
    storage: EnvStorage,
    n_envs: usize,
    obs_dim: usize,
    critic_obs_dim: usize,
    act_dim: usize,
    act_bound: Vec<f32>,
}

impl VecEnv {
    pub fn new(envs: Vec<Box<dyn Env>>) -> Self {
        assert!(!envs.is_empty(), "VecEnv needs at least one env");
        let od = envs[0].obs_dim();
        let cod = envs[0].critic_obs_dim();
        let ad = envs[0].act_dim();
        let ab = envs[0].act_bound();
        for e in envs.iter().skip(1) {
            assert_eq!(e.obs_dim(), od, "VecEnv obs dims must match");
            assert_eq!(e.critic_obs_dim(), cod, "VecEnv critic obs dims must match");
            assert_eq!(e.act_dim(), ad, "VecEnv act dims must match");
            assert_eq!(e.act_bound(), ab, "VecEnv act bounds must match");
        }
        let n_envs = envs.len();
        VecEnv {
            storage: EnvStorage::Inline(envs),
            n_envs,
            obs_dim: od,
            critic_obs_dim: cod,
            act_dim: ad,
            act_bound: ab,
        }
    }

    pub fn num_envs(&self) -> usize {
        self.n_envs
    }
    pub fn obs_dim(&self) -> usize {
        self.obs_dim
    }
    pub fn critic_obs_dim(&self) -> usize {
        self.critic_obs_dim
    }
    pub fn act_dim(&self) -> usize {
        self.act_dim
    }
    pub fn act_bound(&self) -> Vec<f32> {
        self.act_bound.clone()
    }

    fn ensure_inline(&mut self) -> &mut Vec<Box<dyn Env>> {
        if matches!(self.storage, EnvStorage::Pooled(_)) {
            let old = std::mem::replace(&mut self.storage, EnvStorage::Inline(Vec::new()));
            if let EnvStorage::Pooled(pool) = old {
                self.storage = EnvStorage::Inline(pool.into_envs());
            }
        }
        match &mut self.storage {
            EnvStorage::Inline(envs) => envs,
            EnvStorage::Pooled(_) => unreachable!(),
        }
    }

    fn ensure_pooled(&mut self) {
        if matches!(self.storage, EnvStorage::Inline(_)) {
            let threads = std::thread::available_parallelism()
                .map(|v| v.get())
                .unwrap_or(1)
                .min(self.n_envs);
            if threads > 1 {
                let old = std::mem::replace(&mut self.storage, EnvStorage::Inline(Vec::new()));
                if let EnvStorage::Inline(envs) = old {
                    let pool = VecEnvPool::new(
                        envs,
                        self.obs_dim,
                        self.critic_obs_dim,
                        self.act_dim,
                        threads,
                    );
                    self.storage = EnvStorage::Pooled(pool);
                }
            }
        }
    }

    pub fn reset_all(&mut self, rng: &mut Rng) -> Vec<f32> {
        self.reset_all_with_critic(rng).0
    }

    pub fn reset_all_with_critic(&mut self, rng: &mut Rng) -> (Vec<f32>, Option<Vec<f32>>) {
        match &mut self.storage {
            EnvStorage::Inline(envs) => {
                let mut out = Vec::with_capacity(self.n_envs * self.obs_dim);
                let mut crit: Option<Vec<f32>> = None;
                for e in envs.iter_mut() {
                    out.extend_from_slice(&e.reset(rng));
                    if let Some(co) = e.critic_obs() {
                        crit.get_or_insert_with(|| {
                            Vec::with_capacity(self.n_envs * self.critic_obs_dim)
                        })
                        .extend_from_slice(&co);
                    }
                }
                (out, crit)
            }
            EnvStorage::Pooled(pool) => {
                pool.reset_all(rng, self.n_envs, self.obs_dim, self.critic_obs_dim)
            }
        }
    }

    // One batched step. actions is flat num_envs by act_dim, row-major.
    // Returns flat next obs, rewards, and dones as 0.0 or 1.0 per env.
    pub fn step_batch(&mut self, actions: &[f32], rng: &mut Rng) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let (o, r, d, _) = self.step_batch_ex(actions, rng);
        (o, r, d)
    }

    // Extended sequential batched step also returning `(env_idx, final_obs)` for
    // time-limit truncated (non-terminal) episodes so PPO can bootstrap V(s_final).
    pub fn step_batch_ex(&mut self, actions: &[f32], rng: &mut Rng) -> StepBatchEx {
        self.step_batch_with_critic(actions, rng, false).0
    }

    // Parallel batched step over a persistent worker thread pool (lazily created).
    // Chunk RNG seeds are drawn sequentially from rng before dispatch, so results
    // are deterministic for a given rng state.
    pub fn step_batch_par(
        &mut self,
        actions: &[f32],
        rng: &mut Rng,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let (o, r, d, _) = self.step_batch_par_ex(actions, rng);
        (o, r, d)
    }

    pub fn step_batch_par_ex(&mut self, actions: &[f32], rng: &mut Rng) -> StepBatchEx {
        self.step_batch_with_critic(actions, rng, true).0
    }

    pub fn step_batch_with_critic(
        &mut self,
        actions: &[f32],
        rng: &mut Rng,
        parallel: bool,
    ) -> StepBatchCritic {
        let n = self.n_envs;
        let od = self.obs_dim;
        let cod = self.critic_obs_dim;
        let ad = self.act_dim;
        assert_eq!(actions.len(), n * ad, "VecEnv action batch size mismatch");
        if parallel {
            self.ensure_pooled();
            if let EnvStorage::Pooled(pool) = &mut self.storage {
                return pool.step_batch(actions, rng, n, od, cod, ad);
            }
        }
        step_envs_with_critic(self.ensure_inline(), actions, rng, od, cod, ad)
    }
}

pub fn bench_batch(envs: Vec<Box<dyn Env>>, batch_steps: usize, seed: u64) -> (f64, f64) {
    bench(envs, batch_steps, seed, false)
}

pub fn bench_batch_par(envs: Vec<Box<dyn Env>>, batch_steps: usize, seed: u64) -> (f64, f64) {
    bench(envs, batch_steps, seed, true)
}

fn step_envs_with_critic(
    envs: &mut [Box<dyn Env>],
    actions: &[f32],
    rng: &mut Rng,
    od: usize,
    cod: usize,
    ad: usize,
) -> StepBatchCritic {
    let n = envs.len();
    let mut next_obs = vec![0.0f32; n * od];
    let mut rewards = vec![0.0f32; n];
    let mut dones = vec![0.0f32; n];
    let mut trunc_obs: Vec<(usize, Vec<f32>)> = Vec::new();
    let mut next_crit: Option<Vec<f32>> = None;
    let mut trunc_crit: Vec<(usize, Vec<f32>)> = Vec::new();
    for i in 0..n {
        let a = &actions[i * ad..(i + 1) * ad];
        let (mut obs, rew, term, trunc) = envs[i].step_ex(a);
        let done = term || trunc;
        rewards[i] = rew;
        dones[i] = if done { 1.0 } else { 0.0 };
        if done {
            if trunc && !term {
                if let Some(co) = envs[i].critic_obs() {
                    trunc_crit.push((i, co));
                }
                trunc_obs.push((i, obs));
            }
            obs = envs[i].reset(rng);
        }
        next_obs[i * od..(i + 1) * od].copy_from_slice(&obs);
        if let Some(co) = envs[i].critic_obs() {
            let buf = next_crit.get_or_insert_with(|| vec![0.0f32; n * cod]);
            buf[i * cod..(i + 1) * cod].copy_from_slice(&co);
        }
    }
    ((next_obs, rewards, dones, trunc_obs), next_crit, trunc_crit)
}

fn bench(envs: Vec<Box<dyn Env>>, batch_steps: usize, seed: u64, parallel: bool) -> (f64, f64) {
    let mut ve = VecEnv::new(envs);
    let mut rng = Rng::new(seed);
    let mut _obs = ve.reset_all(&mut rng);
    let zero = vec![0.0f32; ve.num_envs() * ve.act_dim()];
    // Warm up the persistent pool before timing.
    let step = if parallel {
        let _ = ve.step_batch_par(&zero, &mut rng);
        VecEnv::step_batch_par
    } else {
        VecEnv::step_batch
    };
    let t0 = Instant::now();
    let mut sink = 0.0f32;
    for _ in 0..batch_steps {
        let (next, _, _) = step(&mut ve, &zero, &mut rng);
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
        (0..n)
            .map(|_| Box::new(Pendulum::new(max_steps)) as Box<dyn Env>)
            .collect()
    }

    #[test]
    fn reset_and_step_shapes() {
        let mut ve = VecEnv::new(pendulums(4, 200));
        assert_eq!(ve.num_envs(), 4);
        assert_eq!(ve.obs_dim(), 3);
        assert_eq!(ve.act_dim(), 1);
        let mut rng = Rng::new(7);
        let obs = ve.reset_all(&mut rng);
        assert_eq!(obs.len(), 12);
        let actions = vec![0.0f32; 4];
        let (next, rew, dones) = ve.step_batch(&actions, &mut rng);
        assert_eq!(next.len(), 12);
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
        assert_eq!(obs.len(), 6);
        assert_eq!(dones, vec![1.0f32, 1.0]);
        let (obs2, _r2, dones2) = ve.step_batch(&actions, &mut rng);
        assert_eq!(obs2.len(), 6);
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
        for _ in 0..5 {
            let (oa, wa, da) = a.step_batch_par(&actions, &mut ra);
            let (ob, wb, db) = b.step_batch_par(&actions, &mut rb);
            assert_eq!(oa.len(), 12);
            assert_eq!(wa.len(), 4);
            assert_eq!(da.len(), 4);
            assert_eq!(oa, ob);
            assert_eq!(wa, wb);
            assert_eq!(da, db);
        }
    }

    #[test]
    fn pooled_to_inline_transition_works() {
        let mut ve = VecEnv::new(pendulums(4, 200));
        let mut rng = Rng::new(9);
        let _ = ve.reset_all(&mut rng);
        let actions = vec![0.0f32; 4];
        let (o1, _, _) = ve.step_batch_par(&actions, &mut rng);
        assert_eq!(o1.len(), 12);
        let o_reset = ve.reset_all(&mut rng);
        assert_eq!(o_reset.len(), 12);
        let (o2, _, _) = ve.step_batch(&actions, &mut rng);
        assert_eq!(o2.len(), 12);
    }

    #[test]
    fn bench_batch_runs() {
        let (sps, ms) = bench_batch(pendulums(4, 200), 20, 5);
        assert!(sps > 0.0);
        assert!(ms > 0.0);
    }

    #[test]
    fn bench_batch_par_runs() {
        let (sps, ms) = bench_batch_par(pendulums(4, 200), 20, 5);
        assert!(sps > 0.0);
        assert!(ms > 0.0);
    }
}
