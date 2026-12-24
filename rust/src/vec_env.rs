//! Vectorized environments: N independent envs stepped as one batch.
//! Joined steps return reset observations and retain the final state of every ended lane.
use crate::env::{ActionRef, ActionSpace, Env, ObsBatch, ObsMut, ObsSpec, Rng, Termination};
use std::cell::UnsafeCell;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
pub enum ActionBatch<'a> {
    Continuous(&'a [f32]),
    Discrete(&'a [usize]),
}

#[derive(Debug, PartialEq)]
pub struct StepBatch<'a> {
    pub obs: ObsBatch<'a>,
    pub rewards: &'a [f32],
    pub terminated: &'a [bool],
    pub truncated: &'a [bool],
    pub final_obs: &'a [Option<Vec<f32>>],
    pub final_critic_obs: Option<&'a [Option<Vec<f32>>]>,
}
impl StepBatch<'_> {
    pub fn termination(&self, i: usize) -> Termination {
        Termination {
            terminated: self.terminated[i],
            truncated: self.truncated[i],
        }
    }
    pub(crate) fn write_dones(&self, out: &mut [f32]) {
        assert_eq!(out.len(), self.obs.batch_size);
        for (i, d) in out.iter_mut().enumerate() {
            *d = f32::from(self.termination(i).is_done());
        }
    }
}

type EnvChunks = Vec<Option<Vec<Box<dyn Env>>>>;

const CMD_RESET: u8 = 1;
const CMD_STEP: u8 = 2;
const CMD_SHUTDOWN: u8 = 3;

/// Discover one logical CPU ID per distinct physical core on Linux (skipping SMT siblings).
#[cfg(target_os = "linux")]
fn physical_core_ids() -> Vec<usize> {
    let mut cores = Vec::new();
    let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") else {
        return cores;
    };
    let mut seen = std::collections::BTreeSet::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(s) = name.to_str() else { continue };
        let Some(rest) = s.strip_prefix("cpu") else {
            continue;
        };
        if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let topo = entry.path().join("topology/thread_siblings_list");
        let Ok(list) = std::fs::read_to_string(topo) else {
            continue;
        };
        // First integer in e.g. "0-1" or "0,8" is the primary thread of that physical core.
        if let Some(first) = list
            .trim()
            .split([',', '-'])
            .next()
            .and_then(|v| v.parse::<usize>().ok())
        {
            if seen.insert(first) {
                cores.push(first);
            }
        }
    }
    cores.sort_unstable();
    cores
}

/// Pin the calling thread to a specific logical CPU ID on Linux (best-effort no-op on error).
#[cfg(target_os = "linux")]
fn pin_current_thread(cpu: usize) {
    if cpu >= 1024 || std::env::var_os("FERROFLOW_NO_PIN").is_some() {
        return;
    }
    extern "C" {
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const [u64; 16]) -> i32;
    }
    let mut mask = [0u64; 16];
    mask[cpu / 64] = 1u64 << (cpu % 64);
    // SAFETY: `pid = 0` targets the calling thread; `mask` is a valid 128-byte `cpu_set_t`.
    let _ = unsafe { sched_setaffinity(0, std::mem::size_of::<[u64; 16]>(), &mask) };
}

#[cfg(not(target_os = "linux"))]
fn physical_core_ids() -> Vec<usize> {
    Vec::new()
}

#[cfg(not(target_os = "linux"))]
fn pin_current_thread(_cpu: usize) {}

/// Fixed-length buffer backed by `Vec<UnsafeCell<T>>` so disjoint worker slices
/// can be mutably borrowed concurrently without creating aliasing `&mut Vec<T>`.
struct SyncBuf<T>(Vec<UnsafeCell<T>>);

impl<T: Clone> SyncBuf<T> {
    fn new(val: T, len: usize) -> Self {
        Self((0..len).map(|_| UnsafeCell::new(val.clone())).collect())
    }

    /// SAFETY: caller must ensure no concurrent mutable access to the entire buffer.
    #[inline]
    unsafe fn as_slice(&self) -> &[T] {
        unsafe { self.range(0, self.0.len()) }
    }

    /// SAFETY: caller must ensure no concurrent mutable access to the requested range.
    #[inline]
    unsafe fn range(&self, start: usize, end: usize) -> &[T] {
        assert!(start <= end && end <= self.0.len());
        unsafe { std::slice::from_raw_parts((self.0.as_ptr() as *const T).add(start), end - start) }
    }

    /// SAFETY: caller must ensure exclusive access to `[start..end)`.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    unsafe fn range_mut(&self, start: usize, end: usize) -> &mut [T] {
        assert!(start <= end && end <= self.0.len());
        unsafe {
            std::slice::from_raw_parts_mut((self.0.as_ptr() as *mut T).add(start), end - start)
        }
    }

    /// SAFETY: caller must ensure exclusive access to the whole buffer.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    unsafe fn all_mut(&self) -> &mut [T] {
        unsafe { self.range_mut(0, self.0.len()) }
    }
}

pub(crate) struct Buffers {
    spec: ObsSpec,
    actor: SyncBuf<f32>,
    critic: Option<SyncBuf<f32>>,
    rewards: SyncBuf<f32>,
    terminated: SyncBuf<bool>,
    truncated: SyncBuf<bool>,
    final_obs: SyncBuf<Option<Vec<f32>>>,
    final_critic_obs: Option<SyncBuf<Option<Vec<f32>>>>,
}
impl Buffers {
    pub(crate) fn new(spec: ObsSpec, n: usize) -> Self {
        Self {
            spec,
            actor: SyncBuf::new(0., n * spec.actor_dim),
            critic: spec.critic_dim.map(|d| SyncBuf::new(0., n * d)),
            rewards: SyncBuf::new(0., n),
            terminated: SyncBuf::new(false, n),
            truncated: SyncBuf::new(false, n),
            final_obs: SyncBuf::new(None, n),
            final_critic_obs: spec.critic_dim.map(|_| SyncBuf::new(None, n)),
        }
    }
    pub(crate) fn view(&self) -> StepBatch<'_> {
        // SAFETY: private pool buffers are exposed only after the joined epoch.
        unsafe {
            StepBatch {
                obs: ObsBatch {
                    actor: self.actor.as_slice(),
                    critic: self.critic.as_ref().map(|b| b.as_slice()),
                    batch_size: self.rewards.0.len(),
                },
                rewards: self.rewards.as_slice(),
                terminated: self.terminated.as_slice(),
                truncated: self.truncated.as_slice(),
                final_obs: self.final_obs.as_slice(),
                final_critic_obs: self.final_critic_obs.as_ref().map(|b| b.as_slice()),
            }
        }
    }

    /// SAFETY: caller owns lane i exclusively until this call returns.
    unsafe fn lane(
        &self,
        i: usize,
        env: &mut dyn Env,
        action: Option<ActionRef<'_>>,
        rng: &mut Rng,
    ) {
        let od = self.spec.actor_dim;
        let cod = self.spec.critic_dim.unwrap_or(0);
        let mut out = unsafe {
            ObsMut {
                actor: self.actor.range_mut(i * od, (i + 1) * od),
                critic: self
                    .critic
                    .as_ref()
                    .map(|b| b.range_mut(i * cod, (i + 1) * cod)),
            }
        };
        let Some(action) = action else {
            env.reset(rng, out);
            return;
        };
        let (reward, end) = env.step(
            action,
            ObsMut {
                actor: out.actor,
                critic: out.critic.as_deref_mut(),
            },
        );
        unsafe {
            self.rewards.range_mut(i, i + 1)[0] = reward;
            self.terminated.range_mut(i, i + 1)[0] = end.terminated;
            self.truncated.range_mut(i, i + 1)[0] = end.truncated;
            self.final_obs.range_mut(i, i + 1)[0] = end.is_done().then(|| out.actor.to_vec());
            if let Some(finals) = &self.final_critic_obs {
                finals.range_mut(i, i + 1)[0] = end
                    .is_done()
                    .then(|| out.critic.as_deref().unwrap().to_vec());
            }
        }
        if end.is_done() {
            env.reset(rng, out);
        }
    }
    pub(crate) fn single(
        &mut self,
        env: &mut dyn Env,
        action: Option<ActionRef<'_>>,
        rng: &mut Rng,
    ) {
        // SAFETY: exclusive borrow of the scalar buffer.
        unsafe { self.lane(0, env, action, rng) }
    }
}

impl<'a> ActionBatch<'a> {
    pub(crate) fn validate(self, space: &ActionSpace, count: usize) {
        match (self, space) {
            (Self::Continuous(a), ActionSpace::Continuous { bounds }) => {
                assert_eq!(a.len(), count * bounds.len())
            }
            (Self::Discrete(a), ActionSpace::Discrete { n }) => {
                assert_eq!(a.len(), count);
                assert!(a.iter().all(|&i| i < *n));
            }
            _ => panic!("action space mismatch"),
        }
    }
    pub(crate) fn lane(self, i: usize, ad: usize) -> ActionRef<'a> {
        match self {
            Self::Continuous(a) => ActionRef::Continuous(&a[i * ad..(i + 1) * ad]),
            Self::Discrete(a) => ActionRef::Discrete(a[i]),
        }
    }
}

/// Per-group synchronization state isolated on its own 64-byte cache line(s).
#[repr(align(64))]
struct GroupSync {
    cmd: AtomicU8,
    epoch: AtomicU64,
    done_count: AtomicUsize,
    parked: AtomicUsize,
    park_lock: Mutex<u64>,
    park_cv: std::sync::Condvar,
}

impl GroupSync {
    fn new() -> Self {
        Self {
            cmd: AtomicU8::new(0),
            epoch: AtomicU64::new(0),
            done_count: AtomicUsize::new(0),
            parked: AtomicUsize::new(0),
            park_lock: Mutex::new(0),
            park_cv: std::sync::Condvar::new(),
        }
    }
}

enum ActionBuffers {
    Continuous { width: usize, values: SyncBuf<f32> },
    Discrete(SyncBuf<usize>),
}

/// Lock-free shared buffers for persistent worker threads.
/// Disjoint per-worker index ranges and 64-byte alignment prevent data races and false sharing.
struct SharedBuffers {
    actions: ActionBuffers,
    output: Buffers,
    seeds: SyncBuf<u64>,
    worker_failed: AtomicBool,
    sync: GroupSync,
    returned_envs: Mutex<EnvChunks>,
}

// SAFETY: The coordinator and workers follow a strict epoch barrier protocol:
// Coordinator writes actions and seeds before publishing the epoch (Release).
// After Acquire, each worker writes only its own lanes. The coordinator waits for
// every completion (Release/Acquire) before reading output or mutating inputs.
unsafe impl Sync for SharedBuffers {}

struct VecEnvPool {
    shared: Arc<SharedBuffers>,
    /// Chunk 0 runs inline on the coordinator thread so no thread is wasted spinning.
    local_envs: Vec<Box<dyn Env>>,
    joins: Vec<JoinHandle<()>>,
    epoch: u64,
}

/// SAFETY: caller has acquired the epoch and owns these disjoint lanes.
unsafe fn run_chunk(
    sh: &SharedBuffers,
    w: usize,
    start: usize,
    envs: &mut [Box<dyn Env>],
    cmd: u8,
) {
    unsafe {
        let mut rng = Rng::new(sh.seeds.as_slice()[w]);
        for (j, env) in envs.iter_mut().enumerate() {
            let i = start + j;
            let action = (cmd == CMD_STEP).then(|| match &sh.actions {
                ActionBuffers::Discrete(values) => ActionRef::Discrete(values.as_slice()[i]),
                ActionBuffers::Continuous { width, values } => {
                    ActionRef::Continuous(values.range(i * width, (i + 1) * width))
                }
            });
            sh.output.lane(i, env.as_mut(), action, &mut rng);
        }
    }
}

impl VecEnvPool {
    fn new(mut envs: Vec<Box<dyn Env>>, n_threads: usize) -> Self {
        let n = envs.len();
        let spec = envs[0].obs_spec();
        let actions = match envs[0].action_space() {
            ActionSpace::Continuous { bounds } => ActionBuffers::Continuous {
                width: bounds.len(),
                values: SyncBuf::new(0., n * bounds.len()),
            },
            ActionSpace::Discrete { .. } => ActionBuffers::Discrete(SyncBuf::new(0, n)),
        };
        let chunk = n.div_ceil(n_threads);
        let mut chunks: Vec<(usize, Vec<Box<dyn Env>>)> = Vec::new();
        let mut base = 0usize;
        while !envs.is_empty() {
            let take = chunk.min(envs.len());
            let my_envs: Vec<Box<dyn Env>> = envs.drain(..take).collect();
            let len = my_envs.len();
            chunks.push((base, my_envs));
            base += len;
        }
        let n_workers = chunks.len();
        let n_bg = n_workers.saturating_sub(1);
        let shared = Arc::new(SharedBuffers {
            actions,
            output: Buffers::new(spec, n),
            seeds: SyncBuf::new(0, n_workers),
            worker_failed: AtomicBool::new(false),
            sync: GroupSync::new(),
            returned_envs: Mutex::new((0..n_workers).map(|_| None).collect()),
        });

        let mut chunk_iter = chunks.into_iter().enumerate();
        let (_, (_, local_envs)) = chunk_iter.next().expect("VecEnvPool requires >= 1 chunk");
        let phys_cores = physical_core_ids();
        let mut joins = Vec::with_capacity(n_bg);
        for (w, (start_env, mut my_envs)) in chunk_iter {
            let sh = Arc::clone(&shared);
            let pin_cpu = if !phys_cores.is_empty() {
                Some(phys_cores[w % phys_cores.len()])
            } else {
                None
            };
            let join = std::thread::spawn(move || {
                if let Some(cpu) = pin_cpu {
                    pin_current_thread(cpu);
                }
                let mut local_epoch = 0u64;
                loop {
                    let mut spins = 0u32;
                    let target = local_epoch + 1;
                    let gs = &sh.sync;
                    while gs.epoch.load(Ordering::Acquire) < target {
                        if spins < 4000 {
                            std::hint::spin_loop();
                            spins += 1;
                        } else {
                            // Park cleanly so idle sim workers consume 0% CPU during learner updates.
                            gs.parked.fetch_add(1, Ordering::SeqCst);
                            let mut guard = gs.park_lock.lock().unwrap();
                            while gs.epoch.load(Ordering::Acquire) < target {
                                guard = gs.park_cv.wait(guard).unwrap();
                            }
                            drop(guard);
                            gs.parked.fetch_sub(1, Ordering::Relaxed);
                            break;
                        }
                    }
                    local_epoch = target;
                    let cmd = gs.cmd.load(Ordering::Relaxed);
                    if cmd == CMD_SHUTDOWN {
                        sh.returned_envs.lock().unwrap()[w] = Some(my_envs);
                        gs.done_count.fetch_add(1, Ordering::Release);
                        break;
                    }
                    // SAFETY: epoch Acquire establishes happens-before from coordinator writes;
                    // worker `w` accesses only its disjoint `[start_env..start_env+len)` slice.
                    let result = catch_unwind(AssertUnwindSafe(|| unsafe {
                        run_chunk(&sh, w, start_env, &mut my_envs, cmd);
                    }));
                    if result.is_err() {
                        sh.worker_failed.store(true, Ordering::Release);
                    }
                    // A failed epoch still completes. Stay alive to acknowledge shutdown.
                    gs.done_count.fetch_add(1, Ordering::Release);
                }
            });
            joins.push(join);
        }
        VecEnvPool {
            shared,
            local_envs,
            joins,
            epoch: 0,
        }
    }

    fn assert_healthy(&self) {
        assert!(
            !self.shared.worker_failed.load(Ordering::Acquire),
            "VecEnv simulator panicked; discard the pool"
        );
    }

    fn wait(&self) {
        while self.shared.sync.done_count.load(Ordering::Acquire) < self.joins.len() {
            std::hint::spin_loop();
        }
    }

    fn run_inline(&mut self, cmd: u8) -> std::thread::Result<()> {
        catch_unwind(AssertUnwindSafe(|| unsafe {
            // Epochs have been published. Chunk 0 borrows only its own lanes.
            run_chunk(&self.shared, 0, 0, &mut self.local_envs, cmd);
        }))
    }

    fn finish_epoch(&mut self, inline: std::thread::Result<()>) {
        self.wait();
        if let Err(cause) = inline {
            self.shared.worker_failed.store(true, Ordering::Release);
            resume_unwind(cause);
        }
        self.assert_healthy();
    }

    #[inline]
    fn dispatch(&mut self, cmd: u8, rng: Option<&mut Rng>) {
        if cmd != CMD_SHUTDOWN {
            self.assert_healthy();
        }
        if let Some(r) = rng {
            // SAFETY: all workers are quiescent before epoch increment.
            unsafe {
                for s in self.shared.seeds.all_mut() {
                    *s = r.next_u64();
                }
            }
        }
        let gs = &self.shared.sync;
        gs.cmd.store(cmd, Ordering::Relaxed);
        gs.done_count.store(0, Ordering::Relaxed);
        self.epoch += 1;
        gs.epoch.store(self.epoch, Ordering::SeqCst);
        if gs.parked.load(Ordering::SeqCst) > 0 {
            let _g = gs.park_lock.lock().unwrap();
            gs.park_cv.notify_all();
        }
        if cmd == CMD_SHUTDOWN {
            self.wait()
        } else {
            let inline = self.run_inline(cmd);
            self.finish_epoch(inline);
        }
    }

    fn reset_all(&mut self, rng: &mut Rng) -> ObsBatch<'_> {
        self.dispatch(CMD_RESET, Some(rng));
        self.shared.output.view().obs
    }
    fn step_batch(&mut self, actions: ActionBatch<'_>, rng: &mut Rng) -> StepBatch<'_> {
        // SAFETY: the previous epoch has joined and no output is borrowed.
        unsafe {
            match (&self.shared.actions, actions) {
                (ActionBuffers::Continuous { values, .. }, ActionBatch::Continuous(a)) => {
                    values.all_mut().copy_from_slice(a)
                }
                (ActionBuffers::Discrete(values), ActionBatch::Discrete(a)) => {
                    values.all_mut().copy_from_slice(a)
                }
                _ => panic!("action space mismatch"),
            }
        }
        self.dispatch(CMD_STEP, Some(rng));
        self.shared.output.view()
    }

    fn into_envs(mut self) -> Vec<Box<dyn Env>> {
        self.dispatch(CMD_SHUTDOWN, None);
        for j in self.joins.drain(..) {
            let _ = j.join();
        }
        let mut envs = std::mem::take(&mut self.local_envs);
        let mut guard = self.shared.returned_envs.lock().unwrap();
        for slot in guard.iter_mut() {
            if let Some(mut chunk) = slot.take() {
                envs.append(&mut chunk);
            }
        }
        envs
    }
}

impl Drop for VecEnvPool {
    fn drop(&mut self) {
        if !self.joins.is_empty() {
            self.dispatch(CMD_SHUTDOWN, None);
            for j in self.joins.drain(..) {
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
    spec: ObsSpec,
    space: ActionSpace,
    inline: Buffers,
}
impl VecEnv {
    pub fn new(envs: Vec<Box<dyn Env>>) -> Self {
        let n_envs = envs.len();
        assert!(n_envs > 0, "VecEnv needs at least one env");
        let spec = envs[0].obs_spec();
        let space = envs[0].action_space();
        assert!(spec.actor_dim > 0 && spec.critic_dim != Some(0));
        match &space {
            ActionSpace::Continuous { bounds } => assert!(!bounds.is_empty()),
            ActionSpace::Discrete { n } => assert!(*n > 0),
        }
        for e in &envs[1..] {
            assert_eq!(e.obs_spec(), spec, "VecEnv observation specs must match");
            assert_eq!(e.action_space(), space, "VecEnv action spaces must match");
        }
        Self {
            storage: EnvStorage::Inline(envs),
            n_envs,
            spec,
            space,
            inline: Buffers::new(spec, n_envs),
        }
    }
    pub fn num_envs(&self) -> usize {
        self.n_envs
    }
    pub fn obs_spec(&self) -> ObsSpec {
        self.spec
    }
    pub fn action_space(&self) -> &ActionSpace {
        &self.space
    }
    pub fn obs_dim(&self) -> usize {
        self.spec.actor_dim
    }
    pub fn critic_obs_dim(&self) -> usize {
        self.spec.critic_dim.unwrap_or(self.spec.actor_dim)
    }
    pub fn act_dim(&self) -> usize {
        match &self.space {
            ActionSpace::Continuous { bounds } => bounds.len(),
            ActionSpace::Discrete { .. } => 1,
        }
    }
    pub fn act_bound(&self) -> Vec<f32> {
        self.space.clone().bounds()
    }

    fn ensure_inline(&mut self) {
        if let EnvStorage::Pooled(pool) = &self.storage {
            pool.assert_healthy();
            let old = std::mem::replace(&mut self.storage, EnvStorage::Inline(Vec::new()));
            if let EnvStorage::Pooled(pool) = old {
                self.storage = EnvStorage::Inline(pool.into_envs());
            }
        }
    }

    fn ensure_pooled(&mut self) {
        if matches!(self.storage, EnvStorage::Inline(_)) {
            let threads = std::env::var("FERROFLOW_SIM_THREADS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&v| v > 0)
                .unwrap_or_else(|| {
                    // Default to physical-core count (~half of SMT threads) to avoid spin-barrier
                    // oversubscription and FP/cache contention during parallel MuJoCo stepping.
                    let logical = std::thread::available_parallelism()
                        .map(|v| v.get())
                        .unwrap_or(1);
                    (logical / 2).max(1)
                })
                .min(self.n_envs);
            if threads > 1 {
                let old = std::mem::replace(&mut self.storage, EnvStorage::Inline(Vec::new()));
                if let EnvStorage::Inline(envs) = old {
                    let pool = VecEnvPool::new(envs, threads);
                    self.storage = EnvStorage::Pooled(pool);
                }
            }
        }
    }

    pub(crate) fn obs(&self) -> ObsBatch<'_> {
        match &self.storage {
            EnvStorage::Pooled(pool) => pool.shared.output.view().obs,
            EnvStorage::Inline(_) => self.inline.view().obs,
        }
    }
    pub fn reset_all(&mut self, rng: &mut Rng) -> ObsBatch<'_> {
        match &mut self.storage {
            EnvStorage::Pooled(pool) => pool.reset_all(rng),
            EnvStorage::Inline(envs) => {
                for (i, env) in envs.iter_mut().enumerate() {
                    // SAFETY: inline storage is exclusively borrowed.
                    unsafe {
                        self.inline.lane(i, env.as_mut(), None, rng);
                    }
                }
                self.inline.view().obs
            }
        }
    }
    pub fn step_batch(
        &mut self,
        actions: ActionBatch<'_>,
        rng: &mut Rng,
        parallel: bool,
    ) -> StepBatch<'_> {
        actions.validate(&self.space, self.n_envs);
        let ad = self.act_dim();
        if parallel {
            self.ensure_pooled()
        } else {
            self.ensure_inline()
        }
        match &mut self.storage {
            EnvStorage::Pooled(pool) => pool.step_batch(actions, rng),
            EnvStorage::Inline(envs) => {
                for (i, env) in envs.iter_mut().enumerate() {
                    // SAFETY: inline storage is exclusively borrowed.
                    unsafe {
                        self.inline
                            .lane(i, env.as_mut(), Some(actions.lane(i, ad)), rng);
                    }
                }
                self.inline.view()
            }
        }
    }
}

pub fn bench_batch(envs: Vec<Box<dyn Env>>, batch_steps: usize, seed: u64) -> (f64, f64) {
    bench(envs, batch_steps, seed, false)
}

pub fn bench_batch_par(envs: Vec<Box<dyn Env>>, batch_steps: usize, seed: u64) -> (f64, f64) {
    bench(envs, batch_steps, seed, true)
}

fn bench(envs: Vec<Box<dyn Env>>, batch_steps: usize, seed: u64, parallel: bool) -> (f64, f64) {
    let mut ve = VecEnv::new(envs);
    let mut rng = Rng::new(seed);
    ve.reset_all(&mut rng);
    let n = ve.num_envs();
    let zero = vec![0.0f32; n * ve.act_dim()];
    // Warm up the persistent pool before timing.
    if parallel {
        ve.step_batch(ActionBatch::Continuous(&zero), &mut rng, true);
    }
    let t0 = Instant::now();
    let mut sink = 0.0f32;
    for _ in 0..batch_steps {
        sink += ve
            .step_batch(ActionBatch::Continuous(&zero), &mut rng, parallel)
            .obs
            .actor[0];
    }
    let _ = std::hint::black_box(sink);
    let elapsed = t0.elapsed().as_secs_f64();
    let env_steps = (batch_steps * n) as f64;
    (env_steps / elapsed, elapsed / batch_steps as f64 * 1000.0)
}

#[cfg(test)]
pub(crate) mod tests {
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
        assert_eq!(obs.actor.len(), 12);
        let step = ve.step_batch(ActionBatch::Continuous(&[0.; 4]), &mut rng, false);
        assert_eq!(step.obs.actor.len(), 12);
        assert_eq!(step.rewards.len(), 4);
        assert_eq!(step.terminated, [false; 4]);
        assert_eq!(step.truncated, [false; 4]);
    }

    #[test]
    fn deterministic_given_seed_and_autoreset() {
        for parallel in [false, true] {
            let mut a = VecEnv::new(pendulums(4, 2));
            let mut b = VecEnv::new(pendulums(4, 2));
            let (mut ra, mut rb) = (Rng::new(21), Rng::new(21));
            assert_eq!(a.reset_all(&mut ra), b.reset_all(&mut rb));
            let actions = ActionBatch::Continuous(&[0.1, -0.2, 0.3, -0.4]);
            for i in 1..=5 {
                let step = a.step_batch(actions, &mut ra, parallel);
                assert_eq!(step, b.step_batch(actions, &mut rb, parallel));
                assert_eq!(step.truncated, [i % 2 == 0; 4]);
                assert_eq!(step.terminated, [false; 4]);
            }
            assert_eq!(a.reset_all(&mut ra), b.reset_all(&mut rb));
            assert_eq!(
                a.step_batch(actions, &mut ra, false),
                b.step_batch(actions, &mut rb, false)
            );
        }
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

    struct PanicStep(bool);
    impl Env for PanicStep {
        fn obs_spec(&self) -> ObsSpec {
            ObsSpec {
                actor_dim: 1,
                critic_dim: None,
            }
        }
        fn action_space(&self) -> ActionSpace {
            ActionSpace::Continuous { bounds: vec![1.] }
        }
        fn reset(&mut self, _: &mut Rng, out: ObsMut<'_>) {
            out.actor[0] = 0.;
        }
        fn step(&mut self, _: ActionRef<'_>, out: ObsMut<'_>) -> (f32, Termination) {
            assert!(!self.0, "injected simulator panic");
            out.actor[0] = 1.;
            (1., Termination::default())
        }
    }
    #[test]
    fn simulator_panics_finish_epoch_and_do_not_hang_shutdown() {
        for bad_lane in [2, 0] {
            let (tx, rx) = std::sync::mpsc::sync_channel(1);
            let join = std::thread::spawn(move || {
                let envs = (0..4)
                    .map(|i| Box::new(PanicStep(i == bad_lane)) as Box<dyn Env>)
                    .collect();
                let mut pool = VecEnvPool::new(envs, 2);
                let mut rng = Rng::new(7);
                let _ = pool.reset_all(&mut rng);
                let failed = catch_unwind(AssertUnwindSafe(|| {
                    pool.step_batch(ActionBatch::Continuous(&[0.; 4]), &mut rng);
                }))
                .is_err();
                let poisoned = catch_unwind(AssertUnwindSafe(|| {
                    pool.reset_all(&mut rng);
                }))
                .is_err();
                drop(pool);
                tx.send((failed, poisoned)).unwrap();
            });
            assert_eq!(
                rx.recv_timeout(std::time::Duration::from_secs(3))
                    .expect("VecEnv step or shutdown hung"),
                (true, true),
                "panic at lane {bad_lane}"
            );
            join.join().unwrap();
        }
    }

    #[derive(Default)]
    pub(crate) struct Asymmetric(usize);
    impl Env for Asymmetric {
        fn obs_spec(&self) -> ObsSpec {
            ObsSpec {
                actor_dim: 1,
                critic_dim: Some(1),
            }
        }
        fn action_space(&self) -> ActionSpace {
            ActionSpace::Continuous { bounds: vec![1.] }
        }
        fn reset(&mut self, _: &mut Rng, out: ObsMut<'_>) {
            out.actor[0] = 0.;
            out.critic.unwrap()[0] = 42.;
        }
        fn step(&mut self, a: ActionRef<'_>, out: ObsMut<'_>) -> (f32, Termination) {
            self.0 += 1;
            let x = self.0 as f32 + a.continuous(1)[0];
            out.actor[0] = x;
            out.critic.unwrap()[0] = -x;
            (
                x,
                Termination {
                    terminated: self.0 % 4 == 2,
                    truncated: self.0.is_multiple_of(4),
                },
            )
        }
    }
    #[test]
    fn same_width_critic() {
        let make = || {
            (0..8)
                .map(|_| Box::<Asymmetric>::default() as Box<dyn Env>)
                .collect()
        };
        let mut pool = VecEnvPool::new(make(), 2);
        let mut inline = VecEnv::new(make());
        let (mut ra, mut rb) = (Rng::new(4), Rng::new(4));
        let obs = pool.reset_all(&mut ra);
        assert_eq!(obs.critic.unwrap(), [42.; 8]);
        assert_eq!(obs, inline.reset_all(&mut rb));
        for step in 0..20 {
            let actions: [f32; 8] = std::array::from_fn(|i| (i + step) as f32 / 32.);
            let actions = ActionBatch::Continuous(&actions);
            let actual = pool.step_batch(actions, &mut ra);
            assert_eq!(
                actual,
                inline.step_batch(actions, &mut rb, false),
                "step {step}"
            );
            assert_ne!(actual.obs.actor, actual.obs.critic.unwrap());
        }
    }
    #[test]
    fn pooled_cartpole_uses_per_lane_discrete_indices() {
        use crate::env::CartPole;
        let mut pool = VecEnvPool::new(
            vec![Box::new(CartPole::new(1)), Box::new(CartPole::new(2))],
            2,
        );
        let mut rng = Rng::new(1);
        pool.reset_all(&mut rng);
        let step = pool.step_batch(ActionBatch::Discrete(&[0, 1]), &mut rng);
        assert_eq!(step.truncated, [true, false]);
        assert_eq!(step.terminated, [false, false]);
        assert!(step.final_obs[0].as_ref().unwrap()[1] < 0.);
        assert!(step.final_obs[1].is_none());
        assert!(step.obs.actor[5] > 0.);
    }

    #[test]
    fn worker_pool_park_wake_stress() {
        let mut env = VecEnv::new(pendulums(8, 200));
        let mut rng = Rng::new(7);
        env.reset_all(&mut rng);
        env.step_batch(ActionBatch::Continuous(&[0.; 8]), &mut rng, true);
        std::thread::sleep(std::time::Duration::from_millis(25));
        assert_eq!(
            env.step_batch(ActionBatch::Continuous(&[0.; 8]), &mut rng, true)
                .obs
                .actor
                .len(),
            24
        );
    }
}
