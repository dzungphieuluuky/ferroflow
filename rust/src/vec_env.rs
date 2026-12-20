//! Vectorized environments: N independent envs stepped as one batch.
//! Sequential stepping (`step_batch`) runs inline with zero thread overhead.
//! Parallel stepping (`step_batch_par`) lazily promotes envs into a persistent
//! std-only worker thread pool, eliminating per-step thread spawn overhead.
//! Done handling follows the Gymnasium convention: the terminal reward is
//! kept, and the returned obs for that slot is the first obs of the
//! auto-reset next episode.

use crate::env::{Env, Rng};
use std::cell::UnsafeCell;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

pub type StepBatchEx = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<(usize, Vec<f32>)>);
pub type StepBatchCritic = (StepBatchEx, Option<Vec<f32>>, Vec<(usize, Vec<f32>)>);
type TruncList = Vec<(usize, Vec<f32>)>;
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

impl<T: Copy> SyncBuf<T> {
    fn new(val: T, len: usize) -> Self {
        Self((0..len).map(|_| UnsafeCell::new(val)).collect())
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// SAFETY: caller must ensure no concurrent mutable access to the entire buffer.
    #[inline]
    unsafe fn as_slice(&self) -> &[T] {
        unsafe { self.range(0, self.0.len()) }
    }

    /// SAFETY: caller must ensure no concurrent mutable access to the requested range.
    #[inline]
    unsafe fn range(&self, start: usize, end: usize) -> &[T] {
        debug_assert!(start <= end && end <= self.0.len());
        unsafe { std::slice::from_raw_parts((self.0.as_ptr() as *const T).add(start), end - start) }
    }

    /// SAFETY: caller must ensure exclusive access to `[start..end)`.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    unsafe fn range_mut(&self, start: usize, end: usize) -> &mut [T] {
        debug_assert!(start <= end && end <= self.0.len());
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

/// 64-byte cache-line aligned wrapper to prevent false sharing between concurrent worker groups.
#[repr(align(64))]
struct CachePadded<T>(T);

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

/// Lock-free shared buffers for persistent worker threads.
/// Disjoint per-worker index ranges and 64-byte alignment prevent data races and false sharing.
struct SharedBuffers {
    n_workers: usize,
    od: usize,
    cod: usize,
    ad: usize,
    actions: SyncBuf<f32>,
    next_obs: SyncBuf<f32>,
    rewards: SyncBuf<f32>,
    dones: SyncBuf<f32>,
    next_crit: SyncBuf<f32>,
    seeds: SyncBuf<u64>,
    trunc_obs: Vec<CachePadded<UnsafeCell<TruncList>>>,
    trunc_crit: Vec<CachePadded<UnsafeCell<TruncList>>>,
    has_crit: AtomicBool,
    worker_failed: AtomicBool,
    groups: [GroupSync; 2],
    returned_envs: Mutex<EnvChunks>,
}

// SAFETY: The coordinator and workers follow a strict epoch barrier protocol:
// 1. For each group, the coordinator mutates `actions`, `seeds`, `cmd`, `done_count` only when its workers are quiescent.
// 2. Coordinator publishes work via `epoch.store(next, Release)`.
// 3. Each worker `w` waits for `epoch.load(Acquire) == next`, then writes ONLY to its disjoint
//    `[start..end)` slice of `next_obs`, `rewards`, `dones`, `next_crit` and its private
//    `trunc_obs[w]`/`trunc_crit[w]`, then signals completion with `done_count.fetch_add(1, Release)`.
// 4. Coordinator waits for `done_count.load(Acquire) == n_workers` before reading any output.
unsafe impl Sync for SharedBuffers {}

struct VecEnvPool {
    shared: Arc<SharedBuffers>,
    /// Chunk 0 runs inline on the coordinator thread so no thread is wasted spinning.
    local_envs: Vec<Box<dyn Env>>,
    joins: Vec<JoinHandle<()>>,
    /// Worker index separating Half A (`0..mid_w`, includes coordinator) and Half B (`mid_w..n_workers`, background-only).
    mid_w: usize,
    /// Env index separating Half A (`0..split_env`) and Half B (`split_env..n_envs`).
    split_env: usize,
    /// Number of background workers in Half A (`mid_w - 1`) and Half B (`n_workers - mid_w`).
    bg_counts: [usize; 2],
    epoch: [u64; 2],
    half_b_pending: bool,
}

/// Execute `CMD_RESET` or `CMD_STEP` for worker `w`'s disjoint `[start_env..start_env + envs.len())` slice.
///
/// SAFETY: Caller must guarantee `epoch` Acquire (or coordinator quiescence) and exclusive access
/// to `[start_env..start_env + envs.len())` and `trunc_obs[w]`/`trunc_crit[w]`.
unsafe fn run_chunk(
    sh: &SharedBuffers,
    w: usize,
    start_env: usize,
    envs: &mut [Box<dyn Env>],
    cmd: u8,
) {
    let end_env = start_env + envs.len();
    unsafe {
        let seed = sh.seeds.range(w, w + 1)[0];
        let mut crng = Rng::new(seed);
        let obs_chunk = sh.next_obs.range_mut(start_env * sh.od, end_env * sh.od);
        let crit_chunk = if !sh.next_crit.is_empty() {
            sh.next_crit.range_mut(start_env * sh.cod, end_env * sh.cod)
        } else {
            &mut []
        };
        let mut any_crit = false;
        if cmd == CMD_RESET {
            for (i, e) in envs.iter_mut().enumerate() {
                e.reset_into(&mut crng, &mut obs_chunk[i * sh.od..(i + 1) * sh.od]);
                if let Some(co) = e.critic_obs() {
                    any_crit = true;
                    if !crit_chunk.is_empty() {
                        crit_chunk[i * sh.cod..(i + 1) * sh.cod].copy_from_slice(&co);
                    }
                }
            }
        } else if cmd == CMD_STEP {
            // Do not borrow the other half: the coordinator may still be writing it.
            let act_chunk = sh.actions.range(start_env * sh.ad, end_env * sh.ad);
            let rew_chunk = sh.rewards.range_mut(start_env, end_env);
            let done_chunk = sh.dones.range_mut(start_env, end_env);
            let t_obs = &mut *sh.trunc_obs[w].0.get();
            let t_crit = &mut *sh.trunc_crit[w].0.get();
            t_obs.clear();
            t_crit.clear();
            for (i, e) in envs.iter_mut().enumerate() {
                let g = start_env + i;
                let a = &act_chunk[i * sh.ad..(i + 1) * sh.ad];
                let slot = &mut obs_chunk[i * sh.od..(i + 1) * sh.od];
                let (rew, term, trunc) = e.step_ex_into(a, slot);
                let done = term || trunc;
                rew_chunk[i] = rew;
                done_chunk[i] = if done { 1.0 } else { 0.0 };
                if done {
                    if trunc && !term {
                        if let Some(co) = e.critic_obs() {
                            any_crit = true;
                            t_crit.push((g, co));
                        }
                        t_obs.push((g, slot.to_vec()));
                    }
                    e.reset_into(&mut crng, slot);
                }
                if let Some(co) = e.critic_obs() {
                    any_crit = true;
                    if !crit_chunk.is_empty() {
                        crit_chunk[i * sh.cod..(i + 1) * sh.cod].copy_from_slice(&co);
                    }
                }
            }
        }
        if any_crit {
            sh.has_crit.store(true, Ordering::Relaxed);
        }
    }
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
        let mid_w = (n_workers / 2).max(1);
        let split_env = chunks.get(mid_w).map(|(start, _)| *start).unwrap_or(n);
        let bg_counts = [mid_w.saturating_sub(1), n_workers.saturating_sub(mid_w)];
        let shared = Arc::new(SharedBuffers {
            n_workers,
            od,
            cod,
            ad,
            actions: SyncBuf::new(0.0, n * ad),
            next_obs: SyncBuf::new(0.0, n * od),
            rewards: SyncBuf::new(0.0, n),
            dones: SyncBuf::new(0.0, n),
            next_crit: SyncBuf::new(0.0, if cod != od { n * cod } else { 0 }),
            seeds: SyncBuf::new(0, n_workers),
            trunc_obs: (0..n_workers)
                .map(|_| CachePadded(UnsafeCell::new(Vec::new())))
                .collect(),
            trunc_crit: (0..n_workers)
                .map(|_| CachePadded(UnsafeCell::new(Vec::new())))
                .collect(),
            has_crit: AtomicBool::new(false),
            worker_failed: AtomicBool::new(false),
            groups: [GroupSync::new(), GroupSync::new()],
            returned_envs: Mutex::new((0..n_workers).map(|_| None).collect()),
        });

        let mut chunk_iter = chunks.into_iter().enumerate();
        let (_, (_, local_envs)) = chunk_iter.next().expect("VecEnvPool requires >= 1 chunk");
        let phys_cores = physical_core_ids();
        let mut joins = Vec::with_capacity(n_bg);
        for (w, (start_env, mut my_envs)) in chunk_iter {
            let sh = Arc::clone(&shared);
            let group = usize::from(w >= mid_w);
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
                    let gs = &sh.groups[group];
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
            mid_w,
            split_env,
            bg_counts,
            epoch: [0, 0],
            half_b_pending: false,
        }
    }

    fn assert_healthy(&self) {
        assert!(
            !self.shared.worker_failed.load(Ordering::Acquire),
            "VecEnv simulator panicked; discard the pool"
        );
    }

    fn assert_idle(&self) {
        assert!(!self.half_b_pending, "VecEnv Half B is already in flight");
        self.assert_healthy();
    }

    fn wait_group(&self, group: usize) {
        while self.shared.groups[group].done_count.load(Ordering::Acquire) < self.bg_counts[group] {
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
        self.wait_group(0);
        self.wait_group(1);
        self.half_b_pending = false;
        if let Err(cause) = inline {
            self.shared.worker_failed.store(true, Ordering::Release);
            resume_unwind(cause);
        }
        self.assert_healthy();
    }

    #[inline]
    fn dispatch(&mut self, cmd: u8, rng: Option<&mut Rng>) {
        if cmd == CMD_SHUTDOWN {
            if self.half_b_pending {
                self.wait_group(1);
                self.half_b_pending = false;
            }
        } else {
            self.assert_idle();
        }
        if let Some(r) = rng {
            // SAFETY: all workers are quiescent before epoch increment.
            unsafe {
                for s in self.shared.seeds.all_mut() {
                    *s = r.next_u64();
                }
            }
        }
        self.shared.has_crit.store(false, Ordering::Relaxed);
        for g in 0..2 {
            let gs = &self.shared.groups[g];
            gs.cmd.store(cmd, Ordering::Relaxed);
            gs.done_count.store(0, Ordering::Relaxed);
            if self.bg_counts[g] > 0 {
                self.epoch[g] += 1;
                gs.epoch.store(self.epoch[g], Ordering::SeqCst);
                if gs.parked.load(Ordering::SeqCst) > 0 {
                    let _g = gs.park_lock.lock().unwrap();
                    gs.park_cv.notify_all();
                }
            }
        }
        if cmd == CMD_SHUTDOWN {
            self.wait_group(0);
            self.wait_group(1);
        } else {
            let inline = self.run_inline(cmd);
            self.finish_epoch(inline);
        }
    }

    /// Non-blocking launch of Half B (`split_env..n_envs`) on background workers while the
    /// coordinator runs policy inference on Half A (`0..split_env`).
    fn begin_step_half_b(&mut self, actions_b: &[f32], rng: &mut Rng) {
        self.assert_idle();
        assert!(self.bg_counts[1] > 0, "VecEnv has no Half B worker");
        let ad = self.shared.ad;
        let start = self.split_env * ad;
        let end = start + actions_b.len();
        // SAFETY: Half B workers are quiescent before epoch[1] is incremented.
        unsafe {
            self.shared
                .actions
                .range_mut(start, end)
                .copy_from_slice(actions_b);
            for s in self
                .shared
                .seeds
                .range_mut(self.mid_w, self.shared.n_workers)
            {
                *s = rng.next_u64();
            }
        }
        self.shared.has_crit.store(false, Ordering::Relaxed);
        self.half_b_pending = true;
        let gs = &self.shared.groups[1];
        gs.cmd.store(CMD_STEP, Ordering::Relaxed);
        gs.done_count.store(0, Ordering::Relaxed);
        if self.bg_counts[1] > 0 {
            self.epoch[1] += 1;
            gs.epoch.store(self.epoch[1], Ordering::SeqCst);
            if gs.parked.load(Ordering::SeqCst) > 0 {
                let _g = gs.park_lock.lock().unwrap();
                gs.park_cv.notify_all();
            }
        }
    }

    /// Launch Half A (`0..split_env`), run chunk 0 inline, wait for both Half A and Half B,
    /// and collect the full-batch outputs.
    fn step_half_a_and_finish_b(&mut self, actions_a: &[f32], rng: &mut Rng) -> StepBatchCritic {
        assert!(self.half_b_pending, "VecEnv Half B was not started");
        let ad = self.shared.ad;
        let end = self.split_env * ad;
        // SAFETY: Half A workers are quiescent before epoch[0] is incremented; Half B touches only [split_env..n).
        unsafe {
            self.shared
                .actions
                .range_mut(0, end)
                .copy_from_slice(actions_a);
            for s in self.shared.seeds.range_mut(0, self.mid_w) {
                *s = rng.next_u64();
            }
        }
        let gs0 = &self.shared.groups[0];
        gs0.cmd.store(CMD_STEP, Ordering::Relaxed);
        gs0.done_count.store(0, Ordering::Relaxed);
        if self.bg_counts[0] > 0 {
            self.epoch[0] += 1;
            gs0.epoch.store(self.epoch[0], Ordering::SeqCst);
            if gs0.parked.load(Ordering::SeqCst) > 0 {
                let _g = gs0.park_lock.lock().unwrap();
                gs0.park_cv.notify_all();
            }
        }
        let inline = self.run_inline(CMD_STEP);
        self.finish_epoch(inline);
        self.collect_step_outputs()
    }

    fn collect_step_outputs(&self) -> StepBatchCritic {
        // SAFETY: all workers in both halves have completed and released their writes.
        unsafe {
            let next_obs = self.shared.next_obs.as_slice().to_vec();
            let rewards = self.shared.rewards.as_slice().to_vec();
            let dones = self.shared.dones.as_slice().to_vec();
            let mut trunc_obs = Vec::new();
            let mut trunc_crit = Vec::new();
            for w in 0..self.shared.n_workers {
                trunc_obs.extend_from_slice(&*self.shared.trunc_obs[w].0.get());
                trunc_crit.extend_from_slice(&*self.shared.trunc_crit[w].0.get());
            }
            let next_crit = if self.shared.has_crit.load(Ordering::Relaxed) {
                Some(self.shared.next_crit.as_slice().to_vec())
            } else {
                None
            };
            ((next_obs, rewards, dones, trunc_obs), next_crit, trunc_crit)
        }
    }

    fn reset_all(&mut self, rng: &mut Rng) -> (Vec<f32>, Option<Vec<f32>>) {
        self.dispatch(CMD_RESET, Some(rng));
        // SAFETY: all workers completed and released their writes.
        unsafe {
            let obs = self.shared.next_obs.as_slice().to_vec();
            let crit = if self.shared.has_crit.load(Ordering::Relaxed) {
                Some(self.shared.next_crit.as_slice().to_vec())
            } else {
                None
            };
            (obs, crit)
        }
    }

    fn step_batch_into(
        &mut self,
        actions: &[f32],
        rng: &mut Rng,
        out_obs: &mut [f32],
        out_rew: &mut [f32],
        out_done: &mut [f32],
    ) {
        self.assert_idle();
        // SAFETY: all workers are quiescent before dispatch and after dispatch returns.
        unsafe {
            self.shared.actions.all_mut().copy_from_slice(actions);
        }
        self.dispatch(CMD_STEP, Some(rng));
        unsafe {
            out_obs.copy_from_slice(self.shared.next_obs.as_slice());
            out_rew.copy_from_slice(self.shared.rewards.as_slice());
            out_done.copy_from_slice(self.shared.dones.as_slice());
        }
    }

    fn step_batch(&mut self, actions: &[f32], rng: &mut Rng) -> StepBatchCritic {
        self.assert_idle();
        // SAFETY: all workers are quiescent before dispatch and after dispatch returns.
        unsafe {
            self.shared.actions.all_mut().copy_from_slice(actions);
        }
        self.dispatch(CMD_STEP, Some(rng));
        self.collect_step_outputs()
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
        if let EnvStorage::Pooled(pool) = &self.storage {
            pool.assert_idle();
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
                let mut out = vec![0.0f32; self.n_envs * self.obs_dim];
                let mut crit: Option<Vec<f32>> = None;
                for (i, e) in envs.iter_mut().enumerate() {
                    e.reset_into(rng, &mut out[i * self.obs_dim..(i + 1) * self.obs_dim]);
                    if let Some(co) = e.critic_obs() {
                        crit.get_or_insert_with(|| {
                            Vec::with_capacity(self.n_envs * self.critic_obs_dim)
                        })
                        .extend_from_slice(&co);
                    }
                }
                (out, crit)
            }
            EnvStorage::Pooled(pool) => pool.reset_all(rng),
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

    /// Return the Half A / Half B env split index if async ping-pong stepping is supported.
    pub fn pingpong_split(&mut self) -> Option<usize> {
        self.ensure_pooled();
        if let EnvStorage::Pooled(pool) = &self.storage {
            if pool.bg_counts[1] > 0 && pool.split_env > 0 && pool.split_env < self.n_envs {
                return Some(pool.split_env);
            }
        }
        None
    }

    /// Launch Half B (`split_env..n_envs`) asynchronously on background workers.
    pub fn begin_step_half_b(&mut self, actions_b: &[f32], rng: &mut Rng) {
        if let EnvStorage::Pooled(pool) = &mut self.storage {
            assert_eq!(
                actions_b.len(),
                (self.n_envs - pool.split_env) * self.act_dim
            );
            pool.begin_step_half_b(actions_b, rng);
        } else {
            panic!("begin_step_half_b requires pooled VecEnv");
        }
    }

    /// Step Half A (`0..split_env`), wait for both halves, and return full-batch outputs.
    pub fn step_half_a_and_finish_b(
        &mut self,
        actions_a: &[f32],
        rng: &mut Rng,
    ) -> StepBatchCritic {
        if let EnvStorage::Pooled(pool) = &mut self.storage {
            assert_eq!(actions_a.len(), pool.split_env * self.act_dim);
            pool.step_half_a_and_finish_b(actions_a, rng)
        } else {
            panic!("step_half_a_and_finish_b requires pooled VecEnv");
        }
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
                return pool.step_batch(actions, rng);
            }
        }
        step_envs_with_critic(self.ensure_inline(), actions, rng, od, cod, ad)
    }

    /// Zero-allocation batched step writing directly into caller-owned buffers.
    pub fn step_batch_into(
        &mut self,
        actions: &[f32],
        rng: &mut Rng,
        parallel: bool,
        out_obs: &mut [f32],
        out_rew: &mut [f32],
        out_done: &mut [f32],
    ) {
        let n = self.n_envs;
        let od = self.obs_dim;
        let ad = self.act_dim;
        assert_eq!(actions.len(), n * ad, "VecEnv action batch size mismatch");
        assert_eq!(out_obs.len(), n * od);
        assert_eq!(out_rew.len(), n);
        assert_eq!(out_done.len(), n);
        if parallel {
            self.ensure_pooled();
            if let EnvStorage::Pooled(pool) = &mut self.storage {
                pool.step_batch_into(actions, rng, out_obs, out_rew, out_done);
                return;
            }
        }
        let envs = self.ensure_inline();
        for (i, e) in envs.iter_mut().enumerate() {
            let a = &actions[i * ad..(i + 1) * ad];
            let slot = &mut out_obs[i * od..(i + 1) * od];
            let (rew, term, trunc) = e.step_ex_into(a, slot);
            let done = term || trunc;
            out_rew[i] = rew;
            out_done[i] = if done { 1.0 } else { 0.0 };
            if done {
                e.reset_into(rng, slot);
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
        let slot = &mut next_obs[i * od..(i + 1) * od];
        let (rew, term, trunc) = envs[i].step_ex_into(a, slot);
        let done = term || trunc;
        rewards[i] = rew;
        dones[i] = if done { 1.0 } else { 0.0 };
        if done {
            if trunc && !term {
                if let Some(co) = envs[i].critic_obs() {
                    trunc_crit.push((i, co));
                }
                trunc_obs.push((i, slot.to_vec()));
            }
            envs[i].reset_into(rng, slot);
        }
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
    let mut obs = ve.reset_all(&mut rng);
    let n = ve.num_envs();
    let zero = vec![0.0f32; n * ve.act_dim()];
    let mut rew = vec![0.0f32; n];
    let mut done = vec![0.0f32; n];
    // Warm up the persistent pool before timing.
    if parallel {
        ve.step_batch_into(&zero, &mut rng, true, &mut obs, &mut rew, &mut done);
    }
    let t0 = Instant::now();
    let mut sink = 0.0f32;
    for _ in 0..batch_steps {
        ve.step_batch_into(&zero, &mut rng, parallel, &mut obs, &mut rew, &mut done);
        sink += obs[0];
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

    #[test]
    fn split_phase_rejects_out_of_order_calls_and_keeps_valid_step() {
        let mut pool = VecEnvPool::new(pendulums(4, 200), 3, 3, 1, 2);
        assert!(pool.bg_counts[1] > 0);
        let mut rng = Rng::new(77);
        let _ = pool.reset_all(&mut rng);
        let a = [0.1; 2];
        let b = [0.2; 2];
        assert!(catch_unwind(AssertUnwindSafe(|| {
            pool.step_half_a_and_finish_b(&a, &mut rng)
        }))
        .is_err());
        pool.begin_step_half_b(&b, &mut rng);
        assert!(catch_unwind(AssertUnwindSafe(|| {
            pool.begin_step_half_b(&b, &mut rng)
        }))
        .is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| { pool.reset_all(&mut rng) })).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| {
            pool.step_batch(&[0.0; 4], &mut rng)
        }))
        .is_err());
        let ((observations, rewards, _, _), _, _) = pool.step_half_a_and_finish_b(&a, &mut rng);
        assert_eq!((observations.len(), rewards.len()), (12, 4));
        assert!(observations.iter().chain(&rewards).all(|x| x.is_finite()));
        let _ = pool.step_batch(&[0.0; 4], &mut rng);
        // Drop must also drain a just-started Half B without corrupting the epoch.
        pool.begin_step_half_b(&b, &mut rng);
        drop(pool);
    }

    struct PanicStep(bool);
    impl Env for PanicStep {
        fn obs_dim(&self) -> usize {
            1
        }
        fn act_dim(&self) -> usize {
            1
        }
        fn act_bound(&self) -> Vec<f32> {
            vec![1.0]
        }
        fn reset(&mut self, _: &mut Rng) -> Vec<f32> {
            vec![0.0]
        }
        fn step(&mut self, _: &[f32]) -> (Vec<f32>, f32, bool) {
            assert!(!self.0, "injected simulator panic");
            (vec![1.0], 1.0, false)
        }
    }

    #[test]
    fn simulator_panics_finish_epoch_and_do_not_hang_shutdown() {
        for (bad_lane, split) in [(2, false), (2, true), (0, false), (0, true)] {
            let (tx, rx) = std::sync::mpsc::sync_channel(1);
            let join = std::thread::spawn(move || {
                let envs = (0..4)
                    .map(|i| Box::new(PanicStep(i == bad_lane)) as Box<dyn Env>)
                    .collect();
                let mut pool = VecEnvPool::new(envs, 1, 1, 1, 2);
                let mut rng = Rng::new(7);
                let _ = pool.reset_all(&mut rng);
                let failed = catch_unwind(AssertUnwindSafe(|| {
                    if split {
                        pool.begin_step_half_b(&[0.0; 2], &mut rng);
                        pool.step_half_a_and_finish_b(&[0.0; 2], &mut rng)
                    } else {
                        pool.step_batch(&[0.0; 4], &mut rng)
                    }
                }))
                .is_err();
                let poisoned = catch_unwind(AssertUnwindSafe(|| pool.reset_all(&mut rng))).is_err();
                drop(pool);
                tx.send((failed, poisoned)).unwrap();
            });
            assert_eq!(
                rx.recv_timeout(std::time::Duration::from_secs(3))
                    .expect("VecEnv step or shutdown hung"),
                (true, true),
                "panic at lane {bad_lane}, split={split}"
            );
            join.join().unwrap();
        }
    }

    #[test]
    fn pingpong_async_step_shapes_and_deterministic() {
        let run = || {
            let mut ve = VecEnv::new(pendulums(8, 200));
            let mut rng = Rng::new(77);
            let _ = ve.reset_all(&mut rng);
            let split = ve.pingpong_split().expect("8 envs should support pingpong");
            let mut out = Vec::new();
            for step in 0..10 {
                let act_b: Vec<f32> = (split..8)
                    .map(|i| ((i + step) as f32 * 0.1).sin())
                    .collect();
                let act_a: Vec<f32> = (0..split)
                    .map(|i| ((i + step) as f32 * 0.1).cos())
                    .collect();
                ve.begin_step_half_b(&act_b, &mut rng);
                let ((obs, rew, dones, _), _, _) = ve.step_half_a_and_finish_b(&act_a, &mut rng);
                assert_eq!(obs.len(), 8 * 3);
                assert_eq!(rew.len(), 8);
                assert_eq!(dones.len(), 8);
                out.extend_from_slice(&obs);
                out.extend_from_slice(&rew);
            }
            out
        };
        assert_eq!(run(), run());
    }
    #[derive(Default)]
    pub(crate) struct Asymmetric {
        step: usize,
        obs: f32,
    }

    impl Env for Asymmetric {
        fn obs_dim(&self) -> usize {
            1
        }
        fn act_dim(&self) -> usize {
            1
        }
        fn act_bound(&self) -> Vec<f32> {
            vec![1.]
        }
        fn critic_obs_dim(&self) -> usize {
            2
        }
        fn critic_obs(&self) -> Option<Vec<f32>> {
            Some(vec![self.obs, self.step as f32])
        }
        fn reset(&mut self, _: &mut Rng) -> Vec<f32> {
            self.obs = 0.;
            vec![self.obs]
        }
        fn step(&mut self, a: &[f32]) -> (Vec<f32>, f32, bool) {
            let (o, r, t, u) = self.step_ex(a);
            (o, r, t || u)
        }
        fn step_ex(&mut self, a: &[f32]) -> (Vec<f32>, f32, bool, bool) {
            self.step += 1;
            self.obs = self.step as f32 + a[0];
            (
                vec![self.obs],
                self.obs,
                self.step % 4 == 2,
                self.step.is_multiple_of(4),
            )
        }
    }

    fn parity(pingpong: bool) {
        let make = || {
            VecEnv::new(
                (0..8)
                    .map(|_| Box::<Asymmetric>::default() as Box<dyn Env>)
                    .collect(),
            )
        };
        let (mut a, mut b) = (make(), make());
        let (mut ra, mut rb) = (Rng::new(4), Rng::new(4));
        assert_eq!(
            a.reset_all_with_critic(&mut ra),
            b.reset_all_with_critic(&mut rb)
        );
        let split = pingpong.then(|| b.pingpong_split().unwrap());
        for step in 0..20 {
            let actions: [f32; 8] = std::array::from_fn(|i| (i + step) as f32 / 32.);
            let expected = a.step_batch_with_critic(&actions, &mut ra, pingpong);
            let actual = if let Some(n) = split {
                b.begin_step_half_b(&actions[n..], &mut rb);
                b.step_half_a_and_finish_b(&actions[..n], &mut rb)
            } else {
                b.step_batch_with_critic(&actions, &mut rb, true)
            };
            assert_eq!(actual, expected, "step {step}");
        }
    }
    #[test]
    fn step_batch_par_matches_sequential_across_timeouts_and_critic_obs() {
        parity(false)
    }
    #[test]
    fn pingpong_matches_sync_par_across_timeouts_and_critic_obs() {
        parity(true)
    }
    #[test]
    fn worker_pool_park_wake_stress() {
        let mut env = VecEnv::new(pendulums(8, 200));
        let mut rng = Rng::new(7);
        env.reset_all(&mut rng);
        env.step_batch_par(&[0.; 8], &mut rng);
        std::thread::sleep(std::time::Duration::from_millis(25));
        assert_eq!(env.step_batch_par(&[0.; 8], &mut rng).0.len(), 24);
    }
}
