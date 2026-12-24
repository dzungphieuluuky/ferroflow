//! Shared clipped double-Q regression for SAC, TD3 and QF3.
use crate::{
    env::Rng,
    mlp::{Activation, Net, NetScratch},
    replay::ReplayBatch,
};
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

#[repr(align(64))]
struct PairShared {
    epoch: AtomicU64,
    done: AtomicU64,
    shutdown: AtomicBool,
    parked: AtomicUsize,
    park_lock: Mutex<()>,
    park_cv: Condvar,
    task_fn: UnsafeCell<Option<fn(*mut u8)>>,
    task_arg: UnsafeCell<*mut u8>,
}

// SAFETY: Strict single-producer epoch protocol: caller writes `task_fn`/`task_arg` only while
// worker is quiescent (`done == epoch`), publishes via `epoch.store(Release)`, and waits for
// `done.load(Acquire) == epoch` (even on unwind via `WaitGuard`) before touching stack state.
unsafe impl Send for PairShared {}
unsafe impl Sync for PairShared {}

/// Persistent 1-worker lock-free pair executor eliminating per-step `std::thread::scope` spawns.
pub(crate) struct PairRunner {
    shared: Arc<PairShared>,
    join: Option<JoinHandle<()>>,
    epoch: u64,
}

impl PairRunner {
    pub fn new() -> Self {
        let shared = Arc::new(PairShared {
            epoch: AtomicU64::new(0),
            done: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            parked: AtomicUsize::new(0),
            park_lock: Mutex::new(()),
            park_cv: Condvar::new(),
            task_fn: UnsafeCell::new(None),
            task_arg: UnsafeCell::new(std::ptr::null_mut()),
        });
        let sh = Arc::clone(&shared);
        let join = std::thread::spawn(move || {
            let mut local_epoch = 0u64;
            loop {
                let target = local_epoch + 1;
                let mut spins = 0u32;
                while sh.epoch.load(Ordering::Acquire) < target {
                    if spins < 4000 {
                        std::hint::spin_loop();
                        spins += 1;
                    } else {
                        sh.parked.fetch_add(1, Ordering::SeqCst);
                        let mut g = sh.park_lock.lock().unwrap();
                        while sh.epoch.load(Ordering::Acquire) < target {
                            g = sh.park_cv.wait(g).unwrap();
                        }
                        drop(g);
                        sh.parked.fetch_sub(1, Ordering::Relaxed);
                        break;
                    }
                }
                local_epoch = target;
                if sh.shutdown.load(Ordering::Relaxed) {
                    sh.done.store(local_epoch, Ordering::Release);
                    break;
                }
                // SAFETY: caller published valid function pointer + stack pointer and will wait for `done`.
                unsafe {
                    if let Some(f) = *sh.task_fn.get() {
                        f(*sh.task_arg.get());
                    }
                }
                sh.done.store(local_epoch, Ordering::Release);
            }
        });
        Self {
            shared,
            join: Some(join),
            epoch: 0,
        }
    }

    /// Run `fa` on the calling thread concurrently with `fb` on the persistent worker thread.
    pub fn join<A, B, FA, FB>(&mut self, fa: FA, fb: FB) -> (A, B)
    where
        FA: FnOnce() -> A,
        FB: FnOnce() -> B + Send,
        B: Send,
    {
        struct Task<FB, B> {
            f: Option<FB>,
            out: MaybeUninit<B>,
        }
        fn trampoline<FB: FnOnce() -> B, B>(ptr: *mut u8) {
            // SAFETY: `ptr` points to a live `Task<FB, B>` on the caller's stack for the duration of the epoch.
            unsafe {
                let task = &mut *(ptr as *mut Task<FB, B>);
                let f = task.f.take().unwrap();
                task.out.write(f());
            }
        }
        struct WaitGuard<'a> {
            shared: &'a PairShared,
            target: u64,
        }
        impl Drop for WaitGuard<'_> {
            fn drop(&mut self) {
                while self.shared.done.load(Ordering::Acquire) < self.target {
                    std::hint::spin_loop();
                }
            }
        }

        let mut task = Task {
            f: Some(fb),
            out: MaybeUninit::uninit(),
        };
        let next = self.epoch + 1;
        // SAFETY: worker is quiescent (`done == self.epoch`); `WaitGuard` guarantees we wait before `task` drops.
        unsafe {
            *self.shared.task_fn.get() = Some(trampoline::<FB, B>);
            *self.shared.task_arg.get() = (&mut task as *mut Task<FB, B>).cast::<u8>();
        }
        self.epoch = next;
        self.shared.epoch.store(next, Ordering::SeqCst);
        if self.shared.parked.load(Ordering::SeqCst) > 0 {
            let _g = self.shared.park_lock.lock().unwrap();
            self.shared.park_cv.notify_one();
        }
        let guard = WaitGuard {
            shared: &self.shared,
            target: next,
        };
        let a = fa();
        drop(guard);
        // SAFETY: `guard` observed `done == next` (Acquire), so `task.out` is initialized.
        let b = unsafe { task.out.assume_init() };
        (a, b)
    }
}

impl Drop for PairRunner {
    fn drop(&mut self) {
        if let Some(j) = self.join.take() {
            self.shared.shutdown.store(true, Ordering::Relaxed);
            self.epoch += 1;
            self.shared.epoch.store(self.epoch, Ordering::SeqCst);
            if self.shared.parked.load(Ordering::SeqCst) > 0 {
                let _g = self.shared.park_lock.lock().unwrap();
                self.shared.park_cv.notify_one();
            }
            let _ = j.join();
        }
    }
}

pub(crate) struct TwinQ {
    pub online: [Net; 2],
    targets: [Net; 2],
    scratch: Option<[NetScratch; 2]>,
    scratch_batch: usize,
    next_sa: Vec<f32>,
    grads: [Vec<f32>; 2],
    pub runner: Option<PairRunner>,
    optimizers: [crate::mlp::Adam; 2],
}
impl TwinQ {
    pub fn new_with_arch(
        rng: &mut Rng,
        input: usize,
        hidden: usize,
        act: Activation,
        layer_norm: bool,
    ) -> Self {
        let online = std::array::from_fn(|_| {
            Net::new_with_act(rng, &[input, hidden, hidden, 1], act).with_layer_norm(layer_norm)
        });
        Self {
            targets: online.clone(),
            online,
            scratch: None,
            scratch_batch: 0,
            next_sa: Vec::new(),
            grads: [Vec::new(), Vec::new()],
            runner: (hidden >= 128).then(PairRunner::new),
            optimizers: Default::default(),
        }
    }
    pub fn update(
        &mut self,
        batch: &ReplayBatch,
        next: &[f32],
        gamma: f32,
        lr: f32,
        adjust: impl Fn(usize, f32) -> f32,
    ) {
        self.update_inner(batch, next, gamma, lr, None, adjust);
    }
    /// Fused Q-network update + Polyak target update in a single parameter pass.
    pub fn update_and_polyak(
        &mut self,
        batch: &ReplayBatch,
        next: &[f32],
        gamma: f32,
        lr: f32,
        tau: f32,
        adjust: impl Fn(usize, f32) -> f32,
    ) {
        self.update_inner(batch, next, gamma, lr, Some(tau), adjust);
    }
    fn update_inner(
        &mut self,
        batch: &ReplayBatch,
        next: &[f32],
        gamma: f32,
        lr: f32,
        polyak_tau: Option<f32>,
        adjust: impl Fn(usize, f32) -> f32,
    ) {
        let b = batch.rew.len();
        let od = batch.obs.len() / b;
        let ad = batch.act.len() / b;
        let sad = od + ad;
        if self.scratch_batch < b {
            self.scratch = Some([
                NetScratch::new(&self.online[0], b),
                NetScratch::new(&self.online[1], b),
            ]);
            self.scratch_batch = b;
            self.grads[0].resize(b, 0.0);
            self.grads[1].resize(b, 0.0);
        }
        self.next_sa.resize(b * sad, 0.0);
        concat_obs_act_into(&batch.next_obs, next, &mut self.next_sa, b, od, ad);
        let next_sa = &self.next_sa[..b * sad];
        let [t0, t1] = &self.targets;
        let (mut targets, other) = if let Some(runner) = self.runner.as_mut() {
            runner.join(
                || t0.forward_eval(next_sa, b),
                || t1.forward_eval(next_sa, b),
            )
        } else {
            (t0.forward_eval(next_sa, b), t1.forward_eval(next_sa, b))
        };
        for (i, t) in targets.iter_mut().enumerate() {
            *t = batch.rew[i] + gamma * (1. - batch.done[i]) * adjust(i, t.min(other[i]));
        }
        let sa = &batch.sa;
        let [a0, a1] = &mut self.optimizers;
        let step_one = |opt: &mut crate::mlp::Adam,
                        net: &mut Net,
                        tgt: &mut Net,
                        sc: &mut NetScratch,
                        grad: &mut [f32]| {
            let pred = net.forward_with_scratch(sa, b, sc);
            let inv_b = 2.0 / b as f32;
            for ((g, &p), &t) in grad.iter_mut().zip(pred).zip(&targets) {
                *g = (p - t) * inv_b;
            }
            net.backward_with_scratch(sa, b, grad, sc);
            if let Some(tau) = polyak_tau {
                opt.step_polyak(net, tgt, lr, tau);
            } else {
                opt.step_zero(net, lr, 0.);
            }
        };
        let [o0, o1] = &mut self.online;
        let [t0, t1] = &mut self.targets;
        let [sc0, sc1] = self.scratch.as_mut().unwrap();
        let [g0, g1] = &mut self.grads;
        if let Some(runner) = self.runner.as_mut() {
            runner.join(
                || step_one(a0, o0, t0, sc0, &mut g0[..b]),
                || step_one(a1, o1, t1, sc1, &mut g1[..b]),
            );
        } else {
            step_one(a0, o0, t0, sc0, &mut g0[..b]);
            step_one(a1, o1, t1, sc1, &mut g1[..b]);
        }
    }
    pub fn polyak(&mut self, tau: f32) {
        for (target, online) in self.targets.iter_mut().zip(&self.online) {
            target.polyak_from(online, tau);
        }
    }
}
pub(crate) fn concat_obs_act_into(
    obs: &[f32],
    act: &[f32],
    out: &mut [f32],
    batch: usize,
    od: usize,
    ad: usize,
) {
    let sad = od + ad;
    for k in 0..batch {
        let base = k * sad;
        out[base..base + od].copy_from_slice(&obs[k * od..(k + 1) * od]);
        out[base + od..base + sad].copy_from_slice(&act[k * ad..(k + 1) * ad]);
    }
}
pub(crate) fn concat_obs_act(
    obs: &[f32],
    act: &[f32],
    batch: usize,
    od: usize,
    ad: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * (od + ad)];
    concat_obs_act_into(obs, act, &mut out, batch, od, ad);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn pair_runner_join_and_stress() {
        let mut runner = PairRunner::new();
        for i in 0..500 {
            let v = vec![i as f32; 16];
            let (sum, mut copy) = runner.join(|| v.iter().sum::<f32>(), || v.clone());
            assert_eq!(sum, (16 * i) as f32);
            assert_eq!(copy.pop(), Some(i as f32));
            assert_eq!(copy, v[..15]);
        }
    }

    #[test]
    fn pair_runner_parks_wakes_and_drops_cleanly() {
        let mut runner = PairRunner::new();
        for i in 0..2 {
            assert_eq!(runner.join(|| i, || i + 1), (i, i + 1));
            std::thread::sleep(Duration::from_millis(25));
        }
        drop(runner);
    }

    #[test]
    fn pair_runner_wait_guard_survives_caller_panic() {
        let mut runner = PairRunner::new();
        let mut finished = false;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            runner.join(
                || panic!("caller panic"),
                || {
                    std::thread::sleep(Duration::from_millis(5));
                    finished = true;
                    42usize
                },
            );
        }));
        assert!(result.is_err());
        assert!(finished);
        drop(runner);
    }

    #[test]
    fn twinq_parallel_matches_serial_exact() {
        let make = || TwinQ::new_with_arch(&mut Rng::new(1), 6, 128, Activation::Elu, true);
        let (mut serial, mut parallel) = (make(), make());
        serial.runner = None;
        assert!(parallel.runner.is_some());
        let mut batch = ReplayBatch::with_capacity(32, 4, 2);
        let mut rng = Rng::new(2);
        for field in [
            &mut batch.obs,
            &mut batch.act,
            &mut batch.next_obs,
            &mut batch.rew,
        ] {
            field.fill_with(|| rng.normal());
        }
        concat_obs_act_into(&batch.obs, &batch.act, &mut batch.sa, 32, 4, 2);
        let compare = |a: &TwinQ, b: &TwinQ| {
            for (x, y) in a
                .online
                .iter()
                .chain(&a.targets)
                .zip(b.online.iter().chain(&b.targets))
            {
                assert!(x.test_params().eq(y.test_params()));
            }
        };
        for _ in 0..5 {
            for q in [&mut serial, &mut parallel] {
                q.update(&batch, &batch.act, 0.99, 0.001, |_, v| v);
            }
            compare(&serial, &parallel);
            for q in [&mut serial, &mut parallel] {
                q.update_and_polyak(&batch, &batch.act, 0.99, 0.001, 0.05, |_, v| v);
            }
            compare(&serial, &parallel);
        }
    }
}
