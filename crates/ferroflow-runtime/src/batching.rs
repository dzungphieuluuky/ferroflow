//! One engine owns one immutable model, sampler convention and tensor shape.
//! Mixed step counts share a forward pass via independent per-row clocks.
use super::{FlowInferencePolicy, SamplerScratch, TIME_DIM};
use std::collections::VecDeque;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    pub observation: usize,
    pub latent: usize,
    pub batch: usize,
}
impl Layout {
    pub(crate) fn width(self) -> usize {
        self.observation + TIME_DIM + self.latent
    }
    pub(crate) fn validate(self, slots: usize) -> Result<(), EngineError> {
        let width = self
            .observation
            .checked_add(self.latent)
            .and_then(|w| w.checked_add(TIME_DIM));
        if self.observation == 0
            || self.latent == 0
            || self.batch == 0
            || self.batch > slots
            || width
                .and_then(|w| w.checked_mul(slots))
                .is_none_or(|n| n > isize::MAX as usize / size_of::<f32>())
            || slots > isize::MAX as usize / size_of::<Slot>()
        {
            return Err(EngineError::Layout);
        }
        Ok(())
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineError {
    Layout,
    InvalidRequest,
    Full,
    IdExhausted,
    Runner(String),
}
impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for EngineError {}

/// Check FFIF layer connectivity and batch storage bounds before importing weights.
pub fn validate_model(policy: &FlowInferencePolicy, batch: usize) -> Result<Layout, EngineError> {
    policy.0.validate().map_err(|_| EngineError::Layout)?;
    let layout = Layout {
        observation: policy.obs_dim,
        latent: policy.chunk_dim,
        batch,
    };
    layout.validate(batch)?;
    if policy.layers.iter().any(|l| {
        l.out_dim
            .checked_mul(batch)
            .is_none_or(|n| n > isize::MAX as usize / 4)
    }) {
        return Err(EngineError::Layout);
    }
    Ok(layout)
}

/// A runner sees only live rows. Inputs are [latent | 8 time features | observation].
/// Fill every output lane before returning Ok. Failure leaves request clocks unchanged.
pub trait ModelRunner {
    /// Optional device integration of fresh equal-length Euler requests.
    /// On success write final latents and return true. False uses single-step evaluation.
    fn integrate_euler(
        &mut self,
        _rows: usize,
        _steps: usize,
        _input: &[f32],
        _out: &mut [f32],
    ) -> Result<bool, EngineError> {
        Ok(false)
    }

    fn layout(&self) -> Layout;
    fn evaluate(&mut self, rows: usize, input: &[f32], out: &mut [f32]) -> Result<(), EngineError>;
}
pub struct CpuRunner<'a> {
    policy: &'a FlowInferencePolicy,
    layout: Layout,
    scratch: SamplerScratch,
}
impl<'a> CpuRunner<'a> {
    pub fn new(policy: &'a FlowInferencePolicy, batch: usize) -> Result<Self, EngineError> {
        let layout = validate_model(policy, batch)?;
        Ok(Self {
            policy,
            layout,
            scratch: SamplerScratch::new(policy, batch),
        })
    }
}
impl ModelRunner for CpuRunner<'_> {
    fn layout(&self) -> Layout {
        self.layout
    }
    fn evaluate(&mut self, rows: usize, input: &[f32], out: &mut [f32]) -> Result<(), EngineError> {
        check_buffers(self.layout, rows, input, out)?;
        let input = if let Some(n) = &self.policy.obs_norm {
            let width = self.layout.width();
            let start = width - self.layout.observation;
            let buf = &mut self.scratch.cond_inp[..input.len()];
            for (src, dst) in input.chunks_exact(width).zip(buf.chunks_exact_mut(width)) {
                dst[..start].copy_from_slice(&src[..start]);
                n.normalize_into(&src[start..], &mut dst[start..]);
            }
            buf
        } else {
            input
        };
        self.policy.forward_layers(
            rows,
            input,
            out,
            &mut self.scratch.buf_a,
            &mut self.scratch.buf_b,
        );
        Ok(())
    }
}
pub fn check_buffers(l: Layout, rows: usize, x: &[f32], y: &[f32]) -> Result<(), EngineError> {
    l.validate(l.batch)?;
    if rows == 0 || rows > l.batch || x.len() != rows * l.width() || y.len() != rows * l.latent {
        return Err(EngineError::Layout);
    }
    Ok(())
}
/// An engine-local handle. A stale handle cannot cancel a recycled slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RequestId(u64);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Completed,
    Cancelled,
    NonFinite,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Completion {
    pub id: RequestId,
    pub tag: u64,
    pub steps: usize,
    pub outcome: Outcome,
}
#[derive(Clone, Copy, Debug)]
struct Slot {
    id: RequestId,
    tag: u64,
    integrated: bool,
    step: usize,
    steps: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Admission {
    /// Immediately refill vacancies before each step.
    Continuous,
    /// Hold vacancies until the entire wave retires. Finished rows do no more work.
    Static,
}
/// FIFO admission. Pending, active and unread terminal entries share one hard cap.
pub struct RequestScheduler {
    admission: Admission,
    pending: VecDeque<usize>,
    active: Vec<usize>,
    ready: VecDeque<(usize, Outcome)>,
    free: Vec<usize>,
    slots: Vec<Slot>,
    next: u64,
    batch: usize,
}
impl RequestScheduler {
    fn new(capacity: usize, batch: usize, admission: Admission) -> Self {
        Self {
            admission,
            pending: VecDeque::with_capacity(capacity),
            active: Vec::with_capacity(batch),
            ready: VecDeque::with_capacity(capacity),
            free: (0..capacity).rev().collect(),
            slots: vec![
                Slot {
                    id: RequestId(0),
                    tag: 0,
                    integrated: false,
                    step: 0,
                    steps: 0,
                };
                capacity
            ],
            next: 0,
            batch,
        }
    }
    pub fn pending(&self) -> usize {
        self.pending.len()
    }
    pub fn active(&self) -> usize {
        self.active.len()
    }
    pub fn ready(&self) -> usize {
        self.ready.len()
    }
    pub fn available(&self) -> usize {
        self.free.len()
    }
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }
    fn admit(&mut self) {
        if self.admission == Admission::Static && !self.active.is_empty() {
            return;
        }
        while self.active.len() < self.batch {
            let Some(i) = self.pending.pop_front() else {
                break;
            };
            self.active.push(i);
        }
    }
    fn cancel(&mut self, id: RequestId) -> bool {
        let find = |&i: &usize| self.slots[i].id == id;
        let i = if let Some(k) = self.active.iter().position(find) {
            self.active.swap_remove(k)
        } else if let Some(k) = self.pending.iter().position(find) {
            self.pending.remove(k).unwrap()
        } else {
            return false;
        };
        self.ready.push_back((i, Outcome::Cancelled));
        true
    }
}

/// Flat persistent state per slot and dense staging scratch per active row.
pub struct GenerativeStatePool {
    layout: Layout,
    observations: Vec<f32>,
    latents: Vec<f32>,
    input: Vec<f32>,
    output: Vec<f32>,
    freqs: [f32; TIME_DIM / 2],
}
impl GenerativeStatePool {
    fn new(l: Layout, capacity: usize) -> Self {
        Self {
            layout: l,
            observations: vec![0.; capacity * l.observation],
            latents: vec![0.; capacity * l.latent],
            input: vec![0.; l.batch * l.width()],
            output: vec![0.; l.batch * l.latent],
            freqs: super::time_frequencies(),
        }
    }
    /// Numeric payload only, excluding model, queue metadata and backend storage.
    pub fn bytes(&self) -> usize {
        (self.observations.capacity()
            + self.latents.capacity()
            + self.input.capacity()
            + self.output.capacity()
            + self.freqs.len())
            * size_of::<f32>()
    }
    fn gather(&mut self, s: &RequestScheduler, rule: &impl SamplingRule) -> (usize, Option<usize>) {
        let mut rows = 0;
        let mut steps = None;
        let l = self.layout;
        for (row, &i) in self
            .input
            .chunks_exact_mut(l.width())
            .zip(s.active.iter().filter(|&&i| !s.slots[i].integrated))
        {
            let slot = s.slots[i];
            if rows == 0 {
                steps = Some(slot.steps);
            }
            if slot.step != 0 || steps != Some(slot.steps) {
                steps = None;
            }
            rows += 1;
            let t = rule.time(slot.step, slot.steps);
            row[..l.latent].copy_from_slice(&self.latents[i * l.latent..][..l.latent]);
            row[l.latent..l.latent + TIME_DIM]
                .copy_from_slice(&super::time_features(t, &self.freqs));
            row[l.latent + TIME_DIM..]
                .copy_from_slice(&self.observations[i * l.observation..][..l.observation]);
        }
        (rows, steps)
    }
}

/// Defines one model evaluation per sampling step. The index is zero-based.
/// Use independent engines for distinct weights, layouts or rules.
pub trait SamplingRule {
    fn is_euler(&self) -> bool {
        false
    }
    fn supports(&self, steps: usize) -> bool;
    fn time(&self, index: usize, steps: usize) -> f32;
    fn advance(&self, index: usize, steps: usize, state: &mut [f32], prediction: &[f32]);
}

pub struct Euler;
impl SamplingRule for Euler {
    fn is_euler(&self) -> bool {
        true
    }
    fn supports(&self, _: usize) -> bool {
        true
    }
    fn time(&self, index: usize, steps: usize) -> f32 {
        index as f32 * (1. / steps as f32)
    }
    fn advance(&self, _: usize, steps: usize, state: &mut [f32], prediction: &[f32]) {
        let dt = 1. / steps as f32;
        for (a, &b) in state.iter_mut().zip(prediction) {
            *a += b * dt
        }
    }
}

/// A bounded single-owner engine. Interleave submit, tick, cancel and poll.
pub struct InferenceEngine<R, S = Euler> {
    rule: S,
    runner: R,
    scheduler: RequestScheduler,
    pool: GenerativeStatePool,
}
impl<R: ModelRunner> InferenceEngine<R> {
    pub fn new(runner: R, capacity: usize, admission: Admission) -> Result<Self, EngineError> {
        Self::with_rule(runner, capacity, admission, Euler)
    }
}
impl<R: ModelRunner, S: SamplingRule> InferenceEngine<R, S> {
    pub fn with_rule(
        runner: R,
        capacity: usize,
        admission: Admission,
        rule: S,
    ) -> Result<Self, EngineError> {
        let l = runner.layout();
        Self::from_layout(runner, capacity, admission, rule, l)
    }
}
impl<R, S: SamplingRule> InferenceEngine<R, S> {
    fn from_layout(
        runner: R,
        capacity: usize,
        admission: Admission,
        rule: S,
        l: Layout,
    ) -> Result<Self, EngineError> {
        l.validate(capacity)?;
        Ok(Self {
            runner,
            rule,
            scheduler: RequestScheduler::new(capacity, l.batch, admission),
            pool: GenerativeStatePool::new(l, capacity),
        })
    }
    pub fn scheduler(&self) -> &RequestScheduler {
        &self.scheduler
    }
    pub fn pool(&self) -> &GenerativeStatePool {
        &self.pool
    }
    pub fn into_runner(self) -> R {
        self.runner
    }
    /// Copies inputs into an owned slot. Full means the caller retains the request.
    pub fn submit(
        &mut self,
        tag: u64,
        obs: &[f32],
        noise: &[f32],
        steps: usize,
    ) -> Result<RequestId, EngineError> {
        let p = &mut self.pool;
        let l = p.layout;
        if obs.len() != l.observation
            || noise.len() != l.latent
            || steps == 0
            || steps > 1 << 24
            || !self.rule.supports(steps)
            || !obs.iter().chain(noise).all(|x| x.is_finite())
        {
            return Err(EngineError::InvalidRequest);
        }
        let s = &mut self.scheduler;
        let next = s.next.checked_add(1).ok_or(EngineError::IdExhausted)?;
        let i = s.free.pop().ok_or(EngineError::Full)?;
        s.next = next;
        let id = RequestId(next);
        s.slots[i] = Slot {
            id,
            tag,
            integrated: false,
            step: 0,
            steps,
        };
        p.latents[i * l.latent..][..l.latent].copy_from_slice(noise);
        p.observations[i * l.observation..][..l.observation].copy_from_slice(obs);
        s.pending.push_back(i);
        Ok(id)
    }
    /// Cancellation between ticks produces one terminal event, just like completion.
    pub fn cancel(&mut self, id: RequestId) -> bool {
        self.scheduler.cancel(id)
    }
    /// Advance every admitted request by exactly one sampling step. Returns rows advanced.
    pub fn tick(&mut self) -> Result<usize, EngineError>
    where
        R: ModelRunner,
    {
        let s = &mut self.scheduler;
        s.admit();
        let rows = s.active.len();
        if rows == 0 {
            return Ok(0);
        }
        let p = &mut self.pool;
        let l = p.layout;
        let (mut pending, steps) = p.gather(s, &self.rule);
        let input = &p.input[..pending * l.width()];
        let output = &mut p.output[..pending * l.latent];
        let integrated = match steps {
            Some(k) if self.rule.is_euler() => {
                self.runner.integrate_euler(pending, k, input, output)?
            }
            _ => false,
        };
        if pending > 0 && !integrated {
            self.runner.evaluate(pending, input, output)?;
        }
        // Traverse backwards so swap_remove never changes a row still to be processed.
        for row in (0..rows).rev() {
            let i = s.active[row];
            let slot = &mut s.slots[i];
            let x = &mut p.latents[i * l.latent..][..l.latent];
            // Device-completed rows retain their logical clocks for cancellation and admission.
            if !slot.integrated {
                pending -= 1;
                let v = &output[pending * l.latent..][..l.latent];
                if integrated {
                    x.copy_from_slice(v);
                    slot.integrated = true;
                } else {
                    self.rule.advance(slot.step, slot.steps, x, v);
                }
            }
            slot.step += 1;
            let outcome = if !x.iter().all(|v| v.is_finite()) {
                Outcome::NonFinite
            } else if slot.step == slot.steps {
                Outcome::Completed
            } else {
                continue;
            };
            s.active.swap_remove(row);
            s.ready.push_back((i, outcome));
        }
        Ok(rows)
    }
    /// Drain one terminal event. Only completed events write actions.
    /// A wrong-size destination leaves the event queued.
    pub fn poll(&mut self, out: &mut [f32]) -> Result<Option<Completion>, EngineError> {
        let s = &mut self.scheduler;
        let Some(&(i, outcome)) = s.ready.front() else {
            return Ok(None);
        };
        if outcome == Outcome::Completed {
            let n = self.pool.layout.latent;
            if out.len() != n {
                return Err(EngineError::Layout);
            }
            out.copy_from_slice(&self.pool.latents[i * n..][..n]);
        }
        s.ready.pop_front();
        s.free.push(i);
        let slot = s.slots[i];
        Ok(Some(Completion {
            id: slot.id,
            tag: slot.tag,
            steps: slot.step,
            outcome,
        }))
    }
}
