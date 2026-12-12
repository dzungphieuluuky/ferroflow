//! Controller timestamps are integer ticks on one monotonic clock.
use gen_core::{check, same, PolicyError, Result, Rng};
pub fn chunk_actions(
    actions: &[f32],
    dim: usize,
    horizon: usize,
    stride: usize,
) -> Result<impl Iterator<Item = &[f32]>> {
    let size = horizon.checked_mul(dim).ok_or(PolicyError::Shape)?;
    check(size > 0 && stride > 0 && actions.len().is_multiple_of(dim))?;
    Ok(actions
        .windows(size)
        .step_by(stride.checked_mul(dim).ok_or(PolicyError::Shape)?))
}
pub fn pad_action_chunk(
    actions: &[f32],
    dim: usize,
    out: &mut [f32],
    valid: &mut [bool],
) -> Result<()> {
    check(dim > 0 && actions.len().is_multiple_of(dim) && actions.len() <= out.len())?;
    same(
        out.len(),
        &[dim.checked_mul(valid.len()).ok_or(PolicyError::Shape)?],
    )?;
    out[..actions.len()].copy_from_slice(actions);
    out[actions.len()..].fill(0.);
    let n = actions.len() / dim;
    valid[..n].fill(true);
    valid[n..].fill(false);
    Ok(())
}
pub fn slice_execution_horizon<'a>(
    actions: &'a [f32],
    valid: &[bool],
    ticks: usize,
) -> Result<&'a [f32]> {
    check(
        !valid.is_empty()
            && ticks > 0
            && ticks <= valid.len()
            && actions.len().is_multiple_of(valid.len())
            && !actions.is_empty(),
    )?;
    let n = valid[..ticks].iter().take_while(|&&v| v).count();
    Ok(&actions[..n * (actions.len() / valid.len())])
}
#[derive(Clone, Copy)]
pub struct Chunk<'a> {
    pub start: u64,
    pub actions: &'a [f32],
    pub valid: &'a [bool],
}
impl<'a> Chunk<'a> {
    pub fn at(self, tick: u64, dim: usize) -> Result<Option<&'a [f32]>> {
        same(
            self.actions.len(),
            &[self
                .valid
                .len()
                .checked_mul(dim)
                .ok_or(PolicyError::Shape)?],
        )?;
        let Some(i) = tick
            .checked_sub(self.start)
            .and_then(|v| usize::try_from(v).ok())
        else {
            return Ok(None);
        };
        Ok(if self.valid.get(i) == Some(&true) {
            Some(&self.actions[i * dim..][..dim])
        } else {
            None
        })
    }
}
/// Offsets in old and new chunks, then length of geometric intersection.
pub fn align_chunks(old: Chunk<'_>, new: Chunk<'_>) -> (usize, usize, usize) {
    let i = new
        .start
        .saturating_sub(old.start)
        .min(old.valid.len() as u64) as usize;
    let j = old
        .start
        .saturating_sub(new.start)
        .min(new.valid.len() as u64) as usize;
    (i, j, (old.valid.len() - i).min(new.valid.len() - j))
}
pub fn temporal_ensemble(
    chunks: &[Chunk<'_>],
    tick: u64,
    decay: f32,
    out: &mut [f32],
) -> Result<bool> {
    check(!out.is_empty() && decay >= 0. && decay.is_finite())?;
    out.fill(0.);
    let mut sum = 0.;
    let mut newest = 0;
    for &c in chunks {
        if c.at(tick, out.len())?.is_some() {
            newest = newest.max(c.start)
        }
    }
    for &c in chunks {
        if let Some(row) = c.at(tick, out.len())? {
            let w = (-decay * (newest - c.start) as f32).exp();
            sum += w;
            for (v, &a) in out.iter_mut().zip(row) {
                *v += w * a
            }
        }
    }
    if sum > 0. {
        for v in out {
            *v /= sum
        }
    }
    Ok(sum > 0.)
}
pub fn merge_action_chunks(
    chunks: &[Chunk<'_>],
    start: u64,
    decay: f32,
    out: &mut [f32],
    valid: &mut [bool],
) -> Result<()> {
    check(!valid.is_empty() && !out.is_empty() && out.len().is_multiple_of(valid.len()))?;
    for (i, row) in out.chunks_exact_mut(out.len() / valid.len()).enumerate() {
        valid[i] = temporal_ensemble(
            chunks,
            start.checked_add(i as u64).ok_or(PolicyError::Domain)?,
            decay,
            row,
        )?
    }
    Ok(())
}
/// Copy overlap, leaving externally supplied tail noise untouched.
pub fn warm_start_chunk(
    old: Chunk<'_>,
    start: u64,
    out: &mut [f32],
    mask: &mut [bool],
) -> Result<()> {
    check(!mask.is_empty() && !out.is_empty() && out.len().is_multiple_of(mask.len()))?;
    for (i, row) in out.chunks_exact_mut(out.len() / mask.len()).enumerate() {
        let a = old.at(
            start.checked_add(i as u64).ok_or(PolicyError::Domain)?,
            row.len(),
        )?;
        mask[i] = a.is_some();
        if let Some(x) = a {
            row.copy_from_slice(x)
        }
    }
    Ok(())
}
/// True where a valid prediction has already been committed to the actuator.
pub fn compute_overlap_mask(
    start: u64,
    committed_until: u64,
    valid: &[bool],
    out: &mut [bool],
) -> Result<()> {
    same(out.len(), &[valid.len()])?;
    for (i, m) in out.iter_mut().enumerate() {
        *m = valid[i] && (i as u64) < committed_until.saturating_sub(start)
    }
    Ok(())
}
pub fn compute_prefix_weights(committed: usize, overlap: usize, out: &mut [f32]) -> Result<()> {
    check(committed <= overlap && overlap <= out.len())?;
    for (i, w) in out.iter_mut().enumerate() {
        *w = if i < committed {
            1.
        } else if i >= overlap {
            0.
        } else {
            (overlap - i) as f32 / (overlap - committed + 1) as f32
        }
    }
    Ok(())
}
pub fn replan_chunk<P: gen_core::GenerativePolicy>(
    p: &P,
    c: &P::Condition,
    shape: gen_core::Shape,
    z: &[f32],
    cfg: &P::Config,
) -> Result<gen_core::SampleOutput> {
    p.sample_from_noise(c, shape, z, cfg)
}
/// Persistent worker with one outstanding plan. Polling never waits on inference.
pub struct Planner<I, O> {
    tx: std::sync::mpsc::SyncSender<I>,
    rx: std::sync::mpsc::Receiver<O>,
    busy: bool,
}
pub fn async_replan<I: Send + 'static, O: Send + 'static>(
    mut plan: impl FnMut(I) -> O + Send + 'static,
) -> Planner<I, O> {
    let (tx, inbox) = std::sync::mpsc::sync_channel(1);
    let (done, rx) = std::sync::mpsc::sync_channel(1);
    std::thread::spawn(move || {
        while let Ok(i) = inbox.recv() {
            if done.send(plan(i)).is_err() {
                break;
            }
        }
    });
    Planner {
        tx,
        rx,
        busy: false,
    }
}
impl<I, O> Planner<I, O> {
    pub fn request(&mut self, i: I) -> std::result::Result<(), std::sync::mpsc::TrySendError<I>> {
        if self.busy {
            return Err(std::sync::mpsc::TrySendError::Full(i));
        }
        self.tx.try_send(i)?;
        self.busy = true;
        Ok(())
    }
    pub fn poll(&mut self) -> std::result::Result<O, std::sync::mpsc::TryRecvError> {
        let o = self.rx.try_recv()?;
        self.busy = false;
        Ok(o)
    }
}
pub fn simulate_inference_delay(base_ticks: u32, jitter: u32, r: &mut Rng) -> u32 {
    let shift = ((2. * jitter as f64 + 1.) * r.uniform() as f64) as i64 - jitter as i64;
    (base_ticks as i64 + shift).clamp(0, u32::MAX as i64) as u32
}
/// RMS third difference of position commands per second cubed.
pub fn compute_action_jerk(x: &[f32], dim: usize, dt_seconds: f32) -> Result<f64> {
    check(
        dim > 0
            && x.len().is_multiple_of(dim)
            && x.len() / dim >= 4
            && dt_seconds > 0.
            && dt_seconds.is_finite(),
    )?;
    let mut sum = 0.;
    for i in 3 * dim..x.len() {
        let j = x[i] as f64 - 3. * x[i - dim] as f64 + 3. * x[i - 2 * dim] as f64
            - x[i - 3 * dim] as f64;
        sum += j * j
    }
    Ok((sum / (x.len() - 3 * dim) as f64).sqrt() / (dt_seconds as f64).powi(3))
}
