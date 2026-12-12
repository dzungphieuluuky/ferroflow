//! Low-dimensional trajectory utilities. Timestamps are monotone nanoseconds per episode.
use gen_core::{check, same, PolicyError, Result, Rng};
mod geometry;
pub use geometry::*;
#[derive(Debug)]
pub struct Window {
    pub observations: std::ops::Range<usize>,
    pub actions: std::ops::Range<usize>,
}
/// Uniform over valid anchors, including the current observation and action.
pub fn sample_trajectory_window(
    episode: &[u64],
    timestamps_ns: &[u64],
    history: usize,
    horizon: usize,
    rng: &mut Rng,
) -> Result<Window> {
    same(episode.len(), &[timestamps_ns.len()])?;
    check(history > 0 && horizon > 0 && history <= episode.len() && horizon <= episode.len())?;
    let mut start = 0;
    let mut count = 0;
    let mut picked = None;
    for i in 0..episode.len() {
        if i > 0 {
            if episode[i] != episode[i - 1] {
                start = i
            } else {
                check(timestamps_ns[i] > timestamps_ns[i - 1])?
            }
        }
        if i + 1 - start >= horizon && i + 1 - start - horizon + 1 >= history {
            count += 1;
            if rng.index(count) == 0 {
                let a = i + 1 - horizon;
                picked = Some(Window {
                    observations: a + 1 - history..a + 1,
                    actions: a..i + 1,
                })
            }
        }
    }
    picked.ok_or(PolicyError::Shape)
}
/// Affine per-axis statistics. For [-1,1] use midpoint and half-range.
pub struct Stats<'a> {
    pub center: &'a [f32],
    pub scale: &'a [f32],
}
fn transform(x: &[f32], stats: &Stats<'_>, out: &mut [f32], inverse: bool) -> Result<()> {
    let d = stats.center.len();
    same(d, &[stats.scale.len()])?;
    same(x.len(), &[out.len()])?;
    check(
        x.len().is_multiple_of(d)
            && stats.scale.iter().all(|&s| s > 0. && s.is_finite())
            && stats.center.iter().all(|s| s.is_finite()),
    )?;
    for (a, b) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
        for j in 0..d {
            let c = stats.center[j];
            let s = stats.scale[j];
            b[j] = if inverse {
                a[j] * s + c
            } else {
                (a[j] - c) / s
            }
        }
    }
    Ok(())
}
pub fn normalize_actions(x: &[f32], stats: &Stats<'_>, out: &mut [f32]) -> Result<()> {
    transform(x, stats, out, false)
}
pub fn denormalize_actions(x: &[f32], stats: &Stats<'_>, out: &mut [f32]) -> Result<()> {
    transform(x, stats, out, true)
}
/// Future achieved goals (including self), never crossing a contiguous episode.
pub fn relabel_goals(
    episode: &[u64],
    achieved: &[f32],
    out: &mut [f32],
    r: &mut Rng,
) -> Result<()> {
    same(achieved.len(), &[out.len()])?;
    check(!episode.is_empty() && out.len().is_multiple_of(episode.len()))?;
    let d = out.len() / episode.len();
    let mut end = episode.len();
    for i in (0..episode.len()).rev() {
        if i + 1 < episode.len() && episode[i] != episode[i + 1] {
            end = i + 1
        }
        let j = i + r.index(end - i);
        out[i * d..][..d].copy_from_slice(&achieved[j * d..][..d])
    }
    Ok(())
}
pub fn mix_offline_online_batches<T: Copy>(
    offline: &[T],
    online: &[T],
    fraction_offline: f32,
    r: &mut Rng,
    out: &mut [T],
) -> Result<()> {
    check(
        (0.0..=1.).contains(&fraction_offline)
            && (!offline.is_empty() || fraction_offline == 0.)
            && (!online.is_empty() || fraction_offline == 1.),
    )?;
    for o in out {
        let src = if r.uniform() < fraction_offline {
            offline
        } else {
            online
        };
        *o = src[r.index(src.len())]
    }
    Ok(())
}
