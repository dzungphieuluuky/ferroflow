//! Callback-based training, no assumption about model or optimizer.
use gen_core::{check, same, Result};
pub use gen_objectives::distillation_loss as score_distillation_loss;
/// Generate detached teacher targets and call a student optimizer with the same noise.
pub fn distill_teacher(
    noises: &[f32],
    target: &mut [f32],
    mut teacher: impl FnMut(&[f32], &mut [f32]) -> Result<()>,
    mut update: impl FnMut(&[f32], &[f32]) -> Result<f32>,
) -> Result<f64> {
    check(!target.is_empty() && !noises.is_empty() && noises.len().is_multiple_of(target.len()))?;
    let mut sum = 0.;
    for z in noises.chunks_exact(target.len()) {
        teacher(z, target)?;
        let loss = update(z, target)?;
        check(loss.is_finite())?;
        sum += loss as f64
    }
    Ok(sum / (noises.len() / target.len()) as f64)
}
/// Callback trains the shorter sampler then promotes it to teacher.
pub fn progressive_distillation(
    mut steps: usize,
    mut train_and_promote: impl FnMut(usize, usize) -> Result<()>,
) -> Result<()> {
    check(steps > 0)?;
    while steps > 1 {
        let next = steps.div_ceil(2);
        train_and_promote(steps, next)?;
        steps = next
    }
    Ok(())
}
/// Biased Gaussian MMD squared and exact derivative w.r.t. the student rows.
pub fn distribution_matching_loss(
    x: &[f32],
    y: &[f32],
    d: usize,
    sigma: f64,
    grad: &mut [f32],
) -> Result<f64> {
    same(x.len(), &[grad.len()])?;
    check(
        d > 0
            && x.len().is_multiple_of(d)
            && !y.is_empty()
            && y.len().is_multiple_of(d)
            && sigma > 0.
            && sigma.is_finite()
            && x.iter().all(|v| v.is_finite())
            && y.iter().all(|v| v.is_finite()),
    )?;
    let n = (x.len() / d) as f64;
    let m = (y.len() / d) as f64;
    let inv = 1. / (sigma * sigma);
    let kernel = |a: &[f32], b: &[f32]| {
        (-0.5
            * a.iter()
                .zip(b)
                .map(|(&u, &v)| ((u as f64 - v as f64) / sigma).powi(2))
                .sum::<f64>())
        .exp()
    };
    let mut loss = 0.;
    grad.fill(0.);
    for (a, g) in x.chunks_exact(d).zip(grad.chunks_exact_mut(d)) {
        for (set, weight, scale) in [(x, 1. / (n * n), 1.), (y, -1. / (n * m), 2.)] {
            for b in set.chunks_exact(d) {
                let k = weight * kernel(a, b);
                loss += scale * k;
                if k == 0. {
                    continue;
                }
                for j in 0..d {
                    let delta = (b[j] as f64 - a[j] as f64) / sigma;
                    let step = if inv.is_finite() {
                        2. * inv * k * (b[j] as f64 - a[j] as f64)
                    } else if delta == 0. {
                        0.
                    } else {
                        2. * (k / sigma) * delta
                    };
                    g[j] += step as f32;
                }
            }
        }
    }
    for a in y.chunks_exact(d) {
        for b in y.chunks_exact(d) {
            loss += kernel(a, b) / (m * m)
        }
    }
    check(loss.is_finite() && grad.iter().all(|v| v.is_finite()))?;
    Ok(loss)
}
/// Richardson error estimate for the finer of two nested grids.
pub fn estimate_sampling_error(coarse: &[f32], fine: &[f32], order: i32) -> Result<f64> {
    same(fine.len(), &[coarse.len()])?;
    check((1..=32).contains(&order))?;
    let mse = coarse
        .iter()
        .zip(fine)
        .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
        .sum::<f64>()
        / fine.len() as f64;
    Ok(mse.sqrt() / (2f64.powi(order) - 1.))
}
pub fn estimate_policy_uncertainty(samples: &[f32], d: usize) -> Result<f64> {
    check(d > 0 && samples.len().is_multiple_of(d) && samples.len() / d >= 2)?;
    let mut sum = 0.;
    for j in 0..d {
        let mut mean = 0.;
        for (i, row) in samples.chunks_exact(d).enumerate() {
            let delta = row[j] as f64 - mean;
            mean += delta / (i + 1) as f64;
            sum += delta * (row[j] as f64 - mean)
        }
    }
    Ok(sum / (samples.len() - d) as f64)
}
pub fn select_sampling_steps(
    uncertainty: f64,
    thresholds: &[f64],
    nfe_budget: usize,
    cost: usize,
) -> Result<usize> {
    check(
        cost > 0
            && nfe_budget >= cost
            && uncertainty.is_finite()
            && uncertainty >= 0.
            && thresholds.is_sorted()
            && thresholds.iter().all(|&v| v.is_finite() && v >= 0.),
    )?;
    Ok((1 + thresholds.partition_point(|&v| v <= uncertainty)).min(nfe_budget / cost))
}
pub fn early_exit(steps: usize, minimum: usize, error: f64, tolerance: f64) -> bool {
    steps >= minimum
        && error.is_finite()
        && tolerance.is_finite()
        && error >= 0.
        && error <= tolerance
}
/// Return nondominated (latency_ms,quality) in ascending latency order.
pub fn compute_quality_latency_frontier(points: &[(f64, f64)]) -> Result<Vec<(f64, f64)>> {
    check(
        points
            .iter()
            .all(|&(l, q)| l.is_finite() && q.is_finite() && l >= 0.),
    )?;
    let mut p = points.to_vec();
    p.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(b.1.total_cmp(&a.1)));
    let mut best = f64::NEG_INFINITY;
    p.retain(|&(_, q)| {
        if q <= best {
            return false;
        }
        best = q;
        true
    });
    Ok(p)
}
