//! Empirical metrics. Rows are independent samples with d flattened features.
use gen_core::{check, same, Result, Rng};
fn squared(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x as f64 - y as f64).powi(2))
        .sum()
}
fn rows(x: &[f32], d: usize) -> Result<std::slice::ChunksExact<'_, f32>> {
    check(d > 0 && !x.is_empty() && x.len().is_multiple_of(d) && x.iter().all(|v| v.is_finite()))?;
    Ok(x.chunks_exact(d))
}
fn pairs(x: &[f32], y: &[f32], d: usize, k: impl Fn(f64) -> f64) -> Result<f64> {
    let a = rows(x, d)?;
    let b = rows(y, d)?;
    let count = a.len() as f64 * b.len() as f64;
    let mut sum = 0.;
    for u in a {
        for v in b.clone() {
            sum += k(squared(u, v))
        }
    }
    Ok(sum / count)
}
/// Biased empirical Gaussian-kernel MMD (square root).
pub fn compute_mmd(x: &[f32], y: &[f32], d: usize, bandwidth: f64) -> Result<f64> {
    check(bandwidth.is_finite() && bandwidth > 0.)?;
    let k = |v: f64| (-0.5 * (v.sqrt() / bandwidth).powi(2)).exp();
    let mmd2 = pairs(x, x, d, k)? + pairs(y, y, d, k)? - 2. * pairs(x, y, d, k)?;
    check(mmd2.is_finite())?;
    Ok(mmd2.max(0.).sqrt())
}
pub fn compute_energy_distance(x: &[f32], y: &[f32], d: usize) -> Result<f64> {
    Ok(
        (2. * pairs(x, y, d, f64::sqrt)? - pairs(x, x, d, f64::sqrt)? - pairs(y, y, d, f64::sqrt)?)
            .max(0.)
            .sqrt(),
    )
}
pub fn compute_action_diversity(x: &[f32], d: usize) -> Result<f64> {
    let n = rows(x, d)?.len();
    check(n > 1)?;
    Ok(pairs(x, x, d, f64::sqrt)? * n as f64 / (n - 1) as f64)
}
pub fn evaluate_noise_sensitivity(a: &[f32], b: &[f32], z: &[f32], w: &[f32]) -> Result<f64> {
    same(a.len(), &[b.len()])?;
    same(z.len(), &[w.len()])?;
    let denom = squared(z, w);
    check(denom > 0.)?;
    Ok((squared(a, b) / denom).sqrt())
}
#[derive(Debug)]
pub struct Coverage {
    pub covered: usize,
    pub valid: usize,
    pub counts: Vec<usize>,
}
/// Radius-based proxy around supplied prototypes. Nearest center owns each sample.
pub fn evaluate_multimodality(
    x: &[f32],
    centers: &[f32],
    d: usize,
    radius: f64,
) -> Result<Coverage> {
    check(radius >= 0. && radius.is_finite())?;
    let modes = rows(centers, d)?;
    let mut counts = vec![0; modes.len()];
    for a in rows(x, d)? {
        let (i, r) = modes
            .clone()
            .enumerate()
            .map(|(i, b)| (i, squared(a, b)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        if r <= radius * radius {
            counts[i] += 1
        }
    }
    Ok(Coverage {
        covered: counts.iter().filter(|&&v| v > 0).count(),
        valid: counts.iter().sum(),
        counts,
    })
}
/// Equal mixture of isotropic Gaussians with known centers.
pub fn synthetic_modes(
    rng: &mut Rng,
    centers: &[f32],
    d: usize,
    std: f32,
    out: &mut [f32],
) -> Result<()> {
    let n = rows(centers, d)?.len();
    check(std >= 0. && std.is_finite() && out.len().is_multiple_of(d))?;
    for row in out.chunks_exact_mut(d) {
        let i = rng.index(n) * d;
        for (v, &m) in row.iter_mut().zip(&centers[i..]) {
            *v = m + std * rng.normal()
        }
    }
    Ok(())
}
#[derive(Clone, Copy, Debug)]
pub struct Measurement {
    pub quality: f64,
    pub latency_ms: f64,
    pub bytes: usize,
    pub joules: f64,
}
pub fn compute_pareto_frontier(data: &[Measurement]) -> Result<Vec<usize>> {
    for x in data {
        check(
            x.quality.is_finite()
                && x.latency_ms >= 0.
                && x.joules >= 0.
                && (x.latency_ms + x.joules).is_finite(),
        )?
    }
    Ok(data
        .iter()
        .enumerate()
        .filter_map(|(i, x)| {
            let dominated = data.iter().any(|y| {
                y.quality >= x.quality
                    && y.latency_ms <= x.latency_ms
                    && y.bytes <= x.bytes
                    && y.joules <= x.joules
                    && (y.quality > x.quality
                        || y.latency_ms < x.latency_ms
                        || y.bytes < x.bytes
                        || y.joules < x.joules)
            });
            (!dominated).then_some(i)
        })
        .collect())
}
pub fn evaluate_perturbation_robustness<T: Copy>(
    cases: &[T],
    mut run: impl FnMut(T) -> Result<f64>,
) -> Result<Vec<(T, f64)>> {
    cases
        .iter()
        .map(|&x| {
            let y = run(x)?;
            check(y.is_finite())?;
            Ok((x, y))
        })
        .collect()
}
pub fn evaluate_latency_robustness(
    ticks: &[u32],
    run: impl FnMut(u32) -> Result<f64>,
) -> Result<Vec<(u32, f64)>> {
    evaluate_perturbation_robustness(ticks, run)
}
pub fn evaluate_horizon_sweep(
    cases: &[(usize, usize)],
    run: impl FnMut((usize, usize)) -> Result<f64>,
) -> Result<Vec<((usize, usize), f64)>> {
    check(cases.iter().all(|&(p, e)| e > 0 && p >= e))?;
    evaluate_perturbation_robustness(cases, run)
}
pub fn evaluate_nfe_sweep(
    budgets: &[usize],
    run: impl FnMut(usize) -> Result<f64>,
) -> Result<Vec<(usize, f64)>> {
    check(!budgets.contains(&0))?;
    evaluate_perturbation_robustness(budgets, run)
}
/// Percentile CI for the mean. Resample independent runs or paired differences.
pub fn bootstrap_confidence_interval(
    x: &[f64],
    confidence: f64,
    replicates: usize,
    r: &mut Rng,
) -> Result<(f64, f64)> {
    check(
        x.len() > 1
            && replicates > 1
            && confidence > 0.
            && confidence < 1.
            && x.iter().all(|v| v.is_finite()),
    )?;
    let mut means: Vec<_> = (0..replicates)
        .map(|_| (0..x.len()).map(|_| x[r.index(x.len())]).sum::<f64>() / x.len() as f64)
        .collect();
    means.sort_unstable_by(f64::total_cmp);
    let lo = (((1. - confidence) * 0.5 * replicates as f64) as usize).min((replicates - 1) / 2);
    Ok((means[lo], means[replicates - 1 - lo]))
}
/// Trapezoidal return AUC divided by interaction span.
pub fn evaluate_sample_efficiency(curve: &[(u64, f64)]) -> Result<f64> {
    check(curve.len() > 1 && curve.iter().all(|p| p.1.is_finite()))?;
    let mut sum = 0.;
    for p in curve.windows(2) {
        check(p[0].0 < p[1].0)?;
        sum += (p[1].0 - p[0].0) as f64 * (p[0].1 + p[1].1) * 0.5
    }
    Ok(sum / (curve.last().unwrap().0 - curve[0].0) as f64)
}
