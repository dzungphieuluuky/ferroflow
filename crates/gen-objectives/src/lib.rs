//! Scalar schedules, independent action coordinates, analytic output gradients.
pub use gen_core::sample_noise;
use gen_core::{check, same, GaussianTransition, PolicyError, Result, Rng};
/// Returns time and target/proposal density weight.
pub trait TimeSampler {
    fn draw(&self, r: &mut Rng) -> Result<(f32, f32)>;
}
impl<F: Fn(&mut Rng) -> Result<(f32, f32)>> TimeSampler for F {
    fn draw(&self, r: &mut Rng) -> Result<(f32, f32)> {
        self(r)
    }
}
pub enum Times<'a> {
    Uniform,
    Beta(f32, f32),
    LogitNormal(f32, f32),
    /// Equal-width bins with unnormalized masses, uniform target.
    Importance(&'a [f32]),
}
fn log_gamma_draw(a: f64, r: &mut Rng) -> f64 {
    let shift = if a < 1. {
        (r.uniform() as f64).ln() / a
    } else {
        0.
    };
    let d = if a < 1. { a + 1. } else { a } - 1. / 3.;
    loop {
        let x = r.normal() as f64;
        let v = (1. + x / (9. * d).sqrt()).powi(3);
        if v > 0. && (r.uniform() as f64).ln() < 0.5 * x * x + d * (1. - v + v.ln()) {
            return shift + d.ln() + v.ln();
        }
    }
}
impl TimeSampler for Times<'_> {
    fn draw(&self, r: &mut Rng) -> Result<(f32, f32)> {
        Ok(match *self {
            Self::Uniform => (r.uniform(), 1.),
            Self::Beta(a, b) => {
                check(a > 0. && b > 0. && (a + b).is_finite())?;
                let d = log_gamma_draw(b as f64, r) - log_gamma_draw(a as f64, r);
                ((1. / (1. + d.exp())) as f32, 1.)
            }
            Self::LogitNormal(mu, s) => {
                check(mu.is_finite() && s.is_finite() && s > 0.)?;
                (1. / (1. + (-mu - s * r.normal()).exp()), 1.)
            }
            Self::Importance(p) => {
                let sum = p.iter().sum::<f32>();
                check(sum.is_finite() && sum > 0. && p.iter().all(|&v| v > 0.))?;
                let mut u = r.uniform() * sum;
                let n = p.len() as f32;
                let i = p
                    .iter()
                    .position(|&v| {
                        u -= v;
                        u <= 0.
                    })
                    .unwrap_or(p.len() - 1);
                ((i as f32 + r.uniform()) / n, sum / (n * p[i]))
            }
        })
    }
}
/// Precompute equal-width bin probabilities once for large adaptive proposals.
/// Construction is O(bins), draws are O(log bins) without allocation.
pub struct ImportanceSampler {
    cdf: Vec<f64>,
}
impl ImportanceSampler {
    pub fn new(mass: &[f32]) -> Result<Self> {
        check(!mass.is_empty())?;
        let mut cdf = Vec::with_capacity(mass.len());
        let mut sum = 0.;
        for &m in mass {
            check(m > 0. && m.is_finite() && sum + m as f64 > sum)?;
            sum += m as f64;
            cdf.push(sum)
        }
        Ok(Self { cdf })
    }
}
impl TimeSampler for ImportanceSampler {
    fn draw(&self, r: &mut Rng) -> Result<(f32, f32)> {
        let n = self.cdf.len();
        let total = self.cdf[n - 1];
        let u = r.uniform() as f64 * total;
        let i = self.cdf.partition_point(|&v| v <= u);
        let lo = if i == 0 { 0. } else { self.cdf[i - 1] };
        let weight = total / (n as f64 * (self.cdf[i] - lo));
        Ok((
            ((i as f64 + r.uniform() as f64) / n as f64) as f32,
            weight as f32,
        ))
    }
}
pub fn sample_timesteps(
    r: &mut Rng,
    dist: &dyn TimeSampler,
    t: &mut [f32],
    weights: &mut [f32],
) -> Result<()> {
    same(t.len(), &[weights.len()])?;
    for (x, w) in t.iter_mut().zip(weights) {
        (*x, *w) = dist.draw(r)?;
        check((0.0..=1.).contains(x) && *w >= 0. && w.is_finite())?
    }
    Ok(())
}
/// x = a clean + b noise. da and db differentiate with respect to time.
#[derive(Clone, Copy)]
pub struct Path {
    pub a: f32,
    pub b: f32,
    pub da: f32,
    pub db: f32,
}
pub fn linear(t: f32) -> Path {
    Path {
        a: t,
        b: 1. - t,
        da: 1.,
        db: -1.,
    }
}
/// Arbitrary nonlinear conditional path. Write x(t) and its time derivative together.
pub trait ConditionalPath {
    fn evaluate(
        &self,
        t: f32,
        clean: &[f32],
        noise: &[f32],
        state: &mut [f32],
        velocity: &mut [f32],
    ) -> Result<()>;
}
impl<F: Fn(f32) -> Path> ConditionalPath for F {
    fn evaluate(
        &self,
        t: f32,
        clean: &[f32],
        noise: &[f32],
        state: &mut [f32],
        velocity: &mut [f32],
    ) -> Result<()> {
        let p = self(t);
        interpolate_path(p, clean, noise, state)?;
        compute_target_velocity(p, clean, noise, velocity)
    }
}
pub type ProbabilityPath = fn(f32) -> Path;
pub type LossWeight = fn(Path) -> f32;
#[derive(Default)]
pub struct Registry<'a> {
    pub conditional: std::collections::HashMap<String, Box<dyn ConditionalPath + 'a>>,
    pub paths: std::collections::HashMap<String, ProbabilityPath>,
    pub weights: std::collections::HashMap<String, LossWeight>,
    pub times: std::collections::HashMap<String, Box<dyn TimeSampler + 'a>>,
}
fn combine(a: f32, b: f32, x: &[f32], z: &[f32], out: &mut [f32]) -> Result<()> {
    same(out.len(), &[x.len(), z.len()])?;
    check(a.is_finite() && b.is_finite())?;
    for ((o, &v), &w) in out.iter_mut().zip(x).zip(z) {
        *o = a * v + b * w
    }
    Ok(())
}
pub fn interpolate_path(p: Path, clean: &[f32], noise: &[f32], out: &mut [f32]) -> Result<()> {
    combine(p.a, p.b, clean, noise, out)
}
pub use interpolate_path as add_noise;
pub fn compute_target_velocity(
    p: Path,
    clean: &[f32],
    noise: &[f32],
    out: &mut [f32],
) -> Result<()> {
    combine(p.da, p.db, clean, noise, out)
}
pub fn compute_snr(p: Path) -> f32 {
    (p.a / p.b).powi(2)
}
#[derive(PartialEq, Clone, Copy)]
pub enum Prediction {
    Clean,
    Noise,
    Score,
    Velocity,
    /// Diffusion v = a noise - b clean.
    V,
}
fn coeff(p: Path, k: Prediction) -> Result<(f32, f32)> {
    use Prediction::*;
    Ok(match k {
        Clean => (1., 0.),
        Noise => (0., 1.),
        Velocity => (p.da, p.db),
        V => (-p.b, p.a),
        Score if p.b > 0. => (0., -1. / p.b),
        Score => return Err(PolicyError::Singular),
    })
}
pub fn convert_prediction(
    p: Path,
    from: Prediction,
    to: Prediction,
    x: &[f32],
    pred: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let (c, d) = coeff(p, from)?;
    let (e, f) = coeff(p, to)?;
    if from == to {
        same(out.len(), &[x.len(), pred.len()])?;
        out.copy_from_slice(pred);
        return Ok(());
    }
    // A score/noise conversion needs only the noise scale, even at a=0.
    if c == 0. && e == 0. && d != 0. {
        return combine(0., f / d, x, pred, out);
    }
    let det = p.a * d - p.b * c;
    if det == 0. {
        return Err(PolicyError::Singular);
    }
    combine(
        (e * d - f * c) / det,
        (p.a * f - p.b * e) / det,
        x,
        pred,
        out,
    )
}
pub fn predict_x0(
    p: Path,
    from: Prediction,
    x: &[f32],
    pred: &[f32],
    out: &mut [f32],
) -> Result<()> {
    convert_prediction(p, from, Prediction::Clean, x, pred, out)
}
/// One mask bit per row. Ignore padded NaNs, reject all-padding batches.
fn valid(n: usize, mask: &[bool]) -> Result<(usize, usize)> {
    if mask.is_empty() || !n.is_multiple_of(mask.len()) || n == 0 {
        return Err(PolicyError::Shape);
    }
    let width = n / mask.len();
    let count = mask.iter().filter(|&&m| m).count() * width;
    check(count > 0)?;
    Ok((width, count))
}
pub fn masked_reduce(values: &[f32], mask: &[bool]) -> Result<f32> {
    let (d, n) = valid(values.len(), mask)?;
    let sum = values
        .chunks_exact(d)
        .zip(mask)
        .filter(|(_, m)| **m)
        .flat_map(|(v, _)| v)
        .map(|&x| x as f64)
        .sum::<f64>();
    Ok((sum / n as f64) as f32)
}
/// Weighted MSE, writing dLoss/dPrediction. Target and mask detached.
pub fn diffusion_loss(
    pred: &[f32],
    target: &[f32],
    mask: &[bool],
    weight: f32,
    grad: &mut [f32],
) -> Result<f32> {
    same(pred.len(), &[target.len(), grad.len()])?;
    check(weight.is_finite() && weight >= 0.)?;
    let (d, n) = valid(pred.len(), mask)?;
    let scale = weight / n as f32;
    // Accumulating hundreds of thousands of positive errors in one f32
    // loses small terms. Keep the vectorizable per-row loop short.
    let mut sum = 0.0_f64;
    for (i, g) in grad.chunks_exact_mut(d).enumerate() {
        if !mask[i] {
            g.fill(0.);
            continue;
        }
        for (offset, block) in g.chunks_mut(64).enumerate() {
            let mut partial = 0.0_f64;
            let start = i * d + offset * 64;
            for (j, v) in block.iter_mut().enumerate() {
                let e = pred[start + j] - target[start + j];
                *v = 2. * scale * e;
                let e64 = f64::from(e);
                partial += e64 * e64;
            }
            sum += partial;
        }
    }
    let loss = (sum * f64::from(weight) / n as f64) as f32;
    check(loss.is_finite() && grad.iter().all(|v| v.is_finite()))?;
    Ok(loss)
}
pub use diffusion_loss as flow_matching_loss;
pub use diffusion_loss as consistency_loss;
pub use diffusion_loss as distillation_loss;
pub fn advantage_weighted_loss(
    pred: &[f32],
    target: &[f32],
    mask: &[bool],
    adv: f32,
    temp: f32,
    cap: f32,
    grad: &mut [f32],
) -> Result<f32> {
    check(temp > 0. && adv.is_finite() && cap.is_finite() && cap > 0.)?;
    diffusion_loss(pred, target, mask, (adv / temp).exp().min(cap), grad)
}
pub fn polyak_update(target: &mut [f32], source: &[f32], tau: f32) -> Result<()> {
    same(target.len(), &[source.len()])?;
    check((0.0..=1.).contains(&tau))?;
    for (t, &s) in target.iter_mut().zip(source) {
        *t = (1. - tau) * *t + tau * s
    }
    Ok(())
}
pub fn compute_q_guidance(
    action: &[f32],
    gradient: &mut [f32],
    critic: impl FnOnce(&[f32], &mut [f32]) -> f32,
) -> Result<f32> {
    same(action.len(), &[gradient.len()])?;
    let q = critic(action, gradient);
    check(q.is_finite() && gradient.iter().all(|x| x.is_finite()))?;
    Ok(q)
}
mod rl;
pub use rl::*;
