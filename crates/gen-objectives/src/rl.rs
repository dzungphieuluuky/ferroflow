use super::*;
#[derive(Clone, Copy, Debug)]
pub struct TransitionLogProb(pub f64);
#[derive(Clone, Copy, Debug)]
pub struct PathLogProb(pub f64);
#[derive(Clone, Copy, Debug)]
pub struct MarginalLogProb(pub f64);
pub fn transition_log_prob(x: &[f32], g: GaussianTransition<'_>) -> Result<TransitionLogProb> {
    same(x.len(), &[g.mean.len(), g.std.len()])?;
    let mut l = 0.;
    for ((&v, &m), &s) in x.iter().zip(g.mean).zip(g.std) {
        check(s > 0. && s.is_finite() && v.is_finite() && m.is_finite())?;
        let z = (v as f64 - m as f64) / s as f64;
        l -= 0.5 * z * z + (s as f64).ln()
    }
    Ok(TransitionLogProb(
        l - 0.5 * x.len() as f64 * std::f64::consts::TAU.ln(),
    ))
}
pub fn path_log_prob(initial: f64, steps: &[TransitionLogProb]) -> Result<PathLogProb> {
    let l = initial + steps.iter().map(|p| p.0).sum::<f64>();
    check(!steps.is_empty() && l.is_finite())?;
    Ok(PathLogProb(l))
}
/// Monte Carlo mixture, conditional densities of the SAME endpoint given iid latent draws.
pub fn estimate_marginal_log_prob(conditionals: &[TransitionLogProb]) -> Result<MarginalLogProb> {
    let max = conditionals
        .iter()
        .map(|p| p.0)
        .fold(f64::NEG_INFINITY, f64::max);
    check(max.is_finite() && conditionals.iter().all(|p| !p.0.is_nan()))?;
    Ok(MarginalLogProb(
        max + (conditionals.iter().map(|p| (p.0 - max).exp()).sum::<f64>()
            / conditionals.len() as f64)
            .ln(),
    ))
}
pub enum Entropy<'a> {
    Gaussian(&'a [f32]),
    MonteCarlo(&'a [f64]),
}
pub fn estimate_entropy(e: Entropy<'_>) -> Result<f64> {
    match e {
        Entropy::Gaussian(s) => {
            check(!s.is_empty() && s.iter().all(|&v| v > 0. && v.is_finite()))?;
            Ok(s.iter()
                .map(|&v| (v as f64).ln() + 0.5 * (1. + std::f64::consts::TAU.ln()))
                .sum())
        }
        Entropy::MonteCarlo(l) => {
            check(!l.is_empty() && l.iter().all(|v| v.is_finite()))?;
            Ok(-l.iter().sum::<f64>() / l.len() as f64)
        }
    }
}
pub trait LogDensity: Copy {
    fn log(self) -> f64;
}
impl LogDensity for TransitionLogProb {
    fn log(self) -> f64 {
        self.0
    }
}
impl LogDensity for MarginalLogProb {
    fn log(self) -> f64 {
        self.0
    }
}
impl LogDensity for PathLogProb {
    fn log(self) -> f64 {
        self.0
    }
}
/// Paired log densities on samples from p.
pub fn estimate_kl<L: LogDensity>(p: &[L], q: &[L]) -> Result<f64> {
    same(p.len(), &[q.len()])?;
    Ok(p.iter()
        .zip(q)
        .map(|(&a, &b)| a.log() - b.log())
        .sum::<f64>()
        / p.len() as f64)
}
#[derive(Debug, Clone, Copy)]
pub struct ImportanceRatio(pub f64);
#[derive(Debug, Clone, Copy)]
pub struct FlowSurrogateRatio(pub f64);
pub fn compute_importance_ratio<L: LogDensity>(new: L, old: L) -> Result<ImportanceRatio> {
    let v = (new.log() - old.log()).exp();
    check(v.is_finite())?;
    Ok(ImportanceRatio(v))
}
pub fn compute_flow_surrogate_ratio(new_loss: f64, old_loss: f64) -> Result<FlowSurrogateRatio> {
    let v = (old_loss - new_loss).exp();
    check(v.is_finite() && old_loss >= 0. && new_loss >= 0.)?;
    Ok(FlowSurrogateRatio(v))
}
/// Returns minimized loss and derivative with respect to log ratio.
pub fn ppo_clip_loss(ratio: f64, adv: f64, eps: f64) -> Result<(f64, f64)> {
    check(ratio >= 0. && ratio.is_finite() && adv.is_finite() && (0.0..1.).contains(&eps))?;
    let raw = -ratio * adv;
    let clipped = -ratio.clamp(1. - eps, 1. + eps) * adv;
    Ok((raw.max(clipped), if raw < clipped { 0. } else { raw }))
}
pub fn compute_denoising_advantage(adv: f32, gamma: f32, out: &mut [f32]) -> Result<()> {
    check((0.0..=1.).contains(&gamma) && !out.is_empty())?;
    let mut v = adv;
    for a in out.iter_mut().rev() {
        *a = v;
        v *= gamma
    }
    Ok(())
}
pub fn compute_chunk_returns(rewards: &[f32], gamma: f32, bootstrap: f32) -> Result<f32> {
    check((0.0..=1.).contains(&gamma) && !rewards.is_empty())?;
    Ok(rewards.iter().rev().fold(bootstrap, |v, &r| r + gamma * v))
}
pub struct ChunkValue {
    pub discounted_reward: f32,
    pub duration: i32,
    pub value: f32,
    pub next_value: f32,
    pub terminated: bool,
    pub truncated: bool,
}
/// Gamma and lambda are per executed environment tick.
pub fn compute_chunk_gae(
    chunks: &[ChunkValue],
    gamma: f32,
    lambda: f32,
    out: &mut [f32],
) -> Result<()> {
    same(chunks.len(), &[out.len()])?;
    check((0.0..=1.).contains(&gamma) && (0.0..=1.).contains(&lambda))?;
    let mut a = 0.;
    for (c, o) in chunks.iter().zip(out).rev() {
        check(c.duration > 0)?;
        let d = gamma.powi(c.duration);
        let delta =
            c.discounted_reward - c.value + if c.terminated { 0. } else { d * c.next_value };
        a = delta
            + if c.terminated || c.truncated {
                0.
            } else {
                d * lambda.powi(c.duration) * a
            };
        *o = a
    }
    Ok(())
}
