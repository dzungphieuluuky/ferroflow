//! Latent steering, hard conditioning and candidate selection.
use gen_core::*;
pub fn sample_from_noise<P: GenerativePolicy>(
    p: &P,
    c: &P::Condition,
    shape: Shape,
    z: &[f32],
    cfg: &P::Config,
) -> Result<SampleOutput> {
    p.sample_from_noise(c, shape, z, cfg)
}
pub struct Frozen<'a, P>(&'a P);
pub fn freeze_policy<P: GenerativePolicy>(p: &P) -> Frozen<'_, P> {
    Frozen(p)
}
impl<P: GenerativePolicy> GenerativePolicy for Frozen<'_, P> {
    type Condition = P::Condition;
    type Config = P::Config;
    fn sample_from_noise(
        &self,
        c: &P::Condition,
        shape: Shape,
        z: &[f32],
        cfg: &P::Config,
    ) -> Result<SampleOutput> {
        self.0.sample_from_noise(c, shape, z, cfg)
    }
}
/// Gradient ascent. Callback writes the full objective gradient and returns its value.
pub fn optimize_noise(
    z: &mut [f32],
    grad: &mut [f32],
    steps: usize,
    lr: f32,
    mut objective: impl FnMut(&[f32], &mut [f32]) -> Result<f32>,
) -> Result<f32> {
    same(z.len(), &[grad.len()])?;
    check(lr > 0. && lr.is_finite())?;
    for i in 0..=steps {
        let value = objective(z, grad)?;
        check(value.is_finite() && grad.iter().all(|v| v.is_finite()))?;
        if i == steps {
            return Ok(value);
        }
        apply_guidance(z, grad, lr)?
    }
    unreachable!()
}
/// Flat `[candidate,batch,horizon,action]`. Use batch as candidate axis for batched policies.
pub fn sample_candidates<P: Inference>(
    p: &P,
    c: &P::Condition,
    shape: Shape,
    noises: &[f32],
    cfg: &P::Config,
    out: &mut [f32],
    scratch: &mut P::Scratch,
) -> Result<()> {
    same(out.len(), &[noises.len()])?;
    let n = shape.elements()?;
    check(out.len().is_multiple_of(n))?;
    for (z, y) in noises.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
        p.sample_into(c, shape, z, cfg, y, scratch)?;
    }
    Ok(())
}
pub fn rank_candidates(
    x: &[f32],
    scores: &mut [(usize, f32)],
    mut score: impl FnMut(&[f32]) -> f32,
) -> Result<()> {
    check(!scores.is_empty() && !x.is_empty() && x.len().is_multiple_of(scores.len()))?;
    for (i, c) in x.chunks_exact(x.len() / scores.len()).enumerate() {
        let s = score(c);
        check(s.is_finite())?;
        scores[i] = (i, s)
    }
    scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    Ok(())
}
/// Streaming argmax over generated candidates, ties go to the earliest sample.
pub fn best_of_n_sample(
    x: &[f32],
    n: usize,
    mut score: impl FnMut(&[f32]) -> f32,
) -> Result<&[f32]> {
    check(n > 0 && !x.is_empty() && x.len().is_multiple_of(n))?;
    let mut best = &x[..0];
    let mut high = f32::NEG_INFINITY;
    for c in x.chunks_exact(x.len() / n) {
        let s = score(c);
        check(s.is_finite())?;
        if s > high {
            best = c;
            high = s
        }
    }
    Ok(best)
}
pub fn apply_guidance(x: &mut [f32], g: &[f32], scale: f32) -> Result<()> {
    same(x.len(), &[g.len()])?;
    check(scale.is_finite())?;
    for (v, &d) in x.iter_mut().zip(g) {
        *v += scale * d
    }
    Ok(())
}
pub fn energy_guidance(x: &mut [f32], energy_gradient: &[f32], scale: f32) -> Result<()> {
    check(scale >= 0.)?;
    apply_guidance(x, energy_gradient, -scale)
}
pub fn residual_action(base: &[f32], delta: &[f32], scale: f32, out: &mut [f32]) -> Result<()> {
    same(base.len(), &[out.len(), delta.len()])?;
    check(scale.is_finite())?;
    for i in 0..out.len() {
        out[i] = base[i] + scale * delta[i]
    }
    Ok(())
}
pub fn classifier_free_guidance(
    uncond: &[f32],
    cond: &[f32],
    scale: f32,
    out: &mut [f32],
) -> Result<()> {
    same(uncond.len(), &[cond.len(), out.len()])?;
    check(scale.is_finite())?;
    for i in 0..out.len() {
        out[i] = uncond[i] + scale * (cond[i] - uncond[i])
    }
    Ok(())
}
/// Supply the known actions at the current noise level on every solver step.
pub fn inpaint_actions(x: &mut [f32], known: &[f32], mask: &[bool]) -> Result<()> {
    same(x.len(), &[known.len()])?;
    check(!mask.is_empty() && x.len().is_multiple_of(mask.len()))?;
    let d = x.len() / mask.len();
    for ((row, src), &fixed) in x.chunks_exact_mut(d).zip(known.chunks_exact(d)).zip(mask) {
        if fixed {
            row.copy_from_slice(src)
        }
    }
    Ok(())
}
pub fn condition_on_prefix(x: &mut [f32], prefix: &[f32]) -> Result<()> {
    if prefix.len() > x.len() {
        return Err(PolicyError::Shape);
    }
    x[..prefix.len()].copy_from_slice(prefix);
    Ok(())
}
