//! Deterministic DDIM with respaced training levels and epsilon predictions.
use crate::{EngineError, SamplingRule};

/// Cumulative alpha at current and destination noise levels. `eta = 0` is deterministic.
pub fn ddim_step(
    x: &mut [f32],
    eps: &[f32],
    alpha: f32,
    prev: f32,
    eta: f32,
    z: &[f32],
) -> Result<(), EngineError> {
    if x.len() != eps.len()
        || x.len() != z.len()
        || !(0. < alpha && alpha < prev && prev <= 1. && (0.0..=1.).contains(&eta))
    {
        return Err(EngineError::InvalidRequest);
    }
    let sigma = eta * ((1. - prev) / (1. - alpha) * (1. - alpha / prev)).sqrt();
    let a = (prev / alpha).sqrt();
    let b = (1. - prev - sigma * sigma).max(0.).sqrt() - a * (1. - alpha).sqrt();
    for i in 0..x.len() {
        x[i] = a * x[i] + b * eps[i] + sigma * z[i];
    }
    Ok(())
}

/// Alpha bars in training order (cleanest first). The model must predict epsilon
/// using normalized training index i/N, regardless of the requested inference K.
pub struct Ddim<'a> {
    alpha_bars: &'a [f32],
}
impl<'a> Ddim<'a> {
    pub fn new(alpha_bars: &'a [f32]) -> Result<Self, EngineError> {
        if alpha_bars.is_empty()
            || alpha_bars.len() > 1 << 24
            || !alpha_bars.iter().all(|&a| a > 0. && a < 1.)
            || alpha_bars.windows(2).any(|w| w[0] <= w[1])
        {
            return Err(EngineError::InvalidRequest);
        }
        Ok(Self { alpha_bars })
    }
    fn level(&self, index: usize, steps: usize) -> usize {
        let last = self.alpha_bars.len() - 1;
        if steps == 1 {
            return last;
        }
        // The 24-bit level cap keeps this product within u64 even on 32-bit hosts.
        ((steps - 1 - index) as u64 * last as u64 / (steps - 1) as u64) as usize
    }
}
impl SamplingRule for Ddim<'_> {
    fn supports(&self, steps: usize) -> bool {
        (1..=self.alpha_bars.len()).contains(&steps)
    }
    fn time(&self, index: usize, steps: usize) -> f32 {
        self.level(index, steps) as f32 / self.alpha_bars.len() as f32
    }
    fn advance(&self, index: usize, steps: usize, state: &mut [f32], prediction: &[f32]) {
        let a = self.alpha_bars[self.level(index, steps)];
        let prev = if index + 1 == steps {
            1.
        } else {
            self.alpha_bars[self.level(index + 1, steps)]
        };
        // Eta zero consumes no random stream. Reuse the prediction slice for z.
        ddim_step(state, prediction, a, prev, 0., prediction)
            .expect("validated schedule and equal-width engine buffers");
    }
}
