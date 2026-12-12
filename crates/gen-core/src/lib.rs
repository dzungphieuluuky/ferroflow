//! Contiguous row-major `[batch,horizon,action]` CPU contracts.
use std::time::Duration;
pub type Result<T> = std::result::Result<T, PolicyError>;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolicyError {
    Shape,
    Domain,
    Singular,
    Budget,
    NonFinite,
    Unsupported,
}
impl std::fmt::Display for PolicyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for PolicyError {}
pub fn check(ok: bool) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(PolicyError::Domain)
    }
}
pub fn same(n: usize, sizes: &[usize]) -> Result<()> {
    if n == 0 || sizes.iter().any(|&m| m != n) {
        Err(PolicyError::Shape)
    } else {
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape(pub usize, pub usize, pub usize);
impl Shape {
    pub fn elements(self) -> Result<usize> {
        self.0
            .checked_mul(self.1)
            .and_then(|v| v.checked_mul(self.2))
            .filter(|&v| v > 0)
            .ok_or(PolicyError::Shape)
    }
    pub fn validate(self, data: &[f32]) -> Result<()> {
        same(self.elements()?, &[data.len()])
    }
}
#[derive(Debug, Default, Clone, Copy)]
pub struct SamplingDiagnostics {
    pub nfe: usize,
    pub accepted: usize,
    pub rejected: usize,
    /// Peak scratch payload in bytes, excludes model, caller buffers and allocator overhead.
    pub scratch_bytes: usize,
    pub trace_bytes: usize,
    /// Largest accepted local RMS error estimate, when an embedded pair is used.
    pub error: Option<f32>,
    pub elapsed: Duration,
}
#[derive(Debug, Clone, Default)]
pub struct SamplingTrace {
    pub times: Vec<f32>,
    pub states: Vec<f32>,
}
impl SamplingTrace {
    pub fn state(&self, i: usize) -> Result<&[f32]> {
        let n = self.times.len();
        if i >= n || self.states.is_empty() || !self.states.len().is_multiple_of(n) {
            return Err(PolicyError::Shape);
        }
        let d = self.states.len() / n;
        Ok(&self.states[i * d..(i + 1) * d])
    }
    pub fn bytes(&self) -> usize {
        4 * (self.times.capacity() + self.states.capacity())
    }
}
#[derive(Debug)]
pub struct SampleOutput {
    pub shape: Shape,
    pub actions: Vec<f32>,
    pub trace: Option<SamplingTrace>,
    pub diagnostics: SamplingDiagnostics,
}
/// Associated condition/config allow image observations and policy-specific schedules.
pub trait GenerativePolicy {
    type Condition: ?Sized;
    type Config;
    fn sample_from_noise(
        &self,
        condition: &Self::Condition,
        shape: Shape,
        noise: &[f32],
        config: &Self::Config,
    ) -> Result<SampleOutput>;
}
pub trait Inference: GenerativePolicy {
    type Scratch;
    fn sample_into(
        &self,
        condition: &Self::Condition,
        shape: Shape,
        noise: &[f32],
        config: &Self::Config,
        out: &mut [f32],
        scratch: &mut Self::Scratch,
    ) -> Result<SamplingDiagnostics>;
}
/// Condition can be captured in the field. All output lanes must be written.
pub trait VelocityField {
    fn velocity(&mut self, x: &[f32], t: f32, out: &mut [f32]) -> Result<()>;
}
impl<F: FnMut(&[f32], f32, &mut [f32]) -> Result<()>> VelocityField for F {
    fn velocity(&mut self, x: &[f32], t: f32, out: &mut [f32]) -> Result<()> {
        self(x, t, out)
    }
}
pub struct GaussianTransition<'a> {
    pub mean: &'a [f32],
    pub std: &'a [f32],
}
pub trait StochasticTransition {
    fn transition_stats(&self, x: &[f32], t: f32, mean: &mut [f32], std: &mut [f32]) -> Result<()>;
}
/// Optional reverse-mode capability. Computes J_noise^T times the action cotangent.
pub trait DifferentiablePolicy: GenerativePolicy {
    fn noise_vjp(
        &self,
        c: &Self::Condition,
        shape: Shape,
        z: &[f32],
        config: &Self::Config,
        upstream: &[f32],
        grad: &mut [f32],
    ) -> Result<()>;
}
/// SplitMix64 with open-interval uniforms and paired Box-Muller normals.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
    spare: Option<f32>,
}
impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare: None,
        }
    }
    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.state;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }
    pub fn uniform(&mut self) -> f32 {
        ((self.next() >> 41) as f32 + 0.5) * (1. / 8388608.)
    }
    pub fn normal(&mut self) -> f32 {
        if let Some(z) = self.spare.take() {
            return z;
        }
        let r = (-2. * self.uniform().ln()).sqrt();
        let (a, b) = (std::f32::consts::TAU * self.uniform()).sin_cos();
        self.spare = Some(r * b);
        r * a
    }
    pub fn index(&mut self, n: usize) -> usize {
        assert!(n > 0);
        // Multiply-high with rejection avoids modulo bias for large replay buffers.
        let range = n as u64;
        loop {
            let product = self.next() as u128 * range as u128;
            if product as u64 >= range.wrapping_neg() % range {
                return (product >> 64) as usize;
            }
        }
    }
}
pub fn sample_noise(rng: &mut Rng, out: &mut [f32], mut draw: impl FnMut(&mut Rng) -> f32) {
    for x in out {
        *x = draw(rng)
    }
}
