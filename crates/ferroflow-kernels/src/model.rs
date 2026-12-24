//! Portable model weights. Linear matrices are row-major [output, input].
pub const TIME_DIM: usize = 8;
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Activation {
    Tanh,
    Relu,
    Silu,
    Elu,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlpSpec {
    pub in_dim: usize,
    pub hidden_dims: Vec<usize>,
    pub out_dim: usize,
    pub act: Activation,
    pub layer_norm: bool,
}
impl MlpSpec {
    pub fn dims(&self) -> impl Iterator<Item = usize> + '_ {
        std::iter::once(self.in_dim)
            .chain(self.hidden_dims.iter().copied())
            .chain([self.out_dim])
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct LinearWeights {
    pub in_dim: usize,
    pub out_dim: usize,
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct NormWeights {
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct MlpWeights {
    pub spec: MlpSpec,
    pub layers: Vec<LinearWeights>,
    pub norms: Vec<NormWeights>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlowSpec {
    pub obs_dim: usize,
    pub chunk_dim: usize,
    pub hidden_dims: Vec<usize>,
}
impl FlowSpec {
    pub fn mlp(&self) -> MlpSpec {
        MlpSpec {
            in_dim: self.obs_dim + self.chunk_dim + TIME_DIM,
            hidden_dims: self.hidden_dims.clone(),
            out_dim: self.chunk_dim,
            act: Activation::Silu,
            layer_norm: false,
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct FlowWeights {
    pub obs_dim: usize,
    pub chunk_dim: usize,
    pub layers: Vec<LinearWeights>,
    pub obs_norm: Option<ObsNormalizer>,
}
impl FlowWeights {
    pub fn spec(&self) -> FlowSpec {
        FlowSpec {
            obs_dim: self.obs_dim,
            chunk_dim: self.chunk_dim,
            hidden_dims: self
                .layers
                .iter()
                .take(self.layers.len().saturating_sub(1))
                .map(|l| l.out_dim)
                .collect(),
        }
    }
}
/// Online Welford observation normalizer (running mean/variance in f64, clipped in f32).
/// Update during training collection; freeze (call `normalize` only) during evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct ObsNormalizer {
    pub mean: Vec<f64>,
    pub m2: Vec<f64>,
    pub count: f64,
    pub clip: f32,
}

impl ObsNormalizer {
    pub fn apply<'a>(norm: Option<&Self>, raw: &'a [f32]) -> std::borrow::Cow<'a, [f32]> {
        match norm {
            Some(n) => n.normalize(raw).into(),
            None => raw.into(),
        }
    }

    /// Keep restored moments active when resuming without a new normalization flag.
    pub fn observe(
        slot: &mut Option<Self>,
        enabled: bool,
        raw: &[f32],
        batch: usize,
        out: &mut [f32],
    ) {
        if enabled && slot.is_none() {
            *slot = Some(Self::new(raw.len() / batch));
        }
        if let Some(n) = slot {
            assert_eq!(raw.len(), batch * n.obs_dim());
            n.update(raw);
            n.normalize_into(raw, out);
        } else {
            out.copy_from_slice(raw);
        }
    }

    pub fn new(obs_dim: usize) -> Self {
        assert!(obs_dim > 0, "ObsNormalizer requires positive obs_dim");
        Self {
            mean: vec![0.0; obs_dim],
            m2: vec![1e-4; obs_dim],
            count: 1e-4,
            clip: 10.0,
        }
    }

    pub fn obs_dim(&self) -> usize {
        self.mean.len()
    }

    /// Update running mean and variance from a flat batch of `obs` (multiple of `obs_dim`).
    pub fn update(&mut self, obs: &[f32]) {
        let od = self.mean.len();
        assert!(
            !obs.is_empty() && obs.len().is_multiple_of(od),
            "ObsNormalizer::update length mismatch"
        );
        for row in obs.chunks_exact(od) {
            self.count += 1.0;
            let inv_n = 1.0 / self.count;
            for d in 0..od {
                let x = f64::from(row[d]);
                let delta = x - self.mean[d];
                self.mean[d] += delta * inv_n;
                let delta2 = x - self.mean[d];
                self.m2[d] += delta * delta2;
            }
        }
    }

    /// Normalize a flat batch of raw observations into `out` without mutating statistics.
    pub fn normalize_into(&self, raw: &[f32], out: &mut [f32]) {
        let od = self.mean.len();
        assert_eq!(raw.len(), out.len(), "ObsNormalizer output length mismatch");
        assert!(
            raw.len().is_multiple_of(od),
            "ObsNormalizer input length mismatch"
        );
        let inv_n = 1.0 / self.count;
        for (src, dst) in raw.chunks_exact(od).zip(out.chunks_exact_mut(od)) {
            for d in 0..od {
                let var = (self.m2[d] * inv_n).max(1e-8);
                let z = (f64::from(src[d]) - self.mean[d]) / (var.sqrt() + 1e-8);
                dst[d] = (z as f32).clamp(-self.clip, self.clip);
            }
        }
    }

    /// Normalize a flat batch of raw observations without mutating statistics.
    pub fn normalize(&self, raw: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; raw.len()];
        self.normalize_into(raw, &mut out);
        out
    }
}
