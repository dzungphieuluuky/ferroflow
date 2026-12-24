//! FerroFlow standalone inference runtime (`PE-20`–`PE-24`):
//! - Zero trainer/autodiff dependencies. Default CPU build is std-only.
//! - Versioned binary checkpoint (`FFIF` v2, with v1 import) with schema validation.
//! - Zero-allocation fixed-shape ODE sampler fast path (`SamplerScratch`).
//! - Deadline-aware adaptive-K sampling mode with explicit miss reporting.

mod batching;
#[cfg(feature = "diffusion")]
mod ddim;
pub use batching::*;
#[cfg(feature = "diffusion")]
pub use ddim::{ddim_step, Ddim};

use std::io;
use std::path::Path;
use std::time::{Duration, Instant};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
const MAGIC: &[u8; 4] = b"FFIF";
const LEGACY_VERSION: u8 = 1;
use ferroflow_kernels::codec::FFIF;
pub use ferroflow_kernels::model::{
    FlowSpec, FlowWeights, LinearWeights as InferenceLayer, ObsNormalizer, TIME_DIM,
};

/// FFIF uses four sine channels followed by four cosine channels.
pub fn time_frequencies() -> [f32; TIME_DIM / 2] {
    std::array::from_fn(|i| ((2 * i) as f32 * -10_000f32.ln() / TIME_DIM as f32).exp())
}

fn time_features(t: f32, freqs: &[f32; TIME_DIM / 2]) -> [f32; TIME_DIM] {
    let mut features = [0.; TIME_DIM];
    for (i, f) in freqs.iter().enumerate() {
        let arg = t * f * 2. * std::f32::consts::PI;
        features[i] = arg.sin();
        features[i + TIME_DIM / 2] = arg.cos();
    }
    features
}

#[derive(Clone)]
pub struct FlowInferencePolicy(pub FlowWeights);
impl std::ops::Deref for FlowInferencePolicy {
    type Target = FlowWeights;
    fn deref(&self) -> &FlowWeights {
        &self.0
    }
}
impl std::ops::DerefMut for FlowInferencePolicy {
    fn deref_mut(&mut self) -> &mut FlowWeights {
        &mut self.0
    }
}

/// Preallocated fixed-shape scratch buffers: 0 heap allocations per decision (`PE-21`).
pub struct SamplerScratch {
    buf_a: Vec<f32>,
    buf_b: Vec<f32>,
    cond_inp: Vec<f32>,
    vel: Vec<f32>,
    freqs: [f32; TIME_DIM / 2],
}

impl SamplerScratch {
    pub fn new(policy: &FlowInferencePolicy, max_batch: usize) -> Self {
        let in_dim = policy.chunk_dim + TIME_DIM + policy.obs_dim;
        let max_dim = policy
            .layers
            .iter()
            .map(|l| l.in_dim.max(l.out_dim))
            .max()
            .unwrap_or(in_dim)
            .max(in_dim);
        Self {
            buf_a: vec![0.0; max_batch * max_dim],
            buf_b: vec![0.0; max_batch * max_dim],
            cond_inp: vec![0.0; max_batch * in_dim],
            vel: vec![0.0; max_batch * policy.chunk_dim],
            freqs: time_frequencies(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DeadlineConfig {
    pub min_k: usize,
    pub max_k: usize,
    pub budget_us: u64,
    pub step_estimate_us: u64,
}

impl DeadlineConfig {
    /// The step estimate and budget are constant for a fixed workload.
    pub fn chosen_k(&self) -> Result<usize, EngineError> {
        self.validate()?;
        let affordable = (self.budget_us / self.step_estimate_us).min(usize::MAX as u64) as usize;
        Ok(affordable.clamp(self.min_k, self.max_k))
    }

    pub fn missed(&self, elapsed: Duration) -> bool {
        elapsed > Duration::from_micros(self.budget_us)
    }

    /// Bounds must be ordered; never silently substitute a different sampler.
    pub fn validate(&self) -> Result<(), EngineError> {
        if self.min_k == 0
            || self.min_k > self.max_k
            || self.max_k > (1 << 24)
            || self.step_estimate_us == 0
        {
            return Err(EngineError::InvalidRequest);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct InferenceDecision {
    pub chosen_k: usize,
    pub elapsed_us: u64,
    pub deadline_missed: bool,
}

impl FlowInferencePolicy {
    /// Deterministic seeded synthetic policy constructor for benchmarks/tests.
    pub fn new_seeded(obs_dim: usize, chunk_dim: usize, width: usize, mut seed: u64) -> Self {
        let mut next_f = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0
        };
        let dims: Vec<_> = FlowSpec {
            obs_dim,
            chunk_dim,
            hidden_dims: vec![width; 2],
        }
        .mlp()
        .dims()
        .collect();
        let mut layers = Vec::with_capacity(3);
        for w in dims.windows(2) {
            let scale = (2.0 / w[0].max(w[1]) as f32).sqrt();
            let weights: Vec<f32> = (0..w[0] * w[1]).map(|_| next_f() * scale).collect();
            layers.push(InferenceLayer {
                in_dim: w[0],
                out_dim: w[1],
                w: weights,
                b: vec![0.0; w[1]],
            });
        }
        Self(FlowWeights {
            obs_dim,
            chunk_dim,
            layers,
            obs_norm: None,
        })
    }

    #[inline]
    fn forward_layers(
        &self,
        batch: usize,
        input: &[f32],
        out: &mut [f32],
        buf_a: &mut [f32],
        buf_b: &mut [f32],
    ) {
        assert!(
            !self.layers.is_empty(),
            "policy must have at least one layer"
        );
        let last = self.layers.len() - 1;
        if last == 0 {
            let layer = &self.layers[0];
            ferroflow_kernels::linear_into(input, &layer.w, &layer.b, out, false);
            return;
        }
        let mut a_is_src = true;
        for (li, layer) in self.layers.iter().enumerate() {
            if li == 0 {
                let dst = &mut buf_a[..batch * layer.out_dim];
                ferroflow_kernels::linear_into(input, &layer.w, &layer.b, dst, true);
                a_is_src = true;
            } else if li == last {
                let src = if a_is_src {
                    &buf_a[..batch * layer.in_dim]
                } else {
                    &buf_b[..batch * layer.in_dim]
                };
                ferroflow_kernels::linear_into(src, &layer.w, &layer.b, out, false);
            } else {
                let (src, dst) = if a_is_src {
                    (
                        &buf_a[..batch * layer.in_dim],
                        &mut buf_b[..batch * layer.out_dim],
                    )
                } else {
                    (
                        &buf_b[..batch * layer.in_dim],
                        &mut buf_a[..batch * layer.out_dim],
                    )
                };
                ferroflow_kernels::linear_into(src, &layer.w, &layer.b, dst, true);
                a_is_src = !a_is_src;
            }
        }
    }

    fn scratch_fits(&self, scratch: &SamplerScratch, batch: usize, input_dim: usize) -> bool {
        let width = self
            .layers
            .iter()
            .take(self.layers.len().saturating_sub(1))
            .map(|layer| layer.out_dim)
            .max()
            .unwrap_or(0);
        let fits = |len: usize, cols: usize| batch.checked_mul(cols).is_some_and(|n| n <= len);
        fits(scratch.buf_a.len(), width)
            && fits(scratch.buf_b.len(), width)
            && fits(scratch.cond_inp.len(), input_dim)
            && fits(scratch.vel.len(), self.chunk_dim)
    }

    /// Zero-allocation fixed-shape Euler ODE sampling (`B >= 1`, `K = k_steps`).
    /// Writes result into `out` (`[batch * chunk_dim]`).
    pub fn sample_batch_in_place(
        &self,
        obs: &[f32],
        init_noise: &[f32],
        batch: usize,
        k_steps: usize,
        out: &mut [f32],
        sc: &mut SamplerScratch,
    ) {
        assert!(
            batch > 0 && k_steps > 0,
            "batch and sampling steps must be positive"
        );
        assert!(
            !self.layers.is_empty(),
            "policy must have at least one layer"
        );
        let cd = self.chunk_dim;
        let od = self.obs_dim;
        let in_dim = cd + TIME_DIM + od;
        assert!(
            self.scratch_fits(sc, batch, in_dim),
            "SamplerScratch too small for batch"
        );
        assert_eq!(obs.len(), batch * od, "obs slice length mismatch");
        assert_eq!(
            init_noise.len(),
            batch * cd,
            "init_noise slice length mismatch"
        );
        assert_eq!(out.len(), batch * cd, "out slice length mismatch");
        out.copy_from_slice(init_noise);
        let dt = 1.0 / k_steps as f32;

        for step in 0..k_steps {
            let t = step as f32 * dt;
            let te = time_features(t, &sc.freqs);
            for k in 0..batch {
                let base = k * in_dim;
                sc.cond_inp[base..base + cd].copy_from_slice(&out[k * cd..(k + 1) * cd]);
                sc.cond_inp[base + cd..base + cd + TIME_DIM].copy_from_slice(&te);
                let dst = &mut sc.cond_inp[base + cd + TIME_DIM..base + in_dim];
                let src = &obs[k * od..(k + 1) * od];
                if let Some(n) = &self.obs_norm {
                    n.normalize_into(src, dst);
                } else {
                    dst.copy_from_slice(src);
                }
            }
            self.forward_layers(
                batch,
                &sc.cond_inp[..batch * in_dim],
                &mut sc.vel[..batch * cd],
                &mut sc.buf_a,
                &mut sc.buf_b,
            );
            for (o, &v) in out.iter_mut().zip(&sc.vel[..batch * cd]) {
                *o += v * dt;
            }
        }
    }

    /// Rejects invalid inputs or scratch before sampling and never returns success with
    /// nonfinite output. Treat the output as unusable if this returns an error.
    ///
    /// Deadline-aware adaptive-K `B=1` inference (`PE-24`).
    pub fn sample_deadline_aware(
        &self,
        obs: &[f32],
        init_noise: &[f32],
        cfg: DeadlineConfig,
        out: &mut [f32],
        sc: &mut SamplerScratch,
    ) -> Result<InferenceDecision, EngineError> {
        let t0 = Instant::now();
        let chosen_k = cfg.chosen_k()?;
        validate_model(self, 1)?;
        let in_dim = self.chunk_dim + TIME_DIM + self.obs_dim;
        if obs.len() != self.obs_dim
            || init_noise.len() != self.chunk_dim
            || out.len() != self.chunk_dim
            || !self.scratch_fits(sc, 1, in_dim)
        {
            return Err(EngineError::Layout);
        }
        if !obs.iter().chain(init_noise).all(|x| x.is_finite()) {
            return Err(EngineError::InvalidRequest);
        }
        self.sample_batch_in_place(obs, init_noise, 1, chosen_k, out, sc);
        if !out.iter().all(|x| x.is_finite()) {
            return Err(EngineError::Runner(
                "nonfinite deadline sampler output".into(),
            ));
        }
        let elapsed = t0.elapsed();
        Ok(InferenceDecision {
            chosen_k,
            elapsed_us: elapsed.as_micros() as u64,
            deadline_missed: cfg.missed(elapsed),
        })
    }

    pub fn save_checkpoint(&self, path: &Path) -> io::Result<()> {
        validate_model(self, 1)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid FFIF model"))?;
        std::fs::write(path, self.0.encode(FFIF, 1.)?)
    }

    pub fn load_checkpoint(path: &Path) -> io::Result<Self> {
        use std::io::Read;
        let inv = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m);
        let mut file = std::fs::File::open(path)?;
        let mut header = [0u8; 17];
        file.read_exact(&mut header)
            .map_err(|_| inv("invalid FFIF checkpoint header"))?;
        if header.starts_with(FFIF) {
            let mut bytes = header.to_vec();
            file.read_to_end(&mut bytes)?;
            let (w, _) = FlowWeights::decode(&bytes, FFIF)?;
            let policy = Self(w);
            validate_model(&policy, 1).map_err(|_| inv("invalid FFIF layout"))?;
            return Ok(policy);
        }
        if &header[0..4] != MAGIC || header[4] != LEGACY_VERSION {
            return Err(inv("invalid FFIF checkpoint header"));
        }
        let mut data = Vec::from(header);
        file.read_to_end(&mut data)?;
        let mut pos = 5usize;
        let read_u32 = |pos: &mut usize| -> io::Result<usize> {
            if *pos + 4 > data.len() {
                return Err(inv("truncated u32"));
            }
            let v =
                u32::from_le_bytes([data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]]);
            *pos += 4;
            Ok(v as usize)
        };
        let obs_dim = read_u32(&mut pos)?;
        let chunk_dim = read_u32(&mut pos)?;
        let n_layers = read_u32(&mut pos)?;
        if obs_dim == 0 || chunk_dim == 0 || n_layers == 0 || n_layers > 32 {
            return Err(inv("invalid FFIF dimensions"));
        }
        let mut expected_in = chunk_dim
            .checked_add(TIME_DIM)
            .and_then(|n| n.checked_add(obs_dim))
            .ok_or_else(|| inv("FFIF input dimension overflow"))?;
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let in_dim = read_u32(&mut pos)?;
            let out_dim = read_u32(&mut pos)?;
            if in_dim != expected_in || out_dim == 0 {
                return Err(inv("disconnected or zero-sized FFIF layer"));
            }
            let nw = in_dim.checked_mul(out_dim).ok_or_else(|| inv("overflow"))?;
            let nbytes = nw
                .checked_add(out_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| inv("overflow"))?;
            let end = pos.checked_add(nbytes).ok_or_else(|| inv("overflow"))?;
            if end > data.len() {
                return Err(inv("truncated weights"));
            }
            let mut w = Vec::with_capacity(nw);
            for &c in data[pos..pos + nw * 4].as_chunks::<4>().0 {
                w.push(f32::from_le_bytes(c));
            }
            pos += nw * 4;
            let mut b = Vec::with_capacity(out_dim);
            for &c in data[pos..pos + out_dim * 4].as_chunks::<4>().0 {
                b.push(f32::from_le_bytes(c));
            }
            pos += out_dim * 4;
            if !w.iter().chain(&b).all(|v| v.is_finite()) {
                return Err(inv("nonfinite FFIF parameter"));
            }
            layers.push(InferenceLayer {
                in_dim,
                out_dim,
                w,
                b,
            });
            expected_in = out_dim;
        }
        if expected_in != chunk_dim || pos != data.len() {
            return Err(inv("invalid FFIF final layer or trailing bytes"));
        }
        let policy = Self(FlowWeights {
            obs_dim,
            chunk_dim,
            layers,
            obs_norm: None,
        });
        validate_model(&policy, 1).map_err(|_| inv("invalid FFIF model layout"))?;
        Ok(policy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn import_v1_and_write_inference_only_v2() {
        let mut legacy = b"FFIF".to_vec();
        legacy.push(1);
        for d in [1u32, 1, 1, 10, 1] {
            legacy.extend(d.to_le_bytes());
        }
        for _ in 0..11 {
            legacy.extend(0.25f32.to_le_bytes());
        }
        let path = std::env::temp_dir().join(format!("ffif-migrate-{}", std::process::id()));
        std::fs::write(&path, legacy).unwrap();
        let p = FlowInferencePolicy::load_checkpoint(&path).unwrap();
        assert_eq!(p.layers[0].w, [0.25; 10]);
        p.save_checkpoint(&path).unwrap();
        let mut bytes = std::fs::read(&path).unwrap();
        assert!(bytes.starts_with(FFIF));
        assert_eq!(FlowWeights::decode(&bytes, FFIF).unwrap().0, p.0);
        bytes.extend(b"ADAM");
        assert!(FlowWeights::decode(&bytes, FFIF).is_err());
        std::fs::remove_file(path).unwrap();
    }
    #[test]
    fn checkpoint_roundtrip_and_invalid_schema_rejected() {
        let mut pol = FlowInferencePolicy::new_seeded(8, 16, 32, 7);
        let mut norm = ObsNormalizer::new(8);
        norm.update(&[1.; 8]);
        pol.obs_norm = Some(norm);
        let p = std::env::temp_dir().join(format!("ffif-test-{}.bin", std::process::id()));
        pol.save_checkpoint(&p).unwrap();
        let loaded = FlowInferencePolicy::load_checkpoint(&p).unwrap();
        let _ = std::fs::remove_file(&p);

        let obs = vec![0.25f32; 8];
        let noise = vec![0.1f32; 16];
        let mut sc1 = SamplerScratch::new(&pol, 1);
        let mut sc2 = SamplerScratch::new(&loaded, 1);
        let mut o1 = vec![0.0f32; 16];
        let mut o2 = vec![0.0f32; 16];
        pol.sample_batch_in_place(&obs, &noise, 1, 8, &mut o1, &mut sc1);
        loaded.sample_batch_in_place(&obs, &noise, 1, 8, &mut o2, &mut sc2);
        assert_eq!(o1, o2);

        let bad = std::env::temp_dir().join(format!("ffif-bad-{}.bin", std::process::id()));
        std::fs::write(&bad, b"NOPE").unwrap();
        assert!(FlowInferencePolicy::load_checkpoint(&bad).is_err());
        let _ = std::fs::remove_file(&bad);
    }

    fn one_step_deadline() -> DeadlineConfig {
        DeadlineConfig {
            min_k: 1,
            max_k: 1,
            budget_us: 1_000_000,
            step_estimate_us: 1,
        }
    }

    #[test]
    fn deadline_sampler_rejects_scratch_from_narrower_model() {
        let narrow = FlowInferencePolicy::new_seeded(2, 1, 2, 7);
        let wide = FlowInferencePolicy::new_seeded(2, 1, 128, 7);
        let mut scratch = SamplerScratch::new(&narrow, 1);
        let mut out = [42.0];
        assert!(matches!(
            wide.sample_deadline_aware(
                &[0.0; 2],
                &[0.0],
                one_step_deadline(),
                &mut out,
                &mut scratch
            ),
            Err(EngineError::Layout)
        ));
        assert_eq!(out, [42.0]);
    }

    #[test]
    fn deadline_sampler_rejects_nonfinite_inputs_and_outputs() {
        let mut policy = FlowInferencePolicy::new_seeded(2, 1, 2, 7);
        let mut scratch = SamplerScratch::new(&policy, 1);
        let mut out = [42.0];
        for (obs, noise) in [([f32::NAN, 0.0], [0.0]), ([0.0; 2], [f32::INFINITY])] {
            assert!(matches!(
                policy.sample_deadline_aware(
                    &obs,
                    &noise,
                    one_step_deadline(),
                    &mut out,
                    &mut scratch
                ),
                Err(EngineError::InvalidRequest)
            ));
            assert_eq!(out, [42.0]);
        }
        policy.layers[0].w.fill(0.0);
        policy.layers[0].b.fill(f32::MAX);
        policy.layers[1].w.fill(2.0);
        policy.layers[1].b.fill(0.0);
        policy.layers[2].w.fill(1.0);
        policy.layers[2].b.fill(0.0);
        assert!(matches!(
            policy.sample_deadline_aware(
                &[0.0; 2],
                &[0.0],
                one_step_deadline(),
                &mut out,
                &mut scratch
            ),
            Err(EngineError::Runner(_))
        ));
    }

    #[test]
    fn deadline_boundary_preserves_fractional_microseconds() {
        let mut cfg = DeadlineConfig {
            min_k: 2,
            max_k: 8,
            budget_us: 40,
            step_estimate_us: 10,
        };
        for ns in [39_999, 40_000, 40_001] {
            assert_eq!(cfg.missed(Duration::from_nanos(ns)), ns > 40_000);
        }
        for (budget, expected) in [(1, 2), (39, 3), (40, 4), (80, 8), (81, 8)] {
            cfg.budget_us = budget;
            assert_eq!(cfg.chosen_k().unwrap(), expected);
        }
    }

    #[test]
    fn batch_64_and_deadline_aware_work() {
        let pol = FlowInferencePolicy::new_seeded(64, 256, 64, 11);
        let mut sc = SamplerScratch::new(&pol, 64);
        let obs = vec![0.1f32; 64 * 64];
        let noise = vec![0.0f32; 64 * 256];
        let mut out = vec![0.0f32; 64 * 256];
        pol.sample_batch_in_place(&obs, &noise, 64, 4, &mut out, &mut sc);
        assert!(out.iter().all(|v| v.is_finite()));

        let mut o1 = vec![0.0f32; 256];
        let dec = pol.sample_deadline_aware(
            &obs[..64],
            &noise[..256],
            DeadlineConfig {
                min_k: 2,
                max_k: 8,
                budget_us: 20_000,
                step_estimate_us: 100,
            },
            &mut o1,
            &mut sc,
        );
        let dec = dec.unwrap();
        assert_eq!(dec.chosen_k, 8);
        assert!(!dec.deadline_missed);
    }

    #[test]
    fn malformed_ffif_is_rejected_at_load_and_save() {
        let good = FlowInferencePolicy::new_seeded(2, 1, 3, 7);
        let p = std::env::temp_dir().join(format!("ffif-validation-{}.bin", std::process::id()));
        good.save_checkpoint(&p).unwrap();
        let bytes = std::fs::read(&p).unwrap();
        let weight = bytes.windows(4).position(|x| x == b"WGHT").unwrap();
        let bias = bytes.windows(4).position(|x| x == b"BIAS").unwrap();
        for (offset, bits) in [
            (17, 0u32),
            (21, 0),
            (17, u32::MAX),
            (bias + 8, f32::NAN.to_bits()),
            (weight + 8, f32::NAN.to_bits()),
            (weight + 8, f32::INFINITY.to_bits()),
            (weight + 4, u32::MAX),
        ] {
            let mut corrupted = bytes.clone();
            corrupted[offset..offset + 4].copy_from_slice(&bits.to_le_bytes());
            std::fs::write(&p, corrupted).unwrap();
            assert!(
                FlowInferencePolicy::load_checkpoint(&p).is_err(),
                "offset={offset}, bits={bits}"
            );
        }
        let mut trailing = bytes.clone();
        trailing.push(0);
        std::fs::write(&p, trailing).unwrap();
        assert!(FlowInferencePolicy::load_checkpoint(&p).is_err());

        // Keep the input width and payload consistent while changing the expected output.
        let mut wrong_width = bytes;
        wrong_width[6..10].copy_from_slice(&1u32.to_le_bytes());
        wrong_width[10..14].copy_from_slice(&2u32.to_le_bytes());
        std::fs::write(&p, wrong_width).unwrap();
        assert!(FlowInferencePolicy::load_checkpoint(&p).is_err());
        let mut disconnected = good.clone();
        disconnected.layers[1].in_dim += 1;
        assert!(disconnected.save_checkpoint(&p).is_err());
        let mut nonfinite = good;
        nonfinite.layers[0].w[0] = f32::NAN;
        assert!(nonfinite.save_checkpoint(&p).is_err());
        let _ = std::fs::remove_file(p);
    }

    #[test]
    fn deadline_configuration_rejects_invalid_ranges() {
        let p = FlowInferencePolicy::new_seeded(2, 1, 3, 7);
        let mut scratch = SamplerScratch::new(&p, 1);
        let mut out = [0.0];
        for (min_k, max_k, estimate) in [
            (2, 1, 10),
            (0, 1, 10),
            (1, 0, 10),
            (1, 2, 0),
            (1, (1 << 24) + 1, 10),
        ] {
            let cfg = DeadlineConfig {
                min_k,
                max_k,
                step_estimate_us: estimate,
                budget_us: 100,
            };
            assert!(matches!(
                p.sample_deadline_aware(&[0.; 2], &[0.], cfg, &mut out, &mut scratch),
                Err(EngineError::InvalidRequest)
            ));
        }
    }

    #[test]
    #[should_panic(expected = "batch and sampling steps must be positive")]
    fn zero_sampling_steps_cannot_be_silently_promoted() {
        let p = FlowInferencePolicy::new_seeded(2, 1, 3, 7);
        let mut scratch = SamplerScratch::new(&p, 1);
        p.sample_batch_in_place(&[0.; 2], &[0.], 1, 0, &mut [0.], &mut scratch);
    }
}
