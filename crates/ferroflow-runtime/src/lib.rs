//! FerroFlow standalone inference runtime (`PE-20`–`PE-24`):
//! - Zero trainer/autodiff dependencies. Default CPU build is std-only.
//! - Versioned binary checkpoint (`FFIF` v1) with schema validation.
//! - Zero-allocation fixed-shape ODE sampler fast path (`SamplerScratch`).
//! - Deadline-aware adaptive-K sampling mode with explicit miss reporting.

mod batching;
#[cfg(feature = "diffusion")]
mod ddim;
pub use batching::*;
#[cfg(feature = "diffusion")]
pub use ddim::Ddim;
#[cfg(feature = "gpu")]
mod vulkan;
#[cfg(feature = "gpu")]
pub use vulkan::VulkanRunner;

use std::io;
use std::path::Path;
use std::time::Instant;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
const MAGIC: &[u8; 4] = b"FFIF";
const FORMAT_VER: u8 = 1;
const TIME_DIM: usize = 8;

#[derive(Clone)]
pub struct InferenceLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

/// Standalone no-autodiff flow-matching policy for serving (`PE-20`).
#[derive(Clone)]
pub struct FlowInferencePolicy {
    pub obs_dim: usize,
    pub chunk_dim: usize,
    pub layers: Vec<InferenceLayer>,
}

/// Preallocated fixed-shape scratch buffers: 0 heap allocations per decision (`PE-21`).
pub struct SamplerScratch {
    max_dim: usize,
    buf_a: Vec<f32>,
    buf_b: Vec<f32>,
    cond_inp: Vec<f32>,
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
        let mut freqs = [0.0f32; TIME_DIM / 2];
        for (i, f) in freqs.iter_mut().enumerate() {
            *f = ((2 * i) as f32 * -(10_000.0f32.ln()) / TIME_DIM as f32).exp();
        }
        Self {
            max_dim,
            buf_a: vec![0.0; max_batch * max_dim],
            buf_b: vec![0.0; max_batch * max_dim],
            cond_inp: vec![0.0; max_batch * in_dim],
            freqs,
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

#[derive(Clone, Copy, Debug)]
pub struct InferenceDecision {
    pub chosen_k: usize,
    pub elapsed_us: u64,
    pub deadline_missed: bool,
}

#[inline(always)]
fn dot8(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0.0f32; 8];
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    for (x, y) in ac.iter().zip(bc.iter()) {
        s[0] += x[0] * y[0];
        s[1] += x[1] * y[1];
        s[2] += x[2] * y[2];
        s[3] += x[3] * y[3];
        s[4] += x[4] * y[4];
        s[5] += x[5] * y[5];
        s[6] += x[6] * y[6];
        s[7] += x[7] * y[7];
    }
    let mut sum = (s[0] + s[1]) + (s[2] + s[3]) + (s[4] + s[5]) + (s[6] + s[7]);
    for (&x, &y) in ar.iter().zip(br.iter()) {
        sum += x * y;
    }
    sum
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
        let in_dim = chunk_dim + TIME_DIM + obs_dim;
        let dims = [in_dim, width, width, chunk_dim];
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
        Self {
            obs_dim,
            chunk_dim,
            layers,
        }
    }

    #[inline]
    fn forward_into(&self, batch: usize, sc: &mut SamplerScratch) {
        let in_dim = self.chunk_dim + TIME_DIM + self.obs_dim;
        sc.buf_a[..batch * in_dim].copy_from_slice(&sc.cond_inp[..batch * in_dim]);
        let last = self.layers.len() - 1;
        let mut a_is_src = true;
        for (li, layer) in self.layers.iter().enumerate() {
            let (src, dst) = if a_is_src {
                (
                    &sc.buf_a[..batch * layer.in_dim],
                    &mut sc.buf_b[..batch * layer.out_dim],
                )
            } else {
                (
                    &sc.buf_b[..batch * layer.in_dim],
                    &mut sc.buf_a[..batch * layer.out_dim],
                )
            };
            for row in 0..batch {
                let xr = &src[row * layer.in_dim..(row + 1) * layer.in_dim];
                let yr = &mut dst[row * layer.out_dim..(row + 1) * layer.out_dim];
                for o in 0..layer.out_dim {
                    let wr = &layer.w[o * layer.in_dim..(o + 1) * layer.in_dim];
                    let z = layer.b[o] + dot8(xr, wr);
                    yr[o] = if li != last {
                        z / (1.0 + (-z).exp())
                    } else {
                        z
                    };
                }
            }
            a_is_src = !a_is_src;
        }
        if !a_is_src {
            let n = batch * self.chunk_dim;
            sc.buf_a[..n].copy_from_slice(&sc.buf_b[..n]);
        }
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
        let cd = self.chunk_dim;
        let od = self.obs_dim;
        let in_dim = cd + TIME_DIM + od;
        debug_assert!(sc.buf_a.len() >= batch * sc.max_dim);
        debug_assert_eq!(out.len(), batch * cd);
        out.copy_from_slice(init_noise);
        let dt = 1.0 / k_steps.max(1) as f32;
        let half = TIME_DIM / 2;

        for step in 0..k_steps.max(1) {
            let t = step as f32 * dt;
            let mut te = [0.0f32; TIME_DIM];
            for i in 0..half {
                let arg = t * sc.freqs[i] * 2.0 * std::f32::consts::PI;
                te[i] = arg.sin();
                te[half + i] = arg.cos();
            }
            for k in 0..batch {
                let base = k * in_dim;
                sc.cond_inp[base..base + cd].copy_from_slice(&out[k * cd..(k + 1) * cd]);
                sc.cond_inp[base + cd..base + cd + TIME_DIM].copy_from_slice(&te);
                sc.cond_inp[base + cd + TIME_DIM..base + in_dim]
                    .copy_from_slice(&obs[k * od..(k + 1) * od]);
            }
            self.forward_into(batch, sc);
            for (o, &v) in out.iter_mut().zip(sc.buf_a[..batch * cd].iter()) {
                *o += v * dt;
            }
        }
    }

    /// Deadline-aware adaptive-K `B=1` inference (`PE-24`).
    pub fn sample_deadline_aware(
        &self,
        obs: &[f32],
        init_noise: &[f32],
        cfg: DeadlineConfig,
        out: &mut [f32],
        sc: &mut SamplerScratch,
    ) -> InferenceDecision {
        let t0 = Instant::now();
        let est = cfg.step_estimate_us.max(1);
        let affordable = (cfg.budget_us / est) as usize;
        let chosen_k = affordable.clamp(cfg.min_k.max(1), cfg.max_k.max(1));
        self.sample_batch_in_place(obs, init_noise, 1, chosen_k, out, sc);
        let elapsed_us = t0.elapsed().as_micros() as u64;
        InferenceDecision {
            chosen_k,
            elapsed_us,
            deadline_missed: elapsed_us > cfg.budget_us,
        }
    }

    pub fn save_checkpoint(&self, path: &Path) -> io::Result<()> {
        let mut buf = Vec::new();
        buf.extend_from_slice(MAGIC);
        buf.push(FORMAT_VER);
        buf.extend_from_slice(&(self.obs_dim as u32).to_le_bytes());
        buf.extend_from_slice(&(self.chunk_dim as u32).to_le_bytes());
        buf.extend_from_slice(&(self.layers.len() as u32).to_le_bytes());
        for l in &self.layers {
            buf.extend_from_slice(&(l.in_dim as u32).to_le_bytes());
            buf.extend_from_slice(&(l.out_dim as u32).to_le_bytes());
            for &v in l.w.iter().chain(l.b.iter()) {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(path, buf)
    }

    pub fn load_checkpoint(path: &Path) -> io::Result<Self> {
        let data = std::fs::read(path)?;
        let inv = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m);
        if data.len() < 17 || &data[0..4] != MAGIC || data[4] != FORMAT_VER {
            return Err(inv("invalid FFIF checkpoint header"));
        }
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
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let in_dim = read_u32(&mut pos)?;
            let out_dim = read_u32(&mut pos)?;
            let nw = in_dim.checked_mul(out_dim).ok_or_else(|| inv("overflow"))?;
            let nbytes = (nw + out_dim)
                .checked_mul(4)
                .ok_or_else(|| inv("overflow"))?;
            if pos + nbytes > data.len() {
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
            layers.push(InferenceLayer {
                in_dim,
                out_dim,
                w,
                b,
            });
        }
        if pos != data.len() {
            return Err(inv("trailing bytes in FFIF checkpoint"));
        }
        Ok(Self {
            obs_dim,
            chunk_dim,
            layers,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_roundtrip_and_invalid_schema_rejected() {
        let pol = FlowInferencePolicy::new_seeded(8, 16, 32, 7);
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
        assert_eq!(dec.chosen_k, 8);
        assert!(!dec.deadline_missed);
    }
}
