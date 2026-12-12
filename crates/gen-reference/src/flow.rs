//! Existing FerroFlow flow checkpoints as condition-bound generative policies.
use ferroflow::{
    gen_policy::{time_embed, FlowPolicy},
    mlp::NetScratch,
};
use gen_core::*;
use gen_samplers::{sample_with_trace, solve_ode, Method, SamplingConfig, Scratch};
use std::time::Instant;
pub struct Flow<'a>(pub &'a FlowPolicy);
pub struct Workspace {
    solver: Scratch,
    input: Vec<f32>,
    backend: Backend,
}
enum Backend {
    General(NetScratch),
    #[cfg(target_arch = "x86_64")]
    Tile {
        a: Vec<[f32; 8]>,
        b: Vec<[f32; 8]>,
    },
}
#[cfg(target_arch = "x86_64")]
fn can_tile(p: &FlowPolicy, batch: usize) -> bool {
    batch == 8
        && matches!(p.net.act, ferroflow::mlp::Activation::SiLU)
        && p.net.layers.iter().all(|l| l.out_dim.is_multiple_of(8))
        && is_x86_feature_detected!("avx")
        && is_x86_feature_detected!("fma")
}
impl Backend {
    fn new(p: &FlowPolicy, batch: usize) -> Self {
        #[cfg(target_arch = "x86_64")]
        if can_tile(p, batch) {
            let max = p
                .net
                .layers
                .iter()
                .map(|l| l.out_dim)
                .max()
                .unwrap()
                .max(p.chunk_dim + 8 + p.obs_dim);
            return Self::Tile {
                a: vec![[0.; 8]; max],
                b: vec![[0.; 8]; max],
            };
        }
        Self::General(NetScratch::new(&p.net, batch))
    }
    fn bytes(&self) -> usize {
        match self {
            Self::General(n) => {
                4 * (n.delta_a.capacity()
                    + n.delta_b.capacity()
                    + n.pre
                        .iter()
                        .chain(&n.post)
                        .map(Vec::capacity)
                        .sum::<usize>())
            }
            #[cfg(target_arch = "x86_64")]
            Self::Tile { a, b } => 32 * (a.capacity() + b.capacity()),
        }
    }
}
impl Workspace {
    pub fn new(p: &FlowPolicy, batch: usize) -> Self {
        Self::for_method(p, batch, Method::Euler)
    }
    pub fn for_method(p: &FlowPolicy, batch: usize, method: Method) -> Self {
        let d = p.chunk_dim + 8 + p.obs_dim;
        Self {
            solver: Scratch::new(p.chunk_dim * batch, method),
            input: vec![0.; batch * d],
            backend: Backend::new(p, batch),
        }
    }
    fn bytes(&self) -> usize {
        4 * self.input.capacity() + self.backend.bytes()
    }
}
fn fill(p: &FlowPolicy, obs: &[f32], x: &[f32], t: f32, input: &mut [f32]) {
    let te = time_embed(t);
    let c = p.chunk_dim;
    let d = c + 8 + p.obs_dim;
    for (i, row) in input.chunks_exact_mut(d).enumerate() {
        row[..c].copy_from_slice(&x[i * c..][..c]);
        row[c..c + 8].copy_from_slice(&te);
        row[c + 8..].copy_from_slice(&obs[i * p.obs_dim..][..p.obs_dim]);
    }
}
/// Feature-major tile. Each SIMD lane is an independent example.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
fn tile(p: &FlowPolicy, input: &[f32], out: &mut [f32], a: &mut [[f32; 8]], b: &mut [[f32; 8]]) {
    let d = p.chunk_dim + 8 + p.obs_dim;
    for (i, v) in a[..d].iter_mut().enumerate() {
        for j in 0..8 {
            v[j] = input[j * d + i]
        }
    }
    let (mut src, mut dst) = (a, b);
    for (li, l) in p.net.layers.iter().enumerate() {
        let n = l.in_dim;
        let m = l.out_dim;
        for (idx, rows) in dst[..m].as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let i = 8 * idx;
            let w: [&[f32]; 8] = std::array::from_fn(|k| &l.w[(i + k) * n..][..n]);
            let x = &src[..n];

            {
                use std::arch::x86_64::*;
                // SAFETY: FMA implies AVX. Each load/store accesses exactly one [f32;8]
                // through unaligned intrinsics. Inputs and output are disjoint borrowed slices.
                unsafe {
                    let mut acc = [_mm256_setzero_ps(); 8];
                    for (k, lanes) in x.iter().enumerate() {
                        let v = _mm256_loadu_ps(lanes.as_ptr());
                        for j in 0..8 {
                            acc[j] = _mm256_fmadd_ps(_mm256_set1_ps(w[j][k]), v, acc[j]);
                        }
                    }
                    for j in 0..8 {
                        _mm256_storeu_ps(
                            rows[j].as_mut_ptr(),
                            _mm256_add_ps(acc[j], _mm256_set1_ps(l.b[i + j])),
                        );
                    }
                }
            }
        }
        if li + 1 < p.net.layers.len() {
            for v in dst[..m].as_flattened_mut() {
                *v *= 1. / (1. + (-*v).exp())
            }
        }
        std::mem::swap(&mut src, &mut dst)
    }
    for (i, row) in out.chunks_exact_mut(p.chunk_dim).enumerate() {
        for (o, v) in row.iter_mut().zip(src.iter()) {
            *o = v[i]
        }
    }
}
impl Flow<'_> {
    fn run(
        &self,
        obs: &[f32],
        shape: Shape,
        x: &mut [f32],
        cfg: SamplingConfig,
        s: &mut Workspace,
        trace: Option<&mut SamplingTrace>,
    ) -> Result<SamplingDiagnostics> {
        let p = self.0;
        let batch = shape.0;
        shape.validate(x)?;
        same(p.chunk_dim, &[shape.1 * shape.2])?;
        same(
            batch.checked_mul(p.obs_dim).ok_or(PolicyError::Shape)?,
            &[obs.len()],
        )?;
        let d = p.chunk_dim + 8 + p.obs_dim;
        let compatible = match &s.backend {
            Backend::General(n) => {
                n.pre.len() == p.net.layers.len()
                    && p.net
                        .layers
                        .iter()
                        .zip(&n.pre)
                        .all(|(l, v)| v.len() == batch * l.out_dim)
            }
            #[cfg(target_arch = "x86_64")]
            Backend::Tile { a, .. } => {
                can_tile(p, batch)
                    && d <= a.len()
                    && p.net.layers.iter().all(|l| l.out_dim <= a.len())
            }
        };
        if s.input.len() != batch * d || !compatible {
            return Err(PolicyError::Shape);
        }
        let mut field = |v: &[f32], t: f32, y: &mut [f32]| {
            fill(p, obs, v, t, &mut s.input);
            match &mut s.backend {
                Backend::General(net) => {
                    y.copy_from_slice(p.net.forward_with_scratch(&s.input, batch, net))
                }
                #[cfg(target_arch = "x86_64")]
                Backend::Tile { a, b } => {
                    // SAFETY: can_tile checked both CPU features and the eight-lane shape.
                    unsafe { tile(p, &s.input, y, a, b) }
                }
            }
            Ok(())
        };
        let mut diag = match trace {
            Some(tr) => sample_with_trace(&mut field, x, cfg, &mut s.solver, tr),
            None => solve_ode(&mut field, x, cfg, &mut s.solver),
        }?;
        diag.scratch_bytes += s.bytes();
        Ok(diag)
    }
}
impl GenerativePolicy for Flow<'_> {
    type Condition = [f32];
    type Config = SamplingConfig;
    fn sample_from_noise(
        &self,
        obs: &[f32],
        shape: Shape,
        z: &[f32],
        cfg: &SamplingConfig,
    ) -> Result<SampleOutput> {
        let start = Instant::now();
        shape.validate(z)?;
        let mut actions = z.to_vec();
        let mut trace = SamplingTrace::default();
        let mut diagnostics = self.run(
            obs,
            shape,
            &mut actions,
            *cfg,
            &mut Workspace::new(self.0, shape.0),
            Some(&mut trace),
        )?;
        diagnostics.elapsed = start.elapsed();
        Ok(SampleOutput {
            shape,
            actions,
            trace: Some(trace),
            diagnostics,
        })
    }
}
impl Inference for Flow<'_> {
    type Scratch = Workspace;
    fn sample_into(
        &self,
        obs: &[f32],
        shape: Shape,
        z: &[f32],
        cfg: &SamplingConfig,
        out: &mut [f32],
        s: &mut Workspace,
    ) -> Result<SamplingDiagnostics> {
        let start = Instant::now();
        shape.validate(z)?;
        shape.validate(out)?;
        out.copy_from_slice(z);
        let mut d = self.run(obs, shape, out, *cfg, s, None)?;
        d.elapsed = start.elapsed();
        Ok(d)
    }
}
impl DifferentiablePolicy for Flow<'_> {
    fn noise_vjp(
        &self,
        obs: &[f32],
        shape: Shape,
        z: &[f32],
        cfg: &SamplingConfig,
        up: &[f32],
        grad: &mut [f32],
    ) -> Result<()> {
        if cfg.method != Method::Euler {
            return Err(PolicyError::Unsupported);
        }
        shape.validate(grad)?;
        shape.validate(up)?;
        let tr = self.sample_from_noise(obs, shape, z, cfg)?.trace.unwrap();
        let p = self.0;
        let mut net = p.net.clone();
        let d = p.chunk_dim + 8 + p.obs_dim;
        let mut input = vec![0.; d * shape.0];
        let h = (cfg.end - cfg.start) / cfg.steps as f32;
        grad.copy_from_slice(up);
        for i in (0..cfg.steps).rev() {
            fill(p, obs, tr.state(i)?, tr.times[i], &mut input);
            let (_, cache) = net.forward(&input, shape.0);
            let dx = net.backward(&cache, shape.0, grad, false);
            for (g, row) in grad.chunks_exact_mut(p.chunk_dim).zip(dx.chunks_exact(d)) {
                for (v, &a) in g.iter_mut().zip(row) {
                    *v += h * a
                }
            }
        }
        Ok(())
    }
}
