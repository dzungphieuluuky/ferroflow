//! Fixed-small DDPM and DDIM for FerroFlow epsilon checkpoints.
//! Reverse innovations are supplied in execution order, separate from initial noise.
use ferroflow::{
    gen_policy::{time_embed, DiffusionPolicy},
    mlp::NetScratch,
};
use gen_core::*;
use gen_samplers::ddim_step;
use std::time::Instant;
pub struct Diffusion<'a> {
    pub model: &'a DiffusionPolicy,
    pub innovations: &'a [f32],
}
pub struct Workspace {
    input: Vec<f32>,
    net: NetScratch,
}
impl Workspace {
    pub fn new(model: &DiffusionPolicy, batch: usize) -> Self {
        Self {
            input: vec![0.; batch * (model.chunk_dim + 8 + model.obs_dim)],
            net: NetScratch::new(&model.net, batch),
        }
    }
}
impl Diffusion<'_> {
    fn run(
        &self,
        obs: &[f32],
        shape: Shape,
        x: &mut [f32],
        eta: f32,
        w: &mut Workspace,
        mut trace: Option<&mut SamplingTrace>,
    ) -> Result<SamplingDiagnostics> {
        let start = Instant::now();
        let m = self.model;
        shape.validate(x)?;
        let b = shape.0;
        let c = m.chunk_dim;
        let n = c + 8 + m.obs_dim;
        same(c, &[shape.1 * shape.2])?;
        same(b * m.obs_dim, &[obs.len()])?;
        same(m.k_steps, &[m.alpha_bars.len()])?;
        check((0.0..=1.).contains(&eta))?;
        if eta > 0. {
            same(
                self.innovations.len(),
                &[m.k_steps.checked_mul(x.len()).ok_or(PolicyError::Shape)?],
            )?
        }
        if w.input.len() != b * n
            || w.net.pre.len() != m.net.layers.len()
            || m.net
                .layers
                .iter()
                .zip(&w.net.pre)
                .any(|(l, v)| v.len() != b * l.out_dim)
        {
            return Err(PolicyError::Shape);
        }
        if let Some(t) = trace.as_deref_mut() {
            t.times.push(1.);
            t.states.extend_from_slice(x)
        }
        for (step, i) in (0..m.k_steps).rev().enumerate() {
            let t = i as f32 / m.k_steps as f32;
            let te = time_embed(t);
            for (j, row) in w.input.chunks_exact_mut(n).enumerate() {
                row[..c].copy_from_slice(&x[j * c..][..c]);
                row[c..c + 8].copy_from_slice(&te);
                row[c + 8..].copy_from_slice(&obs[j * m.obs_dim..][..m.obs_dim])
            }
            let eps = m.net.forward_with_scratch(&w.input, b, &mut w.net);
            let prev = if i == 0 { 1. } else { m.alpha_bars[i - 1] };
            let z = if eta == 0. {
                eps
            } else {
                &self.innovations[step * x.len()..][..x.len()]
            };
            ddim_step(x, eps, m.alpha_bars[i], prev, eta, z)?;
            if let Some(tr) = trace.as_deref_mut() {
                tr.times.push(t);
                tr.states.extend_from_slice(x)
            }
        }
        if x.iter().any(|a| !a.is_finite()) {
            return Err(PolicyError::NonFinite);
        }
        let net = &w.net;
        Ok(SamplingDiagnostics {
            nfe: m.k_steps,
            accepted: m.k_steps,
            elapsed: start.elapsed(),
            trace_bytes: trace.map_or(0, |t| t.bytes()),
            scratch_bytes: 4
                * (w.input.capacity()
                    + net.delta_a.capacity()
                    + net.delta_b.capacity()
                    + net
                        .pre
                        .iter()
                        .chain(&net.post)
                        .map(Vec::capacity)
                        .sum::<usize>()),
            ..Default::default()
        })
    }
}
impl GenerativePolicy for Diffusion<'_> {
    type Config = f32;
    type Condition = [f32];
    fn sample_from_noise(
        &self,
        c: &[f32],
        shape: Shape,
        z: &[f32],
        eta: &f32,
    ) -> Result<SampleOutput> {
        let start = Instant::now();
        shape.validate(z)?;
        let mut actions = z.to_vec();
        let mut trace = SamplingTrace::default();
        let mut diagnostics = self.run(
            c,
            shape,
            &mut actions,
            *eta,
            &mut Workspace::new(self.model, shape.0),
            Some(&mut trace),
        )?;
        diagnostics.elapsed = start.elapsed();
        Ok(SampleOutput {
            actions,
            shape,
            trace: Some(trace),
            diagnostics,
        })
    }
}
impl Inference for Diffusion<'_> {
    type Scratch = Workspace;
    fn sample_into(
        &self,
        c: &[f32],
        shape: Shape,
        z: &[f32],
        eta: &f32,
        out: &mut [f32],
        w: &mut Workspace,
    ) -> Result<SamplingDiagnostics> {
        let start = Instant::now();
        shape.validate(z)?;
        shape.validate(out)?;
        out.copy_from_slice(z);
        let mut d = self.run(c, shape, out, *eta, w, None)?;
        d.elapsed = start.elapsed();
        Ok(d)
    }
}
