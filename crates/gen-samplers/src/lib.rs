//! Explicit solvers. Supply a condition-bound velocity field and reusable workspace.
use gen_core::{
    check, same, PolicyError, Result, SamplingDiagnostics, SamplingTrace, VelocityField,
};
use std::time::Instant;
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    Euler,
    Heun,
    Rk4,
    Adaptive { atol: f32, rtol: f32 },
}
impl Method {
    pub fn cost(self) -> usize {
        match self {
            Self::Euler => 1,
            Self::Rk4 => 4,
            _ => 2,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct SamplingConfig {
    pub method: Method,
    pub start: f32,
    pub end: f32,
    pub steps: usize,
    pub max_nfe: usize,
}
impl SamplingConfig {
    pub fn unit(method: Method, steps: usize) -> Self {
        Self {
            method,
            start: 0.,
            end: 1.,
            steps,
            max_nfe: usize::MAX,
        }
    }
}
#[derive(Default)]
pub struct Scratch {
    buf: Vec<f32>,
}
impl Scratch {
    pub fn new(n: usize, method: Method) -> Self {
        let mut s = Self::default();
        s.prepare(n, method);
        s
    }
    fn prepare(&mut self, n: usize, m: Method) {
        let lanes = match m {
            Method::Euler => 1,
            Method::Rk4 => 5,
            _ => 3,
        };
        self.buf.resize(n * lanes, 0.)
    }
    pub fn bytes(&self) -> usize {
        self.buf.capacity() * 4
    }
}
#[inline]
fn stage(x: &[f32], k: &[f32], dt: f32, y: &mut [f32]) {
    for ((v, &a), &b) in y.iter_mut().zip(x).zip(k) {
        *v = a + dt * b
    }
}
pub fn euler_step(x: &mut [f32], v: &[f32], dt: f32) -> Result<()> {
    same(x.len(), &[v.len()])?;
    check(dt.is_finite())?;
    for (a, &b) in x.iter_mut().zip(v) {
        *a += dt * b
    }
    Ok(())
}
fn attempt(
    f: &mut impl VelocityField,
    x: &mut [f32],
    t: f32,
    h: f32,
    m: Method,
    s: &mut Scratch,
) -> Result<(f32, f32)> {
    let n = x.len();
    let (k1, rest) = s.buf.split_at_mut(n);
    f.velocity(x, t, k1)?;
    if m == Method::Euler {
        euler_step(x, k1, h)?;
        return Ok((0., 0.));
    }
    let (tmp, rest) = rest.split_at_mut(n);
    let (k2, rest) = rest.split_at_mut(n);
    if m == Method::Rk4 {
        let (k3, k4) = rest.split_at_mut(n);
        stage(x, k1, h * 0.5, tmp);
        f.velocity(tmp, t + h * 0.5, k2)?;
        stage(x, k2, h * 0.5, tmp);
        f.velocity(tmp, t + h * 0.5, k3)?;
        stage(x, k3, h, tmp);
        f.velocity(tmp, t + h, k4)?;
        for i in 0..n {
            x[i] += h / 6. * (k1[i] + 2. * (k2[i] + k3[i]) + k4[i])
        }
        return Ok((0., 0.));
    }
    stage(x, k1, h, tmp);
    f.velocity(tmp, t + h, k2)?;
    let mut sq = 0.;
    let mut normalized = 0.;
    if let Method::Adaptive { atol, rtol } = m {
        for i in 0..n {
            let err = h * 0.5 * (k2[i] - k1[i]);
            tmp[i] = x[i] + h * 0.5 * (k1[i] + k2[i]);
            let scale = atol + rtol * x[i].abs().max(tmp[i].abs());
            sq += (err as f64).powi(2);
            normalized += (err as f64 / scale as f64).powi(2)
        }
        let norm = (normalized / n as f64).sqrt() as f32;
        if !norm.is_finite() {
            return Err(PolicyError::NonFinite);
        }
        if norm <= 1. {
            x.copy_from_slice(tmp)
        }
        return Ok(((sq / n as f64).sqrt() as f32, norm));
    }
    for i in 0..n {
        x[i] += h * 0.5 * (k1[i] + k2[i])
    }
    Ok((0., 0.))
}
pub fn heun_step(
    f: &mut impl VelocityField,
    x: &mut [f32],
    t: f32,
    h: f32,
    s: &mut Scratch,
) -> Result<()> {
    solve_ode(
        f,
        x,
        SamplingConfig {
            start: t,
            end: t + h,
            ..SamplingConfig::unit(Method::Heun, 1)
        },
        s,
    )
    .map(drop)
}
pub fn rk4_step(
    f: &mut impl VelocityField,
    x: &mut [f32],
    t: f32,
    h: f32,
    s: &mut Scratch,
) -> Result<()> {
    solve_ode(
        f,
        x,
        SamplingConfig {
            start: t,
            end: t + h,
            ..SamplingConfig::unit(Method::Rk4, 1)
        },
        s,
    )
    .map(drop)
}
pub fn solve_ode(
    f: &mut impl VelocityField,
    x: &mut [f32],
    cfg: SamplingConfig,
    s: &mut Scratch,
) -> Result<SamplingDiagnostics> {
    integrate(f, x, cfg, s, None)
}
pub fn sample_with_trace(
    f: &mut impl VelocityField,
    x: &mut [f32],
    cfg: SamplingConfig,
    s: &mut Scratch,
    trace: &mut SamplingTrace,
) -> Result<SamplingDiagnostics> {
    integrate(f, x, cfg, s, Some(trace))
}
pub fn resume_sampling(
    f: &mut impl VelocityField,
    trace: &SamplingTrace,
    index: usize,
    x: &mut [f32],
    mut remaining: SamplingConfig,
    s: &mut Scratch,
) -> Result<SamplingDiagnostics> {
    let state = trace.state(index)?;
    same(x.len(), &[state.len()])?;
    x.copy_from_slice(state);
    remaining.start = trace.times[index];
    solve_ode(f, x, remaining, s)
}
pub fn sample_with_budget(
    f: &mut impl VelocityField,
    x: &mut [f32],
    mut cfg: SamplingConfig,
    s: &mut Scratch,
) -> Result<SamplingDiagnostics> {
    cfg.steps = cfg.steps.min(cfg.max_nfe / cfg.method.cost());
    if cfg.steps == 0 {
        return Err(PolicyError::Budget);
    }
    solve_ode(f, x, cfg, s)
}
pub fn adaptive_solve(
    f: &mut impl VelocityField,
    x: &mut [f32],
    cfg: SamplingConfig,
    s: &mut Scratch,
) -> Result<SamplingDiagnostics> {
    check(matches!(cfg.method, Method::Adaptive { .. }))?;
    solve_ode(f, x, cfg, s)
}
fn integrate(
    f: &mut impl VelocityField,
    x: &mut [f32],
    cfg: SamplingConfig,
    s: &mut Scratch,
    mut trace: Option<&mut SamplingTrace>,
) -> Result<SamplingDiagnostics> {
    let begin = Instant::now();
    let SamplingConfig {
        method,
        start,
        end,
        steps,
        max_nfe,
    } = cfg;
    check(!x.is_empty() && steps > 0 && start != end && (end - start).is_finite())?;
    let adaptive = matches!(method, Method::Adaptive { .. });
    if let Method::Adaptive { atol, rtol } = method {
        check(atol > 0. && rtol >= 0. && (atol + rtol).is_finite())?
    } else if steps > max_nfe / method.cost() {
        return Err(PolicyError::Budget);
    }
    s.prepare(x.len(), method);
    let mut d = SamplingDiagnostics {
        scratch_bytes: s.bytes(),
        ..Default::default()
    };
    if let Some(tr) = trace.as_deref_mut() {
        tr.states.clear();
        tr.times.clear();
        tr.states.extend_from_slice(x);
        tr.times.push(start)
    }
    let mut t = start;
    let mut h = (end - start) / steps as f32;
    loop {
        if method.cost() > max_nfe - d.nfe {
            return Err(PolicyError::Budget);
        }
        let last = if adaptive {
            h.abs() >= (end - t).abs()
        } else {
            d.accepted + 1 == steps
        };
        if adaptive && last {
            h = end - t
        }
        if t + h == t {
            return Err(PolicyError::Singular);
        }
        let (err, norm) = attempt(f, x, t, h, method, s)?;
        d.nfe += method.cost();
        if norm <= 1. {
            d.accepted += 1;
            t = if last {
                end
            } else if adaptive {
                t + h
            } else {
                start + d.accepted as f32 * h
            };
            if adaptive {
                d.error = Some(d.error.unwrap_or(0.).max(err))
            }
            if let Some(tr) = trace.as_deref_mut() {
                tr.states.extend_from_slice(x);
                tr.times.push(t)
            }
            if last || (adaptive && t == end) {
                break;
            }
        } else {
            d.rejected += 1
        }
        if adaptive {
            h *= (0.9 / norm.sqrt()).clamp(0.2, 5.)
        }
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(PolicyError::NonFinite);
    }
    d.elapsed = begin.elapsed();
    d.trace_bytes = trace.map_or(0, |t| t.bytes());
    Ok(d)
}
/// Additive isotropic diffusion. z is a supplied standard normal increment.
pub fn euler_maruyama_step(
    x: &mut [f32],
    drift: &[f32],
    diffusion: f32,
    dt: f32,
    z: &[f32],
) -> Result<()> {
    same(x.len(), &[drift.len(), z.len()])?;
    check(dt.is_finite() && diffusion.is_finite())?;
    let s = diffusion * dt.abs().sqrt();
    for i in 0..x.len() {
        x[i] += drift[i] * dt + s * z[i]
    }
    Ok(())
}
pub fn solve_sde(
    f: &mut impl VelocityField,
    x: &mut [f32],
    cfg: SamplingConfig,
    diffusion: impl Fn(f32) -> f32,
    increments: &[f32],
    s: &mut Scratch,
) -> Result<SamplingDiagnostics> {
    let begin = Instant::now();
    check(
        cfg.method == Method::Euler
            && cfg.steps > 0
            && cfg.start != cfg.end
            && (cfg.end - cfg.start).is_finite(),
    )?;
    if cfg.steps > cfg.max_nfe {
        return Err(PolicyError::Budget);
    }
    same(
        x.len().checked_mul(cfg.steps).ok_or(PolicyError::Shape)?,
        &[increments.len()],
    )?;
    s.prepare(x.len(), Method::Euler);
    let dt = (cfg.end - cfg.start) / cfg.steps as f32;
    for (i, z) in increments.chunks_exact(x.len()).enumerate() {
        let t = cfg.start + i as f32 * dt;
        f.velocity(x, t, &mut s.buf)?;
        euler_maruyama_step(x, &s.buf, diffusion(t), dt, z)?
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(PolicyError::NonFinite);
    }
    Ok(SamplingDiagnostics {
        elapsed: begin.elapsed(),
        nfe: cfg.steps,
        accepted: cfg.steps,
        scratch_bytes: s.bytes(),
        ..Default::default()
    })
}
/// Cumulative alpha at current and destination noise levels. eta=0 is deterministic.
pub fn ddim_step(
    x: &mut [f32],
    eps: &[f32],
    alpha: f32,
    prev: f32,
    eta: f32,
    z: &[f32],
) -> Result<()> {
    same(x.len(), &[eps.len(), z.len()])?;
    check(0. < alpha && alpha < prev && prev <= 1. && (0.0..=1.).contains(&eta))?;
    let sigma = eta * ((1. - prev) / (1. - alpha) * (1. - alpha / prev)).sqrt();
    let a = (prev / alpha).sqrt();
    let b = (1. - prev - sigma * sigma).max(0.).sqrt() - a * (1. - alpha).sqrt();
    for i in 0..x.len() {
        x[i] = a * x[i] + b * eps[i] + sigma * z[i]
    }
    Ok(())
}
/// Posterior variance (fixed-small).
pub fn ddpm_step(x: &mut [f32], eps: &[f32], alpha: f32, prev: f32, z: &[f32]) -> Result<()> {
    ddim_step(x, eps, alpha, prev, 1., z)
}

/// Reparameterize a diagonal Gaussian with externally supplied noise.
pub fn gaussian_step(
    g: gen_core::GaussianTransition<'_>,
    noise: &[f32],
    out: &mut [f32],
) -> Result<()> {
    same(out.len(), &[g.mean.len(), g.std.len(), noise.len()])?;
    for i in 0..out.len() {
        check(g.std[i] >= 0. && g.std[i].is_finite())?;
        out[i] = g.mean[i] + g.std[i] * noise[i]
    }
    Ok(())
}
