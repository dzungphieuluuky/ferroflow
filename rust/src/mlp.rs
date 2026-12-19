// Hand-written MLP with Tanh/ReLU/SiLU hidden layers, manual backprop, Adam state per layer.
// Batch-first row-major layouts. No autodiff framework: gradients are exact formulas.

use crate::env::Rng;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Activation {
    Tanh,
    ReLU,
    SiLU,
    ELU,
}

#[derive(Clone)]
pub struct Lin {
    pub in_dim: usize,
    pub out_dim: usize,
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    gw: Vec<f32>,
    gb: Vec<f32>,
    pub(crate) mw: Vec<f32>,
    pub(crate) mb: Vec<f32>,
    pub(crate) vw: Vec<f32>,
    pub(crate) vb: Vec<f32>,
}

impl Lin {
    pub fn new(rng: &mut Rng, in_dim: usize, out_dim: usize) -> Self {
        // Matches the per-entry std of orthogonal init with gain sqrt(2).
        let scale = (2.0 / in_dim.max(out_dim) as f32).sqrt();
        Self::new_with_scale(rng, in_dim, out_dim, scale)
    }
    pub fn new_with_scale(rng: &mut Rng, in_dim: usize, out_dim: usize, scale: f32) -> Self {
        let n = in_dim * out_dim;
        let w: Vec<f32> = (0..n).map(|_| rng.normal() * scale).collect();
        Lin {
            in_dim,
            out_dim,
            gw: vec![0.0; n],
            gb: vec![0.0; out_dim],
            mw: vec![0.0; n],
            mb: vec![0.0; out_dim],
            vw: vec![0.0; n],
            vb: vec![0.0; out_dim],
            w,
            b: vec![0.0; out_dim],
        }
    }
    /// Semi-orthogonal initialization (modified Gram-Schmidt QR) scaled by `gain`,
    /// matching PyTorch `nn.init.orthogonal_` on `(out_dim, in_dim)` weight matrices.
    pub fn new_orthogonal(rng: &mut Rng, in_dim: usize, out_dim: usize, gain: f32) -> Self {
        let n = in_dim * out_dim;
        let rows = out_dim;
        let cols = in_dim;
        let (k, m, transpose) = if rows <= cols {
            (rows, cols, false)
        } else {
            (cols, rows, true)
        };
        let mut basis: Vec<Vec<f64>> = (0..k)
            .map(|_| (0..m).map(|_| f64::from(rng.normal())).collect())
            .collect();
        for i in 0..k {
            // Two-pass modified Gram-Schmidt for numerical orthogonality.
            for _ in 0..2 {
                for j in 0..i {
                    let dot: f64 = basis[i].iter().zip(&basis[j]).map(|(&a, &b)| a * b).sum();
                    for c in 0..m {
                        basis[i][c] -= dot * basis[j][c];
                    }
                }
            }
            let norm = basis[i].iter().map(|&v| v * v).sum::<f64>().sqrt();
            if norm > 1e-12 {
                let inv = 1.0 / norm;
                for v in &mut basis[i] {
                    *v *= inv;
                }
            } else {
                basis[i][i % m] = 1.0;
            }
        }
        let mut w = vec![0.0f32; n];
        for r in 0..rows {
            for c in 0..cols {
                let val = if transpose { basis[c][r] } else { basis[r][c] };
                w[r * cols + c] = (val * f64::from(gain)) as f32;
            }
        }
        Lin {
            in_dim,
            out_dim,
            gw: vec![0.0; n],
            gb: vec![0.0; out_dim],
            mw: vec![0.0; n],
            mb: vec![0.0; out_dim],
            vw: vec![0.0; n],
            vb: vec![0.0; out_dim],
            w,
            b: vec![0.0; out_dim],
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_state(
        in_dim: usize,
        out_dim: usize,
        w: Vec<f32>,
        b: Vec<f32>,
        mw: Vec<f32>,
        mb: Vec<f32>,
        vw: Vec<f32>,
        vb: Vec<f32>,
    ) -> Self {
        let n = in_dim * out_dim;
        Lin {
            in_dim,
            out_dim,
            w,
            b,
            gw: vec![0.0; n],
            gb: vec![0.0; out_dim],
            mw,
            mb,
            vw,
            vb,
        }
    }
    pub fn zero_grad(&mut self) {
        for v in self.gw.iter_mut() {
            *v = 0.0;
        }
        for v in self.gb.iter_mut() {
            *v = 0.0;
        }
    }
    /// Read-only weight and bias gradients, in native output-major layout.
    pub fn gradients(&self) -> (&[f32], &[f32]) {
        (&self.gw, &self.gb)
    }

    /// Check all parameters, gradients and Adam moments without exposing mutable state.
    pub fn training_state_is_finite(&self) -> bool {
        [
            &self.w, &self.b, &self.gw, &self.gb, &self.mw, &self.mb, &self.vw, &self.vb,
        ]
        .into_iter()
        .flatten()
        .all(|x| x.is_finite())
    }
    pub fn grad_norm_sq(&self) -> f32 {
        let mut s = 0.0f32;
        for v in self.gw.iter() {
            s += v * v;
        }
        for v in self.gb.iter() {
            s += v * v;
        }
        s
    }
    pub fn scale_grad(&mut self, scale: f32) {
        for v in self.gw.iter_mut() {
            *v *= scale;
        }
        for v in self.gb.iter_mut() {
            *v *= scale;
        }
    }
    pub fn adam_step(&mut self, lr: f32, t: f32) {
        adam_apply(&mut self.w, &self.gw, &mut self.mw, &mut self.vw, lr, t);
        adam_apply(&mut self.b, &self.gb, &mut self.mb, &mut self.vb, lr, t);
    }
    pub fn adam_scaled_zero(&mut self, scale: f32, step_lr: f32, eps_hat: f32) {
        adam_apply_scaled_zero(
            &mut self.w,
            &mut self.gw,
            &mut self.mw,
            &mut self.vw,
            scale,
            step_lr,
            eps_hat,
        );
        adam_apply_scaled_zero(
            &mut self.b,
            &mut self.gb,
            &mut self.mb,
            &mut self.vb,
            scale,
            step_lr,
            eps_hat,
        );
    }
    pub fn adam_zero_polyak(&mut self, target: &mut Lin, step_lr: f32, eps_hat: f32, tau: f32) {
        adam_apply_zero_polyak(
            &mut self.w,
            &mut target.w,
            &mut self.gw,
            &mut self.mw,
            &mut self.vw,
            step_lr,
            eps_hat,
            tau,
        );
        adam_apply_zero_polyak(
            &mut self.b,
            &mut target.b,
            &mut self.gb,
            &mut self.mb,
            &mut self.vb,
            step_lr,
            eps_hat,
            tau,
        );
    }
    pub fn copy_params_from(&mut self, other: &Lin) {
        self.w.copy_from_slice(&other.w);
        self.b.copy_from_slice(&other.b);
    }
    pub fn polyak_from(&mut self, other: &Lin, tau: f32) {
        let keep = 1.0 - tau;
        for (dst, src) in self.w.iter_mut().zip(other.w.iter()) {
            *dst = keep * *dst + tau * *src;
        }
        for (dst, src) in self.b.iter_mut().zip(other.b.iter()) {
            *dst = keep * *dst + tau * *src;
        }
    }
}

#[inline]
fn adam_constants(lr: f32, t: f32) -> (f32, f32) {
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-5f32);
    let bc1 = 1.0 - b1.powf(t);
    let bc2_sqrt = (1.0 - b2.powf(t)).sqrt();
    (lr * bc2_sqrt / bc1, eps * bc2_sqrt)
}

#[inline(always)]
fn adam_apply_scaled_zero_inner(
    p: &mut [f32],
    g: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    scale: f32,
    step_lr: f32,
    eps_hat: f32,
) {
    let n = p.len();
    assert!(g.len() == n && m.len() == n && v.len() == n);
    for (((pi, gi_ref), mi_ref), vi_ref) in p
        .iter_mut()
        .zip(g.iter_mut())
        .zip(m.iter_mut())
        .zip(v.iter_mut())
    {
        let gi = *gi_ref * scale;
        *gi_ref = 0.0;
        let mi = 0.9 * *mi_ref + 0.1 * gi;
        let vi = 0.999 * *vi_ref + 0.001 * gi * gi;
        *mi_ref = mi;
        *vi_ref = vi;
        *pi -= step_lr * mi / (vi.sqrt() + eps_hat);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn adam_apply_scaled_zero_avx512(
    p: &mut [f32],
    g: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    scale: f32,
    step_lr: f32,
    eps_hat: f32,
) {
    adam_apply_scaled_zero_inner(p, g, m, v, scale, step_lr, eps_hat);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn adam_apply_scaled_zero_avx2(
    p: &mut [f32],
    g: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    scale: f32,
    step_lr: f32,
    eps_hat: f32,
) {
    adam_apply_scaled_zero_inner(p, g, m, v, scale, step_lr, eps_hat);
}

/// Fused gradient scaling + Adam update + gradient zeroing in a single memory pass.
fn adam_apply_scaled_zero(
    p: &mut [f32],
    g: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    scale: f32,
    step_lr: f32,
    eps_hat: f32,
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") {
        // SAFETY: guarded by runtime CPU feature detection; inner body is safe Rust.
        unsafe { adam_apply_scaled_zero_avx512(p, g, m, v, scale, step_lr, eps_hat) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: guarded by runtime CPU feature detection; inner body is safe Rust.
        unsafe { adam_apply_scaled_zero_avx2(p, g, m, v, scale, step_lr, eps_hat) };
        return;
    }
    adam_apply_scaled_zero_inner(p, g, m, v, scale, step_lr, eps_hat);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn adam_apply_zero_polyak_inner(
    p: &mut [f32],
    target: &mut [f32],
    g: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    step_lr: f32,
    eps_hat: f32,
    tau: f32,
) {
    let n = p.len();
    assert!(target.len() == n && g.len() == n && m.len() == n && v.len() == n);
    let keep = 1.0 - tau;
    for ((((pi, ti), gi_ref), mi_ref), vi_ref) in p
        .iter_mut()
        .zip(target.iter_mut())
        .zip(g.iter_mut())
        .zip(m.iter_mut())
        .zip(v.iter_mut())
    {
        let gi = *gi_ref;
        *gi_ref = 0.0;
        let mi = 0.9 * *mi_ref + 0.1 * gi;
        let vi = 0.999 * *vi_ref + 0.001 * gi * gi;
        *mi_ref = mi;
        *vi_ref = vi;
        let np = *pi - step_lr * mi / (vi.sqrt() + eps_hat);
        *pi = np;
        *ti = keep * *ti + tau * np;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn adam_apply_zero_polyak_avx512(
    p: &mut [f32],
    target: &mut [f32],
    g: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    step_lr: f32,
    eps_hat: f32,
    tau: f32,
) {
    adam_apply_zero_polyak_inner(p, target, g, m, v, step_lr, eps_hat, tau);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn adam_apply_zero_polyak_avx2(
    p: &mut [f32],
    target: &mut [f32],
    g: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    step_lr: f32,
    eps_hat: f32,
    tau: f32,
) {
    adam_apply_zero_polyak_inner(p, target, g, m, v, step_lr, eps_hat, tau);
}

/// Fused Adam update + gradient zeroing + Polyak target blending in a single pass.
#[allow(clippy::too_many_arguments)]
fn adam_apply_zero_polyak(
    p: &mut [f32],
    target: &mut [f32],
    g: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    step_lr: f32,
    eps_hat: f32,
    tau: f32,
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") {
        // SAFETY: guarded by runtime CPU feature detection; inner body is safe Rust.
        unsafe { adam_apply_zero_polyak_avx512(p, target, g, m, v, step_lr, eps_hat, tau) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: guarded by runtime CPU feature detection; inner body is safe Rust.
        unsafe { adam_apply_zero_polyak_avx2(p, target, g, m, v, step_lr, eps_hat, tau) };
        return;
    }
    adam_apply_zero_polyak_inner(p, target, g, m, v, step_lr, eps_hat, tau);
}

fn adam_apply(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr: f32, t: f32) {
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-5f32);
    let bc1 = 1.0 - b1.powf(t);
    let bc2 = 1.0 - b2.powf(t);
    for i in 0..p.len() {
        m[i] = b1 * m[i] + (1.0 - b1) * g[i];
        v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
        let mh = m[i] / bc1;
        let vh = v[i] / bc2;
        p[i] -= lr * mh / (vh.sqrt() + eps);
    }
}

/// Per-hidden-layer LayerNorm with learnable affine scale `g` (gamma) and shift `b` (beta).
#[derive(Clone)]
pub struct LayerNorm {
    pub dim: usize,
    pub g: Vec<f32>,
    pub b: Vec<f32>,
    gg: Vec<f32>,
    gb: Vec<f32>,
    pub(crate) mg: Vec<f32>,
    pub(crate) mb: Vec<f32>,
    pub(crate) vg: Vec<f32>,
    pub(crate) vb: Vec<f32>,
}

const LN_EPS: f32 = 1e-5;

impl LayerNorm {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            g: vec![1.0; dim],
            b: vec![0.0; dim],
            gg: vec![0.0; dim],
            gb: vec![0.0; dim],
            mg: vec![0.0; dim],
            mb: vec![0.0; dim],
            vg: vec![0.0; dim],
            vb: vec![0.0; dim],
        }
    }

    pub(crate) fn from_state(
        dim: usize,
        g: Vec<f32>,
        b: Vec<f32>,
        mg: Vec<f32>,
        mb: Vec<f32>,
        vg: Vec<f32>,
        vb: Vec<f32>,
    ) -> Self {
        Self {
            dim,
            g,
            b,
            gg: vec![0.0; dim],
            gb: vec![0.0; dim],
            mg,
            mb,
            vg,
            vb,
        }
    }

    pub fn zero_grad(&mut self) {
        self.gg.fill(0.0);
        self.gb.fill(0.0);
    }

    pub fn training_state_is_finite(&self) -> bool {
        [
            &self.g, &self.b, &self.gg, &self.gb, &self.mg, &self.mb, &self.vg, &self.vb,
        ]
        .into_iter()
        .flatten()
        .all(|x| x.is_finite())
    }

    pub fn grad_norm_sq(&self) -> f32 {
        let mut s = 0.0f32;
        for &v in &self.gg {
            s += v * v;
        }
        for &v in &self.gb {
            s += v * v;
        }
        s
    }

    pub fn scale_grad(&mut self, scale: f32) {
        for v in &mut self.gg {
            *v *= scale;
        }
        for v in &mut self.gb {
            *v *= scale;
        }
    }

    pub fn adam_step(&mut self, lr: f32, t: f32) {
        adam_apply(&mut self.g, &self.gg, &mut self.mg, &mut self.vg, lr, t);
        adam_apply(&mut self.b, &self.gb, &mut self.mb, &mut self.vb, lr, t);
    }

    pub fn adam_scaled_zero(&mut self, scale: f32, step_lr: f32, eps_hat: f32) {
        adam_apply_scaled_zero(
            &mut self.g,
            &mut self.gg,
            &mut self.mg,
            &mut self.vg,
            scale,
            step_lr,
            eps_hat,
        );
        adam_apply_scaled_zero(
            &mut self.b,
            &mut self.gb,
            &mut self.mb,
            &mut self.vb,
            scale,
            step_lr,
            eps_hat,
        );
    }

    pub fn adam_zero_polyak(
        &mut self,
        target: &mut LayerNorm,
        step_lr: f32,
        eps_hat: f32,
        tau: f32,
    ) {
        adam_apply_zero_polyak(
            &mut self.g,
            &mut target.g,
            &mut self.gg,
            &mut self.mg,
            &mut self.vg,
            step_lr,
            eps_hat,
            tau,
        );
        adam_apply_zero_polyak(
            &mut self.b,
            &mut target.b,
            &mut self.gb,
            &mut self.mb,
            &mut self.vb,
            step_lr,
            eps_hat,
            tau,
        );
    }

    pub fn copy_params_from(&mut self, other: &LayerNorm) {
        self.g.copy_from_slice(&other.g);
        self.b.copy_from_slice(&other.b);
    }

    pub fn polyak_from(&mut self, other: &LayerNorm, tau: f32) {
        let keep = 1.0 - tau;
        for (dst, src) in self.g.iter_mut().zip(other.g.iter()) {
            *dst = keep * *dst + tau * *src;
        }
        for (dst, src) in self.b.iter_mut().zip(other.b.iter()) {
            *dst = keep * *dst + tau * *src;
        }
    }

    /// Fused LayerNorm + Activation in-place (runtime-dispatched AVX-512 / AVX2+FMA).
    #[inline]
    pub fn forward_act_inplace(&self, x: &mut [f32], act: Activation, batch: usize) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx512f") {
            // SAFETY: guarded by runtime CPU feature detection.
            unsafe { ln_forward_act_inplace_avx512(self, x, act, batch) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: guarded by runtime CPU feature detection.
            unsafe { ln_forward_act_inplace_avx2(self, x, act, batch) };
            return;
        }
        ln_forward_act_inplace_inner(self, x, act, batch);
    }

    /// Fused LayerNorm + Activation writing normalized cache + post-activation in one pass.
    #[inline]
    pub fn forward_act_cached(
        &self,
        pre: &mut [f32],
        post: &mut [f32],
        x_hat_out: &mut [f32],
        inv_std_out: &mut [f32],
        act: Activation,
        batch: usize,
    ) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx512f") {
            // SAFETY: guarded by runtime CPU feature detection.
            unsafe {
                ln_forward_act_cached_avx512(self, pre, post, x_hat_out, inv_std_out, act, batch)
            };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: guarded by runtime CPU feature detection.
            unsafe {
                ln_forward_act_cached_avx2(self, pre, post, x_hat_out, inv_std_out, act, batch)
            };
            return;
        }
        ln_forward_act_cached_inner(self, pre, post, x_hat_out, inv_std_out, act, batch);
    }

    /// Fused Activation-backward + LayerNorm-backward in-place (runtime-dispatched AVX-512 / AVX2+FMA).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn backward_act_inplace<const PARAMETERS: bool>(
        &mut self,
        grad: &mut [f32],
        pre: &[f32],
        post: &[f32],
        x_hat: &[f32],
        inv_std: &[f32],
        act: Activation,
        batch: usize,
    ) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx512f") {
            // SAFETY: guarded by runtime CPU feature detection.
            unsafe {
                ln_backward_act_inplace_avx512::<PARAMETERS>(
                    self, grad, pre, post, x_hat, inv_std, act, batch,
                )
            };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: guarded by runtime CPU feature detection.
            unsafe {
                ln_backward_act_inplace_avx2::<PARAMETERS>(
                    self, grad, pre, post, x_hat, inv_std, act, batch,
                )
            };
            return;
        }
        ln_backward_act_inplace_inner::<PARAMETERS>(
            self, grad, pre, post, x_hat, inv_std, act, batch,
        );
    }
}

/// 4-way ILP unrolled sum to break serial FP32 add dependency chains.
#[inline(always)]
fn sum_4way(s: &[f32]) -> f32 {
    let mut a = [0.0f32; 4];
    let (chunks, rem) = s.as_chunks::<4>();
    for c in chunks {
        a[0] += c[0];
        a[1] += c[1];
        a[2] += c[2];
        a[3] += c[3];
    }
    let mut sum = (a[0] + a[1]) + (a[2] + a[3]);
    for &v in rem {
        sum += v;
    }
    sum
}

/// 4-way ILP unrolled centered variance sum.
#[inline(always)]
fn var_4way(s: &[f32], mean: f32) -> f32 {
    let mut a = [0.0f32; 4];
    let (chunks, rem) = s.as_chunks::<4>();
    for c in chunks {
        let d0 = c[0] - mean;
        let d1 = c[1] - mean;
        let d2 = c[2] - mean;
        let d3 = c[3] - mean;
        a[0] += d0 * d0;
        a[1] += d1 * d1;
        a[2] += d2 * d2;
        a[3] += d3 * d3;
    }
    let mut sum = (a[0] + a[1]) + (a[2] + a[3]);
    for &v in rem {
        let d = v - mean;
        sum += d * d;
    }
    sum
}

#[inline(always)]
fn ln_forward_act_inplace_inner(ln: &LayerNorm, x: &mut [f32], act: Activation, batch: usize) {
    #[inline(always)]
    fn run(ln: &LayerNorm, x: &mut [f32], batch: usize, f: impl Fn(f32) -> f32) {
        let d = ln.dim;
        let inv_d = 1.0 / d as f32;
        for row in 0..batch {
            let s = &mut x[row * d..(row + 1) * d];
            let mean = sum_4way(s) * inv_d;
            let var = var_4way(s, mean) * inv_d;
            let inv_std = 1.0 / (var + LN_EPS).sqrt();
            for ((sv, &gv), &bv) in s.iter_mut().zip(&ln.g).zip(&ln.b) {
                let y = gv * ((*sv - mean) * inv_std) + bv;
                *sv = f(y);
            }
        }
    }
    match act {
        Activation::ELU => run(ln, x, batch, elu_scalar),
        Activation::Tanh => run(ln, x, batch, fast_tanh),
        Activation::ReLU => run(ln, x, batch, |z| z.max(0.0)),
        Activation::SiLU => run(ln, x, batch, |z| z / (1.0 + (-z).exp())),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn ln_forward_act_inplace_avx512(
    ln: &LayerNorm,
    x: &mut [f32],
    act: Activation,
    batch: usize,
) {
    ln_forward_act_inplace_inner(ln, x, act, batch);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ln_forward_act_inplace_avx2(
    ln: &LayerNorm,
    x: &mut [f32],
    act: Activation,
    batch: usize,
) {
    ln_forward_act_inplace_inner(ln, x, act, batch);
}

#[inline(always)]
fn ln_forward_act_cached_inner(
    ln: &LayerNorm,
    pre: &mut [f32],
    post: &mut [f32],
    x_hat_out: &mut [f32],
    inv_std_out: &mut [f32],
    act: Activation,
    batch: usize,
) {
    #[inline(always)]
    fn run(
        ln: &LayerNorm,
        pre: &mut [f32],
        post: &mut [f32],
        x_hat_out: &mut [f32],
        inv_std_out: &mut [f32],
        batch: usize,
        f: impl Fn(f32) -> f32,
    ) {
        let d = ln.dim;
        let inv_d = 1.0 / d as f32;
        for (row, inv_slot) in inv_std_out.iter_mut().enumerate().take(batch) {
            let s = &mut pre[row * d..(row + 1) * d];
            let p_row = &mut post[row * d..(row + 1) * d];
            let xh_row = &mut x_hat_out[row * d..(row + 1) * d];
            let mean = sum_4way(s) * inv_d;
            let var = var_4way(s, mean) * inv_d;
            let inv_std = 1.0 / (var + LN_EPS).sqrt();
            *inv_slot = inv_std;
            for ((((sv, pv), xhv), &gv), &bv) in s
                .iter_mut()
                .zip(p_row.iter_mut())
                .zip(xh_row.iter_mut())
                .zip(&ln.g)
                .zip(&ln.b)
            {
                let xh = (*sv - mean) * inv_std;
                *xhv = xh;
                let y = gv * xh + bv;
                *sv = y;
                *pv = f(y);
            }
        }
    }
    match act {
        Activation::ELU => run(ln, pre, post, x_hat_out, inv_std_out, batch, elu_scalar),
        Activation::Tanh => run(ln, pre, post, x_hat_out, inv_std_out, batch, fast_tanh),
        Activation::ReLU => run(ln, pre, post, x_hat_out, inv_std_out, batch, |z| z.max(0.0)),
        Activation::SiLU => run(ln, pre, post, x_hat_out, inv_std_out, batch, |z| {
            z / (1.0 + (-z).exp())
        }),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn ln_forward_act_cached_avx512(
    ln: &LayerNorm,
    pre: &mut [f32],
    post: &mut [f32],
    x_hat_out: &mut [f32],
    inv_std_out: &mut [f32],
    act: Activation,
    batch: usize,
) {
    ln_forward_act_cached_inner(ln, pre, post, x_hat_out, inv_std_out, act, batch);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ln_forward_act_cached_avx2(
    ln: &LayerNorm,
    pre: &mut [f32],
    post: &mut [f32],
    x_hat_out: &mut [f32],
    inv_std_out: &mut [f32],
    act: Activation,
    batch: usize,
) {
    ln_forward_act_cached_inner(ln, pre, post, x_hat_out, inv_std_out, act, batch);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn ln_backward_act_inplace_inner<const PARAMETERS: bool>(
    ln: &mut LayerNorm,
    grad: &mut [f32],
    pre: &[f32],
    post: &[f32],
    x_hat: &[f32],
    inv_std: &[f32],
    act: Activation,
    batch: usize,
) {
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn run<const PARAMETERS: bool>(
        ln: &mut LayerNorm,
        grad: &mut [f32],
        pre: &[f32],
        post: &[f32],
        x_hat: &[f32],
        inv_std: &[f32],
        batch: usize,
        df: impl Fn(f32, f32) -> f32,
    ) {
        let d = ln.dim;
        let inv_d = 1.0 / d as f32;
        for (row, &r) in inv_std.iter().enumerate().take(batch) {
            let base = row * d;
            let dy = &mut grad[base..base + d];
            let pre_row = &pre[base..base + d];
            let post_row = &post[base..base + d];
            let xh = &x_hat[base..base + d];
            let mut sum_dxh = 0.0f32;
            let mut sum_dxh_xh = 0.0f32;
            for j in 0..d {
                let g_out = dy[j] * df(pre_row[j], post_row[j]);
                if PARAMETERS {
                    ln.gg[j] += g_out * xh[j];
                    ln.gb[j] += g_out;
                }
                let dxh = g_out * ln.g[j];
                dy[j] = dxh;
                sum_dxh += dxh;
                sum_dxh_xh += dxh * xh[j];
            }
            let m1 = sum_dxh * inv_d;
            let m2 = sum_dxh_xh * inv_d;
            for (dyv, &xhv) in dy.iter_mut().zip(xh) {
                *dyv = r * (*dyv - m1 - xhv * m2);
            }
        }
    }
    match act {
        Activation::ELU => run::<PARAMETERS>(ln, grad, pre, post, x_hat, inv_std, batch, |z, y| {
            if z > 0.0 {
                1.0
            } else {
                y + 1.0
            }
        }),
        Activation::Tanh => {
            run::<PARAMETERS>(ln, grad, pre, post, x_hat, inv_std, batch, |_, y| {
                1.0 - y * y
            })
        }
        Activation::ReLU => {
            run::<PARAMETERS>(ln, grad, pre, post, x_hat, inv_std, batch, |z, _| {
                if z > 0.0 {
                    1.0
                } else {
                    0.0
                }
            })
        }
        Activation::SiLU => {
            run::<PARAMETERS>(ln, grad, pre, post, x_hat, inv_std, batch, |z, y| {
                let s = 1.0 / (1.0 + (-z).exp());
                s + y * (1.0 - s)
            })
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn ln_backward_act_inplace_avx512<const PARAMETERS: bool>(
    ln: &mut LayerNorm,
    grad: &mut [f32],
    pre: &[f32],
    post: &[f32],
    x_hat: &[f32],
    inv_std: &[f32],
    act: Activation,
    batch: usize,
) {
    ln_backward_act_inplace_inner::<PARAMETERS>(ln, grad, pre, post, x_hat, inv_std, act, batch);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn ln_backward_act_inplace_avx2<const PARAMETERS: bool>(
    ln: &mut LayerNorm,
    grad: &mut [f32],
    pre: &[f32],
    post: &[f32],
    x_hat: &[f32],
    inv_std: &[f32],
    act: Activation,
    batch: usize,
) {
    ln_backward_act_inplace_inner::<PARAMETERS>(ln, grad, pre, post, x_hat, inv_std, act, batch);
}

/// Reusable per-layer training scratch buffers for zero-allocation forward/backward (`PE-16`).
pub struct NetScratch {
    pub pre: Vec<Vec<f32>>,
    pub post: Vec<Vec<f32>>,
    pub ln_xhat: Vec<Vec<f32>>,
    pub ln_inv_std: Vec<Vec<f32>>,
    pub delta_a: Vec<f32>,
    pub delta_b: Vec<f32>,
}

impl NetScratch {
    pub fn new(net: &Net, max_batch: usize) -> Self {
        let mut pre = Vec::with_capacity(net.layers.len());
        let mut post = Vec::with_capacity(net.layers.len());
        let mut ln_xhat = Vec::with_capacity(net.layer_norms.len());
        let mut ln_inv_std = Vec::with_capacity(net.layer_norms.len());
        let mut max_dim = 1usize;
        for l in &net.layers {
            max_dim = max_dim.max(l.in_dim).max(l.out_dim);
            pre.push(vec![0.0; max_batch * l.out_dim]);
            post.push(vec![0.0; max_batch * l.out_dim]);
        }
        for ln in &net.layer_norms {
            ln_xhat.push(vec![0.0; max_batch * ln.dim]);
            ln_inv_std.push(vec![0.0; max_batch]);
        }
        Self {
            pre,
            post,
            ln_xhat,
            ln_inv_std,
            delta_a: vec![0.0; max_batch * max_dim],
            delta_b: vec![0.0; max_batch * max_dim],
        }
    }
}

#[derive(Clone)]
pub struct Net {
    pub layers: Vec<Lin>,
    pub act: Activation,
    /// Optional per-hidden-layer LayerNorm (`len == layers.len() - 1` when enabled, empty when off).
    pub layer_norms: Vec<LayerNorm>,
}

/// High-accuracy Padé [7/6] approximation to tanh(x), max error < 1e-6 on f32,
/// pure arithmetic so LLVM auto-vectorizes it with AVX2/AVX-512.
#[inline(always)]
fn fast_tanh(x: f32) -> f32 {
    let x = x.clamp(-4.97, 4.97);
    let x2 = x * x;
    let num = x * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2)));
    let den = 135135.0 + x2 * (62370.0 + x2 * (3150.0 + 28.0 * x2));
    num / den
}

#[inline(always)]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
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

// Keep tiny inference batches on the existing register-blocked path.
// Diagnostic-only scoped kernel routing. Ordinary GEMM builds have no TLS check.
#[cfg(feature = "gemm-diagnostics")]
std::thread_local! {
    static GEMM_ALLOWED: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

#[cfg(feature = "gemm-diagnostics")]
pub(crate) struct GemmScope {
    previous: bool,
    _thread_bound: std::marker::PhantomData<std::rc::Rc<()>>,
}

#[cfg(feature = "gemm-diagnostics")]
impl GemmScope {
    pub(crate) fn new(enabled: bool) -> Self {
        Self {
            previous: GEMM_ALLOWED.with(|v| v.replace(enabled)),
            _thread_bound: std::marker::PhantomData,
        }
    }
}

#[cfg(feature = "gemm-diagnostics")]
impl Drop for GemmScope {
    fn drop(&mut self) {
        GEMM_ALLOWED.with(|v| v.set(self.previous));
    }
}

#[cfg(feature = "gemm")]
fn use_gemm(batch: usize, input: usize, output: usize) -> bool {
    #[cfg(feature = "gemm-diagnostics")]
    if !GEMM_ALLOWED.with(|v| v.get()) {
        return false;
    }
    batch >= 16 && input.saturating_mul(output) >= 1024
}

/// Register-tiled 4x32 AVX-512 SGEMM for `C[M,N] = beta*C + op(A)*B` (N multiple of 32).
#[cfg(all(feature = "gemm", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn sgemm_4x32_avx512(
    m: usize,
    k: usize,
    n: usize,
    a: &[f32],
    transpose_a: bool,
    b: &[f32],
    beta: f32,
    c: &mut [f32],
) {
    let mut r = 0usize;
    while r + 4 <= m {
        let mut j = 0usize;
        while j < n {
            let mut acc0 = [0.0f32; 32];
            let mut acc1 = [0.0f32; 32];
            let mut acc2 = [0.0f32; 32];
            let mut acc3 = [0.0f32; 32];
            if beta != 0.0 {
                for t in 0..32 {
                    acc0[t] = beta * c[r * n + j + t];
                    acc1[t] = beta * c[(r + 1) * n + j + t];
                    acc2[t] = beta * c[(r + 2) * n + j + t];
                    acc3[t] = beta * c[(r + 3) * n + j + t];
                }
            }
            for kk in 0..k {
                let (a0, a1, a2, a3) = if transpose_a {
                    let base = kk * m + r;
                    (a[base], a[base + 1], a[base + 2], a[base + 3])
                } else {
                    (
                        a[r * k + kk],
                        a[(r + 1) * k + kk],
                        a[(r + 2) * k + kk],
                        a[(r + 3) * k + kk],
                    )
                };
                let brow = &b[kk * n + j..kk * n + j + 32];
                for t in 0..32 {
                    let bv = brow[t];
                    acc0[t] = a0.mul_add(bv, acc0[t]);
                    acc1[t] = a1.mul_add(bv, acc1[t]);
                    acc2[t] = a2.mul_add(bv, acc2[t]);
                    acc3[t] = a3.mul_add(bv, acc3[t]);
                }
            }
            c[r * n + j..r * n + j + 32].copy_from_slice(&acc0);
            c[(r + 1) * n + j..(r + 1) * n + j + 32].copy_from_slice(&acc1);
            c[(r + 2) * n + j..(r + 2) * n + j + 32].copy_from_slice(&acc2);
            c[(r + 3) * n + j..(r + 3) * n + j + 32].copy_from_slice(&acc3);
            j += 32;
        }
        r += 4;
    }
    while r < m {
        let mut j = 0usize;
        while j < n {
            let mut acc = [0.0f32; 32];
            if beta != 0.0 {
                for t in 0..32 {
                    acc[t] = beta * c[r * n + j + t];
                }
            }
            for kk in 0..k {
                let av = if transpose_a {
                    a[kk * m + r]
                } else {
                    a[r * k + kk]
                };
                let brow = &b[kk * n + j..kk * n + j + 32];
                for t in 0..32 {
                    acc[t] = av.mul_add(brow[t], acc[t]);
                }
            }
            c[r * n + j..r * n + j + 32].copy_from_slice(&acc);
            j += 32;
        }
        r += 1;
    }
}

/// C = op(A) * op(B) + beta * C, with contiguous row-major storage.
/// Validate dimensions and accessible lengths before entering the unsafe library.
#[cfg(feature = "gemm")]
#[allow(clippy::too_many_arguments)]
fn checked_sgemm(
    m: usize,
    k: usize,
    n: usize,
    a: &[f32],
    transpose_a: bool,
    b: &[f32],
    transpose_b: bool,
    beta: f32,
    c: &mut [f32],
) {
    assert!(m > 0 && k > 0 && n > 0);
    assert!(a.len() >= m.checked_mul(k).expect("GEMM A dimensions"));
    assert!(b.len() >= k.checked_mul(n).expect("GEMM B dimensions"));
    assert!(c.len() >= m.checked_mul(n).expect("GEMM C dimensions"));
    #[cfg(target_arch = "x86_64")]
    if !transpose_b && n.is_multiple_of(32) && is_x86_feature_detected!("avx512f") {
        // SAFETY: guarded by runtime CPU feature detection and slice length assertions above.
        unsafe { sgemm_4x32_avx512(m, k, n, a, transpose_a, b, beta, c) };
        return;
    }
    let mi = isize::try_from(m).expect("GEMM m stride");
    let ki = isize::try_from(k).expect("GEMM k stride");
    let ni = isize::try_from(n).expect("GEMM n stride");
    let (rsa, csa) = if transpose_a { (1, mi) } else { (ki, 1) };
    let (rsb, csb) = if transpose_b { (1, ki) } else { (ni, 1) };
    // SAFETY: checked products fit the borrowed slices. Input strides describe
    // contiguous matrices or their transposes. The output has unique row-major
    // elements, and its exclusive mutable borrow cannot overlap either input.
    // All slices remain alive throughout the synchronous GEMM call.
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.0,
            a.as_ptr(),
            rsa,
            csa,
            b.as_ptr(),
            rsb,
            csb,
            beta,
            c.as_mut_ptr(),
            ni,
            1,
        );
    }
}

#[inline]
fn linear_forward(layer: &Lin, cur: &[f32], pre: &mut [f32], batch: usize) {
    #[cfg(feature = "gemm")]
    let (in_dim, out_dim) = (layer.in_dim, layer.out_dim);
    #[cfg(feature = "gemm")]
    if use_gemm(batch, in_dim, out_dim) {
        let len = batch.checked_mul(out_dim).expect("GEMM output dimensions");
        for row in pre[..len].chunks_exact_mut(out_dim) {
            row.copy_from_slice(&layer.b[..out_dim]);
        }
        checked_sgemm(batch, in_dim, out_dim, cur, false, &layer.w, true, 1.0, pre);
        return;
    }
    #[cfg(all(feature = "exact-cpu", target_arch = "x86_64"))]
    if layer.in_dim >= 32 && is_x86_feature_detected!("avx2") {
        // SAFETY: only the instruction set differs. Slice bounds are checked in both paths.
        unsafe { forward_avx2(layer, cur, pre, batch) };
        return;
    }
    #[cfg(all(not(feature = "exact-cpu"), target_arch = "x86_64"))]
    if layer.in_dim >= 16 {
        if is_x86_feature_detected!("avx512f") {
            // SAFETY: guarded by runtime CPU feature detection.
            unsafe { forward_avx512(layer, cur, pre, batch) };
            return;
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: guarded by runtime CPU feature detection.
            unsafe { forward_avx2_fma(layer, cur, pre, batch) };
            return;
        }
    }
    forward_rows(layer, cur, pre, batch);
}

#[cfg(all(not(feature = "exact-cpu"), target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn forward_avx512(layer: &Lin, cur: &[f32], pre: &mut [f32], batch: usize) {
    forward_rows(layer, cur, pre, batch);
}

#[cfg(all(not(feature = "exact-cpu"), target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn forward_avx2_fma(layer: &Lin, cur: &[f32], pre: &mut [f32], batch: usize) {
    forward_rows(layer, cur, pre, batch);
}

#[cfg(all(feature = "exact-cpu", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn forward_avx2(layer: &Lin, cur: &[f32], pre: &mut [f32], batch: usize) {
    forward_rows(layer, cur, pre, batch);
}

// Inline into both targets to vectorize the same eight independent accumulators.
#[inline(always)]
fn forward_rows(layer: &Lin, cur: &[f32], pre: &mut [f32], batch: usize) {
    let (in_dim, out_dim) = (layer.in_dim, layer.out_dim);
    let mut row = 0usize;
    // 4-row register-blocked pass: reuses each weight row 4x from L1 cache.
    while row + 4 <= batch {
        let x0 = &cur[row * in_dim..(row + 1) * in_dim];
        let x1 = &cur[(row + 1) * in_dim..(row + 2) * in_dim];
        let x2 = &cur[(row + 2) * in_dim..(row + 3) * in_dim];
        let x3 = &cur[(row + 3) * in_dim..(row + 4) * in_dim];
        let b0 = row * out_dim;
        let b1 = (row + 1) * out_dim;
        let b2 = (row + 2) * out_dim;
        let b3 = (row + 3) * out_dim;
        for o in 0..out_dim {
            let w = &layer.w[o * in_dim..(o + 1) * in_dim];
            let bias = layer.b[o];
            pre[b0 + o] = bias + dot_f32(x0, w);
            pre[b1 + o] = bias + dot_f32(x1, w);
            pre[b2 + o] = bias + dot_f32(x2, w);
            pre[b3 + o] = bias + dot_f32(x3, w);
        }
        row += 4;
    }
    while row < batch {
        let xr = &cur[row * in_dim..(row + 1) * in_dim];
        let br = row * out_dim;
        for o in 0..out_dim {
            let w = &layer.w[o * in_dim..(o + 1) * in_dim];
            pre[br + o] = layer.b[o] + dot_f32(xr, w);
        }
        row += 1;
    }
}

/// Fast branchless exp(x) for x <= 0 (max error < 1e-6 on [-20, 0]), zero libm calls.
#[inline(always)]
fn fast_exp_neg(x: f32) -> f32 {
    let x = x.max(-20.0);
    const INV_LN2: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    // Since x <= 0, truncating (x * INV_LN2 - 0.5) toward zero rounds to nearest integer without libm `roundf`.
    let ni = (x * INV_LN2 - 0.5) as i32;
    let n = ni as f32;
    let r = (x - n * LN2_HI) - n * LN2_LO;
    let p =
        1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_668 + r * 0.008_333_334))));
    let pow2 = f32::from_bits(((ni + 127) as u32) << 23);
    p * pow2
}

#[inline(always)]
fn elu_scalar(z: f32) -> f32 {
    // Branchless predication: safe for all z, lowers to vcmpltps + vblendvps under AVX2/AVX-512.
    let neg = fast_exp_neg(z.min(0.0)) - 1.0;
    if z > 0.0 {
        z
    } else {
        neg
    }
}

#[inline]
fn apply_act(act: Activation, pre: &[f32], post: &mut [f32]) {
    match act {
        Activation::Tanh => {
            for (p, &z) in post.iter_mut().zip(pre.iter()) {
                *p = fast_tanh(z);
            }
        }
        Activation::ReLU => {
            for (p, &z) in post.iter_mut().zip(pre.iter()) {
                *p = z.max(0.0);
            }
        }
        Activation::SiLU => {
            for (p, &z) in post.iter_mut().zip(pre.iter()) {
                let sig = 1.0 / (1.0 + (-z).exp());
                *p = z * sig;
            }
        }
        Activation::ELU => {
            for (p, &z) in post.iter_mut().zip(pre.iter()) {
                *p = if z > 0.0 { z } else { fast_exp_neg(z) - 1.0 };
            }
        }
    }
}

#[inline]
fn apply_act_inplace(act: Activation, buf: &mut [f32]) {
    match act {
        Activation::Tanh => {
            for z in buf.iter_mut() {
                *z = fast_tanh(*z);
            }
        }
        Activation::ReLU => {
            for z in buf.iter_mut() {
                *z = z.max(0.0);
            }
        }
        Activation::SiLU => {
            for z in buf.iter_mut() {
                let sig = 1.0 / (1.0 + (-*z).exp());
                *z *= sig;
            }
        }
        Activation::ELU => {
            for z in buf.iter_mut() {
                if *z <= 0.0 {
                    *z = fast_exp_neg(*z) - 1.0;
                }
            }
        }
    }
}

// Experimental exact arithmetic kernel. Vector lanes represent independent
// destination elements, never different terms of the same reduction.
#[cfg(all(feature = "exact-cpu", target_arch = "x86_64"))]
mod exact_cpu {
    use std::arch::x86_64::*;

    pub(super) fn try_accumulate(
        dst: &mut [f32],
        matrix: &[f32],
        coeff: &[f32],
        stride: usize,
        rows: usize,
    ) -> bool {
        let width = dst.len();
        if width < 32 || rows < 16 || !is_x86_feature_detected!("avx2") {
            return false;
        }
        assert!(stride > 0);
        assert!(matrix.len() >= rows.checked_mul(width).expect("exact matrix dimensions"));
        let last = (rows - 1)
            .checked_mul(stride)
            .expect("exact coefficient stride");
        assert!(last < coeff.len());
        // SAFETY: AVX2 availability and all accessible row/stride bounds were
        // checked above. Exclusive destination and shared inputs cannot alias.
        unsafe { accumulate_avx2(dst, matrix, coeff, stride, rows) };
        true
    }

    #[target_feature(enable = "avx2")]
    unsafe fn accumulate_avx2(
        dst: &mut [f32],
        matrix: &[f32],
        coeff: &[f32],
        stride: usize,
        rows: usize,
    ) {
        let width = dst.len();
        let vector_width = width / 32 * 32;
        // SAFETY: every block is 32 elements wholly inside dst and each
        // matrix row; coefficient offsets were validated by the caller.
        unsafe {
            for col in (0..vector_width).step_by(32) {
                let out = dst.as_mut_ptr().add(col);
                let mut a = _mm256_loadu_ps(out);
                let mut b = _mm256_loadu_ps(out.add(8));
                let mut c = _mm256_loadu_ps(out.add(16));
                let mut d = _mm256_loadu_ps(out.add(24));
                for row in 0..rows {
                    let k = _mm256_set1_ps(*coeff.as_ptr().add(row * stride));
                    let x = matrix.as_ptr().add(row * width + col);
                    // Separate rounded multiplication and addition, in the
                    // original row order. Deliberately no FMA or horizontal sum.
                    a = _mm256_add_ps(a, _mm256_mul_ps(k, _mm256_loadu_ps(x)));
                    b = _mm256_add_ps(b, _mm256_mul_ps(k, _mm256_loadu_ps(x.add(8))));
                    c = _mm256_add_ps(c, _mm256_mul_ps(k, _mm256_loadu_ps(x.add(16))));
                    d = _mm256_add_ps(d, _mm256_mul_ps(k, _mm256_loadu_ps(x.add(24))));
                }
                _mm256_storeu_ps(out, a);
                _mm256_storeu_ps(out.add(8), b);
                _mm256_storeu_ps(out.add(16), c);
                _mm256_storeu_ps(out.add(24), d);
            }
        }
        // Preserve the same arithmetic for non-vector-aligned tails.
        for row in 0..rows {
            let k = coeff[row * stride];
            let x = &matrix[row * width + vector_width..(row + 1) * width];
            for (g, &v) in dst[vector_width..].iter_mut().zip(x) {
                *g += k * v;
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn exact_avx2_additive_gradient_matches_reference_bits() {
            let mut state = 0x12345678u32;
            let mut value = || {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                match state & 31 {
                    0 => -0.0,
                    1 => f32::from_bits(1),
                    2 => -f32::from_bits(1),
                    _ => ((state >> 8) as f32 / 8388608.0 - 1.0) * 3.0,
                }
            };
            let mut exercised = 0;
            for width in [1, 7, 8, 15, 17, 31, 32, 33, 63, 64, 65, 127, 128] {
                for rows in [1, 15, 16, 17, 64, 256] {
                    for stride in [1, 3, 64] {
                        let matrix: Vec<f32> = (0..width * rows).map(|_| value()).collect();
                        let coeff: Vec<f32> = (0..rows * stride).map(|_| value()).collect();
                        let mut reference: Vec<f32> = (0..width).map(|_| value()).collect();
                        let mut candidate = reference.clone();
                        for _ in 0..3 {
                            for row in 0..rows {
                                for (g, &x) in reference
                                    .iter_mut()
                                    .zip(&matrix[row * width..(row + 1) * width])
                                {
                                    *g += coeff[row * stride] * x;
                                }
                            }
                            let used =
                                try_accumulate(&mut candidate, &matrix, &coeff, stride, rows);
                            assert_eq!(
                                used,
                                width >= 32 && rows >= 16 && is_x86_feature_detected!("avx2")
                            );
                            if !used {
                                for row in 0..rows {
                                    for (g, &x) in candidate
                                        .iter_mut()
                                        .zip(&matrix[row * width..(row + 1) * width])
                                    {
                                        *g += coeff[row * stride] * x;
                                    }
                                }
                            } else {
                                exercised += 1;
                            }
                            for (i, (&a, &b)) in reference.iter().zip(&candidate).enumerate() {
                                assert_eq!(
                                    a.to_bits(),
                                    b.to_bits(),
                                    "width={width} rows={rows} stride={stride} element={i}"
                                );
                            }
                        }
                    }
                }
            }
            if is_x86_feature_detected!("avx2") {
                assert!(exercised > 0);
            }
        }

        #[test]
        fn exact_avx2_checks_matrix_and_coefficient_bounds() {
            if !is_x86_feature_detected!("avx2") {
                return;
            }
            for (matrix_len, coeff_len) in [(511, 16), (512, 15)] {
                let result = std::panic::catch_unwind(|| {
                    try_accumulate(
                        &mut [0.; 32],
                        &vec![0.; matrix_len],
                        &vec![0.; coeff_len],
                        1,
                        16,
                    );
                });
                assert!(result.is_err());
            }
        }
    }
}

impl Lin {
    // Accumulate each weight row across the batch before moving to the next output.
    fn accumulate(&mut self, inp: &[f32], delta: &[f32], batch: usize) {
        let (in_dim, out_dim) = (self.in_dim, self.out_dim);
        #[cfg(feature = "gemm")]
        if use_gemm(batch, in_dim, out_dim) {
            let len = batch.checked_mul(out_dim).expect("GEMM delta dimensions");
            for (o, gb) in self.gb[..out_dim].iter_mut().enumerate() {
                let mut sum = 0.0;
                for row in delta[..len].chunks_exact(out_dim) {
                    sum += row[o];
                }
                *gb += sum;
            }
            // Preserve gradient accumulation across repeated backward calls.
            checked_sgemm(
                out_dim,
                batch,
                in_dim,
                delta,
                true,
                inp,
                false,
                1.0,
                &mut self.gw,
            );
            return;
        }
        for o in 0..out_dim {
            let gw_row = &mut self.gw[o * in_dim..(o + 1) * in_dim];
            #[cfg(all(feature = "exact-cpu", target_arch = "x86_64"))]
            if batch >= 16
                && in_dim >= 32
                && exact_cpu::try_accumulate(gw_row, inp, &delta[o..], out_dim, batch)
            {
                let mut gb_acc = 0.0f32;
                for row in 0..batch {
                    gb_acc += delta[row * out_dim + o];
                }
                self.gb[o] += gb_acc;
                continue;
            }
            let mut gb_acc = 0.0f32;
            for row in 0..batch {
                let d = delta[row * out_dim + o];
                gb_acc += d;
                let x_row = &inp[row * in_dim..(row + 1) * in_dim];
                for (g, &xv) in gw_row.iter_mut().zip(x_row.iter()) {
                    *g += d * xv;
                }
            }
            self.gb[o] += gb_acc;
        }
    }
    fn input_gradient(&self, delta: &[f32], grad_in: &mut [f32], batch: usize) {
        let (in_dim, out_dim) = (self.in_dim, self.out_dim);
        #[cfg(feature = "gemm")]
        if use_gemm(batch, in_dim, out_dim) {
            // The scalar method adds into grad_in; retain that contract.
            checked_sgemm(
                batch, out_dim, in_dim, delta, false, &self.w, false, 1.0, grad_in,
            );
            return;
        }
        for row in 0..batch {
            let gi_row = &mut grad_in[row * in_dim..(row + 1) * in_dim];
            let d_row = &delta[row * out_dim..(row + 1) * out_dim];
            #[cfg(all(feature = "exact-cpu", target_arch = "x86_64"))]
            if exact_cpu::try_accumulate(gi_row, &self.w, d_row, 1, out_dim) {
                continue;
            }
            for (o, &d) in d_row.iter().enumerate() {
                let w_row = &self.w[o * in_dim..(o + 1) * in_dim];
                for (gi, &wv) in gi_row.iter_mut().zip(w_row.iter()) {
                    *gi += d * wv;
                }
            }
        }
    }
}
impl Activation {
    fn backward(self, grad_in: &mut [f32], pre: &[f32], post: &[f32]) {
        match self {
            Activation::Tanh => {
                for (gi, &o) in grad_in.iter_mut().zip(post.iter()) {
                    *gi *= 1.0 - o * o;
                }
            }
            Activation::ReLU => {
                for (gi, &z) in grad_in.iter_mut().zip(pre.iter()) {
                    if z <= 0.0 {
                        *gi = 0.0;
                    }
                }
            }
            Activation::SiLU => {
                for (gi, &z) in grad_in.iter_mut().zip(pre.iter()) {
                    let sig = 1.0 / (1.0 + (-z).exp());
                    *gi *= sig * (1.0 + z * (1.0 - sig));
                }
            }
            Activation::ELU => {
                for ((gi, &z), &o) in grad_in.iter_mut().zip(pre.iter()).zip(post.iter()) {
                    if z <= 0.0 {
                        *gi *= o + 1.0;
                    }
                }
            }
        }
    }
}

impl Net {
    pub fn new(rng: &mut Rng, dims: &[usize]) -> Self {
        Self::new_with_act(rng, dims, Activation::Tanh)
    }
    pub fn new_with_act(rng: &mut Rng, dims: &[usize], act: Activation) -> Self {
        let last = dims.len() - 2;
        let scale = (2.0 / dims[last].max(dims[last + 1]) as f32).sqrt();
        Self::new_with_act_and_last_scale(rng, dims, act, scale)
    }
    pub fn new_with_last_scale(rng: &mut Rng, dims: &[usize], last_scale: f32) -> Self {
        Self::new_with_act_and_last_scale(rng, dims, Activation::Tanh, last_scale)
    }
    pub fn new_with_act_and_last_scale(
        rng: &mut Rng,
        dims: &[usize],
        act: Activation,
        last_scale: f32,
    ) -> Self {
        let mut layers = Vec::new();
        let n = dims.len() - 1;
        for (i, w) in dims.windows(2).enumerate() {
            if i + 1 == n {
                layers.push(Lin::new_with_scale(rng, w[0], w[1], last_scale));
            } else {
                layers.push(Lin::new(rng, w[0], w[1]));
            }
        }
        Net {
            layers,
            act,
            layer_norms: Vec::new(),
        }
    }
    pub fn new_orthogonal(
        rng: &mut Rng,
        dims: &[usize],
        act: Activation,
        hidden_gain: f32,
        last_gain: f32,
    ) -> Self {
        let mut layers = Vec::new();
        let n = dims.len() - 1;
        for (i, w) in dims.windows(2).enumerate() {
            let gain = if i + 1 == n { last_gain } else { hidden_gain };
            layers.push(Lin::new_orthogonal(rng, w[0], w[1], gain));
        }
        Net {
            layers,
            act,
            layer_norms: Vec::new(),
        }
    }
    /// Enable or disable per-hidden-layer LayerNorm (`Linear -> LayerNorm -> Activation`).
    pub fn with_layer_norm(mut self, enabled: bool) -> Self {
        if enabled && self.layers.len() > 1 {
            self.layer_norms = self.layers[..self.layers.len() - 1]
                .iter()
                .map(|l| LayerNorm::new(l.out_dim))
                .collect();
        } else {
            self.layer_norms.clear();
        }
        self
    }
    pub fn has_layer_norm(&self) -> bool {
        !self.layer_norms.is_empty()
    }
    pub fn zero_grad(&mut self) {
        for l in self.layers.iter_mut() {
            l.zero_grad();
        }
        for ln in self.layer_norms.iter_mut() {
            ln.zero_grad();
        }
    }
    pub fn grad_norm_sq(&self) -> f32 {
        let lin: f32 = self.layers.iter().map(|l| l.grad_norm_sq()).sum();
        let ln: f32 = self.layer_norms.iter().map(|l| l.grad_norm_sq()).sum();
        lin + ln
    }
    pub fn scale_grad(&mut self, scale: f32) {
        for l in self.layers.iter_mut() {
            l.scale_grad(scale);
        }
        for ln in self.layer_norms.iter_mut() {
            ln.scale_grad(scale);
        }
    }
    pub fn clip_grad_norm(&mut self, max_norm: f32) -> f32 {
        let norm = self.grad_norm_sq().sqrt();
        if norm > max_norm && norm > 0.0 {
            self.scale_grad(max_norm / norm);
        }
        norm
    }
    pub fn adam_step(&mut self, lr: f32, t: f32) {
        for l in self.layers.iter_mut() {
            l.adam_step(lr, t);
        }
        for ln in self.layer_norms.iter_mut() {
            ln.adam_step(lr, t);
        }
    }
    /// Fused Adam update + gradient zeroing in a single pass.
    pub fn adam_zero(&mut self, lr: f32, t: f32) {
        let (step_lr, eps_hat) = adam_constants(lr, t);
        for l in self.layers.iter_mut() {
            l.adam_scaled_zero(1.0, step_lr, eps_hat);
        }
        for ln in self.layer_norms.iter_mut() {
            ln.adam_scaled_zero(1.0, step_lr, eps_hat);
        }
    }
    /// Fused gradient clipping + Adam update + gradient zeroing.
    pub fn clip_adam_zero(&mut self, max_norm: f32, lr: f32, t: f32) {
        let scale = if max_norm > 0.0 {
            let norm = self.grad_norm_sq().sqrt();
            if norm > max_norm {
                max_norm / norm
            } else {
                1.0
            }
        } else {
            1.0
        };
        let (step_lr, eps_hat) = adam_constants(lr, t);
        for l in self.layers.iter_mut() {
            l.adam_scaled_zero(scale, step_lr, eps_hat);
        }
        for ln in self.layer_norms.iter_mut() {
            ln.adam_scaled_zero(scale, step_lr, eps_hat);
        }
    }
    /// Fused Adam update + gradient zeroing + Polyak target blend in a single pass.
    pub fn adam_zero_polyak(&mut self, target: &mut Net, lr: f32, t: f32, tau: f32) {
        let (step_lr, eps_hat) = adam_constants(lr, t);
        for (src, dst) in self.layers.iter_mut().zip(target.layers.iter_mut()) {
            src.adam_zero_polyak(dst, step_lr, eps_hat, tau);
        }
        for (src, dst) in self
            .layer_norms
            .iter_mut()
            .zip(target.layer_norms.iter_mut())
        {
            src.adam_zero_polyak(dst, step_lr, eps_hat, tau);
        }
    }
    pub fn copy_params_from(&mut self, other: &Net) {
        for (dst, src) in self.layers.iter_mut().zip(other.layers.iter()) {
            dst.copy_params_from(src);
        }
        for (dst, src) in self.layer_norms.iter_mut().zip(other.layer_norms.iter()) {
            dst.copy_params_from(src);
        }
    }
    pub fn polyak_from(&mut self, other: &Net, tau: f32) {
        for (dst, src) in self.layers.iter_mut().zip(other.layers.iter()) {
            dst.polyak_from(src, tau);
        }
        for (dst, src) in self.layer_norms.iter_mut().zip(other.layer_norms.iter()) {
            dst.polyak_from(src, tau);
        }
    }
    /// Zero-allocation forward pass writing activations into `sc`. Returns final output slice.
    pub fn forward_with_scratch<'a>(
        &self,
        x: &[f32],
        batch: usize,
        sc: &'a mut NetScratch,
    ) -> &'a [f32] {
        let last = self.layers.len() - 1;
        let has_ln = !self.layer_norms.is_empty();
        for (li, layer) in self.layers.iter().enumerate() {
            let out_len = batch * layer.out_dim;
            let inp = if li == 0 {
                x
            } else {
                &sc.post[li - 1][..batch * layer.in_dim]
            };
            linear_forward(layer, inp, &mut sc.pre[li][..out_len], batch);
            if li != last {
                if has_ln {
                    self.layer_norms[li].forward_act_cached(
                        &mut sc.pre[li][..out_len],
                        &mut sc.post[li][..out_len],
                        &mut sc.ln_xhat[li][..out_len],
                        &mut sc.ln_inv_std[li][..batch],
                        self.act,
                        batch,
                    );
                } else {
                    apply_act(
                        self.act,
                        &sc.pre[li][..out_len],
                        &mut sc.post[li][..out_len],
                    );
                }
            }
        }
        let final_len = batch * self.layers[last].out_dim;
        &sc.pre[last][..final_len]
    }

    /// Zero-allocation backward pass using `sc` (skips unused input grad at layer 0).
    pub fn backward_with_scratch(
        &mut self,
        x: &[f32],
        batch: usize,
        grad_out: &[f32],
        sc: &mut NetScratch,
    ) {
        let n_layers = self.layers.len();
        let has_ln = !self.layer_norms.is_empty();
        sc.delta_a[..grad_out.len()].copy_from_slice(grad_out);
        let mut a_is_delta = true;
        for li in (0..n_layers).rev() {
            let layer = &mut self.layers[li];
            let (in_dim, out_dim) = (layer.in_dim, layer.out_dim);
            let inp = if li == 0 {
                x
            } else {
                &sc.post[li - 1][..batch * in_dim]
            };
            let (delta, grad_in) = if a_is_delta {
                (
                    &sc.delta_a[..batch * out_dim],
                    &mut sc.delta_b[..batch * in_dim],
                )
            } else {
                (
                    &sc.delta_b[..batch * out_dim],
                    &mut sc.delta_a[..batch * in_dim],
                )
            };
            layer.accumulate(inp, delta, batch);
            if li > 0 {
                grad_in.fill(0.);
                layer.input_gradient(delta, grad_in, batch);
                if has_ln {
                    let prev_len = batch * in_dim;
                    self.layer_norms[li - 1].backward_act_inplace::<true>(
                        grad_in,
                        &sc.pre[li - 1][..prev_len],
                        &sc.post[li - 1][..prev_len],
                        &sc.ln_xhat[li - 1][..prev_len],
                        &sc.ln_inv_std[li - 1][..batch],
                        self.act,
                        batch,
                    );
                } else {
                    self.act
                        .backward(grad_in, &sc.pre[li - 1], &sc.post[li - 1]);
                }
                a_is_delta = !a_is_delta;
            }
        }
    }

    /// Fast inference-only forward pass with no activation cache allocations.
    pub fn forward_eval(&self, x: &[f32], batch: usize) -> Vec<f32> {
        let max_dim = self
            .layers
            .iter()
            .map(|l| l.in_dim.max(l.out_dim))
            .max()
            .unwrap_or(1);
        let needed = batch * max_dim;
        let last = self.layers.len() - 1;
        let final_len = batch * self.layers[last].out_dim;
        if needed <= 512 {
            let mut a = [0.; 512];
            let mut b = [0.; 512];
            self.eval_into(x, batch, &mut a, &mut b);
            let out = if last.is_multiple_of(2) { &a } else { &b };
            return out[..final_len].to_vec();
        }
        let mut a = vec![0.; needed];
        let mut b = vec![0.; needed];
        self.eval_into(x, batch, &mut a, &mut b);
        let mut out = if last.is_multiple_of(2) { a } else { b };
        out.truncate(final_len);
        out
    }
    fn eval_into<'a>(
        &self,
        x: &[f32],
        batch: usize,
        mut dst: &'a mut [f32],
        mut src: &'a mut [f32],
    ) {
        let has_ln = !self.layer_norms.is_empty();
        src[..x.len()].copy_from_slice(x);
        for (i, layer) in self.layers.iter().enumerate() {
            let input = &src[..batch * layer.in_dim];
            let output = &mut dst[..batch * layer.out_dim];
            linear_forward(layer, input, output, batch);
            if i + 1 != self.layers.len() {
                if has_ln {
                    self.layer_norms[i].forward_act_inplace(output, self.act, batch);
                } else {
                    apply_act_inplace(self.act, output);
                }
            }
            std::mem::swap(&mut src, &mut dst);
        }
    }
    // Returns (final pre-activation, cache: [input, pre_0, post_0, ..., final, (ln_xhat_0, ln_r_0, ...)]).
    pub fn forward(&self, x: &[f32], batch: usize) -> (Vec<f32>, Vec<Vec<f32>>) {
        let n_layers = self.layers.len();
        let has_ln = !self.layer_norms.is_empty();
        let mut cache: Vec<Vec<f32>> =
            Vec::with_capacity(n_layers * 2 + if has_ln { 2 * (n_layers - 1) } else { 0 });
        let mut ln_extra: Vec<Vec<f32>> = if has_ln {
            Vec::with_capacity(2 * (n_layers - 1))
        } else {
            Vec::new()
        };
        cache.push(x.to_vec());
        for (li, layer) in self.layers.iter().enumerate() {
            let mut pre = vec![0.; batch * layer.out_dim];
            linear_forward(layer, cache.last().unwrap(), &mut pre, batch);
            if li + 1 == n_layers {
                cache.push(pre);
            } else {
                let mut post = vec![0.; pre.len()];
                if has_ln {
                    let mut xh = vec![0.; pre.len()];
                    let mut inv_std = vec![0.; batch];
                    self.layer_norms[li].forward_act_cached(
                        &mut pre,
                        &mut post,
                        &mut xh,
                        &mut inv_std,
                        self.act,
                        batch,
                    );
                    ln_extra.push(xh);
                    ln_extra.push(inv_std);
                } else {
                    apply_act(self.act, &pre, &mut post);
                }
                cache.push(pre);
                cache.push(post);
            }
        }
        let out = cache.last().unwrap().clone();
        if has_ln {
            cache.extend(ln_extra);
        }
        (out, cache)
    }
    // grad_out is d loss / d final pre-activation. Returns d loss / d input.
    pub fn backward(&mut self, cache: &[Vec<f32>], batch: usize, grad_out: &[f32]) -> Vec<f32> {
        self.backprop::<true, true>(cache, batch, grad_out)
    }

    pub(crate) fn backward_parameters(
        &mut self,
        cache: &[Vec<f32>],
        batch: usize,
        grad_out: &[f32],
    ) {
        self.backprop::<true, false>(cache, batch, grad_out);
    }

    /// Differentiate through a frozen critic without changing its gradients.
    pub(crate) fn backward_input(
        &mut self,
        cache: &[Vec<f32>],
        batch: usize,
        grad_out: &[f32],
    ) -> Vec<f32> {
        self.backprop::<false, true>(cache, batch, grad_out)
    }

    fn backprop<const PARAMETERS: bool, const INPUT: bool>(
        &mut self,
        cache: &[Vec<f32>],
        batch: usize,
        grad_out: &[f32],
    ) -> Vec<f32> {
        let n_layers = self.layers.len();
        let has_ln = !self.layer_norms.is_empty();
        let mut delta: Vec<f32> = grad_out.to_vec();
        for li in (0..n_layers).rev() {
            let layer = &mut self.layers[li];
            let inp = &cache[2 * li];
            if PARAMETERS {
                layer.accumulate(inp, &delta, batch);
            }
            if li == 0 && !INPUT {
                return Vec::new();
            }
            let mut grad_in = vec![0.; batch * layer.in_dim];
            layer.input_gradient(&delta, &mut grad_in, batch);
            if li > 0 {
                if has_ln {
                    let base = 2 * n_layers + 2 * (li - 1);
                    self.layer_norms[li - 1].backward_act_inplace::<PARAMETERS>(
                        &mut grad_in,
                        &cache[2 * li - 1],
                        inp,
                        &cache[base],
                        &cache[base + 1],
                        self.act,
                        batch,
                    );
                } else {
                    self.act.backward(&mut grad_in, &cache[2 * li - 1], inp);
                }
            }
            delta = grad_in;
        }
        delta
    }
}

pub struct ActorCritic {
    pub actor: Net,
    pub critic: Net,
    pub log_std: Vec<f32>,
    pub act_bound: Vec<f32>,
    grad_log_std: Vec<f32>,
    pub(crate) m_log_std: Vec<f32>,
    pub(crate) v_log_std: Vec<f32>,
}

impl ActorCritic {
    pub fn new(rng: &mut Rng, obs_dim: usize, act_dim: usize, act_bound: Vec<f32>) -> Self {
        ActorCritic {
            actor: Net::new_with_last_scale(rng, &[obs_dim, 64, 64, act_dim], 0.01),
            critic: Net::new(rng, &[obs_dim, 64, 64, 1]),
            log_std: vec![0.0; act_dim],
            act_bound,
            grad_log_std: vec![0.0; act_dim],
            m_log_std: vec![0.0; act_dim],
            v_log_std: vec![0.0; act_dim],
        }
    }
    /// Standard PPO orthogonal initialization: hidden gain sqrt(2), actor head 0.01, critic head 1.0.
    pub fn new_orthogonal(
        rng: &mut Rng,
        obs_dim: usize,
        act_dim: usize,
        act_bound: Vec<f32>,
    ) -> Self {
        Self::new_asymmetric(rng, obs_dim, obs_dim, act_dim, act_bound, true)
    }
    /// Asymmetric actor-critic where the critic receives privileged `critic_obs_dim` inputs.
    pub fn new_asymmetric(
        rng: &mut Rng,
        obs_dim: usize,
        critic_obs_dim: usize,
        act_dim: usize,
        act_bound: Vec<f32>,
        ortho_init: bool,
    ) -> Self {
        Self::new_with_arch(
            rng,
            obs_dim,
            critic_obs_dim,
            act_dim,
            act_bound,
            &[64, 64],
            &[64, 64],
            Activation::Tanh,
            ortho_init,
            false,
        )
    }
    /// Configurable actor-critic architecture (supports LayerNorm + ELU, RSL-RL pyramids, and asymmetric critics).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_arch(
        rng: &mut Rng,
        obs_dim: usize,
        critic_obs_dim: usize,
        act_dim: usize,
        act_bound: Vec<f32>,
        actor_hidden: &[usize],
        critic_hidden: &[usize],
        act: Activation,
        ortho_init: bool,
        layer_norm: bool,
    ) -> Self {
        let mut a_dims = Vec::with_capacity(actor_hidden.len() + 2);
        a_dims.push(obs_dim);
        a_dims.extend_from_slice(actor_hidden);
        a_dims.push(act_dim);
        let mut c_dims = Vec::with_capacity(critic_hidden.len() + 2);
        c_dims.push(critic_obs_dim);
        c_dims.extend_from_slice(critic_hidden);
        c_dims.push(1);
        let (actor, critic) = if ortho_init {
            let hidden_gain = 2.0f32.sqrt();
            (
                Net::new_orthogonal(rng, &a_dims, act, hidden_gain, 0.01)
                    .with_layer_norm(layer_norm),
                Net::new_orthogonal(rng, &c_dims, act, hidden_gain, 1.0)
                    .with_layer_norm(layer_norm),
            )
        } else {
            (
                Net::new_with_act_and_last_scale(rng, &a_dims, act, 0.01)
                    .with_layer_norm(layer_norm),
                Net::new_with_act(rng, &c_dims, act).with_layer_norm(layer_norm),
            )
        };
        ActorCritic {
            actor,
            critic,
            log_std: vec![0.0; act_dim],
            act_bound,
            grad_log_std: vec![0.0; act_dim],
            m_log_std: vec![0.0; act_dim],
            v_log_std: vec![0.0; act_dim],
        }
    }
    pub(crate) fn from_parts(
        actor: Net,
        critic: Net,
        log_std: Vec<f32>,
        act_bound: Vec<f32>,
        m_log_std: Vec<f32>,
        v_log_std: Vec<f32>,
    ) -> Self {
        let ad = log_std.len();
        ActorCritic {
            actor,
            critic,
            log_std,
            act_bound,
            grad_log_std: vec![0.0; ad],
            m_log_std,
            v_log_std,
        }
    }
    pub fn std_devs(&self) -> Vec<f32> {
        self.log_std.iter().map(|v| v.exp()).collect()
    }
    pub fn log_std_mean(&self) -> f32 {
        self.log_std.iter().sum::<f32>() / self.log_std.len() as f32
    }
    /// Validate policy parameters and Adam state without exposing optimizer internals.
    pub fn parameters_and_optimizer_are_finite(&self) -> bool {
        self.log_std.len() == self.act_bound.len()
            && self.grad_log_std.len() == self.act_bound.len()
            && self.m_log_std.len() == self.act_bound.len()
            && self.v_log_std.len() == self.act_bound.len()
            && self
                .log_std
                .iter()
                .chain(&self.grad_log_std)
                .chain(&self.m_log_std)
                .chain(&self.v_log_std)
                .chain(&self.act_bound)
                .all(|v| v.is_finite())
            && self
                .actor
                .layer_norms
                .iter()
                .chain(&self.critic.layer_norms)
                .all(|ln| ln.training_state_is_finite())
            && self
                .actor
                .layers
                .iter()
                .chain(&self.critic.layers)
                .all(|layer| {
                    layer
                        .w
                        .iter()
                        .chain(&layer.b)
                        .chain(&layer.gw)
                        .chain(&layer.gb)
                        .chain(&layer.mw)
                        .chain(&layer.vw)
                        .chain(&layer.mb)
                        .chain(&layer.vb)
                        .all(|v| v.is_finite())
                })
    }

    pub fn mean_value(&self, obs: &[f32]) -> (Vec<f32>, f32) {
        let mean = self.actor.forward_eval(obs, 1);
        let val = self.critic.forward_eval(obs, 1);
        (mean, val[0])
    }
    pub fn value_only(&self, critic_obs: &[f32]) -> f32 {
        self.critic.forward_eval(critic_obs, 1)[0]
    }
    pub fn act(&self, rng: &mut Rng, obs: &[f32]) -> (Vec<f32>, f32, Vec<f32>, f32) {
        self.act_asymmetric(rng, obs, obs)
    }
    pub fn act_asymmetric(
        &self,
        rng: &mut Rng,
        obs: &[f32],
        critic_obs: &[f32],
    ) -> (Vec<f32>, f32, Vec<f32>, f32) {
        let mean = self.actor.forward_eval(obs, 1);
        let value = self.critic.forward_eval(critic_obs, 1)[0];
        let mut action = Vec::with_capacity(mean.len());
        let mut logp = 0.0f32;
        for (d, m) in mean.iter().enumerate() {
            let ls = self.log_std[d];
            let std = ls.exp();
            let a = m + std * rng.normal();
            let z = (a - m) / std;
            logp += -0.5 * z * z - ls - 0.918_938_5;
            action.push(a);
        }
        (action, logp, mean, value)
    }
    // Batched act: obs is flat batch by obs_dim. Returns flat actions, logp per row, value per row.
    pub fn act_batch(
        &self,
        rng: &mut Rng,
        obs: &[f32],
        batch: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        self.act_batch_asymmetric(rng, obs, obs, batch)
    }
    pub fn act_batch_asymmetric(
        &self,
        rng: &mut Rng,
        obs: &[f32],
        critic_obs: &[f32],
        batch: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let od = self.actor.layers[0].in_dim;
        let cod = self.critic.layers[0].in_dim;
        let ad = self.act_bound.len();
        assert_eq!(obs.len(), batch * od, "act_batch obs size mismatch");
        assert_eq!(
            critic_obs.len(),
            batch * cod,
            "act_batch critic_obs size mismatch"
        );
        let raw = self.actor.forward_eval(obs, batch);
        let vals = self.critic.forward_eval(critic_obs, batch);
        let stds = self.std_devs();
        let mut actions = Vec::with_capacity(batch * ad);
        let mut logps = Vec::with_capacity(batch);
        for k in 0..batch {
            let mut logp = 0.0f32;
            for d in 0..ad {
                let idx = k * ad + d;
                let mean = raw[idx];
                let std = stds[d];
                let a = mean + std * rng.normal();
                let z = (a - mean) / std;
                logp += -0.5 * z * z - self.log_std[d] - 0.918_938_5;
                actions.push(a);
            }
            logps.push(logp);
        }
        (actions, logps, vals)
    }
    pub fn zero_grad(&mut self) {
        self.actor.zero_grad();
        self.critic.zero_grad();
        self.grad_log_std.fill(0.0);
    }
    pub fn add_log_std_grad(&mut self, dim: usize, g: f32) {
        self.grad_log_std[dim] += g;
    }
    pub fn clip_grad_norm(&mut self, max_norm: f32) -> f32 {
        let log_std_sq: f32 = self.grad_log_std.iter().map(|g| g * g).sum();
        let norm_sq = self.actor.grad_norm_sq() + self.critic.grad_norm_sq() + log_std_sq;
        let norm = norm_sq.sqrt();
        if norm > max_norm && norm > 0.0 {
            let scale = max_norm / norm;
            self.actor.scale_grad(scale);
            self.critic.scale_grad(scale);
            for g in &mut self.grad_log_std {
                *g *= scale;
            }
        }
        norm
    }
    pub fn adam_step(&mut self, lr: f32, t: f32) {
        self.actor.adam_step(lr, t);
        self.critic.adam_step(lr, t);
        let bc1 = 1.0 - 0.9f32.powf(t);
        let bc2 = 1.0 - 0.999f32.powf(t);
        for d in 0..self.log_std.len() {
            let g = self.grad_log_std[d];
            self.m_log_std[d] = 0.9 * self.m_log_std[d] + 0.1 * g;
            self.v_log_std[d] = 0.999 * self.v_log_std[d] + 0.001 * g * g;
            let mh = self.m_log_std[d] / bc1;
            let vh = self.v_log_std[d] / bc2;
            self.log_std[d] = (self.log_std[d] - lr * mh / (vh.sqrt() + 1e-5)).clamp(-4.0, 1.0);
        }
    }
    /// Fused gradient clip + Adam update + gradient zeroing across actor, critic, and log_std.
    pub fn clip_adam_zero(&mut self, max_norm: f32, lr: f32, t: f32) {
        let scale = if max_norm > 0.0 {
            let log_std_sq: f32 = self.grad_log_std.iter().map(|g| g * g).sum();
            let norm = (self.actor.grad_norm_sq() + self.critic.grad_norm_sq() + log_std_sq).sqrt();
            if norm > max_norm {
                max_norm / norm
            } else {
                1.0
            }
        } else {
            1.0
        };
        let (step_lr, eps_hat) = adam_constants(lr, t);
        for l in self.actor.layers.iter_mut() {
            l.adam_scaled_zero(scale, step_lr, eps_hat);
        }
        for ln in self.actor.layer_norms.iter_mut() {
            ln.adam_scaled_zero(scale, step_lr, eps_hat);
        }
        for l in self.critic.layers.iter_mut() {
            l.adam_scaled_zero(scale, step_lr, eps_hat);
        }
        for ln in self.critic.layer_norms.iter_mut() {
            ln.adam_scaled_zero(scale, step_lr, eps_hat);
        }
        for d in 0..self.log_std.len() {
            let g = self.grad_log_std[d] * scale;
            self.grad_log_std[d] = 0.0;
            let mi = 0.9 * self.m_log_std[d] + 0.1 * g;
            let vi = 0.999 * self.v_log_std[d] + 0.001 * g * g;
            self.m_log_std[d] = mi;
            self.v_log_std[d] = vi;
            self.log_std[d] =
                (self.log_std[d] - step_lr * mi / (vi.sqrt() + eps_hat)).clamp(-4.0, 1.0);
        }
    }
}

#[cfg(test)]
mod grad_tests {
    use super::*;

    fn loss_of(net: &Net, x: &[f32]) -> f32 {
        let (out, _) = net.forward(x, 3);
        out.iter().map(|o| o * o).sum::<f32>() / 3.0
    }

    #[test]
    fn act_batch_values_match_single() {
        let mut rng = Rng::new(5);
        let net = ActorCritic::new(&mut rng, 2, 1, vec![2.0]);
        let obs = vec![0.3, -0.7, 1.2, 0.1, -0.4, 0.9];
        let mut r2 = Rng::new(9);
        let (_a, logps, vals) = net.act_batch(&mut r2, &obs, 3);
        assert_eq!(vals.len(), 3);
        assert_eq!(logps.len(), 3);
        for k in 0..3 {
            let row = &obs[k * 2..(k + 1) * 2];
            let (_m, v) = net.mean_value(row);
            assert_eq!(vals[k].to_bits(), v.to_bits());
        }
    }

    #[cfg(all(feature = "exact-cpu", target_arch = "x86_64"))]
    #[test]
    fn exact_forward_matches_portable_rows() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = Rng::new(73);
        for width in [32, 33, 63, 64, 128] {
            let layer = Lin::new(&mut rng, width, 17);
            for b in [1, 4, 11, 32] {
                let x: Vec<_> = (0..width * b).map(|_| rng.normal()).collect();
                let mut actual = vec![0.; 17 * b];
                let mut expected = actual.clone();
                forward_rows(&layer, &x, &mut expected, b);
                // SAFETY: AVX2 availability checked above.
                unsafe { forward_avx2(&layer, &x, &mut actual, b) };
                assert!(actual
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }

    #[test]
    fn backward_matches_finite_differences() {
        for act in [
            Activation::Tanh,
            Activation::ReLU,
            Activation::SiLU,
            Activation::ELU,
        ] {
            let mut rng = Rng::new(3);
            let mut net = Net::new_with_act(&mut rng, &[2, 8, 8, 1], act);
            let x = vec![0.3, -0.7, 1.2, 0.1, -0.4, 0.9];
            net.zero_grad();
            let (out, cache) = net.forward(&x, 3);
            let grad_out: Vec<f32> = out.iter().map(|o| 2.0 * o / 3.0).collect();
            let mut params = net.clone();
            let dx = net.backward(&cache, 3, &grad_out);
            params.backward_parameters(&cache, 3, &grad_out);
            assert_eq!(params.backward_input(&cache, 3, &grad_out), dx);
            for (a, b) in params.layers.iter().zip(&net.layers) {
                assert_eq!(a.gw, b.gw);
                assert_eq!(a.gb, b.gb);
            }
            let eps = 1e-3f32;
            for li in 0..net.layers.len() {
                for j in 0..net.layers[li].w.len() {
                    let orig = net.layers[li].w[j];
                    net.layers[li].w[j] = orig + eps;
                    let lp = loss_of(&net, &x);
                    net.layers[li].w[j] = orig - eps;
                    let lm = loss_of(&net, &x);
                    net.layers[li].w[j] = orig;
                    let numeric = (lp - lm) / (2.0 * eps);
                    let analytic = net.layers[li].gw[j];
                    let tol = 3e-2 + 3e-2 * numeric.abs();
                    assert!(
                        (analytic - numeric).abs() <= tol,
                        "{:?} layer {} idx {} analytic {} numeric {}",
                        act,
                        li,
                        j,
                        analytic,
                        numeric
                    );
                }
            }
        }
    }

    #[test]
    fn layernorm_backward_matches_finite_differences() {
        for act in [
            Activation::Tanh,
            Activation::ReLU,
            Activation::SiLU,
            Activation::ELU,
        ] {
            let mut rng = Rng::new(11);
            let mut net = Net::new_with_act(&mut rng, &[3, 6, 5, 1], act).with_layer_norm(true);
            for ln in &mut net.layer_norms {
                for v in &mut ln.g {
                    *v = 0.7 + rng.uniform(0.0, 0.6);
                }
                for v in &mut ln.b {
                    *v = rng.uniform(-0.3, 0.3);
                }
            }
            let x = vec![0.3, -0.7, 0.5, 1.2, 0.1, -0.8, -0.4, 0.9, 0.2];
            net.zero_grad();
            let (out, cache) = net.forward(&x, 3);
            let eval_out = net.forward_eval(&x, 3);
            for (a, b) in out.iter().zip(&eval_out) {
                assert!((a - b).abs() < 1e-6, "forward_eval mismatch: {a} vs {b}");
            }
            let grad_out: Vec<f32> = out.iter().map(|o| 2.0 * o / 3.0).collect();
            let mut scratch_net = net.clone();
            let mut sc = NetScratch::new(&scratch_net, 3);
            let sc_out = scratch_net.forward_with_scratch(&x, 3, &mut sc).to_vec();
            for (a, b) in out.iter().zip(&sc_out) {
                assert!((a - b).abs() < 1e-6, "scratch forward mismatch: {a} vs {b}");
            }
            scratch_net.zero_grad();
            scratch_net.backward_with_scratch(&x, 3, &grad_out, &mut sc);

            let dx = net.backward(&cache, 3, &grad_out);
            for (a, b) in net.layers.iter().zip(&scratch_net.layers) {
                for (ga, gb) in a.gw.iter().zip(&b.gw) {
                    assert!((ga - gb).abs() < 1e-6);
                }
                for (ga, gb) in a.gb.iter().zip(&b.gb) {
                    assert!((ga - gb).abs() < 1e-6);
                }
            }
            for (a, b) in net.layer_norms.iter().zip(&scratch_net.layer_norms) {
                for (ga, gb) in a.gg.iter().zip(&b.gg) {
                    assert!((ga - gb).abs() < 1e-6);
                }
                for (ga, gb) in a.gb.iter().zip(&b.gb) {
                    assert!((ga - gb).abs() < 1e-6);
                }
            }

            let eps = 1e-3f32;
            for li in 0..net.layers.len() {
                for j in 0..net.layers[li].w.len() {
                    let orig = net.layers[li].w[j];
                    net.layers[li].w[j] = orig + eps;
                    let lp = loss_of(&net, &x);
                    net.layers[li].w[j] = orig - eps;
                    let lm = loss_of(&net, &x);
                    net.layers[li].w[j] = orig;
                    let numeric = (lp - lm) / (2.0 * eps);
                    let analytic = net.layers[li].gw[j];
                    let tol = 3e-2 + 3e-2 * numeric.abs();
                    assert!(
                        (analytic - numeric).abs() <= tol,
                        "LN {:?} w[{li}][{j}] analytic {analytic} numeric {numeric}",
                        act
                    );
                }
            }
            for li in 0..net.layer_norms.len() {
                for j in 0..net.layer_norms[li].dim {
                    let og = net.layer_norms[li].g[j];
                    net.layer_norms[li].g[j] = og + eps;
                    let lp = loss_of(&net, &x);
                    net.layer_norms[li].g[j] = og - eps;
                    let lm = loss_of(&net, &x);
                    net.layer_norms[li].g[j] = og;
                    let num_g = (lp - lm) / (2.0 * eps);
                    let ana_g = net.layer_norms[li].gg[j];
                    let tol = 2e-2 + 2e-2 * num_g.abs();
                    assert!(
                        (ana_g - num_g).abs() <= tol,
                        "LN {:?} gamma[{li}][{j}] analytic {ana_g} numeric {num_g}",
                        act
                    );

                    let ob = net.layer_norms[li].b[j];
                    net.layer_norms[li].b[j] = ob + eps;
                    let lp = loss_of(&net, &x);
                    net.layer_norms[li].b[j] = ob - eps;
                    let lm = loss_of(&net, &x);
                    net.layer_norms[li].b[j] = ob;
                    let num_b = (lp - lm) / (2.0 * eps);
                    let ana_b = net.layer_norms[li].gb[j];
                    let tol = 2e-2 + 2e-2 * num_b.abs();
                    assert!(
                        (ana_b - num_b).abs() <= tol,
                        "LN {:?} beta[{li}][{j}] analytic {ana_b} numeric {num_b}",
                        act
                    );
                }
            }
            for j in 0..x.len() {
                let mut xp = x.clone();
                let mut xm = x.clone();
                xp[j] += eps;
                xm[j] -= eps;
                let num_x = (loss_of(&net, &xp) - loss_of(&net, &xm)) / (2.0 * eps);
                let tol = 3e-2 + 3e-2 * num_x.abs();
                assert!(
                    (dx[j] - num_x).abs() <= tol,
                    "LN {:?} dx[{j}] analytic {} numeric {num_x}",
                    act,
                    dx[j]
                );
            }
        }
    }

    #[test]
    fn fused_adam_and_polyak_match_unfused() {
        let mut rng = Rng::new(77);
        let mut a =
            Net::new_with_act(&mut rng, &[4, 16, 8, 2], Activation::ELU).with_layer_norm(true);
        let mut b = a.clone();
        let mut tgt_a = a.clone();
        let mut tgt_b = a.clone();
        let x: Vec<f32> = (0..16).map(|i| (i as f32 - 8.0) * 0.15).collect();
        let g_out: Vec<f32> = (0..8).map(|i| (i as f32 - 3.5) * 0.2).collect();

        for step in 1..=4 {
            let t = step as f32;
            let (_, ca) = a.forward(&x, 4);
            a.zero_grad();
            a.backward_parameters(&ca, 4, &g_out);
            a.adam_step(3e-4, t);
            tgt_a.polyak_from(&a, 0.005);

            let (_, cb) = b.forward(&x, 4);
            b.backward_parameters(&cb, 4, &g_out);
            b.adam_zero_polyak(&mut tgt_b, 3e-4, t, 0.005);
        }
        for (la, lb) in a.layers.iter().zip(&b.layers) {
            for (u, v) in la.w.iter().zip(&lb.w) {
                assert!((u - v).abs() < 1e-6, "w mismatch {u} vs {v}");
            }
            for &g in &lb.gw {
                assert_eq!(g, 0.0);
            }
        }
        for (la, lb) in tgt_a.layers.iter().zip(&tgt_b.layers) {
            for (u, v) in la.w.iter().zip(&lb.w) {
                assert!((u - v).abs() < 1e-6, "polyak w mismatch {u} vs {v}");
            }
        }
        for (la, lb) in tgt_a.layer_norms.iter().zip(&tgt_b.layer_norms) {
            for (u, v) in la.g.iter().zip(&lb.g) {
                assert!((u - v).abs() < 1e-6, "polyak ln.g mismatch {u} vs {v}");
            }
        }
    }
}

#[cfg(all(test, feature = "gemm"))]
mod gemm_parity_tests {
    use super::*;

    fn fixture(n: usize, offset: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 37 + offset * 19) % 101) as f32 - 50.0) / 128.0)
            .collect()
    }

    fn close(label: &str, got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
            let tolerance = 1e-5 + 1e-4 * b.abs();
            assert!(
                a.is_finite() && b.is_finite() && (a - b).abs() <= tolerance,
                "{label} index {i}: got {a}, expected {b}, tolerance {tolerance}"
            );
        }
    }

    fn layer_case(batch: usize, input: usize, output: usize) {
        let mut rng = Rng::new(42);
        let mut layer = Lin::new(&mut rng, input, output);
        layer.w = fixture(input * output, 1);
        layer.b = fixture(output, 2);
        layer.gw = fixture(input * output, 3);
        layer.gb = fixture(output, 4);
        let x = fixture(batch * input, 5);
        let delta = fixture(batch * output, 6);
        let mut reference = layer.clone();
        let mut actual = vec![f32::NAN; batch * output];
        let expected: Vec<f32> = (0..batch * output)
            .map(|idx| {
                let row = idx / output;
                let o = idx % output;
                (layer.b[o] as f64
                    + (0..input)
                        .map(|i| x[row * input + i] as f64 * layer.w[o * input + i] as f64)
                        .sum::<f64>()) as f32
            })
            .collect();
        linear_forward(&layer, &x, &mut actual, batch);
        close("forward", &actual, &expected);
        // Two backward calls must accumulate rather than overwrite gradients.
        for _ in 0..2 {
            layer.accumulate(&x, &delta, batch);
            for (idx, g) in reference.gw.iter_mut().enumerate() {
                let o = idx / input;
                let i = idx % input;
                *g = (*g as f64
                    + (0..batch)
                        .map(|r| delta[r * output + o] as f64 * x[r * input + i] as f64)
                        .sum::<f64>()) as f32;
            }
            for (o, g) in reference.gb.iter_mut().enumerate() {
                *g = (*g as f64
                    + (0..batch)
                        .map(|r| delta[r * output + o] as f64)
                        .sum::<f64>()) as f32;
            }
        }
        close("weight gradient", &layer.gw, &reference.gw);
        close("bias gradient", &layer.gb, &reference.gb);
        let mut dx = fixture(batch * input, 7);
        let expected_dx: Vec<f32> = dx
            .iter()
            .enumerate()
            .map(|(idx, &initial)| {
                let row = idx / input;
                let i = idx % input;
                (initial as f64
                    + (0..output)
                        .map(|o| delta[row * output + o] as f64 * layer.w[o * input + i] as f64)
                        .sum::<f64>()) as f32
            })
            .collect();
        layer.input_gradient(&delta, &mut dx, batch);
        close("input gradient", &dx, &expected_dx);
        layer.adam_step(3e-4, 1.0);
        reference.adam_step(3e-4, 1.0);
        close("Adam weight", &layer.w, &reference.w);
        close("Adam bias", &layer.b, &reference.b);
        close("Adam first moment", &layer.mw, &reference.mw);
        close("Adam second moment", &layer.vw, &reference.vw);
    }

    #[test]
    fn gemm_forward_backward_adam_parity() {
        for batch in [1, 15, 16, 17, 32] {
            for input in [1, 7, 31, 32, 33, 65] {
                for output in [1, 17, 32, 33] {
                    layer_case(batch, input, output);
                }
            }
        }
        layer_case(128, 328, 256);
    }

    #[test]
    fn gemm_dispatch_boundaries() {
        assert!(!use_gemm(15, 256, 256));
        assert!(!use_gemm(16, 31, 32));
        assert!(use_gemm(16, 32, 32));
        assert!(use_gemm(17, 33, 33));
    }

    #[test]
    #[should_panic]
    fn gemm_rejects_short_input() {
        checked_sgemm(
            2,
            3,
            4,
            &[0.0; 5],
            false,
            &[0.0; 12],
            false,
            0.0,
            &mut [0.0; 8],
        );
    }

    #[test]
    #[should_panic]
    fn gemm_rejects_short_output() {
        checked_sgemm(
            2,
            3,
            4,
            &[0.0; 6],
            false,
            &[0.0; 12],
            false,
            0.0,
            &mut [0.0; 7],
        );
    }
}

#[cfg(test)]
mod pe35_finite_state_tests {
    use super::*;

    #[test]
    fn finite_state_validation_detects_corrupted_optimizer_and_parameters() {
        let mut rng = Rng::new(42);
        let mut policy = ActorCritic::new(&mut rng, 3, 1, vec![1.0]);
        assert!(policy.parameters_and_optimizer_are_finite());
        policy.actor.layers[0].mw[0] = f32::NAN;
        assert!(!policy.parameters_and_optimizer_are_finite());
        policy.actor.layers[0].mw[0] = 0.0;
        policy.critic.layers[0].b[0] = f32::INFINITY;
        assert!(!policy.parameters_and_optimizer_are_finite());
        policy.critic.layers[0].b[0] = 0.0;
        assert!(policy.parameters_and_optimizer_are_finite());
        policy.v_log_std[0] = f32::NAN;
        assert!(!policy.parameters_and_optimizer_are_finite());
    }

    #[test]
    fn orthogonal_init_produces_orthonormal_scaled_rows_or_cols() {
        let mut rng = Rng::new(7);
        for (in_d, out_d, gain) in [(17, 64, 2.0f32.sqrt()), (64, 64, 1.0), (64, 6, 0.01)] {
            let l = Lin::new_orthogonal(&mut rng, in_d, out_d, gain);
            let target = gain * gain;
            if out_d <= in_d {
                for r1 in 0..out_d {
                    for r2 in 0..out_d {
                        let dot: f32 = (0..in_d)
                            .map(|c| l.w[r1 * in_d + c] * l.w[r2 * in_d + c])
                            .sum();
                        let expected = if r1 == r2 { target } else { 0.0 };
                        assert!(
                            (dot - expected).abs() < 1e-4,
                            "({in_d},{out_d}) {dot} vs {expected}"
                        );
                    }
                }
            } else {
                for c1 in 0..in_d {
                    for c2 in 0..in_d {
                        let dot: f32 = (0..out_d)
                            .map(|r| l.w[r * in_d + c1] * l.w[r * in_d + c2])
                            .sum();
                        let expected = if c1 == c2 { target } else { 0.0 };
                        assert!(
                            (dot - expected).abs() < 1e-4,
                            "({in_d},{out_d}) {dot} vs {expected}"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(all(test, feature = "gemm-diagnostics"))]
mod gemm_scope_tests {
    use super::*;

    #[test]
    fn scoped_gemm_dispatch_restores_nested_and_unwound_state() {
        assert!(use_gemm(64, 64, 64));
        {
            let _off = GemmScope::new(false);
            assert!(!use_gemm(64, 64, 64));
            {
                let _on = GemmScope::new(true);
                assert!(use_gemm(64, 64, 64));
            }
            assert!(!use_gemm(64, 64, 64));
        }
        assert!(use_gemm(64, 64, 64));
        let result = std::panic::catch_unwind(|| {
            let _off = GemmScope::new(false);
            assert!(!use_gemm(64, 64, 64));
            panic!("test scope unwinding");
        });
        assert!(result.is_err());
        assert!(use_gemm(64, 64, 64));
    }
}

#[cfg(all(test, feature = "ppo-scratch"))]
mod ppo_scratch_parity_tests {
    use super::*;

    fn same(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "element {i}");
        }
    }

    #[test]
    fn reused_scratch_matches_allocating_forward_backward_and_adam_bits() {
        for act in [
            Activation::Tanh,
            Activation::ReLU,
            Activation::SiLU,
            Activation::ELU,
        ] {
            for dims in [[17, 64, 64, 6], [17, 64, 64, 1], [9, 33, 17, 5]] {
                let mut rng = Rng::new(71);
                let mut reference = Net::new_with_act(&mut rng, &dims, act);
                let mut candidate = reference.clone();
                let mut sc = NetScratch::new(&candidate, 256);
                for (step, batch) in [256, 1, 17, 64, 9, 256].into_iter().enumerate() {
                    let x: Vec<f32> = (0..batch * dims[0]).map(|_| rng.uniform(-1., 1.)).collect();
                    let g: Vec<f32> = (0..batch * dims[3]).map(|_| rng.uniform(-1., 1.)).collect();
                    reference.zero_grad();
                    candidate.zero_grad();
                    let (out, cache) = reference.forward(&x, batch);
                    same(&out, candidate.forward_with_scratch(&x, batch, &mut sc));
                    for _ in 0..2 {
                        reference.backward(&cache, batch, &g);
                        candidate.backward_with_scratch(&x, batch, &g, &mut sc);
                    }
                    for (a, b) in reference.layers.iter().zip(&candidate.layers) {
                        same(&a.gw, &b.gw);
                        same(&a.gb, &b.gb);
                    }
                    reference.clip_grad_norm(0.5);
                    candidate.clip_grad_norm(0.5);
                    reference.adam_step(0.0003, (step + 1) as f32);
                    candidate.adam_step(0.0003, (step + 1) as f32);
                    for (a, b) in reference.layers.iter().zip(&candidate.layers) {
                        same(&a.w, &b.w);
                        same(&a.b, &b.b);
                        same(&a.mw, &b.mw);
                        same(&a.vw, &b.vw);
                        same(&a.mb, &b.mb);
                        same(&a.vb, &b.vb);
                    }
                }
            }
        }
    }
}
