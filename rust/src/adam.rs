//! External moments follow the model tensor order.
use super::{ActorCritic, Net};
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

dispatch_simd!(adam_apply_scaled_zero(
    p: &mut [f32],
    g: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    scale: f32,
    step_lr: f32,
    eps_hat: f32,
) => adam_apply_scaled_zero_inner);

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

dispatch_simd!(adam_apply_zero_polyak(
    p: &mut [f32],
    target: &mut [f32],
    g: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    step_lr: f32,
    eps_hat: f32,
    tau: f32,
) => adam_apply_zero_polyak_inner);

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

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Adam {
    pub(crate) m: Vec<f32>,
    pub(crate) v: Vec<f32>,
    pub(crate) steps: usize,
}
impl Adam {
    pub fn steps(&self) -> usize {
        self.steps
    }
    pub fn is_valid(&self, n: usize) -> bool {
        self.m.len() == self.v.len()
            && (self.m.len() == n || (self.steps == 0 && self.m.is_empty()))
            && self.m.iter().all(|x| x.is_finite())
            && self.v.iter().all(|&x| x.is_finite() && x >= 0.)
    }
    fn begin(&mut self, n: usize) -> f32 {
        if self.m.is_empty() {
            self.m.resize(n, 0.);
            self.v.resize(n, 0.);
        }
        assert_eq!(self.m.len(), n, "Adam parameter count changed");
        self.steps += 1;
        self.steps as f32
    }
    pub fn step(&mut self, p: &mut [f32], g: &[f32], lr: f32) {
        assert_eq!(p.len(), g.len());
        let t = self.begin(p.len());
        adam_apply(p, g, &mut self.m, &mut self.v, lr, t)
    }
    pub fn step_net(&mut self, net: &mut Net, lr: f32) {
        let t = self.begin(net.parameter_count());
        let mut i = 0;
        for (p, g) in net.tensors() {
            let j = i + p.len();
            adam_apply(p, g, &mut self.m[i..j], &mut self.v[i..j], lr, t);
            i = j;
        }
    }
    pub fn step_polyak(&mut self, net: &mut Net, target: &mut Net, lr: f32, tau: f32) {
        let (lr, eps) = adam_constants(lr, self.begin(net.parameter_count()));
        let mut i = 0;
        for ((p, g), (t, _)) in net.tensors().zip(target.tensors()) {
            let j = i + p.len();
            adam_apply_zero_polyak(p, t, g, &mut self.m[i..j], &mut self.v[i..j], lr, eps, tau);
            i = j;
        }
    }
    fn scaled<'a>(
        &mut self,
        n: usize,
        params: impl Iterator<Item = (&'a mut Vec<f32>, &'a mut Vec<f32>)>,
        lr: f32,
        scale: f32,
    ) {
        let (lr, eps) = adam_constants(lr, self.begin(n));
        let mut i = 0;
        for (p, g) in params {
            let j = i + p.len();
            adam_apply_scaled_zero(p, g, &mut self.m[i..j], &mut self.v[i..j], scale, lr, eps);
            i = j;
        }
    }
    pub fn step_zero(&mut self, net: &mut Net, lr: f32, max_norm: f32) {
        let scale = if max_norm > 0. {
            max_norm / net.grad_norm_sq().sqrt().max(max_norm)
        } else {
            1.
        };
        self.scaled(net.parameter_count(), net.tensors(), lr, scale)
    }
    pub fn step_policy(&mut self, net: &mut ActorCritic, lr: f32, max_norm: f32) {
        let scale = if max_norm > 0. {
            let norm = (net.actor.grad_norm_sq()
                + net.critic.grad_norm_sq()
                + net.grad_log_std.iter().map(|g| g * g).sum::<f32>())
            .sqrt();
            max_norm / norm.max(max_norm)
        } else {
            1.
        };
        self.scaled(
            net.parameter_count(),
            net.actor
                .tensors()
                .chain(net.critic.tensors())
                .chain([(&mut net.log_std, &mut net.grad_log_std)]),
            lr,
            scale,
        );
        for x in &mut net.log_std {
            *x = x.clamp(-4., 1.);
        }
    }
}
#[test]
fn scalar_and_matrix_match_adam_reference() {
    for n in [1, 6] {
        let mut opt = Adam::default();
        let mut p = vec![1.; n];
        let mut expected = vec![1f64; n];
        let mut m = vec![0.; n];
        let mut v = vec![0.; n];
        for t in 1..=4 {
            let g: Vec<_> = (0..n).map(|i| i as f32 - 0.75 * t as f32).collect();
            opt.step(&mut p, &g, 0.003);
            for i in 0..n {
                let x = f64::from(g[i]);
                m[i] = 0.9 * m[i] + 0.1 * x;
                v[i] = 0.999 * v[i] + 0.001 * x * x;
                expected[i] -= 0.003 * m[i]
                    / (1. - 0.9f64.powi(t))
                    / ((v[i] / (1. - 0.999f64.powi(t))).sqrt() + 1e-5);
                assert!((f64::from(p[i]) - expected[i]).abs() < 1e-6);
            }
        }
    }
}
