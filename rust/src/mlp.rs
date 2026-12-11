// Hand-written MLP with tanh hidden layers, manual backprop, Adam state per layer.
// Batch-first row-major layouts. No autodiff framework: gradients are exact formulas.

use crate::env::Rng;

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
        let scale = (2.0 / in_dim as f32).sqrt();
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
    pub(crate) fn from_state(in_dim: usize, out_dim: usize, w: Vec<f32>, b: Vec<f32>, mw: Vec<f32>, mb: Vec<f32>, vw: Vec<f32>, vb: Vec<f32>) -> Self {
        let n = in_dim * out_dim;
        Lin { in_dim, out_dim, w, b, gw: vec![0.0; n], gb: vec![0.0; out_dim], mw, mb, vw, vb }
    }
    pub fn zero_grad(&mut self) {
        for v in self.gw.iter_mut() { *v = 0.0; }
        for v in self.gb.iter_mut() { *v = 0.0; }
    }
    pub fn adam_step(&mut self, lr: f32, t: f32) {
        adam_apply(&mut self.w, &mut self.gw, &mut self.mw, &mut self.vw, lr, t);
        adam_apply(&mut self.b, &mut self.gb, &mut self.mb, &mut self.vb, lr, t);
    }
}

fn adam_apply(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr: f32, t: f32) {
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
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

pub struct Net {
    pub layers: Vec<Lin>,
}

impl Net {
    pub fn new(rng: &mut Rng, dims: &[usize]) -> Self {
        let last = dims.len() - 2;
        let scale = (2.0 / dims[last] as f32).sqrt();
        Self::new_with_last_scale(rng, dims, scale)
    }
    pub fn new_with_last_scale(rng: &mut Rng, dims: &[usize], last_scale: f32) -> Self {
        let mut layers = Vec::new();
        let n = dims.len() - 1;
        for (i, w) in dims.windows(2).enumerate() {
            if i + 1 == n {
                layers.push(Lin::new_with_scale(rng, w[0], w[1], last_scale));
            } else {
                layers.push(Lin::new(rng, w[0], w[1]));
            }
        }
        Net { layers }
    }
    pub fn zero_grad(&mut self) {
        for l in self.layers.iter_mut() { l.zero_grad(); }
    }
    pub fn adam_step(&mut self, lr: f32, t: f32) {
        for l in self.layers.iter_mut() { l.adam_step(lr, t); }
    }
    // Returns (final pre-activation, all layer outputs incl input at index 0).
    pub fn forward(&self, x: &[f32], batch: usize) -> (Vec<f32>, Vec<Vec<f32>>) {
        let mut acts: Vec<Vec<f32>> = vec![x.to_vec()];
        let mut cur = x.to_vec();
        let last = self.layers.len() - 1;
        for (li, layer) in self.layers.iter().enumerate() {
            let mut out = vec![0.0f32; batch * layer.out_dim];
            for row in 0..batch {
                for o in 0..layer.out_dim {
                    let mut s = layer.b[o];
                    for i in 0..layer.in_dim {
                        s += cur[row * layer.in_dim + i] * layer.w[o * layer.in_dim + i];
                    }
                    out[row * layer.out_dim + o] = s;
                }
            }
            if li != last {
                for v in out.iter_mut() { *v = v.tanh(); }
            }
            acts.push(out.clone());
            cur = out;
        }
        (cur, acts)
    }
    // grad_out is d loss / d final pre-activation. Returns d loss / d input.
    pub fn backward(&mut self, acts: &[Vec<f32>], batch: usize, grad_out: &[f32], last_tanh: bool) -> Vec<f32> {
        let n_layers = self.layers.len();
        let mut delta: Vec<f32> = grad_out.to_vec();
        if last_tanh {
            let out = &acts[n_layers];
            for i in 0..delta.len() {
                let o = out[i];
                delta[i] *= 1.0 - o * o;
            }
        }
        for li in (0..n_layers).rev() {
            let (in_dim, out_dim) = { let l = &self.layers[li]; (l.in_dim, l.out_dim) };
            let inp = &acts[li];
            let mut grad_in = vec![0.0f32; batch * in_dim];
            {
                let layer = &mut self.layers[li];
                for row in 0..batch {
                    for o in 0..out_dim {
                        let d = delta[row * out_dim + o];
                        layer.gb[o] += d;
                        for i in 0..in_dim {
                            layer.gw[o * in_dim + i] += d * inp[row * in_dim + i];
                            grad_in[row * in_dim + i] += d * layer.w[o * in_dim + i];
                        }
                    }
                }
            }
            if li > 0 {
                let prev_out = &acts[li];
                for i in 0..grad_in.len() {
                    let o = prev_out[i];
                    grad_in[i] *= 1.0 - o * o;
                }
                delta = grad_in;
            } else {
                return grad_in;
            }
        }
        vec![0.0; batch * self.layers[0].in_dim]
    }
}

pub struct ActorCritic {
    pub actor: Net,
    pub critic: Net,
    pub log_std: f32,
    pub act_bound: Vec<f32>,
    grad_log_std: f32,
    pub(crate) m_log_std: f32,
    pub(crate) v_log_std: f32,
}

impl ActorCritic {
    pub fn new(rng: &mut Rng, obs_dim: usize, act_dim: usize, act_bound: Vec<f32>) -> Self {
        ActorCritic {
            actor: Net::new_with_last_scale(rng, &[obs_dim, 64, 64, act_dim], 0.01),
            critic: Net::new(rng, &[obs_dim, 64, 64, 1]),
            log_std: -0.5,
            act_bound,
            grad_log_std: 0.0,
            m_log_std: 0.0,
            v_log_std: 0.0,
        }
    }
    pub(crate) fn from_parts(actor: Net, critic: Net, log_std: f32, act_bound: Vec<f32>, m_log_std: f32, v_log_std: f32) -> Self {
        ActorCritic { actor, critic, log_std, act_bound, grad_log_std: 0.0, m_log_std, v_log_std }
    }
    pub fn std_dev(&self) -> f32 { self.log_std.exp() }
    pub fn mean_value(&self, obs: &[f32]) -> (Vec<f32>, f32) {
        let (raw, _) = self.actor.forward(obs, 1);
        let mean: Vec<f32> = raw.iter().zip(self.act_bound.iter()).map(|(r, b)| b * r.tanh()).collect();
        let (val, _) = self.critic.forward(obs, 1);
        (mean, val[0])
    }
    pub fn act(&self, rng: &mut Rng, obs: &[f32]) -> (Vec<f32>, f32, Vec<f32>, f32) {
        let (mean, value) = self.mean_value(obs);
        let std = self.std_dev();
        let mut action = Vec::with_capacity(mean.len());
        let mut logp = 0.0f32;
        for m in mean.iter() {
            let a = m + std * rng.normal();
            let z = (a - m) / std;
            logp += -0.5 * z * z - self.log_std - 0.9189385332046727;
            action.push(a);
        }
        (action, logp, mean, value)
    }
    // Batched act: obs is flat batch by obs_dim. Returns flat actions, logp per row, value per row.
    pub fn act_batch(&self, rng: &mut Rng, obs: &[f32], batch: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let od = self.actor.layers[0].in_dim;
        let ad = self.act_bound.len();
        assert_eq!(obs.len(), batch * od, "act_batch obs size mismatch");
        let (raw, _) = self.actor.forward(obs, batch);
        let (vals, _) = self.critic.forward(obs, batch);
        let std = self.std_dev();
        let mut actions = Vec::with_capacity(batch * ad);
        let mut logps = Vec::with_capacity(batch);
        for k in 0..batch {
            let mut logp = 0.0f32;
            for d in 0..ad {
                let idx = k * ad + d;
                let mean = self.act_bound[d] * raw[idx].tanh();
                let a = mean + std * rng.normal();
                let z = (a - mean) / std;
                logp += -0.5 * z * z - self.log_std - 0.9189385332046727;
                actions.push(a);
            }
            logps.push(logp);
        }
        (actions, logps, vals)
    }
    pub fn zero_grad(&mut self) {
        self.actor.zero_grad();
        self.critic.zero_grad();
        self.grad_log_std = 0.0;
    }
    pub fn add_log_std_grad(&mut self, g: f32) { self.grad_log_std += g; }
    pub fn adam_step(&mut self, lr: f32, t: f32) {
        self.actor.adam_step(lr, t);
        self.critic.adam_step(lr, t);
        let g = self.grad_log_std;
        self.m_log_std = 0.9 * self.m_log_std + 0.1 * g;
        self.v_log_std = 0.999 * self.v_log_std + 0.001 * g * g;
        let bc1 = 1.0 - 0.9f32.powf(t);
        let bc2 = 1.0 - 0.999f32.powf(t);
        let mh = self.m_log_std / bc1;
        let vh = self.v_log_std / bc2;
        self.log_std = (self.log_std - lr * mh / (vh.sqrt() + 1e-8)).clamp(-4.0, 1.0);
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
    #[test]
    fn backward_matches_finite_differences() {
        let mut rng = Rng::new(3);
        let mut net = Net::new(&mut rng, &[2, 8, 8, 1]);
        let x = vec![0.3, -0.7, 1.2, 0.1, -0.4, 0.9];
        net.zero_grad();
        let (out, acts) = net.forward(&x, 3);
        let grad_out: Vec<f32> = out.iter().map(|o| 2.0 * o / 3.0).collect();
        let _ = net.backward(&acts, 3, &grad_out, false);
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
                let tol = 2e-2 + 2e-2 * numeric.abs();
                assert!((analytic - numeric).abs() <= tol, "layer {} idx {} analytic {} numeric {}", li, j, analytic, numeric);
            }
        }
    }
}
