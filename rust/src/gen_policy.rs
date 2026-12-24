//! Gate B generative robotics policies (`PE-10`–`PE-13`):
//! - `DiffusionPolicy`: DDPM $\varepsilon$-prediction BC + reverse sampler (`PE-11`).
//! - `FlowPolicy`: rectified-flow CFM BC + Euler ODE sampler (`PE-12`).
//! - `dppo_chain_step`: denoising-chain Gaussian log-prob PPO update (`PE-13`).
//!
//! Std-only, minimal LOC, exact analytic gradients.

use crate::env::Rng;
use crate::mlp::{Activation, Net, NetScratch};

pub(crate) use ferroflow_kernels::model::TIME_DIM;

pub fn time_embed(t: f32) -> [f32; TIME_DIM] {
    static FREQUENCIES: std::sync::LazyLock<[f32; TIME_DIM / 2]> = std::sync::LazyLock::new(|| {
        std::array::from_fn(|i| ((2 * i) as f32 * -(10_000.0f32.ln()) / TIME_DIM as f32).exp())
    });
    let mut out = [0.0f32; TIME_DIM];
    let half = TIME_DIM / 2;
    for (i, &freq) in FREQUENCIES.iter().enumerate() {
        let arg = t * freq * 2.0 * std::f32::consts::PI;
        out[i] = arg.sin();
        out[half + i] = arg.cos();
    }
    out
}

fn build_cond_input(
    x: &[f32],
    ts: &[f32],
    obs: &[f32],
    b: usize,
    cd: usize,
    od: usize,
) -> Vec<f32> {
    let in_dim = cd + TIME_DIM + od;
    let mut inp = vec![0.0f32; b * in_dim];
    for k in 0..b {
        let base = k * in_dim;
        inp[base..base + cd].copy_from_slice(&x[k * cd..(k + 1) * cd]);
        let te = time_embed(ts[k]);
        inp[base + cd..base + cd + TIME_DIM].copy_from_slice(&te);
        inp[base + cd + TIME_DIM..base + in_dim].copy_from_slice(&obs[k * od..(k + 1) * od]);
    }
    inp
}

/// DDPM Diffusion BC Policy (`PE-11`) with linear beta schedule and DPPO chain log-prob (`PE-13`).
pub struct DiffusionPolicy {
    pub net: Net,
    pub obs_dim: usize,
    pub chunk_dim: usize,
    pub k_steps: usize,
    pub betas: Vec<f32>,
    pub alphas: Vec<f32>,
    pub alpha_bars: Vec<f32>,
    optimizer: crate::mlp::Adam,
}

impl DiffusionPolicy {
    pub fn new(
        rng: &mut Rng,
        obs_dim: usize,
        chunk_dim: usize,
        width: usize,
        k_steps: usize,
    ) -> Self {
        let mut betas = Vec::with_capacity(k_steps);
        let mut alphas = Vec::with_capacity(k_steps);
        let mut alpha_bars = Vec::with_capacity(k_steps);
        let mut bar = 1.0f32;
        for i in 0..k_steps {
            let beta =
                1e-4 + (0.02 - 1e-4) * (i as f32 / (k_steps.saturating_sub(1).max(1)) as f32);
            let a = 1.0 - beta;
            bar *= a;
            betas.push(beta);
            alphas.push(a);
            alpha_bars.push(bar);
        }
        let in_dim = chunk_dim + TIME_DIM + obs_dim;
        let net = Net::new_with_act(rng, &[in_dim, width, width, chunk_dim], Activation::Silu);
        Self {
            net,
            obs_dim,
            chunk_dim,
            k_steps,
            betas,
            alphas,
            alpha_bars,
            optimizer: Default::default(),
        }
    }

    /// One $\varepsilon$-prediction BC training step; returns MSE loss.
    pub fn train_step(
        &mut self,
        obs: &[f32],
        chunks: &[f32],
        batch: usize,
        lr: f32,
        rng: &mut Rng,
    ) -> f32 {
        let cd = self.chunk_dim;
        let mut ts = vec![0.0f32; batch];
        let mut x_t = vec![0.0f32; batch * cd];
        let mut eps = vec![0.0f32; batch * cd];
        for k in 0..batch {
            let ti = (rng.next_u64() as usize) % self.k_steps;
            ts[k] = ti as f32 / self.k_steps as f32;
            let ab = self.alpha_bars[ti];
            let s1 = ab.sqrt();
            let s2 = (1.0 - ab).sqrt();
            for d in 0..cd {
                let e = rng.normal();
                eps[k * cd + d] = e;
                x_t[k * cd + d] = s1 * chunks[k * cd + d] + s2 * e;
            }
        }
        let inp = build_cond_input(&x_t, &ts, obs, batch, cd, self.obs_dim);
        let (pred, cache) = self.net.forward(&inp, batch);
        let n = (batch * cd) as f32;
        let mut loss = 0.0f32;
        let mut grad = vec![0.0f32; batch * cd];
        for i in 0..batch * cd {
            let df = pred[i] - eps[i];
            loss += df * df / n;
            grad[i] = 2.0 * df / n;
        }
        self.net.zero_grad();
        self.net.backward_parameters(&cache, batch, &grad);
        self.net.clip_grad_norm(1.0);
        self.optimizer.step_net(&mut self.net, lr);
        loss
    }

    // Every scored transition, including the last, must have a Gaussian density.
    fn transition_variance(&self, ti: usize) -> f32 {
        self.betas[ti].max(1e-4)
    }

    /// Reverse DDPM sampling from injected initial noise `init_noise` (`[cd]`).
    pub fn sample_chunk(
        &self,
        obs: &[f32],
        init_noise: &[f32],
        rng: &mut Rng,
    ) -> (Vec<f32>, Vec<Vec<f32>>) {
        let cd = self.chunk_dim;
        let mut x = init_noise.to_vec();
        let mut chain = Vec::with_capacity(self.k_steps + 1);
        chain.push(x.clone());
        for ti in (0..self.k_steps).rev() {
            let t_norm = [ti as f32 / self.k_steps as f32];
            let inp = build_cond_input(&x, &t_norm, obs, 1, cd, self.obs_dim);
            let eps_hat = self.net.forward_eval(&inp, 1);
            let a = self.alphas[ti];
            let ab = self.alpha_bars[ti];
            let coef = self.betas[ti] / (1.0 - ab).sqrt().max(1e-6);
            let inv_sqrt_a = 1.0 / a.sqrt();
            let sigma = self.transition_variance(ti).sqrt();
            for d in 0..cd {
                let mu = inv_sqrt_a * (x[d] - coef * eps_hat[d]);
                x[d] = mu + sigma * rng.normal();
            }
            chain.push(x.clone());
        }
        (x, chain)
    }

    /// Denoising-chain Gaussian transition log-prob $\log p_\theta(x_{t-1} \mid x_t, s)$ (`PE-13`).
    pub fn chain_step_log_prob(&self, obs: &[f32], x_t: &[f32], x_prev: &[f32], ti: usize) -> f32 {
        let cd = self.chunk_dim;
        let t_norm = [ti as f32 / self.k_steps as f32];
        let inp = build_cond_input(x_t, &t_norm, obs, 1, cd, self.obs_dim);
        let eps_hat = self.net.forward_eval(&inp, 1);
        let a = self.alphas[ti];
        let ab = self.alpha_bars[ti];
        let coef = self.betas[ti] / (1.0 - ab).sqrt().max(1e-6);
        let inv_sqrt_a = 1.0 / a.sqrt();
        let var = self.transition_variance(ti);
        let mut lp = 0.0f32;
        for d in 0..cd {
            let mu = inv_sqrt_a * (x_t[d] - coef * eps_hat[d]);
            let df = x_prev[d] - mu;
            lp += -0.5 * (df * df / var + (2.0 * std::f32::consts::PI * var).ln());
        }
        lp
    }

    /// DPPO clipped-surrogate update on one denoising chain transition (`PE-13`). Returns `approx_kl`.
    #[allow(clippy::too_many_arguments)]
    pub fn dppo_step(
        &mut self,
        obs: &[f32],
        x_t: &[f32],
        x_prev: &[f32],
        ti: usize,
        old_logp: f32,
        adv: f32,
        clip: f32,
        lr: f32,
    ) -> f32 {
        let cd = self.chunk_dim;
        let t_norm = [ti as f32 / self.k_steps as f32];
        let inp = build_cond_input(x_t, &t_norm, obs, 1, cd, self.obs_dim);
        let (eps_hat, cache) = self.net.forward(&inp, 1);
        let a = self.alphas[ti];
        let ab = self.alpha_bars[ti];
        let coef = self.betas[ti] / (1.0 - ab).sqrt().max(1e-6);
        let inv_sqrt_a = 1.0 / a.sqrt();
        let var = self.transition_variance(ti);

        let mut new_logp = 0.0f32;
        let mut mu = vec![0.0f32; cd];
        for d in 0..cd {
            mu[d] = inv_sqrt_a * (x_t[d] - coef * eps_hat[d]);
            let df = x_prev[d] - mu[d];
            new_logp += -0.5 * (df * df / var + (2.0 * std::f32::consts::PI * var).ln());
        }
        let log_ratio = new_logp - old_logp;
        let (_, dloss_dlogp, approx_kl) = crate::backend::ppo_surrogate(log_ratio, adv, clip);
        let mut grad_eps = vec![0.0f32; cd];
        for d in 0..cd {
            // d(logp)/d(mu) = (x_prev - mu) / var; d(mu)/d(eps_hat) = -inv_sqrt_a * coef
            grad_eps[d] = dloss_dlogp * ((x_prev[d] - mu[d]) / var) * (-inv_sqrt_a * coef);
        }
        self.net.zero_grad();
        self.net.backward_parameters(&cache, 1, &grad_eps);
        self.net.clip_grad_norm(0.5);
        self.optimizer.step_net(&mut self.net, lr);
        approx_kl
    }
}

/// Rectified-Flow Matching BC Policy (`PE-12`): CFM regression + Euler ODE sampler.
pub struct FlowPolicy {
    pub obs_norm: Option<crate::env::ObsNormalizer>,
    pub net: Net,
    pub obs_dim: usize,
    pub chunk_dim: usize,
    optimizer: crate::mlp::Adam,
}

/// Reusable scratch buffers for zero-allocation `FlowPolicy` training (`PE-16`).
pub struct FlowTrainScratch {
    pub inp: Vec<f32>,
    pub target_v: Vec<f32>,
    pub grad: Vec<f32>,
    pub freqs: [f32; TIME_DIM / 2],
    pub net_sc: NetScratch,
}

impl FlowTrainScratch {
    pub fn new(fp: &FlowPolicy, max_batch: usize) -> Self {
        let in_dim = fp.chunk_dim + TIME_DIM + fp.obs_dim;
        let mut freqs = [0.0f32; TIME_DIM / 2];
        for (i, f) in freqs.iter_mut().enumerate() {
            *f = ((2 * i) as f32 * -(10_000.0f32.ln()) / TIME_DIM as f32).exp();
        }
        Self {
            inp: vec![0.0; max_batch * in_dim],
            target_v: vec![0.0; max_batch * fp.chunk_dim],
            grad: vec![0.0; max_batch * fp.chunk_dim],
            freqs,
            net_sc: NetScratch::new(&fp.net, max_batch),
        }
    }
}

impl FlowPolicy {
    pub fn weights(&self) -> crate::mlp::FlowWeights {
        assert!(self.net.act == Activation::Silu && !self.net.has_layer_norm());
        crate::mlp::FlowWeights {
            obs_dim: self.obs_dim,
            chunk_dim: self.chunk_dim,
            layers: self.net.weights().layers,
            obs_norm: self.obs_norm.clone(),
        }
    }
    pub fn from_weights(w: crate::mlp::FlowWeights) -> std::io::Result<Self> {
        w.validate()?;
        let spec = w.spec().mlp();
        Ok(Self {
            obs_dim: w.obs_dim,
            chunk_dim: w.chunk_dim,
            obs_norm: w.obs_norm,
            net: Net::from_weights(crate::mlp::MlpWeights {
                spec,
                layers: w.layers,
                norms: vec![],
            })?,
            optimizer: Default::default(),
        })
    }
    pub fn new(rng: &mut Rng, obs_dim: usize, chunk_dim: usize, width: usize) -> Self {
        let spec = crate::mlp::FlowSpec {
            obs_dim,
            chunk_dim,
            hidden_dims: vec![width; 2],
        };
        let net = Net::from_spec(rng, &spec.mlp());
        Self {
            obs_norm: None,
            net,
            obs_dim,
            chunk_dim,
            optimizer: Default::default(),
        }
    }

    /// One CFM MSE training step on `(obs, chunks)`; returns MSE loss.
    pub fn train_step(
        &mut self,
        obs: &[f32],
        chunks: &[f32],
        batch: usize,
        lr: f32,
        rng: &mut Rng,
    ) -> f32 {
        let prepared = crate::env::ObsNormalizer::apply(self.obs_norm.as_ref(), obs);
        let obs = prepared.as_ref();
        let cd = self.chunk_dim;
        let mut ts = vec![0.0f32; batch];
        let mut x_t = vec![0.0f32; batch * cd];
        let mut target_v = vec![0.0f32; batch * cd];
        for k in 0..batch {
            let t = rng.uniform(0.0, 1.0);
            ts[k] = t;
            for d in 0..cd {
                let eps = rng.normal();
                let a = chunks[k * cd + d];
                x_t[k * cd + d] = (1.0 - t) * eps + t * a;
                target_v[k * cd + d] = a - eps;
            }
        }
        let inp = build_cond_input(&x_t, &ts, obs, batch, cd, self.obs_dim);
        let (pred, cache) = self.net.forward(&inp, batch);
        let n = (batch * cd) as f32;
        let mut loss = 0.0f32;
        let mut grad = vec![0.0f32; batch * cd];
        for i in 0..batch * cd {
            let df = pred[i] - target_v[i];
            loss += df * df / n;
            grad[i] = 2.0 * df / n;
        }
        self.net.zero_grad();
        self.net.backward_parameters(&cache, batch, &grad);
        self.net.clip_grad_norm(1.0);
        self.optimizer.step_net(&mut self.net, lr);
        loss
    }

    /// Zero-allocation CFM MSE training step reusing `FlowTrainScratch` (`PE-16`).
    pub fn train_step_with_scratch(
        &mut self,
        obs: &[f32],
        chunks: &[f32],
        batch: usize,
        lr: f32,
        rng: &mut Rng,
        sc: &mut FlowTrainScratch,
    ) -> f32 {
        let prepared = crate::env::ObsNormalizer::apply(self.obs_norm.as_ref(), obs);
        let obs = prepared.as_ref();
        let cd = self.chunk_dim;
        let od = self.obs_dim;
        let in_dim = cd + TIME_DIM + od;
        let half = TIME_DIM / 2;
        for k in 0..batch {
            let t = rng.uniform(0.0, 1.0);
            let base = k * in_dim;
            for d in 0..cd {
                let eps = rng.normal();
                let a = chunks[k * cd + d];
                sc.inp[base + d] = (1.0 - t) * eps + t * a;
                sc.target_v[k * cd + d] = a - eps;
            }
            for i in 0..half {
                let arg = t * sc.freqs[i] * 2.0 * std::f32::consts::PI;
                sc.inp[base + cd + i] = arg.sin();
                sc.inp[base + cd + half + i] = arg.cos();
            }
            sc.inp[base + cd + TIME_DIM..base + in_dim].copy_from_slice(&obs[k * od..(k + 1) * od]);
        }
        let n = (batch * cd) as f32;
        let pred = self
            .net
            .forward_with_scratch(&sc.inp[..batch * in_dim], batch, &mut sc.net_sc);
        let mut loss = 0.0f32;
        for i in 0..batch * cd {
            let df = pred[i] - sc.target_v[i];
            loss += df * df / n;
            sc.grad[i] = 2.0 * df / n;
        }
        self.net.zero_grad();
        self.net.backward_with_scratch(
            &sc.inp[..batch * in_dim],
            batch,
            &sc.grad[..batch * cd],
            &mut sc.net_sc,
        );
        self.net.clip_grad_norm(1.0);
        self.optimizer.step_net(&mut self.net, lr);
        loss
    }

    /// Euler ODE integration from `init_noise` (`t=0`) to action chunk (`t=1`).
    pub fn sample_chunk(&self, obs: &[f32], init_noise: &[f32], steps: usize) -> Vec<f32> {
        let prepared = crate::env::ObsNormalizer::apply(self.obs_norm.as_ref(), obs);
        let obs = prepared.as_ref();
        let cd = self.chunk_dim;
        let mut x = init_noise.to_vec();
        let dt = 1.0 / steps as f32;
        for i in 0..steps {
            let t = [i as f32 * dt];
            let inp = build_cond_input(&x, &t, obs, 1, cd, self.obs_dim);
            let v = self.net.forward_eval(&inp, 1);
            for d in 0..cd {
                x[d] += v[d] * dt;
            }
        }
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diffusion_bc_tiny_overfit_and_dppo_ratio_one() {
        let mut rng = Rng::new(7);
        let obs = vec![0.5, -0.5];
        let target = vec![0.8, -0.4];
        let mut dp = DiffusionPolicy::new(&mut rng, 2, 2, 32, 4);
        let mut init_loss = 0.0;
        for _ in 0..10 {
            init_loss += dp.train_step(&obs, &target, 1, 0.0, &mut rng) / 10.0;
        }
        for _ in 0..400 {
            dp.train_step(&obs, &target, 1, 5e-3, &mut rng);
        }
        let mut final_loss = 0.0;
        for _ in 0..10 {
            final_loss += dp.train_step(&obs, &target, 1, 0.0, &mut rng) / 10.0;
        }
        assert!(
            final_loss < init_loss * 0.5,
            "diffusion loss did not drop: {init_loss} -> {final_loss}"
        );

        // DPPO ratio=1 check at unchanged parameters (lr=0)
        let (_, chain) = dp.sample_chunk(&obs, &[0.1, -0.1], &mut rng);
        for (ti, pair) in chain.windows(2).rev().enumerate() {
            let old_lp = dp.chain_step_log_prob(&obs, &pair[0], &pair[1], ti);
            let kl = dp.dppo_step(&obs, &pair[0], &pair[1], ti, old_lp, 1.0, 0.2, 0.0);
            assert!(kl.abs() < 1e-6, "DPPO KL at step {ti} = {kl}");
        }
    }

    #[test]
    fn extreme_dppo_ratio() {
        let mut rng = Rng::new(11);
        let mut dp = DiffusionPolicy::new(&mut rng, 1, 1, 8, 1);
        let lp = dp.chain_step_log_prob(&[0.], &[0.], &[0.01], 0);
        assert!(dp
            .dppo_step(&[0.], &[0.], &[0.01], 0, lp - 100., 1., 0.2, 1e-4)
            .is_finite());
        assert!(dp.net.layers.iter().all(|l| l.training_state_is_finite()));
    }

    #[test]
    fn final_transition_variance() {
        let mut rng = Rng::new(11);
        let dp = DiffusionPolicy::new(&mut rng, 1, 1, 8, 1);
        let samples = (0..1024)
            .map(|_| dp.sample_chunk(&[0.], &[0.], &mut rng).0[0])
            .collect::<Vec<_>>();
        let mean = samples.iter().sum::<f32>() / 1024.;
        let var = samples.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / 1024.;
        assert!((var / 1e-4 - 1.).abs() < 0.15, "{var}");
    }

    #[test]
    fn flow_bc_tiny_overfit_and_ode_convergence() {
        let mut rng = Rng::new(11);
        let obs = [0.25, -0.75];
        let target = [1.0, -1.0];
        let obs_b: Vec<f32> = (0..8).flat_map(|_| obs.iter().copied()).collect();
        let tgt_b: Vec<f32> = (0..8).flat_map(|_| target.iter().copied()).collect();
        let mut fp = FlowPolicy::new(&mut rng, 2, 2, 32);
        let init_loss = fp.train_step(&obs_b, &tgt_b, 8, 0.0, &mut rng);
        for _ in 0..400 {
            fp.train_step(&obs_b, &tgt_b, 8, 2e-3, &mut rng);
        }
        let final_loss = fp.train_step(&obs_b, &tgt_b, 8, 0.0, &mut rng);
        assert!(
            final_loss < init_loss * 0.1,
            "flow BC failed >=90% loss drop: {init_loss} -> {final_loss}"
        );

        let pred = fp.sample_chunk(&obs, &[0.0, 0.0], 16);
        let dist = ((pred[0] - 1.0).powi(2) + (pred[1] + 1.0).powi(2)).sqrt();
        assert!(dist < 0.35, "ODE sample {pred:?} dist {dist}");
    }

    #[test]
    fn flow_train_scratch_matches_reference_exact() {
        let mut r1 = Rng::new(77);
        let mut r2 = Rng::new(77);
        let mut fp1 = FlowPolicy::new(&mut r1, 4, 8, 16);
        let mut fp2 = FlowPolicy::new(&mut r2, 4, 8, 16);
        let mut sc = FlowTrainScratch::new(&fp2, 4);
        let obs = vec![0.2f32; 4 * 4];
        let chk = vec![-0.3f32; 4 * 8];
        let l1 = fp1.train_step(&obs, &chk, 4, 1e-3, &mut r1);
        let l2 = fp2.train_step_with_scratch(&obs, &chk, 4, 1e-3, &mut r2, &mut sc);
        assert!((l1 - l2).abs() < 1e-5, "loss mismatch {l1} vs {l2}");
        for (la, lb) in fp1.net.layers.iter().zip(fp2.net.layers.iter()) {
            for (wa, wb) in la.w.iter().zip(lb.w.iter()) {
                assert!((wa - wb).abs() < 1e-5, "weight mismatch {wa} vs {wb}");
            }
        }
    }
}
