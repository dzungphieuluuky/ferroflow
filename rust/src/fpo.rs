//! FPO & FPO++ (Flow Matching Policy Gradients) for continuous control.

use crate::collector::{Collector, Envs};
use crate::env::ObsNormalizer;
use crate::env::{Env, Rng};
use crate::gen_policy::{time_embed, TIME_DIM};
use crate::mlp::{Activation, Net};
use crate::ppo::shuffle;
use crate::storage::{FpoRolloutExtra, RolloutCore, RolloutShape};
use crate::vec_env::ActionBatch;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Surrogate {
    Ppo,
    Spo,
    Aspo,
}

#[derive(Clone, Copy)]
pub struct FpoParams {
    pub min_t: f32,
    pub max_t: f32,
    pub huber_delta: f32,
}
impl Default for FpoParams {
    fn default() -> Self {
        Self {
            min_t: 0.1,
            max_t: 0.9,
            huber_delta: 0.,
        }
    }
}
#[derive(Clone, Copy)]
pub struct FpoPpParams {
    pub group_size: usize,
    pub t_beta: f32,
    pub neg_adv_clamp: f32,
}
impl Default for FpoPpParams {
    fn default() -> Self {
        Self {
            group_size: 1,
            t_beta: 1.,
            neg_adv_clamp: 20.,
        }
    }
}
#[derive(Clone, Copy)]
pub enum FpoMode {
    Standard(FpoParams),
    PlusPlus(FpoPpParams),
}
impl From<FpoPpParams> for FpoMode {
    fn from(p: FpoPpParams) -> Self {
        Self::PlusPlus(p)
    }
}
impl Default for FpoMode {
    fn default() -> Self {
        Self::PlusPlus(Default::default())
    }
}
impl FpoMode {
    fn reduction(self, ad: usize) -> (f32, f32) {
        match self {
            Self::Standard(p) => (ad as f32, p.huber_delta),
            Self::PlusPlus(_) => ((ad as f32).sqrt(), 0.),
        }
    }
}
pub type Config = FpoConfig<FpoMode>;
pub type FpoPpConfig = FpoConfig<FpoPpParams>;
#[derive(Clone)]
pub struct FpoConfig<M> {
    pub seed: u64,
    pub total_steps: usize,
    pub lr: f32,
    pub gamma: f32,
    pub gae_lambda: f32,
    pub rollout_steps: usize,
    pub epochs: usize,
    pub minibatch: usize,
    pub clip: f32,
    pub vf_coef: f32,
    pub max_grad_norm: f32,
    pub surrogate: Surrogate,
    pub mode: M,
    pub integration_steps: usize,
    pub num_mc: usize,
    pub hidden_dim: usize,
    pub cfm_clamp: f32,
    pub cfm_diff_clamp: f32,
    pub norm_obs: bool,
}

impl<M: Default> Default for FpoConfig<M> {
    fn default() -> Self {
        Self {
            seed: 1,
            total_steps: 40_960,
            lr: 3e-4,
            gamma: 0.99,
            gae_lambda: 0.95,
            rollout_steps: 1024,
            epochs: 4,
            minibatch: 64,
            clip: 0.2,
            vf_coef: 0.5,
            max_grad_norm: 0.5,
            surrogate: Surrogate::Aspo,
            mode: M::default(),
            integration_steps: 10,
            num_mc: 8,
            hidden_dim: 64,
            cfm_clamp: 20.0,
            cfm_diff_clamp: 10.0,
            norm_obs: false,
        }
    }
}

impl Config {
    /// The larger learning rate was screened on analytic Pendulum only.
    pub fn for_env(mode: FpoMode, pendulum: bool) -> Self {
        let defaults = Self::default();
        Self {
            mode,
            surrogate: if matches!(mode, FpoMode::PlusPlus(_)) {
                Surrogate::Aspo
            } else {
                Surrogate::Ppo
            },
            lr: if pendulum { 2e-3 } else { defaults.lr },
            ..defaults
        }
    }
}

#[derive(Clone)]
pub struct VelocityNet {
    pub obs_norm: Option<crate::env::ObsNormalizer>,
    pub net: Net,
    pub obs_dim: usize,
    pub act_dim: usize,
}

impl VelocityNet {
    pub fn weights(&self) -> crate::mlp::FlowWeights {
        assert!(self.net.act == Activation::Silu && !self.net.has_layer_norm());
        crate::mlp::FlowWeights {
            obs_dim: self.obs_dim,
            chunk_dim: self.act_dim,
            layers: self.net.weights().layers,
            obs_norm: self.obs_norm.clone(),
        }
    }
    pub fn from_weights(w: crate::mlp::FlowWeights) -> std::io::Result<Self> {
        w.validate()?;
        let spec = w.spec().mlp();
        Ok(Self {
            obs_dim: w.obs_dim,
            act_dim: w.chunk_dim,
            obs_norm: w.obs_norm,
            net: Net::from_weights(crate::mlp::MlpWeights {
                spec,
                layers: w.layers,
                norms: vec![],
            })?,
        })
    }
    pub fn new(rng: &mut Rng, obs_dim: usize, act_dim: usize, hidden_dim: usize) -> Self {
        let spec = crate::mlp::FlowSpec {
            obs_dim,
            chunk_dim: act_dim,
            hidden_dims: vec![hidden_dim; 3],
        }
        .mlp();
        // Zero-init output layer gives identity-noise start.
        let net =
            Net::new_with_act_and_last_scale(rng, &spec.dims().collect::<Vec<_>>(), spec.act, 0.);
        VelocityNet {
            obs_norm: None,
            net,
            obs_dim,
            act_dim,
        }
    }

    fn build_input(&self, x_t: &[f32], t: &[f32], obs: &[f32], batch: usize) -> Vec<f32> {
        let in_dim = self.act_dim + TIME_DIM + self.obs_dim;
        let mut inp = vec![0.0f32; batch * in_dim];
        for k in 0..batch {
            let base = k * in_dim;
            inp[base..base + self.act_dim]
                .copy_from_slice(&x_t[k * self.act_dim..(k + 1) * self.act_dim]);
            inp[base + self.act_dim..base + self.act_dim + TIME_DIM]
                .copy_from_slice(&time_embed(t[k]));
            inp[base + self.act_dim + TIME_DIM..base + in_dim]
                .copy_from_slice(&obs[k * self.obs_dim..(k + 1) * self.obs_dim]);
        }
        inp
    }

    /// CFM evaluates the observations prepared at collection time.
    pub fn forward(
        &self,
        x_t: &[f32],
        t: &[f32],
        obs: &[f32],
        batch: usize,
    ) -> (Vec<f32>, Vec<Vec<f32>>) {
        let inp = self.build_input(x_t, t, obs, batch);
        self.net.forward(&inp, batch)
    }

    pub fn euler_sample(&self, obs: &[f32], steps: usize, rng: &mut Rng) -> Vec<f32> {
        self.euler_sample_batch(obs, 1, steps, rng)
    }

    pub fn euler_sample_batch(
        &self,
        obs: &[f32],
        batch: usize,
        steps: usize,
        rng: &mut Rng,
    ) -> Vec<f32> {
        let mut x = self.sample_raw(obs, batch, steps, rng);
        for v in &mut x {
            *v = v.clamp(-1.0, 1.0);
        }
        x
    }

    // Keep the latent action for likelihood ratios. Only bound the environment action.
    fn sample_raw(&self, obs: &[f32], batch: usize, steps: usize, rng: &mut Rng) -> Vec<f32> {
        assert!(steps > 0);
        self.decode(obs, batch, steps, rng, 1.)
    }

    pub(crate) fn decode(
        &self,
        obs: &[f32],
        batch: usize,
        steps: usize,
        rng: &mut Rng,
        scale: f32,
    ) -> Vec<f32> {
        let x: Vec<_> = (0..batch * self.act_dim)
            .map(|_| scale * rng.normal())
            .collect();
        self.decode_from_noise(obs, batch, steps, x)
    }

    /// Integrate an externally supplied normalized latent without environment clipping.
    pub fn decode_from_noise(
        &self,
        obs: &[f32],
        batch: usize,
        steps: usize,
        x: Vec<f32>,
    ) -> Vec<f32> {
        let obs = ObsNormalizer::apply(self.obs_norm.as_ref(), obs);
        self.decode_prepared(&obs, batch, steps, x)
    }
    fn decode_prepared(
        &self,
        obs: &[f32],
        batch: usize,
        steps: usize,
        mut x: Vec<f32>,
    ) -> Vec<f32> {
        assert_eq!(x.len(), batch * self.act_dim);
        let dt = 1.0 / steps as f32;
        assert_eq!(obs.len(), batch * self.obs_dim);
        let width = self.act_dim + TIME_DIM + self.obs_dim;
        let mut inp = vec![0.; batch * width];
        for (row, state) in inp
            .chunks_exact_mut(width)
            .zip(obs.chunks_exact(self.obs_dim))
        {
            row[self.act_dim + TIME_DIM..].copy_from_slice(state);
        }
        for i in 0..steps {
            let time = time_embed(i as f32 * dt);
            for (row, action) in inp
                .chunks_exact_mut(width)
                .zip(x.chunks_exact(self.act_dim))
            {
                row[..self.act_dim].copy_from_slice(action);
                row[self.act_dim..self.act_dim + TIME_DIM].copy_from_slice(&time);
            }
            let v = self.net.forward_eval(&inp, batch);
            for (xi, &vi) in x.iter_mut().zip(v.iter()) {
                *xi += vi * dt;
            }
        }
        x
    }
}

fn sample_t_beta(beta: f32, rng: &mut Rng) -> f32 {
    let u = rng.next_f32().clamp(0.0, 1.0 - 1e-7);
    let t_up = 0.005 + 0.99 * (1.0 - (1.0 - u).powf(1.0 / beta));
    1.0 - t_up
}

#[allow(clippy::too_many_arguments)]
fn cfm_eval(
    vel: &VelocityNet,
    actions: &[f32],
    obs: &[f32],
    t_draw: &[f32],
    eps_draw: &[f32],
    b: usize,
    m: usize,

    mode: FpoMode,
) -> (Vec<f32>, Vec<f32>, Vec<Vec<f32>>) {
    let ad = vel.act_dim;
    let od = vel.obs_dim;
    let bm = b * m;
    let mut x_t = vec![0.0f32; bm * ad];
    let mut obs_flat = vec![0.0f32; bm * od];
    for k in 0..b {
        for j in 0..m {
            let row = k * m + j;
            let t = t_draw[row];
            obs_flat[row * od..(row + 1) * od].copy_from_slice(&obs[k * od..(k + 1) * od]);
            for d in 0..ad {
                let eps = eps_draw[row * ad + d];
                let act = actions[k * ad + d];
                x_t[row * ad + d] = eps + t * (act - eps);
            }
        }
    }
    let (v_out, cache) = vel.forward(&x_t, t_draw, &obs_flat, bm);
    let mut diff = vec![0.0f32; bm * ad];
    let mut losses = vec![0.0f32; bm];
    let (denom, huber_delta) = mode.reduction(ad);
    for k in 0..b {
        for j in 0..m {
            let row = k * m + j;
            let mut sum = 0.0f32;
            for d in 0..ad {
                let target = actions[k * ad + d] - eps_draw[row * ad + d];
                let df = v_out[row * ad + d] - target;
                diff[row * ad + d] = df;
                if huber_delta > 0.0 {
                    let abs_d = df.abs();
                    sum += if abs_d > huber_delta {
                        2.0 * huber_delta * abs_d - huber_delta * huber_delta
                    } else {
                        df * df
                    };
                } else {
                    sum += df * df;
                }
            }
            losses[row] = sum / denom;
        }
    }
    (losses, diff, cache)
}

fn surrogate_grad_ratio(ratio: f32, adv: f32, clip: f32, surr: Surrogate) -> f32 {
    let use_ppo = match surr {
        Surrogate::Ppo => true,
        Surrogate::Spo => false,
        Surrogate::Aspo => adv > 0.0,
    };
    if use_ppo {
        let unclipped = ratio * adv;
        let clipped = ratio.clamp(1.0 - clip, 1.0 + clip) * adv;
        if unclipped > clipped {
            0.0
        } else {
            adv
        }
    } else {
        adv - (adv.abs() / clip) * (ratio - 1.0)
    }
}

// Chain rule through both clamps, then through exp(old_loss - new_loss).
fn loss_gradient(cfg: &Config, old: f32, new: f32, limit: f32, advantage: f32) -> f32 {
    let delta = old - new;
    if new > limit
        || delta > cfg.cfm_diff_clamp
        || (matches!(cfg.mode, FpoMode::Standard(_)) && delta < -cfg.cfm_diff_clamp)
    {
        return 0.0;
    }
    let ratio = delta.exp();
    ratio * surrogate_grad_ratio(ratio, advantage, cfg.clip, cfg.surrogate)
}

fn velocity_gradient(
    cfg: &Config,
    adv_b: &[f32],
    old_l_b: &[f32],
    new_l_b: &[f32],
    diff: &[f32],
    ad: usize,
) -> Vec<f32> {
    let b = adv_b.len();
    let m = cfg.num_mc;
    let group = match cfg.mode {
        FpoMode::Standard(_) => m,
        FpoMode::PlusPlus(p) => p.group_size.max(1).min(m),
    };
    assert_eq!(m % group, 0, "group_size must divide num_mc");
    let n_groups = m / group;
    let (denom, huber) = cfg.mode.reduction(ad);
    let mut grad_vout = vec![0.0f32; b * m * ad];
    for (k, &advantage) in adv_b.iter().enumerate() {
        let max_new = match cfg.mode {
            FpoMode::PlusPlus(p) if advantage <= 0. => cfg.cfm_clamp.min(p.neg_adv_clamp),
            _ => cfg.cfm_clamp,
        };
        for g in 0..n_groups {
            let g_start = k * m + g * group;
            let mut lo_sum = 0.0f32;
            let mut ln_sum = 0.0f32;
            for j in 0..group {
                lo_sum += old_l_b[g_start + j];
                ln_sum += new_l_b[g_start + j];
            }
            let lo_g = (lo_sum / group as f32).min(cfg.cfm_clamp);
            let ln_raw = ln_sum / group as f32;
            let dloss_dln_g =
                loss_gradient(cfg, lo_g, ln_raw, max_new, advantage) / (b * n_groups) as f32;
            let dloss_ddraw = dloss_dln_g / group as f32;
            for j in 0..group {
                let row = g_start + j;
                for d in 0..ad {
                    let df = diff[row * ad + d];
                    let dsq = if huber > 0.0 && df.abs() > huber {
                        2.0 * huber * df.signum()
                    } else {
                        2.0 * df
                    };
                    grad_vout[row * ad + d] = dloss_ddraw * dsq / denom;
                }
            }
        }
    }

    grad_vout
}

pub fn run(cfg: &Config, env: &mut dyn Env) -> f32 {
    train(cfg, Envs::Single(env))
}

/// Batched FPO / FPO++ over `VecEnv` (supports persistent thread pool with `parallel_steps`).
pub fn run_vec(cfg: &Config, venv: &mut crate::vec_env::VecEnv, parallel_steps: bool) -> f32 {
    train(cfg, Envs::Batch(venv, parallel_steps))
}
/// One paired set of stochastic CFM targets, in sample-major then MC-major order.
#[derive(Clone, Copy)]
pub struct FpoSamples<'a> {
    pub observations: &'a [f32],
    pub actions: &'a [f32],
    pub times: &'a [f32],
    pub noise: &'a [f32],
    pub batch_size: usize,
}

/// Detached old losses, normalized advantages and GAE returns for one update.
#[derive(Clone, Copy)]
pub struct FpoBatch<'a> {
    pub samples: FpoSamples<'a>,
    pub old_losses: &'a [f32],
    pub advantages: &'a [f32],
    pub returns: &'a [f32],
}

/// Device-specific FPO computation. The driver owns all stochastic draws and environment state.
pub trait FpoBackend {
    type Mode: Copy + Into<FpoMode>;
    fn normalizer(&self) -> Option<&ObsNormalizer>;
    fn observe(&mut self, raw: &[f32], batch: usize, enabled: bool, out: &mut [f32]);
    fn input<'a>(&self, raw: &'a [f32]) -> std::borrow::Cow<'a, [f32]> {
        ObsNormalizer::apply(self.normalizer(), raw)
    }
    fn sample_from_noise(
        &self,
        observations: &[f32],
        noise: Vec<f32>,
        batch: usize,
        steps: usize,
    ) -> Vec<f32>;
    fn values(&self, observations: &[f32], batch: usize) -> Vec<f32>;
    /// Optional preparation of a frozen inference view for the next rollout.
    fn begin_rollout(&mut self) {}
    /// Default retains the reference call order and batch shapes.
    fn sample_and_values(
        &self,
        observations: &[f32],
        noise: Vec<f32>,
        batch: usize,
        steps: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let actions = self.sample_from_noise(observations, noise, batch, steps);
        let values = self.values(observations, batch);
        (actions, values)
    }
    /// Bootstrap only truncated transitions, using terminal observations, not resets.
    fn timeout_values(&self, timeouts: &[(usize, &[f32])], out: &mut [f32]) {
        for (i, last) in timeouts {
            out[*i] = self.values(last, 1)[0];
        }
    }
    /// Opt-in bound for deferred cached FPO++ loss evaluation, in transitions.
    /// The collector still generates time/noise at the original RNG call sites.
    fn deferred_cfm_batch_size(&self, _cfg: &FpoConfig<Self::Mode>) -> Option<usize> {
        None
    }
    fn cfm_losses(
        &self,
        cfg: &FpoConfig<Self::Mode>,
        samples: FpoSamples<'_>,
        frozen: bool,
    ) -> Vec<f32> {
        let obs = self.input(samples.observations);
        self.cfm_losses_prepared(
            cfg,
            FpoSamples {
                observations: &obs,
                ..samples
            },
            frozen,
        )
    }
    /// Cached rollout inputs already reflect the moments at action selection.
    fn cfm_losses_prepared(
        &self,
        cfg: &FpoConfig<Self::Mode>,
        samples: FpoSamples<'_>,
        frozen: bool,
    ) -> Vec<f32>;
    fn freeze_old(&mut self);
    /// Complete queued backend work before timing or evaluation boundaries.
    fn synchronize(&self) {}
    /// Optionally prepare immutable FPO++ inputs once for all update epochs.
    /// Return false to use the original host minibatch path.
    fn prepare_updates(
        &mut self,
        _cfg: &FpoConfig<Self::Mode>,
        _samples: FpoSamples<'_>,
        _old_losses: &[f32],
        _returns: &[f32],
    ) -> bool {
        false
    }
    /// Only called after successful prepare_updates. Indices preserve shuffle order.
    fn update_indexed(
        &mut self,
        _cfg: &FpoConfig<Self::Mode>,
        _indices: &[usize],
        _advantages: &[f32],
        _lr: f32,
    ) {
        panic!("indexed updates unsupported")
    }
    /// Release immutable rollout inputs before starting another rollout.
    fn finish_updates(&mut self) {}
    fn update(&mut self, cfg: &FpoConfig<Self::Mode>, batch: FpoBatch<'_>, lr: f32) {
        let obs = self.input(batch.samples.observations);
        let samples = FpoSamples {
            observations: &obs,
            ..batch.samples
        };
        self.update_prepared(cfg, FpoBatch { samples, ..batch }, lr);
    }
    fn update_prepared(&mut self, cfg: &FpoConfig<Self::Mode>, batch: FpoBatch<'_>, lr: f32);
}

pub struct NativeFpoBackend {
    pub velocity: VelocityNet,
    pub critic: Net,
    old_velocity: Option<VelocityNet>,
    optimizers: [crate::mlp::Adam; 2],
}
impl NativeFpoBackend {
    pub fn new(velocity: VelocityNet, critic: Net) -> Self {
        Self {
            velocity,
            critic,
            old_velocity: None,
            optimizers: Default::default(),
        }
    }
}
impl FpoBackend for NativeFpoBackend {
    type Mode = FpoMode;
    fn normalizer(&self) -> Option<&ObsNormalizer> {
        self.velocity.obs_norm.as_ref()
    }
    fn observe(&mut self, raw: &[f32], batch: usize, enabled: bool, out: &mut [f32]) {
        ObsNormalizer::observe(&mut self.velocity.obs_norm, enabled, raw, batch, out);
    }
    fn sample_from_noise(
        &self,
        observations: &[f32],
        noise: Vec<f32>,
        batch: usize,
        steps: usize,
    ) -> Vec<f32> {
        self.velocity
            .decode_from_noise(observations, batch, steps, noise)
    }
    fn values(&self, observations: &[f32], batch: usize) -> Vec<f32> {
        self.critic.forward_eval(&self.input(observations), batch)
    }
    fn cfm_losses_prepared(&self, cfg: &Config, samples: FpoSamples<'_>, frozen: bool) -> Vec<f32> {
        let vel = if frozen {
            self.old_velocity
                .as_ref()
                .expect("freeze old policy before evaluating")
        } else {
            &self.velocity
        };
        cfm_eval(
            vel,
            samples.actions,
            samples.observations,
            samples.times,
            samples.noise,
            samples.batch_size,
            cfg.num_mc,
            cfg.mode,
        )
        .0
    }
    fn freeze_old(&mut self) {
        self.old_velocity = Some(self.velocity.clone());
    }
    fn update_prepared(&mut self, cfg: &Config, batch: FpoBatch<'_>, lr_now: f32) {
        let FpoSamples {
            observations: obs_b,
            actions: act_b,
            times: t_b,
            noise: eps_b,
            batch_size: b,
        } = batch.samples;
        let FpoBatch {
            old_losses: old_l_b,
            advantages: adv_b,
            returns: ret_b,
            ..
        } = batch;
        let vel = &mut self.velocity;
        let critic = &mut self.critic;
        let m = cfg.num_mc;
        let ad = vel.act_dim;
        let (new_l_b, diff, vcache) = cfm_eval(vel, act_b, obs_b, t_b, eps_b, b, m, cfg.mode);
        let grad_vout = velocity_gradient(cfg, adv_b, old_l_b, &new_l_b, &diff, ad);
        vel.net.zero_grad();
        vel.net.backward_parameters(&vcache, b * m, &grad_vout);
        let (vals, ccache) = critic.forward(obs_b, b);
        let mut grad_v = vec![0.0f32; b];
        for k in 0..b {
            grad_v[k] = cfg.vf_coef * (vals[k] - ret_b[k]) / b as f32;
        }
        critic.zero_grad();
        critic.backward_parameters(&ccache, b, &grad_v);
        let norm = (vel.net.grad_norm_sq() + critic.grad_norm_sq()).sqrt();
        if cfg.max_grad_norm > 0.0 && norm > cfg.max_grad_norm {
            let sc = cfg.max_grad_norm / norm;
            vel.net.scale_grad(sc);
            critic.scale_grad(sc);
        }
        self.optimizers[0].step_net(&mut vel.net, lr_now);
        self.optimizers[1].step_net(critic, lr_now);
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FpoTrainingReport {
    pub transitions: usize,
    pub updates: usize,
    pub average_return: f32,
    pub training_seconds: f64,
}

/// Exact full-rollout budget for external backends; initialize from the same native weights.
pub fn run_with_backend<B: FpoBackend>(
    cfg: &FpoConfig<B::Mode>,
    env: &mut dyn Env,
    create: impl FnOnce(VelocityNet, Net) -> B,
    observe: impl FnMut(&B, usize, usize, f32),
) -> FpoTrainingReport {
    train_backend(cfg, Envs::Single(env), create, observe)
}

/// Vectorized counterpart; observer sees initial and completed-rollout model states.
pub fn run_vec_with_backend<B: FpoBackend>(
    cfg: &FpoConfig<B::Mode>,
    venv: &mut crate::vec_env::VecEnv,
    parallel_steps: bool,
    create: impl FnOnce(VelocityNet, Net) -> B,
    observe: impl FnMut(&B, usize, usize, f32),
) -> FpoTrainingReport {
    train_backend(cfg, Envs::Batch(venv, parallel_steps), create, observe)
}

fn train(cfg: &Config, envs: Envs<'_>) -> f32 {
    train_backend(cfg, envs, NativeFpoBackend::new, |_, _, _, _| {}).average_return
}

fn train_backend<B: FpoBackend>(
    cfg: &FpoConfig<B::Mode>,
    envs: Envs<'_>,
    create: impl FnOnce(VelocityNet, Net) -> B,
    mut observe: impl FnMut(&B, usize, usize, f32),
) -> FpoTrainingReport {
    let (od, ad, n_envs) = envs.shape();
    let steps_per_env = cfg.rollout_steps;
    let batch = steps_per_env
        .checked_mul(n_envs)
        .expect("FPO rollout size overflow");
    let total_iters = crate::collector::complete_batches(cfg.total_steps, batch);
    assert!(cfg.minibatch > 0 && cfg.epochs > 0);
    let bound = envs.bounds();
    let mode = cfg.mode.into();
    let suffix = if envs.single() { "" } else { "(vec)" };
    let mut rng = Rng::new(cfg.seed);

    let vel = VelocityNet::new(&mut rng, od, ad, cfg.hidden_dim);
    let critic = Net::new(&mut rng, &[od, 64, 64, 1]);
    let mut backend = create(vel, critic);

    let m = cfg.num_mc;
    assert!(
        m > 0
            && cfg.integration_steps > 0
            && cfg.epochs > 0
            && cfg.minibatch > 0
            && cfg.hidden_dim > 0
            && (0.0..=1.0).contains(&cfg.gamma)
            && cfg.lr.is_finite()
            && cfg.lr > 0.0
            && cfg.clip.is_finite()
            && cfg.clip > 0.0
            && match mode {
                FpoMode::Standard(p) => p.min_t >= 0. && p.max_t <= 1. && p.min_t < p.max_t,
                FpoMode::PlusPlus(p) =>
                    p.group_size > 0
                        && m.is_multiple_of(p.group_size)
                        && p.t_beta.is_finite()
                        && p.t_beta > 0.,
            },
        "invalid FPO configuration"
    );

    let mut rollout = Collector::start(envs, &mut rng);
    let mut obs = vec![0.; n_envs * od];
    backend.observe(rollout.obs().actor, n_envs, cfg.norm_obs, &mut obs);
    let mut final_val = vec![0.; n_envs];
    let mut storage = RolloutCore::new(
        RolloutShape::new(steps_per_env, n_envs, od, ad).unwrap(),
        None,
    );
    let mut updates = 0usize;
    backend.synchronize();
    let start = Instant::now();
    let mut observer_time = std::time::Duration::ZERO;
    let t = Instant::now();
    observe(&backend, 0, 0, 0.);
    observer_time += t.elapsed();

    let samples = if matches!(mode, FpoMode::PlusPlus(_)) {
        batch.checked_mul(m).expect("FPO sample overflow")
    } else {
        0
    };
    let mut extra = FpoRolloutExtra {
        t: vec![0.; samples],
        eps: vec![0.; samples.checked_mul(ad).expect("FPO noise overflow")],
        cfm_old: vec![0.; samples],
    };

    let deferred_cfm = if matches!(mode, FpoMode::PlusPlus(_)) {
        backend.deferred_cfm_batch_size(cfg)
    } else {
        None
    };
    assert!(deferred_cfm.is_none_or(|n| n > 0));
    for iter in 0..total_iters {
        backend.begin_rollout();
        for step in 0..steps_per_env {
            let base = step * n_envs;
            let noise = (0..n_envs * ad).map(|_| rng.normal()).collect();
            let (flow_acts, vals) = backend.sample_and_values(
                rollout.obs().actor,
                noise,
                n_envs,
                cfg.integration_steps,
            );

            if let FpoMode::PlusPlus(p) = mode {
                let t_base = base * m;
                let eps_base = base * m * ad;
                for i in 0..n_envs * m {
                    extra.t[t_base + i] = sample_t_beta(p.t_beta, &mut rng);
                    for d in 0..ad {
                        extra.eps[eps_base + i * ad + d] = rng.normal();
                    }
                }
                if deferred_cfm.is_none() {
                    let old_l = backend.cfm_losses_prepared(
                        cfg,
                        FpoSamples {
                            observations: &obs,
                            actions: &flow_acts,
                            times: &extra.t[t_base..t_base + n_envs * m],
                            noise: &extra.eps[eps_base..eps_base + n_envs * m * ad],
                            batch_size: n_envs,
                        },
                        false,
                    );
                    extra.cfm_old[t_base..t_base + n_envs * m].copy_from_slice(&old_l);
                }
            }

            let mut env_acts = flow_acts.clone();
            crate::env::scale_to_env(&mut env_acts, &bound);
            let transition = rollout.step(ActionBatch::Continuous(&env_acts), &mut rng);
            let timeouts: Vec<_> = transition
                .final_obs
                .iter()
                .enumerate()
                .filter(|(i, _)| transition.truncated[*i] && !transition.terminated[*i])
                .map(|(i, last)| (i, last.as_deref().unwrap()))
                .collect();
            final_val.fill(0.);
            backend.timeout_values(&timeouts, &mut final_val);
            storage
                .write_step(
                    step,
                    crate::env::ObsBatch {
                        actor: &obs,
                        critic: None,
                        batch_size: n_envs,
                    },
                    &flow_acts,
                    transition.rewards,
                    transition.terminated,
                    transition.truncated,
                    &final_val,
                    &vals,
                )
                .unwrap();
            backend.observe(transition.obs.actor, n_envs, cfg.norm_obs, &mut obs);
        }
        if let Some(chunk) = deferred_cfm {
            for first in (0..batch).step_by(chunk) {
                let end = first.saturating_add(chunk).min(batch);
                let old = backend.cfm_losses_prepared(
                    cfg,
                    FpoSamples {
                        observations: &storage.obs[first * od..end * od],
                        actions: &storage.act[first * ad..end * ad],
                        times: &extra.t[first * m..end * m],
                        noise: &extra.eps[first * m * ad..end * m * ad],
                        batch_size: end - first,
                    },
                    false,
                );
                extra.cfm_old[first * m..end * m].copy_from_slice(&old);
            }
        }
        storage
            .compute_gae(
                &backend.values(rollout.obs().actor, n_envs),
                cfg.gamma,
                cfg.gae_lambda,
            )
            .unwrap();
        if matches!(mode, FpoMode::Standard(_)) {
            backend.freeze_old();
        }
        let resident = matches!(mode, FpoMode::PlusPlus(_))
            && backend.prepare_updates(
                cfg,
                FpoSamples {
                    observations: &storage.obs,
                    actions: &storage.act,
                    times: &extra.t,
                    noise: &extra.eps,
                    batch_size: batch,
                },
                &extra.cfm_old,
                &storage.ret,
            );
        let lr_now = cfg.lr * (1.0 - iter as f32 / total_iters as f32);
        let mut order: Vec<usize> = (0..batch).collect();

        for _epoch in 0..cfg.epochs {
            shuffle(&mut order, &mut rng);
            let mut start_idx = 0usize;
            while start_idx != batch {
                let end = (start_idx + cfg.minibatch).min(batch);
                let mb = &order[start_idx..end];
                let b = mb.len();
                if resident {
                    let raw_adv_b: Vec<f32> = mb.iter().map(|&idx| storage.adv[idx]).collect();
                    let mean_a: f32 = raw_adv_b.iter().sum::<f32>() / b as f32;
                    let var_a: f32 = raw_adv_b
                        .iter()
                        .map(|a| (a - mean_a) * (a - mean_a))
                        .sum::<f32>()
                        / b as f32;
                    let std_a = var_a.sqrt() + 1e-8;
                    let adv_b: Vec<f32> = raw_adv_b.iter().map(|a| (a - mean_a) / std_a).collect();
                    backend.update_indexed(cfg, mb, &adv_b, lr_now);
                    updates += 1;
                    start_idx = end;
                    continue;
                }
                let mut obs_b = vec![0.0f32; b * od];
                let mut act_b = vec![0.0f32; b * ad];
                let mut raw_adv_b = vec![0.0f32; b];
                let mut ret_b = vec![0.0f32; b];
                let mut t_b = vec![0.0f32; b * m];
                let mut eps_b = vec![0.0f32; b * m * ad];
                let mut old_l_b = vec![0.0f32; b * m];

                for (k, &idx) in mb.iter().enumerate() {
                    obs_b[k * od..(k + 1) * od]
                        .copy_from_slice(&storage.obs[idx * od..(idx + 1) * od]);
                    act_b[k * ad..(k + 1) * ad]
                        .copy_from_slice(&storage.act[idx * ad..(idx + 1) * ad]);
                    raw_adv_b[k] = storage.adv[idx];
                    ret_b[k] = storage.ret[idx];
                    match mode {
                        FpoMode::PlusPlus(_) => {
                            t_b[k * m..(k + 1) * m]
                                .copy_from_slice(&extra.t[idx * m..(idx + 1) * m]);
                            eps_b[k * m * ad..(k + 1) * m * ad]
                                .copy_from_slice(&extra.eps[idx * m * ad..(idx + 1) * m * ad]);
                            old_l_b[k * m..(k + 1) * m]
                                .copy_from_slice(&extra.cfm_old[idx * m..(idx + 1) * m]);
                        }
                        FpoMode::Standard(p) => {
                            for j in 0..m {
                                t_b[k * m + j] = rng.uniform(p.min_t, p.max_t);
                                for d in 0..ad {
                                    eps_b[(k * m + j) * ad + d] = rng.normal();
                                }
                            }
                        }
                    }
                }

                let mean_a: f32 = raw_adv_b.iter().sum::<f32>() / b as f32;
                let var_a: f32 = raw_adv_b
                    .iter()
                    .map(|a| (a - mean_a) * (a - mean_a))
                    .sum::<f32>()
                    / b as f32;
                let std_a = var_a.sqrt() + 1e-8;
                let adv_b: Vec<f32> = raw_adv_b.iter().map(|a| (a - mean_a) / std_a).collect();

                let samples = FpoSamples {
                    observations: &obs_b,
                    actions: &act_b,
                    times: &t_b,
                    noise: &eps_b,
                    batch_size: b,
                };
                if matches!(mode, FpoMode::Standard(_)) {
                    old_l_b = backend.cfm_losses_prepared(cfg, samples, true);
                }
                backend.update_prepared(
                    cfg,
                    FpoBatch {
                        samples,
                        old_losses: &old_l_b,
                        advantages: &adv_b,
                        returns: &ret_b,
                    },
                    lr_now,
                );
                updates += 1;
                start_idx = end;
            }
        }

        if resident {
            backend.finish_updates();
        }
        backend.synchronize();
        let t = Instant::now();
        observe(&backend, (iter + 1) * batch, updates, rollout.average());
        observer_time += t.elapsed();
        if iter % 5 == 4 || iter + 1 == total_iters {
            let avg = rollout.average();
            let tag = if matches!(mode, FpoMode::PlusPlus(_)) {
                "fpo++"
            } else {
                "fpo"
            };
            println!(
                "{}{suffix} iter {}/{} steps {} ep_return {:.1} elapsed {:.1}s",
                tag,
                iter + 1,
                total_iters,
                (iter + 1) * batch,
                avg,
                start.elapsed().saturating_sub(observer_time).as_secs_f64()
            );
        }
    }
    FpoTrainingReport {
        transitions: total_iters * batch,
        updates,
        average_return: rollout.average(),
        training_seconds: start.elapsed().saturating_sub(observer_time).as_secs_f64(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::Pendulum;

    #[test]
    fn fpo_uses_policy_moments_for_raw_inputs() {
        let mut rng = Rng::new(12);
        let mut velocity = VelocityNet::new(&mut rng, 2, 1, 8);
        velocity.net.layers.last_mut().unwrap().w.fill(0.2);
        let mut backend = NativeFpoBackend::new(velocity, Net::new(&mut rng, &[2, 8, 1]));
        let raw = [4., 7., 8., 6.];
        let mut obs = [0.; 4];
        backend.observe(&raw, 2, true, &mut obs);
        assert_ne!(obs, raw);
        let (act, val) = backend.sample_and_values(&raw, vec![0.; 2], 2, 2);
        assert_eq!(val, backend.critic.forward_eval(&obs, 2));
        assert_eq!(
            act,
            backend.velocity.decode_prepared(&obs, 2, 2, vec![0.; 2])
        );
        let mut finals = [0.; 2];
        backend.timeout_values(&[(1, &raw[2..])], &mut finals);
        assert!((finals[1] - val[1]).abs() < 1e-6);
    }

    #[test]
    fn training_clock_matches_direct_formula_for_distinct_times() {
        let flow = VelocityNet::new(&mut Rng::new(11), 1, 1, 8);
        let times = [0., 0.125, 0.63, 1.];
        let input = flow.build_input(&[0.; 4], &times, &[0.; 4], 4);
        for (row, t) in input.as_chunks::<{ TIME_DIM + 2 }>().0.iter().zip(times) {
            for i in 0..TIME_DIM / 2 {
                let freq = ((2 * i) as f32 * -(10_000.0f32.ln()) / TIME_DIM as f32).exp();
                let arg = t * freq * 2.0 * std::f32::consts::PI;
                assert_eq!(row[1 + i], arg.sin());
                assert_eq!(row[1 + TIME_DIM / 2 + i], arg.cos());
            }
        }
    }

    #[test]
    fn batched_euler_matches_per_row_time_features() {
        let mut rng = Rng::new(11);
        let flow = VelocityNet::new(&mut rng, 3, 2, 32);
        let state: Vec<_> = (0..51).map(|_| rng.normal()).collect();
        let noise: Vec<_> = (0..34).map(|_| rng.normal()).collect();
        for steps in [1, 7, 16] {
            let dt = 1. / steps as f32;
            let mut expected = noise.clone();
            for i in 0..steps {
                let input = flow.build_input(&expected, &[i as f32 * dt; 17], &state, 17);
                for (x, v) in expected.iter_mut().zip(flow.net.forward_eval(&input, 17)) {
                    *x += v * dt;
                }
            }
            assert_eq!(
                flow.decode_from_noise(&state, 17, steps, noise.clone()),
                expected
            );
        }
    }

    #[test]
    fn ratio_reduction_and_clamps_match_surrogate() {
        let mut cfg = Config::for_env(FpoMode::Standard(Default::default()), true);
        cfg.num_mc = 2;
        let gradient =
            |cfg: &Config| velocity_gradient(cfg, &[1.], &[1., 0.], &[0., 1.], &[1., 1.], 1);
        // Opposite loss changes cancel before exponentiation for FPO.
        assert_eq!(gradient(&cfg), [1., 1.]);
        cfg.mode = FpoMode::default();
        cfg.surrogate = Surrogate::Aspo;
        // In FPO++ the high ratio clips independently.
        assert_eq!(gradient(&cfg), [0., (-1f32).exp()]);
        assert_eq!(loss_gradient(&cfg, 11., 0., 20., -1.), 0.);
        assert_eq!(loss_gradient(&cfg, 1., 2., 1., -1.), 0.);
        assert_eq!(loss_gradient(&cfg, 1., 1., 20., -1.), -1.);
    }

    #[test]
    fn raw_samples_preserve_tail_before_environment_clipping() {
        let net = VelocityNet::new(&mut Rng::new(1), 1, 1, 8);
        let raw = net.sample_raw(&[0.; 64], 64, 2, &mut Rng::new(1));
        let actions = net.euler_sample_batch(&[0.; 64], 64, 2, &mut Rng::new(1));
        assert!(raw.iter().any(|a| a.abs() > 1.));
        assert!(raw.iter().zip(actions).all(|(a, b)| a.clamp(-1., 1.) == b));
    }

    #[test]
    fn fpo_and_fpo_pp_pendulum_smoke() {
        let mut env = Pendulum::new(200);
        let mut cfg = Config {
            total_steps: 512,
            rollout_steps: 256,
            epochs: 2,
            minibatch: 64,
            num_mc: 4,
            hidden_dim: 32,
            integration_steps: 4,
            mode: FpoMode::Standard(Default::default()),
            ..Default::default()
        };

        let r1 = run(&cfg, &mut env);
        assert!(r1.is_finite());

        cfg.mode = FpoMode::default();
        let r2 = run(&cfg, &mut env);
        assert!(r2.is_finite());
    }
}

#[cfg(test)]
mod shared_driver_tests {
    use super::*;
    use crate::env::Pendulum;

    #[test]
    fn external_driver_matches_legacy_and_counts_partial_minibatches() {
        let cfg = Config {
            total_steps: 256,
            rollout_steps: 128,
            minibatch: 48,
            epochs: 2,
            hidden_dim: 16,
            integration_steps: 3,
            num_mc: 4,
            mode: FpoMode::PlusPlus(FpoPpParams {
                group_size: 2,
                ..Default::default()
            }),
            ..Config::default()
        };
        let mut observations = Vec::new();
        let report = run_with_backend(
            &cfg,
            &mut Pendulum::new(100),
            NativeFpoBackend::new,
            |_, steps, updates, avg| {
                observations.push((steps, updates));
                assert!(avg.is_finite());
            },
        );
        let legacy = run(&cfg, &mut Pendulum::new(100));
        assert_eq!(legacy.to_bits(), report.average_return.to_bits());
        assert_eq!(observations, [(0, 0), (128, 6), (256, 12)]);
        assert_eq!(report.transitions, 256);
        assert_eq!(report.updates, 12);
    }

    #[test]
    fn rejects_partial_rollouts() {
        for total_steps in [100, 1000] {
            let cfg = Config {
                total_steps,
                rollout_steps: 128,
                ..Default::default()
            };
            assert!(std::panic::catch_unwind(|| run(&cfg, &mut Pendulum::new(100))).is_err());
        }
    }

    #[test]
    #[should_panic(expected = "total_steps")]
    fn external_driver_rejects_truncated_budget() {
        let cfg = Config {
            total_steps: 129,
            rollout_steps: 128,
            hidden_dim: 8,
            ..Config::default()
        };
        run_with_backend(
            &cfg,
            &mut Pendulum::new(100),
            NativeFpoBackend::new,
            |_, _, _, _| {},
        );
    }
}
