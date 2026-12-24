//! PolicyBackend trait: decouples PPO rollout/GAE orchestration from the
//! neural network + optimizer backend. `StdBackend` wraps the hand-written
//! `ActorCritic` MLP; future GPU backends (Burn, candle, wgpu) implement this
//! same trait as a drop-in replacement.

use crate::env::{ObsBatch, ObsMut, ObsNormalizer, Rng};
use crate::mlp::ActorCritic;
use std::borrow::Cow;
use std::io;
use std::path::Path;

/// Leave headroom for squared gradients and Adam moments in f32.
pub const MAX_LOG_RATIO: f32 = 20.;

/// Return the surrogate loss, its log-probability derivative and approximate KL.
pub(crate) fn ppo_surrogate(log_ratio: f32, adv: f32, clip: f32) -> (f32, f32, f32) {
    let delta = log_ratio.clamp(f32::NEG_INFINITY, MAX_LOG_RATIO);
    let ratio = delta.exp();
    let raw = ratio * adv;
    let clipped = ratio.clamp(1. - clip, 1. + clip) * adv;
    let grad = if log_ratio > MAX_LOG_RATIO || raw > clipped {
        0.
    } else {
        -raw
    };
    (-raw.min(clipped), grad, (ratio - 1.) - delta)
}

#[derive(Clone, Copy)]
pub struct PpoBatch<'a> {
    pub batch_size: usize,
    pub obs: &'a [f32],
    pub critic_obs: &'a [f32],
    pub act: &'a [f32],
    pub old_logp: &'a [f32],
    pub old_val: &'a [f32],
    pub adv: &'a [f32],
    pub ret: &'a [f32],
}

#[derive(Clone, Copy)]
pub struct PpoHyperparams {
    pub epochs: usize,
    pub minibatch: usize,
    pub clip: f32,
    pub clip_vloss: bool,
    pub target_kl: Option<f32>,
    pub desired_kl: Option<f32>,
}
impl Default for PpoHyperparams {
    fn default() -> Self {
        Self {
            epochs: 10,
            minibatch: 64,
            clip: 0.2,
            clip_vloss: false,
            target_kl: Some(0.02),
            desired_kl: None,
        }
    }
}
#[derive(Clone, Copy, Default)]
/// A2C uses a single full-rollout update at constant learning rate.
pub struct A2cHyperparams;
#[derive(Clone, Copy)]
pub enum OnPolicyUpdate {
    Ppo(PpoHyperparams),
    A2c(A2cHyperparams),
}
impl From<PpoHyperparams> for OnPolicyUpdate {
    fn from(p: PpoHyperparams) -> Self {
        Self::Ppo(p)
    }
}
impl From<A2cHyperparams> for OnPolicyUpdate {
    fn from(p: A2cHyperparams) -> Self {
        Self::A2c(p)
    }
}
impl OnPolicyUpdate {
    pub fn value_clip(self) -> Option<f32> {
        match self {
            Self::Ppo(p) if p.clip_vloss => Some(p.clip),
            _ => None,
        }
    }
}
#[derive(Clone, Copy)]
pub struct UpdateParams {
    pub update: OnPolicyUpdate,
    pub lr: f32,
    pub vf_coef: f32,
    pub ent_coef: f32,
    pub max_grad_norm: f32,
}

#[derive(Clone, Copy, Default)]
pub struct UpdateStats {
    pub pg_loss: f32,
    pub vf_loss: f32,
    pub entropy: f32,
    pub approx_kl: f32,
}

/// Pre-step L2 norms, actor objective and weighted critic objective.
/// For FPO++ the ratio is a CFM surrogate, not an action likelihood.
#[derive(Debug, Clone, Copy)]
pub struct UpdateHealth {
    pub actor: f32,
    pub critic: f32,
    pub actor_grad: f32,
    pub critic_grad: f32,
    pub actor_norm: f32,
    pub critic_norm: f32,
    pub outside_clip: f32,
    pub entropy: Option<f32>,
    pub kl: Option<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HealthMode {
    Enabled,
    Disabled,
}
#[derive(Default, Debug, PartialEq)]
pub struct ActBatchOut {
    pub actions: Vec<f32>,
    pub logp: Vec<f32>,
    pub values: Vec<f32>,
}
impl ActBatchOut {
    pub fn sample(backend: &mut impl PolicyBackend, rng: &mut Rng, obs: ObsBatch<'_>) -> Self {
        let mut out = Self::default();
        backend.act_batch(rng, obs, &mut out);
        out
    }
}
pub trait PolicyBackend {
    fn obs_dim(&self) -> usize;
    fn critic_obs_dim(&self) -> usize {
        self.obs_dim()
    }
    fn act_dim(&self) -> usize;
    fn act_bound(&self) -> &[f32];
    fn sync_policy_for_rollout(&mut self) {}
    fn health_mode(&self) -> HealthMode {
        HealthMode::Enabled
    }
    fn act_batch(&mut self, rng: &mut Rng, obs: ObsBatch<'_>, out: &mut ActBatchOut);
    fn value(&self, obs: &[f32]) -> f32;
    fn value_batch(&self, obs: &[f32], batch: usize) -> Vec<f32>;
    /// Raw external batches use the current moments. Rollouts retain their collection-time inputs.
    fn ppo_update(&mut self, batch: &PpoBatch<'_>, params: &UpdateParams) -> Option<UpdateStats> {
        let (obs, critic_obs) = self.inputs(batch.obs, batch.critic_obs);
        self.ppo_update_prepared(
            &PpoBatch {
                obs: &obs,
                critic_obs: &critic_obs,
                ..*batch
            },
            params,
        )
    }
    fn ppo_update_prepared(
        &mut self,
        batch: &PpoBatch<'_>,
        params: &UpdateParams,
    ) -> Option<UpdateStats>;
    fn inputs<'a>(&self, actor: &'a [f32], critic: &'a [f32]) -> (Cow<'a, [f32]>, Cow<'a, [f32]>) {
        (actor.into(), critic.into())
    }
    fn log_std_mean(&self) -> f32;
    fn observe(&mut self, raw: ObsBatch<'_>, enabled: bool, out: ObsMut<'_>) {
        assert!(
            !enabled,
            "backend does not support observation normalization"
        );
        out.actor.copy_from_slice(raw.actor);
        if let Some(co) = raw.critic {
            out.critic.unwrap().copy_from_slice(co);
        }
    }
    fn save_checkpoint(&mut self, path: &Path) -> io::Result<()>;
    fn load_checkpoint(&mut self, path: &Path) -> io::Result<()>;
}

// Lazily allocated once, then reused for all compatible PPO minibatches.
#[cfg(feature = "ppo-scratch")]
struct PpoScratch {
    actor: crate::mlp::NetScratch,
    critic: crate::mlp::NetScratch,
    grad_raw: Vec<f32>,
    grad_v: Vec<f32>,
}

#[cfg(feature = "ppo-scratch")]
impl PpoScratch {
    fn new(net: &ActorCritic, batch: usize) -> Self {
        Self {
            actor: crate::mlp::NetScratch::new(&net.actor, batch),
            critic: crate::mlp::NetScratch::new(&net.critic, batch),
            grad_raw: vec![0.; batch * net.act_bound.len()],
            grad_v: vec![0.; batch],
        }
    }

    fn fits(&self, net: &ActorCritic, batch: usize) -> bool {
        fn net_fits(sc: &crate::mlp::NetScratch, net: &crate::mlp::Net, batch: usize) -> bool {
            sc.pre.len() == net.layers.len()
                && sc.post.len() == net.layers.len()
                && sc.ln_xhat.len() == net.layer_norms.len()
                && sc.ln_inv_std.len() == net.layer_norms.len()
                && net.layers.iter().enumerate().all(|(i, l)| {
                    let n = batch * l.out_dim;
                    let delta = batch * l.in_dim.max(l.out_dim);
                    sc.pre[i].len() >= n
                        && sc.post[i].len() >= n
                        && sc.delta_a.len() >= delta
                        && sc.delta_b.len() >= delta
                })
                && net.layer_norms.iter().enumerate().all(|(i, ln)| {
                    sc.ln_xhat[i].len() >= batch * ln.dim && sc.ln_inv_std[i].len() >= batch
                })
        }
        self.grad_raw.len() >= batch * net.act_bound.len()
            && self.grad_v.len() >= batch
            && net_fits(&self.actor, &net.actor, batch)
            && net_fits(&self.critic, &net.critic, batch)
    }
}

pub struct StdBackend {
    pub net: ActorCritic,
    pub optimizer: crate::mlp::Adam,
    #[cfg(feature = "ppo-scratch")]
    ppo_scratch: Option<PpoScratch>,
}

impl StdBackend {
    pub fn read_checkpoint(&self, path: &Path) -> io::Result<Self> {
        let od = self.obs_dim();
        let cod = self.critic_obs_dim();
        let ad = self.act_dim();
        let (loaded, t) = crate::checkpoint::load(path)?;
        if loaded.actor.layers[0].in_dim != od {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "checkpoint obs dim mismatch",
            ));
        }
        if loaded.critic.layers[0].in_dim != cod {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "checkpoint critic obs dim mismatch",
            ));
        }
        if loaded.actor.layers.last().unwrap().out_dim != ad {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "checkpoint act dim mismatch",
            ));
        }
        let mut backend = Self::from_net(loaded);
        backend.optimizer = t;
        Ok(backend)
    }
    pub fn new(rng: &mut Rng, obs_dim: usize, act_dim: usize, act_bound: Vec<f32>) -> Self {
        Self::from_net(ActorCritic::new(rng, obs_dim, act_dim, act_bound))
    }

    pub fn new_orthogonal(
        rng: &mut Rng,
        obs_dim: usize,
        act_dim: usize,
        act_bound: Vec<f32>,
    ) -> Self {
        Self::from_net(ActorCritic::new_orthogonal(
            rng, obs_dim, act_dim, act_bound,
        ))
    }

    pub fn new_asymmetric(
        rng: &mut Rng,
        obs_dim: usize,
        critic_obs_dim: usize,
        act_dim: usize,
        act_bound: Vec<f32>,
        ortho_init: bool,
    ) -> Self {
        Self::from_net(ActorCritic::new_asymmetric(
            rng,
            obs_dim,
            critic_obs_dim,
            act_dim,
            act_bound,
            ortho_init,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_arch(
        rng: &mut Rng,
        obs_dim: usize,
        critic_obs_dim: usize,
        act_dim: usize,
        act_bound: Vec<f32>,
        actor_hidden: &[usize],
        critic_hidden: &[usize],
        act: crate::mlp::Activation,
        ortho_init: bool,
        layer_norm: bool,
    ) -> Self {
        Self::from_net(ActorCritic::new_with_arch(
            rng,
            obs_dim,
            critic_obs_dim,
            act_dim,
            act_bound,
            actor_hidden,
            critic_hidden,
            act,
            ortho_init,
            layer_norm,
        ))
    }

    fn from_net(net: ActorCritic) -> Self {
        StdBackend {
            net,
            optimizer: Default::default(),
            #[cfg(feature = "ppo-scratch")]
            ppo_scratch: None,
        }
    }
}

impl PolicyBackend for StdBackend {
    fn obs_dim(&self) -> usize {
        self.net.actor.layers[0].in_dim
    }

    fn critic_obs_dim(&self) -> usize {
        self.net.critic.layers[0].in_dim
    }

    fn act_dim(&self) -> usize {
        self.net.act_bound.len()
    }

    fn act_bound(&self) -> &[f32] {
        &self.net.act_bound
    }

    fn act_batch(&mut self, rng: &mut Rng, obs: ObsBatch<'_>, out: &mut ActBatchOut) {
        (out.actions, out.logp, out.values) = self.net.act_batch_asymmetric(
            rng,
            obs.actor,
            obs.critic.unwrap_or(obs.actor),
            obs.batch_size,
        );
    }
    fn value(&self, obs: &[f32]) -> f32 {
        self.net.value_only(obs)
    }

    fn value_batch(&self, obs: &[f32], batch: usize) -> Vec<f32> {
        self.net
            .critic
            .forward_eval(&self.net.critic_input(obs), batch)
    }
    fn ppo_update_prepared(
        &mut self,
        batch: &PpoBatch<'_>,
        params: &UpdateParams,
    ) -> Option<UpdateStats> {
        let b = batch.batch_size;
        let ad = self.act_dim();
        // `clip_adam_zero` zeroes gradients at the end of every update; keep initial state clean.

        let stds = self.net.std_devs();
        let log_stds = self.net.log_std.clone();
        #[cfg(feature = "ppo-scratch")]
        if !self
            .ppo_scratch
            .as_ref()
            .is_some_and(|sc| sc.fits(&self.net, b))
        {
            self.ppo_scratch = Some(PpoScratch::new(&self.net, b));
        }
        #[cfg(feature = "ppo-scratch")]
        let scratch = self.ppo_scratch.as_mut().unwrap();
        #[cfg(feature = "ppo-scratch")]
        let raw = self
            .net
            .actor
            .forward_with_scratch(batch.obs, b, &mut scratch.actor);
        #[cfg(feature = "ppo-scratch")]
        let grad_raw = &mut scratch.grad_raw[..b * ad];
        #[cfg(not(feature = "ppo-scratch"))]
        let (raw, acts) = self.net.actor.forward(batch.obs, b);
        #[cfg(not(feature = "ppo-scratch"))]
        let mut grad_raw = vec![0.0f32; b * ad];
        let mut grad_log_std = vec![0.0f32; ad];
        let mut pg_loss_sum = 0.0f32;
        let mut approx_kl_sum = 0.0f32;
        let half_ln_2pi = 0.918_938_5_f32;
        let half_ln_2pie = 0.5 * (2.0 * std::f32::consts::PI * std::f32::consts::E).ln();
        let entropy: f32 = log_stds.iter().map(|&ls| half_ln_2pie + ls).sum();

        for k in 0..b {
            let mut new_logp = 0.0f32;
            let means = &raw[k * ad..(k + 1) * ad];
            for (d, &mean) in means.iter().enumerate() {
                let idx = k * ad + d;
                let z = (batch.act[idx] - mean) / stds[d];
                new_logp += -0.5 * z * z - log_stds[d] - half_ln_2pi;
            }
            let log_ratio = new_logp - batch.old_logp[k];
            let dlogp = match params.update {
                OnPolicyUpdate::A2c(_) => {
                    pg_loss_sum -= new_logp * batch.adv[k];
                    let delta = log_ratio.clamp(f32::NEG_INFINITY, MAX_LOG_RATIO);
                    approx_kl_sum += delta.exp() - 1. - delta;
                    -batch.adv[k] / b as f32
                }
                OnPolicyUpdate::Ppo(p) => {
                    let (loss, grad, kl) = ppo_surrogate(log_ratio, batch.adv[k], p.clip);
                    approx_kl_sum += kl;
                    pg_loss_sum += loss;
                    grad / b as f32
                }
            };
            for (d, &m) in means.iter().enumerate() {
                let idx = k * ad + d;
                let std = stds[d];
                let z = (batch.act[idx] - m) / std;
                grad_log_std[d] += dlogp * (z * z - 1.0);
                let dmean = dlogp * (batch.act[idx] - m) / (std * std);
                grad_raw[idx] = dmean;
            }
        }
        // Entropy bonus: minimize -ent_coef * entropy; d(entropy)/d(log_std[d]) = 1.
        for (d, &g) in grad_log_std.iter().enumerate() {
            self.net.add_log_std_grad(d, g - params.ent_coef);
        }
        #[cfg(not(feature = "ppo-scratch"))]
        self.net.actor.backward_parameters(&acts, b, &grad_raw);
        #[cfg(feature = "ppo-scratch")]
        self.net
            .actor
            .backward_with_scratch(batch.obs, b, grad_raw, &mut scratch.actor);

        #[cfg(not(feature = "ppo-scratch"))]
        let (vals, vacts) = self.net.critic.forward(batch.critic_obs, b);
        #[cfg(not(feature = "ppo-scratch"))]
        let mut grad_v = vec![0.0f32; b];
        #[cfg(feature = "ppo-scratch")]
        let vals = self
            .net
            .critic
            .forward_with_scratch(batch.critic_obs, b, &mut scratch.critic);
        #[cfg(feature = "ppo-scratch")]
        let grad_v = &mut scratch.grad_v[..b];
        let mut vf_loss_sum = 0.0f32;
        for k in 0..b {
            let e = vals[k] - batch.ret[k];
            let dval = if let Some(clip) = params.update.value_clip() {
                let vc = batch.old_val[k] + (vals[k] - batch.old_val[k]).clamp(-clip, clip);
                let ec = vc - batch.ret[k];
                vf_loss_sum += 0.5 * (e * e).max(ec * ec);
                if ec * ec > e * e {
                    if (vals[k] - batch.old_val[k]).abs() > clip {
                        0.0
                    } else {
                        ec
                    }
                } else {
                    e
                }
            } else {
                vf_loss_sum += 0.5 * e * e;
                e
            };
            grad_v[k] = params.vf_coef * dval / b as f32;
        }
        #[cfg(not(feature = "ppo-scratch"))]
        self.net.critic.backward_parameters(&vacts, b, &grad_v);
        #[cfg(feature = "ppo-scratch")]
        self.net
            .critic
            .backward_with_scratch(batch.critic_obs, b, grad_v, &mut scratch.critic);

        self.optimizer
            .step_policy(&mut self.net, params.lr, params.max_grad_norm);

        Some(UpdateStats {
            pg_loss: pg_loss_sum / b as f32,
            vf_loss: vf_loss_sum / b as f32,
            entropy,
            approx_kl: approx_kl_sum / b as f32,
        })
    }

    fn log_std_mean(&self) -> f32 {
        self.net.log_std_mean()
    }

    fn inputs<'a>(&self, actor: &'a [f32], critic: &'a [f32]) -> (Cow<'a, [f32]>, Cow<'a, [f32]>) {
        (self.net.actor_input(actor), self.net.critic_input(critic))
    }
    fn observe(&mut self, raw: ObsBatch<'_>, enabled: bool, out: ObsMut<'_>) {
        let normalize = enabled || self.net.obs_norm.is_some();
        assert!(
            raw.critic.is_some() || self.net.critic_obs_norm.is_none(),
            "privileged checkpoint requires critic observations"
        );
        ObsNormalizer::observe(
            &mut self.net.obs_norm,
            normalize,
            raw.actor,
            raw.batch_size,
            out.actor,
        );
        if let Some(co) = raw.critic {
            ObsNormalizer::observe(
                &mut self.net.critic_obs_norm,
                normalize,
                co,
                raw.batch_size,
                out.critic.unwrap(),
            );
        }
    }
    fn save_checkpoint(&mut self, path: &Path) -> io::Result<()> {
        crate::checkpoint::save(&self.net, &self.optimizer, path)
    }

    fn load_checkpoint(&mut self, path: &Path) -> io::Result<()> {
        *self = self.read_checkpoint(path)?;
        Ok(())
    }
}

#[cfg(all(test, feature = "ppo-scratch"))]
mod ppo_scratch_tests {
    use super::*;

    #[test]
    fn scratch_reuses_buffers_and_grows_for_larger_minibatches() {
        let mut rng = Rng::new(71);
        let mut backend = StdBackend::new(&mut rng, 17, 6, vec![1.; 6]);
        let params = UpdateParams {
            update: OnPolicyUpdate::Ppo(Default::default()),
            lr: 0.0003,
            vf_coef: 0.5,
            ent_coef: 0.,
            max_grad_norm: 0.5,
        };
        let mut addresses = None;
        for (i, b) in [64, 17, 256, 9].into_iter().enumerate() {
            let obs: Vec<f32> = (0..b * 17).map(|_| rng.uniform(-1., 1.)).collect();
            let crate::backend::ActBatchOut {
                actions,
                logp,
                values: val,
            } = crate::backend::ActBatchOut::sample(
                &mut backend,
                &mut rng,
                crate::env::ObsBatch {
                    actor: &obs,
                    critic: None,
                    batch_size: b,
                },
            );
            let adv = vec![1.; b];
            let batch = PpoBatch {
                batch_size: b,
                obs: &obs,
                critic_obs: &obs,
                act: &actions,
                old_logp: &logp,
                old_val: &val,
                adv: &adv,
                ret: &val,
            };
            let stats = backend.ppo_update(&batch, &params).unwrap();
            assert!(stats.approx_kl.is_finite());
            let sc = backend.ppo_scratch.as_ref().unwrap();
            assert!(sc.fits(&backend.net, b));
            let ptrs = (
                sc.grad_raw.as_ptr(),
                sc.grad_v.as_ptr(),
                sc.actor.pre[0].as_ptr(),
                sc.critic.pre[0].as_ptr(),
                sc.actor.delta_a.as_ptr(),
                sc.critic.delta_b.as_ptr(),
            );
            if i % 2 == 0 {
                addresses = Some(ptrs);
            } else {
                assert_eq!(addresses, Some(ptrs));
            }
            assert!(
                backend.net.parameters_are_finite()
                    && backend.optimizer.is_valid(backend.net.parameter_count())
            );
        }
    }
}

#[test]
fn extreme_ppo_ratio() {
    let mut rng = Rng::new(11);
    let mut backend = StdBackend::new(&mut rng, 1, 1, vec![1.]);
    let crate::backend::ActBatchOut {
        actions: act,
        logp,
        values: val,
    } = crate::backend::ActBatchOut::sample(
        &mut backend,
        &mut rng,
        crate::env::ObsBatch {
            actor: &[0.],
            critic: None,
            batch_size: 1,
        },
    );
    let stats = backend
        .ppo_update(
            &PpoBatch {
                batch_size: 1,
                obs: &[0.],
                critic_obs: &[0.],
                act: &act,
                old_logp: &[logp[0] - 100.],
                old_val: &val,
                adv: &[1.],
                ret: &val,
            },
            &UpdateParams {
                update: OnPolicyUpdate::Ppo(Default::default()),
                lr: 1e-4,
                vf_coef: 0.5,
                ent_coef: 0.,
                max_grad_norm: 0.5,
            },
        )
        .unwrap();
    assert_eq!(stats.pg_loss, -1.2);
    assert!(stats.approx_kl.is_finite());
    assert!(
        backend.net.parameters_are_finite()
            && backend.optimizer.is_valid(backend.net.parameter_count())
    );
}

#[test]
fn per_dim_log_std_updates_independently() {
    let mut rng = Rng::new(19);
    let mut backend = StdBackend::new(&mut rng, 2, 3, vec![1.; 3]);
    let obs = [0.2, -0.4];
    let (mean, _) = backend.net.mean_value(&obs);
    // Dim 0 at mean (z=0 -> z^2-1 = -1), dim 1 far (z=3 -> z^2-1 = +8), dim 2 at z=1 (z^2-1 = 0).
    let act = [mean[0], mean[1] + 3.0, mean[2] + 1.0];
    let logp: f32 = act
        .iter()
        .zip(&mean)
        .map(|(a, m)| -0.5 * (a - m).powi(2) - 0.918_938_5)
        .sum();
    let _ = backend.ppo_update(
        &PpoBatch {
            batch_size: 1,
            obs: &obs,
            critic_obs: &obs,
            act: &act,
            old_logp: &[logp],
            old_val: &[0.],
            adv: &[1.],
            ret: &[0.],
        },
        &UpdateParams {
            update: OnPolicyUpdate::Ppo(Default::default()),
            lr: 1e-2,
            vf_coef: 0.5,
            ent_coef: 0.,
            max_grad_norm: 0.,
        },
    );
    assert!(
        backend.net.log_std[0] < 0.0,
        "dim 0 should shrink: {:?}",
        backend.net.log_std
    );
    assert!(
        backend.net.log_std[1] > 0.0,
        "dim 1 should grow: {:?}",
        backend.net.log_std
    );
    assert!(
        backend.net.log_std[2].abs() < 1e-6,
        "dim 2 unchanged: {:?}",
        backend.net.log_std
    );
}

#[test]
fn raw_observations_roundtrip_with_updated_moments() {
    let mut rng = Rng::new(91);
    let mut policy = StdBackend::new(&mut rng, 2, 1, vec![1.]);
    let mut norm = crate::env::ObsNormalizer::new(2);
    norm.update(&[10., -5., 12., -1., 11., -3.]);
    let raw = [10.5, -2.];
    let expected = policy.net.act(&mut Rng::new(44), &norm.normalize(&raw));
    policy.net.obs_norm = Some(norm);
    let path = std::env::temp_dir().join(format!("ff-norm-{}.bin", std::process::id()));
    policy.save_checkpoint(&path).unwrap();
    let mut loaded = StdBackend::new(&mut rng, 2, 1, vec![1.]);
    loaded.load_checkpoint(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    let sample = |backend: &mut StdBackend, seed| {
        ActBatchOut::sample(
            backend,
            &mut Rng::new(seed),
            ObsBatch {
                actor: &raw,
                critic: None,
                batch_size: 1,
            },
        )
    };
    for backend in [&mut policy, &mut loaded] {
        let got = sample(backend, 44);
        assert_eq!(got.logp, [expected.1]);
        assert_eq!(got.values, [expected.3]);
        assert_eq!(got.actions, expected.0);
        assert_eq!(backend.value(&raw), expected.3);
        assert_eq!(backend.value_batch(&raw, 1), [expected.3]);
    }
    let batch = PpoBatch {
        batch_size: 1,
        obs: &raw,
        critic_obs: &raw,
        act: &expected.0,
        old_logp: &[expected.1],
        old_val: &[expected.3],
        adv: &[1.],
        ret: &[expected.3],
    };
    let params = UpdateParams {
        update: OnPolicyUpdate::Ppo(Default::default()),
        lr: 1e-4,
        vf_coef: 0.5,
        ent_coef: 0.,
        max_grad_norm: 0.5,
    };
    let normalized = policy.net.actor_input(&raw).into_owned();
    let stats = policy.ppo_update(&batch, &params).unwrap();
    assert_eq!(stats.vf_loss, 0.);
    assert_eq!(stats.approx_kl, 0.);
    loaded.ppo_update_prepared(
        &PpoBatch {
            obs: &normalized,
            critic_obs: &normalized,
            ..batch
        },
        &params,
    );
    for backend in [&mut policy, &mut loaded] {
        backend.observe(
            ObsBatch {
                actor: &raw,
                critic: None,
                batch_size: 1,
            },
            false,
            ObsMut::actor_only(&mut [0.; 2]),
        );
    }
    assert_eq!(sample(&mut policy, 8), sample(&mut loaded, 8));
    assert_eq!(loaded.net.obs_norm.unwrap().count, 4.0001);
}
