//! PolicyBackend trait: decouples PPO rollout/GAE orchestration from the
//! neural network + optimizer backend. `StdBackend` wraps the hand-written
//! `ActorCritic` MLP; future GPU backends (Burn, candle, wgpu) implement this
//! same trait as a drop-in replacement.

use crate::env::Rng;
use crate::mlp::ActorCritic;
use std::io;
use std::path::Path;

pub struct PpoBatch<'a> {
    pub batch_size: usize,
    pub obs: &'a [f32],
    pub act: &'a [f32],
    pub old_logp: &'a [f32],
    pub old_val: &'a [f32],
    pub adv: &'a [f32],
    pub ret: &'a [f32],
}

#[derive(Clone, Copy)]
pub struct PpoUpdateParams {
    pub lr: f32,
    pub clip: f32,
    pub vf_coef: f32,
    pub ent_coef: f32,
    pub max_grad_norm: f32,
    pub clip_vloss: bool,
}

#[derive(Clone, Copy, Default)]
pub struct UpdateStats {
    pub pg_loss: f32,
    pub vf_loss: f32,
    pub entropy: f32,
    pub approx_kl: f32,
}

pub trait PolicyBackend {
    fn obs_dim(&self) -> usize;
    fn act_dim(&self) -> usize;
    fn act_bound(&self) -> &[f32];
    fn act(&self, rng: &mut Rng, obs: &[f32]) -> (Vec<f32>, f32, Vec<f32>, f32);
    fn act_batch(&self, rng: &mut Rng, obs: &[f32], batch: usize)
        -> (Vec<f32>, Vec<f32>, Vec<f32>);
    fn value(&self, obs: &[f32]) -> f32;
    fn value_batch(&self, obs: &[f32], batch: usize) -> Vec<f32>;
    fn ppo_update(&mut self, batch: &PpoBatch<'_>, params: &PpoUpdateParams) -> UpdateStats;
    fn log_std_mean(&self) -> f32;
    fn save_checkpoint(&self, path: &Path) -> io::Result<()>;
    fn load_checkpoint(&mut self, path: &Path) -> io::Result<()>;
}

pub struct StdBackend {
    pub net: ActorCritic,
    pub adam_t: f32,
    #[cfg(feature = "gemm-diagnostics")]
    gemm_rollout: bool,
    #[cfg(feature = "gemm-diagnostics")]
    gemm_update: bool,
}

impl StdBackend {
    /// Experimental ablation control; not a production routing policy.
    #[cfg(feature = "gemm-diagnostics")]
    pub fn set_gemm_phases(&mut self, rollout: bool, update: bool) {
        self.gemm_rollout = rollout;
        self.gemm_update = update;
    }

    pub fn new(rng: &mut Rng, obs_dim: usize, act_dim: usize, act_bound: Vec<f32>) -> Self {
        StdBackend {
            net: ActorCritic::new(rng, obs_dim, act_dim, act_bound),
            adam_t: 1.0,
            #[cfg(feature = "gemm-diagnostics")]
            gemm_rollout: true,
            #[cfg(feature = "gemm-diagnostics")]
            gemm_update: true,
        }
    }
}

impl PolicyBackend for StdBackend {
    fn obs_dim(&self) -> usize {
        self.net.actor.layers[0].in_dim
    }

    fn act_dim(&self) -> usize {
        self.net.act_bound.len()
    }

    fn act_bound(&self) -> &[f32] {
        &self.net.act_bound
    }

    fn act(&self, rng: &mut Rng, obs: &[f32]) -> (Vec<f32>, f32, Vec<f32>, f32) {
        #[cfg(feature = "gemm-diagnostics")]
        let _gemm_scope = crate::mlp::GemmScope::new(self.gemm_rollout);
        self.net.act(rng, obs)
    }

    fn act_batch(
        &self,
        rng: &mut Rng,
        obs: &[f32],
        batch: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        #[cfg(feature = "gemm-diagnostics")]
        let _gemm_scope = crate::mlp::GemmScope::new(self.gemm_rollout);
        self.net.act_batch(rng, obs, batch)
    }

    fn value(&self, obs: &[f32]) -> f32 {
        #[cfg(feature = "gemm-diagnostics")]
        let _gemm_scope = crate::mlp::GemmScope::new(self.gemm_rollout);
        self.net.mean_value(obs).1
    }

    fn value_batch(&self, obs: &[f32], batch: usize) -> Vec<f32> {
        #[cfg(feature = "gemm-diagnostics")]
        let _gemm_scope = crate::mlp::GemmScope::new(self.gemm_rollout);
        self.net.critic.forward_eval(obs, batch)
    }

    fn ppo_update(&mut self, batch: &PpoBatch<'_>, params: &PpoUpdateParams) -> UpdateStats {
        #[cfg(feature = "gemm-diagnostics")]
        let _gemm_scope = crate::mlp::GemmScope::new(self.gemm_update);
        let b = batch.batch_size;
        let ad = self.act_dim();
        self.net.zero_grad();

        let std = self.net.std_dev();
        let log_std = self.net.log_std;
        let (raw, acts) = self.net.actor.forward(batch.obs, b);
        let mut grad_raw = vec![0.0f32; b * ad];
        let mut grad_log_std = 0.0f32;
        let mut pg_loss_sum = 0.0f32;
        let mut approx_kl_sum = 0.0f32;
        let half_ln_2pi = 0.918_938_5_f32;
        let entropy_per_dim =
            0.5 * (2.0 * std::f32::consts::PI * std::f32::consts::E).ln() + log_std;
        let entropy = entropy_per_dim * ad as f32;

        for k in 0..b {
            let mut new_logp = 0.0f32;
            let mut means = vec![0.0f32; ad];
            for (d, m) in means.iter_mut().enumerate() {
                let idx = k * ad + d;
                let mean = raw[idx];
                *m = mean;
                let z = (batch.act[idx] - mean) / std;
                new_logp += -0.5 * z * z - log_std - half_ln_2pi;
            }
            let log_ratio = new_logp - batch.old_logp[k];
            let ratio = log_ratio.exp();
            approx_kl_sum += (ratio - 1.0) - log_ratio;
            let unclipped = ratio * batch.adv[k];
            let clipped = ratio.clamp(1.0 - params.clip, 1.0 + params.clip) * batch.adv[k];
            pg_loss_sum += -unclipped.min(clipped);
            let active = if unclipped > clipped { 0.0 } else { 1.0 };
            let dlogp = -active * batch.adv[k] * ratio / b as f32;
            for (d, &m) in means.iter().enumerate() {
                let idx = k * ad + d;
                let z = (batch.act[idx] - m) / std;
                grad_log_std += dlogp * (z * z - 1.0);
                let dmean = dlogp * (batch.act[idx] - m) / (std * std);
                grad_raw[idx] = dmean;
            }
        }
        // Entropy bonus: minimize -ent_coef * entropy; d(entropy)/d(log_std) = ad.
        if params.ent_coef != 0.0 {
            grad_log_std -= params.ent_coef * ad as f32;
        }
        self.net.add_log_std_grad(grad_log_std);
        let _ = self.net.actor.backward(&acts, b, &grad_raw, false);

        let (vals, vacts) = self.net.critic.forward(batch.obs, b);
        let mut grad_v = vec![0.0f32; b];
        let mut vf_loss_sum = 0.0f32;
        for k in 0..b {
            let e = vals[k] - batch.ret[k];
            let dval = if params.clip_vloss {
                let vc = batch.old_val[k]
                    + (vals[k] - batch.old_val[k]).clamp(-params.clip, params.clip);
                let ec = vc - batch.ret[k];
                vf_loss_sum += 0.5 * (e * e).max(ec * ec);
                if ec * ec > e * e {
                    if (vals[k] - batch.old_val[k]).abs() > params.clip {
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
        let _ = self.net.critic.backward(&vacts, b, &grad_v, false);

        if params.max_grad_norm > 0.0 {
            self.net.clip_grad_norm(params.max_grad_norm);
        }
        self.net.adam_step(params.lr, self.adam_t);
        self.adam_t += 1.0;

        UpdateStats {
            pg_loss: pg_loss_sum / b as f32,
            vf_loss: vf_loss_sum / b as f32,
            entropy,
            approx_kl: approx_kl_sum / b as f32,
        }
    }

    fn log_std_mean(&self) -> f32 {
        self.net.log_std
    }

    fn save_checkpoint(&self, path: &Path) -> io::Result<()> {
        crate::checkpoint::save(&self.net, self.adam_t, path)
    }

    fn load_checkpoint(&mut self, path: &Path) -> io::Result<()> {
        let od = self.obs_dim();
        let ad = self.act_dim();
        let (loaded, t) = crate::checkpoint::load(path)?;
        if loaded.actor.layers[0].in_dim != od {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "checkpoint obs dim mismatch",
            ));
        }
        if loaded.actor.layers.last().unwrap().out_dim != ad {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "checkpoint act dim mismatch",
            ));
        }
        if loaded.critic.layers.last().unwrap().out_dim != 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "checkpoint critic dim mismatch",
            ));
        }
        if loaded.act_bound.len() != ad {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "checkpoint act_bound mismatch",
            ));
        }
        self.net = loaded;
        self.adam_t = t.max(1.0);
        Ok(())
    }
}

#[cfg(all(test, feature = "gemm-diagnostics"))]
mod phase_tests {
    use super::*;

    #[test]
    fn all_phase_modes_preserve_unchanged_policy_ratio() {
        for (rollout, update) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut rng = Rng::new(35);
            let mut backend = StdBackend::new(&mut rng, 17, 6, vec![1.; 6]);
            backend.set_gemm_phases(rollout, update);
            let obs: Vec<f32> = (0..64 * 17).map(|_| rng.uniform(-1., 1.)).collect();
            let (actions, logp, val) = backend.act_batch(&mut rng, &obs, 64);
            let params = PpoUpdateParams {
                lr: 0.,
                clip: 0.2,
                vf_coef: 0.5,
                ent_coef: 0.,
                max_grad_norm: 0.5,
                clip_vloss: false,
            };
            let batch = PpoBatch {
                batch_size: 64,
                obs: &obs,
                act: &actions,
                old_logp: &logp,
                old_val: &val,
                adv: &[1.; 64],
                ret: &val,
            };
            let stats = backend.ppo_update(&batch, &params);
            assert!(
                stats.approx_kl.abs() < 1e-6,
                "rollout={rollout} update={update} KL={}",
                stats.approx_kl
            );
            assert!(backend.net.parameters_and_optimizer_are_finite());
        }
    }
}
