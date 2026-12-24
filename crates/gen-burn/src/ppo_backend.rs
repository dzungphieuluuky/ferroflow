//! Synchronous learning reference. Burn owns parameters, gradients and Adam.
//! Native snapshots retain the original collection RNG and Gaussian convention.
use super::fpo_backend::{read, upload};
use crate::BurnMlp;
use burn::{
    module::Param,
    nn::Linear,
    optim::{AdamConfig, GradientsParams, ModuleOptimizer},
    prelude::*,
};
use ferroflow::{
    backend::{OnPolicyUpdate, PolicyBackend, PpoBatch, StdBackend, UpdateParams, UpdateStats},
    env::Rng,
    mlp::Net,
};
use std::{cell::RefCell, io, path::Path};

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
impl UpdateHealth {
    /// Accumulate squared L2 norms of layer parameters and gradients as lazy device scalars.
    pub(crate) fn layer_norm_sqs(
        layers: &[Linear],
        g: &GradientsParams,
        device: &Device,
    ) -> (Tensor<1>, Tensor<1>) {
        let mut params: Option<Tensor<1>> = None;
        let mut grads: Option<Tensor<1>> = None;
        let add = |acc: &mut Option<Tensor<1>>, v: Tensor<1>| {
            *acc = Some(match acc.take() {
                Some(cur) => cur + v,
                None => v,
            });
        };
        for l in layers {
            let b = l.bias.as_ref().unwrap();
            add(
                &mut params,
                l.weight.val().detach().square().sum() + b.val().detach().square().sum(),
            );
            add(
                &mut grads,
                g.get::<2>(l.weight.id).unwrap().square().sum()
                    + g.get::<1>(b.id).unwrap().square().sum(),
            );
        }
        (
            params.unwrap_or_else(|| Tensor::zeros([1], device)),
            grads.unwrap_or_else(|| Tensor::zeros([1], device)),
        )
    }

    pub(crate) fn measure(
        actor: &[Linear],
        critic: &BurnMlp,
        g: &GradientsParams,
        pg: Tensor<1>,
        vf: Tensor<1>,
        ratio: Tensor<2>,
        clip: f32,
    ) -> Self {
        let device = pg.device();
        let (actor_p2, actor_g2) = Self::layer_norm_sqs(actor, g, &device);
        let (critic_p2, critic_g2) = critic.norm_sqs(g, &device);
        let r = ratio.detach();
        let outside = r
            .clone()
            .lower_elem(1. - clip)
            .bool_or(r.clone().greater_elem(1. + clip))
            .float()
            .mean();
        // Check finiteness of ratio via sum on device, packed into one single host readback.
        let r_sum = r.sum();
        let packed = read(Tensor::cat(
            vec![
                actor_p2.reshape([1]),
                actor_g2.reshape([1]),
                critic_p2.reshape([1]),
                critic_g2.reshape([1]),
                pg.detach().reshape([1]),
                vf.detach().reshape([1]),
                outside.reshape([1]),
                r_sum.reshape([1]),
            ],
            0,
        ));
        let actor_norm = packed[0].sqrt();
        let actor_grad = packed[1].sqrt();
        let critic_norm = packed[2].sqrt();
        let critic_grad = packed[3].sqrt();
        let report = Self {
            actor: packed[4],
            critic: packed[5],
            actor_norm,
            actor_grad,
            critic_norm,
            critic_grad,
            outside_clip: packed[6],
            entropy: None,
            kl: None,
        };
        assert!(
            packed[7].is_finite()
                && [
                    report.actor,
                    report.critic,
                    actor_norm,
                    actor_grad,
                    critic_norm,
                    critic_grad,
                    report.outside_clip
                ]
                .iter()
                .all(|x| x.is_finite()),
            "nonfinite update {report:?}"
        );
        report
    }
}
#[derive(Module, Debug)]
struct Gaussian {
    actor: BurnMlp,
    critic: BurnMlp,
    log_std: Param<Tensor<1>>,
}

/// Instrumented Gaussian PPO reference. Drain `take_health` at rollout boundaries.
/// Burn starts a fresh optimizer when importing a portable policy snapshot.
pub struct BurnPpoBackend {
    model: Gaussian,
    optimizer: ModuleOptimizer,
    device: Device,
    obs_dim: usize,
    critic_obs_dim: usize,
    act_dim: usize,
    act_bound: Vec<f32>,
    rollout: RefCell<StdBackend>,
    dirty: std::cell::Cell<bool>,
    record_health: bool,
    health: RefCell<Vec<UpdateHealth>>,
    /// Reusable host staging buffer for single-transfer minibatch H2D upload.
    stage: Vec<f32>,
}
impl BurnMlp {
    fn norm_sqs(&self, g: &GradientsParams, d: &Device) -> (Tensor<1>, Tensor<1>) {
        let (mut ps, mut gs) = UpdateHealth::layer_norm_sqs(&self.layers, g, d);
        for p in self.affine() {
            ps = ps + p.val().detach().square().sum();
            gs = gs + g.get::<1>(p.id).unwrap().square().sum();
        }
        (ps, gs)
    }
}
impl BurnPpoBackend {
    pub fn new(mut rollout: StdBackend, device: &Device) -> Self {
        // The host snapshot never steps the device optimizer.
        rollout.optimizer = Default::default();
        let device = device.clone().autodiff();
        let import = |net: &Net| {
            BurnMlp::from_weights(&net.weights(), &device).expect("invalid Gaussian network")
        };
        let obs_dim = rollout.obs_dim();
        let critic_obs_dim = rollout.critic_obs_dim();
        let act_dim = rollout.act_dim();
        let act_bound = rollout.act_bound().to_vec();
        let model = Gaussian {
            actor: import(&rollout.net.actor),
            critic: import(&rollout.net.critic),
            log_std: Param::from_data(
                TensorData::new(rollout.net.log_std.clone(), [act_dim]),
                &device,
            ),
        }
        .train();
        Self {
            model,
            optimizer: AdamConfig::new().with_epsilon(1e-5).init(),
            device,
            obs_dim,
            critic_obs_dim,
            act_dim,
            act_bound,
            rollout: RefCell::new(rollout),
            dirty: std::cell::Cell::new(false),
            record_health: true,
            health: Default::default(),
            stage: Vec::new(),
        }
    }
    /// Disable per-minibatch diagnostic health readbacks so GPU updates run asynchronously without stalls.
    pub fn without_health(mut self) -> Self {
        self.record_health = false;
        self
    }
    pub fn take_health(&self) -> Vec<UpdateHealth> {
        self.health.take()
    }
    fn sync_rollout(&self) {
        if !self.dirty.replace(false) {
            return;
        }
        let mut rollout = self.rollout.borrow_mut();
        let n = &mut rollout.net;
        for (net, m) in [
            (&mut n.actor, &self.model.actor),
            (&mut n.critic, &self.model.critic),
        ] {
            *net = Net::from_weights(m.weights()).expect("invalid Burn weights");
        }
        n.log_std = read(self.model.log_std.val());
        assert!(n.log_std.iter().all(|v| v.is_finite()));
    }
}
impl PolicyBackend for BurnPpoBackend {
    fn obs_dim(&self) -> usize {
        self.obs_dim
    }
    fn critic_obs_dim(&self) -> usize {
        self.critic_obs_dim
    }
    fn act_dim(&self) -> usize {
        self.act_dim
    }
    fn act_bound(&self) -> &[f32] {
        &self.act_bound
    }
    fn act(&self, r: &mut Rng, x: &[f32]) -> (Vec<f32>, f32, Vec<f32>, f32) {
        self.sync_rollout();
        self.rollout.borrow().act(r, x)
    }
    fn act_asymmetric(&self, r: &mut Rng, x: &[f32], cx: &[f32]) -> (Vec<f32>, f32, Vec<f32>, f32) {
        self.sync_rollout();
        self.rollout.borrow().act_asymmetric(r, x, cx)
    }
    fn act_batch(&self, r: &mut Rng, x: &[f32], b: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        self.sync_rollout();
        self.rollout.borrow().act_batch(r, x, b)
    }
    fn act_batch_asymmetric(
        &self,
        r: &mut Rng,
        x: &[f32],
        cx: &[f32],
        b: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        self.sync_rollout();
        self.rollout.borrow().act_batch_asymmetric(r, x, cx, b)
    }
    fn value(&self, x: &[f32]) -> f32 {
        self.sync_rollout();
        self.rollout.borrow().value(x)
    }
    fn value_batch(&self, x: &[f32], b: usize) -> Vec<f32> {
        self.sync_rollout();
        self.rollout.borrow().value_batch(x, b)
    }
    fn log_std_mean(&self) -> f32 {
        self.sync_rollout();
        self.rollout.borrow().log_std_mean()
    }
    fn observe(
        &mut self,
        raw: ferroflow::env::ObsBatch<'_>,
        enabled: bool,
        out: ferroflow::env::ObsMut<'_>,
    ) {
        self.rollout.get_mut().observe(raw, enabled, out);
    }
    fn inputs<'a>(
        &self,
        actor: &'a [f32],
        critic: &'a [f32],
    ) -> (std::borrow::Cow<'a, [f32]>, std::borrow::Cow<'a, [f32]>) {
        self.rollout.borrow().inputs(actor, critic)
    }
    fn save_checkpoint(&self, path: &Path) -> io::Result<()> {
        self.sync_rollout();
        ferroflow::checkpoint::save(&self.rollout.borrow().net, &Default::default(), path)
    }
    fn load_checkpoint(&mut self, path: &Path) -> io::Result<()> {
        let loaded = self.rollout.borrow().read_checkpoint(path)?;
        let mut replacement = Self::new(loaded, &self.device);
        replacement.record_health = self.record_health;
        *self = replacement;
        Ok(())
    }
    fn ppo_update_prepared(&mut self, batch: &PpoBatch<'_>, p: &UpdateParams) -> UpdateStats {
        let (b, od, a, d) = (
            batch.batch_size,
            self.obs_dim(),
            self.act_dim(),
            &self.device,
        );
        // Pack [obs | act | old_logp | adv | ret | (old_val)] into ONE contiguous H2D upload
        // instead of 6 separate GPU buffer creations per minibatch.
        let cols = od
            + a
            + if p.update.value_clip().is_some() {
                4
            } else {
                3
            };
        self.stage.resize(b * cols, 0.0);
        for k in 0..b {
            let row = &mut self.stage[k * cols..(k + 1) * cols];
            row[..od].copy_from_slice(&batch.obs[k * od..(k + 1) * od]);
            row[od..od + a].copy_from_slice(&batch.act[k * a..(k + 1) * a]);
            row[od + a] = batch.old_logp[k];
            row[od + a + 1] = batch.adv[k];
            row[od + a + 2] = batch.ret[k];
            if p.update.value_clip().is_some() {
                row[od + a + 3] = batch.old_val[k];
            }
        }
        let packed_in = upload(&self.stage[..b * cols], [b, cols], d);
        let x = packed_in.clone().slice([0..b, 0..od]);
        let act_t = packed_in.clone().slice([0..b, od..od + a]);
        let old_logp_t = packed_in
            .clone()
            .slice([0..b, od + a..od + a + 1])
            .reshape([b]);
        let adv_t = packed_in
            .clone()
            .slice([0..b, od + a + 1..od + a + 2])
            .reshape([b]);
        let ret = packed_in
            .clone()
            .slice([0..b, od + a + 2..od + a + 3])
            .reshape([b]);
        let ls = self.model.log_std.val();
        let mean = self.model.actor.forward(x.clone());
        let z = (act_t - mean) / ls.clone().exp().reshape([1, a]);
        let logp = (z.square() * (-0.5) - ls.clone().reshape([1, a]) - 0.918_938_5)
            .sum_dim(1)
            .reshape([b]);
        let delta = crate::bounded_log_ratio(logp.clone() - old_logp_t);
        let ratio = delta.clone().exp();
        let kl_t = (ratio.clone() - 1. - delta).mean();
        let entropy_t = (ls.clone() + 1.418_938_5).sum();
        let pg = match p.update {
            OnPolicyUpdate::A2c(_) => (logp * adv_t.detach()).mean().neg(),
            OnPolicyUpdate::Ppo(h) => crate::ppo_clip_loss(ratio.clone(), adv_t, h.clip),
        };
        let cx = if std::ptr::eq(batch.critic_obs.as_ptr(), batch.obs.as_ptr())
            && self.critic_obs_dim() == od
        {
            x
        } else {
            upload(batch.critic_obs, [b, self.critic_obs_dim()], d)
        };
        let v = self.model.critic.forward(cx).reshape([b]);
        let mut err = (v.clone() - ret.clone()).square();
        if let Some(clip) = p.update.value_clip() {
            let old = packed_in.slice([0..b, od + a + 3..od + a + 4]).reshape([b]);
            let vc = old.clone() + (v - old).clamp(-clip, clip);
            err = err.max_pair((vc - ret).square());
        }
        let vf = err.mean() * 0.5;
        let critic = vf.clone() * p.vf_coef;
        let loss = pg.clone() + critic.clone() - entropy_t.clone() * p.ent_coef;
        let mut g = GradientsParams::from_grads(loss.backward(), &self.model);

        // Compute gradient norm & clipping 100% on device so forward + backward + clip + Adam
        // stay in ONE unbroken burn-fusion/GPU stream before any optional host readback.
        let id = self.model.log_std.id;
        let grad = g.remove::<1>(id).unwrap();
        let (actor_p2, actor_g2, critic_p2, critic_g2, ls_g2) = if self.record_health {
            let (ap2, ag2) = self.model.actor.norm_sqs(&g, d);
            let (cp2, cg2) = self.model.critic.norm_sqs(&g, d);
            (Some(ap2), ag2, Some(cp2), cg2, grad.clone().square().sum())
        } else {
            let mut g_sq = grad.clone().square().sum();
            for p in self.model.actor.affine().chain(self.model.critic.affine()) {
                g_sq = g_sq + g.get::<1>(p.id).unwrap().square().sum();
            }
            for l in self
                .model
                .actor
                .layers
                .iter()
                .chain(&self.model.critic.layers)
            {
                let b_id = l.bias.as_ref().unwrap().id;
                g_sq = g_sq
                    + g.get::<2>(l.weight.id).unwrap().square().sum()
                    + g.get::<1>(b_id).unwrap().square().sum();
            }
            (
                None,
                g_sq,
                None,
                Tensor::zeros([1], &grad.device()),
                Tensor::zeros([1], &grad.device()),
            )
        };
        let actor_g2_total = actor_g2 + ls_g2;
        let total_g_t = (actor_g2_total.clone() + critic_g2.clone()).sqrt();
        if p.max_grad_norm > 0. {
            let grad_dev = total_g_t.device();
            let scale_t = Tensor::full([1], p.max_grad_norm, &grad_dev)
                / total_g_t.clone().clamp_min(p.max_grad_norm);
            let scale_2d = scale_t.clone().reshape([1, 1]);
            g.register(id, grad * scale_t.clone());
            for p in self.model.actor.affine().chain(self.model.critic.affine()) {
                let gg = g.remove::<1>(p.id).unwrap();
                g.register(p.id, gg * scale_t.clone());
            }
            for l in self
                .model
                .actor
                .layers
                .iter()
                .chain(&self.model.critic.layers)
            {
                let w = l.weight.id;
                let b = l.bias.as_ref().unwrap().id;
                let gw = g.remove::<2>(w).unwrap();
                let gb = g.remove::<1>(b).unwrap();
                g.register(w, gw * scale_2d.clone());
                g.register(b, gb * scale_t.clone());
            }
        } else {
            g.register(id, grad);
        }
        self.model = self.optimizer.step(p.lr as f64, self.model.clone(), g);
        self.model.log_std = self
            .model
            .log_std
            .clone()
            .map(|x| x.clamp(-4., 1.).detach().require_grad());
        self.dirty.set(true);

        if !self.record_health {
            // Zero-flush fast path: skip per-minibatch GPU->CPU stalls; sync happens at rollout boundary.
            return UpdateStats {
                pg_loss: 0.,
                vf_loss: 0.,
                approx_kl: 0.,
                entropy: 0.,
            };
        }

        let ls_p2 = ls.detach().square().sum();
        let r_det = ratio.detach();
        let outside = match p.update {
            OnPolicyUpdate::Ppo(h) => r_det
                .clone()
                .lower_elem(1. - h.clip)
                .bool_or(r_det.clone().greater_elem(1. + h.clip))
                .float()
                .mean(),
            OnPolicyUpdate::A2c(_) => Tensor::zeros([1], d),
        };
        let r_sum = r_det.sum();
        let m = read(Tensor::cat(
            vec![
                (actor_p2.unwrap() + ls_p2).reshape([1]),
                actor_g2_total.reshape([1]),
                critic_p2.unwrap().reshape([1]),
                critic_g2.reshape([1]),
                pg.detach().reshape([1]),
                critic.detach().reshape([1]),
                vf.detach().reshape([1]),
                outside.reshape([1]),
                kl_t.detach().reshape([1]),
                entropy_t.detach().reshape([1]),
                r_sum.reshape([1]),
            ],
            0,
        ));
        let actor_norm = m[0].sqrt();
        let actor_grad = m[1].sqrt();
        let critic_norm = m[2].sqrt();
        let critic_grad = m[3].sqrt();
        let (pg_loss, critic_loss, vf_loss, outside_clip, kl, entropy) =
            (m[4], m[5], m[6], m[7], m[8], m[9]);
        let total = actor_grad.hypot(critic_grad);
        assert!(
            m[10].is_finite()
                && [
                    pg_loss,
                    critic_loss,
                    vf_loss,
                    actor_norm,
                    actor_grad,
                    critic_norm,
                    critic_grad,
                    outside_clip,
                    kl,
                    entropy,
                    total
                ]
                .iter()
                .all(|x| x.is_finite()),
            "nonfinite PPO update"
        );
        let report = UpdateHealth {
            actor: pg_loss,
            critic: critic_loss,
            actor_norm,
            actor_grad,
            critic_norm,
            critic_grad,
            outside_clip,
            entropy: Some(entropy),
            kl: Some(kl),
        };
        let mut log = self.health.borrow_mut();
        assert!(log.len() < 65536, "drain take_health at rollout boundaries");
        log.push(report);
        UpdateStats {
            pg_loss,
            vf_loss,
            approx_kl: kl,
            entropy,
        }
    }
}

#[cfg(all(test, feature = "cpu"))]
#[test]
fn a2c_unclipped_update_keeps_gradient_when_ppo_clips() {
    let init = || StdBackend::new(&mut Rng::new(17), 3, 1, vec![2.]);
    let mut a2c = BurnPpoBackend::new(init(), &Device::flex());
    let mut ppo = BurnPpoBackend::new(init(), &Device::flex());
    let obs = [0.2, -0.3, 0.4];
    let (act, mut lp, _) = a2c.act_batch(&mut Rng::new(5), &obs, 1);
    lp[0] -= 100.;
    let batch = PpoBatch {
        batch_size: 1,
        obs: &obs,
        critic_obs: &obs,
        act: &act,
        old_logp: &lp,
        old_val: &[0.],
        adv: &[1.],
        ret: &[0.],
    };
    let params = UpdateParams {
        update: OnPolicyUpdate::Ppo(Default::default()),
        lr: 1e-4,
        vf_coef: 0.,
        ent_coef: 0.,
        max_grad_norm: 0.,
    };
    let a = a2c.ppo_update(
        &batch,
        &UpdateParams {
            update: OnPolicyUpdate::A2c(Default::default()),
            ..params
        },
    );
    let b = ppo.ppo_update(&batch, &params);
    assert!(a.pg_loss.is_finite() && b.pg_loss.is_finite());
    a2c.sync_rollout();
    ppo.sync_rollout();
    let distance = a2c.rollout.borrow().net.actor.layers[0]
        .w
        .iter()
        .zip(&ppo.rollout.borrow().net.actor.layers[0].w)
        .map(|(x, y)| (x - y).abs())
        .sum::<f32>();
    assert!(distance > 1e-8, "A2C should update when PPO is clipped");
}

#[cfg(all(test, feature = "cpu"))]
#[test]
fn gaussian_updates_match_native() {
    let init = || StdBackend::new(&mut Rng::new(23), 3, 2, vec![2.; 2]);
    for clip_vloss in [false, true] {
        let mut native = init();
        let mut burn = BurnPpoBackend::new(init(), &Device::flex());
        let obs = [0.3, 0.2, -0.5, 1., 0.6, 0.8, -0.9, 0.1, 0.3];
        let (act, mut lp, _) = native.act_batch(&mut Rng::new(2), &obs, 3);
        lp[0] -= 0.7;
        lp[1] += 0.5;
        let batch = PpoBatch {
            batch_size: 3,
            obs: &obs,
            critic_obs: &obs,
            act: &act,
            old_logp: &lp,
            old_val: &[1., -1., 0.],
            adv: &[1., -1., 0.5],
            ret: &[0.1, 0.5, -0.8],
        };
        let params = UpdateParams {
            update: OnPolicyUpdate::Ppo(ferroflow::backend::PpoHyperparams {
                clip: 0.2,
                clip_vloss,
                ..Default::default()
            }),
            lr: 0.0005,
            vf_coef: 0.5,
            ent_coef: 0.01,
            max_grad_norm: 0.05,
        };
        for _ in 0..4 {
            let n = native.ppo_update(&batch, &params);
            let b = burn.ppo_update(&batch, &params);
            for (a, b) in [
                (n.pg_loss, b.pg_loss),
                (n.vf_loss, b.vf_loss),
                (n.entropy, b.entropy),
                (n.approx_kl, b.approx_kl),
                (native.net.log_std_mean(), burn.log_std_mean()),
            ] {
                assert!((a - b).abs() < 1e-4, "{a} vs {b}");
            }
            burn.sync_rollout();
            let burn_rollout = burn.rollout.borrow();
            for (a, b) in native.net.log_std.iter().zip(&burn_rollout.net.log_std) {
                assert!((a - b).abs() < 1e-4, "log_std {a} vs {b}");
            }
            for (n, b) in [
                (&native.net.actor, &burn_rollout.net.actor),
                (&native.net.critic, &burn_rollout.net.critic),
            ] {
                for (l, r) in n.layers.iter().zip(&b.layers) {
                    for (a, b) in l.w.iter().chain(&l.b).zip(r.w.iter().chain(&r.b)) {
                        assert!((a - b).abs() < 1e-4, "{a} vs {b}");
                    }
                }
            }
            let h = burn.take_health()[0];
            assert!(h.outside_clip > 0. && h.actor_grad > 0.);
            assert_eq!(h.critic_grad == 0., clip_vloss);
        }
    }
}

#[cfg(all(test, feature = "cpu"))]
#[test]
fn normalized_raw_inputs_match_native_after_update() {
    use ferroflow::env::{ObsBatch, ObsMut};
    let init = || {
        StdBackend::new_with_arch(
            &mut Rng::new(72),
            2,
            2,
            1,
            vec![1.],
            &[8, 6],
            &[7],
            ferroflow::mlp::Activation::Elu,
            false,
            true,
        )
    };
    let mut native = init();
    let mut burn = BurnPpoBackend::new(init(), &Device::flex());
    let raw = [4., -3., 7., 10.];
    let mut prepared = [0.; 4];
    burn.observe(
        ObsBatch {
            actor: &raw,
            critic: None,
            batch_size: 2,
        },
        true,
        ObsMut::actor_only(&mut prepared),
    );
    let (act, lp, val) = native.act_batch(&mut Rng::new(2), &prepared, 2);
    assert_eq!(
        burn.act_batch(&mut Rng::new(2), &raw, 2),
        (act.clone(), lp.clone(), val.clone())
    );
    let batch = PpoBatch {
        batch_size: 2,
        obs: &raw,
        critic_obs: &raw,
        act: &act,
        old_logp: &lp,
        old_val: &val,
        adv: &[1., -1.],
        ret: &[0.5, -0.5],
    };
    let params = UpdateParams {
        update: OnPolicyUpdate::Ppo(Default::default()),
        lr: 0.0005,
        vf_coef: 0.5,
        ent_coef: 0.,
        max_grad_norm: 0.5,
    };
    let b = burn.ppo_update(&batch, &params);
    let path = std::env::temp_dir().join(format!("ffck-burn-{}", std::process::id()));
    burn.save_checkpoint(&path).unwrap();
    let mut restored = BurnPpoBackend::new(
        StdBackend::new(&mut Rng::new(1), 2, 1, vec![1.]),
        &Device::flex(),
    );
    restored.load_checkpoint(&path).unwrap();
    let mut cpu = init();
    cpu.load_checkpoint(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    assert_eq!(burn.model.actor.weights(), restored.model.actor.weights());
    assert_eq!(burn.model.critic.weights(), restored.model.critic.weights());
    assert_eq!(cpu.net.actor.weights(), restored.model.actor.weights());
    assert_eq!(cpu.net.obs_norm, burn.rollout.borrow().net.obs_norm);
    assert_eq!(
        restored.act_batch(&mut Rng::new(9), &raw, 2),
        burn.act_batch(&mut Rng::new(9), &raw, 2)
    );
    assert_eq!(restored.value_batch(&raw, 2), cpu.value_batch(&raw, 2));
    let n = native.ppo_update(
        &PpoBatch {
            obs: &prepared,
            critic_obs: &prepared,
            ..batch
        },
        &params,
    );
    assert!((n.vf_loss - b.vf_loss).abs() < 1e-4);
    for (x, y) in burn
        .value_batch(&raw, 2)
        .iter()
        .zip(native.value_batch(&prepared, 2))
    {
        assert!((x - y).abs() < 1e-4);
    }
}
