//! Synchronous learning reference. Burn owns parameters, gradients and Adam.
//! Native snapshots retain the original collection RNG and Gaussian convention.
use super::fpo_backend::{import_linear, read, upload, Critic};
use burn::{
    module::Param,
    nn::Linear,
    optim::{AdamConfig, GradientsParams, ModuleOptimizer},
    prelude::*,
};
use ferroflow::{
    backend::{PolicyBackend, PpoBatch, PpoUpdateParams, StdBackend, UpdateStats},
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
    pub(crate) fn measure(
        actor: &[Linear],
        critic: &[Linear],
        g: &GradientsParams,
        pg: Tensor<1>,
        vf: Tensor<1>,
        ratio: Tensor<2>,
        clip: f32,
    ) -> Self {
        let norms = |layers: &[Linear]| {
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
                params.map_or(0., |t| t.into_scalar::<f32>().sqrt()),
                grads.map_or(0., |t| t.into_scalar::<f32>().sqrt()),
            )
        };
        let (actor_norm, actor_grad) = norms(actor);
        let (critic_norm, critic_grad) = norms(critic);
        let ratios = read(ratio.detach());
        assert!(ratios.iter().all(|r| r.is_finite()));
        let outside_clip = ratios
            .iter()
            .filter(|&&r| r < 1. - clip || r > 1. + clip)
            .count() as f32
            / ratios.len() as f32;
        let report = Self {
            actor: pg.into_scalar(),
            critic: vf.into_scalar(),
            actor_norm,
            actor_grad,
            critic_norm,
            critic_grad,
            outside_clip,
            entropy: None,
            kl: None,
        };
        assert!(
            [
                report.actor,
                report.critic,
                actor_norm,
                actor_grad,
                critic_norm,
                critic_grad,
                outside_clip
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
    actor: Critic,
    critic: Critic,
    log_std: Param<Tensor<1>>,
}

/// Instrumented Gaussian PPO reference. Drain `take_health` at rollout boundaries.
/// Initializes fresh Adam state from rollout weights. Checkpoint I/O is unsupported.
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
    health: RefCell<Vec<UpdateHealth>>,
}
impl BurnPpoBackend {
    pub fn new(rollout: StdBackend, device: &Device) -> Self {
        let device = device.clone().autodiff();
        let import = |net: &Net| Critic {
            layers: net
                .layers
                .iter()
                .map(|l| import_linear(l, &device))
                .collect(),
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
            health: Default::default(),
        }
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
            for (dst, src) in net.layers.iter_mut().zip(&m.layers) {
                dst.w = read(src.weight.val().transpose());
                dst.b = read(src.bias.as_ref().unwrap().val());
                assert!(dst.w.iter().chain(&dst.b).all(|v| v.is_finite()));
            }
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
    fn sync_obs_norm(&mut self, norm: &ferroflow::env::ObsNormalizer) {
        self.rollout.borrow_mut().sync_obs_norm(norm);
    }
    fn sync_critic_obs_norm(&mut self, norm: &ferroflow::env::ObsNormalizer) {
        self.rollout.borrow_mut().sync_critic_obs_norm(norm);
    }
    fn save_checkpoint(&self, _: &Path) -> io::Result<()> {
        Err(io::ErrorKind::Unsupported.into())
    }
    fn load_checkpoint(&mut self, _: &Path) -> io::Result<()> {
        Err(io::ErrorKind::Unsupported.into())
    }
    fn ppo_update(&mut self, batch: &PpoBatch<'_>, p: &PpoUpdateParams) -> UpdateStats {
        let (b, a, d) = (batch.batch_size, self.act_dim(), &self.device);
        let x = upload(batch.obs, [b, self.obs_dim()], d);
        let ls = self.model.log_std.val();
        let mean = self.model.actor.forward(x.clone());
        let z = (upload(batch.act, [b, a], d) - mean) / ls.clone().exp().reshape([1, a]);
        let logp = (z.square() * (-0.5) - ls.clone().reshape([1, a]) - 0.918_938_5)
            .sum_dim(1)
            .reshape([b]);
        let delta = crate::bounded_log_ratio(logp.clone() - upload(batch.old_logp, [b], d));
        let ratio = delta.clone().exp();
        let kl = (ratio.clone() - 1. - delta).mean().into_scalar::<f32>();
        let entropy = (ls.clone() + 1.418_938_5).sum();
        let pg = if p.a2c {
            (logp * upload(batch.adv, [b], d).detach()).mean().neg()
        } else {
            crate::ppo_clip_loss(ratio.clone(), upload(batch.adv, [b], d), p.clip)
        };
        let cx = upload(batch.critic_obs, [b, self.critic_obs_dim()], d);
        let v = self.model.critic.forward(cx).reshape([b]);
        let ret = upload(batch.ret, [b], d);
        let mut err = (v.clone() - ret.clone()).square();
        if p.clip_vloss {
            let old = upload(batch.old_val, [b], d);
            let vc = old.clone() + (v - old).clamp(-p.clip, p.clip);
            err = err.max_pair((vc - ret).square());
        }
        let vf = err.mean() * 0.5;
        let critic = vf.clone() * p.vf_coef;
        let loss = pg.clone() + critic.clone() - entropy.clone() * p.ent_coef;
        let mut g = GradientsParams::from_grads(loss.backward(), &self.model);
        let mut report = UpdateHealth::measure(
            &self.model.actor.layers,
            &self.model.critic.layers,
            &g,
            pg,
            critic,
            ratio.reshape([b, 1]),
            p.clip,
        );
        let id = self.model.log_std.id;
        let grad = g.remove::<1>(id).unwrap();
        report.actor_grad = report
            .actor_grad
            .hypot(grad.clone().square().sum().into_scalar::<f32>().sqrt());
        report.actor_norm = report
            .actor_norm
            .hypot(ls.square().sum().into_scalar::<f32>().sqrt());
        let total = report.actor_grad.hypot(report.critic_grad);
        let entropy = entropy.into_scalar::<f32>();
        assert!(
            total.is_finite()
                && entropy.is_finite()
                && kl.is_finite()
                && report.actor_norm.is_finite()
        );
        report.entropy = Some(entropy);
        report.kl = Some(kl);
        let mut log = self.health.borrow_mut();
        assert!(log.len() < 65536, "drain take_health at rollout boundaries");
        log.push(report);
        drop(log);
        let scale = if p.max_grad_norm > 0. && total > p.max_grad_norm {
            p.max_grad_norm / total
        } else {
            1.
        };
        g.register(id, grad * scale);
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
            g.register(w, gw * scale);
            g.register(b, gb * scale);
        }
        self.model = self.optimizer.step(p.lr as f64, self.model.clone(), g);
        self.model.log_std = self
            .model
            .log_std
            .clone()
            .map(|x| x.clamp(-4., 1.).detach().require_grad());
        self.dirty.set(true);
        UpdateStats {
            pg_loss: report.actor,
            vf_loss: vf.into_scalar(),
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
    let params = PpoUpdateParams {
        a2c: false,
        lr: 1e-4,
        clip: 0.2,
        vf_coef: 0.,
        ent_coef: 0.,
        max_grad_norm: 0.,
        clip_vloss: false,
    };
    let a = a2c.ppo_update(
        &batch,
        &PpoUpdateParams {
            a2c: true,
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
        let params = PpoUpdateParams {
            a2c: false,
            lr: 0.0005,
            clip: 0.2,
            vf_coef: 0.5,
            ent_coef: 0.01,
            max_grad_norm: 0.05,
            clip_vloss,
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
