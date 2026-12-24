//! Optional FPO++ backend: native RNG and environment orchestration, Burn
//! forward/backward, joint gradient clipping and persistent Adam on device.
use crate::BurnMlp;
use crate::{FlowMlp, GenerativePolicy};
use burn::{
    nn::Linear,
    optim::{AdamConfig, GradientsParams, ModuleOptimizer},
    prelude::*,
};
use ferroflow::{
    fpo::{
        FpoBackend, FpoBatch, FpoPpConfig as Config, FpoPpParams, FpoRolloutBatch, FpoSamples,
        FpoUpdateCfg, FpoUpdateStats, VelocityNet,
    },
    mlp::{Activation, Net},
};
use ferroflow_runtime::FlowInferencePolicy;

pub(crate) fn upload<const D: usize>(
    data: &[f32],
    shape: [usize; D],
    device: &Device,
) -> Tensor<D> {
    Tensor::from_data(TensorData::new(data.to_vec(), shape), device)
}
pub(crate) fn read<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor
        .into_data()
        .try_into_vec::<f32>()
        .expect("FP32 tensor")
}
#[derive(Module, Debug)]
struct ActorCritic {
    actor: FlowMlp,
    critic: BurnMlp,
}
impl ActorCritic {
    fn layers(&self) -> impl Iterator<Item = &Linear> {
        self.actor.layers.iter().chain(self.critic.layers.iter())
    }
}

/// Build matched CFM path/target tensors in native sample-major MC order.
fn cfm_inputs(
    actor: &FlowMlp,
    cfg: &Config,
    s: FpoSamples<'_>,
    od: usize,
    ad: usize,
    d: &Device,
) -> (Tensor<2>, Tensor<3>, Tensor<2>) {
    let b = s.batch_size;
    let m = cfg.num_mc;
    assert!(b > 0 && m > 0);
    let eps = upload(s.noise, [b, m, ad], d);
    let act = upload(s.actions, [b, 1, ad], d);
    let t = upload(s.times, [b, m, 1], d);
    let target = act - eps.clone();
    let path = eps + t.clone() * target.clone();
    let observations = upload(s.observations, [b, od], d);
    let obs = observations.clone().reshape([b, 1, od]) * Tensor::ones([b, m, 1], d);
    let packed = actor.pack_input(
        path.reshape([b * m, 1, ad]),
        t.reshape([b * m]),
        &obs.reshape([b * m, od]),
    );
    (packed, target, observations)
}

fn cfm_prediction(
    actor: &FlowMlp,
    cfg: &Config,
    s: FpoSamples<'_>,
    od: usize,
    ad: usize,
    d: &Device,
) -> (Tensor<3>, Tensor<3>) {
    let (packed, target, _) = cfm_inputs(actor, cfg, s, od, ad, d);
    (
        actor
            .forward(packed)
            .reshape([s.batch_size, cfg.num_mc, ad]),
        target,
    )
}

const RESIDENT_BYTES_LIMIT: usize = 64 * 1024 * 1024;
fn resident_bytes(b: usize, m: usize, od: usize, ad: usize) -> Option<usize> {
    if b == 0 || m == 0 || od == 0 || ad == 0 || b > i32::MAX as usize {
        return None;
    }
    let width = od.checked_add(ad)?.checked_add(8)?;
    b.checked_mul(
        m.checked_mul(width.checked_add(ad)?.checked_add(1)?)?
            .checked_add(od)?
            .checked_add(1)?,
    )?
    .checked_mul(4)
}

/// Detached, immutable input tensors, scoped to exactly one collected rollout.
struct ResidentRollout {
    packed: Tensor<3>,
    target: Tensor<3>,
    observations: Tensor<2>,
    old_losses: Tensor<2>,
    returns: Tensor<2>,
}
impl ResidentRollout {
    fn select(&self, indices: Tensor<1, Int>) -> Self {
        Self {
            packed: self.packed.clone().select(0, indices.clone()),
            target: self.target.clone().select(0, indices.clone()),
            observations: self.observations.clone().select(0, indices.clone()),
            old_losses: self.old_losses.clone().select(0, indices.clone()),
            returns: self.returns.clone().select(0, indices),
        }
    }
}

/// Single FP32 norm across every actor and critic parameter. No scalar
/// readbacks, per-tensor clipping, or host-side optimizer state.
fn clip_joint(model: &ActorCritic, grads: &mut GradientsParams, max_norm: f32) {
    if max_norm <= 0. {
        return;
    }
    assert!(max_norm.is_finite());
    let first = model.actor.layers[0].weight.id;
    let mut norm_sq = grads
        .get::<2>(first)
        .expect("actor gradient")
        .square()
        .sum();
    for layer in model.layers() {
        if layer.weight.id != first {
            norm_sq = norm_sq
                + grads
                    .get::<2>(layer.weight.id)
                    .expect("weight gradient")
                    .square()
                    .sum();
        }
        let id = layer.bias.as_ref().expect("bias").id;
        norm_sq = norm_sq + grads.get::<1>(id).expect("bias gradient").square().sum();
    }
    for p in model.critic.affine() {
        norm_sq = norm_sq + grads.get::<1>(p.id).unwrap().square().sum();
    }
    // Use the actual gradient device (non-autodiff), not the training module's device.
    let grad_device = norm_sq.device();
    let scale = Tensor::full([1], max_norm, &grad_device) / norm_sq.sqrt().clamp_min(max_norm);
    for p in model.critic.affine() {
        let grad = grads.remove::<1>(p.id).unwrap();
        grads.register(p.id, grad * scale.clone());
    }
    for layer in model.layers() {
        let id = layer.weight.id;
        let grad = grads.remove::<2>(id).expect("weight gradient");
        grads.register(id, grad * scale.clone().reshape([1, 1]));
        let id = layer.bias.as_ref().expect("bias").id;
        let grad = grads.remove::<1>(id).expect("bias gradient");
        grads.register(id, grad * scale.clone());
    }
}

/// FPO++ only. FPO (without ++) is rejected explicitly rather than silently
/// substituting another objective. Model parameters and Adam state persist on
/// the selected device. The shared native collector owns CPU environment state.
pub struct BurnFpoBackend {
    norm: Option<ferroflow::env::ObsNormalizer>,
    model: ActorCritic,
    optimizer: ModuleOptimizer,
    device: Device,
    train_device: Device,
    od: usize,
    ad: usize,
    batched_rollout: bool,
    inference: Option<ActorCritic>,
    resident_updates: bool,
    health: Option<Vec<crate::UpdateHealth>>,
}
impl BurnFpoBackend {
    pub fn new(cfg: &Config, velocity: VelocityNet, critic: Net, device: &Device) -> Self {
        assert!(matches!(velocity.net.act, Activation::Silu));
        assert!(cfg.num_mc > 0 && cfg.integration_steps > 0);
        assert_eq!(cfg.num_mc % cfg.mode.group_size.max(1).min(cfg.num_mc), 0);
        let od = velocity.obs_dim;
        let ad = velocity.act_dim;
        let train_device = device.clone().autodiff();
        let mut weights = velocity.weights();
        let norm = weights.obs_norm.take();
        let actor = FlowMlp::from_ffif(&FlowInferencePolicy(weights), &train_device)
            .expect("native actor layout");
        let critic =
            BurnMlp::from_weights(&critic.weights(), &train_device).expect("native critic layout");
        let model = ActorCritic { actor, critic }.train();
        let optimizer = AdamConfig::new()
            .with_beta_1(0.9)
            .with_beta_2(0.999)
            .with_epsilon(1e-5)
            .init();
        Self {
            model,
            optimizer,
            device: device.clone(),
            train_device,
            od,
            ad,
            norm,
            batched_rollout: false,
            inference: None,
            resident_updates: false,
            health: None,
        }
    }
    /// Experimental rollout-only optimization; optimizer semantics are unchanged.
    pub fn with_batched_rollout(mut self) -> Self {
        self.batched_rollout = true;
        self.inference = Some(self.model.valid());
        self
    }
    /// Experimental bounded resident input cache, including Stage A rollout batching.
    pub fn with_resident_updates(mut self) -> Self {
        self.resident_updates = true;
        self.with_batched_rollout()
    }
    pub fn actor_snapshot(&self) -> FlowInferencePolicy {
        let mut actor = self.model.actor.valid().to_ffif();
        actor.obs_norm = self.norm.clone();
        actor
    }
    /// Explicit diagnostic readback, never called in the minibatch update path.
    pub fn parameters_are_finite(&self) -> bool {
        self.model
            .critic
            .affine()
            .all(|p| read(p.val().detach()).into_iter().all(f32::is_finite))
            && self.model.layers().all(|l| {
                read(l.weight.val().detach())
                    .into_iter()
                    .all(f32::is_finite)
                    && read(l.bias.as_ref().unwrap().val().detach())
                        .into_iter()
                        .all(f32::is_finite)
            })
    }
    fn indexed_gradients(
        &mut self,
        cached: &ResidentRollout,
        cfg: &Config,
        indices: &[usize],
        advantages: &[f32],
    ) -> GradientsParams {
        let [n, m, _] = cached.packed.dims();
        let b = indices.len();
        assert!(b > 0 && m == cfg.num_mc && advantages.len() == b);
        assert!(indices.iter().all(|&i| i < n));
        let indices = Tensor::<1, Int>::from_data(
            TensorData::new(
                indices
                    .iter()
                    .map(|&i| i32::try_from(i).expect("index fits i32"))
                    .collect::<Vec<_>>(),
                [b],
            ),
            &self.train_device,
        );
        let mb = cached.select(indices);
        self.batch_gradients(cfg, mb, advantages)
    }
    /// Collect diagnostics for the most recent rollout.
    pub fn with_health(mut self) -> Self {
        self.health = Some(Vec::new());
        self
    }
    pub fn health(&self) -> Option<&[crate::UpdateHealth]> {
        self.health.as_deref()
    }
    fn gradients(&mut self, cfg: &Config, batch: FpoBatch<'_>) -> GradientsParams {
        let b = batch.samples.batch_size;
        let d = &self.train_device;
        let (packed, target, observations) =
            cfm_inputs(&self.model.actor, cfg, batch.samples, self.od, self.ad, d);
        let mb = ResidentRollout {
            packed: packed.reshape([b, cfg.num_mc, self.od + self.ad + 8]),
            target,
            observations,
            old_losses: upload(batch.old_losses, [b, cfg.num_mc], d),
            returns: upload(batch.returns, [b, 1], d),
        };
        self.batch_gradients(cfg, mb, batch.advantages)
    }
    fn batch_gradients(
        &mut self,
        cfg: &Config,
        mb: ResidentRollout,
        advantages: &[f32],
    ) -> GradientsParams {
        let [b, m, width] = mb.packed.dims();
        let pred = self
            .model
            .actor
            .forward(mb.packed.reshape([b * m, width]))
            .reshape([b, m, self.ad]);
        let (actor, ratio) = crate::fpo_objective::loss_and_ratio(
            cfg,
            pred,
            mb.target,
            mb.old_losses,
            upload(advantages, [b], &self.train_device),
        );
        let values = self.model.critic.forward(mb.observations);
        let critic = (values - mb.returns).square().mean() * (0.5 * cfg.vf_coef);
        let mut grads =
            GradientsParams::from_grads((actor.clone() + critic.clone()).backward(), &self.model);
        if let Some(log) = &mut self.health {
            let report = crate::ppo_backend::Measurements::measure(
                &self.model.actor.layers,
                &self.model.critic,
                &grads,
                actor,
                critic,
                ratio,
                cfg.clip,
            );
            log.push(report);
        }
        clip_joint(&self.model, &mut grads, cfg.max_grad_norm);
        grads
    }
}
impl FpoBackend for BurnFpoBackend {
    type Mode = FpoPpParams;
    fn normalizer(&self) -> Option<&ferroflow::env::ObsNormalizer> {
        self.norm.as_ref()
    }
    fn observe(&mut self, raw: &[f32], batch: usize, enabled: bool, out: &mut [f32]) {
        ferroflow::env::ObsNormalizer::observe(&mut self.norm, enabled, raw, batch, out);
    }
    fn sample_and_values(
        &self,
        observations: &[f32],
        noise: Vec<f32>,
        batch: usize,
        steps: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        if !self.batched_rollout {
            return (
                self.sample_from_noise(observations, noise, batch, steps),
                self.values(observations, batch),
            );
        }
        let valid;
        let model = if let Some(model) = &self.inference {
            model
        } else {
            valid = self.model.valid();
            &valid
        };
        let obs = upload(&self.input(observations), [batch, self.od], &self.device);
        let z = Tensor::from_data(TensorData::new(noise, [batch, 1, self.ad]), &self.device);
        let actions = model
            .actor
            .sample_from_noise(&obs, z, steps)
            .reshape([batch, self.ad]);
        let values = model.critic.forward(obs);
        let packed = read(Tensor::cat(vec![actions, values], 1));
        assert_eq!(packed.len(), batch * (self.ad + 1));
        let mut actions = Vec::with_capacity(batch * self.ad);
        let mut values = Vec::with_capacity(batch);
        for row in packed.chunks_exact(self.ad + 1) {
            actions.extend_from_slice(&row[..self.ad]);
            values.push(row[self.ad]);
        }
        (actions, values)
    }
    fn timeout_values(&self, timeouts: &[(usize, &[f32])], out: &mut [f32]) {
        if !self.batched_rollout {
            for (i, last) in timeouts {
                out[*i] = self.values(last, 1)[0];
            }
            return;
        }
        if timeouts.is_empty() {
            return;
        }
        let mut obs = Vec::with_capacity(timeouts.len() * self.od);
        for (i, last) in timeouts {
            assert!(*i < out.len());
            assert_eq!(last.len(), self.od);
            obs.extend_from_slice(last);
        }
        let values = self.values(&obs, timeouts.len());
        assert_eq!(values.len(), timeouts.len());
        for ((i, _), v) in timeouts.iter().zip(values) {
            out[*i] = v;
        }
    }
    fn sample_from_noise(
        &self,
        observations: &[f32],
        noise: Vec<f32>,
        batch: usize,
        steps: usize,
    ) -> Vec<f32> {
        let valid;
        let actor = if let Some(model) = &self.inference {
            &model.actor
        } else {
            valid = self.model.actor.valid();
            &valid
        };
        let obs = upload(&self.input(observations), [batch, self.od], &self.device);
        let noise = Tensor::from_data(TensorData::new(noise, [batch, 1, self.ad]), &self.device);
        read(actor.sample_from_noise(&obs, noise, steps))
    }
    fn values(&self, observations: &[f32], batch: usize) -> Vec<f32> {
        let valid;
        let critic = if let Some(model) = &self.inference {
            &model.critic
        } else {
            valid = self.model.critic.valid();
            &valid
        };
        read(critic.forward(upload(
            &self.input(observations),
            [batch, self.od],
            &self.device,
        )))
    }
    fn update_epoch(
        &mut self,
        mut rollout: FpoRolloutBatch<'_>,
        mut opts: FpoUpdateCfg<'_, Self::Mode>,
    ) -> FpoUpdateStats<'_> {
        if let Some(log) = &mut self.health {
            log.clear();
        }
        let cfg = opts.config;
        let lr = opts.lr;
        let updates =
            if let Some(cached) = self.upload_rollout(cfg, rollout.samples(), &rollout.core.ret) {
                self.inference = None;
                opts.for_each_minibatch(&rollout.core.adv, |ids, adv, _| {
                    let grads = self.indexed_gradients(&cached, cfg, ids, adv);
                    self.model = self.optimizer.step(lr as f64, self.model.clone(), grads);
                })
            } else {
                let chunk = if self.batched_rollout {
                    (4096 / cfg.num_mc).max(1)
                } else {
                    rollout.core.shape.envs
                };
                rollout.cache_old(cfg.num_mc, chunk, |samples| {
                    self.cfm_losses_prepared(cfg, samples)
                });
                rollout.host_batches(opts, |batch| self.update_prepared(cfg, batch, lr))
            };
        if self.batched_rollout {
            self.inference = Some(self.model.valid());
        }
        self.sync_device();
        FpoUpdateStats {
            updates,
            health: self.health(),
        }
    }
}
impl BurnFpoBackend {
    fn cfm_losses_prepared(&self, cfg: &Config, samples: FpoSamples<'_>) -> Vec<f32> {
        let valid;
        let actor = if let Some(model) = &self.inference {
            &model.actor
        } else {
            valid = self.model.actor.valid();
            &valid
        };
        let (pred, target) = cfm_prediction(actor, cfg, samples, self.od, self.ad, &self.device);
        read((pred - target).square().sum_dim(2) / (self.ad as f32).sqrt())
    }
    fn sync_device(&self) {
        self.train_device.sync().expect("Burn training device sync");
        self.device.sync().expect("Burn inference device sync");
    }
    fn upload_rollout(
        &self,
        cfg: &Config,
        samples: FpoSamples<'_>,
        returns: &[f32],
    ) -> Option<ResidentRollout> {
        let b = samples.batch_size;
        let m = cfg.num_mc;
        if !self.resident_updates
            || resident_bytes(b, m, self.od, self.ad).is_none_or(|n| n > RESIDENT_BYTES_LIMIT)
        {
            return None;
        }
        assert_eq!(samples.observations.len(), b * self.od);
        assert_eq!(samples.actions.len(), b * self.ad);
        assert_eq!(samples.times.len(), b * m);
        assert_eq!(samples.noise.len(), b * m * self.ad);

        assert_eq!(returns.len(), b);
        let d = &self.train_device;
        let (packed, target, observations) =
            cfm_inputs(&self.model.actor, cfg, samples, self.od, self.ad, d);
        // Bound temporary hidden activations while keeping frozen targets on the device.
        let mut old = Vec::new();
        for start in (0..b).step_by((4096 / m).max(1)) {
            let end = (start + (4096 / m).max(1)).min(b);
            let pred = self
                .model
                .actor
                .forward(packed.clone().narrow(0, start * m, (end - start) * m))
                .reshape([end - start, m, self.ad]);
            old.push(
                (pred - target.clone().narrow(0, start, end - start))
                    .square()
                    .sum_dim(2)
                    .reshape([end - start, m])
                    .detach(),
            );
        }
        let old_losses = Tensor::cat(old, 0) / (self.ad as f32).sqrt();
        Some(ResidentRollout {
            packed: packed.reshape([b, m, self.od + self.ad + 8]).detach(),
            target: target.detach(),
            observations,
            old_losses,
            returns: upload(returns, [b, 1], d).detach(),
        })
    }
    fn update_prepared(&mut self, cfg: &Config, batch: FpoBatch<'_>, lr: f32) {
        self.inference = None;
        let grads = self.gradients(cfg, batch);
        self.model = self.optimizer.step(lr as f64, self.model.clone(), grads);
    }
}

#[cfg(all(test, any(feature = "cpu", feature = "wgpu")))]
mod tests {
    use super::*;
    use ferroflow::{
        env::{Env, Pendulum, Rng},
        fpo::{run_vec_with_backend, NativeFpoBackend, Surrogate},
        vec_env::VecEnv,
    };

    #[cfg(feature = "cpu")]
    fn diagnostic_backend() -> BurnFpoBackend {
        let cfg = Config::default();
        let mut rng = Rng::new(1);
        let vel = VelocityNet::new(&mut rng, 3, 1, cfg.hidden_dim);
        let critic = Net::new(&mut rng, &[3, 64, 64, 1]);
        BurnFpoBackend::new(&cfg, vel, critic, &Device::flex())
    }
    #[cfg(feature = "cpu")]
    #[test]
    fn health_and_residency_compose() {
        assert!(diagnostic_backend()
            .with_health()
            .with_resident_updates()
            .health()
            .is_some());
        assert!(diagnostic_backend()
            .with_resident_updates()
            .with_health()
            .health()
            .is_some());
    }
    fn data(n: usize, salt: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 17 + salt * 11) % 43) as f32 / 31. - 0.65)
            .collect()
    }
    fn compare(a: &[f32], b: &[f32], tolerance: f32, label: &str) {
        assert_eq!(a.len(), b.len());
        let mut error = 0f32;
        for (&x, &y) in a.iter().zip(b) {
            assert!(x.is_finite() && y.is_finite(), "{label} nonfinite {x} {y}");
            error = error.max((x - y).abs());
        }
        println!("PE36_PARITY {label} {error:.9e}");
        assert!(error <= tolerance, "{label}: {error} > {tolerance}");
    }
    fn matched_updates(device: &Device, tolerance: f32) {
        let (b, m, od, ad) = (5, 4, 3, 2);
        for max_grad_norm in [0., 0.05] {
            for surrogate in [Surrogate::Ppo, Surrogate::Spo, Surrogate::Aspo] {
                let cfg = Config {
                    num_mc: m,
                    mode: FpoPpParams {
                        group_size: 2,
                        ..Default::default()
                    },
                    hidden_dim: 16,
                    max_grad_norm,
                    surrogate,
                    ..Config::default()
                };
                let mut rng = Rng::new(17);
                let mut vel = VelocityNet::new(&mut rng, od, ad, cfg.hidden_dim);
                // Nonzero output layer exercises every hidden-layer gradient on update one.
                let last = vel.net.layers.last_mut().unwrap();
                for (w, v) in last.w.iter_mut().zip(data(last.in_dim * last.out_dim, 9)) {
                    *w = v * 0.03;
                }
                let critic = Net::new(&mut rng, &[od, 64, 64, 1]);
                let mut native = NativeFpoBackend::new(vel.clone(), critic.clone());
                let mut burn = BurnFpoBackend::new(&cfg, vel, critic, device);
                let obs = data(b * od, 1);
                let act = data(b * ad, 2);
                let times: Vec<_> = data(b * m, 3).into_iter().map(|x| x * 0.5 + 0.5).collect();
                let noise = data(b * m * ad, 4);
                let adv = [1.2, -0.7, 0.3, -1., 0.];
                let returns = data(b, 5);
                let samples = FpoSamples {
                    observations: &obs,
                    actions: &act,
                    times: &times,
                    noise: &noise,
                    batch_size: b,
                };
                let native_cfg = ferroflow::fpo::Config {
                    num_mc: m,
                    mode: cfg.mode.into(),
                    hidden_dim: 16,
                    max_grad_norm,
                    surrogate,
                    ..Default::default()
                };
                let old = native.cfm_losses(&native_cfg, samples);
                compare(
                    &old,
                    &burn.cfm_losses_prepared(&cfg, samples),
                    tolerance,
                    "cfm_initial",
                );
                let batch = FpoBatch {
                    samples,
                    old_losses: &old,
                    advantages: &adv,
                    returns: &returns,
                };
                for step in 0..3 {
                    let z = data(b * ad, step + 7);
                    compare(
                        &native.sample_from_noise(&obs, z.clone(), b, 4),
                        &burn.sample_from_noise(&obs, z, b, 4),
                        tolerance,
                        "sample",
                    );
                    compare(
                        &native.values(&obs, b),
                        &burn.values(&obs, b),
                        tolerance,
                        "critic_value",
                    );
                    let grads = burn.gradients(&cfg, batch);
                    native.update(&native_cfg, batch, 0.0003);
                    for (n, l) in native
                        .velocity
                        .net
                        .layers
                        .iter()
                        .chain(native.critic.layers.iter())
                        .zip(burn.model.layers())
                    {
                        let (gw, gb) = n.gradients();
                        compare(
                            gw,
                            &read(grads.get::<2>(l.weight.id).unwrap().transpose()),
                            tolerance,
                            "weight_gradient",
                        );
                        compare(
                            gb,
                            &read(grads.get::<1>(l.bias.as_ref().unwrap().id).unwrap()),
                            tolerance,
                            "bias_gradient",
                        );
                    }
                    if max_grad_norm > 0. {
                        let norm = (native.velocity.net.grad_norm_sq()
                            + native.critic.grad_norm_sq())
                        .sqrt();
                        assert!(norm <= max_grad_norm + 1e-6);
                    }
                    burn.update_prepared(&cfg, batch, 0.0003);
                    burn.sync_device();
                    for (n, l) in native
                        .velocity
                        .net
                        .layers
                        .iter()
                        .chain(native.critic.layers.iter())
                        .zip(burn.model.layers())
                    {
                        compare(
                            &n.w,
                            &read(l.weight.val().transpose()),
                            tolerance,
                            "adam_weight",
                        );
                        compare(
                            &n.b,
                            &read(l.bias.as_ref().unwrap().val()),
                            tolerance,
                            "adam_bias",
                        );
                    }
                    assert!(burn.parameters_are_finite());
                }
            }
        }
    }
    fn environment_smoke(device: &Device, batched: bool, resident: bool) {
        let cfg = Config {
            total_steps: 256,
            rollout_steps: 32,
            minibatch: 48,
            epochs: 2,
            num_mc: 4,
            mode: FpoPpParams {
                group_size: 2,
                ..Default::default()
            },
            hidden_dim: 16,
            integration_steps: 4,
            ..Config::default()
        };
        let mut env = VecEnv::new(
            (0..4)
                .map(|_| Box::new(Pendulum::new(25)) as Box<dyn Env>)
                .collect(),
        );
        let mut observations = Vec::new();
        let report = run_vec_with_backend(
            &cfg,
            &mut env,
            true,
            |vel, critic| {
                let b = BurnFpoBackend::new(&cfg, vel, critic, device);
                if resident {
                    b.with_resident_updates().with_health()
                } else if batched {
                    b.with_batched_rollout()
                } else {
                    b
                }
            },
            |backend, steps, updates, avg| {
                assert!(backend.parameters_are_finite() && avg.is_finite());
                if resident {
                    let health = backend.health().unwrap();
                    assert_eq!(health.len(), if steps == 0 { 0 } else { 6 });
                    assert!(health
                        .iter()
                        .all(|h| h.actor_norm > 0. && h.critic_norm > 0.));
                }
                observations.push((steps, updates));
            },
        );
        assert_eq!(report.transitions, 256);
        assert_eq!(report.updates, 12);
        assert_eq!(observations, [(0, 0), (128, 6), (256, 12)]);
        assert!(report.average_return.is_finite() && report.training_seconds > 0.);
        println!("PE36_ENV_SMOKE {report:?}");
    }
    fn rollout_batching_parity(device: &Device, tol: f32, cases: usize) {
        for case in 0..cases {
            let b = 1 + (case * 7) % 19;
            let od = 3 + case % 3;
            let ad = 1 + case % 3;
            let m = 4;
            let cfg = Config {
                num_mc: m,
                mode: FpoPpParams {
                    group_size: 2,
                    ..Default::default()
                },
                hidden_dim: 16,
                integration_steps: 4,
                ..Config::default()
            };
            let mut rng = Rng::new(100 + case as u64);
            let mut vel = VelocityNet::new(&mut rng, od, ad, 16);
            let last = vel.net.layers.last_mut().unwrap();
            for (w, x) in last
                .w
                .iter_mut()
                .zip(data(last.in_dim * last.out_dim, case))
            {
                *w = x * 0.03;
            }
            let critic = Net::new(&mut rng, &[od, 64, 64, 1]);
            let mut reference = BurnFpoBackend::new(&cfg, vel.clone(), critic.clone(), device);
            let mut candidate =
                BurnFpoBackend::new(&cfg, vel, critic, device).with_batched_rollout();

            assert!(candidate.inference.is_some());
            let obs = data(b * od, case + 1);
            let z = data(b * ad, case + 2);
            let (actions, values) = candidate.sample_and_values(&obs, z.clone(), b, 4);
            compare(
                &reference.sample_from_noise(&obs, z.clone(), b, 4),
                &actions,
                tol,
                "pe37_combined_action",
            );
            compare(
                &reference.values(&obs, b),
                &values,
                tol,
                "pe37_combined_value",
            );
            let rows = [data(od, case + 3), data(od, case + 4)];
            let timeouts = [(3, rows[0].as_slice()), (0, rows[1].as_slice())];
            for subset in [&timeouts[..0], &timeouts[..1], &timeouts[..]] {
                let mut a = [0.1, 0.2, 0.3, 0.4];
                let mut c = a;
                reference.timeout_values(subset, &mut a);
                candidate.timeout_values(subset, &mut c);
                compare(&a, &c, tol, "pe37_timeout");
                assert_eq!(a[1].to_bits(), c[1].to_bits());
                assert_eq!(a[2].to_bits(), c[2].to_bits());
            }
            let t: Vec<_> = data(b * m, case + 5)
                .into_iter()
                .map(|x| x * 0.5 + 0.5)
                .collect();
            let eps = data(b * m * ad, case + 6);
            let samples = FpoSamples {
                observations: &obs,
                actions: &actions,
                times: &t,
                noise: &eps,
                batch_size: b,
            };
            let old = candidate.cfm_losses_prepared(&cfg, samples);
            let mut scalar = Vec::with_capacity(b * m);
            for i in 0..b {
                scalar.extend(reference.cfm_losses_prepared(
                    &cfg,
                    FpoSamples {
                        observations: &obs[i * od..(i + 1) * od],
                        actions: &actions[i * ad..(i + 1) * ad],
                        times: &t[i * m..(i + 1) * m],
                        noise: &eps[i * m * ad..(i + 1) * m * ad],
                        batch_size: 1,
                    },
                ));
            }
            compare(&scalar, &old, tol, "pe37_deferred_cfm");

            let adv = data(b, case + 7);
            let ret = data(b, case + 8);
            let batch = FpoBatch {
                samples,
                old_losses: &old,
                advantages: &adv,
                returns: &ret,
            };
            reference.update_prepared(&cfg, batch, 0.0003);
            candidate.update_prepared(&cfg, batch, 0.0003);
            assert!(candidate.inference.is_none());

            let (actions, values) = candidate.sample_and_values(&obs, z.clone(), b, 4);
            compare(
                &reference.sample_from_noise(&obs, z, b, 4),
                &actions,
                tol,
                "pe37_fresh_action",
            );
            compare(&reference.values(&obs, b), &values, tol, "pe37_fresh_value");
            assert!(candidate.parameters_are_finite());
        }
    }
    #[cfg(feature = "cpu")]
    #[test]
    fn flex_batched_rollout_matches_reference() {
        rollout_batching_parity(&Device::flex(), 1e-5, 120);
    }
    #[cfg(feature = "wgpu")]
    #[test]
    #[ignore = "requires integrated WGPU hardware"]
    fn wgpu_batched_rollout_matches_reference() {
        rollout_batching_parity(&Device::wgpu(DeviceKind::IntegratedGpu(0)), 1e-4, 8);
    }

    fn gather_rows(xs: &[f32], width: usize, indices: &[usize]) -> Vec<f32> {
        indices
            .iter()
            .flat_map(|&i| xs[i * width..(i + 1) * width].iter().copied())
            .collect()
    }
    fn resident_parity(device: &Device, tol: f32, cases: usize) {
        for case in 0..cases {
            let (n, od, ad, m) = (9 + case % 7, 3 + case % 3, 1 + case % 3, 4);
            let cfg = Config {
                num_mc: m,
                mode: FpoPpParams {
                    group_size: 2,
                    ..Default::default()
                },
                hidden_dim: 16,
                max_grad_norm: if case % 2 == 0 { 0.05 } else { 0. },
                surrogate: [Surrogate::Ppo, Surrogate::Spo, Surrogate::Aspo][case % 3],
                ..Config::default()
            };
            let mut rng = Rng::new(700 + case as u64);
            let mut vel = VelocityNet::new(&mut rng, od, ad, 16);
            let last = vel.net.layers.last_mut().unwrap();
            for (w, x) in last
                .w
                .iter_mut()
                .zip(data(last.in_dim * last.out_dim, case))
            {
                *w = x * 0.03;
            }
            let critic = Net::new(&mut rng, &[od, 64, 64, 1]);
            let mut a = BurnFpoBackend::new(&cfg, vel.clone(), critic.clone(), device)
                .with_batched_rollout()
                .with_health();
            let mut b = BurnFpoBackend::new(&cfg, vel, critic, device)
                .with_resident_updates()
                .with_health();
            let obs = data(n * od, case + 1);
            let acts = data(n * ad, case + 2);
            let times: Vec<_> = data(n * m, case + 3)
                .into_iter()
                .map(|x| x * 0.5 + 0.5)
                .collect();
            let noise = data(n * m * ad, case + 4);
            let ret = data(n, case + 5);
            let samples = FpoSamples {
                observations: &obs,
                actions: &acts,
                times: &times,
                noise: &noise,
                batch_size: n,
            };
            let old = a.cfm_losses_prepared(&cfg, samples);
            assert!(a.upload_rollout(&cfg, samples, &ret).is_none());
            let cached = b.upload_rollout(&cfg, samples, &ret).unwrap();
            for epoch in 0..2 {
                for ids in [vec![n - 1, 2, 0, 2, 1], vec![3], vec![n - 2, 4, 5]] {
                    let len = ids.len();
                    let obs_b = gather_rows(&obs, od, &ids);
                    let act_b = gather_rows(&acts, ad, &ids);
                    let t_b = gather_rows(&times, m, &ids);
                    let z_b = gather_rows(&noise, m * ad, &ids);
                    let old_b = gather_rows(&old, m, &ids);
                    let ret_b = gather_rows(&ret, 1, &ids);
                    let adv = data(len, case + epoch + 6);
                    let batch = FpoBatch {
                        samples: FpoSamples {
                            observations: &obs_b,
                            actions: &act_b,
                            times: &t_b,
                            noise: &z_b,
                            batch_size: len,
                        },
                        old_losses: &old_b,
                        advantages: &adv,
                        returns: &ret_b,
                    };
                    let ga = a.gradients(&cfg, batch);
                    let gb = b.indexed_gradients(&cached, &cfg, &ids, &adv);
                    let metrics = |backend: &BurnFpoBackend| {
                        let h = backend.health().unwrap().last().unwrap();
                        [
                            h.actor,
                            h.critic,
                            h.actor_grad,
                            h.critic_grad,
                            h.actor_norm,
                            h.critic_norm,
                            h.outside_clip,
                        ]
                    };
                    compare(&metrics(&a), &metrics(&b), tol, "resident health");
                    for (la, lb) in a.model.layers().zip(b.model.layers()) {
                        compare(
                            &read(ga.get::<2>(la.weight.id).unwrap()),
                            &read(gb.get::<2>(lb.weight.id).unwrap()),
                            tol,
                            "pe37_resident_weight_gradient",
                        );
                        compare(
                            &read(ga.get::<1>(la.bias.as_ref().unwrap().id).unwrap()),
                            &read(gb.get::<1>(lb.bias.as_ref().unwrap().id).unwrap()),
                            tol,
                            "pe37_resident_bias_gradient",
                        );
                    }
                    a.model = a.optimizer.step(0.0003_f32 as f64, a.model.clone(), ga);
                    b.model = b.optimizer.step(0.0003_f32 as f64, b.model.clone(), gb);
                    a.sync_device();
                    b.sync_device();
                    for (la, lb) in a.model.layers().zip(b.model.layers()) {
                        compare(
                            &read(la.weight.val()),
                            &read(lb.weight.val()),
                            tol,
                            "pe37_resident_weight",
                        );
                        compare(
                            &read(la.bias.as_ref().unwrap().val()),
                            &read(lb.bias.as_ref().unwrap().val()),
                            tol,
                            "pe37_resident_bias",
                        );
                    }
                    assert!(b.parameters_are_finite());
                }
            }
        }
    }
    #[test]
    fn resident_capacity_checks() {
        assert_eq!(resident_bytes(4096, 8, 3, 1), Some(1900544));
        assert!(resident_bytes(4096, 8, 64, 256).unwrap() > RESIDENT_BYTES_LIMIT);
        assert!(resident_bytes(0, 8, 3, 1).is_none());
        assert!(resident_bytes(1, usize::MAX, 3, 1).is_none());
        assert!(resident_bytes(usize::MAX, 8, 3, 1).is_none());
    }
    #[cfg(feature = "cpu")]
    #[test]
    fn flex_resident_indexed_updates() {
        resident_parity(&Device::flex(), 1e-5, 16);
    }
    #[cfg(feature = "wgpu")]
    #[test]
    #[ignore = "requires integrated WGPU hardware"]
    fn wgpu_resident_indexed_updates() {
        resident_parity(&Device::wgpu(DeviceKind::IntegratedGpu(0)), 1e-4, 4);
    }

    #[cfg(feature = "cpu")]
    #[test]
    fn flex_matches_native_gradients_and_adam() {
        matched_updates(&Device::flex(), 1e-5);
    }
    #[cfg(feature = "cpu")]
    #[test]
    fn flex_vector_environment_training() {
        environment_smoke(&Device::flex(), false, false);
        environment_smoke(&Device::flex(), true, false);
        environment_smoke(&Device::flex(), true, true);
    }
    #[cfg(feature = "wgpu")]
    #[test]
    #[ignore = "requires integrated WGPU hardware"]
    fn wgpu_matches_native_and_trains() {
        let d = Device::wgpu(DeviceKind::IntegratedGpu(0));
        matched_updates(&d, 1e-4);
        environment_smoke(&d, false, false);
        environment_smoke(&d, true, false);
        environment_smoke(&d, true, true);
    }
}
