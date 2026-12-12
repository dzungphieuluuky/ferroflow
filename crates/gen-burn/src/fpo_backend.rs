//! Optional FPO++ backend: native RNG and environment orchestration, Burn
//! forward/backward, joint gradient clipping and persistent Adam on device.
use crate::{fpo_pp_loss, FlowMlp, GenerativePolicy, VelocityField};
use burn::{
    module::Param,
    nn::Linear,
    optim::{AdamConfig, GradientsParams, ModuleOptimizer},
    prelude::*,
};
use ferroflow::{
    fpo::{Config, FpoBackend, FpoBatch, FpoSamples, VelocityNet},
    mlp::{Activation, Net},
};
use ferroflow_runtime::{FlowInferencePolicy, InferenceLayer};

fn upload<const D: usize>(data: &[f32], shape: [usize; D], device: &Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(data.to_vec(), shape), device)
}
fn read<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor
        .into_data()
        .try_into_vec::<f32>()
        .expect("FP32 tensor")
}
fn import_linear(layer: &ferroflow::mlp::Lin, device: &Device) -> Linear {
    let mut weight = vec![0.; layer.w.len()];
    for o in 0..layer.out_dim {
        for i in 0..layer.in_dim {
            weight[i * layer.out_dim + o] = layer.w[o * layer.in_dim + i];
        }
    }
    Linear {
        weight: Param::from_data(
            TensorData::new(weight, [layer.in_dim, layer.out_dim]),
            device,
        ),
        bias: Some(Param::from_data(
            TensorData::new(layer.b.clone(), [layer.out_dim]),
            device,
        )),
    }
}
fn export_actor(velocity: &VelocityNet) -> FlowInferencePolicy {
    FlowInferencePolicy {
        obs_dim: velocity.obs_dim,
        chunk_dim: velocity.act_dim,
        layers: velocity
            .net
            .layers
            .iter()
            .map(|l| InferenceLayer {
                in_dim: l.in_dim,
                out_dim: l.out_dim,
                w: l.w.clone(),
                b: l.b.clone(),
            })
            .collect(),
    }
}

// Native critic's Pade approximation and its explicitly defined backward
// derivative. The backward convention intentionally differs from the exact
// derivative of the rational approximation and its input clamp.
fn native_tanh(z: Tensor<2>) -> Tensor<2> {
    let x = z.clone().clamp(-4.97, 4.97);
    let x2 = x.clone().square();
    let num = x * (x2.clone() * (x2.clone() * (x2.clone() + 378.) + 17325.) + 135135.);
    let den = x2.clone() * (x2.clone() * (x2 * 28. + 3150.) + 62370.) + 135135.;
    let y = (num / den).detach();
    let slope = y.clone().square().neg() + 1.;
    y + (z.clone() - z.detach()) * slope
}

#[derive(Module, Debug)]
struct Critic {
    layers: Vec<Linear>,
}
impl Critic {
    fn forward(&self, mut x: Tensor<2>) -> Tensor<2> {
        let (last, hidden) = self.layers.split_last().expect("critic layers");
        for layer in hidden {
            x = native_tanh(layer.forward(x));
        }
        last.forward(x)
    }
}
#[derive(Module, Debug)]
struct ActorCritic {
    actor: FlowMlp,
    critic: Critic,
}
impl ActorCritic {
    fn layers(&self) -> impl Iterator<Item = &Linear> {
        self.actor.layers.iter().chain(self.critic.layers.iter())
    }
}

/// Build matched CFM path/target tensors in native sample-major MC order.
fn cfm_prediction(
    actor: &FlowMlp,
    cfg: &Config,
    s: FpoSamples<'_>,
    od: usize,
    ad: usize,
    d: &Device,
) -> (Tensor<3>, Tensor<3>) {
    let b = s.batch_size;
    let m = cfg.num_mc;
    assert!(cfg.fpo_pp && b > 0 && m > 0);
    let eps = upload(s.noise, [b, m, ad], d);
    let act = upload(s.actions, [b, 1, ad], d);
    let t = upload(s.times, [b, m, 1], d);
    let target = act - eps.clone();
    let path = eps + t.clone() * target.clone();
    let obs = upload(s.observations, [b, 1, od], d) * Tensor::ones([b, m, 1], d);
    let prediction = actor
        .velocity(
            path.reshape([b * m, 1, ad]),
            t.reshape([b * m]),
            &obs.reshape([b * m, od]),
        )
        .reshape([b, m, ad]);
    (prediction, target)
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
    // Use the actual gradient device (non-autodiff), not the training module's device.
    let grad_device = norm_sq.device();
    let scale = Tensor::full([1], max_norm, &grad_device) / norm_sq.sqrt().clamp_min(max_norm);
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
    model: ActorCritic,
    optimizer: ModuleOptimizer,
    device: Device,
    train_device: Device,
    od: usize,
    ad: usize,
    batched_rollout: bool,
    inference: Option<ActorCritic>,
}
impl BurnFpoBackend {
    pub fn new(cfg: &Config, velocity: VelocityNet, critic: Net, device: &Device) -> Self {
        assert!(cfg.fpo_pp, "Burn RL backend currently supports FPO++ only");
        assert!(matches!(velocity.net.act, Activation::SiLU));
        assert!(matches!(critic.act, Activation::Tanh));
        assert!(cfg.num_mc > 0 && cfg.integration_steps > 0);
        assert_eq!(cfg.num_mc % cfg.group_size.max(1).min(cfg.num_mc), 0);
        let od = velocity.obs_dim;
        let ad = velocity.act_dim;
        let train_device = device.clone().autodiff();
        let actor = FlowMlp::from_ffif(&export_actor(&velocity), &train_device)
            .expect("native actor layout");
        let critic = Critic {
            layers: critic
                .layers
                .iter()
                .map(|l| import_linear(l, &train_device))
                .collect(),
        };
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
            batched_rollout: false,
            inference: None,
        }
    }
    /// Experimental rollout-only optimization; optimizer semantics are unchanged.
    pub fn with_batched_rollout(mut self) -> Self {
        self.batched_rollout = true;
        self
    }
    pub fn actor_snapshot(&self) -> FlowInferencePolicy {
        self.model.actor.valid().to_ffif()
    }
    /// Explicit diagnostic readback, never called in the minibatch update path.
    pub fn parameters_are_finite(&self) -> bool {
        self.model.layers().all(|l| {
            read(l.weight.val().detach())
                .into_iter()
                .all(f32::is_finite)
                && read(l.bias.as_ref().unwrap().val().detach())
                    .into_iter()
                    .all(f32::is_finite)
        })
    }
    fn gradients(&self, cfg: &Config, batch: FpoBatch<'_>) -> GradientsParams {
        let b = batch.samples.batch_size;
        let d = &self.train_device;
        let (pred, target) =
            cfm_prediction(&self.model.actor, cfg, batch.samples, self.od, self.ad, d);
        let actor = fpo_pp_loss(
            cfg,
            pred,
            target,
            upload(batch.old_losses, [b, cfg.num_mc], d),
            upload(batch.advantages, [b], d),
        );
        let values = self
            .model
            .critic
            .forward(upload(batch.samples.observations, [b, self.od], d));
        let critic =
            (values - upload(batch.returns, [b, 1], d)).square().mean() * (0.5 * cfg.vf_coef);
        let mut grads = GradientsParams::from_grads((actor + critic).backward(), &self.model);
        clip_joint(&self.model, &mut grads, cfg.max_grad_norm);
        grads
    }
}
impl FpoBackend for BurnFpoBackend {
    fn begin_rollout(&mut self) {
        if self.batched_rollout {
            self.inference = Some(self.model.valid());
        }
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
        let obs = upload(observations, [batch, self.od], &self.device);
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
    fn bootstrap_timeouts(&self, timeouts: &[(usize, Vec<f32>)], rewards: &mut [f32], gamma: f32) {
        if !self.batched_rollout {
            for (i, last) in timeouts {
                rewards[*i] += gamma * self.values(last, 1)[0];
            }
            return;
        }
        if timeouts.is_empty() {
            return;
        }
        let mut obs = Vec::with_capacity(timeouts.len() * self.od);
        for (i, last) in timeouts {
            assert!(*i < rewards.len());
            assert_eq!(last.len(), self.od);
            obs.extend_from_slice(last);
        }
        let values = self.values(&obs, timeouts.len());
        assert_eq!(values.len(), timeouts.len());
        for ((i, _), v) in timeouts.iter().zip(values) {
            rewards[*i] += gamma * v;
        }
    }
    fn deferred_cfm_batch_size(&self, cfg: &Config) -> Option<usize> {
        (self.batched_rollout && cfg.fpo_pp).then(|| (4096 / cfg.num_mc).max(1))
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
        let obs = upload(observations, [batch, self.od], &self.device);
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
        read(critic.forward(upload(observations, [batch, self.od], &self.device)))
    }
    fn cfm_losses(&self, cfg: &Config, samples: FpoSamples<'_>, frozen: bool) -> Vec<f32> {
        assert!(
            cfg.fpo_pp && !frozen,
            "Burn RL backend supports cached FPO++ targets only"
        );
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
    fn freeze_old(&mut self) {
        panic!("Burn RL backend supports cached FPO++ targets only");
    }
    fn synchronize(&self) {
        self.train_device.sync().expect("Burn training device sync");
        self.device.sync().expect("Burn inference device sync");
    }
    fn update(&mut self, cfg: &Config, batch: FpoBatch<'_>, lr: f32) {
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
                    group_size: 2,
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
                let old = native.cfm_losses(&cfg, samples, false);
                compare(
                    &old,
                    &burn.cfm_losses(&cfg, samples, false),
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
                    native.update(&cfg, batch, 0.0003);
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
                    burn.update(&cfg, batch, 0.0003);
                    burn.synchronize();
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
    fn environment_smoke(device: &Device, batched: bool) {
        let cfg = Config {
            total_steps: 256,
            rollout_steps: 32,
            minibatch: 48,
            epochs: 2,
            num_mc: 4,
            group_size: 2,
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
                if batched {
                    b.with_batched_rollout()
                } else {
                    b
                }
            },
            |backend, steps, updates, avg| {
                assert!(backend.parameters_are_finite() && avg.is_finite());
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
                group_size: 2,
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
            candidate.begin_rollout();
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
            let timeouts = [(3, data(od, case + 3)), (0, data(od, case + 4))];
            for subset in [&timeouts[..0], &timeouts[..1], &timeouts[..]] {
                let mut a = [0.1, 0.2, 0.3, 0.4];
                let mut c = a;
                reference.bootstrap_timeouts(subset, &mut a, 0.99);
                candidate.bootstrap_timeouts(subset, &mut c, 0.99);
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
            let old = candidate.cfm_losses(&cfg, samples, false);
            let mut scalar = Vec::with_capacity(b * m);
            for i in 0..b {
                scalar.extend(reference.cfm_losses(
                    &cfg,
                    FpoSamples {
                        observations: &obs[i * od..(i + 1) * od],
                        actions: &actions[i * ad..(i + 1) * ad],
                        times: &t[i * m..(i + 1) * m],
                        noise: &eps[i * m * ad..(i + 1) * m * ad],
                        batch_size: 1,
                    },
                    false,
                ));
            }
            compare(&scalar, &old, tol, "pe37_deferred_cfm");
            assert_eq!(reference.deferred_cfm_batch_size(&cfg), None);
            assert_eq!(candidate.deferred_cfm_batch_size(&cfg), Some(1024));
            let adv = data(b, case + 7);
            let ret = data(b, case + 8);
            let batch = FpoBatch {
                samples,
                old_losses: &old,
                advantages: &adv,
                returns: &ret,
            };
            reference.update(&cfg, batch, 0.0003);
            candidate.update(&cfg, batch, 0.0003);
            assert!(candidate.inference.is_none());
            candidate.begin_rollout();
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

    #[cfg(feature = "cpu")]
    #[test]
    fn flex_matches_native_gradients_and_adam() {
        matched_updates(&Device::flex(), 1e-5);
    }
    #[cfg(feature = "cpu")]
    #[test]
    fn flex_vector_environment_training() {
        environment_smoke(&Device::flex(), false);
        environment_smoke(&Device::flex(), true);
    }
    #[cfg(feature = "wgpu")]
    #[test]
    #[ignore = "requires integrated WGPU hardware"]
    fn wgpu_matches_native_and_trains() {
        let d = Device::wgpu(DeviceKind::IntegratedGpu(0));
        matched_updates(&d, 1e-4);
        environment_smoke(&d, false);
        environment_smoke(&d, true);
    }
}
